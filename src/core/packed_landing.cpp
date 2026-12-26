// src/core/packed_landing.cpp - see packed_landing.hpp.
#include "basalt/core/packed_landing.hpp"

#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/packed_unpack.hpp"

namespace basalt::core {

bool PackedLanding::open(size_t largest, std::string& err) {
    close();
    part_bytes_ = kEach * stride(largest);
    cudaError_t e = cudaMalloc((void**) &ring_, kParts * part_bytes_);
    if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking);
    for (int p = 0; p < kParts && e == cudaSuccess; ++p) {
        e = cudaEventCreateWithFlags(&landed_[p], cudaEventDisableTiming);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&freed_[p], cudaEventDisableTiming);
    }
    for (cudaEvent_t* ev : {&behind_, &all_landed_})
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(ev, cudaEventDisableTiming);
    if (e == cudaSuccess) return true;
    err = "cannot open the landing of the packed experts (" + std::to_string(kParts * part_bytes_ >> 20) + " MiB): " + cudaGetErrorString(e);
    (void) cudaGetLastError();
    close();
    return false;
}

void PackedLanding::close() {
    if (copy_) {
        cudaStreamSynchronize(copy_);
        for (cudaEvent_t e : freed_)
            if (e) cudaEventSynchronize(e);   // the last unpacking reads the ring
        cudaStreamDestroy(copy_);
    }
    for (int p = 0; p < kParts; ++p)
        for (cudaEvent_t* e : {&landed_[p], &freed_[p]}) {
            if (*e) cudaEventDestroy(*e);
            *e = nullptr;
        }
    for (cudaEvent_t* e : {&behind_, &all_landed_}) {
        if (*e) cudaEventDestroy(*e);
        *e = nullptr;
    }
    if (ring_) cudaFree(ring_);
    ring_ = nullptr;
    copy_ = nullptr;
    next_ = 0;
}

cudaError_t PackedLanding::put(const Copy* copies, size_t n, cudaStream_t st, bool behind) {
    std::lock_guard<std::mutex> lock(mu_);
    return put_locked(copies, n, st, behind);
}

cudaError_t PackedLanding::put_in_place(const Copy* copies, size_t n, uint8_t* end, std::initializer_list<cudaEvent_t> after,
                                        cudaStream_t st) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!ring_) return cudaErrorInitializationError;
    // The groups first: where each packed expert lies, and which of them the gap before the first one takes.
    std::vector<kernels::packed::Item> items(n);
    std::vector<size_t> group;   // the first expert of each
    const auto place_end = [&](size_t i) { return copies[i].dst + kernels::packed::kCardBytes; };
    uint8_t* at = end;
    for (size_t i = n; i-- > 0;) items[i] = {at -= copies[i].bytes, copies[i].dst};
    size_t fits = 0;
    while (fits < n && place_end(fits) <= items[fits].src) {
        group.push_back(fits);
        const uint8_t* const first = items[fits].src;
        while (fits < n && place_end(fits) <= first) ++fits;
    }
    if (fits > 0) {
        bool pinned = true;
        to_.clear(), from_.clear(), len_.clear();
        for (size_t i = 0; i < fits; ++i) {
            to_.push_back(const_cast<uint8_t*>(items[i].src)), from_.push_back(copies[i].src), len_.push_back(copies[i].bytes);
            pinned = pinned && copies[i].pinned;
        }
        cudaError_t e = cudaSuccess;
        for (cudaEvent_t a : after)
            if (e == cudaSuccess) e = cudaStreamWaitEvent(copy_, a, 0);
        if (e == cudaSuccess && !(pinned && memcpy_batch_async(to_, from_, len_, copy_)))
            for (size_t i = 0; i < fits && e == cudaSuccess; ++i) e = cudaMemcpyAsync(to_[i], from_[i], len_[i], cudaMemcpyHostToDevice, copy_);
        if (e == cudaSuccess) e = cudaEventRecord(all_landed_, copy_);
        if (e == cudaSuccess) e = cudaStreamWaitEvent(st, all_landed_, 0);
        for (size_t g = 0; g < group.size() && e == cudaSuccess; ++g) {
            const size_t to = g + 1 < group.size() ? group[g + 1] : fits;
            e = kernels::packed::unpack(items.data() + group[g], (int) (to - group[g]), st);
        }
        if (e != cudaSuccess) return e;
    }
    // the last few, whose places the packed ones would lie in: behind `st`, which has emptied them
    return fits < n ? put_locked(copies + fits, n - fits, st, false) : cudaSuccess;
}

cudaError_t PackedLanding::put_locked(const Copy* copies, size_t n, cudaStream_t st, bool behind) {
    if (!ring_) return cudaErrorInitializationError;
    cudaError_t err = cudaSuccess;
    const auto ok = [&](cudaError_t e) {
        if (err == cudaSuccess) err = e;
        return err == cudaSuccess;
    };
    if (behind && n > 0 && (!ok(cudaEventRecord(behind_, st)) || !ok(cudaStreamWaitEvent(copy_, behind_, 0)))) return err;
    for (size_t i = 0; i < n;) {
        const int p = next_;
        next_ = (next_ + 1) % kParts;
        kernels::packed::Item items[kernels::packed::kBatch];
        int k = 0;
        bool pinned = true;
        to_.clear(), from_.clear(), len_.clear();
        for (size_t at = 0; i < n && k < kernels::packed::kBatch && at + copies[i].bytes <= part_bytes_; at += stride(copies[i++].bytes), ++k) {
            uint8_t* const land = ring_ + (size_t) p * part_bytes_ + at;
            to_.push_back(land), from_.push_back(copies[i].src), len_.push_back(copies[i].bytes);
            items[k] = {land, copies[i].dst};
            pinned = pinned && copies[i].pinned;
        }
        if (k == 0) return cudaErrorInvalidValue;   // larger than open() was told
        if (!ok(cudaStreamWaitEvent(copy_, freed_[p], 0))) return err;
        if (k == 1 || !pinned || !memcpy_batch_async(to_, from_, len_, copy_))
            for (int j = 0; j < k; ++j) ok(cudaMemcpyAsync(to_[(size_t) j], from_[(size_t) j], len_[(size_t) j], cudaMemcpyHostToDevice, copy_));
        if (!ok(cudaEventRecord(landed_[p], copy_)) || !ok(cudaStreamWaitEvent(st, landed_[p], 0))) return err;
        ok(kernels::packed::unpack(items, k, st));
        if (!ok(cudaEventRecord(freed_[p], st))) return err;
    }
    return err;
}

}  // namespace basalt::core
