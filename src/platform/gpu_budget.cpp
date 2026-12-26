// src/platform/gpu_budget.cpp - gpu_budget.hpp, from DXGI's video memory info on Windows.
#include "basalt/platform/gpu_budget.hpp"

#ifdef _WIN32
#include "basalt/platform/win.hpp"

#include <dxgi1_4.h>

#include <cstring>
#endif

namespace basalt::platform {

#ifdef _WIN32
namespace {

// The card's adapter, looked up once and kept for the process: a query costs microseconds, the lookup milliseconds.
IDXGIAdapter3* find_adapter(const char* luid) {
    const HMODULE dll = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dll) return nullptr;
    using Create = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(dll, "CreateDXGIFactory1")));
    IDXGIFactory1* factory = nullptr;
    if (!create || FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return nullptr;
    IDXGIAdapter3* found = nullptr;
    IDXGIAdapter1* a = nullptr;
    for (UINT i = 0; !found && factory->EnumAdapters1(i, &a) == S_OK; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && std::memcmp(&d.AdapterLuid, luid, sizeof(LUID)) == 0 &&
            FAILED(a->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&found))))
            found = nullptr;
        a->Release();
    }
    factory->Release();
    return found;
}

}  // namespace

bool gpu_memory_budget(const char* luid, GpuBudget& out) {
    struct Known {
        char luid[sizeof(LUID)];
        IDXGIAdapter3* adapter;
    };
    static thread_local Known known[4] = {};   // the engine asks from one thread, for one card or two
    static thread_local int n = 0;
    IDXGIAdapter3* a = nullptr;
    int i = 0;
    while (i < n && std::memcmp(known[i].luid, luid, sizeof(LUID)) != 0) ++i;
    if (i < n) {
        a = known[i].adapter;
    } else {
        a = find_adapter(luid);
        if (n < 4) {
            std::memcpy(known[n].luid, luid, sizeof(LUID));
            known[n++].adapter = a;
        }
    }
    DXGI_QUERY_VIDEO_MEMORY_INFO v{};
    if (!a || FAILED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &v))) return false;
    out = {v.Budget, v.CurrentUsage};
    return true;
}
#else
bool gpu_memory_budget(const char*, GpuBudget&) { return false; }
#endif

}  // namespace basalt::platform
