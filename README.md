<p align="center"><img src="docs/assets/hadrian-labs-banner.png" alt="Hadrian Labs" width="100%"></p>

# Aether

Aether runs large language models on your own NVIDIA Blackwell graphics card (RTX 50 series, RTX PRO Blackwell), on Windows and Linux.
What does not fit on the card is kept in ordinary memory. It has a console in the browser and serves the OpenAI and Anthropic APIs.

It is made by [Hadrian Labs](https://github.com/hadrian-labs) on top of [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo and
contributors: Aether 1.1 starts from Basalt v0.11.0, and most of the code is theirs ([about](docs/about.md)). Version numbers are
Aether's own.

Older cards (RTX 40 series and before) are not supported.

## What you need

- An NVIDIA Blackwell card and a driver of the R580 branch or newer.
- Windows 10 (1903) or newer, or Linux with glibc 2.38 or newer (Ubuntu 24.04), on an x64 processor with AVX2.
- Python 3.12 to 3.14 and cuBLAS 13; the installer fetches them if they are missing.

Details: [platforms](docs/platforms.md). Arm64 machines (DGX Spark, RTX Spark) build from source: [Arm64](docs/arm64.md).

## Install

Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/hadrian-labs/aether/main/install.ps1 | iex
```

Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/hadrian-labs/aether/main/install.sh | sh
```

It installs Aether into one folder of your account, without administrator rights, and opens a guide: it checks your PC, lists our models in the
order that suits its memory, downloads the one you choose and starts it. A download that stops continues where it was, and every file is checked against its published
SHA-256. You need the NVIDIA driver; the guide can fetch the rest. Later, `aether start` is all you type.

By hand, or to see each step: [installation](docs/install.md).

## Models

| Model | File | Size | Runs on |
|---|---|---|---|
| DeepSeek-V4.1-Flash | [`DeepSeek-V4.1-Flash-1214.aether`](https://huggingface.co/HadrianLabs/DeepSeek-V4.1-Flash-1214-Aether) | 199.4 GB | one 16 GB card, about 50 GB of free memory and a fast SSD; faster with more memory |
| NemoChonk-Nano-95B-A7B (Mistral 5 Nano) | [`NemoChonk-Nano-95B-A7B.aether`](https://huggingface.co/HadrianLabs/NemoChonk-Nano-95B-A7B-Aether) | 47.1 GB | one 16 GB card and 47 GB of free memory |
| Qwen4-35B-A3B, single card | [`Qwen4-35B-A3B-Single-GPU.aether`](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Single-GPU-Aether) | 29.4 GB | one 16 GB card |
| Qwen4-35B-A3B, 4-bit | [`Qwen4-35B-A3B.aether`](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Aether) | 35.2 GB | two 16 GB cards or one of 32 GB; one 16 GB card with part of it in ordinary memory |
| Muse-Glimmer-1.5-30B | [`Muse-Glimmer-1.5-30B.aether`](https://huggingface.co/HadrianLabs/Muse-Glimmer-1.5-30B-Aether) | 15.9 GB | one 16 GB card |
| Muse-Glimmer-1.5-30B, reads pictures | [`Muse-Glimmer-1.5-30B-Vision.aether`](https://huggingface.co/HadrianLabs/Muse-Glimmer-1.5-30B-Aether) | 17.6 GB | one 16 GB card |
| Inkling-2-Mini | [`Hadrian-Inkling-2-Mini-NVFP4.aether`](https://huggingface.co/HadrianLabs/Inkling-2-Mini-Hadrian-Aether) | 17.7 GB | one 16 GB card |
| Inkling-2-Mini, smaller | [`Hadrian-Inkling-2-Mini-Compact.aether`](https://huggingface.co/HadrianLabs/Inkling-2-Mini-Hadrian-Aether) | 16.2 GB | one 16 GB card |

Basalt's own `.basalt` files of these models open too. The archives hold the engine for the models above; a
[build of your own](docs/building.md) can hold every model Basalt supports (`-DBASALT_MODELS=all`). What each model can do:
[models](docs/models/index.md).

NemoChonk needs about 47 GB of free memory when it starts, 50 GB with pictures; it says so and stops if there is less. A PC with 64 GB should be
enough with little else open; we have not tested one.

## Speed

Aether v1.1.0 on Windows 11 with one RTX 5060 Ti 16 GB that also drives the screen, in tokens a second. Writing is the average over four texts (conversation, code,
JSON, prose) of 512 tokens each; a token is a word or a piece of one.

| Model | Writing | Without its drafter | Reading a long prompt |
|---|---|---|---|
| NemoChonk-Nano-95B-A7B | 132 | 96 | 15,294 tokens in 3.2 s |
| Qwen4-35B-A3B, single card | 169 | 102 | 15,749 tokens in 3.9 s |
| Muse-Glimmer-1.5-30B | 94 | 31 | 15,195 tokens in 7.9 s |
| Inkling-2-Mini (NVFP4) | 117 | 78 | 12,787 tokens in 2.6 s |

The drafter is on by default. How much it helps depends on the text; code and JSON are the fastest. Measured one request
at a time with the settings below, on a Ryzen 9 9900X.

## Start a model from the command line

On Windows write `.\bin\aether.exe` for `bin/aether`, and put each command on one line. The console is then at <http://127.0.0.1:8080/>.

NemoChonk on one 16 GB card:

```sh
bin/aether serve NemoChonk-Nano-95B-A7B.aether --max-context 32768 --max-running 1
```

Qwen4 on one 16 GB card:

```sh
bin/aether serve Qwen4-35B-A3B-Single-GPU.aether --drafter dflash2 --spec 12 --kv int8 --max-context 65536 \
  --max-running 1 --vram-reserve-mib 256 --prefill-cpu-share 0.2
```

Qwen4 (4-bit) across two 16 GB cards:

```sh
bin/aether serve Qwen4-35B-A3B.aether --gpu 0,1 --gpu-mode peer --drafter dflash2 --kv int8 --max-context 65536
```

Muse-Glimmer or Inkling-2-Mini on one 16 GB card:

```sh
bin/aether serve Muse-Glimmer-1.5-30B.aether --kv int8 --max-context 32768 --max-running 1
bin/aether serve Hadrian-Inkling-2-Mini-NVFP4.aether --kv int8 --max-context 16384 --max-running 1
```

- `--vision dynamic` lets a model read pictures, if its file holds the vision part.
- If the card also drives your display, leave more room: `--vram-reserve-mib 1024`, or a smaller `--max-context`.
- `--ple-io ram` makes Qwen4 faster when you have memory to spare: it keeps one more table in memory, not on the SSD.
- To use the console from another computer, add `--host 0.0.0.0 --api-key YOUR-KEY`.

Every setting: [configuration](docs/configuration/index.md).

## Use it from a program

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is 35 * 46?"}],"max_tokens":64}'
```

Set an OpenAI client's base URL to `http://127.0.0.1:8080/v1`, an Anthropic client's to `http://127.0.0.1:8080`. The reference is at
`/docs` on the running server ([API](docs/api.md)).

## Build from source

With the CUDA 13 toolkit, CMake 3.24 or newer, Ninja, and Visual Studio 2022 or GCC 13:

```sh
git clone https://github.com/hadrian-labs/aether
cd aether
```

On Windows run `.\build.bat`. On Linux:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_PYTHON_ENV=OFF \
  "-DBASALT_MODELS=qwen4exp;museglimmer;mistral5;inkling2"
cmake --build build -j
```

The program is `bin/aether`. Make the Python environment as under Install. More: [building](docs/building.md).

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [platforms](docs/platforms.md), [diagnostics](docs/configuration/diagnostics.md).
- **Models:** [overview](docs/models/index.md), [the model file](docs/model-file.md), [precision](docs/precision/index.md).
- **Develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [contributing](CONTRIBUTING.md), [changelog](docs/changelog/index.md).

The figures in these pages are Basalt's unless a page says otherwise.

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) to Basalt.

## License

MIT, for Basalt and for Aether: see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
