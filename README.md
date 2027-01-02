<p align="center"><img src="docs/assets/hadrian-labs-banner.png" alt="Hadrian Labs" width="100%"></p>

# Aether

Aether runs large language models on your own NVIDIA Blackwell graphics card (RTX 50 series, RTX PRO Blackwell), on Windows and Linux.
What does not fit on your GPU is kept in system memory. Chat in your browser, or connect your apps through the OpenAI and Anthropic APIs.

It is made by [Hadrian Labs](https://github.com/hadrian-labs) on top of [Basalt](https://github.com/jesdga95/basalt).

Older cards (RTX 40 series and earlier) are not supported.

## What you need

- An NVIDIA Blackwell GPU (RTX 50 series or RTX PRO Blackwell) with 16 GB or more, and a driver of the R580 branch or newer.

Details: [platforms](docs/platforms.md). Arm64 machines (DGX Spark, RTX Spark) build from source: [Arm64](docs/arm64.md).

## Quick Install

Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/hadrian-labs/aether/main/install.ps1 | iex
```

Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/hadrian-labs/aether/main/install.sh | sh
```

A guide then opens by itself. It shows which models fit your PC, downloads the one you choose and starts it. After that, just type `aether start`.

More details: [installation guide](docs/install.md).

## Models

| Model | File | Size | Runs on |
|---|---|---|---|
| DeepSeek-V4.1-Flash | [`DeepSeek-V4.1-Flash-1214.aether`](https://huggingface.co/HadrianLabs/DeepSeek-V4.1-Flash-1214-Aether) | 199.4 GB | one 16 GB card, about 45 GB of free memory and a fast SSD; faster with more memory |
| NemoChonk-Nano-95B-A7B (Mistral 5 Nano) | [`NemoChonk-Nano-95B-A7B.aether`](https://huggingface.co/HadrianLabs/NemoChonk-Nano-95B-A7B-Aether) | 47.1 GB | one 16 GB card and 44 GB of free memory |
| Qwen4-35B-A3B, single card | [`Qwen4-35B-A3B-Single-GPU.aether`](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Single-GPU-Aether) | 29.4 GB | one 16 GB card |
| Qwen4-35B-A3B, 4-bit | [`Qwen4-35B-A3B.aether`](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Aether) | 35.2 GB | two 16 GB cards or one of 32 GB; one 16 GB card with part of it in system memory |
| Muse-Glimmer-1.5-30B | [`Muse-Glimmer-1.5-30B.aether`](https://huggingface.co/HadrianLabs/Muse-Glimmer-1.5-30B-Aether) | 15.9 GB | one 16 GB card |
| Muse-Glimmer-1.5-30B, reads pictures | [`Muse-Glimmer-1.5-30B-Vision.aether`](https://huggingface.co/HadrianLabs/Muse-Glimmer-1.5-30B-Aether) | 17.6 GB | one 16 GB card |
| Inkling-2-Mini | [`Hadrian-Inkling-2-Mini-NVFP4.aether`](https://huggingface.co/HadrianLabs/Inkling-2-Mini-Hadrian-Aether) | 17.7 GB | 24 GB recommended, runs on 16 GB |
| Inkling-2-Mini, smaller | [`Hadrian-Inkling-2-Mini-Compact.aether`](https://huggingface.co/HadrianLabs/Inkling-2-Mini-Hadrian-Aether) | 16.2 GB | one 16 GB card |

Basalt's own `.basalt` files of these models open too. The archives hold the engine for the models above; a
[build of your own](docs/building.md) can hold every model Basalt supports (`-DBASALT_MODELS=all`). What each model can do:
[models](docs/models/index.md).

NemoChonk needs about 44 GB of free memory when it starts, 47 GB with pictures; it says so and stops if there is less. A PC with 64 GB should be
enough with little else open; we have not tested one.

## Speed

Decode speed in tokens a second, on one RTX 5060 Ti 16 GB:

| Model | Chat | Code | JSON | Stories |
|---|---|---|---|---|
| NemoChonk-Nano-95B-A7B | 132 | 138 | 142 | 118 |
| Qwen4-35B-A3B, single card | 140 | 224 | 211 | 136 |
| Muse-Glimmer-1.5-30B | 69 | 155 | 171 | 63 |
| Inkling-2-Mini (NVFP4) | 104 | 142 | 129 | 104 |

**434 tokens a second in coding tasks:** Qwen4's median over the 164 problems of HumanEval, on the same card (thinking off, Aether v1.0).

DeepSeek, by far the largest, writes about 20 tokens a second on that card.

A prompt of about 16,000 tokens is read in 3.1 s with Qwen4 and 17 to 24 s with DeepSeek, which keeps part of itself on the SSD (v1.2.2). One of about 15,000 takes 3.2 s with NemoChonk and 7.9 s with Muse.

Aether keeps getting faster:

- v1.2.2 reads prompts about twice as fast with DeepSeek on one 16 GB card (16,000 tokens in 24 s, before 51 s), and 12 to 22% faster with Qwen4 on Windows.
- v1.1.0 made Muse about 28% faster, in code from 123 to 155 tokens a second.
- Work on v1.2.0 took DeepSeek on several cards from 31 to 42 tokens a second, about 35% more. One card still reads long prompts faster.

Windows 11, Ryzen 9 9900X, one request at a time, answers of up to 512 tokens, Aether v1.1.0 unless noted. DeepSeek ran with 96 GB of system memory.

## Start a model from the command line

```sh
aether serve NemoChonk-Nano-95B-A7B.aether --max-context 32768 --max-running 1
```

The chat is then at <http://127.0.0.1:8080/>. The commands for the other models are on their Hugging Face pages, and every setting is in the [configuration](docs/configuration/index.md).

## Connect your apps

Start a model, then enter one of these addresses in your app:

- OpenAI API: `http://127.0.0.1:8080/v1`
- Anthropic API: `http://127.0.0.1:8080`

A quick test:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is 35 * 46?"}],"max_tokens":64}'
```

Everything else: [API](docs/api.md).

## Build from source

With the CUDA 13 toolkit, CMake 3.24 or newer, Ninja, and Visual Studio 2022 or GCC 13:

```sh
git clone https://github.com/hadrian-labs/aether
cd aether
```

On Windows run `.\build.bat`. On Linux:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_PYTHON_ENV=OFF \
  "-DBASALT_MODELS=qwen4exp;museglimmer;mistral5;inkling2;deepseek41"
cmake --build build -j
```

The program is `bin/aether`. The Python part is explained in the [installation guide](docs/install.md). More: [building](docs/building.md).

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [platforms](docs/platforms.md), [diagnostics](docs/configuration/diagnostics.md).
- **Models:** [overview](docs/models/index.md), [the model file](docs/model-file.md), [precision](docs/precision/index.md).
- **Develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [contributing](CONTRIBUTING.md), [changelog](docs/changelog/index.md).

The figures in these pages are Basalt's unless a page says otherwise.

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

Thank you to everyone who has contributed.

## License

MIT, for Basalt and for Aether: see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
