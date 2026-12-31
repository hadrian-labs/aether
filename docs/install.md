# Install Aether

Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/hadrian-labs/aether/main/install.ps1 | iex
```

Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/hadrian-labs/aether/main/install.sh | sh
```

The script asks before it installs, puts everything into `Aether` in your home folder (Linux: `~/aether`) and starts `aether start`:

| Command | What it does |
| --- | --- |
| `aether start` | checks the PC, lists our models in the order that suits its graphics and free system memory, downloads the one you choose and serves it; the last one is the default next time |
| `aether start qwen4` | the same without asking which model, in the version that suits the PC; `aether start --list` shows every name. The name of a Hugging Face page works too: `aether start HadrianLabs/Qwen4-35B-A3B-Single-GPU-Aether` |
| `aether start --models-dir D:\Models` | keeps the models in another folder, and remembers it |
| `aether start --port 8090` | passes any option of `aether serve` on, `--max-context N` for longer conversations too |

If the command `aether` is not known yet, the script asks to add it to your PATH: on Linux it adds `~/.local/bin` in your shell's
profile (`~/.bashrc`, `~/.zshrc`, fish's `conf.d`, or `~/.profile` for any other shell and when `$SHELL` is not set), on Windows the
folder's `app\bin` to your user PATH. For bash the line also goes to `~/.bash_profile` or `~/.bash_login` when that file exists and
does not load `~/.bashrc`, so a login over SSH knows the command too. New terminals know it; the script prints the line that teaches
the one you are in.

Options go after `sh -s --` on Linux. On Windows, run the script as a script block to pass them:

```sh
curl -fsSL https://raw.githubusercontent.com/hadrian-labs/aether/main/install.sh | sh -s -- --folder /data/aether
```

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/hadrian-labs/aether/main/install.ps1))) -Folder D:\Aether
```

| Linux | Windows | What it does |
| --- | --- | --- |
| `--folder DIR` | `-Folder DIR` | installs into another folder; give the same one again to update it |
| `--version vX.Y.Z` | `-Version vX.Y.Z` | installs that release instead of the latest |
| `--yes` | `-Yes` | answers yes to every question and does not start the guide |
| `--from URL` | `-From URL` | downloads the release from another place that has the same files, such as a fork's releases |

Run the install line again to update; the models stay. To remove Aether, delete its folder (and on Linux `~/.local/bin/aether` and
the line added to your profile, or on Windows its `app\bin` in your PATH).

## By hand, from a release

For one Blackwell card and an x64 computer. Arm64 machines build from source ([Arm64](arm64.md)). Use PowerShell on Windows or a
terminal on Linux, run one command at a time, and stop at the first error.

### 1. Check your computer

Run `nvidia-smi`. If it does not list your card, install or update the NVIDIA driver first (the R580 branch or newer). Run
`python --version` (Linux: `python3 --version`): Aether needs Python 3.12, 3.13 or 3.14. The full list is in [platforms](platforms.md).

### 2. Unpack Aether

Open [Releases](https://github.com/hadrian-labs/aether/releases/latest), expand **Assets** and download the archive with `win64` or
`linux-x86_64` in its name, not the source code. Unpack it. Open a terminal in the unpacked folder, where `bin`, `serve` and
`requirements.txt` are, and make the Python environment:

| System | Commands |
| --- | --- |
| Windows | `python -m venv .venv`, then `.venv\Scripts\pip install -r requirements.txt` |
| Linux | `sudo apt install python3-venv` (Ubuntu, Debian), `python3 -m venv .venv`, then `.venv/bin/pip install -r requirements.txt` |

If you use [uv](https://docs.astral.sh/uv/getting-started/installation/), `uv sync` does both. Leave the `.venv` folder in place.

### 3. Check the installation

| System | Command |
| --- | --- |
| Windows | `.\bin\aether.exe doctor` |
| Linux | `./bin/aether doctor` |

It prints one line for everything that is missing. The usual one is cuBLAS: install the CUDA 13 toolkit, or see
[platforms](platforms.md#release-archives) for the two files alone. Then open a new terminal.

### 4. Load a model

Download an `.aether` file, for example [`Qwen4-35B-A3B-Single-GPU.aether`](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Single-GPU-Aether)
(29.4 GB) for a 16 GB card, into a folder of your own. Then start Aether:

| System | Command |
| --- | --- |
| Windows | `.\bin\aether.exe serve --open` |
| Linux | `./bin/aether serve --open` |

The console opens in your browser. Add the folder under **Models**, pick the file and load it. The console says beforehand whether the
model fits your card.

### 5. Use it

Chat in the console, or set an OpenAI client's base URL to `http://127.0.0.1:8080/v1`. Ctrl+C in the terminal stops Aether. Next time only
the start command is needed; add the folder to it (`serve FOLDER --open`) to have its models listed at once.

To start with a model and settings of your own: the [README](../README.md#start-a-model-from-the-command-line) and
[configuration](configuration/index.md).
