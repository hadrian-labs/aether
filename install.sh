#!/bin/sh
# Installs Aether for Linux into one folder of your account and starts its guide. Paste into a terminal:
#   curl -fsSL https://raw.githubusercontent.com/hadrian-labs/aether/main/install.sh | sh
# No root rights. Every download is checked against its published SHA-256. Run it again to update; the models stay.
# To remove Aether, delete the folder, ~/.local/bin/aether and the line it added to your shell's profile.
# Options (after `sh -s --`): --folder DIR, --version vX.Y.Z, --from URL, --yes
set -eu

main() {
    folder="$HOME/aether" from="https://github.com/hadrian-labs/aether/releases" version="" yes=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --folder) folder="$2"; shift 2 ;;
            --from) from="$2"; shift 2 ;;
            --version) version="$2"; shift 2 ;;
            --yes) yes=1; shift ;;
            *) stop "unknown option $1" ;;
        esac
    done
    uv_url="https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-unknown-linux-gnu.tar.gz"
    uv_sha="5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9"

    printf '\n'; say "Aether installer"
    [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || stop "this installer is for x64 Linux; for Arm64 see docs/arm64.md"
    for c in curl tar sha256sum; do command -v "$c" > /dev/null || stop "$c is missing: install it and run this again"; done
    command -v nvidia-smi > /dev/null || stop "no NVIDIA driver found: install it and run this again"
    glibc=$(getconf GNU_LIBC_VERSION 2> /dev/null | awk '{print $2}')
    [ "$(printf '2.38\n%s\n' "${glibc:-0}" | sort -V | head -n 1)" = "2.38" ] || stop "Aether needs glibc 2.38 (Ubuntu 24.04 or newer), this system has ${glibc:-none}"
    [ -n "$version" ] || version=$(curl -sI -o /dev/null -w '%{redirect_url}' "$from/latest" | sed 's|.*/||')
    case "$version" in v[0-9]*.[0-9]*.[0-9]*) ;; *) stop "GitHub did not name the latest release: check your connection" ;; esac
    name="aether-$version-linux-x86_64-cuda13" app="$folder/app" tmp="$folder/download"
    say "Version  $version, from $from"
    say "Folder   $folder"
    say "Needs    about 2 GB of disk space, without the models"
    agree "Install?" || { say "Nothing was changed."; return 0; }
    mkdir -p "$tmp"

    printf '\n'; say "1 of 2  Aether"
    fetch "$from/download/$version/$name.tar.gz" "$tmp/$name.tar.gz"
    fetch "$from/download/$version/SHA256SUMS.txt" "$tmp/sums.txt"
    check "$tmp/$name.tar.gz" "$(awk -v f="$name.tar.gz" '{sub(/^\*/, "", $2)} $2 == f {print $1}' "$tmp/sums.txt")"
    tar -xzf "$tmp/$name.tar.gz" -C "$tmp"

    printf '\n'; say "2 of 2  Python for Aether, in this folder only"
    fetch "$uv_url" "$tmp/uv.tar.gz"
    check "$tmp/uv.tar.gz" "$uv_sha"
    tar -xzf "$tmp/uv.tar.gz" -C "$tmp" --strip-components 1
    # the environment is made in its final place: it does not survive a move
    if [ -x "$app/bin/aether" ]; then
        for f in "$app"/bin/libcublas*.so.13; do [ ! -e "$f" ] || cp "$f" "$tmp/$name/bin/"; done
        rm -rf "$app"
    elif [ -e "$app" ]; then stop "$app exists and is not Aether: choose another folder"; fi
    mv "$tmp/$name" "$app"
    UV_PYTHON_INSTALL_DIR="$folder/python" UV_CACHE_DIR="$tmp/uv-cache" "$tmp/uv" sync --frozen --no-dev --link-mode copy --project "$app" || stop "the Python environment could not be made"
    rm -rf "$tmp"

    mkdir -p "$HOME/.local/bin"
    if [ ! -e "$HOME/.local/bin/aether" ] || [ -L "$HOME/.local/bin/aether" ]; then ln -sfn "$app/bin/aether" "$HOME/.local/bin/aether"; fi
    printf '\n'
    run="$app/bin/aether"
    # shellcheck disable=SC2016 # the line is written as it is; the profile expands it
    case ":$PATH:" in
        *":$HOME/.local/bin:"*) run=aether ;;
        *)
            rc=$(profile) line='export PATH="$HOME/.local/bin:$PATH"'
            [ "${rc##*.}" != fish ] || line='fish_add_path --path "$HOME/.local/bin"'
            if grep -qxF "$line" "$rc" 2> /dev/null; then run=aether
            elif agree "Let every new terminal know the command \"aether\" (adds ~/.local/bin to your PATH in $rc)?"; then
                mkdir -p "$(dirname "$rc")" && printf '\n# Added by the Aether installer.\n%s\n' "$line" >> "$rc" && run=aether
                # a bash login shell, as over SSH, reads the first of these and nothing else
                if [ "$rc" = "$HOME/.bashrc" ]; then
                    for login in "$HOME/.bash_profile" "$HOME/.bash_login"; do
                        [ -f "$login" ] || continue
                        grep -q -e bashrc -e "$line" "$login" || printf '\n# Added by the Aether installer.\n%s\n' "$line" >> "$login"
                        break
                    done
                fi
            fi
            # a script cannot change the PATH of the terminal that runs it
            [ "$run" != aether ] || say "This terminal knows it after you open a new one, or run: $line" ;;
    esac
    say "Installed. From now on: $run start"
    [ -z "$yes" ] || return 0
    # this script may be the standard input, so the answers come from the terminal
    exec "$app/bin/aether" start < /dev/tty
}

say() { printf '  %s\n' "$1"; }
# $SHELL is not set in a container, under cron or in many CI runners
profile() { s="${SHELL:-}"; case "${s##*/}" in bash) echo "$HOME/.bashrc" ;; zsh) echo "${ZDOTDIR:-$HOME}/.zshrc" ;; fish) echo "${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/aether.fish" ;; *) echo "$HOME/.profile" ;; esac; }
stop() { printf '\n  Stopped: %s\n' "$1" >&2; exit 1; }
agree() { [ -z "$yes" ] || return 0; printf '  %s [Y/n] ' "$1"; read -r a < /dev/tty || stop "nobody is here to answer: add --yes"; case "$a" in '' | y | Y | yes) return 0 ;; *) return 1 ;; esac; }
fetch() { curl -fL --retry 5 --progress-bar -o "$2" "$1" || stop "the download failed: $1"; }
check() { [ -n "$2" ] && [ "$(sha256sum "$1" | cut -d ' ' -f 1)" = "$2" ] || stop "$(basename "$1") is not the published file (its SHA-256 differs)"; }

main "$@"   # the last line: a script that arrives incomplete does nothing
