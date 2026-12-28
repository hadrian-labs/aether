# Installs Aether for Windows into one folder of your account and starts its guide. Paste into PowerShell:
#   irm https://raw.githubusercontent.com/hadrian-labs/aether/main/install.ps1 | iex
# No administrator rights. Every download is checked against its published SHA-256. Run it again to update; the models stay.
# To remove Aether, delete the folder and take its app\bin out of your PATH.
param([string]$Folder = (Join-Path $HOME 'Aether'), [string]$From = 'https://github.com/hadrian-labs/aether/releases', [string]$Version = '', [switch]$Yes)

& {
    $ErrorActionPreference = 'Stop'
    $UvUrl = 'https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip'
    $UvSha = '4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f'
    $curl = Join-Path $env:SystemRoot 'System32\curl.exe'; $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
    function Say($text) { Write-Host "  $text" }
    function Test-Yes($question) { if ($Yes) { return $true }; $a = Read-Host "  $question [Y/n]"; return ($a -eq '' -or $a -match '^(y|yes)$') }
    function Get-File($url, $to) { & $curl -fL --retry 5 --progress-bar -o $to $url; if ($LASTEXITCODE) { throw "the download failed: $url" } }
    function Test-File($file, $sha) { if ((Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash -ne $sha) { throw "$(Split-Path $file -Leaf) is not the published file (its SHA-256 differs)" } }

    try {
        Write-Host ''
        Say 'Aether installer'
        if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw 'this installer is for x64 PCs; for Arm64 see docs/arm64.md' }
        if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw 'no NVIDIA driver found: install it from https://www.nvidia.com/drivers and run this again' }
        if (-not $Version) { $Version = (& $curl -sI -o NUL -w '%{redirect_url}' "$From/latest") -replace '.*/', '' }
        if ($Version -notmatch '^v\d+\.\d+\.\d+') { throw 'GitHub did not name the latest release: check your connection' }
        $name = "aether-$Version-win64-cuda13"; $app = Join-Path $Folder 'app'; $tmp = Join-Path $Folder 'download'
        Say "Version  $Version, from $From"
        Say "Folder   $Folder"
        Say 'Needs    about 2 GB of disk space, without the models'
        if (-not (Test-Yes 'Install?')) { Say 'Nothing was changed.'; return }
        if (Get-Process aether -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$app\*" }) { throw 'Aether is running from this folder: stop it first (Ctrl+C in its window)' }
        New-Item -ItemType Directory -Force $tmp | Out-Null

        Write-Host ''; Say '1 of 2  Aether'
        Get-File "$From/download/$Version/$name.zip" "$tmp\$name.zip"
        Get-File "$From/download/$Version/SHA256SUMS.txt" "$tmp\sums.txt"
        $line = Get-Content "$tmp\sums.txt" | Where-Object { $_ -match "\s\*?$([regex]::Escape($name)).zip$" }
        if (-not $line) { throw 'the release lists no SHA-256 for this file' }
        Test-File "$tmp\$name.zip" ($line -split '\s+')[0]
        & $tar -xf "$tmp\$name.zip" -C $tmp; if ($LASTEXITCODE) { throw 'the archive could not be unpacked' }

        Write-Host ''; Say '2 of 2  Python for Aether, in this folder only'
        Get-File $UvUrl "$tmp\uv.zip"
        Test-File "$tmp\uv.zip" $UvSha
        & $tar -xf "$tmp\uv.zip" -C $tmp uv.exe; if ($LASTEXITCODE) { throw 'uv could not be unpacked' }
        $new = Join-Path $tmp $name
        # the environment is made in its final place: it does not survive a move
        if (Test-Path "$app\bin\aether.exe") {
            Get-ChildItem "$app\bin\cublas*64_13.dll" | ForEach-Object { Copy-Item $_.FullName "$new\bin" }
            Remove-Item -Recurse -Force -LiteralPath $app
        } elseif (Test-Path $app) { throw "$app exists and is not Aether: choose another folder" }
        Move-Item -LiteralPath $new $app
        $keep = $env:UV_PYTHON_INSTALL_DIR, $env:UV_CACHE_DIR
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $Folder 'python'; $env:UV_CACHE_DIR = Join-Path $tmp 'uv-cache'
        try { & "$tmp\uv.exe" sync --frozen --no-dev --link-mode copy --project $app; $code = $LASTEXITCODE } finally { $env:UV_PYTHON_INSTALL_DIR, $env:UV_CACHE_DIR = $keep }
        if ($code) { throw 'the Python environment could not be made' }
        Remove-Item -Recurse -Force -LiteralPath $tmp

        $bin = Join-Path $app 'bin'; $path = [Environment]::GetEnvironmentVariable('Path', 'User')
        if (($path -split ';') -notcontains $bin) {
            Write-Host ''
            if (Test-Yes 'Let every new terminal know the command "aether" (adds it to your PATH)?') { [Environment]::SetEnvironmentVariable('Path', (@($path.TrimEnd(';'), $bin) -ne '' -join ';'), 'User') }
        }
        if (($env:Path -split ';') -notcontains $bin) { $env:Path = "$env:Path;$bin" }
        Write-Host ''; Say "Installed. From now on: aether start"
        if ($Yes) { return }
        & "$bin\aether.exe" start
    } catch { Write-Host ''; Say "Stopped: $($_.Exception.Message)" }
}
