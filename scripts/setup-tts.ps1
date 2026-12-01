param(
    [string]$CosyVoicePath
)

$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $PSScriptRoot
$envRoot = Join-Path $project "venv"
$python = Join-Path $envRoot "tts\Scripts\python.exe"

if (!$CosyVoicePath) {
    & git -C $project submodule update --init --recursive --depth 1 -- CosyVoice
    if ($LASTEXITCODE -ne 0) { throw "Could not initialize CosyVoice and Matcha-TTS" }
    $CosyVoicePath = Join-Path $project "CosyVoice"
}
$source = (Resolve-Path -LiteralPath $CosyVoicePath).Path
$matcha = Join-Path $source "third_party\Matcha-TTS"
if (!(Test-Path -LiteralPath (Join-Path $source "cosyvoice\cli\cosyvoice.py")) -or
    !(Test-Path -LiteralPath (Join-Path $matcha "matcha\utils\audio.py"))) {
    throw "CosyVoicePath must point to a CosyVoice checkout with Matcha-TTS initialized"
}

$env:UV_CACHE_DIR = Join-Path $envRoot "uv-cache"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $envRoot "python"
if (!(Test-Path -LiteralPath $python)) {
    & uv venv --python 3.10 (Join-Path $envRoot "tts")
    if ($LASTEXITCODE -ne 0) { throw "Could not create the Python 3.10 environment" }
}

$requirements = Join-Path $project "requirements-cosyvoice.txt"
& uv pip install --python $python --index https://download.pytorch.org/whl/cu121 -r $requirements
if ($LASTEXITCODE -ne 0) { throw "Could not install the CUDA 12.1 inference dependencies" }
& uv pip check --python $python
if ($LASTEXITCODE -ne 0) { throw "The installed inference dependencies are incompatible" }

& $python -c "import sys, sysconfig; from pathlib import Path; Path(sysconfig.get_path('purelib'), 'cosyvoice-local.pth').write_text('\n'.join(sys.argv[1:]) + '\n', encoding='locale')" $source $matcha
if ($LASTEXITCODE -ne 0) { throw "Could not register the CosyVoice source paths" }

$bin = Join-Path $envRoot "bin"
$ffmpeg = Join-Path $bin "ffmpeg.exe"
if (!(Test-Path -LiteralPath $ffmpeg) -and !(Get-Command ffmpeg.exe -ErrorAction SilentlyContinue)) {
    $ffmpegPackage = Join-Path $envRoot "ffmpeg-wheel"
    & uv pip install --python $python --target $ffmpegPackage --only-binary ':all:' imageio-ffmpeg==0.6.0
    if ($LASTEXITCODE -ne 0) { throw "Could not install project-local FFmpeg" }
    $binary = Get-ChildItem -LiteralPath (Join-Path $ffmpegPackage "imageio_ffmpeg\binaries") -Filter "ffmpeg*.exe" -File | Select-Object -First 1
    if (!$binary) { throw "The FFmpeg package did not contain a Windows binary" }
    New-Item -ItemType Directory -Force -Path $bin | Out-Null
    Copy-Item -LiteralPath $binary.FullName -Destination $ffmpeg
}

Write-Output "TTS environment ready: $python"
