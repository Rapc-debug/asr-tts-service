param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8081
)

$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $PSScriptRoot
$envRoot = Join-Path $project "venv"
$python = Join-Path $envRoot "tts\Scripts\python.exe"
if (!(Test-Path -LiteralPath $python)) {
    throw "Run scripts/setup-tts.ps1 before starting the local service"
}

$bin = Join-Path $envRoot "bin"
if (Test-Path -LiteralPath $bin) { $env:Path = "$bin;$env:Path" }
if (!$env:MODELSCOPE_CACHE) { $env:MODELSCOPE_CACHE = Join-Path $envRoot "modelscope-cache" }

Push-Location -LiteralPath $project
try {
    & $python -m uvicorn app.main:app --host 127.0.0.1 --port $Port --workers 1 --no-access-log
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
