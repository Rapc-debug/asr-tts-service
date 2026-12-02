param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8081,
    [switch]$CpuAsr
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
$previous = @{}
try {
    if ($CpuAsr) {
        if (!$PSBoundParameters.ContainsKey("Port")) { $Port = 8082 }
        $settings = @{ ASR_ONLY = "1"; ASR_DEVICE = "cpu"; CUDA_VISIBLE_DEVICES = "-1" }
        foreach ($key in $settings.Keys) {
            $previous[$key] = [Environment]::GetEnvironmentVariable($key)
            [Environment]::SetEnvironmentVariable($key, $settings[$key])
        }
    }
    & $python -m uvicorn app.main:app --host 127.0.0.1 --port $Port --workers 1 --no-access-log
    $code = $LASTEXITCODE
} finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key])
    }
    Pop-Location
}
exit $code
