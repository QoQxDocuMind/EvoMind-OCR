# Launch the pre-provisioned Windows GPU environment on loopback only.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Root)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath $Root).Path
$project = Join-Path $Root 'environment'
$venv = Join-Path $project '.venv'
$nv = Join-Path $venv 'Lib\site-packages\nvidia'
$settings = @{
    UV_PROJECT_ENVIRONMENT = $venv
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = 'True'
    HF_HUB_OFFLINE = '1'
    PADDLE_PDX_CACHE_HOME = "$Root\cache"
    CUDA_CACHE_PATH = "$Root\cache\cuda"
    HF_HOME = "$Root\cache\huggingface"
    MODELSCOPE_CACHE = "$Root\cache\modelscope"
    CUDA_VISIBLE_DEVICES = '0'
    EVOMIND_OCR_API_KEY = $null
    SSLKEYLOGFILE = $null
    Path = "$nv\cublas\bin;$nv\cuda_runtime\bin;$nv\cudnn\bin;$env:Path"
}
$previous = @{}
Push-Location -LiteralPath (Join-Path $PSScriptRoot '..')
try {
    foreach ($name in $settings.Keys) {
        $previous[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name, $settings[$name])
    }
    uv run --offline --no-env-file --no-sync --project $project python -m services.paddle.https_service --root $Root --host 127.0.0.1 --port 9443
    if ($LASTEXITCODE -ne 0) { throw "OCR service exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name])
    }
}
