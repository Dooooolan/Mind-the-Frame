# Windows PowerShell wrapper for the Qwen2-VL benchmark.
# Activate the Python environment first, then:
#   .\scripts\run_qwen2vl.ps1 --limit 5 --fresh
param([Parameter(ValueFromRemainingArguments = $true)] [string[]]$Rest = @())
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = Join-Path $Root "src"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$Config = if ($env:QWEN2VL_CONFIG) { $env:QWEN2VL_CONFIG } else { "configs/qwen2vl.yaml" }
python scripts/run_experiment.py --config $Config @Rest
