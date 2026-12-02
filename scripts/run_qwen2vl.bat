@echo off
REM Windows CMD wrapper. Activate the Python environment first, then:
REM   scripts\run_qwen2vl.bat --limit 5 --fresh
setlocal
set "ROOT=%~dp0.."
cd /d "%ROOT%"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%ROOT%\src"
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
if not defined QWEN2VL_CONFIG set "QWEN2VL_CONFIG=configs\qwen2vl.yaml"
python scripts\run_experiment.py --config "%QWEN2VL_CONFIG%" %*
