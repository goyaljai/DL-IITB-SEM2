# Forgetting study on the CPU (it only scores saved models), so it can run next to GPU training without GPU memory.
# QLoRA needs the GPU, so its forgetting runs are left to the main job. Log: results\cpu_forgetting.log
Set-Location $PSScriptRoot
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:OMP_NUM_THREADS = "6"
$env:MKL_NUM_THREADS = "6"
$env:FOR_DISABLE_CONSOLE_CTRL_HANDLER = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
cmd /c "`"$py`" -u train_full.py forgetting >> results\cpu_forgetting.log 2>&1"
