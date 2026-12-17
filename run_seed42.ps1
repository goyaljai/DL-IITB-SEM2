# Full seed-42 job: setup notebooks, training, then notebook 6. Log: results\seed42_job.log
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\mdlte\venvs\dl-iitb\Scripts\python.exe"
$jup = "C:\Users\mdlte\venvs\dl-iitb\Scripts\jupyter.exe"
New-Item -ItemType Directory -Force results | Out-Null
$log = "results\seed42_job.log"

function Log($msg) { cmd /c "echo $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg>> $log" }

function RunNotebook($nb) {
    Log "START notebook $nb"
    cmd /c "`"$jup`" nbconvert --to notebook --execute --inplace --allow-errors --ExecutePreprocessor.kernel_name=dl-iitb --ExecutePreprocessor.timeout=-1 $nb >> results\nbconvert.log 2>&1"
    $errors = & $py -c "import json,sys; nb=json.load(open(sys.argv[1],encoding='utf-8')); print(sum(o.get('output_type')=='error' for c in nb['cells'] if c['cell_type']=='code' for o in c.get('outputs',[])))" $nb
    Log "END notebook $nb - cells with errors: $errors"
}

Log "JOB START"
RunNotebook "2_methods.ipynb"
RunNotebook "3_simplexlora.ipynb"
Log "START training"
cmd /c "`"$py`" -u train_seed42.py >> $log 2>&1"
Log "END training"
RunNotebook "6_try_finetuned_models.ipynb"
Log "JOB DONE"
