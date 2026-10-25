@echo off
setlocal
if not exist logs mkdir logs
for %%D in (2 30 60) do (
  echo ==== horizon %%D min ====
  time /t
  set EXTRUSION_CONFIG=config_dt%%D.yaml
  set STEP=prepare
  .venv\Scripts\python.exe src\cli.py prepare > logs\dt%%D_prepare.txt 2>&1
  if errorlevel 1 goto fail
  set STEP=baselines
  .venv\Scripts\python.exe src\cli.py baselines > logs\dt%%D_baselines.txt 2>&1
  if errorlevel 1 goto fail
  set STEP=baselines_prob
  .venv\Scripts\python.exe src\baselines_prob.py > logs\dt%%D_prob.txt 2>&1
  if errorlevel 1 goto fail
  copy /Y artifacts\dt10\ngb_best.json artifacts\dt%%D\ngb_best.json > nul
  set STEP=ngb_final
  .venv\Scripts\python.exe src\ngb_final.py --seeds 5 > logs\dt%%D_final.txt 2>&1
  if errorlevel 1 goto fail
  echo horizon %%D done
  time /t
)
set EXTRUSION_CONFIG=
.venv\Scripts\python.exe src\sweep_table.py
echo ALL DONE
goto :eof
:fail
echo FAILED at step %STEP%. Read the newest file in the logs folder.