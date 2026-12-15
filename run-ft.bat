@echo off
REM Roda os scripts de fine-tuning (src\finetune\) na venv que tem torch + ultralytics.
REM
REM   run-ft.bat src\finetune\preparar_dataset.py configs\finetune\dataset_jap.yaml
REM   run-ft.bat src\finetune\treinar.py data\interim\finetune\jap_t1024\dataset.yaml
REM   run-ft.bat src\finetune\inferir.py ortofoto.tif --pesos runs\finetune\...\best.pt
REM
REM A venv precisa de torch 2.6.0 + CUDA 12.4 (a versao que o
REM Delineate Anything pede), rasterio, geopandas e, instalado para isto,
REM ultralytics==8.3.148 (a mesma do requirements.txt do Delineate Anything).
REM Diferente do run-delany.bat, nao precisa do GDAL do QGIS: aqui so se usa rasterio.
REM Para usar outra venv, defina FT_VENV.

setlocal

if "%FT_VENV%"=="" set "FT_VENV=venv"

if not exist "%FT_VENV%\Scripts\python.exe" (
    echo [erro] Nao encontrei a venv em "%FT_VENV%".
    exit /b 1
)

"%FT_VENV%\Scripts\python.exe" %*
exit /b %ERRORLEVEL%
