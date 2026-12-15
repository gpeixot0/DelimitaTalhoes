@echo off
REM Roda algo no ambiente do Delineate Anything.
REM
REM   run-delany.bat vendor\Delineate-Anything\delineate.py -b batch_jap.yaml
REM   run-delany.bat -c "import torch; print(torch.__version__)"
REM
REM Por que esta venv e construida sobre o Python do QGIS:
REM   O delineate.py usa `from osgeo import gdal` em 17 arquivos (82 chamadas). Nao
REM   existe wheel de GDAL no PyPI para Windows -- so codigo-fonte, que exigiria
REM   compilar o GDAL inteiro. O QGIS ja traz osgeo pronto, entao a venv e criada a
REM   partir do Python 3.12 dele com include-system-site-packages=true, e o torch e o
REM   ultralytics sao instalados por cima.
REM
REM Por que fica em C:\vdelany e nao dentro do projeto:
REM   o torch traz pastas de licenca aninhadas ate .../prometheus-cpp/3rdparty/
REM   civetweb/examples/rest/, e a partir de um caminho-base longo a instalacao estoura
REM   o limite de 260 caracteres do Windows (WinError 206).
REM
REM Por que PYTHONHOME e limpo abaixo:
REM   o o4w_env.bat do QGIS define PYTHONHOME apontando para o Python dele. Com essa
REM   variavel setada, o python.exe da venv ignora a venv e aborta na inicializacao
REM   ("no Python frame"). Limpar deixa o pyvenv.cfg resolver a base corretamente.

setlocal

if "%QGIS_ROOT%"=="" set "QGIS_ROOT=C:\Program Files\QGIS 3.40.15"
if "%DELANY_VENV%"=="" set "DELANY_VENV=C:\vdelany"

if not exist "%DELANY_VENV%\Scripts\python.exe" (
    echo [erro] Nao encontrei a venv em "%DELANY_VENV%".
    exit /b 1
)

call "%QGIS_ROOT%\bin\o4w_env.bat" >nul 2>&1
set PYTHONHOME=
set PYTHONPATH=
path %OSGEO4W_ROOT%\apps\qgis-ltr\bin;%PATH%

"%DELANY_VENV%\Scripts\python.exe" %*
exit /b %ERRORLEVEL%
