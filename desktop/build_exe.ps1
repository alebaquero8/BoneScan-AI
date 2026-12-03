# Construye BoneScanAI.exe (Windows) a partir del codigo de esta carpeta.
# Requisitos: pip install -r requirements-desktop.txt
# Resultado: dist\BoneScanAI.exe, un solo archivo portable (~94 MB) que no necesita Python.
# BoneScanAI_onefile.spec incluye models/, ejemplos/ y el icono, y deja fuera el decodificador de
# video de OpenCV (~30 MB), que la app no usa.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
pyinstaller --noconfirm --clean BoneScanAI_onefile.spec
& "dist\BoneScanAI.exe" --selftest "dist\selftest.json" | Out-Null
Get-Content "dist\selftest.json"
