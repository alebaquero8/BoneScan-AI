# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_submodules

datas = [('models', 'models'), ('ejemplos', 'ejemplos'), ('bonescan.ico', '.')]
hiddenimports = []
datas += collect_data_files('pydicom')
hiddenimports += collect_submodules('pydicom')


a = Analysis(
    ['BoneScanAI.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'torchvision', 'ultralytics', 'gradio', 'matplotlib', 'pandas', 'scipy', 'sklearn', 'IPython', 'polars', 'onnx', 'sympy'],
    noarchive=False,
    optimize=0,
)
a.binaries = [b for b in a.binaries if "opencv_videoio_ffmpeg" not in b[0]]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='BoneScanAI',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['bonescan.ico'],
)
