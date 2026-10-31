# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for Just Notes.app (adapted from Just Talk's justtalk.spec).

Models are not bundled: the app reads them from ~/Library/Application Support/JustNotes, then JustTalk.
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

block_cipher = None
project_root = Path.cwd()
app_icon = str(project_root / "build" / "AppIcon.icns")

datas = [
    (str(project_root / "just_notes" / "app" / "assets"), "just_notes/app/assets"),
    (str(project_root / "just_notes" / "notes" / "apple_fm.swift"), "just_notes/notes"),
    (str(project_root / "just_notes" / "audio" / "call_audio.swift"), "just_notes/audio"),
]
datas += collect_data_files("faster_whisper")  # English when Apple speech isn't allowed

hidden_imports = [
    "PySide6.QtSvg",
    "PySide6.QtMultimedia",
    "sounddevice",
    "onnxruntime",
    "scipy",
    "scipy.signal",
    "ctranslate2",
    "faster_whisper",
    "llama_cpp",
    "objc",
    "Foundation",
    "AppKit",
    "AVFoundation",
    "Speech",
]
binaries = collect_dynamic_libs("llama_cpp")  # llama.cpp loads these with ctypes
bin_dir = project_root / "build" / "bin"
if (bin_dir / "apple_fm").exists():
    binaries.append((str(bin_dir / "apple_fm"), "bin"))
if (bin_dir / "call_audio").exists():
    binaries.append((str(bin_dir / "call_audio"), "bin"))

a = Analysis(
    [str(project_root / "packaging" / "launch.py")],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "notebook", "pandas", "pytest", "PySide6.QtWebEngineCore",
              "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.Qt3DCore", "PySide6.QtQuick3D"],
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="JustNotes",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=str(project_root / "packaging" / "mac" / "entitlements.plist"),
    icon=app_icon,
)

coll = COLLECT(exe, a.binaries, a.zipfiles, a.datas, strip=False, upx=False, upx_exclude=[], name="JustNotes")

app = BUNDLE(
    coll,
    name="Just Notes.app",
    icon=app_icon,
    bundle_identifier="com.justnotes.desktop",
    info_plist=str(project_root / "packaging" / "mac" / "Info.plist"),
)
