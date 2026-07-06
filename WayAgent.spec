# -*- mode: python ; coding: utf-8 -*-
import os
from PyInstaller.utils.hooks import collect_submodules

datas = []
binaries = []
hiddenimports = [
    'openai', 'openai._models', 'openai.types', 'openai.types.chat',
    'anthropic', 'anthropic.types',
    'langgraph', 'langgraph.graph', 'langgraph.graph.state', 'langgraph.config',
    'langgraph.channels', 'langgraph.pregel', 'langgraph.types',
    'langgraph_checkpoint',
    'yaml',
]
hiddenimports += collect_submodules('openai')
hiddenimports += collect_submodules('anthropic')


def filter_datas(datas_list):
    """过滤 egg-info / dist-info，避免签名失败。"""
    skip = ('.dist-info', '.egg-info', '.egg-link')
    return [
        (src, dst) for src, dst in datas_list
        if not any(os.path.basename(src.rstrip('/')).endswith(s) for s in skip)
    ]


datas = filter_datas(datas)

# 把 Agent 身份文件和 config.yaml 一起打包进 app
datas += [
    ('src/config.yaml', '.'),
    ('src/agent.md',    '.'),
    ('src/soul.md',     '.'),
    ('src/memory.md',   '.'),
    ('src/skills',      'skills'),
]

a = Analysis(
    ['src/gui_main.py'],
    pathex=['src'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'tkinter', 'matplotlib', 'numpy', 'scipy', 'pandas',
        'IPython', 'jupyter', 'notebook',
        'cv2', 'sklearn', 'tensorflow', 'torch',
        'PyQt6.QtQml', 'PyQt6.QtQuick', 'PyQt6.QtQuickWidgets',
        'PyQt6.QtQuick3D', 'PyQt6.QtMultimedia', 'PyQt6.QtMultimediaWidgets',
        'PyQt6.QtPdf', 'PyQt6.QtPdfWidgets', 'PyQt6.QtDesigner',
        'PyQt6.QtHelp', 'PyQt6.QtWebSockets', 'PyQt6.QtWebChannel',
        'PyQt6.QtBluetooth', 'PyQt6.QtNfc', 'PyQt6.QtSensors',
        'PyQt6.QtPositioning', 'PyQt6.QtRemoteObjects', 'PyQt6.QtTextToSpeech',
        'test', 'tests', 'unittest',
    ],
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='WayAgent',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='WayAgent.icns',
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='WayAgent',
)
app = BUNDLE(
    coll,
    name='WayAgent.app',
    icon='WayAgent.icns',
    bundle_identifier='com.wayagent.app',
    version='1.1.0',
    info_plist={
        'NSHighResolutionCapable': True,
        'NSRequiresAquaSystemAppearance': False,
        'CFBundleShortVersionString': '1.1.0',
        'CFBundleVersion': '1.1.0',
        'LSMinimumSystemVersion': '10.15.0',
        'NSHumanReadableCopyright': 'Copyright © 2024 WayAgent',
        'CFBundleDisplayName': 'Way Agent',
    },
)
