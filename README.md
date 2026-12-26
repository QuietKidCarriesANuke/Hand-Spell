# HANDSPELL

A webcam hand-tracking drawing and visual-effects app.

## Requirements
- Windows 10/11
- Python 3.12 recommended
- A webcam

## Setup (PowerShell)
```powershell
uv venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
uv run main.py
```

If you do not use `uv`, create and activate a Python 3.12 virtual environment,
install the packages in `requirements.txt`, then run `python main.py`.

The `hand_landmarker.task` model must stay beside `main.py`.

## Virtual camera
HANDSPELL can send its output to video-call apps through `pyvirtualcam`.
This requires a compatible virtual-camera driver (for example, OBS Virtual
Camera). If that is unavailable, the normal HANDSPELL preview still works.

## Controls
- `M`: toggle mirrored preview
- `C`: clear
- `Q`: quit
- Both fists: cycle modes

The project ZIP intentionally excludes `.venv`, `.git`, Python bytecode,
backups, and temporary patch scripts. Install dependencies on the target PC.
