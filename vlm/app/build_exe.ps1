# Builds dist\DroneAsk\DroneAsk.exe (a folder you can zip and share). Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File vlm\app\build_exe.ps1 -Model path\to\merged\model
param([Parameter(Mandatory = $true)][string]$Model)
if (-not (Test-Path "$Model\config.json")) { throw "No merged model in $Model. Run: python vlm/train_vlm.py merge --out ckpt --merged model" }
python -m pip install -q pyinstaller customtkinter transformers pillow torch
python -m PyInstaller --noconfirm --windowed --name DroneAsk --paths vlm `
  --collect-all customtkinter --collect-all transformers --collect-submodules torch `
  --hidden-import train_vlm vlm\app\drone_chat.py
# the model sits next to the exe (not inside it) so it can be replaced without rebuilding
Copy-Item -Recurse -Force $Model dist\DroneAsk\model
Write-Host "Done: dist\DroneAsk\DroneAsk.exe  (zip the whole dist\DroneAsk folder to share it)"
