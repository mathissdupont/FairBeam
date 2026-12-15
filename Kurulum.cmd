@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo Python 3.12 kurulumu gerekiyor.
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Kurulum tamamlanamadi. Yukaridaki hata mesajini kontrol edin.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import torch, sklearn, tkinter; print('PyTorch', torch.__version__)"
if errorlevel 1 (
  echo Python bilesenleri yuklenemedi. WinError 126 icin Microsoft Visual C++ x64 paketini kurun.
  echo https://aka.ms/vs/17/release/vc_redist.x64.exe
  pause
  exit /b 1
)
echo Kurulum tamamlandi. PF_SUS Paneli Ac.cmd dosyasina cift tiklayin.
pause
