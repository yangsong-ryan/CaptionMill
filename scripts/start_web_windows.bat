@echo off
chcp 65001 >nul
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
  echo 尚未找到 CaptionMill 的 Python 环境。
  echo 请先按照 README.md 中的 Windows 安装说明完成初始化。
  pause
  exit /b 1
)

echo 正在启动 CaptionMill 本地批量视频 OCR 前台……
".venv\Scripts\python.exe" -m captionmill web

if errorlevel 1 (
  echo CaptionMill 启动失败，请查看上方错误信息。
  pause
)
