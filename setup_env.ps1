# E 盘环境配置脚本（解决 C 盘空间不足）
# 用法: .\setup_env.ps1

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPath = "E:\Ax\深度学习实验2_env"
$PipCache = "E:\Ax\pip_cache"
$HfCache = "E:\Ax\huggingface_cache"

New-Item -ItemType Directory -Force -Path $PipCache, $HfCache | Out-Null

if (-not (Test-Path "$VenvPath\Scripts\python.exe")) {
    Write-Host "创建虚拟环境: $VenvPath"
    python -m venv $VenvPath
}

$env:PIP_CACHE_DIR = $PipCache
$env:HF_HOME = $HfCache
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

$Python = "$VenvPath\Scripts\python.exe"
$Pip = "$VenvPath\Scripts\pip.exe"

Write-Host "安装 PyTorch (CUDA 12.4) 到 E 盘虚拟环境..."
& $Pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

Write-Host "安装项目依赖..."
& $Pip install -r "$ProjectRoot\requirements.txt"

Write-Host "验证 GPU..."
& $Python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

Write-Host "环境配置完成。"
Write-Host "激活命令: E:\Ax\深度学习实验2_env\Scripts\Activate.ps1"
