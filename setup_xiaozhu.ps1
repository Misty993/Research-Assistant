$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

$launcher = Get-Command py.exe -ErrorAction SilentlyContinue
$python = $null
$pythonArgs = @()
if ($launcher) {
    & $launcher.Source -3.12 -c "import sys; print(sys.version)" *> $null
    if ($LASTEXITCODE -eq 0) {
        $python = $launcher.Source
        $pythonArgs = @("-3.12")
    }
}
if (-not $python) {
    $command = Get-Command python.exe -ErrorAction SilentlyContinue
    if (-not $command) {
        Write-Host "[ERROR] Python was not found. Install Python 3.12 first." -ForegroundColor Red
        exit 1
    }
    $python = $command.Source
}

$version = & $python @pythonArgs -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($LASTEXITCODE -ne 0) { exit 1 }
if ($version -notin @("3.11", "3.12")) {
    Write-Host "[WARNING] Python $version detected. Python 3.12 is recommended." -ForegroundColor Yellow
}

$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    Write-Host "[Xiaozhu] Creating isolated Python environment..."
    & $python @pythonArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

Write-Host "[Xiaozhu] Installing dependencies from the Tsinghua mirror..."
& $venvPython -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
if ($LASTEXITCODE -ne 0) { exit 1 }
& $venvPython -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if ($LASTEXITCODE -ne 0) { exit 1 }

$envPath = Join-Path $projectRoot ".env"
if (-not (Test-Path -LiteralPath $envPath)) {
    Copy-Item -LiteralPath (Join-Path $projectRoot ".env.example") -Destination $envPath
}

Write-Host "[Xiaozhu] Setup complete." -ForegroundColor Green
Write-Host "Edit .env and fill in DEEPSEEK_API_KEY, then double-click run Xiaozhu."
