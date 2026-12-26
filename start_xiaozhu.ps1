param([switch]$CheckOnly)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (Test-Path -LiteralPath $venvPython) {
    $python = $venvPython
} else {
    $pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        Write-Host "[ERROR] Python was not found." -ForegroundColor Red
        Write-Host "Install Python 3.11 or 3.12, then try again."
        exit 1
    }
    $python = $pythonCommand.Source
}

Write-Host "[Xiaozhu] Checking Python dependencies..."
& $python -c "import fastapi,uvicorn,httpx,dotenv,pypdf,docx,multipart,sklearn,langchain_core,langchain_openai"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Required Python packages are missing." -ForegroundColor Red
    Write-Host "Run: python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt"
    exit 1
}

$url = "http://127.0.0.1:8010"
try {
    $health = Invoke-RestMethod "$url/api/health" -TimeoutSec 2
    if ($health.version -eq "1.2.1") {
        Write-Host "[Xiaozhu] v1.2.1 is already running. Opening browser..."
        Start-Process $url
        exit 0
    }
} catch {
    # No compatible service is currently responding.
}

$listener = Get-NetTCPConnection -LocalPort 8010 -State Listen -ErrorAction SilentlyContinue
if ($listener) {
    Write-Host "[ERROR] Port 8010 is occupied by an old or unrelated process." -ForegroundColor Red
    Write-Host "Close the old Xiaozhu window, then run this launcher again."
    exit 2
}

if ($CheckOnly) {
    Write-Host "[Xiaozhu] Launcher check passed. Port 8010 is available."
    exit 0
}

Write-Host "[Xiaozhu] Starting $url"
Write-Host "Keep this window open while using Xiaozhu."
$server = Start-Process -FilePath $python -ArgumentList @("-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8010") -WorkingDirectory $projectRoot -NoNewWindow -PassThru

$ready = $false
foreach ($attempt in 1..60) {
    if ($server.HasExited) {
        Write-Host "[ERROR] The backend stopped during startup." -ForegroundColor Red
        exit $server.ExitCode
    }
    try {
        $health = Invoke-RestMethod "$url/api/health" -TimeoutSec 1
        if ($health.version -eq "1.2.1") {
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

if (-not $ready) {
    Write-Host "[ERROR] Startup timed out. Check the messages above." -ForegroundColor Red
    if (-not $server.HasExited) { Stop-Process -Id $server.Id }
    exit 3
}

Start-Process $url
Wait-Process -Id $server.Id
