$ErrorActionPreference = "Stop"

# 项目根目录
$Root = $PSScriptRoot
Set-Location $Root

# Conda安装目录：修改为conda info --base的实际输出
$CondaRoot = "C:\Users\admin\anaconda3"

$Conda = Join-Path $CondaRoot "Scripts\conda.exe"

# 检查Conda是否存在
if (!(Test-Path $Conda)) {
    throw "Conda路径错误，请修改CondaRoot"
}

# 检查前端是否已经构建
if (!(Test-Path "$Root\desktop\dist\index.html")) {
    throw "请先在desktop目录执行npm.cmd run build"
}

# 检查端口是否可连接
function Test-Port($Port) {
    $Client = New-Object System.Net.Sockets.TcpClient

    try {
        $Task = $Client.ConnectAsync("127.0.0.1", $Port)
        return ($Task.Wait(500) -and $Client.Connected)
    }
    catch {
        return $false
    }
    finally {
        $Client.Dispose()
    }
}

# 保存由启动器创建的进程
$Processes = @()

try {

    Write-Host "===== Starting RailMind ====="

    # 启动Qwen模型服务
    if (!(Test-Port 8001)) {
        $Processes += Start-Process `
            -FilePath $Conda `
            -ArgumentList "run --no-capture-output -n railmind python -m uvicorn services.model_server:app --host 127.0.0.1 --port 8001" `
            -WorkingDirectory $Root `
            -PassThru
    }

    # 等待模型服务初始化
    Write-Host "Loading Qwen model..."

    $Deadline = (Get-Date).AddMinutes(5)

    while (!(Test-Port 8001)) {
        if ((Get-Date) -gt $Deadline) {
            throw "Qwen服务启动超时"
        }

        Start-Sleep -Seconds 2
    }

    # 启动RAG业务后端
    if (!(Test-Port 8000)) {
        $Processes += Start-Process `
            -FilePath $Conda `
            -ArgumentList "run --no-capture-output -n railmind python -m uvicorn services.api_server:app --host 127.0.0.1 --port 8000" `
            -WorkingDirectory $Root `
            -PassThru
    }

    # 等待RAG系统准备完成
    Write-Host "Loading RAG pipeline..."

    $Ready = $false
    $Deadline = (Get-Date).AddMinutes(5)

    while (!$Ready) {

        try {
            $Health = Invoke-RestMethod `
                -Uri "http://127.0.0.1:8000/api/health" `
                -TimeoutSec 3

            $Ready = $Health.status -eq "ready"
        }
        catch {
            $Ready = $false
        }

        if (!$Ready) {
            if ((Get-Date) -gt $Deadline) {
                throw "RAG服务启动超时"
            }

            Start-Sleep -Seconds 2
        }
    }

    # 启动桌面客户端
    Write-Host "Starting desktop application..."

    Set-Location "$Root\desktop"

    npm.cmd run desktop
}
finally {

    # 退出客户端后关闭本次启动的后端进程
    foreach ($Process in $Processes) {
        if (!$Process.HasExited) {
            taskkill.exe /PID $Process.Id /T /F
        }
    }
}