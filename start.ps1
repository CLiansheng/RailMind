# PowerShell 错误停止执行并进入清理；原生命令的非零退出码不一定自动转成终止异常。
$ErrorActionPreference = "Stop"

# 脚本所在目录作为工作目录，保证 services 模块和相对资源能从项目根目录解析。
$Root = $PSScriptRoot
Set-Location $Root

# Conda安装目录：修改为conda info --base的实际输出
$CondaRoot = "C:\Users\admin\anaconda3"

$Conda = Join-Path $CondaRoot "Scripts\conda.exe"

# 检查Conda是否存在
if (!(Test-Path $Conda)) {
    throw "Conda路径错误，请修改CondaRoot"
}

# Electron 加载 dist 中的静态页面；这里只检查入口存在，不自动安装依赖或重新构建。
if (!(Test-Path "$Root\desktop\dist\index.html")) {
    throw "请先在desktop目录执行npm.cmd run build"
}

# 最多等待约 500ms 检查本机 TCP 连接；端口可连接不等于已验证服务身份或推理能力。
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

# 只记录本次创建的进程；启动前已占用目标端口的服务不加入退出清理列表。
$Processes = @()

try {

    Write-Host "===== Starting RailMind ====="

    # 端口未开放时，通过 conda run 直接使用 railmind 环境，无需当前终端先 conda activate。
    # Uvicorn 导入 services.model_server 模块并运行其中的 app，加载本地 Qwen 权重。
    if (!(Test-Port 8001)) {
        $Processes += Start-Process `
            -FilePath $Conda `
            -ArgumentList "run --no-capture-output -n railmind python -m uvicorn services.model_server:app --host 127.0.0.1 --port 8001" `
            -WorkingDirectory $Root `
            -PassThru
    }

    # 最多等待 5 分钟，每 2 秒检查端口；不会发送模型生成请求进行验证。
    Write-Host "Loading Qwen model..."

    $Deadline = (Get-Date).AddMinutes(5)

    while (!(Test-Port 8001)) {
        if ((Get-Date) -gt $Deadline) {
            throw "Qwen服务启动超时"
        }

        Start-Sleep -Seconds 2
    }

    # 模型端口可连接后，再启动业务服务；其 lifespan 初始化检索器、知识库等组件。
    if (!(Test-Port 8000)) {
        $Processes += Start-Process `
            -FilePath $Conda `
            -ArgumentList "run --no-capture-output -n railmind python -m uvicorn services.api_server:app --host 127.0.0.1 --port 8000" `
            -WorkingDirectory $Root `
            -PassThru
    }

    # 业务服务通过 /api/health 的 status 判断就绪，比单纯检测 8000 端口多一步检查。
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

    # npm 脚本 desktop 对应 electron .，启动 Electron 主进程并加载 dist/index.html。
    # 此调用等待桌面进程退出；只关闭聊天窗口若没有退出整个应用，未必触发下面清理。
    Write-Host "Starting desktop application..."

    Set-Location "$Root\desktop"

    npm.cmd run desktop
}
finally {

    # 正常退出或脚本发生错误时，强制结束本次创建的进程及子进程（/T /F）。
    # 不是优雅关闭，不能保证应用 lifespan 的清理逻辑一定执行。
    foreach ($Process in $Processes) {
        if (!$Process.HasExited) {
            taskkill.exe /PID $Process.Id /T /F
        }
    }
}
