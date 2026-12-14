
const {
  app,
  BrowserWindow,
  ipcMain,
  screen,
  Menu
} = require('electron')

const path = require('node:path')
const { pathToFileURL } = require('node:url')


// 前端打包后的入口
const HTML_PATH = path.join(
  __dirname, '../dist/index.html'
)

const PAGE_URL = pathToFileURL(HTML_PATH).href

// Python业务后端地址
const API_BASE = 'http://127.0.0.1:8000'

let petWindow = null
let chatWindow = null
let quitting = false


// =========================
// 公共窗口安全配置
// =========================

function webPreferences() {
  return {
    preload: path.join(__dirname, 'preload.cjs'),
    nodeIntegration: false,
    contextIsolation: true,
    sandbox: true
  }
}


// 限制窗口打开外部网页
function protectWindow(win) {

  win.webContents.setWindowOpenHandler(() => ({
    action: 'deny'
  }))

  win.webContents.on('will-navigate', event => {
    event.preventDefault()
  })
}


// 检查IPC消息是否来自自己的窗口
function verifySender(event, win) {

  if (
    !win
    || win.isDestroyed()
    || event.sender !== win.webContents
    || !event.senderFrame
    || event.senderFrame !== event.sender.mainFrame
  ) {
    throw new Error('非法窗口请求')
  }

  const url = new URL(event.senderFrame.url)

  url.search = ''
  url.hash = ''

  if (url.href !== PAGE_URL) {
    throw new Error('非法页面来源')
  }
}


// =========================
// 创建桌面灵宠窗口
// =========================

function createPetWindow() {

  const { workArea } = screen.getPrimaryDisplay()

  const width = 220
  const height = 260

  petWindow = new BrowserWindow({

    width,
    height,

    // 默认位于桌面右下角
    x: workArea.x + workArea.width - width - 24,
    y: workArea.y + workArea.height - height - 24,

    // 透明、无边框、置顶
    transparent: true,
    frame: false,
    alwaysOnTop: true,
    backgroundColor: '#00000000',

    resizable: false,
    skipTaskbar: true,
    hasShadow: false,
    show: false,

    webPreferences: webPreferences()
  })

  protectWindow(petWindow)

  // 加载灵宠模式
  petWindow.loadFile(HTML_PATH, {
    query: { mode: 'pet' }
  })

  petWindow.once('ready-to-show', () => {
    petWindow.show()
  })

  // 右键菜单
  petWindow.webContents.on('context-menu', () => {

    const menu = Menu.buildFromTemplate([
      {
        label: '打开智能问答',
        click: showChatWindow
      },
      {
        type: 'separator'
      },
      {
        label: '退出 RailMind',
        click: () => app.quit()
      }
    ])

    menu.popup({ window: petWindow })
  })

  // 关闭灵宠时退出整个桌面程序
  petWindow.on('close', event => {
    if (!quitting) {
      event.preventDefault()
      app.quit()
    }
  })

  petWindow.on('closed', () => {
    petWindow = null
  })
}


// =========================
// 创建聊天窗口
// =========================

function createChatWindow() {

  chatWindow = new BrowserWindow({
    icon: path.join(__dirname, '../../RailMind.ico'),
    width: 650,
    height: 820,

    minWidth: 440,
    minHeight: 500,

    title: 'RailMind · 铁小智',

    backgroundColor: '#f5f8fc',
    autoHideMenuBar: true,

    show: false,

    webPreferences: webPreferences()
  })

  protectWindow(chatWindow)

  // 加载普通聊天模式
  chatWindow.loadFile(HTML_PATH)

  // 关闭时只隐藏，保留聊天状态
  chatWindow.on('close', event => {

    if (!quitting) {
      event.preventDefault()
      chatWindow.hide()
    }
  })

  chatWindow.on('closed', () => {
    chatWindow = null
  })
}


// 显示聊天窗口
function showChatWindow() {

  if (!chatWindow || chatWindow.isDestroyed()) {
    createChatWindow()
  }

  if (chatWindow.isMinimized()) {
    chatWindow.restore()
  }

  chatWindow.show()
  chatWindow.focus()
}


// =========================
// IPC窗口通信
// =========================

ipcMain.handle('pet:open-chat', event => {

  verifySender(event, petWindow)

  showChatWindow()
})


// =========================
// 后端API代理
// =========================

ipcMain.handle(
  'railmind:request',
  async (event, apiPath, method, body) => {

    verifySender(event, chatWindow)

    // 只允许访问指定的本地业务接口
    const allowed =
      (
        method === 'GET'
        && (
          apiPath === '/api/health'
          || /^\/api\/history\/[a-zA-Z0-9_-]{1,80}$/.test(apiPath)
        )
      )
      || (
        method === 'POST'
        && [
          '/api/chat',
          '/api/clear'
        ].includes(apiPath)
      )

    if (!allowed) {
      throw new Error('不允许访问该接口')
    }

    const options = {

      method,

      redirect: 'error',

      signal: AbortSignal.timeout(
        apiPath === '/api/chat'
          ? 180000
          : 10000
      )
    }

    // 构建POST请求
    if (method === 'POST') {

      options.headers = {
        'Content-Type': 'application/json'
      }

      options.body = JSON.stringify(body)
    }

    try {

      const response = await fetch(
        `${API_BASE}${apiPath}`,
        options
      )

      const data = await response.json()

      if (!response.ok) {

        return {
          ok: false,
          error:
            typeof data.detail === 'string'
              ? data.detail
              : `请求失败：${response.status}`
        }
      }

      return {
        ok: true,
        data
      }

    } catch (err) {

      return {
        ok: false,
        error: err.name === 'TimeoutError'
          ? '模型响应超时'
          : '无法连接RailMind后端服务'
      }
    }
  }
)


// =========================
// 应用生命周期
// =========================

app.whenReady().then(() => {

  createPetWindow()
  createChatWindow()
})

app.on('before-quit', () => {
  quitting = true
})

app.on('window-all-closed', () => {
  app.quit()
})
