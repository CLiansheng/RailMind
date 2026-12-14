const {
  contextBridge,
  ipcRenderer
} = require('electron')


// 向Vue前端暴露有限的桌面功能
contextBridge.exposeInMainWorld('railDesktop', {

  // 打开聊天窗口
  openChat() {
    return ipcRenderer.invoke('pet:open-chat')
  },

  // 调用本地Python后端
  request(apiPath, method, body) {

    return ipcRenderer.invoke(
      'railmind:request',
      apiPath,
      method,
      body
    )
  }
})