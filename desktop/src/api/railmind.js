
const BASE_URL = 'http://127.0.0.1:8000'


// 统一HTTP请求
async function request(
  path,
  method = 'GET',
  body = null
) {

  // Electron桌面模式
  if (window.railDesktop) {

    const result = await window.railDesktop.request(
      path,
      method,
      body
    )

    if (!result.ok) {
      throw new Error(result.error)
    }

    return result.data
  }


  // 浏览器开发模式
  const options = {

    method,

    signal: AbortSignal.timeout(
      path === '/api/chat'
        ? 180000
        : 10000
    )
  }

  if (body !== null) {

    options.headers = {
      'Content-Type': 'application/json'
    }

    options.body = JSON.stringify(body)
  }

  const response = await fetch(
    `${BASE_URL}${path}`,
    options
  )

  const data = await response.json()

  if (!response.ok) {

    throw new Error(
      typeof data.detail === 'string'
        ? data.detail
        : `请求失败：${response.status}`
    )
  }

  return data
}


// 对外提供统一业务接口
export const railmind = {

  health() {
    return request('/api/health')
  },

  chat(query, sessionId) {

    return request('/api/chat', 'POST', {
      query,
      session_id: sessionId,
      use_rewrite: true
    })
  },

  history(sessionId) {

    return request(
      `/api/history/${encodeURIComponent(sessionId)}`
    )
  },

  clear(sessionId) {

    return request('/api/clear', 'POST', {
      session_id: sessionId
    })
  }
}
