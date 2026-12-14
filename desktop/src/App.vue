
<script setup>
import {
  ref,
  computed,
  onMounted,
  onUnmounted,
  nextTick
} from 'vue'

import MarkdownIt from 'markdown-it'

import { railmind } from './api/railmind'
import DesktopPet from './components/DesktopPet.vue'
import SourceCard from './components/SourceCard.vue'


// Markdown渲染：禁用原始HTML和外部链接图片
const md = new MarkdownIt({
  html: false,
  breaks: true,
  linkify: false
}).disable(['image', 'link', 'autolink'])


// 当前会话ID
const sessionId =
  sessionStorage.getItem('railmind-session')
  || crypto.randomUUID()

sessionStorage.setItem(
  'railmind-session',
  sessionId
)


// 页面状态
const messages = ref([])
const input = ref('')
const loading = ref(false)
const clearing = ref(false)
const restoring = ref(false)
const online = ref(false)
const error = ref('')
const scrollArea = ref(null)

let healthTimer = null
let historyRestored = false
let checkingHealth = false


// 推荐问题
const suggestions = [
  '铁路旅客办理退票有哪些规定？',
  '铁路旅客运输安全检查有哪些规定？',
  '铁路设备质量安全如何进行监督管理？',
  '铁路技术标准如何制定和管理？'
]


// 是否允许发送
const canSend = computed(() => {
  return online.value
    && input.value.trim().length > 0
    && !loading.value
    && !clearing.value
    && !restoring.value
})


// 自动滚动到最新消息
async function scrollBottom() {
  await nextTick()

  if (scrollArea.value) {
    scrollArea.value.scrollTop =
      scrollArea.value.scrollHeight
  }
}


// 恢复后端历史对话
async function restoreHistory() {
  restoring.value = true

  try {
    const result = await railmind.history(sessionId)

    messages.value = (result.messages || [])
      .filter(item =>
        ['user', 'assistant'].includes(item.role)
      )
      .map(item => ({
        role: item.role,
        content: item.content,
        detail: null
      }))

    historyRestored = true
    await scrollBottom()

  } catch (err) {
    error.value = '历史对话加载失败'
  } finally {
    restoring.value = false
  }
}


// 定期检查后端状态
async function checkHealth() {

  if (checkingHealth) return

  checkingHealth = true

  try {
    const result = await railmind.health()

    online.value = result.status === 'ready'

    // 首次连接成功后恢复历史
    if (
      online.value
      && !historyRestored
      && !loading.value
      && !clearing.value
    ) {
      await restoreHistory()
    }

  } catch {
    online.value = false
  } finally {
    checkingHealth = false
  }
}


// 发送消息
async function send() {

  if (!canSend.value) return

  const query = input.value.trim()

  input.value = ''
  error.value = ''

  // 立即显示用户问题
  messages.value.push({
    role: 'user',
    content: query
  })

  loading.value = true

  await scrollBottom()

  try {

    // 调用真实RAG后端
    const result = await railmind.chat(
      query,
      sessionId
    )

    // 保存回答及完整算法信息
    messages.value.push({
      role: 'assistant',
      content: result.answer || '未返回回答',
      detail: result
    })

  } catch (err) {

    // 请求失败时显示错误，不伪造回答
    error.value =
      err.name === 'TimeoutError'
        ? '模型响应超时，请检查后端'
        : err.message || '后端请求失败'

    // 恢复输入，方便重新编辑
    input.value = query

  } finally {

    loading.value = false

    await scrollBottom()
  }
}


// 点击推荐问题
function useSuggestion(question) {
  input.value = question

  if (canSend.value) {
    send()
  }
}


// 处理Enter发送，兼容中文输入法
function handleKeydown(event) {
  if (
    event.key === 'Enter'
    && !event.shiftKey
    && !event.isComposing
  ) {
    event.preventDefault()
    send()
  }
}


// 清空会话
async function clearChat() {

  if (
    loading.value
    || clearing.value
    || restoring.value
  ) return

  clearing.value = true

  try {
    await railmind.clear(sessionId)

    messages.value = []
    input.value = ''
    error.value = ''

  } catch (err) {
    error.value = err.message
  } finally {
    clearing.value = false
  }
}


// 安全渲染Markdown
function renderMarkdown(content) {
  return md.render(String(content || ''))
}


// 格式化耗时
function formatTime(value) {
  if (value === null || value === undefined) {
    return '—'
  }

  const seconds = Number(value)

  return Number.isFinite(seconds)
    ? seconds.toFixed(2) + 's'
    : '—'
}


// 页面启动与销毁
onMounted(() => {
  checkHealth()

  healthTimer = setInterval(
    checkHealth,
    5000
  )
})

onUnmounted(() => {
  clearInterval(healthTimer)
})
</script>


<template>

  <main class="app-shell">

    <!-- 顶部标题栏 -->
    <header class="header">

      <div class="brand">

        <div class="brand-logo">RM</div>

        <div>
          <h1>RailMind</h1>
          <p>铁小智 · 铁路智能知识助手</p>
        </div>

      </div>

      <div class="header-actions">

        <div class="status"
          :class="{ online }">

          <span class="status-dot"></span>

          {{ online ? '服务可用' : '服务离线' }}

        </div>

        <button
          class="clear-button"
          :disabled="!online || loading || clearing || restoring"
          @click="clearChat"
        >
          清空对话
        </button>

      </div>

    </header>


    <!-- 技术标识 -->
    <div class="tech-bar">

      <span>LOCAL AI</span>
      <span>Qwen 1.5B</span>
      <span>Hybrid RAG</span>
      <span>知识溯源</span>

    </div>


    <!-- 聊天区域 -->
    <section ref="scrollArea" class="chat-area">

      <!-- 欢迎页 -->
      <div
        v-if="messages.length === 0"
        class="welcome"
      >

        <DesktopPet :thinking="loading" />

        <h2>你好，我是铁小智</h2>

        <p>
          基于本地大模型与铁路知识库，
          为你提供有参考依据的铁路知识问答。
        </p>

        <div class="suggestions">

          <button
            v-for="question in suggestions"
            :key="question"
            @click="useSuggestion(question)"
          >
            <span>{{ question }}</span>
            <span>→</span>
          </button>

        </div>

      </div>


      <!-- 历史聊天消息 -->
      <article
        v-for="(message, index) in messages"
        :key="index"
        class="message-row"
        :class="message.role"
      >

        <div
          v-if="message.role === 'assistant'"
          class="avatar"
        >
          RM
        </div>

        <div class="message-bubble">

          <!-- 用户问题 -->
          <div v-if="message.role === 'user'">
            {{ message.content }}
          </div>

          <!-- Markdown模型回答 -->
          <div
            v-else
            class="markdown"
            v-html="renderMarkdown(message.content)"
          ></div>


          <!-- RAG算法信息 -->
          <div
            v-if="message.detail"
            class="answer-details"
          >

            <!-- 引用及回答警告 -->
            <div
              v-if="message.detail.warnings?.length"
              class="warning"
            >
              <div
                v-for="(warning, i) in message.detail.warnings"
                :key="i"
              >
                {{ warning }}
              </div>
            </div>


            <!-- 运行指标 -->
            <div class="metrics">

              <div>
                <small>输入 Token</small>
                <strong>
                  {{ message.detail.input_tokens ?? '—' }}
                </strong>
              </div>

              <div>
                <small>参考资料</small>
                <strong>
                  {{ message.detail.sources?.length ?? 0 }}
                </strong>
              </div>

              <div>
                <small>处理耗时</small>
                <strong>
                  {{ formatTime(message.detail.elapsed_seconds) }}
                </strong>
              </div>

            </div>


            <!-- 检索原文 -->
            <div
              v-if="message.detail.sources?.length"
              class="sources"
            >

              <h4>提供给模型的参考资料</h4>

              <SourceCard
                v-for="(source, i) in message.detail.sources"
                :key="i"
                :source="source"
                :index="i"
              />

            </div>


            <!-- 可展开算法面板 -->
            <details class="retrieval-panel">

              <summary>查看 RAG 算法详情</summary>

              <div class="retrieval-content">

                <small>原始查询</small>
                <p>{{ message.detail.query }}</p>

                <small>检索查询</small>
                <p>
                  {{ message.detail.rewritten_query
                    || message.detail.query }}
                </p>

                <small>模型引用编号检查</small>
                <p>
                  {{
                    message.detail.invalid_citations?.length
                      ? '无效编号：'
                        + message.detail.invalid_citations.join(', ')
                      : '未发现无效引用编号'
                  }}
                </p>

                <small>生成 Token</small>
                <p>
                  {{
                    message.detail.usage?.completion_tokens
                    ?? message.detail.usage?.output_tokens
                    ?? '—'
                  }}
                </p>

                <small>生成结束原因</small>
                <p>
                  {{ message.detail.finish_reason || '—' }}
                </p>

              </div>

            </details>

          </div>

        </div>

      </article>


      <!-- 模型思考状态 -->
      <div v-if="loading" class="thinking-row">

        <DesktopPet
          class="small-pet"
          :thinking="true"
        />

        <div>
          <strong>铁小智正在思考</strong>
          <p>正在检索资料并生成回答...</p>
        </div>

        <div class="loading-dots">
          <span></span>
          <span></span>
          <span></span>
        </div>

      </div>


      <!-- 异常提示 -->
      <div v-if="error" class="error-message">
        {{ error }}
      </div>

    </section>


    <!-- 底部输入区域 -->
    <footer class="composer">

      <div v-if="!online" class="offline-tip">
        请先启动 8000 与 8001 端口的后端服务
      </div>

      <div class="input-box">

        <textarea
          v-model="input"
          placeholder="请输入你想了解的铁路知识..."
          rows="2"
          maxlength="2000"
          @keydown="handleKeydown"
        ></textarea>

        <button
          class="send-button"
          :disabled="!canSend"
          @click="send"
        >
          {{ loading ? '思考中' : '发送 ↑' }}
        </button>

      </div>

      <p class="footer-note">
        Enter 发送 · Shift + Enter 换行
        · AI 回答仅供学习参考
      </p>

    </footer>

  </main>

</template>
