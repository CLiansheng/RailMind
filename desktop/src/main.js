import { createApp } from 'vue'

import App from './App.vue'
import PetWindow from './components/PetWindow.vue'

import './style.css'


// 读取当前窗口模式
const params = new URLSearchParams(
  window.location.search
)

const isPet = params.get('mode') === 'pet'


// 灵宠模式使用透明背景
if (isPet) {

  document.documentElement.classList.add(
    'pet-mode'
  )

  createApp(PetWindow).mount('#app')

} else {

  // 普通聊天模式
  createApp(App).mount('#app')
}