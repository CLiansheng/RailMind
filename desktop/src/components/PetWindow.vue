
<script setup>
import { ref } from 'vue'

import DesktopPet from './DesktopPet.vue'


const hovered = ref(false)


// 点击灵宠，打开聊天窗口
async function openChat() {

  if (window.railDesktop) {
    await window.railDesktop.openChat()
  }
}
</script>

<template>

  <main
    class="pet-window"
    @mouseenter="hovered = true"
    @mouseleave="hovered = false"
  >

    <!-- 拖动窗口的区域 -->
    <div class="drag-handle">
      <span></span>
      <span></span>
      <span></span>
    </div>


    <!-- 对话气泡 -->
    <div
      class="speech"
      :class="{ active: hovered }"
    >
      {{
        hovered
          ? '点击我，开始铁路知识问答'
          : '你好，我是铁小智！'
      }}
    </div>


    <!-- 复用机器人组件 -->
    <button
      class="pet-button"
      title="打开RailMind智能问答"
      @click="openChat"
    >
      <DesktopPet />
    </button>


    <!-- 品牌标识 -->
    <div class="pet-name">
      RailMind
    </div>

  </main>

</template>

<style scoped>

.pet-window {
  width: 220px;
  height: 260px;

  display: flex;
  flex-direction: column;
  align-items: center;

  background: transparent;
  user-select: none;
  overflow: hidden;
}


/* Electron窗口拖动区域 */
.drag-handle {
  width: 55px;
  height: 20px;

  display: flex;
  align-items: center;
  justify-content: center;
  gap: 4px;

  -webkit-app-region: drag;
  app-region: drag;

  cursor: move;
}

.drag-handle span {
  width: 4px;
  height: 4px;
  border-radius: 50%;
  background: #7b9fc6;
}


/* 机器人说话气泡 */
.speech {
  position: relative;

  padding: 9px 12px;
  margin-top: 3px;

  background: #f8fbff;
  border: 1px solid #b6d3f7;
  border-radius: 12px;

  color: #325d8d;
  font-size: 11px;
  white-space: nowrap;

  box-shadow: 0 3px 12px #18395d20;
  transition: 0.2s;
}

.speech::after {
  content: '';

  position: absolute;
  bottom: -5px;
  left: calc(50% - 5px);

  width: 10px;
  height: 10px;

  background: #f8fbff;

  border-right: 1px solid #b6d3f7;
  border-bottom: 1px solid #b6d3f7;

  transform: rotate(45deg);
}

.speech.active {
  color: #1d4ed8;
  border-color: #60a5fa;
}


/* 灵宠点击区域 */
.pet-button {
  border: none;
  padding: 0;
  margin-top: 8px;

  background: transparent;
  cursor: pointer;

  -webkit-app-region: no-drag;
  app-region: no-drag;

  transition: transform 0.2s;
}

.pet-button:hover {
  transform: scale(1.05);
}

.pet-button:active {
  transform: scale(0.96);
}


.pet-name {
  margin-top: 2px;

  font-size: 12px;
  font-weight: 700;

  color: #ffffff;
  letter-spacing: 1.5px;

  text-shadow: 0 1px 5px #173b68;

  pointer-events: none;
}

</style>
