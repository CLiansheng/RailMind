
<script setup>
// 接收机器人当前工作状态
defineProps({
  thinking: {
    type: Boolean,
    default: false
  }
})
</script>

<template>
  <div class="pet" :class="{ thinking }">

    <svg viewBox="0 0 220 200">

      <!-- 地面阴影 -->
      <ellipse
        cx="110" cy="184" rx="57" ry="8"
        fill="#6e9bd4" opacity=".22"
      />

      <g class="pet-body">

        <!-- 身体 -->
        <rect
          x="69" y="123" width="82" height="52"
          rx="23" fill="#dbeafe"
          stroke="#8ab6ed" stroke-width="2"
        />

        <!-- 胸口标识 -->
        <rect
          x="88" y="140" width="44" height="23"
          rx="8" fill="#2563eb"
        />

        <text
          x="110" y="156"
          fill="white"
          font-size="12"
          font-weight="bold"
          text-anchor="middle"
        >RM</text>

        <!-- 手臂与脚 -->
        <rect x="49" y="130" width="18"
          height="35" rx="9" fill="#60a5fa" />

        <rect x="153" y="130" width="18"
          height="35" rx="9" fill="#60a5fa" />

        <rect x="80" y="169" width="24"
          height="12" rx="6" fill="#2563eb" />

        <rect x="116" y="169" width="24"
          height="12" rx="6" fill="#2563eb" />

        <!-- 天线 -->
        <path d="M110 35V19"
          stroke="#2563eb" stroke-width="4"
          stroke-linecap="round" />

        <circle class="antenna"
          cx="110" cy="15" r="7"
          fill="#22d3ee" />

        <!-- 耳部 -->
        <rect x="33" y="69" width="15"
          height="38" rx="7" fill="#60a5fa" />

        <rect x="172" y="69" width="15"
          height="38" rx="7" fill="#60a5fa" />

        <!-- 头部 -->
        <rect x="43" y="35" width="134"
          height="99" rx="36"
          fill="#f8fafc" stroke="#93c5fd"
          stroke-width="2" />

        <!-- 面部屏幕 -->
        <rect x="55" y="52" width="110"
          height="66" rx="24" fill="#142b46" />

        <!-- 眼睛 -->
        <g class="eyes" fill="#67e8f9">
          <rect x="76" y="74"
            width="13" height="23" rx="6" />

          <rect x="131" y="74"
            width="13" height="23" rx="6" />
        </g>

        <!-- 普通状态微笑 -->
        <path
          v-if="!thinking"
          d="M101 99Q110 109 119 99"
          stroke="#67e8f9"
          stroke-width="3"
          stroke-linecap="round"
          fill="none"
        />

        <!-- 思考状态 -->
        <g v-else fill="#67e8f9">
          <circle cx="101" cy="103" r="2" />
          <circle cx="110" cy="103" r="2" />
          <circle cx="119" cy="103" r="2" />
        </g>

      </g>

    </svg>

  </div>
</template>

<style scoped>
.pet {
  width: 180px;
  user-select: none;
}

.pet svg {
  display: block;
  width: 100%;
  overflow: visible;
}

/* 身体悬浮动画 */
.pet-body {
  animation: float 3s ease-in-out infinite;
}

@keyframes float {
  0%, 100% {
    transform: translateY(0);
  }
  50% {
    transform: translateY(-6px);
  }
}

/* 眨眼动画 */
.eyes {
  transform-box: fill-box;
  transform-origin: center;
  animation: blink 5s infinite;
}

@keyframes blink {
  0%, 44%, 48%, 100% {
    transform: scaleY(1);
  }
  46% {
    transform: scaleY(0.12);
  }
}

/* 思考时加快天线闪烁 */
.thinking .antenna {
  animation: pulse 0.7s infinite alternate;
}

.thinking .pet-body {
  animation-duration: 1.4s;
}

@keyframes pulse {
  from {
    opacity: 0.3;
  }
  to {
    opacity: 1;
  }
}

@media (prefers-reduced-motion: reduce) {
  .pet-body,
  .eyes,
  .thinking .antenna {
    animation: none;
  }
}
</style>
