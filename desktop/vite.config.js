import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({

  plugins: [vue()],

  // 兼容后续Electron本地资源加载
  base: './',

  // 固定开发服务器地址
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true
  }
})