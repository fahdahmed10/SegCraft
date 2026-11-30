import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const apiTarget = env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
  return {
    plugins: [react()],
    server: { proxy: { '/api': { target: apiTarget, changeOrigin: true }, '/health': { target: apiTarget, changeOrigin: true } } },
    build: {
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (!id.includes('node_modules')) return undefined
            if (id.includes('/react/') || id.includes('/react-dom/') || id.includes('/scheduler/')) return 'framework'
            if (id.includes('/recharts/') || id.includes('/victory-vendor/') || id.includes('/d3-')) return 'charts'
            if (id.includes('/lucide-react/')) return 'icons'
            return undefined
          },
        },
      },
    },
  }
})
