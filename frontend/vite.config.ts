import { svelte } from '@sveltejs/vite-plugin-svelte'
import { defineConfig } from 'vite'

// Relative base: the built page works at any path on any host.
// In dev, API calls are proxied to the backend (LENS_BACKEND, default local port 8700).
export default defineConfig({
  base: './',
  plugins: [svelte()],
  server: {
    host: true,
    proxy: { '/api': process.env.LENS_BACKEND ?? 'http://127.0.0.1:8700' },
  },
})
