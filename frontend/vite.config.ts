import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';

const browserTest = process.env.JARVISTRACE_BROWSER_TEST === '1';

export default defineConfig({
  root: fileURLToPath(new URL('./', import.meta.url)),
  plugins: [react()],
  build: { outDir: browserTest ? '../outputs/implementation/browser-dist' : 'dist', emptyOutDir: true },
  server: {
    host: '127.0.0.1',
    // Never forward missed mock routes to the workstation's real API.
    proxy: browserTest ? {} : {
      '/api': 'http://127.0.0.1:8770',
      '/media': 'http://127.0.0.1:8770',
      '/evidence': 'http://127.0.0.1:8770',
      '/auth': 'http://127.0.0.1:8770',
    },
  },
});
