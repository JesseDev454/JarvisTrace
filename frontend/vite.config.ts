import { defineConfig, type UserConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { echoMode, frontendRoot } from './echo-mode';

const browserTest = process.env.JARVISTRACE_BROWSER_TEST === '1';

export default defineConfig(({ mode }): UserConfig => ({
  root: frontendRoot,
  define: { 'import.meta.env.VITE_ECHO_V2': JSON.stringify(echoMode(mode)) },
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
}));
