import { loadEnv } from 'vite';
import { fileURLToPath } from 'node:url';

export const frontendRoot = fileURLToPath(new URL('./', import.meta.url));

// Application builds and Playwright discovery must select the same interface.
export function echoMode(mode: string) {
  const value = loadEnv(mode, frontendRoot, 'VITE_ECHO_V2').VITE_ECHO_V2;
  if (value === undefined || value === '1') return '1';
  if (value === '0') return '0';
  throw new Error('VITE_ECHO_V2 must be 1 (ECHO) or 0 (legacy), or unset for ECHO.');
}
