import assert from 'node:assert/strict';
import { test } from 'node:test';
import { resolveConfig } from 'vite';
import { echoMode } from '../echo-mode.ts';

test('development and production select ECHO by default and support explicit rollback', async () => {
  const original = process.env.VITE_ECHO_V2;
  try {
    for (const [flag, expected] of [[undefined, '1'], ['1', '1'], ['0', '0']]) {
      if (flag === undefined) delete process.env.VITE_ECHO_V2;
      else process.env.VITE_ECHO_V2 = flag;
      for (const [command, mode] of [['serve', 'development'], ['build', 'production']]) {
        const config = await resolveConfig({ mode }, command);
        assert.equal(config.define['import.meta.env.VITE_ECHO_V2'], JSON.stringify(expected));
      }
    }
    process.env.VITE_ECHO_V2 = 'unexpected';
    assert.throws(() => echoMode('production'), /VITE_ECHO_V2/);
  } finally {
    if (original === undefined) delete process.env.VITE_ECHO_V2;
    else process.env.VITE_ECHO_V2 = original;
  }
});
