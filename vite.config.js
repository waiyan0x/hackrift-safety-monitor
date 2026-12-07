import { fileURLToPath } from 'node:url';
import { defaultClientConditions, defineConfig } from 'vite';

export default defineConfig({
  resolve: {
    conditions: [...defaultClientConditions, 'onnxruntime-web-use-extern-wasm'],
  },
  build: {
    rollupOptions: {
      input: {
        monitor: fileURLToPath(new URL('./index.html', import.meta.url)),
        accuracy: fileURLToPath(new URL('./accuracy.html', import.meta.url)),
      },
    },
  },
});
