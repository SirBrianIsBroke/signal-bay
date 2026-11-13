import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  plugins: [react()],
  build: {
    rolldownOptions: {
      input: ['index.html', 'learn.html', 'lab.html', 'transformer.html'],
    },
  },
});
