import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
// VITE_POLL=1 (set in docker-compose): Windows bind mounts send no file events into the container, so poll.
export default defineConfig({ plugins: [react()], server: { port: 5173, watch: process.env.VITE_POLL ? { usePolling: true, interval: 500 } : undefined } });
