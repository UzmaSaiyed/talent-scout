import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The API only accepts calls from this port, so fail instead of silently using another one.
const server = { port: 5173, strictPort: true };

export default defineConfig({
  plugins: [react()],
  server,
  preview: server,
  test: {
    environment: "jsdom",
    // Fixed, so that a developer's own .env cannot change the tests.
    env: { VITE_API_URL: "http://api.test" },
    unstubGlobals: true,
    restoreMocks: true,
  },
});
