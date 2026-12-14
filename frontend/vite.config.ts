import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const backend = env.BACKEND_PROXY_TARGET ?? "http://localhost:8000";

  return {
    plugins: [react()],
    server: {
      strictPort: true,
      proxy: { "/api": backend, "/health": backend },
    },
  };
});
