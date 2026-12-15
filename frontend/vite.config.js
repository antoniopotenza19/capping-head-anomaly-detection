import { defineConfig } from "vite";

const backendPort = process.env.PLANT_BACKEND_PORT || "8000";
const apiProxyTarget =
  process.env.VITE_API_PROXY_TARGET || `http://127.0.0.1:${backendPort}`;
const apiProxy = {
  "/api/": {
    target: apiProxyTarget,
    changeOrigin: true,
    rewrite: (path) => path.replace(/^\/api/, ""),
  },
};
export default defineConfig({
  server: {
    host: "0.0.0.0",
    allowedHosts: ["terminal.local"],
    proxy: apiProxy,
  },
  preview: {
    host: "localhost",
    allowedHosts: ["terminal.local"],
    proxy: apiProxy,
  },
});
