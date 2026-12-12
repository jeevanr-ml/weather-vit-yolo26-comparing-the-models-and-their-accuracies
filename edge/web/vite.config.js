import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` forwards /api calls to the FastAPI server, so no CORS setup is needed.
export default defineConfig({
  plugins: [react()],
  server: { host: true, proxy: { "/api": "http://localhost:8003" } },
});
