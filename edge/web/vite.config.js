import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Relative base: the built page works from any folder, e.g. https://<user>.github.io/<repo>/
export default defineConfig({
  base: "./",
  plugins: [react()],
});
