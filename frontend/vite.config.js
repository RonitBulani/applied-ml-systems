import { defineConfig } from "vite";
import { fileURLToPath } from "node:url";

const proxy = (name, port) => ({
  target: `http://127.0.0.1:${port}`,
  rewrite: (path) => path.replace(new RegExp(`^/api/${name}(?=/|$)`), ""),
  proxyTimeout: 65000,
});

export default defineConfig(({ mode }) => {
  const review = mode === "review";
  return {
    base: review ? "./" : "/",
    build: { outDir: review ? "dist-review" : "dist" },
    preview: { host: "127.0.0.1", port: 4173, strictPort: true, proxy: {} },
    server: {
      host: "127.0.0.1",
      port: 5173,
      strictPort: true,
      fs: { strict: true, allow: [fileURLToPath(new URL(".", import.meta.url))] },
      proxy: review ? {} : {
        "/api/nyc/": proxy("nyc", 18081),
        "/api/olist/": proxy("olist", 18082),
        "/api/nasa/": proxy("nasa", 18083),
      },
    },
  };
});
