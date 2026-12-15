import { defineConfig } from "@playwright/test";

const executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE;
export default defineConfig({
  testDir: "./browser-tests",
  fullyParallel: false,
  workers: 1,
  use: {
    headless: true,
    launchOptions: executablePath
      ? {
          executablePath,
          args: ["--no-sandbox", "--disable-dev-shm-usage", "--no-zygote"],
        }
      : {},
  },
  projects: [
    { name: "local", testMatch: "**/portfolio.spec.js", use: { baseURL: "http://127.0.0.1:5173" } },
    { name: "review", testMatch: "**/review.spec.js", use: { baseURL: "http://127.0.0.1:4173/portfolio/" } },
  ],
  webServer: [
    { command: "npm run dev", url: "http://127.0.0.1:5173", reuseExistingServer: false, timeout: 60000 },
    { command: "npm run build:review && npm run preview:review -- --base /portfolio/",
      url: "http://127.0.0.1:4173/portfolio/", reuseExistingServer: false, timeout: 60000 },
  ],
});
