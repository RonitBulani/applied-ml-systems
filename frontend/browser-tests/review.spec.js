import { test, expect } from "@playwright/test";

test("static review build under a subpath uses evidence and never calls prediction APIs", async ({ page }) => {
  const requests = [];
  page.on("request", (request) => requests.push(new URL(request.url()).pathname));
  await page.goto("./");
  await expect(page.getByRole("heading", { name: "Explore the model evidence." })).toBeVisible();
  await expect(page.getByText("Evidence-only view · no live predictions")).toBeVisible();
  await expect(page.getByRole("button", { name: "Predict", exact: true })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Retry" })).toHaveCount(0);
  await expect(page.getByText("Limitations", { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: /Brazilian E-Commerce/ })).toBeVisible();
  await page.getByRole("button", { name: "Model evaluation" }).click();
  await expect(page.getByText("690", { exact: true })).toBeVisible();
  await page.getByLabel("Select dataset").selectOption("nasa");
  await expect(page.getByText("18.65", { exact: true })).toBeVisible();
  await page.getByLabel("Comparison").selectOption("coverage");
  await expect(page.getByText("73.0%")).toBeVisible();
  await page.getByLabel("Select dataset").selectOption("nyc");
  await expect(page.getByText("0.812", { exact: true }).first()).toBeVisible();
  await page.getByRole("button", { name: "Explore", exact: true }).click();
  await expect(page.getByText("Limitations", { exact: true })).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  expect(requests).toContain("/portfolio/evidence.json");
  expect(requests.every((path) => path.startsWith("/portfolio/") && !path.includes("/api/"))).toBe(true);
});

test("review build reports unavailable evidence without substituting scores", async ({ page }) => {
  await page.route("**/evidence.json", (route) => route.fulfill({ status: 404 }));
  await page.goto("./");
  await expect(page.getByText("The evidence snapshot could not be loaded.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Predict", exact: true })).toHaveCount(0);
});
