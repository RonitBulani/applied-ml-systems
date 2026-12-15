import { test, expect } from "@playwright/test";

const dummyId = "a".repeat(32);
const historicalOrder = {
  order_id: dummyId,
  purchase_month: "2018-05",
  customer_state: "MA",
  promise_days: 11,
  probability_late: 0.2558195,
  review_rank: 1,
  review_slots: 675,
  cohort_size: 6749,
  flagged_for_review: true,
  observed_late: false,
  scope: "Retrospective synthetic UI fixture.",
};
const simulatedEngine = {
  subset: "FD001",
  unit: 1,
  age: 31,
  available_cycles: 31,
  model: 161.014825,
  wide_low: 110.90976,
  wide_high: 209.466,
  baseline: 168,
  model_status: "development_model",
  short: 0,
  unsupported: 0,
  point_outside_interval: false,
};

test("the dataset selector routes historical lookups and clears the old answer", async ({
  page,
}) => {
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    const [, , study, action] = url.pathname.split("/");
    if (action === "ready") return route.fulfill({ json: { status: "ready" } });
    if (action === "options")
      return route.fulfill({ json: {
        complaint_type: ["Noise", "Street Condition"],
        borough: ["BROOKLYN", "QUEENS"],
        channel: ["ONLINE", "PHONE"],
      } });
    if (action === "catalog")
      return route.fulfill({ json: { subsets: {
        FD001: [{unit: 1, available_cycles: 31}, {unit: 2, available_cycles: 40}],
        FD002: [{unit: 1, available_cycles: 25}],
      } } });
    if (action === "example")
      return route.fulfill({
        json:
          study === "olist"
            ? { order_id: dummyId }
            : { subset: "FD001", unit: 1, cycle: null },
      });
    if (study === "olist") {
      const request = route.request().postDataJSON();
      if (request.order_id !== dummyId)
        return route.fulfill({ status: 404, json: { detail: "missing" } });
      return route.fulfill({ json: historicalOrder });
    }
    if (study === "nasa") return route.fulfill({ json: simulatedEngine });
    return route.fulfill({
      json: {
        probability_over_72h: 0.474432,
        threshold: 0.4,
        predicted_over_72h: true,
        features_used: {
          complaint_type: "Street Condition",
          borough: "BROOKLYN",
        },
        warning: "Historical development model.",
      },
    });
  });
  await page.goto("/");
  await expect(page.getByText("Local service ready")).toBeVisible();
  await page.getByLabel("Example order rank").selectOption("low");
  const sampleRequest = page.waitForRequest("**/api/olist/example?position=low");
  await page.getByRole("button", { name: "Load example" }).click();
  await sampleRequest;
  await expect(page.getByLabel("Order ID")).toHaveValue(dummyId);
  await page.getByRole("button", { name: "Get prediction" }).click();
  await expect(
    page.getByText("Flagged for delivery-delay review"),
  ).toBeVisible();
  await expect(page.getByText(/Recorded outcome:/)).toHaveCount(0);
  await page
    .getByRole("button", { name: "Reveal actual historical outcome" })
    .click();
  await expect(
    page.getByText(/Recorded outcome: Delivered on time/),
  ).toBeVisible();
  await page.getByLabel("Order ID").fill("b".repeat(32));
  await expect(page.getByText("Flagged for delivery-delay review")).toHaveCount(0);
  await page.getByRole("button", { name: "Get prediction" }).click();
  await expect(
    page.getByText(
      "The identifier was not found in the supported historical data.",
    ),
  ).toBeVisible();
  await page.getByLabel("Select dataset").selectOption("nasa");
  await expect(page.getByText("Your answer will appear here")).toBeVisible();
  await expect(page.getByText("Local service ready")).toBeVisible();
  await expect(page.getByText("Available cycles: 1–31.")).toBeVisible();
  await page.getByLabel("Operating cycle (optional)").fill("30");
  await page.getByLabel("Engine ID").selectOption("2");
  await expect(page.getByLabel("Operating cycle (optional)")).toHaveValue("");
  await expect(page.getByLabel("Operating cycle (optional)")).toHaveAttribute("max", "40");
  await page.getByLabel("Simulation subset").selectOption("FD002");
  await expect(page.getByLabel("Engine ID")).toHaveValue("1");
  await expect(page.getByLabel("Operating cycle (optional)")).toHaveAttribute("max", "25");
  await page.getByLabel("Simulation subset").selectOption("FD001");
  await page.getByRole("button", { name: "Get prediction" }).click();
  await expect(page.getByText("About 161 cycles remaining")).toBeVisible();
  await page.getByRole("button", { name: "Model evaluation" }).click();
  await page.getByLabel("Comparison").selectOption("coverage");
  await expect(page.getByText("73.0%")).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.getByLabel("Select dataset").selectOption("nyc");
  await page.getByRole("button", { name: "Predict", exact: true }).click();
  await expect(page.getByText("Local service ready")).toBeVisible();
  await expect(page.getByText("Choices come from the fitted historical model.")).toBeVisible();
  await page.getByLabel("Complaint type").selectOption("Noise");
  await page.getByRole("button", { name: "Load example" }).click();
  await expect(page.getByLabel("Complaint type")).toHaveValue(
    "Street Condition",
  );
  await page.getByRole("button", { name: "Get prediction" }).click();
  await expect(page.getByText("Flag for delayed-closure review")).toBeVisible();
});

test("unavailable service disables prediction without displaying synthetic scores", async ({
  page,
}) => {
  await page.route("**/api/**", (route) =>
    route.fulfill({ status: 503, json: { detail: "unavailable" } }),
  );
  await page.goto("/");
  await expect(page.getByText("Local service unavailable")).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Get prediction" }),
  ).toBeDisabled();
  await expect(page.getByText("Your answer will appear here")).toBeVisible();
  await page.getByRole("button", { name: "Explore", exact: true }).click();
  await expect(page.getByText("Limitations", { exact: true })).toBeVisible();
});
