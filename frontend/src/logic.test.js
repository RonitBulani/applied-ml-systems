import { test } from "node:test";
import assert from "node:assert/strict";
import {
  requestBody,
  resultHeading,
  fetchError,
  pct,
  defaultForms,
} from "./logic.js";

test("historical order identifiers accept only complete hexadecimal IDs", () => {
  assert.equal(
    requestBody("olist", { order_id: " A".trim().repeat(32) + " " }).order_id,
    "a".repeat(32),
  );
  assert.throws(() => requestBody("olist", { order_id: "98dcdf…0f3d" }));
});
test("engine lookup supports an omitted cycle but rejects noninteger inputs", () => {
  assert.deepEqual(requestBody("nasa", defaultForms.nasa), {
    subset: "FD001",
    unit: 1,
    cycle: null,
  });
  assert.throws(() =>
    requestBody("nasa", { subset: "FD001", unit: "1.5", cycle: "20" }),
  );
  assert.throws(() =>
    requestBody("nasa", { subset: "FD002", unit: "2", cycle: "0" }),
  );
});
test("order answers distinguish review priority from certain delay", () => {
  assert.equal(
    resultHeading("olist", { flagged_for_review: true }),
    "Flagged for delivery-delay review",
  );
  assert.equal(
    resultHeading("olist", { flagged_for_review: false }),
    "Outside the priority review group",
  );
});
test("NASA answer reports simulated remaining cycles", () => {
  assert.equal(
    resultHeading("nasa", { model: 161.014825 }),
    "About 161 cycles remaining",
  );
});
test("service failures do not create a prediction", () => {
  assert.match(fetchError(503), /unavailable/);
  assert.match(fetchError(404), /not found/);
  assert.equal(pct(0.2558195), "25.6%");
});
