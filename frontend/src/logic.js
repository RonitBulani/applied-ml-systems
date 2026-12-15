export const studies = {
  olist: {
    name: "Olist e-commerce",
    question: "Will this order be late?",
    description:
      "Look up an eligible historical order and estimate its delay risk.",
    scope: "Historical delivered orders",
  },
  nasa: {
    name: "NASA C-MAPSS",
    question: "How much engine life remains?",
    description:
      "Look up a simulated engine and estimate its remaining operating cycles.",
    scope: "Simulation research",
  },
  nyc: {
    name: "NYC 311",
    question: "Could this request take over 72 hours?",
    description:
      "Enter request details for the completed-case development classifier.",
    scope: "Historical completed-case model",
  },
};

export const defaultForms = {
  olist: { order_id: "" },
  nasa: { subset: "FD001", unit: "1", cycle: "" },
  nyc: {
    created_date: "2025-09-02T16:30",
    complaint_type: "",
    borough: "",
    channel: "",
  },
};

export function requestBody(study, form) {
  if (study === "olist") {
    const order_id = form.order_id.trim().toLowerCase();
    if (!/^[0-9a-f]{32}$/.test(order_id))
      throw new Error("Enter the complete 32-character historical order ID.");
    return { order_id };
  }
  if (study === "nasa") {
    const unit = Number(form.unit);
    const cycle = form.cycle === "" ? null : Number(form.cycle);
    if (
      !["FD001", "FD002", "FD003", "FD004"].includes(form.subset) ||
      !Number.isInteger(unit) ||
      unit < 1 ||
      (cycle !== null && (!Number.isInteger(cycle) || cycle < 1))
    ) {
      throw new Error(
        "Select a subset and enter positive whole-number engine and cycle identifiers.",
      );
    }
    return { subset: form.subset, unit, cycle };
  }
  return { ...form };
}

export function resultHeading(study, result) {
  if (study === "olist")
    return result.flagged_for_review
      ? "Flagged for delivery-delay review"
      : "Outside the priority review group";
  if (study === "nasa")
    return `About ${Math.round(result.model)} cycles remaining`;
  return result.predicted_over_72h
    ? "Flag for delayed-closure review"
    : "Below the delayed-closure review threshold";
}

export function fetchError(status) {
  if (status === 404)
    return "The identifier was not found in the supported historical data.";
  if (status === 422)
    return "The input is invalid or outside the verified data scope.";
  if (status === 503 || status >= 500)
    return "The verified local model or data service is unavailable. Check the service and retry.";
  return "The request could not be completed.";
}

export const pct = (n, dp = 1) => (100 * Number(n)).toFixed(dp) + "%";
export const integer = (n) => Number(n).toLocaleString("en-GB");
export const sum = (a) => a.reduce((s, v) => s + v, 0);
export const mean = (a) => sum(a) / a.length;
