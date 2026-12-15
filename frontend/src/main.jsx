import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  studies,
  defaultForms,
  requestBody,
  resultHeading,
  fetchError,
  pct,
  integer,
  sum,
  mean,
} from "./logic.js";
import "./styles.css";

const reviewMode = import.meta.env.MODE === "review";
const tabs = reviewMode ? ["Explore", "Model evaluation"] : ["Predict", "Explore", "Model evaluation"];
const sources = {
  nyc: { name: "City of New York · NYC Open Data", url: "https://data.cityofnewyork.us/resource/erm2-nwe9.json" },
  olist: { name: "Olist · Brazilian E-Commerce Public Dataset", url: "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce" },
  nasa: { name: "A. Saxena and K. Goebel · NASA Ames Prognostics Data Repository", url: "https://data.nasa.gov/docs/legacy/CMAPSSData.zip" },
};
const codeLink = "https://github.com/RonitBulani/applied-ml-systems";
const fixed = (n, d = 2) => Number(n).toFixed(d);

async function api(study, route, options = {}) {
  if (reviewMode) throw new Error("Live prediction services are disabled in the evidence-only build.");
  const response = await fetch(`/api/${study}/${route}`, options);
  if (!response.ok) throw new Error(fetchError(response.status));
  return response.json();
}

function Field({ label, children, hint }) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
      {hint && <small>{hint}</small>}
    </label>
  );
}

function Metric({ label, value, detail }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
      {detail && <small>{detail}</small>}
    </div>
  );
}

function PredictionForm({
  study,
  form,
  onChange,
  onSubmit,
  example,
  busy,
  ready,
  choices,
  samplePosition,
  setSamplePosition,
}) {
  const edit = (key) => (e) => onChange({ ...form, [key]: e.target.value });
  const engines = choices?.subsets?.[form.subset];
  const engine = engines?.find((entry) => String(entry.unit) === form.unit);
  const category = (key, placeholder) => {
    const values = choices?.[key];
    if (!Array.isArray(values) || !values.length)
      return <input maxLength={200} value={form[key]} onChange={edit(key)} placeholder={placeholder} />;
    return (
      <select value={form[key]} onChange={edit(key)}>
        <option value="">Not provided</option>
        {form[key] && !values.includes(form[key]) && (
          <option value={form[key]}>{form[key]} (outside fitted categories)</option>
        )}
        {values.map((value) => <option key={value} value={value}>{value}</option>)}
      </select>
    );
  };
  return (
    <form className="form-card" onSubmit={onSubmit}>
      <div className="section-label">01 / Input</div>
      <h2>Find a prediction</h2>
      <p className="muted">{studies[study].description}</p>
      {study === "olist" && (
        <Field
          label="Order ID"
          hint="Enter the full 32-character identifier from the historical dataset."
        >
          <input
            autoComplete="off"
            spellCheck="false"
            maxLength={32}
            required
            value={form.order_id}
            onChange={edit("order_id")}
            placeholder="e.g. 32-character order ID"
          />
        </Field>
      )}
      {study === "olist" && (
        <Field label="Example order rank" hint="Examples come from May 2018 and are selected by model score, not outcome.">
          <select value={samplePosition} onChange={(e) => setSamplePosition(e.target.value)}>
            <option value="high">Highest ranked</option>
            <option value="middle">Middle ranked</option>
            <option value="low">Lowest ranked</option>
          </select>
        </Field>
      )}
      {study === "nasa" && (
        <>
          <Field label="Simulation subset">
            <select value={form.subset} onChange={(e) => onChange({ ...form, subset: e.target.value, unit: "1", cycle: "" })}>
              {["FD001", "FD002", "FD003", "FD004"].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </Field>
          <Field
            label="Engine ID"
            hint={engines?.length ? `${engines.length} archived engines in this subset.` : "Identifier within the selected test subset."}
          >
            {engines?.length ? (
              <select value={form.unit} onChange={(e) => onChange({ ...form, unit: e.target.value, cycle: "" })}>
                {engines.map((entry) => <option key={entry.unit} value={entry.unit}>{entry.unit}</option>)}
              </select>
            ) : (
              <input required type="number" min="1" step="1" value={form.unit} onChange={(e) => onChange({ ...form, unit: e.target.value, cycle: "" })} />
            )}
          </Field>
          <Field
            label="Operating cycle (optional)"
            hint={engine ? `Available cycles: 1–${engine.available_cycles}. Leave blank for the latest.` : "Leave blank to use the latest observed cycle."}
          >
            <input
              type="number"
              min="1"
              step="1"
              max={engine?.available_cycles}
              value={form.cycle}
              onChange={edit("cycle")}
              placeholder="Latest observed cycle"
            />
          </Field>
        </>
      )}
      {study === "nyc" && (
        <>
          <Field label="Complaint type">
            {category("complaint_type", "Street Condition")}
          </Field>
          <Field label="Borough">
            {category("borough", "BROOKLYN")}
          </Field>
          <Field label="Submission channel">
            {category("channel", "PHONE")}
          </Field>
          <small className="muted">{choices?.complaint_type
            ? "Choices come from the fitted historical model."
            : "Fitted choices unavailable. Enter historical categories manually."}</small>
          <Field
            label="Created date and time (New York)"
            hint="Use New York local time, without a timezone offset."
          >
            <input
              type="datetime-local"
              step="60"
              required
              value={form.created_date}
              onChange={edit("created_date")}
            />
          </Field>
        </>
      )}
      <div className="form-actions">
        <button className="primary" type="submit" disabled={!ready || busy}>
          {busy ? "Working…" : "Get prediction"}
        </button>
        <button
          className="secondary"
          type="button"
          disabled={!ready || busy}
          onClick={example}
        >
          Load example
        </button>
      </div>
      <small className="muted">
        Only verified local research services are used.
      </small>
    </form>
  );
}

function Answer({ study, result, busy, error }) {
  const [reveal, setReveal] = useState(false);
  useEffect(() => setReveal(false), [result]);
  return (
    <section className="answer-card" aria-live="polite" aria-atomic="true">
      <div className="section-label">02 / Answer</div>
      {busy ? (
        <div className="empty">
          <span className="empty-icon">⋯</span>
          <h2>Checking the model…</h2>
          <p>
            Historical Olist models may take a moment to verify on the first
            request.
          </p>
        </div>
      ) : error ? (
        <div className="empty">
          <span className="empty-icon warn">!</span>
          <h2>Prediction unavailable</h2>
          <p role="alert">{error}</p>
        </div>
      ) : !result ? (
        <div className="empty">
          <span className="empty-icon">→</span>
          <h2>Your answer will appear here</h2>
          <p>
            Enter an identifier or load a local example to see an explanation of
            the result.
          </p>
        </div>
      ) : (
        <>
          <span className="status">{studies[study].scope}</span>
          <h2 className="answer-heading">{resultHeading(study, result)}</h2>
          {study === "olist" && (
            <>
              <div className="answer-big">
                {pct(result.probability_late)}
                <span> estimated late-delivery score</span>
              </div>
              <p className="answer-copy">
                The order ranks {integer(result.review_rank)} out of{" "}
                {integer(result.cohort_size)} historical orders in{" "}
                {result.purchase_month}. The review group contains the
                highest-risk {integer(result.review_slots)} orders.
              </p>
              <div className="metric-grid">
                <Metric
                  label="Promised duration"
                  value={result.promise_days + " days"}
                />
                <Metric
                  label="Destination state"
                  value={result.customer_state}
                />
              </div>
              <button
                className="secondary reveal"
                onClick={() => setReveal((v) => !v)}
                type="button"
              >
                {reveal
                  ? "Hide actual historical outcome"
                  : "Reveal actual historical outcome"}
              </button>
              {reveal && (
                <p className="outcome">
                  Recorded outcome:{" "}
                  {result.observed_late
                    ? "Delivered late."
                    : "Delivered on time."}{" "}
                  This is an archived observation.
                </p>
              )}
              <p className="notice">{result.scope}</p>
            </>
          )}
          {study === "nasa" && (
            <>
              <div className="answer-big">
                {Math.round(result.wide_low)}–{Math.round(result.wide_high)}
                <span> estimated remaining cycle range</span>
              </div>
              <p className="answer-copy">
                This estimate uses engine {result.unit} from subset{" "}
                {result.subset} through observed cycle {result.age}. The archive
                contains {result.available_cycles} observed cycles for this
                engine.
              </p>
              <div className="metric-grid">
                <Metric
                  label="Age-only baseline"
                  value={fixed(result.baseline, 1) + " cycles"}
                />
                <Metric
                  label="Model status"
                  value={
                    result.model_status === "baseline_short_history"
                      ? "Short history"
                      : result.model_status === "extrapolation"
                        ? "Extrapolation"
                        : "Development"
                  }
                />
              </div>
              {result.short === 1 && (
                <p className="notice">
                  Fewer than 20 readings are available. The answer uses the
                  historical age baseline.
                </p>
              )}
              {result.unsupported === 1 && (
                <p className="notice">
                  The age is outside fitting support; this result is flagged as
                  extrapolation.
                </p>
              )}
              {result.point_outside_interval && (
                <p className="notice">
                  The independent point estimate is outside the estimated range.
                </p>
              )}
              <p className="notice">
                Simulation evidence only. The intended interval coverage is 80%
                and observed coverage varied by subset. No maintenance decision
                follows from this result.
              </p>
            </>
          )}
          {study === "nyc" && (
            <>
              <div className="answer-big">
                {pct(result.probability_over_72h)}
                <span> estimated delayed-closure probability</span>
              </div>
              <p className="answer-copy">
                The historical model uses a {pct(result.threshold, 0)} review
                threshold for closure taking more than 72 hours.
              </p>
              <div className="metric-grid">
                <Metric
                  label="Complaint"
                  value={result.features_used.complaint_type}
                />
                <Metric label="Borough" value={result.features_used.borough} />
              </div>
              <p className="notice">{result.warning}</p>
            </>
          )}
          <details className="technical">
            <summary>Technical response and verification fields</summary>
            <pre>{JSON.stringify(result, null, 2)}</pre>
          </details>
        </>
      )}
    </section>
  );
}

function Explore({ study, data }) {
  const d = data[study];
  return (
    <section className="research-card">
      <div className="section-label">Dataset overview</div>
      <h2>{d.label}</h2>
      <p>{d.scope}</p>
      <p className="muted">{d.method}</p>
      <h3>Limitations</h3>
      <ul className="limit-list">
        {d.limits.map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ul>
      <p className="source">{d.source}</p>
      <p className="source">Data source: <a href={sources[study].url}>{sources[study].name}</a>.
        {study === "olist" && <> {" "}<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.</>}
        {" "}<a href={codeLink + "/blob/main/docs/data_sources_and_provenance.md"}>Provenance and usage notes</a>.
      </p>
    </section>
  );
}

function Bars({ rows, legends, max, format }) {
  return (
    <div className="chart">
      <div className="legend">
        <span>
          <i /> {legends[0]}
        </span>
        <span>
          <i /> {legends[1]}
        </span>
      </div>
      {rows.map((r) => (
        <div key={r.label} className="bar-group">
          <strong>{r.label}</strong>
          <div className="bar-pair">
            {[r.a, r.b].map((v, i) => (
              <div
                key={i}
                className="bar-row"
                aria-label={legends[i] + " " + format(v)}
              >
                <div className="track" aria-hidden="true">
                  <i
                    className={i === 0 ? "model" : "reference"}
                    style={{ width: `${(100 * v) / max}%` }}
                  />
                </div>
                <span>{format(v)}</span>
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

function Evaluation({ study, data }) {
  const [choice, setChoice] = useState({
    nyc: "pooled",
    olist: "10",
    nasa: "mae",
  });
  let metrics, chart, note, options;
  if (study === "nyc") {
    const d = data.nyc,
      p = d.periods.find((r) => r.key === choice.nyc);
    options = d.periods.map((r) => [r.key, r.name]);
    metrics = [
      ["Average precision", fixed(p.ap, 3)],
      ["Evaluated requests", integer(p.n)],
      ["Late cases captured", integer(p.hits)],
    ];
    chart = (
      <Bars
        rows={[
          { label: "AP ↑", a: p.ap, b: p.ruleAp },
          { label: "ROC-AUC ↑", a: p.auc, b: p.ruleAuc },
          { label: "Brier ↓", a: p.brier, b: p.ruleBrier },
        ]}
        legends={["Logistic model", "Smoothed rule"]}
        max={1}
        format={(x) => fixed(x, 3)}
      />
    );
    note =
      "Same historical validation population. Higher AP/AUC and lower Brier are preferable.";
  } else if (study === "olist") {
    const d = data.olist,
      b = d.budgets[choice.olist];
    options = [
      ["10", "Top 10% review"],
      ["5", "Top 5% review"],
    ];
    metrics = [
      ["Late orders captured", integer(sum(b.model))],
      ["Review slots", integer(sum(b.slots))],
      ["Additional detections", "+" + integer(sum(b.model) - sum(b.rule))],
    ];
    chart = (
      <Bars
        rows={d.months.map((m, i) => ({
          label: m,
          a: b.model[i],
          b: b.rule[i],
        }))}
        legends={["Promise model", "State × promise band"]}
        max={Math.max(...b.model, ...b.rule)}
        format={integer}
      />
    );
    note =
      "Historical stable tie ordering. Ranking stability remains inconclusive.";
  } else {
    const d = data.nasa,
      coverage = choice.nasa === "coverage",
      base = mean(d.subsets.map((r) => r.baselineMae)),
      model = mean(d.subsets.map((r) => r.modelMae));
    options = [
      ["mae", "MAE in cycles"],
      ["coverage", "Interval coverage"],
    ];
    metrics = [
      ["Model MAE", fixed(model)],
      ["MAE reduction", pct((base - model) / base)],
      ["Pooled coverage", fixed(d.pooledCoverage, 1) + "%"],
    ];
    chart = (
      <Bars
        rows={d.subsets.map((r) => ({
          label: r.name,
          a: coverage ? r.coverage : r.modelMae,
          b: coverage ? r.rawCoverage : r.baselineMae,
        }))}
        legends={
          coverage
            ? ["Calibrated", "Raw quantiles"]
            : ["Boosting", "Age median"]
        }
        max={coverage ? 100 : 50}
        format={(x) => (coverage ? fixed(x, 1) + "%" : fixed(x, 2))}
      />
    );
    note = coverage
      ? "Intended coverage is 80%; FD003 falls below it. Empirical coverage is not a guarantee."
      : "Mean absolute error in simulated operating cycles. Lower is better.";
  }
  return (
    <section className="research-card">
      <div className="section-label">Historical evidence</div>
      <div className="evaluation-head">
        <h2>{data[study].label} evaluation</h2>
        <Field label="Comparison">
          <select
            value={choice[study]}
            onChange={(e) => setChoice({ ...choice, [study]: e.target.value })}
          >
            {options.map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
        </Field>
      </div>
      <div className="metric-grid three">
        {metrics.map(([l, v]) => (
          <Metric key={l} label={l} value={v} />
        ))}
      </div>
      {chart}
      <p className="notice">{note}</p>
      <p className="source">{data[study].source}</p>
    </section>
  );
}

function App() {
  const [study, setStudy] = useState("olist"),
    [tab, setTab] = useState(reviewMode ? "Explore" : "Predict");
  const [form, setForm] = useState({ ...defaultForms.olist }),
    [ready, setReady] = useState(reviewMode ? "review" : "checking");
  const [result, setResult] = useState(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  const [evidence, setEvidence] = useState(null),
    [evidenceError, setEvidenceError] = useState("");
  const [choices, setChoices] = useState(null);
  const [samplePosition, setSamplePosition] = useState("high");
  useEffect(() => {
    setChoices(null);
    if (reviewMode || ready !== "ready" || study === "olist") return;
    const controller = new AbortController();
    api(study, study === "nyc" ? "options" : "catalog", { signal: controller.signal })
      .then((value) => {
        if (!controller.signal.aborted) setChoices(value);
      })
      .catch(() => {});
    return () => controller.abort();
  }, [study, ready]);
  const active = useRef(null),
    readyRef = useRef(null),
    version = useRef(0);
  useEffect(() => {
    const abort = new AbortController();
    fetch(import.meta.env.BASE_URL + "evidence.json", { signal: abort.signal })
      .then((r) => {
        if (!r.ok) throw new Error();
        return r.json();
      })
      .then(setEvidence)
      .catch((e) => {
        if (!abort.signal.aborted)
          setEvidenceError("The evidence snapshot could not be loaded.");
      });
    return () => abort.abort();
  }, []);
  function abortActive() {
    active.current?.abort();
    version.current += 1;
  }
  function changeStudy(next) {
    abortActive();
    readyRef.current?.abort();
    setStudy(next);
    setChoices(null);
    setSamplePosition("high");
    setForm({ ...defaultForms[next] });
    setResult(null);
    setError("");
    setBusy(false);
    setReady(reviewMode ? "review" : "checking");
  }
  function checkReady() {
    if (reviewMode) return;
    readyRef.current?.abort();
    const controller = new AbortController();
    readyRef.current = controller;
    setReady("checking");
    const timeout = setTimeout(() => {
      if (!controller.signal.aborted) {
        controller.abort();
        setReady("unavailable");
      }
    }, 60000);
    api(study, "ready", { signal: controller.signal })
      .then((response) => {
        if (!controller.signal.aborted)
          setReady(response.status === "ready" ? "ready" : "unavailable");
      })
      .catch(() => {
        if (!controller.signal.aborted) setReady("unavailable");
      })
      .finally(() => clearTimeout(timeout));
  }
  useEffect(() => {
    checkReady();
    return () => readyRef.current?.abort();
  }, [study]);
  async function run(action) {
    abortActive();
    const controller = new AbortController();
    active.current = controller;
    const seq = version.current;
    setBusy(true);
    setResult(null);
    setError("");
    const timeout = setTimeout(() => controller.abort(), 60000);
    try {
      const value = await action(controller.signal);
      if (seq === version.current && !controller.signal.aborted) {
        if (value.form) setForm(value.form);
        if (value.result) setResult(value.result);
      }
    } catch (e) {
      if (seq === version.current)
        setError(
          controller.signal.aborted
            ? "The local request timed out. Check the service and retry."
            : e.message,
        );
    } finally {
      clearTimeout(timeout);
      if (seq === version.current) setBusy(false);
    }
  }
  const submit = (e) => {
    e.preventDefault();
    run(async (signal) => ({
      result: await api(study, "predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestBody(study, form)),
        signal,
      }),
    }));
  };
  const example = () =>
    run(async (signal) => {
      if (study === "nyc")
        return {
          form: {
            created_date: "2025-09-03T14:30",
            complaint_type: "Street Condition",
            borough: "BROOKLYN",
            channel: "ONLINE",
          },
        };
      const sample = await api(study, study === "olist" ? `example?position=${samplePosition}` : "example", { signal });
      return {
        form:
          study === "olist"
            ? { order_id: sample.order_id }
            : {
                subset: sample.subset,
                unit: String(sample.unit),
                cycle: sample.cycle ?? "",
              },
      };
    });
  return (
    <>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <header className="topbar">
        <div className="top-inner">
          <a className="brand" href={codeLink}>
            <span className="brand-mark">
              <i />
              <i />
              <i />
              <i />
            </span>
            Applied ML Systems
          </a>
          <span>Research portfolio · Ronit Bulani</span>
        </div>
      </header>
      <main className="shell" id="main">
        <section className="hero">
          <div>
            <div className="eyebrow">Applied machine learning</div>
            <h1>{reviewMode ? "Explore the model evidence." : "Ask a model."}</h1>
            <p>
              {reviewMode
                ? "Explore the methods, historical results and limitations of three applied machine learning studies. Live predictions require the separate local demo."
                : "Explore three verified research systems. Choose a dataset to get an understandable answer with supporting evidence."}
            </p>
          </div>
          <div className="study-switch">
            <Field label="Select dataset">
              <select
                value={study}
                onChange={(e) => changeStudy(e.target.value)}
              >
                {Object.entries(studies).map(([k, v]) => (
                  <option value={k} key={k}>
                    {v.name}
                  </option>
                ))}
              </select>
            </Field>
            <small>{studies[study].scope}</small>
          </div>
        </section>
        <div className="context-head">
          <div>
            <span className="eyebrow">{studies[study].name}</span>
            <h2>{studies[study].question}</h2>
          </div>
          {reviewMode ? (
            <div className="service">
              <span>Evidence-only view · no live predictions</span>
            </div>
          ) : (
            <div className="service">
              <span className={"service-dot " + ready} />
              <span>
                {ready === "checking"
                  ? "Checking service"
                  : ready === "ready"
                    ? "Local service ready"
                    : "Local service unavailable"}
              </span>
              <button
                type="button"
                className="text-button"
                disabled={ready === "checking"}
                onClick={checkReady}
              >
                Retry
              </button>
            </div>
          )}
        </div>
        <nav className="tabs" aria-label="Workspace views">
          {tabs.map((t) => (
            <button
              type="button"
              aria-pressed={tab === t}
              key={t}
              onClick={() => setTab(t)}
            >
              {t}
            </button>
          ))}
        </nav>
        {!reviewMode && tab === "Predict" ? (
          <>
            <div className="prediction-grid">
              <PredictionForm
                study={study}
                form={form}
                onChange={(next) => {
                  abortActive();
                  setBusy(false);
                  setResult(null);
                  setError("");
                  setForm(next);
                }}
                busy={busy}
                ready={ready === "ready"}
                onSubmit={submit}
                example={example}
                choices={choices}
                samplePosition={samplePosition}
                setSamplePosition={setSamplePosition}
              />
              <Answer study={study} result={result} busy={busy} error={error} />
            </div>
            {ready === "unavailable" && (
              <aside className="setup-notice">
                Start the selected local service using the repository setup
                instructions, then retry. No placeholder prediction is
                displayed.
              </aside>
            )}
          </>
        ) : evidence ? (
          tab === "Explore" ? (
            <Explore study={study} data={evidence} />
          ) : (
            <Evaluation study={study} data={evidence} />
          )
        ) : (
          <p role="status" className="research-card">
            {evidenceError || "Loading the historical evidence…"}
          </p>
        )}
        <footer>
          <span>
            {reviewMode
              ? "Historical aggregate evidence only. No live prediction service."
              : "Local research demonstrations. No production deployment or live operational decision claims."}
            {evidence?.snapshot && " Evidence snapshot: " + evidence.snapshot + "."}
          </span>
          <a href={codeLink}>Repository ↗</a>
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
