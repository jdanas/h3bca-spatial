import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Picker } from "./picker";
import { ModelView } from "./model";
import { Upload } from "./upload";

// The results.json contract. The pipeline writes it; this page only reads it.
type Check = {
  id: string;
  title: string;
  description?: string; // plain-language rule, from config/rules.toml
  clause: string;
  elements: string[];
  value: number | null;
  unit: string;
  u: number | null;
  limit: { min?: number; max?: number };
  outcome: "pass" | "fail" | "unable_to_assess";
  margin: number | null; // distance to the nearest limit, negative = outside
  near_threshold: boolean;
  method?: string;
  note?: string;
  reason?: string; // why unable_to_assess
  evidence: string[]; // paths relative to the output dir
};
type Results = {
  dataset?: string;
  scale?: { mm_per_unit: number; rel_uncertainty: number; warnings?: string[] };
  checks: Check[];
  meta?: { k_sigma?: number; assumptions?: string[] };
};

const label = { pass: "Pass", fail: "Fail", unable_to_assess: "Unable to assess" };
const limitText = ({ min, max }: Check["limit"]) =>
  min != null && max != null ? `${min}–${max}` : min != null ? `≥ ${min}` : max != null ? `≤ ${max}` : "—";
const num = (v: number | null, unit = "") => (v == null ? "—" : `${v.toFixed(1)}${unit}`);

/** Axis for a range bar: covers the permitted range and value ± k·u, padded 25%.
 *  `pct` maps a value to 0–100 %; a missing min/max runs to the axis edge. */
export function barDomain(c: Pick<Check, "value" | "u" | "limit">, k: number) {
  const v = c.value ?? 0, h = k * (c.u ?? 0);
  const marks = [v - h, v + h, ...[c.limit.min, c.limit.max].filter((x): x is number => x != null)];
  const lo0 = Math.min(...marks), hi0 = Math.max(...marks);
  const pad = Math.max((hi0 - lo0) * 0.25, 10);
  const lo = lo0 - pad, hi = hi0 + pad;
  const pct = (x: number) => ((x - lo) / (hi - lo)) * 100;
  return { pct, ok: [pct(c.limit.min ?? lo), pct(c.limit.max ?? hi)], err: [pct(v - h), pct(v + h)], dot: pct(v) };
}

function RangeBar({ c, k }: { c: Check; k: number }) {
  if (c.value == null) return null;
  const { ok, err, dot } = barDomain(c, k);
  const desc = `Measured ${c.value.toFixed(0)} ± ${(k * (c.u ?? 0)).toFixed(0)} ${c.unit}; permitted ${limitText(c.limit)} ${c.unit}`;
  return (
    <div className="bar" role="img" aria-label={desc} title={desc}>
      <span className="ok" style={{ left: `${ok[0]}%`, width: `${ok[1] - ok[0]}%` }} />
      <span className={`err ${c.outcome}`} style={{ left: `${err[0]}%`, width: `${err[1] - err[0]}%` }} />
      <span className={`dot ${c.outcome}`} style={{ left: `${dot}%` }} />
    </div>
  );
}

/** One evidence picture; if the file is missing, a labelled tile instead of a broken-image icon. */
function Evidence({ path, id }: { path: string; id: string }) {
  const [missing, setMissing] = useState(false);
  if (missing) return <span className="noimg" title={`${base}${path} not found`}>Picture not found<small>{path}</small></span>;
  return (
    <a href={`${base}${path}`} target="_blank" rel="noreferrer">
      <img src={`${base}${path}`} alt={`Evidence for check ${id}: ${path}`} onError={() => setMissing(true)} />
    </a>
  );
}

// ?run=<id> shows an uploaded or subset run (out/runs/<id>/); otherwise the main run in out/
const run = typeof location !== "undefined" ? new URLSearchParams(location.search).get("run") : null;
const base = run ? `/out/runs/${encodeURIComponent(run)}/` : "/out/";

function App() {
  const [data, setData] = useState<Results>();
  const [error, setError] = useState<string>();
  useEffect(() => {
    fetch(`${base}results.json`)
      .then(r => (r.ok ? r.json() : Promise.reject(new Error(`results.json: HTTP ${r.status}`))))
      .then(setData, (e: Error) => setError(`${e.message}. Run the pipeline first, and serve the page from the project root.`));
  }, []);

  if (error) return <main><p className="error">{error}</p></main>;
  if (!data) return <main><p>Loading…</p></main>;
  const k = data.meta?.k_sigma ?? 1;
  const count = (o: Check["outcome"]) => data.checks.filter(c => c.outcome === o).length;
  const near = data.checks.filter(c => c.near_threshold).length;
  const stats: [string, number, string][] = [
    ["fail", count("fail"), "Fail"],
    ["pass", count("pass"), "Pass"],
    ["unable_to_assess", count("unable_to_assess"), "Unable to assess"],
    ["near", near, "Needs human review"],
  ];
  return (
    <main>
      <h1>Accessible toilet: BCA compliance checks</h1>
      <p className="lead">
        {data.checks.length} dimensional checks from the BCA Code on Accessibility 2025, measured automatically from photos.
      </p>
      <div className="stats" role="list" aria-label="Summary">
        {stats.map(([key, n, text]) => (
          <div key={key} role="listitem" className={`stat ${key}`}><strong>{n}</strong>{text}</div>
        ))}
      </div>
      <p className="meta">
        {data.dataset && <>Dataset: {data.dataset}. </>}
        {data.scale && <>Scale {data.scale.mm_per_unit.toFixed(1)} mm/unit ± {(data.scale.rel_uncertainty * 100).toFixed(1)}%. </>}
        Bars: green = permitted range, line = measured value ± {k}σ uncertainty. "Needs human review" = that line reaches a limit, so the outcome rests on the point estimate.
      </p>
      {data.scale?.warnings?.map(w => <p key={w} className="near">Scale: {w}</p>)}
      <div className="scroll">
        <table>
          <thead>
            <tr><th>Check</th><th>Measured</th><th>Permitted</th><th>Margin</th><th>Outcome</th></tr>
          </thead>
          {data.checks.map(c => (
            <tbody key={c.id}>
              <tr>
                <td>
                  <strong>{c.id} {c.title}</strong>
                  {c.description && <div>{c.description}</div>}
                  <small>Clause {c.clause} · {c.elements.join(", ")}</small>
                </td>
                <td className="num">
                  {num(c.value)}{c.u != null && ` ± ${c.u.toFixed(1)}`} {c.unit}
                  <RangeBar c={c} k={k} />
                </td>
                <td className="num">{limitText(c.limit)} {c.unit}</td>
                <td className="num">{num(c.margin)}</td>
                <td>
                  <span className={`badge ${c.outcome}`}>{label[c.outcome]}</span>
                  {c.near_threshold && <span className="near">Uncertain: needs human review</span>}
                </td>
              </tr>
              <tr className="detail">
                <td colSpan={5}>
                  {[c.reason, c.method, c.note].filter(Boolean).join(" · ")}
                  <div className="evidence">
                    {c.evidence.map(p => <Evidence key={p} path={p} id={c.id} />)}
                  </div>
                </td>
              </tr>
            </tbody>
          ))}
        </table>
      </div>
      {!!data.meta?.assumptions?.length && (
        <section>
          <h2>Assumptions and assessor's clarifications</h2>
          <ul>{data.meta.assumptions.map(a => <li key={a}>{a}</li>)}</ul>
        </section>
      )}
    </main>
  );
}

const PAGES = [["", "New check"], ["#results", "Results"], ["#model", "3D model"], ["#pick", "Photos & runs"]] as const;

function Nav({ hash }: { hash: string }) {
  return (
    <header className="topbar">
      <nav className="in" aria-label="Main">
        <a className="brand" href="#">H3 BCA WC Compliance</a>
        <div className="tabs">
          {PAGES.map(([h, text]) => (
            <a key={h} href={h || "#"} aria-current={hash === h ? "page" : undefined}>{text}</a>
          ))}
        </div>
        {run && <span className="runpill">Run {run} <a href="/#results">Main run</a></span>}
      </nav>
    </header>
  );
}

function Root() {
  const [hash, setHash] = useState(location.hash);
  useEffect(() => {
    const f = () => setHash(location.hash);
    addEventListener("hashchange", f);
    return () => removeEventListener("hashchange", f);
  }, []);
  const page = PAGES.some(([h]) => h === hash) ? hash : "";
  return (
    <>
      <Nav hash={page} />
      {page === "#pick" ? <Picker /> : page === "#model" ? (
        <main className="wide">
          <h1>3D model</h1>
          <ModelView base={base} />
        </main>
      ) : page === "#results" ? <App /> : <Upload />}
    </>
  );
}

if (typeof document !== "undefined") createRoot(document.getElementById("root")!).render(<Root />);
