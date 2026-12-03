import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";

// The results.json contract. The pipeline writes it; this page only reads it.
type Check = {
  id: string;
  title: string;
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
type Results = { dataset?: string; scale?: { mm_per_unit: number; rel_uncertainty: number }; checks: Check[] };

const label = { pass: "Pass", fail: "Fail", unable_to_assess: "Unable to assess" };
const limitText = ({ min, max }: Check["limit"]) =>
  min != null && max != null ? `${min}–${max}` : min != null ? `≥ ${min}` : max != null ? `≤ ${max}` : "—";
const num = (v: number | null, unit = "") => (v == null ? "—" : `${v.toFixed(1)}${unit}`);

function App() {
  const [data, setData] = useState<Results>();
  const [error, setError] = useState<string>();
  useEffect(() => {
    fetch("/out/results.json")
      .then(r => (r.ok ? r.json() : Promise.reject(new Error(`results.json: HTTP ${r.status}`))))
      .then(setData, (e: Error) => setError(`${e.message}. Run the pipeline first, or start the viewer with the output folder.`));
  }, []);

  if (error) return <p className="error">{error}</p>;
  if (!data) return <p>Loading…</p>;
  return (
    <main>
      <h1>Accessible toilet: BCA compliance checks</h1>
      <p className="meta">
        {data.dataset && <>Dataset: {data.dataset}. </>}
        {data.scale && <>Scale {data.scale.mm_per_unit.toFixed(1)} mm/unit ± {(data.scale.rel_uncertainty * 100).toFixed(1)}%.</>}
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr><th>Check</th><th>Clause</th><th>Measured</th><th>Limit</th><th>Margin</th><th>Outcome</th></tr>
          </thead>
          {data.checks.map(c => (
            <tbody key={c.id}>
              <tr>
                <td>{c.id} {c.title}<br /><small>{c.elements.join(", ")}</small></td>
                <td>{c.clause}</td>
                <td className="num">{num(c.value)}{c.u != null && ` ± ${c.u.toFixed(1)}`} {c.unit}</td>
                <td className="num">{limitText(c.limit)} {c.unit}</td>
                <td className="num">{num(c.margin)}</td>
                <td>
                  <span className={`badge ${c.outcome}`}>{label[c.outcome]}</span>
                  {c.near_threshold && <span className="near">Near limit: uncertainty crosses it</span>}
                </td>
              </tr>
              <tr className="detail">
                <td colSpan={6}>
                  {[c.reason, c.method, c.note].filter(Boolean).join(" · ")}
                  <div className="evidence">
                    {c.evidence.map(p => (
                      <a key={p} href={`/out/${p}`} target="_blank" rel="noreferrer">
                        <img src={`/out/${p}`} alt={`Evidence for check ${c.id}: ${p}`} />
                      </a>
                    ))}
                  </div>
                </td>
              </tr>
            </tbody>
          ))}
        </table>
      </div>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
