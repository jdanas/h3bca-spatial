import { useEffect, useState } from "react";

type Photo = { name: string; tags: string[] };
type Run = { id: string; photos: number; state: "running" | "done" | "failed" | "interrupted" };

export const TAG_LABEL: Record<string, string> = { ceramic: "WC/basin", flush: "flush", soap: "soap", bar: "grab bar", board: "chessboard" };
// What each check needs in the picked photos, mirroring geometry.py. Every check also needs the chessboard (scale).
const NEEDS: Record<string, string[]> = { "01": ["ceramic"], "02": ["ceramic"], "03": ["flush", "ceramic"], "04": ["soap", "ceramic"], "05": ["bar", "ceramic"] };
// min: below this the check can't run (2 = min_views; 1 board view gives a scale). good: about what the full dataset had.
// ponytail: rough guide from one dataset; a repeatability study would give real numbers
const MIN: Record<string, number> = { board: 1, ceramic: 2, flush: 2, soap: 2, bar: 2 };
const GOOD: Record<string, number> = { board: 2, ceramic: 15, flush: 5, soap: 5, bar: 5 };

export type Level = "missing" | "thin" | "ok";
const rank: Record<Level, number> = { missing: 0, thin: 1, ok: 2 };

/** Per check: how many picked photos show each element it needs, and the worst level among them. */
export function coverage(photos: Photo[], picked: Set<string>, checkIds: string[]) {
  const count: Record<string, number> = {};
  for (const p of photos) if (picked.has(p.name)) for (const t of p.tags) count[t] = (count[t] ?? 0) + 1;
  const level = (t: string): Level => ((count[t] ?? 0) < MIN[t] ? "missing" : (count[t] ?? 0) < GOOD[t] ? "thin" : "ok");
  return checkIds.map(id => {
    const needs = ["board", ...(NEEDS[id.slice(0, 2)] ?? [])].map(t => ({ tag: t, n: count[t] ?? 0, good: GOOD[t], level: level(t) }));
    return { id, needs, level: needs.reduce<Level>((w, x) => (rank[x.level] < rank[w] ? x.level : w), "ok") };
  });
}

const LEVEL_TEXT: Record<Level, string> = { missing: "Will be unable to assess", thin: "Few views: less reliable", ok: "Enough views" };

export function Picker() {
  const [data, setData] = useState<{ photos: Photo[]; checks: { id: string; title: string }[] }>();
  const [error, setError] = useState<string>();
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [runs, setRuns] = useState<Run[]>([]);
  const [log, setLog] = useState("");

  useEffect(() => {
    fetch("/api/photos")
      .then(async r => (r.ok ? r.json() : Promise.reject(new Error((await r.json().catch(() => ({}))).error ?? `HTTP ${r.status}`))))
      .then(d => { setData(d); setPicked(new Set(d.photos.map((p: Photo) => p.name))); },
        (e: Error) => setError(`${e.message}. The picker needs the Bun server: bun web/serve.ts out`));
  }, []);

  const running = runs.find(r => r.state === "running");
  useEffect(() => {
    const tick = () => fetch("/api/runs").then(r => r.json()).then(setRuns, () => {});
    tick();
    if (!running) return;
    const t = setInterval(async () => {
      tick();
      setLog(await fetch(`/out/runs/${running.id}/log.txt`).then(r => r.text(), () => ""));
    }, 3000);
    return () => clearInterval(t);
  }, [running?.id]);

  if (error) return <main><p className="error">{error}</p></main>;
  if (!data) return <main><p>Loading photos…</p></main>;
  const cov = coverage(data.photos, picked, data.checks.map(c => c.id));
  const toggle = (n: string) => setPicked(s => { const t = new Set(s); t.has(n) ? t.delete(n) : t.add(n); return t; });
  const pickWhere = (f: (p: Photo) => boolean) => setPicked(new Set(data.photos.filter(f).map(p => p.name)));

  async function run() {
    const r = await fetch("/api/runs", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ photos: [...picked] }) });
    const j = await r.json();
    if (!r.ok) return alert(j.error);
    setLog("");
    setRuns(await fetch("/api/runs").then(r => r.json()));
  }

  return (
    <main>
      <p><a href="#">← Results</a></p>
      <h1>Pick photos to assess</h1>
      <p className="lead">
        Tick the photos to use, then run the full pipeline on just those (about 1–3 minutes). One photo can't be judged alone:
        the checks need a 3D model, so each element must appear in several overlapping photos, plus the chessboard for scale.
      </p>

      <div className="toolbar">
        <strong>{picked.size} of {data.photos.length} selected</strong>
        <button onClick={() => pickWhere(() => true)}>All</button>
        <button onClick={() => pickWhere(() => false)}>None</button>
        <button onClick={() => pickWhere(p => p.tags.length > 0)}>Only photos with fittings</button>
        <button className="primary" disabled={!picked.size || !!running} onClick={run}>
          {running ? "Running…" : `Run on ${picked.size} photos`}
        </button>
      </div>

      <div className="scroll">
        <table>
          <thead><tr><th>Check</th><th>Photos showing what it needs (picked / about enough)</th><th>Coverage</th></tr></thead>
          <tbody>
            {cov.map(c => (
              <tr key={c.id}>
                <td>{c.id.slice(0, 2)} {data.checks.find(x => x.id === c.id)?.title}</td>
                <td>{c.needs.map(x => <span key={x.tag} className={`chip ${x.level}`}>{TAG_LABEL[x.tag]} {x.n}/{x.good}</span>)}</td>
                <td><span className={`lvl ${c.level}`}>{LEVEL_TEXT[c.level]}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="meta">
        Counts come from detector hits in each photo (full run), so they are a guide. "WC/basin" can't tell the two apart in 2D.
        Too few overlapping photos can also stop the 3D model from forming at all; keep neighbouring shots together.
      </p>

      {runs.length > 0 && (
        <section>
          <h2>Runs</h2>
          <ul className="runs">
            {runs.map(r => (
              <li key={r.id}>
                {r.id} · {r.photos} photos · <span className={`state ${r.state}`}>{r.state}</span>
                {r.state === "done" && <> · <a href={`?run=${r.id}#`}>View results</a></>}
                {" · "}<a href={`/out/runs/${r.id}/log.txt`} target="_blank" rel="noreferrer">Log</a>
              </li>
            ))}
          </ul>
          {running && <pre className="log">{log.split("\n").slice(-8).join("\n") || "Starting…"}</pre>}
        </section>
      )}

      <div className="grid">
        {data.photos.map(p => (
          <button key={p.name} className={`photo ${picked.has(p.name) ? "on" : ""}`} aria-pressed={picked.has(p.name)} onClick={() => toggle(p.name)}>
            <img src={`/api/thumb/${encodeURIComponent(p.name)}`} alt={`Photo ${p.name}`} loading="lazy" />
            <span className="num">#{p.name.match(/(\d+)\.\w+$/)?.[1]}</span>
            <span className="tags">{p.tags.map(t => <span key={t} className="chip">{TAG_LABEL[t] ?? t}</span>)}</span>
          </button>
        ))}
      </div>
    </main>
  );
}
