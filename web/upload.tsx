import { useEffect, useState } from "react";

type Settings = { cols: number; rows: number; square_mm: number; board_top_mm: number; lid: "closed" | "raised" };
type Run = { id: string; photos: number; state: "running" | "done" | "failed" | "interrupted" };

// Mirrors the stage list in run.py
export const STAGES = ["1", "2", "3a", "3b", "4", "5"];

/** The stage run.py is on, from its log ("== stage 3a detection (YOLOE)"): step number (1-based) and name. */
export function stageOf(log: string): { step: number; name: string } | null {
  const all = [...log.matchAll(/^== stage (\S+) (.+?)(?:: cached)?$/gm)];
  const m = all.at(-1);
  return m ? { step: STAGES.indexOf(m[1]) + 1, name: m[2] } : null;
}

const isPhotoOrZip = (f: File) => /\.(jpe?g|png|zip)$/i.test(f.name);

/** Files from a drop, walking into dropped folders (Finder folder drag). */
async function droppedFiles(dt: DataTransfer): Promise<File[]> {
  const walk = async (e: FileSystemEntry | null): Promise<File[]> => {
    if (!e) return [];
    if (e.isFile) return [await new Promise<File>((ok, no) => (e as FileSystemFileEntry).file(ok, no))];
    const r = (e as FileSystemDirectoryEntry).createReader(), out: File[] = [];
    // readEntries returns at most 100 per call; empty batch = done
    for (let b: FileSystemEntry[]; (b = await new Promise((ok, no) => r.readEntries(ok, no))).length;)
      for (const x of b) out.push(...(await walk(x)));
    return out;
  };
  const entries = [...dt.items].map(i => i.webkitGetAsEntry());
  return (await Promise.all(entries.map(walk))).flat();
}

export function Upload() {
  const [defaults, setDefaults] = useState<Settings>();
  const [serverless, setServerless] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const [over, setOver] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string>();
  const [watch, setWatch] = useState<string>(); // run id whose progress is shown
  const [state, setState] = useState<Run["state"]>();
  const [log, setLog] = useState("");

  useEffect(() => {
    fetch("/api/upload").then(r => (r.ok ? r.json() : Promise.reject()))
      .then(setDefaults, () => setServerless(true));
    // A run already going (page reloaded mid-run): show its progress
    fetch("/api/runs").then(r => r.json()).then((rs: Run[]) => {
      const r = rs.find(x => x.state === "running");
      if (r) setWatch(r.id);
    }, () => {});
  }, []);

  useEffect(() => {
    if (!watch) return;
    const tick = async () => {
      const r = (await fetch("/api/runs").then(r => r.json(), () => [])).find((x: Run) => x.id === watch);
      setLog(await fetch(`/out/runs/${watch}/log.txt`).then(r => (r.ok ? r.text() : ""), () => ""));
      setState(r?.state);
      if (r?.state === "done") location.href = `?run=${encodeURIComponent(watch)}#results`;
    };
    tick();
    const t = setInterval(tick, 2000);
    return () => clearInterval(t);
  }, [watch]);

  if (serverless) return (
    <main>
      <h1>Check a toilet from photos</h1>
      <p className="error">Uploading needs the Bun server: <code>bun web/serve.ts out</code>, then open http://localhost:3000.</p>
      <p><a href="#results">See the results of the last run</a></p>
    </main>
  );
  if (!defaults) return <main><p>Loading…</p></main>;

  const add = (fs: File[]) => {
    const ok = fs.filter(isPhotoOrZip);
    setError(ok.length < fs.length ? `Skipped ${fs.length - ok.length} files that aren't JPEG, PNG or zip` : undefined);
    setFiles(cur => [...cur, ...ok]);
  };
  const photos = files.filter(f => !/\.zip$/i.test(f.name)).length, zips = files.length - photos;
  const mb = files.reduce((s, f) => s + f.size, 0) / 1e6;

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    for (const f of files) form.append("photos", f, f.name);
    setSending(true);
    setError(undefined);
    try {
      const r = await fetch("/api/upload", { method: "POST", body: form });
      const j = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
      if (!r.ok) return setError(j.error);
      setLog("");
      setState("running");
      setWatch(j.id);
    } catch (err) {
      setError(`Upload failed: ${(err as Error).message}`);
    } finally {
      setSending(false);
    }
  }

  if (watch) {
    const st = stageOf(log);
    const failed = state === "failed" || state === "interrupted";
    return (
      <main>
        <h1>{failed ? "The run stopped" : "Checking your photos"}</h1>
        <p className="lead">Run {watch}. This takes about 3–5 minutes; the first run also downloads the detector model.</p>
        {!failed && (
          <>
            <progress max={STAGES.length} value={st ? st.step - 0.5 : 0} aria-label="Pipeline progress" />
            <p><strong>{st ? `Stage ${st.step} of ${STAGES.length}: ${st.name}` : "Starting…"}</strong></p>
          </>
        )}
        {failed && (
          <p className="error">
            Failed{st && ` in stage ${st.step} of ${STAGES.length} (${st.name})`}. Common causes: the chessboard wasn't found
            (check the corner count and that it's flat and in view), or too few overlapping photos for a 3D model.
          </p>
        )}
        <pre className="log">{log.trim().split("\n").slice(failed ? -15 : -6).join("\n") || "…"}</pre>
        <p>
          <a href={`/out/runs/${encodeURIComponent(watch)}/log.txt`} target="_blank" rel="noreferrer">Full log</a>
          {failed && <> · <button onClick={() => { setWatch(undefined); setFiles([]); }}>Try again</button></>}
        </p>
      </main>
    );
  }

  return (
    <main>
      <h1>Check a toilet from photos</h1>
      <p className="lead">
        Drop the photos of one accessible toilet: a folder, a zip, or the photos themselves. You get the five BCA checks
        and a 3D model. Take many overlapping photos from all around the room, with the chessboard flat on the floor.
      </p>
      <form onSubmit={submit}>
        <label
          className={`drop ${over ? "over" : ""}`}
          onDragOver={e => { e.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)}
          onDrop={async e => { e.preventDefault(); setOver(false); add(await droppedFiles(e.dataTransfer)); }}
        >
          <input type="file" multiple accept="image/jpeg,image/png,.zip" onChange={e => { add([...(e.target.files ?? [])]); e.target.value = ""; }} />
          {files.length
            ? <strong>{photos} photos{zips ? ` + ${zips} zip` : ""} · {mb.toFixed(0)} MB</strong>
            : <strong>Drop photos, a folder or a zip here</strong>}
          <span>or click to choose files</span>
        </label>
        {files.length > 0 && <button type="button" onClick={() => setFiles([])}>Clear</button>}

        <fieldset>
          <legend>This toilet's setup</legend>
          <label>Chessboard inner corners
            <span className="pair">
              <input name="cols" type="number" min={2} max={30} required defaultValue={defaults.cols} aria-label="Columns" /> ×
              <input name="rows" type="number" min={2} max={30} required defaultValue={defaults.rows} aria-label="Rows" />
            </span>
            <small>Corners where 4 squares meet, not squares: an 8 × 8 board has 7 × 7.</small>
          </label>
          <label>Square size (mm)
            <input name="square_mm" type="number" min={5} max={200} step={0.1} required defaultValue={defaults.square_mm} />
            <small>Measure it with a ruler. Every check scales with this number.</small>
          </label>
          <label>Board top above floor (mm)
            <input name="board_top_mm" type="number" min={0} max={300} step={1} required defaultValue={defaults.board_top_mm} />
            <small>Board thickness, plus any slope of the floor under it.</small>
          </label>
          <label>WC lid in the photos
            <select name="lid" defaultValue={defaults.lid}>
              <option value="closed">Closed</option>
              <option value="raised">Raised</option>
            </select>
          </label>
        </fieldset>

        {error && <p className="error">{error}</p>}
        <button className="primary" disabled={!files.length || sending}>
          {sending ? "Uploading…" : "Check compliance"}
        </button>
      </form>
    </main>
  );
}
