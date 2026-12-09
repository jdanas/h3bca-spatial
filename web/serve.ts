// Viewer for the pipeline output, an upload page that runs the pipeline on new photos,
// and a photo picker that reruns it on a subset of the configured dataset.
// Usage: bun serve.ts [output_dir]   (default: out)
// Reads/serves only inside output_dir; uploads and subset runs go to output_dir/runs/<id>/.
// PIPELINE_PY sets the Python command. Default: the uv command from the README if uv is installed, else the project's
// .venv (README "without uv"), else python3.
import { closeSync, existsSync, openSync } from "node:fs";
import { lstat, mkdir, readdir, rename, rm, symlink } from "node:fs/promises";
import { resolve, sep } from "node:path";
import index from "./index.html";

/** Absolute path of `rel` inside `root`, or null if it escapes root (../, absolute paths). */
export function inside(root: string, rel: string): string | null {
  const base = resolve(root);
  const p = resolve(base, rel);
  return p.startsWith(base + sep) ? p : null;
}

/** Element groups a photo shows, from YOLOE masks (instances.json). A rough guide for picking, not a verdict:
 *  minConf is the pipeline's own [segment] conf, so the picker counts the masks stage 3 actually votes with. */
export function photoTags(inst: Record<string, { masks: { group: string; conf: number }[] }>, minConf: number) {
  const out: Record<string, string[]> = {};
  for (const [name, v] of Object.entries(inst))
    out[name] = [...new Set(v.masks.filter(m => m.conf >= minConf && m.group !== "decoy").map(m => m.group))].sort();
  return out;
}

/** Safe file name for an uploaded photo, or null if it isn't a photo the pipeline reads.
 *  Drops folders, macOS "._" resource forks and anything outside [A-Za-z0-9_.-]. */
export function photoName(name: string): string | null {
  const b = name.split(/[\\/]/).pop() ?? "";
  return b.startsWith("._") || !/\.(jpe?g|png)$/i.test(b) ? null : b.replace(/[^\w.-]/g, "_");
}

/** dataset.toml text with each `key = ...` line set to a new value (TOML and JSON agree on numbers, strings, arrays). */
export function setKeys(toml: string, kv: Record<string, unknown>) {
  for (const [k, v] of Object.entries(kv)) {
    const re = new RegExp(`^${k}\\s*=.*$`, "m");
    if (!re.test(toml)) throw new Error(`dataset.toml has no ${k}`);
    toml = toml.replace(re, `${k} = ${JSON.stringify(v)}`);
  }
  return toml;
}

/** Per-toilet settings from the upload form, or an error. Trust boundary: these end up in dataset.toml. */
export function uploadSettings(f: FormData): { error: string } | Record<string, unknown> {
  const n = (k: string, lo: number, hi: number, int = false) => {
    const v = Number(f.get(k));
    return Number.isFinite(v) && v >= lo && v <= hi && (!int || Number.isInteger(v)) ? v : null;
  };
  const cols = n("cols", 2, 30, true), rows = n("rows", 2, 30, true);
  const square = n("square_mm", 5, 200), top = n("board_top_mm", 0, 300), lid = f.get("lid");
  if (cols == null || rows == null) return { error: "Inner corners: whole numbers from 2 to 30" };
  if (square == null) return { error: "Square size: 5–200 mm" };
  if (top == null) return { error: "Board top above floor: 0–300 mm" };
  if (lid !== "closed" && lid !== "raised") return { error: "Lid: closed or raised" };
  return { inner_corners: [cols, rows], square_mm: square, board_top_above_floor_mm: top, lid };
}

const photoNum = (n: string) => Number(n.match(/(\d+)\.\w+$/)?.[1] ?? 0);

if (import.meta.main) {
  const ROOT = resolve(import.meta.dir, ".."); // project root: config/, run.py
  const out = resolve(process.argv[2] ?? "out");
  const venv = `${ROOT}/.venv/bin/python`; // ponytail: macOS/Linux layout; on Windows set PIPELINE_PY
  const PY = (process.env.PIPELINE_PY ?? (Bun.which("uv") ? "uv run --python 3.12 --with-requirements requirements.txt python"
    : existsSync(venv) ? venv : "python3")).split(" ");
  console.log(`pipeline python: ${PY.join(" ")}`);
  const dsPath = `${ROOT}/config/dataset.toml`;
  const ds = Bun.TOML.parse(await Bun.file(dsPath).text()) as any;
  const rawDir = resolve(ROOT, ds.images.dir);
  const json = async (p: string) => { const f = Bun.file(p); return (await f.exists()) ? f.json() : null; };
  let running: { id: string; proc: Bun.Subprocess } | null = null;
  let preparing = false; // an upload is being unpacked; no second run may start meanwhile
  const busy = () => (running ? `Run ${running.id} is still going` : preparing ? "Another upload is being prepared" : null);
  const newRun = async () => {
    const id = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    await mkdir(`${out}/runs/${id}/images`, { recursive: true });
    return { id, d: `${out}/runs/${id}` };
  };

  const listPhotos = async () =>
    (await readdir(rawDir).catch(() => [])).filter(n => /\.(jpe?g|png)$/i.test(n)).sort((a, b) => photoNum(a) - photoNum(b));

  async function runs() {
    const ids = (await readdir(`${out}/runs`).catch(() => [])).sort().reverse();
    return Promise.all(ids.map(async id => {
      const d = `${out}/runs/${id}`, exit = await json(`${d}/exit.json`), picks = (await json(`${d}/picks.json`)) ?? [];
      const state = running?.id === id ? "running" : exit == null ? "interrupted" : exit.code === 0 ? "done" : "failed";
      return { id, photos: picks.length, state };
    }));
  }

  /** Writes the run's dataset.toml (photos in d/images, plus any settings) and starts run.py on it. */
  async function launch(id: string, d: string, settings: Record<string, unknown> = {}) {
    const dsText = await Bun.file(dsPath).text(); // reread: config edits apply without a server restart
    await Bun.write(`${d}/dataset.toml`, setKeys(dsText, { dir: `${d}/images`, ...settings }));
    // One append-mode fd for both streams: two separate opens each write from offset 0, and COLMAP's stderr
    // overwrote run.py's "== stage" lines that the upload page reads progress from
    const log = openSync(`${d}/log.txt`, "a");
    const proc = Bun.spawn([...PY, "run.py", `${d}/dataset.toml`, "config/rules.toml", d], { cwd: ROOT, stdout: log, stderr: log });
    running = { id, proc };
    proc.exited.then(async code => {
      closeSync(log);
      await Bun.write(`${d}/exit.json`, JSON.stringify({ code }));
      if (running?.id === id) running = null;
    });
  }

  async function startRun(picked: string[]) {
    const { id, d } = await newRun();
    await mkdir(`${d}/segment`, { recursive: true });
    for (const n of picked) await symlink(`${rawDir}/${n}`, `${d}/images/${n}`);
    await Bun.write(`${d}/picks.json`, JSON.stringify(picked));
    // Reuse the full run's YOLOE detections (per photo, so a subset is exact): skips stage 3a and the model download.
    const inst = await json(`${out}/segment/instances.json`);
    if (inst) {
      const sub = Object.fromEntries(picked.filter(n => inst[n]).map(n => [n, {
        ...inst[n], masks: inst[n].masks.map(({ point_ids, ...m }: any) => m),
      }]));
      await Bun.write(`${d}/segment/instances.json`, JSON.stringify(sub));
    }
    await launch(id, d);
    return id;
  }

  /** Uploaded photos and zips → d/images (photos only, unique safe names), then a full run with the form's settings. */
  async function startUpload(files: File[], settings: Record<string, unknown>) {
    const { id, d } = await newRun();
    const names: string[] = [];
    const add = async (name: string, write: (to: string) => Promise<unknown>) => {
      const safe = photoName(name);
      if (!safe) return;
      const n = names.includes(safe) ? `${names.length}_${safe}` : safe; // same name in two folders
      await write(`${d}/images/${n}`);
      names.push(n);
    };
    for (const f of files) {
      if (!/\.zip$/i.test(f.name)) { await add(f.name, to => Bun.write(to, f)); continue; }
      const zip = `${d}/upload.zip`, tmp = `${d}/unzipped`;
      await Bun.write(zip, f);
      // -j: no folders, so no ../ or symlinked-folder escapes; -n: never overwrite, so nothing is written through a symlink.
      // ponytail: -j -n keeps only the first of two same-named photos in different zip folders
      await Bun.spawn(["unzip", "-j", "-n", "-qq", zip, "-d", tmp], { stdout: "ignore", stderr: "ignore" }).exited;
      for (const n of await readdir(tmp).catch(() => [])) {
        if ((await lstat(`${tmp}/${n}`)).isFile()) await add(n, to => rename(`${tmp}/${n}`, to));
      }
      await rm(tmp, { recursive: true, force: true });
      await rm(zip, { force: true });
    }
    if (names.length < 3) {
      await rm(d, { recursive: true, force: true });
      return { error: `Found ${names.length} JPEG/PNG photos; the 3D model needs many overlapping photos (the sample set has 116)` };
    }
    await Bun.write(`${d}/picks.json`, JSON.stringify(names));
    await launch(id, d, settings);
    return { id };
  }

  const server = Bun.serve({
    port: Number(process.env.PORT ?? 3000),
    maxRequestBodySize: 4 * 1024 ** 3, // a phone's photo set as a zip; local use only
    idleTimeout: 255, // seconds: unpacking a big zip can take a while
    routes: {
      "/": index,
      "/out/*": async req => {
        let p: string | null = null;
        try {
          p = inside(out, decodeURIComponent(new URL(req.url).pathname.slice("/out/".length)));
        } catch {} // malformed %-encoding → 404
        const f = p ? Bun.file(p) : null;
        return f && (await f.exists()) ? new Response(f) : new Response("Not found", { status: 404 });
      },
      "/api/photos": async () => {
        const names = await listPhotos();
        if (!names.length) return Response.json({ error: `No photos in ${rawDir}` }, { status: 404 });
        const tags = photoTags((await json(`${out}/segment/instances.json`)) ?? {}, ds.segment?.conf ?? 0.15);
        const boards = Object.keys((await json(`${out}/scale.json`))?.views ?? {});
        const rules = Bun.TOML.parse(await Bun.file(`${ROOT}/config/rules.toml`).text()) as any;
        return Response.json({
          photos: names.map(name => ({ name, tags: [...(tags[name] ?? []), ...(boards.includes(name) ? ["board"] : [])] })),
          checks: rules.check.map((c: any) => ({ id: c.id, title: c.title })),
        });
      },
      "/api/thumb/:name": async req => {
        const name = req.params.name;
        if (!(await listPhotos()).includes(name)) return new Response("Not found", { status: 404 });
        const thumb = `${out}/thumbs/${name}`;
        if (!(await Bun.file(thumb).exists())) {
          await mkdir(`${out}/thumbs`, { recursive: true });
          // ponytail: sips is macOS-only; elsewhere this fails and the full photo is served
          await Bun.spawn(["sips", "-Z", "360", `${rawDir}/${name}`, "--out", thumb], { stdout: "ignore", stderr: "ignore" }).exited.catch(() => 1);
        }
        const f = Bun.file(thumb);
        return new Response((await f.exists()) ? f : Bun.file(`${rawDir}/${name}`));
      },
      "/api/runs": {
        GET: async () => Response.json(await runs()),
        POST: async req => {
          const b = busy();
          if (b) return Response.json({ error: b }, { status: 409 });
          const all = new Set(await listPhotos());
          const picked = ((await req.json().catch(() => ({}))).photos ?? []) as unknown[];
          // Trust boundary: only names from the photo folder, so nothing else ends up in a path
          if (!picked.length || !picked.every(n => typeof n === "string" && all.has(n)))
            return Response.json({ error: "Send {photos: [names from /api/photos]}" }, { status: 400 });
          return Response.json({ id: await startRun([...new Set(picked as string[])]) });
        },
      },
      "/api/upload": {
        // The form's defaults: this dataset's settings, as a starting point for the next toilet
        GET: () => Response.json({
          cols: ds.chessboard.inner_corners[0], rows: ds.chessboard.inner_corners[1], square_mm: ds.chessboard.square_mm,
          board_top_mm: ds.chessboard.board_top_above_floor_mm, lid: ds.elements.lid,
        }),
        POST: async req => {
          const b = busy();
          if (b) return Response.json({ error: b }, { status: 409 });
          preparing = true;
          try {
            const form = await req.formData();
            const settings = uploadSettings(form);
            if ("error" in settings) return Response.json(settings, { status: 400 });
            const files = form.getAll("photos").filter((f): f is File => f instanceof File);
            const r = await startUpload(files, settings);
            return Response.json(r, { status: "error" in r ? 400 : 200 });
          } finally {
            preparing = false;
          }
        },
      },
    },
  });
  console.log(`Viewer: ${server.url}  (reading ${out}, photos from ${rawDir})`);
}
