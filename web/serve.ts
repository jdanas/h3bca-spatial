// Viewer for the pipeline output, plus a photo picker that reruns the pipeline on a subset.
// Usage: bun serve.ts [output_dir]   (default: out)
// Reads/serves only inside output_dir; subset runs go to output_dir/runs/<id>/.
// PIPELINE_PY sets the Python command (default: the uv command from the README).
import { mkdir, readdir, symlink } from "node:fs/promises";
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

const photoNum = (n: string) => Number(n.match(/(\d+)\.\w+$/)?.[1] ?? 0);

if (import.meta.main) {
  const ROOT = resolve(import.meta.dir, ".."); // project root: config/, run.py
  const out = resolve(process.argv[2] ?? "out");
  const PY = (process.env.PIPELINE_PY ?? "uv run --python 3.12 --with-requirements requirements.txt python").split(" ");
  const dsPath = `${ROOT}/config/dataset.toml`;
  const ds = Bun.TOML.parse(await Bun.file(dsPath).text()) as any;
  const rawDir = resolve(ROOT, ds.images.dir);
  const json = async (p: string) => { const f = Bun.file(p); return (await f.exists()) ? f.json() : null; };
  let running: { id: string; proc: Bun.Subprocess } | null = null;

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

  async function startRun(picked: string[]) {
    const id = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    const d = `${out}/runs/${id}`;
    await mkdir(`${d}/images`, { recursive: true });
    await mkdir(`${d}/segment`, { recursive: true });
    for (const n of picked) await symlink(`${rawDir}/${n}`, `${d}/images/${n}`);
    await Bun.write(`${d}/picks.json`, JSON.stringify(picked));
    const dsText = await Bun.file(dsPath).text(); // reread: config edits apply without a server restart
    await Bun.write(`${d}/dataset.toml`, dsText.replace(/^dir\s*=.*$/m, `dir = ${JSON.stringify(`${d}/images`)}`));
    // Reuse the full run's YOLOE detections (per photo, so a subset is exact): skips stage 3a and the model download.
    const inst = await json(`${out}/segment/instances.json`);
    if (inst) {
      const sub = Object.fromEntries(picked.filter(n => inst[n]).map(n => [n, {
        ...inst[n], masks: inst[n].masks.map(({ point_ids, ...m }: any) => m),
      }]));
      await Bun.write(`${d}/segment/instances.json`, JSON.stringify(sub));
    }
    const log = Bun.file(`${d}/log.txt`);
    const proc = Bun.spawn([...PY, "run.py", `${d}/dataset.toml`, "config/rules.toml", d], { cwd: ROOT, stdout: log, stderr: log });
    running = { id, proc };
    proc.exited.then(async code => {
      await Bun.write(`${d}/exit.json`, JSON.stringify({ code }));
      if (running?.id === id) running = null;
    });
    return id;
  }

  const server = Bun.serve({
    port: Number(process.env.PORT ?? 3000),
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
          if (running) return Response.json({ error: `Run ${running.id} is still going` }, { status: 409 });
          const all = new Set(await listPhotos());
          const picked = ((await req.json().catch(() => ({}))).photos ?? []) as unknown[];
          // Trust boundary: only names from the photo folder, so nothing else ends up in a path
          if (!picked.length || !picked.every(n => typeof n === "string" && all.has(n)))
            return Response.json({ error: "Send {photos: [names from /api/photos]}" }, { status: 400 });
          return Response.json({ id: await startRun([...new Set(picked as string[])]) });
        },
      },
    },
  });
  console.log(`Viewer: ${server.url}  (reading ${out}, photos from ${rawDir})`);
}
