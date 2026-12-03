// Read-only viewer for the pipeline output. Usage: bun serve.ts [output_dir]   (default: out)
import { resolve, sep } from "node:path";
import index from "./index.html";

/** Absolute path of `rel` inside `root`, or null if it escapes root (../, absolute paths). */
export function inside(root: string, rel: string): string | null {
  const base = resolve(root);
  const p = resolve(base, rel);
  return p.startsWith(base + sep) ? p : null;
}

if (import.meta.main) {
  const root = resolve(process.argv[2] ?? "out");
  const server = Bun.serve({
    port: Number(process.env.PORT ?? 3000),
    routes: {
      "/": index,
      "/out/*": async req => {
        let p: string | null = null;
        try {
          p = inside(root, decodeURIComponent(new URL(req.url).pathname.slice("/out/".length)));
        } catch {} // malformed %-encoding → 404
        const f = p ? Bun.file(p) : null;
        return f && (await f.exists()) ? new Response(f) : new Response("Not found", { status: 404 });
      },
    },
  });
  console.log(`Viewer: ${server.url}  (reading ${root})`);
}
