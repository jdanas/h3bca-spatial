import { useEffect, useRef, useState } from "react";
import type { Object3D, Vector3 } from "three";

// model.json, written by report.py (stage 5). All coordinates in room-frame mm: z = height above the floor.
type Wall = { normal: [number, number]; d: number }; // n·(x, y) = d, n points into the room
type Limit = { min?: number; max?: number };
type Outcome = "pass" | "fail" | "unable_to_assess";
export type Dim = {
  id: string; title: string; from: number[]; to: number[]; value: number; u: number;
  outcome: Outcome; near_threshold: boolean; limit: Limit;
  // added after v0.1.0; older model.json files lack them
  description?: string; clause?: string; elements?: string[]; margin?: number | null;
  anchor?: number[]; // the fitting, when the line was moved forward to a face in front of it (e.g. a ledge)
};
type Model = {
  points: number[]; groups: string[]; group: number[]; hull: number[];
  elements: Record<string, number[]>; walls: Record<string, Wall>;
  cameras: { names: string[]; xyz: number[] }; dimensions?: Dim[];
};

// Okabe–Ito: tells pass from fail for colour-blind viewers too. Colour is never the only cue: each verdict has a glyph and words.
export const COLORS = { pass: "#009E73", fail: "#D55E00", near: "#E69F00", na: "#8c959f" };
type V = Pick<Dim, "outcome" | "near_threshold">;
export const dimColor = (d: V) =>
  d.outcome === "unable_to_assess" ? COLORS.na : d.near_threshold ? COLORS.near : d.outcome === "pass" ? COLORS.pass : COLORS.fail;
export const verdict = (d: V): [glyph: string, words: string] =>
  d.outcome === "unable_to_assess" ? ["?", "Unable to assess"]
    : d.near_threshold ? ["!", d.outcome === "pass" ? "Passes, but needs human review (close to the limit)" : "Fails, but needs human review (close to the limit)"]
      : d.outcome === "pass" ? ["✓", "Passes"] : ["✗", "Fails"];
/** The Code's own way of writing a limit: "460 - 480", "750 min". */
export const codeLimit = ({ min, max }: Limit, unit = "") =>
  min != null && max != null ? `${min} - ${max}${unit}` : min != null ? `${min}${unit} min` : max != null ? `${max}${unit} max` : "";
export const dimText = (d: Dim) =>
  `${d.id} · ${d.value.toFixed(0)} ± ${d.u.toFixed(0)} mm (${codeLimit(d.limit)}) ${verdict(d)[0]}`;
/** "Measured 463 ± 10 mm from the side wall to the water closet (WC): 3 mm inside the limit." */
export function measuredText(d: Dim) {
  const [el, ref] = d.elements ?? [];
  const what = el && ref ? ` from the ${ref} to the ${el}` : "";
  const m = d.margin == null ? "" : `: ${Math.abs(d.margin).toFixed(0)} mm ${d.margin >= 0 ? "inside" : "outside"} the limit`;
  return `Measured ${d.value.toFixed(0)} ± ${d.u.toFixed(0)} mm${what}${m}.` +
    (d.near_threshold ? " The ± range overlaps the limit, so the verdict rests on the middle value." : "");
}

/** Axis for a range bar: covers the permitted range and value ± k·u, padded 25%.
 *  `pct` maps a value to 0–100 %; a missing min/max runs to the axis edge. */
export function barDomain(c: { value: number | null; u: number | null; limit: Limit }, k: number) {
  const v = c.value ?? 0, h = k * (c.u ?? 0);
  const marks = [v - h, v + h, ...[c.limit.min, c.limit.max].filter((x): x is number => x != null)];
  const lo0 = Math.min(...marks), hi0 = Math.max(...marks);
  const pad = Math.max((hi0 - lo0) * 0.25, 10);
  const lo = lo0 - pad, hi = hi0 + pad;
  const pct = (x: number) => ((x - lo) / (hi - lo)) * 100;
  return { pct, ok: [pct(c.limit.min ?? lo), pct(c.limit.max ?? hi)], err: [pct(v - h), pct(v + h)], dot: pct(v) };
}

/** Permitted range shaded with its limits ticked, the measured value as a dot, ± u as a fading band. */
export function RangeBar({ c, k, unit = "mm" }: { c: { value: number | null; u: number | null; limit: Limit; outcome: Outcome }; k: number; unit?: string }) {
  if (c.value == null) return null;
  const { ok, err, dot } = barDomain(c, k);
  const desc = `Measured ${c.value.toFixed(0)} ± ${(k * (c.u ?? 0)).toFixed(0)} ${unit}; permitted ${codeLimit(c.limit, ` ${unit}`)}`;
  return (
    <div className="bar" role="img" aria-label={desc} title={desc}>
      <span className="ok" style={{ left: `${ok[0]}%`, width: `${ok[1] - ok[0]}%` }} />
      {c.limit.min != null && <span className="tick" style={{ left: `${ok[0]}%` }}>{c.limit.min}</span>}
      {c.limit.max != null && <span className="tick" style={{ left: `${ok[1]}%` }}>{c.limit.max}</span>}
      <span className={`err ${c.outcome}`} style={{ left: `${err[0]}%`, width: `${err[1] - err[0]}%` }} />
      <span className={`dot ${c.outcome}`} style={{ left: `${dot}%` }} />
    </div>
  );
}

const GROUP_COLOR: Record<string, number> = { "": 0x8a939c, ceramic: 0xf0f0f0, flush: 0x2f8bff, soap: 0xff40ff, bar: 0xffc800, decoy: 0x5a6068 };
const LAYERS: [key: string, label: string, color: string, on: boolean][] = [
  ["dims", "Measurements and permitted ranges", COLORS.pass, true],
  ["hull", "Toilet (WC) shape", "#7fd3ff", true],
  ["flush", "Flush plate", "#2f8bff", true],
  ["soap", "Soap dispenser", "#ff40ff", true],
  ["bar", "Grab bar", "#ffc800", true],
  ["basin", "Basin", "#ffffff", true],
  ["side", "Side wall", "#ff7070", true],
  ["rear", "Rear surface (WC fixed to it)", "#70ff90", true],
  ["rear_wall", "Tiled rear wall", "#70a0ff", true],
  ["grid", "Floor (100 mm grid)", "#445060", true],
  ["points", "Reconstructed points", "#8a939c", false],
  ["cameras", "Photo positions (click one)", "#3ddc84", false],
];
const EVIDENCE = new Set(["points", "cameras"]);
// What each check measures between: everything else fades while it is shown
const INVOLVED: Record<string, string[]> = {
  "01": ["hull", "side"], "02": ["hull", "rear", "rear_wall"], "03": ["flush", "grid"], "04": ["soap", "grid"], "05": ["bar", "hull"],
};

export function ModelView({ base }: { base: string }) {
  const host = useRef<HTMLDivElement>(null);
  const apply = useRef<(shown: Record<string, boolean>, cur: string | null) => void>(() => {});
  const fly = useRef<(d: Dim | null) => void>(() => {});
  const [dims, setDims] = useState<Dim[]>([]);
  const [error, setError] = useState<string>();
  const [shown, setShown] = useState<Record<string, boolean>>(Object.fromEntries(LAYERS.map(([k, , , on]) => [k, on])));
  const [cur, setCur] = useState<number | null>(null); // index into dims while stepping through; null = all checks
  const [photo, setPhoto] = useState<string>();

  useEffect(() => {
    let stop = () => {};
    (async () => {
      const r = await fetch(`${base}model.json`);
      if (!r.ok) return setError(`No model.json for this run (HTTP ${r.status}). Rerun the pipeline: stage 5 writes it.`);
      const m: Model = await r.json();
      const THREE = await import("three");
      const { OrbitControls } = await import("three/examples/jsm/controls/OrbitControls.js");
      const { CSS2DRenderer, CSS2DObject } = await import("three/examples/jsm/renderers/CSS2DRenderer.js");
      const el = host.current!;
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x111418);
      const cam = new THREE.PerspectiveCamera(50, el.clientWidth / el.clientHeight, 10, 50000);
      cam.up.set(0, 0, 1);
      const ren = new THREE.WebGLRenderer({ antialias: true });
      ren.setPixelRatio(devicePixelRatio);
      ren.setSize(el.clientWidth, el.clientHeight);
      el.appendChild(ren.domElement);
      const labels = new CSS2DRenderer();
      labels.setSize(el.clientWidth, el.clientHeight);
      Object.assign(labels.domElement.style, { position: "absolute", top: "0", pointerEvents: "none" });
      el.appendChild(labels.domElement);
      const ctl = new OrbitControls(cam, ren.domElement);
      const V3 = (p: number[]) => new THREE.Vector3(p[0], p[1], p[2]);

      const cloud = (xyz: number[], color: number | number[], size: number, opacity = 1) => {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.Float32BufferAttribute(xyz, 3));
        const mat = new THREE.PointsMaterial({ size, sizeAttenuation: false, transparent: opacity < 1, opacity });
        if (Array.isArray(color)) { g.setAttribute("color", new THREE.Float32BufferAttribute(color, 3)); mat.vertexColors = true; }
        else mat.color = new THREE.Color(color);
        return new THREE.Points(g, mat);
      };
      const label = (text: string, at: Vector3, cls: string, color?: string) => {
        const div = document.createElement("div");
        div.className = cls;
        div.textContent = text;
        if (color) div.style.borderColor = color;
        const o = new CSS2DObject(div);
        o.position.copy(at);
        return o;
      };
      // The wall a point is closest to (its inward normal), for elevation views and for orienting height bands
      const walls = Object.values(m.walls);
      const nearestWall = (p: Vector3) => walls.length
        ? walls.reduce((a, b) => (Math.abs(p.x * a.normal[0] + p.y * a.normal[1] - a.d) <= Math.abs(p.x * b.normal[0] + p.y * b.normal[1] - b.d) ? a : b))
        : null;
      const rgb = m.group.flatMap(i => new THREE.Color(GROUP_COLOR[m.groups[i]] ?? 0x8a939c).toArray());
      const grid = new THREE.GridHelper(4000, 40, 0x445060, 0x2a323c);
      grid.rotation.x = Math.PI / 2;
      const cams = cloud(m.cameras.xyz, 0x3ddc84, 6);

      // Each detected item as a labelled solid over the points it was fitted to. Box axes snap to the room's walls
      // (the pipeline already assumes a rectangular room); sizes are the points' 5th–95th percentile extents.
      scene.add(new THREE.HemisphereLight(0xffffff, 0x404858, 2.2));
      const sun = new THREE.DirectionalLight(0xffffff, 1.6);
      sun.position.set(1500, -2500, 4000);
      scene.add(sun);
      const Z = new THREE.Vector3(0, 0, 1);
      const ref = m.walls.rear ?? m.walls.side ?? walls[0];
      const ax1 = new THREE.Vector3(ref?.normal[0] ?? 1, ref?.normal[1] ?? 0, 0), ax2 = Z.clone().cross(ax1);
      const vecs = (a: number[]) => Array.from({ length: a.length / 3 }, (_, i) => V3(a.slice(3 * i, 3 * i + 3)));
      const q = (v: number[], p: number) => { const s = [...v].sort((a, b) => a - b); return s[Math.round(p * (s.length - 1))]; };
      const span = (P: Vector3[], ax: Vector3, p = 0.05): [number, number] => { const v = P.map(x => x.dot(ax)); return [q(v, p), q(v, 1 - p)]; };
      const atLeast = ([a, b]: [number, number], min: number): [number, number] => (b - a >= min ? [a, b] : [(a + b) / 2 - min / 2, (a + b) / 2 + min / 2]);
      const mid = ([a, b]: [number, number]) => (a + b) / 2;
      const solidMat = (color: number, opacity = 1) =>
        new THREE.MeshStandardMaterial({ color, roughness: 0.55, transparent: opacity < 1, opacity, side: THREE.DoubleSide, depthWrite: opacity === 1 });
      const outline = (mesh: InstanceType<typeof THREE.Mesh>, color = 0x000000) =>
        mesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry, 30), new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.6 })));
      const part = (name: string, solid: InstanceType<typeof THREE.Mesh>, pts?: number[], color = 0xffffff) => {
        const g = new THREE.Group();
        g.add(solid);
        if (pts) g.add(cloud(pts, color, 3.5));
        const top = new THREE.Box3().setFromObject(solid);
        g.add(label(name, new THREE.Vector3(mid([top.min.x, top.max.x]), mid([top.min.y, top.max.y]), top.max.z + 100), "partlabel")); // clear of a check's "from …" label on the top
        return g;
      };
      /** Box spanning [a1]·ax1 × [a2]·ax2 × [z]·Z. */
      const box = (a1: [number, number], a2: [number, number], z: [number, number], color: number, opacity = 1) => {
        const mesh = new THREE.Mesh(new THREE.BoxGeometry(a1[1] - a1[0], a2[1] - a2[0], z[1] - z[0]), solidMat(color, opacity));
        mesh.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(ax1, ax2, Z));
        mesh.position.copy(ax1.clone().multiplyScalar(mid(a1)).addScaledVector(ax2, mid(a2)).addScaledVector(Z, mid(z)));
        outline(mesh);
        return mesh;
      };
      /** A wall-mounted fitting: its thinnest horizontal extent is its depth out of the wall. */
      const fitting = (P: Vector3[], color: number, depth: number, width = 60, z?: [number, number]) => {
        const s1 = span(P, ax1), s2 = span(P, ax2), thin1 = s1[1] - s1[0] < s2[1] - s2[0];
        return box(atLeast(s1, thin1 ? depth : width), atLeast(s2, thin1 ? width : depth), z ?? atLeast(span(P, Z), 40), color);
      };
      const all = vecs(m.points);
      const o: Record<string, Object3D> = { points: cloud(m.points, rgb, 2.5), cameras: cams };

      // Floor slab under the room's footprint, with the 100 mm grid on it
      const floorBox = box(span(all, ax1, 0.01), span(all, ax2, 0.01), [-12, -2], 0x2a323c);
      o.grid = new THREE.Group().add(floorBox, grid);

      // WC: the convex solid of its silhouette hull (lid/rim band, from the photos' outlines)
      if (m.hull.length >= 12) {
        const { ConvexGeometry } = await import("three/examples/jsm/geometries/ConvexGeometry.js");
        const wc = new THREE.Mesh(new ConvexGeometry(vecs(m.hull)), solidMat(0xf4f6f8, 0.92));
        outline(wc, 0x7fd3ff);
        o.hull = part("WC", wc);
      }
      const E = Object.fromEntries(Object.entries(m.elements).map(([k, v]) => [k, vecs(v)]));
      if (E.flush) o.flush = part("Flush plate", fitting(E.flush, GROUP_COLOR.flush, 15, 120), m.elements.flush, GROUP_COLOR.flush);
      if (E.soap) o.soap = part("Soap dispenser", fitting(E.soap, GROUP_COLOR.soap, 80, 100), m.elements.soap, GROUP_COLOR.soap);
      if (E.basin) { // only the rim has points: draw a 180 mm deep bowl block under it
        const top = q(E.basin.map(p => p.z), 0.95);
        o.basin = part("Basin", fitting(E.basin, 0xdfe4ea, 300, 400, [top - 180, top]), m.elements.basin, 0xdfe4ea);
      }
      if (E.bar) { // 32 mm tube along its long axis, at the fitted axis height (check 05's end point) when there is one
        const P = E.bar, s1 = span(P, ax1, 0.02), s2 = span(P, ax2, 0.02);
        const [along, across, s] = s1[1] - s1[0] > s2[1] - s2[0] ? [ax1, ax2, s1] : [ax2, ax1, s2];
        const z = m.dimensions?.find(d => d.id === "05")?.to[2] ?? q(P.map(p => p.z), 0.5);
        const tube = new THREE.Mesh(new THREE.CylinderGeometry(16, 16, s[1] - s[0], 24), solidMat(GROUP_COLOR.bar)); // ponytail: 16 mm = config bar_radius_mm; export it if datasets differ
        tube.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), along);
        tube.position.copy(along.clone().multiplyScalar(mid(s)).addScaledVector(across, q(P.map(p => p.dot(across)), 0.5)).addScaledVector(Z, z));
        o.bar = part("Grab bar", tube, m.elements.bar, GROUP_COLOR.bar);
      }
      // Walls cut to where their points are: width along the wall, floor to the top point (the ledge's top for the rear surface)
      const WALL_NAME: Record<string, string> = { side: "Side wall", rear: "Rear surface (ledge)", rear_wall: "Tiled rear wall" };
      for (const [k, w] of Object.entries(m.walls)) {
        const n = new THREE.Vector3(w.normal[0], w.normal[1], 0), t = Z.clone().cross(n);
        const near = all.filter(p => Math.abs(p.dot(n) - w.d) < 40);
        const [t0, t1] = near.length >= 20 ? span(near, t, 0.01) : [-1200, 1200];
        const h = near.length >= 20 ? q(near.map(p => p.z), 0.99) : 2400;
        const color = parseInt(LAYERS.find(l => l[0] === k)![2].slice(1), 16);
        const mesh = new THREE.Mesh(new THREE.PlaneGeometry(t1 - t0, h), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }));
        mesh.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(t, Z, n));
        mesh.position.copy(n.clone().multiplyScalar(w.d).addScaledVector(t, (t0 + t1) / 2).addScaledVector(Z, h / 2));
        outline(mesh, color);
        const g = new THREE.Group().add(mesh);
        g.add(label(WALL_NAME[k] ?? k, n.clone().multiplyScalar(w.d).addScaledVector(t, (t0 + t1) / 2).addScaledVector(Z, h + 40), "partlabel"));
        o[k] = g;
      }

      // Per check: the measured line (exactly its length), the permitted range as a translucent band along it,
      // and where it is measured from. One group per check, so the tour can show one at a time.
      const dimGroup = new THREE.Group();
      for (const d of m.dimensions ?? []) {
        const g = new THREE.Group();
        g.name = d.id;
        const color = new THREE.Color(dimColor(d));
        const [a, b] = [V3(d.from), V3(d.to)];
        const len = a.distanceTo(b), dir = b.clone().sub(a).normalize();
        // transparent + renderOrder 10 + no depth test: drawn after the translucent WC hull, which would otherwise cover it
        const mat = () => new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true });
        // A 6 mm tube, not a THREE.Line (WebGL lines are 1 px whatever linewidth says). Dashed when near a limit.
        const seg = (s: number, e: number) => {
          const t = new THREE.Mesh(new THREE.CylinderGeometry(6, 6, (e - s) * len, 8), mat());
          t.position.copy(a.clone().lerp(b, (s + e) / 2));
          t.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
          t.renderOrder = 10;
          g.add(t);
        };
        if (d.near_threshold) { const n = Math.max(3, Math.round(len / 40)); for (let i = 0; i < n; i++) seg(i / n, (i + 0.6) / n); }
        else seg(0, 1);
        for (const p of [a, b]) {
          const dot = new THREE.Mesh(new THREE.SphereGeometry(12), mat());
          dot.position.copy(p);
          dot.renderOrder = 10;
          g.add(dot);
        }
        // Dashed leader from the line's top back to the fitting it was carried forward from
        if (d.anchor) {
          const c = V3(d.anchor), L = b.distanceTo(c), u = c.clone().sub(b).normalize(), n = Math.max(2, Math.round(L / 30));
          for (let i = 0; i < n; i += 2) {
            const t = new THREE.Mesh(new THREE.CylinderGeometry(3, 3, L / n, 6), mat());
            t.position.copy(b.clone().addScaledVector(u, (i + 0.5) * L / n));
            t.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), u);
            t.renderOrder = 10;
            g.add(t);
          }
        }
        // Permitted band: from + dir·[min, max], 400 mm wide. Vertical checks lie parallel to the nearest wall,
        // horizontal ones lie flat. A min-only limit gets a 150 mm strip labelled "750 min".
        const lo = d.limit.min ?? 0, hi = d.limit.max ?? lo + 150;
        const w = Math.abs(dir.z) > 0.9
          ? (() => { const n = nearestWall(a.clone().lerp(b, 0.5)); return new THREE.Vector3(-(n?.normal[1] ?? 0), n?.normal[0] ?? 1, 0); })()
          : new THREE.Vector3(0, 0, 1).cross(dir).normalize();
        const corners = [[lo, -1], [hi, -1], [hi, 1], [lo, 1]].map(([t, s]) => a.clone().addScaledVector(dir, t).addScaledVector(w, s * 200));
        const band = new THREE.Mesh(
          new THREE.BufferGeometry().setFromPoints([0, 1, 2, 0, 2, 3].map(i => corners[i])),
          new THREE.MeshBasicMaterial({ color: COLORS.pass, transparent: true, opacity: d.limit.max == null ? 0.18 : 0.3, side: THREE.DoubleSide, depthWrite: false, depthTest: false }));
        band.renderOrder = 5;
        g.add(band);
        for (const x of [label(codeLimit(d.limit), corners[2].clone().lerp(corners[1], 0.5).addScaledVector(w, 40), "bandlabel"),
          label(`from ${d.elements?.[1] ?? "reference"}`, a, "datumlabel")]) { x.userData.single = true; g.add(x); }
        g.add(label(dimText(d), a.clone().lerp(b, 0.5), "dimlabel", dimColor(d)));
        dimGroup.add(g);
      }
      o.dims = dimGroup;
      for (const x of Object.values(o)) scene.add(x);

      // Visibility from the layer checkboxes, and fading of everything a shown check doesn't measure between
      apply.current = (shown, curId) => {
        for (const [k, obj] of Object.entries(o)) {
          if (k === "dims") {
            for (const g of obj.children) {
              const v = shown.dims && (curId == null || g.name === curId);
              g.traverse(x => (x.visible = v && (curId != null || !x.userData.single)));
            }
            continue;
          }
          obj.traverse(x => (x.visible = shown[k])); // CSS2D labels ignore a hidden parent, so set every child
          const fade = curId != null && !INVOLVED[curId]?.includes(k);
          obj.traverse(x => {
            const mat = (x as { material?: { opacity: number; transparent: boolean; needsUpdate: boolean; userData: Record<string, unknown> } }).material;
            if (!mat) return;
            mat.userData.base ??= [mat.opacity, mat.transparent];
            const [op, tr] = mat.userData.base as [number, boolean];
            if (mat.transparent !== (tr || fade)) { mat.transparent = tr || fade; mat.needsUpdate = true; }
            mat.opacity = fade ? op * 0.12 : op;
          });
        }
      };

      // Camera: the overview frames the WC; each check gets a fixed view square-on to it —
      // a near-plan view for floor distances (01, 02), a wall-facing elevation for heights (03–05).
      const target = new THREE.Box3().setFromObject(m.hull.length ? o.hull : o.points).getCenter(new THREE.Vector3());
      // From inside the room facing the rear wall, offset toward the room's middle so the side wall and the fittings
      // along the rear wall are all in view
      const toMiddle = Math.sign(mid(span(all, ax2, 0.01)) - target.dot(ax2)) || 1;
      const home = { pos: target.clone().addScaledVector(ax1, 2600).addScaledVector(ax2, 900 * toMiddle).addScaledVector(Z, 1500), at: target };
      ctl.target.copy(home.at);
      cam.position.copy(home.pos);
      ctl.update();
      let tween: { p0: Vector3; p1: Vector3; t0: Vector3; t1: Vector3; start: number } | null = null;
      fly.current = d => {
        let pos = home.pos, at = home.at;
        if (d) {
          const [a, b] = [V3(d.from), V3(d.to)];
          const len = Math.max(a.distanceTo(b), d.limit.max ?? (d.limit.min ?? 0) + 150); // fit the band too
          at = a.clone().addScaledVector(b.clone().sub(a).normalize(), len / 2);
          const n = nearestWall(at);
          const inward = new THREE.Vector3(n?.normal[0] ?? 1, n?.normal[1] ?? 0, 0);
          if (Math.abs(b.z - a.z) > a.distanceTo(b) * 0.9) pos = at.clone().addScaledVector(inward, Math.max(1200, len * 1.8));
          else { const h = Math.max(1400, len * 2.2); pos = at.clone().add(new THREE.Vector3(0, 0, h)).addScaledVector(b.clone().sub(a).normalize(), -0.3 * h); }
        }
        tween = { p0: cam.position.clone(), p1: pos.clone(), t0: ctl.target.clone(), t1: at.clone(), start: performance.now() };
      };

      // Click a camera dot → show the photo taken from there
      const ray = new THREE.Raycaster();
      ray.params.Points = { threshold: 40 };
      const onClick = (e: MouseEvent) => {
        if (!cams.visible) return;
        const b = ren.domElement.getBoundingClientRect();
        ray.setFromCamera(new THREE.Vector2(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1), cam);
        const hit = ray.intersectObject(cams)[0];
        if (hit?.index != null) setPhoto(m.cameras.names[hit.index]);
      };
      ren.domElement.addEventListener("click", onClick);
      const onResize = () => { cam.aspect = el.clientWidth / el.clientHeight; cam.updateProjectionMatrix(); ren.setSize(el.clientWidth, el.clientHeight); labels.setSize(el.clientWidth, el.clientHeight); };
      addEventListener("resize", onResize);
      ren.setAnimationLoop(() => {
        if (tween) {
          const t = Math.min(1, (performance.now() - tween.start) / 700), e = t * (2 - t);
          cam.position.lerpVectors(tween.p0, tween.p1, e);
          ctl.target.lerpVectors(tween.t0, tween.t1, e);
          if (t === 1) tween = null;
        }
        ctl.update(); ren.render(scene, cam); labels.render(scene, cam);
      });
      setDims(m.dimensions ?? []); // last: the effects below apply visibility once the objects exist
      stop = () => {
        ren.setAnimationLoop(null); removeEventListener("resize", onResize); ren.dispose();
        el.removeChild(ren.domElement); el.removeChild(labels.domElement);
      };
    })().catch((e: Error) => setError(e.message));
    return () => stop();
  }, [base]);

  const d = cur == null ? null : dims[cur];
  useEffect(() => apply.current(shown, d?.id ?? null), [shown, d, dims]);
  useEffect(() => fly.current(d), [d]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!dims.length) return;
      if (e.key === "ArrowRight") setCur(c => (c == null ? 0 : Math.min(dims.length - 1, c + 1)));
      else if (e.key === "ArrowLeft") setCur(c => (c ? c - 1 : null));
      else if (e.key === "Escape") setCur(null);
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [dims]);

  const layer = ([k, label, color]: (typeof LAYERS)[number]) => (
    <label key={k}><input type="checkbox" checked={shown[k]} onChange={() => setShown(s => ({ ...s, [k]: !s[k] }))} /><span className="sw" style={{ background: color }} />{label}</label>
  );
  return (
    <>
      {error && <p className="error">{error}</p>}
      <div className="model">
        <div className="stage">
          {dims.length > 0 && (
            <div className="tour" aria-live="polite">
              {d ? (
                <>
                  <small>Check {cur! + 1} of {dims.length}{d.clause && ` · BCA clause ${d.clause}`}</small>
                  <strong style={{ color: dimColor(d) }}>{verdict(d)[0]} {verdict(d)[1]}</strong>
                  <div className="ttl">{d.title}</div>
                  {d.description && <p>{d.description}</p>}
                  <p>{measuredText(d)}</p>
                </>
              ) : <p>Showing all {dims.length} checks. Step through them one at a time to see what each measures.</p>}
              <div className="nav">
                <button disabled={cur == null} onClick={() => setCur(c => (c ? c - 1 : null))}>◀ Prev</button>
                <button disabled={cur === dims.length - 1} onClick={() => setCur(c => (c == null ? 0 : c + 1))}>{cur == null ? "Step through ▶" : "Next ▶"}</button>
                {cur != null && <button onClick={() => setCur(null)}>Show all</button>}
              </div>
            </div>
          )}
          <div ref={host} className="canvas" />
        </div>
        <div className="layers">
          {dims.length > 0 && (
            <ul className="dimlist">
              {dims.map((x, i) => (
                <li key={x.id}>
                  <button onClick={() => setCur(i)} aria-pressed={cur === i} style={{ borderLeftColor: dimColor(x) }}>
                    <strong>{x.id} {x.title}</strong>
                    <span className="v" style={{ color: dimColor(x) }}>{verdict(x)[0]} {verdict(x)[1]}</span>
                    {x.value.toFixed(0)} ± {x.u.toFixed(0)} mm · allowed {codeLimit(x.limit, " mm")}
                    <RangeBar c={x} k={1} />
                  </button>
                </li>
              ))}
            </ul>
          )}
          <small>± is measurement uncertainty, not a tolerance: the Code allows none.</small>
          <h4>In the room</h4>
          {LAYERS.filter(l => !EVIDENCE.has(l[0])).map(layer)}
          <h4>Evidence: reconstruction</h4>
          {LAYERS.filter(l => EVIDENCE.has(l[0])).map(layer)}
          <small>Drag to rotate · right-drag to pan · scroll to zoom · ← → step through checks. The WC is white and shiny, so its shape comes from its outlines in many photos.</small>
        </div>
      </div>
      {photo && (
        <figure className="camphoto">
          <img src={base === "/out/" ? `/api/thumb/${encodeURIComponent(photo)}` : `${base}images/${encodeURIComponent(photo)}`} alt={`Photo ${photo}`} />
          <figcaption>{photo} <button onClick={() => setPhoto(undefined)}>Close</button></figcaption>
        </figure>
      )}
    </>
  );
}
