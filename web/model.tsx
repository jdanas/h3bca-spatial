import { useEffect, useRef, useState } from "react";
import type { Object3D } from "three";

// model.json, written by report.py (stage 5). All coordinates in room-frame mm: z = height above the floor.
type Wall = { normal: [number, number]; d: number }; // n·(x, y) = d, n points into the room
export type Dim = {
  id: string; title: string; from: number[]; to: number[]; value: number; u: number;
  outcome: "pass" | "fail" | "unable_to_assess"; near_threshold: boolean;
};
type Model = {
  points: number[]; groups: string[]; group: number[]; hull: number[];
  elements: Record<string, number[]>; walls: Record<string, Wall>;
  cameras: { names: string[]; xyz: number[] }; dimensions?: Dim[];
};

export const dimColor = (d: Pick<Dim, "outcome" | "near_threshold">) =>
  d.outcome === "unable_to_assess" ? "#8c959f" : d.near_threshold ? "#d29922" : d.outcome === "pass" ? "#2da44e" : "#cf222e";
export const dimText = (d: Dim) =>
  `${d.id} · ${d.value.toFixed(0)} ± ${d.u.toFixed(0)} mm · ${d.outcome === "pass" ? "Pass" : "Fail"}${d.near_threshold ? " (needs review)" : ""}`;

const GROUP_COLOR: Record<string, number> = { "": 0x8a939c, ceramic: 0xf0f0f0, flush: 0x2f8bff, soap: 0xff40ff, bar: 0xffc800, decoy: 0x5a6068 };
const LAYERS: [key: string, label: string, color: string][] = [
  ["dims", "Measurements (green pass, red fail, amber needs human review)", "#2da44e"],
  ["points", "Sparse points (coloured by 3D label)", "#8a939c"],
  ["hull", "WC shape (visual-hull band)", "#7fd3ff"],
  ["flush", "Picked: flush plate", "#2f8bff"],
  ["soap", "Picked: soap dispenser", "#ff40ff"],
  ["bar", "Picked: grab bar", "#ffc800"],
  ["basin", "Picked: basin", "#ffffff"],
  ["side", "Side wall", "#ff7070"],
  ["rear", "Rear surface (WC fixed to it)", "#70ff90"],
  ["rear_wall", "Tiled rear wall", "#70a0ff"],
  ["cameras", "Camera positions (click one)", "#3ddc84"],
  ["grid", "Floor grid (100 mm)", "#445060"],
];

export function ModelView({ base }: { base: string }) {
  const host = useRef<HTMLDivElement>(null);
  const objs = useRef<Record<string, Object3D>>({});
  const focus = useRef<(d: Dim) => void>(() => {});
  const [dims, setDims] = useState<Dim[]>([]);
  const [error, setError] = useState<string>();
  const [shown, setShown] = useState<Record<string, boolean>>(Object.fromEntries(LAYERS.map(([k]) => [k, true])));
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

      const cloud = (xyz: number[], color: number | number[], size: number, opacity = 1) => {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.Float32BufferAttribute(xyz, 3));
        const mat = new THREE.PointsMaterial({ size, sizeAttenuation: false, transparent: opacity < 1, opacity });
        if (Array.isArray(color)) { g.setAttribute("color", new THREE.Float32BufferAttribute(color, 3)); mat.vertexColors = true; }
        else mat.color = new THREE.Color(color);
        return new THREE.Points(g, mat);
      };
      const wall = (w: Wall, color: number) => {
        const [nx, ny] = w.normal, p = new THREE.Vector3(w.d * nx, w.d * ny, 1200);
        const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2400, 2400),
          new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }));
        mesh.position.copy(p);
        mesh.lookAt(p.clone().add(new THREE.Vector3(nx, ny, 0)));
        return mesh;
      };
      const rgb = m.group.flatMap(i => new THREE.Color(GROUP_COLOR[m.groups[i]] ?? 0x8a939c).toArray());
      const grid = new THREE.GridHelper(4000, 40, 0x445060, 0x2a323c);
      grid.rotation.x = Math.PI / 2;
      const cams = cloud(m.cameras.xyz, 0x3ddc84, 6);
      const o: Record<string, Object3D> = {
        points: cloud(m.points, rgb, 2.5), hull: cloud(m.hull, 0x7fd3ff, 1.5, 0.35), cameras: cams, grid,
        ...Object.fromEntries(Object.entries(m.elements).map(([k, v]) => [k, cloud(v, GROUP_COLOR[k] ?? 0xffffff, 7)])),
        ...Object.fromEntries(Object.entries(m.walls).map(([k, w]) => [k, wall(w, parseInt(LAYERS.find(l => l[0] === k)![2].slice(1), 16))])),
      };
      // Each check as a line of exactly its measured length, drawn on top so the WC shape can't hide it
      const dimGroup = new THREE.Group();
      for (const d of m.dimensions ?? []) {
        const color = new THREE.Color(dimColor(d));
        const [a, b] = [new THREE.Vector3(...d.from), new THREE.Vector3(...d.to)];
        // A 6 mm tube, not a THREE.Line: WebGL draws lines 1 px wide whatever linewidth says.
        // transparent + renderOrder 10: drawn after the translucent WC hull, which would otherwise cover it
        const len = a.distanceTo(b);
        const line = new THREE.Mesh(new THREE.CylinderGeometry(6, 6, len, 8), new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true }));
        line.position.copy(a.clone().lerp(b, 0.5));
        line.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
        line.renderOrder = 10;
        dimGroup.add(line);
        for (const p of [a, b]) {
          const dot = new THREE.Mesh(new THREE.SphereGeometry(12), new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true }));
          dot.position.copy(p);
          dot.renderOrder = 10;
          dimGroup.add(dot);
        }
        const div = document.createElement("div");
        div.className = "dimlabel";
        div.textContent = dimText(d);
        div.style.borderColor = dimColor(d);
        const label = new CSS2DObject(div);
        label.position.copy(a.clone().lerp(b, 0.5));
        dimGroup.add(label);
      }
      o.dims = dimGroup;
      setDims(m.dimensions ?? []);
      for (const x of Object.values(o)) scene.add(x);
      objs.current = o;

      // Frame the WC (or everything, if there is no hull)
      const target = new THREE.Box3().setFromObject(m.hull.length ? o.hull : o.points).getCenter(new THREE.Vector3());
      ctl.target.copy(target);
      cam.position.set(target.x + 1800, target.y + 1800, target.z + 1400);
      ctl.update();
      focus.current = d => {
        const mid = new THREE.Vector3(...d.from).lerp(new THREE.Vector3(...d.to), 0.5);
        cam.position.add(mid.clone().sub(ctl.target)); // keep the viewing direction, move with the target
        ctl.target.copy(mid);
        ctl.update();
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
      ren.setAnimationLoop(() => { ctl.update(); ren.render(scene, cam); labels.render(scene, cam); });
      stop = () => {
        ren.setAnimationLoop(null); removeEventListener("resize", onResize); ren.dispose();
        el.removeChild(ren.domElement); el.removeChild(labels.domElement);
      };
    })().catch((e: Error) => setError(e.message));
    return () => stop();
  }, [base]);

  const toggle = (k: string) => setShown(s => {
    const v = !s[k];
    objs.current[k]?.traverse(x => (x.visible = v)); // CSS2D labels ignore a hidden parent, so set every child
    return { ...s, [k]: v };
  });

  return (
    <>
      {error && <p className="error">{error}</p>}
      <div className="model">
        <div ref={host} className="canvas" />
        <div className="layers">
          {dims.length > 0 && (
            <ul className="dimlist">
              {dims.map(d => (
                <li key={d.id}>
                  <button onClick={() => focus.current(d)} style={{ borderLeftColor: dimColor(d) }} title="Centre the view on this measurement">
                    <strong>{dimText(d)}</strong><br />{d.title}
                  </button>
                </li>
              ))}
            </ul>
          )}
          {LAYERS.map(([k, label, color]) => (
            <label key={k}><input type="checkbox" checked={shown[k]} onChange={() => toggle(k)} /><span className="sw" style={{ background: color }} />{label}</label>
          ))}
          <small>Drag to rotate · right-drag to pan · scroll to zoom. Sparse points, not a mesh: the WC is white and shiny, so its shape comes from its outlines in many photos.</small>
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
