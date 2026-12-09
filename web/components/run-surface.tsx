"use client";

/**
 * The 3D surface in the run sequence. Its shape comes from the holdings: each position
 * raises a hill (long) or digs a pit (short) sized by its weight, on top of a convex bowl.
 * The camera starts close in and pulls back, and the biggest holdings get ticker labels.
 * It is decoration, not a chart of any model output.
 */
import * as React from "react";
import * as THREE from "three";
import { cssColor } from "@/lib/visual-utils";

export type Holding = { ticker: string; w: number };

const ease = (x: number) => 1 - Math.pow(1 - Math.min(Math.max(x, 0), 1), 3);

export function RunSurface({ holdings, seed, startedAt, reduced, className }: {
  holdings: Holding[];
  seed: number;
  startedAt: number;
  reduced: boolean;
  className?: string;
}) {
  const mount = React.useRef<HTMLDivElement>(null);
  const labelsRef = React.useRef<HTMLDivElement>(null);

  React.useEffect(() => {
    const el = mount.current!;
    const labelLayer = labelsRef.current!;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      return; // no WebGL: the 2D layers carry the show
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);

    // Holdings on a golden-angle spiral, biggest near the middle.
    const maxW = Math.max(...holdings.map((h) => Math.abs(h.w)), 1e-9);
    const spin = (seed % 360) * (Math.PI / 180);
    const bumps = [...holdings]
      .sort((a, b) => Math.abs(b.w) - Math.abs(a.w))
      .map((h, i) => {
        const r = 0.45 + 2.1 * Math.sqrt((i + 0.6) / Math.max(holdings.length, 1));
        const a = spin + i * 2.39996;
        return { ...h, x: r * Math.cos(a), z: r * Math.sin(a), amp: 1.5 * (h.w / maxW), s: 0.38 + 0.32 * Math.sqrt(Math.abs(h.w) / maxW) };
      });
    const shape = (x: number, z: number) => {
      let y = 0.07 * (x * x + 0.7 * z * z) - 1.2; // convex bowl
      for (const b of bumps) {
        const dx = x - b.x, dz = z - b.z;
        y += b.amp * Math.exp(-(dx * dx + dz * dz) / (2 * b.s * b.s));
      }
      return y;
    };

    const N = 72;
    const geo = new THREE.PlaneGeometry(7, 7, N, N);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const base = Float32Array.from(pos.array as Float32Array);
    const shaped = new Float32Array(pos.count);
    for (let i = 0; i < pos.count; i++) shaped[i] = shape(base[i * 3], base[i * 3 + 2]);
    const colors = new Float32Array(pos.count * 3);
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));

    const c1 = new THREE.Color(cssColor("--wave-1", "#4f6bed"));
    const c2 = new THREE.Color(cssColor("--wave-2", "#2bb3c0"));
    const c3 = new THREE.Color(cssColor("--wave-3", "#9b5de5"));
    const tmp = new THREE.Color();

    const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.28, side: THREE.DoubleSide }));
    const wireMat = new THREE.LineBasicMaterial({ color: c2, transparent: true, opacity: 0.45 });
    const wire = new THREE.LineSegments(new THREE.WireframeGeometry(geo), wireMat);
    const group = new THREE.Group();
    group.add(mesh, wire);
    scene.add(group);

    // Labels for the biggest holdings, placed above each peak (or pit).
    const labelled = bumps.slice(0, 12);
    const tags = labelled.map((b, i) => {
      const d = document.createElement("div");
      d.className = "run-tag";
      d.textContent = `${b.ticker}${b.w < 0 ? " ▾" : ""}`;
      d.style.transitionDelay = `${i * 90}ms`;
      labelLayer.appendChild(d);
      return d;
    });
    const v = new THREE.Vector3();

    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      renderer.setSize(w, h, false);
      renderer.domElement.style.width = "100%";
      renderer.domElement.style.height = "100%";
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(el);

    let raf = 0;
    const tick = () => {
      const t = reduced ? 8 : (performance.now() - startedAt) / 1000;
      // Pull back from a close, low view to the full surface over the first 2.8 s.
      const k = ease(t / 2.8);
      const narrow = camera.aspect < 0.8 ? 1.5 : 1;
      camera.position.set(0, (0.5 + 5.2 * k) * narrow, (1.6 + 6.4 * k) * narrow);
      camera.lookAt(0, -0.4 + 0.2 * k, 0);

      // The holdings rise out of a flat ripple, then keep breathing.
      const grow = ease((t - 0.6) / 2.4);
      const arr = pos.array as Float32Array;
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < pos.count; i++) {
        const x = base[i * 3], z = base[i * 3 + 2];
        const r = Math.sqrt(x * x + z * z);
        const ripple = 0.16 * Math.sin(r * 2.6 - t * 2.4) * Math.exp(-r * 0.25) * (1.2 - grow);
        const y = -1.2 + (shaped[i] + 1.2) * grow + ripple + 0.05 * Math.sin(x * 1.3 + t) * Math.cos(z - t * 0.8);
        arr[i * 3 + 1] = y;
        if (y < lo) lo = y;
        if (y > hi) hi = y;
      }
      const span = hi - lo || 1;
      for (let i = 0; i < pos.count; i++) {
        const u = (arr[i * 3 + 1] - lo) / span;
        if (u < 0.5) tmp.copy(c1).lerp(c2, u * 2);
        else tmp.copy(c2).lerp(c3, (u - 0.5) * 2);
        colors[i * 3] = tmp.r; colors[i * 3 + 1] = tmp.g; colors[i * 3 + 2] = tmp.b;
      }
      pos.needsUpdate = true;
      (geo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
      wire.geometry.dispose();
      wire.geometry = new THREE.WireframeGeometry(geo);
      group.rotation.y = 0.35 + t * 0.12;
      group.updateMatrixWorld();
      renderer.render(scene, camera);

      // Place the labels over their peaks once the surface has mostly formed.
      const show = t > 2.6;
      const w = el.clientWidth, h = el.clientHeight;
      labelled.forEach((b, i) => {
        const peak = -1.2 + (shape(b.x, b.z) + 1.2) * grow;
        v.set(b.x, peak + (b.w < 0 ? -0.25 : 0.3), b.z).applyMatrix4(group.matrixWorld).project(camera);
        const tag = tags[i];
        const onScreen = v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05;
        tag.style.transform = `translate(${((v.x + 1) / 2) * w}px, ${((1 - v.y) / 2) * h}px) translate(-50%, -50%)`;
        tag.dataset.show = show && onScreen ? "1" : "0";
      });

      if (!reduced) raf = requestAnimationFrame(tick);
    };
    tick();

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      geo.dispose();
      wire.geometry.dispose();
      (mesh.material as THREE.Material).dispose();
      wireMat.dispose();
      renderer.dispose();
      el.removeChild(renderer.domElement);
      tags.forEach((d) => d.remove());
    };
  }, [holdings, seed, startedAt, reduced]);

  return (
    <div className={className} aria-hidden>
      <div ref={mount} className="absolute inset-0" />
      <div ref={labelsRef} className="pointer-events-none absolute inset-0 overflow-hidden" />
    </div>
  );
}
