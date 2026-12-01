"use client";

/**
 * Decorative visuals that start when the user hits Run. They are not a chart of any model
 * output; once results arrive they settle to a level set by the portfolio's volatility.
 */
import * as React from "react";
import * as THREE from "three";
import { cssColor, usePrefersReducedMotion } from "@/lib/visual-utils";

/** A rotating, rippling convex surface (three.js). */
export function ConvexitySurface({ energy, curvature = 1, className }: { energy: number; curvature?: number; className?: string }) {
  const mount = React.useRef<HTMLDivElement>(null);
  const live = React.useRef({ energy, curvature });
  const reduced = usePrefersReducedMotion();
  live.current = { energy, curvature };

  React.useEffect(() => {
    const el = mount.current!;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      return; // no WebGL: the waves carry the show
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
    camera.position.set(0, 5.2, 7.4);
    camera.lookAt(0, -0.2, 0);

    const N = 64;
    const geo = new THREE.PlaneGeometry(6, 6, N, N);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const base = Float32Array.from(pos.array as Float32Array);
    const colors = new Float32Array(pos.count * 3);
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));

    const c1 = new THREE.Color(cssColor("--wave-1", "#4f6bed"));
    const c2 = new THREE.Color(cssColor("--wave-2", "#2bb3c0"));
    const c3 = new THREE.Color(cssColor("--wave-3", "#9b5de5"));
    const tmp = new THREE.Color();

    const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.22, side: THREE.DoubleSide }));
    const wire = new THREE.LineSegments(new THREE.WireframeGeometry(geo), new THREE.LineBasicMaterial({ vertexColors: false, color: c1, transparent: true, opacity: 0.35 }));
    const group = new THREE.Group();
    group.add(mesh);
    group.add(wire);
    scene.add(group);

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

    let raf = 0, t = 0, e = live.current.energy, k = live.current.curvature;
    const tick = () => {
      e += (live.current.energy - e) * 0.03;
      k += (live.current.curvature - k) * 0.03;
      const arr = pos.array as Float32Array;
      let zmin = Infinity, zmax = -Infinity;
      for (let i = 0; i < pos.count; i++) {
        const x = base[i * 3], z = base[i * 3 + 2];
        const r = Math.sqrt(x * x + z * z);
        const bowl = 0.09 * k * (x * x + 0.6 * z * z) - 1.1;       // convex "smile"
        const ripple = (0.12 + 0.45 * e) * Math.sin(r * 2.4 - t * 2.2) * Math.exp(-r * 0.18);
        const skew = 0.25 * e * Math.sin(x * 1.1 + t * 1.3) * Math.cos(z * 0.9 - t);
        const y = bowl + ripple + skew;
        arr[i * 3 + 1] = y;
        if (y < zmin) zmin = y;
        if (y > zmax) zmax = y;
      }
      const span = zmax - zmin || 1;
      for (let i = 0; i < pos.count; i++) {
        const u = (arr[i * 3 + 1] - zmin) / span;
        if (u < 0.5) tmp.copy(c1).lerp(c2, u * 2);
        else tmp.copy(c2).lerp(c3, (u - 0.5) * 2);
        colors[i * 3] = tmp.r; colors[i * 3 + 1] = tmp.g; colors[i * 3 + 2] = tmp.b;
      }
      pos.needsUpdate = true;
      (geo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
      wire.geometry.dispose();
      wire.geometry = new THREE.WireframeGeometry(geo);
      group.rotation.y = t * 0.18;
      renderer.render(scene, camera);
      t += reduced ? 0 : 0.01 + e * 0.02;
      raf = requestAnimationFrame(tick);
    };
    tick();

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      geo.dispose();
      wire.geometry.dispose();
      (mesh.material as THREE.Material).dispose();
      (wire.material as THREE.Material).dispose();
      renderer.dispose();
      el.removeChild(renderer.domElement);
    };
  }, [reduced]);

  return <div ref={mount} className={className} aria-hidden />;
}
