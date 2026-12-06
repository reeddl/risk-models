"use client";

/**
 * Decorative visuals that start when the user hits Run. They are not a chart of any model
 * output; once results arrive they settle to a level set by the portfolio's volatility.
 */
import * as React from "react";
import { cssColor, usePrefersReducedMotion } from "@/lib/visual-utils";

/** Layered sine waves on a canvas. `energy` 0..1 sets amplitude and speed. */
export function SineWaves({ energy, className }: { energy: number; className?: string }) {
  const ref = React.useRef<HTMLCanvasElement>(null);
  const energyRef = React.useRef(energy);
  const reduced = usePrefersReducedMotion();
  energyRef.current = energy;

  React.useEffect(() => {
    const canvas = ref.current!;
    const ctx = canvas.getContext("2d")!;
    let raf = 0;
    let t = 0;
    let e = energyRef.current;
    const colors = [cssColor("--wave-1", "#4f6bed"), cssColor("--wave-2", "#2bb3c0"), cssColor("--wave-3", "#9b5de5")];
    const waves = Array.from({ length: 9 }, (_, i) => ({
      color: colors[i % 3],
      freq: 0.006 + i * 0.0016,
      speed: 0.6 + (i % 4) * 0.35,
      phase: i * 1.3,
      amp: 0.18 + ((i * 37) % 10) / 40,
      alpha: 0.18 + (i % 3) * 0.12,
    }));

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = canvas.clientWidth * dpr;
      canvas.height = canvas.clientHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    const draw = () => {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      e += (energyRef.current - e) * 0.03;
      ctx.clearRect(0, 0, w, h);
      ctx.globalCompositeOperation = "source-over";
      for (const wv of waves) {
        ctx.beginPath();
        ctx.strokeStyle = wv.color;
        ctx.globalAlpha = wv.alpha * (0.5 + e * 0.6);
        ctx.lineWidth = 1.25 + e;
        const A = h * wv.amp * (0.25 + e * 0.75);
        for (let x = 0; x <= w; x += 3) {
          const env = Math.sin((Math.PI * x) / w);           // taper at the edges
          const y = h / 2
            + A * env * Math.sin(x * wv.freq + t * wv.speed + wv.phase)
            + A * 0.35 * env * Math.sin(x * wv.freq * 2.7 - t * wv.speed * 1.3);
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      t += reduced ? 0 : 0.012 + e * 0.03;
      raf = requestAnimationFrame(draw);
    };
    draw();
    return () => { cancelAnimationFrame(raf); ro.disconnect(); };
  }, [reduced]);

  return <canvas ref={ref} className={className} aria-hidden />;
}

