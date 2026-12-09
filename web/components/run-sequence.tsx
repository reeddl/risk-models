"use client";

/**
 * The full-screen sequence that plays while the models run. Everything here is decoration
 * built from what was typed in (tickers and sizes); none of it is a model result.
 *
 * Timeline (seconds): 0-2.8 the camera pulls back from the waves into a matrix of falling
 * tickers and the holdings' surface rises; 2.6 on, tickers label their peaks; 3-7 Monte Carlo
 * paths fan out along the bottom; 4.4 on, a network of holdings -> factors -> risk measures
 * lights up. It lasts at least `minMs`, and longer if the run itself takes longer.
 */
import * as React from "react";
import dynamic from "next/dynamic";
import { X } from "lucide-react";
import { SineWaves } from "@/components/sine-waves";
import { VisualBoundary } from "@/components/visual-boundary";
import type { Holding } from "@/components/run-surface";
import { cssColor, usePrefersReducedMotion } from "@/lib/visual-utils";

// three.js is heavy, so the surface loads only when a run starts.
const RunSurface = dynamic(() => import("@/components/run-surface").then((m) => m.RunSurface), { ssr: false });

const STEPS = ["Fetching three years of prices", "Fitting the factor model", "Simulating VaR and CVaR", "Running 16 stress scenarios", "Checking liquidity"];
const FACTORS = ["Market", "Size", "Value", "Momentum", "Quality", "Low vol", "Sector"];
const OUTPUTS = ["VaR", "Stress", "Liquidity"];

function hash(s: string) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}
function rng(seed: number) {
  let a = seed || 1;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const clamp01 = (x: number) => Math.min(Math.max(x, 0), 1);
const ease = (x: number) => 1 - Math.pow(1 - clamp01(x), 3);

/** Matrix rain, Monte Carlo fan and the factor network, drawn on one 2D canvas. */
function Overlay2D({ holdings, seed, startedAt, reduced }: { holdings: Holding[]; seed: number; startedAt: number; reduced: boolean }) {
  const ref = React.useRef<HTMLCanvasElement>(null);

  React.useEffect(() => {
    const canvas = ref.current!;
    const ctx = canvas.getContext("2d")!;
    const col = [cssColor("--wave-1", "#4f6bed"), cssColor("--wave-2", "#2bb3c0"), cssColor("--wave-3", "#9b5de5")];
    const rand = rng(seed);
    const tickers = holdings.map((h) => h.ticker);
    const glyphs = [...tickers, "0", "1", "%", "σ", "β", "Δ", "VaR", "+", "−", "∑"];

    let W = 0, H = 0;
    type Drop = { x: number; y: number; v: number; s: string; a: number };
    let drops: Drop[] = [];
    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      W = canvas.clientWidth; H = canvas.clientHeight;
      canvas.width = W * dpr; canvas.height = H * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const cols = Math.ceil(W / 44);
      drops = Array.from({ length: cols }, (_, i) => ({
        x: i * 44 + 10, y: -rand() * H, v: 40 + rand() * 90, s: glyphs[Math.floor(rand() * glyphs.length)], a: 0.25 + rand() * 0.5,
      }));
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    // Monte Carlo paths: daily steps whose spread grows with the book's concentration.
    const conc = Math.sqrt(holdings.reduce((s, h) => s + h.w * h.w, 0)) || 0.3;
    const PATHS = 70, STEPS_N = 120;
    const paths = Array.from({ length: PATHS }, () => {
      const p = [0];
      for (let i = 1; i <= STEPS_N; i++) p.push(p[i - 1] + (rand() - 0.5 + (rand() - 0.5)) * (0.7 + conc));
      return p;
    });
    const finals = paths.map((p) => p[STEPS_N]).sort((a, b) => a - b);
    const tail = finals[Math.floor(PATHS * 0.05)];
    const spread = Math.max(...finals.map(Math.abs), 1);

    // Network: up to 8 holdings -> factors -> risk measures, with weights from the seed.
    const ins = [...holdings].sort((a, b) => Math.abs(b.w) - Math.abs(a.w)).slice(0, 8).map((h) => h.ticker);
    const edges1 = ins.flatMap((_, i) => FACTORS.map((_, j) => ({ i, j, w: rand() })));
    const edges2 = FACTORS.flatMap((_, j) => OUTPUTS.map((_, k) => ({ j, k, w: rand() })));

    let raf = 0, last = performance.now();
    const draw = () => {
      const now = performance.now();
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;
      const t = reduced ? 8 : (now - startedAt) / 1000;
      ctx.clearRect(0, 0, W, H);
      const narrow = W < 768;

      // 1. Matrix rain, strongest as the camera pulls back, then dimmed behind everything else.
      const rain = 0.25 + 0.6 * ease(t / 1.6) - 0.35 * ease((t - 3) / 2);
      ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      for (const d of drops) {
        d.y += d.v * dt * (reduced ? 0 : 1);
        if (d.y > H + 20) { d.y = -20 - rand() * 200; d.s = glyphs[Math.floor(rand() * glyphs.length)]; }
        for (let k = 0; k < 6; k++) {
          ctx.globalAlpha = Math.max(rain, 0) * d.a * (1 - k / 6);
          ctx.fillStyle = k === 0 ? "#e6fff4" : col[1];
          ctx.fillText(k === 0 ? d.s : glyphs[(((k + Math.floor(d.y / 18)) % glyphs.length) + glyphs.length) % glyphs.length].slice(0, 1), d.x, d.y - k * 16);
        }
      }

      // 2. Monte Carlo fan along the bottom band.
      const mc = ease((t - 3) / 2.6);
      if (mc > 0) {
        const x0 = W * (narrow ? 0.06 : 0.05), x1 = W * (narrow ? 0.94 : 0.62);
        const yMid = H * (narrow ? 0.8 : 0.78), yAmp = H * (narrow ? 0.1 : 0.13);
        const upto = Math.floor(STEPS_N * mc);
        const fade = 1 - 0.5 * ease((t - 7) / 1.5);
        ctx.lineWidth = 1;
        paths.forEach((p, i) => {
          ctx.beginPath();
          ctx.strokeStyle = p[STEPS_N] <= tail ? "#ff6b6b" : col[i % 3];
          ctx.globalAlpha = (p[STEPS_N] <= tail ? 0.7 : 0.22) * fade;
          for (let s = 0; s <= upto; s++) {
            const x = x0 + ((x1 - x0) * s) / STEPS_N, y = yMid - (p[s] / spread) * yAmp;
            if (s === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
          ctx.stroke();
        });
        if (mc > 0.95) {
          const y = yMid - (tail / spread) * yAmp;
          ctx.globalAlpha = 0.8 * fade;
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = "#ff6b6b";
          ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = "#ff9b9b";
          ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
          ctx.textAlign = "left";
          ctx.fillText(`${PATHS} simulated paths · worst 5%`, x0, y + 16);
        }
      }

      // 3. Factor network, on the right on wide screens and across the top on phones.
      const nn = ease((t - 4.4) / 1.4);
      if (nn > 0 && ins.length) {
        const box = narrow
          ? { x: W * 0.08, y: H * 0.1, w: W * 0.84, h: H * 0.22 }
          : { x: W * 0.68, y: H * 0.16, w: W * 0.27, h: H * 0.56 };
        const layers = [ins, FACTORS, OUTPUTS];
        const pt = (l: number, i: number) => {
          const n = layers[l].length;
          const a = (i + 0.5) / n, b = l / 2;
          return narrow ? { x: box.x + a * box.w, y: box.y + b * box.h } : { x: box.x + b * box.w, y: box.y + a * box.h };
        };
        ctx.lineWidth = 1;
        const drawEdge = (p: { x: number; y: number }, q: { x: number; y: number }, w: number, phase: number, c: string) => {
          ctx.globalAlpha = 0.08 + 0.22 * w * nn;
          ctx.strokeStyle = c;
          ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke();
          const f = ((t * 0.7 + phase) % 1 + 1) % 1;
          if (w > 0.55) {
            ctx.globalAlpha = 0.9 * nn;
            ctx.fillStyle = "#ffffff";
            ctx.beginPath(); ctx.arc(p.x + (q.x - p.x) * f, p.y + (q.y - p.y) * f, 1.6, 0, Math.PI * 2); ctx.fill();
          }
        };
        edges1.forEach((e) => drawEdge(pt(0, e.i), pt(1, e.j), e.w, e.w * 3, col[0]));
        const out = ease((t - 5.6) / 1.2);
        if (out > 0) edges2.forEach((e) => drawEdge(pt(1, e.j), pt(2, e.k), e.w * out, e.w * 5, col[2]));
        ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
        layers.forEach((layer, l) => {
          const vis = l === 2 ? out : nn;
          layer.forEach((label, i) => {
            const p = pt(l, i);
            ctx.globalAlpha = vis;
            ctx.fillStyle = col[l];
            ctx.beginPath(); ctx.arc(p.x, p.y, l === 2 ? 5 : 3.5, 0, Math.PI * 2); ctx.fill();
            ctx.fillStyle = "#e8ecf6";
            ctx.textAlign = narrow ? "center" : l === 0 ? "right" : l === 2 ? "left" : "center";
            const dx = narrow ? 0 : l === 0 ? -8 : l === 2 ? 9 : 0;
            const dy = narrow ? (l === 0 ? -9 : l === 2 ? 16 : -8) : l === 1 ? -8 : 4;
            if (!(narrow && l === 1)) ctx.fillText(label, p.x + dx, p.y + dy);
          });
        });
      }
      ctx.globalAlpha = 1;
      if (!reduced) raf = requestAnimationFrame(draw);
    };
    draw();
    return () => { cancelAnimationFrame(raf); ro.disconnect(); };
  }, [holdings, seed, startedAt, reduced]);

  return <canvas ref={ref} className="absolute inset-0 h-full w-full" aria-hidden />;
}

export function RunSequence({ holdings, ready, minMs = 8000, onFinish }: {
  holdings: Holding[];
  /** True once the run has returned, so the sequence may end. */
  ready: boolean;
  minMs?: number;
  onFinish: () => void;
}) {
  const reduced = usePrefersReducedMotion();
  const [startedAt] = React.useState(() => performance.now());
  const [elapsed, setElapsed] = React.useState(0);
  const [skipped, setSkipped] = React.useState(false);
  const [leaving, setLeaving] = React.useState(false);
  const seed = React.useMemo(() => hash(holdings.map((h) => `${h.ticker}:${h.w.toFixed(3)}`).join("|")), [holdings]);
  const length = reduced ? 0 : minMs;

  React.useEffect(() => {
    const t = setInterval(() => setElapsed(performance.now() - startedAt), 100);
    return () => clearInterval(t);
  }, [startedAt]);

  // Leave once the minimum time has passed (or Skip was pressed) and the results are in.
  React.useEffect(() => {
    if (!leaving && ready && (elapsed >= length || skipped)) setLeaving(true);
  }, [ready, elapsed, length, skipped, leaving]);
  // Fade out, then hand over.
  React.useEffect(() => {
    if (!leaving) return;
    const t = setTimeout(onFinish, 650);
    return () => clearTimeout(t);
  }, [leaving, onFinish]);

  React.useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setSkipped(true);
    window.addEventListener("keydown", onKey);
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => { window.removeEventListener("keydown", onKey); document.body.style.overflow = prev; };
  }, []);

  const sec = elapsed / 1000;
  const progress = length ? Math.min(elapsed / length, ready ? 1 : 0.97) : ready ? 1 : 0.5;
  const step = Math.min(Math.floor((elapsed / Math.max(length, 1)) * STEPS.length), STEPS.length - 1);
  const label = ready && (elapsed >= length || skipped) ? "Done" : skipped ? "Finishing up" : elapsed >= length ? "Still running" : STEPS[step];
  const waves = 1 - ease((sec - 0.4) / 1.6);

  return (
    <div
      className="run-sequence fixed inset-0 z-50 overflow-hidden bg-[#05070d] text-[#e8ecf6]"
      data-leaving={leaving ? "1" : "0"}
      role="dialog"
      aria-modal="true"
      aria-label="Running the risk models"
    >
      <div className="run-zoom absolute inset-0">
        <VisualBoundary><Overlay2D holdings={holdings} seed={seed} startedAt={startedAt} reduced={reduced} /></VisualBoundary>
        <VisualBoundary><RunSurface holdings={holdings} seed={seed} startedAt={startedAt} reduced={reduced} className="absolute inset-0" /></VisualBoundary>
        {waves > 0.01 && (
          <div className="absolute inset-0" style={{ opacity: waves, transform: `scale(${1 - 0.55 * (1 - waves)})` }}>
            <VisualBoundary><SineWaves energy={1} className="h-full w-full" /></VisualBoundary>
          </div>
        )}
      </div>

      <div className="absolute top-0 right-0 left-0 flex items-start justify-between p-4 sm:p-6">
        <div className="text-xs tracking-wide text-white/60">
          <div className="font-mono">RISK RUN · {holdings.length} POSITION{holdings.length === 1 ? "" : "S"}</div>
        </div>
        <button
          onClick={() => setSkipped(true)}
          className="flex items-center gap-1 rounded-full border border-white/20 px-3 py-1 text-xs text-white/80 hover:bg-white/10"
        >
          <X className="size-3" /> Skip
        </button>
      </div>

      <div className="absolute right-0 bottom-0 left-0 p-4 sm:p-6">
        <div className="mx-auto max-w-md text-center">
          <div className="text-sm font-medium" aria-live="polite">{label}</div>
          <div className="mt-2 h-0.5 overflow-hidden rounded-full bg-white/15">
            <div className="h-full bg-[var(--wave-2)] transition-[width] duration-150 ease-linear" style={{ width: `${progress * 100}%` }} />
          </div>
        </div>
      </div>
    </div>
  );
}
