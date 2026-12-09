"use client";

import * as React from "react";
import { money } from "@/lib/utils";

type Point = { date: string; value: number | null };
type P = { t: Date; v: number };

const H = 240;
const M = { top: 12, right: 12, bottom: 26, left: 48 };

// Dates arrive as YYYY-MM-DD; read them as UTC so the day never shifts with the viewer's time zone.
const parse = (s: string) => new Date(`${s}T00:00:00Z`);
const fmtDay = new Intl.DateTimeFormat("en-US", { weekday: "short", month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
const fmtMonth = new Intl.DateTimeFormat("en-US", { month: "short", timeZone: "UTC" });
const signedPct = (x: number, d = 2) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x * 100).toFixed(d)}%`;
const signedMoney = (x: number) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${money(Math.abs(x))}`;

/** A step of 1, 2, 2.5 or 5 times a power of ten that gives about `target` intervals. */
function niceStep(range: number, target = 5) {
  const raw = range / target || 0.01;
  const mag = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * mag >= raw) return m * mag;
  return 10 * mag;
}

function useWidth<T extends HTMLElement>(enabled: boolean) {
  const ref = React.useRef<T>(null);
  const [w, setW] = React.useState(0);
  React.useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setW(el.clientWidth);
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, [enabled]);
  return [ref, w] as const;
}

/**
 * Cumulative return of today's weights over the past year, with a percent y-axis,
 * month labels on the x-axis, and a hover/drag readout of the date and the change.
 */
export function ReturnChart({ data, nav }: { data: Point[]; nav?: number | null }) {
  const pts = React.useMemo<P[]>(
    () => data.filter((d) => d.value != null && isFinite(d.value)).map((d) => ({ t: parse(d.date), v: d.value as number })),
    [data],
  );
  const [ref, W] = useWidth<HTMLDivElement>(pts.length >= 2);
  const [hover, setHover] = React.useState<number | null>(null);
  const gid = React.useId().replace(/:/g, "");

  if (pts.length < 2) return null;

  const iw = Math.max(W - M.left - M.right, 1);
  const ih = H - M.top - M.bottom;

  const vs = pts.map((p) => p.v);
  const rawLo = Math.min(0, ...vs), rawHi = Math.max(0, ...vs);
  const step = niceStep(rawHi - rawLo);
  const lo = Math.floor(rawLo / step - 1e-9) * step;
  const hi = Math.ceil(rawHi / step + 1e-9) * step;
  const yTicks: number[] = [];
  for (let v = lo; v <= hi + step / 2; v += step) yTicks.push(Math.round(v / step) * step);
  const tickDp = step * 100 < 1 ? 1 : 0;

  const x = (i: number) => M.left + (i / (pts.length - 1)) * iw;
  const y = (v: number) => M.top + (1 - (v - lo) / (hi - lo || 1)) * ih;

  // A tick at the first trading day of each month, thinned so labels never overlap.
  const xTicks: { i: number; label: string }[] = [];
  let lastX = -Infinity;
  pts.forEach((p, i) => {
    const prev = pts[i - 1];
    if (i === 0 || p.t.getUTCMonth() === prev.t.getUTCMonth()) return;
    const px = x(i);
    if (px - lastX < 44 || px > M.left + iw - 16) return;
    const yr = p.t.getUTCMonth() === 0 || xTicks.length === 0 ? ` ’${String(p.t.getUTCFullYear()).slice(2)}` : "";
    xTicks.push({ i, label: fmtMonth.format(p.t) + yr });
    lastX = px;
  });

  const line = pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.v).toFixed(1)}`).join("");
  const last = pts[pts.length - 1];

  const pick = (clientX: number, el: Element) => {
    const r = el.getBoundingClientRect();
    const f = (clientX - r.left - M.left) / iw;
    setHover(Math.max(0, Math.min(pts.length - 1, Math.round(f * (pts.length - 1)))));
  };

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight" && e.key !== "Home" && e.key !== "End") return;
    e.preventDefault();
    setHover((h) => {
      const cur = h ?? pts.length - 1;
      if (e.key === "Home") return 0;
      if (e.key === "End") return pts.length - 1;
      const jump = e.shiftKey ? 21 : 1;
      return Math.max(0, Math.min(pts.length - 1, cur + (e.key === "ArrowLeft" ? -jump : jump)));
    });
  };

  const h = hover != null ? pts[hover] : null;
  const prev = hover != null && hover > 0 ? pts[hover - 1] : null;
  const day = h && prev ? (1 + h.v) / (1 + prev.v) - 1 : null;
  const hasNav = nav != null && isFinite(nav) && nav > 0;
  const tipW = 188;
  const tipLeft = h ? Math.min(Math.max(x(hover!) - tipW / 2, 0), Math.max(W - tipW, 0)) : 0;
  // Keep the readout clear of the point: below it when the point is high, above it when low.
  const tipTop = h && y(h.v) < M.top + ih / 2 ? M.top + ih - 62 : 0;

  return (
    <div ref={ref} className="relative w-full select-none">
      {W > 0 && (
        <svg
          width={W}
          height={H}
          viewBox={`0 0 ${W} ${H}`}
          className="block touch-pan-y outline-none focus-visible:ring-2 focus-visible:ring-ring rounded-md"
          role="img"
          tabIndex={0}
          aria-label={`Cumulative return over the past year, ending at ${signedPct(last.v, 1)}. Use the arrow keys to step through days.`}
          onPointerMove={(e) => pick(e.clientX, e.currentTarget)}
          onPointerDown={(e) => pick(e.clientX, e.currentTarget)}
          onPointerLeave={(e) => e.pointerType === "mouse" && setHover(null)}
          onKeyDown={onKey}
          onBlur={() => setHover(null)}
        >
          <defs>
            <linearGradient id={gid} x1="0" x2="0" y1="0" y2="1">
              <stop offset="0" stopColor="var(--wave-1)" stopOpacity="0.22" />
              <stop offset="1" stopColor="var(--wave-1)" stopOpacity="0" />
            </linearGradient>
          </defs>

          {yTicks.map((t) => (
            <g key={t}>
              <line x1={M.left} x2={M.left + iw} y1={y(t)} y2={y(t)} stroke="var(--border)" strokeDasharray={Math.abs(t) < 1e-12 ? undefined : "2 4"} />
              <text x={M.left - 8} y={y(t)} dy="0.32em" textAnchor="end" fontSize="11" fill="var(--muted-foreground)" className="tabular-nums">
                {Math.abs(t) < 1e-12 ? "0%" : `${t > 0 ? "+" : "−"}${Math.abs(t * 100).toFixed(tickDp)}%`}
              </text>
            </g>
          ))}

          {xTicks.map((t) => (
            <g key={t.i}>
              <line x1={x(t.i)} x2={x(t.i)} y1={M.top + ih} y2={M.top + ih + 4} stroke="var(--border)" />
              <text x={x(t.i)} y={M.top + ih + 17} textAnchor="middle" fontSize="11" fill="var(--muted-foreground)">{t.label}</text>
            </g>
          ))}

          <path d={`${line}L${x(pts.length - 1)},${y(lo)}L${x(0)},${y(lo)}Z`} fill={`url(#${gid})`} />
          <path d={line} fill="none" stroke="var(--wave-1)" strokeWidth="1.75" strokeLinejoin="round" />

          {h ? (
            <g pointerEvents="none">
              <line x1={x(hover!)} x2={x(hover!)} y1={M.top} y2={M.top + ih} stroke="var(--foreground)" strokeOpacity="0.35" />
              <circle cx={x(hover!)} cy={y(h.v)} r="4" fill="var(--wave-1)" stroke="var(--background)" strokeWidth="2" />
            </g>
          ) : (
            <circle cx={x(pts.length - 1)} cy={y(last.v)} r="3" fill="var(--wave-1)" />
          )}
          {/* Transparent layer so the whole plot area, not just the line, takes the pointer. */}
          <rect x={M.left} y={M.top} width={iw} height={ih} fill="transparent" />
        </svg>
      )}

      {h && (
        <div
          className="bg-popover text-popover-foreground pointer-events-none absolute z-10 rounded-md border px-2.5 py-2 text-xs shadow-md"
          style={{ left: tipLeft, top: tipTop, width: tipW }}
          role="status"
        >
          <div className="font-medium">{fmtDay.format(h.t)}</div>
          <div className="mt-1 flex justify-between gap-2">
            <span className="text-muted-foreground">Since start</span>
            <span className={`tabular-nums ${h.v < 0 ? "text-loss" : ""}`}>
              {signedPct(h.v)}{hasNav && <span className="text-muted-foreground"> · {signedMoney(h.v * nav!)}</span>}
            </span>
          </div>
          {day != null && (
            <div className="flex justify-between gap-2">
              <span className="text-muted-foreground">That day</span>
              <span className={`tabular-nums ${day < 0 ? "text-loss" : ""}`}>
                {signedPct(day)}{hasNav && <span className="text-muted-foreground"> · {signedMoney((h.v - prev!.v) * nav!)}</span>}
              </span>
            </div>
          )}
        </div>
      )}

      {W === 0 && <div style={{ height: H }} />}
    </div>
  );
}
