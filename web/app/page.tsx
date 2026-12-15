"use client";

import * as React from "react";
import { FlaskConical, Loader2, Pencil, Play, RotateCcw, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { PortfolioEditor, newRow } from "@/components/portfolio-editor";
import { Results } from "@/components/results";
import { RunSequence } from "@/components/run-sequence";
import type { Holding } from "@/components/run-surface";
import { runModels, toPayload } from "@/lib/api";
import { loadLimitOverrides, saveLimitOverrides, type LimitValues } from "@/lib/limits";
import type { Position, RunResult } from "@/lib/types";
import { TICKERS } from "@/lib/tickers";
import { cn, money } from "@/lib/utils";

const EXAMPLE: [string, number][] = [
  ["AAPL", 60000], ["MSFT", 55000], ["NVDA", 40000], ["AMZN", 35000], ["JPM", 30000],
  ["UNH", 25000], ["XOM", 20000], ["COST", 20000], ["TSLA", -15000], ["XLU", -20000],
];
const example = (): Position[] =>
  EXAMPLE.map(([t, v]) => {
    const k = TICKERS.find((x) => x.symbol === t);
    return { id: crypto.randomUUID(), ticker: t, name: k?.name, sector: k?.sector, mode: "value", amount: String(v) };
  });

/** Sizes as typed, scaled so their absolute values add to 1; only used to shape the run animation. */
const holdingsOf = (positions: Position[]): Holding[] => {
  const rows = toPayload(positions).map((p) => ({ ticker: p.ticker, a: Number(p.value ?? p.shares ?? 0) }));
  const gross = rows.reduce((s, r) => s + Math.abs(r.a), 0) || 1;
  return rows.map((r) => ({ ticker: r.ticker, w: r.a / gross }));
};

type Phase = "idle" | "running" | "done" | "error";

export default function Page() {
  const [positions, setPositions] = React.useState<Position[]>(() => [newRow()]);
  const [nav, setNav] = React.useState("");
  const [name, setName] = React.useState("");
  const [phase, setPhase] = React.useState<Phase>("idle");
  const [sequence, setSequence] = React.useState<Holding[] | null>(null);
  const [editing, setEditing] = React.useState(true);
  const [result, setResult] = React.useState<RunResult | null>(null);
  const [error, setError] = React.useState("");
  const resultsRef = React.useRef<HTMLDivElement>(null);
  // Optional limit settings (only those changed from the defaults), kept in this browser.
  const [limits, setLimitsState] = React.useState<LimitValues>({});
  const [applying, setApplying] = React.useState(false);
  const [applyError, setApplyError] = React.useState("");
  React.useEffect(() => setLimitsState(loadLimitOverrides()), []);
  const setLimits = React.useCallback((v: LimitValues) => {
    setLimitsState(v);
    saveLimitOverrides(v);
  }, []);

  const ready = toPayload(positions).length > 0;
  const started = phase !== "idle";


  const run = async (demo = false) => {
    if (!ready) return;
    setPhase("running");
    setError("");
    setSequence(holdingsOf(positions));
    try {
      const navNum = Number(nav.replace(/[,$\s]/g, ""));
      const r = await runModels(positions, nav && navNum > 0 ? navNum : null, demo, name || undefined, limits);
      setResult(r);
      setPhase("done");
    } catch (e) {
      setSequence(null);
      setError((e as Error).message);
      setPhase("error");
    }
  };

  // Re-run with new limit settings: results swap in place, without the full-screen sequence.
  const applyLimits = async () => {
    if (!result) return;
    setApplying(true);
    setApplyError("");
    try {
      const navNum = Number(nav.replace(/[,$\s]/g, ""));
      setResult(await runModels(positions, nav && navNum > 0 ? navNum : null, result.demo, name || undefined, limits));
    } catch (e) {
      setApplyError((e as Error).message);
    } finally {
      setApplying(false);
    }
  };

  // The run sequence hands over to the results once it has played out.
  const finishSequence = React.useCallback(() => {
    setSequence(null);
    setEditing(false);
    requestAnimationFrame(() => resultsRef.current?.scrollIntoView({ block: "start" }));
  }, []);

  const count = toPayload(positions).length;
  const navShown = Number(nav.replace(/[,$\s]/g, "")) || result?.nav;

  return (
    <main className="mx-auto max-w-6xl px-4 py-8 sm:py-12">
      <header className="mb-6 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Portfolio risk</h1>
          <p className="text-muted-foreground mt-1 text-sm">
            Factor risk, VaR, stress tests and liquidity for an equity portfolio, from the risk-models package.
          </p>
        </div>
        {started && (
          <Button variant="ghost" size="sm" onClick={() => { setPhase("idle"); setResult(null); setError(""); setEditing(true); }}>
            <RotateCcw /> Start over
          </Button>
        )}
      </header>

      {phase === "done" && result && !editing ? (
        <Card className="py-3">
          <CardContent className="flex flex-wrap items-center justify-between gap-3 px-4">
            <div className="text-sm">
              <span className="font-medium">{name || "Portfolio"}</span>
              <span className="text-muted-foreground"> · {count} position{count === 1 ? "" : "s"}{navShown ? ` · NAV ${money(navShown)}` : ""}</span>
            </div>
            <div className="flex gap-2">
              <Button size="sm" variant="outline" onClick={() => setEditing(true)}><Pencil /> Edit positions</Button>
              <Button size="sm" onClick={() => run(false)}><Play /> Run again</Button>
            </div>
          </CardContent>
        </Card>
      ) : (
        <Card className="mx-auto h-fit w-full max-w-3xl">
          <CardContent className="space-y-4">
            <PortfolioEditor positions={positions} setPositions={setPositions} nav={nav} setNav={setNav} name={name} setName={setName} />
            <div className="flex flex-wrap gap-2 border-t pt-4">
              <Button onClick={() => run(false)} disabled={!ready || phase === "running"} className="flex-1 sm:flex-none">
                {phase === "running" ? <Loader2 className="animate-spin" /> : <Play />} Run risk models
              </Button>
              {!ready && (
                <Button variant="outline" onClick={() => setPositions(example())}>
                  <Sparkles /> Load an example portfolio
                </Button>
              )}
              {phase === "done" && result && (
                <Button variant="ghost" onClick={() => setEditing(false)}>Hide editor</Button>
              )}
            </div>
          </CardContent>
        </Card>
      )}

      {phase === "error" && (
        <div className="mx-auto mt-4 max-w-3xl space-y-3 rounded-lg border p-4 text-sm">
          <p className="font-medium">The run didn&apos;t finish.</p>
          <p className="text-muted-foreground">{error}</p>
          <div className="flex flex-wrap gap-2">
            <Button size="sm" onClick={() => run(false)}><RotateCcw /> Try again</Button>
            <Button size="sm" variant="outline" onClick={() => run(true)}><FlaskConical /> Run on synthetic prices</Button>
          </div>
        </div>
      )}

      {sequence && <RunSequence holdings={sequence} ready={phase === "done"} onFinish={finishSequence} />}

      {phase === "done" && result && !sequence && (
        <div ref={resultsRef} className="mt-8 scroll-mt-6 space-y-3">
          {result.demo ? (
            <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm">
              <span className="font-medium">Synthetic prices.</span> These numbers come from made-up price histories, so they say nothing about your portfolio.
            </div>
          ) : (
            <p className="text-muted-foreground text-xs">
              Prices to {result.as_of}. {result.model.note}
            </p>
          )}
          <Results
            r={result}
            settings={{ value: limits, onChange: setLimits, onApply: applyLimits, applying, error: applyError }}
          />
        </div>
      )}

      <footer className="text-muted-foreground mt-12 text-xs">
        For research use. Prices come from Yahoo Finance and can be delayed or missing; check numbers before acting on them.
      </footer>
    </main>
  );
}
