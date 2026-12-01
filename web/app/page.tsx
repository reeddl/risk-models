"use client";

import * as React from "react";
import dynamic from "next/dynamic";
import { FlaskConical, Loader2, Play, RotateCcw, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { PortfolioEditor, newRow } from "@/components/portfolio-editor";
import { Results } from "@/components/results";
import { SineWaves } from "@/components/sine-waves";
import { VisualBoundary } from "@/components/visual-boundary";
import { runModels, toPayload } from "@/lib/api";
import type { Position, RunResult } from "@/lib/types";
import { TICKERS } from "@/lib/tickers";
import { cn, pct } from "@/lib/utils";

// three.js is heavy, so the 3D surface loads only once someone presses Run.
const ConvexitySurface = dynamic(() => import("@/components/convexity-surface").then((m) => m.ConvexitySurface), { ssr: false });

const EXAMPLE: [string, number][] = [
  ["AAPL", 60000], ["MSFT", 55000], ["NVDA", 40000], ["AMZN", 35000], ["JPM", 30000],
  ["UNH", 25000], ["XOM", 20000], ["COST", 20000], ["TSLA", -15000], ["XLU", -20000],
];
const example = (): Position[] =>
  EXAMPLE.map(([t, v]) => {
    const k = TICKERS.find((x) => x.symbol === t);
    return { id: crypto.randomUUID(), ticker: t, name: k?.name, sector: k?.sector, mode: "value", amount: String(v) };
  });

const STEPS = ["Fetching three years of prices", "Fitting the factor model", "Simulating VaR and CVaR", "Running 16 stress scenarios", "Checking liquidity"];

type Phase = "idle" | "running" | "done" | "error";

export default function Page() {
  const [positions, setPositions] = React.useState<Position[]>(() => [newRow()]);
  const [nav, setNav] = React.useState("");
  const [name, setName] = React.useState("");
  const [phase, setPhase] = React.useState<Phase>("idle");
  const [step, setStep] = React.useState(0);
  const [result, setResult] = React.useState<RunResult | null>(null);
  const [error, setError] = React.useState("");
  const resultsRef = React.useRef<HTMLDivElement>(null);

  const ready = toPayload(positions).length > 0;
  const started = phase !== "idle";

  React.useEffect(() => {
    if (phase !== "running") return;
    setStep(0);
    const t = setInterval(() => setStep((s) => Math.min(s + 1, STEPS.length - 1)), 1600);
    return () => clearInterval(t);
  }, [phase]);

  const run = async (demo = false) => {
    if (!ready) return;
    setPhase("running");
    setError("");
    try {
      const navNum = Number(nav.replace(/[,$\s]/g, ""));
      const r = await runModels(positions, nav && navNum > 0 ? navNum : null, demo, name || undefined);
      setResult(r);
      setPhase("done");
      requestAnimationFrame(() => resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
    } catch (e) {
      setError((e as Error).message);
      setPhase("error");
    }
  };

  // The animation is decoration. After a run it settles to a level set by the portfolio's volatility.
  const vol = typeof result?.summary.vol_annual === "number" ? result.summary.vol_annual : 0.2;
  const energy = phase === "running" ? 1 : phase === "done" ? Math.min(0.25 + vol, 0.75) : 0.3;
  const curvature = phase === "done" ? Math.min(0.6 + vol * 2, 1.8) : 1;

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
          <Button variant="ghost" size="sm" onClick={() => { setPhase("idle"); setResult(null); setError(""); }}>
            <RotateCcw /> Start over
          </Button>
        )}
      </header>

      <div className={cn("grid gap-6", started && "lg:grid-cols-[minmax(0,32rem)_minmax(0,1fr)]")}>
        <Card className={cn("h-fit", !started && "mx-auto w-full max-w-3xl")}>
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
            </div>
          </CardContent>
        </Card>

        {started && (
          <section className="relative min-h-[22rem] overflow-hidden rounded-xl border">
            <VisualBoundary><SineWaves energy={energy} className="absolute inset-0 h-full w-full" /></VisualBoundary>
            <VisualBoundary><ConvexitySurface energy={energy} curvature={curvature} className="absolute inset-0 opacity-90" /></VisualBoundary>
            <div className="relative flex h-full min-h-[22rem] flex-col justify-end p-5">
              {phase === "running" && (
                <div className="bg-background/70 w-fit rounded-lg px-3 py-2 text-sm backdrop-blur">
                  <div className="flex items-center gap-2 font-medium"><Loader2 className="size-4 animate-spin" /> {STEPS[step]}</div>
                </div>
              )}
              {phase === "error" && (
                <div className="bg-background/85 max-w-md space-y-3 rounded-lg p-4 text-sm backdrop-blur">
                  <p className="font-medium">The run didn&apos;t finish.</p>
                  <p className="text-muted-foreground">{error}</p>
                  <div className="flex flex-wrap gap-2">
                    <Button size="sm" onClick={() => run(false)}><RotateCcw /> Try again</Button>
                    <Button size="sm" variant="outline" onClick={() => run(true)}><FlaskConical /> Run on synthetic prices</Button>
                  </div>
                </div>
              )}
              {phase === "done" && result && (
                <div className="bg-background/70 w-fit rounded-lg px-3 py-2 backdrop-blur">
                  <div className="text-muted-foreground text-xs">Annual volatility</div>
                  <div className="text-3xl font-semibold tracking-tight">{pct(vol)}</div>
                </div>
              )}
            </div>
          </section>
        )}
      </div>

      {phase === "done" && result && (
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
          <Results r={result} />
        </div>
      )}

      <footer className="text-muted-foreground mt-12 text-xs">
        For research use. Prices come from Yahoo Finance and can be delayed or missing; check numbers before acting on them.
      </footer>
    </main>
  );
}
