"use client";

import * as React from "react";
import { AlertTriangle, ChevronDown, Info } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import type { Row, RunResult } from "@/lib/types";
import { cn, money, num, pct } from "@/lib/utils";
import { InfoTip, Term } from "@/components/info-tip";
import { ReturnChart } from "@/components/return-chart";
import { SECTION_INTRO, TIPS, limitTips } from "@/lib/explain";
import { LimitSettings } from "@/components/limit-settings";
import { withDefaults, type LimitValues } from "@/lib/limits";

const n = (v: unknown) => (typeof v === "number" && isFinite(v) ? v : null);
const pretty = (s: unknown) =>
  String(s ?? "")
    .replace(/^industry:/, "")
    .replace(/_/g, " ")
    .replace(/\b(\w)/, (c) => c.toUpperCase());

const SCENARIO: Record<string, string> = {
  black_monday_1987: "Black Monday 1987", ltcm_russia_1998: "LTCM and Russia 1998", dotcom_unwind_2000: "Dot-com unwind 2000-02",
  quant_quake_2007: "Quant quake 2007", gfc_lehman_2008: "Lehman and the 2008 crisis", momentum_crash_2009: "Momentum crash 2009",
  covid_crash_2020: "Covid crash 2020", rate_shock_2022: "Rate shock 2022", equity_crash_20: "Equity crash of 20%",
  rates_up_100bp: "Rates up 100bp", momentum_reversal: "Momentum reversal", credit_recession: "Credit recession",
  oil_spike: "Oil price spike", tech_derating: "Tech de-rating", liquidity_crunch: "Liquidity crunch", quant_degrossing: "Quant degrossing",
};
const scenarioName = (s: unknown) => SCENARIO[String(s)] ?? pretty(s);
// Alert text from the models names scenarios by key; show the readable name instead.
const readable = (m: string) => m.replace(/\b[a-z0-9]+(?:_[a-z0-9]+)+\b/g, (k) => SCENARIO[k] ?? k);

const INDUSTRY: Record<string, string> = {
  BusEq: "Tech & business equipment", Money: "Financials", Enrgy: "Energy", Hlth: "Health care", Utils: "Utilities",
  Shops: "Retail & services", NoDur: "Consumer staples", Manuf: "Industrials", Chems: "Chemicals & materials",
  Telcm: "Telecom & media", Other: "Other", Durbl: "Consumer durables",
};
const factorName = (f: unknown) => {
  const s = String(f ?? "");
  return s.startsWith("industry:") ? INDUSTRY[s.slice(9)] ?? s.slice(9) : pretty(s);
};

function Kpi({ label, value, sub, tone, tip, read }: { label: string; value: string; sub?: string; tone?: "loss" | "warn"; tip: string; read?: string }) {
  return (
    <div className="bg-card rounded-lg border p-3">
      <div className="text-muted-foreground flex items-center gap-1 text-xs">{label}<InfoTip text={tip} label={label} /></div>
      <div className={cn("mt-1 text-xl font-semibold tracking-tight", tone === "loss" && "text-loss", tone === "warn" && "text-amber-600 dark:text-amber-400")}>
        {value}
      </div>
      {sub && <div className="text-muted-foreground mt-0.5 text-xs">{sub}</div>}
      {read && <p className="mt-2 border-t pt-2 text-xs leading-relaxed">{read}</p>}
    </div>
  );
}

/** Horizontal bar, centred on zero when values can be negative. */
function Bar({ value, max, signed }: { value: number; max: number; signed?: boolean }) {
  const w = max > 0 ? Math.min(Math.abs(value) / max, 1) * (signed ? 50 : 100) : 0;
  return (
    <div className="bg-muted relative h-2 w-full min-w-16 overflow-hidden rounded-full">
      {signed && <div className="bg-border absolute top-0 left-1/2 h-full w-px" />}
      <div
        className={cn("absolute top-0 h-full rounded-full", value < 0 ? "bg-loss" : "bg-[var(--wave-1)]")}
        style={signed ? { width: `${w}%`, [value < 0 ? "right" : "left"]: "50%" } : { width: `${w}%`, left: 0 }}
      />
    </div>
  );
}

function PnlHistogram({ h }: { h: RunResult["charts"]["pnl_hist"] }) {
  if (!h?.counts?.length) return null;
  const W = 600, H = 150;
  const max = Math.max(...h.counts);
  const lo = h.edges[0], hi = h.edges[h.edges.length - 1];
  const x = (v: number) => ((v - lo) / (hi - lo || 1)) * W;
  const bw = W / h.counts.length;
  // VaR is a loss, so its line sits on the negative side whatever sign the API sends.
  const pv = Math.abs(h.var), hv = Math.abs(h.hist_var);
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H + 18}`} className="h-44 w-full" role="img" aria-label="Distribution of simulated daily P&L">
        {h.counts.map((c, i) => {
          const left = h.edges[i + 1] <= -pv;
          const bh = max ? (c / max) * H : 0;
          return <rect key={i} x={i * bw + 1} y={H - bh} width={Math.max(bw - 2, 1)} height={bh} rx="1.5" fill={left ? "var(--loss)" : "var(--wave-2)"} opacity={left ? 0.85 : 0.6} />;
        })}
        {[{ v: -pv, label: "Parametric VaR" }, { v: -hv, label: "Historical VaR" }].map((m, i) =>
          m.v >= lo && m.v <= hi ? (
            <g key={m.label}>
              <line x1={x(m.v)} x2={x(m.v)} y1={0} y2={H} stroke="var(--foreground)" strokeDasharray={i ? "2 3" : "4 3"} opacity="0.6" />
              <text x={x(m.v) + 4} y={12 + i * 14} fontSize="11" fill="var(--muted-foreground)">{m.label} {pct(m.v)}</text>
            </g>
          ) : null,
        )}
        <text x={0} y={H + 14} fontSize="11" fill="var(--muted-foreground)">{pct(lo)}</text>
        <text x={W} y={H + 14} fontSize="11" fill="var(--muted-foreground)" textAnchor="end">{pct(hi)}</text>
      </svg>
      <p className="text-muted-foreground text-xs">Daily P&amp;L as a share of NAV across the history window, with losses past VaR in red.</p>
    </div>
  );
}

const SECTIONS = [
  { id: "positions", label: "Positions" },
  { id: "factors", label: "Factors" },
  { id: "var", label: "Value at risk" },
  { id: "stress", label: "Stress tests" },
  { id: "liquidity", label: "Liquidity" },
  { id: "limits", label: "Limit checks" },
] as const;
type SectionId = (typeof SECTIONS)[number]["id"];

/** One chapter of the results page: a numbered heading, a plain-language lead and a one-line takeaway. */
function Section({ id, intro, takeaway, children }: { id: SectionId; intro: string; takeaway?: React.ReactNode; children: React.ReactNode }) {
  const i = SECTIONS.findIndex((x) => x.id === id);
  return (
    <section id={`sec-${id}`} data-section={id} className="scroll-mt-20 border-t pt-8">
      <div className="mb-4 flex flex-wrap items-end justify-between gap-x-6 gap-y-2">
        <div className="max-w-2xl">
          <div className="text-muted-foreground font-mono text-xs">{String(i + 1).padStart(2, "0")}</div>
          <h2 className="text-lg font-semibold tracking-tight">{SECTIONS[i].label}</h2>
          <p className="text-muted-foreground mt-1 text-sm">{intro}</p>
        </div>
        {takeaway && <p className="bg-muted/60 rounded-md px-3 py-1.5 text-sm">{takeaway}</p>}
      </div>
      {children}
    </section>
  );
}

/** Sticky jump links that follow the reader down the page. */
function SectionNav() {
  const [active, setActive] = React.useState<SectionId>("positions");
  React.useEffect(() => {
    const els = SECTIONS.map((x) => document.getElementById(`sec-${x.id}`)).filter(Boolean) as HTMLElement[];
    const io = new IntersectionObserver(
      (entries) => {
        const vis = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (vis[0]) setActive((vis[0].target as HTMLElement).dataset.section as SectionId);
      },
      { rootMargin: "-80px 0px -60% 0px" },
    );
    els.forEach((el) => io.observe(el));
    return () => io.disconnect();
  }, []);
  return (
    <nav className="bg-background/85 sticky top-0 z-20 -mx-4 border-b px-4 py-2 backdrop-blur" aria-label="Results sections">
      <div className="flex gap-1 overflow-x-auto [scrollbar-width:none]">
        {SECTIONS.map((x) => (
          <a
            key={x.id}
            href={`#sec-${x.id}`}
            onClick={(e) => {
              e.preventDefault();
              document.getElementById(`sec-${x.id}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
            }}
            className={cn(
              "shrink-0 rounded-full px-3 py-1 text-xs font-medium transition-colors",
              active === x.id ? "bg-foreground text-background" : "text-muted-foreground hover:text-foreground hover:bg-muted",
            )}
          >
            {x.label}
          </a>
        ))}
      </div>
    </nav>
  );
}

/** Long lists open on their most important rows; the rest are one click away. */
function useShowMore<T>(rows: T[], first: number) {
  const [all, setAll] = React.useState(false);
  const shown = all ? rows : rows.slice(0, first);
  const toggle =
    rows.length > first ? (
      <button onClick={() => setAll(!all)} className="text-muted-foreground hover:text-foreground flex items-center gap-1 px-2 pt-2 pb-1 text-xs">
        <ChevronDown className={cn("size-3 transition-transform", all && "rotate-180")} />
        {all ? "Show fewer" : `Show all ${rows.length}`}
      </button>
    ) : null;
  return [shown, toggle] as const;
}

function DataTable({ cols, rows }: { cols: { key: string; label: React.ReactNode; render?: (r: Row) => React.ReactNode; align?: "right" }[]; rows: Row[] }) {
  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow>{cols.map((c) => <TableHead key={c.key} className={c.align === "right" ? "text-right" : ""}>{c.label}</TableHead>)}</TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((r, i) => (
            <TableRow key={i}>
              {cols.map((c) => (
                <TableCell key={c.key} className={c.align === "right" ? "text-right tabular-nums" : ""}>
                  {c.render ? c.render(r) : String(r[c.key] ?? "–")}
                </TableCell>
              ))}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}

function Alerts({ alerts }: { alerts: RunResult["alerts"] }) {
  const [info, setInfo] = React.useState(false);
  const order = { breach: 0, alert: 1, watch: 2, warning: 3, info: 4 } as Record<string, number>;
  const sorted = [...alerts].sort((a, b) => (order[a.severity] ?? 3) - (order[b.severity] ?? 3));
  const important = sorted.filter((a) => a.severity !== "info");
  const notes = sorted.filter((a) => a.severity === "info");
  const shown = info ? sorted : important;
  return (
    <Card className="gap-3 py-4">
      <CardContent className="space-y-2 px-4">
        {important.length === 0 && <p className="text-muted-foreground text-sm">No limit breaches or warnings.</p>}
        {shown.map((a, i) => (
          <div key={i} className="flex items-start gap-2 text-sm">
            {a.severity === "info" ? <Info className="text-muted-foreground mt-0.5 size-4 shrink-0" /> : <AlertTriangle className={cn("mt-0.5 size-4 shrink-0", a.severity === "breach" ? "text-loss" : "text-amber-500")} />}
            <span><span className="text-muted-foreground">{a.model}:</span> {readable(a.message)}</span>
          </div>
        ))}
        {notes.length > 0 && (
          <button onClick={() => setInfo(!info)} className="text-muted-foreground hover:text-foreground flex items-center gap-1 text-xs">
            <ChevronDown className={cn("size-3 transition-transform", info && "rotate-180")} />
            {info ? "Hide notes" : `Show ${notes.length} more note${notes.length > 1 ? "s" : ""}`}
          </button>
        )}
      </CardContent>
    </Card>
  );
}

export type SettingsProps = {
  value: LimitValues;
  onChange: (v: LimitValues) => void;
  onApply: () => void;
  applying: boolean;
  error?: string;
};

/** Where a liquidity share sits against its minimum: "loss" below it, "warn" past the watch level. */
function liquidityTone(share: number | null, need: number, watch: number): "loss" | "warn" | undefined {
  if (share == null) return undefined;
  if (share < need - 1e-9) return "loss";
  const util = need < 1 ? (1 - share) / (1 - need) : share < 1 ? Infinity : 0;
  return util >= watch ? "warn" : undefined;
}

export function Results({ r, settings }: { r: RunResult; settings?: SettingsProps }) {
  const s = r.summary;
  const lim = withDefaults(r.limits);
  const lt = limitTips(r.limits);
  const horizon = Number(lim.liq_horizon_days);
  const varUse = n(s.var_utilization);
  const stressUse = n(s.stress_utilization);
  const maxPos = Math.max(...r.positions.map((p) => Math.abs(n(p.pct_of_variance) ?? 0)), 1e-9);
  const factorsShown = r.factors.filter((f) => Math.abs(n(f.exposure) ?? 0) > 0.005 || Math.abs(n(f.pct_of_variance) ?? 0) > 0.005);
  const maxFac = Math.max(...factorsShown.map((f) => Math.abs(n(f.pct_of_variance) ?? 0)), 1e-9);
  const maxStress = Math.max(...r.stress.map((x) => Math.abs(n(x.pnl) ?? 0)), 1e-9);
  const vol = n(s.vol_annual), v1 = n(s.parametric_var_1d), ws = n(s.worst_stress_pnl), lh = n(s.liquidatable_horizon) ?? n(s.liquidatable_5d);
  const within = horizon === 1 ? "a day" : horizon === 5 ? "a week" : horizon === 10 ? "two weeks" : `${horizon} trading days`;
  const conf = n(s.confidence) ?? 0.99;
  const odds = Math.round(1 / Math.max(1 - conf, 1e-6));
  const read = {
    vol: vol != null ? `In a typical year, expect the portfolio to end within about ${money(vol * r.nav)} up or down.` : undefined,
    var: v1 != null
      ? `On ${odds - 1} days out of ${odds}, a one-day loss should be smaller than ${money(v1 * r.nav)}.${varUse != null && varUse >= 1 ? " That's more risk than your ${lt.varLimit} limit allows." : ""}`
      : undefined,
    stress: ws != null ? `If ${scenarioName(s.worst_stress)} happened again, the portfolio could lose about ${money(Math.abs(ws) * r.nav)}. A rough estimate.` : undefined,
    liq: lh != null ? `Trading carefully, you could sell ${pct(lh, 0)} of everything within ${within}.` : undefined,
  };

  const byRisk = [...r.positions].sort((a, b) => Math.abs(n(b.pct_of_variance) ?? 0) - Math.abs(n(a.pct_of_variance) ?? 0));
  const [posShown, posMore] = useShowMore(byRisk, 8);
  const byLoss = [...r.stress].sort((a, b) => (n(a.pnl) ?? 0) - (n(b.pnl) ?? 0));
  const [stressShown, stressMore] = useShowMore(byLoss, 8);
  const topPos = byRisk[0];
  const topFac = [...factorsShown].sort((a, b) => Math.abs(n(b.pct_of_variance) ?? 0) - Math.abs(n(a.pct_of_variance) ?? 0))[0];
  const breaches = r.alerts.filter((a) => a.severity === "breach").length;
  const near = r.alerts.filter((a) => a.severity === "alert" || a.severity === "watch").length;
  const warns = r.alerts.filter((a) => a.severity === "warning").length;
  const flagged = [breaches ? `${breaches} over a limit` : "", near ? `${near} close to one` : "", warns ? `${warns} warning${warns > 1 ? "s" : ""}` : ""].filter(Boolean).join(", ");
  const hv = n(s.historical_var_1d);
  const d90 = n(s.days_to_liquidate_90);
  const take = {
    positions: topPos ? <><span className="font-medium">{String(topPos.ticker)}</span> carries the most risk, {pct(n(topPos.pct_of_variance), 0)} of it.</> : undefined,
    factors: topFac ? <><span className="font-medium">{factorName(topFac.factor)}</span> is the biggest factor, {pct(n(topFac.pct_of_variance), 0)} of risk.</> : undefined,
    var: v1 != null ? <>A 1-in-{odds} day loses about <span className="font-medium">{money(v1 * r.nav)}</span>{hv != null ? `, or ${money(hv * r.nav)} on past days` : ""}.</> : undefined,
    stress: ws != null ? <>Worst case: <span className="font-medium">{scenarioName(s.worst_stress)}</span>, {pct(ws)}.</> : undefined,
    liquidity: d90 != null ? <>90% of the book is out in <span className="font-medium">{d90 < 1 ? "under a day" : `${num(d90, 1)} days`}</span>.</> : undefined,
    limits: !flagged
      ? <>Everything is inside its limits.</>
      : <><span className={cn("font-medium", breaches ? "text-loss" : "text-amber-600 dark:text-amber-400")}>{flagged.charAt(0).toUpperCase() + flagged.slice(1)}</span>.</>,
  };

  return (
    <div className="animate-fade-up space-y-8">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Kpi
          label="Annual volatility"
          value={pct(n(s.vol_annual))}
          sub={`${pct(n(s.factor_share), 0)} from factors · beta ${num(n(s.beta))}`}
          tip={`${TIPS.vol} ${TIPS.factorShare} ${TIPS.beta}`}
          read={read.vol}
        />
        <Kpi
          label={`1-day ${pct(n(s.confidence), 0)} VaR`}
          value={pct(n(s.parametric_var_1d), 2)}
          sub={varUse != null ? `${pct(varUse, 0)} of the ${lt.varLimit} limit` : `${money((n(s.parametric_var_1d) ?? 0) * r.nav)}`}
          tone={varUse != null && varUse >= 1 ? "loss" : varUse != null && varUse >= Number(lim.var_watch) ? "warn" : undefined}
          tip={`${TIPS.var} ${lt.limit}`}
          read={read.var}
        />
        <Kpi
          label="Worst stress"
          value={pct(n(s.worst_stress_pnl))}
          sub={stressUse != null ? `${scenarioName(s.worst_stress)} · ${pct(stressUse, 0)} of the ${pct(Number(lim.stress_max_loss), 0)} limit` : scenarioName(s.worst_stress)}
          tone={stressUse != null && stressUse >= 1 ? "loss" : stressUse != null && stressUse >= Number(lim.stress_watch) ? "warn" : undefined}
          tip={TIPS.stress}
          read={read.stress}
        />
        <Kpi
          label={`Out in ${horizon} day${horizon === 1 ? "" : "s"}`}
          value={pct(lh, 0)}
          sub={`of gross · ${num(n(s.days_to_liquidate_90), 1)} days for 90%`}
          tone={liquidityTone(lh, Number(lim.liq_min_share), Number(lim.liq_watch))}
          tip={`${lt.liquidity} ${TIPS.gross}`}
          read={read.liq}
        />
      </div>

      <SectionNav />

      <Section id="positions" intro={SECTION_INTRO.positions} takeaway={take.positions}>
        <Card className="py-2"><CardContent className="px-2">
          <DataTable
            rows={posShown}
            cols={[
              { key: "ticker", label: "Ticker", render: (p) => <span className="font-medium">{String(p.ticker)}</span> },
              { key: "sector", label: "Sector", render: (p) => <span className="text-muted-foreground">{String(p.sector ?? "–")}</span> },
              { key: "value", label: "Value", align: "right", render: (p) => money(n(p.value)) },
              { key: "weight", label: <Term tip={TIPS.weight}>Weight</Term>, align: "right", render: (p) => pct(n(p.weight)) },
              { key: "beta", label: <Term tip={TIPS.positionBeta}>Beta</Term>, align: "right", render: (p) => num(n(p.beta)) },
              { key: "total_vol", label: <Term tip={TIPS.positionVol}>Vol</Term>, align: "right", render: (p) => pct(n(p.total_vol), 0) },
              { key: "pct_of_variance", label: <Term tip={TIPS.shareOfRisk}>Share of risk</Term>, render: (p) => (
                <div className="flex items-center gap-2"><Bar value={n(p.pct_of_variance) ?? 0} max={maxPos} /><span className="w-12 text-right text-xs tabular-nums">{pct(n(p.pct_of_variance), 0)}</span></div>
              ) },
            ]}
          />
          {posMore}
        </CardContent></Card>
      </Section>

      <Section id="factors" intro={SECTION_INTRO.factors} takeaway={take.factors}>
        <div className="grid gap-4 md:grid-cols-[2fr_1fr]">
            <Card className="py-2"><CardContent className="px-2">
            <DataTable
              rows={factorsShown}
              cols={[
                { key: "factor", label: "Factor", render: (f) => <span className="font-medium">{factorName(f.factor)}</span> },
                { key: "exposure", label: <Term tip={TIPS.exposure}>Exposure</Term>, align: "right", render: (f) => num(n(f.exposure)) },
                { key: "volatility", label: <Term tip={TIPS.factorVol}>Factor vol</Term>, align: "right", render: (f) => pct(n(f.volatility), 0) },
                { key: "pct_of_variance", label: <Term tip={TIPS.shareOfRisk}>Share of risk</Term>, render: (f) => (
                  <div className="flex items-center gap-2"><Bar value={n(f.pct_of_variance) ?? 0} max={maxFac} signed /><span className="w-12 text-right text-xs tabular-nums">{pct(n(f.pct_of_variance), 0)}</span></div>
                ) },
              ]}
            />
          </CardContent></Card>
          <Card>
            <CardHeader><CardTitle className="text-sm"><Term tip={TIPS.groups}>Where the risk comes from</Term></CardTitle></CardHeader>
            <CardContent className="space-y-3">
              {(r.groups.some((g) => g.group === "specific") ? r.groups : [...r.groups, { group: "specific", pct_of_variance: 1 - (n(s.factor_share) ?? 0) }]).map((g) => (
                <div key={String(g.group)} className="space-y-1">
                  <div className="flex justify-between text-sm"><span>{pretty(g.group)}</span><span className="tabular-nums">{pct(n(g.pct_of_variance), 0)}</span></div>
                  <Bar value={n(g.pct_of_variance) ?? 0} max={1} />
                </div>
              ))}
              <p className="text-muted-foreground text-xs">{r.model.note}</p>
            </CardContent>
          </Card>
        </div>
      </Section>

      <Section id="var" intro={SECTION_INTRO.var} takeaway={take.var}>
        <div className="grid gap-4 md:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle className="text-sm"><Term tip={TIPS.var}>Value at risk</Term></CardTitle>
                <CardDescription className="flex items-center gap-1">{pct(n(s.confidence), 0)} confidence, share of NAV ({money(r.nav)})<InfoTip text={TIPS.nav} label="NAV" /></CardDescription>
              </CardHeader>
              <CardContent>
                <Table>
                  <TableHeader><TableRow><TableHead><Term tip={TIPS.method}>Method</Term></TableHead><TableHead className="text-right">1 day</TableHead><TableHead className="text-right"><Term tip={TIPS.horizon}>10 days</Term></TableHead></TableRow></TableHeader>
                  <TableBody>
                    {[
                      ["Parametric VaR", "parametric_var"], ["Parametric CVaR", "parametric_cvar"],
                      ["Historical VaR", "historical_var"], ["Historical CVaR", "historical_cvar"],
                    ].map(([label, k]) => (
                      <TableRow key={k}>
                        <TableCell>{label.endsWith("CVaR") ? <Term tip={TIPS.cvar}>{label}</Term> : label}</TableCell>
                        <TableCell className="text-right tabular-nums">{pct(n(s[`${k}_1d`]), 2)}</TableCell>
                        <TableCell className="text-right tabular-nums">{pct(n(s[`${k}_10d`]), 2)}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
                <p className="text-muted-foreground mt-3 text-xs">CVaR is the average loss on the worst days, so it's bigger than VaR. If historical and parametric differ a lot, past markets were rougher than the formula assumes.</p>
              </CardContent>
            </Card>
            <Card>
              <CardHeader><CardTitle className="text-sm"><Term tip={TIPS.histogram}>Daily P&amp;L distribution</Term></CardTitle></CardHeader>
              <CardContent><PnlHistogram h={r.charts.pnl_hist} /></CardContent>
            </Card>
            <Card className="md:col-span-2">
              <CardHeader>
                <CardTitle className="text-sm"><Term tip={TIPS.backtest}>Today&apos;s portfolio over the past year</Term></CardTitle>
                <CardDescription>Cumulative return if you had held these weights. Hover, or drag on a phone, to see any day.</CardDescription>
              </CardHeader>
              <CardContent><ReturnChart data={r.charts.cumulative} nav={r.nav} /></CardContent>
            </Card>
          </div>
      </Section>

      <Section id="stress" intro={SECTION_INTRO.stress} takeaway={take.stress}>
        <Card className="py-2"><CardContent className="px-2">
            <DataTable
              rows={stressShown}
              cols={[
                { key: "scenario", label: "Scenario", render: (x) => (
                  <div className="max-w-xs">
                    <div className="font-medium">{scenarioName(x.scenario)}</div>
                    <div className="text-muted-foreground truncate text-xs" title={String(x.description ?? "")}>{String(x.description ?? "")}</div>
                  </div>
                ) },
                { key: "kind", label: <Term tip={TIPS.stressKind}>Type</Term>, render: (x) => (
                  <Badge variant={x.kind === "historical" ? "secondary" : "outline"}>{String(x.kind)}{x.calibration === "approximate" ? " · approx." : ""}</Badge>
                ) },
                { key: "pnl", label: <Term tip="The estimated gain or loss in that scenario, as a share of NAV.">P&amp;L</Term>, render: (x) => (
                  <div className="flex items-center gap-2"><Bar value={n(x.pnl) ?? 0} max={maxStress} signed /><span className={cn("w-14 text-right text-xs tabular-nums", (n(x.pnl) ?? 0) < 0 && "text-loss")}>{pct(n(x.pnl))}</span></div>
                ) },
                { key: "worst_position", label: <Term tip={TIPS.hitHardest}>Hit hardest</Term>, render: (x) => String(x.worst_position ?? "–") },
              ]}
            />
            {stressMore}
          </CardContent></Card>
      </Section>

      <Section id="liquidity" intro={lt.liquidityIntro} takeaway={take.liquidity}>
        <div className="grid gap-4 md:grid-cols-[1fr_2fr]">
            <Card>
              <CardHeader><CardTitle className="text-sm"><Term tip={`${lt.liquidity} The bars show what share of gross falls in each time band.`}>{`Time to exit at ${lt.participation} of daily volume`}</Term></CardTitle></CardHeader>
              <CardContent className="space-y-3">
                {r.liquidity_buckets.filter((b) => b.bucket !== "total").map((b) => (
                  <div key={String(b.bucket)} className="space-y-1">
                    <div className="flex justify-between text-sm"><span>{String(b.bucket)}</span><span className="tabular-nums">{pct(n(b.share_of_gross), 0)}</span></div>
                    <Bar value={n(b.share_of_gross) ?? 0} max={1} />
                  </div>
                ))}
              </CardContent>
            </Card>
            <Card className="py-2"><CardContent className="px-2">
              <DataTable
                rows={r.liquidity}
                cols={[
                  { key: "ticker", label: "Ticker", render: (x) => <span className="font-medium">{String(x.ticker)}</span> },
                  { key: "value", label: "Value", align: "right", render: (x) => money(n(x.value)) },
                  { key: "pct_adv", label: <Term tip={TIPS.pctAdv}>% of daily volume</Term>, align: "right", render: (x) => pct(n(x.pct_adv), 2) },
                  { key: "days_to_liquidate", label: <Term tip={lt.daysToExit}>Days to exit</Term>, align: "right", render: (x) => num(n(x.days_to_liquidate), 2) },
                  { key: "exit_cost", label: <Term tip={TIPS.exitCost}>Exit cost</Term>, align: "right", render: (x) => pct(n(x.exit_cost), 2) },
                ]}
              />
            </CardContent></Card>
          </div>
      </Section>

      <Section id="limits" intro={SECTION_INTRO.limits} takeaway={take.limits}>
        <div className="space-y-3">
          <Alerts alerts={r.alerts} />
          {settings && (
            <LimitSettings
              value={settings.value}
              applied={lim}
              onChange={settings.onChange}
              onApply={settings.onApply}
              applying={settings.applying}
            />
          )}
          {settings?.error && <p className="text-loss text-sm">The re-run didn&apos;t finish: {settings.error}</p>}
        </div>
      </Section>

      {r.warnings.length > 0 && (
        <ul className="text-muted-foreground list-disc space-y-1 pl-5 text-xs">{r.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
      )}
    </div>
  );
}
