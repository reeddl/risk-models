"use client";

import * as React from "react";
import { ChevronDown, Loader2, RotateCcw, SlidersHorizontal } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { InfoTip } from "@/components/info-tip";
import {
  LIMIT_DEFAULTS, LIMIT_GROUPS, changedOnly, formatLimit, limitsProblem, sameLimits, withDefaults,
  type LimitField, type LimitValue, type LimitValues,
} from "@/lib/limits";
import { cn } from "@/lib/utils";

const ORIGIN =
  "Where the defaults come from: the 2% VaR limit with its 70% and 80% warning levels, selling 20% of daily volume, " +
  "80% of gross sold in 5 days and the 1x daily volume cap come from the spec the models were built to. " +
  "The 10% stress loss limit, its 70% and 80% levels, the 25% method gap, the 10% slowest-band cap and the 80% liquidity " +
  "watch level are starting values chosen when the models were written. None of them is a regulatory number.";

/** One setting: a slider with a typed box beside it, or a row of choices. */
function FieldRow({ f, value, onChange }: { f: LimitField; value: LimitValue; onChange: (v: LimitValue) => void }) {
  const changed = changedOnly({ [f.key]: value })[f.key] !== undefined;
  const scale = f.unit === "pct" ? 100 : 1;
  const [text, setText] = React.useState("");
  const [typing, setTyping] = React.useState(false);
  const shown = typing ? text : String(Number((Number(value) * scale).toFixed(2)));
  const commit = (raw: string) => {
    setTyping(false);
    const x = Number(raw.replace(/[%x\s]/g, "")) / scale;
    if (!isFinite(x) || raw.trim() === "") return;
    const step = f.step ?? 0.01;
    const clamped = Math.min(f.max ?? x, Math.max(f.min ?? x, x));
    onChange(Number((Math.round(clamped / step) * step).toFixed(6)));
  };
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2 text-sm">
        <span className="inline-flex items-center gap-1">
          {f.label}
          <InfoTip text={f.help} label={f.label} />
        </span>
        {changed && (
          <button
            type="button"
            onClick={() => onChange(f.default)}
            className="text-muted-foreground hover:text-foreground text-xs"
            title="Back to the default"
          >
            default {formatLimit(f, f.default)}
          </button>
        )}
      </div>
      {f.unit === "choice" ? (
        <div className="flex flex-wrap gap-1" role="radiogroup" aria-label={f.label}>
          {f.choices!.map((c) => (
            <button
              key={String(c)}
              type="button"
              role="radio"
              aria-checked={c === value}
              onClick={() => onChange(c)}
              className={cn(
                "rounded-md border px-2.5 py-1 text-xs font-medium transition-colors",
                c === value ? "bg-foreground text-background border-foreground" : "text-muted-foreground hover:text-foreground hover:bg-muted",
              )}
            >
              {formatLimit(f, c)}
            </button>
          ))}
        </div>
      ) : (
        <div className="flex items-center gap-3">
          <input
            type="range"
            aria-label={f.label}
            min={f.min}
            max={f.max}
            step={f.step}
            value={Number(value)}
            onChange={(e) => onChange(Number(e.target.value))}
            className={cn("h-1.5 w-full cursor-pointer accent-[var(--primary)]", changed && "accent-amber-500")}
          />
          <label className="border-input focus-within:ring-ring/50 flex h-8 w-24 shrink-0 items-center rounded-md border px-2 text-sm focus-within:ring-[3px]">
            <input
              inputMode="decimal"
              aria-label={`${f.label} value`}
              value={shown}
              onFocus={() => { setText(shown); setTyping(true); }}
              onChange={(e) => setText(e.target.value)}
              onBlur={(e) => commit(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }}
              className="w-full min-w-0 bg-transparent text-right tabular-nums outline-none"
            />
            <span className="text-muted-foreground pl-1 text-xs">{f.unit === "pct" ? "%" : "x"}</span>
          </label>
        </div>
      )}
    </div>
  );
}

/**
 * The optional settings under Limit checks. Collapsed by default; nothing here is needed to run.
 * Changes are kept in this browser and used on every run until they are reset.
 */
export function LimitSettings({
  value, applied, onChange, onApply, applying,
}: {
  value: LimitValues;          // settings as edited (only changed keys, or full)
  applied: LimitValues;        // settings the results on screen were run with
  onChange: (v: LimitValues) => void;
  onApply: () => void;
  applying: boolean;
}) {
  const [open, setOpen] = React.useState(false);
  const full = withDefaults(value);
  const nChanged = Object.keys(changedOnly(full)).length;
  const problem = limitsProblem(full);
  const pending = !sameLimits(full, applied);
  const set = (k: string, v: LimitValue) => onChange(changedOnly({ ...full, [k]: v }));

  return (
    <Card className="gap-0 py-0">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="hover:bg-muted/50 flex w-full items-center justify-between gap-3 rounded-xl px-4 py-3 text-left text-sm"
      >
        <span className="inline-flex items-center gap-2 font-medium">
          <SlidersHorizontal className="size-4" /> Limit settings
          {nChanged > 0 && <Badge variant="warning">{nChanged} changed</Badge>}
          {pending && !open && <Badge variant="outline">Not applied yet</Badge>}
        </span>
        <span className="text-muted-foreground inline-flex items-center gap-1 text-xs">
          {open ? "Hide" : "Optional"}
          <ChevronDown className={cn("size-4 transition-transform", open && "rotate-180")} />
        </span>
      </button>
      {open && (
        <CardContent className="space-y-5 border-t px-4 pt-4 pb-4">
          <p className="text-muted-foreground text-xs leading-relaxed">
            Every limit and warning level the checks above use. Leave them alone and the models&apos; defaults apply.
            Changes stay in this browser and are used on every run until you reset them. {ORIGIN}
          </p>
          <div className="grid gap-6 md:grid-cols-3">
            {LIMIT_GROUPS.map((g) => (
              <fieldset key={g.id} className="space-y-4">
                <legend className="mb-3 text-xs font-semibold tracking-wide uppercase">{g.label}</legend>
                {g.fields.map((f) => (
                  <FieldRow key={f.key} f={f} value={full[f.key] ?? LIMIT_DEFAULTS[f.key]} onChange={(v) => set(f.key, v)} />
                ))}
              </fieldset>
            ))}
          </div>
          {problem && <p className="text-loss text-sm">{problem}</p>}
          <div className="flex flex-wrap items-center gap-2 border-t pt-4">
            <Button size="sm" onClick={onApply} disabled={!pending || !!problem || applying}>
              {applying && <Loader2 className="animate-spin" />} Re-run with these limits
            </Button>
            <Button size="sm" variant="outline" onClick={() => onChange({})} disabled={nChanged === 0 || applying}>
              <RotateCcw /> Reset to defaults
            </Button>
            <span className="text-muted-foreground text-xs">
              {pending ? "The results above still use the earlier settings." : "The results above use these settings."}
            </span>
          </div>
        </CardContent>
      )}
    </Card>
  );
}
