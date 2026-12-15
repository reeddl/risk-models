// Limit and threshold settings. The fields, defaults and slider ranges live in
// limit-settings.json, which a Python test keeps in step with api/_lib/limits.py.
import spec from "./limit-settings.json";

export type LimitValue = number | string;
export type LimitValues = Record<string, LimitValue>;
export type LimitField = {
  key: string;
  label: string;
  unit: "pct" | "x" | "choice";
  default: LimitValue;
  min?: number;
  max?: number;
  step?: number;
  choices?: LimitValue[];
  help: string;
};
export type LimitGroup = { id: string; label: string; fields: LimitField[] };

export const LIMIT_GROUPS = (spec as unknown as { groups: LimitGroup[] }).groups;
export const LIMIT_FIELDS = LIMIT_GROUPS.flatMap((g) => g.fields);
export const LIMIT_DEFAULTS: LimitValues = Object.fromEntries(LIMIT_FIELDS.map((f) => [f.key, f.default]));

const KEY = "riskmodels.limits";
const BASIS: Record<string, string> = { parametric: "Parametric", historical: "Historical", max: "Larger of the two" };

/** Keeps only known keys with values inside their ranges. */
function clean(v: unknown): LimitValues {
  const out: LimitValues = {};
  if (!v || typeof v !== "object") return out;
  for (const f of LIMIT_FIELDS) {
    const x = (v as LimitValues)[f.key];
    if (x == null) continue;
    if (f.unit === "choice") {
      if (f.choices?.includes(x)) out[f.key] = x;
    } else if (typeof x === "number" && isFinite(x) && x >= (f.min ?? -Infinity) && x <= (f.max ?? Infinity)) {
      out[f.key] = x;
    }
  }
  return out;
}

/** Settings changed from their defaults, as kept in this browser. */
export function loadLimitOverrides(): LimitValues {
  try {
    return changedOnly(clean(JSON.parse(localStorage.getItem(KEY) || "{}")));
  } catch {
    return {};
  }
}

export function saveLimitOverrides(v: LimitValues) {
  try {
    const changed = changedOnly(v);
    if (Object.keys(changed).length) localStorage.setItem(KEY, JSON.stringify(changed));
    else localStorage.removeItem(KEY);
  } catch {}
}

const same = (a: LimitValue | undefined, b: LimitValue | undefined) =>
  typeof a === "number" && typeof b === "number" ? Math.abs(a - b) < 1e-9 : a === b;

/** Only the settings that differ from the defaults; an empty object means "all defaults". */
export function changedOnly(v: LimitValues): LimitValues {
  return Object.fromEntries(Object.entries(v).filter(([k, x]) => k in LIMIT_DEFAULTS && !same(x, LIMIT_DEFAULTS[k])));
}

export function withDefaults(v?: LimitValues | null): LimitValues {
  return { ...LIMIT_DEFAULTS, ...(v ?? {}) };
}

export function sameLimits(a: LimitValues, b: LimitValues): boolean {
  const x = withDefaults(a), y = withDefaults(b);
  return LIMIT_FIELDS.every((f) => same(x[f.key], y[f.key]));
}

/** A problem that would stop the run, in plain words, or null. */
export function limitsProblem(v: LimitValues): string | null {
  const x = withDefaults(v);
  if (Number(x.var_watch) >= Number(x.var_alert)) return "The VaR watch level needs to be below its alert level.";
  if (Number(x.stress_watch) >= Number(x.stress_alert)) return "The stress watch level needs to be below its alert level.";
  return null;
}

/** "2%", "0.25%", "97.5%" without trailing zeros. */
export const pctText = (x: number) => `${Number((x * 100).toFixed(2))}%`;

export function formatLimit(f: LimitField, v: LimitValue): string {
  if (f.key === "var_basis") return BASIS[String(v)] ?? String(v);
  if (f.key === "liq_horizon_days") return `${v} day${Number(v) === 1 ? "" : "s"}`;
  if (f.unit === "x") return `${Number(v).toFixed(1)}x`;
  if (f.unit === "pct" || f.key === "var_confidence") return pctText(Number(v));
  return String(v);
}
