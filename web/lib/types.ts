export type Position = {
  id: string;
  ticker: string;
  name?: string;
  sector?: string;
  mode: "shares" | "value";
  amount: string;     // as typed; negative = short
};

export type Row = Record<string, string | number | null>;

export type RunResult = {
  demo: boolean;
  as_of: string;
  nav: number;
  model: { kind: string; note: string; factors: string[] };
  summary: Record<string, number | string | null>;
  positions: Row[];
  factors: Row[];
  groups: Row[];
  stress: Row[];
  liquidity: Row[];
  liquidity_buckets: Row[];
  alerts: { model: string; severity: string; message: string }[];
  charts: {
    cumulative: { date: string; value: number | null }[];
    pnl_hist: { counts: number[]; edges: number[]; var: number; hist_var: number };
  };
  warnings: string[];
  saved_run?: boolean;
  limits?: Record<string, number | string>;  // the limit settings this run used
};
