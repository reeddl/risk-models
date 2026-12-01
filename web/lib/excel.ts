import { readSheet } from "read-excel-file/browser";
import type { Position } from "./types";
import { TICKERS } from "./tickers";

const norm = (s: unknown) => String(s ?? "").trim().toLowerCase().replace(/[^a-z0-9]/g, "");
const TICKER_COLS = ["ticker", "symbol", "tickersymbol", "stock", "security", "code"];
const SHARE_COLS = ["shares", "quantity", "qty", "units", "position", "sharesheld", "holding"];
const VALUE_COLS = ["marketvalue", "value", "mv", "amount", "notional", "exposure", "valueusd", "marketvalueusd", "usd"];
const SIDE_COLS = ["side", "longshort", "direction", "ls"];
const SECTOR_COLS = ["sector", "gicssector"];

function num(v: unknown): number | null {
  if (typeof v === "number") return isFinite(v) ? v : null;
  const s = String(v ?? "").trim();
  if (!s) return null;
  const neg = /^\(.*\)$/.test(s);
  const n = Number(s.replace(/[(),$\s]/g, ""));
  return isFinite(n) ? (neg ? -n : n) : null;
}

function parseCsv(text: string): unknown[][] {
  const rows: string[][] = [];
  let row: string[] = [], cell = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') q = false;
      else cell += c;
    } else if (c === '"') q = true;
    else if (c === "," || c === "\t" || c === ";") { row.push(cell); cell = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(cell); rows.push(row); row = []; cell = "";
    } else cell += c;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows.filter((r) => r.some((x) => x.trim()));
}

const BY_SYMBOL = new Map(TICKERS.map((t) => [t.symbol, t]));

/** Positions from an Excel (.xlsx) or CSV file: a header row with a ticker column and shares or value. */
export async function parsePortfolioFile(file: File): Promise<{ positions: Position[]; note: string }> {
  const rows: unknown[][] = /\.(csv|txt|tsv)$/i.test(file.name)
    ? parseCsv(await file.text())
    : ((await readSheet(file)) as unknown[][]);
  if (!rows.length) throw new Error("The file is empty.");

  const headerAt = rows.slice(0, 10).findIndex((r) => r.some((c) => TICKER_COLS.includes(norm(c))));
  if (headerAt < 0) throw new Error("Couldn't find a Ticker or Symbol column in the first 10 rows.");
  const header = rows[headerAt].map(norm);
  const col = (names: string[]) => header.findIndex((h) => names.includes(h));
  const iT = col(TICKER_COLS), iS = col(SHARE_COLS), iV = col(VALUE_COLS), iSide = col(SIDE_COLS), iSec = col(SECTOR_COLS);
  if (iS < 0 && iV < 0) throw new Error("Couldn't find a Shares (or Quantity) or a Market Value column.");

  const positions: Position[] = [];
  let skipped = 0;
  for (const r of rows.slice(headerAt + 1)) {
    const ticker = String(r[iT] ?? "").trim().toUpperCase();
    if (!ticker || /^(total|cash)/i.test(ticker)) continue;
    const mode = iS >= 0 && num(r[iS]) != null ? "shares" : "value";
    let amount = num(r[mode === "shares" ? iS : iV]);
    if (amount == null || amount === 0) { skipped++; continue; }
    if (iSide >= 0 && /^s/i.test(String(r[iSide] ?? "").trim()) && amount > 0) amount = -amount;
    const known = BY_SYMBOL.get(ticker);
    positions.push({
      id: crypto.randomUUID(),
      ticker,
      name: known?.name,
      sector: (iSec >= 0 ? String(r[iSec] ?? "").trim() : "") || known?.sector,
      mode,
      amount: String(amount),
    });
  }
  if (!positions.length) throw new Error("No positions found under the header row.");
  const note = `Loaded ${positions.length} positions from ${file.name}${skipped ? `, skipped ${skipped} rows without a size` : ""}.`;
  return { positions, note };
}
