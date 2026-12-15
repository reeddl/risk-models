import type { Position, RunResult } from "./types";
import { changedOnly, type LimitValues } from "./limits";

const CID_KEY = "riskmodels.client_id";

/** A random id kept in this browser, so saved portfolios come back on the next visit. */
export function clientId(): string {
  try {
    let id = localStorage.getItem(CID_KEY);
    if (!id) {
      id = crypto.randomUUID();
      localStorage.setItem(CID_KEY, id);
    }
    return id;
  } catch {
    return "anonymous-session";
  }
}

export function toPayload(positions: Position[]) {
  return positions
    .filter((p) => p.ticker.trim() && p.amount.trim() && Number(p.amount) !== 0)
    .map((p) => ({
      ticker: p.ticker.trim().toUpperCase(),
      sector: p.sector || undefined,
      [p.mode]: Number(p.amount.replace(/[,$\s]/g, "")),
    }));
}

/** Runs the models. ``limits`` holds only settings changed from the defaults; none are sent when nothing changed. */
export async function runModels(positions: Position[], nav: number | null, demo: boolean, name?: string, limits?: LimitValues): Promise<RunResult> {
  const changed = changedOnly(limits ?? {});
  const res = await fetch("/api/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      positions: toPayload(positions), nav, demo, client_id: clientId(), name,
      ...(Object.keys(changed).length ? { limits: changed } : {}),
    }),
  });
  const data = await res.json().catch(() => ({ error: `Server error (${res.status})` }));
  if (!res.ok) throw new Error(data.error || `Server error (${res.status})`);
  return data as RunResult;
}

export type Suggestion = { symbol: string; name: string; sector: string; type: string; exchange?: string };

export async function searchTickers(q: string, signal?: AbortSignal): Promise<Suggestion[]> {
  try {
    const res = await fetch(`/api/search?q=${encodeURIComponent(q)}`, { signal });
    if (!res.ok) return [];
    return (await res.json()).results ?? [];
  } catch {
    return [];
  }
}

export type Saved = { name: string; nav: number | null; positions: Position[]; updated_at?: string };

const LOCAL_KEY = "riskmodels.portfolios";

function localList(): Saved[] {
  try {
    return JSON.parse(localStorage.getItem(LOCAL_KEY) || "[]");
  } catch {
    return [];
  }
}

/** Saved portfolios: Supabase when the app has a database, this browser otherwise. */
export async function listSaved(): Promise<{ where: "cloud" | "browser"; items: Saved[] }> {
  try {
    const res = await fetch(`/api/portfolios?client_id=${encodeURIComponent(clientId())}`);
    const data = await res.json();
    if (data.enabled) return { where: "cloud", items: data.portfolios };
  } catch {}
  return { where: "browser", items: localList() };
}

export async function savePortfolio(item: Saved, where: "cloud" | "browser") {
  if (where === "cloud") {
    const res = await fetch("/api/portfolios", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ client_id: clientId(), ...item }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || "Couldn't save");
    return;
  }
  const items = localList().filter((x) => x.name !== item.name);
  items.unshift({ ...item, updated_at: new Date().toISOString() });
  try {
    localStorage.setItem(LOCAL_KEY, JSON.stringify(items.slice(0, 30)));
  } catch {}
}

export async function deletePortfolio(name: string, where: "cloud" | "browser") {
  if (where === "cloud") {
    await fetch("/api/portfolios", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ client_id: clientId(), name, delete: true }),
    });
    return;
  }
  try {
    localStorage.setItem(LOCAL_KEY, JSON.stringify(localList().filter((x) => x.name !== name)));
  } catch {}
}
