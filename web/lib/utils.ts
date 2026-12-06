import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export const pct = (x: number | null | undefined, d = 1) =>
  x == null || !isFinite(x) ? "–" : `${(x * 100).toFixed(d)}%`;

export const money = (x: number | null | undefined) =>
  x == null || !isFinite(x)
    ? "–"
    : new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 }).format(x);

export const num = (x: number | null | undefined, d = 2) =>
  x == null || !isFinite(x) ? "–" : x.toFixed(d);
