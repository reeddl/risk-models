"use client";

import * as React from "react";
import { ChevronsUpDown, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Command, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { TICKERS, type Ticker } from "@/lib/tickers";
import { searchTickers, type Suggestion } from "@/lib/api";
import { cn } from "@/lib/utils";

function localMatches(q: string): Ticker[] {
  const s = q.trim().toUpperCase();
  if (!s) return TICKERS.slice(0, 12);
  const starts = TICKERS.filter((t) => t.symbol.startsWith(s));
  const named = TICKERS.filter((t) => !t.symbol.startsWith(s) && t.name.toUpperCase().includes(s));
  return [...starts, ...named].slice(0, 12);
}

export function TickerCombobox({
  value, name, onSelect, autoFocus,
}: {
  value: string;
  name?: string;
  onSelect: (t: { symbol: string; name?: string; sector?: string }) => void;
  autoFocus?: boolean;
}) {
  const [open, setOpen] = React.useState(!!autoFocus && !value);
  const [query, setQuery] = React.useState("");
  const [remote, setRemote] = React.useState<Suggestion[]>([]);
  const [loading, setLoading] = React.useState(false);
  const local = React.useMemo(() => localMatches(query), [query]);

  React.useEffect(() => {
    const q = query.trim();
    if (q.length < 1 || local.length >= 6) {
      setRemote([]);
      return;
    }
    const ctl = new AbortController();
    const t = setTimeout(async () => {
      setLoading(true);
      const res = await searchTickers(q, ctl.signal);
      if (!ctl.signal.aborted) {
        const have = new Set(local.map((l) => l.symbol));
        setRemote(res.filter((r) => r.symbol && !have.has(r.symbol)));
        setLoading(false);
      }
    }, 250);
    return () => { clearTimeout(t); ctl.abort(); setLoading(false); };
  }, [query, local]);

  const pick = (t: { symbol: string; name?: string; sector?: string }) => {
    onSelect(t);
    setOpen(false);
    setQuery("");
  };
  const typed = query.trim().toUpperCase();
  const exact = [...local, ...remote].some((t) => t.symbol === typed);

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="outline" role="combobox" aria-expanded={open} className="w-full justify-between px-3 font-normal">
          {value ? (
            <span className="flex min-w-0 items-baseline gap-2">
              <span className="font-semibold">{value}</span>
              {name && <span className="text-muted-foreground truncate text-xs">{name}</span>}
            </span>
          ) : (
            <span className="text-muted-foreground">Search ticker…</span>
          )}
          <ChevronsUpDown className="opacity-50" />
        </Button>
      </PopoverTrigger>
      <PopoverContent className="w-[min(22rem,calc(100vw-2rem))]">
        <Command shouldFilter={false}>
          <CommandInput placeholder="Ticker or company name" value={query} onValueChange={setQuery} />
          <CommandList>
            <CommandEmpty>{loading ? "Searching…" : "No matches."}</CommandEmpty>
            {local.length > 0 && (
              <CommandGroup heading={query ? "Suggestions" : "Popular"}>
                {local.map((t) => (
                  <CommandItem key={t.symbol} value={t.symbol} onSelect={() => pick(t)}>
                    <span className="w-16 font-semibold">{t.symbol}</span>
                    <span className="truncate">{t.name}</span>
                    <span className="text-muted-foreground ml-auto text-right text-xs whitespace-nowrap">{t.sector || t.type}</span>
                  </CommandItem>
                ))}
              </CommandGroup>
            )}
            {(remote.length > 0 || loading) && (
              <CommandGroup heading="More results">
                {loading && <div className="text-muted-foreground flex items-center gap-2 px-2 py-1.5 text-sm"><Loader2 className="size-3 animate-spin" /> Searching</div>}
                {remote.map((t) => (
                  <CommandItem key={t.symbol} value={t.symbol} onSelect={() => pick(t)}>
                    <span className="w-16 font-semibold">{t.symbol}</span>
                    <span className="truncate">{t.name}</span>
                    <span className="text-muted-foreground ml-auto text-xs">{t.exchange}</span>
                  </CommandItem>
                ))}
              </CommandGroup>
            )}
            {typed && !exact && /^[A-Z0-9.\-^=]{1,15}$/.test(typed) && (
              <CommandGroup>
                <CommandItem value={`use-${typed}`} onSelect={() => pick({ symbol: typed })}>
                  Use <span className={cn("font-semibold")}>{typed}</span> as typed
                </CommandItem>
              </CommandGroup>
            )}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  );
}
