"use client";

import * as React from "react";
import { FileSpreadsheet, FolderOpen, Plus, Save, Trash2, Upload, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { TickerCombobox } from "@/components/ticker-combobox";
import { parsePortfolioFile } from "@/lib/excel";
import { deletePortfolio, listSaved, savePortfolio, type Saved } from "@/lib/api";
import type { Position } from "@/lib/types";
import { cn } from "@/lib/utils";

export const newRow = (): Position => ({ id: crypto.randomUUID(), ticker: "", mode: "value", amount: "" });

function ModeToggle({ mode, onChange }: { mode: Position["mode"]; onChange: (m: Position["mode"]) => void }) {
  return (
    <div className="bg-muted inline-flex h-9 shrink-0 rounded-md p-[3px] text-xs">
      {(["value", "shares"] as const).map((m) => (
        <button
          key={m}
          type="button"
          onClick={() => onChange(m)}
          className={cn(
            "rounded-[5px] px-2.5 font-medium transition-colors",
            mode === m ? "bg-background text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground",
          )}
        >
          {m === "value" ? "$" : "Shares"}
        </button>
      ))}
    </div>
  );
}

function SavedMenu({ current, onLoad }: { current: { name: string; nav: string; positions: Position[] }; onLoad: (s: Saved) => void }) {
  const [open, setOpen] = React.useState(false);
  const [items, setItems] = React.useState<Saved[]>([]);
  const [where, setWhere] = React.useState<"cloud" | "browser">("browser");
  const [name, setName] = React.useState(current.name);
  const [msg, setMsg] = React.useState("");

  const refresh = React.useCallback(async () => {
    const r = await listSaved();
    setWhere(r.where);
    setItems(r.items);
  }, []);
  React.useEffect(() => { if (open) { refresh(); setName(current.name); setMsg(""); } }, [open, refresh, current.name]);

  const save = async () => {
    const n = name.trim();
    if (!n) return;
    try {
      await savePortfolio({ name: n, nav: current.nav ? Number(current.nav) : null, positions: current.positions }, where);
      setMsg(`Saved "${n}"`);
      refresh();
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="sm"><FolderOpen /> Saved</Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80 p-3">
        <div className="flex gap-2">
          <Input value={name} onChange={(e) => setName(e.target.value)} placeholder="Portfolio name" className="h-8" />
          <Button size="sm" onClick={save} disabled={!name.trim() || !current.positions.some((p) => p.ticker)}><Save /> Save</Button>
        </div>
        {msg && <p className="text-muted-foreground mt-2 text-xs">{msg}</p>}
        <div className="mt-3 max-h-64 overflow-y-auto">
          {items.length === 0 ? (
            <p className="text-muted-foreground py-3 text-center text-sm">Nothing saved yet.</p>
          ) : (
            items.map((s) => (
              <div key={s.name} className="hover:bg-accent group flex items-center gap-2 rounded-md px-2 py-1.5">
                <button className="min-w-0 flex-1 text-left text-sm" onClick={() => { onLoad(s); setOpen(false); }}>
                  <div className="truncate font-medium">{s.name}</div>
                  <div className="text-muted-foreground text-xs">{s.positions.length} positions</div>
                </button>
                <button
                  aria-label={`Delete ${s.name}`}
                  className="text-muted-foreground hover:text-destructive opacity-0 group-hover:opacity-100"
                  onClick={async () => { await deletePortfolio(s.name, where); refresh(); }}
                >
                  <Trash2 className="size-4" />
                </button>
              </div>
            ))
          )}
        </div>
        <p className="text-muted-foreground mt-2 border-t pt-2 text-[11px]">
          {where === "cloud" ? "Saved to the app's database for this browser." : "Saved in this browser only."}
        </p>
      </PopoverContent>
    </Popover>
  );
}

export function PortfolioEditor({
  positions, setPositions, nav, setNav, name, setName,
}: {
  positions: Position[];
  setPositions: React.Dispatch<React.SetStateAction<Position[]>>;
  nav: string;
  setNav: (v: string) => void;
  name: string;
  setName: (v: string) => void;
}) {
  const [tab, setTab] = React.useState("manual");
  const [fileNote, setFileNote] = React.useState<{ ok: boolean; text: string } | null>(null);
  const [dragging, setDragging] = React.useState(false);
  const fileRef = React.useRef<HTMLInputElement>(null);

  const update = (id: string, patch: Partial<Position>) =>
    setPositions((ps) => ps.map((p) => (p.id === id ? { ...p, ...patch } : p)));
  const remove = (id: string) =>
    setPositions((ps) => (ps.length > 1 ? ps.filter((p) => p.id !== id) : [newRow()]));

  const onFile = async (file?: File | null) => {
    if (!file) return;
    try {
      const { positions: ps, note } = await parsePortfolioFile(file);
      setPositions(ps);
      setName(file.name.replace(/\.[^.]+$/, ""));
      setFileNote({ ok: true, text: note });
      setTab("manual");
    } catch (e) {
      setFileNote({ ok: false, text: (e as Error).message });
    }
  };

  return (
    <Tabs value={tab} onValueChange={setTab}>
      <div className="flex items-center justify-between gap-2">
        <TabsList>
          <TabsTrigger value="manual">Enter positions</TabsTrigger>
          <TabsTrigger value="upload"><FileSpreadsheet className="size-4" /> Upload Excel</TabsTrigger>
        </TabsList>
        <SavedMenu
          current={{ name, nav, positions }}
          onLoad={(s) => { setPositions(s.positions.length ? s.positions : [newRow()]); setNav(s.nav ? String(s.nav) : ""); setName(s.name); }}
        />
      </div>

      <TabsContent value="manual" className="space-y-2">
        {fileNote?.ok && (
          <p className="text-muted-foreground flex items-center justify-between text-xs">
            {fileNote.text}
            <button onClick={() => setFileNote(null)} aria-label="Dismiss"><X className="size-3" /></button>
          </p>
        )}
        <div className="text-muted-foreground hidden grid-cols-[minmax(0,1fr)_auto_9rem_2rem] gap-2 px-1 text-xs sm:grid">
          <span>Ticker</span><span className="w-[6.5rem]">Size in</span><span>Amount (negative = short)</span><span />
        </div>
        {positions.map((p, i) => (
          <div key={p.id} className="grid grid-cols-[minmax(0,1fr)_2rem] gap-2 sm:grid-cols-[minmax(0,1fr)_auto_9rem_2rem]">
            <TickerCombobox
              value={p.ticker}
              name={p.name}
              autoFocus={i === positions.length - 1 && i > 0 && !p.ticker}
              onSelect={(t) => update(p.id, { ticker: t.symbol, name: t.name, sector: t.sector })}
            />
            <Button variant="ghost" size="icon" className="sm:order-last" onClick={() => remove(p.id)} aria-label="Remove position">
              <X />
            </Button>
            <div className="col-span-2 flex gap-2 sm:col-span-1 sm:contents">
              <ModeToggle mode={p.mode} onChange={(m) => update(p.id, { mode: m })} />
              <Input
                inputMode="decimal"
                placeholder={p.mode === "value" ? "25,000" : "100"}
                value={p.amount}
                onChange={(e) => update(p.id, { amount: e.target.value })}
                className={cn("text-right", Number(p.amount.replace(/[,$\s]/g, "")) < 0 && "text-loss")}
              />
            </div>
          </div>
        ))}
        <div className="flex flex-wrap items-center gap-2 pt-1">
          <Button variant="outline" size="sm" onClick={() => setPositions((ps) => [...ps, newRow()])} disabled={positions.length >= 60}>
            <Plus /> Add position
          </Button>
          <div className="ml-auto flex items-center gap-2">
            <label htmlFor="nav" className="text-muted-foreground text-xs whitespace-nowrap">NAV ($, optional)</label>
            <Input id="nav" inputMode="decimal" placeholder="Long value" value={nav} onChange={(e) => setNav(e.target.value)} className="h-8 w-32 text-right" />
          </div>
        </div>
      </TabsContent>

      <TabsContent value="upload">
        <div
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => { e.preventDefault(); setDragging(false); onFile(e.dataTransfer.files?.[0]); }}
          onClick={() => fileRef.current?.click()}
          className={cn(
            "flex cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border border-dashed px-4 py-10 text-center transition-colors",
            dragging ? "border-ring bg-accent" : "hover:bg-accent/50",
          )}
        >
          <Upload className="text-muted-foreground size-6" />
          <p className="text-sm font-medium">Drop an .xlsx or .csv file, or click to choose one</p>
          <p className="text-muted-foreground max-w-sm text-xs">
            One row per holding, with a Ticker column and either Shares or Market Value. Shorts as negative numbers or a Side column.
          </p>
          <input ref={fileRef} type="file" accept=".xlsx,.csv,.tsv,.txt" className="hidden" onChange={(e) => { onFile(e.target.files?.[0]); e.target.value = ""; }} />
        </div>
        {fileNote && !fileNote.ok && <p className="text-loss mt-2 text-sm">{fileNote.text}</p>}
      </TabsContent>
    </Tabs>
  );
}
