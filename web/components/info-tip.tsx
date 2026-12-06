"use client";

import type { ReactNode } from "react";
import { Info } from "lucide-react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { cn } from "@/lib/utils";

/** A small "i" that opens a plain-language explanation. Click or tap, so it works on phones too. */
export function InfoTip({ text, label, className }: { text: string; label: string; className?: string }) {
  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          type="button"
          aria-label={`What ${label} means`}
          className={cn("text-muted-foreground hover:text-foreground inline-flex shrink-0 align-middle transition-colors", className)}
        >
          <Info className="size-3.5" />
        </button>
      </PopoverTrigger>
      <PopoverContent side="top" align="center" className="w-72 p-3 text-xs leading-relaxed font-normal normal-case">
        {text}
      </PopoverContent>
    </Popover>
  );
}

/** A label followed by its explanation icon. */
export function Term({ children, tip }: { children: ReactNode; tip: string }) {
  return (
    <span className="inline-flex items-center gap-1">
      {children}
      <InfoTip text={tip} label={typeof children === "string" ? children : "this"} />
    </span>
  );
}
