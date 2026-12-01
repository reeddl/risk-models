"use client";

import * as React from "react";

/** The animations are decoration, so if one fails (no WebGL, old browser) the page carries on without it. */
export class VisualBoundary extends React.Component<{ children: React.ReactNode }, { error: string | null }> {
  state = { error: null as string | null };
  static getDerivedStateFromError(e: unknown) {
    return { error: e instanceof Error ? e.message : String(e) };
  }
  componentDidCatch(e: unknown) {
    console.warn("Animation turned off:", e);
  }
  render() {
    return this.state.error ? <span className="sr-only" data-visual-error={this.state.error}>Animation unavailable: {this.state.error}</span> : this.props.children;
  }
}
