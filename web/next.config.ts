import type { NextConfig } from "next";

// Static export: the page is plain HTML/JS on Vercel's CDN, and the Python functions in
// the repo's top-level api/ folder serve /api/*.
const nextConfig: NextConfig = {
  output: "export",
  images: { unoptimized: true },
  trailingSlash: false,
};

export default nextConfig;
