"""Optional Postgres (Supabase) storage for saved portfolios and run history.

Uses the connection string the Supabase Vercel integration adds to the project
(POSTGRES_URL_NON_POOLING or POSTGRES_URL). With neither set, `enabled()` is False and the
app keeps saved portfolios in the browser instead. Tables are created on first use, with
row level security on and no policies, so Supabase's public REST API can't read them;
only this server-side connection can.
"""
from __future__ import annotations

import json
import os
import ssl
from urllib.parse import unquote, urlparse

SCHEMA = """
create table if not exists risk_portfolios (
  id uuid primary key default gen_random_uuid(),
  client_id text not null,
  name text not null,
  nav double precision,
  positions jsonb not null,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (client_id, name)
);
alter table risk_portfolios enable row level security;
create table if not exists risk_runs (
  id uuid primary key default gen_random_uuid(),
  client_id text not null,
  portfolio_name text,
  demo boolean not null default false,
  summary jsonb not null,
  created_at timestamptz not null default now()
);
alter table risk_runs enable row level security;
create index if not exists risk_runs_client on risk_runs (client_id, created_at desc);
"""
_ready = False


def _url() -> str | None:
    return os.environ.get("POSTGRES_URL_NON_POOLING") or os.environ.get("POSTGRES_URL")


def enabled() -> bool:
    return bool(_url())


def connect():
    import pg8000.native  # imported here so the app runs without it

    u = urlparse(_url())
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE   # Supabase's pooler cert isn't in the default store
    return pg8000.native.Connection(
        user=unquote(u.username or ""), password=unquote(u.password or ""), host=u.hostname,
        port=u.port or 5432, database=(u.path or "/postgres").lstrip("/") or "postgres",
        ssl_context=ctx, timeout=10)


def _conn():
    global _ready
    con = connect()
    if not _ready:
        for stmt in [s.strip() for s in SCHEMA.split(";") if s.strip()]:
            con.run(stmt)
        _ready = True
    return con


def list_portfolios(client_id: str) -> list[dict]:
    con = _conn()
    try:
        rows = con.run("select name, nav, positions, updated_at from risk_portfolios "
                       "where client_id = :c order by updated_at desc limit 50", c=client_id)
    finally:
        con.close()
    return [{"name": r[0], "nav": r[1], "positions": r[2] if not isinstance(r[2], str) else json.loads(r[2]),
             "updated_at": str(r[3])} for r in rows]


def save_portfolio(client_id: str, name: str, nav, positions: list) -> None:
    con = _conn()
    try:
        con.run("insert into risk_portfolios (client_id, name, nav, positions) values (:c, :n, :v, cast(:p as jsonb)) "
                "on conflict (client_id, name) do update set nav = excluded.nav, "
                "positions = excluded.positions, updated_at = now()",
                c=client_id, n=name, v=nav, p=json.dumps(positions))
    finally:
        con.close()


def delete_portfolio(client_id: str, name: str) -> None:
    con = _conn()
    try:
        con.run("delete from risk_portfolios where client_id = :c and name = :n", c=client_id, n=name)
    finally:
        con.close()


def log_run(client_id: str, name: str | None, demo: bool, summary: dict) -> None:
    con = _conn()
    try:
        con.run("insert into risk_runs (client_id, portfolio_name, demo, summary) "
                "values (:c, :n, :d, cast(:s as jsonb))",
                c=client_id, n=name, d=demo, s=json.dumps(summary, default=str))
    finally:
        con.close()
