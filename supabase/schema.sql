-- Supabase PostgreSQL Schema for AI Liquidation & Short-Squeeze Detector
-- Free-for.dev Managed Data Services (500MB free Postgres)

create table if not exists squeeze_events (
  id uuid default gen_random_uuid() primary key,
  created_at timestamptz default now() not null,
  symbol text not null,
  squeeze_type text not null, -- 'SHORT_SQUEEZE' | 'LONG_SQUEEZE'
  score numeric(5,2) not null,
  trigger_price numeric(18,6) not null,
  total_oi_usd numeric(20,2) not null,
  oi_change_pct numeric(8,2) not null,
  funding_annualized numeric(8,2) not null,
  long_liq_15m numeric(18,2) not null,
  short_liq_15m numeric(18,2) not null,
  ai_briefing text,
  price_after_1h numeric(18,6),
  outcome_pct numeric(8,2)
);

create index if not exists idx_squeeze_events_created on squeeze_events (created_at desc);
create index if not exists idx_squeeze_events_symbol on squeeze_events (symbol);

alter table squeeze_events enable row level security;

drop policy if exists "Allow public read access to squeeze_events" on squeeze_events;
create policy "Allow public read access to squeeze_events"
  on squeeze_events
  for select
  to anon, authenticated
  using (true);

drop policy if exists "Restrict squeeze_events writes to service_role" on squeeze_events;
create policy "Restrict squeeze_events writes to service_role"
  on squeeze_events
  for all
  to service_role
  using (true)
  with check (true);

-- Time-series market snapshots for charts & ML model training
create table if not exists market_snapshots (
  id uuid default gen_random_uuid() primary key,
  created_at timestamptz default now() not null,
  symbol text not null,
  price numeric(18,6) not null,
  open_interest_usd numeric(20,2) not null,
  oi_change_pct numeric(8,2) not null default 0,
  funding_annualized numeric(8,2) not null default 0,
  volume_24h_usd numeric(20,2) not null default 0,
  long_short_ratio numeric(8,4) not null default 1.0,
  rsi_14 numeric(6,2),
  atr_pct numeric(8,4),
  volume_spike_ratio numeric(8,3),
  oi_price_divergence numeric(8,2),
  long_liq_15m numeric(18,2) not null default 0,
  short_liq_15m numeric(18,2) not null default 0
);

create index if not exists idx_market_snapshots_symbol_created
  on market_snapshots (symbol, created_at desc);

alter table market_snapshots enable row level security;

drop policy if exists "Allow public read access to market_snapshots" on market_snapshots;
create policy "Allow public read access to market_snapshots"
  on market_snapshots
  for select
  to anon, authenticated
  using (true);

drop policy if exists "Restrict market_snapshots writes to service_role" on market_snapshots;
create policy "Restrict market_snapshots writes to service_role"
  on market_snapshots
  for all
  to service_role
  using (true)
  with check (true);
