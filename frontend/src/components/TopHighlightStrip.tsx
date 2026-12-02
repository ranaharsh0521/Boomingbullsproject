import { ArrowUpRight, Flame, ShieldAlert, TrendingDown, TrendingUp } from "lucide-react";
import type { SignalItem, ValidationMetricsResponse } from "../types";

interface Props {
  items: SignalItem[];
  validation: ValidationMetricsResponse | null;
  onSelectSymbol: (sym: string) => void;
}

function formatUsdCompact(value: number): string {
  if (value >= 1e9) return `$${(value / 1e9).toFixed(2)}B`;
  if (value >= 1e6) return `$${(value / 1e6).toFixed(1)}M`;
  if (value >= 1e3) return `$${(value / 1e3).toFixed(1)}K`;
  return `$${value.toFixed(0)}`;
}

export function TopHighlightStrip({ items, validation, onSelectSymbol }: Props) {
  const topCoins = items.slice(0, 4);
  const topShort = [...items].sort(
    (a, b) => (b.ml_prediction?.short_squeeze_prob ?? 0) - (a.ml_prediction?.short_squeeze_prob ?? 0)
  )[0];
  const topLong = [...items].sort(
    (a, b) => (b.ml_prediction?.long_squeeze_prob ?? 0) - (a.ml_prediction?.long_squeeze_prob ?? 0)
  )[0];

  const totalVol24h = items.reduce((acc, i) => acc + (i.snapshot.volume_24h || 0), 0);
  const totalOi = items.reduce((acc, i) => acc + (i.snapshot.open_interest || 0), 0);
  const anomalyCount = items.filter((i) => i.ml_prediction?.is_anomaly).length;

  return (
    <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
      {/* Top Coins Mini Screener (Delta style) */}
      <div className="bg-[#12161c] border border-[#1e242d] rounded-lg p-3.5">
        <div className="flex items-center justify-between mb-2.5">
          <span className="text-xs font-semibold text-slate-200">Top Coins</span>
          <span className="text-[10px] text-slate-500">Live Perpetuals</span>
        </div>
        <div className="space-y-1.5">
          {topCoins.length === 0 ? (
            <div className="text-xs text-slate-500 py-4 text-center">Connecting feeds...</div>
          ) : (
            topCoins.map((item) => {
              const chg = item.market_24h?.change_pct ?? 0;
              return (
                <button
                  key={item.snapshot.symbol}
                  type="button"
                  onClick={() => onSelectSymbol(item.snapshot.symbol)}
                  className="w-full flex items-center justify-between text-xs py-0.5 px-1.5 rounded hover:bg-[#1a2029] transition-colors"
                >
                  <span className="font-semibold text-slate-200">{item.snapshot.symbol}</span>
                  <div className="flex items-center gap-3 font-mono-num">
                    <span className="text-slate-300">
                      ${item.snapshot.price.toLocaleString(undefined, { maximumFractionDigits: 4 })}
                    </span>
                    <span
                      className={`w-14 text-right ${
                        chg >= 0 ? "text-[#0ecb81]" : "text-[#f6465d]"
                      }`}
                    >
                      {chg >= 0 ? "+" : ""}
                      {chg.toFixed(2)}%
                    </span>
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>

      {/* Highest Short Squeeze Probability */}
      <div className="bg-gradient-to-br from-[#12161c] to-[#0f1f1a] border border-[#1e2e26] rounded-lg p-3.5 flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-[#0ecb81] flex items-center gap-1">
            <TrendingUp className="w-3.5 h-3.5" /> Top Short Squeeze Risk
          </span>
          <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#0ecb81]/10 text-[#0ecb81]">
            {topShort ? `${topShort.signal.score}/100` : "--"}
          </span>
        </div>
        {topShort ? (
          <div className="flex items-end justify-between mt-2">
            <div>
              <div className="text-base font-bold text-white">{topShort.snapshot.symbol}</div>
              <div className="text-[11px] text-slate-400">
                Funding {topShort.signal.funding_annualized}% • OI {topShort.signal.oi_change_pct > 0 ? "+" : ""}
                {topShort.signal.oi_change_pct}%
              </div>
              <button
                type="button"
                onClick={() => onSelectSymbol(topShort.snapshot.symbol)}
                className="mt-2 inline-flex items-center gap-1 text-[11px] font-semibold text-amber-400 hover:text-amber-300"
              >
                INSPECT CHART <ArrowUpRight className="w-3 h-3" />
              </button>
            </div>
            <div className="text-right font-mono-num">
              <div className="text-2xl font-bold text-[#0ecb81]">
                {(topShort.ml_prediction?.short_squeeze_prob ?? 0).toFixed(1)}%
              </div>
              <div className="text-[10px] text-slate-400">ML Probability</div>
            </div>
          </div>
        ) : (
          <div className="text-xs text-slate-500 py-4">Awaiting telemetry...</div>
        )}
      </div>

      {/* Highest Long Squeeze Probability */}
      <div className="bg-gradient-to-br from-[#12161c] to-[#231218] border border-[#341c24] rounded-lg p-3.5 flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-[#f6465d] flex items-center gap-1">
            <TrendingDown className="w-3.5 h-3.5" /> Top Long Squeeze Risk
          </span>
          <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#f6465d]/10 text-[#f6465d]">
            {topLong ? `${topLong.signal.score}/100` : "--"}
          </span>
        </div>
        {topLong ? (
          <div className="flex items-end justify-between mt-2">
            <div>
              <div className="text-base font-bold text-white">{topLong.snapshot.symbol}</div>
              <div className="text-[11px] text-slate-400">
                Funding {topLong.signal.funding_annualized}% • L:S{" "}
                {(topLong.indicators?.long_short_ratio ?? 1).toFixed(2)}
              </div>
              <button
                type="button"
                onClick={() => onSelectSymbol(topLong.snapshot.symbol)}
                className="mt-2 inline-flex items-center gap-1 text-[11px] font-semibold text-amber-400 hover:text-amber-300"
              >
                INSPECT CHART <ArrowUpRight className="w-3 h-3" />
              </button>
            </div>
            <div className="text-right font-mono-num">
              <div className="text-2xl font-bold text-[#f6465d]">
                {(topLong.ml_prediction?.long_squeeze_prob ?? 0).toFixed(1)}%
              </div>
              <div className="text-[10px] text-slate-400">ML Probability</div>
            </div>
          </div>
        ) : (
          <div className="text-xs text-slate-500 py-4">Awaiting telemetry...</div>
        )}
      </div>

      {/* Market & AI Pulse */}
      <div className="bg-[#12161c] border border-[#1e242d] rounded-lg p-3.5 flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-amber-400 flex items-center gap-1">
            <Flame className="w-3.5 h-3.5" /> Derivatives Intelligence
          </span>
          <span className="text-[10px] text-slate-400">
            {validation?.ml_model_loaded ? "ML Ensemble Active" : "Heuristic Mode"}
          </span>
        </div>
        <div className="grid grid-cols-2 gap-2 mt-2 text-xs font-mono-num">
          <div>
            <div className="text-[10px] text-slate-500">Tracked 24h Vol</div>
            <div className="font-bold text-slate-100">{formatUsdCompact(totalVol24h)}</div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500">Aggregated OI</div>
            <div className="font-bold text-sky-400">{formatUsdCompact(totalOi)}</div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500">Active Anomalies</div>
            <div className="font-bold text-amber-300 flex items-center gap-1">
              <ShieldAlert className="w-3 h-3" /> {anomalyCount} / {items.length}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500">1h Win Rate</div>
            <div className="font-bold text-[#0ecb81]">
              {validation?.live_validation.resolved_1h
                ? `${validation.live_validation.win_rate_pct}%`
                : "Tracking"}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
