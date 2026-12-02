import type { SignalItem } from "../types";

interface Props {
  items: SignalItem[];
  selectedSymbol: string;
  onSelectSymbol: (sym: string) => void;
}

export function LiquidationHeatmap({ items, selectedSymbol, onSelectSymbol }: Props) {
  const active = items.find((d) => d.snapshot.symbol === selectedSymbol) || items[0];
  const clusters = active?.clusters || [];
  const maxUsd = Math.max(...clusters.map((c) => c.est_usd_m), 1);
  const upper = clusters.filter((c) => c.side === "SHORT_LIQ");
  const lower = clusters.filter((c) => c.side === "LONG_LIQ");

  return (
    <section className="bg-[#12161c] border border-[#1e242d] rounded-xl p-5">
      <div className="flex flex-wrap justify-between items-center mb-4 gap-3">
        <div>
          <h2 className="text-lg font-bold text-amber-400">🔥 LIQUIDATION CLUSTER HEATMAP</h2>
          <p className="text-xs text-slate-400">
            Estimated leveraged liquidation density bands above &amp; below mark price
          </p>
        </div>
        <select
          value={active?.snapshot.symbol || selectedSymbol}
          onChange={(e) => onSelectSymbol(e.target.value)}
          className="bg-slate-950 border border-slate-700 text-sm rounded px-3 py-1.5 text-slate-200"
        >
          {items.map((d) => (
            <option key={d.snapshot.symbol} value={d.snapshot.symbol}>
              {d.snapshot.symbol}
            </option>
          ))}
        </select>
      </div>

      {!active ? (
        <div className="text-xs text-slate-500">No cluster telemetry loaded yet.</div>
      ) : (
        <div className="space-y-2 text-xs">
          {upper.map((c) => {
            const pctWidth = Math.min(Math.max((c.est_usd_m / maxUsd) * 100, 6), 100);
            return (
              <div key={`${c.side}-${c.leverage}`} className="grid grid-cols-12 items-center gap-3">
                <div className="col-span-4 sm:col-span-3 font-bold text-emerald-300">
                  ${c.price.toLocaleString()} <span className="text-slate-500">({c.leverage})</span>
                </div>
                <div className="col-span-5 sm:col-span-7 bg-slate-950 rounded h-5 overflow-hidden border border-slate-800/80 flex items-center">
                  <div
                    className="bg-gradient-to-r from-emerald-900/60 to-emerald-400 h-full transition-all duration-500"
                    style={{ width: `${pctWidth.toFixed(2)}%` }}
                  />
                </div>
                <div className="col-span-3 sm:col-span-2 text-right text-slate-300">
                  ${c.est_usd_m.toFixed(2)}M{" "}
                  <span className="text-slate-500">
                    ({c.distance_pct > 0 ? "+" : ""}
                    {c.distance_pct.toFixed(2)}%)
                  </span>
                </div>
              </div>
            );
          })}

          <div className="my-2 py-1.5 px-3 bg-amber-500/10 border border-amber-500/40 rounded text-center text-xs font-bold text-amber-300">
            ── CURRENT MARK PRICE: ${active.snapshot.price.toLocaleString()} ──
          </div>

          {lower.map((c) => {
            const pctWidth = Math.min(Math.max((c.est_usd_m / maxUsd) * 100, 6), 100);
            return (
              <div key={`${c.side}-${c.leverage}`} className="grid grid-cols-12 items-center gap-3">
                <div className="col-span-4 sm:col-span-3 font-bold text-rose-300">
                  ${c.price.toLocaleString()} <span className="text-slate-500">({c.leverage})</span>
                </div>
                <div className="col-span-5 sm:col-span-7 bg-slate-950 rounded h-5 overflow-hidden border border-slate-800/80 flex items-center">
                  <div
                    className="bg-gradient-to-r from-rose-900/60 to-rose-400 h-full transition-all duration-500"
                    style={{ width: `${pctWidth.toFixed(2)}%` }}
                  />
                </div>
                <div className="col-span-3 sm:col-span-2 text-right text-slate-300">
                  ${c.est_usd_m.toFixed(2)}M{" "}
                  <span className="text-slate-500">({c.distance_pct.toFixed(2)}%)</span>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
