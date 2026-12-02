import type { SignalItem } from "../types";

interface Props {
  item: SignalItem;
  onSelectChart: (symbol: string) => void;
}

export function SignalCard({ item, onSelectChart }: Props) {
  const { snapshot, exchanges, signal, indicators, ml_prediction, ai_briefing } = item;
  const isShortSq = signal.squeeze_type === "SHORT_SQUEEZE";
  const isLongSq = signal.squeeze_type === "LONG_SQUEEZE";
  const badgeColor = isShortSq
    ? "bg-emerald-500/20 text-emerald-300 border-emerald-500"
    : isLongSq
    ? "bg-rose-500/20 text-rose-300 border-rose-500"
    : "bg-slate-800 text-slate-400 border-slate-700";

  const shortProb = Math.min(Math.max(ml_prediction?.short_squeeze_prob ?? 0, 0), 100);
  const longProb = Math.min(Math.max(ml_prediction?.long_squeeze_prob ?? 0, 0), 100);
  const anomalyScore = ml_prediction?.anomaly_score ?? 0;
  const regime = ml_prediction?.market_regime ?? "LOW_VOL_COIL";
  const modelSrc = ml_prediction?.model_source ?? "heuristic";

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg flex flex-col justify-between">
      <div>
        <div className="flex justify-between items-center mb-2 gap-2">
          <button
            type="button"
            onClick={() => onSelectChart(snapshot.symbol)}
            className="text-lg font-bold hover:text-sky-400 transition-colors text-left"
            title="Inspect charts for this pair"
          >
            {snapshot.symbol}
          </button>
          <span className={`text-xs px-2.5 py-1 rounded border ${badgeColor}`}>
            {signal.squeeze_type} ({signal.score}/100)
          </span>
        </div>

        <div className="text-2xl font-bold mb-1">
          ${snapshot.price.toLocaleString(undefined, { minimumFractionDigits: 2 })}
        </div>
        <div className="text-[11px] text-slate-500 mb-3">
          Provider: {exchanges?.provider ?? "multi"} • BN: ${exchanges?.binance_oi_m ?? "-"}M • BB: $
          {exchanges?.bybit_oi_m ?? "-"}M • OKX: ${exchanges?.okx_oi_m ?? "-"}M
        </div>

        <div className="grid grid-cols-2 gap-2 text-xs bg-slate-950 p-3 rounded-lg border border-slate-800/80 mb-3">
          <div>
            <span className="text-slate-500">Total OI:</span>
            <br />${(snapshot.open_interest / 1e6).toFixed(1)}M ({signal.oi_change_pct > 0 ? "+" : ""}
            {signal.oi_change_pct}%)
          </div>
          <div>
            <span className="text-slate-500">Funding (APR):</span>
            <br />
            {signal.funding_annualized}%
          </div>
          <div>
            <span className="text-slate-500">Short Liqs (15m):</span>
            <br />
            <span className="text-emerald-400">
              ${Math.round(snapshot.short_liq_15m).toLocaleString()}
            </span>
          </div>
          <div>
            <span className="text-slate-500">Long Liqs (15m):</span>
            <br />
            <span className="text-rose-400">
              ${Math.round(snapshot.long_liq_15m).toLocaleString()}
            </span>
          </div>
          <div>
            <span className="text-slate-500">24h Vol / Spike:</span>
            <br />${(snapshot.volume_24h / 1e9).toFixed(2)}B (
            {(indicators?.volume_spike_ratio ?? 1).toFixed(2)}x)
          </div>
          <div>
            <span className="text-slate-500">RSI(14) / ATR / L:S:</span>
            <br />
            {(indicators?.rsi_14 ?? 50).toFixed(1)} • {(indicators?.atr_pct ?? 0).toFixed(2)}% •{" "}
            {(indicators?.long_short_ratio ?? 1).toFixed(2)}
          </div>
        </div>

        <div className="bg-slate-950 p-3 rounded-lg border border-slate-800/80 mb-3 space-y-2 text-[11px]">
          <div className="flex justify-between items-center text-slate-400 gap-2">
            <span>ML Probabilities ({modelSrc})</span>
            <span className="px-1.5 py-0.5 rounded bg-slate-800 text-amber-300">
              {regime} • Anom {anomalyScore.toFixed(0)}%
            </span>
          </div>
          <div>
            <div className="flex justify-between mb-0.5">
              <span className="text-emerald-400">Short Squeeze</span>
              <span>{shortProb.toFixed(1)}%</span>
            </div>
            <div className="w-full bg-slate-900 rounded h-1.5 overflow-hidden">
              <div className="bg-emerald-400 h-full" style={{ width: `${shortProb}%` }} />
            </div>
          </div>
          <div>
            <div className="flex justify-between mb-0.5">
              <span className="text-rose-400">Long Squeeze</span>
              <span>{longProb.toFixed(1)}%</span>
            </div>
            <div className="w-full bg-slate-900 rounded h-1.5 overflow-hidden">
              <div className="bg-rose-400 h-full" style={{ width: `${longProb}%` }} />
            </div>
          </div>
        </div>
      </div>

      <div className="text-xs bg-slate-950/90 border-l-2 border-indigo-500 p-3 rounded text-slate-300 whitespace-pre-line">
        <div className="text-[10px] uppercase tracking-wider text-indigo-400 font-bold mb-1">
          AI Quant Synthesis
        </div>
        {ai_briefing}
      </div>
    </div>
  );
}
