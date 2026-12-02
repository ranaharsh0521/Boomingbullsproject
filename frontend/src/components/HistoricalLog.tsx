import type { HistoricalEvent, ValidationMetricsResponse } from "../types";

interface Props {
  events: HistoricalEvent[];
  validation: ValidationMetricsResponse | null;
  onRefresh: () => void;
}

export function HistoricalLog({ events, validation, onRefresh }: Props) {
  const live = validation?.live_validation;
  const off = validation?.offline_model_metrics;
  const offAcc =
    off?.accuracy !== undefined ? `${(off.accuracy * 100).toFixed(1)}%` : "-";
  const offFpr =
    off?.false_positive_rate !== undefined
      ? `${(off.false_positive_rate * 100).toFixed(1)}%`
      : "-";

  return (
    <section className="bg-[#12161c] border border-[#1e242d] rounded-xl p-5 overflow-x-auto">
      <div className="flex flex-wrap justify-between items-center mb-4 gap-3">
        <div>
          <h2 className="text-lg font-bold text-indigo-400">
            🗄️ HISTORICAL SQUEEZE EVENTS &amp; VALIDATION
          </h2>
          <p className="text-xs text-slate-400">
            Persisted high-conviction alerts &amp; automated 1h post-signal outcome validation
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="text-xs bg-slate-800 hover:bg-slate-700 px-3 py-1.5 rounded border border-slate-700"
        >
          ↻ Refresh Log
        </button>
      </div>

      {live && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4 text-xs">
          <div className="bg-slate-950 border border-slate-800 rounded-lg p-3">
            <div className="text-slate-500">Live 1h Win Rate</div>
            <div className="text-base font-bold text-emerald-400">
              {live.win_rate_pct}%{" "}
              <span className="text-[11px] font-normal text-slate-500">
                ({live.resolved_1h} resolved)
              </span>
            </div>
          </div>
          <div className="bg-slate-950 border border-slate-800 rounded-lg p-3">
            <div className="text-slate-500">Live False Positives</div>
            <div className="text-base font-bold text-rose-400">
              {live.false_positive_rate_pct}%{" "}
              <span className="text-[11px] font-normal text-slate-500">
                ({live.false_positives} misses)
              </span>
            </div>
          </div>
          <div className="bg-slate-950 border border-slate-800 rounded-lg p-3">
            <div className="text-slate-500">Avg 1h Directional Move</div>
            <div className="text-base font-bold text-slate-200">
              {live.avg_outcome_pct > 0 ? "+" : ""}
              {live.avg_outcome_pct}%
            </div>
          </div>
          <div className="bg-slate-950 border border-slate-800 rounded-lg p-3">
            <div className="text-slate-500">ML Holdout Accuracy / FPR</div>
            <div className="text-base font-bold text-indigo-400">
              {offAcc} <span className="text-[11px] font-normal text-slate-500">/ {offFpr}</span>
            </div>
          </div>
        </div>
      )}

      <table className="w-full text-left text-xs border-collapse">
        <thead>
          <tr className="border-b border-slate-800 text-slate-400">
            <th className="py-2 px-3">Time (UTC)</th>
            <th className="py-2 px-3">Pair</th>
            <th className="py-2 px-3">Signal</th>
            <th className="py-2 px-3">Score</th>
            <th className="py-2 px-3">Trigger Price</th>
            <th className="py-2 px-3">1h OI Δ</th>
            <th className="py-2 px-3">Funding APR</th>
            <th className="py-2 px-3">1h Outcome</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-800/60">
          {events.length === 0 ? (
            <tr>
              <td colSpan={8} className="py-4 text-center text-slate-500">
                No squeeze events logged yet (triggers when Score ≥ threshold).
              </td>
            </tr>
          ) : (
            events.map((r, idx) => {
              const dt = new Date(r.created_at);
              const timeLabel = Number.isNaN(dt.getTime())
                ? r.created_at
                : dt.toISOString().replace("T", " ").slice(0, 16);
              const hasOutcome =
                r.outcome_pct !== null &&
                r.outcome_pct !== undefined &&
                Number.isFinite(Number(r.outcome_pct));
              const outcomeVal = Number(r.outcome_pct ?? 0);

              return (
                <tr key={r.id || `${r.symbol}-${idx}`} className="hover:bg-slate-800/40">
                  <td className="py-2.5 px-3 text-slate-400">{timeLabel}</td>
                  <td className="py-2.5 px-3 font-bold">{r.symbol}</td>
                  <td
                    className={`py-2.5 px-3 ${
                      r.squeeze_type === "SHORT_SQUEEZE" ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {r.squeeze_type}
                  </td>
                  <td className="py-2.5 px-3">{r.score}/100</td>
                  <td className="py-2.5 px-3">${Number(r.trigger_price).toLocaleString()}</td>
                  <td className="py-2.5 px-3">{r.oi_change_pct}%</td>
                  <td className="py-2.5 px-3">{r.funding_annualized}%</td>
                  <td className="py-2.5 px-3">
                    {hasOutcome ? (
                      <span
                        className={`font-bold ${
                          outcomeVal >= 0 ? "text-emerald-400" : "text-rose-400"
                        }`}
                      >
                        {outcomeVal > 0 ? "+" : ""}
                        {outcomeVal}%
                      </span>
                    ) : (
                      <span className="text-slate-500">Pending (1h)</span>
                    )}
                  </td>
                </tr>
              );
            })
          )}
        </tbody>
      </table>
    </section>
  );
}
