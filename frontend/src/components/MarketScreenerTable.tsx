import { useEffect, useMemo, useState } from "react";
import { ArrowDownUp, ChevronLeft, ChevronRight, Star } from "lucide-react";
import type { SignalItem } from "../types";

interface Props {
  items: SignalItem[];
  selectedSymbol: string;
  watchlist: string[];
  onSelectSymbol: (symbol: string) => void;
  onToggleWatchlist: (baseSymbol: string) => Promise<void>;
}

type SortKey =
  | "symbol"
  | "price"
  | "change_24h"
  | "volume_24h"
  | "open_interest"
  | "funding"
  | "score";

const COIN_NAMES: Record<string, string> = {
  BTCUSDT: "Bitcoin Perpetual",
  ETHUSDT: "Ethereum Perpetual",
  SOLUSDT: "Solana Perpetual",
  DOGEUSDT: "Dogecoin Perpetual",
  SUIUSDT: "Sui Perpetual",
  AVAXUSDT: "Avalanche Perpetual",
  XRPUSDT: "Ripple Perpetual",
  LINKUSDT: "Chainlink Perpetual",
  ARBUSDT: "Arbitrum Perpetual",
  PEPEUSDT: "1000PEPE Perpetual",
};

function formatCompact(val: number): string {
  if (val >= 1e9) return `$${(val / 1e9).toFixed(2)}B`;
  if (val >= 1e6) return `$${(val / 1e6).toFixed(2)}M`;
  if (val >= 1e3) return `$${(val / 1e3).toFixed(1)}K`;
  return `$${val.toFixed(0)}`;
}

function formatPrice(val: number): string {
  if (val <= 0) return "$0.00";
  if (val < 1) return `$${val.toFixed(5)}`;
  if (val < 100) return `$${val.toFixed(3)}`;
  return `$${val.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function MarketScreenerTable({
  items,
  selectedSymbol,
  watchlist,
  onSelectSymbol,
  onToggleWatchlist,
}: Props) {
  const [sortKey, setSortKey] = useState<SortKey>("score");
  const [sortAsc, setSortAsc] = useState<boolean>(false);
  const [page, setPage] = useState<number>(1);
  const [pageSize, setPageSize] = useState<number>(25);

  const watchlistSet = useMemo(() => new Set(watchlist), [watchlist]);

  function toggleSort(key: SortKey) {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      setSortAsc(false);
    }
    setPage(1);
  }

  const sorted = useMemo(() => {
    const copy = [...items];
    copy.sort((a, b) => {
      let va: number | string = 0;
      let vb: number | string = 0;
      switch (sortKey) {
        case "symbol":
          va = a.snapshot.symbol;
          vb = b.snapshot.symbol;
          break;
        case "price":
          va = a.snapshot.price;
          vb = b.snapshot.price;
          break;
        case "change_24h":
          va = a.market_24h?.change_pct ?? 0;
          vb = b.market_24h?.change_pct ?? 0;
          break;
        case "volume_24h":
          va = a.snapshot.volume_24h;
          vb = b.snapshot.volume_24h;
          break;
        case "open_interest":
          va = a.snapshot.open_interest;
          vb = b.snapshot.open_interest;
          break;
        case "funding":
          va = a.signal.funding_annualized;
          vb = b.signal.funding_annualized;
          break;
        case "score":
          va = a.signal.score;
          vb = b.signal.score;
          break;
      }
      if (va < vb) return sortAsc ? -1 : 1;
      if (va > vb) return sortAsc ? 1 : -1;
      if (b.snapshot.volume_24h !== a.snapshot.volume_24h) {
        return b.snapshot.volume_24h - a.snapshot.volume_24h;
      }
      return 0;
    });
    return copy;
  }, [items, sortKey, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(sorted.length / pageSize));
  useEffect(() => {
    if (page > totalPages) setPage(totalPages);
  }, [page, totalPages]);

  const pagedItems = useMemo(() => {
    const start = (page - 1) * pageSize;
    return sorted.slice(start, start + pageSize);
  }, [sorted, page, pageSize]);

  const headerBtn = (label: string, key: SortKey, alignRight = true) => (
    <button
      type="button"
      onClick={() => toggleSort(key)}
      className={`inline-flex items-center gap-1 hover:text-slate-200 transition-colors ${
        alignRight ? "justify-end w-full" : ""
      }`}
    >
      <span>{label}</span>
      <ArrowDownUp className={`w-3 h-3 ${sortKey === key ? "text-amber-400" : "text-slate-600"}`} />
    </button>
  );

  const startIdx = sorted.length === 0 ? 0 : (page - 1) * pageSize + 1;
  const endIdx = Math.min(page * pageSize, sorted.length);

  return (
    <div className="bg-[#12161c] border border-[#1e242d] rounded-lg overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="border-b border-[#1e242d] bg-[#0f1318] text-[11px] font-medium text-slate-400">
              <th className="py-3 px-4">{headerBtn("Contract", "symbol", false)}</th>
              <th className="py-3 px-3">Description / Regime</th>
              <th className="py-3 px-3 text-right">{headerBtn("Last Price", "price")}</th>
              <th className="py-3 px-3 text-right">{headerBtn("24h Change", "change_24h")}</th>
              <th className="py-3 px-3 text-right">{headerBtn("24h Volume", "volume_24h")}</th>
              <th className="py-3 px-3 text-right">{headerBtn("Open Interest", "open_interest")}</th>
              <th className="py-3 px-3 text-right">24h Prices</th>
              <th className="py-3 px-3 text-right">{headerBtn("Funding (APR)", "funding")}</th>
              <th className="py-3 px-3 text-right">15m Liqs (S / L)</th>
              <th className="py-3 px-4 text-right">{headerBtn("AI Squeeze Risk", "score")}</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#1a2029]">
            {pagedItems.length === 0 ? (
              <tr>
                <td colSpan={10} className="py-10 text-center text-slate-500">
                  Waiting for live exchange telemetry or no pairs match filter...
                </td>
              </tr>
            ) : (
              pagedItems.map((item) => {
                const sym = item.snapshot.symbol;
                const base = sym.replace(/USDT$/, "");
                const isSelected = sym === selectedSymbol;
                const inWatchlist = watchlistSet.has(base);
                const chg24h = item.market_24h?.change_pct ?? 0;
                const high24h = item.market_24h?.high ?? 0;
                const low24h = item.market_24h?.low ?? 0;
                const shortProb = item.ml_prediction?.short_squeeze_prob ?? 0;
                const longProb = item.ml_prediction?.long_squeeze_prob ?? 0;
                const regime = item.ml_prediction?.market_regime ?? "LOW_VOL_COIL";
                const isShortSq = item.signal.squeeze_type === "SHORT_SQUEEZE";
                const isLongSq = item.signal.squeeze_type === "LONG_SQUEEZE";

                return (
                  <tr
                    key={sym}
                    onClick={() => onSelectSymbol(sym)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? "bg-[#1a222d]" : "hover:bg-[#161b23]"
                    }`}
                  >
                    <td className="py-3 px-4 whitespace-nowrap">
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          title={inWatchlist ? `Remove ${base} from Watchlist` : `Add ${base} to Watchlist`}
                          onClick={(e) => {
                            e.stopPropagation();
                            void onToggleWatchlist(base);
                          }}
                          className="p-0.5 hover:scale-110 transition-transform"
                        >
                          <Star
                            className={`w-3.5 h-3.5 ${
                              inWatchlist ? "text-amber-400 fill-amber-400" : "text-slate-600 hover:text-amber-300"
                            }`}
                          />
                        </button>
                        <div>
                          <div className="font-bold text-slate-100 flex items-center gap-1.5">
                            <span>{sym}</span>
                            {item.ml_prediction?.is_anomaly && (
                              <span className="text-[9px] px-1 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">
                                ANOM
                              </span>
                            )}
                          </div>
                          <div className="text-[10px] text-slate-500">
                            {item.exchanges?.provider?.toUpperCase() || "MULTI"} • RSI{" "}
                            {(item.indicators?.rsi_14 ?? 50).toFixed(0)}
                          </div>
                        </div>
                      </div>
                    </td>

                    <td className="py-3 px-3 whitespace-nowrap">
                      <div className="flex items-center gap-2">
                        <span className="text-slate-300">{COIN_NAMES[sym] || `${base} Perpetual`}</span>
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-500/10 text-amber-400 font-semibold">
                          {regime}
                        </span>
                      </div>
                      <div className="text-[10px] text-slate-500 truncate max-w-[210px]">
                        {item.signal.trigger_reason}
                      </div>
                    </td>

                    <td className="py-3 px-3 text-right font-mono-num font-semibold text-slate-100 whitespace-nowrap">
                      {formatPrice(item.snapshot.price)}
                    </td>

                    <td
                      className={`py-3 px-3 text-right font-mono-num font-semibold whitespace-nowrap ${
                        chg24h >= 0 ? "text-[#0ecb81]" : "text-[#f6465d]"
                      }`}
                    >
                      {chg24h >= 0 ? "+" : ""}
                      {chg24h.toFixed(2)}%
                    </td>

                    <td className="py-3 px-3 text-right font-mono-num whitespace-nowrap">
                      <div className="text-slate-200">{formatCompact(item.snapshot.volume_24h)}</div>
                      <div className="text-[10px] text-slate-500">
                        Spike {(item.indicators?.volume_spike_ratio ?? 1).toFixed(2)}x
                      </div>
                    </td>

                    <td className="py-3 px-3 text-right font-mono-num whitespace-nowrap">
                      <div className="text-slate-200">{formatCompact(item.snapshot.open_interest)}</div>
                      <div
                        className={`text-[10px] ${
                          item.signal.oi_change_pct >= 0 ? "text-[#0ecb81]" : "text-[#f6465d]"
                        }`}
                      >
                        1h {item.signal.oi_change_pct >= 0 ? "+" : ""}
                        {item.signal.oi_change_pct}%
                      </div>
                    </td>

                    <td className="py-3 px-3 text-right font-mono-num text-[11px] whitespace-nowrap">
                      <div className="text-slate-300">
                        <span className="text-slate-500">High:</span>{" "}
                        {high24h > 0 ? formatPrice(high24h) : "-"}
                      </div>
                      <div className="text-slate-400">
                        <span className="text-slate-500">Low:</span>{" "}
                        {low24h > 0 ? formatPrice(low24h) : "-"}
                      </div>
                    </td>

                    <td className="py-3 px-3 text-right font-mono-num whitespace-nowrap">
                      <div
                        className={`font-semibold ${
                          item.signal.funding_annualized <= 0 ? "text-[#0ecb81]" : "text-[#f6465d]"
                        }`}
                      >
                        {item.signal.funding_annualized > 0 ? "+" : ""}
                        {item.signal.funding_annualized}%
                      </div>
                      <div className="text-[10px] text-slate-500">
                        L:S {(item.indicators?.long_short_ratio ?? 1).toFixed(2)}
                      </div>
                    </td>

                    <td className="py-3 px-3 text-right font-mono-num whitespace-nowrap">
                      <div className="text-[#0ecb81]">S: {formatCompact(item.snapshot.short_liq_15m)}</div>
                      <div className="text-[#f6465d]">L: {formatCompact(item.snapshot.long_liq_15m)}</div>
                    </td>

                    <td className="py-3 px-4 text-right whitespace-nowrap">
                      <div className="text-right font-mono-num">
                        <span
                          className={`inline-block text-[10px] px-2 py-0.5 rounded font-semibold border ${
                            isShortSq
                              ? "bg-[#0ecb81]/15 text-[#0ecb81] border-[#0ecb81]/40"
                              : isLongSq
                              ? "bg-[#f6465d]/15 text-[#f6465d] border-[#f6465d]/40"
                              : "bg-slate-800/80 text-slate-300 border-slate-700"
                          }`}
                        >
                          {item.signal.squeeze_type} • {item.signal.score}/100
                        </span>
                        <div className="text-[10px] text-slate-400 mt-0.5">
                          <span className="text-[#0ecb81]">S:{shortProb.toFixed(0)}%</span> /{" "}
                          <span className="text-[#f6465d]">L:{longProb.toFixed(0)}%</span>
                        </div>
                      </div>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination Bar for 500-symbol coverage */}
      <div className="border-t border-[#1e242d] bg-[#0f1318] px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-400">
        <div className="font-mono-num">
          Showing <span className="text-slate-200">{startIdx}–{endIdx}</span> of{" "}
          <span className="text-slate-200 font-semibold">{sorted.length}</span> perpetual contracts
        </div>

        <div className="flex items-center gap-3">
          <label className="flex items-center gap-1.5">
            <span>Rows:</span>
            <select
              value={pageSize}
              onChange={(e) => {
                setPageSize(Number(e.target.value));
                setPage(1);
              }}
              className="bg-[#12161c] border border-[#1e242d] rounded px-2 py-1 text-xs text-slate-200"
            >
              {[25, 50, 100].map((sz) => (
                <option key={sz} value={sz}>
                  {sz}
                </option>
              ))}
            </select>
          </label>

          <div className="flex items-center gap-1 font-mono-num">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="p-1 rounded border border-[#1e242d] bg-[#12161c] hover:bg-[#1a2029] disabled:opacity-40"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <span className="px-2 text-slate-200">
              {page} / {totalPages}
            </span>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="p-1 rounded border border-[#1e242d] bg-[#12161c] hover:bg-[#1a2029] disabled:opacity-40"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
