import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import { Plus, Search, SlidersHorizontal, Zap } from "lucide-react";
import { HistoricalLog } from "./components/HistoricalLog";
import { LiquidationHeatmap } from "./components/LiquidationHeatmap";
import { MarketScreenerTable } from "./components/MarketScreenerTable";
import { SignalCard } from "./components/SignalCard";
import { TopHighlightStrip } from "./components/TopHighlightStrip";
import { TradingCharts } from "./components/TradingCharts";
import {
  API_BASE,
  WS_URL,
  addWatchlistSymbol,
  fetchHistory,
  fetchSignals,
  fetchValidationMetrics,
  fetchWatchlist,
  removeWatchlistSymbol,
  updateAlertThreshold,
} from "./services/api";
import type {
  HistoricalEvent,
  SignalItem,
  ValidationMetricsResponse,
} from "./types";

type NavSection = "screener" | "charts" | "cards" | "audit";
type MarketFilter = "ALL" | "WATCHLIST" | "HIGH_RISK" | "SHORT_SQUEEZE" | "LONG_SQUEEZE" | "ANOMALIES";
type CategoryFilter = "All" | "Layer 1" | "Meme" | "DeFi & Alt";

const CATEGORY_MAP: Record<string, CategoryFilter> = {
  BTCUSDT: "Layer 1",
  ETHUSDT: "Layer 1",
  SOLUSDT: "Layer 1",
  SUIUSDT: "Layer 1",
  AVAXUSDT: "Layer 1",
  XRPUSDT: "Layer 1",
  DOGEUSDT: "Meme",
  PEPEUSDT: "Meme",
  SHIBUSDT: "Meme",
  BONKUSDT: "Meme",
  LINKUSDT: "DeFi & Alt",
  ARBUSDT: "DeFi & Alt",
};

const PRESET_COINS = ["AVAX", "XRP", "LINK", "ARB", "PEPE"];

export default function App() {
  const [items, setItems] = useState<SignalItem[]>([]);
  const [watchlist, setWatchlist] = useState<string[]>(["BTC", "ETH", "SOL", "DOGE", "SUI"]);
  const [alertThreshold, setAlertThreshold] = useState<number>(75);
  const [selectedSymbol, setSelectedSymbol] = useState<string>("BTCUSDT");
  const [navSection, setNavSection] = useState<NavSection>("screener");
  const [marketFilter, setMarketFilter] = useState<MarketFilter>("ALL");
  const [categoryFilter, setCategoryFilter] = useState<CategoryFilter>("All");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [newCoin, setNewCoin] = useState<string>("");
  const [addingCoin, setAddingCoin] = useState<boolean>(false);
  const [addError, setAddError] = useState<string | null>(null);
  const [events, setEvents] = useState<HistoricalEvent[]>([]);
  const [validation, setValidation] = useState<ValidationMetricsResponse | null>(null);
  const [wsLive, setWsLive] = useState<boolean>(false);
  const [refreshTick, setRefreshTick] = useState<number>(0);
  const [cardsPage, setCardsPage] = useState<number>(1);
  const CARDS_PAGE_SIZE = 24;

  const loadLogAndMetrics = useCallback(async () => {
    const [histRes, valRes] = await Promise.allSettled([
      fetchHistory(),
      fetchValidationMetrics(),
    ]);
    if (histRes.status === "fulfilled") setEvents(histRes.value);
    if (valRes.status === "fulfilled") setValidation(valRes.value);
  }, []);

  useEffect(() => {
    void fetchSignals().then(setItems).catch(() => undefined);
    void fetchWatchlist()
      .then((res) => {
        setWatchlist(res.symbols);
        setAlertThreshold(res.alert_threshold);
      })
      .catch(() => undefined);
    void loadLogAndMetrics();
  }, [loadLogAndMetrics]);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | undefined;
    let cancelled = false;

    function connect() {
      if (cancelled) return;
      ws = new WebSocket(WS_URL);
      ws.onopen = () => setWsLive(true);
      ws.onmessage = (e) => {
        try {
          const parsed = JSON.parse(e.data);
          if (Array.isArray(parsed)) {
            setItems(parsed);
            setRefreshTick((t) => t + 1);
          }
        } catch {
          // Ignore malformed frame
        }
      };
      ws.onclose = () => {
        setWsLive(false);
        if (!cancelled) {
          reconnectTimer = window.setTimeout(connect, 3000);
        }
      };
      ws.onerror = () => ws?.close();
    }

    connect();
    return () => {
      cancelled = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, []);

  const availablePairs = useMemo(() => {
    const fromItems = items.map((d) => d.snapshot.symbol);
    const fromWatchlist = watchlist.map((s) => `${s}USDT`);
    return Array.from(new Set([...fromItems, ...fromWatchlist]));
  }, [items, watchlist]);

  useEffect(() => {
    if (availablePairs.length > 0 && !availablePairs.includes(selectedSymbol)) {
      setSelectedSymbol(availablePairs[0]);
    }
  }, [availablePairs, selectedSymbol]);

  const watchlistSet = useMemo(() => new Set(watchlist), [watchlist]);

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toUpperCase();
    return items.filter((item) => {
      const sym = item.snapshot.symbol.toUpperCase();
      const base = sym.replace(/USDT$/, "");
      if (q && !sym.includes(q)) return false;
      if (marketFilter === "WATCHLIST" && !watchlistSet.has(base)) return false;
      if (categoryFilter !== "All") {
        const cat = CATEGORY_MAP[sym] || "DeFi & Alt";
        if (cat !== categoryFilter) return false;
      }
      if (marketFilter === "HIGH_RISK" && item.signal.score < alertThreshold) return false;
      if (marketFilter === "SHORT_SQUEEZE" && item.signal.squeeze_type !== "SHORT_SQUEEZE")
        return false;
      if (marketFilter === "LONG_SQUEEZE" && item.signal.squeeze_type !== "LONG_SQUEEZE")
        return false;
      if (marketFilter === "ANOMALIES" && !item.ml_prediction?.is_anomaly) return false;
      return true;
    });
  }, [items, searchQuery, categoryFilter, marketFilter, alertThreshold, watchlistSet]);

  const totalVolume24h = useMemo(
    () => items.reduce((acc, item) => acc + (item.snapshot.volume_24h || 0), 0),
    [items]
  );

  const selectedItem = useMemo(
    () => items.find((i) => i.snapshot.symbol === selectedSymbol) || items[0] || null,
    [items, selectedSymbol]
  );

  async function handleAddSymbol(sym: string) {
    setAddingCoin(true);
    setAddError(null);
    try {
      const res = await addWatchlistSymbol(sym);
      setWatchlist(res.symbols);
      setSelectedSymbol(`${res.symbol}USDT`);
      setNewCoin("");
      void fetchSignals().then(setItems).catch(() => undefined);
    } catch (err) {
      setAddError(err instanceof Error ? err.message : "Failed to add symbol");
    } finally {
      setAddingCoin(false);
    }
  }

  async function handleAddSubmit(e: FormEvent) {
    e.preventDefault();
    const cleaned = newCoin.trim().toUpperCase();
    if (!cleaned) return;
    await handleAddSymbol(cleaned);
  }

  async function handleRemoveSymbol(sym: string) {
    const res = await removeWatchlistSymbol(sym);
    setWatchlist(res.symbols);
    void fetchSignals().then(setItems).catch(() => undefined);
  }

  async function handleToggleWatchlist(base: string) {
    if (watchlistSet.has(base)) {
      if (watchlist.length <= 1) return;
      await handleRemoveSymbol(base);
    } else {
      await handleAddSymbol(base);
    }
  }

  async function handleSaveAlertThreshold(val: number) {
    setAlertThreshold(val);
    const res = await updateAlertThreshold(val);
    setAlertThreshold(res.alert_threshold);
  }

  return (
    <div className="min-h-screen bg-[#0b0e11] text-[#eaecef] flex flex-col">
      {/* Top Institutional Navigation Bar (Delta Exchange style) */}
      <header className="border-b border-[#1e242d] bg-[#0f1318] px-4 lg:px-6 h-12 flex items-center justify-between gap-4 sticky top-0 z-30">
        <div className="flex items-center gap-6">
          <div className="flex items-center gap-2 font-bold text-sm tracking-tight text-white">
            <span className="w-6 h-6 rounded bg-emerald-500/20 border border-emerald-500/50 flex items-center justify-center text-[#0ecb81]">
              <Zap className="w-3.5 h-3.5" />
            </span>
            <span>LiquidationAI</span>
          </div>

          <nav className="hidden md:flex items-center gap-1 text-xs font-medium">
            {(
              [
                ["screener", "Markets Screener"],
                ["charts", "Charts & Heatmap"],
                ["cards", "AI Cards"],
                ["audit", "Validation Log"],
              ] as [NavSection, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setNavSection(key)}
                className={`px-3 py-1.5 rounded transition-colors ${
                  navSection === key
                    ? "text-white bg-[#1a2029]"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <div className="relative hidden lg:block">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search contracts..."
              className="w-48 bg-[#0b0e11] border border-[#1e242d] rounded pl-8 pr-3 py-1 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-amber-500/60"
            />
          </div>
        </div>

        <div className="flex items-center gap-3 text-xs">
          <div className="hidden sm:flex items-center gap-2 bg-[#0b0e11] border border-[#1e242d] rounded px-2.5 py-1">
            <SlidersHorizontal className="w-3 h-3 text-amber-400" />
            <span className="text-slate-400">Alert ≥</span>
            <input
              type="range"
              min={50}
              max={95}
              step={5}
              value={alertThreshold}
              onChange={(e) => {
                void handleSaveAlertThreshold(Number(e.target.value));
              }}
              className="w-16 accent-amber-400"
            />
            <span className="font-mono-num font-bold text-amber-400">{alertThreshold}</span>
          </div>

          <span
            title={API_BASE}
            className={`px-2.5 py-1 rounded text-[11px] font-medium flex items-center gap-1.5 border ${
              wsLive
                ? "bg-[#0ecb81]/10 text-[#0ecb81] border-[#0ecb81]/30"
                : "bg-amber-500/10 text-amber-400 border-amber-500/30"
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                wsLive ? "bg-[#0ecb81]" : "bg-amber-400 animate-pulse"
              }`}
            />
            {wsLive ? "Connected" : "Connecting"}
          </span>
        </div>
      </header>

      <main className="flex-1 max-w-[1600px] w-full mx-auto px-4 lg:px-6 py-4 space-y-4">
        {/* Top Highlight Bento Strip */}
        <TopHighlightStrip
          items={items}
          validation={validation}
          onSelectSymbol={(sym) => {
            setSelectedSymbol(sym);
            if (navSection === "audit") setNavSection("screener");
          }}
        />

        {/* Sub-Tabs & Category Pills Bar (Delta Exchange Markets style) */}
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1e242d] pb-2">
            <div className="flex flex-wrap items-center gap-4 text-xs font-medium">
              {(
                [
                  ["ALL", `All Perpetuals (${items.length})`],
                  ["WATCHLIST", `Watchlist Filter (${watchlist.length})`],
                  ["HIGH_RISK", `High Conviction (≥${alertThreshold})`],
                  ["SHORT_SQUEEZE", "Short Squeeze"],
                  ["LONG_SQUEEZE", "Long Squeeze"],
                  ["ANOMALIES", "ML Anomalies"],
                ] as [MarketFilter, string][]
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setMarketFilter(key)}
                  className={`pb-2 -mb-2.5 border-b-2 transition-colors ${
                    marketFilter === key
                      ? "border-amber-400 text-white"
                      : "border-transparent text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="text-xs text-slate-400 font-mono-num">
              24h Volume:{" "}
              <span className="text-white font-semibold">
                ${(totalVolume24h / 1e9).toFixed(2)}B
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1.5">
              {(["All", "Layer 1", "Meme", "DeFi & Alt"] as CategoryFilter[]).map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setCategoryFilter(cat)}
                  className={`text-[11px] px-2.5 py-1 rounded border transition-colors ${
                    categoryFilter === cat
                      ? "bg-[#1e242d] text-amber-300 border-amber-500/40"
                      : "bg-[#12161c] text-slate-400 border-[#1e242d] hover:text-slate-200"
                  }`}
                >
                  {cat}
                </button>
              ))}

              <span className="text-[11px] text-slate-600 ml-2">Quick Track:</span>
              {PRESET_COINS.filter((c) => !watchlist.includes(c)).map((coin) => (
                <button
                  key={coin}
                  type="button"
                  disabled={addingCoin}
                  onClick={() => {
                    void handleAddSymbol(coin);
                  }}
                  className="text-[11px] bg-[#12161c] hover:bg-[#1a2029] border border-[#1e242d] rounded px-2 py-1 text-slate-300"
                >
                  + {coin}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <form onSubmit={handleAddSubmit} className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={newCoin}
                  onChange={(e) => setNewCoin(e.target.value)}
                  placeholder="Add pair (e.g. AVAX)"
                  className="w-36 bg-[#12161c] border border-[#1e242d] rounded px-2.5 py-1 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-amber-500/60"
                />
                <button
                  type="submit"
                  disabled={addingCoin}
                  className="inline-flex items-center gap-1 bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-black text-xs font-bold px-2.5 py-1 rounded"
                >
                  <Plus className="w-3.5 h-3.5" /> Track
                </button>
              </form>

              <div className="relative lg:hidden">
                <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-2" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search..."
                  className="w-32 bg-[#12161c] border border-[#1e242d] rounded pl-7 pr-2 py-1 text-xs text-slate-200"
                />
              </div>
            </div>
          </div>

          {addError && <div className="text-xs text-[#f6465d]">{addError}</div>}
        </div>

        {/* Main View */}
        {(navSection === "screener" || navSection === "charts") && (
          <>
            {navSection === "screener" && (
              <MarketScreenerTable
                items={filteredItems}
                selectedSymbol={selectedSymbol}
                watchlist={watchlist}
                onSelectSymbol={setSelectedSymbol}
                onToggleWatchlist={handleToggleWatchlist}
              />
            )}

            {/* Selected Pair Pro TradingView Terminal + AI Briefing */}
            <TradingCharts
              symbols={availablePairs}
              selectedSymbol={selectedSymbol}
              selectedItem={selectedItem}
              onSelectSymbol={setSelectedSymbol}
              refreshTick={refreshTick}
            />

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              {selectedItem && (
                <div className="bg-[#12161c] border border-[#1e242d] rounded-xl p-5 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-bold text-white">
                      🤖 AI QUANT BRIEFING • {selectedItem.snapshot.symbol}
                    </span>
                    <span className="text-[11px] font-mono-num text-amber-400">
                      Score {selectedItem.signal.score}/100
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-[11px] bg-[#0b0e11] p-2.5 rounded border border-[#1e242d] font-mono-num">
                    <div>
                      <span className="text-slate-500">Short Prob</span>
                      <div className="text-[#0ecb81] font-bold">
                        {(selectedItem.ml_prediction?.short_squeeze_prob ?? 0).toFixed(1)}%
                      </div>
                    </div>
                    <div>
                      <span className="text-slate-500">Long Prob</span>
                      <div className="text-[#f6465d] font-bold">
                        {(selectedItem.ml_prediction?.long_squeeze_prob ?? 0).toFixed(1)}%
                      </div>
                    </div>
                    <div>
                      <span className="text-slate-500">Anomaly</span>
                      <div className="text-amber-300 font-bold">
                        {(selectedItem.ml_prediction?.anomaly_score ?? 0).toFixed(0)}%
                      </div>
                    </div>
                  </div>
                  <div className="text-xs bg-[#0b0e11] border-l-2 border-amber-400 p-3 rounded text-slate-300 whitespace-pre-line leading-relaxed">
                    {selectedItem.ai_briefing}
                  </div>
                </div>
              )}

              <LiquidationHeatmap
                items={items}
                selectedSymbol={selectedSymbol}
                onSelectSymbol={setSelectedSymbol}
              />
            </div>
          </>
        )}

        {navSection === "cards" && (() => {
          const totalCardPages = Math.max(1, Math.ceil(filteredItems.length / CARDS_PAGE_SIZE));
          const safeCardsPage = Math.min(cardsPage, totalCardPages);
          const cardStart = (safeCardsPage - 1) * CARDS_PAGE_SIZE;
          const visibleCards = filteredItems.slice(cardStart, cardStart + CARDS_PAGE_SIZE);
          return (
            <section className="space-y-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>
                  Showing {filteredItems.length === 0 ? 0 : cardStart + 1}–{Math.min(cardStart + visibleCards.length, filteredItems.length)} of {filteredItems.length} cards
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={safeCardsPage <= 1}
                    onClick={() => setCardsPage(Math.max(1, safeCardsPage - 1))}
                    className="px-2.5 py-1 rounded bg-[#12161c] border border-[#1e242d] disabled:opacity-40 hover:text-white"
                  >
                    Prev
                  </button>
                  <span className="font-mono-num">
                    Page {safeCardsPage} / {totalCardPages}
                  </span>
                  <button
                    type="button"
                    disabled={safeCardsPage >= totalCardPages}
                    onClick={() => setCardsPage(Math.min(totalCardPages, safeCardsPage + 1))}
                    className="px-2.5 py-1 rounded bg-[#12161c] border border-[#1e242d] disabled:opacity-40 hover:text-white"
                  >
                    Next
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                {visibleCards.map((item) => (
                  <SignalCard
                    key={item.snapshot.symbol}
                    item={item}
                    onSelectChart={(sym) => {
                      setSelectedSymbol(sym);
                      setNavSection("charts");
                    }}
                  />
                ))}
              </div>
            </section>
          );
        })()}

        {(navSection === "screener" || navSection === "audit") && (
          <HistoricalLog
            events={events}
            validation={validation}
            onRefresh={() => {
              void loadLogAndMetrics();
            }}
          />
        )}
      </main>
    </div>
  );
}
