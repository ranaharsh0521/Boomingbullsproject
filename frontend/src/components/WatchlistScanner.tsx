import { useState, type FormEvent } from "react";
import { Plus, Search, SlidersHorizontal, X } from "lucide-react";

interface Props {
  watchlist: string[];
  searchQuery: string;
  onSearchChange: (q: string) => void;
  minScoreFilter: number;
  onMinScoreFilterChange: (v: number) => void;
  alertThreshold: number;
  onSaveAlertThreshold: (v: number) => Promise<void>;
  onAddSymbol: (sym: string) => Promise<void>;
  onRemoveSymbol: (sym: string) => Promise<void>;
}

const PRESET_COINS = ["AVAX", "XRP", "LINK", "ARB", "PEPE"];

export function WatchlistScanner({
  watchlist,
  searchQuery,
  onSearchChange,
  minScoreFilter,
  onMinScoreFilterChange,
  alertThreshold,
  onSaveAlertThreshold,
  onAddSymbol,
  onRemoveSymbol,
}: Props) {
  const [newCoin, setNewCoin] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleAdd(e: FormEvent) {
    e.preventDefault();
    const cleaned = newCoin.trim().toUpperCase();
    if (!cleaned) return;
    setBusy(true);
    setError(null);
    try {
      await onAddSymbol(cleaned);
      setNewCoin("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add symbol");
    } finally {
      setBusy(false);
    }
  }

  async function handlePreset(coin: string) {
    setBusy(true);
    setError(null);
    try {
      await onAddSymbol(coin);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add symbol");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2 flex-1 min-w-[220px]">
          <div className="relative flex-1 max-w-xs">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-2.5" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => onSearchChange(e.target.value)}
              placeholder="Scan / filter pair (e.g. BTC)..."
              className="w-full bg-slate-950 border border-slate-700 rounded pl-8 pr-3 py-1.5 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-emerald-500"
            />
          </div>
          <label className="text-xs text-slate-400 flex items-center gap-2">
            <span>Min Score:</span>
            <input
              type="number"
              min={0}
              max={100}
              step={5}
              value={minScoreFilter}
              onChange={(e) => onMinScoreFilterChange(Number(e.target.value) || 0)}
              className="w-16 bg-slate-950 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200"
            />
          </label>
        </div>

        <form onSubmit={handleAdd} className="flex items-center gap-2">
          <input
            type="text"
            value={newCoin}
            onChange={(e) => setNewCoin(e.target.value)}
            placeholder="Add coin (e.g. AVAX)"
            className="w-36 bg-slate-950 border border-slate-700 rounded px-3 py-1.5 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-emerald-500"
          />
          <button
            type="submit"
            disabled={busy}
            className="inline-flex items-center gap-1 bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-xs font-bold px-3 py-1.5 rounded"
          >
            <Plus className="w-3.5 h-3.5" /> Add
          </button>
        </form>

        <div className="flex items-center gap-2 text-xs text-slate-400">
          <SlidersHorizontal className="w-3.5 h-3.5 text-indigo-400" />
          <span>Alert Threshold:</span>
          <input
            type="range"
            min={50}
            max={95}
            step={5}
            value={alertThreshold}
            onChange={(e) => {
              void onSaveAlertThreshold(Number(e.target.value));
            }}
            className="accent-indigo-500"
          />
          <span className="text-indigo-300 font-bold w-8">{alertThreshold}</span>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="text-slate-500">Tracked:</span>
        {watchlist.map((sym) => (
          <span
            key={sym}
            className="inline-flex items-center gap-1.5 bg-slate-950 border border-slate-700 rounded-full px-2.5 py-0.5 text-slate-200"
          >
            {sym}
            {watchlist.length > 1 && (
              <button
                type="button"
                onClick={() => {
                  void onRemoveSymbol(sym);
                }}
                title={`Remove ${sym}`}
                className="text-slate-500 hover:text-rose-400"
              >
                <X className="w-3 h-3" />
              </button>
            )}
          </span>
        ))}
        <span className="text-slate-600 ml-2">Quick add:</span>
        {PRESET_COINS.filter((c) => !watchlist.includes(c)).map((coin) => (
          <button
            key={coin}
            type="button"
            disabled={busy}
            onClick={() => {
              void handlePreset(coin);
            }}
            className="text-[11px] bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded px-2 py-0.5 text-slate-300"
          >
            + {coin}
          </button>
        ))}
      </div>

      {error && <div className="text-xs text-rose-400">{error}</div>}
    </section>
  );
}
