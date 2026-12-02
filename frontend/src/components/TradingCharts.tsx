import { useEffect, useMemo, useRef, useState } from "react";
import {
  createChart,
  ColorType,
  LineStyle,
  PriceScaleMode,
  type IChartApi,
  type UTCTimestamp,
} from "lightweight-charts";
import {
  Activity,
  Crosshair,
  Layers,
  Magnet,
  Maximize2,
  Minimize2,
  RotateCcw,
  Star,
  TrendingUp,
} from "lucide-react";
import { fetchTimeSeries } from "../services/api";
import type {
  CandlePoint,
  ChartInterval,
  SignalItem,
  TimeSeriesResponse,
} from "../types";

interface Props {
  symbols: string[];
  selectedSymbol: string;
  selectedItem: SignalItem | null;
  onSelectSymbol: (sym: string) => void;
  refreshTick: number;
}

type ChartTab = "price" | "oi" | "funding" | "lsr" | "taker" | "atr";

const INTERVALS: ChartInterval[] = ["1m", "5m", "15m", "1h", "4h"];

function toUtcSec(pt: { ts?: number; created_at?: string }): number | null {
  if (typeof pt.ts === "number" && Number.isFinite(pt.ts)) {
    return Math.floor(pt.ts);
  }
  if (pt.created_at) {
    const ms = Date.parse(pt.created_at);
    if (Number.isFinite(ms)) return Math.floor(ms / 1000);
  }
  return null;
}

function dedupeByTime<T extends { time: UTCTimestamp }>(items: T[]): T[] {
  const map = new Map<number, T>();
  for (const item of items) {
    map.set(Number(item.time), item);
  }
  return Array.from(map.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([, val]) => val);
}

function computeRsiSeries(
  candles: CandlePoint[],
  period = 14
): { time: UTCTimestamp; value: number }[] {
  if (candles.length < period + 1) return [];
  const out: { time: UTCTimestamp; value: number }[] = [];
  let avgGain = 0;
  let avgLoss = 0;

  for (let i = 1; i <= period; i++) {
    const diff = candles[i].close - candles[i - 1].close;
    if (diff >= 0) avgGain += diff;
    else avgLoss -= diff;
  }
  avgGain /= period;
  avgLoss /= period;

  const firstRsi = avgLoss === 0 ? 100 : 100 - 100 / (1 + avgGain / avgLoss);
  out.push({
    time: Math.floor(candles[period].time) as UTCTimestamp,
    value: Number(firstRsi.toFixed(2)),
  });

  for (let i = period + 1; i < candles.length; i++) {
    const diff = candles[i].close - candles[i - 1].close;
    const gain = diff > 0 ? diff : 0;
    const loss = diff < 0 ? -diff : 0;
    avgGain = (avgGain * (period - 1) + gain) / period;
    avgLoss = (avgLoss * (period - 1) + loss) / period;
    const rsi = avgLoss === 0 ? 100 : 100 - 100 / (1 + avgGain / avgLoss);
    out.push({
      time: Math.floor(candles[i].time) as UTCTimestamp,
      value: Number(rsi.toFixed(2)),
    });
  }
  return out;
}

function computeAtrSeries(
  candles: CandlePoint[],
  period = 14
): { time: UTCTimestamp; value: number }[] {
  if (candles.length < 2) return [];
  const trs: { time: UTCTimestamp; tr: number; close: number }[] = [];
  for (let i = 1; i < candles.length; i++) {
    const prevClose = candles[i - 1].close;
    const tr = Math.max(
      candles[i].high - candles[i].low,
      Math.abs(candles[i].high - prevClose),
      Math.abs(candles[i].low - prevClose)
    );
    trs.push({
      time: Math.floor(candles[i].time) as UTCTimestamp,
      tr,
      close: candles[i].close,
    });
  }
  return trs.map((item, idx) => {
    const start = Math.max(0, idx - period + 1);
    const slice = trs.slice(start, idx + 1);
    const atr = slice.reduce((acc, s) => acc + s.tr, 0) / slice.length;
    const pct = item.close > 0 ? (atr / item.close) * 100 : 0;
    return { time: item.time, value: Number(pct.toFixed(4)) };
  });
}

function formatPrice(val: number): string {
  if (!Number.isFinite(val) || val <= 0) return "$0.00";
  if (val < 1) return `$${val.toFixed(5)}`;
  if (val < 100) return `$${val.toFixed(3)}`;
  return `$${val.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function formatCompact(val: number): string {
  if (val >= 1e9) return `$${(val / 1e9).toFixed(2)}B`;
  if (val >= 1e6) return `$${(val / 1e6).toFixed(2)}M`;
  if (val >= 1e3) return `$${(val / 1e3).toFixed(1)}K`;
  return `$${val.toFixed(0)}`;
}

export function TradingCharts({
  symbols,
  selectedSymbol,
  selectedItem,
  onSelectSymbol,
  refreshTick,
}: Props) {
  const mainRef = useRef<HTMLDivElement | null>(null);
  const rsiRef = useRef<HTMLDivElement | null>(null);
  const oiCardRef = useRef<HTMLDivElement | null>(null);
  const fundCardRef = useRef<HTMLDivElement | null>(null);
  const lsrCardRef = useRef<HTMLDivElement | null>(null);
  const takerCardRef = useRef<HTMLDivElement | null>(null);
  const atrCardRef = useRef<HTMLDivElement | null>(null);
  const liqFlowCardRef = useRef<HTMLDivElement | null>(null);

  const [chartTab, setChartTab] = useState<ChartTab>("price");
  const [interval, setInterval] = useState<ChartInterval>("15m");
  const [showRsi, setShowRsi] = useState<boolean>(true);
  const [showLiqLines, setShowLiqLines] = useState<boolean>(true);
  const [showAllCharts, setShowAllCharts] = useState<boolean>(true);
  const [logScale, setLogScale] = useState<boolean>(false);
  const [autoScale, setAutoScale] = useState<boolean>(true);
  const [expanded, setExpanded] = useState<boolean>(false);
  const [fitTrigger, setFitTrigger] = useState<number>(0);

  const [seriesData, setSeriesData] = useState<TimeSeriesResponse | null>(null);
  const [hoverCandle, setHoverCandle] = useState<CandlePoint | null>(null);
  const [clockText, setClockText] = useState<string>("");

  useEffect(() => {
    const updateClock = () => {
      setClockText(new Date().toLocaleTimeString([], { hour12: false }));
    };
    updateClock();
    const timer = window.setInterval(updateClock, 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!selectedSymbol) return;
    let active = true;
    fetchTimeSeries(selectedSymbol, 160, interval)
      .then((res) => {
        if (!active) return;
        setSeriesData(res);
        const list = res.candles || [];
        setHoverCandle(list.length > 0 ? list[list.length - 1] : null);
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, [selectedSymbol, interval, refreshTick]);

  const clusters = selectedItem?.clusters || [];
  const shortClusters = useMemo(
    () => clusters.filter((c) => c.side === "SHORT_LIQ"),
    [clusters]
  );
  const longClusters = useMemo(
    () => clusters.filter((c) => c.side === "LONG_LIQ"),
    [clusters]
  );
  const maxClusterUsd = useMemo(
    () => Math.max(...clusters.map((c) => c.est_usd_m), 1),
    [clusters]
  );

  useEffect(() => {
    if (!seriesData || !mainRef.current) return;

    const managed: { chart: IChartApi; el: HTMLDivElement }[] = [];
    const baseOpts = (height: number, useLog = false, useAuto = true) => ({
      height,
      layout: {
        background: { type: ColorType.Solid, color: "#0d1117" },
        textColor: "#8b949e",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "#161b22" },
        horzLines: { color: "#161b22" },
      },
      crosshair: {
        vertLine: { color: "#3b82f6", width: 1 as const, style: LineStyle.Dashed },
        horzLine: { color: "#3b82f6", width: 1 as const, style: LineStyle.Dashed },
      },
      timeScale: {
        borderColor: "#1e242d",
        timeVisible: true,
        secondsVisible: false,
      },
      rightPriceScale: {
        borderColor: "#1e242d",
        autoScale: useAuto,
        mode: useLog ? PriceScaleMode.Logarithmic : PriceScaleMode.Normal,
      },
    });

    const rawCandles = seriesData.candles || [];
    const candles = rawCandles.map((c) => ({
      time: Math.floor(c.time) as UTCTimestamp,
      open: c.open,
      high: c.high,
      low: c.low,
      close: c.close,
    }));

    const oiMerged = dedupeByTime([
      ...(seriesData.oi_series || []).map((pt) => ({
        time: Math.floor(pt.ts) as UTCTimestamp,
        value: Number(pt.oi) / 1e6,
      })),
      ...seriesData.points
        .map((pt) => {
          const t = toUtcSec(pt);
          const v = pt.open_interest_usd ?? pt.oi;
          return t !== null && v !== undefined
            ? { time: t as UTCTimestamp, value: Number(v) / 1e6 }
            : null;
        })
        .filter((x): x is { time: UTCTimestamp; value: number } => x !== null),
    ]);

    const fundMerged = dedupeByTime([
      ...(seriesData.funding_series || []).map((pt) => ({
        time: Math.floor(pt.ts) as UTCTimestamp,
        value: Number(pt.funding_apr),
        color: Number(pt.funding_apr) >= 0 ? "#f6465d" : "#0ecb81",
      })),
      ...seriesData.points
        .map((pt) => {
          const t = toUtcSec(pt);
          const v = pt.funding_annualized ?? pt.funding_apr;
          if (t === null || v === undefined) return null;
          const val = Number(v);
          return {
            time: t as UTCTimestamp,
            value: val,
            color: val >= 0 ? "#f6465d" : "#0ecb81",
          };
        })
        .filter(
          (x): x is { time: UTCTimestamp; value: number; color: string } => x !== null
        ),
    ]);

    const lsrMerged = dedupeByTime([
      ...(seriesData.lsr_series || []).map((pt) => ({
        time: Math.floor(pt.ts) as UTCTimestamp,
        value: Number(pt.lsr),
      })),
      ...seriesData.points
        .map((pt) => {
          const t = toUtcSec(pt);
          const v = pt.long_short_ratio ?? pt.lsr;
          return t !== null && v !== undefined
            ? { time: t as UTCTimestamp, value: Number(v) }
            : null;
        })
        .filter((x): x is { time: UTCTimestamp; value: number } => x !== null),
    ]);

    const takerMerged = dedupeByTime(
      (seriesData.taker_series || []).map((pt) => {
        const val = Number(pt.ratio);
        return {
          time: Math.floor(pt.ts) as UTCTimestamp,
          value: val,
          color: val >= 1 ? "#0ecb81" : "#f6465d",
        };
      })
    );

    const atrSeriesPts = dedupeByTime(computeAtrSeries(rawCandles, 14));

    // Net 15m Liquidation Flow (Short Liqs - Long Liqs in $K) or candle volatility fallback
    const liqFlowPts = dedupeByTime(
      seriesData.points
        .map((pt) => {
          const t = toUtcSec(pt);
          const sLiq = pt.short_liq_15m ?? pt.short_liq;
          const lLiq = pt.long_liq_15m ?? pt.long_liq;
          if (t === null || (sLiq === undefined && lLiq === undefined)) return null;
          const netK = (Number(sLiq ?? 0) - Number(lLiq ?? 0)) / 1000.0;
          return {
            time: t as UTCTimestamp,
            value: Number(netK.toFixed(2)),
            color: netK >= 0 ? "#0ecb81" : "#f6465d",
          };
        })
        .filter(
          (x): x is { time: UTCTimestamp; value: number; color: string } => x !== null
        )
    );

    // 1. Main Chart
    const mainHeight = expanded ? 460 : 370;
    const mainChart = createChart(mainRef.current, baseOpts(mainHeight, logScale, autoScale));
    managed.push({ chart: mainChart, el: mainRef.current });

    if (chartTab === "price") {
      if (candles.length > 0) {
        const candleSeries = mainChart.addCandlestickSeries({
          upColor: "#0ecb81",
          downColor: "#f6465d",
          borderUpColor: "#0ecb81",
          borderDownColor: "#f6465d",
          wickUpColor: "#0ecb81",
          wickDownColor: "#f6465d",
        });
        candleSeries.setData(dedupeByTime(candles));

        if (showLiqLines && clusters.length > 0) {
          clusters
            .filter((c) => c.leverage === "100x" || c.leverage === "50x")
            .forEach((c) => {
              candleSeries.createPriceLine({
                price: c.price,
                color:
                  c.side === "SHORT_LIQ"
                    ? "rgba(14, 203, 129, 0.55)"
                    : "rgba(246, 70, 93, 0.55)",
                lineWidth: 1,
                lineStyle: LineStyle.Dotted,
                axisLabelVisible: true,
                title: `${c.side === "SHORT_LIQ" ? "S-Liq" : "L-Liq"} ${c.leverage}`,
              });
            });
        }

        const volBars = rawCandles.map((c) => ({
          time: Math.floor(c.time) as UTCTimestamp,
          value: Number(c.volume || 0),
          color: c.close >= c.open ? "rgba(14, 203, 129, 0.25)" : "rgba(246, 70, 93, 0.25)",
        }));
        const volSeries = mainChart.addHistogramSeries({
          priceFormat: { type: "volume" },
          priceScaleId: "volume",
        });
        mainChart.priceScale("volume").applyOptions({
          scaleMargins: { top: 0.8, bottom: 0 },
        });
        volSeries.setData(dedupeByTime(volBars));

        const candleMap = new Map<number, CandlePoint>(
          rawCandles.map((c) => [Math.floor(c.time), c])
        );
        mainChart.subscribeCrosshairMove((param) => {
          if (param.time) {
            const matched = candleMap.get(Number(param.time));
            if (matched) setHoverCandle(matched);
          } else if (rawCandles.length > 0) {
            setHoverCandle(rawCandles[rawCandles.length - 1]);
          }
        });
      } else {
        const linePts = seriesData.points
          .map((pt) => {
            const t = toUtcSec(pt);
            const v = pt.price ?? pt.p;
            return t !== null && v !== undefined
              ? { time: t as UTCTimestamp, value: Number(v) }
              : null;
          })
          .filter((x): x is { time: UTCTimestamp; value: number } => x !== null);
        const area = mainChart.addAreaSeries({
          lineColor: "#0ecb81",
          topColor: "rgba(14, 203, 129, 0.3)",
          bottomColor: "rgba(14, 203, 129, 0.02)",
        });
        area.setData(dedupeByTime(linePts));
      }
    } else if (chartTab === "oi") {
      const oiSeries = mainChart.addAreaSeries({
        lineColor: "#38bdf8",
        topColor: "rgba(56, 189, 248, 0.35)",
        bottomColor: "rgba(56, 189, 248, 0.02)",
      });
      oiSeries.setData(oiMerged);
    } else if (chartTab === "funding") {
      mainChart.addHistogramSeries({ base: 0 }).setData(fundMerged);
    } else if (chartTab === "lsr") {
      const lsrSeries = mainChart.addLineSeries({ color: "#f59e0b", lineWidth: 2 });
      lsrSeries.setData(lsrMerged);
      lsrSeries.createPriceLine({
        price: 1.0,
        color: "rgba(148, 163, 184, 0.45)",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: "1.0 Parity",
      });
    } else if (chartTab === "taker") {
      const takerSeries = mainChart.addHistogramSeries({ base: 1.0 });
      takerSeries.setData(takerMerged);
    } else if (chartTab === "atr") {
      const atrSeries = mainChart.addAreaSeries({
        lineColor: "#f97316",
        topColor: "rgba(249, 115, 22, 0.3)",
        bottomColor: "rgba(249, 115, 22, 0.02)",
      });
      atrSeries.setData(atrSeriesPts);
    }
    mainChart.timeScale().fitContent();

    // 2. RSI(14) Sub-Pane
    if (chartTab === "price" && showRsi && rsiRef.current) {
      const rsiChart = createChart(rsiRef.current, baseOpts(115, false, false));
      managed.push({ chart: rsiChart, el: rsiRef.current });
      const rsiPts = computeRsiSeries(rawCandles, 14);
      const rsiSeries = rsiChart.addLineSeries({ color: "#a855f7", lineWidth: 2 });
      if (rsiPts.length > 0) {
        rsiSeries.setData(rsiPts);
        rsiSeries.createPriceLine({
          price: 70,
          color: "rgba(246, 70, 93, 0.45)",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: "70",
        });
        rsiSeries.createPriceLine({
          price: 30,
          color: "rgba(14, 203, 129, 0.45)",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: "30",
        });
        rsiChart.timeScale().fitContent();
      }
    }

    // 3. 6-Chart Multi-Analytics Grid below the Pro Terminal
    if (showAllCharts) {
      if (oiCardRef.current) {
        const c = createChart(oiCardRef.current, baseOpts(165));
        managed.push({ chart: c, el: oiCardRef.current });
        c.addAreaSeries({
          lineColor: "#38bdf8",
          topColor: "rgba(56, 189, 248, 0.32)",
          bottomColor: "rgba(56, 189, 248, 0.02)",
        }).setData(oiMerged);
        c.timeScale().fitContent();
      }
      if (fundCardRef.current) {
        const c = createChart(fundCardRef.current, baseOpts(165));
        managed.push({ chart: c, el: fundCardRef.current });
        c.addHistogramSeries({ base: 0 }).setData(fundMerged);
        c.timeScale().fitContent();
      }
      if (lsrCardRef.current) {
        const c = createChart(lsrCardRef.current, baseOpts(165));
        managed.push({ chart: c, el: lsrCardRef.current });
        const s = c.addLineSeries({ color: "#f59e0b", lineWidth: 2 });
        s.setData(lsrMerged);
        s.createPriceLine({
          price: 1.0,
          color: "rgba(148, 163, 184, 0.4)",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: "1.0",
        });
        c.timeScale().fitContent();
      }
      if (takerCardRef.current) {
        const c = createChart(takerCardRef.current, baseOpts(165));
        managed.push({ chart: c, el: takerCardRef.current });
        c.addHistogramSeries({ base: 1.0 }).setData(takerMerged);
        c.timeScale().fitContent();
      }
      if (atrCardRef.current) {
        const c = createChart(atrCardRef.current, baseOpts(165));
        managed.push({ chart: c, el: atrCardRef.current });
        c.addAreaSeries({
          lineColor: "#f97316",
          topColor: "rgba(249, 115, 22, 0.3)",
          bottomColor: "rgba(249, 115, 22, 0.02)",
        }).setData(atrSeriesPts);
        c.timeScale().fitContent();
      }
      if (liqFlowCardRef.current) {
        const c = createChart(liqFlowCardRef.current, baseOpts(165));
        managed.push({ chart: c, el: liqFlowCardRef.current });
        c.addHistogramSeries({ base: 0 }).setData(liqFlowPts);
        c.timeScale().fitContent();
      }
    }

    const observer = new ResizeObserver(() => {
      managed.forEach(({ chart, el }) => {
        if (el.clientWidth > 0) chart.applyOptions({ width: el.clientWidth });
      });
    });
    managed.forEach(({ el }) => observer.observe(el));

    return () => {
      observer.disconnect();
      managed.forEach(({ chart }) => chart.remove());
    };
  }, [
    seriesData,
    chartTab,
    showRsi,
    showLiqLines,
    showAllCharts,
    logScale,
    autoScale,
    expanded,
    clusters,
    fitTrigger,
  ]);

  const markPrice = selectedItem?.snapshot.price ?? hoverCandle?.close ?? 0;
  const chg24h = selectedItem?.market_24h?.change_pct ?? 0;
  const high24h = selectedItem?.market_24h?.high ?? 0;
  const low24h = selectedItem?.market_24h?.low ?? 0;
  const vol24h = selectedItem?.snapshot.volume_24h ?? 0;
  const openInterest = selectedItem?.snapshot.open_interest ?? 0;
  const fundingApr = selectedItem?.signal.funding_annualized ?? 0;
  const shortProb = selectedItem?.ml_prediction?.short_squeeze_prob ?? 0;
  const longProb = selectedItem?.ml_prediction?.long_squeeze_prob ?? 0;
  const score = selectedItem?.signal.score ?? 0;

  return (
    <div className="space-y-4">
      <section className="bg-[#12161c] border border-[#1e242d] rounded-lg overflow-hidden">
        {/* 1. Delta-style Top Contract Ticker Strip */}
        <div className="border-b border-[#1e242d] bg-[#0f1318] px-4 py-2.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-5">
            <div className="flex items-center gap-2">
              <Star className="w-4 h-4 text-amber-400 fill-amber-400" />
              <select
                value={selectedSymbol}
                onChange={(e) => onSelectSymbol(e.target.value)}
                className="bg-transparent text-base font-bold text-white focus:outline-none cursor-pointer"
              >
                {symbols.map((sym) => (
                  <option key={sym} value={sym} className="bg-[#12161c] text-white">
                    {sym}
                  </option>
                ))}
              </select>
            </div>

            <div
              className={`text-lg font-bold font-mono-num ${
                chg24h >= 0 ? "text-[#0ecb81]" : "text-[#f6465d]"
              }`}
            >
              {formatPrice(markPrice)} {chg24h >= 0 ? "↑" : "↓"}
            </div>

            <div className="flex flex-wrap items-center gap-5 text-[11px] font-mono-num">
              <div>
                <div className="text-slate-500">24h Change</div>
                <div className={chg24h >= 0 ? "text-[#0ecb81]" : "text-[#f6465d]"}>
                  {chg24h >= 0 ? "+" : ""}
                  {chg24h.toFixed(2)}%
                </div>
              </div>
              <div>
                <div className="text-slate-500">24h High</div>
                <div className="text-slate-200">{high24h > 0 ? formatPrice(high24h) : "-"}</div>
              </div>
              <div>
                <div className="text-slate-500">24h Low</div>
                <div className="text-slate-200">{low24h > 0 ? formatPrice(low24h) : "-"}</div>
              </div>
              <div>
                <div className="text-slate-500">24h Vol</div>
                <div className="text-slate-200">{formatCompact(vol24h)}</div>
              </div>
              <div>
                <div className="text-slate-500">Open Interest</div>
                <div className="text-sky-400">{formatCompact(openInterest)}</div>
              </div>
              <div>
                <div className="text-slate-500">Funding (APR)</div>
                <div className={fundingApr <= 0 ? "text-[#0ecb81]" : "text-[#f6465d]"}>
                  {fundingApr > 0 ? "+" : ""}
                  {fundingApr}%
                </div>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 text-[11px]">
            <span className="px-2 py-1 rounded bg-[#0b0e11] border border-[#1e242d] text-slate-400">
              Provider:{" "}
              <span className="text-slate-200 font-semibold">
                {seriesData?.provider?.toUpperCase() || "MULTI"}
              </span>
            </span>
            <span className="px-2 py-1 rounded bg-amber-500/10 border border-amber-500/30 text-amber-300 font-mono-num font-bold">
              AI Score: {score}/100
            </span>
          </div>
        </div>

        {/* 2. Chart Tabs + Timeframe Toolbar + Right Book */}
        <div className="grid grid-cols-1 xl:grid-cols-12">
          <div className="xl:col-span-9 border-b xl:border-b-0 xl:border-r border-[#1e242d] flex flex-col">
            <div className="border-b border-[#1e242d] px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 bg-[#12161c]">
              <div className="flex flex-wrap items-center gap-4 text-xs font-medium">
                {(
                  [
                    ["price", "Traded Price"],
                    ["oi", "Open Interest"],
                    ["funding", "Funding Rate"],
                    ["lsr", "Long/Short Ratio"],
                    ["taker", "Taker Buy/Sell"],
                    ["atr", "ATR Volatility"],
                  ] as [ChartTab, string][]
                ).map(([tab, label]) => (
                  <button
                    key={tab}
                    type="button"
                    onClick={() => setChartTab(tab)}
                    className={`py-1 border-b-2 transition-colors ${
                      chartTab === tab
                        ? "border-amber-400 text-white"
                        : "border-transparent text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-2 text-[11px]">
                <button
                  type="button"
                  onClick={() => setShowAllCharts((v) => !v)}
                  className={`px-2 py-0.5 rounded border ${
                    showAllCharts
                      ? "bg-sky-500/15 text-sky-300 border-sky-500/40"
                      : "bg-[#0b0e11] text-slate-400 border-[#1e242d]"
                  }`}
                >
                  6-Chart Suite
                </button>
                <button
                  type="button"
                  onClick={() => setShowLiqLines((v) => !v)}
                  className={`px-2 py-0.5 rounded border ${
                    showLiqLines
                      ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
                      : "bg-[#0b0e11] text-slate-400 border-[#1e242d]"
                  }`}
                >
                  Liq Levels
                </button>
                <button
                  type="button"
                  onClick={() => setShowRsi((v) => !v)}
                  className={`px-2 py-0.5 rounded border ${
                    showRsi
                      ? "bg-purple-500/15 text-purple-300 border-purple-500/40"
                      : "bg-[#0b0e11] text-slate-400 border-[#1e242d]"
                  }`}
                >
                  RSI(14)
                </button>
                <button
                  type="button"
                  onClick={() => setExpanded((v) => !v)}
                  title="Toggle Chart Height"
                  className="p-1 text-slate-400 hover:text-white"
                >
                  {expanded ? (
                    <Minimize2 className="w-3.5 h-3.5" />
                  ) : (
                    <Maximize2 className="w-3.5 h-3.5" />
                  )}
                </button>
              </div>
            </div>

            <div className="border-b border-[#1e242d] px-3 py-1 flex flex-wrap items-center justify-between gap-2 bg-[#0f1318] text-[11px]">
              <div className="flex items-center gap-1">
                {INTERVALS.map((iv) => (
                  <button
                    key={iv}
                    type="button"
                    onClick={() => setInterval(iv)}
                    className={`px-2 py-0.5 rounded font-mono-num transition-colors ${
                      interval === iv
                        ? "bg-[#1e242d] text-amber-300 font-semibold"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {iv}
                  </button>
                ))}
                <span className="mx-2 text-[#1e242d]">|</span>
                <span className="text-slate-500 inline-flex items-center gap-1">
                  <Activity className="w-3 h-3 text-sky-400" /> Candlesticks + Volume + Analytics
                </span>
              </div>

              <button
                type="button"
                onClick={() => setFitTrigger((t) => t + 1)}
                className="text-slate-400 hover:text-white inline-flex items-center gap-1"
              >
                <RotateCcw className="w-3 h-3" /> Reset View
              </button>
            </div>

            <div className="flex bg-[#0d1117]">
              <div className="w-9 border-r border-[#1e242d] bg-[#0f1318] py-2 flex flex-col items-center gap-3 text-slate-500">
                <button
                  type="button"
                  title="Crosshair Active"
                  className="p-1.5 rounded bg-amber-500/10 text-amber-400"
                >
                  <Crosshair className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  title="Toggle Liquidation Magnet Price Lines"
                  onClick={() => setShowLiqLines((v) => !v)}
                  className={`p-1.5 rounded hover:text-slate-200 ${
                    showLiqLines ? "text-amber-300" : ""
                  }`}
                >
                  <Magnet className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  title="Toggle RSI(14) Sub-Pane"
                  onClick={() => setShowRsi((v) => !v)}
                  className={`p-1.5 rounded hover:text-slate-200 ${
                    showRsi ? "text-purple-400" : ""
                  }`}
                >
                  <TrendingUp className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  title="Toggle 6-Chart Derivatives Suite"
                  onClick={() => setShowAllCharts((v) => !v)}
                  className={`p-1.5 rounded hover:text-slate-200 ${
                    showAllCharts ? "text-sky-400" : ""
                  }`}
                >
                  <Layers className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="flex-1 min-w-0 relative">
                <div className="px-3 pt-2 pb-1 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-num">
                  <div className="flex flex-wrap items-center gap-3">
                    <span className="font-bold text-slate-200">
                      {selectedSymbol} • {interval} •{" "}
                      {seriesData?.provider?.toUpperCase() || "MULTI"}
                    </span>
                    {hoverCandle && (
                      <span className="text-slate-400">
                        O <span className="text-[#0ecb81]">{hoverCandle.open}</span> H{" "}
                        <span className="text-[#0ecb81]">{hoverCandle.high}</span> L{" "}
                        <span className="text-[#f6465d]">{hoverCandle.low}</span> C{" "}
                        <span
                          className={
                            hoverCandle.close >= hoverCandle.open
                              ? "text-[#0ecb81]"
                              : "text-[#f6465d]"
                          }
                        >
                          {hoverCandle.close}
                        </span>{" "}
                        V{" "}
                        <span className="text-slate-300">
                          {Math.round(hoverCandle.volume).toLocaleString()}
                        </span>
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-1.5">
                    <span className="px-2 py-0.5 rounded bg-[#f6465d]/90 text-white font-bold text-[10px]">
                      {longProb.toFixed(1)}% LONG SQ
                    </span>
                    <span className="px-2 py-0.5 rounded bg-sky-600/90 text-white font-bold text-[10px]">
                      {shortProb.toFixed(1)}% SHORT SQ
                    </span>
                  </div>
                </div>

                <div ref={mainRef} className="w-full" />

                {chartTab === "price" && showRsi && (
                  <div className="border-t border-[#1e242d]">
                    <div className="px-3 pt-1 text-[10px] text-purple-300 font-mono-num flex justify-between">
                      <span>RSI(14)</span>
                      <span>Current: {(selectedItem?.indicators?.rsi_14 ?? 50).toFixed(2)}</span>
                    </div>
                    <div ref={rsiRef} className="w-full" />
                  </div>
                )}

                <div className="border-t border-[#1e242d] px-3 py-1 flex items-center justify-between text-[10px] text-slate-400 font-mono-num bg-[#0f1318]">
                  <span>
                    {clockText} • Source: {seriesData?.source || "memory"}
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setLogScale((v) => !v)}
                      className={logScale ? "text-amber-400 font-bold" : "hover:text-white"}
                    >
                      log
                    </button>
                    <button
                      type="button"
                      onClick={() => setAutoScale((v) => !v)}
                      className={autoScale ? "text-amber-400 font-bold" : "hover:text-white"}
                    >
                      auto
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* 3. Right Order-Book-Style Rail */}
          <div className="xl:col-span-3 flex flex-col bg-[#12161c]">
            <div className="border-b border-[#1e242d] px-3 py-2 flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-200">
                Liquidation Magnet Book
              </span>
              <span className="text-[10px] text-slate-500">Est. Clusters</span>
            </div>

            <div className="grid grid-cols-3 px-3 py-1.5 text-[10px] text-slate-500 border-b border-[#1a2029]">
              <span>Price (USD)</span>
              <span className="text-right">Size ($M)</span>
              <span className="text-right">Band / Dist</span>
            </div>

            <div className="px-2 py-1 space-y-0.5 text-[11px] font-mono-num">
              {shortClusters.length === 0 ? (
                <div className="text-[11px] text-slate-500 py-4 text-center">
                  No cluster bands yet
                </div>
              ) : (
                shortClusters.map((c) => {
                  const depth = Math.min((c.est_usd_m / maxClusterUsd) * 100, 100);
                  return (
                    <div
                      key={`${c.side}-${c.leverage}`}
                      className="relative grid grid-cols-3 px-1.5 py-1 rounded overflow-hidden"
                    >
                      <div
                        className="absolute right-0 top-0 bottom-0 bg-[#f6465d]/15"
                        style={{ width: `${depth.toFixed(1)}%` }}
                      />
                      <span className="relative text-[#f6465d] font-medium">
                        {formatPrice(c.price)}
                      </span>
                      <span className="relative text-right text-slate-200">
                        ${c.est_usd_m.toFixed(1)}M
                      </span>
                      <span className="relative text-right text-slate-400">
                        {c.leverage} (+{c.distance_pct.toFixed(1)}%)
                      </span>
                    </div>
                  );
                })
              )}
            </div>

            <div className="border-y border-[#1e242d] bg-[#0f1318] px-3 py-2 flex items-center justify-between font-mono-num">
              <span
                className={`text-sm font-bold ${
                  chg24h >= 0 ? "text-[#0ecb81]" : "text-[#f6465d]"
                }`}
              >
                {formatPrice(markPrice)}
              </span>
              <span className="text-[10px] text-slate-400">MARK PRICE</span>
            </div>

            <div className="px-2 py-1 space-y-0.5 text-[11px] font-mono-num border-b border-[#1e242d]">
              {longClusters.map((c) => {
                const depth = Math.min((c.est_usd_m / maxClusterUsd) * 100, 100);
                return (
                  <div
                    key={`${c.side}-${c.leverage}`}
                    className="relative grid grid-cols-3 px-1.5 py-1 rounded overflow-hidden"
                  >
                    <div
                      className="absolute right-0 top-0 bottom-0 bg-[#0ecb81]/15"
                      style={{ width: `${depth.toFixed(1)}%` }}
                    />
                    <span className="relative text-[#0ecb81] font-medium">
                      {formatPrice(c.price)}
                    </span>
                    <span className="relative text-right text-slate-200">
                      ${c.est_usd_m.toFixed(1)}M
                    </span>
                    <span className="relative text-right text-slate-400">
                      {c.leverage} ({c.distance_pct.toFixed(1)}%)
                    </span>
                  </div>
                );
              })}
            </div>

            <div className="px-3 py-2 border-b border-[#1e242d] flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-200">
                Derivatives &amp; AI Feed
              </span>
              <span className="text-[10px] text-amber-400">
                {selectedItem?.ml_prediction?.market_regime || "LOW_VOL_COIL"}
              </span>
            </div>
            <div className="p-3 space-y-1.5 text-[11px] font-mono-num flex-1">
              <div className="flex justify-between">
                <span className="text-slate-500">15m Short Liquidations</span>
                <span className="text-[#0ecb81]">
                  {formatCompact(selectedItem?.snapshot.short_liq_15m ?? 0)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">15m Long Liquidations</span>
                <span className="text-[#f6465d]">
                  {formatCompact(selectedItem?.snapshot.long_liq_15m ?? 0)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Volume Spike Ratio</span>
                <span className="text-slate-200">
                  {(selectedItem?.indicators?.volume_spike_ratio ?? 1).toFixed(2)}x
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">ATR Volatility</span>
                <span className="text-slate-200">
                  {(selectedItem?.indicators?.atr_pct ?? 0).toFixed(2)}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Long / Short Ratio</span>
                <span className="text-slate-200">
                  {(selectedItem?.indicators?.long_short_ratio ?? 1).toFixed(2)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">OI–Price Divergence</span>
                <span className="text-sky-400">
                  {(selectedItem?.indicators?.oi_price_divergence ?? 0).toFixed(2)}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Isolation Anomaly</span>
                <span className="text-amber-300">
                  {(selectedItem?.ml_prediction?.anomaly_score ?? 0).toFixed(1)}%
                </span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 4. Multi-Chart Derivatives Analytics Grid (6 Live TradingView Charts) */}
      {showAllCharts && (
        <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
          <div className="bg-[#12161c] border border-[#1e242d] rounded-lg p-3">
            <div className="flex items-center justify-between mb-1.5 text-xs">
              <span className="font-semibold text-sky-400">Open Interest ($M)</span>
              <span className="font-mono-num text-slate-400">{formatCompact(openInterest)}</span>
            </div>
            <div ref={oiCardRef} className="w-full" />
          </div>

          <div className="bg-[#12161c] border border-[#1e242d] rounded-lg p-3">
            <div className="flex items-center justify-between mb-1.5 text-xs">
              <span className="font-semibold text-slate-200">Funding Rate (APR %)</span>
              <span
                className={`font-mono-num ${
                  fundingApr <= 0 ? "text-[#0ecb81]" : "text-[#f6465d]"
                }`}
              >
                {fundingApr > 0 ? "+" : ""}
                {fundingApr}%
              </span>
            </div>
            <div ref={fundCardRef} className="w-full" />
          </div>

          <div className="bg-[#12161c] border border-[#1e242d] rounded-lg p-3">
            <div className="flex items-center justify-between mb-1.5 text-xs">
              <span className="font-semibold text-amber-400">Global Long / Short Ratio</span>
              <span className="font-mono-num text-slate-300">
                {(selectedItem?.indicators?.long_short_ratio ?? 1).toFixed(2)}
              </span>
            </div>
            <div ref={lsrCardRef} className="w-full" />
          </div>

          <div className="bg-[#12161c] border border-[#1e242d] rounded-lg p-3">
            <div className="flex items-center justify-between mb-1.5 text-xs">
              <span className="font-semibold text-[#0ecb81]">Taker Buy / Sell Pressure</span>
              <span className="font-mono-num text-slate-400">1.0 = Neutral</span>
            </div>
            <div ref={takerCardRef} className="w-full" />
          </div>

          <div className="bg-[#12161c] border border-[#1e242d] rounded-lg p-3">
            <div className="flex items-center justify-between mb-1.5 text-xs">
              <span className="font-semibold text-orange-400">Volatility (ATR %)</span>
              <span className="font-mono-num text-slate-300">
                {(selectedItem?.indicators?.atr_pct ?? 0).toFixed(2)}%
              </span>
            </div>
            <div ref={atrCardRef} className="w-full" />
          </div>

          <div className="bg-[#12161c] border border-[#1e242d] rounded-lg p-3">
            <div className="flex items-center justify-between mb-1.5 text-xs">
              <span className="font-semibold text-rose-400">15m Net Liquidation Flow ($K)</span>
              <span className="font-mono-num text-slate-400">+Short / -Long</span>
            </div>
            <div ref={liqFlowCardRef} className="w-full" />
          </div>
        </section>
      )}
    </div>
  );
}
