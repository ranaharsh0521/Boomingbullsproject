export interface MarketSnapshotData {
  symbol: string;
  price: number;
  open_interest: number;
  funding_rate: number;
  long_liq_15m: number;
  short_liq_15m: number;
  volume_24h: number;
}

export interface ExchangeBreakdown {
  provider: string;
  binance_oi_m: number;
  bybit_oi_m: number;
  okx_oi_m: number;
}

export interface SqueezeSignalData {
  symbol: string;
  squeeze_type: "SHORT_SQUEEZE" | "LONG_SQUEEZE" | "NEUTRAL" | string;
  score: number;
  oi_change_pct: number;
  funding_annualized: number;
  liq_imbalance_ratio: number;
  trigger_reason: string;
}

export interface IndicatorData {
  rsi_14: number;
  atr_pct: number;
  volume_spike_ratio: number;
  oi_price_divergence: number;
  price_change_15m_pct: number;
  long_short_ratio: number;
}

export interface MLPredictionData {
  short_squeeze_prob: number;
  long_squeeze_prob: number;
  neutral_prob: number;
  anomaly_score: number;
  is_anomaly: boolean;
  market_regime: string;
  model_source: string;
}

export interface LiquidationCluster {
  side: "SHORT_LIQ" | "LONG_LIQ" | string;
  leverage: string;
  price: number;
  est_usd_m: number;
  distance_pct: number;
}

export interface Market24hData {
  change_pct: number;
  high: number;
  low: number;
}

export interface SignalItem {
  snapshot: MarketSnapshotData;
  exchanges: ExchangeBreakdown;
  signal: SqueezeSignalData;
  indicators?: IndicatorData;
  market_24h?: Market24hData;
  ml_prediction?: MLPredictionData;
  clusters: LiquidationCluster[];
  ai_briefing: string;
  updated_at: number;
}

export interface CandlePoint {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface TimeSeriesPoint {
  ts?: number;
  created_at?: string;
  p?: number;
  price?: number;
  oi?: number;
  open_interest_usd?: number;
  funding_apr?: number;
  funding_annualized?: number;
  lsr?: number;
  long_short_ratio?: number;
  atr?: number;
  atr_pct?: number;
  rsi?: number;
  rsi_14?: number;
  long_liq?: number;
  long_liq_15m?: number;
  short_liq?: number;
  short_liq_15m?: number;
  short_prob?: number;
  long_prob?: number;
}

export type ChartInterval = "1m" | "5m" | "15m" | "1h" | "4h";

export interface TimeSeriesResponse {
  symbol: string;
  interval?: ChartInterval;
  provider?: string;
  source: string;
  points: TimeSeriesPoint[];
  candles?: CandlePoint[];
  oi_series?: { ts: number; oi: number }[];
  funding_series?: { ts: number; funding_apr: number }[];
  lsr_series?: { ts: number; lsr: number }[];
  taker_series?: { ts: number; ratio: number }[];
}

export interface HistoricalEvent {
  id?: string;
  created_at: string;
  symbol: string;
  squeeze_type: string;
  score: number;
  trigger_price: number;
  oi_change_pct: number;
  funding_annualized: number;
  outcome_pct?: number | null;
  price_after_1h?: number | null;
}

export interface ValidationMetricsResponse {
  live_validation: {
    total_events: number;
    resolved_1h: number;
    pending_1h: number;
    wins: number;
    false_positives: number;
    win_rate_pct: number;
    false_positive_rate_pct: number;
    avg_outcome_pct: number;
  };
  offline_model_metrics?: {
    accuracy?: number;
    macro_f1?: number;
    false_positive_rate?: number;
    dataset_source?: string;
  } | null;
  ml_model_loaded: boolean;
}

export interface WatchlistResponse {
  symbols: string[];
  alert_threshold: number;
}
