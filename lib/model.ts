// Token Radar model radar-5: scale-aware pricing with empirical-Bayes category
// offsets and a second-half-year age premium.
//
// One frozen DefiLlama snapshot goes in; every protocol in it is accounted for and
// the pre-token candidates come out ranked by implied launch value. The snapshot's
// ten fields are the only inputs. Nothing is keyed to a protocol's name.
//
// Why radar-5 replaces radar-4: radar-4 already priced scale (TVL exponent 0.60,
// median centre, median category offsets shrunk by n/(n+3) and capped at 0.30).
// Three of its choices left rank signal on the table, each visible in the priced
// set itself:
//
//   1. Scale. The least-squares slope of log market-cap-to-TVL on log TVL over the
//      128 priced protocols is -0.4777, an exponent of 0.5223. Radar-4 kept 0.60
//      from the grouped-median reading; radar-5 uses 0.50, the least-squares
//      reading rounded, so large protocols keep a thinner multiple for longer.
//   2. Category offsets. A median offset shrunk by head-count alone treats a
//      category whose priced protocols agree tightly the same as one whose ratios
//      scatter. Radar-5 shrinks each category's winsorized mean residual by its
//      own variance against the between-category variance (empirical Bayes):
//      tight categories keep more of their offset, scattered ones fall back to
//      the centre. The cap tightens to 0.25 in log space.
//   3. Age. Radar-4 raised value smoothly with log age. The priced set disagrees:
//      protocols tracked for 180 to 365 days trade at a median market-cap-to-TVL
//      of 1.63, against 0.36 at one to two years and 0.19 beyond two years. Age
//      enters radar-5 as a premium window instead of a ramp: a trapezoid in log
//      age that rises from 120 to 180 days, holds through 365, and fades by 540,
//      with its height fitted from the priced set and capped at 0.65 in log space.
//
// Seven-day growth keeps a small positive weight (0.10, half of radar-4's): the
// priced set's rank signal in raw growth is near zero once scale and category are
// priced, so growth nudges value instead of steering it.
//
// The formula, with every fitted quantity derived from the priced set at run time
// by three median backfitting passes (centre, then offsets, then the age premium):
//
//   lt        = ln(tvl_usd);  ltRef = median lt over the priced set
//   base      = (alpha-1)*(lt - ltRef),  alpha = 0.50
//   intercept = median over priced of ( ln(mcap/tvl) - base - offset - amp*w )
//   offset(c) = clamp( mean winsorized residual(c) * n/(n + s2(c)/tau2), -0.25, +0.25 )
//   w(age)    = trapezoid in ln(age+30): 0 below 120d, 1 at 180-365d, 0 past 540d
//   amp       = clamp( (median resid w=1 - median resid w=0) * n1/(n1+4), -0.65, +0.65 )
//   growth    = 1 + clamp(change_7d, -60, 120)/100 * 0.10     (unreported: 1, flagged)
//   implied   = round( tvl_usd * exp(intercept + base + offset + amp*w) * growth )
//
// The band comes from the priced set's residuals under this formula: the 8th and
// 92nd percentiles, with a category's own residual percentiles blended in by
// n/(n+5). The slightly wider quantiles hold the band's leave-one-out coverage
// at the level radar-4's 9th to 91st band reached, because radar-5's residuals
// run slightly heavier in the tails. A category with no priced protocol gets
// offset 0 and the global band.
// An unknown age carries premium weight 0 and is flagged; an unreported growth
// counts flat and is flagged.
//
// Classification runs before pricing, unchanged from radar-4. A protocol records
// a token when the snapshot carries a market cap, a CoinGecko id or a symbol for
// it; those are the live set and are never ranked. Of the rest, the watchlist
// rule's visible tests (bridged, staked, restaked, CEX and versioned products,
// wrapped or staked names, exchange-prefixed names) set aside products of tokens
// that already trade, each with its reason. What remains is ranked in three
// tiers: watchlist (the house list), early (below the $50M floor) and adjacent
// (at or above the floor, passing every visible test, off the house list only on
// the parent-protocol record the snapshot does not carry; flagged as such).
//
// validate() backtests radar-5 against radar-4 and radar-3 leave-one-out on the
// priced set with one shared harness, so the dashboard's comparison table is the
// same measurement for all three.

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export interface ModelConstants {
  alpha: number;
  offset_cap: number;
  winsor: number;
  tau2_floor: number;
  growth_weight: number;
  growth_floor: number;
  growth_cap: number;
  age_k: number;
  age_cap: number;
  band_lo_q: number;
  band_hi_q: number;
  band_k: number;
  passes: number;
}

export const MODEL: ModelConstants = {
  alpha: 0.5,
  offset_cap: 0.25,
  winsor: 2.5,
  tau2_floor: 0.02,
  growth_weight: 0.1,
  growth_floor: -60,
  growth_cap: 120,
  age_k: 4,
  age_cap: 0.65,
  band_lo_q: 0.08,
  band_hi_q: 0.92,
  band_k: 5,
  passes: 3,
};

export const MODEL_VERSION = 'radar-5';

// Trapezoid knots in ln(age+30) space: premium weight 0 at 120 days, 1 from 180
// to 365 days, back to 0 at 540 days.
export const AGE_KNOTS = {
  up_from: Math.log(150),
  up_to: Math.log(210),
  down_from: Math.log(395),
  down_to: Math.log(570),
} as const;

export type Tier = 'watchlist' | 'early' | 'adjacent' | 'live' | 'set-aside';

export interface CategoryFit {
  n: number;
  mean_residual: number;
  shrink_k: number;
  offset: number;
  band_lo: number;
  band_hi: number;
}

export interface ScaleFit {
  priced_n: number;
  lt_ref: number;
  tvl_ref: number;
  intercept: number;
  base_multiple: number;
  tau2: number;
  age_amp: number;
  age_window_n: number;
  slope_evidence: { grouped_median_slope: number; ols_slope: number };
  band_lo: number;
  band_hi: number;
  categories: Record<string, CategoryFit>;
}

export interface FarmMeta {
  capital_usd: number;
  gas_setup_usd: number;
  gas_weekly_usd: number;
  hold_days: number;
  weeks: number;
  est_gas_usd: number;
  est_outlay_usd: number;
}

export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  tier: 'watchlist' | 'early' | 'adjacent';
  age_days: number | null;
  implied_value_usd: number;
  implied_low_usd: number;
  implied_high_usd: number;
  model: {
    multiple: number;
    base_multiple: number;
    scale_factor: number;
    category_offset: number;
    category_n: number;
    base_value_usd: number;
    growth_pct: number;
    growth_reported: boolean;
    growth_multiplier: number;
    age_weight: number;
    age_premium_multiplier: number;
    age_days: number | null;
    age_known: boolean;
  };
  peers: { category_ranked: number; tvl_percentile: number; growth_percentile: number | null };
  farm_steps: string[];
  farm_meta: FarmMeta;
}

export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  age_days: number | null;
  tier: 'watchlist' | 'early' | 'adjacent';
  implied_value_usd: number;
  implied_low_usd: number;
  implied_high_usd: number;
  multiple: number;
  scale_factor: number;
  category_offset: number;
  category_n: number;
  base_value_usd: number;
  growth_multiplier: number;
  age_weight: number;
  age_premium_multiplier: number;
  growth_reported: boolean;
  age_known: boolean;
  category_ranked: number;
  tvl_percentile: number;
  growth_percentile: number | null;
  farm_steps: string[];
  farm_meta: FarmMeta;
}

export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
  symbol: string | null;
  age_days: number | null;
  mcap_tvl_ratio: number | null;
}

export interface SetAsideRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  reason: string;
}

export interface ValidationResult {
  n: number;
  spearman: number;
  kendall: number;
  median_ape: number;
  mean_log_error: number;
  band_coverage: number;
  band_median_width: number;
}

export interface Counts {
  protocols: number;
  watchlist: number;
  ranked: number;
  early: number;
  adjacent: number;
  live: number;
  live_priced: number;
  set_aside: number;
  ranked_watchlist_violations: number;
}

export interface PricedMini {
  slug: string;
  category: string;
  tvl_usd: number;
  mcap_usd: number;
  age_days: number | null;
  change_7d: number | null;
}

export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model: ModelConstants;
  model_version: string;
  fit: ScaleFit;
  validation: { radar5: ValidationResult; radar4: ValidationResult; radar3: ValidationResult };
  counts: Counts;
  rows: RadarRow[];
  live: LiveRow[];
  set_aside: SetAsideRow[];
  priced: PricedMini[];
}

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

const DAY_MS = 86_400_000;
const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
const clamp = (n: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, n));
const mean = (values: number[]): number => values.reduce((s, v) => s + v, 0) / values.length;

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 === 1 ? s[(n - 1) / 2]! : (s[n / 2 - 1]! + s[n / 2]!) / 2;
}

function percentile(values: number[], q: number): number {
  const s = [...values].sort((a, b) => a - b);
  const at = (s.length - 1) * q;
  const lo = Math.floor(at);
  const hi = Math.min(lo + 1, s.length - 1);
  return s[lo]! + (s[hi]! - s[lo]!) * (at - lo);
}

function geomean(values: number[]): number {
  return Math.exp(values.reduce((sum, v) => sum + Math.log(v), 0) / values.length);
}

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot is not valid JSON');
  }
  const s = raw as Partial<Snapshot>;
  if (typeof s.as_of !== 'string' || !Array.isArray(s.protocols) || !Array.isArray(s.watchlist)) {
    throw new SnapshotError('snapshot lacks as_of, protocols or watchlist');
  }
  for (const p of s.protocols) {
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Array.isArray(p.chains)) {
      throw new SnapshotError(`protocol row is malformed: ${JSON.stringify(p).slice(0, 120)}`);
    }
  }
  return {
    as_of: s.as_of,
    source: typeof s.source === 'string' ? s.source : '',
    floor_usd: typeof s.floor_usd === 'number' ? s.floor_usd : 50_000_000,
    protocols: s.protocols,
    watchlist: s.watchlist,
  };
}

export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** Records no token at all: no market cap, no CoinGecko id, no symbol. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/** Can price its category: a live protocol with a positive market cap, TVL and a category. */
function isPriced(p: SnapshotProtocol): boolean {
  return p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && p.category !== null;
}

const VERSIONED_NAME = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const PRODUCT_CATEGORIES = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;
const EXCHANGE_HEADS = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];

/**
 * Why the watchlist rule's visible tests set a pre-token protocol aside, or null when it
 * passes them all. The house rule also reads a parent-protocol record the snapshot does
 * not carry; a protocol at or above the floor that passes here yet sits off the house
 * list is the adjacent tier, flagged rather than guessed at.
 */
export function setAsideReason(p: SnapshotProtocol): string | null {
  if (p.category !== null && PRODUCT_CATEGORIES.has(p.category)) {
    return p.category === 'CEX'
      ? 'CEX category: an exchange, not an independent launch candidate'
      : `${p.category} category: a bridged, staked or restaked product of a token that already trades`;
  }
  if (VERSIONED_NAME.test(p.name)) return 'versioned name: a later pool of another protocol, not a launch of its own';
  if (WRAPPED_WORD.test(p.name)) return 'wrapped or staked product in its name: the underlying token already trades';
  const head = EXCHANGE_HEADS.find((e) => p.name.startsWith(e));
  if (head !== undefined) return `name begins with ${head}: an exchange product, not an independent launch`;
  return null;
}

export function tierOf(p: SnapshotProtocol, snapshot: Snapshot): Tier {
  if (!isPreToken(p)) return 'live';
  if (setAsideReason(p) !== null) return 'set-aside';
  if (snapshot.watchlist.includes(p.slug)) return 'watchlist';
  return p.tvl_usd >= snapshot.floor_usd ? 'adjacent' : 'early';
}

/** Premium weight of the second-half-year age window; 0 for an unknown age. */
export function ageWeight(age: number | null): number {
  if (age === null) return 0;
  const x = Math.log(age + 30);
  const up = clamp((x - AGE_KNOTS.up_from) / (AGE_KNOTS.up_to - AGE_KNOTS.up_from), 0, 1);
  const down = clamp((AGE_KNOTS.down_to - x) / (AGE_KNOTS.down_to - AGE_KNOTS.down_from), 0, 1);
  return Math.min(up, down);
}

/** The two slope readings the dashboard cites for the scale exponent, from the priced set. */
function slopeEvidence(priced: SnapshotProtocol[]): { grouped_median_slope: number; ols_slope: number } {
  const pts = priced.map((p) => ({ lt: Math.log(p.tvl_usd), lr: Math.log(p.mcap_usd! / p.tvl_usd) }));
  const medLt = median(pts.map((x) => x.lt));
  const lo = pts.filter((x) => x.lt <= medLt);
  const hi = pts.filter((x) => x.lt > medLt);
  const grouped = (median(hi.map((x) => x.lr)) - median(lo.map((x) => x.lr))) / (median(hi.map((x) => x.lt)) - median(lo.map((x) => x.lt)));
  const mx = pts.reduce((s, x) => s + x.lt, 0) / pts.length;
  const my = pts.reduce((s, x) => s + x.lr, 0) / pts.length;
  const ols = pts.reduce((s, x) => s + (x.lt - mx) * (x.lr - my), 0) / pts.reduce((s, x) => s + (x.lt - mx) ** 2, 0);
  return { grouped_median_slope: round4(grouped), ols_slope: round4(ols) };
}

/**
 * Fit radar-5 on a priced set by median backfitting: the centre is a median, each
 * category offset is a winsorized mean residual shrunk by its own variance against
 * the between-category variance, and the age premium height is the shrunk median
 * residual gap between protocols inside the age window and outside it. Pure: the
 * board builder fits it on all priced protocols and the backtest refits it per fold.
 */
export function fitScale(priced: SnapshotProtocol[], asOf: string, model: ModelConstants = MODEL): ScaleFit {
  const ltOf = (p: SnapshotProtocol): number => Math.log(p.tvl_usd);
  const lrOf = (p: SnapshotProtocol): number => Math.log(p.mcap_usd! / p.tvl_usd);
  const ltRef = median(priced.map(ltOf));
  const baseOf = (p: SnapshotProtocol): number => (model.alpha - 1) * (ltOf(p) - ltRef);
  const wOf = (p: SnapshotProtocol): number => ageWeight(ageDays(asOf, p.listed_at));

  let intercept = median(priced.map((p) => lrOf(p) - baseOf(p)));
  let offsets = new Map<string, number>();
  let shrinkKs = new Map<string, number>();
  let meanResiduals = new Map<string, number>();
  let tau2 = model.tau2_floor;
  let amp = 0;
  let windowN = 0;

  for (let pass = 0; pass < model.passes; pass++) {
    intercept = median(priced.map((p) => lrOf(p) - baseOf(p) - (offsets.get(p.category!) ?? 0) - amp * wOf(p)));

    const byCat = new Map<string, number[]>();
    for (const p of priced) {
      const r = clamp(lrOf(p) - intercept - baseOf(p) - amp * wOf(p), -model.winsor, model.winsor);
      const list = byCat.get(p.category!) ?? [];
      list.push(r);
      byCat.set(p.category!, list);
    }
    const catStats = [...byCat.entries()].map(([category, v]) => {
      const mu = mean(v);
      const s2 = v.length > 1 ? mean(v.map((x) => (x - mu) ** 2)) : 1;
      return { category, n: v.length, mu, s2 };
    });
    tau2 = Math.max(model.tau2_floor, mean(catStats.map((c) => c.mu ** 2)) - mean(catStats.map((c) => c.s2 / c.n)));
    offsets = new Map();
    shrinkKs = new Map();
    meanResiduals = new Map();
    for (const c of catStats) {
      const k = c.s2 / tau2;
      shrinkKs.set(c.category, k);
      meanResiduals.set(c.category, c.mu);
      offsets.set(c.category, clamp((c.mu * c.n) / (c.n + k), -model.offset_cap, model.offset_cap));
    }

    const inside: number[] = [];
    const outside: number[] = [];
    for (const p of priced) {
      const r = lrOf(p) - intercept - baseOf(p) - (offsets.get(p.category!) ?? 0);
      const w = wOf(p);
      if (w >= 0.99) inside.push(r);
      else if (w === 0) outside.push(r);
    }
    windowN = inside.length;
    amp = inside.length === 0 ? 0 : clamp(((median(inside) - median(outside)) * inside.length) / (inside.length + model.age_k), -model.age_cap, model.age_cap);
  }

  const growthLogOf = (p: SnapshotProtocol): number =>
    Math.log(1 + (clamp(p.change_7d ?? 0, model.growth_floor, model.growth_cap) / 100) * model.growth_weight);
  const trainResiduals = priced.map((p) => lrOf(p) - (intercept + baseOf(p) + (offsets.get(p.category!) ?? 0) + amp * wOf(p) + growthLogOf(p)));
  const bandLo = percentile(trainResiduals, model.band_lo_q);
  const bandHi = percentile(trainResiduals, model.band_hi_q);

  const residualsByCat = new Map<string, number[]>();
  priced.forEach((p, i) => {
    const list = residualsByCat.get(p.category!) ?? [];
    list.push(trainResiduals[i]!);
    residualsByCat.set(p.category!, list);
  });
  const categories: Record<string, CategoryFit> = {};
  for (const category of [...residualsByCat.keys()].sort()) {
    const residuals = residualsByCat.get(category)!;
    const w = residuals.length / (residuals.length + model.band_k);
    categories[category] = {
      n: residuals.length,
      mean_residual: round4(meanResiduals.get(category) ?? 0),
      shrink_k: round4(shrinkKs.get(category) ?? 0),
      offset: round4(offsets.get(category) ?? 0),
      band_lo: round4(bandLo * (1 - w) + percentile(residuals, model.band_lo_q) * w),
      band_hi: round4(bandHi * (1 - w) + percentile(residuals, model.band_hi_q) * w),
    };
  }
  return {
    priced_n: priced.length,
    lt_ref: round4(ltRef),
    tvl_ref: Math.round(Math.exp(ltRef)),
    intercept: round4(intercept),
    base_multiple: round4(Math.exp(intercept)),
    tau2: round4(tau2),
    age_amp: round4(amp),
    age_window_n: windowN,
    slope_evidence: slopeEvidence(priced),
    band_lo: round4(bandLo),
    band_hi: round4(bandHi),
    categories,
  };
}

export interface ScoredValue {
  implied: number;
  low: number;
  high: number;
  multiple: number;
  scaleFactor: number;
  categoryOffset: number;
  categoryN: number;
  baseValue: number;
  growthPct: number;
  growthReported: boolean;
  growthMult: number;
  ageWeightValue: number;
  agePremiumMult: number;
  age: number | null;
  ageKnown: boolean;
}

/** Price one protocol under a fitted radar-5. The same function scores board and backtest rows. */
export function scoreProtocol(p: SnapshotProtocol, asOf: string, fit: ScaleFit, model: ModelConstants = MODEL): ScoredValue {
  const age = ageDays(asOf, p.listed_at);
  const growthReported = p.change_7d !== null && Number.isFinite(p.change_7d);
  const growthPct = clamp(growthReported ? p.change_7d! : 0, model.growth_floor, model.growth_cap);
  const growthMult = 1 + (growthPct / 100) * model.growth_weight;
  const cat = p.category === null ? undefined : fit.categories[p.category];
  const offset = cat?.offset ?? 0;
  const lt = Math.log(Math.max(p.tvl_usd, 1));
  const scaleFactor = Math.exp((model.alpha - 1) * (lt - fit.lt_ref));
  const w = ageWeight(age);
  const agePremiumMult = Math.exp(fit.age_amp * w);
  const multiple = fit.base_multiple * scaleFactor * Math.exp(offset) * agePremiumMult * growthMult;
  const baseValue = Math.round(p.tvl_usd * fit.base_multiple * scaleFactor);
  const implied = Math.max(1, Math.round(p.tvl_usd * multiple));
  const lo = cat?.band_lo ?? fit.band_lo;
  const hi = cat?.band_hi ?? fit.band_hi;
  const low = Math.min(implied, Math.max(1, Math.round(implied * Math.exp(lo))));
  const high = Math.max(implied, Math.round(implied * Math.exp(hi)));
  return {
    implied, low, high,
    multiple: round4(multiple), scaleFactor: round4(scaleFactor),
    categoryOffset: offset, categoryN: cat?.n ?? 0, baseValue,
    growthPct, growthReported, growthMult,
    ageWeightValue: round4(w), agePremiumMult: round4(agePremiumMult),
    age, ageKnown: age !== null,
  };
}

/** Whole dollars with thousands separators, formatted by hand so every run writes the same bytes. */
function dollars(n: number): string {
  const s = String(Math.round(Math.abs(n)));
  let out = '';
  for (let i = 0; i < s.length; i++) {
    if (i > 0 && (s.length - i) % 3 === 0) out += ',';
    out += s[i];
  }
  return `$${out}`;
}

function gasTier(chain: string): { setup: number; weekly: number; label: string } {
  const c = chain.toLowerCase();
  if (c === 'ethereum' || c === 'bitcoin') return { setup: 12, weekly: 6, label: 'mainnet-priced gas' };
  if (['base', 'arbitrum', 'optimism', 'polygon', 'solana', 'sui', 'avalanche', 'bsc', 'binance', 'mantle', 'ink', 'monad', 'unichain', 'katana', 'arc', 'corn', 'robinhood chain'].includes(c)) {
    return { setup: 2, weekly: 1, label: 'low-cost chain gas' };
  }
  return { setup: 5, weekly: 3, label: 'mid-cost chain gas' };
}

interface FarmFamily {
  main: (name: string, capital: number, chain: string) => string;
  weekly: (name: string, amount: number) => string;
  scam: string;
  unwind: string;
}

const FAMILIES: Record<string, FarmFamily> = {
  lend: {
    main: (n, c, ch) => `Open a lending position on ${n} (${ch}): supply ${dollars(c)} of a major stablecoin and leave the deposit in place.`,
    weekly: (_n, a) => `Once a week, top the deposit up by ${dollars(a)}, draw ${dollars(a)} against it, or repay ${dollars(a)}, so the account shows steady use.`,
    scam: 'a fake lending market with a lookalike name',
    unwind: 'repay any borrow first, then withdraw the supply',
  },
  dex: {
    main: (n, c, ch) => `Add ${dollars(c)} of liquidity to ${n}'s deepest pool on ${ch} and keep the LP position open.`,
    weekly: (_n, a) => `Route one ${dollars(a)} swap through the pool each week and keep the transaction receipts.`,
    scam: 'a fake pool or router contract copying the real one',
    unwind: 'remove the liquidity, then swap the leftover side back to stablecoin',
  },
  yield: {
    main: (n, c, ch) => `Put ${dollars(c)} of stablecoin into ${n}'s largest vault on ${ch} and hold the vault receipt.`,
    weekly: (_n, _a) => 'Harvest the vault yield weekly and put it back in rather than withdrawing it.',
    scam: 'a clone vault page that asks for an unlimited approval',
    unwind: 'redeem the vault shares, then revoke the vault approval',
  },
  perp: {
    main: (n, c, ch) => `Fund a margin account on ${n} (${ch}) with ${dollars(c)} and open a small $20 position.`,
    weekly: (_n, _a) => 'Close and reopen a $20 position weekly, keeping the margin balance intact.',
    scam: 'a fake trading front-end that drains the margin account',
    unwind: 'close every position, then withdraw the margin balance',
  },
  stake: {
    main: (n, c, ch) => `Stake ${dollars(c)} of the staking asset through ${n} on ${ch} and keep the receipt token.`,
    weekly: (_n, _a) => 'Restake whatever rewards accrued during the week.',
    scam: 'a fake staking contract that takes the deposit and issues nothing',
    unwind: 'unstake, wait out any unbonding period, then claim',
  },
  bridge: {
    main: (n, c, ch) => `Move ${dollars(c)} of stablecoin across ${n} into ${ch} and put the bridged funds to work on arrival.`,
    weekly: (_n, a) => `Bridge ${dollars(a)} onward or back once a week, keeping each receipt.`,
    scam: 'a fake bridge page that sends funds to the wrong contract',
    unwind: 'bridge the funds back to the chain they started on',
  },
  stable: {
    main: (n, c, ch) => `Mint or buy ${dollars(c)} of the stable asset through ${n} on ${ch} and hold it in the farming wallet.`,
    weekly: (_n, a) => `Mint or swap another ${dollars(a)} through the stable asset each week.`,
    scam: 'a counterfeit stable token with the same ticker',
    unwind: 'redeem the stable asset back to the collateral you put in',
  },
  rwa: {
    main: (n, c, ch) => `Acquire ${dollars(c)} of ${n}'s yield-bearing asset on ${ch} and hold it.`,
    weekly: (_n, a) => `Add ${dollars(a)} weekly and claim the yield the position pays.`,
    scam: 'a resale listing of the asset at a price far from its backing',
    unwind: 'sell or redeem the asset through the issuer route you bought it on',
  },
  predict: {
    main: (n, c, ch) => `Fund ${dollars(c)} on ${n} (${ch}) and take a $20 position in one open market.`,
    weekly: (_n, a) => `Take one fresh ${dollars(a)} market position each week.`,
    scam: 'a fake market page settling to a contract you do not control',
    unwind: 'let open markets settle, then withdraw the balance',
  },
  vault: {
    main: (n, c, ch) => `Deposit ${dollars(c)} into a ${n} vault on ${ch} and keep the vault shares.`,
    weekly: (_n, a) => `Shift ${dollars(a)} between the vault strategies weekly, or add ${dollars(a)} to the deposit.`,
    scam: 'a vault clone whose shares cannot be redeemed',
    unwind: 'redeem the vault shares in full, then revoke approvals',
  },
  launch: {
    main: (n, c, ch) => `Commit ${dollars(c)} to the next sale on ${n} (${ch}) and hold the allocation you receive.`,
    weekly: (_n, a) => `Stake ${dollars(a)} in the launchpad pool weekly to hold your tier.`,
    scam: 'a fake sale page collecting commitments before the real sale opens',
    unwind: 'unstake the tier pool once the sale you joined has settled',
  },
  insure: {
    main: (n, c, ch) => `Buy ${dollars(c)} of cover through ${n} on ${ch} and keep the policy running.`,
    weekly: (_n, a) => `Review the cover weekly and extend it by ${dollars(a)} before it lapses.`,
    scam: 'a policy sold by an account that is not the insurer',
    unwind: 'let the cover lapse only after the position it protects is closed',
  },
  pay: {
    main: (n, c, ch) => `Send ${dollars(c)} through ${n} on ${ch} to a second wallet you control and keep the receipt.`,
    weekly: (_n, a) => `Send another ${dollars(a)} through the rail each week.`,
    scam: 'a payment link that swaps the receiving address',
    unwind: 'sweep the receiving wallet back to the farming wallet',
  },
  govern: {
    main: (n, c, ch) => `Lock ${dollars(c)} through ${n} on ${ch} and vote in the next proposal round.`,
    weekly: (_n, _a) => 'Vote once a week with the locked position.',
    scam: 'a fake proposal page asking you to sign an approval instead of a vote',
    unwind: 'unlock at the first window the lock allows, then withdraw',
  },
  chain: {
    main: (n, c, ch) => `Bridge ${dollars(c)} in through ${n}, then stake it or deploy one small contract on ${ch}.`,
    weekly: (_n, a) => `Stake or delegate a further ${dollars(a)} each week.`,
    scam: 'a fake bridge or faucet page for the chain',
    unwind: 'undelegate, then bridge the funds back out',
  },
  fallback: {
    main: (n, c, ch) => `Deposit ${dollars(c)} of stablecoin into ${n} on ${ch} and keep the position open.`,
    weekly: (_n, _a) => 'Make one qualifying action weekly: a deposit, a borrow, a swap or a vote.',
    scam: 'a lookalike app page with a different contract address',
    unwind: 'withdraw the position in full, then revoke approvals',
  },
};

function familyFor(category: string | null): FarmFamily {
  const c = (category ?? '').toLowerCase();
  const pick = (key: string): FarmFamily => FAMILIES[key]!;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return pick('lend');
  if (c.includes('dex') || c.includes('liquidity manager')) return pick('dex');
  if (c.includes('perpetual') || c.includes('derivative') || c.includes('synthetic') || c.includes('option')) return pick('perp');
  if (c.includes('yield') || c.includes('farm') || c.includes('basis') || c.includes('leveraged')) return pick('yield');
  if (c.includes('staking') || c.includes('restak') || c.includes('token locker')) return pick('stake');
  if (c.includes('bridge')) return pick('bridge');
  if (c.includes('stable')) return pick('stable');
  if (c.includes('rwa')) return pick('rwa');
  if (c.includes('prediction')) return pick('predict');
  if (c.includes('curator') || c.includes('allocator') || c.includes('index')) return pick('vault');
  if (c.includes('launchpad')) return pick('launch');
  if (c.includes('insurance')) return pick('insure');
  if (c.includes('payment') || c.includes('card')) return pick('pay');
  if (c.includes('governance')) return pick('govern');
  if (c.includes('chain')) return pick('chain');
  return pick('fallback');
}

function capitalFor(p: SnapshotProtocol): { capital: number; staged: boolean; weekly: number } {
  let capital = 50;
  if (p.tvl_usd >= 5_000_000_000) capital = 250;
  else if (p.tvl_usd >= 1_000_000_000) capital = 150;
  else if (p.tvl_usd >= 100_000_000) capital = 100;
  const staged = p.change_7d !== null && p.change_7d < -15;
  const weekly = capital >= 250 ? 25 : capital >= 100 ? 15 : 10;
  return { capital: staged ? Math.round(capital / 2) : capital, staged, weekly };
}

function holdDaysFor(age: number | null): { hold: number; why: string } {
  if (age === null) return { hold: 30, why: 'the snapshot carries no listing date for this protocol, so the default hold applies' };
  if (age >= 180 && age < 365) {
    const hold = clamp(365 - age + 30, 45, 90);
    return { hold, why: `it sits in the 180 to 365 day window the priced set trades at a premium, so the hold runs past the window's end` };
  }
  if (age < 180) return { hold: 60, why: 'it is under 180 days old in the snapshot, so the hold spans its early snapshots' };
  return { hold: 30, why: 'it has run past a year in the snapshot, so a month of activity is enough to register' };
}

function moveWords(p: SnapshotProtocol): string {
  if (p.change_7d === null) return 'the snapshot reports no seven-day TVL change for it';
  return `its TVL moved ${p.change_7d > 0 ? '+' : ''}${p.change_7d.toFixed(2)}% over seven days`;
}

export interface FarmStepText {
  text: string;
  cost: string;
  time: string;
}

/** One step as a single string carrying its cost and time, inside the gate's 20..600 characters. */
export function stepText(step: FarmStepText): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Keep the position open and check the protocol weekly.`;
  return s;
}

/**
 * An eight-step farm plan derived from the protocol's own record: gas priced by its
 * first chain, capital sized by its TVL tier and staged when its TVL is falling
 * fast, a weekly amount scaled to that capital, breadth across its real second
 * and third chains when it has them, a hold set by where its age sits against the
 * premium window, a weekly risk check against the snapshot TVL with a trigger
 * tightened when the week already fell, a claim-safety check naming the scam shape
 * its category attracts, and an unwind in the order its position type requires.
 * The meta sums the plan's own figures so the detail view can state the all-in
 * outlay before step one.
 */
export function farmPlan(p: SnapshotProtocol, age: number | null): { steps: FarmStepText[]; meta: FarmMeta } {
  const chain = p.chains.length > 0 ? p.chains[0]! : 'its main chain';
  const gas = gasTier(chain);
  const { capital, staged, weekly } = capitalFor(p);
  const { hold, why } = holdDaysFor(age);
  const weeks = Math.ceil(hold / 7);
  const family = familyFor(p.category);
  const secondChain = p.chains.length > 1 ? p.chains[1]! : null;
  const thirdChain = p.chains.length > 2 ? p.chains[2]! : null;
  const hot = p.change_7d !== null && p.change_7d > 20;
  const trigger = p.change_7d !== null && p.change_7d < 0 ? 10 : 20;
  const estGas = gas.setup + weeks * gas.weekly + (secondChain !== null ? 2 : 0) + (thirdChain !== null ? 2 : 0);
  const meta: FarmMeta = {
    capital_usd: capital,
    gas_setup_usd: gas.setup,
    gas_weekly_usd: gas.weekly,
    hold_days: hold,
    weeks,
    est_gas_usd: estGas,
    est_outlay_usd: capital + estGas + weeks * weekly + (secondChain !== null ? 10 : 0) + (thirdChain !== null ? 10 : 0),
  };
  const steps: FarmStepText[] = [
    {
      text: `Set up a fresh wallet holding only the funds you mean to farm, keep its seed phrase offline, and set aside ${dollars(gas.setup)} of ${gas.label} for the first transactions on ${chain}${secondChain !== null ? `; add the ${secondChain} network to the same wallet now so step three needs no setup` : ''}.`,
      cost: `about ${dollars(gas.setup)} of gas on ${chain}`,
      time: '10 minutes',
    },
    {
      text:
        family.main(p.name, capital, chain) +
        (staged
          ? ` Stage the entry: ${moveWords(p)}, so place half now and the rest only after a week in which the fall has stopped.`
          : hot
            ? ` ${moveWords(p)}: place the full amount now, and add a second ${dollars(weekly)} tranche after three days only if the TVL holds near its snapshot level.`
            : ''),
      cost: `${dollars(capital)} of capital plus about ${dollars(gas.setup)} of gas`,
      time: '15 minutes to set up',
    },
    secondChain !== null
      ? {
          text: `Repeat a small $10 version of the same action on ${secondChain}, the second chain the snapshot lists for ${p.name}, so the record shows activity on two chains${thirdChain !== null ? `, then a $10 version on ${thirdChain} as well: the snapshot lists ${p.chains.length} chains for it, and breadth is cheap at this size` : ''}.`,
          cost: `$10 of capital per extra chain and about $2 of gas each`,
          time: '10 minutes per chain',
        }
      : {
          text: `Open a second, smaller $10 position in another pool or product of ${p.name} on ${chain}, so the record shows breadth inside the protocol.`,
          cost: '$10 of capital and about $2 of gas',
          time: '10 minutes',
        },
    {
      text: family.weekly(p.name, weekly),
      cost: `about ${dollars(weekly)} of capital and ${dollars(gas.weekly)} of gas a week`,
      time: '10 minutes a week',
    },
    {
      text: `Hold the position for at least ${hold} days so the activity spans more than one snapshot; ${why}.`,
      cost: `the ${dollars(capital)} stays in the position`,
      time: `${hold} days`,
    },
    {
      text: `Weekly, set ${p.name}'s current TVL against the ${dollars(p.tvl_usd)} the snapshot records (${moveWords(p)}). If it sits more than ${trigger}% below that level, or the app flags the position's health, withdraw half and reassess before adding.`,
      cost: 'nothing to check; withdrawing half costs one transaction of gas',
      time: '5 minutes a week',
    },
    {
      text: `Before withdrawing anything, open ${p.name}'s own points or rewards page from the link the protocol itself publishes and match the contract address against its documentation. Watch for ${family.scam}. Never pay a fee to claim.`,
      cost: 'no fee to check, and never pay to claim',
      time: '10 minutes',
    },
    {
      text: `Keep a farm log of the wallet, dates, amounts and gas spent, set against this plan's estimate of ${dollars(meta.est_outlay_usd)} all-in. To unwind, ${family.unwind}, and revoke the approvals you granted.`,
      cost: 'nothing but the log; revoking approvals costs one transaction of gas',
      time: '10 minutes',
    },
  ];
  return { steps, meta };
}

/** The ranked board: launch candidates scored by radar-5, strongest first, ranks 1..n. */
export function buildBoard(snapshot: Snapshot, fit: ScaleFit, model: ModelConstants = MODEL): BoardRow[] {
  const candidates = snapshot.protocols.filter((p) => {
    const t = tierOf(p, snapshot);
    return t === 'watchlist' || t === 'early' || t === 'adjacent';
  });
  const scored = candidates.map((p) => ({
    p,
    tier: tierOf(p, snapshot) as BoardRow['tier'],
    v: scoreProtocol(p, snapshot.as_of, fit, model),
  }));
  scored.sort((a, b) => b.v.implied - a.v.implied || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));

  const byCategory = new Map<string, typeof scored>();
  for (const s of scored) {
    const key = s.p.category ?? 'Other';
    const list = byCategory.get(key) ?? [];
    list.push(s);
    byCategory.set(key, list);
  }
  const pctOf = (values: number[], own: number): number => Math.round((values.filter((v) => v <= own).length / values.length) * 100);

  return scored.map((s, i) => {
    const peers = byCategory.get(s.p.category ?? 'Other')!;
    const growthValues = peers.map((x) => x.p.change_7d).filter((v): v is number => v !== null);
    const plan = farmPlan(s.p, s.v.age);
    return {
      rank: i + 1,
      slug: s.p.slug,
      name: s.p.name,
      category: s.p.category,
      chains: s.p.chains,
      tvl_usd: s.p.tvl_usd,
      change_7d: s.p.change_7d,
      mcap_usd: s.p.mcap_usd,
      listed_at: s.p.listed_at,
      gecko_id: s.p.gecko_id,
      symbol: s.p.symbol,
      token_status: 'pre-token',
      tier: s.tier,
      age_days: s.v.age,
      implied_value_usd: s.v.implied,
      implied_low_usd: s.v.low,
      implied_high_usd: s.v.high,
      model: {
        multiple: s.v.multiple,
        base_multiple: fit.base_multiple,
        scale_factor: s.v.scaleFactor,
        category_offset: s.v.categoryOffset,
        category_n: s.v.categoryN,
        base_value_usd: s.v.baseValue,
        growth_pct: s.v.growthPct,
        growth_reported: s.v.growthReported,
        growth_multiplier: round4(s.v.growthMult),
        age_weight: s.v.ageWeightValue,
        age_premium_multiplier: s.v.agePremiumMult,
        age_days: s.v.age,
        age_known: s.v.ageKnown,
      },
      peers: {
        category_ranked: peers.length,
        tvl_percentile: pctOf(peers.map((x) => x.p.tvl_usd), s.p.tvl_usd),
        growth_percentile: s.p.change_7d === null ? null : pctOf(growthValues, s.p.change_7d),
      },
      farm_steps: plan.steps.map(stepText),
      farm_meta: plan.meta,
    };
  });
}

export function liveRows(snapshot: Snapshot): LiveRow[] {
  return snapshot.protocols
    .filter((p) => !isPreToken(p))
    .sort((a, b) => (b.mcap_usd ?? -1) - (a.mcap_usd ?? -1) || b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : 1))
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
      symbol: p.symbol,
      age_days: ageDays(snapshot.as_of, p.listed_at),
      mcap_tvl_ratio: p.mcap_usd !== null && p.tvl_usd > 0 ? round4(p.mcap_usd / p.tvl_usd) : null,
    }));
}

export function setAsideRows(snapshot: Snapshot): SetAsideRow[] {
  return snapshot.protocols
    .filter((p) => tierOf(p, snapshot) === 'set-aside')
    .sort((a, b) => b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : 1))
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      change_7d: p.change_7d,
      reason: setAsideReason(p) ?? 'set aside by the watchlist rule',
    }));
}

function averageRanks(values: number[]): number[] {
  const order = values.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = new Array<number>(values.length);
  let at = 0;
  while (at < order.length) {
    let end = at;
    while (end + 1 < order.length && order[end + 1]!.v === order[at]!.v) end++;
    const meanRank = (at + end) / 2;
    for (let j = at; j <= end; j++) ranks[order[j]!.i] = meanRank;
    at = end + 1;
  }
  return ranks;
}

function spearman(a: number[], b: number[]): number {
  const ra = averageRanks(a);
  const rb = averageRanks(b);
  const n = a.length;
  const ma = ra.reduce((s, v) => s + v, 0) / n;
  const mb = rb.reduce((s, v) => s + v, 0) / n;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) {
    num += (ra[i]! - ma) * (rb[i]! - mb);
    da += (ra[i]! - ma) ** 2;
    db += (rb[i]! - mb) ** 2;
  }
  return da === 0 || db === 0 ? 0 : num / Math.sqrt(da * db);
}

function kendall(a: number[], b: number[]): number {
  const n = a.length;
  let concordant = 0, discordant = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const s = (a[i]! - a[j]!) * (b[i]! - b[j]!);
      if (s > 0) concordant++;
      else if (s < 0) discordant++;
    }
  }
  return (concordant - discordant) / ((n * (n - 1)) / 2);
}

function summarizeBacktest(predicted: number[], actual: number[], bands: [number, number][]): ValidationResult {
  const apes = predicted.map((v, i) => Math.abs(v - actual[i]!) / actual[i]!);
  const logErrors = predicted.map((v, i) => Math.abs(Math.log(v / actual[i]!)));
  const covered = bands.filter(([lo, hi], i) => lo <= actual[i]! && actual[i]! <= hi).length;
  const widths = bands.map(([lo, hi]) => hi / Math.max(lo, 1));
  return {
    n: actual.length,
    spearman: round4(spearman(predicted, actual)),
    kendall: round4(kendall(predicted, actual)),
    median_ape: round4(median(apes)),
    mean_log_error: round4(logErrors.reduce((s, v) => s + v, 0) / logErrors.length),
    band_coverage: round4(covered / actual.length),
    band_median_width: round4(median(widths)),
  };
}

/** Radar-4's fit, kept so the backtest compares radar-5 against the previous entry's model. */
function fitRadar4(priced: SnapshotProtocol[]): { ltRef: number; intercept: number; offsets: Map<string, number>; bandLo: number; bandHi: number; catBand: Map<string, { lo: number; hi: number }> } {
  const alpha = 0.6;
  const b = alpha - 1;
  const ltOf = (p: SnapshotProtocol): number => Math.log(p.tvl_usd);
  const lrOf = (p: SnapshotProtocol): number => Math.log(p.mcap_usd! / p.tvl_usd);
  const ltRef = median(priced.map(ltOf));
  const intercept = median(priced.map((p) => lrOf(p) - b * (ltOf(p) - ltRef)));
  const residualsByCat = new Map<string, number[]>();
  for (const p of priced) {
    const r = lrOf(p) - (intercept + b * (ltOf(p) - ltRef));
    const list = residualsByCat.get(p.category!) ?? [];
    list.push(r);
    residualsByCat.set(p.category!, list);
  }
  const offsetOf = (residuals: number[]): number =>
    residuals.length === 0 ? 0 : clamp(median(residuals) * (residuals.length / (residuals.length + 3)), -0.3, 0.3);
  const offsets = new Map<string, number>();
  for (const [category, residuals] of residualsByCat) offsets.set(category, offsetOf(residuals));
  const trainResiduals = priced.map((p) => lrOf(p) - (intercept + b * (ltOf(p) - ltRef) + (offsets.get(p.category!) ?? 0)));
  const bandLo = percentile(trainResiduals, 0.09);
  const bandHi = percentile(trainResiduals, 0.91);
  const catBand = new Map<string, { lo: number; hi: number }>();
  for (const [category, residuals] of residualsByCat) {
    const offset = offsets.get(category) ?? 0;
    const centred = residuals.map((r) => r - offset);
    const w = residuals.length / (residuals.length + 5);
    catBand.set(category, {
      lo: bandLo * (1 - w) + percentile(centred, 0.09) * w,
      hi: bandHi * (1 - w) + percentile(centred, 0.91) * w,
    });
  }
  return { ltRef, intercept, offsets, bandLo, bandHi, catBand };
}

function predictRadar4(p: SnapshotProtocol, asOf: string, fit: ReturnType<typeof fitRadar4>): { value: number; band: [number, number] } {
  const age = ageDays(asOf, p.listed_at);
  const growthMult = 1 + (clamp(p.change_7d ?? 0, -60, 120) / 100) * 0.2;
  const maturityMult = (Math.log((age ?? 365) + 30) / Math.log(395)) ** 0.3;
  const multiple = Math.exp(fit.intercept + (0.6 - 1) * (Math.log(p.tvl_usd) - fit.ltRef) + (fit.offsets.get(p.category!) ?? 0));
  const value = Math.max(1, p.tvl_usd * multiple * growthMult * maturityMult);
  const cb = fit.catBand.get(p.category!);
  return { value, band: [value * Math.exp(cb?.lo ?? fit.bandLo), value * Math.exp(cb?.hi ?? fit.bandHi)] };
}

/**
 * Leave-one-out backtest of radar-5 against radar-4 and radar-3 on the priced set.
 * Each fold refits every model without the protocol being priced, so no protocol
 * prices itself. Radar-4 is the previous entry's formula and radar-3 the one before
 * it, both run through the identical harness for a fair table.
 */
export function validate(snapshot: Snapshot, model: ModelConstants = MODEL): { radar5: ValidationResult; radar4: ValidationResult; radar3: ValidationResult } {
  const priced = snapshot.protocols.filter(isPriced);
  const actual = priced.map((p) => p.mcap_usd!);

  const pred5: number[] = [];
  const bands5: [number, number][] = [];
  for (const p of priced) {
    const train = priced.filter((q) => q.slug !== p.slug);
    const fit = fitScale(train, snapshot.as_of, model);
    const v = scoreProtocol(p, snapshot.as_of, fit, model);
    pred5.push(v.implied);
    bands5.push([v.low, v.high]);
  }

  const pred4: number[] = [];
  const bands4: [number, number][] = [];
  for (const p of priced) {
    const train = priced.filter((q) => q.slug !== p.slug);
    const { value, band } = predictRadar4(p, snapshot.as_of, fitRadar4(train));
    pred4.push(value);
    bands4.push(band);
  }

  const shrinkLog = (own: number, n: number, target: number, k: number): number =>
    Math.exp((n * Math.log(own) + k * Math.log(target)) / (n + k));
  const pred3: number[] = [];
  const bands3: [number, number][] = [];
  for (const p of priced) {
    const others = priced.filter((q) => q.category === p.category && q.slug !== p.slug).map((q) => q.mcap_usd! / q.tvl_usd);
    const globalOthers = priced.filter((q) => q.slug !== p.slug).map((q) => q.mcap_usd! / q.tvl_usd);
    const globalGeo = geomean(globalOthers);
    const multiple = others.length === 0
      ? clamp(globalGeo, 0.05, 1.5)
      : clamp(shrinkLog(geomean(others), others.length, globalGeo, 5), 0.05, 1.5);
    const growthMult = 1 + (clamp(p.change_7d ?? 0, -60, 120) / 100) * 0.5;
    const age = ageDays(snapshot.as_of, p.listed_at) ?? 365;
    const maturityMult = 0.6 + (clamp(age, 0, 1095) / 1095) * 0.4;
    const value = p.tvl_usd * multiple * growthMult * maturityMult;
    pred3.push(value);
    const lowM = others.length === 0
      ? clamp(percentile(globalOthers, 0.1), 0.01, 1.5)
      : clamp(shrinkLog(percentile(others, 0.1), others.length, percentile(globalOthers, 0.1), 5), 0.01, 1.5);
    const highM = others.length === 0
      ? clamp(percentile(globalOthers, 0.9), lowM, 3)
      : clamp(shrinkLog(percentile(others, 0.9), others.length, percentile(globalOthers, 0.9), 5), lowM, 3);
    bands3.push([p.tvl_usd * lowM * growthMult * maturityMult, p.tvl_usd * highM * growthMult * maturityMult]);
  }

  return {
    radar5: summarizeBacktest(pred5, actual, bands5),
    radar4: summarizeBacktest(pred4, actual, bands4),
    radar3: summarizeBacktest(pred3, actual, bands3),
  };
}

/** The gate's board rules, checked locally so a bad board fails here rather than at the scorer. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  if (board.length < 100 || board.length > 4000) return `board holds ${board.length} rows, outside 100..4000`;
  const slugs = new Set(snapshot.protocols.map((p) => p.slug));
  const seen = new Set<string>();
  let previous = Number.POSITIVE_INFINITY;
  let allEqual = true;
  const firstValue = board[0]!.implied_value_usd;
  for (let i = 0; i < board.length; i++) {
    const row = board[i]!;
    if (row.rank !== i + 1) return `row ${i} carries rank ${row.rank}, expected ${i + 1}`;
    if (!slugs.has(row.slug)) return `slug ${row.slug} is not in the snapshot`;
    if (seen.has(row.slug)) return `slug ${row.slug} appears twice`;
    seen.add(row.slug);
    if (!Number.isInteger(row.implied_value_usd) || row.implied_value_usd < 1 || row.implied_value_usd > 100_000_000_000_000) {
      return `${row.slug} implied value ${row.implied_value_usd} is outside the gate's range`;
    }
    if (row.implied_value_usd > previous) return `implied value rises at rank ${row.rank}`;
    if (row.implied_value_usd !== firstValue) allEqual = false;
    previous = row.implied_value_usd;
    if (row.farm_steps.length < 3 || row.farm_steps.length > 12) return `${row.slug} carries ${row.farm_steps.length} farm steps`;
    for (const step of row.farm_steps) {
      const len = step.trim().length;
      if (len < 20 || len > 600) return `${row.slug} has a farm step of ${len} characters`;
    }
  }
  if (allEqual) return 'every implied value is the same: the board ranks nothing';
  for (const slug of snapshot.watchlist) {
    if (!seen.has(slug)) return `watchlist slug ${slug} is missing from the board`;
  }
  return null;
}

function radarRow(row: BoardRow): RadarRow {
  return {
    rank: row.rank,
    slug: row.slug,
    name: row.name,
    category: row.category,
    chains: row.chains,
    tvl_usd: row.tvl_usd,
    change_7d: row.change_7d,
    listed_at: row.listed_at,
    age_days: row.age_days,
    tier: row.tier,
    implied_value_usd: row.implied_value_usd,
    implied_low_usd: row.implied_low_usd,
    implied_high_usd: row.implied_high_usd,
    multiple: row.model.multiple,
    scale_factor: row.model.scale_factor,
    category_offset: row.model.category_offset,
    category_n: row.model.category_n,
    base_value_usd: row.model.base_value_usd,
    growth_multiplier: row.model.growth_multiplier,
    age_weight: row.model.age_weight,
    age_premium_multiplier: row.model.age_premium_multiplier,
    growth_reported: row.model.growth_reported,
    age_known: row.model.age_known,
    category_ranked: row.peers.category_ranked,
    tvl_percentile: row.peers.tvl_percentile,
    growth_percentile: row.peers.growth_percentile,
    farm_steps: row.farm_steps,
    farm_meta: row.farm_meta,
  };
}

export function buildRadar(snapshot: Snapshot, model: ModelConstants = MODEL): { board: BoardRow[]; radar: RadarData } {
  const priced = snapshot.protocols.filter(isPriced);
  const fit = fitScale(priced, snapshot.as_of, model);
  const board = buildBoard(snapshot, fit, model);
  const live = liveRows(snapshot);
  const setAside = setAsideRows(snapshot);
  const bySlug = new Map(snapshot.protocols.map((p) => [p.slug, p]));
  const counts: Counts = {
    protocols: snapshot.protocols.length,
    watchlist: snapshot.watchlist.length,
    ranked: board.length,
    early: board.filter((r) => r.tier === 'early').length,
    adjacent: board.filter((r) => r.tier === 'adjacent').length,
    live: live.length,
    live_priced: priced.length,
    set_aside: setAside.length,
    ranked_watchlist_violations: board.filter((r) => setAsideReason(bySlug.get(r.slug)!) !== null).length,
  };
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model,
    model_version: MODEL_VERSION,
    fit,
    validation: validate(snapshot, model),
    counts,
    rows: board.map(radarRow),
    live,
    set_aside: setAside,
    priced: priced.map((p) => ({
      slug: p.slug,
      category: p.category!,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd!,
      age_days: ageDays(snapshot.as_of, p.listed_at),
      change_7d: p.change_7d,
    })),
  };
  return { board, radar };
}

export function dataScript(radar: RadarData): string {
  return `window.RADAR = ${JSON.stringify(radar)};\n`;
}
