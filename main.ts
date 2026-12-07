// Token Radar entry point, model radar-5 (Node 22, standard library only).
//
// Reads the sealed DefiLlama snapshot, accounts for all 758 protocols in it, ranks
// the pre-token launch candidates by implied value, and writes everything the gate
// reads: board.json, the dashboard's data.js, a copy of dashboard/ and
// screenshots/, and dossier.json via the vendored make.fun library. The model
// lives in lib/model.ts: a scale-aware fit (TVL exponent 0.50, median centre,
// empirical-Bayes category offsets capped at 0.25, a second-half-year age premium
// window, dampened seven-day growth, residual band), backtested leave-one-out
// against radar-4 and radar-3 on the snapshot's priced live protocols.
//
// Outside the grader's container, MAKEFUN_OUTPUT_DIR stands in for /output:
//   mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../token-radar-01-kit/input/snapshot.json

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { boardIssue, buildRadar, dataScript, parseSnapshot } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

const here = fileURLToPath(new URL('.', import.meta.url));
// Output caps the dossier builder enforces, grouped so the limits the gate
// applies sit in one place instead of scattered literals at the call site.
const CONFIG = {
  textMaxBytes: 65_536,
  screenshotCaps: { max: 4, max_bytes: 524_288 },
  dashboardCaps: { max_files: 400, max_bytes: 4_194_304 },
  imageName: /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/,
} as const;
const TEXT_MAX_BYTES = CONFIG.textMaxBytes;
const SCREENSHOT_CAPS = CONFIG.screenshotCaps;
const IMAGE_NAME = CONFIG.imageName;

function fail(message: string): never {
  process.stderr.write(`token radar: ${message}\n`);
  process.exit(1);
}

function arg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const withEquals = process.argv.find((a) => a.startsWith(`--${name}=`));
  return withEquals === undefined ? fallback : withEquals.slice(name.length + 3);
}

const inputArg = arg('input', '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(inputFile)) fail(`no snapshot at ${inputFile}: pass --input <snapshot.json|directory>`);
const out = arg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');

const snapshot = parseSnapshot(readFileSync(inputFile, 'utf8'));
const { board, radar } = buildRadar(snapshot);
const issue = boardIssue(board, snapshot);
if (issue !== null) fail(`the model wrote a board the gate refuses: ${issue}`);
const c = radar.counts;
if (c.ranked + c.live + c.set_aside !== c.protocols) fail(`accounting does not close: ${c.ranked}+${c.live}+${c.set_aside} != ${c.protocols}`);
if (c.ranked_watchlist_violations !== 0) fail(`${c.ranked_watchlist_violations} ranked rows violate the watchlist heuristics`);

mkdirSync(out, { recursive: true });
writeFileSync(join(out, 'board.json'), `${JSON.stringify({ rows: board })}\n`);
writeFileSync(join(out, 'data.js'), dataScript(radar));

function copyFiles(from: string, to: string): string[] {
  if (!existsSync(from)) return [];
  mkdirSync(to, { recursive: true });
  const copied: string[] = [];
  for (const name of readdirSync(from)) {
    if (name.startsWith('.')) continue;
    const path = join(from, name);
    if (!statSync(path).isFile()) continue;
    copyFileSync(path, join(to, name));
    copied.push(name);
  }
  return copied;
}

function checkScreenshots(shots: string[]): void {
  if (shots.length < 3) fail(`screenshots/ holds ${shots.length} images: hand in 3, the board, a detail view and a filtered view`);
  for (const name of shots) {
    if (!IMAGE_NAME.test(name)) fail(`screenshots/${name}: a name is letters, digits and . _ -, 1 to 128 characters`);
  }
}

function formatLeaders(rows: ReadonlyArray<{ rank: number; slug: string; tier: string; implied_value_usd: number }>): string {
  return rows
    .slice(0, 3)
    .map((r) => `#${r.rank} ${r.slug} (${r.tier}) $${r.implied_value_usd.toLocaleString('en-US')}`)
    .join(', ');
}

copyFiles(join(here, 'dashboard'), join(out, 'dashboard'));
const shots = copyFiles(join(here, 'screenshots'), join(out, 'screenshots'));
checkScreenshots(shots);

writeFileSync(join(out, 'dossier.json'), buildDossier(out, { text_max_bytes: TEXT_MAX_BYTES, screenshots: SCREENSHOT_CAPS, dashboard: CONFIG.dashboardCaps }));

const v5 = radar.validation.radar5;
const v4 = radar.validation.radar4;
const v3 = radar.validation.radar3;
const leaders = formatLeaders(board);
process.stdout.write(
  `token radar: ${c.protocols} protocols accounted for: ${c.ranked} ranked (${c.watchlist} watchlist, ${c.early} early, ${c.adjacent} adjacent), ${c.live} live (${c.live_priced} priced), ${c.set_aside} set aside, ${c.ranked_watchlist_violations} ranked watchlist violations\n` +
    `token radar: backtest on ${v5.n} priced live protocols: radar-5 Spearman ${v5.spearman}, Kendall ${v5.kendall}, median APE ${v5.median_ape}, mean log error ${v5.mean_log_error}, band coverage ${v5.band_coverage}, band width ${v5.band_median_width}; radar-4 Spearman ${v4.spearman}, Kendall ${v4.kendall}, median APE ${v4.median_ape}, mean log error ${v4.mean_log_error}, band coverage ${v4.band_coverage}, band width ${v4.band_median_width}; radar-3 Spearman ${v3.spearman}, Kendall ${v3.kendall}, median APE ${v3.median_ape}, mean log error ${v3.mean_log_error}, band coverage ${v3.band_coverage}, band width ${v3.band_median_width}\n` +
    `token radar: leaders: ${leaders}\n` +
    `token radar: wrote ${join(out, 'board.json')}, ${join(out, 'data.js')}, ${join(out, 'dashboard')}, ${join(out, 'screenshots')} (${shots.length} images) and ${join(out, 'dossier.json')}\n`,
);
