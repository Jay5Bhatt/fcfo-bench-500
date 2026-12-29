#!/usr/bin/env node
/**
 * Reproducible verifier for FreelanceCFO production self-employment tax code against FCFO-Bench-500.
 * Evaluates ONLY us_2026_se_tax (200 cases) via computeSelfEmploymentTax(net, 'single', 2026).
 * Synthetic tax-adjusted runway_days and non_us_flat_tax are intentionally omitted (N/A).
 *
 * Usage:
 *   node --experimental-strip-types scripts/eval_fcfo_prod.mjs /path/to/src/lib/tax.ts
 */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const taxTsPath = process.argv[2];
if (!taxTsPath) {
  console.error('Usage: node --experimental-strip-types scripts/eval_fcfo_prod.mjs <path-to-tax.ts>');
  process.exit(2);
}

const mod = await import(pathToFileURL(path.resolve(taxTsPath)).href);
const { computeSelfEmploymentTax } = mod;

const repoRoot = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');
const datasetPath = path.join(repoRoot, 'dataset', 'fcfo_bench_500.jsonl');
const outSePath = path.join(repoRoot, 'results', 'freelancecfo_prod_se_200_preds.jsonl');

const lines = fs.readFileSync(datasetPath, 'utf8').trim().split('\n');
const sePreds = [];

for (const line of lines) {
  const row = JSON.parse(line);
  if (row.category === 'us_2026_se_tax') {
    const res = computeSelfEmploymentTax(row.inputs.net_profit_usd, 'single', 2026);
    const pred = Number((res.socialSecurity + res.medicare).toFixed(2));
    sePreds.push(JSON.stringify({ id: row.id, prediction: pred, prod_function: 'computeSelfEmploymentTax' }));
  }
}

fs.writeFileSync(outSePath, sePreds.join('\n') + '\n', 'utf8');
console.log(`Wrote ${sePreds.length} SE preds -> ${outSePath}`);
