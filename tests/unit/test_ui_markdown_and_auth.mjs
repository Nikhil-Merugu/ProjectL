import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..', '..');
const appJsSource = fs.readFileSync(
  path.join(repoRoot, 'src', 'adquant', 'api', 'static', 'app.js'),
  'utf8',
);

const fetchCalls = [];
const storageMap = new Map();

const sandbox = {
  window: {
    sessionStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
  },
  fetch: async (url, options = {}) => {
    fetchCalls.push({ url, options });
    return {
      ok: true,
      status: 200,
      text: async () => JSON.stringify({ status: 'ready', mode: 'remote', auth_required: true }),
    };
  },
  URLSearchParams,
  FormData: class {
    constructor() {
      this.entries = [];
    }
    append(k, v) {
      this.entries.push([k, v]);
    }
  },
  Date,
  Math,
  JSON,
  Object,
  Array,
  String,
  Number,
  Boolean,
  Promise,
  Error,
};

vm.createContext(sandbox);
vm.runInContext(appJsSource, sandbox);

const app = sandbox.adquantChatApp();

// 1. renderMarkdownSafe regression checks for pipe-only / non-table / heading edge cases
const lonePipeHtml = app.formatMessageHtml('| lone pipe');
assert.equal(lonePipeHtml, '<p>| lone pipe</p>');

const brokenTableHtml = app.formatMessageHtml('| a\nnot a table');
assert.equal(brokenTableHtml, '<p>| a<br/>not a table</p>');

const noSpaceHeadingHtml = app.formatMessageHtml('##nospace');
assert.equal(noSpaceHeadingHtml, '<p>##nospace</p>');

const validTableHtml = app.formatMessageHtml('| Col A | Col B |\n|---|---|\n| 1 | 2 |');
assert.match(validTableHtml, /<table>.*<th>Col A<\/th>.*<td>1<\/td>.*<\/table>/);

// 2. apiFetch remote auth header behavior
await app.apiFetch('/v1/snapshots');
assert.equal(fetchCalls.at(-1).options.headers.Authorization, undefined);

app.setRemoteAuthToken('secret-remote-token');
await app.apiFetch('/v1/snapshots');
assert.equal(fetchCalls.at(-1).options.headers.Authorization, 'Bearer secret-remote-token');

// Explicit Authorization header is preserved without overwriting
await app.apiFetch('/v1/runs', { headers: { Authorization: 'Bearer custom-override' } });
assert.equal(fetchCalls.at(-1).options.headers.Authorization, 'Bearer custom-override');

// Clearing token stops attaching Authorization
app.setRemoteAuthToken('');
await app.apiFetch('/v1/snapshots');
assert.equal(fetchCalls.at(-1).options.headers.Authorization, undefined);

// 3. Per-card reportFile, economicsFile, and confirmDefaults isolation + guarded msgObj
const origFetch = sandbox.fetch;
try {
  let step = 0;
  sandbox.fetch = async (url, options = {}) => {
    fetchCalls.push({ url, options });
    if (String(url).includes('/v1/ingest/inspect')) {
      step += 1;
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({
          report_filename: step === 1 ? 'first.csv' : 'second.csv',
          row_count: 10,
          start_date: '2026-05-01',
          end_date: '2026-05-02',
          distinct_campaigns: 1,
          distinct_skus: 1,
          needs_column_mapping_confirmation: false,
          needs_economics_confirmation: true,
          proposed_defaults: {
            default_price: step === 1 ? 25.0 : 99.0,
            default_margin_pct: 40.0,
            default_inventory_units: 100,
            default_daily_budget: 50.0,
          },
        }),
      };
    }
    if (String(url).includes('/v1/ingest/confirm-and-run')) {
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({
          snapshot: { snapshot_id: 'snap-1', entity_count: 1, campaign_names: {} },
          dry_run: {
            candidate_run_id: 'run-2',
            changed_decision_count: 0,
            decision_count: 1,
            divergences: [],
          },
        }),
      };
    }
    if (String(url).includes('/v1/runs/run-600/decisions')) {
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({
          items: [{
            campaign_id: 'camp-1',
            search_term: 'term-a',
            decision_hour: '2026-06-25T10:00:00Z',
          }],
        }),
      };
    }
    return {
      ok: true,
      status: 200,
      text: async () => JSON.stringify([]),
    };
  };

  app.reportFile = { name: 'first.csv' };
  app.economicsFile = { name: 'econ1.csv' };
  await app.inspectAttachedFiles('auto');
  const cardMsg1 = app.chatMessages.find((m) => m.inspectionCard);

  // Overwrite global upload state with second file
  app.reportFile = { name: 'second.csv' };
  app.economicsFile = null;
  await app.inspectAttachedFiles('auto');

  // Confirming first card must still send first.csv, econ1.csv, and card1's price (25), not second.csv
  await app.confirmAndRunEngine(cardMsg1);
  const confirmCall = fetchCalls.filter((c) => String(c.url).includes('/v1/ingest/confirm-and-run')).at(-1);
  const fdEntries = Object.fromEntries(confirmCall.options.body.entries.map(([k, v]) => [k, v?.name || v]));
  assert.equal(fdEntries.report_file, 'first.csv');
  assert.equal(fdEntries.economics_file, 'econ1.csv');
  assert.equal(fdEntries.default_price, '25');
  assert.equal(cardMsg1.confirmed, true);

  // Guarded null msgObj must not throw
  await app.confirmAndRunEngine(null);

  // 4. inspectDecisionFromDiff forwards decision_hour query param
  await app.inspectDecisionFromDiff(
    { campaign_id: 'camp-1', search_term: 'term-a', decision_hour: '2026-06-25T10:00:00Z' },
    'run-600',
  );
  const decCall = fetchCalls.filter((c) => String(c.url).includes('/v1/runs/run-600/decisions')).at(-1);
  assert.match(decCall.url, /decision_hour=2026-06-25T10%3A00%3A00Z/);
  assert.equal(app.selectedDecision.decision_hour, '2026-06-25T10:00:00Z');
} finally {
  sandbox.fetch = origFetch;
}

console.log('UI renderMarkdownSafe & apiFetch & card-state regression checks passed.');
