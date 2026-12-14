    function adquantChatApp() {
      const SESSION_STORAGE_KEY = 'adquant_byok_session_v1';
      const REMOTE_AUTH_STORAGE_KEY = 'adquant_remote_auth_token_v1';

      function readStoredRemoteToken(explicitToken = '') {
        if (explicitToken && String(explicitToken).trim()) {
          return String(explicitToken).trim();
        }
        try {
          if (typeof window !== 'undefined') {
            if (window.__ADQUANT_REMOTE_AUTH_TOKEN__ && String(window.__ADQUANT_REMOTE_AUTH_TOKEN__).trim()) {
              return String(window.__ADQUANT_REMOTE_AUTH_TOKEN__).trim();
            }
            const stored = window.sessionStorage?.getItem(REMOTE_AUTH_STORAGE_KEY);
            if (stored && stored.trim()) {
              return stored.trim();
            }
          }
        } catch {}
        return '';
      }

      async function apiFetch(url, options = {}, explicitToken = '') {
        const token = readStoredRemoteToken(explicitToken);
        const headers = { ...(options.headers || {}) };
        const hasAuth = Object.keys(headers).some(k => k.toLowerCase() === 'authorization');
        if (token && !hasAuth) {
          headers['Authorization'] = `Bearer ${token}`;
        }
        return fetch(url, { ...options, headers });
      }

      async function parseJsonResponse(resp, fallbackMsg) {
        const raw = await resp.text();
        let data = null;
        if (raw && raw.trim()) {
          try {
            data = JSON.parse(raw);
          } catch {
            const snippet = raw.replace(/\s+/g, ' ').trim().slice(0, 180);
            throw new Error(`${fallbackMsg} (HTTP ${resp.status}): ${snippet}`);
          }
        }
        if (!resp.ok) {
          const errMsg = data?.message || data?.error?.message || `${fallbackMsg} (HTTP ${resp.status})`;
          throw new Error(errMsg);
        }
        if (data === null) {
          throw new Error(`${fallbackMsg} (empty response, HTTP ${resp.status})`);
        }
        return data;
      }

      function boundedSnapshotWindow(snap, diffReport) {
        const rawEnd = snap?.eval_end_ts || diffReport?.end_ts || null;
        const rawStart = snap?.warmup_start_ts || snap?.eval_start_ts || diffReport?.start_ts || null;
        if (!rawStart || !rawEnd) return null;
        const endMs = Date.parse(rawEnd);
        const startMs = Date.parse(rawStart);
        if (!Number.isFinite(endMs) || !Number.isFinite(startMs) || startMs >= endMs) return null;
        const maxWindowMs = 90 * 24 * 60 * 60 * 1000;
        const boundedStart = new Date(Math.max(startMs, endMs - maxWindowMs)).toISOString();
        return { startTs: boundedStart, endTs: new Date(endMs).toISOString() };
      }

      function escapeHtml(raw) {
        return String(raw || '')
          .replace(/&/g, '&amp;')
          .replace(/</g, '&lt;')
          .replace(/>/g, '&gt;')
          .replace(/"/g, '&quot;')
          .replace(/'/g, '&#39;');
      }

      function formatInline(escaped) {
        return escaped
          .replace(/`([^`]+)`/g, '<code class="px-1.5 py-0.5 rounded bg-slate-100 border border-slate-200 font-mono text-[12px] text-indigo-700">$1</code>')
          .replace(/\*\*([^*]+)\*\*/g, '<strong class="font-semibold text-slate-900">$1</strong>')
          .replace(/\*([^*]+)\*/g, '<em class="italic text-slate-700">$1</em>');
      }

      function renderMarkdownSafe(text) {
        const lines = escapeHtml(text).split(/\r?\n/);
        const tableSepRe = /^\|[\s:-]+\|/;
        function isTableStart(idx) {
          return (
            idx + 1 < lines.length &&
            lines[idx].trim().startsWith('|') &&
            tableSepRe.test(lines[idx + 1].trim())
          );
        }
        const out = [];
        let i = 0;
        while (i < lines.length) {
          const line = lines[i].trim();
          if (!line) { i++; continue; }

          // Markdown table
          if (isTableStart(i)) {
            const headers = line.split('|').slice(1, -1).map(c => c.trim());
            i += 2;
            const rows = [];
            while (i < lines.length && lines[i].trim().startsWith('|')) {
              rows.push(lines[i].trim().split('|').slice(1, -1).map(c => c.trim()));
              i++;
            }
            const thead = '<thead><tr>' + headers.map(h => `<th>${formatInline(h)}</th>`).join('') + '</tr></thead>';
            const tbody = '<tbody>' + rows.map(r => '<tr>' + r.map(c => `<td>${formatInline(c)}</td>`).join('') + '</tr>').join('') + '</tbody>';
            out.push(`<div class="overflow-x-auto"><table>${thead}${tbody}</table></div>`);
            continue;
          }

          if (line.startsWith('### ')) {
            out.push(`<h3>${formatInline(line.slice(4))}</h3>`);
            i++; continue;
          }
          if (line.startsWith('## ')) {
            out.push(`<h2>${formatInline(line.slice(3))}</h2>`);
            i++; continue;
          }
          if (line.startsWith('&gt; ')) {
            out.push(`<blockquote>${formatInline(line.slice(5))}</blockquote>`);
            i++; continue;
          }
          if (/^[-*•]\s+/.test(line)) {
            const items = [];
            while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
              items.push(`<li>${formatInline(lines[i].trim().replace(/^[-*•]\s+/, ''))}</li>`);
              i++;
            }
            out.push(`<ul>${items.join('')}</ul>`);
            continue;
          }
          if (/^\d+\.\s+/.test(line)) {
            const items = [];
            while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
              items.push(`<li>${formatInline(lines[i].trim().replace(/^\d+\.\s+/, ''))}</li>`);
              i++;
            }
            out.push(`<ol>${items.join('')}</ol>`);
            continue;
          }

          const para = [];
          while (
            i < lines.length &&
            lines[i].trim() &&
            !lines[i].trim().startsWith('### ') &&
            !lines[i].trim().startsWith('## ') &&
            !lines[i].trim().startsWith('&gt; ') &&
            !isTableStart(i) &&
            !/^[-*•]\s+/.test(lines[i].trim()) &&
            !/^\d+\.\s+/.test(lines[i].trim())
          ) {
            para.push(formatInline(lines[i].trim()));
            i++;
          }
          if (para.length > 0) {
            out.push(`<p>${para.join('<br/>')}</p>`);
          } else {
            out.push(`<p>${formatInline(line)}</p>`);
            i++;
          }
        }
        return out.join('');
      }

      return {
        introDismissed: false,
        showOverview: false,
        sessionConfigured: false,
        showKeyModal: false,
        verifying: false,
        verifyError: '',
        busy: false,
        workspaceView: 'chat',
        statusBanner: '',
        statusError: false,
        storageBackend: 'auto',
        appMode: 'local',
        authRequired: false,
        remoteAuthToken: '',

        catalog: {
          gemini: ['gemini-3.5-flash-lite', 'gemini-2.5-pro', 'gemini-2.5-flash'],
          openai: ['gpt-4.1', 'o4-mini', 'gpt-4o'],
          anthropic: ['claude-sonnet-4-5', 'claude-haiku-4-5'],
          grok: ['grok-3', 'grok-3-mini'],
          deterministic: ['deterministic-v1'],
        },
        draft: { provider: 'gemini', model: 'gemini-3.5-flash-lite', apiKey: '' },
        session: { provider: 'deterministic', model: 'deterministic-v1', apiKey: '' },

        snapshotId: '',
        activeRunId: '',
        snapshotsList: [],
        runsList: [],
        campaignNamesMap: {},
        selectedCampaignId: '',

        reportFile: null,
        economicsFile: null,
        confirmDefaults: { price: 49.99, marginPct: 40.0, inventoryUnits: 120, dailyBudget: 100.0 },

        diffReport: null,
        decisions: [],
        selectedDecision: null,
        reasonFilter: '',
        termFilter: '',
        calibrationReport: null,
        profitabilityResult: null,
        anomalyResult: null,

        agentPrompt: '',
        chatMessages: [],
        expandedChatTrace: {},

        formatMessageHtml(text) {
          return renderMarkdownSafe(text);
        },

        apiFetch(url, options = {}) {
          return apiFetch(url, options, this.remoteAuthToken);
        },

        setRemoteAuthToken(token) {
          const trimmed = (token || '').trim();
          this.remoteAuthToken = trimmed;
          try {
            if (typeof window !== 'undefined' && window.sessionStorage) {
              if (trimmed) {
                window.sessionStorage.setItem(REMOTE_AUTH_STORAGE_KEY, trimmed);
              } else {
                window.sessionStorage.removeItem(REMOTE_AUTH_STORAGE_KEY);
              }
            }
          } catch {}
        },

        providerLabel(p) {
          return { gemini: 'Google Gemini', openai: 'OpenAI', anthropic: 'Anthropic Claude', grok: 'xAI Grok' }[p] || p;
        },

        selectProvider(p) {
          this.draft.provider = p;
          const models = this.catalog[p] || [];
          this.draft.model = models[0] || '';
          this.verifyError = '';
        },

        openKeyModal() {
          this.draft.provider = this.session.provider === 'deterministic' ? 'gemini' : this.session.provider;
          this.draft.model = this.session.provider === 'deterministic'
            ? (this.catalog.gemini[0] || 'gemini-3.5-flash-lite')
            : this.session.model;
          this.draft.apiKey = this.session.apiKey || '';
          this.verifyError = '';
          this.showKeyModal = true;
        },

        async bootstrap() {
          this.remoteAuthToken = readStoredRemoteToken();
          try {
            const [pRes, hRes] = await Promise.all([this.apiFetch('/v1/agent/providers'), this.apiFetch('/health/ready')]);
            if (pRes.ok) {
              const pData = await parseJsonResponse(pRes, 'Failed loading providers');
              if (pData.providers) this.catalog = pData.providers;
            }
            if (hRes.ok) {
              const hData = await parseJsonResponse(hRes, 'Failed checking readiness');
              if (hData.storage_backend) this.storageBackend = hData.storage_backend;
              if (hData.mode) this.appMode = hData.mode;
              this.authRequired = Boolean(hData.auth_required);
            }
          } catch {}

          const savedRaw = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
          if (savedRaw) {
            try {
              const parsed = JSON.parse(savedRaw);
              if (parsed && parsed.provider) {
                this.session = {
                  provider: parsed.provider,
                  model: parsed.model || (this.catalog[parsed.provider] || [])[0] || 'deterministic-v1',
                  apiKey: parsed.apiKey || '',
                };
                this.sessionConfigured = true;
              }
            } catch {}
          }
          await this.refreshLists();
        },

        async verifyAndEnter() {
          this.verifying = true;
          this.verifyError = '';
          this.setRemoteAuthToken(this.remoteAuthToken);
          try {
            const resp = await this.apiFetch('/v1/agent/verify-key', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                provider: this.draft.provider,
                model: this.draft.model,
                api_key: this.draft.apiKey.trim(),
              }),
            });
            const data = await parseJsonResponse(resp, 'API key verification failed');
            if (!data.valid) {
              throw new Error(data.message || data?.error?.message || 'API key verification failed');
            }
            this.session = {
              provider: data.provider,
              model: data.model,
              apiKey: this.draft.apiKey.trim(),
            };
            window.sessionStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(this.session));
            this.sessionConfigured = true;
            this.showKeyModal = false;
            this.statusError = false;
            this.statusBanner = data.message;
            if (this.authRequired) {
              await this.refreshLists();
            }
          } catch (e) {
            this.verifyError = e.message;
          } finally {
            this.verifying = false;
          }
        },

        async enterDeterministicMode() {
          this.setRemoteAuthToken(this.remoteAuthToken);
          this.session = { provider: 'deterministic', model: 'deterministic-v1', apiKey: '' };
          window.sessionStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(this.session));
          this.sessionConfigured = true;
          this.showKeyModal = false;
          this.statusError = false;
          this.statusBanner = 'Entered Offline Deterministic Mode (zero API keys stored).';
          if (this.authRequired) {
            await this.refreshLists();
          }
        },

        fmtCents(cents) {
          if (cents === null || cents === undefined) return 'N/A';
          return '$' + (Number(cents) / 100).toFixed(2);
        },

        toggleChatTrace(msgId, idx) {
          this.expandedChatTrace[msgId] = this.expandedChatTrace[msgId] === idx ? null : idx;
        },

        pushChat(msg) {
          this.chatMessages.push({ id: `${Date.now()}-${Math.random()}`, ...msg });
        },

        async refreshLists() {
          try {
            const [sRes, rRes] = await Promise.all([this.apiFetch('/v1/snapshots'), this.apiFetch('/v1/runs')]);
            if (sRes.ok) {
              this.snapshotsList = await parseJsonResponse(sRes, 'Failed loading snapshots');
              if (!this.snapshotId && this.snapshotsList.length) {
                this.snapshotId = this.snapshotsList[0].snapshot_id;
              }
              if (this.snapshotId) {
                this.refreshSnapshotStats();
              }
            }
            if (rRes.ok) this.runsList = await parseJsonResponse(rRes, 'Failed loading runs');
          } catch {}
        },

        refreshSnapshotStats() {
          const snap = this.snapshotsList.find(s => s.snapshot_id === this.snapshotId);
          this.campaignNamesMap = snap?.manifest_json?.campaign_names || {};
          const keys = Object.keys(this.campaignNamesMap);
          if (keys.length && !keys.includes(this.selectedCampaignId)) {
            this.selectedCampaignId = keys[0];
          }
        },

        onReportAttached(ev) {
          this.reportFile = ev.target.files?.[0] || null;
          if (!this.reportFile) return;
          this.promptMappingChoice();
        },

        onEconomicsAttached(ev) {
          this.economicsFile = ev.target.files?.[0] || null;
          if (this.reportFile) this.promptMappingChoice();
        },

        promptMappingChoice() {
          this.workspaceView = 'chat';
          this.statusError = false;
          const atts = [this.reportFile.name];
          if (this.economicsFile) atts.push(this.economicsFile.name);
          this.pushChat({
            role: 'user',
            text: `Uploaded ${this.reportFile.name} for inspection.`,
            attachments: atts,
          });
          this.pushChat({
            role: 'assistant',
            metaLabel: 'schema-mapping-choice',
            text: `File **${this.reportFile.name}** is ready. Choose how you want to map its columns before confirming and running the bidding engine:`,
            reportFile: this.reportFile,
            economicsFile: this.economicsFile,
            mappingChoiceCard: {
              reportName: this.reportFile.name,
              economicsName: this.economicsFile ? this.economicsFile.name : null,
              selectedMode: null,
            },
          });
        },

        async chooseMappingMode(choiceMsg, mode) {
          if (choiceMsg?.mappingChoiceCard) {
            choiceMsg.mappingChoiceCard.selectedMode = mode;
          }
          const repFile = choiceMsg?.reportFile || this.reportFile;
          const econFile = choiceMsg?.reportFile ? (choiceMsg.economicsFile || null) : this.economicsFile;
          await this.inspectAttachedFiles(mode, repFile, econFile);
        },

        async inspectAttachedFiles(mappingMode = 'llm', repFile = this.reportFile, econFile = this.economicsFile) {
          if (!repFile) return;
          this.busy = true;
          this.statusError = false;
          this.workspaceView = 'chat';

          try {
            const fd = new FormData();
            fd.append('report_file', repFile);
            if (econFile) fd.append('economics_file', econFile);
            const hdrs = {
              'X-Mapping-Mode': mappingMode,
              'X-LLM-Provider': this.session.provider,
              'X-LLM-Model': this.session.model,
            };
            if (this.session.apiKey) hdrs['X-LLM-API-Key'] = this.session.apiKey;
            const resp = await this.apiFetch('/v1/ingest/inspect', { method: 'POST', headers: hdrs, body: fd });
            const data = await parseJsonResponse(resp, 'Report inspection failed');

            const pd = data.proposed_defaults || {};
            const cardDefaults = {
              price: Number(pd.default_price || 49.99),
              marginPct: Number(pd.default_margin_pct || 40.0),
              inventoryUnits: Number(pd.default_inventory_units || 120),
              dailyBudget: Number(pd.default_daily_budget || 100.0),
            };
            this.confirmDefaults = { ...cardDefaults };
            const editableMap = {};
            const mappingsObj = data.proposed_column_mapping?.mappings || {};
            for (const [k, v] of Object.entries(mappingsObj)) {
              editableMap[k] = v?.source_column || '';
            }

            let summaryText = '';
            if (mappingMode === 'manual') {
              summaryText = `**Manual Column Mapping** ready for \`${data.report_filename}\` (${data.row_count} rows). Select the matching column for each required field (\`*\`), optionally preview 3 sample rows, and click **Approve Mapping & Run Engine**.`;
            } else if (data.needs_column_mapping_confirmation) {
              summaryText = `**LLM-Based Semantic Mapping** (${data.proposed_column_mapping?.mapper_mode || 'llm'}) analyzed headers + 3 sample rows for \`${data.report_filename}\`. Review the inferred mappings & rationales below, adjust any field if needed, and click **Approve Mapping & Run Engine**.`;
            } else if (data.needs_economics_confirmation) {
              summaryText = `Inspected **${data.row_count} rows** (\`${data.start_date}\` to \`${data.end_date}\`) across **${data.distinct_campaigns} campaigns**. Review & confirm the proposed unit economics below to seal and run \`v1\` vs \`v2\`.`;
            } else {
              summaryText = `Inspected **${data.row_count} rows** and aligned **${data.distinct_skus} SKUs** from \`${econFile?.name}\`. Click **Confirm & Run Engine** to seal and compare policies.`;
            }

            this.pushChat({
              role: 'assistant',
              metaLabel: mappingMode === 'manual'
                ? 'manual-column-mapping (zero-llm)'
                : (data.needs_column_mapping_confirmation ? 'llm-semantic-schema-mapper + inspect' : 'inspect_uploaded_report (read-only)'),
              text: summaryText,
              inspectionCard: data,
              reportFile: repFile,
              economicsFile: econFile,
              confirmDefaults: cardDefaults,
              editableMapping: editableMap,
              showSamplePreview: mappingMode === 'manual',
              confirmError: '',
              confirmed: false,
            });
          } catch (e) {
            this.statusError = true;
            this.statusBanner = e.message;
          } finally {
            this.busy = false;
          }
        },

        async confirmAndRunEngine(msgObj) {
          if (msgObj) msgObj.confirmError = '';
          if (msgObj?.inspectionCard?.needs_column_mapping_confirmation && msgObj.editableMapping) {
            const requiredFields = ['campaign_name', 'search_term', 'impressions', 'clicks', 'spend', 'sales', 'orders', 'start_date'];
            const missing = requiredFields.filter(f => !msgObj.editableMapping[f] || !String(msgObj.editableMapping[f]).trim());
            if (missing.length) {
              const errMsg = `Please map all required columns before running: ${missing.join(', ')}.`;
              msgObj.confirmError = errMsg;
              this.statusError = true;
              this.statusBanner = errMsg;
              return;
            }
          }
          this.busy = true;
          this.statusError = false;
          try {
            const fd = new FormData();
            const repFile = msgObj?.reportFile || this.reportFile;
            const econFile = msgObj?.reportFile ? (msgObj.economicsFile || null) : this.economicsFile;
            const defaults = msgObj?.confirmDefaults || this.confirmDefaults;
            if (repFile) {
              fd.append('report_file', repFile);
              if (econFile) fd.append('economics_file', econFile);
              if (msgObj?.inspectionCard?.needs_column_mapping_confirmation && msgObj.editableMapping) {
                const cleanMap = {};
                for (const [k, v] of Object.entries(msgObj.editableMapping)) {
                  if (v && String(v).trim()) cleanMap[k] = String(v).trim();
                }
                fd.append('column_mapping', JSON.stringify(cleanMap));
              }
              fd.append('default_price', String(defaults.price));
              fd.append('default_margin_pct', String(defaults.marginPct));
              fd.append('default_inventory_units', String(defaults.inventoryUnits));
              fd.append('default_daily_budget', String(defaults.dailyBudget));
            } else {
              fd.append('use_bundled_examples', 'true');
            }
            const resp = await this.apiFetch('/v1/ingest/confirm-and-run', { method: 'POST', body: fd });
            const data = await parseJsonResponse(resp, 'Confirm and run failed');

            if (msgObj) msgObj.confirmed = true;
            this.snapshotId = data.snapshot.snapshot_id;
            this.campaignNamesMap = data.snapshot.campaign_names || {};
            const cKeys = Object.keys(this.campaignNamesMap);
            if (cKeys.length) this.selectedCampaignId = cKeys[0];
            this.diffReport = data.dry_run;
            this.activeRunId = data.dry_run.candidate_run_id;
            await Promise.all([this.loadDecisions(data.dry_run.candidate_run_id), this.refreshLists()]);

            this.pushChat({
              role: 'assistant',
              metaLabel: 'confirm-and-run (v1 vs v2 replay)',
              text: `### Snapshot Sealed & Replay Complete\n- **Snapshot ID:** \`${data.snapshot.snapshot_id}\` (**${data.snapshot.entity_count}** entities)\n- **Policy Comparison:** \`v1\` vs \`v2\` observational replay finished with **${data.dry_run.changed_decision_count}** changed decisions out of **${data.dry_run.decision_count}**.\n- Click any divergence row below to inspect its exact Beta-Binomial posterior and guardrail trace.`,
              replayCard: data.dry_run,
            });
          } catch (e) {
            if (msgObj) msgObj.confirmError = e.message;
            this.statusError = true;
            this.statusBanner = e.message;
          } finally {
            this.busy = false;
          }
        },

        async loadBundledExamples() {
          this.busy = true;
          this.statusError = false;
          this.workspaceView = 'chat';
          try {
            const resp = await this.apiFetch('/v1/ingest/confirm-and-run', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ use_bundled_examples: true, snapshot_name: 'examples-34d', replace: true }),
            });
            const data = await parseJsonResponse(resp, 'Failed loading bundled examples');
            this.snapshotId = data.snapshot.snapshot_id;
            this.campaignNamesMap = data.snapshot.campaign_names || {};
            const cKeys = Object.keys(this.campaignNamesMap);
            if (cKeys.length) this.selectedCampaignId = cKeys[0];
            this.diffReport = data.dry_run;
            this.activeRunId = data.dry_run.candidate_run_id;
            await Promise.all([this.loadDecisions(data.dry_run.candidate_run_id), this.refreshLists()]);
            this.pushChat({
              role: 'assistant',
              metaLabel: 'bundled-examples + v1/v2 replay',
              text: `### Bundled Sample Report Loaded\n- Sealed **${data.snapshot.entity_count} entities** from \`examples/\` and completed \`v1\` vs \`v2\` observational replay (**${data.dry_run.changed_decision_count}** bid changes).\n- You can now ask Clara about profitability, spend spikes, or click any row below to audit.`,
              replayCard: data.dry_run,
            });
          } catch (e) {
            this.statusError = true;
            this.statusBanner = e.message;
          } finally {
            this.busy = false;
          }
        },

        async loadSyntheticDemo() {
          this.busy = true;
          this.statusError = false;
          try {
            const resp = await this.apiFetch('/v1/ingest/demo', { method: 'POST' });
            const data = await parseJsonResponse(resp, 'Failed seeding demo');
            this.snapshotId = data.snapshot_id;
            this.diffReport = null;
            this.activeRunId = '';
            this.decisions = [];
            await this.refreshLists();
            this.refreshSnapshotStats();
            this.statusBanner = `Seeded deterministic demo snapshot (${data.entity_count} entities).`;
          } catch (e) {
            this.statusError = true;
            this.statusBanner = e.message;
          } finally {
            this.busy = false;
          }
        },

        async runComparison() {
          if (!this.snapshotId) return;
          this.busy = true;
          this.statusError = false;
          try {
            const resp = await this.apiFetch('/v1/dry-run', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ baseline_policy_version: 'v1', candidate_policy_version: 'v2', snapshot_id: this.snapshotId, random_seed: 42 }),
            });
            const data = await parseJsonResponse(resp, 'Replay failed');
            this.diffReport = data;
            this.activeRunId = data.candidate_run_id;
            await Promise.all([this.loadDecisions(data.candidate_run_id), this.refreshLists()]);
          } catch (e) {
            this.statusError = true;
            this.statusBanner = e.message;
          } finally {
            this.busy = false;
          }
        },

        async executeSingleHourRun() {
          if (!this.snapshotId) return;
          const snap = this.snapshotsList.find(s => s.snapshot_id === this.snapshotId);
          const hourIso = snap?.eval_start_ts || '2026-06-01T00:00:00Z';
          this.busy = true;
          this.statusError = false;
          try {
            const resp = await this.apiFetch('/v1/bidding/run', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ decision_hour: hourIso, policy_version: 'v2', snapshot_id: this.snapshotId, random_seed: 42 }),
            });
            const data = await parseJsonResponse(resp, 'Bidding run failed');
            this.activeRunId = data.run_id;
            await Promise.all([this.loadDecisions(data.run_id), this.refreshLists()]);
          } catch (e) {
            this.statusError = true;
            this.statusBanner = e.message;
          } finally {
            this.busy = false;
          }
        },

        async loadDecisions(runId) {
          if (!runId) return;
          const params = new URLSearchParams({ limit: '500' });
          if (this.reasonFilter) params.set('primary_reason', this.reasonFilter);
          if (this.termFilter.trim()) params.set('search_term', this.termFilter.trim());
          const resp = await this.apiFetch(`/v1/runs/${runId}/decisions?${params.toString()}`);
          if (resp.ok) {
            const body = await parseJsonResponse(resp, 'Failed loading bid decisions');
            this.decisions = body.items || [];
          }
        },

        async loadCampaignAnalytics() {
          if (!this.selectedCampaignId) return;
          this.busy = true;
          this.statusError = false;
          try {
            const snap = this.snapshotsList.find(s => s.snapshot_id === this.snapshotId);
            const q = new URLSearchParams({ campaign_id: this.selectedCampaignId });
            if (this.snapshotId) q.set('snapshot_id', this.snapshotId);
            const win = boundedSnapshotWindow(snap, this.diffReport);
            if (win) {
              q.set('start_ts', win.startTs);
              q.set('end_ts', win.endTs);
            }
            const [pRes, aRes] = await Promise.all([
              this.apiFetch(`/v1/metrics/profitability?${q.toString()}`),
              this.apiFetch(`/v1/metrics/anomalies?${q.toString()}`),
            ]);
            try {
              this.profitabilityResult = await parseJsonResponse(pRes, 'Profitability query failed');
            } catch (err) {
              this.statusError = true;
              this.statusBanner = err.message;
            }
            try {
              this.anomalyResult = await parseJsonResponse(aRes, 'Anomaly query failed');
            } catch (err) {
              if (!this.statusBanner) {
                this.statusError = true;
                this.statusBanner = err.message;
              }
            }
          } catch (e) {
            this.statusError = true;
            this.statusBanner = e.message;
          } finally {
            this.busy = false;
          }
        },

        async inspectDecisionFromDiff(diffRow, runId) {
          const match = this.decisions.find(d => d.campaign_id === diffRow.campaign_id && d.search_term === diffRow.search_term && d.decision_hour === diffRow.decision_hour);
          if (match) {
            this.selectedDecision = match;
            return;
          }
          try {
            const params = new URLSearchParams({
              campaign_id: diffRow.campaign_id,
              search_term: diffRow.search_term,
              limit: '500',
            });
            if (diffRow.decision_hour) {
              params.set('decision_hour', diffRow.decision_hour);
            }
            const resp = await this.apiFetch(`/v1/runs/${runId}/decisions?${params.toString()}`);
            const body = await parseJsonResponse(resp, 'Failed loading bid decision');
            const found = (body.items || []).find(
              d => d.campaign_id === diffRow.campaign_id && d.search_term === diffRow.search_term && d.decision_hour === diffRow.decision_hour
            );
            if (found) {
              this.selectedDecision = found;
              return;
            }
          } catch {}
          await this.loadDecisions(runId);
          this.workspaceView = 'bids';
        },

        async loadCalibration() {
          if (!this.snapshotId) return;
          this.busy = true;
          this.statusError = false;
          try {
            const q = new URLSearchParams({ snapshot_id: this.snapshotId, split_ratio: '0.7' });
            const res = await this.apiFetch(`/v1/metrics/calibration?${q.toString()}`);
            this.calibrationReport = await parseJsonResponse(res, 'Calibration failed');
          } catch (e) {
            this.statusError = true;
            this.statusBanner = e.message;
          } finally {
            this.busy = false;
          }
        },

        async sendStarter(kind) {
          let extra = {};
          if (kind === 'calibration') {
            this.agentPrompt = 'Prove your CVR estimates actually beat raw orders/clicks on out-of-sample holdout data';
          } else if (kind === 'explain_top_cut') {
            this.agentPrompt = 'Explain the top bid change and guardrail stage trace';
            const topDiv = this.diffReport?.top_divergences?.[0];
            const row = topDiv || this.decisions?.[0];
            if (row) {
              extra = {
                sku_id: row.sku_id,
                search_term: row.search_term,
                decision_hour: row.decision_hour,
                campaign_id: row.campaign_id,
                run_id: (topDiv ? this.diffReport?.candidate_run_id : this.activeRunId) || null,
              };
            }
          } else if (kind === 'anomalies') {
            this.agentPrompt = 'Why did spend spike on this campaign and what audit reasons were active?';
          } else if (kind === 'ambiguous') {
            this.agentPrompt = 'Explain why bid changed without campaign scope';
            const row = this.decisions?.[0] || this.diffReport?.top_divergences?.[0];
            if (!row) {
              this.statusError = true;
              this.statusBanner = 'Load or run a report first so a real SKU, search term, and decision hour are available to test ambiguity.';
              return;
            }
            extra = { campaign_id: null, sku_id: row.sku_id, search_term: row.search_term, decision_hour: row.decision_hour, run_id: null };
          }
          await this.submitChatTurn(extra);
        },

        async submitChatTurn(overrideCtx = {}) {
          const q = (this.agentPrompt || '').trim();
          if (!q) return;
          this.agentPrompt = '';
          this.workspaceView = 'chat';
          this.pushChat({ role: 'user', text: q });
          this.busy = true;
          this.statusError = false;

          try {
            const snap = this.snapshotsList.find(s => s.snapshot_id === this.snapshotId);
            const win = boundedSnapshotWindow(snap, this.diffReport);
            const payload = {
              question: q,
              snapshot_id: this.snapshotId || null,
              campaign_id: overrideCtx.hasOwnProperty('campaign_id') ? overrideCtx.campaign_id : (this.selectedCampaignId || null),
              sku_id: overrideCtx.sku_id || null,
              search_term: overrideCtx.search_term || null,
              decision_hour: overrideCtx.decision_hour || null,
              start_ts: overrideCtx.start_ts || (win ? win.startTs : null),
              end_ts: overrideCtx.end_ts || (win ? win.endTs : null),
              baseline_run_id: this.diffReport?.baseline_run_id || null,
              candidate_run_id: this.diffReport?.candidate_run_id || null,
              run_id: overrideCtx.hasOwnProperty('run_id') ? overrideCtx.run_id : (this.activeRunId || null),
            };
            const headers = {
              'Content-Type': 'application/json',
              'X-LLM-Provider': this.session.provider,
              'X-LLM-Model': this.session.model,
            };
            if (this.session.apiKey) {
              headers['X-LLM-API-Key'] = this.session.apiKey;
            }
            const resp = await this.apiFetch('/v1/agent/ask', {
              method: 'POST',
              headers,
              body: JSON.stringify(payload),
            });
            const data = await parseJsonResponse(resp, 'Agent request failed');
            this.pushChat({
              role: 'assistant',
              metaLabel: `${data.provider}${data.model ? ' / ' + data.model : ''} (${data.execution_mode})`,
              text: data.answer,
              toolTraces: data.tool_traces || [],
              citedDollars: data.cited_currency_amounts || [],
              citedReasons: data.cited_reason_codes || [],
              limitationFlags: data.refusal_or_limitation_flags || [],
              groundingGateTriggered: Boolean(data.grounding_gate_triggered),
            });
          } catch (e) {
            this.statusError = true;
            this.statusBanner = e.message;
          } finally {
            this.busy = false;
          }
        },
      };
    }
