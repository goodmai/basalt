import Foundation

extension WebAdminAssets {
    public static let dashboardJS = #"""
\#(workspaceJS)
(function () {
  "use strict";

  const GRID_KEY = "basalt.admin.grid.v1";
  const THEME_KEY = "basalt.admin.theme.v1";
  const TOKEN_KEY = "basalt.admin.token.v1";
  const LOCALE_KEY = "basalt.admin.locale.v1";

  let authPaused = false;
  let activeRange = "365d";
  let activeScope = "global";
  let i18nCatalog = {};
  let localeRequest;
  let pollTimer = null;
  let accountVersion = 0;
  let benchmarkVersion = 0;
  let overviewVersion = 0, appliedOverviewVersion = 0;

\#(historyJS)
\#(studioJS)

  function bindCorpusSelector() {
    const out = document.getElementById("corpus-provenance-out"), status = document.getElementById("corpus-status");
    const commercial = document.getElementById("corpus-commercial-only"), sourceEl = document.getElementById("corpus-source-id");
    const weightEl = document.getElementById("corpus-source-weight"), splitEl = document.getElementById("corpus-split");
    const localEl = document.getElementById("corpus-local-path"), listEl = document.getElementById("corpus-sources-list");
    let corpusRequestGen = 0, corpusController = null, corpusSources = [];
    const show = (msg, data) => {
      if (status) status.textContent = msg;
      if (out) out.textContent = data === undefined ? "" : JSON.stringify(data, null, 2);
    };
    const renderSources = () => {
      if (!listEl) return;
      listEl.replaceChildren(...corpusSources.map((s, idx) => {
        const row = document.createElement("div"), btn = document.createElement("button");
        btn.type = "button"; btn.className = "btn btn-secondary"; btn.textContent = "Remove";
        btn.addEventListener("click", () => { corpusSources.splice(idx, 1); reset("edit"); renderSources(); });
        row.textContent = s.sourceID + " · " + s.weight + (s.split ? " · " + s.split : "") + (s.localPath ? " · " + s.localPath : "") + " ";
        row.appendChild(btn); return row;
      }));
    };
    const resetControls = () => {
      if (sourceEl) { sourceEl.replaceChildren(); sourceEl.value = ""; }
      if (weightEl) weightEl.value = "1";
      if (splitEl) splitEl.value = "train";
      if (localEl) localEl.value = "";
      if (commercial) commercial.checked = true;
    };
    const reset = (reason) => {
      corpusRequestGen++; corpusController?.abort(); corpusController = null;
      if (reason !== "edit") { corpusSources = []; resetControls(); renderSources(); }
      show(reason === "edit" ? "" : (reason || ""));
    };
    const readEntry = () => {
      const sourceID = (sourceEl?.value || "").trim(), opts = Array.from(sourceEl?.options || []), opt = opts.find(o => o.value === sourceID);
      if (!sourceID || (opts.length && (!opt || opt.disabled))) return null;
      const entry = { sourceID, weight: Number(weightEl?.value ?? 1) }, splitVal = (splitEl?.value || "").trim(), localPath = (localEl?.value || "").trim();
      if (splitVal) entry.split = splitVal; if (localPath) entry.localPath = localPath;
      return entry;
    };
    const mixBody = () => {
      const splitVal = (splitEl?.value || "").trim() || "train", sources = corpusSources.length ? corpusSources.map(s => Object.assign({}, s)) : [readEntry()].filter(Boolean);
      if (!sources.length) return null;
      return {
        sources,
        compliance: { commercialOnly: Boolean(commercial?.checked), perRecordRightsPolicy: commercial?.checked ? "failClosedCommercial" : "allowPermissiveResearch", optInAcknowledgements: [], swhidExclusions: [], redactPII: true },
        sampling: { split: splitVal, tokenizerID: "default", seed: 42, rowBudget: 512, tokenBudget: 262144, algorithm: { samplerID: "splitmix64-quota-v1", orderingRule: "source-id-asc-then-row-id-asc-seeded-shuffle" } }
      };
    };
    const run = async (path, opts, okMsg, onOk) => {
      corpusController?.abort();
      const controller = corpusController = new AbortController(), account = accountVersion, gen = ++corpusRequestGen;
      const isCurrent = () => account === accountVersion && gen === corpusRequestGen && !controller.signal.aborted;
      try {
        const resp = await apiFetch(path, Object.assign({ cache: "no-store", signal: controller.signal }, opts || {}));
        if (!isCurrent()) return;
        if (resp.status === 401 || resp.status === 403) { show("http_" + resp.status); return; }
        const data = await resp.json().catch(() => null);
        if (!isCurrent()) return;
        if (!resp.ok) { show("http_" + resp.status, data ?? {}); return; }
        show(okMsg, data ?? {});
        if (onOk && data) onOk(data);
      } catch { if (isCurrent()) show("request_failed"); }
      finally { if (corpusController === controller) corpusController = null; }
    };
    document.getElementById("corpus-add-btn")?.addEventListener("click", () => { const entry = readEntry(); if (!entry) { show("source_required"); return; } corpusSources.push(entry); reset("edit"); renderSources(); });
    [commercial, sourceEl, weightEl, splitEl, localEl].forEach(el => el?.addEventListener("change", () => reset("edit")));
    document.getElementById("corpus-load-btn")?.addEventListener("click", () => run("/api/v1/datasets/catalog?commercial_only=" + (commercial?.checked ? "true" : "false"), {}, "catalog_loaded", data => {
      if (!sourceEl || !Array.isArray(data.entries)) return;
      sourceEl.replaceChildren(...data.entries.map(e => { const opt = document.createElement("option"); opt.value = e.id; opt.textContent = e.available ? e.id : e.id + " (unavailable)"; opt.disabled = !e.available; return opt; }));
      sourceEl.value = data.entries.find(e => e.available)?.id || "";
    }));
    document.getElementById("corpus-validate-btn")?.addEventListener("click", () => { const mix = mixBody(); if (!mix) { show("source_required"); return; } run("/api/v1/datasets/mix/validate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(mix) }, "mix_validated"); });
    document.getElementById("corpus-inspect-btn")?.addEventListener("click", () => { const mix = mixBody(); if (!mix) { show("source_required"); return; } run("/api/v1/datasets/inspect", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mix, maxPreviewRows: 8 }) }, "mix_inspected"); });
    return { reset };
  }
  const corpusSelector = bindCorpusSelector();

  function authHeaders(extra) {
    const headers = Object.assign({}, extra || {});
    const token = sessionStorage.getItem(TOKEN_KEY) || "";
    if (token) {
      headers["Authorization"] = "Bearer " + token;
    }
    return headers;
  }
  function changeAccount(reason) {
    accountVersion++;
    localeRequest?.abort();
    localeRequest = null;
    sessionStorage.removeItem(TOKEN_KEY);
    document.getElementById("api-key-input").value = "";
    auditCatalog?.clearSession(reason);
    modelLibrary?.reset(reason);
    corpusSelector?.reset(reason);
    composeBlocks.reset(reason);
    studio.reset(reason);
    clearHistory(reason);
  }

  async function apiFetch(path, options) {
    const account = accountVersion;
    const owner = simple.key();
    const opts = Object.assign({}, options || {});
    opts.headers = authHeaders(opts.headers);
    const res = await fetch(path, opts);
    if (account === accountVersion && !opts.signal?.aborted && (res.status === 401 || res.status === 403)) {
      onAccessDenied(owner);
    }
    return res;
  }

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);
    localStorage.setItem(THEME_KEY, resolved);
  }

  function onAccessDenied(failedOwner) {
    if (failedOwner !== simple.key()) return;
    changeAccount("access");
    authPaused = true;
    simple.reset("access");
    document.getElementById("auth-banner")?.classList.remove("hidden");
  }

\#(simpleJS)
\#(composeBlocksJS)
\#(auditCatalogJS)
\#(modelFilterJS)
  function applyTranslations(locale) {
    const dict = i18nCatalog[locale] || i18nCatalog["en"] || {};
    document.documentElement.lang = locale;
    document.documentElement.dir = locale === "ar" ? "rtl" : "ltr";
    simple.render();
    document.querySelectorAll("[data-i18n]").forEach(function (el) {
      const key = el.getAttribute("data-i18n");
      if (key && dict[key]) { el.textContent = dict[key]; }
    });
    localStorage.setItem(LOCALE_KEY, locale);
    renderHistory();
    composeBlocks.render();
    studio.render();
    auditCatalog?.render();
    modelLibrary?.render();
  }

  async function loadI18n() {
    if (localeRequest) return;
    const account = accountVersion;
    const controller = localeRequest = new AbortController();
    try {
      const res = await apiFetch("/admin/assets/i18n.json", {signal: controller.signal, cache: "no-store"});
      if (!res.ok || account !== accountVersion) return;
      const data = await res.json();
      if (account !== accountVersion || !data?.locales?.en) return;
      i18nCatalog = data.locales;
    } catch {
      return;
    } finally {
      if (localeRequest === controller) localeRequest = null;
    }
    const select = document.getElementById("locale-select");
    if (select) {
      select.textContent = "";
      Object.keys(i18nCatalog).sort().forEach(function (code) {
        const opt = document.createElement("option");
        opt.value = code;
        opt.textContent = code.toUpperCase();
        select.appendChild(opt);
      });
      const saved = localStorage.getItem(LOCALE_KEY) || "en";
      select.value = i18nCatalog[saved] ? saved : "en";
      applyTranslations(select.value);
    }
  }

  function saveGridLayout() {
    const board = document.getElementById("gridstack-board");
    if (!board) { return; }
    const items = Array.from(board.querySelectorAll(".grid-card")).map(function (card) {
      return {
        id: card.getAttribute("data-widget-id"),
        span: card.classList.contains("span-2") ? 2 : 1
      };
    });
    localStorage.setItem(GRID_KEY, JSON.stringify(items));
  }

  function restoreGridLayout() {
    const board = document.getElementById("gridstack-board");
    const raw = localStorage.getItem(GRID_KEY);
    if (!board || !raw) { return; }
    try {
      const items = JSON.parse(raw);
      if (!Array.isArray(items)) { return; }
      items.forEach(function (item) {
        const card = board.querySelector('[data-widget-id="' + item.id + '"]');
        if (!card) { return; }
        card.classList.toggle("span-2", item.span === 2);
        const btn = card.querySelector(".resize-btn");
        if (btn) { btn.textContent = item.span === 2 ? "2x" : "1x"; }
        board.appendChild(card);
      });
    } catch (_) {}
  }

  function initGridstack() {
    const board = document.getElementById("gridstack-board");
    if (!board) { return; }
    restoreGridLayout();
    let dragged = null;
    board.querySelectorAll(".grid-card").forEach(function (card) {
      card.addEventListener("dragstart", function () {
        dragged = card;
        card.classList.add("dragging");
      });
      card.addEventListener("dragend", function () {
        card.classList.remove("dragging");
        dragged = null;
        saveGridLayout();
      });
      card.addEventListener("dragover", function (ev) {
        ev.preventDefault();
        if (!dragged || dragged === card) { return; }
        const rect = card.getBoundingClientRect();
        const after = ev.clientY > rect.top + rect.height / 2;
        if (after) { board.insertBefore(dragged, card.nextSibling); }
        else { board.insertBefore(dragged, card); }
      });
      const resizeBtn = card.querySelector(".resize-btn");
      if (resizeBtn) {
        resizeBtn.addEventListener("click", function () {
          const wide = card.classList.toggle("span-2");
          resizeBtn.textContent = wide ? "2x" : "1x";
          saveGridLayout();
        });
      }
    });
    const resetBtn = document.getElementById("layout-reset");
    if (resetBtn) {
      resetBtn.addEventListener("click", function () {
        localStorage.removeItem(GRID_KEY);
        window.location.reload();
      });
    }
  }

  function renderPrefills(list) {
    const container = document.getElementById("prefill-list");
    if (!container) { return; }
    container.textContent = "";
    if (!list || list.length === 0) {
      const p = document.createElement("p");
      p.className = "hint";
      p.textContent = "No active prefill requests.";
      container.appendChild(p);
      return;
    }
    list.forEach(function (item) {
      const wrap = document.createElement("div");
      wrap.className = "prefill-item";
      const meta = document.createElement("div");
      meta.className = "prefill-meta mono";
      meta.textContent = item.id + " | " + item.percent + "% | " + item.processed_tokens + "/" + item.prompt_tokens + " tok | " + item.tokens_per_second.toFixed(1) + " tok/s | ETA " + item.eta_seconds.toFixed(1) + "s";
      const track = document.createElement("div");
      track.className = "progress-track";
      const fill = document.createElement("div");
      fill.className = "progress-fill";
      fill.style.width = Math.min(100, Math.max(0, item.percent)) + "%";
      track.appendChild(fill);
      wrap.appendChild(meta);
      wrap.appendChild(track);
      container.appendChild(wrap);
    });
  }

  function hydrateSettingsForm(s, rev) {
    activeScope = s.scope || "global";
    document.querySelectorAll("#scope-pills .pill").forEach(function (p) {
      p.classList.toggle("active", p.getAttribute("data-scope") === activeScope);
    });
    const setVal = function (id, val) {
      const el = document.getElementById(id);
      if (el && document.activeElement !== el) { el.value = String(val); }
    };
    const setCheck = function (id, val) {
      const el = document.getElementById(id);
      if (el) { el.checked = Boolean(val); }
    };
    setVal("set-profile", s.active_profile);
    setVal("set-expose", s.expose_as_model || "");
    setVal("set-ttl", s.default_model_ttl_seconds);
    setCheck("set-fused", s.prefer_fused_kernels);
    setVal("set-kv-bits", s.kv_quant_bits);
    setVal("set-hot-ram", s.hot_ram_limit_mb);
    setVal("set-cold-ssd", s.cold_ssd_limit_mb);
    setVal("set-max-tokens", s.max_tokens);
    setVal("set-thinking-budget", s.thinking_budget);
    setVal("set-tool-limit", s.limit_tool_result_tokens);
    setVal("set-reasoning-effort", s.reasoning_effort);
    setCheck("set-adaptive-think", s.adaptive_thinking_budget);
    setCheck("set-web-search", s.enable_web_search);
    setCheck("set-mcp-tools", s.enable_mcp_tools);
    const status = document.getElementById("settings-status");
    if (status) { status.textContent = "Revision " + String(rev); }
  }

  async function refreshOverview() {
    if (authPaused || document.visibilityState === "hidden" || document.documentElement.dataset.workspace === "labs") { return; }
    const request = ++overviewVersion, account = accountVersion, owner = simple.key();
    const res = await apiFetch("/admin/api/overview");
    if (!res.ok) { return; }
    const data = await res.json();
    if (request <= appliedOverviewVersion || account !== accountVersion || owner !== simple.key()) return;
    appliedOverviewVersion = request;
    auditCatalog?.observe(data);
    document.getElementById("stat-total-tokens").textContent = String(data.total_tokens);
    document.getElementById("stat-cached-tokens").textContent = String(data.cached_tokens);
    document.getElementById("stat-cache-eff").textContent = data.cache_efficiency_pct.toFixed(1) + "%";
    document.getElementById("stat-tps").textContent = data.tokens_per_second.toFixed(1);
    document.getElementById("active-model-id").textContent = data.current_model_id || "-";
    document.getElementById("active-model-badge").textContent = data.model_loaded ? (data.active_requests + " req") : "unloaded";
    document.getElementById("kernel-badge").textContent = data.native_kernel_status.status_badge;
    document.getElementById("uma-kernel-detail").textContent = data.native_kernel_status.metal_gpu_name + " (" + data.native_kernel_status.gpu_architecture + ")";

    const uma = data.uma;
    const pct = uma.ceiling_gib > 0 ? Math.min(100, Math.round((uma.used_gib / uma.ceiling_gib) * 100)) : 0;
    document.getElementById("uma-used-text").textContent = uma.used_gib.toFixed(2) + " GiB / " + uma.ceiling_gib.toFixed(2) + " GiB";
    document.getElementById("uma-pct-text").textContent = pct + "%";
    document.getElementById("uma-bar-fill").style.width = pct + "%";
    document.getElementById("uma-bar-wrap").setAttribute("aria-valuenow", String(pct));
    document.getElementById("uma-wired-val").textContent = uma.wired_limit_mb > 0 ? (uma.wired_limit_mb + " MiB") : "default";

    const wiredBanner = document.getElementById("wired-limit-banner");
    document.getElementById("wired-fix-cmd").textContent = uma.wired_limit_fix_command;
    if (wiredBanner) { wiredBanner.classList.toggle("hidden", !uma.wired_limit_capped); }

    renderPrefills(data.active_prefills);
    hydrateSettingsForm(data.settings, data.settings_revision);
  }

  async function refreshHeatmap() {
    if (authPaused || document.visibilityState === "hidden") { return; }
    const res = await apiFetch("/admin/api/heatmap?range=" + encodeURIComponent(activeRange));
    if (!res.ok) { return; }
    const data = await res.json();
    const grid = document.getElementById("heatmap-grid");
    if (grid) {
      grid.textContent = "";
      (data.days || []).forEach(function (d) {
        const cell = document.createElement("div");
        cell.className = "heat-cell lvl-" + String(d.intensity_level || 0);
        cell.title = d.date + ": " + (d.prompt_tokens + d.completion_tokens) + " tok (" + d.requests + " req)";
        grid.appendChild(cell);
      });
    }
    const hourly = document.getElementById("hourly-heatmap");
    if (hourly) {
      hourly.textContent = "";
      (data.hourly || []).forEach(function (h) {
        const cell = document.createElement("div");
        cell.className = "heat-cell lvl-" + String(h.intensity_level || 0);
        cell.title = "D" + h.weekday + " " + h.hour + ":00 - " + h.tokens + " tok";
        hourly.appendChild(cell);
      });
    }
  }

  function collectSettingsPayload() {
    const expose = document.getElementById("set-expose").value.trim();
    return {
      scope: activeScope,
      active_profile: document.getElementById("set-profile").value.trim(),
      reasoning_effort: document.getElementById("set-reasoning-effort").value,
      max_tokens: Number(document.getElementById("set-max-tokens").value),
      thinking_budget: Number(document.getElementById("set-thinking-budget").value),
      limit_tool_result_tokens: Number(document.getElementById("set-tool-limit").value),
      hot_ram_limit_mb: Number(document.getElementById("set-hot-ram").value),
      cold_ssd_limit_mb: Number(document.getElementById("set-cold-ssd").value),
      kv_quant_bits: Number(document.getElementById("set-kv-bits").value),
      prefer_fused_kernels: document.getElementById("set-fused").checked,
      adaptive_thinking_budget: document.getElementById("set-adaptive-think").checked,
      enable_web_search: document.getElementById("set-web-search").checked,
      enable_mcp_tools: document.getElementById("set-mcp-tools").checked,
      expose_as_model: expose.length > 0 ? expose : null,
      default_model_ttl_seconds: Number(document.getElementById("set-ttl").value),
      model_pins: [],
      theme: document.documentElement.getAttribute("data-theme") || "light",
      locale: document.getElementById("locale-select").value || "en"
    };
  }

  async function submitSettings(ev) {
    ev.preventDefault();
    const errBox = document.getElementById("settings-errors");
    const payload = collectSettingsPayload();
    if (payload.thinking_budget > payload.max_tokens) {
      errBox.textContent = "thinking_budget must not exceed max_tokens";
      errBox.classList.remove("hidden");
      return;
    }
    errBox.classList.add("hidden");
    const res = await apiFetch("/admin/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const body = await res.json();
    if (!res.ok) {
      const msgs = (body.field_errors || []).map(function (e) { return e.field + ": " + e.message; }).join("; ");
      errBox.textContent = msgs || body.error || "Validation failed";
      errBox.classList.remove("hidden");
      return;
    }
    hydrateSettingsForm(body.settings, body.revision);
  }

  async function runBenchmark(suite) {
    const account = accountVersion;
    const version = ++benchmarkVersion;
    const out = document.getElementById("benchmark-output");
    out.textContent = "Running " + suite + "...";
    try {
      const res = await apiFetch("/admin/api/benchmarks/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ suite: suite, max_tokens: 32, iterations: 1 })
      });
      if (account !== accountVersion || version !== benchmarkVersion) return;
      if (!res.ok) throw new Error();
      const data = await res.json();
      if (account !== accountVersion || version !== benchmarkVersion) return;
      showBenchmark(out, data);
      refreshHistory();
    } catch {
      if (account === accountVersion && version === benchmarkVersion) out.textContent = historyText("offline");
    }
  }

  function showBenchmark(out, data) {
    out.textContent = "";
    const table = document.createElement("table");
    table.className = "bench-table mono";
    const head = document.createElement("tr");
    ["suite", "model", "prefill", "decode", "latency", "cache"].forEach(function (key) {
      const th = document.createElement("th");
      th.textContent = historyText(key);
      head.appendChild(th);
    });
    table.appendChild(head);
    const row = document.createElement("tr");
    const name = data.execution?.runtime_model || historyText("unknown");
    const hits = data.execution?.measured_cache ? (data.prefix_hit_ratio * 100).toFixed(0) + "%" : "—";
    [data.suite, name, data.prefill_tps.toFixed(1), data.decode_tps.toFixed(1), data.ttft_ms.toFixed(1), hits].forEach(function (val) {
      const td = document.createElement("td");
      td.textContent = String(val);
      row.appendChild(td);
    });
    table.appendChild(row);
    out.append(table, document.createTextNode(historyText("rates")));
  }

  function wireControls() {
    const locale = document.getElementById("locale-select");
    locale.addEventListener("change", () => applyTranslations(locale.value));
    if (historyPanel) {
      historyPanel.addEventListener("toggle", refreshHistory);
      document.getElementById("history-refresh").addEventListener("click", refreshHistory);
      historySelectors.forEach(select => select.addEventListener("change", refreshHistory));
    }
    const origin = window.location.origin;
    const claudeCmd = document.getElementById("claude-launch-cmd");
    if (claudeCmd) { claudeCmd.textContent = "ANTHROPIC_BASE_URL=" + origin + " ANTHROPIC_AUTH_TOKEN=local claude"; }

    const copyText = function (id) {
      const el = document.getElementById(id);
      if (el && navigator.clipboard) { navigator.clipboard.writeText(el.textContent || ""); }
    };
    document.getElementById("copy-claude-cmd").addEventListener("click", function () { copyText("claude-launch-cmd"); });
    document.getElementById("copy-wired-fix").addEventListener("click", function () { copyText("wired-fix-cmd"); });

    document.getElementById("theme-toggle").addEventListener("click", function () {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "dark" ? "light" : "dark");
    });
    document.getElementById("api-key-save").addEventListener("click", function () {
      const val = document.getElementById("api-key-input").value.trim();
      changeAccount(val ? "" : "access");
      if (!val) {
        authPaused = true;
        return;
      }
      sessionStorage.setItem(TOKEN_KEY, val);
      authPaused = false;
      modelLibrary?.reauthorize();
      composeBlocks.reset();
      if (!i18nCatalog.en) loadI18n();
      refreshHistory();
      document.getElementById("auth-banner").classList.add("hidden");
      refreshOverview();
      refreshHeatmap();
    });

    document.querySelectorAll("#settings-tabs .tab").forEach(function (tab) {
      tab.addEventListener("click", function () {
        const target = tab.getAttribute("data-tab");
        document.querySelectorAll("#settings-tabs .tab").forEach(function (t) { t.classList.toggle("active", t === tab); });
        document.querySelectorAll("#settings-form .tab-pane").forEach(function (pane) {
          pane.classList.toggle("hidden", pane.getAttribute("data-pane") !== target);
        });
      });
    });

    document.querySelectorAll("#scope-pills .pill").forEach(function (pill) {
      pill.addEventListener("click", function () {
        activeScope = pill.getAttribute("data-scope") || "global";
        document.querySelectorAll("#scope-pills .pill").forEach(function (p) { p.classList.toggle("active", p === pill); });
      });
    });

    document.querySelectorAll("#heatmap-range-pills .pill").forEach(function (pill) {
      pill.addEventListener("click", function () {
        activeRange = pill.getAttribute("data-range") || "365d";
        document.querySelectorAll("#heatmap-range-pills .pill").forEach(function (p) { p.classList.toggle("active", p === pill); });
        refreshHeatmap();
      });
    });

    document.getElementById("hot-ram-slider").addEventListener("input", function (ev) {
      document.getElementById("hot-ram-val").textContent = ev.target.value;
      document.getElementById("set-hot-ram").value = ev.target.value;
    });
    document.getElementById("cold-ssd-slider").addEventListener("input", function (ev) {
      document.getElementById("cold-ssd-val").textContent = ev.target.value;
      document.getElementById("set-cold-ssd").value = ev.target.value;
    });
    document.getElementById("clear-hot-btn").addEventListener("click", function () {
      apiFetch("/admin/api/cache/clear", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tier: "hot" }) }).then(refreshOverview);
    });
    document.getElementById("clear-ssd-btn").addEventListener("click", function () {
      apiFetch("/admin/api/cache/clear", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tier: "cold" }) }).then(refreshOverview);
    });
    document.getElementById("snapshot-optimal").addEventListener("click", function () {
      document.getElementById("set-profile").value = "optimal";
      document.getElementById("set-kv-bits").value = "8";
      document.getElementById("set-fused").checked = true;
    });
    document.getElementById("snapshot-paste").addEventListener("click", function () {
      const pasted = window.prompt("Paste settings JSON recipe:");
      if (!pasted) { return; }
      try { hydrateSettingsForm(JSON.parse(pasted), "draft"); } catch (_) {}
    });
    document.getElementById("settings-form").addEventListener("submit", submitSettings);
    document.querySelectorAll(".bench-btn").forEach(function (btn) {
      btn.addEventListener("click", function () { runBenchmark(btn.getAttribute("data-suite") || "throughput"); });
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    applyTheme(localStorage.getItem(THEME_KEY) || "light");
    initGridstack();
    wireControls();
    studio.bind();
    loadI18n();
    refreshOverview();
    refreshHeatmap();
    pollTimer = window.setInterval(function () { refreshOverview(); }, 3000);
    document.addEventListener("visibilitychange", function () {
      if (document.visibilityState === "visible") { refreshOverview(); }
    });
  });
})();
"""#
}
