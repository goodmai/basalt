import Foundation

public enum WebAdminAssets {
    public static let dashboardHTML = #"""
<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Basalt Admin Cockpit</title>
  <link rel="stylesheet" href="/admin/assets/admin.css" />
</head>
<body>
  <header class="topbar" role="banner">
    <div class="brand">
      <span class="brand-mark" aria-hidden="true">B</span>
      <div>
        <h1 data-i18n="app.title">Basalt Admin Cockpit</h1>
        <p class="subtitle" data-i18n="app.subtitle">100% Offline Local Apple Silicon Serving</p>
      </div>
    </div>
    <nav class="nav-links" aria-label="Admin Navigation">
      <a class="nav-link active" id="dashboard-link" href="#gridstack-board" data-i18n="nav.dashboard">Dashboard</a>
      <a class="nav-link" id="studio-link" href="#studio" data-i18n="studio.title">Local training</a>
      <a class="nav-link" href="/admin/chat" data-i18n="nav.chat">Chat Playground</a>
      <span id="kernel-badge" class="badge badge-info" aria-live="polite">native-metal-fused</span>
    </nav>
    <div class="toolbar-controls">
      <label class="sr-only" for="locale-select">Language</label>
      <select id="locale-select" class="input-compact" aria-label="Language"><option value="en">EN</option></select>
      <button id="theme-toggle" class="btn btn-secondary" type="button" data-i18n="action.theme">Theme</button>
      <button id="layout-reset" class="btn btn-secondary" type="button" data-i18n="action.reset_layout">Reset Grid</button>
    </div>
  </header>
  \#(workspaceHTML)

  <section id="auth-banner" class="banner banner-warn hidden" role="alert">
    <span data-i18n="auth.required">API key required to poll admin endpoints.</span>
    <input id="api-key-input" type="password" class="input-compact" placeholder="Bearer token" aria-label="API Key" />
    <button id="api-key-save" class="btn btn-primary" type="button" data-i18n="action.connect">Connect</button>
  </section>

  <section id="wired-limit-banner" class="banner banner-danger hidden" role="alert">
    <div class="banner-body">
      <strong data-i18n="uma.wired_warning">macOS iogpu.wired_limit_mb caps GPU memory below physical RAM</strong>
      <code id="wired-fix-cmd">sudo sysctl iogpu.wired_limit_mb=0</code>
    </div>
    <button id="copy-wired-fix" class="btn btn-secondary" type="button" data-i18n="action.copy">Copy</button>
  </section>

  <main>
    \#(auditCatalogHTML)
    \#(studioHTML)
    \#(composeBlocksHTML)
    \#(modelFilterHTML)
    <section id="gridstack-board" class="grid-board" tabindex="-1" aria-label="Modular Dashboard Grid">
    <article class="grid-card span-2" data-widget-id="hero-stats" draggable="true">
      <div class="card-head">
        <h2 data-i18n="widget.serving_stats">Serving Stats</h2>
        <div class="card-actions">
          <button class="btn-icon resize-btn" type="button" aria-label="Toggle width">2x</button>
        </div>
      </div>
      <div class="hero-metrics">
        <div class="metric-tile">
          <span class="metric-label" data-i18n="stats.total_tokens">TOTAL TOKENS</span>
          <strong id="stat-total-tokens" class="metric-value mono">0</strong>
        </div>
        <div class="metric-tile">
          <span class="metric-label" data-i18n="stats.cached_tokens">CACHED TOKENS</span>
          <strong id="stat-cached-tokens" class="metric-value mono">0</strong>
        </div>
        <div class="metric-tile">
          <span class="metric-label" data-i18n="stats.cache_efficiency">CACHE EFFICIENCY %</span>
          <strong id="stat-cache-eff" class="metric-value mono">0.0%</strong>
        </div>
        <div class="metric-tile">
          <span class="metric-label" data-i18n="stats.decode_speed">DECODE TOK/S</span>
          <strong id="stat-tps" class="metric-value mono">0.0</strong>
        </div>
      </div>
      <div class="launch-row">
        <span class="metric-label" data-i18n="stats.claude_launch">Claude Code Launch</span>
        <code id="claude-launch-cmd" class="code-inline"></code>
        <button id="copy-claude-cmd" class="btn btn-secondary" type="button" data-i18n="action.copy">Copy</button>
      </div>
    </article>

    <article class="grid-card" data-widget-id="uma-gauge" draggable="true">
      <div class="card-head">
        <h2 data-i18n="widget.uma_memory">Unified Memory &amp; GPU</h2>
        <button class="btn-icon resize-btn" type="button" aria-label="Toggle width">1x</button>
      </div>
      <div class="gauge-summary mono">
        <span id="uma-used-text">0.00 GiB / 0.00 GiB</span>
        <span id="uma-pct-text">0%</span>
      </div>
      <div class="progress-track" role="progressbar" aria-label="Unified Memory Usage" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" id="uma-bar-wrap">
        <div id="uma-bar-fill" class="progress-fill"></div>
      </div>
      <dl class="kv-list">
        <dt data-i18n="uma.wired_limit">iogpu.wired_limit_mb</dt>
        <dd id="uma-wired-val" class="mono">default</dd>
        <dt data-i18n="uma.native_kernel">Native Kernel Status</dt>
        <dd id="uma-kernel-detail" class="mono">-</dd>
      </dl>
      <div class="cache-controls">
        <label class="slider-label">
          <span data-i18n="cache.hot_ram">Hot RAM (MB)</span>
          <input id="hot-ram-slider" type="range" min="0" max="65536" step="256" value="4096" />
          <span id="hot-ram-val" class="mono">4096</span>
        </label>
        <label class="slider-label">
          <span data-i18n="cache.cold_ssd">Cold SSD (MB)</span>
          <input id="cold-ssd-slider" type="range" min="0" max="262144" step="1024" value="16384" />
          <span id="cold-ssd-val" class="mono">16384</span>
        </label>
        <div class="btn-row">
          <button id="clear-hot-btn" class="btn btn-secondary" type="button" data-i18n="action.clear_hot">Clear Hot</button>
          <button id="clear-ssd-btn" class="btn btn-secondary" type="button" data-i18n="action.clear_ssd">Clear SSD</button>
        </div>
      </div>
    </article>

    <article class="grid-card" data-widget-id="prefill-live" draggable="true">
      <div class="card-head">
        <h2 data-i18n="widget.live_prefill">Active Models &amp; Live Prefill</h2>
        <button class="btn-icon resize-btn" type="button" aria-label="Toggle width">1x</button>
      </div>
      <div class="active-model-row">
        <strong id="active-model-id" class="mono">-</strong>
        <span id="active-model-badge" class="badge badge-neutral">idle</span>
      </div>
      <div id="prefill-list" class="prefill-list" aria-live="polite"></div>
    </article>

    <article class="grid-card span-2" data-widget-id="usage-heatmap" draggable="true">
      <div class="card-head">
        <h2 data-i18n="widget.usage_heatmap">Privacy-First 365-Day Usage Heatmap</h2>
        <div class="pill-group" id="heatmap-range-pills" role="group" aria-label="Heatmap Range">
          <button class="pill" data-range="today" type="button">Today</button>
          <button class="pill" data-range="yesterday" type="button">Yesterday</button>
          <button class="pill" data-range="7d" type="button">7d</button>
          <button class="pill" data-range="30d" type="button">30d</button>
          <button class="pill" data-range="90d" type="button">90d</button>
          <button class="pill active" data-range="365d" type="button">365d</button>
        </div>
      </div>
      <p class="hint" data-i18n="heatmap.privacy">Local aggregate counters only: zero prompts, zero responses, zero PII.</p>
      <div id="heatmap-grid" class="heatmap-grid" aria-label="365-day token activity"></div>
      <div id="hourly-heatmap" class="hourly-heatmap" aria-label="Hourly activity matrix"></div>
    </article>

    <article class="grid-card span-2" data-widget-id="settings-editor" draggable="true">
      <div class="card-head">
        <h2 data-i18n="widget.settings">Atomic Settings Editor</h2>
        <div class="pill-group" id="scope-pills" role="group" aria-label="Settings Scope">
          <button class="pill" data-scope="preset" type="button">Preset</button>
          <button class="pill active" data-scope="global" type="button">Global</button>
          <button class="pill" data-scope="model" type="button">Model</button>
        </div>
      </div>
      <div class="tab-bar" id="settings-tabs" role="tablist">
        <button class="tab active" data-tab="profiles" role="tab" type="button">Profiles</button>
        <button class="tab" data-tab="acceleration" role="tab" type="button">Acceleration</button>
        <button class="tab" data-tab="memory" role="tab" type="button">Memory Saving</button>
        <button class="tab" data-tab="advanced" role="tab" type="button">Advanced</button>
        <button class="tab" data-tab="experimental" role="tab" type="button">Experimental</button>
      </div>
      <form id="settings-form" novalidate>
        <div class="tab-pane" data-pane="profiles">
          <label class="field"><span>Active Profile</span><input id="set-profile" name="active_profile" type="text" value="balanced" /></label>
          <label class="field"><span>Expose As Model</span><input id="set-expose" name="expose_as_model" type="text" placeholder="optional-virtual-id" /></label>
          <label class="field"><span>Default Model TTL (s)</span><input id="set-ttl" name="default_model_ttl_seconds" type="number" min="0" max="604800" value="1800" /></label>
          <div class="btn-row">
            <button id="snapshot-optimal" class="btn btn-secondary" type="button">Snapshot: Optimal</button>
            <button id="snapshot-paste" class="btn btn-secondary" type="button">Paste Recipe JSON</button>
          </div>
        </div>
        <div class="tab-pane hidden" data-pane="acceleration">
          <label class="field-check"><input id="set-fused" name="prefer_fused_kernels" type="checkbox" checked /><span>Prefer Native Fused Metal Kernels</span></label>
          <label class="field"><span>KV Quant Bits</span>
            <select id="set-kv-bits" name="kv_quant_bits">
              <option value="4">4-bit</option>
              <option value="8" selected>8-bit</option>
              <option value="16">16-bit</option>
            </select>
          </label>
        </div>
        <div class="tab-pane hidden" data-pane="memory">
          <label class="field"><span>Hot RAM Limit (MB)</span><input id="set-hot-ram" name="hot_ram_limit_mb" type="number" min="0" max="4194304" value="4096" /></label>
          <label class="field"><span>Cold SSD Limit (MB)</span><input id="set-cold-ssd" name="cold_ssd_limit_mb" type="number" min="0" max="4194304" value="16384" /></label>
        </div>
        <div class="tab-pane hidden" data-pane="advanced">
          <label class="field"><span>Max Tokens</span><input id="set-max-tokens" name="max_tokens" type="number" min="1" max="1048576" value="8192" /></label>
          <label class="field"><span>Thinking Budget</span><input id="set-thinking-budget" name="thinking_budget" type="number" min="0" max="1048576" value="2048" /></label>
          <label class="field"><span>Limit Tool Result Tokens</span><input id="set-tool-limit" name="limit_tool_result_tokens" type="number" min="256" max="262144" value="16384" /></label>
          <label class="field"><span>Default Reasoning Effort</span>
            <select id="set-reasoning-effort" name="reasoning_effort">
              <option value="none">none</option>
              <option value="low">low</option>
              <option value="medium" selected>medium</option>
              <option value="high">high</option>
            </select>
          </label>
        </div>
        <div class="tab-pane hidden" data-pane="experimental">
          <label class="field-check"><input id="set-adaptive-think" name="adaptive_thinking_budget" type="checkbox" /><span>Adaptive Thinking Budget</span></label>
          <label class="field-check"><input id="set-web-search" name="enable_web_search" type="checkbox" /><span>Enable Web Search Toggle</span></label>
          <label class="field-check"><input id="set-mcp-tools" name="enable_mcp_tools" type="checkbox" checked /><span>Enable Local MCP Tools</span></label>
        </div>
        <div id="settings-errors" class="error-box hidden" role="alert"></div>
        <div class="form-footer">
          <span id="settings-status" class="hint" aria-live="polite">Revision 1</span>
          <button id="settings-apply" class="btn btn-primary" type="submit" data-i18n="action.apply">Validate &amp; Apply</button>
        </div>
      </form>
    </article>

    <article class="grid-card span-2" data-widget-id="benchmark-runner" draggable="true">
      <div class="card-head">
        <h2 data-i18n="widget.benchmarks">Offline Benchmark Runner</h2>
        <div class="btn-row">
          <button class="btn btn-primary bench-btn" data-suite="throughput" type="button">Throughput (PP/TG)</button>
          <button class="btn btn-secondary bench-btn" data-suite="long_context" type="button">Long Context (4K..128K)</button>
          <button class="btn btn-secondary bench-btn" data-suite="accuracy" type="button" data-i18n="history.responses">Response check</button>
        </div>
      </div>
      <div id="benchmark-output" class="bench-table-wrap" aria-live="polite"></div>
      \#(historyHTML)
    </article>
    </section>
  </main>

  <script src="/admin/assets/admin.js" defer></script>
</body>
</html>
"""#

    public static let chatHTML = #"""
<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Basalt Offline Chat Playground</title>
  <link rel="stylesheet" href="/admin/assets/admin.css" />
</head>
<body>
  <header class="topbar" role="banner">
    <div class="brand">
      <span class="brand-mark" aria-hidden="true">B</span>
      <div>
        <h1 data-i18n="chat.title">Basalt Chat Playground</h1>
        <p class="subtitle" data-i18n="chat.subtitle">Offline REST/SSE Client with Per-Message Reasoning Effort</p>
      </div>
    </div>
    <nav class="nav-links" aria-label="Admin Navigation">
      <a class="nav-link" href="/admin" data-i18n="nav.dashboard">Dashboard</a>
      <a class="nav-link active" href="/admin/chat" data-i18n="nav.chat">Chat Playground</a>
    </nav>
    <div class="toolbar-controls">
      <select id="chat-model-select" class="input-compact" aria-label="Model"></select>
      <button id="chat-export-md" class="btn btn-secondary" type="button" data-i18n="action.export_md">Export MD</button>
      <button id="chat-export-json" class="btn btn-secondary" type="button" data-i18n="action.export_json">Export JSON</button>
      <button id="theme-toggle" class="btn btn-secondary" type="button" data-i18n="action.theme">Theme</button>
    </div>
  </header>
  \#(workspaceHTML)

  <main class="chat-shell" role="main">
    <div id="simple-chat" role="status" aria-live="polite"></div>
    <div id="chat-error" role="alert"></div>
    <button id="chat-retry-assets" class="btn btn-secondary" type="button" data-i18n="simple.retryAssets" hidden>Reload translations and models</button>
    <section id="chat-transcript" class="chat-transcript" aria-live="polite" aria-label="Conversation Transcript"></section>

    <form id="chat-form" class="chat-composer" novalidate>
      <div class="composer-bar">
        <label class="effort-control">
          <span data-i18n="chat.reasoning_effort">Reasoning Effort</span>
          <select id="reasoning-effort-toggle" class="input-compact" aria-label="Per-Message Reasoning Effort">
            <option value="none">none</option>
            <option value="low">low</option>
            <option value="medium" selected>medium</option>
            <option value="high">high</option>
          </select>
        </label>
        <label class="field-check" id="toggle-search-label"><input id="toggle-web-search" type="checkbox" /><span>Web Search</span></label>
        <label class="field-check" id="toggle-mcp-label"><input id="toggle-mcp" type="checkbox" checked /><span>MCP Tools</span></label>
        <label class="btn btn-secondary upload-btn">
          <span data-i18n="chat.attach">Attach Image/Audio</span>
          <input id="media-upload" type="file" accept="image/*,audio/*" class="sr-only" />
        </label>
        <span id="attachment-pill" class="hint"></span>
        <button id="chat-remove" class="btn btn-secondary" type="button" data-i18n="simple.remove" hidden>Remove attachment</button>
      </div>
      <div class="composer-input-row">
        <textarea id="chat-input" rows="3" placeholder="Ask Basalt locally..." aria-label="Chat Prompt"></textarea>
        <div class="composer-actions">
          <button id="chat-send" class="btn btn-primary" type="submit" data-i18n="action.send">Send</button>
          <button id="chat-stop" class="btn btn-danger hidden" type="button" data-i18n="action.stop">Stop</button>
        </div>
      </div>
    </form>
  </main>

  <script src="/admin/assets/chat.js" defer></script>
</body>
</html>
"""#
}
