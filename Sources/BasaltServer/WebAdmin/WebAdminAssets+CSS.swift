import Foundation

extension WebAdminAssets {
    public static let stylesheetCSS = #"""
:root,
html[data-theme="light"] {
  --bg-primary: #F7F8FA;
  --bg-surface: #FFFFFF;
  --bg-elevated: #EEF1F6;
  --border-subtle: #D0D5DD;
  --text-primary: #171A21;
  --text-muted: #4A5264;
  --accent: #1849A9;
  --accent-contrast: #FFFFFF;
  --success: #067647;
  --warning: #B54708;
  --warning-bg: #FFFAEB;
  --danger: #B42318;
  --danger-bg: #FEF3F2;
  --info: #175CD3;
  --heat-0: #E4E7EC;
  --heat-1: #B2DDFF;
  --heat-2: #53B1FD;
  --heat-3: #1570EF;
  --heat-4: #1849A9;
}

html[data-theme="dark"] {
  --bg-primary: #11141B;
  --bg-surface: #181C26;
  --bg-elevated: #232938;
  --border-subtle: #343D52;
  --text-primary: #F2F4F8;
  --text-muted: #B5BECE;
  --accent: #84B6FF;
  --accent-contrast: #0D1320;
  --success: #6CE9A6;
  --warning: #FEC84B;
  --warning-bg: #2E2411;
  --danger: #FDA29B;
  --danger-bg: #2D1618;
  --info: #84CAFF;
  --heat-0: #232938;
  --heat-1: #193A6A;
  --heat-2: #1D56A8;
  --heat-3: #3B82F6;
  --heat-4: #84B6FF;
}

* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", system-ui, sans-serif;
  background: var(--bg-primary);
  color: var(--text-primary);
  line-height: 1.5;
  font-size: 14px;
}

.mono { font-family: "SF Mono", ui-monospace, Menlo, monospace; font-variant-numeric: tabular-nums; }
.hidden { display: none !important; }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0,0,0,0); }

.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 20px;
  background: var(--bg-surface);
  border-bottom: 1px solid var(--border-subtle);
}

.brand { display: flex; align-items: center; gap: 10px; }
.brand h1 { margin: 0; font-size: 16px; }
.subtitle { margin: 0; font-size: 12px; color: var(--text-muted); }
.brand-mark {
  display: inline-flex; align-items: center; justify-content: center;
  width: 30px; height: 30px; border-radius: 8px;
  background: var(--accent); color: var(--accent-contrast); font-weight: 700;
}

.nav-links, .toolbar-controls, .btn-row, .pill-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.nav-link {
  text-decoration: none; color: var(--text-muted); font-weight: 600;
  padding: 6px 10px; border-radius: 6px;
}
.nav-link.active, .nav-link:hover { color: var(--text-primary); background: var(--bg-elevated); }

.badge {
  display: inline-block; padding: 3px 8px; border-radius: 999px;
  font-size: 12px; font-weight: 600; background: var(--bg-elevated); color: var(--text-primary);
}
.badge-info { color: var(--info); border: 1px solid var(--border-subtle); }
.badge-neutral { color: var(--text-muted); }

.banner {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  margin: 12px 20px 0; padding: 10px 14px; border-radius: 8px; border: 1px solid var(--border-subtle);
}
.banner-warn { background: var(--warning-bg); color: var(--warning); }
.banner-danger { background: var(--danger-bg); color: var(--danger); }
.banner-body { display: flex; flex-direction: column; gap: 4px; }

.grid-board {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  padding: 16px 20px 32px;
}
@media (max-width: 960px) { .grid-board { grid-template-columns: minmax(0, 1fr); } }

.grid-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 12px;
  padding: 16px;
  display: flex; flex-direction: column; gap: 12px;
}
.grid-card.span-2 { grid-column: span 2; }
@media (max-width: 960px) { .grid-card.span-2 { grid-column: span 1; } }
.grid-card.dragging { opacity: 0.6; outline: 2px dashed var(--accent); }

.card-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
.card-head h2 { margin: 0; font-size: 15px; }

.hero-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
@media (max-width: 720px) { .hero-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); overflow-wrap: anywhere; } }
.metric-tile { background: var(--bg-elevated); border-radius: 8px; padding: 10px 12px; display: flex; flex-direction: column; gap: 4px; }
.metric-label { font-size: 11px; letter-spacing: 0.04em; color: var(--text-muted); font-weight: 600; }
.metric-value { font-size: 20px; }

.launch-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; background: var(--bg-elevated); padding: 8px 12px; border-radius: 8px; }
.code-inline { flex: 1; font-family: "SF Mono", ui-monospace, monospace; font-size: 12px; overflow-x: auto; }

.gauge-summary { display: flex; justify-content: space-between; font-size: 13px; }
.progress-track { width: 100%; height: 10px; border-radius: 999px; background: var(--bg-elevated); overflow: hidden; }
.progress-fill { height: 100%; width: 0%; background: var(--accent); transition: width 0.2s ease; }

.kv-list { display: grid; grid-template-columns: auto 1fr; gap: 6px 12px; margin: 0; }
.kv-list dt { color: var(--text-muted); }
.kv-list dd { margin: 0; text-align: right; }

.prefill-list { display: flex; flex-direction: column; gap: 8px; }
.prefill-item { background: var(--bg-elevated); padding: 8px 10px; border-radius: 8px; display: flex; flex-direction: column; gap: 4px; }
.prefill-meta { display: flex; justify-content: space-between; font-size: 12px; color: var(--text-muted); }

.heatmap-grid {
  display: grid;
  grid-template-columns: repeat(53, minmax(6px, 1fr));
  grid-auto-rows: 11px;
  gap: 3px;
  overflow-x: auto;
  padding-bottom: 4px;
}
.heat-cell { border-radius: 2px; background: var(--heat-0); }
.heat-cell.lvl-1 { background: var(--heat-1); }
.heat-cell.lvl-2 { background: var(--heat-2); }
.heat-cell.lvl-3 { background: var(--heat-3); }
.heat-cell.lvl-4 { background: var(--heat-4); }

.hourly-heatmap {
  display: grid;
  grid-template-columns: repeat(24, minmax(8px, 1fr));
  grid-auto-rows: 10px;
  gap: 2px;
}

.tab-bar { display: flex; gap: 4px; border-bottom: 1px solid var(--border-subtle); flex-wrap: wrap; }
.tab, .pill, .btn, .btn-icon {
  cursor: pointer; font: inherit; border-radius: 6px; padding: 6px 12px;
  border: 1px solid var(--border-subtle); background: var(--bg-surface); color: var(--text-primary);
}
.tab { border-bottom-left-radius: 0; border-bottom-right-radius: 0; border-bottom: none; }
.tab.active, .pill.active { background: var(--accent); color: var(--accent-contrast); border-color: var(--accent); }
.btn-primary { background: var(--accent); color: var(--accent-contrast); border-color: var(--accent); font-weight: 600; }
.btn-danger { background: var(--danger); color: #FFFFFF; border-color: var(--danger); font-weight: 600; }
.btn-secondary { background: var(--bg-elevated); }
.btn:focus-visible, .tab:focus-visible, .pill:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible {
  outline: 2px solid var(--accent); outline-offset: 2px;
}

.field, .slider-label { display: flex; flex-direction: column; gap: 4px; margin-bottom: 10px; }
.field input, .field select, .input-compact, textarea {
  padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border-subtle);
  background: var(--bg-primary); color: var(--text-primary); font: inherit;
}
.field-check { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }
.form-footer { display: flex; align-items: center; justify-content: space-between; margin-top: 12px; }
.error-box { background: var(--danger-bg); color: var(--danger); padding: 8px 12px; border-radius: 6px; font-size: 13px; }
.hint { font-size: 12px; color: var(--text-muted); margin: 0; }

.bench-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.bench-table th, .bench-table td { padding: 6px 8px; border-bottom: 1px solid var(--border-subtle); text-align: left; }

.chat-shell { max-width: 960px; margin: 16px auto; padding: 0 16px 24px; display: flex; flex-direction: column; gap: 14px; }
.chat-transcript {
  min-height: 420px; max-height: 62vh; overflow-y: auto;
  background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: 12px;
  padding: 16px; display: flex; flex-direction: column; gap: 12px;
}
.msg { padding: 10px 14px; border-radius: 10px; max-width: 88%; }
.msg-user { align-self: flex-end; background: var(--accent); color: var(--accent-contrast); }
.msg-assistant { align-self: flex-start; background: var(--bg-elevated); color: var(--text-primary); }
.msg-reasoning { font-size: 12px; color: var(--text-muted); border-left: 3px solid var(--accent); padding-left: 8px; margin-bottom: 6px; }
.msg pre { background: var(--bg-primary); padding: 8px; border-radius: 6px; overflow-x: auto; }
.chat-composer { background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: 12px; padding: 12px; display: flex; flex-direction: column; gap: 10px; }
.composer-bar { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.composer-input-row { display: flex; gap: 10px; align-items: flex-end; }
.composer-input-row textarea { flex: 1; resize: vertical; }
.composer-actions { display: flex; flex-direction: column; gap: 6px; }
\#(workspaceCSS)
\#(historyCSS)
\#(studioCSS)
\#(composeBlocksCSS)
\#(modelFilterCSS)
\#(auditCatalogCSS)
"""#
}
