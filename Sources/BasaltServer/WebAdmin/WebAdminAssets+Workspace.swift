import Foundation

extension WebAdminAssets {
    static let workspaceHTML = #"""
  <nav class="workspace" aria-labelledby="workspace-title">
    <strong id="workspace-title" data-i18n="workspace.title">Workspace</strong>
    <div class="workspace-options">
      <button type="button" data-mode="simple" data-i18n="workspace.simple" aria-pressed="true">Simple</button>
      <button type="button" data-mode="advanced" data-i18n="workspace.advanced" aria-pressed="false">Advanced</button>
      <button type="button" data-mode="pro" data-i18n="workspace.pro" aria-pressed="false">Pro</button>
      <button type="button" data-mode="labs" data-i18n="workspace.labs" aria-pressed="false">Labs</button>
    </div>
  </nav>
  \#(simpleHTML)
  <section class="quest-map" aria-labelledby="quest-title">
    <h2 id="quest-title" data-i18n="workspace.preview">Labs · Coming soon</h2>
    <ol>
      <li><h3 data-i18n="workspace.forge">Grandmaster’s Forge</h3><p data-i18n="workspace.forgeDetail">Train chess and draughts adapters, combine them and test them in the arena.</p></li>
      <li><h3 data-i18n="workspace.compression">Compression Alchemy</h3><p data-i18n="workspace.compressionDetail">Compare size and quality at 8, 4, 3 and 2 bits.</p></li>
      <li><h3 data-i18n="workspace.shield">Surgeon and Shield</h3><p data-i18n="workspace.shieldDetail">Inspect an attention head and check the effect of a repair.</p></li>
    </ol>
  </section>
"""#

    static let workspaceJS = #"""
(function () {
  "use strict";
  const key = "basalt.admin.workspace.v1";
  const choices = Array.from(document.querySelectorAll(".workspace [data-mode]"));
  if (!choices.length) return;
  function select(value, save) {
    const choice = choices.find(item => item.dataset.mode === value) || choices[0];
    const changed = document.documentElement.dataset.workspace !== choice.dataset.mode;
    document.documentElement.dataset.workspace = choice.dataset.mode;
    if (changed) document.dispatchEvent?.(new Event("basalt-workspace-change"));
    choices.forEach(item => item.setAttribute("aria-pressed", String(item === choice)));
    if (save) {
      choice.focus();
      try { localStorage.setItem(key, choice.dataset.mode); } catch {}
    }
  }
  let saved;
  try { saved = localStorage.getItem(key); } catch {}
  select(saved, false);
  choices.forEach((item, index) => {
    const digit = String(index + 1);
    item.setAttribute("aria-keyshortcuts", "Meta+" + digit + " Control+Alt+" + digit);
    item.addEventListener("click", () => select(item.dataset.mode, true));
  });
  document.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.isComposing || event.shiftKey || event.repeat) return;
    if (event.getModifierState?.("AltGraph")) return;
    const command = event.metaKey && !event.ctrlKey && !event.altKey;
    const alternate = !event.metaKey && event.ctrlKey && event.altKey;
    if (!(command || alternate) || !/^Digit[1-4]$/.test(event.code)) return;
    const choice = choices[Number(event.code.slice(-1)) - 1];
    if (!choice) return;
    event.preventDefault();
    select(choice.dataset.mode, true);
  });
  window.addEventListener("storage", event => {
    if (event.key === key || event.key === null) select(event.newValue, false);
  });
})();
"""#

    static let workspaceCSS = #"""
.workspace, .workspace-options { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }
.workspace { justify-content: center; padding: 14px; gap: 14px; }
.workspace-options { border: 1px solid var(--border-subtle); padding: 4px; background: var(--bg-surface); border-radius: 16px; }
.workspace button {
  background: transparent; color: var(--text-primary); padding: 9px 14px; border-radius: 12px;
  border: none; font: inherit; font-weight: 600; cursor: pointer;
}
.workspace button:hover { background: var(--bg-elevated); }
.workspace button[aria-pressed="true"] { background: var(--text-primary); color: var(--bg-primary); }
.workspace button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.quest-map { max-width: 720px; margin: 0 auto; padding: 0 20px; }
.quest-map ol { margin: 0; padding: 0; list-style-position: inside; }
.quest-map li { padding: 20px; border: 1px solid var(--border-subtle); background: var(--bg-surface); border-radius: 18px; margin-bottom: 12px; }
.quest-map h3 { display: inline; }
.quest-map p { margin: 8px 0 0; color: var(--text-muted); }
html:not([data-workspace="labs"]) .quest-map,
html[data-workspace="labs"] :is(main, .nav-links, #chat-model-select, #chat-export-md, #chat-export-json, #layout-reset),
html:not([data-workspace="pro"]) :is(#wired-limit-banner, #kernel-badge, .launch-row, .kv-list, .cache-controls, [data-widget-id="settings-editor"], [data-widget-id="prefill-live"], #toggle-mcp-label),
html:not([data-workspace="pro"]):not([data-workspace="advanced"]) :is([data-widget-id="benchmark-runner"], [data-widget-id="usage-heatmap"], .effort-control, #toggle-search-label, .resize-btn, #layout-reset, #chat-export-json) {
  display: none !important;
}
@media (max-width: 520px) {
  .workspace-options { display: grid; grid-template-columns: repeat(2, 1fr); width: 100%; }
  .workspace button { padding: 9px 6px; }
}
\#(simpleCSS)
"""#
}
