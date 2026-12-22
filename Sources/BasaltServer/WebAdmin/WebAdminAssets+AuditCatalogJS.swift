import BasaltCore
import Foundation

extension WebAdminAssets {
    static let auditCatalogReference: (length: Int, digest: String) = {
        guard let data = try? WebAdminController.encodedJSON(AuditCapabilityInventory.current) else { return (0, "") }
        return (data.count, CanonicalManifestDigest.sha256Hex(of: data))
    }()

    private static let auditCatalogFallback: String = {
        guard let data = try? JSONEncoder().encode(WebAdminI18n.auditCatalogEnglish) else { return "{}" }
        return String(decoding: data, as: UTF8.self)
    }()

    static let auditCatalogJS = #"""
  const auditCatalog = (() => {
    const node = id => document.getElementById("audit-catalog-" + id);
    const panel = node("panel"), picker = node("method"), button = node("load");
    if (!panel || !picker || !button) return null;
    const path = "/admin/api/audit/methods";
    const length = \#(auditCatalogReference.length), digest = "\#(auditCatalogReference.digest)";
    const fallback = \#(auditCatalogFallback);
    const text = id => i18nCatalog[document.documentElement.lang]?.["auditCatalog." + id] || fallback["auditCatalog." + id] || "";
    const pro = () => document.documentElement.dataset.workspace === "pro";
    function key() {
      try { return simple.key(); } catch { return ""; }
    }
    const visible = () => pro() && !panel.hidden && panel.open && document.visibilityState !== "hidden";
    const commands = {benchReport:"bench report", composePlan:"compose plan", composeBench:"compose bench"};
    let active, model, message = "";

    function current(op) {
      return op && op === active && visible() && !authPaused && !op.signal.aborted &&
        op.account === accountVersion && op.owner === key() && op.model === model;
    }

    function reset(reason = "") {
      active?.controller.abort();
      active = null;
      message = reason;
      if (document.activeElement === picker && visible()) button.focus();
      node("result").hidden = true;
      picker.replaceChildren();
      picker.value = "";
      node("contract").open = false;
      for (const id of ["inputs", "limits", "flags", "unavailable"]) node(id).textContent = "";
      node("status").textContent = text(reason);
      button.removeAttribute("aria-disabled");
    }

    function clearSession(reason) {
      model = undefined;
      reset(reason);
    }

    function observe(data) {
      const valid = typeof data?.version === "string" && data.version && typeof data.model_loaded === "boolean" &&
        (typeof data.current_model_id === "string" || (!data.model_loaded && data.current_model_id == null));
      const next = valid ? JSON.stringify([data.version, data.current_model_id, data.model_loaded, data.settings_revision]) : null;
      if (active && model === undefined && next && current(active)) active.model = next;
      else if (active && (!next || next !== model || !current(active))) reset("changed");
      model = next;
    }

    function flags(route) {
      const names = route.requiredFlagGroups.map(group => group.join("|"));
      return [commands[route.action], ...names, ...route.optionalFlags.map(flag => "[" + flag + "]")].join(" ");
    }

    function describe() {
      if (!current(active) || !active.data) return reset();
      const data = active.data, id = picker.value;
      const row = data.methods.find(item => item.id === id);
      node("contract").hidden = !row;
      if (!row) {
        node("inputs").textContent = text(data.unavailableMethods[id]);
        for (const id of ["limits", "flags", "unavailable"]) node(id).textContent = "";
        return;
      }
      const direct = !row.reportUnavailable;
      const inputs = direct
        ? row.reportInputKeySets.map(keys => keys.join(", ")).join(" " + text("alternative") + " ")
        : row.aggregateOnlyCounts.join(", ");
      node("inputs").textContent = [
        text(direct ? "keys" : "counts") + " · " + inputs,
        text(row.cliComposeRequiresAudit ? "required" : "optional")
      ].join("\n");
      const limits = [
        text("version") + " v" + data.schema + " · JSON v" + data.reportSchema + " · Compose v" + data.composeVersion,
        text("adapter") + " · " + data.composeAdapter + " · " + text("common") + " · " + data.commonAggregateKeys.join(", "),
        text("budget") + " " + data.minimumAggregateBudget + "…" + data.maximumAggregateBudget,
        "Compose · " + data.composePrerequisites.map(text).join(", "),
        text("revision") + " " + data.maxRootRevisionBytes
      ];
      if (direct) limits.push("bench report · " + data.reportPrerequisites.map(text).join(", "),
        text("maxBytes") + " " + data.maxEvidenceBytes + " · " + text("depth") + " " + data.maxJSONDepth);
      node("limits").textContent = [...limits, text("flags")].join("\n");
      const routes = data.offlineProfile.filter(route => route.execution === "offlineReconciliation" &&
        !route.unavailable && commands[route.action] && (direct || route.action !== "benchReport"));
      node("flags").textContent = routes.map(flags).join("\n");
      const blocked = data.offlineProfile.filter(route => route.unavailable);
      node("unavailable").textContent = [
        text("unavailable"),
        "local_offline_reconciler_unavailable",
        ...blocked.map(route => text(route.action) + " · " + text(route.unavailable))
      ].join("\n");
    }

    function render() {
      if (active && !current(active)) return reset();
      if (!active?.data) {
        node("status").textContent = text(message);
        return;
      }
      const data = active.data, selected = picker.value;
      const categories = new Map(data.methods.map(item => [item.id, text("category." + item.category)]));
      const ids = [...categories.keys(), ...Object.keys(data.unavailableMethods)].sort();
      const direct = data.methods.filter(row => !row.reportUnavailable).length;
      node("status").textContent = [
        text("total") + " " + ids.length, text("native") + " " + data.methods.length, text("direct") + " " + direct
      ].join(" · ");
      picker.replaceChildren();
      for (const id of ids) {
        const option = document.createElement("option");
        option.value = id;
        option.textContent = id + " · " + (categories.get(id) ?? text("unavailable"));
        picker.appendChild(option);
      }
      picker.value = ids.includes(selected) ? selected : ids[0];
      describe();
      node("result").hidden = false;
      button.removeAttribute("aria-disabled");
    }

    async function read(response, op) {
      if (response.status !== 200 || !response.ok ||
          response.headers.get("content-type")?.split(";")[0].trim().toLowerCase() !== "application/json" ||
          response.headers.get("cache-control") !== "no-store") throw new Error();
      const reader = response.body.getReader(), bytes = new Uint8Array(length);
      let offset = 0;
      try {
        for (;;) {
          const {value, done} = await reader.read();
          if (!current(op)) throw new Error();
          if (done) break;
          if (!value.byteLength || value.byteLength > length - offset) throw new Error();
          bytes.set(value, offset);
          offset += value.byteLength;
        }
      } finally {
        reader.releaseLock();
      }
      if (offset !== length) throw new Error();
      const hash = await window.crypto.subtle.digest("SHA-256", bytes);
      if (!current(op) || Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, "0")).join("") !== digest) {
        throw new Error();
      }
      const data = JSON.parse(new TextDecoder("utf-8", {fatal:true}).decode(bytes));
      if (data?.schema !== 1 || data.conformanceStatus !== "report-only" || !data.methods?.length ||
          data.allowsNetwork !== false || data.allowsFileWrites !== false) throw new Error();
      return data;
    }

    async function load() {
      if (!visible()) return reset();
      if (current(active) && !active.data) return;
      if (window.isSecureContext === false || !window.crypto?.subtle?.digest) return reset("secure");
      if (!length || !digest) return reset("failed");
      const owner = key();
      if (!owner.trim() || authPaused) {
        document.getElementById("auth-banner")?.classList.remove("hidden");
        return reset("access");
      }
      reset("loading");
      button.setAttribute("aria-disabled", "true");
      const controller = new AbortController();
      const op = active = {controller, signal:controller.signal, owner, account:accountVersion, model};
      const timer = window.setTimeout?.(() => { if (op === active) reset("failed"); }, 15000);
      try {
        const response = await fetch(path, {
          method:"GET", mode:"same-origin", redirect:"error", cache:"no-store", credentials:"omit",
          headers:authHeaders({Accept:"application/json"}), signal:op.signal
        });
        if (!current(op) || response.redirected || response.url !== window.location.origin + path) throw new Error();
        if (response.status === 401 || response.status === 403) return onAccessDenied(owner);
        const data = await read(response, op);
        if (!current(op)) throw new Error();
        op.data = data;
        render();
      } catch {
        if (op === active) reset(current(op) ? "failed" : "");
      } finally {
        window.clearTimeout(timer);
      }
    }

    function workspace() {
      panel.hidden = !pro();
      if (!pro()) {
        panel.open = false;
        reset();
      }
    }

    button.addEventListener("click", load);
    picker.addEventListener("change", describe);
    panel.addEventListener("toggle", () => { if (!panel.open) reset(); });
    document.addEventListener("basalt-workspace-change", workspace);
    document.addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden") reset(); });
    window.addEventListener("storage", event => { if (event.key === TOKEN_KEY || event.key === null) clearSession(); });
    window.addEventListener("pagehide", () => clearSession());
    window.addEventListener("pageshow", event => { if (event.persisted) clearSession(); });
    workspace();
    return {clearSession, render, observe};
  })();
"""#
}
