import BasaltCore
import Foundation

extension WebAdminAssets {
    private struct ComposeSeed: Encodable {
        let graph = ComposeBlockGraph.starterTemplate
        let kinds = ComposeBlockKind.allCases.map(\.rawValue)
        let labels = WebAdminI18n.composeBlocksEnglish
    }

    private static let composeBlocksSeed: String = {
        guard let data = try? WebAdminController.encodedJSON(ComposeSeed()) else { return "null" }
        return String(decoding: data, as: UTF8.self)
    }()

    static let composeBlocksJS = #"""
  const composeBlocks = (() => {
    const seed = \#(composeBlocksSeed);
    const el = key => document.getElementById("blocks-" + key);
    const panel = document.getElementById("compose-blocks");
    if (!panel || !seed) {
      if (panel) panel.hidden = true;
      return {reset() {}, render() {}};
    }
    const mode = () => document.documentElement.dataset.workspace;
    const allowed = () => mode() === "advanced" || mode() === "pro";
    const text = key => i18nCatalog[document.documentElement.lang]?.["blocks." + key] || seed.labels["blocks." + key] || "";
    const on = (id, method) => el(id).addEventListener("click", () => {
      if (active() && (!writing() || id === "stop") && ensureOwner() && !el(id).disabled) method();
    });
    let draft, selected, drag, pending, compilation, candidate, impact, failure, policyError;
    let owner = "", message = "", line = 0, revision = 0;
    const nodes = () => draft.graph.nodes;
    const edges = () => draft.graph.edges;
    const picked = () => nodes().find(item => item.id === selected);
    const supportsThinking = node => node?.kind === "model" || node?.kind === "output";
    const impactKeys = ["added", "removed", "reloaded", "kept", "pipelines"];
    const choices = seed.kinds;
    const maxNodes = 256, maxEdges = 1024;
    const sized = s => encodeURIComponent(s).replace(/%[a-f\d]{2}/gi, "_").length;
    const active = () => allowed() && panel.open;
    const label = (tag, value) => {
      const element = document.createElement(tag);
      element.textContent = value;
      return element;
    };

    \#(composePublicationJS)

    function options(input, values, show) {
      const previous = input.value;
      input.replaceChildren(...values.map(value => {
        const option = label("option", show(value));
        option.value = value;
        return option;
      }));
      input.value = values.includes(previous) ? previous : values[0] || "";
    }

    function invalidate(clear = true) {
      revision++;
      forgetOffers();
      if (pending) pending.controller.abort();
      pending = candidate = impact = failure = drag = null;
      if (clear) compilation = null;
      message = "";
      line = 0;
      el("reference").removeAttribute("aria-invalid");
      el("thinking").removeAttribute("aria-invalid");
      el("name").removeAttribute("aria-invalid");
    }

    function ensureOwner() {
      if (!authPaused && owner.trim() && owner === simple.key()) return true;
      reset("access");
      document.getElementById("auth-banner")?.classList.remove("hidden");
      return false;
    }

    function reset(reason) {
      invalidate();
      reconnect(simple.key());
      owner = simple.key();
      draft = {name: "my-compose", graph: JSON.parse(JSON.stringify(seed.graph))};
      selected = nodes()[0]?.id;
      el("draft").value = "";
      el("name").value = draft.name;
      message = reason === "access" ? "access" : "";
      render();
    }

    function move(index, next) {
      if (!active() || writing() || !ensureOwner() || next < 0 || next >= nodes().length || index === next || !nodes()[index]) return;
      invalidate();
      const entry = nodes().splice(index, 1)[0];
      nodes().splice(next, 0, entry);
      selected = entry.id;
      render();
      el("list").children[next]?.children[0]?.focus();
    }

    function row(item, index) {
      const li = document.createElement("li");
      const button = label("button", item.id + " · " + text(item.kind));
      button.type = "button";
      button.className = "btn btn-secondary";
      button.setAttribute("aria-pressed", String(item.id === selected));
      button.addEventListener("click", () => {
        if (writing() || !ensureOwner() || nodes()[index] !== item) return;
        selected = item.id;
        render();
        el("reference").focus();
      });
      button.draggable = true;
      button.addEventListener("dragstart", event => {
        if (writing() || !ensureOwner() || nodes()[index] !== item) return event.preventDefault();
        drag = index;
        event.dataTransfer?.setData("text/plain", String(index));
      });
      button.addEventListener("dragend", () => { drag = null; });
      button.addEventListener("dragover", event => { if (drag != null) event.preventDefault(); });
      button.addEventListener("drop", event => {
        event.preventDefault();
        if (drag != null) move(drag, index);
      });
      li.append(button);
      return li;
    }

    function link(edge, index) {
      const group = document.createElement("div");
      group.className = "blocks-controls";
      const field = label("label", edge.from + " → " + edge.to + " · " + text("condition"));
      field.className = "field";
      const input = document.createElement("input");
      input.autocomplete = "off";
      input.value = edge.condition ?? "";
      input.addEventListener("input", () => {
        if (writing() || !ensureOwner() || edges()[index] !== edge) return;
        if (input.value) edge.condition = input.value;
        else delete edge.condition;
        edit();
      });
      const remove = label("button", text("disconnect"));
      remove.className = "btn btn-secondary";
      remove.type = "button";
      remove.setAttribute("aria-label", text("disconnect") + " " + edge.from + " → " + edge.to);
      remove.addEventListener("click", () => {
        if (writing() || !ensureOwner() || edges()[index] !== edge) return;
        edges().splice(index, 1);
        invalidate();
        render();
        el("from").focus();
      });
      if (failure === edge) input.setAttribute("aria-invalid", "true");
      field.append(input);
      group.append(field, remove);
      return group;
    }

    function paint() {
      const hasDraft = el("draft").value.length > 0;
      const dirty = hasDraft && el("draft").value !== compilation?.yaml;
      el("message").textContent = [text(message), line > 0 ? text("line") + " " + line : "",
        dirty && mode() !== "pro" ? text("hiddenDraft") : ""].filter(Boolean).join(" · ");
      el("validation").disabled = !!pending;
      el("stop").hidden = !pending;
      el("dry").disabled = !!pending || !compilation || dirty;
      el("edit").disabled = !compilation || hasDraft || !!pending;
      el("import").disabled = !hasDraft || !!pending;
      controlsForLive();
      el("add").disabled = nodes().length >= maxNodes;
      el("result").hidden = !compilation;
      el("source").textContent = compilation?.yaml || "";
      el("sequence").textContent = compilation ? text("sequence") + " · " + compilation.topologicalOrder.join(" → ") +
        " · " + text("count") + " " + compilation.warnings.length : "";
      el("review").hidden = !candidate;
      el("diff").textContent = candidate ? difference(compilation?.yaml, candidate.yaml) : "";
      el("impact").hidden = !impact;
      el("impact").textContent = impact ? impactKeys.map(key => text(key) + " " + impact[key])
        .concat(impact.switchesChat ? [text("switches")] : []).join(" · ") : "";
    }

    function render() {
      if (!draft) return;
      options(el("kind"), choices, text);
      el("list").replaceChildren(...nodes().map(row));
      const node = picked();
      const index = nodes().indexOf(node);
      el("selection").hidden = !node;
      el("up").disabled = index <= 0;
      el("down").disabled = !node || index >= nodes().length - 1;
      el("label").textContent = node ? node.id + " · " + text(node.kind) : "";
      el("reference").value = node?.modelOrRef || "";
      const invalidPolicy = node && node === failure && policyError;
      el("policy").hidden = !supportsThinking(node) && !invalidPolicy;
      el("thinking").value = String(node?.enableThinking ?? "");
      for (const option of el("thinking").options || []) option.disabled = !!option.value && !supportsThinking(node);
      if (invalidPolicy) el("thinking").setAttribute("aria-invalid", "true");
      else el("thinking").removeAttribute("aria-invalid");
      if (node && node === failure && !invalidPolicy) el("reference").setAttribute("aria-invalid", "true");
      else el("reference").removeAttribute("aria-invalid");
      const available = nodes().map(n => n.id).filter(id =>
        id !== selected && !edges().some(e => e.to === selected && e.from === id));
      options(el("from"), available, id => id);
      el("connect").disabled = !node || !available.length || edges().length >= maxEdges;
      el("links").replaceChildren(...edges().flatMap((edge, i) => edge.to === selected ? [link(edge, i)] : []));
      paint();
    }

    function edit() {
      invalidate();
      el("links").querySelectorAll("[aria-invalid]").forEach(item => item.removeAttribute("aria-invalid"));
      paint();
    }

    function difference(oldYAML, nextYAML) {
      if (!oldYAML) return text("unverified") + "\n" + nextYAML;
      const a = oldYAML.split("\n"), b = nextYAML.split("\n");
      let start = 0, end = 0;
      while (start < a.length && start < b.length && a[start] === b[start]) start++;
      while (a.length - end > start && b.length - end > start && a[a.length - end - 1] === b[b.length - end - 1]) end++;
      return [text("line") + " " + (start + 1), ...a.slice(start, a.length - end).map(v => "− " + v),
        ...b.slice(start, b.length - end).map(v => "+ " + v)].join("\n");
    }

    function valid(op) {
      if (pending !== op || op.revision !== revision || op.controller.signal.aborted) return false;
      if (!ensureOwner()) return false;
      if (op.account !== accountVersion || op.owner !== owner) { reset("access"); return false; }
      return active() && op.mode === mode();
    }

    async function read(response, op) {
      if (response.headers.get("cache-control") !== "no-store" ||
          response.headers.get("content-type")?.split(";")[0].trim().toLowerCase() !== "application/json") throw "failed";
      const stream = response.body.getReader();
      const decode = new TextDecoder("utf-8", {fatal:true});
      let total = 0, json = "";
      try {
        for (;;) {
          const {value, done} = await stream.read();
          if (!valid(op)) throw "stale";
          if (done) return JSON.parse(json + decode.decode());
          total += value.length;
          if (total > 2097152) throw "limit";
          json += decode.decode(value, {stream:true});
        }
      } finally {
        try { await stream.cancel(); } catch {}
        stream.releaseLock();
      }
    }

    function rejected(body, importing) {
      if (Number.isSafeInteger(body?.line) && body.line > 0) line = body.line;
      if (importing) return "loss";
      const issue = body?.field_errors?.[0];
      if (issue?.message === "invalid_sensitive") return "sensitive";
      if (["invalid_empty", "invalid_model", "invalid_output"].includes(issue?.message)) return "missing";
      const field = /^(nodes|edges)\[(\d+)\]$/.exec(issue?.field);
      if (!field) return "failed";
      const isEdge = field[1] === "edges";
      failure = (isEdge ? edges() : nodes())[Number(field[2])];
      if (!failure) return "failed";
      policyError = !isEdge && issue.message === "invalid_thinking";
      selected = isEdge ? failure.to : failure.id;
      return issue.message === "invalid_cycle" ? "cycle" : "invalid";
    }

    async function post(name, payload, op) {
      const body = JSON.stringify(payload);
      if (sized(body) > 262144) throw "limit";
      if (!valid(op)) throw "stale";
      const path = "/admin/api/compose/blocks/" + name;
      op.sent = true;
      const response = await apiFetch(path, {
        method:"POST", headers:{"Content-Type":"application/json"}, body, signal:op.controller.signal,
        mode:"same-origin", cache:"no-store", redirect:"error", credentials:"omit"
      });
      if (!valid(op)) throw "stale";
      if (response.redirected || response.url !== window.location.origin + path) throw "failed";
      if (op.write && response.headers.get("cache-control") !== "no-store") throw "failed";
      if (response.status === 503) throw op.write ? "deployUnavailable" : "unavailable";
      if (response.status === 409) throw "stale";
      if (response.status === 422) throw name === "complete" ? "noSuggestions" : "refused";
      if (response.status === 500) {
        const problem = await read(response, op);
        if (!valid(op)) throw "stale";
        if (problem?.code === 500 && problem.error === "compose_restore_failed") throw "degraded";
        throw "checkFailed";
      }
      if (response.status === 413) { op.rejected = true; throw "limit"; }
      if (response.status !== 400 && response.status !== 200) throw "failed";
      const value = await read(response, op);
      if (!valid(op)) throw "stale";
      if (response.status === 400) {
        if (!["validation", "import"].includes(op.action)) throw "checkFailed";
        throw rejected(value, op.action === "import");
      }
      return value;
    }

    function checkedGraph(data) {
      const graph = data?.graph;
      if (typeof data?.name !== "string" || !graph || !Array.isArray(graph.nodes) || !Array.isArray(graph.edges)) throw "loss";
      if (graph.nodes.length > maxNodes || graph.edges.length > maxEdges) throw "limit";
      const ids = new Set();
      for (const n of graph.nodes) {
        if (!n || !choices.includes(n.kind) || typeof n.id !== "string" || !n.id || ids.has(n.id) ||
            typeof n.modelOrRef !== "string" || /[\r\n]/.test(n.modelOrRef)) throw "loss";
        if (n.enableThinking !== undefined && (!supportsThinking(n) || typeof n.enableThinking !== "boolean")) throw "loss";
        ids.add(n.id);
      }
      for (const e of graph.edges) {
        if (!e || !ids.has(e.from) || !ids.has(e.to) || e.from === e.to ||
            (e.condition != null && typeof e.condition !== "string")) throw "loss";
      }
      if (!ids.size) throw "loss";
      return data;
    }

    function checkedSource(data, graph) {
      const order = data?.topologicalOrder;
      if (typeof data?.yaml !== "string" || !data.yaml.startsWith("version: 3\n") || sized(data.yaml) > 262144 ||
          !Array.isArray(data.warnings) || !Array.isArray(order) || order.length !== graph.nodes.length) throw "failed";
      const names = new Set(order);
      if (names.size !== order.length || graph.nodes.some(n => !names.has(n.id))) throw "failed";
      return data;
    }

    async function inspect(action, op) {
      if (action === "validation") {
        const name = draft.name;
        if (!/^[\p{L}\p{N}._-]+$/u.test(name) || name === "." || name === "..") {
          el("name").setAttribute("aria-invalid", "true");
          el("name").focus();
          throw "badName";
        }
        const data = await post("compile", draft, op);
        if (!valid(op)) return;
        compilation = checkedSource(data, draft.graph);
        message = "valid";
      } else if (action === "import") {
        const yaml = el("draft").value;
        const proposal = checkedGraph(await post("import", {yaml}, op));
        const compiled = checkedSource(await post("compile", proposal, op), proposal.graph);
        if (!valid(op) || yaml !== el("draft").value) return;
        if (compiled.yaml !== yaml) throw "loss";
        if (yaml === compilation?.yaml) { message = "equal"; return; }
        candidate = {proposal, yaml, revision, owner:op.owner, account:op.account};
        message = "different";
      } else if (action === "complete") {
        await suggest(op);
      } else {
        const route = action === "discover" ? "rollback/preview" : action === "dry" ? "preview" : action;
        const data = await post(route, op.payload, op);
        if (!valid(op) || !matches(op)) throw "stale";
        readImpact(data, op);
      }
    }

    async function run(action, approved) {
      if (pending || !active() || !ensureOwner()) return;
      if (!["validation", "dry"].includes(action) && !pro()) return;
      const write = action === "apply" || action === "rollback";
      if (write && (!approved || approved.operation !== action || !readyToConfirm(approved))) return;
      if (action === "dry" && (!compilation || source() && source() !== compilation.yaml)) return;
      if (action === "validation") compilation = null;
      let payload = {};
      if (write) {
        payload.token = approved.token;
        if (action === "apply") payload.yaml = approved.yaml;
      } else if (action === "dry") payload.yaml = compilation.yaml;
      forgetOffers();
      const op = pending = {controller:new AbortController(), revision, action, owner, account:accountVersion,
        mode:mode(), draft:source(), cursor:el("draft").selectionStart, payload, write, sent:false};
      const timer = window.setTimeout?.(() => {
        if (pending !== op || !ensureOwner()) return;
        invalidate(false);
        message = write ? "" : "failed";
        render();
      }, write ? 300000 : 20000);
      message = write ? "sending" : "loading";
      candidate = impact = failure = null;
      line = 0;
      render();
      try {
        await inspect(action, op);
      } catch (reason) {
        if (valid(op)) {
          const known = typeof reason === "string" && Object.hasOwn(seed.labels, "blocks." + reason);
          if (write && op.sent && !op.rejected && !["refused","deployUnavailable","degraded"].includes(reason)) {
            uncertain();
            line = 0;
            failure = null;
            message = "";
          } else message = known ? reason : "failed";
        }
      } finally {
        window.clearTimeout?.(timer);
        if (pending === op) {
          if (!valid(op)) invalidate(false);
          pending = null;
          render();
          if (active() && failure) {
            const input = el("links").querySelector?.("input[aria-invalid=true]");
            if (edges().includes(failure)) input?.focus();
            else el(policyError ? "thinking" : "reference").focus();
          }
        }
      }
    }

    function accept() {
      if (!candidate || mode() !== "pro" || candidate.revision !== revision || candidate.yaml !== el("draft").value) return;
      if (candidate.owner !== simple.key() || candidate.account !== accountVersion) return reset("access");
      draft = candidate.proposal;
      selected = nodes()[0]?.id;
      el("name").value = draft.name;
      invalidate();
      message = "imported";
      render();
      el("validation").focus();
    }

    function add() {
      const kind = el("kind").value;
      if (!choices.includes(kind) || nodes().length >= maxNodes) return;
      let i = 1;
      while (nodes().some(n => n.id === kind + "_" + i)) i++;
      const id = selected = kind + "_" + i;
      const modelOrRef = kind === "output" ? "text" : kind === "rag" ? "semantic_cache" : "";
      nodes().push({id, kind, label:id, modelOrRef, x:90 + 180 * (nodes().length % 4), y:120 * (1 + Math.floor(nodes().length / 4))});
      invalidate();
      render();
      el("reference").focus();
    }

    function remove() {
      const index = nodes().indexOf(picked());
      if (index < 0) return;
      draft.graph.edges = edges().filter(e => e.to !== selected && e.from !== selected);
      nodes().splice(index, 1);
      selected = nodes()[Math.min(index, nodes().length - 1)]?.id;
      invalidate();
      render();
      el("add").focus();
    }

    function connect() {
      const from = el("from").value;
      if (!picked() || !nodes().some(n => n.id === from) || from === selected ||
          edges().length >= maxEdges || edges().some(e => e.from === from && e.to === selected)) return;
      edges().push({id:from + "->" + selected, from, to:selected});
      invalidate();
      render();
      el("links").children[el("links").children.length - 1]?.children[0]?.children[0]?.focus();
    }

    el("thinking").addEventListener("change", () => {
      if (!active() || writing() || !ensureOwner() || !picked()) return;
      const value = el("thinking").value;
      if (!supportsThinking(picked()) && !(failure === picked() && policyError && value === "")) return;
      if (value === "") delete picked().enableThinking;
      else if (value === "true" || value === "false") picked().enableThinking = value === "true";
      else return;
      edit();
      if (!supportsThinking(picked())) render();
    });
    el("reference").addEventListener("input", () => { if (!writing() && ensureOwner() && picked()) { picked().modelOrRef = el("reference").value; edit(); } });
    el("name").addEventListener("input", () => { if (!writing() && ensureOwner()) { draft.name = el("name").value; edit(); } });
    el("draft").addEventListener("input", () => { if (!writing() && ensureOwner()) { invalidate(false); paint(); } });
    on("add", add);
    on("remove", remove);
    on("connect", connect);
    on("up", () => move(nodes().indexOf(picked()), nodes().indexOf(picked()) - 1));
    on("down", () => move(nodes().indexOf(picked()), nodes().indexOf(picked()) + 1));
    for (const key of ["validation", "import", "dry"]) on(key, () => run(key));
    on("edit", () => {
      if (mode() !== "pro" || !compilation || el("draft").value) return;
      el("draft").value = compilation.yaml;
      invalidate(false);
      paint();
      el("draft").focus();
    });
    on("discard", () => {
      if (mode() !== "pro") return;
      el("draft").value = "";
      invalidate(false);
      paint();
    });
    on("change", accept);
    const stop = () => {
      const wasWriting = writing();
      invalidate(false);
      message = wasWriting ? "" : "untouched";
      render();
    };
    bindPublication();
    on("keep", stop);
    on("stop", stop);
    function leave() {
      invalidate(false);
      render();
    }
    panel.addEventListener("toggle", () => { if (!panel.open) leave(); else if (ensureOwner()) paint(); });
    window.addEventListener("storage", event => { if (event.key === TOKEN_KEY || event.key === null) reset(); });
    window.addEventListener("pagehide", () => reset());
    window.addEventListener("pageshow", event => { if (event.persisted) reset(); });
    document.addEventListener("basalt-workspace-change", leave);
    new MutationObserver(() => { if (!allowed() || mode() !== pending?.mode && pending) leave(); })
      .observe(document.documentElement, {attributes:true, attributeFilter:["data-workspace"]});
    reset();
    return {reset, render};
  })();
"""#
}
