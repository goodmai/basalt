extension WebAdminAssets {
    static let composePublicationJS = #"""
    let offer, asking, optionsAtCursor, shownChoices, notice;
    const writing = () => !!pending?.write;
    const source = () => el("draft").value;
    const pro = () => active() && mode() === "pro";
    const uuid = value => typeof value === "string" &&
      /^[A-F0-9]{8}(?:-[A-F0-9]{4}){3}-[A-F0-9]{12}$/.test(value) && value.length === 36;
    const matches = data => data && data.revision === revision && data.account === accountVersion &&
      data.owner === owner && owner === simple.key() && data.draft === source() && data.mode === mode();

    async function identityTag(key) {
      try {
        const bytes = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(key));
        return new Uint8Array(bytes).join(",");
      } catch { return null; }
    }

    function uncertain() {
      notice = {tag:identityTag(owner), visible:true};
    }

    function reconnect(next) {
      const current = notice;
      if (!current) return;
      if (next && owner && owner !== next) { notice = null; return; }
      if (!next) { current.visible = false; return; }
      if (current.visible) return;
      const scope = accountVersion;
      Promise.all([current.tag, identityTag(next)]).then(([before, after]) => {
        if (scope !== accountVersion || notice !== current || owner !== next || owner !== simple.key()) return;
        if (before && after && before !== after) notice = null;
        else current.visible = true;
        paint();
      });
    }

    function forgetOffers() {
      if (pending?.sent && pending.write) uncertain();
      offer = asking = optionsAtCursor = null;
    }

    function readyToConfirm(record) {
      return pro() && matches(record) && record === offer && uuid(record.token) &&
        (record.operation === "rollback" || record.operation === "apply" && record.yaml === compilation?.yaml &&
          (!source() || source() === record.yaml));
    }

    function readImpact(data, op) {
      const restore = op.action === "discover", verb = restore ? "rollback" : "apply";
      const flags = data?.canRollback;
      if (!["ready","refused","restart","unchanged"].includes(data?.status) ||
          typeof data.switchesChat !== "boolean" || flags != null && typeof flags !== "boolean" ||
          !impactKeys.every(key => Number.isSafeInteger(data[key]) && data[key] >= 0)) throw "failed";
      const ticket = data.token != null || data.operation != null;
      if (op.write) {
        if (ticket || data.status !== "ready" || flags !== (op.action === "apply")) throw "failed";
        message = op.action === "apply" ? "applied" : "restored";
        return;
      }
      if (ticket && (!uuid(data.token) || data.status !== "ready" || data.operation !== verb ||
          typeof flags !== "boolean" || restore && !flags)) throw "failed";
      if (restore && (typeof flags !== "boolean" || data.status === "ready" && !ticket)) throw "failed";
      impact = data;
      message = data.status;
      if (restore && data.status === "unchanged" && !flags) message = "noRestore";
      if (restore && data.status === "ready") message = "restoreReady";
      if (!ticket || !pro()) return;
      offer = {owner:op.owner, account:op.account, revision:op.revision, mode:op.mode, operation:verb,
        token:data.token, draft:op.draft, yaml:restore ? null : compilation?.yaml};
    }

    function controlsForLive() {
      const locked = writing();
      el("graph").inert = el("work").inert = locked;
      el("draft").readOnly = locked;
      el("stop").textContent = text(locked ? "stopWrite" : "stop");
      el("discover").disabled = !!pending || !pro();
      el("suggest").disabled = !!pending || !pro() || !source();
      el("discard").disabled = locked || !source();
      el("ask").hidden = !offer || !!asking || !!pending || !readyToConfirm(offer);
      el("ask").textContent = text(offer?.operation === "rollback" ? "rollback" : "apply");
      el("confirmation").hidden = !asking || !!pending || !readyToConfirm(asking);
      el("explain").textContent = text(asking?.operation === "rollback" ? "confirmRollback" : "confirmApply");
      el("uncertain").hidden = !notice?.visible || !pro();
      el("dismiss").disabled = locked;
      el("simple").hidden = message !== "applied" || !pro();
      showSuggestions();
    }

    function cursorAt(text, index) {
      if (!Number.isSafeInteger(index) || index < 0 || index > text.length) return false;
      const next = text.charCodeAt(index);
      return !(next >= 0xdc00 && next <= 0xdfff);
    }

    function atCursor(item) {
      const field = el("draft");
      return pro() && matches(item) && !writing() && item.cursor === field.selectionStart &&
        item.cursor === field.selectionEnd && cursorAt(item.draft, item.cursor);
    }

    async function suggest(op) {
      if (!atCursor(op)) throw "noSuggestions";
      if (!globalThis.crypto?.subtle || typeof TextEncoder === "undefined") throw "unsupportedEditor";
      const encoded = new TextEncoder().encode(op.draft);
      if (encoded.length > 262144) throw "limit";
      const hash = await crypto.subtle.digest("SHA-256", encoded);
      if (!valid(op) || !atCursor(op)) throw "stale";
      const data = await post("complete", {yaml:op.draft, cursor:op.cursor}, op);
      if (!valid(op) || !atCursor(op)) throw "stale";
      const digest = Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, "0")).join("");
      const choices = data?.candidates;
      const prefix = op.draft.slice(0, op.cursor).split("\n").pop();
      const start = op.cursor - prefix.replace(/^ +/, "").length;
      if (data?.digest !== digest || data.start !== start || data.end !== op.cursor ||
          !cursorAt(op.draft, start) || !Array.isArray(choices) || !choices.length || choices.length > 12 ||
          new Set(choices).size !== choices.length ||
          !choices.every(x => typeof x === "string" && x && sized(x) <= 1024 && !/[\u0000-\u001f\u007f]/u.test(x))) throw "failed";
      optionsAtCursor = {owner:op.owner, account:op.account, revision:op.revision, mode:op.mode,
        draft:op.draft, cursor:op.cursor, start, choices};
      message = "select";
    }

    function showSuggestions() {
      const item = optionsAtCursor, list = el("suggestions");
      list.hidden = !item || !atCursor(item);
      const visible = list.hidden ? null : item;
      if (visible === shownChoices) return;
      shownChoices = visible;
      if (list.hidden) { list.replaceChildren(); return; }
      list.replaceChildren(...item.choices.map(value => {
        const button = label("button", value);
        button.type = "button";
        button.className = "btn btn-secondary";
        button.addEventListener("click", () => {
          if (pending || item !== optionsAtCursor || !ensureOwner() || !atCursor(item)) return;
          const next = item.draft.slice(0, item.start) + value + item.draft.slice(item.cursor);
          if (new TextEncoder().encode(next).length > 262144) { message = "limit"; paint(); return; }
          const input = el("draft");
          invalidate(false);
          input.value = next;
          input.focus();
          input.setSelectionRange(item.start + value.length, item.start + value.length);
          message = "inserted";
          paint();
        });
        return button;
      }));
    }

    function hideSuggestions() {
      if (pending?.action !== "complete" && !optionsAtCursor) return;
      invalidate(false);
      paint();
    }

    function bindPublication() {
      on("discover", () => { if (pro()) run("discover"); });
      on("suggest", () => {
        if (!pro()) return;
        el("draft").focus({preventScroll:true});
        run("complete");
      });
      on("ask", () => {
        if (!pending && readyToConfirm(offer)) {
          asking = offer;
          paint();
          el("back").focus();
        }
      });
      on("back", () => { asking = null; paint(); el("ask").focus(); });
      on("confirm", () => {
        if (asking && !pending && readyToConfirm(asking)) run(asking.operation, asking);
      });
      on("dismiss", () => { if (pro()) { notice = null; paint(); } });
      on("simple", () => {
        if (!pro() || message !== "applied") return;
        const panel = document.getElementById("simple-panel");
        if (!panel) return;
        if (panel.open) document.getElementById("simple-refresh")?.click();
        else panel.open = true;
        panel.querySelector("summary")?.focus();
      });
      const field = el("draft");
      el("suggestions").addEventListener("mousedown", event => event.preventDefault());
      const checkCursor = () => {
        const item = pending?.action === "complete" ? pending : optionsAtCursor;
        if (item && !atCursor(item)) hideSuggestions();
      };
      for (const event of ["selectionchange","select","click","keyup"]) field.addEventListener(event, checkCursor);
      el("pro").addEventListener("focusout", event => {
        if (!event.relatedTarget || !el("pro").contains(event.relatedTarget)) hideSuggestions();
      });
      el("pro").addEventListener("keydown", event => {
        if (event.key !== "Escape" || event.isComposing || event.defaultPrevented || !ensureOwner()) return;
        if (asking) { asking = null; paint(); el("ask").focus(); }
        else if (optionsAtCursor || pending?.action === "complete") { hideSuggestions(); field.focus(); }
        else return;
        event.preventDefault();
      });
      window.addEventListener("blur", hideSuggestions);
    }
    """#
}
