import Foundation

extension WebAdminAssets {
    private static let studioFallback: String = {
        guard let data = try? JSONEncoder().encode(WebAdminI18n.studioEnglish) else { return "{}" }
        return String(decoding: data, as: UTF8.self)
    }()

    static let studioJS = #"""
  const studio = (() => {
    const node = id => document.getElementById("studio-" + id);
    const form = node("form");
    const rows = node("sources");
    const inputs = ["rank", "alpha", "learningRate", "steps", "batchSize", "sequenceLength"];
    const counts = ["accepted", "malformed", "duplicates", "filtered", "trainCount", "validationCount"];
    const phases = ["queued", "running", "cancelling", "cancelled", "failed", "succeeded"];
    const failures = ["invalidInput", "unavailable", "stale", "busy", "training", "storage", "cancelled"];
    const allowed = () => ["advanced", "pro"].includes(document.documentElement.dataset.workspace);
    const fallback = \#(studioFallback);
    const text = key => i18nCatalog[document.documentElement.lang]?.["studio." + key] || fallback["studio." + key] || "";
    const terminal = phase => ["cancelled", "failed", "succeeded"].includes(phase);
    const active = () => job && !terminal(job.phase);
    const integer = n => Number.isSafeInteger(n) && n >= 0;
    const uuid = value => typeof value === "string" && /^[A-F\d]{8}(-[A-F\d]{4}){3}-[A-F\d]{12}$/.test(value);
    const identifier = value => typeof value === "string" && value.length > 0 && value === value.trim() &&
      !/[\x00-\x1f\x7f\\]|^(?:\/|[a-zA-Z]:\/|file:)|(?:^|\/)(?:\.{1,2}|~)(?:\/|$)/i.test(value);
    const canTrain = () => preview?.trainCount > 0 && preview?.validationCount > 0;
    let validation, preview, pending, job, flight, timer, exhaustedSession;
    let cancelUnknown = false;
    let message = "";

    function recipe() {
      if (!form.reportValidity()) return null;
      const entries = Array.from(rows.children, (row, index) => ({
        id: "source-" + (index + 1),
        locator: row.querySelector("[name=locator]").value,
        kind: row.querySelector("[name=kind]").value,
        weight: Number(row.querySelector("[name=weight]").value)
      }));
      const names = new Set();
      for (const {locator, kind, weight} of entries) {
        if (locator.length > 255 || !/^[A-Za-z0-9_-][A-Za-z0-9_.-]*\.jsonl$/.test(locator) ||
            names.has(locator.toLowerCase()) || !["localJSONL", "leanMathRepo"].includes(kind) ||
            !Number.isFinite(weight) || weight <= 0) return null;
        names.add(locator.toLowerCase());
      }
      const hp = Object.fromEntries(inputs.map(key => [key, Number(form.elements[key].value)]));
      if (!entries.length || entries.length > 16 || !(Math.fround(hp.learningRate) > 0 && hp.learningRate <= 0.01)) return null;
      return {modelID: "local", method: "lora", corpus: {entries, deduplicate: true},
              hyperparameters: {...hp, gradAccum: 1, evalEvery: hp.steps}};
    }

    function sameMix(mix, draft, normalized = false) {
      const entries = draft.entries;
      if (mix?.deduplicate !== true || !Array.isArray(mix.entries) || mix.entries.length !== entries.length) return false;
      const max = Math.max(...entries.map(e => e.weight));
      const total = entries.reduce((sum, e) => sum + e.weight / max, 0);
      const tolerance = 16 * Number.EPSILON;
      const matches = entries.every(({id, kind, locator, weight}, i) => {
        const item = mix.entries[i];
        const expected = normalized ? weight : (weight / max) / total;
        return item?.id === id && item.kind === kind && item.locator === locator &&
          Number.isFinite(item.weight) && item.weight > 0 && Math.abs(item.weight - expected) <= tolerance;
      });
      return matches && Math.abs(mix.entries.reduce((sum, e) => sum + e.weight, 0) - 1) <= tolerance;
    }

    function matches(data) {
      const resolved = data?.recipe;
      const {hyperparameters, normalized} = validation;
      const model = resolved?.modelID;
      return identifier(model) && resolved.method === "lora" &&
        Object.keys(hyperparameters).every(key => resolved.hyperparameters?.[key] === hyperparameters[key]) &&
        sameMix(resolved.corpus, normalized, true) && uuid(data.sessionID) && identifier(data.fingerprint) &&
        identifier(data.tokenizerRevision) && counts.every(key => integer(data[key]) && data[key] <= 50000) &&
        data.accepted === data.trainCount + data.validationCount &&
        Array.isArray(data.histogram) && data.histogram.length === 4 && data.histogram.every(integer) &&
        data.histogram.reduce((a, b) => a + b) === data.accepted;
    }

    function facts(id, values) {
      const list = node(id);
      list.replaceChildren();
      for (const [label, value] of values) {
        const row = document.createElement("div");
        const term = document.createElement("dt");
        const detail = document.createElement("dd");
        term.textContent = text(label);
        detail.textContent = String(value);
        row.append(term, detail);
        list.append(row);
      }
    }

    function renderPreview() {
      const mix = preview?.recipe.corpus || validation?.normalized;
      facts("mix", (mix?.entries || []).map(e => ["mix",
        [e.locator, text(e.kind === "leanMathRepo" ? "lean" : "jsonl"), e.weight].join(" · ")]));
      node("review").hidden = !preview;
      if (!preview) { facts("details", []); return; }
      const hp = preview.recipe.hyperparameters;
      facts("details", [
        ["model", preview.recipe.modelID], ["tokenizerRevision", preview.tokenizerRevision],
        ...[...inputs, "gradAccum", "evalEvery"].map(key => [key, hp[key]]), ["scale", hp.alpha / hp.rank],
        ...counts.map(key => [key, preview[key]]),
        ...["1–128", "129–512", "513–2048", "2049+"].map((bin, i) => ["tokens", bin + " · " + preview.histogram[i]])
      ]);
    }

    function renderJob() {
      node("job").hidden = !job;
      const phase = job ? [text(job.phase), job.phase === "failed" && text(job.failure)].filter(Boolean).join(" · ") : "";
      if (node("phase").textContent !== phase) node("phase").textContent = phase;
      node("bar").max = job?.totalSteps || 1;
      node("bar").value = job?.step || 0;
      const details = job ? [["jobID", job.jobID], ["step", job.step + " / " + job.totalSteps],
        ["elapsedSeconds", job.elapsedSeconds], ["loss", job.loss ?? "—"]] : [];
      if (job?.artifactID) details.push(["artifactID", job.artifactID]);
      facts("latest", details);
      node("cancel").disabled = !active() || job.phase === "cancelling" || flight?.kind === "cancel" || cancelUnknown;
      node("reconnect").disabled = !active() || ["cancel", "recover"].includes(flight?.kind);
    }

    function render() {
      const locked = Boolean(pending || active());
      node("edit").disabled = locked;
      node("add").disabled = rows.children.length >= 16;
      for (const row of rows.children) row.querySelector("[data-remove]").disabled = rows.children.length <= 1;
      node("validate").disabled = locked || !!flight;
      node("inspect").disabled = locked || !!flight || !validation;
      node("agree").disabled = locked || !!flight || !canTrain();
      node("start").disabled = node("agree").disabled || !node("agree").checked;
      node("message").textContent = text(message);
      node("uncertain").hidden = !pending || !!flight;
      renderPreview();
      renderJob();
    }

    function stop() {
      window.clearTimeout(timer);
      flight?.controller.abort();
      flight = null;
    }

    function finish(reason) {
      stop();
      message = reason;
      render();
    }

    function invalidate(reason = "") {
      validation = preview = null;
      node("agree").checked = false;
      finish(reason);
    }

    function reset(reason) {
      pending = job = null;
      cancelUnknown = false;
      rows.replaceChildren(rows.firstElementChild);
      form.reset();
      invalidate(reason);
    }

    function begin(kind, reason) {
      stop();
      flight = {kind, account: accountVersion, origin: window.location.origin, controller: new AbortController()};
      message = reason;
      render();
      return flight;
    }

    function owns(op) {
      return flight === op && op.account === accountVersion && op.origin === window.location.origin;
    }

    async function request(op, suffix, body) {
      const stream = suffix.includes("/events?");
      const headers = {Accept: stream ? "text/event-stream" : "application/json"};
      const options = {headers, signal: op.controller.signal, method: "GET", mode: "same-origin", redirect: "error", cache: "no-store"};
      if (body !== undefined) {
        headers["Content-Type"] = "application/json";
        options.method = "POST";
        options.body = JSON.stringify(body);
      }
      const res = await apiFetch("/admin/api/studio/" + suffix, options);
      if (!owns(op)) throw new Error();
      if (res.status === 409 || res.status === 503) {
        const data = await res.json().catch(() => null);
        if (!owns(op)) throw new Error();
        if (data?.error === "stale" || data?.error === "unavailable") throw data.error;
      }
      if (!res.ok) throw res.status;
      if (stream) {
        const type = res.headers.get("content-type")?.split(";", 1)[0].trim().toLowerCase();
        if (type !== "text/event-stream" || !res.body) throw new Error();
        return res.body;
      }
      return res.json();
    }

    function rejection(status) {
      if (status === "stale" || status === "unavailable") return status;
      if (status === 429) return "limit";
      if (status === 409) return "busy";
      if ([400, 413, 422].includes(status)) return "invalidInput";
      if (status === 503) return "unavailable";
      return "noResponse";
    }

    async function check(inspect, draft) {
      if (!inspect) validation = null;
      preview = null;
      node("agree").checked = false;
      const op = begin("check", "checking");
      try {
        const body = inspect ? {...draft, corpus: validation.normalized} : {corpus: draft.corpus};
        const data = await request(op, inspect ? "inspect" : "validate", body);
        if (!owns(op)) return;
        if (inspect) {
          if (!matches(data)) return invalidate("stale");
          if (data.sessionID === exhaustedSession) return invalidate("limit");
          preview = data;
        } else {
          if (data?.valid !== true || !sameMix(data.normalizedCorpus, draft.corpus)) return invalidate("invalidInput");
          validation = {...draft, normalized: data.normalizedCorpus};
        }
        finish(!inspect ? "ready" : canTrain() ? "inspected" : "split");
      } catch (status) {
        if (owns(op)) invalidate(rejection(status));
      }
    }

    function validEvent(event, total) {
      return integer(event?.sequence) && event.sequence > 0 && phases.includes(event.phase) &&
        integer(event.step) && event.step <= total && (event.loss == null || Number.isFinite(event.loss)) &&
        Number.isFinite(event.elapsedSeconds) && event.elapsedSeconds >= 0;
    }

    function validHistory(snapshot) {
      const {events, artifactID, failure, phase, totalSteps} = snapshot;
      if (!Array.isArray(events) || events.length > 128 || (failure != null && !failures.includes(failure))) return false;
      if (phase === "failed" && !failure) return false;
      if (phase === "succeeded") {
        if (failure != null || !identifier(artifactID) || snapshot.step !== totalSteps) return false;
      } else if (artifactID != null) return false;
      let previous;
      for (const e of events) {
        if (!validEvent(e, totalSteps) || e.sequence > snapshot.sequence || e.step > snapshot.step ||
            e.elapsedSeconds > snapshot.elapsedSeconds) return false;
        if (previous && (e.sequence <= previous.sequence || e.step < previous.step ||
            e.elapsedSeconds < previous.elapsedSeconds)) return false;
        previous = e;
      }
      return previous?.sequence !== snapshot.sequence ||
        (previous.phase === phase && previous.step === snapshot.step);
    }

    function follows(snapshot) {
      if (!active() || snapshot.sequence < job.sequence || snapshot.step < job.step ||
          snapshot.elapsedSeconds < job.elapsedSeconds) return false;
      if (snapshot.sequence === job.sequence) {
        return snapshot.phase === job.phase && snapshot.step === job.step && (snapshot.loss ?? null) === (job.loss ?? null);
      }
      return job.phase !== "cancelling" || snapshot.phase === "cancelling" || terminal(snapshot.phase);
    }

    function accept(snapshot, fromStream = false) {
      const owner = pending || job;
      const total = pending?.recipe.hyperparameters.steps ?? job?.totalSteps;
      if (!owner || !uuid(snapshot?.jobID) || snapshot.sessionID !== owner.sessionID ||
          snapshot.requestID !== owner.requestID || (!pending && snapshot.jobID !== job.jobID) ||
          snapshot.totalSteps !== total || !validEvent(snapshot, total) || !validHistory(snapshot)) throw new Error();
      if (!pending) {
        if (fromStream && snapshot.sequence <= job.sequence) return;
        if (!follows(snapshot)) throw new Error();
      }
      pending = null;
      cancelUnknown = false;
      job = snapshot;
      renderJob();
    }

    function frame(raw) {
      const lines = [];
      let id;
      for (const line of raw.split(/\r\n|[\r\n]/)) {
        const colon = line.indexOf(":");
        const key = colon < 0 ? line : line.slice(0, colon);
        const value = colon < 0 ? "" : line.slice(colon + 1).replace(/^ /, "");
        if (key === "data") lines.push(value);
        if (key === "id" && !value.includes("\0")) id = value;
      }
      const data = lines.join("\n");
      if (!data) return;
      const snapshot = JSON.parse(data);
      if (id !== String(snapshot.sequence)) throw new Error();
      accept(snapshot, true);
    }

    function eventBuffer() {
      const decoder = new TextDecoder("utf-8", {fatal: true});
      const bytes = new Uint8Array(256 * 1024);
      let length = 0, lineStart = 0, cr = false;
      return chunk => {
        for (const byte of chunk) {
          const continuation = cr && byte === 10;
          cr = byte === 13;
          if (continuation && !length) continue;
          if (!continuation && (cr || byte === 10) && length === lineStart) {
            if (length) frame(decoder.decode(bytes.subarray(0, length)));
            if (!active()) return;
            length = lineStart = 0;
            continue;
          }
          if (length === bytes.length) throw new Error();
          bytes[length++] = byte;
          if (cr || byte === 10) lineStart = length;
        }
      };
    }

    async function readEvents(op, body) {
      const reader = body.getReader();
      try {
        const append = eventBuffer();
        while (owns(op) && active()) {
          const {value, done} = await reader.read();
          if (!owns(op)) return;
          if (done) throw new Error();
          append(value);
        }
      } finally {
        try { await reader.cancel(); } catch {}
        reader.releaseLock();
      }
    }

    async function watch(recover, attempts = 0) {
      const op = begin(recover ? "recover" : "stream", recover ? "interrupted" : "");
      const path = "jobs/" + job.jobID;
      const previous = job.sequence;
      try {
        if (recover) {
          const snapshot = await request(op, path + "?after=" + previous);
          if (!owns(op)) return;
          accept(snapshot);
          if (!active()) return finish("");
          op.kind = "stream";
          message = "";
          render();
        }
        const stream = await request(op, path + "/events?after=" + job.sequence);
        if (!owns(op)) return;
        await readEvents(op, stream);
        if (owns(op)) finish("");
      } catch (status) {
        if (!owns(op)) return;
        if ([404, 410].includes(status)) return reset("stale");
        if (status === 429) return finish("limit");
        if (job.sequence > previous) attempts = 0;
        if (attempts >= 3) return finish("offline");
        const waiting = begin("wait", "interrupted");
        timer = window.setTimeout(() => {
          if (owns(waiting) && active()) watch(true, attempts + 1);
        }, 1000 * 2 ** attempts);
      }
    }

    async function submit(action) {
      const cancel = action === "cancel";
      const op = begin(cancel ? "cancel" : "start", cancel ? "cancelling" : "sending");
      try {
        const snapshot = await request(op, cancel ? "jobs/" + job.jobID + "/cancel" : "jobs", cancel ? {} : pending);
        if (!owns(op)) return;
        accept(snapshot);
        validation = preview = null;
        node("agree").checked = false;
        if (!active()) return finish("");
        watch(false);
      } catch (status) {
        if (!owns(op)) return;
        if ([404, 410].includes(status)) return reset("stale");
        if (cancel) {
          cancelUnknown = true;
          return finish(status === 429 ? "limit" : "cancelUnknown");
        }
        if (status === 429) exhaustedSession = pending.sessionID;
        if (["stale", "unavailable", 400, 409, 413, 422, 429, 503].includes(status)) {
          pending = null;
          return invalidate(rejection(status));
        }
        finish("unknown");
      }
    }

    function perform(action) {
      if (!allowed() || node(action).disabled || window.location.hash !== "#studio") return;
      if (authPaused || !sessionStorage.getItem(TOKEN_KEY)) {
        document.getElementById("auth-banner").classList.remove("hidden");
        document.getElementById("api-key-input").focus();
        return reset("access");
      }
      if (action === "cancel" && active()) return submit(action);
      if (action === "reconnect" && active()) return watch(true);
      if (flight || active()) return;
      if (pending) {
        if (action === "retry") submit(action);
        return;
      }
      const draft = recipe();
      if (!draft) return invalidate("invalidInput");
      if (action === "validate") {
        if (!i18nCatalog.en) loadI18n();
        return check(false, draft);
      }
      if (!validation) return;
      const {normalized, ...original} = validation;
      if (JSON.stringify(original) !== JSON.stringify(draft)) return invalidate("stale");
      if (action === "inspect") return check(true, draft);
      if (action !== "start" || !canTrain() || !node("agree").checked) return;
      if (!globalThis.crypto?.randomUUID) return finish("secure");
      const {recipe: resolved, fingerprint, sessionID} = preview;
      pending = {recipe: resolved, fingerprint, sessionID, requestID: crypto.randomUUID().toUpperCase()};
      submit(action);
    }

    function navigation() {
      const selected = allowed() && window.location.hash === "#studio";
      for (const [link, current] of [[node("link"), selected], [document.getElementById("dashboard-link"), !selected]]) {
        link.classList.toggle("active", current);
        if (current) link.setAttribute("aria-current", "page");
        else link.removeAttribute("aria-current");
      }
    }

    function bind() {
      form.addEventListener("submit", event => event.preventDefault());
      const edit = () => { if (!pending && !active()) invalidate(); };
      node("edit").addEventListener("input", edit);
      node("edit").addEventListener("change", edit);
      node("agree").addEventListener("change", render);
      node("add").addEventListener("click", () => {
        if (pending || active() || rows.children.length >= 16) return;
        const row = rows.firstElementChild.cloneNode(true);
        const input = row.querySelector("[name=locator]");
        input.value = "";
        row.querySelector("[name=weight]").value = "1";
        rows.append(row);
        edit();
        input.focus();
      });
      rows.addEventListener("click", event => {
        if (!event.target.matches("[data-remove]") || pending || active() || rows.children.length <= 1) return;
        event.target.closest(".studio-row").remove();
        edit();
        node("add").focus();
      });
      for (const action of ["validate", "inspect", "start", "retry", "cancel", "reconnect"]) {
        node(action).addEventListener("click", () => perform(action));
      }
      window.addEventListener("hashchange", navigation);
      window.addEventListener("pagehide", stop);
      window.addEventListener("pageshow", event => { if (event.persisted) reset(""); });
      new MutationObserver(navigation).observe(document.documentElement, {attributes: true, attributeFilter: ["data-workspace"]});
      navigation();
      render();
    }

    return {bind, render, reset};
  })();
"""#
}
