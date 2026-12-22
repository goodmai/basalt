import Foundation

extension WebAdminAssets {
    static let simpleHTML = #"""
  <details id="simple-panel">
    <summary>
      <span class="simple-promote" data-i18n="simple.promote">Promote to Simple</span>
      <span class="simple-graduate" data-i18n="simple.graduate">Graduate to Simple</span>
    </summary>
    <p data-i18n="simple.scope">Applies to new Simple chats only. Existing chats and jobs keep running.</p>
    <dl id="simple-state" hidden>
      <dt data-i18n="simple.version">Selection version</dt><dd id="simple-version"></dd>
      <dt data-i18n="simple.current">Current choice</dt><dd id="simple-current"></dd>
    </dl>
    <div id="simple-edit" hidden>
      <div class="btn-row">
        <button class="btn btn-secondary" type="button" id="simple-model" aria-describedby="simple-loaded" data-i18n="simple.modelPreview" disabled>Preview loaded model</button>
        <bdi id="simple-loaded"></bdi>
      </div>
      <div class="btn-row">
        <label for="simple-name" data-i18n="simple.adapterName">Registered adapter name</label>
        <input id="simple-name" class="input-compact" maxlength="96" autocomplete="off" spellcheck="false" aria-describedby="simple-status" />
        <button class="btn btn-secondary" type="button" id="simple-adapter" data-i18n="simple.adapterPreview" disabled>Preview adapter</button>
      </div>
      <div class="btn-row" id="simple-preset" hidden>
        <button class="btn btn-secondary" type="button" id="simple-compose" aria-describedby="simple-active" data-i18n="simple.presetPreview" disabled>Preview active Compose preset</button>
        <bdi id="simple-active"></bdi>
      </div>
      <button class="btn btn-secondary" type="button" id="simple-rollback" data-i18n="simple.rollback" disabled>Preview rollback</button>
    </div>
    <div id="simple-review" hidden>
      <h3 id="simple-heading" tabindex="-1" aria-describedby="simple-current simple-proposed"></h3>
      <p id="simple-proposed"></p>
      <div class="btn-row">
        <button class="btn btn-primary" type="button" id="simple-confirm" data-i18n="simple.confirm" disabled>Confirm</button>
        <button class="btn btn-secondary" type="button" id="simple-cancel" data-i18n="simple.cancel" disabled>Cancel</button>
      </div>
    </div>
    <p role="status" id="simple-status" aria-live="polite"></p>
    <button class="btn btn-secondary" type="button" id="simple-refresh" data-i18n="simple.refresh">Refresh</button>
  </details>
"""#

    static let simpleCSS = #"""
html[data-workspace="simple"] #simple-panel, html[data-workspace="labs"] .simple-promote,
html:not([data-workspace="labs"]) .simple-graduate, #simple-panel [hidden] { display: none !important; }
#simple-panel {
  margin: 0 auto 12px; padding: 12px 16px; max-width: min(920px, 94%);
  border: 1px solid var(--border-subtle); border-radius: 12px; background: var(--bg-surface);
}
#simple-panel summary { font-weight: 600; cursor: pointer; }
#simple-panel summary:focus-visible, #simple-heading:focus { outline: 2px solid var(--accent); outline-offset: 3px; }
#simple-panel dt { font-weight: 600; }
#simple-panel dd { margin: 0 0 6px; }
#simple-panel .btn-row { margin-bottom: 12px; }
#simple-panel, #simple-chat { overflow-wrap: anywhere; }
#simple-panel :is(input, button) { max-width: 100%; min-width: 0; border-color: var(--text-muted); white-space: normal; }
#simple-panel :disabled { color: var(--text-muted); background: var(--bg-primary); cursor: not-allowed; }
html:not([data-workspace="simple"]) #simple-chat:not([data-bound="true"]):not([data-access="true"]),
#simple-chat:empty, #chat-error:empty, #chat-retry-assets[hidden], #chat-remove[hidden] { display: none !important; }
#chat-model-select { max-width: 80vw; }
.composer-input-row textarea { min-width: 0; }
"""#

    private static let simpleFallback: String = {
        guard let data = try? JSONEncoder().encode(WebAdminI18n.simpleEnglish) else { return "{}" }
        return String(decoding: data, as: UTF8.self)
    }()

    static let simpleJS = #"""
  const simple = (() => {
    const node = id => document.getElementById("simple-" + id);
    const path = "/admin/api/simple/selection";
    const fallback = \#(simpleFallback);
    const text = key => i18nCatalog[document.documentElement.lang]?.["simple." + key] || fallback["simple." + key] || "";
    const key = () => sessionStorage.getItem(TOKEN_KEY) || "";
    const allowed = () => ["advanced", "pro", "labs"].includes(document.documentElement.dataset.workspace);
    const part = s => typeof s === "string" && /^[A-Za-z0-9_-][A-Za-z0-9._-]{0,95}$/.test(s);
    const model = s => typeof s === "string" && s.split("/").length <= 2 && s.split("/").every(part) ? s : "local";
    const uuid = s => typeof s === "string" && /^[a-f\d]{8}(-[a-f\d]{4}){3}-[a-f\d]{12}$/i.test(s);
    let state, preview, loaded, preset, owner, flight;
    let message = "";

    function valid(item) {
      if (item == null) return true;
      if (item.modelID !== model(item.modelID) || typeof item.revision !== "string" || !/^[a-f\d]{64}$/i.test(item.revision)) return false;
      if (item.kind === "model") return item.id === item.modelID;
      return ["adapter", "compose"].includes(item.kind) && part(item.id) &&
        (item.kind !== "adapter" || !["none","base"].includes(item.id.toLowerCase()));
    }

    function same(a, b) {
      return a?.kind === b?.kind && a?.id === b?.id && a?.modelID === b?.modelID && a?.revision === b?.revision;
    }

    function checked(next) {
      if (!next || !(next.version === "empty" || uuid(next.version)) || typeof next.canRollback !== "boolean" ||
          !valid(next.current) || !valid(next.previous) || (next.canRollback ? !next.current : next.previous != null) ||
          (next.previous && same(next.current, next.previous)) || (next.version === "empty" && next.current)) throw new Error();
      return next;
    }

    function describe(item) {
      if (!item) return text("empty");
      const name = item.kind === "model" ? item.modelID : item.modelID + " · " + item.id;
      return text(item.kind) + " · " + name + " · " + item.revision;
    }

    function failure(status) {
      if (status === 401 || status === 403) return "access";
      if (status === 409) return "stale";
      if (status === 422) return "unavailable";
      if (status === 400) return "badRequest";
      if (status === 429) return "throttled";
      if (status === 503) return "busy";
      if (status >= 500) return "server";
      return "offline";
    }

    function checkOwner(op) {
      if (op.signal.aborted || op.owner !== key()) throw 401;
    }

    async function request(url, op, body, extra) {
      checkOwner(op);
      const response = await fetch(url, {
        method: body ? "POST" : "GET", signal: op.signal, cache: "no-store", mode: "same-origin", redirect: "error",
        headers: authHeaders(body ? {"Content-Type": "application/json", ...extra} : {}), body: body && JSON.stringify(body)
      });
      checkOwner(op);
      if (!response.ok) {
        if (op.owner && (response.status === 401 || response.status === 403)) onAccessDenied(op.owner);
        throw response.status;
      }
      return response;
    }

    async function read(url, op, body) {
      if (!op.owner) throw 401;
      const response = await request(url, op, body);
      const result = await response.json();
      checkOwner(op);
      return result;
    }

    async function resolve(op) {
      const shown = checked(await read(path, op));
      const next = checked(await read(path, op, {action: "resolve", version: shown.version}));
      if (next.version !== shown.version || !same(next.current, shown.current)) throw 409;
      return next;
    }

    function render() {
      const editing = state && !preview;
      const invalid = node("name").value && !part(node("name").value);
      node("state").hidden = !state;
      node("version").textContent = state?.version || "";
      node("current").textContent = state ? describe(state.current) : "";
      node("edit").hidden = !editing;
      node("loaded").textContent = loaded || text("unavailable");
      node("preset").hidden = !preset;
      node("active").textContent = preset || "";
      node("model").disabled = !!flight || !editing || !loaded;
      node("name").disabled = node("model").disabled;
      node("name").setAttribute("aria-invalid", String(!!invalid));
      node("adapter").disabled = node("name").disabled || !part(node("name").value);
      node("compose").disabled = node("model").disabled || !preset;
      node("rollback").disabled = !!flight || !editing || !state.canRollback;
      node("review").hidden = !preview;
      node("heading").textContent = text(preview?.rollback ? "prior" : "proposed");
      node("proposed").textContent = preview ? describe(preview.proposed) : "";
      node("confirm").disabled = node("cancel").disabled = !!flight || !preview;
      node("refresh").hidden = !!preview;
      node("refresh").disabled = !!flight || !!preview;
      const status = flight ? "waiting" : editing && invalid ? "invalid" : message;
      node("status").textContent = text(status);
    }

    function reset(reason = "") {
      flight?.abort();
      flight = state = preview = loaded = preset = owner = null;
      node("name").value = "";
      message = reason;
      render();
    }

    function activePreset(info, id) {
      const first = info?.models?.[0];
      if (!id || !part(info?.name) || !Array.isArray(info.pipelines) || !info.pipelines.includes("default") ||
          !Array.isArray(info.models) || info.models.length !== 1 || first?.state !== "ready" || first.refusal != null ||
          typeof first.source !== "string" || (first.source !== id && !(id === "local" && first.source.startsWith("/")))) return null;
      return info.name;
    }

    async function optional(url, op) {
      try {
        return await read(url, op);
      } catch (error) {
        if (error === 401 || error === 403) throw error;
        return null;
      }
    }

    async function refresh(op) {
      const [next, summary, compose] = await Promise.all([
        read(path, op), optional("/admin/api/overview", op), optional("/v1/compose", op)
      ]);
      checkOwner(op);
      state = checked(next);
      loaded = summary?.model_loaded === true && typeof summary.current_model_id === "string"
        ? model(summary.current_model_id) : null;
      preset = activePreset(compose, loaded);
      owner = op.owner;
      message = "";
    }

    function command(action) {
      const version = state.version;
      if (preview) return {action, version, token: preview.token};
      if (action === "rollback") return {action, version};
      const id = action === "compose" ? preset : action === "adapter" ? node("name").value : loaded;
      return {action: "preview", kind: action, modelID: loaded, id, version};
    }

    function review(data, body) {
      const rollback = body.action === "rollback";
      if (!uuid(data?.token) || data.version !== state.version || data.rollback !== rollback ||
          !valid(data.current) || !valid(data.proposed) || !same(data.current, state.current)) throw 409;
      if (rollback) {
        if (!same(data.proposed, state.previous)) throw 409;
      } else if (data.proposed?.kind !== body.kind || data.proposed.modelID !== body.modelID ||
                 data.proposed.id !== body.id || same(data.proposed, data.current)) throw 409;
      preview = data;
      message = "review";
    }

    function finish(data, action) {
      const next = checked(data);
      if (action === "confirm") {
        if (next.version === state.version || next.version === "empty" || !same(next.current, preview.proposed) ||
            next.canRollback === preview.rollback || !same(next.previous, preview.rollback ? null : state.current)) throw new Error();
        message = "committed";
      } else {
        if (next.version !== state.version || !same(next.current, state.current)) throw 409;
        message = "cancelled";
      }
      state = next;
      preview = null;
    }

    async function perform(action) {
      if (!allowed() || flight || node(action).disabled || !node("panel").open) return;
      if (action !== "refresh" && owner !== key()) return reset("access");
      if (action === "adapter" && !part(node("name").value)) return render();
      const controller = flight = new AbortController();
      const op = {owner: key(), signal: controller.signal};
      render();
      try {
        if (action === "refresh") {
          await refresh(op);
        } else {
          const body = command(action);
          const data = await read(path, op, body);
          if (flight !== controller || op.owner !== key()) throw 401;
          if (preview) finish(data, action);
          else review(data, body);
        }
      } catch (error) {
        if (controller !== flight) return;
        const reason = failure(error);
        reset(action === "confirm" && reason === "offline" ? "unknown" : reason);
        if (reason === "access") document.getElementById("auth-banner")?.classList.remove("hidden");
        if (allowed() && node("panel").open) node("refresh").focus();
      } finally {
        if (flight === controller) {
          flight = null;
          render();
        }
      }
      if (!op.signal.aborted && node("panel").open && allowed() && action !== "refresh") {
        node(preview ? "heading" : "refresh").focus();
      }
    }

    node("panel").addEventListener("toggle", () => {
      if (node("panel").open && !preview) perform("refresh");
    });
    node("name").addEventListener("input", render);
    for (const action of ["model", "adapter", "compose", "rollback", "confirm", "cancel", "refresh"]) {
      node(action).addEventListener("click", () => perform(action));
    }
    document.getElementById("api-key-save")?.addEventListener("click", () => reset());
    window.addEventListener("pagehide", () => reset());
    window.addEventListener("pageshow", event => {
      if (!event.persisted) return;
      reset();
      if (node("panel").open && allowed()) perform("refresh");
    });
    window.addEventListener("storage", event => { if (event.key === TOKEN_KEY || event.key === null) reset(); });
    return {render, reset, resolve, describe, text, failure, key, request, checkOwner};
  })();
"""#
}

extension WebAdminI18n {
    static let simpleKeys = simpleEnglish.keys.sorted()
    static let simpleEnglish: [String: String] = [
        "simple.promote": "Promote to Simple",
        "simple.graduate": "Graduate to Simple",
        "simple.scope": "Applies to new Simple chats only. Existing chats and jobs keep running.",
        "simple.version": "Selection version",
        "simple.current": "Current choice",
        "simple.proposed": "Proposed choice",
        "simple.prior": "Restore previous choice",
        "simple.empty": "No saved choice",
        "simple.model": "Model",
        "simple.adapter": "Adapter",
        "simple.compose": "Compose preset",
        "simple.modelPreview": "Preview loaded model",
        "simple.adapterName": "Registered adapter name",
        "simple.adapterPreview": "Preview adapter",
        "simple.presetPreview": "Preview active Compose preset",
        "simple.rollback": "Preview rollback",
        "simple.confirm": "Confirm",
        "simple.cancel": "Cancel",
        "simple.refresh": "Refresh",
        "simple.waiting": "Checking…",
        "simple.review": "Review the change before confirming.",
        "simple.committed": "Choice saved for new Simple chats.",
        "simple.cancelled": "Cancelled. The saved choice is unchanged.",
        "simple.access": "Connect with an administrator key on the dashboard.",
        "simple.stale": "The version changed or the preview expired. Refresh and review the selection again.",
        "simple.invalid": "Check the name. Use up to 96 Latin letters, digits, hyphens, underscores or dots. Do not start with a dot.",
        "simple.unavailable": "This revision is unavailable or incompatible. Check the loaded model, adapter or preset.",
        "simple.offline": "Unable to verify the selection. Refresh before trying again.",
        "simple.unknown": "Confirmation could not be verified. Refresh to check the saved choice.",
        "simple.chat": "This chat",
        "simple.retry": "The draft was kept. Check the request and send again.",
        "simple.pipelineError": "Compose did not return an answer.",
        "simple.unbound": "This chat has no saved selection. Connect with an administrator key on the dashboard to use one in a new chat.",
        "simple.failed": "The request failed.",
        "simple.stopped": "Stopped",
        "simple.badRequest": "The server rejected the request. Check the submitted values.",
        "simple.throttled": "Too many requests. Try again later.",
        "simple.busy": "Service unavailable. Try again later.",
        "simple.server": "The server could not complete the request.",
        "simple.attachment": "Invalid or unsupported attachment. Replace or remove the file.",
        "simple.remove": "Remove attachment",
        "simple.incomplete": "The reply was interrupted or empty.",
        "simple.retryAssets": "Reload translations and models",
    ]

    static let simpleRussian: [String: String] = [
        "simple.promote": "Выбрать для простого режима",
        "simple.graduate": "Перенести в простой режим",
        "simple.scope": "Выбор действует только для новых чатов в простом режиме. Текущие чаты и задания продолжат работу.",
        "simple.version": "Версия выбора",
        "simple.current": "Текущий выбор",
        "simple.proposed": "Предлагаемый выбор",
        "simple.prior": "Вернуть предыдущий выбор",
        "simple.empty": "Выбор не задан",
        "simple.model": "Модель",
        "simple.adapter": "Адаптер",
        "simple.compose": "Пресет Compose",
        "simple.modelPreview": "Проверить загруженную модель",
        "simple.adapterName": "Имя зарегистрированного адаптера",
        "simple.adapterPreview": "Проверить адаптер",
        "simple.presetPreview": "Проверить активный пресет Compose",
        "simple.rollback": "Проверить откат",
        "simple.confirm": "Подтвердить",
        "simple.cancel": "Отменить",
        "simple.refresh": "Обновить",
        "simple.waiting": "Идёт проверка…",
        "simple.review": "Проверьте изменения перед подтверждением.",
        "simple.committed": "Выбор сохранён для новых чатов в простом режиме.",
        "simple.cancelled": "Отменено. Выбор не изменился.",
        "simple.access": "Подключитесь с ключом администратора на панели управления.",
        "simple.stale": "Версия изменилась или срок просмотра истёк. Обновите данные и проверьте выбор заново.",
        "simple.invalid": "Проверьте имя. Допустимо до 96 латинских букв, цифр, дефисов, подчёркиваний или точек. Первый символ не может быть точкой.",
        "simple.unavailable": "Эта ревизия недоступна или несовместима. Проверьте загруженную модель, адаптер или пресет.",
        "simple.offline": "Не удалось проверить выбор. Обновите данные перед повтором.",
        "simple.unknown": "Результат подтверждения неизвестен. Обновите данные, чтобы проверить сохранённый выбор.",
        "simple.chat": "В этом чате",
        "simple.retry": "Черновик сохранён. Проверьте запрос и отправьте снова.",
        "simple.pipelineError": "Compose не вернул ответ.",
        "simple.unbound": "Этот чат работает без закреплённого выбора. Чтобы применить его в новом чате, подключитесь с ключом администратора на панели управления.",
        "simple.failed": "Не удалось выполнить запрос.",
        "simple.stopped": "Остановлено",
        "simple.badRequest": "Сервер отклонил запрос. Проверьте отправленные данные.",
        "simple.throttled": "Слишком много запросов. Повторите позже.",
        "simple.busy": "Сервис недоступен. Повторите позже.",
        "simple.server": "Сервер не смог выполнить запрос.",
        "simple.attachment": "Файл повреждён или его формат не поддерживается. Замените вложение или удалите его.",
        "simple.remove": "Убрать вложение",
        "simple.incomplete": "Получен неполный или пустой ответ.",
        "simple.retryAssets": "Загрузить переводы и модели снова",
    ]
}
