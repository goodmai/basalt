import Foundation

extension WebAdminAssets {
    static let modelFilterHTML = #"""
<details id="model-library" class="model-library">
  <summary data-i18n="models.title">Models</summary>
  <div class="btn-row">
    <button type="button" class="pill active" aria-pressed="true" data-source="local" data-i18n="models.local">On server</button>
    <button type="button" class="pill" aria-pressed="false" data-source="hub" data-i18n="models.hub">Hugging Face Hub</button>
  </div>
  <form autocomplete="off">
    <div class="model-fields">
      <label class="field"><span data-i18n="models.q">Model name</span><input name="q" type="search" placeholder="Glimmer" /></label>
      <label class="field"><span data-i18n="models.author">Author</span><input name="author" type="text" placeholder="mlx-community" /></label>
      <label class="field"><span data-i18n="models.quant">Quantization</span><input name="quant" type="text" placeholder="4bit, macaq" /></label>
    </div>
    <details class="model-advanced">
      <summary data-i18n="models.more">More filters</summary>
      <p data-i18n="models.help">Separate authors and quantizations with commas. Use .. for ranges.</p>
      <div class="model-fields">
        <label class="field"><span data-i18n="models.bits">Bits</span><input name="bits" type="text" placeholder="2..4" /></label>
        <label class="field"><span data-i18n="models.params">Parameters</span><input name="params" type="text" placeholder="7B..35B" /></label>
        <label class="field"><span data-i18n="models.size">Size</span><input name="size" type="text" placeholder="&lt;=16GB" /></label>
        <label class="field"><span data-i18n="models.after">Modified since</span><input name="after" type="text" placeholder="30d" /></label>
        <label class="field"><span data-i18n="models.before">Modified through</span><input name="before" type="text" placeholder="2026-12-31" /></label>
      </div>
    </details>
    <div class="model-fields model-sort">
      <label class="field"><span data-i18n="models.sort">Sort by</span>
        <select name="sort">
          <option value="" data-i18n="models.default">Default</option>
          <option value="name" data-i18n="models.q">Model name</option>
          <option value="date" data-i18n="models.date">Date</option>
          <option value="params" data-i18n="models.params">Parameters</option>
          <option value="bits" data-i18n="models.bits">Bits</option>
          <option value="size" data-i18n="models.size">Size</option>
          <option value="likes" data-hub-only disabled hidden data-i18n="models.likes">Likes</option>
          <option value="downloads" data-hub-only disabled hidden data-i18n="models.downloads">Downloads</option>
        </select>
      </label>
      <label class="field"><span data-i18n="models.direction">Direction</span>
        <select name="direction" disabled>
          <option value="" data-i18n="models.default">Default</option>
          <option value="asc" data-i18n="models.asc">Ascending</option>
          <option value="desc" data-i18n="models.desc">Descending</option>
        </select>
      </label>
      <label class="model-fits"><input type="checkbox" name="fits_ram" value="true" /> <span data-i18n="models.fits">Fits in memory</span></label>
    </div>
    <div class="btn-row">
      <button type="submit" class="btn btn-primary" data-i18n="models.search">Search</button>
      <button type="button" data-reset class="btn btn-secondary" data-i18n="models.clear">Reset filters</button>
    </div>
  </form>
  <p role="status" aria-live="polite"></p>
  <ul class="model-matches"></ul>
</details>
"""#

    static let modelFilterCSS = #"""
.model-library {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 12px;
  padding: 14px 16px;
  margin-bottom: 16px;
}
.model-library summary { cursor: pointer; font-weight: 600; width: fit-content; }
.model-library > .btn-row { margin: 16px 0 12px; }
.model-library .btn-row { display: flex; flex-wrap: wrap; gap: 8px; }
.model-library :is(input, select) { min-width: 0; }
.model-library button:disabled { opacity: 0.6; cursor: wait; }
.model-fields { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(204px, 100%), 1fr)); gap: 0 12px; }
.model-sort { align-items: center; margin: 14px 0 6px; }
.model-fits { display: flex; align-items: center; gap: 6px; }
.model-advanced { padding: 8px 0; border-block: 1px solid var(--border-subtle); }
.model-advanced .model-fields { grid-template-columns: repeat(auto-fit, minmax(min(158px, 100%), 1fr)); }
.model-advanced summary { color: var(--accent); }
.model-library p, .model-matches small { color: var(--text-muted); font-size: 13px; overflow-wrap: anywhere; }
.model-library p.model-error { color: var(--danger); }
.model-matches { list-style: none; padding: 0; margin: 0; overflow-y: auto; max-height: 45vh; }
.model-matches li {
  border-top: 1px solid var(--border-subtle);
  padding: 12px 0;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
}
.model-matches li > div { min-width: 0; overflow-wrap: anywhere; }
.model-matches li > span { color: var(--text-muted); }
.model-matches small { display: block; margin-top: 4px; }
"""#
}

extension WebAdminAssets {
    private static let modelFilterFallback: String = {
        guard let data = try? JSONEncoder().encode(WebAdminI18n.modelFilterEnglish) else { return "{}" }
        return String(decoding: data, as: UTF8.self)
    }()

    static let modelFilterJS = #"""
  const modelLibrary = (() => {
    const panel = document.getElementById("model-library");
    const form = panel?.querySelector?.("form");
    if (!form?.elements) return null;
    const field = name => form.elements.namedItem(name);
    const status = panel.querySelector("[role=status]");
    const list = panel.querySelector(".model-matches");
    const sources = panel.querySelectorAll("[data-source]");
    const fallback = \#(modelFilterFallback);
    const text = id => i18nCatalog[document.documentElement.lang]?.["models." + id] || fallback["models." + id];
    const validID = id => typeof id === "string" && !id.includes("..") &&
      /^[A-Za-z0-9][\w.-]{0,95}\/[A-Za-z0-9][\w.-]{0,95}$/.test(id);
    let hub = false, rows = [], state = "localHint", detail = "", search, action;

    function syncFields() {
      form.querySelectorAll("[data-hub-only]").forEach(option => {
        option.disabled = option.hidden = !hub;
        if (!hub && option.selected) field("sort").value = "";
      });
      field("direction").disabled = !field("sort").value;
      if (field("direction").disabled) field("direction").value = "";
      sources.forEach(button => {
        const active = (button.dataset.source === "hub") === hub;
        button.setAttribute("aria-pressed", String(active));
        button.classList.toggle("active", active);
      });
    }

    function query() {
      const pairs = [];
      for (const [name, raw] of new FormData(form)) {
        const value = raw.trim();
        if (value) pairs.push(name + "=" + encodeURIComponent(value));
      }
      if (hub) pairs.push("limit=12");
      return (hub ? "/v1/models/hub" : "/v1/models") + (pairs.length ? "?" + pairs.join("&") : "");
    }

    function label(tag, value) {
      const node = document.createElement(tag);
      node.textContent = value;
      return node;
    }

    function facets(row) {
      const parts = [row.quantization];
      if (row.bits > 0) parts.push(row.bits + "-bit");
      if (row.parameter_billions > 0) parts.push(row.parameter_billions + "B");
      if (row.size_bytes > 0) parts.push((row.size_bytes / 1e9).toLocaleString(undefined, {maximumFractionDigits: 2}) + " GB");
      if (typeof row.modified_at === "string") parts.push(row.modified_at.slice(0, 10));
      if (hub && Number.isFinite(row.downloads)) parts.push("↓ " + row.downloads);
      if (hub && Number.isFinite(row.likes)) parts.push("♥ " + row.likes);
      return parts.filter(Boolean).join(" · ");
    }

    function result(row) {
      const id = hub ? row.id : row.display_name || row.id;
      const item = document.createElement("li"), body = document.createElement("div");
      body.append(label("bdi", id), label("small", facets(row)));
      item.append(body);
      if (row.is_loaded || row.downloaded) {
        item.append(label("span", text(row.is_loaded ? "loaded" : "downloaded")));
      } else if (validID(id)) {
        const button = label("button", text(hub ? "download" : "load"));
        button.type = "button";
        button.className = "btn btn-secondary";
        button.disabled = !!action;
        button.addEventListener("click", () => mutate(row, id));
        item.append(button);
      }
      return item;
    }

    function render() {
      status.textContent = [text(state), detail].filter(Boolean).join(" · ");
      status.classList.toggle("model-error", ["failure", "unavailable", "invalid"].includes(state));
      list.replaceChildren(...rows.map(result));
    }

    function show(key, extra = "") {
      state = key;
      detail = extra;
      render();
    }

    function clearResults() {
      search?.abort();
      search = null;
      rows = [];
      syncFields();
      if (!action) show(authPaused ? "key" : hub ? "hubHint" : "localHint");
      else render();
    }

    async function find() {
      if (action) return;
      clearResults();
      if (authPaused) return;
      const request = search = new AbortController(), account = accountVersion;
      const current = () => search === request && account === accountVersion;
      show("searching");
      try {
        const res = await apiFetch(query(), {signal: request.signal, cache: "no-store", redirect: "error"});
        if (!current()) return;
        if (!res.ok) return show(res.status === 400 ? "invalid" : "unavailable");
        const data = (await res.json()).data;
        if (!current()) return;
        if (!Array.isArray(data) || data.some(row => typeof row?.id !== "string")) return show("unavailable");
        rows = data;
        show(rows.length ? "count" : "empty", rows.length || "");
      } catch {
        if (current()) show("unavailable");
      } finally {
        if (current()) search = null;
      }
    }

    async function mutate(row, id) {
      if (authPaused || action || !rows.includes(row)) return;
      const download = hub, account = accountVersion;
      if (!window.confirm(text(download ? "confirmDownload" : "confirmLoad") + "\n" + id)) return;
      const request = action = new AbortController();
      const current = () => action === request && account === accountVersion;
      show(download ? "downloading" : "loading", id);
      try {
        const res = await apiFetch(download ? "/v1/models/download" : "/v1/models/load", {
          method: "POST", redirect: "error", signal: request.signal,
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify(download ? {model: id, stream: false} : {model: id})
        });
        if (!current()) return;
        const data = res.ok ? await res.json() : null;
        if (!current()) return;
        const done = download ? "downloaded" : "loaded";
        if (data?.status !== done || data.display_name !== id) return show("failure", id);
        if (download) row.downloaded = true;
        else {
          rows.forEach(item => { if (!item.task) item.is_loaded = item === row; });
          refreshOverview();
        }
        show(done, id);
      } catch {
        if (current()) show("failure", id);
      } finally {
        if (current()) {
          action = null;
          render();
        }
      }
    }

    function selectSource(useHub) {
      hub = useHub;
      clearResults();
      if (!hub && panel.open) find();
    }

    sources.forEach(button => button.addEventListener("click", () => selectSource(button.dataset.source === "hub")));
    form.addEventListener("input", clearResults);
    form.addEventListener("submit", event => { event.preventDefault(); find(); });
    form.querySelector("[data-reset]").addEventListener("click", () => {
      form.reset();
      selectSource(hub);
    });
    panel.addEventListener("toggle", () => { if (panel.open && !hub) find(); });
    syncFields();
    return {
      render,
      reauthorize() { if (panel.open) find(); },
      reset(reason) {
        action?.abort();
        action = null;
        hub = false;
        form.reset();
        clearResults();
        if (reason === "access") show("key");
      }
    };
  })();
"""#
}

extension WebAdminI18n {
    static let modelFilterEnglish = [
        "models.title": "Models",
        "models.local": "On server",
        "models.hub": "Hugging Face Hub",
        "models.q": "Model name",
        "models.author": "Author",
        "models.quant": "Quantization",
        "models.bits": "Bits",
        "models.params": "Parameters",
        "models.size": "Size",
        "models.after": "Modified since",
        "models.before": "Modified through",
        "models.fits": "Fits in memory",
        "models.sort": "Sort by",
        "models.direction": "Direction",
        "models.default": "Default",
        "models.date": "Date",
        "models.downloads": "Downloads",
        "models.likes": "Likes",
        "models.asc": "Ascending",
        "models.desc": "Descending",
        "models.search": "Search",
        "models.clear": "Reset filters",
        "models.more": "More filters",
        "models.load": "Load",
        "models.download": "Download",
        "models.loaded": "Loaded",
        "models.downloaded": "Downloaded",
        "models.loading": "Loading model…",
        "models.downloading": "Downloading…",
        "models.searching": "Searching…",
        "models.count": "Models found",
        "models.empty": "No matching models",
        "models.unavailable": "Could not fetch models. Retry the search.",
        "models.invalid": "Check the filters, including ranges and dates.",
        "models.failure": "Could not complete the request. Check the model and retry.",
        "models.confirmLoad": "Switch the active server model?",
        "models.confirmDownload": "Download this model to the server?",
        "models.hubHint": "Search the Hub to see up to 12 results.",
        "models.localHint": "Search to apply these filters.",
        "models.key": "Enter an API key to manage models.",
        "models.help": "Separate authors and quantizations with commas. Use .. for ranges.",
    ]

    static let modelFilterRussian = [
        "models.title": "Модели",
        "models.local": "На сервере",
        "models.hub": "Hugging Face Hub",
        "models.q": "Название модели",
        "models.author": "Автор",
        "models.quant": "Квантизация",
        "models.bits": "Биты",
        "models.params": "Параметры",
        "models.size": "Размер",
        "models.after": "Изменена с",
        "models.before": "Изменена по",
        "models.fits": "Помещается в память",
        "models.sort": "Сортировать по",
        "models.direction": "Порядок",
        "models.default": "По умолчанию",
        "models.date": "Дата",
        "models.downloads": "Скачивания",
        "models.likes": "Отметки «Нравится»",
        "models.asc": "По возрастанию",
        "models.desc": "По убыванию",
        "models.search": "Найти",
        "models.clear": "Сбросить фильтры",
        "models.more": "Ещё фильтры",
        "models.load": "Загрузить в память",
        "models.download": "Скачать",
        "models.loaded": "В памяти",
        "models.downloaded": "Скачана",
        "models.loading": "Загружаем модель в память…",
        "models.downloading": "Скачиваем…",
        "models.searching": "Идёт поиск…",
        "models.count": "Найдено моделей",
        "models.empty": "Подходящих моделей нет",
        "models.unavailable": "Не удалось получить модели. Повторите поиск.",
        "models.invalid": "Проверьте фильтры, включая диапазоны и даты.",
        "models.failure": "Не удалось выполнить запрос. Проверьте модель и повторите попытку.",
        "models.confirmLoad": "Сменить активную модель сервера?",
        "models.confirmDownload": "Скачать эту модель на сервер?",
        "models.hubHint": "Выполните поиск на Hub. Будет показано до 12 результатов.",
        "models.localHint": "Нажмите «Найти», чтобы применить фильтры.",
        "models.key": "Введите ключ API для управления моделями.",
        "models.help": "Разделяйте авторов и варианты квантизации запятыми. Для диапазона используйте две точки.",
    ]
}
