import Foundation

extension WebAdminAssets {
    static let historyHTML = #"""
      <details class="benchmark-history" id="benchmark-history">
        <summary data-i18n="history.title">Benchmark History</summary>
        <div class="history-controls">
          <label><span>A · <span data-i18n="history.baseline">Baseline</span></span><select class="input-compact" id="history-baseline"></select></label>
          <label><span>B · <span data-i18n="history.candidate">Candidate</span></span><select class="input-compact" id="history-candidate"></select></label>
          <button type="button" class="btn btn-secondary" id="history-refresh" data-i18n="history.refresh">Refresh</button>
        </div>
        <div id="history-comparison" aria-live="polite"></div>
      </details>
"""#

    static let historyCSS = #"""
.benchmark-history { container-type: inline-size; min-width: 0; margin-top: 16px; }
.benchmark-history summary { cursor: pointer; font-weight: 600; }
.history-controls { display: flex; align-items: end; flex-wrap: wrap; gap: 12px; margin: 14px 0; }
.history-controls label { display: grid; gap: 6px; flex: 1 1 220px; min-width: 0; }
.history-controls select { width: 100%; min-width: 0; text-overflow: ellipsis; }
#history-comparison { overflow-x: auto; font-variant-numeric: tabular-nums; }
#history-comparison td { text-align: right; white-space: nowrap; }
#history-comparison th:not(:first-child) { text-align: right; }
#history-comparison table { margin-bottom: 8px; }
@container (max-width: 460px) {
  #history-comparison :is(th, td) { padding-inline: 4px; }
  #history-comparison th[abbr] span { display: none; }
  #history-comparison th[abbr]::after { content: attr(abbr); }
}
"""#

    static let historyJS = #"""
  let historyVersion = 0;
  let historyData = null;
  let historyFailure = "";
  const historyPanel = document.getElementById("benchmark-history");
  const historySelectors = ["baseline", "candidate"].map(id => document.getElementById("history-" + id));

  function historyText(key) {
    const locale = document.documentElement.lang;
    return (i18nCatalog[locale] || i18nCatalog.en || {})["history." + key] || "";
  }

  function clearHistory(reason) {
    historyVersion++;
    historyData = null;
    historyFailure = reason;
    for (const select of historySelectors) select.replaceChildren();
    document.getElementById("benchmark-output").replaceChildren();
    renderHistory();
  }

  function runKey(run) { return JSON.stringify([run.id, run.timestamp]); }

  function renderHistory() {
    if (!historyPanel) return;
    const out = document.getElementById("history-comparison");
    out.replaceChildren();
    if (historyFailure) { out.textContent = historyText(historyFailure); return; }
    if (!historyData) return;
    for (const select of historySelectors) {
      const current = select.value;
      select.replaceChildren(new Option(historyText("select"), ""));
      for (const run of historyData.runs) {
        const name = run.execution?.runtime_model || historyText("unknown");
        const date = new Date(run.timestamp * 1000).toLocaleString(document.documentElement.lang);
        select.add(new Option([run.id, name, run.suite, date].join(" · "), runKey(run)));
      }
      select.value = historyData.runs.some(run => runKey(run) === current) ? current : "";
    }
    const pair = historyData.comparison;
    if (!pair || !historySelectors.every(select => select.value)) {
      out.textContent = historyText(historyData.runs.length ? "choose" : "empty");
      return;
    }
    if (pair.reason) out.textContent = historyText(pair.reason);
    if (!pair.metrics.length) return;
    const table = document.createElement("table");
    table.className = "bench-table";
    const header = table.createTHead().insertRow();
    for (const [key, short] of [["metric", ""], ["baseline", "A"], ["candidate", "B"], ["change", "Δ"]]) {
      const cell = document.createElement("th");
      cell.scope = "col";
      const label = document.createElement("span");
      label.textContent = historyText(key);
      if (short) {
        cell.abbr = short;
        cell.setAttribute("aria-label", label.textContent);
      }
      cell.append(label);
      header.append(cell);
    }
    const body = table.createTBody();
    for (const metric of pair.metrics) {
      const row = body.insertRow();
      const label = document.createElement("th");
      label.scope = "row";
      label.textContent = historyText(metric.kind);
      row.append(label);
      for (const key of ["baseline", "candidate", "delta"]) {
        const value = metric[key];
        row.insertCell().textContent = Number.isFinite(value)
          ? value.toLocaleString(document.documentElement.lang, { maximumSignificantDigits: 5, signDisplay: key === "delta" ? "exceptZero" : "auto" })
          : "—";
      }
    }
    out.append(table, document.createTextNode(historyText("points")));
  }

  async function refreshHistory() {
    if (!historyPanel?.open) return;
    const version = ++historyVersion;
    const [first, second] = historySelectors.map(select => historyData?.runs.find(run => runKey(run) === select.value));
    const query = new URLSearchParams();
    if (first && second && first.id !== second.id && historyData.session) {
      query.set("session", historyData.session);
      query.set("baseline", first.id);
      query.set("candidate", second.id);
    }
    const previous = historyData?.session;
    if (historyData) historyData.comparison = null;
    document.getElementById("history-comparison").replaceChildren();
    try {
      const path = "/admin/api/benchmarks" + (query.size ? "?" + query : "");
      const response = await apiFetch(path, {cache: "no-store"});
      if (version !== historyVersion) return;
      if (!response.ok) throw new Error();
      const data = await response.json();
      if (version !== historyVersion) return;
      if (!Array.isArray(data.runs)) throw new Error();
      if (!data.session || data.session !== previous) {
        historySelectors.forEach(select => { select.value = ""; });
        data.comparison = null;
      }
      historyData = data;
      historyFailure = "";
      renderHistory();
    } catch {
      if (version === historyVersion) clearHistory("offline");
    }
  }
"""#
}

extension WebAdminI18n {
    static let historyKeys: [String] = [
        "history.title",
        "history.refresh",
        "history.access",
        "history.offline",
        "history.empty",
        "history.baseline",
        "history.candidate",
        "history.select",
        "history.choose",
        "history.unknown",
        "history.identity",
        "history.workload",
        "history.invalid",
        "history.metric",
        "history.suite",
        "history.model",
        "history.rates",
        "history.change",
        "history.points",
        "history.prefill",
        "history.decode",
        "history.latency",
        "history.cache",
        "history.nonempty",
        "history.responses",
    ]

    static let historyEnglish: [String: String] = [
        "history.title": "Benchmark History",
        "history.refresh": "Refresh",
        "history.access": "Admin access required",
        "history.offline": "Benchmark history unavailable",
        "history.empty": "No runs in this session",
        "history.baseline": "Baseline",
        "history.candidate": "Candidate",
        "history.select": "Choose a run",
        "history.choose": "Choose two different runs",
        "history.unknown": "Model unconfirmed",
        "history.identity": "Execution details unavailable",
        "history.workload": "Different benchmark settings",
        "history.invalid": "Invalid measurements",
        "history.metric": "Metric",
        "history.suite": "Suite",
        "history.model": "Model",
        "history.rates": "Input rate uses time to first token. Output rate includes that wait.",
        "history.change": "Change",
        "history.points": "Input rate uses time to first token. Output rate includes that wait. Changes in percentages use percentage points.",
        "history.prefill": "Input (tok/s)",
        "history.decode": "Output (tok/s)",
        "history.latency": "First token (ms)",
        "history.cache": "Cache hit rate (%)",
        "history.nonempty": "Nonempty responses (%)",
        "history.responses": "Response check",
    ]

    static let historyRussian: [String: String] = [
        "history.title": "История замеров",
        "history.refresh": "Обновить",
        "history.access": "Нужен доступ администратора",
        "history.offline": "История замеров недоступна",
        "history.empty": "В этом сеансе пока нет замеров",
        "history.baseline": "Базовый",
        "history.candidate": "Сравниваемый",
        "history.select": "Выберите замер",
        "history.choose": "Выберите два разных замера",
        "history.unknown": "Модель не подтверждена",
        "history.identity": "Недостаточно данных о запуске",
        "history.workload": "Настройки замеров различаются",
        "history.invalid": "Некорректные результаты замеров",
        "history.metric": "Метрика",
        "history.suite": "Набор",
        "history.model": "Модель",
        "history.rates": "Скорость ввода рассчитана по времени до первого токена, вывода — по полному времени запроса.",
        "history.change": "Изменение",
        "history.points": "Скорость ввода рассчитана по времени до первого токена, вывода — по полному времени запроса. Разница долей указана в процентных пунктах.",
        "history.prefill": "Ввод (ток/с)",
        "history.decode": "Вывод (ток/с)",
        "history.latency": "Первый токен (мс)",
        "history.cache": "Попадания в кеш (%)",
        "history.nonempty": "Непустые ответы (%)",
        "history.responses": "Проверка ответов",
    ]
}
