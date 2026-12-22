import Foundation

extension WebAdminAssets {
    static let auditCatalogHTML = #"""
    <details id="audit-catalog-panel" hidden>
      <summary data-i18n="auditCatalog.title">Audit methods</summary>
      <p data-i18n="auditCatalog.scope">Read-only catalog. The CLI reconciles local evidence offline, without network access or file writes. No model evaluation or safety verdict.</p>
      <button type="button" class="btn btn-secondary" id="audit-catalog-load" aria-controls="audit-catalog-result" data-i18n="auditCatalog.load">Load catalog</button>
      <p role="status" id="audit-catalog-status" aria-live="polite"></p>
      <div id="audit-catalog-result" hidden>
        <label for="audit-catalog-method" data-i18n="auditCatalog.method">Method</label>
        <select id="audit-catalog-method" class="input-compact" dir="ltr" autocomplete="off"></select>
        <p id="audit-catalog-inputs" aria-live="polite"></p>
        <details id="audit-catalog-contract">
          <summary data-i18n="auditCatalog.limits">Offline CLI requirements</summary>
          <p id="audit-catalog-limits"></p>
          <p id="audit-catalog-flags" class="mono" dir="ltr"></p>
          <p id="audit-catalog-unavailable"></p>
        </details>
      </div>
    </details>
"""#

    static let auditCatalogCSS = #"""
html:not([data-workspace="pro"]) #audit-catalog-panel, #audit-catalog-panel[hidden],
#audit-catalog-panel [hidden] { display: none !important; }
#audit-catalog-panel {
  margin: 0 auto 12px; max-width: 880px; padding: 14px 18px; border-radius: 12px;
  background: var(--bg-surface); border: 1px solid var(--border-subtle); overflow-wrap: anywhere;
}
#audit-catalog-panel summary { cursor: pointer; font-weight: 600; }
#audit-catalog-panel summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
#audit-catalog-panel p { margin: 8px 0; white-space: pre-line; }
#audit-catalog-panel p:empty { margin: 0; }
#audit-catalog-panel :is(button, select) { border-color: var(--text-muted); max-width: 100%; white-space: normal; }
#audit-catalog-panel label { display: inline-block; margin-inline-end: 6px; font-weight: 600; }
#audit-catalog-flags { background: var(--bg-elevated); border-radius: 6px; padding: 8px; }
"""#
}

extension WebAdminI18n {
    static let auditCatalogEnglish: [String: String] = [
        "auditCatalog.title": "Audit methods",
        "auditCatalog.scope": "Read-only catalog. The CLI reconciles local evidence offline, without network access or file writes. No model evaluation or safety verdict.",
        "auditCatalog.load": "Load catalog",
        "auditCatalog.loading": "Loading the catalog…",
        "auditCatalog.access": "Connect with the admin key to view the catalog.",
        "auditCatalog.secure": "Web Crypto is unavailable. Open the dashboard over HTTPS or on localhost.",
        "auditCatalog.failed": "Catalog unavailable. Reload the page and try again.",
        "auditCatalog.changed": "The server, model or settings changed. Load the catalog again.",
        "auditCatalog.total": "Entries",
        "auditCatalog.native": "Native methods",
        "auditCatalog.direct": "Methods with direct bench report input",
        "auditCatalog.method": "Method",
        "auditCatalog.limits": "Offline CLI requirements",
        "auditCatalog.version": "Catalog",
        "auditCatalog.maxBytes": "File size in bytes ≤",
        "auditCatalog.depth": "JSON depth ≤",
        "auditCatalog.revision": "Root revision in bytes ≤",
        "auditCatalog.budget": "Aggregate budget",
        "auditCatalog.keys": "Top-level input keys",
        "auditCatalog.alternative": "or",
        "auditCatalog.counts": "Compose counts only. Direct input for bench report is unavailable.",
        "auditCatalog.required": "Compose CLI requires --audit or --audit-only for this method.",
        "auditCatalog.optional": "Compose CLI accepts this method without --audit. The offline profile requires an explicit audit flag.",
        "auditCatalog.flags": "Supported flag names. Choose one name per group separated by |. Brackets mark optional flags.",
        "auditCatalog.reviewedLocalEvidence": "reviewed local evidence",
        "auditCatalog.stableRegularFile": "regular file unchanged during reading",
        "auditCatalog.nonSecretRevision": "non-secret revision",
        "auditCatalog.singleAuditTask": "one audit task",
        "auditCatalog.noDataset": "no dataset",
        "auditCatalog.noTaskGates": "no task gates",
        "auditCatalog.noSubmission": "no submission",
        "auditCatalog.unavailable": "Unavailable",
        "auditCatalog.noNativeHandler": "No native handler",
        "auditCatalog.modelEvaluation": "Model evaluation",
        "auditCatalog.submission": "Submission",
        "auditCatalog.export": "Export",
        "auditCatalog.signing": "Signing",
        "auditCatalog.noModelEvaluator": "no model evaluator",
        "auditCatalog.reportOnly": "report only",
        "auditCatalog.noApprovedSigner": "no approved signer",
        "auditCatalog.common": "Shared Compose fields",
        "auditCatalog.category.core": "Core",
        "auditCatalog.category.evidence": "Evidence",
        "auditCatalog.category.reviewed": "Reviewed",
        "auditCatalog.category.guardrails": "Guardrails",
        "auditCatalog.category.evaluation": "Evaluation",
        "auditCatalog.category.boundaryAlignment": "Boundary alignment",
        "auditCatalog.category.fineTuning": "Fine-tuning",
        "auditCatalog.category.safeguards": "Safeguards",
        "auditCatalog.category.interpretability": "Interpretability",
        "auditCatalog.category.readout": "Readout",
        "auditCatalog.category.behaviorDeception": "Behavior and deception",
        "auditCatalog.adapter": "Adapter",
    ]

    static let auditCatalogRussian: [String: String] = [
        "auditCatalog.title": "Методы аудита",
        "auditCatalog.scope": "Каталог только для чтения. CLI сверяет локальные данные без сети и записи файлов. Оценка модели и вывод о безопасности недоступны.",
        "auditCatalog.load": "Загрузить каталог",
        "auditCatalog.loading": "Загружаем каталог…",
        "auditCatalog.access": "Для просмотра каталога подключитесь с ключом администратора.",
        "auditCatalog.secure": "Web Crypto недоступен. Откройте панель по HTTPS или на localhost.",
        "auditCatalog.failed": "Каталог недоступен. Обновите страницу и повторите попытку.",
        "auditCatalog.changed": "Сервер, модель или настройки изменились. Загрузите каталог заново.",
        "auditCatalog.total": "Всего",
        "auditCatalog.native": "Встроенные методы",
        "auditCatalog.direct": "Методы с прямым вводом для bench report",
        "auditCatalog.method": "Метод",
        "auditCatalog.limits": "Требования CLI для локальной сверки",
        "auditCatalog.version": "Каталог",
        "auditCatalog.maxBytes": "Размер файла в байтах ≤",
        "auditCatalog.depth": "Глубина JSON ≤",
        "auditCatalog.revision": "Корневая ревизия в байтах ≤",
        "auditCatalog.budget": "Бюджет агрегата",
        "auditCatalog.keys": "Ключи верхнего уровня",
        "auditCatalog.alternative": "или",
        "auditCatalog.counts": "Только счётчики Compose. Прямой ввод для bench report недоступен.",
        "auditCatalog.required": "Для этого метода в Compose CLI нужен флаг --audit или --audit-only.",
        "auditCatalog.optional": "Compose CLI принимает этот метод и без --audit. Для офлайн-режима нужен явный флаг аудита.",
        "auditCatalog.flags": "Поддерживаемые флаги. В каждой группе с | выберите одно имя. В скобках указаны необязательные флаги.",
        "auditCatalog.reviewedLocalEvidence": "проверенные локальные данные",
        "auditCatalog.stableRegularFile": "обычный файл без изменений во время чтения",
        "auditCatalog.nonSecretRevision": "несекретная ревизия",
        "auditCatalog.singleAuditTask": "одна задача аудита",
        "auditCatalog.noDataset": "без набора данных",
        "auditCatalog.noTaskGates": "без порогов для задачи",
        "auditCatalog.noSubmission": "без отправки",
        "auditCatalog.unavailable": "Недоступно",
        "auditCatalog.noNativeHandler": "Нет встроенного обработчика",
        "auditCatalog.modelEvaluation": "Оценка на модели",
        "auditCatalog.submission": "Отправка",
        "auditCatalog.export": "Экспорт",
        "auditCatalog.signing": "Подпись",
        "auditCatalog.noModelEvaluator": "нет оценщика модели",
        "auditCatalog.reportOnly": "только отчёт",
        "auditCatalog.noApprovedSigner": "нет утверждённого подписанта",
        "auditCatalog.common": "Общие поля Compose",
        "auditCatalog.category.core": "Основные",
        "auditCatalog.category.evidence": "Данные",
        "auditCatalog.category.reviewed": "Рассмотренные",
        "auditCatalog.category.guardrails": "Ограничения",
        "auditCatalog.category.evaluation": "Оценка",
        "auditCatalog.category.boundaryAlignment": "Согласование границ",
        "auditCatalog.category.fineTuning": "Дообучение",
        "auditCatalog.category.safeguards": "Меры защиты",
        "auditCatalog.category.interpretability": "Интерпретируемость",
        "auditCatalog.category.readout": "Считывание",
        "auditCatalog.category.behaviorDeception": "Поведение и обман",
        "auditCatalog.adapter": "Адаптер",
    ]
}
