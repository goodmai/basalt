import BasaltCore
import Foundation

extension WebAdminAssets {
    static let composeBlocksHTML = #"""
    <details id="compose-blocks">
      <summary data-i18n="blocks.title">Compose · block editor</summary>
      <section>
        <p data-i18n="blocks.note">Drag or use Move up and Move down to arrange the view. Connections determine execution order.</p>
        <div class="blocks-controls">
          <label class="field"><span data-i18n="blocks.name">Project name</span><input id="blocks-name" maxlength="128" autocomplete="off"></label>
          <label class="field"><span data-i18n="blocks.kind">New block</span><select id="blocks-kind"></select></label>
          <button id="blocks-add" type="button" class="btn btn-secondary" data-i18n="blocks.add">Add block</button>
        </div>
        <div class="blocks-work">
          <ol id="blocks-list"></ol>
          <fieldset id="blocks-selection" hidden>
            <legend id="blocks-label"></legend>
            <label class="field"><span data-i18n="blocks.reference">Model or reference</span><input id="blocks-reference" autocomplete="off" spellcheck="false"></label>
            <div class="btn-row">
              <button id="blocks-up" type="button" class="btn btn-secondary" data-i18n="blocks.up">Move up</button>
              <button id="blocks-down" type="button" class="btn btn-secondary" data-i18n="blocks.down">Move down</button>
              <button id="blocks-remove" type="button" class="btn btn-secondary" data-i18n="blocks.remove">Remove block</button>
            </div>
            <h3 data-i18n="blocks.links">Incoming connections</h3>
            <div class="blocks-controls">
              <label class="field"><span data-i18n="blocks.from">Input from</span><select id="blocks-from"></select></label>
              <button id="blocks-connect" type="button" class="btn btn-secondary" data-i18n="blocks.connect">Connect</button>
            </div>
            <p data-i18n="blocks.editHelp">Enter an optional condition such as route=approved.</p>
            <div id="blocks-links"></div>
          </fieldset>
        </div>
        <div class="btn-row">
          <button id="blocks-validation" type="button" class="btn btn-primary" data-i18n="blocks.validation">Check blocks</button>
          <button id="blocks-dry" type="button" class="btn btn-secondary" data-i18n="blocks.dry">Check against deployment</button>
          <button id="blocks-stop" type="button" class="btn btn-secondary" data-i18n="blocks.stop">Stop check</button>
        </div>
        <p id="blocks-message" role="status" aria-live="polite" tabindex="-1"></p>
        <p id="blocks-impact" hidden></p>
        <div id="blocks-result" hidden>
          <h3 data-i18n="blocks.source">Compiled YAML</h3>
          <p id="blocks-sequence"></p>
          <pre id="blocks-source" tabindex="0"></pre>
        </div>
        <section id="blocks-pro">
          <p data-i18n="blocks.copyHelp">Start from a checked graph or paste Compose v3 YAML. Source stays here until you accept a replacement.</p>
          <label class="field"><span data-i18n="blocks.draft">Pro · YAML draft</span><textarea id="blocks-draft" spellcheck="false" autocomplete="off" rows="8" maxlength="262144"></textarea></label>
          <div class="btn-row">
            <button id="blocks-edit" type="button" class="btn btn-secondary" data-i18n="blocks.edit">Edit a copy</button>
            <button id="blocks-import" type="button" class="btn btn-secondary" data-i18n="blocks.import">Compare with blocks</button>
            <button id="blocks-discard" type="button" class="btn btn-secondary" data-i18n="blocks.discard">Clear draft</button>
          </div>
          <div id="blocks-review" hidden>
            <p data-i18n="blocks.different">Review the draft before replacing the blocks. YAML does not include layout or display labels.</p>
            <pre id="blocks-diff" tabindex="0"></pre>
            <div class="btn-row">
              <button id="blocks-change" type="button" class="btn btn-primary" data-i18n="blocks.change">Replace blocks</button>
              <button id="blocks-keep" type="button" class="btn btn-secondary" data-i18n="blocks.keep">Keep blocks</button>
            </div>
          </div>
        </section>
      </section>
    </details>
"""#

    static let composeBlocksCSS = #"""
html:not([data-workspace="advanced"]):not([data-workspace="pro"]) #compose-blocks,
html:not([data-workspace="pro"]) #blocks-pro, html:has(#studio:target) #compose-blocks,
#compose-blocks [hidden] { display: none; }
#compose-blocks { max-width: 1000px; padding: 0 16px 16px; margin: auto; overflow-wrap: anywhere; }
#compose-blocks summary { font-weight: 650; padding: 12px; cursor: pointer; border: 1px solid var(--border-subtle); border-radius: 12px; background: var(--bg-surface); }
#compose-blocks :is(summary, pre):focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
#compose-blocks > section { padding: 14px; background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: 12px; }
#compose-blocks .blocks-work { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 3fr); gap: 16px; margin: 18px 0; }
#compose-blocks .blocks-controls { display: flex; flex-wrap: wrap; align-items: end; gap: 10px; }
#compose-blocks .blocks-controls .field { flex: 1 1 180px; margin: 0; }
#compose-blocks :is(.field,fieldset,.btn,select,input,textarea) { min-width: 0; max-width: 100%; }
#compose-blocks :is(fieldset,input,textarea,select,.btn-secondary) { border: 1px solid var(--text-muted); }
#compose-blocks fieldset { border-radius: 12px; }
#compose-blocks .btn { padding: 9px 12px; white-space: normal; overflow-wrap: anywhere; }
#compose-blocks .btn:disabled { background: var(--bg-elevated); color: var(--text-muted); cursor: not-allowed; }
#compose-blocks :is([aria-invalid="true"], .btn[aria-invalid="true"]) { border: 2px solid var(--danger); }
#blocks-list { margin: 0; padding-inline-start: 24px; }
#blocks-list li { margin-bottom: 8px; }
#blocks-list .btn { width: 100%; text-align: start; }
#blocks-list [aria-pressed="true"] { border-color: var(--accent); color: var(--accent); background: var(--bg-primary); }
#blocks-links .blocks-controls { margin-top: 12px; }
#blocks-pro { border-top: 1px solid var(--border-subtle); }
#compose-blocks :is(pre, textarea) { box-sizing: border-box; white-space: pre-wrap; overflow: auto; max-height: 340px; font: 13px/1.6 ui-monospace, monospace; }
#compose-blocks pre { border-radius: 8px; background: var(--bg-elevated); padding: 12px; }
#blocks-message { font-weight: 600; }
@media (max-width: 660px) { #compose-blocks .blocks-work { grid-template-columns: minmax(0, 1fr); } }
"""#
}

extension WebAdminI18n {
    static let composeBlocksEnglish: [String: String] = [
        "blocks.title": "Compose · block editor",
        "blocks.note": "Drag or use Move up and Move down to arrange the view. Connections determine execution order.",
        "blocks.name": "Project name",
        "blocks.kind": "New block",
        "blocks.add": "Add block",
        "blocks.model": "Model",
        "blocks.router": "Router",
        "blocks.guardrail": "Approval",
        "blocks.tool": "Tool",
        "blocks.rag": "Memory",
        "blocks.output": "Output",
        "blocks.up": "Move up",
        "blocks.down": "Move down",
        "blocks.remove": "Remove block",
        "blocks.reference": "Model or reference",
        "blocks.connect": "Connect",
        "blocks.disconnect": "Disconnect",
        "blocks.from": "Input from",
        "blocks.links": "Incoming connections",
        "blocks.condition": "Condition (optional)",
        "blocks.cycle": "This connection would create a cycle.",
        "blocks.validation": "Check blocks",
        "blocks.dry": "Check against deployment",
        "blocks.source": "Compiled YAML",
        "blocks.sequence": "Execution order",
        "blocks.edit": "Edit a copy",
        "blocks.draft": "Pro · YAML draft",
        "blocks.import": "Compare with blocks",
        "blocks.change": "Replace blocks",
        "blocks.keep": "Keep blocks",
        "blocks.different": "Review the draft before replacing the blocks. YAML does not include layout or display labels.",
        "blocks.equal": "The execution plan already matches.",
        "blocks.imported": "Updated the local editor. The deployment is unchanged.",
        "blocks.loading": "Checking…",
        "blocks.valid": "The server parsed this YAML. Nothing has been deployed.",
        "blocks.failed": "Check the graph and try again.",
        "blocks.unavailable": "This server cannot perform that check.",
        "blocks.access": "Enter the administrator key to run checks.",
        "blocks.limit": "Document or graph exceeds the editor limit.",
        "blocks.loss": "This YAML cannot be imported without changes. Your draft is intact.",
        "blocks.invalid": "Check the highlighted block or connection.",
        "blocks.badName": "Choose a project name using letters, numbers, dots, hyphens or underscores.",
        "blocks.missing": "Add a model and an output, then check the graph.",
        "blocks.sensitive": "Remove credentials and other sensitive values before compiling.",
        "blocks.stale": "The deployment changed. Run the check again.",
        "blocks.ready": "Dry run complete. The deployment is unchanged.",
        "blocks.refused": "The server declined this change.",
        "blocks.restart": "A restart would be required.",
        "blocks.added": "Load",
        "blocks.removed": "Unload",
        "blocks.reloaded": "Reload",
        "blocks.kept": "Retain",
        "blocks.pipelines": "Pipelines",
        "blocks.switches": "Chat model would change",
        "blocks.line": "Line",
        "blocks.discard": "Clear draft",
        "blocks.copyHelp": "Start from a checked graph or paste Compose v3 YAML. Source stays here until you accept a replacement.",
        "blocks.unverified": "Current blocks have no checked YAML. Accepting will replace them.",
        "blocks.count": "Warnings",
        "blocks.editHelp": "Enter an optional condition such as route=approved.",
        "blocks.untouched": "The draft and blocks are unchanged.",
        "blocks.stop": "Stop check",
        "blocks.previewBlocked": "Check the current blocks before comparing against the deployment.",
        "blocks.hiddenDraft": "Pro has unsaved YAML changes. Return to Pro to import or discard the draft before previewing.",
    ]

    static let composeBlocksRussian: [String: String] = [
        "blocks.title": "Compose · редактор блоков",
        "blocks.note": "Перетащите блок или используйте кнопки «Выше» и «Ниже». Порядок выполнения задают связи.",
        "blocks.name": "Название проекта",
        "blocks.kind": "Новый блок",
        "blocks.add": "Добавить блок",
        "blocks.model": "Модель",
        "blocks.router": "Роутер",
        "blocks.guardrail": "Подтверждение",
        "blocks.tool": "Инструмент",
        "blocks.rag": "Память",
        "blocks.output": "Вывод",
        "blocks.up": "Выше",
        "blocks.down": "Ниже",
        "blocks.remove": "Удалить блок",
        "blocks.reference": "Модель или ссылка",
        "blocks.connect": "Связать",
        "blocks.disconnect": "Разомкнуть",
        "blocks.from": "Вход из блока",
        "blocks.links": "Входящие связи",
        "blocks.condition": "Условие (необязательно)",
        "blocks.cycle": "Эта связь создаст цикл.",
        "blocks.validation": "Проверить блоки",
        "blocks.dry": "Сравнить с текущей конфигурацией",
        "blocks.source": "Скомпилированный YAML",
        "blocks.sequence": "Порядок выполнения",
        "blocks.edit": "Редактировать копию",
        "blocks.draft": "Pro · черновик YAML",
        "blocks.import": "Сравнить с блоками",
        "blocks.change": "Заменить блоки",
        "blocks.keep": "Оставить блоки",
        "blocks.different": "Сверьте черновик перед заменой блоков. В YAML нет координат и подписей блоков.",
        "blocks.equal": "План выполнения уже совпадает.",
        "blocks.imported": "Обновлён локальный редактор. Работающая конфигурация сохранена.",
        "blocks.loading": "Проверка…",
        "blocks.valid": "Сервер проверил YAML. Работающая конфигурация сохранена.",
        "blocks.failed": "Проверьте граф и повторите попытку.",
        "blocks.unavailable": "Этот сервер не поддерживает запрошенную проверку.",
        "blocks.access": "Для проверки нужен ключ администратора.",
        "blocks.limit": "Документ или граф превышает лимит редактора.",
        "blocks.loss": "Импорт невозможен без изменений. Черновик сохранён.",
        "blocks.invalid": "Проверьте выделенный блок или связь.",
        "blocks.badName": "Используйте буквы, цифры, точки, дефисы или подчёркивания в названии проекта.",
        "blocks.missing": "Добавьте модель и вывод, затем проверьте граф.",
        "blocks.sensitive": "Уберите ключи доступа и другие секретные значения перед компиляцией.",
        "blocks.stale": "Конфигурация изменилась. Выполните проверку ещё раз.",
        "blocks.ready": "Пробная проверка пройдена. Работающая конфигурация сохранена.",
        "blocks.refused": "Сервер отклонил изменение.",
        "blocks.restart": "Потребуется перезапуск.",
        "blocks.added": "Загрузить",
        "blocks.removed": "Выгрузить",
        "blocks.reloaded": "Перезагрузить",
        "blocks.kept": "Оставить",
        "blocks.pipelines": "Конвейеры",
        "blocks.switches": "Сменится модель чата",
        "blocks.line": "Строка",
        "blocks.discard": "Очистить черновик",
        "blocks.copyHelp": "Начните с проверенного графа или вставьте YAML Compose v3. Замена блоков требует подтверждения.",
        "blocks.unverified": "Для текущих блоков нет проверенного YAML. При подтверждении они будут заменены.",
        "blocks.count": "Предупреждения",
        "blocks.editHelp": "Можно задать условие, например route=approved.",
        "blocks.untouched": "Черновик и блоки сохранены.",
        "blocks.stop": "Остановить проверку",
        "blocks.previewBlocked": "Сначала проверьте блоки, затем сравните с работающей конфигурацией.",
        "blocks.hiddenDraft": "В Pro есть правки YAML. Вернитесь в Pro и импортируйте или отклоните черновик перед предварительной проверкой.",
    ]
}
