import BasaltCore
import Foundation

extension WebAdminAssets {
    static let composeBlocksHTML = #"""
    <details id="compose-blocks">
      <summary data-i18n="blocks.title">Compose · block editor</summary>
      <section>
        <p data-i18n="blocks.note">Drag or use Move up and Move down to arrange the view. Connections determine execution order.</p>
        <div class="blocks-controls" id="blocks-graph">
          <label class="field"><span data-i18n="blocks.name">Project name</span><input id="blocks-name" maxlength="128" autocomplete="off"></label>
          <label class="field"><span data-i18n="blocks.kind">New block</span><select id="blocks-kind"></select></label>
          <button id="blocks-add" type="button" class="btn btn-secondary" data-i18n="blocks.add">Add block</button>
        </div>
        <div class="blocks-work" id="blocks-work">
          <ol id="blocks-list"></ol>
          <fieldset id="blocks-selection" hidden>
            <legend id="blocks-label"></legend>
            <label class="field"><span data-i18n="blocks.reference">Model or reference</span><input id="blocks-reference" autocomplete="off" spellcheck="false"></label>
            <label id="blocks-policy" class="field" hidden>
              <span data-i18n="blocks.thinking">Reasoning</span>
              <select id="blocks-thinking">
                <option value="" data-i18n="blocks.inherit">Model default</option>
                <option value="true" data-i18n="blocks.enabled">On</option>
                <option value="false" data-i18n="blocks.disabled">Off</option>
              </select>
            </label>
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
          <div class="btn-row">
            <button id="blocks-ask" type="button" class="btn btn-primary" hidden></button>
            <button id="blocks-discover" type="button" class="btn btn-secondary" data-i18n="blocks.discover">Review previous configuration</button>
            <button id="blocks-simple" type="button" hidden class="btn btn-secondary" data-i18n="blocks.simple">Review for Simple</button>
          </div>
          <div id="blocks-confirmation" hidden>
            <p id="blocks-explain" role="status"></p>
            <div class="btn-row">
              <button id="blocks-back" type="button" class="btn btn-secondary" data-i18n="blocks.back">Cancel</button>
              <button id="blocks-confirm" type="button" aria-describedby="blocks-explain blocks-impact" class="btn btn-primary" data-i18n="blocks.confirm">Confirm change</button>
            </div>
          </div>
          <div id="blocks-uncertain" hidden>
            <p role="alert" data-i18n="blocks.uncertain">The server may have applied the change. Check the running configuration and review the restore point before trying again.</p>
            <button id="blocks-dismiss" type="button" class="btn btn-secondary" data-i18n="blocks.dismiss">I’ve checked the configuration</button>
          </div>
          <p data-i18n="blocks.copyHelp">Start from a checked graph or paste Compose v3 YAML. Source stays here until you accept a replacement.</p>
          <label class="field"><span data-i18n="blocks.draft">Pro · YAML draft</span><textarea id="blocks-draft" spellcheck="false" autocomplete="off" rows="8" maxlength="262144"></textarea></label>
          <div class="btn-row">
            <button id="blocks-edit" type="button" class="btn btn-secondary" data-i18n="blocks.edit">Edit a copy</button>
            <button id="blocks-import" type="button" class="btn btn-secondary" data-i18n="blocks.import">Compare with blocks</button>
            <button id="blocks-suggest" type="button" aria-controls="blocks-suggestions" class="btn btn-secondary" data-i18n="blocks.suggest">Suggest at cursor</button>
            <button id="blocks-discard" type="button" class="btn btn-secondary" data-i18n="blocks.discard">Clear draft</button>
          </div>
          <div id="blocks-suggestions" class="btn-row" role="group" aria-labelledby="blocks-suggest" hidden></div>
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
#blocks-pro { padding-block-start: 14px; border-top: 1px solid var(--border-subtle); }
#compose-blocks :is(pre, textarea) { box-sizing: border-box; white-space: pre-wrap; overflow: auto; max-height: 340px; font: 13px/1.6 ui-monospace, monospace; }
#compose-blocks pre { border-radius: 8px; background: var(--bg-elevated); padding: 12px; }
#blocks-message, #blocks-explain, #blocks-uncertain { font-weight: 600; }
#blocks-suggestions { margin-top: 10px; max-height: 12rem; overflow: auto; }
#blocks-suggestions .btn { max-width: 100%; overflow-wrap: anywhere; font-family: ui-monospace, monospace; text-align: start; white-space: pre-wrap; }
#blocks-explain { margin-top: 0; }
#blocks-confirmation, #blocks-uncertain { margin-top: 12px; padding: 12px; border: 1px solid var(--text-muted); border-radius: 12px; }
@media (max-width: 660px) { #compose-blocks .blocks-work { grid-template-columns: minmax(0, 1fr); } }
"""#
}

extension WebAdminI18n {
    static let composeBlocksEnglish: [String: String] = [
        "blocks.apply": "Apply to Compose",
        "blocks.rollback": "Restore previous configuration",
        "blocks.discover": "Review previous configuration",
        "blocks.noRestore": "There is no previous configuration to restore on this server.",
        "blocks.confirmApply": "This changes the running system and may reload local models. The change replaces the previous restore point.",
        "blocks.confirmRollback": "The server will restore its previous configuration and clear the restore point. Your draft will stay as it is.",
        "blocks.uncertain": "The server may have applied the change. Check the running configuration and review the restore point before trying again.",
        "blocks.sending": "Waiting for the server to finish the change…",
        "blocks.applied": "Compose applied the reviewed configuration.",
        "blocks.restored": "Compose restored the previous configuration. Your draft is unchanged.",
        "blocks.unchanged": "The running configuration already matches this revision.",
        "blocks.noSuggestions": "No suggestions here. Place the cursor at the end of a key or inside a list of model or step names.",
        "blocks.degraded": "Compose could not restore the previous configuration. Restart the Compose server before applying more changes.",
        "blocks.dismiss": "I’ve checked the configuration",
        "blocks.suggest": "Suggest at cursor",
        "blocks.confirm": "Confirm change",
        "blocks.back": "Cancel",
        "blocks.simple": "Review for Simple",
        "blocks.restoreReady": "Previous configuration is available. Review the changes before restoring it.",
        "blocks.stopWrite": "Stop waiting",
        "blocks.select": "Choose a suggestion. The rest of the draft will be preserved.",
        "blocks.unsupportedEditor": "The editor needs a secure local browser connection for completion.",
        "blocks.inserted": "Suggestion inserted. Review the draft before replacing your blocks.",
        "blocks.checkFailed": "The server could not process the request. Review the running state before trying again.",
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
        "blocks.thinking": "Reasoning",
        "blocks.inherit": "Model default",
        "blocks.enabled": "On",
        "blocks.disabled": "Off",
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
        "blocks.deployUnavailable": "This server cannot apply or restore a configuration right now.",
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
}

extension WebAdminI18n {
    static let composeBlocksRussian: [String: String] = [
        "blocks.apply": "Применить в Compose",
        "blocks.rollback": "Восстановить предыдущую конфигурацию",
        "blocks.discover": "Посмотреть предыдущую конфигурацию",
        "blocks.noRestore": "На этом сервере нет предыдущей конфигурации для восстановления.",
        "blocks.confirmApply": "Работающая система изменится. Сервер может перезагрузить локальные модели и заменит предыдущую точку восстановления.",
        "blocks.confirmRollback": "Сервер восстановит предыдущую конфигурацию и удалит точку восстановления. Черновик останется без изменений.",
        "blocks.uncertain": "Возможно, сервер применил изменение. Перед повторной попыткой проверьте текущую конфигурацию и точку восстановления.",
        "blocks.sending": "Ждём завершения операции на сервере…",
        "blocks.applied": "Compose применил проверенную конфигурацию.",
        "blocks.restored": "Compose восстановил предыдущую конфигурацию. Черновик остался без изменений.",
        "blocks.unchanged": "Эта версия уже запущена на сервере.",
        "blocks.noSuggestions": "Здесь нет подсказок. Поставьте курсор в конец ключа или в список моделей и шагов.",
        "blocks.degraded": "Compose не смог восстановить предыдущую конфигурацию. Перед следующими изменениями перезапустите сервер Compose.",
        "blocks.dismiss": "Конфигурация проверена",
        "blocks.suggest": "Подсказки у курсора",
        "blocks.confirm": "Подтвердить изменение",
        "blocks.back": "Отмена",
        "blocks.simple": "Проверить для простого режима",
        "blocks.restoreReady": "Предыдущая конфигурация доступна. Проверьте изменения перед восстановлением.",
        "blocks.stopWrite": "Перестать ждать",
        "blocks.select": "Выберите подсказку. Остальной текст черновика сохранится.",
        "blocks.unsupportedEditor": "Для подсказок нужен защищённый локальный сеанс браузера.",
        "blocks.inserted": "Подсказка вставлена. Проверьте черновик перед заменой блоков.",
        "blocks.checkFailed": "Сервер не смог обработать запрос. Проверьте текущую конфигурацию перед повторной попыткой.",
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
        "blocks.thinking": "Рассуждение",
        "blocks.inherit": "Как в модели",
        "blocks.enabled": "Вкл.",
        "blocks.disabled": "Выкл.",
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
        "blocks.deployUnavailable": "Сейчас сервер не может применить или восстановить конфигурацию.",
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
