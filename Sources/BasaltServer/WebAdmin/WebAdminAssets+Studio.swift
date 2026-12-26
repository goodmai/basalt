extension WebAdminAssets {
    static let studioHTML = #"""
    <section id="studio" tabindex="-1" aria-labelledby="studio-title">
      <h2 id="studio-title" data-i18n="studio.title">Local training</h2>
      <form id="studio-form" method="post" autocomplete="off">
        <fieldset id="studio-edit">
          <legend data-i18n="studio.recipe">1. Prepare the LoRA recipe</legend>
          <p data-i18n="studio.help">Use up to 16 different .jsonl files from the server’s corpus directory. Enter filenames only. Choose Lean for verified proof exports.</p>
          <div id="studio-sources">
            <div class="studio-row">
              <label class="field"><span data-i18n="studio.file">Filename</span><input name="locator" value="train.jsonl" maxlength="255" required /></label>
              <label class="field"><span data-i18n="studio.kind">Format</span><select name="kind">
                <option value="localJSONL" data-i18n="studio.jsonl">Local JSONL</option>
                <option value="leanMathRepo" data-i18n="studio.lean">Lean JSONL</option>
              </select></label>
              <label class="field"><span data-i18n="studio.weight">Weight</span><input type="number" name="weight" value="1" min="0" step="any" required /></label>
              <button type="button" class="btn btn-secondary" data-remove disabled data-i18n="studio.remove">Remove source</button>
            </div>
          </div>
          <button type="button" class="btn btn-secondary" id="studio-add" data-i18n="studio.add">Add source</button>
          <div class="studio-row">
            <label class="field"><span data-i18n="studio.rank">Rank</span><input type="number" name="rank" value="8" min="1" max="64" step="1" required /></label>
            <label class="field"><span data-i18n="studio.alpha">Alpha</span><input type="number" name="alpha" value="16" min="1" max="512" step="1" required /></label>
            <label class="field"><span data-i18n="studio.learningRate">Learning rate</span><input type="number" name="learningRate" value="0.0001" min="0" max="0.01" step="any" required /></label>
            <label class="field"><span data-i18n="studio.steps">Steps</span><input type="number" name="steps" value="2" min="1" max="10000" step="1" required /></label>
            <label class="field"><span data-i18n="studio.batchSize">Batch size</span><input type="number" name="batchSize" value="1" min="1" max="64" step="1" required /></label>
            <label class="field"><span data-i18n="studio.sequenceLength">Sequence length</span><input type="number" name="sequenceLength" value="512" min="64" max="32768" step="1" required /></label>
          </div>
          <div class="btn-row">
            <button type="button" class="btn btn-primary" id="studio-validate" disabled data-i18n="studio.validate">Validate weights</button>
            <button type="button" class="btn btn-primary" id="studio-inspect" disabled data-i18n="studio.inspect">Inspect corpus</button>
          </div>
        </fieldset>
        <dl id="studio-mix"></dl>
        <fieldset id="studio-review" hidden>
          <legend data-i18n="studio.review">2. Review the resolved recipe</legend>
          <dl id="studio-details"></dl>
          <p data-i18n="studio.dedup">Duplicates are removed before splitting. The saved adapter does not replace the running model.</p>
          <label class="field-check"><input id="studio-agree" type="checkbox" /><span data-i18n="studio.agree">I reviewed the model, weights and parameters</span></label>
          <button type="button" class="btn btn-primary" id="studio-start" disabled data-i18n="studio.start">Start local training</button>
        </fieldset>
      </form>
      <p role="status" id="studio-message"></p>
      <div id="studio-uncertain" hidden><button type="button" class="btn btn-secondary" id="studio-retry" data-i18n="studio.retry">Retry the same request</button></div>
      <section id="studio-job" aria-labelledby="studio-progress" hidden>
        <h3 id="studio-progress" data-i18n="studio.progress">3. Training progress</h3>
        <p id="studio-phase" role="status"></p>
        <progress id="studio-bar" aria-labelledby="studio-progress"></progress>
        <dl id="studio-latest"></dl>
        <div class="btn-row">
          <button type="button" class="btn btn-secondary" id="studio-reconnect" data-i18n="studio.reconnect">Reconnect</button>
          <button type="button" class="btn btn-secondary" id="studio-cancel" data-i18n="studio.cancel">Cancel job</button>
        </div>
      </section>
      <section id="corpus-selector-panel" aria-labelledby="corpus-selector-title">
        <h3 id="corpus-selector-title" data-i18n="datasets.selector.title">10-Language Corpus &amp; Mix Selector</h3>
        <div class="studio-row">
          <label class="field"><span data-i18n="datasets.selector.source">Source ID</span><select id="corpus-source-id"><option value="common-corpus">common-corpus</option><option value="local-jsonl">local-jsonl</option></select></label>
          <label class="field"><span data-i18n="datasets.selector.weight">Weight</span><input type="number" id="corpus-source-weight" value="1" min="0" max="1" step="any" /></label>
          <label class="field"><span data-i18n="datasets.selector.split">Split</span><input type="text" id="corpus-split" value="train" maxlength="64" /></label>
          <label class="field"><span data-i18n="datasets.selector.localPath">Local path</span><input type="text" id="corpus-local-path" value="" maxlength="255" placeholder="train.jsonl" /></label>
        </div>
        <div id="corpus-sources-list"></div>
        <div class="btn-row">
          <label class="field-check"><input type="checkbox" id="corpus-commercial-only" checked /><span data-i18n="datasets.selector.commercialOnly">Commercial-only license gate</span></label>
          <button type="button" class="btn btn-secondary" id="corpus-add-btn" data-i18n="datasets.selector.add">Add Source</button>
          <button type="button" class="btn btn-secondary" id="corpus-load-btn" data-i18n="datasets.selector.load">Load Catalog</button>
          <button type="button" class="btn btn-secondary" id="corpus-validate-btn" data-i18n="datasets.selector.validate">Validate Mix</button>
          <button type="button" class="btn btn-secondary" id="corpus-inspect-btn" data-i18n="datasets.selector.inspect">Inspect Sample</button>
        </div>
        <p id="corpus-status" role="status" aria-live="polite"></p>
        <pre id="corpus-provenance-out"></pre>
      </section>
    </section>
"""#

    static let studioCSS = #"""
html:not([data-workspace="pro"]):not([data-workspace="advanced"]) :is(#studio-link, #studio),
#studio:not(:target),
html:is([data-workspace="pro"], [data-workspace="advanced"]):has(#studio:target) :is(#gridstack-board, #layout-reset),
#studio [hidden], #studio dl:empty { display: none; }
#studio { max-width: 1000px; margin: auto; padding: 0 16px 24px; overflow-wrap: anywhere; }
#studio :is(fieldset, #studio-job) {
  min-width: 0; margin: 0; padding: 16px; border: 1px solid var(--border-subtle);
  background: var(--bg-surface); border-radius: 12px;
}
#studio :is(legend, #studio-phase, #studio-message) { font-weight: 600; }
#studio .studio-row, #studio dl {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 190px), 1fr));
  align-items: end; gap: 12px; margin: 16px 0;
}
#studio :is(.field, input, select, button) { min-width: 0; margin: 0; border-color: var(--text-muted); }
#studio .field :is(input, select), #studio progress { width: 100%; accent-color: var(--accent); }
#studio .btn { white-space: normal; overflow-wrap: anywhere; }
#studio .btn:disabled { background: var(--bg-elevated); color: var(--text-muted); cursor: not-allowed; }
#studio dl div { background: var(--bg-elevated); border-radius: 8px; padding: 8px; align-self: stretch; }
#studio dt { color: var(--text-muted); }
#studio dd { margin: 0; font-weight: 600; font-variant-numeric: tabular-nums; }
#studio-cancel:enabled { color: var(--danger); background: var(--danger-bg); border-color: currentColor; }
.nav-link:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
"""#
}

extension WebAdminI18n {
    static let studioEnglish: [String: String] = [
        "studio.title": "Local training",
        "studio.recipe": "1. Prepare the LoRA recipe",
        "studio.help": "Use up to 16 different .jsonl files from the server’s corpus directory. Enter filenames only. Choose Lean for verified proof exports.",
        "studio.file": "Filename",
        "studio.kind": "Format",
        "studio.jsonl": "Local JSONL",
        "studio.lean": "Lean JSONL",
        "studio.weight": "Weight",
        "studio.add": "Add source",
        "studio.remove": "Remove source",
        "studio.rank": "Rank",
        "studio.alpha": "Alpha",
        "studio.learningRate": "Learning rate",
        "studio.steps": "Steps",
        "studio.batchSize": "Batch size",
        "studio.sequenceLength": "Sequence length",
        "studio.validate": "Validate weights",
        "studio.inspect": "Inspect corpus",
        "studio.review": "2. Review the resolved recipe",
        "studio.model": "Base model",
        "studio.tokenizerRevision": "Tokenizer revision",
        "studio.gradAccum": "Gradient accumulation",
        "studio.evalEvery": "Evaluation interval (steps)",
        "studio.scale": "LoRA scale",
        "studio.mix": "Normalized weights",
        "studio.dedup": "Duplicates are removed before splitting. The saved adapter does not replace the running model.",
        "studio.accepted": "Accepted",
        "studio.malformed": "Malformed",
        "studio.duplicates": "Duplicates",
        "studio.filtered": "Filtered out",
        "studio.trainCount": "Training rows",
        "studio.validationCount": "Validation rows",
        "studio.tokens": "Tokens per row",
        "studio.agree": "I reviewed the model, weights and parameters",
        "studio.start": "Start local training",
        "studio.retry": "Retry the same request",
        "studio.progress": "3. Training progress",
        "studio.step": "Step",
        "studio.loss": "Loss",
        "studio.elapsedSeconds": "Elapsed (s)",
        "studio.jobID": "Job ID",
        "studio.artifactID": "Saved adapter ID",
        "studio.cancel": "Cancel job",
        "studio.reconnect": "Reconnect",
        "studio.queued": "Queued",
        "studio.running": "Training",
        "studio.cancelling": "Cancellation requested",
        "studio.cancelled": "Cancelled",
        "studio.failed": "Training failed",
        "studio.succeeded": "Adapter published",
        "studio.invalidInput": "Check the files, weights and parameter ranges.",
        "studio.split": "Training needs at least one training row and one validation row. Check the corpus split.",
        "studio.limit": "This server session has reached the job limit. Restart the server and inspect the corpus again.",
        "studio.unavailable": "Training is unavailable for this model or server.",
        "studio.stale": "The model, corpus or session changed. Validate again.",
        "studio.busy": "The server is busy. Try again later.",
        "studio.training": "The training step failed.",
        "studio.storage": "The server could not save the adapter.",
        "studio.access": "Connect with an administrator key.",
        "studio.checking": "Checking the recipe…",
        "studio.ready": "Weights validated. Inspect the corpus to review the local model.",
        "studio.inspected": "Review the recipe before starting.",
        "studio.sending": "Sending the request…",
        "studio.unknown": "Start is unconfirmed. Retry with the same request ID.",
        "studio.interrupted": "Connection lost. Checking the latest job status…",
        "studio.offline": "Connection lost. Reconnect to check the job.",
        "studio.cancelUnknown": "Cancellation is unconfirmed. Reconnect before trying again.",
        "studio.noResponse": "Could not verify the recipe. Check the connection and try again.",
        "studio.secure": "Open Admin over HTTPS or on localhost to start training.",
        "datasets.selector.title": "10-Language Corpus & Mix Selector",
        "datasets.selector.commercialOnly": "Commercial-only license gate",
        "datasets.selector.load": "Load Catalog",
        "datasets.selector.validate": "Validate Mix",
        "datasets.selector.inspect": "Inspect Sample",
        "datasets.selector.source": "Source ID",
        "datasets.selector.weight": "Weight",
        "datasets.selector.split": "Split",
        "datasets.selector.localPath": "Local path",
        "datasets.selector.add": "Add Source",
    ]
}

extension WebAdminI18n {
    static let studioRussian: [String: String] = [
        "studio.title": "Локальное обучение",
        "studio.recipe": "1. Подготовьте параметры LoRA",
        "studio.help": "Добавьте до 16 разных файлов .jsonl из каталога корпусов сервера. Вводите только имена файлов. Для экспорта проверенных доказательств выберите Lean.",
        "studio.file": "Имя файла",
        "studio.kind": "Формат",
        "studio.jsonl": "Локальный JSONL",
        "studio.lean": "Экспорт Lean в JSONL",
        "studio.weight": "Вес",
        "studio.add": "Добавить источник",
        "studio.remove": "Убрать источник",
        "studio.rank": "Ранг",
        "studio.alpha": "Альфа",
        "studio.learningRate": "Скорость обучения",
        "studio.steps": "Шаги",
        "studio.batchSize": "Размер пакета",
        "studio.sequenceLength": "Длина последовательности",
        "studio.validate": "Проверить веса",
        "studio.inspect": "Проверить корпус",
        "studio.review": "2. Сверьте итоговые параметры",
        "studio.model": "Базовая модель",
        "studio.tokenizerRevision": "Версия токенизатора",
        "studio.gradAccum": "Накопление градиента",
        "studio.evalEvery": "Интервал оценки в шагах",
        "studio.scale": "Масштаб LoRA",
        "studio.mix": "Веса после нормализации",
        "studio.dedup": "Сервер удалит дубликаты до разделения выборок. Сохранённый адаптер не заменит текущую модель.",
        "studio.accepted": "Принято",
        "studio.malformed": "Ошибочных записей",
        "studio.duplicates": "Дубликатов",
        "studio.filtered": "Отфильтровано",
        "studio.trainCount": "Обучающая выборка",
        "studio.validationCount": "Проверочная выборка",
        "studio.tokens": "Токенов в строке",
        "studio.agree": "Я проверил модель, веса и параметры",
        "studio.start": "Запустить обучение",
        "studio.retry": "Повторить тот же запрос",
        "studio.progress": "3. Ход обучения",
        "studio.step": "Шаг",
        "studio.loss": "Функция потерь",
        "studio.elapsedSeconds": "Прошло секунд",
        "studio.jobID": "Номер задания",
        "studio.artifactID": "Номер сохранённого адаптера",
        "studio.cancel": "Отменить задание",
        "studio.reconnect": "Восстановить связь",
        "studio.queued": "В очереди",
        "studio.running": "Идёт обучение",
        "studio.cancelling": "Запрошена отмена",
        "studio.cancelled": "Отменено",
        "studio.failed": "Обучение не удалось",
        "studio.succeeded": "Адаптер сохранён",
        "studio.invalidInput": "Проверьте файлы, веса и диапазоны параметров.",
        "studio.split": "Для запуска нужна хотя бы одна строка в обучающей и одна в проверочной выборке. Проверьте разделение корпуса.",
        "studio.limit": "В этом сеансе исчерпан лимит заданий. Перезапустите сервер и снова проверьте корпус.",
        "studio.unavailable": "На этой модели или сервере обучение недоступно.",
        "studio.stale": "Модель, корпус или сеанс изменились. Повторите проверку.",
        "studio.busy": "Сервер занят. Повторите попытку позже.",
        "studio.training": "Не удалось выполнить шаг обучения.",
        "studio.storage": "Сервер не смог сохранить адаптер.",
        "studio.access": "Подключитесь с ключом администратора.",
        "studio.checking": "Проверяем параметры…",
        "studio.ready": "Веса проверены. Проверьте корпус и сверьте параметры текущей модели.",
        "studio.inspected": "Перед запуском сверьте параметры.",
        "studio.sending": "Отправляем запрос…",
        "studio.unknown": "Запуск не подтверждён. Повторите запрос с тем же номером.",
        "studio.interrupted": "Связь прервалась. Уточняем состояние задания…",
        "studio.offline": "Связь прервалась. Восстановите её, чтобы проверить задание.",
        "studio.cancelUnknown": "Отмена не подтверждена. Перед новой попыткой восстановите связь.",
        "studio.noResponse": "Не удалось проверить параметры. Проверьте подключение и повторите попытку.",
        "studio.secure": "Для запуска откройте панель по HTTPS или на localhost.",
        "datasets.selector.title": "Выбор корпусов (10 языков) и микса данных",
        "datasets.selector.commercialOnly": "Только коммерчески допустимые лицензии",
        "datasets.selector.load": "Загрузить каталог",
        "datasets.selector.validate": "Проверить микс",
        "datasets.selector.inspect": "Проверить выборку",
        "datasets.selector.source": "Источник",
        "datasets.selector.weight": "Вес",
        "datasets.selector.split": "Выборка",
        "datasets.selector.localPath": "Локальный путь",
        "datasets.selector.add": "Добавить источник",
    ]
}
