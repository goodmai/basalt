import Foundation

public enum WebAdminI18n {
    public struct CatalogPayload: Codable, Sendable, Equatable {
        public let canonicalLocale: String
        public let localeCount: Int
        public let keyCount: Int
        public let locales: [String: [String: String]]

        enum CodingKeys: String, CodingKey {
            case canonicalLocale = "canonical_locale"
            case localeCount = "locale_count"
            case keyCount = "key_count"
            case locales
        }
    }

    public static let canonicalKeys: [String] = simpleKeys + [
        "workspace.title",
        "workspace.simple",
        "workspace.advanced",
        "workspace.pro",
        "workspace.labs",
        "workspace.preview",
        "workspace.forge",
        "workspace.forgeDetail",
        "workspace.compression",
        "workspace.compressionDetail",
        "workspace.shield",
        "workspace.shieldDetail",
        "action.apply",
        "action.clear_hot",
        "action.clear_ssd",
        "action.connect",
        "action.copy",
        "action.export_json",
        "action.export_md",
        "action.reset_layout",
        "action.send",
        "action.stop",
        "action.theme",
        "app.subtitle",
        "app.title",
        "auth.required",
        "cache.cold_ssd",
        "cache.hot_ram",
        "chat.attach",
        "chat.reasoning_effort",
        "chat.subtitle",
        "chat.title",
        "heatmap.privacy",
        "nav.chat",
        "nav.dashboard",
        "stats.cache_efficiency",
        "stats.cached_tokens",
        "stats.claude_launch",
        "stats.decode_speed",
        "stats.total_tokens",
        "uma.native_kernel",
        "uma.wired_limit",
        "uma.wired_warning",
        "widget.benchmarks",
        "widget.live_prefill",
        "widget.serving_stats",
        "widget.settings",
        "widget.uma_memory",
        "widget.usage_heatmap",
    ] + composeBlocksEnglish.keys.sorted() + historyKeys + studioEnglish.keys.sorted() + auditCatalogEnglish.keys.sorted()
        + modelFilterEnglish.keys.sorted()

    public static let locales: [String: [String: String]] = [
        "en": english,
        "ru": russian.merging(simpleRussian) { original, _ in original },
        "zh": merged([
            "app.title": "Basalt 管理控制台", "app.subtitle": "完全离线 Apple Silicon 本地推理",
            "nav.dashboard": "仪表盘", "nav.chat": "对话演练场", "action.apply": "验证并应用",
            "action.send": "发送", "action.stop": "停止", "action.theme": "主题", "action.copy": "复制",
            "action.reset_layout": "重置网格", "action.connect": "连接", "action.clear_hot": "清空热缓存",
            "action.clear_ssd": "清空SSD", "action.export_md": "导出 MD", "action.export_json": "导出 JSON",
            "widget.serving_stats": "服务统计", "widget.uma_memory": "统一内存与 GPU",
            "widget.live_prefill": "活跃模型与预填充", "widget.usage_heatmap": "365天使用热力图",
            "widget.settings": "原子设置编辑器", "widget.benchmarks": "离线基准测试",
            "chat.reasoning_effort": "推理强度", "chat.attach": "附加图像/音频",
            "heatmap.privacy": "仅本地聚合计数：零提示词、零响应、零个人数据。",
        ]),
        "es": merged([
            "app.title": "Panel de Basalt", "app.subtitle": "Inferencia local 100% sin conexión",
            "nav.dashboard": "Panel", "nav.chat": "Chat", "action.apply": "Validar y aplicar",
            "action.send": "Enviar", "action.stop": "Detener", "action.theme": "Tema", "action.copy": "Copiar",
            "action.reset_layout": "Restablecer", "action.connect": "Conectar", "action.clear_hot": "Limpiar RAM",
            "action.clear_ssd": "Limpiar SSD", "action.export_md": "Exportar MD", "action.export_json": "Exportar JSON",
            "widget.serving_stats": "Estadísticas", "widget.uma_memory": "Memoria Unificada y GPU",
            "widget.live_prefill": "Modelos y Prefill", "widget.usage_heatmap": "Mapa de uso 365 días",
            "widget.settings": "Ajustes Atómicos", "widget.benchmarks": "Pruebas locales",
            "chat.reasoning_effort": "Esfuerzo de razonamiento", "chat.attach": "Adjuntar imagen/audio",
            "heatmap.privacy": "Solo contadores locales: cero prompts, cero respuestas, cero PII.",
        ]),
        "fr": merged([
            "app.title": "Console Basalt", "app.subtitle": "Inférence locale 100% hors ligne",
            "nav.dashboard": "Tableau de bord", "nav.chat": "Chat", "action.apply": "Valider et appliquer",
            "action.send": "Envoyer", "action.stop": "Arrêter", "action.theme": "Thème", "action.copy": "Copier",
            "action.reset_layout": "Réinitialiser", "action.connect": "Connecter", "action.clear_hot": "Vider RAM",
            "action.clear_ssd": "Vider SSD", "action.export_md": "Exporter MD", "action.export_json": "Exporter JSON",
            "widget.serving_stats": "Statistiques", "widget.uma_memory": "Mémoire unifiée & GPU",
            "widget.live_prefill": "Modèles & Prefill", "widget.usage_heatmap": "Carte d'activité 365 jours",
            "widget.settings": "Paramètres atomiques", "widget.benchmarks": "Benchmarks hors ligne",
            "chat.reasoning_effort": "Effort de raisonnement", "chat.attach": "Joindre image/audio",
            "heatmap.privacy": "Compteurs locaux uniquement : zéro prompt, zéro réponse, zéro PII.",
        ]),
        "ja": merged([
            "app.title": "Basalt 管理コンソール", "app.subtitle": "完全オフライン Apple Silicon 推論",
            "nav.dashboard": "ダッシュボード", "nav.chat": "チャット", "action.apply": "検証して適用",
            "action.send": "送信", "action.stop": "停止", "action.theme": "テーマ", "action.copy": "コピー",
            "action.reset_layout": "リセット", "action.connect": "接続", "action.clear_hot": "RAM削除",
            "action.clear_ssd": "SSD削除", "action.export_md": "MD出力", "action.export_json": "JSON出力",
            "widget.serving_stats": "サービング統計", "widget.uma_memory": "ユニファイドメモリ & GPU",
            "widget.live_prefill": "稼働モデルとプリフィル", "widget.usage_heatmap": "365日利用ヒートマップ",
            "widget.settings": "設定エディタ", "widget.benchmarks": "ベンチマーク",
            "chat.reasoning_effort": "推論レベル", "chat.attach": "画像/音声を添付",
            "heatmap.privacy": "ローカル集計のみ：プロンプト・応答・個人情報なし。",
        ]),
        "de": merged([
            "app.title": "Basalt Admin-Cockpit", "app.subtitle": "100% Offline Apple Silicon Inferenz",
            "nav.dashboard": "Dashboard", "nav.chat": "Chat", "action.apply": "Prüfen & Anwenden",
            "action.send": "Senden", "action.stop": "Stopp", "action.theme": "Design", "action.copy": "Kopieren",
            "action.reset_layout": "Zurücksetzen", "action.connect": "Verbinden", "action.clear_hot": "RAM leeren",
            "action.clear_ssd": "SSD leeren", "action.export_md": "MD Export", "action.export_json": "JSON Export",
            "widget.serving_stats": "Serving-Statistiken", "widget.uma_memory": "Unified Memory & GPU",
            "widget.live_prefill": "Aktive Modelle & Prefill", "widget.usage_heatmap": "365-Tage Heatmap",
            "widget.settings": "Atomare Einstellungen", "widget.benchmarks": "Offline-Benchmarks",
            "chat.reasoning_effort": "Denktiefe", "chat.attach": "Bild/Audio anhängen",
            "heatmap.privacy": "Nur lokale Zähler: keine Prompts, keine Antworten, keine PII.",
        ]),
        "ko": merged([
            "app.title": "Basalt 관리 콘솔", "app.subtitle": "100% 오프라인 로컬 추론",
            "nav.dashboard": "대시보드", "nav.chat": "채팅", "action.apply": "검증 및 적용",
            "action.send": "전송", "action.stop": "중지", "action.theme": "테마", "action.copy": "복사",
            "action.reset_layout": "초기화", "action.connect": "연결", "action.clear_hot": "RAM 비우기",
            "action.clear_ssd": "SSD 비우기", "action.export_md": "MD 내보내기", "action.export_json": "JSON 내보내기",
            "widget.serving_stats": "서빙 통계", "widget.uma_memory": "통합 메모리 및 GPU",
            "widget.live_prefill": "활성 모델 및 프리필", "widget.usage_heatmap": "365일 사용 히트맵",
            "widget.settings": "원자적 설정 편집기", "widget.benchmarks": "오프라인 벤치마크",
            "chat.reasoning_effort": "추론 강도", "chat.attach": "이미지/오디오 첨부",
            "heatmap.privacy": "로컬 집계 전용: 프롬프트, 응답, 개인정보 저장 없음.",
        ]),
        "id": merged([
            "app.title": "Kokpit Admin Basalt", "app.subtitle": "Inferensi Lokal 100% Offline",
            "nav.dashboard": "Dasbor", "nav.chat": "Obrolan", "action.apply": "Validasi & Terapkan",
            "action.send": "Kirim", "action.stop": "Berhenti", "action.theme": "Tema", "action.copy": "Salin",
            "action.reset_layout": "Reset Grid", "action.connect": "Hubungkan", "action.clear_hot": "Bersihkan RAM",
            "action.clear_ssd": "Bersihkan SSD", "action.export_md": "Ekspor MD", "action.export_json": "Ekspor JSON",
            "widget.serving_stats": "Statistik Layanan", "widget.uma_memory": "Memori Terpadu & GPU",
            "widget.live_prefill": "Model Aktif & Prefill", "widget.usage_heatmap": "Peta Panas 365 Hari",
            "widget.settings": "Pengaturan Atomik", "widget.benchmarks": "Tolok Ukur Offline",
            "chat.reasoning_effort": "Tingkat Penalaran", "chat.attach": "Lampirkan Gambar/Audio",
            "heatmap.privacy": "Hanya penghitung lokal: nol prompt, nol respons, nol PII.",
        ]),
        "ar": merged([
            "app.title": "لوحة تحكم Basalt", "app.subtitle": "استدلال محلي دون اتصال بالكامل",
            "nav.dashboard": "لوحة التحكم", "nav.chat": "المحادثة", "action.apply": "تحقق وتطبيق",
            "action.send": "إرسال", "action.stop": "إيقاف", "action.theme": "المظهر", "action.copy": "نسخ",
            "action.reset_layout": "إعادة الضبط", "action.connect": "اتصال", "action.clear_hot": "مسح RAM",
            "action.clear_ssd": "مسح SSD", "action.export_md": "تصدير MD", "action.export_json": "تصدير JSON",
            "widget.serving_stats": "إحصائيات التشغيل", "widget.uma_memory": "الذاكرة الموحدة و GPU",
            "widget.live_prefill": "النماذج النشطة", "widget.usage_heatmap": "خريطة الاستخدام 365 يوم",
            "widget.settings": "إعدادات ذرية", "widget.benchmarks": "اختبارات الأداء",
            "chat.reasoning_effort": "جهد الاستدلال", "chat.attach": "إرفاق صورة/صوت",
            "heatmap.privacy": "عدادات محلية فقط: بلا نصوص أو ردود أو بيانات شخصية.",
        ]),
        "sw": merged([
            "app.title": "Dashibodi ya Basalt", "app.subtitle": "Uendeshaji wa Ndani Bila Mtandao",
            "nav.dashboard": "Dashibodi", "nav.chat": "Mazungumzo", "action.apply": "Thibitisha na Tumia",
            "action.send": "Tuma", "action.stop": "Simamisha", "action.theme": "Mandhari", "action.copy": "Nakili",
            "action.reset_layout": "Weka Upya", "action.connect": "Unganisha", "action.clear_hot": "Futa RAM",
            "action.clear_ssd": "Futa SSD", "action.export_md": "Hamisha MD", "action.export_json": "Hamisha JSON",
            "widget.serving_stats": "Takwimu za Huduma", "widget.uma_memory": "Kumbukumbu na GPU",
            "widget.live_prefill": "Modeli Hai na Prefill", "widget.usage_heatmap": "Ramani ya Matumizi 365",
            "widget.settings": "Mipangilio Salama", "widget.benchmarks": "Vipimo vya Kasi",
            "chat.reasoning_effort": "Kiwango cha Kufikiri", "chat.attach": "Ambatisha Picha/Sauti",
            "heatmap.privacy": "Takwimu za ndani pekee: hakuna ujumbe wala data binafsi.",
        ]),
        "pt": merged([
            "app.title": "Painel Basalt", "app.subtitle": "Inferência Local 100% Offline",
            "nav.dashboard": "Painel", "nav.chat": "Chat", "action.apply": "Validar e Aplicar",
            "action.send": "Enviar", "action.stop": "Parar", "action.theme": "Tema", "action.copy": "Copiar",
            "action.reset_layout": "Redefinir Grade", "action.connect": "Conectar", "action.clear_hot": "Limpar RAM",
            "action.clear_ssd": "Limpar SSD", "action.export_md": "Exportar MD", "action.export_json": "Exportar JSON",
            "widget.serving_stats": "Estatísticas", "widget.uma_memory": "Memória Unificada e GPU",
            "widget.live_prefill": "Modelos e Prefill", "widget.usage_heatmap": "Mapa de Uso 365 Dias",
            "widget.settings": "Configurações Atômicas", "widget.benchmarks": "Benchmarks Offline",
            "chat.reasoning_effort": "Esforço de Raciocínio", "chat.attach": "Anexar Imagem/Áudio",
            "heatmap.privacy": "Apenas agregados locais: zero prompts, zero respostas, zero PII.",
        ]),
    ]
}

extension WebAdminI18n {
    public static func payload() -> CatalogPayload {
        CatalogPayload(
            canonicalLocale: "en",
            localeCount: locales.count,
            keyCount: canonicalKeys.count,
            locales: locales
        )
    }

    public static func verifyParity() -> [String] {
        let expected = Set(canonicalKeys)
        var issues: [String] = []
        for (locale, entries) in locales.sorted(by: { $0.key < $1.key }) {
            let keys = Set(entries.keys)
            for missing in expected.subtracting(keys).sorted() {
                issues.append("\(locale): missing key '\(missing)'")
            }
            for extra in keys.subtracting(expected).sorted() {
                issues.append("\(locale): extra key '\(extra)'")
            }
            for (k, v) in entries where v.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                issues.append("\(locale): empty value for '\(k)'")
            }
        }
        return issues
    }

    private static let english = baseEnglish.merging(simpleEnglish) { original, _ in original }
    private static let baseEnglish: [String: String] = [
        "workspace.title": "Workspace",
        "workspace.simple": "Simple",
        "workspace.advanced": "Advanced",
        "workspace.pro": "Pro",
        "workspace.labs": "Labs",
        "workspace.preview": "Labs · Coming soon",
        "workspace.forge": "Grandmaster’s Forge",
        "workspace.forgeDetail": "Train chess and draughts adapters, combine them and test them in the arena.",
        "workspace.compression": "Compression Alchemy",
        "workspace.compressionDetail": "Compare size and quality at 8, 4, 3 and 2 bits.",
        "workspace.shield": "Surgeon and Shield",
        "workspace.shieldDetail": "Inspect an attention head and check the effect of a repair.",
        "action.apply": "Validate & Apply",
        "action.clear_hot": "Clear Hot",
        "action.clear_ssd": "Clear SSD",
        "action.connect": "Connect",
        "action.copy": "Copy",
        "action.export_json": "Export JSON",
        "action.export_md": "Export MD",
        "action.reset_layout": "Reset Grid",
        "action.send": "Send",
        "action.stop": "Stop",
        "action.theme": "Theme",
        "app.subtitle": "100% Offline Local Apple Silicon Serving",
        "app.title": "Basalt Admin Cockpit",
        "auth.required": "API key required to poll admin endpoints.",
        "cache.cold_ssd": "Cold SSD (MB)",
        "cache.hot_ram": "Hot RAM (MB)",
        "chat.attach": "Attach Image/Audio",
        "chat.reasoning_effort": "Reasoning Effort",
        "chat.subtitle": "Offline REST/SSE Client with Per-Message Reasoning Effort",
        "chat.title": "Basalt Chat Playground",
        "heatmap.privacy": "Local aggregate counters only: zero prompts, zero responses, zero PII.",
        "nav.chat": "Chat Playground",
        "nav.dashboard": "Dashboard",
        "stats.cache_efficiency": "CACHE EFFICIENCY %",
        "stats.cached_tokens": "CACHED TOKENS",
        "stats.claude_launch": "Claude Code Launch",
        "stats.decode_speed": "DECODE TOK/S",
        "stats.total_tokens": "TOTAL TOKENS",
        "uma.native_kernel": "Native Kernel Status",
        "uma.wired_limit": "iogpu.wired_limit_mb",
        "uma.wired_warning": "macOS iogpu.wired_limit_mb caps GPU memory below physical RAM",
        "widget.benchmarks": "Offline Benchmark Runner",
        "widget.live_prefill": "Active Models & Live Prefill",
        "widget.serving_stats": "Serving Stats",
        "widget.settings": "Atomic Settings Editor",
        "widget.uma_memory": "Unified Memory & GPU",
        "widget.usage_heatmap": "Privacy-First 365-Day Usage Heatmap",
    ].merging(composeBlocksEnglish) { original, _ in original }
        .merging(historyEnglish) { original, _ in original }
        .merging(studioEnglish) { original, _ in original }
        .merging(auditCatalogEnglish) { original, _ in original }
        .merging(modelFilterEnglish) { original, _ in original }

    private static let russian: [String: String] = [
        "workspace.title": "Рабочее пространство",
        "workspace.simple": "Простой",
        "workspace.advanced": "Расширенный",
        "workspace.pro": "Профи",
        "workspace.labs": "Лаборатория",
        "workspace.preview": "Лаборатория · Скоро",
        "workspace.forge": "Кузница гроссмейстера",
        "workspace.forgeDetail": "Обучите адаптеры для шахмат и шашек, объедините их и испытайте на арене.",
        "workspace.compression": "Алхимия сжатия",
        "workspace.compressionDetail": "Сравните размер и качество при квантовании до 8, 4, 3 и 2 бит.",
        "workspace.shield": "Хирург и щит",
        "workspace.shieldDetail": "Изучите голову внимания и проверьте результат исправления.",
        "action.apply": "Проверить и применить",
        "action.clear_hot": "Очистить RAM",
        "action.clear_ssd": "Очистить SSD",
        "action.connect": "Подключить",
        "action.copy": "Копировать",
        "action.export_json": "Экспорт JSON",
        "action.export_md": "Экспорт MD",
        "action.reset_layout": "Сброс сетки",
        "action.send": "Отправить",
        "action.stop": "Стоп",
        "action.theme": "Тема",
        "app.subtitle": "100% офлайн-сервер на Apple Silicon",
        "app.title": "Панель администратора Basalt",
        "auth.required": "Требуется API-ключ для запросов к админ-панели.",
        "cache.cold_ssd": "Холодный SSD (MB)",
        "cache.hot_ram": "Горячий RAM (MB)",
        "chat.attach": "Прикрепить фото/аудио",
        "chat.reasoning_effort": "Уровень рассуждения",
        "chat.subtitle": "Офлайн REST/SSE чат с выбором глубины рассуждения",
        "chat.title": "Чат-песочница Basalt",
        "heatmap.privacy": "Только локальные счётчики: без промптов, ответов и ПДн.",
        "nav.chat": "Чат",
        "nav.dashboard": "Дашборд",
        "stats.cache_efficiency": "ЭФФЕКТИВНОСТЬ КЭША %",
        "stats.cached_tokens": "ТОКЕНОВ В КЭШЕ",
        "stats.claude_launch": "Запуск Claude Code",
        "stats.decode_speed": "СКОРОСТЬ ТОК/С",
        "stats.total_tokens": "ВСЕГО ТОКЕНОВ",
        "uma.native_kernel": "Статус нативных ядер",
        "uma.wired_limit": "iogpu.wired_limit_mb",
        "uma.wired_warning": "macOS iogpu.wired_limit_mb ограничивает GPU ниже физической ОЗУ",
        "widget.benchmarks": "Офлайн-бенчмарки",
        "widget.live_prefill": "Активные модели и prefill",
        "widget.serving_stats": "Статистика сервера",
        "widget.settings": "Атомарные настройки",
        "widget.uma_memory": "Объединённая память и GPU",
        "widget.usage_heatmap": "Тепловая карта за 365 дней",
    ].merging(composeBlocksRussian) { original, _ in original }
        .merging(historyRussian) { original, _ in original }
        .merging(studioRussian) { original, _ in original }
        .merging(auditCatalogRussian) { original, _ in original }
        .merging(modelFilterRussian) { original, _ in original }

    private static func merged(_ overrides: [String: String]) -> [String: String] {
        var copyMap = english
        for (k, v) in overrides {
            copyMap[k] = v
        }
        return copyMap
    }
}
