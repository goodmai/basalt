import ArgumentParser
import BasaltCore
import Foundation

struct ModelFilterOptions: ParsableArguments {
    @Option(name: .customLong("name"), help: "Filter by model name or repo ID substring (supports * wildcard)")
    var name: String?

    @Option(name: .customLong("author"), help: "Filter by author/org (repeatable or comma-separated; use * or all for any)")
    var author: [String] = []

    @Option(name: [.customShort("q"), .customLong("quant")], help: "Filter by quantization (e.g. 4bit, 8bit, nvfp4, macaq, fp8, iq3_xxs)")
    var quant: [String] = []

    @Option(name: .customLong("bits"), help: "Filter by bit width (e.g. 4, 2..4, <=4, >=3.5, 3,4,8)")
    var bits: String?

    @Option(name: .customLong("params"), help: "Filter by parameter count (e.g. <=14B, 7B..35B, 0.6B..4B)")
    var params: String?

    @Option(name: .customLong("size"), help: "Filter by disk/weight size (e.g. <=16GB, 4GB..24GB)")
    var size: String?

    @Option(name: .customLong("after"), help: "Filter models modified on or after date/age (e.g. 2026-10-01, 7d, 30d)")
    var after: String?

    @Option(name: .customLong("before"), help: "Filter models modified on or before date/age (e.g. 2026-12-01, 7d)")
    var before: String?

    @Flag(name: .customLong("fits-ram"), help: "Keep only models estimated to fit within this Mac's Metal memory budget")
    var fitsRAM: Bool = false

    @Option(name: .customLong("sort"), help: "Sort by: downloads | likes | date | size | bits | params | name")
    var sort: String?

    @Flag(name: .customLong("asc"), help: "Sort ascending")
    var asc: Bool = false

    @Flag(name: .customLong("desc"), help: "Sort descending")
    var desc: Bool = false

    @Flag(name: .customLong("pick"), help: "Interactively choose from filtered models")
    var pick: Bool = false

    @Flag(name: .customLong("first"), help: "Auto-select the first matching model without prompting")
    var first: Bool = false

    var hasAnyFilterFlag: Bool {
        let hasName = !(name?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        return hasName
            || !author.isEmpty
            || !quant.isEmpty
            || bits != nil
            || params != nil
            || size != nil
            || after != nil
            || before != nil
            || fitsRAM
            || sort != nil
            || asc
            || desc
    }

    var hasSelectionTrigger: Bool {
        hasAnyFilterFlag || pick || first
    }

    func validate() throws {
        if asc && desc {
            throw ValidationError("Pass either --asc or --desc, not both.")
        }
        if pick && first {
            throw ValidationError("Pass either --pick or --first, not both.")
        }
        _ = try toQuery()
    }

    func toQuery(
        search fallbackSearch: String? = nil,
        limit: Int? = nil,
        now: Date = Date()
    ) throws -> ModelFilterQuery {
        var raw = ModelFilterRawInput()
        let trimmedName = name?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let trimmedFallback = fallbackSearch?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !trimmedName.isEmpty {
            raw.search = trimmedName
        } else if !trimmedFallback.isEmpty {
            raw.search = trimmedFallback
        }
        raw.authors = author
        raw.quantizations = quant
        raw.bits = bits
        raw.params = params
        raw.size = size
        raw.after = after
        raw.before = before
        raw.fitsRAM = fitsRAM
        raw.sort = sort
        raw.direction = asc ? "asc" : (desc ? "desc" : nil)
        raw.limit = limit
        do throws(ModelFilterValidationError) {
            return try raw.build(now: now)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func downloadCommandHint() -> String {
        var parts = ["basalt models download"]
        if let name, !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            parts.append("--name \(Self.shellQuote(name))")
        }
        for item in ModelFilterParsers.parseList(author) {
            parts.append("--author \(Self.shellQuote(item))")
        }
        for item in ModelFilterParsers.parseList(quant) {
            parts.append("--quant \(Self.shellQuote(item))")
        }
        if let bits { parts.append("--bits \(Self.shellQuote(bits))") }
        if let params { parts.append("--params \(Self.shellQuote(params))") }
        if let size { parts.append("--size \(Self.shellQuote(size))") }
        if let after { parts.append("--after \(Self.shellQuote(after))") }
        if let before { parts.append("--before \(Self.shellQuote(before))") }
        if fitsRAM { parts.append("--fits-ram") }
        return parts.joined(separator: " ")
    }

    private static func shellQuote(_ value: String) -> String {
        let safe = value.allSatisfy { $0.isLetter || $0.isNumber || "-_./:".contains($0) }
        return safe ? value : "'\(value.replacingOccurrences(of: "'", with: "'\\''"))'"
    }
}

enum ModelFilterSelectionOutcome: Equatable, Sendable {
    case selected(String)
    case needsInteractive([String])
    case empty(hint: String)
}

enum ModelFilterPicker {
    static func planSelection(
        ids: [String],
        filter: ModelFilterOptions,
        autoSelectSingle: Bool
    ) -> ModelFilterSelectionOutcome {
        guard !ids.isEmpty else {
            return .empty(hint: filter.downloadCommandHint())
        }
        if filter.first {
            return .selected(ids[0])
        }
        if autoSelectSingle, ids.count == 1, !filter.pick {
            return .selected(ids[0])
        }
        return .needsInteractive(ids)
    }

    static func currentRAMBudgetBytes(whenNeeded: Bool) async -> Int64? {
        guard whenNeeded else { return nil }
        let resources = await SystemProfiler().detectResources()
        return MemoryEvaluator.memoryBudget(resources).rawValue
    }

    static func promptNumberedChoice(
        count: Int, useStderr: Bool = false, read: () -> String? = { readLine() }
    ) -> Int? {
        guard count > 0 else { return nil }
        let prompt = "Select [\(green("1"))–\(green("\(count)"))] or \(red("q")) to quit: "
        if useStderr {
            fputs(prompt, stderr)
            fflush(stderr)
        } else {
            print(prompt, terminator: "")
            fflush(stdout)
        }
        guard let input = read()?.trimmingCharacters(in: .whitespaces),
              input.lowercased() != "q",
              let idx = Int(input),
              (1...count).contains(idx) else {
            return nil
        }
        return idx - 1
    }

    static func printLocalPickerTable(_ models: [LocalCachedModel], useStderr: Bool = true) {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd"
        let idWidth = max(44, min(64, models.map(\.id.count).max() ?? 44))
        var lines = [
            "  \(padded("#", 3))  \(padded("MODEL", idWidth))  \(padded("QUANT", 8))  \(padded("BITS", 5))  \(padded("SIZE", 10))  MODIFIED",
            "  " + String(repeating: "─", count: idWidth + 44),
        ]
        for (idx, model) in models.enumerated() {
            let quant = model.quantization ?? "—"
            let bits = model.bitWidth.map { ModelDescriptorFacets.trimDecimal($0) } ?? "—"
            let modified = model.modifiedAt.map { formatter.string(from: $0) } ?? "—"
            lines.append(
                "  \(padded("\(idx + 1)", 3))  \(padded(model.id, idWidth))  \(padded(quant, 8))  \(padded(bits, 5))  \(padded(formatBytes(model.sizeBytes), 10))  \(dim(modified))"
            )
        }
        let text = "\n" + lines.joined(separator: "\n") + "\n\n"
        if useStderr {
            fputs(text, stderr)
            fflush(stderr)
        } else {
            print(text, terminator: "")
        }
    }
}

extension ModelFilterOptions {
    func explicitID(_ id: String?) -> String? {
        pick ? nil : id
    }

    func cachedSelection(
        model: String?,
        path: String?,
        in cacheRoot: URL = ModelCache.root,
        mcp: Bool = false,
        read: () -> String? = { readLine() },
        log: (String) -> Void
    ) async throws -> String? {
        guard path == nil, explicitID(model) == nil, hasSelectionTrigger else { return nil }
        let budget = await ModelFilterPicker.currentRAMBudgetBytes(whenNeeded: fitsRAM)
        return try ModelFilterPicker.selectLocalModel(
            filter: self,
            in: cacheRoot,
            ramBudgetBytes: budget,
            choose: { models in
                guard !mcp else {
                    throw ValidationError("--mcp reserves stdin for JSON-RPC. Use --first or an explicit --model without --pick.")
                }
                ModelFilterPicker.printLocalPickerTable(models)
                return ModelFilterPicker.promptNumberedChoice(count: models.count, useStderr: true, read: read)
            },
            log: log
        )
    }
}

extension ModelFilterPicker {
    static func cachedPath(for id: String, in cacheRoot: URL = ModelCache.root) throws -> String {
        guard !id.hasPrefix("."), !id.hasPrefix("/"),
              let snapshot = ModelCache.resolve(repoId: id, root: cacheRoot) else {
            throw ValidationError("No usable local snapshot for \(id). Run 'basalt models download \(id)' first.")
        }
        return snapshot.path
    }

    static func selectLocalModel(
        filter: ModelFilterOptions,
        in cacheRoot: URL = ModelCache.root,
        ramBudgetBytes: Int64? = nil,
        choose: ([LocalCachedModel]) throws -> Int?,
        log: (String) -> Void
    ) throws -> String {
        let query = try filter.toQuery()
        let matches = ModelCache.localModels(in: cacheRoot, filter: query, ramBudgetBytes: ramBudgetBytes)
        switch ModelFilterPicker.planSelection(ids: matches.map(\.id), filter: filter, autoSelectSingle: true) {
        case .empty(let hint):
            log("\(red("[error]")) No cached local models match the requested filters.")
            log("Download a matching model first:\n  \(hint)")
            throw ExitCode.failure
        case .selected(let selected):
            log("Selected cached model: \(bold(selected))")
            return selected
        case .needsInteractive:
            guard let index = try choose(matches), matches.indices.contains(index) else {
                log("\(red("[error]")) No model selected. Pass --first to auto-select the top match, or --model <repo-id>.")
                throw ExitCode.failure
            }
            let picked = matches[index].id
            log("Selected cached model: \(bold(picked))")
            return picked
        }
    }
}
