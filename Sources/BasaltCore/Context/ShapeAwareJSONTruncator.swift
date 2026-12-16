import Foundation

public struct ShapeTruncationConfig: Sendable, Equatable {
    public let maxTokens: TokenCount
    public let charsPerToken: Int
    public let verbatimScalarLimit: Int
    public let maxArrayPreviewItems: Int

    public init(
        maxTokens: TokenCount = TokenCount(512),
        charsPerToken: Int = 4,
        verbatimScalarLimit: Int = 64,
        maxArrayPreviewItems: Int = 3
    ) {
        self.maxTokens = TokenCount(max(8, maxTokens.rawValue))
        self.charsPerToken = max(1, charsPerToken)
        self.verbatimScalarLimit = max(8, verbatimScalarLimit)
        self.maxArrayPreviewItems = max(1, maxArrayPreviewItems)
    }

    public var maxChars: Int {
        max(16, maxTokens.rawValue * charsPerToken)
    }
}

public enum ShapeAwareJSONTruncator {
    public static func truncate(_ json: String, config: ShapeTruncationConfig = .init()) -> String {
        let budget = config.maxChars
        guard let root = OrderedJSON.parse(Data(json.utf8)) else {
            return truncatePlainText(json, budget: budget, charsPerToken: config.charsPerToken)
        }
        let full = root.text
        if full.count <= budget {
            return full
        }
        return render(root, budget: budget, config: config)
    }

    private static func render(
        _ node: OrderedJSON,
        budget: Int,
        config: ShapeTruncationConfig
    ) -> String {
        switch node {
        case .scalar(let raw):
            return renderScalar(raw, budget: budget, config: config)
        case .array(let items):
            return renderArray(items, budget: budget, config: config)
        case .object(let members):
            return renderObject(members, budget: budget, config: config)
        }
    }

    private static func renderScalar(
        _ raw: String,
        budget: Int,
        config: ShapeTruncationConfig
    ) -> String {
        if raw.count <= budget {
            return raw
        }
        guard raw.first == "\"" else {
            return raw
        }
        let charCount = max(0, raw.count - 2)
        let tokens = max(1, (charCount + config.charsPerToken - 1) / config.charsPerToken)
        let tag = "<string, \(charCount) chars, ~\(tokens) tokens>"
        let tagged = jsonQuotedString(tag)
        if tagged.count <= budget {
            return tagged
        }
        let compact = jsonQuotedString("<str:\(charCount)c>")
        if compact.count <= budget { return compact }
        let ellipsis = jsonQuotedString("...")
        return ellipsis.count <= budget ? ellipsis : "\"\""
    }

    private static func renderArray(
        _ items: [OrderedJSON],
        budget: Int,
        config: ShapeTruncationConfig
    ) -> String {
        if items.isEmpty { return "[]" }
        let full = "[" + items.map(\.text).joined(separator: ",") + "]"
        if full.count <= budget { return full }
        let previewLimit = min(items.count, config.maxArrayPreviewItems)
        var chosen: [String] = []
        var usedChars = 2
        for index in 0..<previewLimit {
            let remainingItems = items.count - (index + 1)
            let sentinel = remainingItems > 0 ? jsonQuotedString("<... \(remainingItems) more items>") : ""
            let sentinelCost = remainingItems > 0 ? (sentinel.count + (index > 0 ? 1 : 0) + 1) : 0
            let commaCost = index > 0 ? 1 : 0
            let remainingBudget = budget - usedChars - sentinelCost - commaCost
            let slotsLeft = max(1, previewLimit - index)
            let itemBudget = remainingBudget / slotsLeft
            guard itemBudget >= 8 else { break }
            let renderedItem = render(items[index], budget: itemBudget, config: config)
            guard usedChars + commaCost + renderedItem.count + sentinelCost <= budget else { break }
            chosen.append(renderedItem)
            usedChars += commaCost + renderedItem.count
        }
        if chosen.isEmpty {
            let totalChars = full.count
            let approxTokens = max(1, (totalChars + config.charsPerToken - 1) / config.charsPerToken)
            return "[" + jsonQuotedString("<array, \(items.count) items, ~\(approxTokens) tokens>") + "]"
        }
        let omitted = items.count - chosen.count
        if omitted > 0 {
            chosen.append(jsonQuotedString("<... \(omitted) more items>"))
        }
        return "[" + chosen.joined(separator: ",") + "]"
    }

    private static func renderObject(
        _ members: [OrderedJSON.Member],
        budget: Int,
        config: ShapeTruncationConfig
    ) -> String {
        if members.isEmpty { return "{}" }
        let keyOverhead = 2 + max(0, members.count - 1) + members.reduce(0) { $0 + $1.quotedKey.count + 1 }
        if keyOverhead < budget {
            let valueBudgets = allocateProportionalBudgets(
                sizes: members.map { $0.value.text.count },
                totalBudget: budget - keyOverhead
            )
            let pairs = members.indices.map { index in
                let renderedValue = render(members[index].value, budget: valueBudgets[index], config: config)
                return "\(members[index].quotedKey):\(renderedValue)"
            }
            return "{" + pairs.joined(separator: ",") + "}"
        }
        return renderTruncatedKeyObject(members, budget: budget, config: config)
    }

    private static func renderTruncatedKeyObject(
        _ members: [OrderedJSON.Member],
        budget: Int,
        config: ShapeTruncationConfig
    ) -> String {
        var pairs: [String] = []
        var used = 2
        let markerKey = jsonQuotedString("_truncatedKeys")
        for index in members.indices {
            let remaining = members.count - (index + 1)
            let markerValue = jsonQuotedString("<+\(remaining) keys>")
            let markerCost = remaining > 0 ? (1 + markerKey.count + 1 + markerValue.count) : 0
            let comma = pairs.isEmpty ? 0 : 1
            let prefixCost = comma + members[index].quotedKey.count + 1
            let available = budget - used - prefixCost - markerCost
            guard available >= 4 else { break }
            let renderedVal = render(members[index].value, budget: min(available, 24), config: config)
            guard used + prefixCost + renderedVal.count + markerCost <= budget else { break }
            pairs.append("\(members[index].quotedKey):\(renderedVal)")
            used += prefixCost + renderedVal.count
        }
        let dropped = members.count - pairs.count
        if dropped > 0 {
            pairs.append("\(markerKey):\(jsonQuotedString("<+\(dropped) keys>"))")
        }
        return "{" + pairs.joined(separator: ",") + "}"
    }

    private static func allocateProportionalBudgets(sizes: [Int], totalBudget: Int) -> [Int] {
        var budgets = Array(repeating: 0, count: sizes.count)
        var pending = Array(sizes.indices)
        var remaining = max(0, totalBudget)
        while !pending.isEmpty {
            let share = remaining / pending.count
            var settled: [Int] = []
            for index in pending where sizes[index] <= share {
                budgets[index] = sizes[index]
                remaining -= sizes[index]
                settled.append(index)
            }
            if settled.isEmpty {
                let minTotal = pending.count * 4
                let floorVal = remaining >= minTotal ? 4 : max(1, remaining / pending.count)
                let excess = max(0, remaining - pending.count * floorVal)
                let sumSizes = max(1, pending.reduce(0) { $0 + max(1, sizes[$1]) })
                var assigned = 0
                for (offset, index) in pending.enumerated() {
                    let remainingPending = pending.count - 1 - offset
                    let shareBudget = offset == pending.count - 1
                        ? max(floorVal, remaining - assigned)
                        : floorVal + (excess * max(1, sizes[index])) / sumSizes
                    let maxAllowed = max(floorVal, remaining - assigned - remainingPending * floorVal)
                    budgets[index] = min(shareBudget, maxAllowed)
                    assigned += budgets[index]
                }
                break
            }
            let settledSet = Set(settled)
            pending.removeAll { settledSet.contains($0) }
        }
        return budgets
    }

    private static func truncatePlainText(_ text: String, budget: Int, charsPerToken: Int) -> String {
        if text.count <= budget { return text }
        let approxTokens = max(1, (text.count + charsPerToken - 1) / charsPerToken)
        let suffix = "... <string, \(text.count) chars, ~\(approxTokens) tokens>"
        if suffix.count >= budget {
            return String(suffix.prefix(budget))
        }
        let keep = budget - suffix.count
        return String(text.prefix(keep)) + suffix
    }

    private static func jsonQuotedString(_ value: String) -> String {
        var out = "\""
        out.reserveCapacity(value.count + 2)
        for scalar in value.unicodeScalars {
            switch scalar.value {
            case 0x22: out += "\\\""
            case 0x5C: out += "\\\\"
            case 0x08: out += "\\b"
            case 0x0C: out += "\\f"
            case 0x0A: out += "\\n"
            case 0x0D: out += "\\r"
            case 0x09: out += "\\t"
            case 0x00..<0x20:
                let hex = String(scalar.value, radix: 16, uppercase: false)
                out += "\\u" + String(repeating: "0", count: max(0, 4 - hex.count)) + hex
            default:
                out.unicodeScalars.append(scalar)
            }
        }
        out += "\""
        return out
    }
}
