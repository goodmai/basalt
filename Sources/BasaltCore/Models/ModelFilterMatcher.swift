import Foundation

public enum ModelFilterMatcher {
    public static func matches(
        _ facets: ModelDescriptorFacets,
        query: ModelFilterQuery,
        ramBudgetBytes: Int64? = nil
    ) -> Bool {
        matchesIdentity(facets, query: query)
            && matchesQuantAndRanges(facets, query: query)
            && matchesDateAndRAM(facets, query: query, ramBudgetBytes: ramBudgetBytes)
    }

    public static func filterAndSort<Element>(
        _ items: [Element],
        by query: ModelFilterQuery,
        ramBudgetBytes: Int64? = nil,
        facets: (Element) -> ModelDescriptorFacets
    ) -> [Element] {
        var matched = items.compactMap { item -> (item: Element, facets: ModelDescriptorFacets)? in
            let descriptor = facets(item)
            guard matches(descriptor, query: query, ramBudgetBytes: ramBudgetBytes) else { return nil }
            return (item, descriptor)
        }
        if let order = query.sort {
            let direction = query.sortDirection ?? order.defaultDirection
            matched.sort { compare($0.facets, $1.facets, order: order, direction: direction) }
        }
        if let limit = query.limit, limit > 0, matched.count > limit {
            return matched.prefix(limit).map(\.item)
        }
        return matched.map(\.item)
    }

    public static func compare(
        _ lhs: ModelDescriptorFacets,
        _ rhs: ModelDescriptorFacets,
        order: ModelSortOrder,
        direction: ModelSortDirection
    ) -> Bool {
        let tieBreak = { lhs.id.localizedCaseInsensitiveCompare(rhs.id) == .orderedAscending }
        switch order {
        case .downloads:
            return compareOptional(lhs.downloads, rhs.downloads, direction: direction, tieBreak: tieBreak)
        case .likes:
            return compareOptional(lhs.likes, rhs.likes, direction: direction, tieBreak: tieBreak)
        case .date:
            return compareOptional(lhs.effectiveDate, rhs.effectiveDate, direction: direction, tieBreak: tieBreak)
        case .size:
            return compareOptional(lhs.sizeBytes, rhs.sizeBytes, direction: direction, tieBreak: tieBreak)
        case .bits:
            return compareOptional(lhs.bitWidth, rhs.bitWidth, direction: direction, tieBreak: tieBreak)
        case .params:
            return compareOptional(lhs.parameterBillions, rhs.parameterBillions, direction: direction, tieBreak: tieBreak)
        case .name:
            let cmp = lhs.name.localizedCaseInsensitiveCompare(rhs.name)
            if cmp != .orderedSame {
                return direction == .ascending ? cmp == .orderedAscending : cmp == .orderedDescending
            }
            return tieBreak()
        }
    }

    private static func matchesIdentity(_ facets: ModelDescriptorFacets, query: ModelFilterQuery) -> Bool {
        if let search = query.search?.trimmingCharacters(in: .whitespacesAndNewlines), !search.isEmpty {
            if !matchesText(facets.id, pattern: search), !matchesText(facets.name, pattern: search) {
                return false
            }
        }
        if !query.authors.isEmpty {
            let authorLower = facets.author.lowercased()
            if !query.authors.contains(where: { $0.lowercased() == authorLower }) {
                return false
            }
        }
        return true
    }

    private static func matchesQuantAndRanges(_ facets: ModelDescriptorFacets, query: ModelFilterQuery) -> Bool {
        if !query.quantizations.isEmpty, !matchesQuant(facets, requested: query.quantizations) {
            return false
        }
        if let bitRange = query.bitWidth {
            guard let bits = facets.bitWidth, bitRange.contains(bits) else { return false }
        }
        if let paramRange = query.parameterBillions {
            guard let params = facets.parameterBillions, paramRange.contains(params) else { return false }
        }
        if let sizeRange = query.sizeBytes {
            guard let size = facets.sizeBytes, sizeRange.contains(size) else { return false }
        }
        return true
    }

    private static func matchesDateAndRAM(
        _ facets: ModelDescriptorFacets,
        query: ModelFilterQuery,
        ramBudgetBytes: Int64?
    ) -> Bool {
        if let dateRange = query.dateRange {
            guard let date = facets.effectiveDate, dateRange.contains(date) else { return false }
        }
        if query.fitsRAM {
            guard let budget = ramBudgetBytes, budget > 0,
                  let required = facets.estimatedRequiredRAMBytes, required <= budget else {
                return false
            }
        }
        return true
    }

    private static func compareOptional<Value: Comparable>(
        _ lhs: Value?,
        _ rhs: Value?,
        direction: ModelSortDirection,
        tieBreak: () -> Bool
    ) -> Bool {
        switch (lhs, rhs) {
        case let (left?, right?):
            if left != right {
                return direction == .ascending ? left < right : left > right
            }
            return tieBreak()
        case (_?, nil):
            return true
        case (nil, _?):
            return false
        case (nil, nil):
            return tieBreak()
        }
    }

    private static func matchesQuant(_ facets: ModelDescriptorFacets, requested: [String]) -> Bool {
        var candidates = Set(facets.quantizationAliases.map { ModelFacetExtractor.normalizeQuantToken($0) })
        if let primary = facets.quantization {
            candidates.insert(ModelFacetExtractor.normalizeQuantToken(primary))
        }
        if facets.hasPackedManifest != true {
            for tag in facets.tags {
                candidates.insert(ModelFacetExtractor.normalizeQuantToken(tag))
            }
        }
        for raw in requested {
            let wanted = ModelFacetExtractor.normalizeQuantToken(raw)
            if candidates.contains(wanted) { return true }
        }
        return false
    }

    private static func matchesText(_ text: String, pattern: String) -> Bool {
        let foldedText = text.folding(options: [.caseInsensitive, .diacriticInsensitive], locale: .current)
        let foldedPattern = pattern.folding(options: [.caseInsensitive, .diacriticInsensitive], locale: .current)
        guard foldedPattern.contains("*") else {
            return foldedText.contains(foldedPattern)
        }
        let anchoredStart = !foldedPattern.hasPrefix("*")
        let anchoredEnd = !foldedPattern.hasSuffix("*")
        let parts = foldedPattern.split(separator: "*").map(String.init)
        guard !parts.isEmpty else { return true }
        var searchStart = foldedText.startIndex
        for (idx, part) in parts.enumerated() {
            guard let found = foldedText.range(of: part, range: searchStart..<foldedText.endIndex) else {
                return false
            }
            if idx == 0, anchoredStart, found.lowerBound != foldedText.startIndex {
                return false
            }
            searchStart = found.upperBound
        }
        if anchoredEnd, let last = parts.last {
            return foldedText.hasSuffix(last)
        }
        return true
    }
}
