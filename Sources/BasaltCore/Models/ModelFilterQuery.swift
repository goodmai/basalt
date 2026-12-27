import Foundation

public enum ModelFilterValidationError: Error, Sendable, Equatable, LocalizedError {
    case invalidRange(field: String, raw: String)
    case invertedBounds(field: String, raw: String)
    case invalidSize(raw: String)
    case invalidParams(raw: String)
    case invalidDate(field: String, raw: String)
    case invertedDateRange(after: Date, before: Date)
    case invalidSort(raw: String)
    case invalidDirection(raw: String)
    case invalidLimit(String)
    case invalidBoolean(field: String, raw: String)
    case conflictingFlags(String)

    public var errorDescription: String? {
        switch self {
        case .invalidRange(let field, let raw):
            "Invalid \(field) range '\(raw)'. Expected exact value, comma list (e.g. 3,4,8), comparator (<=4, >=3.5), or bounds (2..4)."
        case .invertedBounds(let field, let raw):
            "Invalid \(field) range '\(raw)': lower bound exceeds upper bound."
        case .invalidSize(let raw):
            "Invalid size '\(raw)'. Expected byte size with optional unit (B, KB, MB, GB, TB, KiB, MiB, GiB, TiB)."
        case .invalidParams(let raw):
            "Invalid parameter count '\(raw)'. Expected positive count with optional suffix (M, B, T), e.g. 7B, 0.6B, 270M."
        case .invalidDate(let field, let raw):
            "Invalid \(field) date '\(raw)'. Expected YYYY-MM-DD, ISO-8601 timestamp, or relative age (e.g. 24h, 7d, 4w, 3mo, 1y)."
        case .invertedDateRange:
            "Invalid date range: 'after' must be earlier than or equal to 'before'."
        case .invalidSort(let raw):
            "Invalid sort field '\(raw)'. Expected one of: downloads, likes, date, size, bits, params, name."
        case .invalidDirection(let raw):
            "Invalid sort direction '\(raw)'. Expected 'asc' or 'desc'."
        case .invalidLimit(let raw):
            "Invalid limit '\(raw)'. Expected a positive integer."
        case .invalidBoolean(let field, let raw):
            "Invalid boolean for '\(field)': '\(raw)'. Expected true/false or 1/0."
        case .conflictingFlags(let detail):
            detail
        }
    }
}

public struct NumericRange<Bound: Comparable & Sendable & Codable & Equatable>: Sendable, Codable, Equatable {
    public var min: Bound?
    public var max: Bound?
    public var minInclusive: Bool
    public var maxInclusive: Bool
    public var allowedValues: [Bound]?

    public init(
        min: Bound? = nil,
        max: Bound? = nil,
        minInclusive: Bool = true,
        maxInclusive: Bool = true,
        allowedValues: [Bound]? = nil
    ) {
        self.min = min
        self.max = max
        self.minInclusive = minInclusive
        self.maxInclusive = maxInclusive
        self.allowedValues = allowedValues
    }

    public static func exact(_ value: Bound) -> NumericRange<Bound> {
        NumericRange(min: value, max: value, minInclusive: true, maxInclusive: true)
    }

    public static func values(_ values: [Bound]) -> NumericRange<Bound> {
        NumericRange(allowedValues: values)
    }

    public var isEmpty: Bool {
        allowedValues == nil && min == nil && max == nil
    }

    public func contains(_ value: Bound) -> Bool {
        if let allowedValues {
            return allowedValues.contains(value)
        }
        if let min {
            if minInclusive ? value < min : value <= min { return false }
        }
        if let max {
            if maxInclusive ? value > max : value >= max { return false }
        }
        return true
    }

    public static func parse(
        _ raw: String,
        field: String,
        parseValue: (String) throws(ModelFilterValidationError) -> Bound
    ) throws(ModelFilterValidationError) -> NumericRange<Bound> {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .invalidRange(field: field, raw: raw)
        }
        if trimmed.contains(",") {
            return try parseDiscreteList(trimmed, raw: raw, field: field, parseValue: parseValue)
        }
        if trimmed.contains("..") {
            return try parseInterval(trimmed, raw: raw, field: field, parseValue: parseValue)
        }
        if let prefixed = try parseComparator(trimmed, raw: raw, field: field, parseValue: parseValue) {
            return prefixed
        }
        let scalar = try parseValue(trimmed)
        return .exact(scalar)
    }

    private static func parseDiscreteList(
        _ trimmed: String,
        raw: String,
        field: String,
        parseValue: (String) throws(ModelFilterValidationError) -> Bound
    ) throws(ModelFilterValidationError) -> NumericRange<Bound> {
        let parts = trimmed.split(separator: ",", omittingEmptySubsequences: false)
        var values: [Bound] = []
        values.reserveCapacity(parts.count)
        for part in parts {
            let item = part.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !item.isEmpty else {
                throw .invalidRange(field: field, raw: raw)
            }
            values.append(try parseValue(item))
        }
        if values.count == 1, let single = values.first {
            return .exact(single)
        }
        return .values(values)
    }

    private static func parseInterval(
        _ trimmed: String,
        raw: String,
        field: String,
        parseValue: (String) throws(ModelFilterValidationError) -> Bound
    ) throws(ModelFilterValidationError) -> NumericRange<Bound> {
        let separator = trimmed.contains("...") ? "..." : ".."
        guard let range = trimmed.range(of: separator) else {
            throw .invalidRange(field: field, raw: raw)
        }
        let left = trimmed[..<range.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
        let right = trimmed[range.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
        guard !left.contains(".."), !right.contains(".."), !(left.isEmpty && right.isEmpty) else {
            throw .invalidRange(field: field, raw: raw)
        }
        let lo = left.isEmpty ? nil : try parseValue(left)
        let hi = right.isEmpty ? nil : try parseValue(right)
        if let lo, let hi, lo > hi {
            throw .invertedBounds(field: field, raw: raw)
        }
        return NumericRange(min: lo, max: hi, minInclusive: true, maxInclusive: true)
    }

    private static func parseComparator(
        _ trimmed: String,
        raw: String,
        field: String,
        parseValue: (String) throws(ModelFilterValidationError) -> Bound
    ) throws(ModelFilterValidationError) -> NumericRange<Bound>? {
        let operators: [(String, Bool, Bool, Bool)] = [
            (">=", true, true, false),
            ("<=", false, true, false),
            ("==", true, true, true),
            ("=", true, true, true),
            (">", true, false, false),
            ("<", false, false, false),
        ]
        for (op, isLower, inclusive, isExact) in operators where trimmed.hasPrefix(op) {
            let body = trimmed.dropFirst(op.count).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !body.isEmpty else {
                throw .invalidRange(field: field, raw: raw)
            }
            let value = try parseValue(body)
            if isExact {
                return .exact(value)
            }
            if isLower {
                return NumericRange(min: value, max: nil, minInclusive: inclusive, maxInclusive: true)
            }
            return NumericRange(min: nil, max: value, minInclusive: true, maxInclusive: inclusive)
        }
        return nil
    }
}

public struct DateRange: Sendable, Codable, Equatable {
    public var after: Date?
    public var before: Date?

    public init(after: Date? = nil, before: Date? = nil) throws(ModelFilterValidationError) {
        if let after, let before, after > before {
            throw .invertedDateRange(after: after, before: before)
        }
        self.after = after
        self.before = before
    }

    public func contains(_ date: Date) -> Bool {
        if let after, date < after { return false }
        if let before, date > before { return false }
        return true
    }
}

public enum ModelSortDirection: String, Sendable, Codable, Equatable, CaseIterable {
    case ascending = "asc"
    case descending = "desc"

    public static func parse(_ raw: String) throws(ModelFilterValidationError) -> ModelSortDirection {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "asc", "ascending":
            return .ascending
        case "desc", "descending":
            return .descending
        default:
            throw .invalidDirection(raw: raw)
        }
    }
}

public enum ModelSortOrder: String, Sendable, Codable, Equatable, CaseIterable {
    case downloads
    case likes
    case date
    case size
    case bits
    case params
    case name

    public var defaultDirection: ModelSortDirection {
        switch self {
        case .downloads, .likes, .date:
            return .descending
        case .size, .bits, .params, .name:
            return .ascending
        }
    }

    public static func parse(
        _ raw: String
    ) throws(ModelFilterValidationError) -> (order: ModelSortOrder, direction: ModelSortDirection?) {
        var token = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !token.isEmpty else { throw .invalidSort(raw: raw) }
        var explicitDirection: ModelSortDirection?
        if token.hasPrefix("-") {
            explicitDirection = .descending
            token = String(token.dropFirst())
        } else if token.hasPrefix("+") {
            explicitDirection = .ascending
            token = String(token.dropFirst())
        } else if let colon = token.firstIndex(of: ":") {
            let dirRaw = String(token[token.index(after: colon)...])
            explicitDirection = try ModelSortDirection.parse(dirRaw)
            token = String(token[..<colon])
        }
        guard let order = matchToken(token) else {
            throw .invalidSort(raw: raw)
        }
        return (order, explicitDirection)
    }

    private static func matchToken(_ token: String) -> ModelSortOrder? {
        switch token {
        case "downloads", "download":
            return .downloads
        case "likes", "like":
            return .likes
        case "date", "modified", "updated", "recent", "newest", "created":
            return .date
        case "size", "bytes":
            return .size
        case "bits", "bit", "bpw", "bitwidth", "bit-width", "bit_width":
            return .bits
        case "params", "param", "parameters":
            return .params
        case "name", "id":
            return .name
        default:
            return nil
        }
    }
}

public struct ModelFilterRawInput: Sendable, Equatable {
    public var search: String?
    public var authors: [String] = []
    public var quantizations: [String] = []
    public var bits: String?
    public var params: String?
    public var size: String?
    public var after: String?
    public var before: String?
    public var fitsRAM: Bool = false
    public var sort: String?
    public var direction: String?
    public var limit: Int?

    public init() {}

    public func build(now: Date = Date()) throws(ModelFilterValidationError) -> ModelFilterQuery {
        var query = ModelFilterQuery()
        if let rawSearch = Self.nonEmpty(search) {
            query.search = rawSearch
        }
        let parsedAuthors = ModelFilterParsers.parseList(authors)
        if !parsedAuthors.contains(where: { $0 == "*" || $0.lowercased() == "all" }) {
            query.authors = parsedAuthors
        }
        query.quantizations = ModelFilterParsers.parseList(quantizations)
        try applyNumericAndDateFilters(to: &query, now: now)
        try applySortAndLimit(to: &query)
        return query
    }

    private func applyNumericAndDateFilters(
        to query: inout ModelFilterQuery,
        now: Date
    ) throws(ModelFilterValidationError) {
        if let bits = Self.nonEmpty(bits) {
            query.bitWidth = try ModelFilterParsers.parseBitWidthRange(bits)
        }
        if let params = Self.nonEmpty(params) {
            query.parameterBillions = try ModelFilterParsers.parseParameterRange(params)
        }
        if let size = Self.nonEmpty(size) {
            query.sizeBytes = try ModelFilterParsers.parseByteSizeRange(size)
        }
        query.dateRange = try ModelFilterParsers.parseDateRange(after: after, before: before, now: now)
        query.fitsRAM = fitsRAM
    }

    private func applySortAndLimit(
        to query: inout ModelFilterQuery
    ) throws(ModelFilterValidationError) {
        if let sort = Self.nonEmpty(sort) {
            let parsed = try ModelSortOrder.parse(sort)
            query.sort = parsed.order
            query.sortDirection = parsed.direction
        }
        if let direction = Self.nonEmpty(direction) {
            query.sortDirection = try ModelSortDirection.parse(direction)
        }
        if let limit {
            guard limit > 0 else { throw .invalidLimit("\(limit)") }
            query.limit = limit
        }
    }

    private static func nonEmpty(_ raw: String?) -> String? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
            return nil
        }
        return trimmed
    }
}

public struct ModelFilterQuery: Sendable, Codable, Equatable {
    public var search: String?
    public var authors: [String] = []
    public var quantizations: [String] = []
    public var bitWidth: NumericRange<Double>?
    public var parameterBillions: NumericRange<Double>?
    public var sizeBytes: NumericRange<Int64>?
    public var dateRange: DateRange?
    public var fitsRAM: Bool = false
    public var sort: ModelSortOrder?
    public var sortDirection: ModelSortDirection?
    public var limit: Int?

    public init() {}

    public init(
        search: String? = nil,
        authors: [String] = [],
        quantizations: [String] = [],
        limit: Int? = nil
    ) {
        self.search = search
        self.authors = authors
        self.quantizations = quantizations
        self.limit = limit
    }

    public var hasActiveFilters: Bool {
        let hasSearch = !(search?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        return hasSearch
            || !authors.isEmpty
            || !quantizations.isEmpty
            || bitWidth != nil
            || parameterBillions != nil
            || sizeBytes != nil
            || dateRange != nil
            || fitsRAM
    }

    public var hasAnyCriteria: Bool {
        hasActiveFilters || sort != nil || sortDirection != nil || limit != nil
    }

    public var singleAuthorForPushdown: String? {
        authors.count == 1 ? authors[0] : nil
    }

    public var searchForPushdown: String? {
        guard let raw = search?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return nil
        }
        guard raw.contains("*") else { return raw }
        let segments = raw.split(separator: "*").map(String.init).filter { !$0.isEmpty }
        return segments.max(by: { $0.count < $1.count })
    }

    public var needsClientSideFiltering: Bool {
        let hasWildcard = search?.contains("*") ?? false
        let clientOnlySort: Bool
        switch sort {
        case .size?, .bits?, .params?, .name?:
            clientOnlySort = true
        case .downloads?, .likes?, .date?, nil:
            clientOnlySort = false
        }
        return !quantizations.isEmpty
            || bitWidth != nil
            || parameterBillions != nil
            || sizeBytes != nil
            || dateRange != nil
            || fitsRAM
            || authors.count > 1
            || hasWildcard
            || clientOnlySort
    }
}
