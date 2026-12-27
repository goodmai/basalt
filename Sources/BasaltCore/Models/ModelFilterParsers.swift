import Foundation

public enum ModelFilterParsers {
    public static func parseBitWidthRange(_ raw: String) throws(ModelFilterValidationError) -> NumericRange<Double> {
        try NumericRange<Double>.parse(raw, field: "bits", parseValue: parseBitWidthScalar)
    }

    public static func parseParameterRange(_ raw: String) throws(ModelFilterValidationError) -> NumericRange<Double> {
        try NumericRange<Double>.parse(raw, field: "params", parseValue: parseParameterScalar)
    }

    public static func parseByteSizeRange(_ raw: String) throws(ModelFilterValidationError) -> NumericRange<Int64> {
        try NumericRange<Int64>.parse(raw, field: "size", parseValue: parseByteSizeScalar)
    }

    public static func parseDateRange(
        after: String?,
        before: String?,
        now: Date = Date()
    ) throws(ModelFilterValidationError) -> DateRange? {
        var parsedAfter: Date?
        if let after {
            let trimmed = after.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                parsedAfter = try parseDate(trimmed, now: now, field: "after", isUpperBound: false)
            }
        }
        var parsedBefore: Date?
        if let before {
            let trimmed = before.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                parsedBefore = try parseDate(trimmed, now: now, field: "before", isUpperBound: true)
            }
        }
        guard parsedAfter != nil || parsedBefore != nil else { return nil }
        return try DateRange(after: parsedAfter, before: parsedBefore)
    }

    public static func parseDate(
        _ raw: String,
        now: Date = Date(),
        field: String = "date",
        isUpperBound: Bool = false
    ) throws(ModelFilterValidationError) -> Date {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw .invalidDate(field: field, raw: raw) }
        if let relative = try parseRelativeDate(trimmed, now: now, field: field, raw: raw) {
            return relative
        }
        if let dayDate = parseCalendarDay(trimmed, isUpperBound: isUpperBound) {
            return dayDate
        }
        if let iso = parseISO8601(trimmed) {
            return iso
        }
        throw .invalidDate(field: field, raw: raw)
    }

    public static func parseList(_ values: [String]) -> [String] {
        var result: [String] = []
        var seen: Set<String> = []
        for raw in values {
            for part in raw.split(separator: ",") {
                let item = part.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !item.isEmpty else { continue }
                let key = item.lowercased()
                if seen.insert(key).inserted {
                    result.append(item)
                }
            }
        }
        return result
    }

    public static func parseBoolean(_ raw: String, field: String) throws(ModelFilterValidationError) -> Bool {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "true", "yes", "on":
            return true
        case "0", "false", "no", "off":
            return false
        default:
            throw .invalidBoolean(field: field, raw: raw)
        }
    }

    public static func parseLimit(_ raw: String, max: Int = 200) throws(ModelFilterValidationError) -> Int {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let value = Int(trimmed), value > 0 else {
            throw .invalidLimit(raw)
        }
        return min(value, Swift.max(1, max))
    }

    public static func parseISO8601(_ raw: String) -> Date? {
        guard let separator = raw.firstIndex(of: "T"),
              parseCalendarDay(String(raw[..<separator]), isUpperBound: false) != nil,
              raw[separator...].wholeMatch(of: /T(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\.[0-9]+)?(?:Z|[+-][0-9]{2}(?::?[0-5][0-9])?)/) != nil else {
            return nil
        }
        return try? Date.ISO8601FormatStyle().parse(raw)
    }
}

extension ModelFilterParsers {
    private static func parseBitWidthScalar(_ raw: String) throws(ModelFilterValidationError) -> Double {
        var token = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        for suffix in ["bpw", "-bit", "bit"] where token.hasSuffix(suffix) {
            token = String(token.dropLast(suffix.count)).trimmingCharacters(in: .whitespacesAndNewlines)
            break
        }
        guard let value = Double(token), value.isFinite, value > 0, value <= 64 else {
            throw .invalidRange(field: "bits", raw: raw)
        }
        return value
    }

    private static func parseParameterScalar(_ raw: String) throws(ModelFilterValidationError) -> Double {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let (numberPart, unitPart) = splitNumberAndUnit(trimmed)
        guard let value = Double(numberPart), value.isFinite, value > 0 else {
            throw .invalidParams(raw: raw)
        }
        let scale: Double
        switch unitPart.uppercased() {
        case "", "B": scale = 1.0
        case "M": scale = 0.001
        case "K": scale = 0.000_001
        case "T": scale = 1_000.0
        default: throw .invalidParams(raw: raw)
        }
        let scaled = value * scale
        guard scaled.isFinite, scaled > 0, scaled <= 100_000 else {
            throw .invalidParams(raw: raw)
        }
        return scaled
    }

    private static func parseByteSizeScalar(_ raw: String) throws(ModelFilterValidationError) -> Int64 {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let (numberPart, unitPart) = splitNumberAndUnit(trimmed)
        guard numberPart != ".", let value = Decimal(string: numberPart, locale: Locale(identifier: "en_US_POSIX")),
              value >= 0, value <= Decimal(Int64.max) else {
            throw .invalidSize(raw: raw)
        }
        let multiplier: Decimal
        switch unitPart.uppercased() {
        case "", "B": multiplier = 1.0
        case "K", "KB": multiplier = 1_000.0
        case "KI", "KIB": multiplier = 1_024.0
        case "M", "MB": multiplier = 1_000_000.0
        case "MI", "MIB": multiplier = 1_048_576.0
        case "G", "GB": multiplier = 1_000_000_000.0
        case "GI", "GIB": multiplier = 1_073_741_824.0
        case "T", "TB": multiplier = 1_000_000_000_000.0
        case "TI", "TIB": multiplier = 1_099_511_627_776.0
        default: throw .invalidSize(raw: raw)
        }
        let scaled = ExactConversionMath.roundDecimal(value * multiplier, scale: 0, mode: .plain)
        guard scaled <= Decimal(Int64.max) else { throw .invalidSize(raw: raw) }
        return NSDecimalNumber(decimal: scaled).int64Value
    }

    private static func splitNumberAndUnit(_ raw: String) -> (String, String) {
        var idx = raw.startIndex
        var seenDot = false
        while idx < raw.endIndex {
            let ch = raw[idx]
            if ch.isASCII && ch.isNumber {
                idx = raw.index(after: idx)
            } else if ch == ".", !seenDot {
                seenDot = true
                idx = raw.index(after: idx)
            } else {
                break
            }
        }
        let number = String(raw[..<idx])
        let unit = raw[idx...].trimmingCharacters(in: .whitespacesAndNewlines)
        return (number, unit)
    }

    private static func parseRelativeDate(
        _ trimmed: String,
        now: Date,
        field: String,
        raw: String
    ) throws(ModelFilterValidationError) -> Date? {
        let lower = trimmed.lowercased()
        let digits = lower.prefix(while: { $0.isNumber })
        let unit = String(lower.dropFirst(digits.count))
        guard !digits.isEmpty, !unit.isEmpty, unit.allSatisfy(\.isLetter) else {
            return nil
        }
        guard let count = Int(digits), count > 0, count <= 100_000 else {
            throw .invalidDate(field: field, raw: raw)
        }
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = .gmt
        switch unit {
        case "min", "mins", "minute", "minutes":
            return now.addingTimeInterval(TimeInterval(-count) * 60.0)
        case "h", "hr", "hrs", "hour", "hours":
            return now.addingTimeInterval(TimeInterval(-count) * 3_600.0)
        case "d", "day", "days":
            return now.addingTimeInterval(TimeInterval(-count) * 86_400.0)
        case "w", "wk", "wks", "week", "weeks":
            return now.addingTimeInterval(TimeInterval(-count) * 604_800.0)
        case "mo", "mon", "month", "months":
            return calendar.date(byAdding: .month, value: -count, to: now)
        case "y", "yr", "yrs", "year", "years":
            return calendar.date(byAdding: .year, value: -count, to: now)
        default:
            throw .invalidDate(field: field, raw: raw)
        }
    }

    private static func parseCalendarDay(_ trimmed: String, isUpperBound: Bool) -> Date? {
        guard let parts = trimmed.wholeMatch(of: /([0-9]{4})-([0-9]{2})-([0-9]{2})/),
              let year = Int(parts.1), let month = Int(parts.2), let day = Int(parts.3) else {
            return nil
        }
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = .gmt
        var comps = DateComponents()
        comps.timeZone = .gmt
        comps.year = year
        comps.month = month
        comps.day = day
        guard let date = calendar.date(from: comps) else { return nil }
        let verified = calendar.dateComponents([.year, .month, .day], from: date)
        guard verified.year == year, verified.month == month, verified.day == day else { return nil }
        guard isUpperBound else { return date }
        guard let nextDay = calendar.date(byAdding: .day, value: 1, to: date) else { return nil }
        return Date(timeIntervalSinceReferenceDate: nextDay.timeIntervalSinceReferenceDate.nextDown)
    }
}
