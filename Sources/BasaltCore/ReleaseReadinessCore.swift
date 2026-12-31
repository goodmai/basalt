import Foundation

public struct SemanticVersion: Sendable, Equatable, Hashable, Comparable {
    public let major: Int
    public let minor: Int
    public let patch: Int
    public let prerelease: String?

    public init(major: Int, minor: Int, patch: Int, prerelease: String? = nil) {
        self.major = major
        self.minor = minor
        self.patch = patch
        self.prerelease = prerelease
    }

    public var coreString: String {
        "\(major).\(minor).\(patch)"
    }

    public var versionString: String {
        if let prerelease {
            return "\(coreString)-\(prerelease)"
        }
        return coreString
    }

    public var tagString: String {
        "v\(versionString)"
    }

    public static func < (lhs: SemanticVersion, rhs: SemanticVersion) -> Bool {
        if lhs.major != rhs.major { return lhs.major < rhs.major }
        if lhs.minor != rhs.minor { return lhs.minor < rhs.minor }
        if lhs.patch != rhs.patch { return lhs.patch < rhs.patch }
        return comparePrerelease(lhs.prerelease, rhs.prerelease)
    }

    private static func comparePrerelease(_ lhs: String?, _ rhs: String?) -> Bool {
        switch (lhs, rhs) {
        case (nil, nil), (nil, .some):
            return false
        case (.some, nil):
            return true
        case (.some(let left), .some(let right)):
            let leftParts = left.split(separator: ".", omittingEmptySubsequences: false)
            let rightParts = right.split(separator: ".", omittingEmptySubsequences: false)
            let shared = min(leftParts.count, rightParts.count)
            for idx in 0 ..< shared {
                let cmp = compareIdentifier(leftParts[idx], rightParts[idx])
                if cmp != 0 { return cmp < 0 }
            }
            return leftParts.count < rightParts.count
        }
    }

    private static func compareIdentifier(_ lhs: Substring, _ rhs: Substring) -> Int {
        if lhs == rhs { return 0 }
        let leftNum = parseNonNegativeInt(lhs)
        let rightNum = parseNonNegativeInt(rhs)
        switch (leftNum, rightNum) {
        case let (.some(a), .some(b)):
            if a == b { return 0 }
            return a < b ? -1 : 1
        case (.some, nil):
            return -1
        case (nil, .some):
            return 1
        case (nil, nil):
            return lhs < rhs ? -1 : 1
        }
    }

    private static func parseNonNegativeInt(_ part: Substring) -> Int? {
        guard !part.isEmpty else { return nil }
        for byte in part.utf8 where byte < UInt8(ascii: "0") || byte > UInt8(ascii: "9") {
            return nil
        }
        return Int(part)
    }
}

public enum ReleaseValidationError: Error, Sendable, Equatable {
    case invalidVersionTag(String)
    case missingChangelogSection(String)
    case duplicateChangelogSection(String)
    case invalidChangelogDate(version: String, date: String?)
    case emptyChangelogBody(version: String)
    case missingFormulaURL
    case invalidFormulaURL(String)
    case formulaTagMismatch(expectedTag: String, actualURL: String)
}

public struct ChangelogEntryValidation: Sendable, Equatable {
    public let version: SemanticVersion
    public let date: String
    public let heading: String
    public let bulletCount: Int

    public init(version: SemanticVersion, date: String, heading: String, bulletCount: Int) {
        self.version = version
        self.date = date
        self.heading = heading
        self.bulletCount = bulletCount
    }
}

public struct FormulaURLMatch: Sendable, Equatable {
    public let tag: String
    public let url: String

    public init(tag: String, url: String) {
        self.tag = tag
        self.url = url
    }
}

public enum ReleaseReadinessCore: Sendable {
    public static func validateVersionTag(_ tag: String) throws(ReleaseValidationError) -> SemanticVersion {
        guard !tag.isEmpty, tag.utf8.allSatisfy({ $0 < 128 }), tag.hasPrefix("v") else {
            throw .invalidVersionTag(tag)
        }
        let body = tag.dropFirst()
        guard !body.isEmpty, !body.contains("+") else {
            throw .invalidVersionTag(tag)
        }
        let coreSlice: Substring
        let prerelease: String?
        if let hyphen = body.firstIndex(of: "-") {
            coreSlice = body[..<hyphen]
            let rawPrerelease = body[body.index(after: hyphen)...]
            guard isValidPrerelease(rawPrerelease) else {
                throw .invalidVersionTag(tag)
            }
            prerelease = String(rawPrerelease)
        } else {
            coreSlice = body
            prerelease = nil
        }
        let parts = coreSlice.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 3,
              let major = parseNumericComponent(parts[0]),
              let minor = parseNumericComponent(parts[1]),
              let patch = parseNumericComponent(parts[2]) else {
            throw .invalidVersionTag(tag)
        }
        return SemanticVersion(major: major, minor: minor, patch: patch, prerelease: prerelease)
    }

    public static func validateChangelogEntry(
        in markdown: String,
        forTag tag: String
    ) throws(ReleaseValidationError) -> ChangelogEntryValidation {
        let version = try validateVersionTag(tag)
        let expectedVersion = version.versionString
        let matches = ChangelogParser.parse(markdown).filter { $0.version == expectedVersion }
        guard let section = matches.first else {
            throw .missingChangelogSection(expectedVersion)
        }
        guard matches.count == 1 else {
            throw .duplicateChangelogSection(expectedVersion)
        }
        guard let date = section.date, isValidISODate(date) else {
            throw .invalidChangelogDate(version: expectedVersion, date: section.date)
        }
        let trimmedBody = section.body.trimmingCharacters(in: .whitespacesAndNewlines)
        let bulletCount = countMarkdownBullets(in: trimmedBody)
        guard !trimmedBody.isEmpty, bulletCount > 0 else {
            throw .emptyChangelogBody(version: expectedVersion)
        }
        return ChangelogEntryValidation(
            version: version,
            date: date,
            heading: section.heading,
            bulletCount: bulletCount
        )
    }

    public static func validateFormulaURLMatchesTag(
        formulaContents: String,
        expectedTag: String,
        repository: String = "goodmai/basalt"
    ) throws(ReleaseValidationError) -> FormulaURLMatch {
        let version = try validateVersionTag(expectedTag)
        guard let actualURL = extractFormulaURL(from: formulaContents) else {
            throw .missingFormulaURL
        }
        guard let parsed = URL(string: actualURL),
              parsed.scheme?.lowercased() == "https",
              parsed.host?.lowercased() == "github.com" else {
            throw .invalidFormulaURL(actualURL)
        }
        let expectedURL = "https://github.com/\(repository)/archive/refs/tags/\(version.tagString).tar.gz"
        guard actualURL == expectedURL else {
            throw .formulaTagMismatch(expectedTag: version.tagString, actualURL: actualURL)
        }
        return FormulaURLMatch(tag: version.tagString, url: actualURL)
    }

    public static func extractFormulaURL(from formulaContents: String) -> String? {
        for rawLine in formulaContents.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty || trimmed.hasPrefix("#") {
                continue
            }
            if trimmed.hasPrefix("def ") {
                break
            }
            guard let rest = stripURLKeyword(from: trimmed) else {
                continue
            }
            return extractQuotedValue(from: rest)
        }
        return nil
    }

    public static func extractFormulaArchiveTag(
        from formulaContents: String,
        repository: String = "goodmai/basalt"
    ) -> String? {
        guard let actualURL = extractFormulaURL(from: formulaContents),
              actualURL.utf8.allSatisfy({ $0 < 128 }) else {
            return nil
        }
        let prefix = "https://github.com/\(repository)/archive/refs/tags/"
        let suffix = ".tar.gz"
        guard actualURL.hasPrefix(prefix),
              actualURL.hasSuffix(suffix),
              actualURL.utf8.count > prefix.utf8.count + suffix.utf8.count else {
            return nil
        }
        return String(actualURL.dropFirst(prefix.count).dropLast(suffix.count))
    }
}

extension ReleaseReadinessCore {
    private static func isASCIIDigits(_ text: Substring) -> Bool {
        guard !text.isEmpty else { return false }
        for byte in text.utf8 where byte < UInt8(ascii: "0") || byte > UInt8(ascii: "9") {
            return false
        }
        return true
    }

    private static func parseNumericComponent(_ part: Substring) -> Int? {
        guard isASCIIDigits(part) else { return nil }
        if part.utf8.count > 1 && part.utf8.first == UInt8(ascii: "0") {
            return nil
        }
        return Int(part)
    }

    private static func isValidPrerelease(_ text: Substring) -> Bool {
        guard !text.isEmpty else { return false }
        let parts = text.split(separator: ".", omittingEmptySubsequences: false)
        for part in parts where !isValidPrereleaseIdentifier(part) {
            return false
        }
        return true
    }

    private static func isValidPrereleaseIdentifier(_ part: Substring) -> Bool {
        guard !part.isEmpty else { return false }
        var allDigits = true
        for byte in part.utf8 {
            guard isPrereleaseByte(byte) else { return false }
            if byte < UInt8(ascii: "0") || byte > UInt8(ascii: "9") {
                allDigits = false
            }
        }
        if allDigits && part.utf8.count > 1 && part.utf8.first == UInt8(ascii: "0") {
            return false
        }
        return true
    }

    private static func isPrereleaseByte(_ byte: UInt8) -> Bool {
        (byte >= UInt8(ascii: "0") && byte <= UInt8(ascii: "9"))
            || (byte >= UInt8(ascii: "A") && byte <= UInt8(ascii: "Z"))
            || (byte >= UInt8(ascii: "a") && byte <= UInt8(ascii: "z"))
            || byte == UInt8(ascii: "-")
    }

    private static func isValidISODate(_ date: String) -> Bool {
        guard date.utf8.count == 10, date.utf8.allSatisfy({ $0 < 128 }) else {
            return false
        }
        let parts = date.split(separator: "-", omittingEmptySubsequences: false)
        guard parts.count == 3,
              parts[0].utf8.count == 4,
              parts[1].utf8.count == 2,
              parts[2].utf8.count == 2,
              isASCIIDigits(parts[0]),
              isASCIIDigits(parts[1]),
              isASCIIDigits(parts[2]),
              let year = Int(parts[0]),
              let month = Int(parts[1]),
              let day = Int(parts[2]),
              (1 ... 12).contains(month) else {
            return false
        }
        return (1 ... daysInMonth(month, year: year)).contains(day)
    }

    private static func daysInMonth(_ month: Int, year: Int) -> Int {
        switch month {
        case 1, 3, 5, 7, 8, 10, 12:
            return 31
        case 4, 6, 9, 11:
            return 30
        case 2:
            let isLeap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
            return isLeap ? 29 : 28
        default:
            return 0
        }
    }

    private static func countMarkdownBullets(in body: String) -> Int {
        var count = 0
        var inCodeFence = false
        for rawLine in body.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") || trimmed.hasPrefix("~~~") {
                inCodeFence.toggle()
                continue
            }
            if inCodeFence { continue }
            if trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") {
                let item = trimmed.dropFirst(2).trimmingCharacters(in: .whitespaces)
                if !item.isEmpty {
                    count += 1
                }
            }
        }
        return count
    }

    private static func stripURLKeyword(from trimmed: String) -> Substring? {
        if trimmed.hasPrefix("url ") || trimmed.hasPrefix("url\t") {
            return trimmed.dropFirst(4)
        }
        return nil
    }

    private static func extractQuotedValue(from raw: Substring) -> String? {
        let trimmed = raw.trimmingCharacters(in: .whitespaces)
        guard let quote = trimmed.first, quote == "\"" || quote == "'" else {
            return nil
        }
        let afterOpen = trimmed.index(after: trimmed.startIndex)
        guard let close = trimmed[afterOpen...].firstIndex(of: quote) else {
            return nil
        }
        let value = String(trimmed[afterOpen ..< close])
        let trailing = trimmed[trimmed.index(after: close)...].trimmingCharacters(in: .whitespaces)
        guard !value.isEmpty, trailing.isEmpty || trailing.hasPrefix("#") else {
            return nil
        }
        return value
    }
}
