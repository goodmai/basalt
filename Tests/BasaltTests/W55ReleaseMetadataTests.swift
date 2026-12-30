import BasaltCore
import Foundation
import Testing

@Suite("Wave 55 release metadata, semver tags, changelog entries, and formula consistency")
struct W55ReleaseMetadataTests {
    struct ValidTagCase: Sendable {
        let tag: String
        let expected: SemanticVersion
    }

    @Test("Validates canonical SemVer tags across stable and prerelease forms", arguments: Self.validTagCases)
    func validatesCanonicalSemVerTags(_ item: ValidTagCase) throws {
        let parsed = try ReleaseReadinessCore.validateVersionTag(item.tag)
        #expect(parsed == item.expected)
        #expect(parsed.tagString == item.tag)
    }

    @Test("Rejects malformed, unprefixed, non-ASCII, leading-zero, and overflowing SemVer tags", arguments: Self.invalidTagCases)
    func rejectsInvalidSemVerTags(_ badTag: String) {
        #expect(throws: ReleaseValidationError.invalidVersionTag(badTag)) {
            _ = try ReleaseReadinessCore.validateVersionTag(badTag)
        }
    }

    @Test("Orders semantic versions according to SemVer core and prerelease precedence")
    func semanticVersionOrdering() throws {
        let orderedTags = [
            "v0.25.0",
            "v0.26.0-alpha.1",
            "v0.26.0-alpha.beta",
            "v0.26.0-beta.2",
            "v0.26.0-beta.11",
            "v0.26.0-rc.1",
            "v0.26.0",
            "v1.0.0",
        ]
        let versions = try orderedTags.map { try ReleaseReadinessCore.validateVersionTag($0) }
        for index in 0 ..< (versions.count - 1) {
            #expect(versions[index] < versions[index + 1])
            #expect(!(versions[index + 1] < versions[index]))
        }
    }

    @Test("Validates bracketed, em-dash, and prerelease CHANGELOG entries while ignoring fenced headings")
    func validatesChangelogSectionsAcrossFormats() throws {
        let v26 = try ReleaseReadinessCore.validateChangelogEntry(in: Self.sampleChangelog, forTag: "v0.26.0")
        #expect(v26.version == SemanticVersion(major: 0, minor: 26, patch: 0))
        #expect(v26.date == "2026-12-30")
        #expect(v26.bulletCount == 2)

        let v27rc = try ReleaseReadinessCore.validateChangelogEntry(in: Self.sampleChangelog, forTag: "v0.27.0-rc.1")
        #expect(v27rc.date == "2028-02-29")
        #expect(v27rc.bulletCount == 1)

        let v24 = try ReleaseReadinessCore.validateChangelogEntry(in: Self.sampleChangelog, forTag: "v0.24.0")
        #expect(v24.date == "2026-12-22")
        #expect(v24.bulletCount == 1)
    }

    @Test("Rejects missing, duplicate, invalid-date, and bulletless CHANGELOG entries")
    func rejectsInvalidChangelogEntries() {
        let missingMarkdown = "# Changelog\n\n## [0.25.0] - 2026-12-28\n- Existing note\n"
        #expect(throws: ReleaseValidationError.missingChangelogSection("0.26.0")) {
            _ = try ReleaseReadinessCore.validateChangelogEntry(in: missingMarkdown, forTag: "v0.26.0")
        }

        let duplicateMarkdown = "## [0.26.0] - 2026-12-30\n- First\n\n## 0.26.0 — 2026-12-30\n- Second\n"
        #expect(throws: ReleaseValidationError.duplicateChangelogSection("0.26.0")) {
            _ = try ReleaseReadinessCore.validateChangelogEntry(in: duplicateMarkdown, forTag: "v0.26.0")
        }

        for badDate in ["2026-02-29", "2026-13-01", "2026-04-31", "2026-12-3", "not-a-date"] {
            let markdown = "## [0.26.0] - \(badDate)\n- Feature\n"
            #expect(throws: ReleaseValidationError.invalidChangelogDate(version: "0.26.0", date: badDate)) {
                _ = try ReleaseReadinessCore.validateChangelogEntry(in: markdown, forTag: "v0.26.0")
            }
        }

        let undatedMarkdown = "## [0.26.0]\n- Undated entry\n"
        #expect(throws: ReleaseValidationError.invalidChangelogDate(version: "0.26.0", date: nil)) {
            _ = try ReleaseReadinessCore.validateChangelogEntry(in: undatedMarkdown, forTag: "v0.26.0")
        }

        let bulletlessMarkdown = "## [0.26.0] - 2026-12-30\n\n### Summary only\nNo list items.\n"
        #expect(throws: ReleaseValidationError.emptyChangelogBody(version: "0.26.0")) {
            _ = try ReleaseReadinessCore.validateChangelogEntry(in: bulletlessMarkdown, forTag: "v0.26.0")
        }
    }

    @Test("Validates Homebrew formula archive URL matches tag and rejects mismatches, downgrades, and smuggling")
    func validatesFormulaURLConsistency() throws {
        let matched = try ReleaseReadinessCore.validateFormulaURLMatchesTag(
            formulaContents: Self.sampleFormulaV26,
            expectedTag: "v0.26.0"
        )
        #expect(matched.tag == "v0.26.0")
        #expect(matched.url == "https://github.com/goodmai/basalt/archive/refs/tags/v0.26.0.tar.gz")

        let singleQuoted = "class Basalt < Formula\n  url 'https://github.com/org/repo/archive/refs/tags/v1.2.3.tar.gz'\nend\n"
        let customMatch = try ReleaseReadinessCore.validateFormulaURLMatchesTag(
            formulaContents: singleQuoted,
            expectedTag: "v1.2.3",
            repository: "org/repo"
        )
        #expect(customMatch.tag == "v1.2.3")

        let stale = "class Basalt < Formula\n  url \"https://github.com/goodmai/basalt/archive/refs/tags/v0.25.0.tar.gz\"\nend\n"
        #expect(throws: ReleaseValidationError.formulaTagMismatch(
            expectedTag: "v0.26.0",
            actualURL: "https://github.com/goodmai/basalt/archive/refs/tags/v0.25.0.tar.gz"
        )) {
            _ = try ReleaseReadinessCore.validateFormulaURLMatchesTag(formulaContents: stale, expectedTag: "v0.26.0")
        }

        let httpURL = "http://github.com/goodmai/basalt/archive/refs/tags/v0.26.0.tar.gz"
        #expect(throws: ReleaseValidationError.invalidFormulaURL(httpURL)) {
            _ = try ReleaseReadinessCore.validateFormulaURLMatchesTag(formulaContents: "url \"\(httpURL)\"\n", expectedTag: "v0.26.0")
        }

        let evilURL = "https://evil.example/goodmai/basalt/archive/refs/tags/v0.26.0.tar.gz"
        #expect(throws: ReleaseValidationError.invalidFormulaURL(evilURL)) {
            _ = try ReleaseReadinessCore.validateFormulaURLMatchesTag(formulaContents: "url \"\(evilURL)\"\n", expectedTag: "v0.26.0")
        }

        let missingURL = "class Basalt < Formula\n  desc \"Basalt\"\n  def install\n    url \"https://github.com/goodmai/basalt/archive/refs/tags/v0.26.0.tar.gz\"\n  end\nend\n"
        #expect(throws: ReleaseValidationError.missingFormulaURL) {
            _ = try ReleaseReadinessCore.validateFormulaURLMatchesTag(formulaContents: missingURL, expectedTag: "v0.26.0")
        }
    }

    @Test("Repository CHANGELOG.md, Formula/basalt.rb, and Monograph 1-10 index satisfy release readiness invariants")
    func repositoryReleaseMetadataInvariants() throws {
        let root = try Self.findRepoRoot()

        let changelog = try String(contentsOf: root.appending(path: "CHANGELOG.md"), encoding: .utf8)
        let entry26 = try ReleaseReadinessCore.validateChangelogEntry(in: changelog, forTag: "v0.26.0")
        #expect(entry26.date == "2026-12-30")
        #expect(entry26.bulletCount >= 5)
        let latest = try #require(ChangelogParser.section(for: nil, in: changelog))
        #expect(latest.version == "0.26.0")

        let formula = try String(contentsOf: root.appending(path: "Formula/basalt.rb"), encoding: .utf8)
        let formulaTag = try #require(ReleaseReadinessCore.extractFormulaArchiveTag(from: formula))
        let formulaMatch = try ReleaseReadinessCore.validateFormulaURLMatchesTag(
            formulaContents: formula,
            expectedTag: formulaTag
        )
        #expect(formulaMatch.tag == formulaTag)
        let formulaVersion = try ReleaseReadinessCore.validateVersionTag(formulaTag)
        let appVersion = try ReleaseReadinessCore.validateVersionTag("v\(HealthResponse.version)")
        #expect(formulaVersion <= appVersion)

        let monographDir = root.appending(path: "docs/monograph")
        let monographIndex = try String(contentsOf: monographDir.appending(path: "README.md"), encoding: .utf8)
        for fileName in Self.expectedMonographs {
            #expect(monographIndex.contains("(\(fileName))"))
            #expect(FileManager.default.fileExists(atPath: monographDir.appending(path: fileName).path))
        }
        #expect(monographIndex.contains("#1813"))
        #expect(monographIndex.contains("#1829"))
    }
}

extension W55ReleaseMetadataTests {
    static let validTagCases: [ValidTagCase] = [
        ValidTagCase(tag: "v0.26.0", expected: SemanticVersion(major: 0, minor: 26, patch: 0)),
        ValidTagCase(tag: "v1.0.0", expected: SemanticVersion(major: 1, minor: 0, patch: 0)),
        ValidTagCase(tag: "v12.34.56", expected: SemanticVersion(major: 12, minor: 34, patch: 56)),
        ValidTagCase(tag: "v0.26.0-rc.1", expected: SemanticVersion(major: 0, minor: 26, patch: 0, prerelease: "rc.1")),
        ValidTagCase(tag: "v1.0.0-alpha.0", expected: SemanticVersion(major: 1, minor: 0, patch: 0, prerelease: "alpha.0")),
        ValidTagCase(tag: "v2.3.4-beta-2.0a", expected: SemanticVersion(major: 2, minor: 3, patch: 4, prerelease: "beta-2.0a")),
    ]

    static let invalidTagCases: [String] = [
        "",
        "0.26.0",
        "V0.26.0",
        "v0.26",
        "v0.26.0.1",
        "v0.026.0",
        "v00.26.0",
        "v0.26.0-",
        "v0.26.0-rc..1",
        "v0.26.0-01",
        "v0.26.0+build.1",
        " v0.26.0",
        "v0.26.0\n",
        "v\u{0301}0.26.0",
        "v999999999999999999999999.0.0",
    ]

    static let expectedMonographs: [String] = [
        "evo.ru.md",
        "finetune.ru.md",
        "additive.ru.md",
        "moe-experts.ru.md",
        "weight-surgery.ru.md",
        "frontier-dec2026.ru.md",
        "weight-viz-3d.ru.md",
        "frontier-dec2026-2027.ru.md",
        "worlds-3d-4d.ru.md",
        "rsi-steering-abliteration-quant.ru.md",
    ]

    static let sampleFormulaV26 = """
    class Basalt < Formula
      homepage "https://github.com/goodmai/basalt"
      url "https://github.com/goodmai/basalt/archive/refs/tags/v0.26.0.tar.gz"
    end
    """

    static let sampleChangelog = """
    # Changelog

    ## Unreleased

    ## [0.26.0] - 2026-12-30

    ### Highlights
    - Added native CALE, Hy4.1-flash, and MACaQ-VQ v2 Metal LDLQ kernels.
    - Indexed Monographs 9 and 10.

    ```markdown
    ## [0.26.0] - 2026-12-30
    - Fake fenced heading must not create a duplicate section
    ```

    ## [0.27.0-rc.1] - 2028-02-29
    * Verified leap-day prerelease entry.

    ## 0.24.0 — 2026-12-22
    - Previous stable release entry.
    """

    static func findRepoRoot(from filePath: String = #filePath) throws -> URL {
        var current = URL(fileURLWithPath: filePath).deletingLastPathComponent()
        for _ in 0 ..< 10 {
            if FileManager.default.fileExists(atPath: current.appending(path: "Package.swift").path) {
                return current
            }
            current = current.deletingLastPathComponent()
        }
        throw CocoaError(.fileNoSuchFile)
    }
}
