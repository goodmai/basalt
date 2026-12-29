import BasaltAppCore
import BasaltCore
import Foundation
import Testing

@Suite("W48UIAndL10nParityTests")
struct W48UIAndL10nParityTests {
    @Test("EN and RU Localizable.strings have valid syntax, zero duplicates, and identical key sets")
    func localizableStringsSyntaxAndParity() throws {
        let enTable = try Self.loadStringsTable(locale: "en")
        let ruTable = try Self.loadStringsTable(locale: "ru")
        let enParsed = try Self.parseOrderedKeys(locale: "en")
        let ruParsed = try Self.parseOrderedKeys(locale: "ru")

        #expect(enParsed.invalidLines.isEmpty, "Invalid EN .strings lines: \(enParsed.invalidLines)")
        #expect(ruParsed.invalidLines.isEmpty, "Invalid RU .strings lines: \(ruParsed.invalidLines)")
        #expect(enParsed.duplicates.isEmpty, "Duplicate EN keys: \(enParsed.duplicates)")
        #expect(ruParsed.duplicates.isEmpty, "Duplicate RU keys: \(ruParsed.duplicates)")
        #expect(Set(enTable.keys) == Set(ruTable.keys))
        #expect(Set(enParsed.keys) == Set(enTable.keys))
        #expect(Set(ruParsed.keys) == Set(ruTable.keys))
    }

    @Test("Every key in FrontierModelBadgeCatalog exists in EN and RU Localizable.strings with distinct, non-empty, translated values")
    func everyCatalogKeyHasValidDistinctENAndRUTranslations() throws {
        let en = try Self.loadStringsTable(locale: "en")
        let ru = try Self.loadStringsTable(locale: "ru")
        let keys = FrontierModelBadgeCatalog.allLocalizationKeys

        #expect(keys.count == 78)
        #expect(Set(keys).count == keys.count)

        for key in keys {
            let enValue = try #require(en[key], "Missing EN Localizable.strings key: \(key)")
            let ruValue = try #require(ru[key], "Missing RU Localizable.strings key: \(key)")
            #expect(!Self.isUntranslatedPlaceholder(enValue, forKey: key), "Invalid EN placeholder for \(key): \(enValue)")
            #expect(!Self.isUntranslatedPlaceholder(ruValue, forKey: key), "Invalid RU placeholder for \(key): \(ruValue)")
            #expect(enValue != ruValue, "EN and RU values must be distinct for \(key)")
            #expect(Self.containsCyrillic(ruValue), "RU translation should contain Cyrillic for \(key): \(ruValue)")
            let enPlaceholders = try Self.formatPlaceholders(in: enValue)
            let ruPlaceholders = try Self.formatPlaceholders(in: ruValue)
            #expect(enPlaceholders == ruPlaceholders, "Format placeholder mismatch for \(key)")
        }
    }

    @Test("FrontierModelBadgeCatalog covers all six frontier model families, Monograph 10 Compose v2.4, CALE, and Worlds recipes")
    func catalogCoversAllFrontierFamiliesAndRecipes() throws {
        let expectedFamilies: [FrontierModelFamilyID] = [
            .hyV4Flash,
            .neutrino2,
            .caleCartridgeMLXv1,
            .qwen4Exp,
            .museGlimmer,
            .photon,
        ]
        #expect(FrontierModelBadgeCatalog.modelFamilies.map(\.family) == expectedFamilies)
        #expect(Set(FrontierModelBadgeCatalog.modelFamilies.map(\.id)).count == 6)
        for family in expectedFamilies {
            let entry = FrontierModelBadgeCatalog.entry(for: family)
            #expect(entry.family == family && entry.id == family.rawValue)
            #expect(!entry.titleKey.isEmpty && !entry.summaryKey.isEmpty)
            #expect(!entry.badgeKeys.isEmpty && !entry.memoryTierHintKey.isEmpty)
            #expect(entry.memoryTier.nominalGB >= 16)
            #expect(!FrontierModelBadgeCatalog.localized(entry.titleKey).isEmpty)
        }

        let m10 = FrontierModelBadgeCatalog.recipes(in: .monograph10)
        #expect(m10.map(\.id) == ["m10.governance", "m10.steering", "m10.surgery", "m10.quant"])
        let cale = FrontierModelBadgeCatalog.recipes(in: .cale)
        #expect(cale.map(\.id) == ["cale.ragged_moe"])
        let worlds = FrontierModelBadgeCatalog.recipes(in: .worlds)
        #expect(worlds.map(\.id) == ["worlds.cutscene", "worlds.simready", "worlds.lajepa"])
        #expect(FrontierModelBadgeCatalog.cutsceneStageKeys.count == 5)
        #expect(FrontierModelBadgeCatalog.caleActionKeys.count == 2)

        let recipe = try #require(FrontierModelBadgeCatalog.recipe(id: "CALE.RAGGED_MOE"))
        #expect(recipe.id == "cale.ragged_moe" && recipe.memoryTier == .gb24)
        #expect(!recipe.titleKey.isEmpty && !recipe.summaryKey.isEmpty && !recipe.badgeKeys.isEmpty && !recipe.memoryTierHintKey.isEmpty)
        #expect(FrontierModelBadgeCatalog.recipe(id: "nonexistent") == nil)
    }

    @Test("License provenance accurately marks neutrino2 and hy_v4_flash as non-Apache-2.0 and permissive families as Apache-2.0")
    func licenseProvenanceMarksNonApacheFamiliesAccurately() throws {
        let en = try Self.loadStringsTable(locale: "en")
        let ru = try Self.loadStringsTable(locale: "ru")

        let neutrino = FrontierModelBadgeCatalog.entry(for: .neutrino2)
        #expect(neutrino.license.licenseIdentifier == "Fermion Community License 1.1")
        #expect(!neutrino.license.isApache2Compatible)
        #expect(neutrino.license.requiresNonApacheWarning)
        #expect(en[neutrino.license.badgeKey]?.contains("Non-Apache-2.0") == true)
        #expect(en[neutrino.license.noticeKey]?.contains("Fermion Community License 1.1") == true)
        #expect(ru[neutrino.license.badgeKey]?.contains("Не Apache-2.0") == true)
        #expect(ru[neutrino.license.noticeKey]?.contains("Fermion Community License 1.1") == true)

        let hyFlash = FrontierModelBadgeCatalog.entry(for: .hyV4Flash)
        #expect(hyFlash.license.licenseIdentifier == "Tencent Hy License")
        #expect(!hyFlash.license.isApache2Compatible)
        #expect(hyFlash.license.requiresNonApacheWarning)
        #expect(en[hyFlash.license.badgeKey]?.contains("Non-Apache-2.0") == true)
        #expect(en[hyFlash.license.noticeKey]?.contains("Tencent Hy License") == true)
        #expect(ru[hyFlash.license.badgeKey]?.contains("Не Apache-2.0") == true)
        #expect(ru[hyFlash.license.noticeKey]?.contains("Tencent Hy License") == true)

        #expect(FrontierModelBadgeCatalog.nonApacheModelFamilies.map(\.family) == [.hyV4Flash, .neutrino2])

        for apacheFamily: FrontierModelFamilyID in [.caleCartridgeMLXv1, .qwen4Exp, .museGlimmer, .photon] {
            let entry = FrontierModelBadgeCatalog.entry(for: apacheFamily)
            #expect(entry.license.licenseIdentifier == "Apache-2.0")
            #expect(entry.license.isApache2Compatible)
            #expect(!entry.license.requiresNonApacheWarning)
        }
    }

    @Test("Identifier resolution handles canonical IDs, aliases, repo slugs, negative lookalikes, and Codable round-trip")
    func identifierResolutionAndCodableRoundTrip() throws {
        let matches: [(String, FrontierModelFamilyID)] = [
            ("hy_v4_flash", .hyV4Flash),
            ("Tencent/Hy4.1-Flash", .hyV4Flash),
            ("neutrino2", .neutrino2),
            ("fv51", .neutrino2),
            ("FermionResearch/Neutrino-2", .neutrino2),
            ("FermionResearch/Neutrino-2-Draft", .neutrino2),
            ("cale_cartridge_mlx_v1", .caleCartridgeMLXv1),
            ("local/cale-cartridge-v1", .caleCartridgeMLXv1),
            ("qwen4_exp", .qwen4Exp),
            ("Qwen/Qwen4-Exp-35B", .qwen4Exp),
            ("muse_glimmer", .museGlimmer),
            ("local/Muse-Glimmer-4bit", .museGlimmer),
            ("photon", .photon),
            ("local/PHOTON-4B", .photon),
        ]
        for (input, expected) in matches {
            #expect(FrontierModelBadgeCatalog.resolve(identifier: input)?.family == expected, "Failed to resolve \(input)")
        }
        for unknown in ["", "   ", "org/scale-7b", "org/photonic-8b", "meta-llama/Llama-3-8B"] {
            #expect(FrontierModelBadgeCatalog.resolve(identifier: unknown) == nil, "Unexpected match for \(unknown)")
        }

        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        let encodedFamilies = try encoder.encode(FrontierModelBadgeCatalog.modelFamilies)
        #expect(try decoder.decode([FrontierModelBadgeEntry].self, from: encodedFamilies) == FrontierModelBadgeCatalog.modelFamilies)
        let encodedRecipes = try encoder.encode(FrontierModelBadgeCatalog.recipes)
        #expect(try decoder.decode([FrontierRecipeBadgeEntry].self, from: encodedRecipes) == FrontierModelBadgeCatalog.recipes)
    }

    @Test("FrontierModelBadgeCatalog stays decoupled from BasaltInference and MLX")
    func catalogRemainsPureValueCoreWithoutInferenceOrMLXImports() throws {
        let sourceURL = Self.repoRoot.appending(path: "Sources/BasaltAppCore/Library/FrontierModelBadgeCatalog.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)
        let imports = source
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { $0.hasPrefix("import ") }
        #expect(imports.contains("import BasaltCore"))
        #expect(imports.contains("import Foundation"))
        #expect(!imports.contains { $0.contains("BasaltInference") || $0.contains("MLX") })
    }
}

extension W48UIAndL10nParityTests {
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static func stringsURL(locale: String) -> URL {
        repoRoot.appending(path: "Localization/\(locale).lproj/Localizable.strings")
    }

    private static func loadStringsTable(locale: String) throws -> [String: String] {
        let url = stringsURL(locale: locale)
        return try #require(NSDictionary(contentsOf: url) as? [String: String])
    }

    private static func parseOrderedKeys(locale: String) throws -> (keys: [String], duplicates: [String], invalidLines: [Int]) {
        let raw = try String(contentsOf: stringsURL(locale: locale), encoding: .utf8)
        let regex = try NSRegularExpression(pattern: #"^"((?:[^"\\]|\\.)*)"\s*=\s*"(?:[^"\\]|\\.)*";$"#)
        var seen: Set<String> = []
        var keys: [String] = []
        var duplicates: [String] = []
        var invalidLines: [Int] = []
        for (idx, line) in raw.components(separatedBy: .newlines).enumerated() {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            let range = NSRange(trimmed.startIndex..., in: trimmed)
            guard let match = regex.firstMatch(in: trimmed, range: range),
                  let keyRange = Range(match.range(at: 1), in: trimmed) else {
                invalidLines.append(idx + 1)
                continue
            }
            let key = String(trimmed[keyRange])
            keys.append(key)
            if !seen.insert(key).inserted {
                duplicates.append(key)
            }
        }
        return (keys, duplicates, invalidLines)
    }

    private static func formatPlaceholders(in value: String) throws -> [String] {
        let regex = try NSRegularExpression(pattern: #"%(?:lld|ld|d|f|@)"#)
        let range = NSRange(value.startIndex..., in: value)
        return regex.matches(in: value, range: range).compactMap { match in
            Range(match.range, in: value).map { String(value[$0]) }
        }
    }

    private static func containsCyrillic(_ value: String) -> Bool {
        value.unicodeScalars.contains { scalar in
            (0x0400 ... 0x04FF).contains(scalar.value)
        }
    }

    private static func isUntranslatedPlaceholder(_ value: String, forKey key: String) -> Bool {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed == key { return true }
        let upper = trimmed.uppercased()
        let banned = ["TODO", "TBD", "FIXME", "???", "UNTRANSLATED", "PLACEHOLDER"]
        return banned.contains { upper.contains($0) }
    }
}
