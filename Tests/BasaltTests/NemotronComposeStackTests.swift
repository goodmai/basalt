import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Nemotron Compose v3 stack across all 9 UMA tiers (#1686)")
struct NemotronComposeStackTests {
    @Test("Registers one Compose v3 nemotron-stack profile for every UMA tier within workingSetGB")
    func allNineTiersParseWithinBudget() throws {
        let profiles = ComposeProfileCatalog.nemotronStackProfiles
        #expect(profiles.count == ComposeMemoryTier.allCases.count)
        #expect(Set(profiles.map(\.tier)) == Set(ComposeMemoryTier.allCases))

        for profile in profiles {
            #expect(profile.id == "\(profile.tier.rawValue)-nemotron-stack")
            #expect(profile.estimatedPeakGB <= profile.tier.workingSetGB)
            let resolved = try #require(ComposeProfileCatalog.resolve(id: profile.id))
            #expect(resolved.id == profile.id)
            #expect(ComposeFile.bundled[profile.id] != nil)
            let spec = try ComposeFile.parse(profile.yaml, file: "\(profile.id).yaml")
            #expect(spec.version == 3)
            #expect(!spec.hasPipeline)
            #expect(spec.issues.isEmpty, "Profile \(profile.id) had issues: \(spec.issues)")
            #expect(spec.graphs["default"]?.output == "respond")
            #expect(spec.models["decision"]?.keep == .resident)
            #expect(spec.models["lightning"] == nil)
            #expect(spec.models["transcribe"] == nil)
        }
    }

    @Test("Canonical Nemotron PV-MACaQ IDs omit -MLX and keep PV-MACaQ on DFlash2 packs")
    func canonicalPublishedModelIDs() {
        #expect(ComposeProfileCatalog.nemotronDecision3Bit == "goodmai/NVIDIA-Nemotron-3.5-Decision-8B-PV-MACaQ-3bit")
        #expect(ComposeProfileCatalog.nemotronDecision4Bit == "goodmai/NVIDIA-Nemotron-3.5-Decision-8B-PV-MACaQ-4bit")
        #expect(ComposeProfileCatalog.nemotronCascade3Bit == "goodmai/Nemotron-Labs-Cascade-3-30B-A3B-PV-MACaQ-3bit")
        #expect(ComposeProfileCatalog.nemotronCascade4Bit == "goodmai/Nemotron-Labs-Cascade-3-30B-A3B-PV-MACaQ-4bit")
        #expect(ComposeProfileCatalog.nemotronDFlash24Bit == "goodmai/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-PV-MACaQ-4bit")
        #expect(ComposeProfileCatalog.nemotronDFlash28Bit == "goodmai/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-PV-MACaQ-8bit")
    }

    @Test("24 GB tier keeps Decision-8B 3-bit, Cascade-3 3-bit, and DFlash2 4-bit co-resident with zero swap")
    func twentyFourGBZeroSwapCoResidency() throws {
        let profile = try #require(ComposeProfileCatalog.resolve(id: "24gb-nemotron-stack"))
        let spec = try ComposeFile.parse(profile.yaml, file: "24gb-nemotron-stack.yaml")
        #expect(spec.models["decision"]?.source == .local(ComposeProfileCatalog.nemotronDecision3Bit))
        #expect(spec.models["cascade"]?.source == .local(ComposeProfileCatalog.nemotronCascade3Bit))
        #expect(spec.models["dflash2"]?.source == .local(ComposeProfileCatalog.nemotronDFlash24Bit))
        #expect(spec.models["decision"]?.keep == .resident)
        #expect(spec.models["cascade"]?.keep == .resident)
        #expect(spec.models["dflash2"]?.keep == .resident)
        #expect(spec.models["cascade"]?.speculative?.mode == "dflash")
        #expect(spec.models["cascade"]?.speculative?.drafter == "dflash2")
        #expect(spec.models["cascade"]?.speculative?.blockSize == 8)
        #expect(spec.models["cascade"]?.speculative?.verify == "spectr")

        let residentSubset = ComposeSpec(
            name: "24gb-resident-core",
            models: spec.models.filter { $0.value.keep == .resident },
            answer: "cascade"
        )
        let residentGB = ComposeV22MemoryPlanner.estimatePeakGB(
            spec: residentSubset,
            modelSizesGB: ["decision": 3.5, "cascade": 12.5, "dflash2": 0.30]
        )
        #expect(abs(residentGB - 16.3) < 1e-6)
        #expect(residentGB <= ComposeMemoryTier.gb24.workingSetGB)
        #expect(profile.estimatedResidentGB == 16.3)
    }

    @Test("16 GB tier streams Cascade-3 on demand and 64-256 GB tiers promote DFlash2 8-bit and BF16 resident models")
    func tierPrecisionAndKeepProgression() throws {
        let spec16 = try ComposeFile.parse(try #require(ComposeFile.bundled["16gb-nemotron-stack"]), file: "16gb.yaml")
        #expect(spec16.experimental.expertStreaming)
        #expect(spec16.experimental.expertCacheGB == 4.5)
        #expect(spec16.models["cascade"]?.keep == .onDemand)
        #expect(spec16.models["dflash2"] == nil)

        let spec64 = try ComposeFile.parse(try #require(ComposeFile.bundled["64gb-nemotron-stack"]), file: "64gb.yaml")
        #expect(spec64.models["decision"]?.source == .local(ComposeProfileCatalog.nemotronDecision4Bit))
        #expect(spec64.models["cascade"]?.source == .local(ComposeProfileCatalog.nemotronCascade4Bit))
        #expect(spec64.models["dflash2"]?.source == .local(ComposeProfileCatalog.nemotronDFlash28Bit))

        let spec96 = try ComposeFile.parse(try #require(ComposeFile.bundled["96gb-nemotron-stack"]), file: "96gb.yaml")
        #expect(spec96.models["decision"]?.source == .local(ComposeProfileCatalog.nemotronDecisionBF16))
        #expect(spec96.models["cascade"]?.source == .local(ComposeProfileCatalog.nemotronCascade4Bit))
        #expect(spec96.models["dflash2"]?.source == .local(ComposeProfileCatalog.nemotronDFlash28Bit))

        let spec256 = try ComposeFile.parse(try #require(ComposeFile.bundled["256gb-nemotron-stack"]), file: "256gb.yaml")
        #expect(spec256.models["decision"]?.source == .local(ComposeProfileCatalog.nemotronDecisionBF16))
        #expect(spec256.models["cascade"]?.source == .local(ComposeProfileCatalog.nemotronCascadeBF16))
        #expect(spec256.models["dflash2"]?.source == .local(ComposeProfileCatalog.nemotronDFlash2BF16))
    }

    @Test("Example YAML files parse cleanly and match bundled 24 GB and 64 GB presets")
    func exampleFilesMatchBundledPresets() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        for (fileName, presetID) in [
            ("nemotron-stack-24gb.yaml", "24gb-nemotron-stack"),
            ("nemotron-stack-64gb.yaml", "64gb-nemotron-stack"),
        ] {
            let url = root.appending(path: "docs/examples/compose/\(fileName)")
            let yaml = try String(contentsOf: url, encoding: .utf8)
            let bundled = try #require(ComposeFile.bundled[presetID])
            #expect(yaml.trimmingCharacters(in: .whitespacesAndNewlines) == bundled.trimmingCharacters(in: .whitespacesAndNewlines))
            let spec = try ComposeFile.parse(yaml, file: url.path)
            #expect(spec.version == 3)
            #expect(spec.issues.isEmpty)
        }
    }

    @Test("EN and RU localization catalogs define matching Nemotron Agent Stack preset keys")
    func localizationKeysPresent() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let en = try #require(NSDictionary(contentsOf: root.appending(path: "Localization/en.lproj/Localizable.strings")) as? [String: String])
        let ru = try #require(NSDictionary(contentsOf: root.appending(path: "Localization/ru.lproj/Localizable.strings")) as? [String: String])
        for key in [
            "compose.preset.nemotron_stack.title",
            "compose.preset.nemotron_stack.summary",
            "compose.preset.nemotron_stack.badge",
        ] {
            #expect(!(en[key] ?? "").isEmpty)
            #expect(!(ru[key] ?? "").isEmpty)
        }
    }
}
