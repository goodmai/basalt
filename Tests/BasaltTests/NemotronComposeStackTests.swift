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
            let step = try #require(spec.graphs["default"]?.steps.last)
            let nano = profile.tier == .gb16 || profile.tier == .gb24
            #expect(step.enableThinking == (nano ? false : nil))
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

    @Test("16 and 24 GB use Nano instead of promising co-residency beyond the working set")
    func smallTiersUseNano() throws {
        let minimumGB = Double(6_417_117_184 + 17_284_503_936 + 472_875_776) / 1e9
        #expect(minimumGB > ComposeMemoryTier.gb24.workingSetGB)
        for (tier, router, expected) in [
            (ComposeMemoryTier.gb16, ComposeProfileCatalog.nemotronDecision3Bit, 10.7),
            (.gb24, ComposeProfileCatalog.nemotronDecision4Bit, 11.5),
        ] {
            let profile = try #require(ComposeProfileCatalog.resolve(id: "\(tier.rawValue)-nemotron-stack"))
            let spec = try ComposeFile.parse(profile.yaml, file: profile.id)
            #expect(spec.models.count == 2)
            #expect(spec.models["decision"]?.source == .local(router))
            #expect(spec.models["nano"]?.source == .local("goodmai/NVIDIA-Nemotron-3-Nano-4B-4bit"))
            #expect(spec.models["nano"]?.keep == .resident)
            #expect(spec.models["nano"]?.speculative == nil)
            #expect(profile.primaryModel == ComposeProfileCatalog.nemotronNano4Bit)
            #expect(abs(profile.estimatedResidentGB - expected) < 1e-6)
            #expect(!spec.experimental.expertStreaming)
            let specialist = try #require(ComposeProfileCatalog.nemotronStackProfiles.first { $0.id == profile.id })
            #expect(!specialist.badges.contains("0 Swap"))
        }
    }

    @Test("All tiers cover checkpoint bytes and the two GB runtime allowance")
    func realisticTierFootprints() throws {
        for (tier, decision, responder, draft) in [
            (ComposeMemoryTier.gb16, 6_417_224_320, 2_237_078_664, 0),
            (.gb24, 7_262_377_320, 2_237_078_664, 0),
            (.gb36, 6_417_224_320, 17_284_566_392, 472_895_296),
            (.gb48, 7_262_377_320, 20_956_417_400, 675_893_056),
            (.gb64, 7_262_377_320, 20_956_417_400, 675_893_056),
            (.gb96, 16_979_143_792, 20_956_417_400, 675_893_056),
            (.gb128, 16_979_143_792, 63_156_689_416, 1_056_256_072),
            (.gb192, 16_979_143_792, 63_156_689_416, 1_056_256_072),
            (.gb256, 16_979_143_792, 63_156_689_416, 1_056_256_072),
        ] {
            let profile = try #require(ComposeProfileCatalog.resolve(id: "\(tier.rawValue)-nemotron-stack"))
            let spec = try ComposeFile.parse(profile.yaml, file: profile.id)
            let sizes = [
                "decision": Double(decision) / 1e9,
                draft == 0 ? "nano" : "cascade": Double(responder) / 1e9,
                "dflash2": Double(draft) / 1e9,
            ]
            let weights = ComposeV22MemoryPlanner.estimatePeakGB(spec: spec, modelSizesGB: sizes)
            #expect(abs(weights - Double(decision + responder + draft) / 1e9) < 1e-6)
            #expect(profile.estimatedResidentGB >= weights + 2.0)
            #expect(profile.estimatedResidentGB < weights + 2.1)
            #expect(profile.estimatedResidentGB <= tier.workingSetGB)
        }
    }

    @Test("32–36 GB starts Cascade-3 with DFlash2 and larger tiers promote precision")
    func tierPrecisionAndKeepProgression() throws {
        let spec = try ComposeFile.parse(try #require(ComposeFile.bundled["32-36gb-nemotron-stack"]), file: "36gb.yaml")
        #expect(spec.models["decision"]?.source == .local(ComposeProfileCatalog.nemotronDecision3Bit))
        #expect(spec.models["cascade"]?.source == .local(ComposeProfileCatalog.nemotronCascade3Bit))
        #expect(spec.models["dflash2"]?.source == .local(ComposeProfileCatalog.nemotronDFlash24Bit))
        #expect(spec.models["cascade"]?.keep == .resident)
        #expect(spec.models["dflash2"]?.keep == .resident)
        #expect(spec.models["cascade"]?.speculative?.mode == "dflash")
        #expect(spec.models["cascade"]?.speculative?.drafter == "dflash2")
        #expect(spec.models["cascade"]?.speculative?.blockSize == 8)
        #expect(spec.models["cascade"]?.speculative?.verify == "spectr")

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
