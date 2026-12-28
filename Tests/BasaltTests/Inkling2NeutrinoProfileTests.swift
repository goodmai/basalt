import Darwin
import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Inkling 2 Neutrino-2 checkpoint profile, 131K Fermion-KV budget, draft cutoff and Gate C contract (#1783)")
struct Inkling2NeutrinoProfileTests {
    static let inkling2ConfigFixture = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appendingPathComponent("Fixtures/Inkling2/config.json")

    static func makeContainerBytes(magic: String, jsonHeader: String, trailingPayloadBytes: Int = 32) -> Data {
        var data = Data(magic.utf8)
        let headerData = Data(jsonHeader.utf8)
        var length = UInt64(headerData.count).littleEndian
        withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
        data.append(headerData)
        if trailingPayloadBytes > 0 { data.append(Data(repeating: 0xAB, count: trailingPayloadBytes)) }
        return data
    }

    static func withTempDirectory(_ body: (URL) throws -> Void) throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("neutrino2-profile-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try body(directory)
    }

    @Test("Canonical Neutrino-2 profile matches Inkling-2-Mini geometry, weight footprints and KVCacheGeometry short-conv state")
    func profileMatchesInkling2MiniFixture() throws {
        let profile = Inkling2NeutrinoProfile.neutrino2
        let configData = try Data(contentsOf: Self.inkling2ConfigFixture)
        let config = try JSONDecoder().decode(Inkling2Configuration.self, from: configData).validated()
        let rawJSON = try #require(try JSONSerialization.jsonObject(with: configData) as? [String: Any])
        let geometry = try #require(KVCacheGeometry(config: rawJSON))

        #expect(profile.matches(config))
        #expect(profile.parameterCount == 26_400_000_000)
        #expect(profile.totalVisits == 48)
        #expect(profile.globalVisits == 8)
        #expect(profile.localVisits == 40)
        #expect(profile.shortConvFixedStateBytes == geometry.fixedStateBytes)
        #expect(profile.shortConvFixedStateBytes == 1_916_928)
        #expect(profile.weights.appleSiliconBytes == 4_841_920_896)
        #expect(profile.weights.cudaBytes == 4_795_427_584)
        #expect(profile.weights.draftHeadBytes == 137_539_456)
        #expect(profile.draftPolicy.maxLookaheadTokens == 16)
        #expect(profile.draftPolicy.contextCutoffTokens == 32_768)
        #expect(profile.kvBudget.targetContextTokens == 131_072)
        #expect(profile.kvBudget.ramCeilingBytes == 6_300_000_000)

        let encoded = try JSONEncoder().encode(profile)
        let decoded = try JSONDecoder().decode(Inkling2NeutrinoProfile.self, from: encoded)
        #expect(decoded == profile)
    }

    @Test("Checkpoint inspection detects FV51MAC1 weights alone and with an optional FEAG3M01 EAGLE-3 v2 draft head")
    func checkpointDetectionOnSyntheticTempDirectory() throws {
        try Self.withTempDirectory { dir in
            let weightsHeader = #"{"format":"fermion_v51_mac_v1","n_side":475}"#
            let weightsURL = dir.appendingPathComponent("neutrino-2-mac.weights")
            let weightsPayload = Self.makeContainerBytes(magic: "FV51MAC1", jsonHeader: weightsHeader, trailingPayloadBytes: 64)
            try weightsPayload.write(to: weightsURL)

            let weightsOnly = try Inkling2NeutrinoProfile.inspectCheckpointDirectory(at: dir)
            #expect(weightsOnly.isNeutrino2Checkpoint)
            #expect(!weightsOnly.hasDraftHead)
            #expect(weightsOnly.rejectedEntries.isEmpty)
            let weightsSig = try #require(weightsOnly.weights)
            #expect(weightsSig.magic == .weightsV51Mac)
            #expect(weightsSig.filename == "neutrino-2-mac.weights")
            #expect(weightsSig.headerLengthBytes == UInt64(weightsHeader.utf8.count))
            #expect(weightsSig.fileSizeBytes == Int64(weightsPayload.count))

            let draftHeader = #"{"format":"fermion_v51_eagle3_v2_nf4_mac_v2","arch":"eagle3_v2_nf4_g128_v2"}"#
            let draftURL = dir.appendingPathComponent("neutrino-2-draft-mac-v4.weights")
            let draftPayload = Self.makeContainerBytes(magic: "FEAG3M01", jsonHeader: draftHeader, trailingPayloadBytes: 48)
            try draftPayload.write(to: draftURL)

            let combined = try Inkling2NeutrinoProfile.inspectCheckpointDirectory(at: dir)
            #expect(combined.isNeutrino2Checkpoint)
            #expect(combined.hasDraftHead)
            #expect(combined.rejectedEntries.isEmpty)
            let draftSig = try #require(combined.draftHead)
            #expect(draftSig.magic == .draftEagle3V2)
            #expect(draftSig.filename == "neutrino-2-draft-mac-v4.weights")
            #expect(draftSig.headerLengthBytes == UInt64(draftHeader.utf8.count))
            #expect(draftSig.fileSizeBytes == Int64(draftPayload.count))
        }
    }
}

extension Inkling2NeutrinoProfileTests {
    @Test("Checkpoint inspection fails closed on bad magic, truncated headers and claimed header length exceeding file size")
    func checkpointInspectionRejectsMalformedContainers() throws {
        try Self.withTempDirectory { dir in
            let badMagicURL = dir.appendingPathComponent("bad-magic.weights")
            try Self.makeContainerBytes(magic: "BADMAGIC", jsonHeader: "{}").write(to: badMagicURL)
            #expect(throws: NeutrinoInspectionError.unknownMagic("bad-magic.weights")) {
                try Inkling2NeutrinoProfile.inspectContainerHeader(at: badMagicURL, under: dir)
            }

            let truncatedURL = dir.appendingPathComponent("truncated.weights")
            try Data("FV51MAC1".utf8).write(to: truncatedURL)
            #expect(throws: NeutrinoInspectionError.truncatedHeader("truncated.weights")) {
                try Inkling2NeutrinoProfile.inspectContainerHeader(at: truncatedURL, under: dir)
            }

            var oversized = Data("FV51MAC1".utf8)
            var claimed = UInt64(4096).littleEndian
            withUnsafeBytes(of: &claimed) { oversized.append(contentsOf: $0) }
            oversized.append(Data(repeating: 0, count: 16))
            let oversizedURL = dir.appendingPathComponent("oversized.weights")
            try oversized.write(to: oversizedURL)
            #expect(throws: NeutrinoInspectionError.invalidHeaderLength("oversized.weights", 4096)) {
                try Inkling2NeutrinoProfile.inspectContainerHeader(at: oversizedURL, under: dir)
            }

            let summary = try Inkling2NeutrinoProfile.inspectCheckpointDirectory(at: dir)
            #expect(!summary.isNeutrino2Checkpoint)
            #expect(!summary.hasDraftHead)
            #expect(summary.rejectedEntries == ["bad-magic.weights", "oversized.weights", "truncated.weights"])
        }
    }

    @Test("Checkpoint inspection rejects escaping symlinks and non-regular FIFO entries without blocking")
    func checkpointInspectionRejectsEscapingSymlinksAndFIFOs() throws {
        try Self.withTempDirectory { dir in
            let fifoURL = dir.appendingPathComponent("pipe.weights")
            try #require(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
            #expect(throws: NeutrinoInspectionError.notRegularFile("pipe.weights")) {
                try Inkling2NeutrinoProfile.inspectContainerHeader(at: fifoURL, under: dir)
            }

            try Self.withTempDirectory { outside in
                let externalWeights = outside.appendingPathComponent("external.weights")
                try Self.makeContainerBytes(magic: "FV51MAC1", jsonHeader: "{}").write(to: externalWeights)
                let escapeLink = dir.appendingPathComponent("escape.weights")
                try FileManager.default.createSymbolicLink(at: escapeLink, withDestinationURL: externalWeights)

                #expect(throws: NeutrinoInspectionError.pathEscapesRoot("escape.weights")) {
                    try Inkling2NeutrinoProfile.inspectContainerHeader(at: escapeLink, under: dir)
                }

                let summary = try Inkling2NeutrinoProfile.inspectCheckpointDirectory(at: dir)
                #expect(!summary.isNeutrino2Checkpoint)
                #expect(summary.rejectedEntries == ["escape.weights", "pipe.weights"])
            }
        }
    }

    @Test("131K RAM budget fits within 6.3 GB in 4-bit Fermion-KV while BF16 KV exceeds 6.3 GB and 16 GB")
    func memoryBudget131KFermionKVVsBF16() throws {
        let profile = Inkling2NeutrinoProfile.neutrino2
        let context131K = 131_072
        let ceiling63GB = profile.kvBudget.ramCeilingBytes
        let sixteenGB: Int64 = 16_000_000_000

        let fermion131K = try profile.estimateMemory(
            contextTokens: context131K, weightTier: .appleSiliconFV51, kvMode: .fermionKV4Bit, draftAttached: true
        )
        #expect(!fermion131K.draftActive)
        #expect(fermion131K.draftWeightBytes == 0 && fermion131K.draftKVBytes == 0)
        #expect(fermion131K.globalKVBytes == 1_207_959_552)
        #expect(fermion131K.localKVBytes == 167_772_160)
        #expect(fermion131K.totalBytes == 6_219_569_536)
        #expect(fermion131K.fits(ramLimitBytes: ceiling63GB))

        let hybridBF16 = try profile.estimateMemory(contextTokens: context131K, weightTier: .appleSiliconFV51, kvMode: .hybridBF16)
        #expect(hybridBF16.globalKVBytes == 4_294_967_296)
        #expect(!hybridBF16.fits(ramLimitBytes: ceiling63GB))

        let unwindowedBF16 = try profile.estimateMemory(contextTokens: context131K, weightTier: .appleSiliconFV51, kvMode: .unwindowedBF16)
        #expect(unwindowedBF16.totalKVBytes > sixteenGB)
        #expect(!unwindowedBF16.fits(ramLimitBytes: sixteenGB))

        let officialNVFP4WithBF16KV = try profile.estimateMemory(contextTokens: context131K, weightTier: .officialNVFP4, kvMode: .hybridBF16)
        #expect(!officialNVFP4WithBF16KV.fits(ramLimitBytes: sixteenGB))
    }
}

extension Inkling2NeutrinoProfileTests {
    @Test("Memory estimator includes active draft footprint below 32K cutoff and rejects negative or overflowing context lengths")
    func memoryBudget32KDraftAndOverflowGuards() throws {
        let profile = Inkling2NeutrinoProfile.neutrino2
        let draftAt32K = try profile.estimateMemory(
            contextTokens: 32_752, weightTier: .appleSiliconFV51, kvMode: .fermionKV4Bit, draftAttached: true
        )
        #expect(draftAt32K.draftActive)
        #expect(draftAt32K.draftWeightBytes == profile.weights.draftHeadBytes)
        #expect(draftAt32K.draftKVBytes == 41_943_040)
        #expect(draftAt32K.fits(ramLimitBytes: profile.kvBudget.ramCeilingBytes))

        let cudaAt131K = try profile.estimateMemory(contextTokens: 131_072, weightTier: .cudaPacked, kvMode: .fermionKV4Bit)
        #expect(cudaAt131K.weightBytes == 4_795_427_584)
        #expect(cudaAt131K.fits(ramLimitBytes: profile.kvBudget.ramCeilingBytes))

        #expect(throws: NeutrinoValidationError.negativeContextTokens(-1)) {
            try profile.estimateMemory(contextTokens: -1)
        }
        #expect(throws: NeutrinoValidationError.contextTokensOverflow(Int.max)) {
            try profile.estimateMemory(contextTokens: Int.max, kvMode: .unwindowedBF16)
        }
    }

    struct DraftCutoffCase: Sendable {
        let contextTokens: Int
        let requestedLookahead: Int
        let draftHeadPresent: Bool
        let expected: NeutrinoDraftDecision
    }

    static let draftCutoffCases: [DraftCutoffCase] = [
        DraftCutoffCase(contextTokens: 0, requestedLookahead: 16, draftHeadPresent: true, expected: .enabled(lookaheadTokens: 16, remainingContextHeadroom: 32_752)),
        DraftCutoffCase(contextTokens: 16_384, requestedLookahead: 8, draftHeadPresent: true, expected: .enabled(lookaheadTokens: 8, remainingContextHeadroom: 16_376)),
        DraftCutoffCase(contextTokens: 32_752, requestedLookahead: 16, draftHeadPresent: true, expected: .enabled(lookaheadTokens: 16, remainingContextHeadroom: 0)),
        DraftCutoffCase(contextTokens: 32_760, requestedLookahead: 16, draftHeadPresent: true, expected: .disabled(reason: .contextExceedsCutoff)),
        DraftCutoffCase(contextTokens: 32_768, requestedLookahead: 1, draftHeadPresent: true, expected: .disabled(reason: .contextExceedsCutoff)),
        DraftCutoffCase(contextTokens: 32_769, requestedLookahead: 1, draftHeadPresent: true, expected: .disabled(reason: .contextExceedsCutoff)),
        DraftCutoffCase(contextTokens: 131_072, requestedLookahead: 16, draftHeadPresent: true, expected: .disabled(reason: .contextExceedsCutoff)),
        DraftCutoffCase(contextTokens: Int.max, requestedLookahead: 1, draftHeadPresent: true, expected: .disabled(reason: .contextExceedsCutoff)),
        DraftCutoffCase(contextTokens: 1_024, requestedLookahead: 17, draftHeadPresent: true, expected: .disabled(reason: .lookaheadExceedsMaximum)),
        DraftCutoffCase(contextTokens: 1_024, requestedLookahead: 0, draftHeadPresent: true, expected: .disabled(reason: .invalidLookaheadTokens)),
        DraftCutoffCase(contextTokens: -1, requestedLookahead: 4, draftHeadPresent: true, expected: .disabled(reason: .invalidContextTokens)),
        DraftCutoffCase(contextTokens: 1_024, requestedLookahead: 8, draftHeadPresent: false, expected: .disabled(reason: .draftHeadNotPresent)),
    ]

    @Test("Draft context-cutoff policy admits lookahead within 32,768 tokens and refuses lookahead crossing cutoff or bounds", arguments: draftCutoffCases)
    func draftContextCutoffPolicy(_ item: DraftCutoffCase) throws {
        let policy = Inkling2NeutrinoProfile.neutrino2.draftPolicy
        let decision = policy.evaluate(contextTokens: item.contextTokens, requestedLookahead: item.requestedLookahead, draftHeadPresent: item.draftHeadPresent)
        #expect(decision == item.expected)

        switch item.expected {
        case .enabled(let lookahead, _):
            let validated = try policy.validate(contextTokens: item.contextTokens, requestedLookahead: item.requestedLookahead, draftHeadPresent: item.draftHeadPresent)
            #expect(validated == lookahead)
        case .disabled(let reason):
            #expect(throws: NeutrinoValidationError.draftRefused(reason)) {
                try policy.validate(contextTokens: item.contextTokens, requestedLookahead: item.requestedLookahead, draftHeadPresent: item.draftHeadPresent)
            }
        }
    }

    @Test("Clean-room license tag flags Fermion Community License 1.1 as non-Apache-2.0 and Gate C mandates GPQA-Diamond, strict IFEval and JSON tool-call probes")
    func cleanRoomLicenseAndGateCProbeContract() throws {
        let profile = Inkling2NeutrinoProfile.neutrino2

        #expect(profile.license.identifier == "Fermion Community License 1.1")
        #expect(!profile.license.isApache2Compatible)
        #expect(!profile.license.redistributesWeights)
        #expect(!profile.license.bundlesProprietaryRuntime)
        #expect(profile.license.requiresCleanRoomReader)
        #expect(profile.license.satisfiesCleanRoomBoundary)
        #expect(profile.license.nonApacheWarning.contains("Fermion Community License 1.1"))
        #expect(profile.license.nonApacheWarning.contains("non-Apache-2.0"))

        let gateC = profile.gateC
        #expect(gateC.epistemicStatus == "self_reported_unverified")
        #expect(gateC.degradationZones.map(\.benchmark) == ["GPQA-Diamond", "IFEval (strict)"])
        let gpqa = try #require(gateC.degradationZones.first { $0.benchmark == "GPQA-Diamond" })
        #expect(abs(gpqa.baselineScore - 0.8561) < 1e-6 && abs(gpqa.reportedScore - 0.7879) < 1e-6 && gpqa.retentionRatio < 0.93)
        let ifeval = try #require(gateC.degradationZones.first { $0.benchmark == "IFEval (strict)" })
        #expect(abs(ifeval.baselineScore - 0.9298) < 1e-6 && abs(ifeval.reportedScore - 0.8965) < 1e-6 && ifeval.absoluteDrop > 0.03)

        let fullCoverage = Set(NeutrinoGateCProbeDomain.allCases)
        #expect(gateC.isComplete(covered: fullCoverage))
        #expect(gateC.missingRequiredDomains(covered: fullCoverage).isEmpty)

        var omittingStrictChecks = fullCoverage
        omittingStrictChecks.remove(.gpqaDiamondScience)
        omittingStrictChecks.remove(.strictIFEval)
        omittingStrictChecks.remove(.strictJSONToolCall)
        #expect(!gateC.isComplete(covered: omittingStrictChecks))
        #expect(gateC.missingRequiredDomains(covered: omittingStrictChecks) == [.gpqaDiamondScience, .strictIFEval, .strictJSONToolCall])
    }
}
