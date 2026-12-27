import Foundation
import Testing
@testable import BasaltCore

@Suite("Muse Glimmer 1.5 30B hardware roofline and M-scaling widthCost calibration (#1780, #1784)")
struct GlimmerRooflineModelTests {
    static let wave34SlowQ4KTimingsMs: [Int: Double] = [2: 263.8, 4: 437.0, 8: 821.0, 16: 1_600.0]
    static let wave35FastVerifyTimingsMs: [Int: Double] = [2: 150.3, 4: 194.0, 8: 223.0, 16: 301.0]

    @Test("Wave 34 widthCost=0.04 is flagged unsafeUnderpricedWidthCost against slow Q4_K M-scaling timings")
    func wave34SlowQ4KFlagsUnderpricedWidthCost() throws {
        let calibration = try #require(
            GlimmerRooflineModel.calibrateWidthCost(
                timingsMsByWidth: Self.wave34SlowQ4KTimingsMs,
                proposedWidthCost: 0.04, draftMs: 20.0, acceptanceRate: 0.60
            )
        )
        #expect(calibration.sampleCount == 4)
        #expect(abs(calibration.marginalMsPerToken - 95.9139) < 0.05)
        #expect(abs(calibration.baselineM1Ms - 157.0096) < 0.05)
        #expect(abs(calibration.measuredWidthCost - 0.6109) < 0.01)
        #expect(calibration.rSquared > 0.999)
        #expect(calibration.unsafeUnderpricedWidthCost)
        #expect(calibration.isUnsafeUnderpriced(proposedWidthCost: 0.04))
        #expect(calibration.isUnsafeUnderpriced(proposedWidthCost: 0.30))
        #expect(!calibration.isUnsafeUnderpriced(proposedWidthCost: 0.31))
        #expect(!calibration.isUnsafeUnderpriced(proposedWidthCost: calibration.measuredWidthCost))
        #expect(calibration.optimalWidth == 2)
        #expect(!calibration.speculationBeatsPlainDecode)

        let tps2 = try #require(GlimmerRooflineModel.expectedTokensPerSecond(width: 2, verifyMs: 263.8, draftMs: 20.0, acceptanceRate: 0.60))
        let tps4 = try #require(GlimmerRooflineModel.expectedTokensPerSecond(width: 4, verifyMs: 437.0, draftMs: 20.0, acceptanceRate: 0.60))
        let tps8 = try #require(GlimmerRooflineModel.expectedTokensPerSecond(width: 8, verifyMs: 821.0, draftMs: 20.0, acceptanceRate: 0.60))
        let tps16 = try #require(GlimmerRooflineModel.expectedTokensPerSecond(width: 16, verifyMs: 1_600.0, draftMs: 20.0, acceptanceRate: 0.60))
        #expect(tps2 > tps4 && tps4 > tps8 && tps8 > tps16)

        var withPlain = Self.wave34SlowQ4KTimingsMs
        withPlain[1] = 115.0
        let withM1 = try #require(
            GlimmerRooflineModel.calibrateWidthCost(
                timingsMsByWidth: withPlain, proposedWidthCost: 0.04, draftMs: 20.0, acceptanceRate: 0.60
            )
        )
        #expect(withM1.baselineM1Ms == 115.0 && withM1.unsafeUnderpricedWidthCost)
        #expect(withM1.optimalWidth == 1 && !withM1.speculationBeatsPlainDecode)
    }

    @Test("Wave 35 f941a6cf verify kernel cuts marginal widthCost by >8x and shifts optimal break-even width upward")
    func wave35FastVerifyLowersWidthCostAndLiftsOptimalWidth() throws {
        let slow = try #require(
            GlimmerRooflineModel.calibrateWidthCost(
                timingsMsByWidth: Self.wave34SlowQ4KTimingsMs,
                proposedWidthCost: 0.04, draftMs: 20.0, acceptanceRate: 0.60
            )
        )
        let fast = try #require(
            GlimmerRooflineModel.calibrateWidthCost(
                timingsMsByWidth: Self.wave35FastVerifyTimingsMs,
                proposedWidthCost: 0.04, draftMs: 20.0, acceptanceRate: 0.60
            )
        )
        #expect(abs(fast.marginalMsPerToken - 10.1248) < 0.05)
        #expect(abs(fast.measuredWidthCost - 0.0669) < 0.005)
        #expect(fast.marginalMsPerToken < slow.marginalMsPerToken / 8.0)
        #expect(fast.measuredWidthCost < slow.measuredWidthCost / 8.0)
        #expect(!fast.unsafeUnderpricedWidthCost)
        #expect(fast.isUnsafeUnderpriced(proposedWidthCost: 0.02))
        #expect(fast.optimalWidth > slow.optimalWidth && fast.optimalWidth == 4)
        #expect(fast.speculationBeatsPlainDecode && fast.optimalExpectedTPS > slow.optimalExpectedTPS)

        let fastHighAccept = try #require(
            GlimmerRooflineModel.calibrateWidthCost(
                timingsMsByWidth: Self.wave35FastVerifyTimingsMs,
                proposedWidthCost: 0.04, draftMs: 20.0, acceptanceRate: 0.70
            )
        )
        #expect(fastHighAccept.optimalWidth == 8 && fastHighAccept.optimalExpectedTPS > fast.optimalExpectedTPS)

        var fastWithPlain = Self.wave35FastVerifyTimingsMs
        fastWithPlain[1] = 115.0
        let calibratedWithPlain = try #require(
            GlimmerRooflineModel.calibrateWidthCost(timingsMsByWidth: fastWithPlain, draftMs: 20.0, acceptanceRate: 0.60)
        )
        #expect(calibratedWithPlain.optimalWidth == 4 && calibratedWithPlain.speculationBeatsPlainDecode)
    }

    @Test("PV-MACaQ 3-bit clears 24 GB M4 Pro RAM pressure warning and raises plain decode BW ceiling over Q4_K")
    func pvMacaq3BitClears24GBPressureAndRaisesDecodeCeiling() {
        let model = GlimmerRooflineModel.defaultM4Pro24GB
        #expect(model.architecture.numLayers == 52 && model.architecture.fullAttentionLayers == 13)
        #expect(model.hardware.peakBandwidthGBps == 273.0)
        #expect(model.kvBytes(contextLength: 32_768) == 517_996_544)
        #expect(model.kvBytes(contextLength: 4_096) == 136_314_880 && model.kvBytes(contextLength: 0) == 0)

        let q4k = model.estimate(quantization: .q4K, contextLength: 4_096)
        let pv4 = model.estimate(quantization: .pvMacaq4Bit, contextLength: 4_096)
        let pv4Affine = model.estimate(quantization: .pvMacaq4BitAffine, contextLength: 4_096)
        let pv3 = model.estimate(quantization: .pvMacaq3Bit, contextLength: 4_096)
        let pv3Long = model.estimate(quantization: .pvMacaq3Bit, contextLength: 32_768)
        let pv3WithDraft = model.estimate(quantization: .pvMacaq3Bit, contextLength: 4_096, draftWeightBytes: 1_573_620_736)

        #expect(q4k.weights.activeDecodeGB > 14.8 && q4k.weights.activeDecodeGB < 15.1)
        #expect(pv4.weights.activeDecodeGB > 14.0 && pv4.weights.activeDecodeGB < 14.3)
        #expect(pv4Affine.weights.activeDecodeGB > pv4.weights.activeDecodeGB)
        #expect(pv3.weights.activeDecodeGB > 11.4 && pv3.weights.activeDecodeGB < 11.8)

        #expect(q4k.fitsWithinWorkingSet && !q4k.fitsWithoutPressureWarning && q4k.headroomToPressureWarningBytes < 0)
        #expect(!pv4.fitsWithoutPressureWarning)
        #expect(pv3.fitsWithinWorkingSet && pv3.fitsWithoutPressureWarning && pv3.headroomToPressureWarningBytes > 1_500_000_000)
        #expect(pv3Long.fitsWithoutPressureWarning && pv3WithDraft.fitsWithoutPressureWarning)

        #expect(pv3.bandwidthLimitedDecodeTPS > pv4.bandwidthLimitedDecodeTPS)
        #expect(pv4.bandwidthLimitedDecodeTPS > q4k.bandwidthLimitedDecodeTPS)
        #expect(pv3.bandwidthLimitedDecodeTPS > 22.5)
        #expect(q4k.bandwidthLimitedDecodeTPS > 17.5 && q4k.bandwidthLimitedDecodeTPS < 18.5)
        #expect(pv3.rooflineDecodeTPS == pv3.bandwidthLimitedDecodeTPS)
    }

    @Test("Measured 11.5 GB PV-MACaQ 3-bit clears 24 GB RAM pressure while beating 14.97 GB Q4_K BW ceiling")
    func measured11Point5GBPVMacaq3BitBeats14Point97GBQ4K() {
        let model = GlimmerRooflineModel.defaultM4Pro24GB
        let measuredQ4K = GlimmerRooflineModel.Quantization.measured(
            name: "Q4_K 14.97 GB", residentBytes: 14_970_000_000, activeBytes: 14_970_000_000
        )
        let measuredPV3 = GlimmerRooflineModel.Quantization.measured(
            name: "PV-MACaQ 3-bit 11.50 GB", residentBytes: 11_500_000_000, activeBytes: 11_500_000_000
        )
        let measuredResidentOnly = GlimmerRooflineModel.Quantization.measured(
            name: "PV-MACaQ 3-bit resident-only", residentBytes: 11_500_000_000
        )
        let estQ4K = model.estimate(quantization: measuredQ4K, contextLength: 4_096)
        let estPV3 = model.estimate(quantization: measuredPV3, contextLength: 4_096)
        let estResidentOnly = model.estimate(quantization: measuredResidentOnly, contextLength: 4_096)

        #expect(estQ4K.fitsWithinWorkingSet && !estQ4K.fitsWithoutPressureWarning)
        #expect(estPV3.fitsWithinWorkingSet && estPV3.fitsWithoutPressureWarning)
        #expect(estPV3.bandwidthLimitedDecodeTPS > estQ4K.bandwidthLimitedDecodeTPS * 1.25)
        #expect(estResidentOnly.activeWeightBytes == 11_500_000_000)
    }
}

extension GlimmerRooflineModelTests {
    @Test("Arbitrary Apple Silicon profiles scale decode BW ceiling and clear RAM pressure on >=48 GB Macs")
    func arbitraryAppleSiliconProfilesScaleRooflineAndHeadroom() throws {
        let m4Pro = GlimmerRooflineModel.defaultM4Pro24GB
        let m4Max = GlimmerRooflineModel(hardware: .m4Max64GB)
        let m3Max = GlimmerRooflineModel(hardware: .m3Max48GB)
        let m5Max = try #require(
            GlimmerRooflineModel.Hardware.fromChip("Apple M5 Max", totalRAMGB: 128, gpuCores: 40, peakFP16TFLOPS: 44.0)
        )
        let m5Model = GlimmerRooflineModel(hardware: m5Max)

        let q4Pro = m4Pro.estimate(quantization: .q4K, contextLength: 4_096)
        let q4Max = m4Max.estimate(quantization: .q4K, contextLength: 4_096)
        let q4M3Max = m3Max.estimate(quantization: .q4K, contextLength: 4_096)
        let q4M5Max = m5Model.estimate(quantization: .q4K, contextLength: 4_096)

        #expect(abs(q4Max.bandwidthLimitedDecodeTPS / q4Pro.bandwidthLimitedDecodeTPS - 2.0) < 1e-9)
        #expect(q4Max.fitsWithoutPressureWarning && q4M3Max.fitsWithoutPressureWarning && q4M5Max.fitsWithoutPressureWarning)
        #expect(q4M5Max.bandwidthLimitedDecodeTPS > q4Max.bandwidthLimitedDecodeTPS)
        #expect(GlimmerRooflineModel.Hardware.fromChip("Intel Xeon", totalRAMGB: 64) == nil)
        #expect(GlimmerRooflineModel.Hardware.fromChip("Apple M4 Pro", totalRAMGB: 0) == nil)
    }

    @Test("expectedTokensPerSecond and calibrateWidthCost validate boundaries and reject non-finite inputs")
    func validatesBoundariesAndRejectsInvalidInputs() throws {
        #expect(GlimmerRooflineModel.expectedEmittedTokens(width: 1, acceptanceRate: 0.75) == 1.0)
        #expect(GlimmerRooflineModel.expectedEmittedTokens(width: 8, acceptanceRate: 0.0) == 1.0)
        #expect(GlimmerRooflineModel.expectedEmittedTokens(width: 8, acceptanceRate: 1.0) == 8.0)
        #expect(abs(GlimmerRooflineModel.expectedEmittedTokens(width: 256, acceptanceRate: 0.5) - 2.0) < 1e-9)
        #expect(abs(GlimmerRooflineModel.expectedEmittedTokens(width: 256, acceptanceRate: 1.0 - 1e-12) - 255.99999996736) < 1e-10)

        let plainTPS = try #require(
            GlimmerRooflineModel.expectedTokensPerSecond(width: 1, verifyMs: 100.0, draftMs: 25.0, acceptanceRate: 0.6)
        )
        #expect(abs(plainTPS - 10.0) < 1e-9)
        #expect(GlimmerRooflineModel.expectedTokensPerSecond(width: 0, verifyMs: 100, draftMs: 10, acceptanceRate: 0.5) == nil)
        #expect(GlimmerRooflineModel.expectedTokensPerSecond(width: 4, verifyMs: 0, draftMs: 10, acceptanceRate: 0.5) == nil)
        #expect(GlimmerRooflineModel.expectedTokensPerSecond(width: 4, verifyMs: .nan, draftMs: 10, acceptanceRate: 0.5) == nil)
        #expect(GlimmerRooflineModel.expectedTokensPerSecond(width: 4, verifyMs: 100, draftMs: -1, acceptanceRate: 0.5) == nil)
        #expect(GlimmerRooflineModel.expectedTokensPerSecond(width: 4, verifyMs: 100, draftMs: 10, acceptanceRate: 1.1) == nil)
        #expect(GlimmerRooflineModel.expectedTokensPerSecond(width: 4, verifyMs: 100, draftMs: 10, acceptanceRate: -0.1) == nil)

        #expect(GlimmerRooflineModel.calibrateWidthCost(timingsMsByWidth: [:]) == nil)
        #expect(GlimmerRooflineModel.calibrateWidthCost(timingsMsByWidth: [2: 150.0]) == nil)
        #expect(GlimmerRooflineModel.calibrateWidthCost(timingsMsByWidth: [0: 100.0, 2: 150.0]) == nil)
        #expect(GlimmerRooflineModel.calibrateWidthCost(timingsMsByWidth: [2: -1.0, 4: 150.0]) == nil)
        #expect(GlimmerRooflineModel.calibrateWidthCost(timingsMsByWidth: [2: .infinity, 4: 150.0]) == nil)
        #expect(GlimmerRooflineModel.calibrateWidthCost(timingsMsByWidth: Self.wave35FastVerifyTimingsMs, proposedWidthCost: .nan) == nil)
        #expect(GlimmerRooflineModel.calibrateWidthCost(timingsMsByWidth: Self.wave35FastVerifyTimingsMs, draftMs: -5.0) == nil)
        #expect(GlimmerRooflineModel.calibrateWidthCost(timingsMsByWidth: Self.wave35FastVerifyTimingsMs, acceptanceRate: 1.5) == nil)

        let flat = try #require(
            GlimmerRooflineModel.calibrateWidthCost(
                timingsMsByWidth: [2: 100.0, 4: 100.0, 8: 100.0], proposedWidthCost: 0.0, draftMs: 0.0, acceptanceRate: 0.6
            )
        )
        #expect(flat.marginalMsPerToken == 0.0 && flat.measuredWidthCost == 0.0 && !flat.unsafeUnderpricedWidthCost && flat.optimalWidth == 8)
    }

    @Test("Roofline model, estimate, and widthCost calibration round-trip cleanly through Codable JSON")
    func codableRoundTripPreservesAllFields() throws {
        let model = GlimmerRooflineModel.defaultM4Pro24GB
        let estimate = model.estimate(quantization: .pvMacaq3Bit, contextLength: 32_768, draftWeightBytes: 1_573_620_736)
        let calibration = try #require(
            GlimmerRooflineModel.calibrateWidthCost(
                timingsMsByWidth: Self.wave35FastVerifyTimingsMs, proposedWidthCost: 0.04, draftMs: 20.0, acceptanceRate: 0.60
            )
        )
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()

        #expect(try decoder.decode(GlimmerRooflineModel.self, from: encoder.encode(model)) == model)
        #expect(try decoder.decode(GlimmerRooflineModel.RooflineEstimate.self, from: encoder.encode(estimate)) == estimate)
        #expect(try decoder.decode(GlimmerRooflineModel.WidthCostCalibration.self, from: encoder.encode(calibration)) == calibration)
    }
}

extension GlimmerRooflineModelTests {
    @Test func saturatesUnrepresentableRooflineInputs() throws {
        let model = GlimmerRooflineModel.Architecture(
            numLayers: .max, hiddenSize: 1, intermediateSize: 1, vocabSize: 1,
            tiedEmbeddings: true, attention: GlimmerRooflineModel.Architecture.museGlimmer15_30B.attention
        )
        #expect(model.normBytes == Int64.max)
        #expect(GlimmerRooflineModel(architecture: model).kvBytes(contextLength: .max) == Int64.max)
        let encoded = try JSONEncoder().encode(model)
        let json = String(decoding: encoded, as: UTF8.self)
            .replacingOccurrences(of: #""sliding_attention_layers":39"#, with: #""sliding_attention_layers":-1"#)
        let decoded = try JSONDecoder().decode(GlimmerRooflineModel.Architecture.self, from: Data(json.utf8))
        try #require(decoded.attention.slidingAttentionLayers == 0)
        #expect(decoded.fullAttentionLayers == Int.max)
        let headroom = GlimmerRooflineModel.MemoryHeadroom(
            draftWeightBytes: 0, runtimeOverheadBytes: 0, totalResidentBytes: .max,
            recommendedWorkingSetBytes: .min, pressureWarningBytes: .min, fitsWithoutPressureWarning: false
        )
        #expect(headroom.headroomToWorkingSetBytes == Int64.min)
        #expect(headroom.headroomToPressureWarningBytes == Int64.min)
    }

    @Test func nearUnitAcceptanceAccumulatesAcrossLongDrafts() {
        let width = 1 << 31
        let rate = 1 - 1 / Double(width)
        let mean = GlimmerRooflineModel.expectedEmittedTokens(width: width, acceptanceRate: rate)
        #expect(abs(mean / Double(width) - (1 - Foundation.exp(-1.0))) < 1e-9)
    }
}
