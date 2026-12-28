import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Glimmer PV-Tune unified memory headroom guard and fail-closed admission (#1780)")
struct GlimmerPVMemoryGuardTests {
    private static let gib: UInt64 = 1_073_741_824
    private static let ram24GB: UInt64 = 24 * gib
    private static let ram64GB: UInt64 = 64 * gib
    private static let ram128GB: UInt64 = 128 * gib
    private static let glimmerTeacherQ4KBytes: UInt64 = 15_000_000_000
    private static let glimmerStudent46MACaQBytes: UInt64 = UInt64(GlimmerConversionTrack.pvMacaq3BitGroup64.estimatedOutputBytes)

    @Test("24 GB Mac rejects 15 GB Q4_K teacher plus 12.87 GB 4/6 MACaQ student fail-closed with actionable BasaltError")
    func rejects30BGlimmerOn24GBMacFailClosed() {
        let assessment = PVTuneMemoryGuard.assess(
            teacherWeightBytes: Self.glimmerTeacherQ4KBytes,
            studentWeightBytes: Self.glimmerStudent46MACaQBytes,
            physicalMemoryBytes: Self.ram24GB)
        let expectedHeadroom: UInt64 = 2_250_000_000
        let expectedPeak = Self.glimmerTeacherQ4KBytes + Self.glimmerStudent46MACaQBytes + expectedHeadroom
        let expectedBudget = UInt64((UInt128(Self.ram24GB) * 85) / 100)
        #expect(!assessment.admitted)
        #expect(!assessment.overflowed)
        #expect(assessment.activationHeadroomBytes == expectedHeadroom)
        #expect(assessment.estimatedPeakBytes == expectedPeak)
        #expect(assessment.safeBudgetBytes == expectedBudget)
        #expect(assessment.deficitBytes == expectedPeak - expectedBudget)
        #expect(assessment.remainingHeadroomBytes == 0)

        let thrown = #expect(throws: BasaltError.self) {
            try PVTuneMemoryGuard.enforce(
                teacherWeightBytes: Self.glimmerTeacherQ4KBytes,
                studentWeightBytes: Self.glimmerStudent46MACaQBytes,
                physicalMemoryBytes: Self.ram24GB)
        }
        let message = thrown?.localizedDescription ?? ""
        #expect(message.contains("pv-tune:"))
        #expect(message.contains("RTN without --pv-tune"))
        #expect(message.contains("--pv-teacher"))
        #expect(message.contains("higher-RAM"))

        let zeroHeadroom = PVTuneMemoryGuard.assess(
            teacherWeightBytes: UInt64(GlimmerConversionTrack.nativeGGUFQ4K.estimatedOutputBytes),
            studentWeightBytes: Self.glimmerStudent46MACaQBytes,
            activationHeadroomBytes: 0,
            physicalMemoryBytes: Self.ram24GB)
        #expect(!zeroHeadroom.admitted)
        #expect(zeroHeadroom.deficitBytes > 0)
    }

    @Test("64 GB and 128 GB Macs admit 30B Glimmer Q4_K teacher plus 12.87 GB 4/6 MACaQ student cleanly")
    func admits30BGlimmerOn64GBAnd128GBMacs() throws {
        for ram in [Self.ram64GB, Self.ram128GB] {
            let admitted = try PVTuneMemoryGuard.enforce(
                teacherWeightBytes: Self.glimmerTeacherQ4KBytes,
                studentWeightBytes: Self.glimmerStudent46MACaQBytes,
                physicalMemoryBytes: ram)
            #expect(admitted.admitted)
            #expect(!admitted.overflowed)
            #expect(admitted.deficitBytes == 0)
            #expect(admitted.remainingHeadroomBytes > 0)
            #expect(admitted.refusalReason == nil)
        }

        let bf16Teacher = UInt64(GlimmerBackboneSpec.denseBF16TextBytes)
        let on64 = PVTuneMemoryGuard.assess(
            teacherWeightBytes: bf16Teacher,
            studentWeightBytes: Self.glimmerStudent46MACaQBytes,
            physicalMemoryBytes: Self.ram64GB)
        #expect(!on64.admitted)
        let on128 = try PVTuneMemoryGuard.enforce(
            teacherWeightBytes: bf16Teacher,
            studentWeightBytes: Self.glimmerStudent46MACaQBytes,
            physicalMemoryBytes: Self.ram128GB)
        #expect(on128.admitted)
    }

    @Test("24 GB Mac admits small 4B models and explicit smaller teacher paired with 30B student")
    func admitsSmall4BModelOn24GBMac() throws {
        let q4Teacher: UInt64 = 2_500_000_000
        let q4Student: UInt64 = 2_500_000_000
        let q4Result = try PVTuneMemoryGuard.enforce(
            teacherWeightBytes: q4Teacher,
            studentWeightBytes: q4Student,
            physicalMemoryBytes: Self.ram24GB)
        #expect(q4Result.admitted)
        #expect(q4Result.activationHeadroomBytes == 375_000_000)
        #expect(q4Result.estimatedPeakBytes == 5_375_000_000)
        #expect(q4Result.remainingHeadroomBytes > 15 * Self.gib)

        let bf16Teacher4B: UInt64 = 8_000_000_000
        let bf16Result = try PVTuneMemoryGuard.enforce(
            teacherWeightBytes: bf16Teacher4B,
            studentWeightBytes: q4Student,
            physicalMemoryBytes: Self.ram24GB)
        #expect(bf16Result.admitted)
        #expect(bf16Result.activationHeadroomBytes == 1_200_000_000)

        let smallTeacherFor30B = try PVTuneMemoryGuard.enforce(
            teacherWeightBytes: q4Teacher,
            studentWeightBytes: Self.glimmerStudent46MACaQBytes,
            physicalMemoryBytes: Self.ram24GB)
        #expect(smallTeacherFor30B.admitted)
    }
}

extension GlimmerPVMemoryGuardTests {
    @Test("Exact 85 percent RAM threshold boundary admits at budget and rejects by a single byte")
    func exactThresholdBoundaryAndInvalidPercentages() {
        let budget = UInt64((UInt128(Self.ram24GB) * 85) / 100)
        let teacher: UInt64 = 12_000_000_000
        let exactStudent = budget - teacher

        let atLimit = PVTuneMemoryGuard.assess(
            teacherWeightBytes: teacher,
            studentWeightBytes: exactStudent,
            activationHeadroomBytes: 0,
            physicalMemoryBytes: Self.ram24GB)
        #expect(atLimit.admitted)
        #expect(atLimit.deficitBytes == 0)
        #expect(atLimit.remainingHeadroomBytes == 0)
        #expect(atLimit.refusalReason == nil)

        let overByOne = PVTuneMemoryGuard.assess(
            teacherWeightBytes: teacher,
            studentWeightBytes: exactStudent + 1,
            activationHeadroomBytes: 0,
            physicalMemoryBytes: Self.ram24GB)
        #expect(!overByOne.admitted)
        #expect(overByOne.deficitBytes == 1)
        #expect(overByOne.remainingHeadroomBytes == 0)
        #expect(overByOne.refusalReason != nil)

        let zeroPercent = PVTuneMemoryGuard.assess(
            teacherWeightBytes: 0,
            studentWeightBytes: 0,
            activationHeadroomBytes: 0,
            physicalMemoryBytes: Self.ram24GB,
            maxRAMFractionPercent: 0)
        #expect(!zeroPercent.admitted)
        #expect(zeroPercent.safeBudgetBytes == 0)

        let overPercent = PVTuneMemoryGuard.assess(
            teacherWeightBytes: 0,
            studentWeightBytes: 0,
            activationHeadroomBytes: 0,
            physicalMemoryBytes: Self.ram24GB,
            maxRAMFractionPercent: 101)
        #expect(!overPercent.admitted)
        #expect(overPercent.safeBudgetBytes == 0)
    }

    @Test("Overflow and zero-byte edge cases stay trap-free via UInt128 arithmetic and fail closed on zero RAM")
    func overflowAndZeroByteEdgeCases() {
        let overflowAll = PVTuneMemoryGuard.assess(
            teacherWeightBytes: .max,
            studentWeightBytes: .max,
            activationHeadroomBytes: .max,
            physicalMemoryBytes: .max,
            maxRAMFractionPercent: 100)
        #expect(!overflowAll.admitted)
        #expect(overflowAll.overflowed)
        #expect(overflowAll.estimatedPeakBytes == .max)
        #expect(overflowAll.deficitBytes == .max)
        #expect(overflowAll.refusalReason?.contains(">") == true)

        let exactMax = PVTuneMemoryGuard.assess(
            teacherWeightBytes: .max,
            studentWeightBytes: 0,
            activationHeadroomBytes: 0,
            physicalMemoryBytes: .max,
            maxRAMFractionPercent: 100)
        #expect(exactMax.admitted)
        #expect(!exactMax.overflowed)
        #expect(exactMax.deficitBytes == 0)
        #expect(exactMax.remainingHeadroomBytes == 0)

        let overflowByOne = PVTuneMemoryGuard.assess(
            teacherWeightBytes: .max,
            studentWeightBytes: 0,
            activationHeadroomBytes: 1,
            physicalMemoryBytes: .max,
            maxRAMFractionPercent: 100)
        #expect(!overflowByOne.admitted)
        #expect(overflowByOne.overflowed)
        #expect(overflowByOne.deficitBytes == 1)

        let zeroRAM = PVTuneMemoryGuard.assess(
            teacherWeightBytes: 0,
            studentWeightBytes: 0,
            activationHeadroomBytes: 0,
            physicalMemoryBytes: 0)
        #expect(!zeroRAM.admitted)
        #expect(zeroRAM.refusalReason?.contains("0 bytes") == true)
        #expect(throws: BasaltError.self) {
            try PVTuneMemoryGuard.enforce(
                teacherWeightBytes: 0,
                studentWeightBytes: 0,
                activationHeadroomBytes: 0,
                physicalMemoryBytes: 0)
        }

        let zeroWeights = PVTuneMemoryGuard.assess(
            teacherWeightBytes: 0,
            studentWeightBytes: 0,
            physicalMemoryBytes: Self.ram24GB)
        #expect(zeroWeights.admitted)
        #expect(zeroWeights.activationHeadroomBytes == 0)
        #expect(zeroWeights.estimatedPeakBytes == 0)
        #expect(zeroWeights.remainingHeadroomBytes == zeroWeights.safeBudgetBytes)

        let cappedHeadroom = PVTuneMemoryGuard.defaultActivationHeadroomBytes(
            teacherWeightBytes: 100 * Self.gib,
            studentWeightBytes: 20 * Self.gib)
        #expect(cappedHeadroom == PVTuneMemoryGuard.maxDefaultActivationHeadroomBytes)
    }

    @Test("checkpointWeightBytes resolves GGUF files, Hub blob symlinks, and shard directories and tuneConvertedDirectory enforces headroom before loading")
    func checkpointWeightMeasurementAndDirectoryGuard() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "pv-mem-guard-\(UUID().uuidString)")
        let blobs = root.appending(component: "blobs")
        let studentDir = root.appending(component: "student")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: studentDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let blob = blobs.appending(component: "sha256-deadbeef")
        try Data(repeating: 1, count: 4_096).write(to: blob)
        let teacherSymlink = root.appending(component: "glimmer-q4k.gguf")
        try FileManager.default.createSymbolicLink(at: teacherSymlink, withDestinationURL: blob)

        try Data(repeating: 2, count: 2_048).write(to: studentDir.appending(component: "model-00001-of-00002.safetensors"))
        try Data(repeating: 3, count: 3_072).write(to: studentDir.appending(component: "model-00002-of-00002.safetensors"))
        try Data("{}".utf8).write(to: studentDir.appending(component: "config.json"))

        #expect(PVTuneMemoryGuard.checkpointWeightBytes(at: teacherSymlink) == 4_096)
        #expect(PVTuneMemoryGuard.checkpointWeightBytes(at: studentDir) == 5_120)
        #expect(PVTuneMemoryGuard.checkpointWeightBytes(at: root.appending(component: "missing")) == 0)

        let thrown = await #expect(throws: BasaltError.self) {
            _ = try await PVTuner.tuneConvertedDirectory(
                output: studentDir,
                teacher: teacherSymlink,
                physicalMemoryBytes: 8_192)
        }
        let message = thrown?.localizedDescription ?? ""
        #expect(message.contains("pv-tune:"))
        #expect(message.contains("RTN without --pv-tune"))
        #expect(message.contains("--pv-teacher"))
    }
}
