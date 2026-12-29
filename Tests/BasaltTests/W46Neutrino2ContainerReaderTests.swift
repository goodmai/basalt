import BasaltCore
import Darwin
import Foundation
import Testing

@Suite("W46Neutrino2ContainerReaderTests")
struct W46Neutrino2ContainerReaderTests {
    private static func makeTempDir(_ label: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("w46-\(label)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func makePrefix(kindMagic: String, version: UInt32, headerLength: UInt64) -> Data {
        var out = Data(kindMagic.utf8)
        var verLE = version.littleEndian
        var lenLE = headerLength.littleEndian
        withUnsafeBytes(of: &verLE) { out.append(contentsOf: $0) }
        withUnsafeBytes(of: &lenLE) { out.append(contentsOf: $0) }
        return out
    }

    private static func makeSyntheticContainer(
        kind: Neutrino2ContainerKind,
        version: UInt32,
        tensors: [(name: String, dtype: String, shape: [Int], bytes: Data)],
        mapForm: Bool = false
    ) -> Data {
        var payloadStart = UInt64(Neutrino2ContainerReader.prefixByteCount) + 512
        var jsonData = Data()
        var offsets: [UInt64] = []
        for _ in 0 ..< 4 {
            var cursor = payloadStart
            offsets = []
            var parts: [String] = []
            for item in tensors {
                let aligned = (cursor + 63) & ~UInt64(63)
                offsets.append(aligned)
                let shapeText = item.shape.map(String.init).joined(separator: ",")
                if mapForm {
                    parts.append("\"\(item.name)\":{\"dtype\":\"\(item.dtype)\",\"shape\":[\(shapeText)],\"offset\":\(aligned),\"nbytes\":\(item.bytes.count)}")
                } else {
                    parts.append("{\"name\":\"\(item.name)\",\"dtype\":\"\(item.dtype)\",\"shape\":[\(shapeText)],\"offset\":\(aligned),\"nbytes\":\(item.bytes.count)}")
                }
                cursor = aligned + UInt64(item.bytes.count)
            }
            let body = mapForm ? "{\"tensors\":{\(parts.joined(separator: ","))}}" : "{\"tensors\":[\(parts.joined(separator: ","))]}"
            jsonData = Data(body.utf8)
            let needed = (Neutrino2ContainerReader.prefixByteCount + UInt64(jsonData.count) + 63) & ~UInt64(63)
            if needed <= payloadStart { break }
            payloadStart = needed
        }
        var out = makePrefix(kindMagic: kind.rawValue, version: version, headerLength: UInt64(jsonData.count))
        out.append(jsonData)
        for (offset, item) in zip(offsets, tensors) {
            if UInt64(out.count) < offset { out.append(Data(count: Int(offset - UInt64(out.count)))) }
            out.append(item.bytes)
        }
        return out
    }

    @Test("Round-trips synthetic FV51MAC1 and FEAG3M01 containers via PosixIO header parse, Codable round-trip, and bounded pread")
    func syntheticFV51AndFEAG3RoundTrip() throws {
        let dir = try Self.makeTempDir("roundtrip")
        defer { try? FileManager.default.removeItem(at: dir) }
        let w1 = Data((0 ..< 192).map { UInt8(($0 * 17 + 3) & 0xFF) })
        let w2 = Data((0 ..< 96).map { UInt8(($0 * 31 + 11) & 0xFF) })
        let fv51Bytes = Self.makeSyntheticContainer(
            kind: .fv51Mac1, version: 1,
            tensors: [("exp_lut_i8", "i8", [16, 12], w1), ("L0.moe.gu_pay", "u8", [4, 24], w2)],
            mapForm: false
        )
        let fv51URL = dir.appendingPathComponent("neutrino-2-mac.weights")
        try fv51Bytes.write(to: fv51URL)
        let fv51Header = try Neutrino2ContainerReader.readHeader(at: fv51URL, under: dir)
        #expect(fv51Header.kind == .fv51Mac1)
        #expect(fv51Header.version == 1)
        #expect(fv51Header.fileSize == UInt64(fv51Bytes.count))
        #expect(fv51Header.tensors.count == 2)
        #expect(try fv51Header.readTensorBytes(named: "exp_lut_i8", at: fv51URL, under: dir) == w1)
        #expect(try Neutrino2ContainerReader.readTensorBytes(named: "L0.moe.gu_pay", at: fv51URL, under: dir) == w2)
        let encodedHeader = try JSONEncoder().encode(fv51Header)
        #expect(try JSONDecoder().decode(Neutrino2ContainerHeader.self, from: encodedHeader) == fv51Header)

        let draftPayload = Data((0 ..< 128).map { UInt8(($0 * 7 + 5) & 0xFF) })
        let feag3Bytes = Self.makeSyntheticContainer(
            kind: .feag3M01, version: 2,
            tensors: [("eagle3.fc.weight", "nf4", [8, 16], draftPayload)],
            mapForm: true
        )
        let feag3URL = dir.appendingPathComponent("neutrino-2-draft-mac-v4.weights")
        try feag3Bytes.write(to: feag3URL)
        let feag3Header = try Neutrino2ContainerReader.readHeader(filename: "neutrino-2-draft-mac-v4.weights", in: dir)
        #expect(feag3Header.kind == .feag3M01 && feag3Header.version == 2)
        #expect(try feag3Header.readTensorBytes(named: "eagle3.fc.weight", at: feag3URL, under: dir) == draftPayload)
        #expect(throws: Neutrino2ContainerError.missingTensor("no_such_tensor")) {
            _ = try feag3Header.readTensorBytes(named: "no_such_tensor", at: feag3URL, under: dir)
        }
        #expect(throws: Neutrino2ContainerError.tensorTooLarge(name: "eagle3.fc.weight", nbytes: 128, limit: 64)) {
            _ = try feag3Header.readTensorBytes(named: "eagle3.fc.weight", at: feag3URL, under: dir, maxTensorBytes: 64)
        }
    }

    @Test("Validates > 4 GiB (4.84 GB) UInt64 tensor offsets without 32-bit truncation")
    func supportsLarge484GBContainerOffsets() throws {
        let json = Data(#"{"tensors":[{"name":"L23.moe.gu_pay","dtype":"u8","shape":[1024,333907],"offset":4500000000,"nbytes":341920896}]}"#.utf8)
        let fileSize: UInt64 = 4_841_920_896
        let prefix = Self.makePrefix(kindMagic: "FV51MAC1", version: 1, headerLength: UInt64(json.count))
        let header = try Neutrino2ContainerReader.parseHeader(prefix: prefix.bytes, headerJSON: json, fileSize: fileSize)
        let entry = try header.tensor(named: "L23.moe.gu_pay")
        #expect(entry.offset == 4_500_000_000)
        #expect(try entry.checkedEndOffset() == fileSize)
    }
}

extension W46Neutrino2ContainerReaderTests {
    @Test("Rejects bad magic, unsupported versions, truncated prefixes, and JSON headers exceeding 64 MiB cap before allocation")
    func rejectsBadMagicVersionsTruncationAndOversizedHeaders() throws {
        let dir = try Self.makeTempDir("prefix-errors")
        defer { try? FileManager.default.removeItem(at: dir) }

        let badMagic = Self.makePrefix(kindMagic: "GGUF0001", version: 1, headerLength: 16) + Data(count: 16)
        #expect(throws: Neutrino2ContainerError.invalidMagic("GGUF0001")) {
            _ = try Neutrino2ContainerReader.parsePrefix(badMagic.bytes, fileSize: UInt64(badMagic.count))
        }
        let badFV51Version = Self.makePrefix(kindMagic: "FV51MAC1", version: 2, headerLength: 16) + Data(count: 16)
        #expect(throws: Neutrino2ContainerError.unsupportedVersion(kind: .fv51Mac1, version: 2)) {
            _ = try Neutrino2ContainerReader.parsePrefix(badFV51Version.bytes, fileSize: UInt64(badFV51Version.count))
        }
        let badFEAG3Version = Self.makePrefix(kindMagic: "FEAG3M01", version: 3, headerLength: 16) + Data(count: 16)
        #expect(throws: Neutrino2ContainerError.unsupportedVersion(kind: .feag3M01, version: 3)) {
            _ = try Neutrino2ContainerReader.parsePrefix(badFEAG3Version.bytes, fileSize: UInt64(badFEAG3Version.count))
        }
        let truncatedPrefix = Data("FV51MAC1".utf8)
        #expect(throws: Neutrino2ContainerError.truncated(expected: 20, actual: 8)) {
            _ = try Neutrino2ContainerReader.parsePrefix(truncatedPrefix.bytes, fileSize: 8)
        }
        let overCapLength = Neutrino2ContainerReader.maxHeaderByteLimit + 1
        let overCapPrefix = Self.makePrefix(kindMagic: "FV51MAC1", version: 1, headerLength: overCapLength)
        let overCapURL = dir.appendingPathComponent("huge-header.weights")
        try overCapPrefix.write(to: overCapURL)
        #expect(throws: Neutrino2ContainerError.headerTooLarge(length: overCapLength, limit: Neutrino2ContainerReader.maxHeaderByteLimit)) {
            _ = try Neutrino2ContainerReader.readHeader(at: overCapURL, under: dir)
        }
        let overflowLenPrefix = Self.makePrefix(kindMagic: "FEAG3M01", version: 1, headerLength: UInt64.max - 4)
        #expect(throws: Neutrino2ContainerError.headerTooLarge(length: UInt64.max - 4, limit: Neutrino2ContainerReader.maxHeaderByteLimit)) {
            _ = try Neutrino2ContainerReader.parsePrefix(overflowLenPrefix.bytes, fileSize: UInt64.max)
        }
        let truncatedJSONPrefix = Self.makePrefix(kindMagic: "FV51MAC1", version: 1, headerLength: 128)
        #expect(throws: Neutrino2ContainerError.truncated(expected: 148, actual: 40)) {
            _ = try Neutrino2ContainerReader.parsePrefix(truncatedJSONPrefix.bytes, fileSize: 40)
        }
    }

    @Test("Rejects UInt64 offset+nbytes overflow, past-EOF truncation, header overlap, and duplicate tensor or JSON keys")
    func rejectsOverflowPastEOFDuplicatesAndMalformedEntries() {
        let overflowJSON = Data(#"{"tensors":[{"name":"ov","dtype":"u8","shape":[64],"offset":18446744073709551584,"nbytes":64}]}"#.utf8)
        let overflowPrefix = Self.makePrefix(kindMagic: "FV51MAC1", version: 1, headerLength: UInt64(overflowJSON.count))
        #expect(throws: Neutrino2ContainerError.offsetOverflow(name: "ov")) {
            _ = try Neutrino2ContainerReader.parseHeader(prefix: overflowPrefix.bytes, headerJSON: overflowJSON, fileSize: UInt64.max)
        }
        let pastEOFJSON = Data(#"{"tensors":[{"name":"eof","dtype":"u8","shape":[512],"offset":256,"nbytes":512}]}"#.utf8)
        let pastEOFPrefix = Self.makePrefix(kindMagic: "FV51MAC1", version: 1, headerLength: UInt64(pastEOFJSON.count))
        #expect(throws: Neutrino2ContainerError.tensorOutOfBounds(name: "eof", offset: 256, end: 768, fileSize: 512)) {
            _ = try Neutrino2ContainerReader.parseHeader(prefix: pastEOFPrefix.bytes, headerJSON: pastEOFJSON, fileSize: 512)
        }
        let overlapJSON = Data(#"{"tensors":[{"name":"hdr","dtype":"u8","shape":[16],"offset":16,"nbytes":16}]}"#.utf8)
        let overlapPrefix = Self.makePrefix(kindMagic: "FEAG3M01", version: 1, headerLength: UInt64(overlapJSON.count))
        #expect(throws: Neutrino2ContainerError.tensorOutOfBounds(name: "hdr", offset: 16, end: 32, fileSize: 512)) {
            _ = try Neutrino2ContainerReader.parseHeader(prefix: overlapPrefix.bytes, headerJSON: overlapJSON, fileSize: 512)
        }
        let dupMapJSON = Data(#"{"tensors":{"dup":{"dtype":"u8","shape":[8],"offset":256,"nbytes":8},"dup":{"dtype":"u8","shape":[8],"offset":320,"nbytes":8}}}"#.utf8)
        let dupMapPrefix = Self.makePrefix(kindMagic: "FV51MAC1", version: 1, headerLength: UInt64(dupMapJSON.count))
        #expect(throws: Neutrino2ContainerError.duplicateTensor(name: "dup")) {
            _ = try Neutrino2ContainerReader.parseHeader(prefix: dupMapPrefix.bytes, headerJSON: dupMapJSON, fileSize: 512)
        }
        let dupArrJSON = Data(#"{"tensors":[{"name":"dup","dtype":"u8","shape":[8],"offset":256,"nbytes":8},{"name":"dup","dtype":"u8","shape":[8],"offset":320,"nbytes":8}]}"#.utf8)
        let dupArrPrefix = Self.makePrefix(kindMagic: "FEAG3M01", version: 2, headerLength: UInt64(dupArrJSON.count))
        #expect(throws: Neutrino2ContainerError.duplicateTensor(name: "dup")) {
            _ = try Neutrino2ContainerReader.parseHeader(prefix: dupArrPrefix.bytes, headerJSON: dupArrJSON, fileSize: 512)
        }
        let dupKeyJSON = Data(#"{"format":"a","format":"b","tensors":[]}"#.utf8)
        let dupKeyPrefix = Self.makePrefix(kindMagic: "FV51MAC1", version: 1, headerLength: UInt64(dupKeyJSON.count))
        #expect(throws: Neutrino2ContainerError.duplicateKey("format")) {
            _ = try Neutrino2ContainerReader.parseHeader(prefix: dupKeyPrefix.bytes, headerJSON: dupKeyJSON, fileSize: 512)
        }
    }

    @Test("Rejects symlinks, FIFOs, subdirectories, and path traversal escapes under DJ-16 O_NOFOLLOW | O_NONBLOCK | S_IFREG")
    func rejectsSymlinksFIFOsAndPathTraversal() throws {
        let dir = try Self.makeTempDir("dj16")
        let outside = try Self.makeTempDir("dj16-outside")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outside)
        }
        let validBytes = Self.makeSyntheticContainer(kind: .fv51Mac1, version: 1, tensors: [("w", "u8", [16], Data(repeating: 0xAB, count: 16))])
        let realURL = dir.appendingPathComponent("real.weights")
        let outsideURL = outside.appendingPathComponent("secret.weights")
        try validBytes.write(to: realURL)
        try validBytes.write(to: outsideURL)

        let linkInside = dir.appendingPathComponent("link-inside.weights")
        let linkOutside = dir.appendingPathComponent("link-outside.weights")
        try FileManager.default.createSymbolicLink(at: linkInside, withDestinationURL: realURL)
        try FileManager.default.createSymbolicLink(at: linkOutside, withDestinationURL: outsideURL)
        #expect(throws: Neutrino2ContainerError.symlinkRejected("link-inside.weights")) {
            _ = try Neutrino2ContainerReader.readHeader(at: linkInside, under: dir)
        }
        #expect(throws: Neutrino2ContainerError.symlinkRejected("link-outside.weights")) {
            _ = try Neutrino2ContainerReader.readHeader(at: linkOutside, under: dir)
        }

        let fifoURL = dir.appendingPathComponent("pipe.weights")
        try #require(Darwin.mkfifo(fifoURL.path, S_IRUSR | S_IWUSR) == 0)
        #expect(throws: Neutrino2ContainerError.notRegularFile("pipe.weights")) {
            _ = try Neutrino2ContainerReader.readHeader(at: fifoURL, under: dir)
        }

        let subdirURL = dir.appendingPathComponent("dir.weights", isDirectory: true)
        try FileManager.default.createDirectory(at: subdirURL, withIntermediateDirectories: true)
        #expect(throws: Neutrino2ContainerError.notRegularFile("dir.weights")) {
            _ = try Neutrino2ContainerReader.readHeader(at: subdirURL, under: dir)
        }

        let escapedURL = dir.appendingPathComponent("../secret.weights")
        #expect(throws: Neutrino2ContainerError.pathTraversal(escapedURL.path)) {
            _ = try Neutrino2ContainerReader.readHeader(at: escapedURL, under: dir)
        }
        #expect(throws: Neutrino2ContainerError.pathTraversal("../secret.weights")) {
            _ = try Neutrino2ContainerReader.readHeader(filename: "../secret.weights", in: dir)
        }
    }
}

extension W46Neutrino2ContainerReaderTests {
    @Test("A streaming chunk size is an upper bound even at Int.max", arguments: [0, 1, 4_194_305])
    func oversizedChunkSize(count: Int) throws {
        let dir = try Self.makeTempDir("oversized")
        defer { try? FileManager.default.removeItem(at: dir) }
        let bytes = Data(repeating: 0x7F, count: count)
        try bytes.write(to: dir.appendingPathComponent("tensor.weights"))
        let digest = Neutrino2ManifestVerifier.sha256Hex(of: bytes)
        let result = try Neutrino2ManifestVerifier.streamingSHA256Hex(filename: "tensor.weights", in: dir, chunkSize: .max)
        #expect(result.sha256 == digest)
        #expect(result.bytesHashed == UInt64(count))
        #expect(throws: Neutrino2ContainerError.self) {
            _ = try Neutrino2ManifestVerifier.streamingSHA256Hex(filename: "tensor.weights", in: dir, chunkSize: 0)
        }
    }

    @Test("Verifies WEIGHTS_MANIFEST.json via chunked streaming CryptoKit SHA-256 and rejects tampered bytes, traversal, and symlinks")
    func streamingManifestVerificationPassAndFailClosed() throws {
        let dir = try Self.makeTempDir("manifest")
        defer { try? FileManager.default.removeItem(at: dir) }
        let weightsData = Data((0 ..< 1024).map { UInt8(($0 * 23 + 9) & 0xFF) })
        let draftData = Data((0 ..< 512).map { UInt8(($0 * 13 + 7) & 0xFF) })
        let weightsURL = dir.appendingPathComponent("neutrino-2-mac.weights")
        let draftURL = dir.appendingPathComponent("neutrino-2-draft-mac-v4.weights")
        try weightsData.write(to: weightsURL)
        try draftData.write(to: draftURL)

        let weightsSHA = Neutrino2ManifestVerifier.sha256Hex(of: weightsData)
        let draftSHA = Neutrino2ManifestVerifier.sha256Hex(of: draftData)
        let flatManifest = #"{"neutrino-2-mac.weights":"\#(weightsSHA)","neutrino-2-draft-mac-v4.weights":"\#(draftSHA.uppercased())"}"#
        let manifestURL = dir.appendingPathComponent(Neutrino2ManifestVerifier.manifestFilename)
        try Data(flatManifest.utf8).write(to: manifestURL)

        let report = try Neutrino2ManifestVerifier.verify(in: dir, chunkSize: 64)
        #expect(report.verifiedFiles == ["neutrino-2-mac.weights": weightsSHA, "neutrino-2-draft-mac-v4.weights": draftSHA])
        #expect(report.totalBytesHashed == UInt64(weightsData.count + draftData.count))

        let wrappedManifest = #"{"format":"fermion_v51_mac_v1","files":{"neutrino-2-mac.weights":{"sha256":"\#(weightsSHA)"}}}"#
        try Data(wrappedManifest.utf8).write(to: manifestURL)
        let wrappedReport = try Neutrino2ManifestVerifier.verify(in: dir, chunkSize: 128)
        #expect(wrappedReport.verifiedFiles == ["neutrino-2-mac.weights": weightsSHA])
        #expect(try Neutrino2ManifestVerifier.verify(in: dir, chunkSize: .max) == wrappedReport)
        #expect(wrappedReport.totalBytesHashed == UInt64(weightsData.count))

        var tampered = weightsData
        tampered[517] ^= 0x01
        try tampered.write(to: weightsURL)
        let tamperedSHA = Neutrino2ManifestVerifier.sha256Hex(of: tampered)
        #expect(throws: Neutrino2ContainerError.checksumMismatch(filename: "neutrino-2-mac.weights", expected: weightsSHA, actual: tamperedSHA)) {
            _ = try Neutrino2ManifestVerifier.verify(in: dir, chunkSize: 64)
        }

        for badPath in ["../escape.weights", "sub/nested.weights", "/etc/passwd"] {
            let badManifest = Data("{\"\(badPath)\":\"\(weightsSHA)\"}".utf8)
            #expect(throws: Neutrino2ContainerError.pathTraversal(badPath)) {
                _ = try Neutrino2ManifestVerifier.parseManifest(badManifest)
            }
        }

        let symURL = dir.appendingPathComponent("sym.weights")
        try FileManager.default.createSymbolicLink(at: symURL, withDestinationURL: draftURL)
        try Data("{\"sym.weights\":\"\(draftSHA)\"}".utf8).write(to: manifestURL)
        #expect(throws: Neutrino2ContainerError.symlinkRejected("sym.weights")) {
            _ = try Neutrino2ManifestVerifier.verify(in: dir, chunkSize: 64)
        }
    }

    @Test("Computes 131K Fermion-KV 4-bit budget <= 6.5 GB on 16 GB Mac, records Fermion Community License 1.1 provenance, and enforces > 32,768 draft auto-cutoff")
    func metadataBudget131KProvenanceAndDraftCutoff() throws {
        let provenance = Neutrino2ModelMetadataCore.provenance
        #expect(provenance.licenseName == "Fermion Community License 1.1")
        #expect(!provenance.isApache2Compatible && !provenance.redistributesWeights && provenance.cleanRoomReaderOnly)
        #expect(provenance.notice.contains("Fermion Community License 1.1"))
        #expect(Neutrino2ModelMetadataCore.swaLayerCount == 20)
        #expect(Neutrino2ModelMetadataCore.globalLayerCount == 4)
        #expect(Neutrino2ModelMetadataCore.slidingWindowTokens == 1024)

        let budget4Bit = try Neutrino2ModelMetadataCore.estimateResidentBudget(
            contextTokens: 131_072, includeDraftHead: true, localSWABits: 4, groupSize: 64
        )
        #expect(budget4Bit.weightBytes == 4_841_920_896)
        #expect(budget4Bit.globalKVBytes == 1_207_959_552)
        #expect(budget4Bit.totalKVBytes <= 1_460_000_000)
        #expect(budget4Bit.totalResidentBytes <= 6_500_000_000)
        #expect(budget4Bit.fitsBudgetCeiling && budget4Bit.fits16GBMac)
        #expect(budget4Bit.draftWeightBytes == 0)
        #expect(!budget4Bit.draftCompatibility.isCompatible && budget4Bit.draftCompatibility.autoCutoffTriggered)
        #expect(budget4Bit.draftCompatibility.reason == .contextExceedsCutoff)

        let budgetBF16SWA = try Neutrino2ModelMetadataCore.estimateResidentBudget(
            contextTokens: 131_072, includeDraftHead: true, localSWABits: 16, groupSize: 64
        )
        #expect(budgetBF16SWA.totalKVBytes <= 1_460_000_000)
        #expect(budgetBF16SWA.totalResidentBytes <= 6_500_000_000)
        #expect(budgetBF16SWA.fitsBudgetCeiling && budgetBF16SWA.fits16GBMac)

        let atBoundary = Neutrino2ModelMetadataCore.checkDraftCompatibility(contextTokens: 32_768)
        #expect(atBoundary.isCompatible && !atBoundary.autoCutoffTriggered && atBoundary.remainingHeadroomTokens == 0 && atBoundary.reason == nil)
        let overBoundary = Neutrino2ModelMetadataCore.checkDraftCompatibility(contextTokens: 32_769)
        #expect(!overBoundary.isCompatible && overBoundary.autoCutoffTriggered && overBoundary.reason == .contextExceedsCutoff)
        let projectedOver = Neutrino2ModelMetadataCore.checkDraftCompatibility(contextTokens: 32_768, requestedDraftTokens: 1)
        #expect(!projectedOver.isCompatible && projectedOver.autoCutoffTriggered && projectedOver.reason == .contextExceedsCutoff)
        let wrongKind = Neutrino2ModelMetadataCore.checkDraftCompatibility(contextTokens: 4096, draftContainerKind: .fv51Mac1)
        #expect(!wrongKind.isCompatible && !wrongKind.autoCutoffTriggered && wrongKind.reason == .incompatibleContainerKind)
        let missingDraft = Neutrino2ModelMetadataCore.checkDraftCompatibility(contextTokens: 4096, draftHeadPresent: false)
        #expect(!missingDraft.isCompatible && missingDraft.reason == .draftHeadMissing)

        let budget32K = try Neutrino2ModelMetadataCore.estimateResidentBudget(contextTokens: 32_768, includeDraftHead: true)
        #expect(budget32K.draftCompatibility.isCompatible && budget32K.draftWeightBytes == 137_539_456 && budget32K.fits16GBMac)
        let encoded = try JSONEncoder().encode(budget4Bit)
        #expect(try JSONDecoder().decode(Neutrino2ResidentRAMBudget.self, from: encoded) == budget4Bit)
    }
}
