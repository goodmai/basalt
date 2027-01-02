@testable import BasaltCore
@testable import BasaltInference
import Foundation
import Testing

@Suite
struct NeutrinoPublishedContainerTests {
    private static let stub = """
        {"model_type":"neutrino2","library_name":"fermion","vocab_size":256,
         "architectures":["Neutrino2"],"eos_token_id":13,"max_position_embeddings":2048}
        """

    private static var config: String {
        TinyModel.Family.inkling2Loop.config
            .replacingOccurrences(of: #""text_config": {"#, with: #""eos_token_id":13,"text_config":{"model_max_length":8192,"#)
    }

    private static var header: String {
        return """
        {"format":"fermion_v51_mac_v1","config":\(config),
         "attn_bits":{"L00.q":4,"L00.o":5},"n_side":1,
         "head_meta":{"n0":16,"n4":64,"n3":128,"nt":48},"embed_meta":{"tail_r":7,"q4_g":128,"q3_g":128},
         "entries":[
          {"name":"L00.sg.attn_in","offset":4096,"nbytes":16,"shape":[4],"dtype":"<f4"},
          {"name":"L00.Q.attn_in","offset":4160,"nbytes":8,"shape":[2],"dtype":"<u4"},
          {"name":"L00.scale","offset":4224,"nbytes":4,"shape":[2],"dtype":"<f2"},
          {"name":"L00.codes","offset":4288,"nbytes":4,"shape":[4],"dtype":"|u1"},
          {"name":"L00.lut","offset":4352,"nbytes":4,"shape":[4],"dtype":"|i1"}]}
        """
    }

    private func binary(_ header: String) throws -> Data {
        let json = Data(header.utf8)
        try #require(json.count + 16 <= 4096)
        var file = Data(NeutrinoFV51Constants.magicBytes)
        withUnsafeBytes(of: UInt64(json.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(json)
        file.append(Data(repeating: 0, count: 4356 - file.count))
        file[file.count - 1] = 17
        return file
    }

    private func write(_ data: Data, config: String, to root: URL) throws -> URL {
        let url = root.appending(component: NeutrinoModelDetectionCore.canonicalWeightsFilename)
        try Data(config.utf8).write(to: root.appending(component: "config.json"))
        try data.write(to: url)
        return url
    }

    @Test
    func publishedHeaderBindsTheOuterStubToItsLoopAndTensorDirectory() throws {
        let bytes = try binary(Self.header)
        try Inkling2NeutrinoLiveWiringTests.withTempDirectory { root in
            let url = try write(bytes, config: Self.stub, to: root)
            let result = try Inkling2NeutrinoRuntime.preflightCheckpoint(in: root)
            let main = result.primaryContainer
            #expect(result.geometry.totalVisits == 10 && result.geometry.hiddenSize == 64)
            #expect(main.orderedTensors.map(\.dtype) == [.f32, .u32, .f16, .u8, .i8])
            #expect(main.metadata.sideTensorCount == 1 && main.metadata.headMeta?.n3 == 128)
            #expect(main.metadata.bitRate?.attnBits == [5, 4])
            let descriptor = try Neutrino2ContainerReader.readHeader(at: url, under: root)
            #expect(descriptor.headerEndOffset == main.headerEndOffset && descriptor.headerLength == main.headerLength)
            #expect(descriptor.tensors.map(\.name) == main.orderedTensors.map(\.name))
            let prefix = Data(bytes.prefix(16))
            let parsed = try Neutrino2ContainerReader.parseHeader(
                prefix: prefix.bytes, headerJSON: Data(Self.header.utf8), fileSize: UInt64(bytes.count))
            #expect(parsed == descriptor)
            let payload = try main.tensorBytes(named: "L00.lut", in: bytes)
            #expect(payload == Data([0, 0, 0, 17]))
        }
    }

    @Test(arguments: [
        (#""entries":"#, #""tensors":[],"entries":"#), (#""attn_bits":"#, #""attn_bits":{},"attn_bits":"#),
        (#""L00.q":4"#, #""L00.q":10"#), (#""q4_g":128"#, #""q4_g":0"#),
        ("<u4", ">u4"), ("<f4", "<F4"), (#""n3":128"#, #""n3":129"#),
        (#""n3":128"#, #""n3":9223372036854775807"#), (#""offset":4160"#, #""offset":4096"#),
        (#""shape":[4]"#, #""shape":[5]"#), (#""name":"L00.lut""#, #""name":"L00.codes""#),
    ])
    func bothReadersRejectCorruption(_ mapping: (String, String)) throws {
        let bad = Self.header.replacingOccurrences(of: mapping.0, with: mapping.1)
        try #require(bad != Self.header)
        let bytes = try binary(bad)
        #expect(throws: NeutrinoFV51Error.self) { try NeutrinoFV51Container.parse(data: bytes) }
        #expect(throws: Neutrino2ContainerError.self) {
            try Neutrino2ContainerReader.parseHeader(
                prefix: bytes.bytes, headerJSON: Data(bad.utf8), fileSize: UInt64(bytes.count))
        }
    }

    @Test(arguments: [
        #"{"model_type":"neutrino2","vocab_size":272}"#,
        #"{"model_type":"neutrino2","vocab_size":256,"hidden_size":65}"#,
        #"{"model_type":"neutrino2","vocab_size":256,"text_config":{}}"#,
        #"{"model_type":"neutrino2","vocab_size":256,"vocab_size":256}"#,
        #"{"model_type":"neutrino2","vocab_size":true}"#,
        #"{"model_type":"neutrino2"}"#,
        #"{"model_type":"neutrino2","vocab_size":256,"eos_token_id":12}"#,
        #"{"model_type":"neutrino2","vocab_size":256,"max_position_embeddings":8193}"#,
    ])
    func neverSilentlyReplacesConflictingOrIncompleteSidecars(_ sidecar: String) throws {
        let bytes = try binary(Self.header)
        try Inkling2NeutrinoLiveWiringTests.withTempDirectory { root in
            _ = try write(bytes, config: sidecar, to: root)
            #expect(throws: BasaltError.self) { try Inkling2NeutrinoRuntime.preflightCheckpoint(in: root) }
        }
    }

    @Test
    func fullLoopSidecarCannotOverrideNestedGeometryOrContext() throws {
        let bytes = try binary(Self.header)
        try Inkling2NeutrinoLiveWiringTests.withTempDirectory { root in
            _ = try write(bytes, config: Self.config, to: root)
            let valid = try Inkling2NeutrinoRuntime.preflightCheckpoint(in: root)
            #expect(valid.geometry.totalVisits == 10)
            let conflicting = [
                Self.config.replacingOccurrences(of: #""text_config":"#, with: #""hidden_size":65,"text_config":"#),
                Self.config.replacingOccurrences(of: #""text_config":"#, with: #""architectures":["Unrelated"],"text_config":"#),
                Self.config.replacingOccurrences(of: #""text_config":"#, with: #""model_max_length":1,"text_config":"#),
                Self.config.replacingOccurrences(of: #""text_config":{"#, with: #""text_config":{"eos_token_id":99,"#),
                Self.config.replacingOccurrences(of: #""text_config":{"#, with: #""text_config":{"mtp_config":{},"#),
                Self.config.replacingOccurrences(of: #""text_config":{"#, with: #""text_config":{"max_position_embeddings":1,"#),
                Self.config.replacingOccurrences(of: #""model_max_length":8192"#, with: #""model_max_length":1"#),
            ]
            for sidecar in conflicting {
                try #require(sidecar != Self.config)
                try Data(sidecar.utf8).write(to: root.appending(component: "config.json"))
                #expect(throws: BasaltError.self) { try Inkling2NeutrinoRuntime.preflightCheckpoint(in: root) }
            }
        }
    }

    @Test
    func legacyZeroLengthAndOversizedNativeDraftHaveDistinctErrors() throws {
        var legacy = Data("FEAG3M01".utf8)
        withUnsafeBytes(of: UInt32(3).littleEndian) { legacy.append(contentsOf: $0) }
        legacy.append(Data(count: 8))
        let failure = Neutrino2ContainerError.unsupportedVersion(kind: .feag3M01, version: 3)
        #expect(throws: failure) { try Neutrino2ContainerReader.parsePrefix(legacy.bytes, fileSize: 20) }
        var native = Data("FEAG3M01".utf8)
        let length = UInt64(UInt32.max) + 1
        withUnsafeBytes(of: length.littleEndian) { native.append(contentsOf: $0) }
        let oversized = Neutrino2ContainerError.headerTooLarge(length: length, limit: NeutrinoFV51Constants.maxHeaderBytes)
        #expect(throws: oversized) { try Neutrino2ContainerReader.parsePrefix(native.bytes, fileSize: 16) }
        try Inkling2NeutrinoLiveWiringTests.withTempDirectory { root in
            let file = root.appending(component: NeutrinoModelDetectionCore.canonicalDraftFilename)
            try native.write(to: file)
            #expect(throws: oversized) { try Neutrino2ContainerReader.readHeader(at: file, under: root) }
        }
    }

    @Test
    func nativePrefixHonorsBothCapsAndTruncatedBuffers() throws {
        let data = try binary(Self.header)
        let count = UInt64(Self.header.utf8.count)
        let size = UInt64(data.count)
        #expect(throws: Neutrino2ContainerError.headerTooLarge(length: count, limit: count - 1)) {
            _ = try Neutrino2ContainerReader.parsePrefix(data.bytes, fileSize: size, maxHeaderBytes: count - 1)
        }
        let cap = NeutrinoFV51Constants.maxHeaderBytes
        var big = Data(NeutrinoFV51Constants.magicBytes)
        withUnsafeBytes(of: (cap + 1).littleEndian) { big.append(contentsOf: $0) }
        #expect(throws: Neutrino2ContainerError.headerTooLarge(length: cap + 1, limit: cap)) {
            _ = try Neutrino2ContainerReader.parsePrefix(big.bytes, fileSize: UInt64.max)
        }
        #expect(throws: Neutrino2ContainerError.truncated(expected: 16 + count, actual: 16 + count - 1)) {
            _ = try Neutrino2ContainerReader.parsePrefix(data.bytes, fileSize: 16 + count - 1)
        }
    }

}

extension NeutrinoPublishedContainerTests {
    private static let draft = """
        {"version":2,"format":"fermion_v51_eagle3_v2_nf4_mac_v2","total_bytes":5248,
         "config":{"version":2,"arch":"eagle3_v2_nf4_g128_v2","hidden_size":64,
           "num_hidden_layers":3,"intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":2,
           "head_dim":16,"vocab_size":256,"layer_windows":[32,128,32],"target_layer_ids":[3,5,7,10],
           "final_logit_softcapping":30,"nf4_gsize":128,"weight_scheme":"nf4_g128","nf4_layout":"v51_nf4_g128_u4_tg"},
         "entries":[
          {"name":"vocab_ids","offset":4096,"nbytes":16,"shape":[4],"dtype":"<i4"},
          {"name":"tok_to_sub","offset":4160,"nbytes":1024,"shape":[256],"dtype":"<i4"},
          {"name":"nf4_centroids","offset":5184,"nbytes":64,"shape":[16],"dtype":"<f4"}]}
        """

    private func draftBytes(_ header: String) -> Data {
        let json = Data(header.utf8)
        var file = Data(NeutrinoEagle3Header.magic.utf8)
        withUnsafeBytes(of: UInt64(json.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(json)
        file.append(Data(repeating: 0, count: 5248 - file.count))
        file[4096] = 15
        return file
    }

    @Test
    func draftOffsetsAndNativeWidthAgreeAcrossReaders() throws {
        let bytes = draftBytes(Self.draft)
        let target = try binary(Self.header)
        try Inkling2NeutrinoLiveWiringTests.withTempDirectory { root in
            _ = try write(target, config: Self.stub, to: root)
            let url = root.appending(component: NeutrinoModelDetectionCore.canonicalDraftFilename)
            try bytes.write(to: url)
            let result = try Inkling2NeutrinoRuntime.preflightCheckpoint(in: root)
            let draft = try #require(result.draftHeader)
            #expect(draft.vocabSize == 256 && draft.shortlistSize == 4 && draft.tensors.count == 3)
            let relative = try #require(draft.tensors.first)
            #expect(relative.offset + draft.payloadOffset == 4096)
            let file = try Neutrino2ContainerReader.readHeader(at: url, under: root)
            #expect(file.kind == .feag3M01 && file.version == 2 && file.tensors.count == 3)
            let tensor = try file.tensor(named: "vocab_ids")
            #expect(tensor.offset == 4096 && tensor.dtype == "i32")
            let ids = try file.readTensorBytes(named: "vocab_ids", at: url, under: root)
            #expect(ids.first == 15 && ids.count == 16)
            #expect(ModelInspector.validateNeutrino2Header(file).bits == 4)
            let rate = try #require(ModelFitAnalyzer.neutrino2RateDescriptor(header: file))
            #expect(rate.nominalBits == 4 && rate.effectiveBitsPerWeight == 4 && rate.bytesPerWeight == 0.5)
            let custom = try #require(ModelFitAnalyzer.neutrino2RateDescriptor(header: file, averageBPW: 4.25))
            #expect(custom.nominalBits == 5 && custom.effectiveBitsPerWeight == 4.25 && custom.bytesPerWeight == 4.25 / 8)
        }
    }

    @Test(arguments: [
        (#""nf4_gsize":128"#, #""nf4_gsize":64"#), (#""total_bytes":5248"#, #""total_bytes":5249"#),
        (#""offset":4160"#, #""offset":4096"#), (#""offset":4096"#, #""offset":64"#),
        (#""shape":[16]"#, #""shape":[32]"#), (#""entries":"#, #""tensors":[],"entries":"#),
        (#""config":"#, #""context_cutoff":1,"config":"#), (#""config":"#, #""target_layer_ids":[1],"config":"#),
        (#""config":"#, #""nf4_gsize":64,"config":"#), (#""config":"#, #""weight_scheme":"fp16","config":"#),
        (#""config":"#, #""nf4_layout":"f16","config":"#), (#""config":"#, #""nf4_centroids_f32":[],"config":"#),
        (#""config":"#, #""family":"other","config":"#),
        (#""version":2"#, #""version":2,"version":2"#), ("<i4", "<f4"),
        ("vocab_ids", "missing_ids"), ("tok_to_sub", "vocab_ids"), ("nf4_centroids", "missing_centroids"),
    ])
    func invalidDraftMetadataIsRejectedBeforeReadingPayload(_ change: (String, String)) throws {
        let header = Self.draft.replacingOccurrences(of: change.0, with: change.1)
        try #require(header != Self.draft)
        let bytes = draftBytes(header)
        let size = UInt64(bytes.count)
        #expect(throws: NeutrinoEagle3Error.self) { try NeutrinoEagle3Header.parse(bytes, fileSize: size) }
        #expect(throws: Neutrino2ContainerError.self) {
            try Neutrino2ContainerReader.parseHeader(prefix: bytes.bytes, headerJSON: Data(header.utf8), fileSize: size)
        }
    }

    @Test
    func inRangeDraftTapsMustStillMatchThePublishedLoop() throws {
        let bytes = draftBytes(Self.draft.replacingOccurrences(of: "[3,5,7,10]", with: "[3,4,7,10]"))
        let target = try binary(Self.header)
        try Inkling2NeutrinoLiveWiringTests.withTempDirectory { root in
            _ = try write(target, config: Self.stub, to: root)
            try bytes.write(to: root.appending(component: NeutrinoModelDetectionCore.canonicalDraftFilename))
            #expect(throws: BasaltError.self) { try Inkling2NeutrinoRuntime.preflightCheckpoint(in: root) }
        }
    }

    @Test
    func draftTapLimitMatchesLoopVisitOrderWithoutMaterializingIt() throws {
        let data = Data(TinyModel.Family.inkling2Loop.config.utf8)
        var config = try JSONDecoder().decode(Inkling2Configuration.self, from: data)
        let count = config.visitOrder.count
        config.draftTaps = [0, count]
        let normal = try config.validated()
        #expect(normal.draftTaps == [0, count])
        config.draftTaps = [0, count + 1]
        let pastEnd = config
        #expect(throws: Inkling2Configuration.Invalid.self) { try pastEnd.validated() }
        config.loop?.numPasses = Int.max
        config.draftTaps = [0, 1]
        let tooMany = config
        #expect(throws: Inkling2Configuration.Invalid.self) { try tooMany.validated() }
        config.loop = nil
        config.draftTaps = [0, config.layers]
        let flat = try config.validated()
        #expect(flat.draftTaps == [0, flat.layers])
    }
}
