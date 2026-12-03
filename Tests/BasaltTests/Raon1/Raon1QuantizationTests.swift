import Foundation
import Testing
import MLX
import MLXLMCommon
import MLXNN
@testable import BasaltCore
@testable import BasaltInference

private final class MockRouterLeaf: Module {
    @ModuleInfo(key: "proj") var proj: Linear

    override init() {
        self._proj.wrappedValue = Linear(64, 4, bias: false)
        super.init()
    }
}

private final class MockMoESubBlock: Module {
    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "experts") var experts: SwitchLinear

    override init() {
        self._gate.wrappedValue = Linear(64, 4, bias: false)
        self._experts.wrappedValue = SwitchLinear(inputDims: 64, outputDims: 64, numExperts: 4, bias: false)
        super.init()
    }
}

private final class MockMixerSubBlock: Module {
    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "router") var router: Linear

    override init() {
        self._gate.wrappedValue = Linear(64, 4, bias: false)
        self._router.wrappedValue = Linear(64, 4, bias: false)
        super.init()
    }
}

private final class MockAttnSubBlock: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear
    @ModuleInfo(key: "kv_b_proj") var kvBProj: Linear
    @ModuleInfo(key: "b_proj") var bProj: Linear
    @ModuleInfo(key: "rda_w_proj") var rdaWProj: Linear

    override init() {
        self._qProj.wrappedValue = Linear(64, 64, bias: false)
        self._qBProj.wrappedValue = Linear(64, 64, bias: false)
        self._kvBProj.wrappedValue = Linear(64, 64, bias: false)
        self._bProj.wrappedValue = Linear(64, 4, bias: false)
        self._rdaWProj.wrappedValue = Linear(64, 4, bias: false)
        super.init()
    }
}

private final class MockDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: MockAttnSubBlock
    @ModuleInfo(key: "moe") var moe: MockMoESubBlock
    @ModuleInfo(key: "mixer") var mixer: MockMixerSubBlock
    @ModuleInfo(key: "router") var router: MockRouterLeaf
    @ModuleInfo(key: "small_lin") var smallLin: Linear
    @ModuleInfo(key: "q_small") var qSmall: QuantizedLinear
    @ModuleInfo(key: "q_ok") var qOK: QuantizedLinear
    @ModuleInfo(key: "small_switch") var smallSwitch: QuantizedSwitchLinear

    override init() {
        self._selfAttn.wrappedValue = MockAttnSubBlock()
        self._moe.wrappedValue = MockMoESubBlock()
        self._mixer.wrappedValue = MockMixerSubBlock()
        self._router.wrappedValue = MockRouterLeaf()
        self._smallLin.wrappedValue = Linear(64, 16, bias: false)
        self._qSmall.wrappedValue = QuantizedLinear(Linear(64, 32, bias: false), groupSize: 64, bits: 4, mode: .affine)
        self._qOK.wrappedValue = QuantizedLinear(Linear(64, 64, bias: false), groupSize: 64, bits: 4, mode: .affine)
        let rawSmallSw = SwitchLinear(inputDims: 64, outputDims: 32, numExperts: 4, bias: false)
        self._smallSwitch.wrappedValue = QuantizedSwitchLinear(rawSmallSw, groupSize: 64, bits: 4, mode: .affine)
        super.init()
    }
}

private final class MockModelRoot: Module {
    @ModuleInfo(key: "layers") var layers: [MockDecoderLayer]

    override init() {
        self._layers.wrappedValue = [MockDecoderLayer()]
        super.init()
    }
}

private final class MockInstallHost: Module {
    @ModuleInfo(key: "model") var model: MockModelRoot
    @ModuleInfo(key: "norm") var norm: RMSNorm

    override init() {
        self._model.wrappedValue = MockModelRoot()
        self._norm.wrappedValue = RMSNorm(dimensions: 64)
        super.init()
    }
}

private enum Raon1QuantFixtures {
    static func tempDir(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "basalt-raon1-quant-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeJSON(_ object: [String: Any], to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        try data.write(to: url)
    }
}

@Suite("Raon-1 quantization: global-scaled NVFP4, MLA multi-linear, HF MXFP8, teacher reader, MoE routers, and preflight", .serialized)
struct Raon1QuantizationTests {
    @Test("Raon1GlobalScaledLinear multiplies global_scale directly, squeezes [1] update, guards empty input, and installs by path")
    func globalScaledLinearBehavior() throws {
        let dense = withRandomState(MLXRandom.RandomState(seed: 10601)) {
            MLXRandom.normal([16, 32]).asType(.float32) * 0.25
        }
        let encodeGS = MLXArray(Float(0.25))
        let gs = MLXArray(Float(0.25 / Float(448 * 6)))
        let (wq, scales, _) = MLX.quantized(dense, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: encodeGS)
        let rgs = Raon1GlobalScaledLinear(weight: wq, scales: scales, globalScale: gs, bias: nil)
        let x = withRandomState(MLXRandom.RandomState(seed: 10602)) {
            MLXRandom.normal([2, 3, 32]).asType(.float32)
        }
        let y = rgs(x)
        let qmm = quantizedMM(x, wq, scales: scales, biases: nil, transpose: true, groupSize: 16, bits: 4, mode: .nvfp4)
        #expect(Raon1ParitySupport.maxAbsDiff(y, qmm * gs) < 1e-5)
        #expect(Raon1ParitySupport.maxAbsDiff(y, qmm * (gs / Float(448 * 6))) > 1e-3)

        var handled: Set<String> = []
        let decoded = UniversalSourceReader.decodeRaonGlobalScaledLinear(rgs, prefix: "p.", dtype: .float32, handledKeys: &handled)
        #expect(handled == Set(["p.weight", "p.scales", "p.global_scale"]))
        let refMatmul = matmul(x, try #require(decoded["p.weight"]).T)
        #expect(Raon1ParitySupport.maxAbsDiff(y, refMatmul) < 1e-4)

        try rgs.update(parameters: ModuleParameters.unflattened([("global_scale", MLXArray([Float(0.75)], [1]))]), verify: [.noUnusedKeys, .shapeMismatch])
        #expect(rgs.globalScale.ndim == 0 && abs(rgs.globalScale.item(Float.self) - 0.75) < 1e-6)
        #expect(rgs(MLXArray.zeros([1, 0, 32])).shape == [1, 0, 16])

        let biased = Raon1GlobalScaledLinear(weight: wq, scales: scales, globalScale: gs, bias: MLXArray.ones([16]))
        let emptyBiased = biased(MLXArray.zeros([1, 0, 32]))
        #expect(emptyBiased.shape == [1, 0, 16])

        let host = MockInstallHost()
        Raon1GlobalScaledLinear.install(
            in: host,
            paths: ["model.layers.0.self_attn.q_proj", "layers.0.self_attn.q_b_proj", "norm", "missing.path"]
        )
        #expect(host.model.layers[0].selfAttn.qProj is Raon1GlobalScaledLinear)
        #expect(host.model.layers[0].selfAttn.qBProj is Raon1GlobalScaledLinear)
    }

    @Test("Raon1QuantizedMultiLinear applies global_scale/(448*6) for scalar and per-head [H] scales and decodes cleanly")
    func multiLinearGlobalScaleAndDecode() throws {
        let dense = withRandomState(MLXRandom.RandomState(seed: 10603)) {
            MLXRandom.normal([2, 16, 32]).asType(.float32) * 0.25
        }
        let x = withRandomState(MLXRandom.RandomState(seed: 10604)) {
            MLXRandom.normal([1, 2, 3, 32]).asType(.float32)
        }
        let perHead = MLXArray([Float(1.5), 3.0], [2])
        let rmHead = Raon1QuantizedMultiLinear(weight: dense, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: perHead)
        let outHead = rmHead(x, transpose: true)
        let decHead = UniversalSourceReader.decodeRaonMultiLinear(rmHead, prefix: "m.", dtype: .float32)
        let decW = try #require(decHead["m.weight"])
        #expect(Raon1ParitySupport.maxAbsDiff(outHead, matmul(x, decW.swappedAxes(-1, -2))) < 1e-4)
        #expect(Raon1ParitySupport.maxAbsDiff(outHead, matmul(x, dense.swappedAxes(-1, -2))) < 0.50)

        let scalar = MLXArray(Float(2.0))
        let rmScalar = Raon1QuantizedMultiLinear(weight: dense, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: scalar)
        let decScalar = UniversalSourceReader.decodeRaonMultiLinear(rmScalar, prefix: "s.", dtype: .float32)
        #expect(Raon1ParitySupport.maxAbsDiff(rmScalar(x, transpose: true), matmul(x, try #require(decScalar["s.weight"]).swappedAxes(-1, -2))) < 1e-4)
    }

    @Test("UniversalSourceReader.dequantizeHFMXFP8 covers fast path, padded path, 0xFF NaN sentinel, and invalid shapes")
    func hfMXFP8DequantizationAndErrors() throws {
        let fastW = MLXArray.full([1, 32], values: MLXArray(UInt8(0x38)))
        let fastScale = MLXArray.full([1, 1], values: MLXArray(UInt8(128)))
        let fastOut = try UniversalSourceReader.dequantizeHFMXFP8(fastW, scaleInv: fastScale, blockSize: (1, 32), dtype: .float32)
        #expect(Raon1ParitySupport.maxAbsDiff(fastOut, MLXArray.full([1, 32], values: MLXArray(Float(2.0)))) < 1e-5)

        let padW = MLXArray.ones([3, 40], dtype: .float32)
        let padScale = MLXArray([Float(1.0), 2.0, 3.0, 4.0], [2, 2])
        let padOut = try UniversalSourceReader.dequantizeHFMXFP8(padW, scaleInv: padScale, blockSize: (2, 24), dtype: .float32)
        let padVals = padOut.asArray(Float.self)
        #expect(padOut.shape == [3, 40] && padVals[0] == 1.0 && padVals[24] == 2.0 && padVals[2 * 40] == 3.0 && padVals[2 * 40 + 24] == 4.0)

        let nanOut = try UniversalSourceReader.dequantizeHFMXFP8(
            fastW, scaleInv: MLXArray.full([1, 1], values: MLXArray(UInt8(255))), blockSize: (1, 32), dtype: .float32
        )
        #expect(nanOut.asArray(Float.self).allSatisfy { $0.isNaN })

        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.dequantizeHFMXFP8(MLXArray.ones([32]), scaleInv: fastScale)
        }
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.dequantizeHFMXFP8(MLXArray.ones([2, 1, 32]), scaleInv: MLXArray.ones([1, 1, 1]))
        }
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.dequantizeHFMXFP8(MLXArray.ones([3, 32]), scaleInv: MLXArray.ones([2, 1]), blockSize: (1, 32))
        }
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.dequantizeHFMXFP8(MLXArray.ones([1, 64]), scaleInv: MLXArray.ones([1, 1]), blockSize: (1, 32))
        }
    }
}

extension Raon1QuantizationTests {
    @Test("UniversalSourceReader detect classifies hf:mxfp8 vs nvfp4+global and dequantizes switch global_scale variants")
    func sourceDetectionAndSwitchDecode() throws {
        let mxfp8Dir = try Raon1QuantFixtures.tempDir("hf-mxfp8")
        defer { try? FileManager.default.removeItem(at: mxfp8Dir) }
        try Raon1QuantFixtures.writeJSON(
            ["model_type": "raon1_mini", "quantization_config": ["quant_method": "mxfp8", "weight_block_size": [1, 32]]],
            to: mxfp8Dir.appending(component: "config.json")
        )
        try MLX.save(
            arrays: ["w.weight": MLXArray.zeros([1, 32], dtype: .uint8), "w.weight_scale_inv": MLXArray.zeros([1, 1], dtype: .uint8)],
            url: mxfp8Dir.appending(component: "model.safetensors")
        )
        #expect(try UniversalSourceReader.detect(at: mxfp8Dir).format == "hf:mxfp8")

        let nvfp4Dir = try Raon1QuantFixtures.tempDir("nvfp4-global")
        defer { try? FileManager.default.removeItem(at: nvfp4Dir) }
        try Raon1QuantFixtures.writeJSON(
            ["model_type": "raon1_mini", "quantization": ["mode": "nvfp4", "bits": 4, "group_size": 16]],
            to: nvfp4Dir.appending(component: "config.json")
        )
        try MLX.save(
            arrays: ["w.global_scale": MLXArray(Float(1.0))],
            url: nvfp4Dir.appending(component: "model.safetensors")
        )
        #expect(try UniversalSourceReader.detect(at: nvfp4Dir).format == "nvfp4+global")

        let (denseSw, denseSwWeight) = withRandomState(MLXRandom.RandomState(seed: 10605)) {
            let sw = SwitchLinear(inputDims: 32, outputDims: 16, numExperts: 3, bias: false)
            let w = MLXRandom.normal([3, 16, 32]) * 0.25
            sw.update(parameters: ModuleParameters.unflattened([("weight", w)]))
            return (sw, w)
        }
        let expertScales = MLXArray([Float(0.75), 1.5, 2.25], [3])
        let qswPerExpert = QuantizedSwitchLinear(denseSw, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: expertScales)
        let p = Dictionary(uniqueKeysWithValues: qswPerExpert.parameters().flattened())
        let wPacked = try #require(p["weight"])
        let sPacked = try #require(p["scales"])
        let swOut = UniversalSourceReader.dequantizeSwitchLinear(qswPerExpert, weight: wPacked, scales: sPacked, biases: nil, dtype: .float32)
        #expect(Raon1ParitySupport.maxAbsDiff(swOut, denseSwWeight) < 0.2)

        let quant = BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4)
        for gsVariant in [MLXArray(Float(1.2)), MLXArray([Float(1.2)], [1]), expertScales, expertScales.reshaped([3, 1])] {
            let out = UniversalSourceReader.dequantizeWithGlobalScale(
                wPacked, scales: sPacked, biases: nil, globalScale: gsVariant, quantization: quant, dtype: .float32
            )
            #expect(out.shape == [3, 16, 32] && out.asArray(Float.self).allSatisfy(\.isFinite))
        }
    }

    @Test("MACaQShardTeacherReader handles .experts./.switch_mlp., language_model. prefix, nvfp4+global, gate_up, and hf:mxfp8")
    func teacherReaderMappingsAndDecode() throws {
        let dir = try Raon1QuantFixtures.tempDir("teacher")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Raon1QuantFixtures.writeJSON(
            [
                "model_type": "raon1_mini",
                "quantization": ["mode": "nvfp4", "bits": 4, "group_size": 16, "weight_block_size": [1, 32]],
                "raon_global_scaled_linears": ["model.layers.0.mlp.experts.up_proj"],
            ],
            to: dir.appending(component: "config.json")
        )
        let upW = withRandomState(MLXRandom.RandomState(seed: 10606)) { MLXRandom.normal([2, 16, 32]) * 0.25 }
        let gateW = withRandomState(MLXRandom.RandomState(seed: 10607)) { MLXRandom.normal([2, 16, 32]) * 0.25 }
        let directGS = MLXArray(Float(0.25))
        let (qUp, sUp, _) = MLX.quantized(upW, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: directGS)
        let (qGate, sGate, gsGate) = WeightConverter.quantizedNVFP4(gateW)
        try MLX.save(
            arrays: [
                "language_model.model.layers.0.mlp.experts.up_proj.weight": qUp,
                "language_model.model.layers.0.mlp.experts.up_proj.scales": sUp,
                "language_model.model.layers.0.mlp.experts.up_proj.global_scale": directGS,
                "language_model.model.layers.0.mlp.experts.gate_proj.weight": qGate,
                "language_model.model.layers.0.mlp.experts.gate_proj.scales": sGate,
                "language_model.model.layers.0.mlp.experts.gate_proj.global_scale": gsGate,
                "model.layers.0.mlp.switch_mlp.down_proj.weight": MLXArray.full([2, 16, 32], values: MLXArray(UInt8(0x38))),
                "model.layers.0.mlp.switch_mlp.down_proj.weight_scale_inv": MLXArray.full([2, 16, 1], values: MLXArray(UInt8(127))),
            ],
            url: dir.appending(component: "model.safetensors")
        )
        let reader = try MACaQShardTeacherReader(directory: dir)
        let readUp = try #require(try reader.denseWeight(for: "model.layers.0.mlp.switch_mlp.up_proj"))
        #expect(readUp.shape == [2, 16, 32])
        let readGateUp = try #require(try reader.denseWeight(for: "model.layers.0.mlp.switch_mlp.gate_up"))
        #expect(readGateUp.shape == [2, 32, 32])
        let readDown = try #require(try reader.denseWeight(for: "language_model.model.layers.0.mlp.experts.down_proj"))
        #expect(Raon1ParitySupport.maxAbsDiff(readDown, MLXArray.ones([2, 16, 32])) < 1e-4)
    }
}

extension Raon1QuantizationTests {
    @Test("MoERWPipeline.isRouterPath, MACaQRefiner exclusions/routerWeight, and candidate input-alignment selection")
    func routerExclusionsAndTargetThresholds() {
        #expect(MoERWPipeline.isRouterPath("model.layers.0.moe.gate"))
        #expect(MoERWPipeline.isRouterPath("model.layers.0.mixer.gate"))
        #expect(MoERWPipeline.isRouterPath("model.layers.0.mixer.router"))
        #expect(MoERWPipeline.isRouterPath("model.layers.0.router.proj"))
        #expect(!MoERWPipeline.isRouterPath("model.layers.0.self_attn.q_proj"))

        #expect(MACaQRefiner.isExcludedTargetPath("model.layers.0.self_attn.b_proj"))
        #expect(MACaQRefiner.isExcludedTargetPath("b_proj"))
        #expect(MACaQRefiner.isExcludedTargetPath("model.layers.0.self_attn.rda_w_proj"))
        #expect(MACaQRefiner.isExcludedTargetPath("model.layers.0.mixer.gate"))
        #expect(!MACaQRefiner.isExcludedTargetPath("model.layers.0.self_attn.q_b_proj"))
        #expect(!MACaQRefiner.isExcludedTargetPath("model.layers.0.self_attn.kv_b_proj"))

        let host = MockInstallHost()
        #expect(MACaQRefiner.routerWeight(in: host, for: "model.layers.0.moe.experts")?.shape == [4, 64])
        #expect(MACaQRefiner.routerWeight(in: host, for: "model.layers.0.mixer.experts")?.shape == [4, 64])
        #expect(MACaQRefiner.routerWeight(in: host, for: "model.layers.0.experts") == nil)

        let targets = MoERWPipeline.collectCandidateTargets(host, blocks: [0])
        let linearPaths = Set(targets.linears.map(\.path))
        let switchPaths = Set(targets.switches.map(\.path))
        #expect(linearPaths.contains("model.layers.0.self_attn.q_proj"))
        #expect(linearPaths.contains("model.layers.0.self_attn.q_b_proj"))
        #expect(linearPaths.contains("model.layers.0.self_attn.kv_b_proj"))
        #expect(linearPaths.contains("model.layers.0.q_ok"))
        #expect(linearPaths.contains("model.layers.0.small_lin"))
        #expect(linearPaths.contains("model.layers.0.q_small"))
        #expect(!linearPaths.contains("model.layers.0.self_attn.b_proj"))
        #expect(!linearPaths.contains("model.layers.0.self_attn.rda_w_proj"))
        #expect(!linearPaths.contains("model.layers.0.mixer.gate"))
        #expect(!linearPaths.contains("model.layers.0.router.proj"))
        #expect(switchPaths == Set(["model.layers.0.moe.experts", "model.layers.0.small_switch"]))
    }

    @Test("UniversalModelConverter.assessConversionReadiness and PVTuneConfig enforce >=50 GB and MoE limits")
    func conversionPreflightAndPVTuneLimits() {
        #expect(UniversalModelConverter.largeDenseBF16ThresholdBytes == 50_000_000_000)
        let largeDense = DetectedSourceCheckpoint(format: "dense:bf16", effectiveBPW: 16.0, totalBytes: 60_000_000_000, requiresCanonicalDecode: false)
        let direct = UniversalModelConverter.assessConversionReadiness(
            detected: largeDense, target: .mxfp4, freeDiskBytes: 20_000_000_000, totalRAMBytes: 32_000_000_000
        )
        #expect(direct.mode == .directRequantize && direct.isLargeDenseBF16 && direct.stagingBlocker == nil && direct.advisoryNote != nil)

        let resident = UniversalModelConverter.assessConversionReadiness(
            detected: largeDense, target: .macaqMoEBudget(bpw: 4.5), freeDiskBytes: 80_000_000_000, totalRAMBytes: 32_000_000_000
        )
        #expect(resident.mode == .residentQuantization && resident.isLargeDenseBF16 && resident.advisoryNote != nil)

        let mxfp8Source = DetectedSourceCheckpoint(format: "hf:mxfp8", effectiveBPW: 8.25, totalBytes: 30_000_000_000, requiresCanonicalDecode: true)
        let streamRTN = UniversalModelConverter.assessConversionReadiness(
            detected: mxfp8Source, target: .mxfp4, freeDiskBytes: 80_000_000_000, totalRAMBytes: 32_000_000_000
        )
        #expect(streamRTN.mode == .streamingCanonicalDecode && streamRTN.isLargeDenseBF16 && streamRTN.stagingBlocker == nil)

        let streamBlockedDisk = UniversalModelConverter.assessConversionReadiness(
            detected: mxfp8Source, target: .mxfp4, freeDiskBytes: 20_000_000_000, totalRAMBytes: 32_000_000_000
        )
        #expect(streamBlockedDisk.stagingBlocker != nil)

        let streamResidentLowRAM = UniversalModelConverter.assessConversionReadiness(
            detected: mxfp8Source, target: .macaqMoEBudget(bpw: 4.5), freeDiskBytes: 80_000_000_000, totalRAMBytes: 32_000_000_000
        )
        let streamResidentHighRAM = UniversalModelConverter.assessConversionReadiness(
            detected: mxfp8Source, target: .macaqMoEBudget(bpw: 4.5), freeDiskBytes: 80_000_000_000, totalRAMBytes: 128_000_000_000
        )
        #expect(streamResidentLowRAM.stagingBlocker != nil && streamResidentHighRAM.stagingBlocker == nil)

        #expect(PVTuneConfig.largeMoEMaxContinuousSwitchExperts == 128)
        #expect(PVTuneConfig.largeMoEContinuousWindowStride == 2)
        #expect(PVTuneConfig.defaultMaxContinuousSwitchExperts == 16)
        let cfg = PVTuneConfig()
        #expect(cfg.continuousWindowStride == 2)
        #expect(cfg.withMaxContinuousSwitchExperts(64).maxContinuousSwitchExperts == 64)
    }
}
