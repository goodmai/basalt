import Foundation
import Metal
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W58 D10 Metal and Speculative Defect Regressions", .serialized)
struct W58D10MetalSpecDefectTests {
    @Test("M5FullFP32ChunkGDN clamps extreme log-decay gates and handles empty tensors cleanly (DJ-5)")
    func chunkGDNLargeDecayAndEmptyTensors() {
        let (batch, steps, hk, hv, dk, dv) = (1, 32, 2, 4, 16, 16)
        let q = MLXArray.ones([batch, steps, hk, dk], dtype: .float32) * Float(0.1)
        let k = MLXArray.ones([batch, steps, hk, dk], dtype: .float32) * Float(0.1)
        let v = MLXArray.ones([batch, steps, hv, dv], dtype: .float32) * Float(0.5)
        var aVals = [Float](repeating: 2.0, count: batch * steps * hv)
        for i in stride(from: 0, to: aVals.count, by: 2) { aVals[i] = -120.0 }
        let a = MLXArray(aVals, [batch, steps, hv])
        let b = MLXArray.zeros([batch, steps, hv], dtype: .float32)
        let aLog = MLXArray([Float](repeating: 95.0, count: hv), [hv])
        let dtBias = MLXArray.zeros([hv], dtype: .float32)
        let initState = MLXArray.ones([batch, hv, dv, dk], dtype: .float32) * Float(0.25)

        let (out, state) = M5FullFP32ChunkGDN.chunkedUpdate(
            ChunkedGDNInputs(
                q: q, k: k, v: v,
                gates: ChunkedGDNGates(a: a, b: b, aLog: aLog, dtBias: dtBias),
                state: initState
            ),
            forceFullFP32: true
        )
        eval(out, state)
        #expect(out.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(state.asArray(Float.self).allSatisfy { $0.isFinite })

        let emptyMM = M5FullFP32Guard.matmul(
            MLXArray.zeros([0, 4, 4], dtype: .float32),
            MLXArray.zeros([0, 4, 4], dtype: .float32),
            forceFullFP32: true
        )
        let emptyInv = M5FullFP32ChunkGDN.invertUnitLowerTriangularFP32(MLXArray.zeros([0, 32, 32], dtype: .float32))
        let (emptyOut, emptyState) = M5FullFP32ChunkGDN.chunkedUpdate(
            ChunkedGDNInputs(
                q: MLXArray.zeros([0, 32, hk, dk], dtype: .float32),
                k: MLXArray.zeros([0, 32, hk, dk], dtype: .float32),
                v: MLXArray.zeros([0, 32, hv, dv], dtype: .float32),
                gates: ChunkedGDNGates(
                    a: MLXArray.zeros([0, 32, hv], dtype: .float32),
                    b: MLXArray.zeros([0, 32, hv], dtype: .float32),
                    aLog: aLog, dtBias: dtBias
                )
            ),
            forceFullFP32: true
        )
        eval(emptyMM, emptyInv, emptyOut, emptyState)
        #expect(emptyMM.shape == [0, 4, 4])
        #expect(emptyInv.shape == [0, 32, 32])
        #expect(emptyOut.shape == [0, 32, hv, dv] && emptyState.shape == [0, hv, dv, dk])
    }

    @Test("DualBlock, FusedPrefillD512, and UzuInt8KV avoid log2e overflow before max subtraction (DJ-5)")
    func attentionKernelsAvoidPreMaxLog2EOverflow() throws {
        let q64 = MLXArray.full([1, 2, 16, 64], values: MLXArray(Float(1e18)))
        let k64 = MLXArray.full([1, 2, 16, 64], values: MLXArray(Float(1e18)))
        let v64 = MLXArray.full([1, 2, 16, 64], values: MLXArray(Float(1.5)))
        let dualOut = DualBlockFlashAttentionKernel.attention(
            queries: q64,
            segments: DualBlockFlashAttentionKernel.Segments(
                prefixKeys: nil, prefixValues: nil, activeKeys: k64, activeValues: v64, suffixKeys: nil, suffixValues: nil
            ),
            scale: 4.5
        )
        eval(dualOut)
        let dualVals = dualOut.asArray(Float.self)
        #expect(dualVals.allSatisfy { $0.isFinite })
        #expect(dualVals.allSatisfy { abs($0 - 1.5) < 1e-3 })

        let q512 = MLXArray.full([1, 1, 16, 512], values: MLXArray(Float(5e17)))
        let k512 = MLXArray.full([1, 1, 16, 512], values: MLXArray(Float(5e17)))
        let v512 = MLXArray.full([1, 1, 16, 512], values: MLXArray(Float(1.5)))
        let d512Out = try #require(FusedPrefillD512Kernel.attention(
            queries: q512, keys: k512, values: v512, scale: 2.2, mask: .none
        ))
        let boolMask = MLXArray.ones([1, 1, 16, 16], dtype: .bool)
        let d512Masked = try #require(FusedPrefillD512Kernel.attention(
            queries: q512, keys: k512, values: v512, scale: 2.2, mask: .array(boolMask)
        ))
        eval(d512Out, d512Masked)
        #expect(d512Out.asArray(Float.self).allSatisfy { $0.isFinite && abs($0 - 1.5) < 1e-3 })
        #expect(d512Masked.asArray(Float.self).allSatisfy { $0.isFinite && abs($0 - 1.5) < 1e-3 })

        let qInt8 = MLXArray.full([1, 1, 64], values: MLXArray(Float(127.0)))
        let pk = UzuInt8KVAttentionKernel.quantizeRow(MLXArray.full([4, 1, 64], values: MLXArray(Float(127.0))))
        let pv = UzuInt8KVAttentionKernel.quantizeRow(MLXArray.full([4, 1, 64], values: MLXArray(Float(1.5))), offset128: true)
        let nk = UzuInt8KVAttentionKernel.quantizeRow(MLXArray.full([1, 1, 64], values: MLXArray(Float(127.0))))
        let nv = UzuInt8KVAttentionKernel.quantizeRow(MLXArray.full([1, 1, 64], values: MLXArray(Float(1.5))), offset128: true)
        let int8Out = UzuInt8KVAttentionKernel.ancestorAttention(
            queries: qInt8,
            inputs: UzuInt8KVTreeInputs(
                prefixK: pk, prefixV: pv, nodeK: nk, nodeV: nv,
                ancestorIndices: MLXArray([UInt32(0)], [1, 1]),
                ancestorCounts: MLXArray([UInt32(1)], [1])
            ),
            scale: 2.7e32,
            useMetal: true
        )
        eval(int8Out)
        #expect(int8Out.asArray(Float.self).allSatisfy { $0.isFinite && abs($0 - 1.5) < 5e-2 })
    }

    @Test("LAMQ paged arena kernel zeroes invalid expert sentinels and PagedExpertArena guards expert bounds")
    func lamqPagedArenaInvalidExpertSentinelAndBounds() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let (numExperts, outF, inF, gs) = (8, 32, 32, 16)
        let wFloat = (MLXRandom.normal([numExperts * outF, inF], key: MLXRandom.key(5810)) * 0.25).asType(.float32)
        let (codes2D, scales2D) = LAMQMetal4DenseAndMoEKernels.packU4B8(wFloat, groupSize: gs)
        eval(codes2D, scales2D)
        let codeWordsPerExpert = outF * (inF / 8)
        let scaleCountPerExpert = outF * (inF / gs)

        let arena = try PagedExpertArena(device: device, expertCount: numExperts, pagesPerChunk: 2, chunkCount: 4)
        let codesHost = codes2D.reshaped(-1).asArray(UInt32.self)
        for e in 0 ..< numExperts {
            let slice = Array(codesHost[(e * codeWordsPerExpert) ..< ((e + 1) * codeWordsPerExpert)])
            arena.writeExpertBytes(expert: e, chunk: e % 4, page16k: e / 4, bytes: slice.withUnsafeBytes { Array($0) })
        }
        let beforeByte = arena.chunkBuffers[0].contents().load(as: UInt8.self)
        let poison = [UInt8](repeating: beforeByte ^ 0xFF, count: 64)
        arena.writeExpertBytes(expert: -1, chunk: 0, page16k: 0, bytes: poison)
        arena.writeExpertBytes(expert: numExperts, chunk: 0, page16k: 0, bytes: poison)
        #expect(arena.chunkBuffers[0].contents().load(as: UInt8.self) == beforeByte)

        let x = (MLXRandom.normal([3, inF], key: MLXRandom.key(5811)) * 0.5).asType(.float16)
        let eids = MLXArray([Int32(-1), Int32(0), Int32(numExperts)])
        let kf = MLXArray([UInt32](repeating: LAMQStageFormat.u4b8.rawValue, count: numExperts))
        let co = MLXArray((0 ..< numExperts).map { UInt64($0 * codeWordsPerExpert) })
        let so = MLXArray((0 ..< numExperts).map { UInt64($0 * scaleCountPerExpert) })
        let lo = MLXArray([UInt64](repeating: 0, count: numExperts))
        let weights = LAMQDenseWeights(
            codes: codes2D.reshaped(-1), scales: scales2D.reshaped(-1),
            luts: MLXArray.zeros([8], dtype: .float16), groupSize: gs
        )
        let req = LAMQUnifiedMoERequest(
            x: x, expertIndices: eids, weights: weights,
            expertMap: LAMQMoEExpertMap(formatIDs: kf, codeOffsets: co, scaleOffsets: so, lutOffsets: lo),
            geometry: LAMQMoEGeometry(outFeatures: outF, inFeatures: inF)
        )
        let refOut = LAMQMetal4DenseAndMoEKernels.referenceUnifiedMoE(req)
        let pagedOut = LAMQMetal4DenseAndMoEKernels.unifiedMoEForwardPagedArena(
            req, arenaChunks: arena.chunkMLXArrays(), smap: arena.smapMLXArray(), pagedArena: true
        )
        let directChunks = [codes2D.reshaped(-1), MLXArray.zeros([8], dtype: .uint32), MLXArray.zeros([8], dtype: .uint32), MLXArray.zeros([8], dtype: .uint32)]
        let directOut = LAMQMetal4DenseAndMoEKernels.unifiedMoEForwardPagedArena(
            req, arenaChunks: directChunks, smap: arena.smapMLXArray(), pagedArena: false
        )
        eval(refOut, pagedOut, directOut)
        #expect(abs(pagedOut[0]).max().item(Float.self) == 0)
        #expect(abs(pagedOut[2]).max().item(Float.self) == 0)
        #expect(abs(directOut[0]).max().item(Float.self) == 0)
        #expect(abs(directOut[2]).max().item(Float.self) == 0)
        #expect(abs(pagedOut[1] - refOut[1]).max().item(Float.self) < 1e-2)
        #expect(abs(directOut[1] - refOut[1]).max().item(Float.self) < 1e-2)
    }
}

extension W58D10MetalSpecDefectTests {
    @Test("BasaltIndirectMetalBridge zeroes buffer tails, handles sparse ICB indices, and ends encoders on throw")
    func indirectBridgeZeroesTailSparseICBAndEndsEncoderOnThrow() async throws {
        let bridge = try BasaltIndirectMetalBridge()
        let seed = Data([0xAA, 0xBB, 0xCC, 0xDD])
        let buf = try await bridge.allocateBuffer(length: 64, untracked: false, initialData: seed)
        let readBack = try #require(await bridge.readBuffer(buf))
        #expect(readBack.count == 64)
        #expect(Array(readBack.prefix(4)) == [0xAA, 0xBB, 0xCC, 0xDD])
        #expect(readBack.dropFirst(4).allSatisfy { $0 == 0 })

        let sparseSource = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void write_at_slot3(device uint* dst [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
                if (gid == 0u) { dst[0] = 0x12345678u; }
            }
            """
        let pso = try await bridge.compilePipeline(source: sparseSource, functionName: "write_at_slot3", threadsPerThreadgroup: 1, supportICB: true)
        let icb = try await bridge.buildICB(commands: [
            ICBCommandSpec(
                pipeline: pso,
                buffers: [IndirectBufferBinding(buffer: buf, index: 3)],
                threadgroupsPerGrid: SIMD3(1, 1, 1),
                threadsPerThreadgroup: SIMD3(1, 1, 1)
            ),
        ])
        _ = try await bridge.replayICB(icb)
        let afterICB = try #require(await bridge.readBuffer(buf))
        #expect(afterICB.withUnsafeBytes { $0.load(as: UInt32.self) } == 0x12345678)

        await #expect(throws: BasaltMetalDispatchError.self) {
            _ = try await bridge.buildICB(commands: [
                ICBCommandSpec(
                    pipeline: pso,
                    buffers: [IndirectBufferBinding(buffer: buf, index: -1)],
                    threadgroupsPerGrid: SIMD3(1, 1, 1),
                    threadsPerThreadgroup: SIMD3(1, 1, 1)
                ),
            ])
        }
        await #expect(throws: BasaltMetalDispatchError.self) {
            _ = try await bridge.dispatchIndirect([
                IndirectDispatchSpec(
                    pipeline: IndirectPipelineHandle(id: 999_999),
                    buffers: [],
                    indirectBuffer: buf,
                    threadsPerThreadgroup: SIMD3(1, 1, 1)
                ),
            ])
        }
    }

    @Test("BasaltSegmentedMetalExecutor zeroes buffer tails and ends encoders cleanly on throw")
    func segmentedExecutorZeroesTailAndEndsEncoderOnThrow() async throws {
        let exec = try BasaltSegmentedMetalExecutor()
        let segBuf = try await exec.makeBuffer(length: 64, initialData: Data([0xAA, 0xBB, 0xCC, 0xDD]))
        let segData = try #require(await exec.readBuffer(segBuf))
        #expect(Array(segData.prefix(4)) == [0xAA, 0xBB, 0xCC, 0xDD])
        #expect(segData.dropFirst(4).allSatisfy { $0 == 0 })
        await #expect(throws: BasaltMetalDispatchError.self) {
            _ = try await exec.runSegmented(
                dispatches: [
                    SegmentedDispatchItem(
                        pipeline: SegmentedPipelineHandle(id: 999_999),
                        buffers: [],
                        grid: SIMD3(1, 1, 1),
                        threadgroup: SIMD3(1, 1, 1)
                    ),
                ],
                cuts: [],
                onCut: { _ in }
            )
        }
    }

    @Test("DraftShortlistVocabulary.requantizedHead preserves globalScale on Raon1GlobalScaledLinear and NVFP4 QuantizedLinear (DJ-1)")
    func draftShortlistRequantizePreservesGlobalScaleAndRaon1() throws {
        let rng = MLXRandom.RandomState(seed: 5812)
        let (rows, cols) = (32, 64)
        let dense = (MLXRandom.normal([rows, cols], dtype: .float32, key: rng) * Float(2.5)).asType(.bfloat16)
        let bias = (MLXRandom.normal([rows], dtype: .float32, key: rng) * Float(0.2)).asType(.bfloat16)
        let x = MLXRandom.normal([2, cols], dtype: .float32, key: rng).asType(.bfloat16)
        let keep = (0 ..< rows).map { $0 < 16 }

        let directPack = QuantAlignedQuantizer.repackNVFP4(dense, dtype: .bfloat16, directGlobalScale: true)
        let raonHead = Raon1GlobalScaledLinear(
            weight: directPack.wq, scales: directPack.scales, globalScale: directPack.globalScale, bias: bias
        )
        let raonShort = try DraftShortlistVocabulary(head: raonHead, keep: keep, sourcePath: "raon-test")
        let raonQ8 = try raonShort.requantizedHead(bits: 8, groupSize: 32)
        let raonRef = raonShort.shortlistLogits(x).asType(.float32)
        let raonGot = raonQ8.shortlistLogits(x).asType(.float32)
        eval(raonRef, raonGot)
        #expect(abs(raonRef).max().item(Float.self) > 5.0)
        #expect(abs(raonRef - raonGot).max().item(Float.self) < 0.5)

        let nvPack = QuantAlignedQuantizer.repackNVFP4(dense, dtype: .bfloat16, directGlobalScale: false)
        let nvHead = QuantizedLinear(
            weight: nvPack.wq, bias: bias, scales: nvPack.scales, biases: nil,
            groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nvPack.globalScale
        )
        let nvShort = try DraftShortlistVocabulary(head: nvHead, keep: keep, sourcePath: "nvfp4-test")
        let nvQ8 = try nvShort.requantizedHead(bits: 8, groupSize: 32)
        let nvRef = nvShort.shortlistLogits(x).asType(.float32)
        let nvGot = nvQ8.shortlistLogits(x).asType(.float32)
        eval(nvRef, nvGot)
        #expect(abs(nvRef).max().item(Float.self) > 5.0)
        #expect(abs(nvRef - nvGot).max().item(Float.self) < 0.5)
    }

    @Test("HybridTreeVerifier linearizes ring-wrapped RotatingKVCache prefix keys into chronological order (DJ-21)")
    func hybridTreeVerifierLinearizesWrappedRotatingKVCache() throws {
        let cache = RotatingKVCache(maxSize: 4, keep: 0, step: 4)
        let prefill = MLXArray([Float(1), 2, 3, 4], [1, 1, 4, 1])
        _ = cache.update(keys: prefill, values: prefill * Float(10))
        _ = cache.update(keys: MLXArray([Float(5)], [1, 1, 1, 1]), values: MLXArray([Float(50)], [1, 1, 1, 1]))
        _ = cache.update(keys: MLXArray([Float(6)], [1, 1, 1, 1]), values: MLXArray([Float(60)], [1, 1, 1, 1]))
        eval(cache.state)
        #expect(cache.state[0].reshaped(-1).asArray(Float.self) == [5, 6, 3, 4])

        let (orderedK, orderedV) = HybridTreeVerifier.chronologicalPrefixState(from: cache)
        let kArr = try #require(orderedK)
        let vArr = try #require(orderedV)
        eval(kArr, vArr)
        #expect(kArr.reshaped(-1).asArray(Float.self) == [3, 4, 5, 6])
        #expect(vArr.reshaped(-1).asArray(Float.self) == [30, 40, 50, 60])

        let keepCache = RotatingKVCache(maxSize: 4, keep: 1, step: 4)
        let keepPrefill = MLXArray([Float(1), 2, 3, 4], [1, 1, 4, 1])
        _ = keepCache.update(keys: keepPrefill, values: keepPrefill)
        _ = keepCache.update(keys: MLXArray([Float(5)], [1, 1, 1, 1]), values: MLXArray([Float(5)], [1, 1, 1, 1]))
        let (keepK, _) = HybridTreeVerifier.chronologicalPrefixState(from: keepCache)
        let kk = try #require(keepK)
        eval(kk)
        #expect(kk.reshaped(-1).asArray(Float.self) == [1, 3, 4, 5])
    }
}

extension W58D10MetalSpecDefectTests {
    @Test("DSALatentKVCache restores 1-head value gate snapshots accurately in either state/metaState order (DJ-25)")
    func dsaLatentCacheSnapshotBothOrders() {
        let dsa = DSALatentKVCache()
        let lat = MLXArray([Float](repeating: 1.5, count: 16), [1, 1, 4, 4])
        let gate = MLXArray([Float](repeating: 0.75, count: 4), [1, 1, 4, 1])
        _ = dsa.updateLatent(latent: lat, kPe: nil)
        _ = dsa.updateValueGate(gate)
        let (dsaState, dsaMeta) = (dsa.state, dsa.metaState)

        let dsaOrderA = DSALatentKVCache()
        dsaOrderA.state = dsaState
        dsaOrderA.metaState = dsaMeta
        #expect(dsaOrderA.cachedKPe == nil && dsaOrderA.cachedValueGate != nil && dsaOrderA.offset == 4)

        let dsaOrderB = DSALatentKVCache()
        dsaOrderB.metaState = dsaMeta
        dsaOrderB.state = dsaState
        #expect(dsaOrderB.cachedKPe == nil && dsaOrderB.cachedValueGate != nil && dsaOrderB.offset == 4)

        let kPe = MLXArray([Float](repeating: 2.0, count: 8), [1, 1, 4, 2])
        let dsaRope = DSALatentKVCache()
        _ = dsaRope.updateLatent(latent: lat, kPe: kPe)
        _ = dsaRope.updateValueGate(gate)
        let dsaRopeRestored = DSALatentKVCache()
        dsaRopeRestored.metaState = dsaRope.metaState
        dsaRopeRestored.state = dsaRope.state
        #expect(dsaRopeRestored.cachedKPe != nil && dsaRopeRestored.cachedValueGate != nil)
    }

    @Test("CSAHCAKVCache restores NoPE and HCA coarse chunks and metadata in either state/metaState order (DJ-25)")
    func csaHcaCacheSnapshotBothOrders() {
        var nopeCfg = CSAHCAConfiguration(
            hiddenSize: 32, numHeads: 2, kvCompressRank: 8, qkNopeHeadDim: 8, qkRopeHeadDim: 0, vHeadDim: 8
        )
        nopeCfg.mode = .hca
        nopeCfg.coarseRank = 4
        nopeCfg.localWindow = 4
        nopeCfg.chunkSize = 2
        let hca = CSAHCAKVCache(config: nopeCfg)
        hca.updateCompressed(
            latent: MLXArray.ones([1, 1, 10, 8], dtype: .float32),
            kPe: nil,
            compressCoarse: { old, _, _ in (MLXArray.ones([1, 1, old.dim(2) / 2, 4], dtype: .float32), nil) }
        )
        let (hcaState, hcaMeta) = (hca.state, hca.metaState)
        for reverseOrder in [false, true] {
            let restored = CSAHCAKVCache(config: nopeCfg)
            if reverseOrder {
                restored.metaState = hcaMeta
                restored.state = hcaState
            } else {
                restored.state = hcaState
                restored.metaState = hcaMeta
            }
            #expect(restored.localKPe == nil && restored.coarseKPe == nil)
            #expect(restored.localLatent?.dim(2) == 4 && restored.coarseLatent?.dim(2) == 3)
            #expect(restored.stateMachine.totalTokens == 10 && restored.stateMachine.coarseChunks == 3)
            #expect(restored.stateMachine.coarseChunkEnds == [1, 3, 5])
        }
    }
}

extension W58D10MetalSpecDefectTests {
    @Test("FusedMoEReLU2 reference filters non-finite channels per element and PartitionedTopK avoids inv_t overflow (DJ-5, DJ-12)")
    func relu2PerElementFiniteSmallMPPGemmAndPartitionedTopKOverflow() throws {
        let (wq, ws, wbOpt) = MLX.quantized(MLXArray.zeros([2, 4, 32], dtype: .float32), groupSize: 32, bits: 4, mode: .affine)
        let wb = try #require(wbOpt)
        let bias = MLXArray([
            -Float.infinity, 2.0, 4.0, 1.0,
            Float.infinity, 2.0, 4.0, 1.0,
        ], [2, 4])
        let weights = MoEReLU2QuantWeights(weight: wq, scales: ws, biases: wb, bias: bias, groupSize: 32, bits: 4)
        for expert in [Int32(0), Int32(1)] {
            let req = MoEReLU2DownReduceRequest(
                hidden: MLXArray.zeros([1, 1, 32], dtype: .float32),
                indices: MLXArray([expert], [1, 1]),
                routerWeights: MLXArray([Float(1.0)], [1, 1]),
                weights: weights
            )
            let ref = FusedMoEReLU2Kernel.referenceReLU2DownReduce(req)
            let gpu = FusedMoEReLU2Kernel.relu2DownReduce(req, useMetal: true)
            eval(ref, gpu)
            let expected: [Float] = [0.0, 2.0, 4.0, 1.0]
            #expect(ref.asArray(Float.self) == expected)
            #expect(gpu.asArray(Float.self) == expected)
        }

        let smallA = MLXArray([Float(1), 2, 3, 4], [2, 2])
        let smallB = MLXArray([Float(5), 6, 7, 8], [2, 2])
        let smallOut = BasaltDualStreamFP32MPPGemm.gemmFP32(a: smallA, b: smallB, useMetal: true)
        let smallRef = matmul(smallA, smallB.T)
        eval(smallOut, smallRef)
        #expect(abs(smallOut - smallRef).max().item(Float.self) < 1e-5)

        let hugeLogits = MLXArray([Float(2e38), Float(1e38), 0.0, -10.0], [1, 4])
        let topKCfg = PartitionedTopKSamplerConfig(topK: 4, topP: 1.0, minP: 0.0, temperature: 0.1, seed: 7)
        let topKMetal = PartitionedTopKSamplerKernel.sample(logits: hugeLogits, config: topKCfg, useMetal: true)
        let topKRef = PartitionedTopKSamplerKernel.referenceSample(logits: hugeLogits, config: topKCfg)
        eval(topKMetal, topKRef)
        #expect(topKMetal.asArray(Int32.self) == [0])
        #expect(topKRef.asArray(Int32.self) == [0])

        let expertOut = MLXArray([Float.infinity, 2.0, 3.0, 4.0], [1, 2, 2])
        let routerW = MLXArray([Float(0.5), Float(0.5)], [1, 2])
        let combined = MoEWeightedSumKernel.combine(expertOutputs: expertOut, weights: routerW, useMetal: true)
        eval(combined)
        #expect(combined.asArray(Float.self) == [1.5, 3.0])

        let infLogits = MLXArray([Float.infinity, 1.0, 0.0, -1.0], [1, 4])
        #expect(throws: BasaltError.self) {
            _ = try UzuUnifiedSamplingKernel.sample(logits: infLogits, useMetal: true)
        }

        let actIn = MLXArray([Float.infinity] + [Float](repeating: 1.0, count: 31), [1, 32])
        let qAct = UzuActivationTransformKernel.quantize(
            actIn,
            rhtFactors: nil,
            config: UzuActivationTransformConfig(op: .quantize, hadamardSize: 0, activationScaleGroupSize: 32),
            useMetal: true
        )
        eval(qAct.scales)
        #expect(qAct.scales.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test("BasaltMetalSubstrate cpuMXFP4QuantDequantBlock32 uses IEEE/OCP round-half-to-even on all 7 E2M1 midpoints matching GPU basalt_quant_e2m1 (DJ-18)")
    func metalSubstrateCpuE2M1RoundHalfToEvenParity() {
        var block = [Float](repeating: 0, count: 32)
        block[0] = 6.0
        block[1] = 5.0
        block[2] = 3.5
        block[3] = 2.5
        block[4] = 1.75
        block[5] = 1.25
        block[6] = 0.75
        block[7] = 0.25
        block[8] = -5.0
        block[9] = -3.5
        block[10] = -2.5
        block[11] = -1.75
        block[12] = -1.25
        block[13] = -0.75
        block[14] = -0.25
        let dq = BasaltMetalSubstrate.cpuMXFP4QuantDequantBlock32(block)
        let expected: [Float] = [
            6.0, 4.0, 4.0, 2.0, 2.0, 1.0, 1.0, 0.0,
            -4.0, -4.0, -2.0, -2.0, -1.0, -1.0, 0.0,
        ]
        for (i, want) in expected.enumerated() {
            #expect(dq[i] == want)
        }
    }
}
