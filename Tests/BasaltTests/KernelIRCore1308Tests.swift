import Foundation
import Testing
@testable import BasaltCore

private enum KernelIR1308Fixtures {
    static let defaultGeometry = KernelTileGeometry(
        grid: [4, 1, 1],
        threadgroup: [32, 1, 1],
        sharedMemoryBytes: 1024,
        registerPressureEstimate: 24,
        simdWidth: 32
    )

    static func simpleUnaryModule(
        name: String = "silu_kernel",
        isa: KernelSourceISA = .tritonTTIR,
        op: KernelIROpKind = .silu,
        dtype: KernelIRDType = .float32,
        shape: [Int] = [4],
        sharedMemoryBytes: Int = 512
    ) -> KernelIRModule {
        let geom = KernelTileGeometry(grid: [1, 1, 1], threadgroup: [32, 1, 1], sharedMemoryBytes: sharedMemoryBytes)
        return KernelIRModule(
            name: name,
            sourceISA: isa,
            inputs: [KernelBufferBinding(name: "x", dtype: dtype, shape: shape)],
            outputs: [KernelBufferBinding(name: "y", dtype: dtype, shape: shape)],
            instructions: [
                KernelIRInstruction(id: "ld0", op: .load, inputs: ["x"], output: "v0", dtype: dtype),
                KernelIRInstruction(id: "op0", op: op, inputs: ["v0"], output: "v1", dtype: dtype),
                KernelIRInstruction(id: "st0", op: .store, inputs: ["v1"], output: "y", dtype: dtype),
            ],
            geometry: geom
        )
    }
}

@Suite("KernelIR Validation and Fail-Closed Contracts")
struct KernelIRValidation1308Tests {
    @Test("Validator accepts valid module and round-trips canonical JSON and SHA-256")
    func validModuleRoundTrip() throws {
        let module = KernelIR1308Fixtures.simpleUnaryModule()
            .withMetadata(entryPoint: "x2m_silu_entry", sourceCommit: "abc1234")
        let validated = try KernelIRValidator.validate(module)
        #expect(validated.maxBufferElements == 4)

        let data = try module.canonicalJSONData()
        let decoded = try JSONDecoder().decode(KernelIRModule.self, from: data)
        #expect(decoded == module)
        #expect(try decoded.sha256Digest() == module.sha256Digest())
    }

    @Test("Validator rejects Apple SRAM > 32768 bytes and invalid geometry")
    func rejectsSRAMOverflowAndBadGeometry() {
        let overSRAM = KernelIR1308Fixtures.simpleUnaryModule(sharedMemoryBytes: 32_769)
        #expect(throws: BasaltError.self) { try KernelIRValidator.validate(overSRAM) }

        let badGrid = KernelIRModule(
            name: "bad_grid",
            sourceISA: .cudaPTX,
            inputs: [KernelBufferBinding(name: "x", dtype: .float32, shape: [4])],
            outputs: [KernelBufferBinding(name: "y", dtype: .float32, shape: [4])],
            instructions: [KernelIRInstruction(id: "st0", op: .store, inputs: ["x"], output: "y")],
            geometry: KernelTileGeometry(grid: [0, 1, 1], threadgroup: [32, 1, 1])
        )
        #expect(throws: BasaltError.self) { try KernelIRValidator.validate(badGrid) }
    }

    @Test("Validator rejects SSA def-before-use, duplicate outputs, and divergent barriers")
    func rejectsSSAViolationsAndDivergentBarriers() {
        let defAfterUse = KernelIRModule(
            name: "ssa_order",
            sourceISA: .cudaPTX,
            inputs: [KernelBufferBinding(name: "x", dtype: .float32, shape: [4])],
            outputs: [KernelBufferBinding(name: "y", dtype: .float32, shape: [4])],
            instructions: [
                KernelIRInstruction(id: "n0", op: .silu, inputs: ["late"], output: "y"),
                KernelIRInstruction(id: "n1", op: .load, inputs: ["x"], output: "late"),
            ],
            geometry: KernelIR1308Fixtures.defaultGeometry
        )
        #expect(throws: BasaltError.self) { try KernelIRValidator.validate(defAfterUse) }

        let divergentBarrier = KernelIRModule(
            name: "div_barrier",
            sourceISA: .rocmHIP,
            inputs: [KernelBufferBinding(name: "x", dtype: .float32, shape: [4])],
            outputs: [KernelBufferBinding(name: "y", dtype: .float32, shape: [4])],
            instructions: [
                KernelIRInstruction(
                    id: "b0", op: .barrier, inputs: [], output: nil,
                    attributes: KernelIRAttributes { $0.divergentControlFlow = true }
                ),
                KernelIRInstruction(id: "st0", op: .store, inputs: ["x"], output: "y"),
            ],
            geometry: KernelIR1308Fixtures.defaultGeometry
        )
        #expect(throws: BasaltError.self) { try KernelIRValidator.validate(divergentBarrier) }
    }

    @Test("Validator rejects non-finite attributes, empty constants, and bad buffer shapes")
    func rejectsInvalidAttributesAndShapes() {
        let badConst = KernelIRModule(
            name: "bad_const",
            sourceISA: .tritonTTIR,
            inputs: [KernelBufferBinding(name: "x", dtype: .float32, shape: [4])],
            outputs: [KernelBufferBinding(name: "y", dtype: .float32, shape: [4])],
            instructions: [
                KernelIRInstruction(
                    id: "c0", op: .constant, inputs: [], output: "c",
                    attributes: KernelIRAttributes { $0.scalarValue = .nan }
                ),
                KernelIRInstruction(id: "add0", op: .add, inputs: ["x", "c"], output: "y"),
            ],
            geometry: KernelIR1308Fixtures.defaultGeometry
        )
        #expect(throws: BasaltError.self) { try KernelIRValidator.validate(badConst) }

        let badRank = KernelIRModule(
            name: "bad_rank",
            sourceISA: .tritonTTIR,
            inputs: [KernelBufferBinding(name: "x", dtype: .float32, shape: [Int](repeating: 1, count: 9))],
            outputs: [KernelBufferBinding(name: "y", dtype: .float32, shape: [1])],
            instructions: [KernelIRInstruction(id: "st0", op: .store, inputs: ["x"], output: "y")],
            geometry: KernelIR1308Fixtures.defaultGeometry
        )
        #expect(throws: BasaltError.self) { try KernelIRValidator.validate(badRank) }
    }
}

@Suite("KernelIR CPU FP64 Semantic Interpreter")
struct KernelIRInterpreter1308Tests {
    @Test("Interpreter executes elementwise math, FMA, barrier, and scalar broadcast in FP64")
    func interpreterElementwiseAndFMA() throws {
        let module = KernelIRModule(
            name: "fused_ops",
            sourceISA: .cudaPTX,
            inputs: [
                KernelBufferBinding(name: "x", dtype: .float32, shape: [4]),
                KernelBufferBinding(name: "scale", dtype: .float32, shape: [1], memorySpace: .constant, isConstant: true),
            ],
            outputs: [KernelBufferBinding(name: "y", dtype: .float32, shape: [4])],
            instructions: [
                KernelIRInstruction(id: "c0", op: .constant, inputs: [], output: "bias", attributes: KernelIRAttributes { $0.scalarValue = 0.5 }),
                KernelIRInstruction(id: "s0", op: .silu, inputs: ["x"], output: "sx"),
                KernelIRInstruction(id: "b0", op: .barrier, inputs: [], output: nil),
                KernelIRInstruction(id: "f0", op: .fma, inputs: ["sx", "scale", "bias"], output: "y"),
            ],
            geometry: KernelIR1308Fixtures.defaultGeometry
        )
        let validated = try KernelIRValidator.validate(module)
        let result = try KernelIRInterpreter.evaluate(validated, inputs: ["x": [-2.0, 0.0, 1.0, 2.0], "scale": [2.0]])
        #expect(result.executedSteps == 4)
        #expect(result.barrierCount == 1)
        let out = try #require(result.outputs["y"])
        let expected = [-2.0, 0.0, 1.0, 2.0].map { ($0 / (1.0 + exp(-$0))) * 2.0 + 0.5 }
        for (a, b) in zip(out, expected) {
            #expect(abs(a - b) <= 1e-12)
        }
    }

    @Test("Interpreter handles row reductions and all-negative-infinity max without NaN")
    func interpreterRowReductionsAndNegInfGuard() throws {
        let module = KernelIRModule(
            name: "reduce_rows",
            sourceISA: .rocmHIP,
            inputs: [KernelBufferBinding(name: "logits", dtype: .float32, shape: [2, 3])],
            outputs: [
                KernelBufferBinding(name: "row_max", dtype: .float32, shape: [2]),
                KernelBufferBinding(name: "row_sum", dtype: .float32, shape: [2]),
            ],
            instructions: [
                KernelIRInstruction(id: "rm", op: .reduceMax, inputs: ["logits"], output: "row_max", attributes: KernelIRAttributes { $0.tileN = 3 }),
                KernelIRInstruction(id: "rs", op: .reduceSum, inputs: ["logits"], output: "row_sum", attributes: KernelIRAttributes { $0.tileN = 3 }),
            ],
            geometry: KernelIR1308Fixtures.defaultGeometry
        )
        let validated = try KernelIRValidator.validate(module)
        let res = try KernelIRInterpreter.evaluate(
            validated,
            inputs: ["logits": [-Double.infinity, -Double.infinity, -Double.infinity, 1.0, 3.0, 2.0]]
        )
        let maxes = try #require(res.outputs["row_max"])
        let sums = try #require(res.outputs["row_sum"])
        #expect(maxes[0] == -Double.infinity)
        #expect(maxes[1] == 3.0)
        #expect(sums[0] == -Double.infinity)
        #expect(sums[1] == 6.0)
    }

    @Test("Interpreter executes matmul_tile with bias and rope_pair with broadcast sin/cos")
    func interpreterMatmulAndRoPE() throws {
        let module = KernelIRModule(
            name: "matmul_rope",
            sourceISA: .ascendC,
            inputs: [
                KernelBufferBinding(name: "a", dtype: .float16, shape: [2, 2], memorySpace: .cubeL0A),
                KernelBufferBinding(name: "b", dtype: .float16, shape: [2, 2], memorySpace: .cubeL0B),
                KernelBufferBinding(name: "bias", dtype: .float32, shape: [2]),
                KernelBufferBinding(name: "cos_v", dtype: .float32, shape: [1]),
                KernelBufferBinding(name: "sin_v", dtype: .float32, shape: [1]),
            ],
            outputs: [KernelBufferBinding(name: "y", dtype: .float32, shape: [2, 2])],
            instructions: [
                KernelIRInstruction(
                    id: "dma0", op: .dmaCopy, inputs: ["a"], output: "a_l1", dtype: .float16
                ).with(memorySpace: .unifiedBuffer),
                KernelIRInstruction(
                    id: "mm0", op: .matmulTile, inputs: ["a_l1", "b", "bias"], output: "mm", dtype: .float16,
                    attributes: KernelIRAttributes { $0.tileM = 2; $0.tileK = 2; $0.tileN = 2 }
                ),
                KernelIRInstruction(id: "rp0", op: .ropePair, inputs: ["mm", "cos_v", "sin_v"], output: "y"),
            ],
            geometry: KernelIR1308Fixtures.defaultGeometry
        )
        let validated = try KernelIRValidator.validate(module)
        let res = try KernelIRInterpreter.evaluate(
            validated,
            inputs: [
                "a": [1.0, 2.0, 3.0, 4.0],
                "b": [1.0, 0.0, 0.0, 1.0],
                "bias": [0.5, -0.5],
                "cos_v": [0.0],
                "sin_v": [1.0],
            ]
        )
        let y = try #require(res.outputs["y"])
        let expected = [-1.5, 1.5, -3.5, 3.5]
        for (actual, ref) in zip(y, expected) {
            #expect(abs(actual - ref) <= 1e-12)
        }
    }
}

@Suite("KernelIR Cross-Architecture Lowering (Metal, ANE, MLIR)")
struct KernelIRLowering1308Tests {
    @Test("Metal lowering applies DJ-12 template, DJ-18 safe reciprocal, 64-bit offsets, and Metal 4 matmul2d")
    func metalLoweringSafetyPassesAndManifest() throws {
        let span = KernelSourceSpan(file: "k3_norm.cu", line: 42, column: 5, sourceISA: .cudaPTX)
        let module = KernelIRModule(
            name: "k3_norm",
            sourceISA: .cudaPTX,
            inputs: [
                KernelBufferBinding(name: "x", dtype: .float16, shape: [2, 2]),
                KernelBufferBinding(name: "tiny_scale", dtype: .float32, shape: [4], memorySpace: .constant, isConstant: true),
            ],
            outputs: [KernelBufferBinding(name: "y", dtype: .float16, shape: [2, 2])],
            instructions: [
                KernelIRInstruction(
                    id: "rcp0", op: .reciprocal, inputs: ["tiny_scale"], output: "inv_s", dtype: .float32,
                    attributes: KernelIRAttributes { $0.usesFastMathReciprocal = true; $0.requires64BitIndex = true }
                ).with(span: span),
                KernelIRInstruction(
                    id: "mm0", op: .matmulTile, inputs: ["x", "x"], output: "y", dtype: .float16,
                    attributes: KernelIRAttributes { $0.tileM = 2; $0.tileK = 2; $0.tileN = 2 }
                ),
            ],
            geometry: KernelIR1308Fixtures.defaultGeometry
        ).withMetadata(entryPoint: "k3_norm_metal", sourceCommit: "deadbeef")

        let validated = try KernelIRValidator.validate(module)
        let metal32 = try KernelIRLoweringEngine.lower(validated, to: .metal32, chip: .m4G16, oracleMaxAbsError: 1e-5)
        #expect(metal32.audit.dj12TemplatedConstantPointers == ["tiny_scale"])
        #expect(metal32.audit.dj18ReciprocalRewrites == ["rcp0"])
        #expect(metal32.audit.promotedAccumulators == ["mm0"])
        #expect(metal32.audit.requires64BitByteOffsets)
        #expect(metal32.audit.simdMapping == .warp32ToSimdgroup32)
        #expect(metal32.emittedSource.contains("template <typename ConstPtr>"))
        #expect(metal32.emittedSource.contains("1.5e-38f"))
        #expect(metal32.emittedSource.contains("const ulong linear_tid"))
        #expect(metal32.emittedSource.contains("simdgroup_multiply_accumulate"))
        #expect(metal32.manifest.dj12ConstantPtrTemplate)
        #expect(metal32.manifest.dj18FastMathSanitized)
        #expect(metal32.manifest.uses64BitOffsets)
        #expect(metal32.manifest.verified)
        #expect(metal32.sourceMap.first?.span == span)

        let manifestJSON = try metal32.manifest.canonicalJSONData()
        let decodedManifest = try ExternalMetalKernelManifest.decode(fromCanonicalJSON: manifestJSON)
        #expect(decodedManifest == metal32.manifest)

        let metal4 = try KernelIRLoweringEngine.lower(validated, to: .metal4, chip: .m5G17, oracleMaxAbsError: 1e-5)
        #expect(metal4.emittedSource.contains("#include <metal_tensor>"))
        #expect(metal4.emittedSource.contains("metal::tensor_ops::matmul2d"))
    }

    @Test("ANE lowering succeeds for dense MIL ops and fails closed on SIMT barriers or FP4")
    func aneLoweringAndFailClosed() throws {
        let dense = KernelIR1308Fixtures.simpleUnaryModule(name: "ane_silu", isa: .tritonTTIR, op: .silu, dtype: .float16)
        let loweredANE = try KernelIRLoweringEngine.lower(try KernelIRValidator.validate(dense), to: .ane)
        #expect(loweredANE.audit.simdMapping == .aneTile64ByteAligned)
        #expect(loweredANE.emittedSource.contains("program(1.3)"))
        #expect(loweredANE.emittedSource.contains("[ane_align=64]"))

        let withBarrier = KernelIRModule(
            name: "ane_barrier_reject",
            sourceISA: .cudaPTX,
            inputs: [KernelBufferBinding(name: "x", dtype: .float16, shape: [4])],
            outputs: [KernelBufferBinding(name: "y", dtype: .float16, shape: [4])],
            instructions: [
                KernelIRInstruction(id: "b0", op: .barrier, inputs: [], output: nil),
                KernelIRInstruction(id: "st0", op: .store, inputs: ["x"], output: "y", dtype: .float16),
            ],
            geometry: KernelIR1308Fixtures.defaultGeometry
        )
        #expect(throws: BasaltError.self) {
            try KernelIRLoweringEngine.lower(try KernelIRValidator.validate(withBarrier), to: .ane)
        }

        let withFP4 = KernelIR1308Fixtures.simpleUnaryModule(name: "ane_fp4_reject", dtype: .fp4E2M1)
        #expect(throws: BasaltError.self) {
            try KernelIRLoweringEngine.lower(try KernelIRValidator.validate(withFP4), to: .ane)
        }
    }

    @Test("MLIR lowering preserves Ascend C and ROCm SIMD mappings plus Roofline bottleneck classification")
    func mlirLoweringAndRoofline() throws {
        let ascendSpan = KernelSourceSpan(file: "cube_silu.cpp", line: 19, column: 3, sourceISA: .ascendC)
        let ascend = KernelIRModule(
            name: "ascend_cube_silu",
            sourceISA: .ascendC,
            inputs: [
                KernelBufferBinding(name: "a", dtype: .float16, shape: [16, 16], memorySpace: .cubeL0A),
                KernelBufferBinding(name: "b", dtype: .float16, shape: [16, 16], memorySpace: .cubeL0B),
            ],
            outputs: [KernelBufferBinding(name: "y", dtype: .float32, shape: [16, 16], memorySpace: .cubeL0C)],
            instructions: [
                KernelIRInstruction(
                    id: "mm0", op: .matmulTile, inputs: ["a", "b"], output: "mm", dtype: .float16,
                    attributes: KernelIRAttributes { $0.tileM = 16; $0.tileK = 16; $0.tileN = 16 }
                ).with(span: ascendSpan),
                KernelIRInstruction(id: "b0", op: .barrier, inputs: [], output: nil),
                KernelIRInstruction(id: "s0", op: .silu, inputs: ["mm"], output: "y"),
            ],
            geometry: KernelIR1308Fixtures.defaultGeometry
        )
        let mlir = try KernelIRLoweringEngine.lower(try KernelIRValidator.validate(ascend), to: .mlir, chip: .m4G16)
        #expect(mlir.audit.simdMapping == .cube16x16ToTiled2x2Simdgroup8x8)
        #expect(mlir.emittedSource.contains("linalg.matmul"))
        #expect(mlir.emittedSource.contains("gpu.barrier"))
        #expect(mlir.emittedSource.contains("loc(\"cube_silu.cpp\":19:3)"))
        #expect(mlir.roofline.bottleneckClass == .launchBound)
        #expect(mlir.roofline.tRooflineUs > mlir.roofline.tLaunchUs)

        let rocm = KernelIR1308Fixtures.simpleUnaryModule(name: "hip_gelu", isa: .rocmHIP, op: .gelu, shape: [16_384])
        let rocmLowered = try KernelIRLoweringEngine.lower(try KernelIRValidator.validate(rocm), to: .metal32, chip: .m3G15)
        #expect(rocmLowered.audit.simdMapping == .wavefront64ToDualSimdgroup32)
        #expect(rocmLowered.roofline.estimatedBytesMoved > 0)
    }
}
