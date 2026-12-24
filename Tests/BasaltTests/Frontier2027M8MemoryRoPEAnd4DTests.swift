import BasaltCore
import Foundation
import MLX
import Testing
@testable import BasaltInference

private func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
    precondition(lhs.count == rhs.count)
    var peak: Float = 0.0
    for i in lhs.indices {
        let diff = abs(lhs[i] - rhs[i])
        if diff > peak { peak = diff }
    }
    return peak
}

private func dotProduct(_ lhs: [Float], _ rhs: [Float]) -> Float {
    var acc: Double = 0.0
    for i in lhs.indices {
        acc += Double(lhs[i]) * Double(rhs[i])
    }
    return Float(acc)
}

private func makeDeterministicTensor(shape: [Int], scale: Float = 0.5) -> [Float] {
    let count = shape.reduce(1, *)
    var out: [Float] = []
    out.reserveCapacity(count)
    for i in 0 ..< count {
        out.append(Float(((i * 37) % 19) - 9) * scale / 9.0)
    }
    return out
}

private func makeAllVPitfallsScores(_ value: Double) -> [VPitfallsDimension: Double] {
    var map: [VPitfallsDimension: Double] = [:]
    for dim in VPitfallsDimension.allCases { map[dim] = value }
    return map
}

@Suite("Frontier 2027 M8 MemoryRoPE, W4Mem, LSM-VLM, V-Pitfalls and 4D Core Tests")
struct Frontier2027M8MemoryRoPEAnd4DCoreTests {
    @Test("MemoryRoPEConfig rejects odd dims, headDim < 4, non-finite theta, and seqLen > 65536")
    func configValidation() throws {
        #expect(throws: BasaltError.self) {
            _ = try MemoryRoPEConfig(temporalDim: 1, rayDim: 0, spatialDim: 4)
        }
        #expect(throws: BasaltError.self) {
            _ = try MemoryRoPEConfig(temporalDim: 0, rayDim: 0, spatialDim: 2)
        }
        #expect(throws: BasaltError.self) {
            _ = try MemoryRoPEConfig(temporalDim: 0, rayDim: 0, spatialDim: 8, ropeTheta: .nan)
        }
        #expect(throws: BasaltError.self) {
            _ = try MemoryRoPEConfig(temporalDim: 0, rayDim: 0, spatialDim: 8, maxSeqLen: 65_537)
        }
        let valid = try MemoryRoPEConfig(temporalDim: 2, rayDim: 6, spatialDim: 4)
        #expect(valid.headDim == 12)
        #expect(!valid.isSpatial2DOnly)
    }

    @Test("CameraRayPose enforces unit direction and Plucker moment invariance along ray origin shift")
    func pluckerMomentInvariance() throws {
        #expect(throws: BasaltError.self) {
            _ = try CameraRayPose(origin: WorldVec3(x: 0, y: 0, z: 0), direction: WorldVec3(x: 0, y: 0, z: 0))
        }
        let rayA = try CameraRayPose(origin: WorldVec3(x: 1, y: 2, z: -3), direction: WorldVec3(x: 0, y: 3, z: 4))
        let shiftedOrigin = rayA.origin.adding(rayA.direction.scaled(by: 7.5))
        let rayB = try CameraRayPose(origin: shiftedOrigin, direction: rayA.direction)
        #expect(abs(rayA.direction.norm - 1.0) <= 1e-12)
        #expect(rayA.pluckerMoment.subtracting(rayB.pluckerMoment).norm <= 1e-11)
        let cfg = try MemoryRoPEConfig(temporalDim: 2, rayDim: 12, spatialDim: 4)
        let scA = try MemoryRoPECore.computeSinCos(positions: [MemoryRoPEPosition(temporal: 1.5, row: 1, col: 2, ray: rayA)], config: cfg)
        let scB = try MemoryRoPECore.computeSinCos(positions: [MemoryRoPEPosition(temporal: 1.5, row: 1, col: 2, ray: rayB)], config: cfg)
        #expect(maxAbsDiff(scA.cos, scB.cos) <= 1e-6)
        #expect(maxAbsDiff(scA.sin, scB.sin) <= 1e-6)
    }

    @Test("MemoryRoPE preserves L2 norm and satisfies pose and time shift dot-product invariance")
    func normAndShiftInvariance() throws {
        let cfg = try MemoryRoPEConfig(temporalDim: 4, rayDim: 6, spatialDim: 8)
        let rayBase = try CameraRayPose(origin: WorldVec3(x: 1, y: 0, z: 2), direction: WorldVec3(x: 0, y: 0, z: 1))
        let rayKey = try CameraRayPose(origin: WorldVec3(x: 2, y: -1, z: 3), direction: WorldVec3(x: 1, y: 0, z: 1))
        let qVec = makeDeterministicTensor(shape: [1, 1, 1, cfg.headDim], scale: 1.2)
        let kVec = makeDeterministicTensor(shape: [1, 1, 1, cfg.headDim], scale: 0.9)

        let scQ0 = try MemoryRoPECore.computeSinCos(positions: [MemoryRoPEPosition(temporal: 2.0, row: 1, col: 3, ray: rayBase)], config: cfg)
        let scK0 = try MemoryRoPECore.computeSinCos(positions: [MemoryRoPEPosition(temporal: 5.0, row: 4, col: 1, ray: rayKey)], config: cfg)
        let qRot0 = try MemoryRoPECore.applyCPU(tensor: qVec, shape: [1, 1, 1, cfg.headDim], sinCos: scQ0)
        let kRot0 = try MemoryRoPECore.applyCPU(tensor: kVec, shape: [1, 1, 1, cfg.headDim], sinCos: scK0)

        let normBefore = Foundation.sqrt(Double(dotProduct(qVec, qVec)))
        let normAfter = Foundation.sqrt(Double(dotProduct(qRot0, qRot0)))
        #expect(abs(normBefore - normAfter) <= 1e-5)

        let scQ1 = try MemoryRoPECore.computeSinCos(positions: [MemoryRoPEPosition(temporal: 9.0, row: 5, col: 8, ray: rayBase)], config: cfg)
        let scK1 = try MemoryRoPECore.computeSinCos(positions: [MemoryRoPEPosition(temporal: 12.0, row: 8, col: 6, ray: rayKey)], config: cfg)
        let qRot1 = try MemoryRoPECore.applyCPU(tensor: qVec, shape: [1, 1, 1, cfg.headDim], sinCos: scQ1)
        let kRot1 = try MemoryRoPECore.applyCPU(tensor: kVec, shape: [1, 1, 1, cfg.headDim], sinCos: scK1)

        #expect(abs(dotProduct(qRot0, kRot0) - dotProduct(qRot1, kRot1)) <= 1e-5)

        let missingRay = MemoryRoPEPosition(temporal: 1.0, row: 0, col: 0, ray: nil)
        #expect(throws: BasaltError.self) {
            _ = try MemoryRoPECore.computeSinCos(positions: [missingRay], config: cfg)
        }
    }

    @Test("MemoryRoPE excludeTrailing leaves trailing keys bit-exact and rejects invalid counts")
    func excludeTrailingBitExact() throws {
        let cfg = try MemoryRoPEConfig(temporalDim: 0, rayDim: 0, spatialDim: 8)
        let positions = try MemoryRoPEPosition.grid2D(height: 1, width: 3)
        let sinCos = try MemoryRoPECore.computeSinCos(positions: positions, config: cfg)
        let shape = [1, 2, 5, 8]
        let input = makeDeterministicTensor(shape: shape, scale: 1.0)
        let output = try MemoryRoPECore.applyCPU(tensor: input, shape: shape, sinCos: sinCos, excludeTrailing: 2)
        for h in 0 ..< 2 {
            for s in 3 ..< 5 {
                let start = (h * 5 + s) * 8
                for d in 0 ..< 8 {
                    #expect(output[start + d].bitPattern == input[start + d].bitPattern)
                }
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try MemoryRoPECore.excludeTrailing(seqLen: 5, excludeCount: 6)
        }
        #expect(throws: BasaltError.self) {
            _ = try MemoryRoPECore.excludeTrailing(seqLen: 5, excludeCount: -1)
        }
    }

    @Test("W4MemBank enforces duplicate rejection, minReliability fail-closed, capacity eviction, and RRT scoring")
    func w4MemBankLifecycle() throws {
        let cfg = try W4MemConfig(capacity: 2, minReliability: 0.4, relevanceWeight: 0.5, reliabilityWeight: 0.3, temporalWeight: 0.2, temporalHalfLife: 10.0)
        var bank = W4MemBank(config: cfg)
        let pos = WorldVec3(x: 0, y: 0, z: 0)
        let low = try W4MemObservation(id: "low", timestamp: 0, reliability: 0.39, embedding: [1, 0], position: pos)
        #expect(throws: BasaltError.self) { try bank.insert(low) }

        let a = try W4MemObservation(id: "obs-a", timestamp: 1, reliability: 0.5, embedding: [1, 0], position: pos)
        let b = try W4MemObservation(id: "obs-b", timestamp: 5, reliability: 0.9, embedding: [0, 1], position: pos)
        try bank.insert(a)
        #expect(throws: BasaltError.self) { try bank.insert(a) }
        try bank.insert(b)

        let c = try W4MemObservation(id: "obs-c", timestamp: 10, reliability: 0.8, embedding: [1, 0], position: pos)
        try bank.insert(c)
        #expect(bank.count == 2)
        #expect(bank.evictedCount == 1)
        #expect(!bank.observations.contains(where: { $0.id == "obs-a" }))

        let hits = try bank.retrieve(queryEmbedding: [1, 0], currentTime: 10, topK: 2)
        #expect(hits.first?.observationID == "obs-c")
        #expect(hits[0].rrtScore >= hits[1].rrtScore)
        #expect(throws: BasaltError.self) {
            _ = try bank.retrieve(queryEmbedding: [1, 0, 0], currentTime: 10, topK: 1)
        }
    }

    @Test("LSMSceneMemoryRouter filters by BEV Manhattan radius and rejects duplicate IDs")
    func lsmSceneRouting() throws {
        let near = try LSMSceneNode(id: "n1", cell: BEVCell(x: 1, y: 1), label: "door", embedding: [1, 0], confidence: 0.9)
        let far = try LSMSceneNode(id: "n2", cell: BEVCell(x: 10, y: 10), label: "tree", embedding: [1, 0], confidence: 1.0)
        let router = try LSMSceneMemoryRouter(nodes: [near, far])
        let routed = try router.route(queryEmbedding: [1, 0], anchorCell: BEVCell(x: 0, y: 0), radiusCells: 2, topK: 5)
        #expect(routed.map(\.id) == ["n1"])
        #expect(throws: BasaltError.self) {
            _ = try LSMSceneMemoryRouter(nodes: [near, near])
        }
    }

    @Test("VPitfallsEvaluator enforces all 6 dimensions, unique judgeIDs, and fail-closed pass thresholds")
    func vPitfallsCompletenessAndDuplicates() throws {
        #expect(VPitfallsDimension.allCases.count == 6)
        var incomplete = makeAllVPitfallsScores(0.9)
        incomplete.removeValue(forKey: .cameraPoseAlignment)
        #expect(throws: BasaltError.self) {
            _ = try VPitfallsJudgeSubmission(judgeID: "j1", scores: incomplete)
        }
        let j1 = try VPitfallsJudgeSubmission(judgeID: "j1", scores: makeAllVPitfallsScores(0.8))
        #expect(throws: BasaltError.self) {
            _ = try VPitfallsEvaluator.evaluate(submissions: [j1, j1])
        }
        var weakDim = makeAllVPitfallsScores(0.9)
        weakDim[.objectPersistence] = 0.2
        let j2 = try VPitfallsJudgeSubmission(judgeID: "j2", scores: weakDim)
        let report = try VPitfallsEvaluator.evaluate(submissions: [j2], minDimensionScore: 0.5, minOverallScore: 0.6)
        #expect(!report.passed)
        #expect(report.judgeCount == 1)
    }

    @Test("PixWorld4D, KinePart, and UnifiedContinuousDiffusion CPU contracts enforce bounds and anti-collapse")
    func world4DAndUCDContracts() throws {
        let state = try PixWorld4DGaussianState(
            positions: [WorldVec3(x: 1, y: 2, z: 3)],
            velocities: [WorldVec3(x: 0.5, y: -1, z: 2)],
            scales: [WorldVec3(x: 0.1, y: 0.2, z: 0.3)],
            opacities: [0.75]
        )
        let moved = try state.transportedCPU(deltaTime: 2.0)
        #expect(moved.positions[0] == WorldVec3(x: 2, y: 0, z: 7))
        #expect(moved.timestamp == 2.0)

        let kine = try KinePartTrajectoryContract(
            partID: "arm-left",
            timestamps: [0.0, 2.0],
            positions: [WorldVec3(x: 0, y: 0, z: 0), WorldVec3(x: 2, y: 0, z: 0)],
            maxSpeed: 1.5
        )
        #expect(try kine.sample(at: 1.0) == WorldVec3(x: 1, y: 0, z: 0))
        #expect(throws: BasaltError.self) {
            _ = try KinePartTrajectoryContract(
                partID: "arm-fast",
                timestamps: [0.0, 1.0],
                positions: [WorldVec3(x: 0, y: 0, z: 0), WorldVec3(x: 5, y: 0, z: 0)],
                maxSpeed: 2.0
            )
        }

        #expect(try UnifiedContinuousDiffusionContract.repeat4GramRate(tokens: [1, 2, 3]) == 0.0)
        #expect(try UnifiedContinuousDiffusionContract.repeat4GramRate(tokens: [1, 2, 3, 4, 5, 6]) == 0.0)
        let repeatedRate = try UnifiedContinuousDiffusionContract.repeat4GramRate(tokens: [1, 2, 3, 4, 1, 2, 3, 4])
        #expect(abs(repeatedRate - 0.2) <= 1e-12)
        let ucd = try UnifiedContinuousDiffusionContract(stepCount: 4, maxRepeat4GramRate: 0.05)
        #expect(try !ucd.checkAntiCollapse(tokens: [1, 2, 3, 4, 1, 2, 3, 4]))
        let finalState = try ucd.integrateEulerCPU(initialState: [1.0, -2.0], constantVelocity: [2.0, 4.0], tStart: 0.0, tEnd: 1.0)
        #expect(abs(finalState[0] - 3.0) <= 1e-12)
        #expect(abs(finalState[1] - 2.0) <= 1e-12)
    }
}

@Suite("Frontier 2027 M8 MemoryRoPE and 4D MLX Tests", .serialized)
struct Frontier2027M8MemoryRoPEAnd4DMLXTests {
    @Test("MemoryRoPEMLX sinCos and 2D specialization match SAM3Axial2DRoPE within 1e-5")
    func matchesSAM3Axial2DRoPE() throws {
        let headDim = 16
        let height = 3
        let width = 4
        let cfg = try MemoryRoPEConfig(temporalDim: 0, rayDim: 0, spatialDim: headDim, ropeTheta: 10_000.0)
        let positions = try MemoryRoPEPosition.grid2D(height: height, width: width)
        let (mCos, mSin) = try MemoryRoPEMLX.sinCos(positions: positions, config: cfg)
        let (sCos, sSin) = SAM3Axial2DRoPE(headDim: headDim, ropeTheta: 10_000.0).sinCos(height: height, width: width)
        eval(mCos, mSin, sCos, sSin)
        #expect(mCos.dtype == .float32)
        #expect(maxAbsDiff(mCos.asArray(Float.self), sCos.asArray(Float.self)) <= 1e-5)
        #expect(maxAbsDiff(mSin.asArray(Float.self), sSin.asArray(Float.self)) <= 1e-5)

        let xData = makeDeterministicTensor(shape: [1, 2, height * width, headDim], scale: 1.0)
        let xArr = MLXArray(xData, [1, 2, height * width, headDim])
        let mOut = try MemoryRoPEMLX.apply(xArr, cos: mCos, sin: mSin)
        let sOut = SAM3Axial2DRoPE.apply(xArr, cos: sCos, sin: sSin)
        eval(mOut, sOut)
        #expect(maxAbsDiff(mOut.asArray(Float.self), sOut.asArray(Float.self)) <= 1e-5)
    }

    @Test("MemoryRoPEMLX matches CPU reference across FP32, FP16, and BF16 while preserving dtype", arguments: [
        (DType.float32, Float(1e-5)),
        (DType.float16, Float(3e-3)),
        (DType.bfloat16, Float(3e-2))
    ])
    func mlxMatchesCPUAcrossDTypes(dtype: DType, tolerance: Float) throws {
        let cfg = try MemoryRoPEConfig(temporalDim: 4, rayDim: 6, spatialDim: 6)
        let ray = try CameraRayPose(origin: WorldVec3(x: 0, y: 1, z: -2), direction: WorldVec3(x: 1, y: 1, z: 0))
        let positions = try MemoryRoPEPosition.grid2D(height: 2, width: 2, temporal: 1.25, ray: ray)
        let hostSinCos = try MemoryRoPECore.computeSinCos(positions: positions, config: cfg)
        let (mlxCos, mlxSin) = try MemoryRoPEMLX.sinCos(positions: positions, config: cfg)

        let shape = [1, 2, 4, cfg.headDim]
        let rawInput = MLXArray(makeDeterministicTensor(shape: shape, scale: 1.0), shape).asType(dtype)
        eval(rawInput)
        let hostInput = rawInput.asType(.float32).asArray(Float.self)
        let cpuOut = try MemoryRoPECore.applyCPU(tensor: hostInput, shape: shape, sinCos: hostSinCos)
        let mlxOut = try MemoryRoPEMLX.apply(rawInput, cos: mlxCos, sin: mlxSin)
        eval(mlxOut)

        #expect(mlxOut.dtype == dtype)
        #expect(maxAbsDiff(mlxOut.asType(.float32).asArray(Float.self), cpuOut) <= tolerance)
    }

    @Test("MemoryRoPEMLX excludeTrailing is bit-exact and memoryCrossAttention preserves dtype")
    func excludeTrailingAndCrossAttention() throws {
        let cfg = try MemoryRoPEConfig(temporalDim: 0, rayDim: 0, spatialDim: 8)
        let qPos = try MemoryRoPEPosition.grid2D(height: 1, width: 2)
        let kPos = try MemoryRoPEPosition.grid2D(height: 1, width: 3)
        let qSC = try MemoryRoPEMLX.sinCos(positions: qPos, config: cfg)
        let kSC = try MemoryRoPEMLX.sinCos(positions: kPos, config: cfg)

        let kData = makeDeterministicTensor(shape: [1, 2, 5, 8], scale: 1.0)
        let kArr = MLXArray(kData, [1, 2, 5, 8]).asType(.float16)
        eval(kArr)
        let kBefore = kArr.asType(.float32).asArray(Float.self)
        let kRot = try MemoryRoPEMLX.apply(kArr, cos: kSC.cos, sin: kSC.sin, excludeTrailing: 2)
        eval(kRot)
        let kAfter = kRot.asType(.float32).asArray(Float.self)
        #expect(kRot.dtype == .float16)
        for h in 0 ..< 2 {
            for s in 3 ..< 5 {
                let base = (h * 5 + s) * 8
                for d in 0 ..< 8 {
                    #expect(kAfter[base + d].bitPattern == kBefore[base + d].bitPattern)
                }
            }
        }

        let qArr = MLXArray(makeDeterministicTensor(shape: [1, 2, 2, 8], scale: 0.7), [1, 2, 2, 8]).asType(.bfloat16)
        let kBF = kArr.asType(.bfloat16)
        let vBF = MLXArray(makeDeterministicTensor(shape: [1, 2, 5, 8], scale: 0.4), [1, 2, 5, 8]).asType(.bfloat16)
        let attn = try MemoryRoPEMLX.memoryCrossAttention(
            query: qArr,
            key: kBF,
            value: vBF,
            queryRope: MemoryRoPEPair(cos: qSC.cos, sin: qSC.sin),
            keyRope: MemoryRoPEPair(cos: kSC.cos, sin: kSC.sin, excludeTrailingKeys: 2)
        )
        eval(attn)
        #expect(attn.dtype == .bfloat16)
        #expect(attn.shape == [1, 2, 2, 8])
        let allFinite = attn.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
        #expect(allFinite)
    }

    @Test("GaussianTransport4DMLX and UnifiedContinuousDiffusionMLX match CPU contracts within 1e-5")
    func transportAndEulerParity() throws {
        let positions = [WorldVec3(x: 1, y: -2, z: 3), WorldVec3(x: 0.5, y: 1.5, z: -0.5)]
        let velocities = [WorldVec3(x: -1, y: 2, z: 0.5), WorldVec3(x: 3, y: -1, z: 1.25)]
        let state = try PixWorld4DGaussianState(
            positions: positions,
            velocities: velocities,
            scales: Array(repeating: WorldVec3(x: 0.1, y: 0.1, z: 0.1), count: 2),
            opacities: [0.5, 0.9]
        )
        let cpuMoved = try state.transportedCPU(deltaTime: 0.75)
        let posArr = MLXArray(positions.flatMap { [Float($0.x), Float($0.y), Float($0.z)] }, [2, 3])
        let velArr = MLXArray(velocities.flatMap { [Float($0.x), Float($0.y), Float($0.z)] }, [2, 3])
        let mlxMoved = try GaussianTransport4DMLX.transport(positions: posArr, velocities: velArr, deltaTime: 0.75)
        eval(mlxMoved)
        let expectedMoved = cpuMoved.positions.flatMap { [Float($0.x), Float($0.y), Float($0.z)] }
        #expect(maxAbsDiff(mlxMoved.asArray(Float.self), expectedMoved) <= 1e-5)

        let s0: [Double] = [0.25, -1.5, 2.0, 0.75]
        let v0: [Double] = [1.0, 0.5, -3.0, 2.0]
        let cpuEuler = try UnifiedContinuousDiffusionContract.continuousEulerStep(state: s0, velocity: v0, dt: 0.125)
        let mlxEuler = try UnifiedContinuousDiffusionMLX.eulerStep(
            state: MLXArray(s0.map(Float.init), [1, 4]),
            velocity: MLXArray(v0.map(Float.init), [1, 4]),
            dt: 0.125
        )
        eval(mlxEuler)
        #expect(maxAbsDiff(mlxEuler.asArray(Float.self), cpuEuler.map(Float.init)) <= 1e-5)
        let big = MLXArray([Float(60_000.0)], [1, 1]).asType(.float16)
        #expect(throws: BasaltError.self) { _ = try UnifiedContinuousDiffusionMLX.eulerStep(state: big, velocity: big, dt: 1.0) }
        let big3 = MLXArray([Float(60_000.0), 0.0, 0.0], [1, 3]).asType(.float16)
        #expect(throws: BasaltError.self) { _ = try GaussianTransport4DMLX.transport(positions: big3, velocities: big3, deltaTime: 1.0) }
        let rotBig = MLXArray([Float(50_000.0), 50_000.0, 50_000.0, 50_000.0], [1, 1, 1, 4]).asType(.float16)
        let c = MLXArray([Float(1.0), 1.0, 1.0, 1.0], [1, 4])
        let s = MLXArray([Float(1.0), 1.0, 1.0, 1.0], [1, 4])
        #expect(throws: BasaltError.self) { _ = try MemoryRoPEMLX.apply(rotBig, cos: c, sin: s) }
    }
}
