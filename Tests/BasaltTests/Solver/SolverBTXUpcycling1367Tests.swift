import BasaltCore
import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXNN
import Testing

@Suite("TS-LAJEPA-MoE-v4 BTX DoRA-to-Expert Upcycling & Manifest Contracts (#1367)", TrainingScratch())
struct SolverBTXUpcycling1367Tests {
    static func tinyConfig(condLayers: Int = 2, expertCount: Int = 14) -> TSV4DualRouterConfig {
        var cfg = TSV4DualRouterConfig(
            latentDimensions: 32,
            operatorDimensions: 16,
            attentionHeads: 4,
            condLayers: condLayers,
            goalLayers: 1,
            moeIntermediateSize: 48
        )
        cfg.numRoutedExperts = expertCount
        cfg.routerLoadBias = [Float](repeating: 0, count: expertCount)
        return cfg
    }

    static func allSevenSpecs() -> [SolverBTXAdapterSpec] {
        let ranks = [4, 8, 16, 8, 4, 8, 16]
        let alphas: [Float] = [8, 16, 24, 12, 6, 16, 32]
        let useDoRA = [true, true, true, false, true, true, false]
        let useRsLoRA = [false, true, false, false, true, false, true]
        return SolverBTXDomain.allCases.enumerated().map { idx, domain in
            SolverBTXAdapterSpec(
                domain: domain,
                adapterName: "adapter_\(domain.rawValue)",
                rank: ranks[idx],
                alpha: alphas[idx],
                useDoRA: useDoRA[idx],
                useRsLoRA: useRsLoRA[idx]
            )
        }
    }

    static func makeBaseExpert(hidden: Int, inter: Int, seed: UInt64) -> SolverBTXBaseExpertWeights {
        let scale = Float(0.15)
        let gate = MLXRandom.normal([inter, hidden], dtype: .float32, key: MLXRandom.key(seed)) * scale
        let up = MLXRandom.normal([inter, hidden], dtype: .float32, key: MLXRandom.key(seed &+ 1)) * scale
        let down = MLXRandom.normal([hidden, inter], dtype: .float32, key: MLXRandom.key(seed &+ 2)) * scale
        eval(gate, up, down)
        return SolverBTXBaseExpertWeights(gateWeight: gate, upWeight: up, downWeight: down)
    }

    static func makeProjection(out: Int, inDim: Int, spec: SolverBTXAdapterSpec, seed: UInt64) -> SolverBTXProjectionDoRA {
        let loraA = MLXRandom.normal([spec.rank, inDim], dtype: .float32, key: MLXRandom.key(seed)) * Float(0.08)
        let loraB = MLXRandom.normal([out, spec.rank], dtype: .float32, key: MLXRandom.key(seed &+ 1)) * Float(0.08)
        let mag: MLXArray? = spec.useDoRA
            ? (MLX.abs(MLXRandom.normal([out], dtype: .float32, key: MLXRandom.key(seed &+ 2))) * Float(0.5) + Float(0.2))
            : nil
        if let mag { eval(loraA, loraB, mag) } else { eval(loraA, loraB) }
        return SolverBTXProjectionDoRA(loraA: loraA, loraB: loraB, doraMagnitude: mag)
    }

    static func makeAdapter(hidden: Int, inter: Int, spec: SolverBTXAdapterSpec, seed: UInt64) -> SolverBTXExpertDoRAAdapter {
        SolverBTXExpertDoRAAdapter(
            spec: spec,
            gate: makeProjection(out: inter, inDim: hidden, spec: spec, seed: seed),
            up: makeProjection(out: inter, inDim: hidden, spec: spec, seed: seed &+ 10),
            down: makeProjection(out: hidden, inDim: inter, spec: spec, seed: seed &+ 20)
        )
    }

    static func referenceProjection(x: MLXArray, base: MLXArray, proj: SolverBTXProjectionDoRA, spec: SolverBTXAdapterSpec) -> MLXArray {
        let xf = x.asType(.float32)
        let bf = base.asType(.float32)
        if spec.useDoRA, let mag = proj.doraMagnitude {
            let delta = matmul(proj.loraB.asType(.float32), proj.loraA.asType(.float32)) * MLXArray(spec.scale)
            let combined = bf + delta
            let norms = MLX.sqrt(MLX.maximum(MLX.sum(combined * combined, axis: 1, keepDims: true), MLXArray(Float(1e-16))))
            let directed = (combined / norms) * mag.asType(.float32).expandedDimensions(axis: 1)
            return matmul(xf, directed.swappedAxes(-1, -2))
        }
        let baseOut = matmul(xf, bf.swappedAxes(-1, -2))
        let adapterOut = matmul(matmul(xf, proj.loraA.asType(.float32).swappedAxes(-1, -2)), proj.loraB.asType(.float32).swappedAxes(-1, -2))
        return baseOut + adapterOut * MLXArray(spec.scale)
    }

    static func referenceExpertForward(x: MLXArray, base: SolverBTXBaseExpertWeights, adapter: SolverBTXExpertDoRAAdapter) -> MLXArray {
        let gate = referenceProjection(x: x, base: base.gateWeight, proj: adapter.gate, spec: adapter.spec)
        let up = referenceProjection(x: x, base: base.upWeight, proj: adapter.up, spec: adapter.spec)
        let mid = silu(gate) * up
        return referenceProjection(x: mid, base: base.downWeight, proj: adapter.down, spec: adapter.spec)
    }

    static func makeAdaptersBySlot(plan: SolverBTXUpcyclingPlan, hidden: Int, inter: Int, seedBase: UInt64) -> [Int: SolverBTXExpertDoRAAdapter] {
        var map: [Int: SolverBTXExpertDoRAAdapter] = [:]
        for assignment in plan.slotAssignments {
            let s = seedBase &+ UInt64(assignment.domain.macroFamily.index * 1000 + assignment.slotIndex * 31)
            map[assignment.slotIndex] = makeAdapter(hidden: hidden, inter: inter, spec: assignment.adapter, seed: s)
        }
        return map
    }

    @Test("Default BTX planner maps all 7 domains into 14 unique slots with empty externalAdapters and JSON round-trip")
    func defaultPlannerAllSevenDomainsAndRoundTrip() throws {
        let cfg = Self.tinyConfig(condLayers: 2, expertCount: 14)
        let dims = SolverBTXRouterDims(config: cfg)
        let plan = try SolverBTXUpcyclingPlanner.planDefault(routerDims: dims, adapters: Self.allSevenSpecs())
        #expect(plan.baseModelId == "TS-20")
        #expect(plan.externalAdapters.isEmpty)
        #expect(plan.slotAssignments.count == 14)
        #expect(Set(plan.slotAssignments.map(\.slotIndex)) == Set(0 ..< 14))
        #expect(Set(plan.slotAssignments.map(\.domain)) == Set(SolverBTXDomain.allCases))
        for domain in SolverBTXDomain.allCases {
            let assigned = plan.slotAssignments.filter { $0.domain == domain }
            #expect(assigned.count == 2)
            #expect(assigned.allSatisfy { $0.macroFamily == domain.macroFamily && $0.headFamily == domain.headFamily })
        }
        let manifest = try SolverBTXUpcyclingPlanner.buildManifest(plan: plan, tensorCount: 42)
        #expect(!manifest.requiresExternalAdapters && manifest.externalAdapters.isEmpty)
        #expect(manifest.layerPrefixes == ["blocks.0.moe", "blocks.1.moe"])
        let encoded = try JSONEncoder().encode(manifest)
        let decoded = try JSONDecoder().decode(SolverBTXUpcyclingManifest.self, from: encoded)
        #expect(decoded == manifest)
        try SolverBTXUpcyclingPlanner.validateManifest(decoded)
    }

    @Test("Folded BTX stacked expert forward pass matches base + DoRA/LoRA reference within 1e-4 for every domain")
    func perDomainForwardNumericalParity() throws {
        let cfg = Self.tinyConfig(condLayers: 1, expertCount: 7)
        let dims = SolverBTXRouterDims(config: cfg)
        let plan = try SolverBTXUpcyclingPlanner.planDefault(routerDims: dims, adapters: Self.allSevenSpecs())
        let base = Self.makeBaseExpert(hidden: cfg.latentDimensions, inter: cfg.moeIntermediateSize, seed: 100)
        let adaptersBySlot = Self.makeAdaptersBySlot(plan: plan, hidden: cfg.latentDimensions, inter: cfg.moeIntermediateSize, seedBase: 200)
        let folded = try SolverBTXUpcycler.foldAndPackLayer(layerIndex: 0, plan: plan, base: base, adaptersBySlot: adaptersBySlot)

        let gateStacked = try #require(folded.tensors["blocks.0.moe.switch_mlp.gate_proj.weight"])
        let upStacked = try #require(folded.tensors["blocks.0.moe.switch_mlp.up_proj.weight"])
        let downStacked = try #require(folded.tensors["blocks.0.moe.switch_mlp.down_proj.weight"])
        #expect(gateStacked.shape == [7, cfg.moeIntermediateSize, cfg.latentDimensions])
        #expect(upStacked.shape == [7, cfg.moeIntermediateSize, cfg.latentDimensions])
        #expect(downStacked.shape == [7, cfg.latentDimensions, cfg.moeIntermediateSize])

        let model = SolverDualRouterV4Model(config: cfg, seed: 3)
        try folded.install(into: model)
        let x = MLXRandom.normal([4, cfg.latentDimensions], dtype: .float32, key: MLXRandom.key(777))
        let onesWeight = MLXArray.ones([4, 1], dtype: .float32)
        for assignment in plan.slotAssignments {
            let slot = assignment.slotIndex
            let idx = MLXArray([Int32](repeating: Int32(slot), count: 4)).reshaped(4, 1)
            let foldedOut = model.blocks[0].moe.switchMLP(x, indices: idx, weights: onesWeight)
            let adapter = try #require(adaptersBySlot[slot])
            let refOut = Self.referenceExpertForward(x: x, base: base, adapter: adapter)
            eval(foldedOut, refOut)
            let diff = MLX.max(MLX.abs(foldedOut - refOut)).item(Float.self)
            #expect(diff < 1e-4, "domain \(assignment.domain.rawValue) slot \(slot) diff \(diff)")
        }

        let chessSlot = try #require(plan.slotAssignments.first { $0.domain == .chess })
        let chessAdapter = try #require(adaptersBySlot[chessSlot.slotIndex])
        let baseLinear = Linear(cfg.latentDimensions, cfg.moeIntermediateSize, bias: false)
        baseLinear.update(parameters: ModuleParameters.unflattened([("weight", base.gateWeight)]))
        let doraLayer = SolverLoRADoRALinear(base: baseLinear, variant: .dora, rank: chessAdapter.spec.rank, alpha: chessAdapter.spec.alpha, useRsLoRA: chessAdapter.spec.useRsLoRA)
        doraLayer.update(parameters: ModuleParameters.unflattened([
            ("lora_a.weight", chessAdapter.gate.loraA),
            ("lora_b.weight", chessAdapter.gate.loraB),
            ("dora_m", try #require(chessAdapter.gate.doraMagnitude)),
        ]))
        let foldedGate = try SolverBTXUpcycler.foldLinearProjection(base: base.gateWeight, projection: chessAdapter.gate, spec: chessAdapter.spec, label: "chess.gate")
        let doraOut = doraLayer(x)
        let foldedGateOut = matmul(x, foldedGate.swappedAxes(-1, -2))
        eval(doraOut, foldedGateOut)
        #expect(MLX.max(MLX.abs(doraOut - foldedGateOut)).item(Float.self) < 1e-4)
    }
}

extension SolverBTXUpcycling1367Tests {
    @Test("Zero-row and tiny-row DoRA magnitude folding stays strictly finite with zero NaN or Inf")
    func zeroRowDoRAMagnitudeSafety() throws {
        let baseRows: [Float] = [
            0, 0, 0, 0,
            1e-12, -1e-12, 0, 0,
            0.5, -0.5, 0.25, -0.25,
            1.0, 2.0, -1.0, 0.5,
        ]
        let base = MLXArray(baseRows).reshaped(4, 4)
        let loraA = MLXArray([Float](repeating: 0.2, count: 8)).reshaped(2, 4)
        var loraBVals = [Float](repeating: 0, count: 8)
        loraBVals[4] = 0.5
        loraBVals[6] = -0.3
        let loraB = MLXArray(loraBVals).reshaped(4, 2)
        let mag = MLXArray([Float(1.5), 2.0, 0.75, 1.25])
        let spec = SolverBTXAdapterSpec(domain: .rubik, adapterName: "rubik_zero", rank: 2, alpha: 4.0, useDoRA: true)
        let proj = SolverBTXProjectionDoRA(loraA: loraA, loraB: loraB, doraMagnitude: mag)
        let folded = try SolverBTXUpcycler.foldLinearProjection(base: base, projection: proj, spec: spec, label: "zero_row")
        eval(folded)
        let vals = folded.asArray(Float.self)
        #expect(vals.count == 16)
        #expect(vals.allSatisfy { $0.isFinite })
        #expect(vals[0 ..< 4].allSatisfy { $0 == 0 })
        let row2Norm = sqrt(vals[8 ..< 12].reduce(Float(0)) { $0 + $1 * $1 })
        #expect(abs(row2Norm - 0.75) < 1e-4)

        let badNaN = MLXArray([Float.nan, 0, 0, 0, 0, 0, 0, 0]).reshaped(2, 4)
        #expect(throws: SolverBTXUpcyclingError.self) {
            try SolverBTXUpcycler.foldLinearProjection(
                base: base, projection: SolverBTXProjectionDoRA(loraA: badNaN, loraB: loraB, doraMagnitude: mag), spec: spec, label: "nan"
            )
        }
        #expect(throws: SolverBTXUpcyclingError.missingDoRAMagnitude("miss.dora_m")) {
            try SolverBTXUpcycler.foldLinearProjection(
                base: base, projection: SolverBTXProjectionDoRA(loraA: loraA, loraB: loraB, doraMagnitude: nil), spec: spec, label: "miss"
            )
        }
        let intBase = MLXArray([Int32](repeating: 1, count: 16)).reshaped(4, 4)
        #expect(throws: SolverBTXUpcyclingError.unsupportedDType(tensor: "dtype.base", dtype: "int32")) {
            try SolverBTXUpcycler.foldLinearProjection(base: intBase, projection: proj, spec: spec, label: "dtype")
        }
        let badMagShape = MLXArray([Float(1), 2, 3, 4]).reshaped(4, 1)
        #expect(throws: SolverBTXUpcyclingError.shapeMismatch(tensor: "mrank.dora_m", expected: [4], actual: [4, 1])) {
            try SolverBTXUpcycler.foldLinearProjection(
                base: base, projection: SolverBTXProjectionDoRA(loraA: loraA, loraB: loraB, doraMagnitude: badMagShape), spec: spec, label: "mrank"
            )
        }
    }

    @Test("Zero cross-domain head and expert interference under upcycled v4 routing and monolithic safetensors save/load")
    func zeroCrossDomainInterferenceAndMonolithicRoundTrip() throws {
        let cfg = Self.tinyConfig(condLayers: 2, expertCount: 14)
        let plan = try SolverBTXUpcyclingPlanner.planDefault(routerDims: SolverBTXRouterDims(config: cfg), adapters: Self.allSevenSpecs())
        let model = SolverDualRouterV4Model(config: cfg, seed: 55)
        let bases = [
            Self.makeBaseExpert(hidden: cfg.latentDimensions, inter: cfg.moeIntermediateSize, seed: 10),
            Self.makeBaseExpert(hidden: cfg.latentDimensions, inter: cfg.moeIntermediateSize, seed: 20),
        ]
        let adaptersByLayer = [
            Self.makeAdaptersBySlot(plan: plan, hidden: cfg.latentDimensions, inter: cfg.moeIntermediateSize, seedBase: 300),
            Self.makeAdaptersBySlot(plan: plan, hidden: cfg.latentDimensions, inter: cfg.moeIntermediateSize, seedBase: 900),
        ]
        let checkpoint = try SolverBTXUpcycler.upcycle(
            plan: plan, model: model, baseExpertsByLayer: bases, adaptersByLayer: adaptersByLayer
        )
        #expect(checkpoint.btxManifest.externalAdapters.isEmpty)
        #expect(!checkpoint.btxManifest.requiresExternalAdapters)
        #expect(!checkpoint.tsv4Manifest.requiresExternalAdapters)
        try checkpoint.tsv4Manifest.validate()

        let stochasticSlot = try #require(plan.slotAssignments.first { $0.domain == .backgammon }).slotIndex
        let tacticalSlot = try #require(plan.slotAssignments.first { $0.domain == .chess }).slotIndex
        let x = MLXRandom.normal([3, cfg.latentDimensions], dtype: .float32, key: MLXRandom.key(42))
        let tacIdx = MLXArray([Int32](repeating: Int32(tacticalSlot), count: 3)).reshaped(3, 1)
        let wOne = MLXArray.ones([3, 1], dtype: .float32)
        let tacBefore = model.blocks[0].moe.switchMLP(x, indices: tacIdx, weights: wOne)
        eval(tacBefore)

        var mutatedAdapters = adaptersByLayer[0]
        mutatedAdapters[stochasticSlot] = Self.makeAdapter(
            hidden: cfg.latentDimensions, inter: cfg.moeIntermediateSize, spec: try #require(mutatedAdapters[stochasticSlot]).spec, seed: 8888
        )
        let refolded = try SolverBTXUpcycler.foldAndPackLayer(layerIndex: 0, plan: plan, base: bases[0], adaptersBySlot: mutatedAdapters)
        try refolded.install(into: model)
        let tacAfter = model.blocks[0].moe.switchMLP(x, indices: tacIdx, weights: wOne)
        eval(tacAfter)
        #expect(MLX.max(MLX.abs(tacBefore - tacAfter)).item(Float.self) == 0)

        let pooled = MLXRandom.normal([2, cfg.latentDimensions], dtype: .float32, key: MLXRandom.key(19))
        let v0 = tanh(model.valueHead(pooled).asType(.float32).squeezed(axis: -1))
        let (_, eq0) = SolverDualRouterV4Model.decodeCubelessEquity5(model.cubelessEquityHead(pooled).asType(.float32))
        let effPolicy0 = MLXArray(Float(1)) * v0 + MLXArray(Float(0)) * eq0
        let effEq0 = MLXArray(Float(0)) * v0 + MLXArray(Float(1)) * eq0
        let origEqW = stopGradient(model.cubelessEquityHead.weight)
        model.cubelessEquityHead.update(parameters: ModuleParameters.unflattened([("weight", origEqW * MLXArray(Float(7.0)))]))
        let (_, eq1) = SolverDualRouterV4Model.decodeCubelessEquity5(model.cubelessEquityHead(pooled).asType(.float32))
        let effPolicy1 = MLXArray(Float(1)) * v0 + MLXArray(Float(0)) * eq1
        let origValW = stopGradient(model.valueHead.weight)
        model.valueHead.update(parameters: ModuleParameters.unflattened([("weight", origValW * MLXArray(Float(5.0)))]))
        let v1 = tanh(model.valueHead(pooled).asType(.float32).squeezed(axis: -1))
        let effEq1 = MLXArray(Float(0)) * v1 + MLXArray(Float(1)) * eq1
        eval(effPolicy0, effPolicy1, effEq0, eq1, effEq1, v0, v1)
        #expect(MLX.max(MLX.abs(effPolicy0 - effPolicy1)).item(Float.self) == 0)
        #expect(MLX.max(MLX.abs(effEq1 - eq1)).item(Float.self) == 0)
        #expect(MLX.max(MLX.abs(effEq0 - eq1)).item(Float.self) > 1e-4)
        #expect(throws: SolverBTXUpcyclingError.adapterSpecMismatch(slot: 0)) {
            var badMap = adaptersByLayer[0]
            badMap.removeValue(forKey: 0)
            _ = try SolverBTXUpcycler.foldAndPackLayer(layerIndex: 0, plan: plan, base: bases[0], adaptersBySlot: badMap)
        }

        let tmpDir = try TrainingScratch.make()
        let saved = try SolverDualRouterV4Loader.save(
            model: model,
            to: tmpDir,
            familyAssignments: plan.slotAssignments.map(\.macroFamily.tsv4Family)
        )
        let shapes = try SolverDualRouterV4Loader.validateSafetensors(at: tmpDir.appending(path: saved.weightsFilename), manifest: saved)
        #expect(shapes["blocks.0.moe.switch_mlp.gate_proj.weight"] == [14, cfg.moeIntermediateSize, cfg.latentDimensions])
        let reloaded = try SolverDualRouterV4Loader.load(from: tmpDir)
        #expect(!reloaded.requiresExternalAdapters)
    }
}

extension SolverBTXUpcycling1367Tests {
    @Test("Planner rejects duplicate/out-of-range/incomplete slots, head mismatches, and invalid rank/alpha bounds")
    func plannerValidationAndConflicts() throws {
        let cfg = Self.tinyConfig(condLayers: 1, expertCount: 2)
        let dims = SolverBTXRouterDims(config: cfg)
        let chess = SolverBTXAdapterSpec(domain: .chess, adapterName: "chess_a", rank: 8, alpha: 16)
        let bg = SolverBTXAdapterSpec(domain: .backgammon, adapterName: "bg_a", rank: 8, alpha: 16)

        #expect(throws: SolverBTXUpcyclingError.duplicateSlot(0)) {
            try SolverBTXUpcyclingPlanner.plan(routerDims: dims, requests: [
                SolverBTXSlotAssignmentRequest(slotIndex: 0, domain: .chess, headFamily: .policyValue, adapter: chess),
                SolverBTXSlotAssignmentRequest(slotIndex: 0, domain: .backgammon, headFamily: .cubelessEquity5, adapter: bg),
            ])
        }
        #expect(throws: SolverBTXUpcyclingError.slotOutOfRange(2, expertCount: 2)) {
            try SolverBTXUpcyclingPlanner.plan(routerDims: dims, requests: [
                SolverBTXSlotAssignmentRequest(slotIndex: 0, domain: .chess, headFamily: .policyValue, adapter: chess),
                SolverBTXSlotAssignmentRequest(slotIndex: 2, domain: .backgammon, headFamily: .cubelessEquity5, adapter: bg),
            ])
        }
        #expect(throws: SolverBTXUpcyclingError.incompleteSlotCoverage(missing: [1])) {
            try SolverBTXUpcyclingPlanner.plan(routerDims: dims, requests: [
                SolverBTXSlotAssignmentRequest(slotIndex: 0, domain: .chess, headFamily: .policyValue, adapter: chess),
            ])
        }
        #expect(throws: SolverBTXUpcyclingError.headRoutingMismatch(domain: .chess, expected: .policyValue, actual: .cubelessEquity5)) {
            try SolverBTXUpcyclingPlanner.plan(routerDims: dims, requests: [
                SolverBTXSlotAssignmentRequest(slotIndex: 0, domain: .chess, headFamily: .cubelessEquity5, adapter: chess),
                SolverBTXSlotAssignmentRequest(slotIndex: 1, domain: .backgammon, headFamily: .cubelessEquity5, adapter: bg),
            ])
        }
        #expect(throws: SolverBTXUpcyclingError.headRoutingMismatch(domain: .backgammon, expected: .cubelessEquity5, actual: .policyValue)) {
            try SolverBTXUpcyclingPlanner.plan(routerDims: dims, requests: [
                SolverBTXSlotAssignmentRequest(slotIndex: 0, domain: .chess, headFamily: .policyValue, adapter: chess),
                SolverBTXSlotAssignmentRequest(slotIndex: 1, domain: .backgammon, headFamily: .policyValue, adapter: bg),
            ])
        }
        #expect(throws: SolverBTXUpcyclingError.adapterDomainMismatch(slot: 1, expected: .backgammon, actual: .chess)) {
            try SolverBTXUpcyclingPlanner.plan(routerDims: dims, requests: [
                SolverBTXSlotAssignmentRequest(slotIndex: 0, domain: .chess, headFamily: .policyValue, adapter: chess),
                SolverBTXSlotAssignmentRequest(slotIndex: 1, domain: .backgammon, headFamily: .cubelessEquity5, adapter: chess),
            ])
        }
        let sharedNameBG = SolverBTXAdapterSpec(domain: .backgammon, adapterName: "chess_a", rank: 8, alpha: 16)
        #expect(throws: SolverBTXUpcyclingError.duplicateAdapterName("chess_a")) {
            try SolverBTXUpcyclingPlanner.plan(routerDims: dims, requests: [
                SolverBTXSlotAssignmentRequest(slotIndex: 0, domain: .chess, headFamily: .policyValue, adapter: chess),
                SolverBTXSlotAssignmentRequest(slotIndex: 1, domain: .backgammon, headFamily: .cubelessEquity5, adapter: sharedNameBG),
            ])
        }
        for bad in [
            SolverBTXAdapterSpec(domain: .chess, adapterName: "bad_r0", rank: 0, alpha: 16),
            SolverBTXAdapterSpec(domain: .chess, adapterName: "bad_rhi", rank: 257, alpha: 16),
            SolverBTXAdapterSpec(domain: .chess, adapterName: "bad_a0", rank: 8, alpha: 0),
            SolverBTXAdapterSpec(domain: .chess, adapterName: "bad_aneg", rank: 8, alpha: -1),
            SolverBTXAdapterSpec(domain: .chess, adapterName: "bad_ahi", rank: 8, alpha: 2048),
            SolverBTXAdapterSpec(domain: .chess, adapterName: "bad_anan", rank: 8, alpha: .nan),
            SolverBTXAdapterSpec(domain: .chess, adapterName: "../evil", rank: 8, alpha: 16),
        ] {
            #expect(throws: SolverBTXUpcyclingError.self) { try bad.validate() }
        }
    }
}

extension SolverBTXUpcycling1367Tests {
    @Test("Manifest rejects non-empty externalAdapters, requiresExternalAdapters=true, missing key, and router dim drift")
    func manifestExternalAdaptersAndRouterDimConflicts() throws {
        let cfg = Self.tinyConfig(condLayers: 1, expertCount: 2)
        let dims = SolverBTXRouterDims(config: cfg)
        let chess = SolverBTXAdapterSpec(domain: .chess, adapterName: "chess_a", rank: 8, alpha: 16)
        let bg = SolverBTXAdapterSpec(domain: .backgammon, adapterName: "bg_a", rank: 8, alpha: 16)
        let plan = try SolverBTXUpcyclingPlanner.planDefault(routerDims: dims, adapters: [chess, bg])
        let valid = try SolverBTXUpcyclingPlanner.buildManifest(plan: plan, tensorCount: 10)

        let withExternal = SolverBTXUpcyclingManifest(
            identity: valid.identity, requiresExternalAdapters: false, externalAdapters: ["adapter_chess.safetensors"],
            routerDims: valid.routerDims, slotAssignments: valid.slotAssignments, layerPrefixes: valid.layerPrefixes
        )
        #expect(throws: SolverBTXUpcyclingError.externalAdaptersForbidden(["adapter_chess.safetensors"])) {
            try SolverBTXUpcyclingPlanner.validateManifest(withExternal)
        }
        let withRequires = SolverBTXUpcyclingManifest(
            identity: valid.identity, requiresExternalAdapters: true, externalAdapters: [],
            routerDims: valid.routerDims, slotAssignments: valid.slotAssignments, layerPrefixes: valid.layerPrefixes
        )
        #expect(throws: SolverBTXUpcyclingError.externalAdaptersForbidden([])) {
            try SolverBTXUpcyclingPlanner.validateManifest(withRequires)
        }
        let badSchema = SolverBTXUpcyclingManifest(
            identity: SolverBTXModelIdentity(schemaVersion: 3, weightsFilename: "../model.safetensors", tensorCount: 10),
            routerDims: valid.routerDims, slotAssignments: valid.slotAssignments, layerPrefixes: valid.layerPrefixes
        )
        #expect(throws: SolverBTXUpcyclingError.self) {
            try SolverBTXUpcyclingPlanner.validateManifest(badSchema)
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let rawJSON = String(decoding: try encoder.encode(valid), as: UTF8.self)
        let missingKeyJSON = rawJSON.replacingOccurrences(of: "\"external_adapters\":[],", with: "")
        #expect(missingKeyJSON != rawJSON)
        #expect(throws: DecodingError.self) {
            try JSONDecoder().decode(SolverBTXUpcyclingManifest.self, from: Data(missingKeyJSON.utf8))
        }

        let badEquityDims = SolverBTXRouterDims(
            macro: SolverBTXMacroRouterDims(latentDimensions: 32, hiddenDimensions: 32, cubelessEquityOutputCount: 3),
            token: dims.token, attentionHeads: 4, operatorDimensions: 16
        )
        #expect(throws: SolverBTXUpcyclingError.self) { try badEquityDims.validate() }
        let badHiddenDims = SolverBTXRouterDims(
            macro: SolverBTXMacroRouterDims(latentDimensions: 32, hiddenDimensions: 16),
            token: dims.token, attentionHeads: 4, operatorDimensions: 16
        )
        #expect(throws: SolverBTXUpcyclingError.self) { try badHiddenDims.validate() }
        let badTopK = SolverBTXRouterDims(
            macro: dims.macro,
            token: SolverBTXTokenRouterDims(latentDimensions: 32, moeIntermediateSize: 48, condLayers: 1, numSharedExperts: 2, numRoutedExperts: 2, tokenTopK: 3),
            attentionHeads: 4, operatorDimensions: 16
        )
        #expect(throws: SolverBTXUpcyclingError.self) { try badTopK.validate() }

        let hugeLayers = SolverBTXRouterDims(
            macro: dims.macro,
            token: SolverBTXTokenRouterDims(latentDimensions: 32, moeIntermediateSize: 48, condLayers: Int.max, numSharedExperts: 2, numRoutedExperts: 2, tokenTopK: 1),
            attentionHeads: 4, operatorDimensions: 16
        )
        #expect(throws: SolverBTXUpcyclingError.self) { try hugeLayers.validate() }
        #expect(!SolverBTXUpcyclingPlanner.isSafeFilename("model\0.safetensors"))
        #expect(!SolverBTXUpcyclingPlanner.isSafeFilename("bad\nname.safetensors"))

        let largeBase = MLXArray(Array(repeating: Float(1e30), count: 4), [2, 2])
        let zeroA = MLXArray.zeros([1, 2], dtype: .float32)
        let zeroB = MLXArray.zeros([2, 1], dtype: .float32)
        let unitM = MLXArray([Float(1), Float(1)], [2])
        let largeSpec = SolverBTXAdapterSpec(domain: .chess, adapterName: "chess_large", rank: 1, alpha: 1.0, useDoRA: true, useRsLoRA: false)
        let largeFold = try SolverBTXUpcycler.foldLinearProjection(
            base: largeBase,
            projection: SolverBTXProjectionDoRA(loraA: zeroA, loraB: zeroB, doraMagnitude: unitM),
            spec: largeSpec,
            label: "large"
        )
        #expect(SolverDualRouterV4Loader.isFiniteArray(largeFold))
        let largeVals = largeFold.asArray(Float.self)
        #expect(largeVals.allSatisfy { abs($0 - 0.70710677) < 1e-4 })

        let rbCfg = Self.tinyConfig(condLayers: 2, expertCount: 2)
        let rbModel = SolverDualRouterV4Model(config: rbCfg, seed: 91)
        let beforeBytes: [[(String, Data)]] = rbModel.blocks.map { block in
            block.moe.switchMLP.parameters().flattened().compactMap { key, arr in
                guard ["gate_proj.weight", "up_proj.weight", "down_proj.weight"].contains(key) else { return nil }
                eval(arr)
                return (key, arr.asData(access: .copy).data)
            }
        }
        let interShape = [rbCfg.numRoutedExperts, rbCfg.moeIntermediateSize, rbCfg.latentDimensions]
        let downShape = [rbCfg.numRoutedExperts, rbCfg.latentDimensions, rbCfg.moeIntermediateSize]
        let valid0 = SolverBTXFoldedLayerResult(
            layerIndex: 0,
            layerPrefix: "blocks.0.moe",
            tensors: [
                "blocks.0.moe.switch_mlp.gate_proj.weight": MLXArray.ones(interShape, dtype: .float32),
                "blocks.0.moe.switch_mlp.up_proj.weight": MLXArray.ones(interShape, dtype: .float32),
                "blocks.0.moe.switch_mlp.down_proj.weight": MLXArray.ones(downShape, dtype: .float32),
            ],
            experts: []
        )
        let bad1 = SolverBTXFoldedLayerResult(
            layerIndex: 1,
            layerPrefix: "blocks.1.moe",
            tensors: [
                "blocks.1.moe.switch_mlp.gate_proj.weight": MLXArray.ones([1, 1, 1], dtype: .float32),
                "blocks.1.moe.switch_mlp.up_proj.weight": MLXArray.ones(interShape, dtype: .float32),
                "blocks.1.moe.switch_mlp.down_proj.weight": MLXArray.ones(downShape, dtype: .float32),
            ],
            experts: []
        )
        #expect(throws: SolverBTXUpcyclingError.self) {
            try SolverBTXUpcycler.installLayers([valid0, bad1], into: rbModel)
        }
        for (layerIdx, block) in rbModel.blocks.enumerated() {
            let afterPairs = Dictionary(uniqueKeysWithValues: block.moe.switchMLP.parameters().flattened().compactMap { key, arr -> (String, Data)? in
                guard ["gate_proj.weight", "up_proj.weight", "down_proj.weight"].contains(key) else { return nil }
                eval(arr)
                return (key, arr.asData(access: .copy).data)
            })
            for (key, original) in beforeBytes[layerIdx] {
                #expect(afterPairs[key] == original, "layer \(layerIdx) \(key) was not restored byte-identically")
            }
        }
    }
}
