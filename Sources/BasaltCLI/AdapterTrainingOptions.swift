import ArgumentParser
import BasaltCore

extension TrainingOptimizerKind: ExpressibleByArgument {}

struct AdapterTrainingOptions: ParsableArguments {
    @Option(name: [.long, .customLong("adapter-type")], help: "Adapter method: lora, dora, qalora, adalora, phm, oft or moe-lora")
    var adapterMethod: String?

    @Option(name: .customLong("qalora-group-size"), help: "QA-LoRA column grouping size L: 32, 64 (default), or 128")
    var qaLoRAGroupSize: Int = 64

    @Option(name: .long, help: "OFT diagonal block size (default 16; must divide adapted input feature dimensions)")
    var oftBlockSize: Int = 16

    @Option(name: .long, help: "OFT orthogonal parameterization: cayley or matrixExp")
    var oftParameterization: String = OrthogonalParameterization.cayley.rawValue

    @Flag(name: .long, help: "Share one orthogonal block across all blocks within each adapted projection")
    var oftBlockShared = false

    @Option(name: .long, help: "PHM hypercomplex algebra dimension (default 8)")
    var phmDim: Int = 8

    @Flag(name: .long, help: "Give each adapted PHM projection an independent hypercomplex basis instead of sharing")
    var phmIndependentBasis = false

    @Option(name: .customLong("lora-alpha"), help: "LoRA/DoRA scaling alpha (scale = alpha / r, or alpha / sqrt(r) with --rslora)")
    var loraAlpha: Float?

    @Flag(name: .customLong("rslora"), help: "Use rank-stabilized LoRA scaling alpha / sqrt(r)")
    var rslora = false

    var hasImpliedQALoRA: Bool {
        qaLoRAGroupSize != 64
    }

    var hasImpliedOFT: Bool {
        oftBlockShared || oftBlockSize != 16 || oftParameterization != OrthogonalParameterization.cayley.rawValue
    }

    var hasImpliedPHM: Bool {
        phmIndependentBasis || phmDim != 8
    }

    var hasImpliedLoRA: Bool {
        loraAlpha != nil || rslora
    }

    func validate() throws {
        if let loraAlpha {
            do {
                try AdapterScalePolicy(loraAlpha: loraAlpha, useRSLoRA: rslora).validate(prefix: "adapter")
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }
        if hasImpliedLoRA, let adapterMethod, ["phm", "oft"].contains(adapterMethod) {
            throw ValidationError("--lora-alpha and --rslora apply to lora, dora, adalora or moe-lora only")
        }
        if hasImpliedLoRA, adapterMethod == nil, hasImpliedOFT || hasImpliedPHM {
            throw ValidationError("--lora-alpha and --rslora cannot be combined with PHM or OFT options")
        }
    }

    func resolvedLoRAScale(rank: Int) throws -> Float {
        do {
            return try AdapterScalePolicy.resolveScale(
                rank: rank,
                loraAlpha: loraAlpha,
                useRSLoRA: rslora,
                prefix: "adapter"
            )
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func resolveMethod(
        fallbackRank: Int,
        adaLoRATargetRank: Int? = nil,
        moeOptions: MoELoRATrainingOptions? = nil
    ) throws -> AdapterMethod? {
        try validate()
        try moeOptions?.validate(adapterMethod: adapterMethod)
        let impliedMoE = moeOptions?.hasImpliedMoE == true
        if impliedMoE, adapterMethod == nil, hasImpliedOFT || hasImpliedPHM {
            throw ValidationError("MoE-LoRA options cannot be combined with PHM or OFT options")
        }
        if let adaLoRATargetRank {
            if let adapterMethod, adapterMethod != "lora", adapterMethod != "adalora" {
                throw ValidationError("--adalora-target-rank requires lora or adalora adapter method")
            }
            if adapterMethod == nil, hasImpliedOFT || hasImpliedPHM || hasImpliedQALoRA || impliedMoE {
                throw ValidationError("--adalora-target-rank cannot be combined with QA-LoRA, PHM, OFT or MoE-LoRA options")
            }
            let scale = try resolvedLoRAScale(rank: fallbackRank)
            let method = AdapterMethod.adalora(initRank: fallbackRank, targetAverageRank: adaLoRATargetRank, scale: scale)
            try validate(method)
            return method
        }
        let inferred = impliedMoE ? "moe-lora" : (hasImpliedOFT ? "oft" : (hasImpliedPHM ? "phm" : (hasImpliedQALoRA ? "qalora" : (hasImpliedLoRA ? "lora" : nil))))
        guard let raw = adapterMethod ?? inferred else {
            return nil
        }
        return try buildMethod(raw: raw, fallbackRank: fallbackRank, moeOptions: moeOptions)
    }

    private func buildMethod(
        raw: String,
        fallbackRank: Int,
        moeOptions: MoELoRATrainingOptions?
    ) throws -> AdapterMethod {
        let method: AdapterMethod
        switch raw {
        case "lora":
            method = .lora(rank: fallbackRank, scale: try resolvedLoRAScale(rank: fallbackRank))
        case "dora":
            method = .dora(rank: fallbackRank, scale: try resolvedLoRAScale(rank: fallbackRank))
        case "qalora":
            method = .qalora(rank: fallbackRank, groupSize: qaLoRAGroupSize, scale: try resolvedLoRAScale(rank: fallbackRank))
        case "adalora":
            method = .adalora(initRank: fallbackRank, targetAverageRank: max(1, fallbackRank / 2), scale: try resolvedLoRAScale(rank: fallbackRank))
        case "phm":
            method = .phm(hypercomplexDim: phmDim, factorRank: fallbackRank, sharedBasis: !phmIndependentBasis)
        case "oft":
            guard let param = OrthogonalParameterization(rawValue: oftParameterization) else {
                throw ValidationError("--oft-parameterization must be cayley or matrixExp")
            }
            method = .oft(blockSize: oftBlockSize, parameterization: param, blockShared: oftBlockShared)
        case "moe-lora", "moe_lora":
            let scale = try resolvedLoRAScale(rank: fallbackRank)
            let config = try (moeOptions ?? MoELoRATrainingOptions()).buildConfig(rank: fallbackRank, scale: scale)
            method = .moeLoRA(config)
        default:
            throw ValidationError("--adapter-method must be lora, dora, qalora, adalora, phm, oft or moe-lora")
        }
        try validate(method)
        return method
    }

    private func validate(_ method: AdapterMethod) throws {
        do {
            try method.validate(prefix: "adapter")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }
}
