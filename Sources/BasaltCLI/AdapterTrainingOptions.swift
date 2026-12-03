import ArgumentParser
import BasaltCore

extension TrainingOptimizerKind: ExpressibleByArgument {}

struct AdapterTrainingOptions: ParsableArguments {
    @Option(name: [.long, .customLong("adapter-type")], help: "Adapter method: lora, dora, adalora, phm or oft")
    var adapterMethod: String?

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

    var hasImpliedOFT: Bool {
        oftBlockShared || oftBlockSize != 16 || oftParameterization != OrthogonalParameterization.cayley.rawValue
    }

    var hasImpliedPHM: Bool {
        phmIndependentBasis || phmDim != 8
    }

    func resolveMethod(fallbackRank: Int, adaLoRATargetRank: Int? = nil) throws -> AdapterMethod? {
        if let adaLoRATargetRank {
            if let adapterMethod, adapterMethod != "lora", adapterMethod != "adalora" {
                throw ValidationError("--adalora-target-rank requires lora or adalora adapter method")
            }
            if adapterMethod == nil, hasImpliedOFT || hasImpliedPHM {
                throw ValidationError("--adalora-target-rank cannot be combined with PHM or OFT options")
            }
            let method = AdapterMethod.adalora(initRank: fallbackRank, targetAverageRank: adaLoRATargetRank, scale: 10.0)
            try validate(method)
            return method
        }
        guard let raw = adapterMethod ?? (hasImpliedOFT ? "oft" : (hasImpliedPHM ? "phm" : nil)) else {
            return nil
        }
        switch raw {
        case "lora":
            let method = AdapterMethod.lora(rank: fallbackRank, scale: 10.0)
            try validate(method)
            return method
        case "dora":
            let method = AdapterMethod.dora(rank: fallbackRank, scale: 10.0)
            try validate(method)
            return method
        case "adalora":
            let method = AdapterMethod.adalora(initRank: fallbackRank, targetAverageRank: max(1, fallbackRank / 2), scale: 10.0)
            try validate(method)
            return method
        case "phm":
            let method = AdapterMethod.phm(
                hypercomplexDim: phmDim,
                factorRank: fallbackRank,
                sharedBasis: !phmIndependentBasis
            )
            try validate(method)
            return method
        case "oft":
            guard let param = OrthogonalParameterization(rawValue: oftParameterization) else {
                throw ValidationError("--oft-parameterization must be cayley or matrixExp")
            }
            let method = AdapterMethod.oft(
                blockSize: oftBlockSize,
                parameterization: param,
                blockShared: oftBlockShared
            )
            try validate(method)
            return method
        default:
            throw ValidationError("--adapter-method must be lora, dora, adalora, phm or oft")
        }
    }

    private func validate(_ method: AdapterMethod) throws {
        do {
            try method.validate(prefix: "adapter")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }
}
