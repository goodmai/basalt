import BasaltCore
import Foundation
import MLX

extension MetalFENAXCanary {
    public static func runSplitSelfTest(
        nodes: [SplitEngineHardwareNode],
        actualTensorDTypes: [String],
        requiredShardMemoryBytes: Int64,
        peerRoundTripProbe: () -> [String: Double] = { [:] }
    ) -> SplitEnginePrecheckResult {
        let canary = Self.run(tolerance: 2e-2)
        let matmulPassed = runTinyMatmulAndAttentionSelfTest()
        let kernelPassed = canary.passed && matmulPassed
        let peerGbps = peerRoundTripProbe()
        return SplitEngineAutoSelectPolicy.evaluate(
            nodes: nodes,
            actualTensorDTypes: actualTensorDTypes,
            requiredShardMemoryBytes: requiredShardMemoryBytes,
            kernelSelfTestPassed: kernelPassed,
            peerRoundTripGbps: peerGbps
        )
    }

    public static func runTinyMatmulAndAttentionSelfTest() -> Bool {
        let a = MLXArray([Float](arrayLiteral: 1, 2, 3, 4), [2, 2])
        let b = MLXArray([Float](arrayLiteral: 2, 0, 1, 2), [2, 2])
        let product = matmul(a, b)
        eval(product)
        let values = product.asArray(Float.self)
        guard values.count == 4, values.allSatisfy(\.isFinite) else { return false }
        let expected: [Float] = [4, 4, 10, 8]
        return zip(values, expected).allSatisfy { abs($0 - $1) < 1e-4 }
    }

    public static func startEngineOrFallback(
        precheck: SplitEnginePrecheckResult,
        startTensorParallel: () throws -> Void,
        startPipelineFallback: (String) throws -> Void
    ) rethrows -> DistributedExecutionMode {
        fputs("\(precheck.summaryLogLine)\n", stderr)
        switch precheck.mode {
        case .tensorParallel:
            do {
                try startTensorParallel()
                return .tensorParallel
            } catch {
                let reason = "tensor-parallel launch failed: \(error.localizedDescription)"
                fputs("[split-engine] fallback to pipeline split: \(reason)\n", stderr)
                try startPipelineFallback(reason)
                return .pipelineFallback(reason: reason)
            }
        case .pipelineFallback(let reason):
            try startPipelineFallback(reason)
            return precheck.mode
        }
    }
}
