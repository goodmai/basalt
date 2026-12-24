import Foundation
import MLX

public enum FusedLoRADeltaKernel {
    public static let maxFusedRank = 64
    public static let maxDecodeBatch = 16
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    private static let threadsPerGroup = 256
    private static let tileRSmall = 8
    private static let tileRLarge = 16

    private static let kernel = MLXFast.metalKernel(
        name: "basalt_fused_lora_delta",
        inputNames: ["x", "lora_a", "lora_b", "y_base", "scale_buf"],
        outputNames: ["y_out"],
        source: FusedLoRADeltaMSL.source,
        header: FusedLoRADeltaMSL.header,
        ensureRowContiguous: true
    )

    private struct DispatchSpec {
        let batch: Int
        let rank: Int
        let outDim: Int
    }

    public static func apply(
        x: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        yBase: MLXArray,
        scaleBuffer: MLXArray,
        useMetal: Bool = true
    ) -> MLXArray {
        guard useMetal,
              scaleBuffer.size == 1,
              scaleBuffer.dtype == .float32,
              let dispatch = resolveDispatch(x: x, loraA: loraA, loraB: loraB, yBase: yBase)
        else {
            return fallback(x: x, loraA: loraA, loraB: loraB, yBase: yBase, scaleBuffer: scaleBuffer)
        }
        let tileR = dispatch.rank <= tileRSmall ? tileRSmall : tileRLarge
        let groupsO = (dispatch.outDim + threadsPerGroup - 1) / threadsPerGroup
        return kernel(
            [x, loraA, loraB, yBase, scaleBuffer],
            template: [("TY", yBase.dtype), ("TILE_R", tileR)],
            grid: (threadsPerGroup, groupsO, dispatch.batch),
            threadGroup: (threadsPerGroup, 1, 1),
            outputShapes: [yBase.shape],
            outputDTypes: [yBase.dtype]
        )[0]
    }

    public static func fallback(
        x: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        yBase: MLXArray,
        scaleBuffer: MLXArray
    ) -> MLXArray {
        let hidden = matmul(x, loraA)
        let delta = matmul(hidden, loraB).asType(.float32) * scaleBuffer
        return yBase + (delta.dtype == yBase.dtype ? delta : delta.asType(yBase.dtype))
    }

    private static func resolveBatch(x: MLXArray, yBase: MLXArray) -> Int? {
        guard x.ndim >= 1, x.ndim <= 3, yBase.ndim == x.ndim else { return nil }
        if x.ndim == 3 {
            guard x.dim(1) == 1, yBase.dim(1) == 1, yBase.dim(0) == x.dim(0) else { return nil }
            return x.dim(0)
        }
        if x.ndim == 2 {
            guard yBase.dim(0) == x.dim(0), x.dim(0) <= maxDecodeBatch else { return nil }
            return x.dim(0)
        }
        return 1
    }

    private static func hasSupportedDTypes(
        x: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        yBase: MLXArray
    ) -> Bool {
        supportedDTypes.contains(x.dtype)
            && supportedDTypes.contains(loraA.dtype)
            && supportedDTypes.contains(loraB.dtype)
            && supportedDTypes.contains(yBase.dtype)
    }

    private static func resolveDispatch(
        x: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        yBase: MLXArray
    ) -> DispatchSpec? {
        guard Device.defaultDevice() == .gpu,
              let batch = resolveBatch(x: x, yBase: yBase),
              batch > 0,
              loraA.ndim == 2,
              loraB.ndim == 2
        else { return nil }
        let inDim = loraA.dim(0)
        let rank = loraA.dim(1)
        let outDim = loraB.dim(1)
        guard inDim > 0, rank > 0, rank <= maxFusedRank, outDim > 0,
              loraB.dim(0) == rank,
              x.dim(-1) == inDim,
              yBase.dim(-1) == outDim,
              hasSupportedDTypes(x: x, loraA: loraA, loraB: loraB, yBase: yBase)
        else { return nil }
        return DispatchSpec(batch: batch, rank: rank, outDim: outDim)
    }
}
