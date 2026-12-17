import BasaltCore
import Foundation
import Metal
import MLX

public enum BasaltMetalDispatchError: Error, Equatable, Sendable {
    case threadgroupTooLarge(kernelName: String, requestedThreads: Int, maxSupportedThreads: Int, context: String)
    case commandBufferFailed(reason: String)
    case deviceUnavailable
}

public enum BasaltMetalSafety {
    public static let defaultSpinBudgetSeconds: Double = 0.020

    public static func fits(pso: MTLComputePipelineState, threads: Int) -> Bool {
        threads <= 0 || threads <= pso.maxTotalThreadsPerThreadgroup
    }

    public static func assertFits(
        pso: MTLComputePipelineState,
        threads: Int,
        context: String = ""
    ) throws(BasaltMetalDispatchError) {
        let maxThreads = pso.maxTotalThreadsPerThreadgroup
        guard threads <= 0 || threads <= maxThreads else {
            throw .threadgroupTooLarge(
                kernelName: pso.label ?? "unknown",
                requestedThreads: threads,
                maxSupportedThreads: maxThreads,
                context: context
            )
        }
    }

    public static func validateFits(
        pso: MTLComputePipelineState,
        threads: Int,
        context: String = ""
    ) throws(BasaltError) {
        do throws(BasaltMetalDispatchError) {
            try assertFits(pso: pso, threads: threads, context: context)
        } catch {
            let label = pso.label ?? "unknown"
            throw .inferenceHardwareFailure(
                reason: "Metal #2323 guard: kernel '\(label)' requested \(threads) threads > maxTotalThreadsPerThreadgroup \(pso.maxTotalThreadsPerThreadgroup) (\(context))"
            )
        }
    }

    @discardableResult
    public static func spinThenWait(
        commandBuffer: MTLCommandBuffer,
        spinBudgetSeconds: Double = defaultSpinBudgetSeconds
    ) throws(BasaltMetalDispatchError) -> Double {
        if spinBudgetSeconds > 0 {
            let deadline = ContinuousClock.now + .nanoseconds(Int64(spinBudgetSeconds * 1e9))
            while commandBuffer.status.rawValue < MTLCommandBufferStatus.completed.rawValue,
                  ContinuousClock.now < deadline {
            }
        }
        if commandBuffer.status.rawValue < MTLCommandBufferStatus.completed.rawValue {
            commandBuffer.waitUntilCompleted()
        }
        guard commandBuffer.status == .completed else {
            throw .commandBufferFailed(reason: commandBuffer.error?.localizedDescription ?? "unknown Metal command buffer error")
        }
        return max(0.0, commandBuffer.gpuEndTime - commandBuffer.gpuStartTime)
    }

    public static func compileSafeLibrary(device: MTLDevice, source: String) throws -> MTLLibrary {
        let options = MTLCompileOptions()
        options.mathMode = .safe
        return try device.makeLibrary(source: source, options: options)
    }

    public static func makeCheckedPipeline(
        device: MTLDevice,
        library: MTLLibrary,
        functionName: String,
        threadsPerThreadgroup: Int,
        supportIndirectCommandBuffers: Bool = false
    ) throws -> MTLComputePipelineState {
        guard let fn = library.makeFunction(name: functionName) else {
            throw BasaltError.inferenceHardwareFailure(reason: "Metal function '\(functionName)' not found")
        }
        let desc = MTLComputePipelineDescriptor()
        desc.computeFunction = fn
        desc.label = functionName
        desc.supportIndirectCommandBuffers = supportIndirectCommandBuffers
        let pso = try device.makeComputePipelineState(descriptor: desc, options: [], reflection: nil)
        try validateFits(pso: pso, threads: threadsPerThreadgroup, context: functionName)
        return pso
    }
}

public enum BasaltSLCTouch {
    public static let mslSource = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void basalt_slc_touch(
            device const uint4* src [[buffer(0)]],
            device uint* sink [[buffer(1)]],
            constant uint& n16 [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            uint s = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                const uint j = (gid >> 8u) * 1024u + k * 256u + (gid & 255u);
                if (j < n16) {
                    const uint4 v = src[j];
                    s ^= v.x ^ v.y ^ v.z ^ v.w;
                }
            }
            if (s == 0x9e3779b9u) { sink[0] = s; }
        }
        """

    private static let mlxKernel = MLXFast.metalKernel(
        name: "basalt_slc_touch_mlx",
        inputNames: ["src", "dims"],
        outputNames: ["sink"],
        source: """
            const uint n16 = uint(dims[0]);
            const uint gid = uint(thread_position_in_grid.x);
            uint s = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                const uint j = (gid >> 8u) * 1024u + k * 256u + (gid & 255u);
                if (j < n16) {
                    const ulong base = ulong(j) * 4ul;
                    const uint4 v = uint4(uint(src[base]), uint(src[base + 1ul]), uint(src[base + 2ul]), uint(src[base + 3ul]));
                    s ^= v.x ^ v.y ^ v.z ^ v.w;
                }
            }
            if (s == 0x9e3779b9u) { sink[0] = s; }
            """,
        header: "#include <metal_stdlib>\nusing namespace metal;\n",
        ensureRowContiguous: true
    )

    @discardableResult
    public static func warm(_ array: MLXArray) -> MLXArray {
        let u32 = contiguous(array.view(dtype: .uint32)).reshaped(-1)
        let n16 = u32.size / 4
        guard Device.defaultDevice() == .gpu, n16 > 0 else {
            return MLXArray.zeros([8], dtype: .uint32)
        }
        let groups = max(1, (n16 + 1023) / 1024)
        let dims = MLXArray([UInt32(n16), 0, 0, 0, 0, 0, 0, 0])
        return mlxKernel(
            [u32, dims],
            grid: (groups * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[8]],
            outputDTypes: [.uint32]
        )[0]
    }
}
