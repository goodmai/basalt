import Foundation
import Metal
import MLX

extension MetalKernelBenchRunner {
    static func warmCacheWithSLCTouch(_ arrays: [MLXArray]) {
        guard Device.defaultDevice() == .gpu else { return }
        let touches = arrays.map { BasaltSLCTouch.warm($0) }
        if !touches.isEmpty {
            eval(touches)
        }
    }

    static func runSpinWaitNoOpBench(iterations: Int = 4) -> Double? {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let lib = try? BasaltMetalSafety.compileSafeLibrary(device: device, source: BasaltSLCTouch.mslSource),
              let pso = try? BasaltMetalSafety.makeCheckedPipeline(
                  device: device, library: lib, functionName: "basalt_slc_touch", threadsPerThreadgroup: 256),
              let src = device.makeBuffer(length: 4096, options: .storageModeShared),
              let sink = device.makeBuffer(length: 64, options: .storageModeShared)
        else { return nil }
        var n16: UInt32 = 256
        var totalGpu = 0.0
        for _ in 0 ..< max(1, iterations) {
            guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return nil }
            enc.setComputePipelineState(pso)
            enc.setBuffer(src, offset: 0, index: 0)
            enc.setBuffer(sink, offset: 0, index: 1)
            enc.setBytes(&n16, length: 4, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            guard let dt = try? BasaltMetalSafety.spinThenWait(commandBuffer: cb) else { return nil }
            totalGpu += dt
        }
        return totalGpu
    }
}
