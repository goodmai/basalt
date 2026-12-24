import BasaltCore
import BasaltInference
import Foundation
import MLX
import Testing

@Suite("TFQ6 microbenchmarks")
struct TFQ6BenchmarkTests {
    @Test(
        "TFQ6Benchmark measures M4 Pro decode and prefill throughput across rates",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_TFQ6_BENCH"] == "1")
    )
    func tfq6Benchmark() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let shapes: [(String, Int, Int)] = [
            ("down", 4096, 14336),
            ("gate", 14336, 4096),
            ("sq", 4096, 4096),
        ]
        print("shape,rate_x2,bpw,mode,us,gbps_or_tflops")
        for (name, r, c) in shapes {
            let w = MLXRandom.normal([r, c]) * Float(0.04)
            let x1 = MLXRandom.normal([1, c]).asType(.bfloat16)
            let x128 = MLXRandom.normal([128, c]).asType(.bfloat16)
            eval(w, x1, x128)
            for rx2 in [3, 4, 6, 8] {
                let enc = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: rx2, equilibrate: false, polishSteps: 1)
                let lin = TFQ6Linear.fromEncoded(enc, useA8: false)
                let linA8 = TFQ6Linear.fromEncoded(enc, useA8: true)
                eval(lin.words, lin.scales)
                for (label, m, mod, inp) in [("m1_a16", 1, lin, x1), ("m1_a8", 1, linA8, x1), ("m128_a16", 128, lin, x128)] {
                    for _ in 0 ..< 3 { let y = mod(inp); eval(y) }
                    let iters = m == 1 ? 20 : 5
                    let t0 = ContinuousClock.now
                    for _ in 0 ..< iters { let y = mod(inp); eval(y) }
                    let dt = t0.duration(to: .now)
                    let sec = (Double(dt.components.seconds) + Double(dt.components.attoseconds) / 1e18) / Double(iters)
                    let bytes = Double(lin.words.nbytes + lin.scales.nbytes)
                    let metric = m == 1 ? (bytes / sec / 1e9) : (2.0 * Double(m) * Double(r) * Double(c) / sec / 1e12)
                    print(String(format: "%@,%d,%.1f,%@,%.1f,%.2f", name, rx2, Double(rx2) * 0.5, label, sec * 1e6, metric))
                }
            }
        }
    }
}
