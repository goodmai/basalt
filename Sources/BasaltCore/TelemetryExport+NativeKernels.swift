import Foundation

extension TelemetryExport {
    static func appendNativeKernelStatus(_ status: NativeKernelStatusSnapshot, into lines: inout [String]) {
        appendNativeMetric(
            "native_kernel_metal_backend_active", "gauge",
            "1 when Metal GPU backend is active, 0 on CPU fallback.",
            [("backend=\"\(escape(status.activeBackend))\"", status.metalBackendActive ? 1 : 0)],
            into: &lines
        )
        appendNativeMetric(
            "native_kernel_fused_sdpa_hits_total", "counter",
            "Fused Metal SDPA dispatches.",
            [("", Double(status.fusedSDPAHits))],
            into: &lines
        )
        appendNativeMetric(
            "native_kernel_unfused_sdpa_fallbacks_total", "counter",
            "Unfused SDPA fallbacks detected.",
            [("", Double(status.unfusedSDPAFallbacks))],
            into: &lines
        )
        appendNativeMetric(
            "native_kernel_silent_fallback_detected", "gauge",
            "1 when any silent CPU or unfused kernel fallback was detected.",
            [("", status.silentFallbackDetected ? 1 : 0)],
            into: &lines
        )
        if !status.kernels.isEmpty {
            appendNativeMetric(
                "native_kernel_hits_total", "counter",
                "Custom Metal kernel execution hits by kernel.",
                status.kernels.map {
                    ("kernel=\"\(escape($0.name))\",category=\"\(escape($0.category))\"", Double($0.hitCount))
                },
                into: &lines
            )
            appendNativeMetric(
                "native_kernel_fallbacks_total", "counter",
                "Custom Metal kernel fallbacks by kernel.",
                status.kernels.map {
                    ("kernel=\"\(escape($0.name))\",category=\"\(escape($0.category))\"", Double($0.fallbackCount))
                },
                into: &lines
            )
        }
    }

    private static func appendNativeMetric(
        _ name: String,
        _ type: String,
        _ help: String,
        _ samples: [(labels: String, value: Double)],
        into lines: inout [String]
    ) {
        let finite = samples.filter { $0.value.isFinite }
        guard !finite.isEmpty else { return }
        lines += ["# TYPE basalt_\(name) \(type)", "# HELP basalt_\(name) \(help)"]
        lines += finite.map {
            "basalt_\(name)\($0.labels.isEmpty ? "" : "{\($0.labels)}") \(value($0.value))"
        }
    }
}
