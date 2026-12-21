import BasaltCore
import MetalKit
import SwiftUI

struct ScultaSurface: NSViewRepresentable {
    let scene: ScultaProjection
    let before: ScultaPlan?
    @Binding var unavailable: Bool

    func makeCoordinator() -> ScultaRenderer { ScultaRenderer() }

    func makeNSView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: context.coordinator.device)
        view.isPaused = true
        view.enableSetNeedsDisplay = true
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColorMake(0, 0, 0, 0)
        view.layer?.isOpaque = false
        view.delegate = context.coordinator
        return view
    }

    func updateNSView(_ view: MTKView, context: Context) {
        let renderer = context.coordinator
        if renderer.device == nil {
            Task { @MainActor in unavailable = true }
            return
        }
        let gutter = 10 * context.environment.displayScale
        guard renderer.scene != scene || renderer.before != before || renderer.gutter != gutter else { return }
        renderer.scene = scene
        renderer.before = before
        renderer.gutter = gutter
        view.needsDisplay = true
    }
}
