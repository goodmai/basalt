import Foundation
import Metal
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCore

@Suite("Sculta live Metal viewport", .serialized)
@MainActor
struct ScultaPreviewTests {
    @Test("Key repeat cannot restart an orbit stopped by reset or focus loss")
    func orbitRequiresFreshPress() throws {
        var motion: ScultaStage.Motion?
        _ = ScultaStage.handleOrbitKey(.rightArrow, phase: .down, modifiers: .option, motion: &motion)
        let held = try #require(motion)
        _ = ScultaStage.handleOrbitKey(.rightArrow, phase: .repeat, modifiers: .option, motion: &motion)
        #expect(motion == held)
        _ = ScultaStage.handleOrbitKey(.rightArrow, phase: .repeat, modifiers: [], motion: &motion)
        #expect(motion == nil)
        _ = ScultaStage.handleOrbitKey(.rightArrow, phase: .down, modifiers: .option, motion: &motion)
        #expect(motion?.held == true)
        motion = nil
        _ = ScultaStage.handleOrbitKey(.rightArrow, phase: .repeat, modifiers: .option, motion: &motion)
        #expect(motion == nil)
        _ = ScultaStage.handleOrbitKey(.rightArrow, phase: .down, modifiers: .option, motion: &motion)
        #expect(motion?.held == true)
        _ = ScultaStage.handleOrbitKey(.rightArrow, phase: .up, modifiers: [], motion: &motion)
        #expect(motion == nil)
    }

    @Test func orbitAndCompare() async throws {
        let a = try #require(ScultaArtifact(ScultaChatTests.message(ScultaChatTests.base)))
        let b = try #require(ScultaArtifact(ScultaChatTests.message(ScultaChatTests.changed)))
        let frame = ScultaFrame(a.plan, comparing: b.plan)
        var camera = ScultaCamera()
        let renderer = ScultaRenderer()
        renderer.gutter = 10
        let shot = ScultaProjection(plan: b.plan, frame: frame, camera: camera)
        let pair = try await image(renderer, shot, a.plan)
        try export(current: b, before: a, image: pair)
        let base = try await image(renderer, ScultaProjection(plan: a.plan, frame: frame, camera: camera))
        let changed = try await image(renderer, shot)
        let initial = try BitmapCodec.fromCGImage(changed).rgba
        let original = try BitmapCodec.fromCGImage(base).rgba
        #expect(initial.contains { $0 != 0 })
        #expect(original != initial)
        let left = try #require(pair.cropping(to: CGRect(x: 0, y: 0, width: 429, height: 480)))
        let right = try #require(pair.cropping(to: CGRect(x: 439, y: 0, width: 429, height: 480)))
        #expect(try BitmapCodec.fromCGImage(left).rgba == original)
        let actual = try BitmapCodec.fromCGImage(right).rgba
        var maxColorError = 0
        var coverageErrors = 0
        for offset in initial.indices where initial[offset] != actual[offset] {
            if offset % 4 == 3 { coverageErrors += 1 }
            else { maxColorError = max(maxColorError, abs(Int(initial[offset]) - Int(actual[offset]))) }
        }
        #expect(coverageErrors == 0)
        #expect(maxColorError == 0)
        var last = try BitmapCodec.fromCGImage(pair).rgba
        for _ in 0..<12 {
            camera.orbit(dx: 0.5, dy: 0.25)
            let next = ScultaProjection(plan: b.plan, frame: frame, camera: camera)
            let rotated = try await image(renderer, next, a.plan)
            let pixels = try BitmapCodec.fromCGImage(rotated).rgba
            #expect(pixels != last)
            last = pixels
        }
    }

    private func image(
        _ renderer: ScultaRenderer, _ shot: ScultaProjection, _ other: ScultaPlan? = nil
    ) async throws -> CGImage {
        let width = other == nil ? 429 : 868
        let height = 480
        let device = try #require(renderer.device)
        let config = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false)
        config.usage = .renderTarget
        config.storageMode = .shared
        let color = try #require(device.makeTexture(descriptor: config))
        config.storageMode = .private
        config.pixelFormat = .depth32Float
        let depth = try #require(device.makeTexture(descriptor: config))
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0)
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        let command = try #require(renderer.encode(shot, comparing: other, pass: pass))
        let completed = await withCheckedContinuation { continuation in
            command.addCompletedHandler { continuation.resume(returning: $0.status == .completed) }
            command.commit()
        }
        try #require(completed)
        var data = Data(count: width * height * 4)
        data.withUnsafeMutableBytes { bytes in
            if let address = bytes.baseAddress {
                color.getBytes(address, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
            }
        }
        let provider = try #require(CGDataProvider(data: data as CFData))
        let info = CGBitmapInfo.byteOrder32Little.union(CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue))
        return try #require(CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: info,
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent))
    }

    private func export(current: ScultaArtifact, before: ScultaArtifact, image: CGImage) throws {
        guard let directory = ProcessInfo.processInfo.environment["BASALT_SCULTA_VISUAL_DIR"] else { return }
        let folder = URL(fileURLWithPath: directory)
        let spec = VisualSceneSpec(id: .chatConversationRich, width: 900, height: 560, scale: 1)
        let stage = VStack(spacing: 12) {
            ScultaViewport(comparing: true) {
                Image(decorative: image, scale: 1).resizable().scaledToFit()
            }
            ScultaControls(camera: .constant(ScultaCamera())) { _ in }
        }
        let details = ScultaDetails(current: current, before: before)
        for variant in [TraitVariant.lightStandard, .darkStandard] {
            let name = variant.scheme == .light ? "light" : "dark"
            let pair = try OffscreenSceneRenderer.render(stage.padding(), spec: spec, variant: variant)
            let info = try OffscreenSceneRenderer.render(details, spec: spec, variant: variant)
            try pair.png.write(to: folder.appendingPathComponent("compare-\(name).png"))
            try info.png.write(to: folder.appendingPathComponent("details-\(name).png"))
        }
    }
}
