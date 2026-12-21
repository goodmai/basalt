import BasaltAppCore
import BasaltCore
import CoreGraphics
import Foundation
import MetalKit

struct ScultaProjection: Equatable, Sendable {
    let plan: ScultaPlan
    let frame: ScultaFrame
    let camera: ScultaCamera
}

@MainActor
final class ScultaRenderer: NSObject, MTKViewDelegate {
    private let pipeline = Pipeline()
    private var currentMesh: Mesh?
    private var referenceMesh: Mesh?
    var scene: ScultaProjection?
    var before: ScultaPlan?
    var gutter: CGFloat = 0

    private struct Mesh {
        let plan: ScultaPlan
        let buffer: any MTLBuffer
        let count: Int

        init?(_ plan: ScultaPlan, device: any MTLDevice) {
            let mesh = ScultaMesh(plan)
            let storage = mesh.vertices.withUnsafeBytes { bytes in
                bytes.baseAddress.flatMap { device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared) }
            }
            guard let storage else { return nil }
            self.plan = plan
            buffer = storage
            count = mesh.vertices.count
        }
    }

    var device: (any MTLDevice)? { pipeline?.queue.device }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        view.setNeedsDisplay(view.bounds)
    }

    func draw(in view: MTKView) {
        guard let scene, let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable,
              let command = encode(scene, comparing: before, pass: pass) else { return }
        command.present(drawable)
        command.commit()
    }

    private struct Pipeline {
        let queue: any MTLCommandQueue
        let state: any MTLRenderPipelineState
        let depth: any MTLDepthStencilState

        init?() {
            guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
                  let library = try? device.makeLibrary(source: ScultaRenderer.program, options: nil) else { return nil }
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = library.makeFunction(name: "sculta_vertex")
            descriptor.fragmentFunction = library.makeFunction(name: "sculta_fragment")
            descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
            descriptor.depthAttachmentPixelFormat = .depth32Float
            let depth = MTLDepthStencilDescriptor()
            depth.depthCompareFunction = .less
            depth.isDepthWriteEnabled = true
            guard let state = try? device.makeRenderPipelineState(descriptor: descriptor),
                  let depthState = device.makeDepthStencilState(descriptor: depth) else { return nil }
            self.queue = queue
            self.state = state
            self.depth = depthState
        }
    }

    func encode(
        _ request: ScultaProjection, comparing other: ScultaPlan?, pass: MTLRenderPassDescriptor
    ) -> (any MTLCommandBuffer)? {
        guard let pipeline, let color = pass.colorAttachments[0].texture else { return nil }
        let device = pipeline.queue.device
        if currentMesh?.plan != request.plan { currentMesh = Mesh(request.plan, device: device) }
        if let other, referenceMesh?.plan != other { referenceMesh = Mesh(other, device: device) }
        guard let command = pipeline.queue.makeCommandBuffer(),
              let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { return nil }
        encoder.setRenderPipelineState(pipeline.state)
        encoder.setDepthStencilState(pipeline.depth)
        var frame = SIMD4<Float>(request.frame.center, request.frame.radius)
        var camera = SIMD4<Float>(request.camera.yaw, request.camera.pitch, request.camera.zoom, 0)
        encoder.setVertexBytes(&frame, length: MemoryLayout.size(ofValue: frame), index: 1)
        encoder.setVertexBytes(&camera, length: MemoryLayout.size(ofValue: camera), index: 2)
        let gap = min(Int(gutter), color.width / 2)
        let width = other == nil ? color.width : (color.width - gap) / 2
        let side = min(width, color.height)
        if side > 0, let currentMesh, other == nil || referenceMesh != nil {
            for index in 0..<(other == nil ? 1 : 2) {
                guard let mesh = index == 0 ? currentMesh : referenceMesh, mesh.count > 0 else { continue }
                let left = index == 0 ? color.width - width : 0
                let x = Double(left) + Double(width - side) / 2
                let y = Double(color.height - side) / 2
                encoder.setViewport(MTLViewport(
                    originX: x, originY: y, width: Double(side), height: Double(side), znear: 0, zfar: 1))
                encoder.setScissorRect(MTLScissorRect(x: left, y: 0, width: width, height: color.height))
                encoder.setVertexBuffer(mesh.buffer, offset: 0, index: 0)
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: mesh.count)
            }
        }
        encoder.endEncoding()
        return command
    }

    nonisolated private static let program = """
    #include <metal_stdlib>
    using namespace metal;
    struct Vertex {
        float4 position [[position]];
        float3 normal [[flat]];
        float3 color [[flat]];
    };
    float3 view_space(float3 p, float2 camera) {
        float x = cos(camera.x)*p.x + sin(camera.x)*p.y;
        float y = cos(camera.x)*p.y - sin(camera.x)*p.x;
        float z = cos(camera.y)*p.z - sin(camera.y)*y;
        float depth = cos(camera.y)*y + sin(camera.y)*p.z;
        return float3(x,z,depth);
    }
    vertex Vertex sculta_vertex(uint index [[vertex_id]], device const float4 *points [[buffer(0)]],
                                constant float4 &frame [[buffer(1)]], constant float4 &camera [[buffer(2)]]) {
        float4 v = points[index];
        float3 p = (v.xyz - frame.xyz) / frame.w;
        float3 position = view_space(p, camera.xy);
        uint start = index - index % 3;
        float3 origin = points[start].xyz;
        float3 normal = cross(points[start+1].xyz - origin, points[start+2].xyz - origin);
        Vertex result;
        result.position = float4(position.xy*camera.z*0.9f, 0.5f-position.z*0.47f, 1.0f);
        result.normal = view_space(normal, camera.xy);
        result.color = v.w < 0.5f ? float3(0.20f,0.66f,0.71f) :
            (v.w < 1.5f ? float3(0.94f,0.61f,0.28f) : float3(0.56f,0.63f,0.90f));
        return result;
    }
    fragment float4 sculta_fragment(Vertex v [[stage_in]]) {
        float3 raw = v.normal;
        float len = length(raw);
        float3 n = len > 1e-8f ? raw / len : float3(0,0,1);
        n = n.z < 0 ? -n : n;
        float3 key = normalize(float3(-0.45f,0.8f,0.6f));
        float diffuse = 0.48f + 0.55f * max(0.0f, dot(n,key));
        float spec = pow(max(0.0f, dot(n,normalize(key + float3(0,0,1)))), 22.0f);
        return float4(v.color * diffuse + 0.2f * spec, 1);
    }
    """
}
