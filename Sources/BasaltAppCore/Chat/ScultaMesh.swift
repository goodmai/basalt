import BasaltCore
import Foundation
import simd

package struct ScultaCamera: Equatable, Sendable {
    package private(set) var yaw: Float = 0.62
    package private(set) var pitch: Float = 0.44
    package private(set) var zoom: Float = 1

    package init() {}

    package mutating func orbit(dx: Float, dy: Float) {
        guard dx.isFinite, dy.isFinite else { return }
        yaw = (yaw + dx * 0.01).truncatingRemainder(dividingBy: 2 * .pi)
        pitch = min(max(pitch + dy * 0.01, -1.54), 1.54)
    }

    package mutating func magnify(_ factor: Float) {
        guard factor.isFinite && factor > 0 else { return }
        zoom = min(6, max(0.25, zoom * factor))
    }
}

package struct ScultaFrame: Sendable, Equatable {
    package let center: SIMD3<Float>
    package let radius: Float

    package init(_ plan: ScultaPlan, comparing other: ScultaPlan?) {
        var low = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var high = -low
        for part in plan.parts + (other?.parts ?? []) {
            let origin = SIMD3<Float>(part.center)
            let half = SIMD3<Float>(part.size) * 0.5
            low = simd_min(low, origin - half)
            high = simd_max(high, origin + half)
        }
        center = (high + low) / 2
        radius = max(0.001, simd_length(high - low) * 0.5)
    }
}

package struct ScultaMesh: Sendable {
    typealias Point = SIMD3<Float>
    package private(set) var vertices: [SIMD4<Float>] = []
    package var triangleCount: Int { vertices.count / 3 }

    package static func triangleCount(for plan: ScultaPlan) -> Int {
        plan.parts.reduce(0) { count, part in
            switch part.kind {
            case .box: count + 12
            case .cylinder: count + 96
            case .ellipsoid: count + 528
            }
        }
    }

    package init(_ plan: ScultaPlan) {
        vertices.reserveCapacity(Self.triangleCount(for: plan) * 3)
        for part in plan.parts {
            let origin = Point(part.center)
            let half = Point(part.size) * 0.5
            let kind = Float(part.kind.rawValue)
            let first = vertices.count
            switch part.kind {
            case .box: box()
            case .cylinder: cylinder()
            case .ellipsoid: ellipsoid()
            }
            for i in first..<vertices.count {
                let v = vertices[i]
                vertices[i] = SIMD4(origin + Point(v.x, v.y, v.z) * half, kind)
            }
        }
    }

    private mutating func triangle(_ a: Point, _ b: Point, _ c: Point) {
        vertices.append(SIMD4(a, 0))
        vertices.append(SIMD4(b, 0))
        vertices.append(SIMD4(c, 0))
    }

    private mutating func box() {
        for axis in 0..<3 {
            for sign in [-1, 1] {
                var center = Point.zero
                var u = Point.zero
                var v = Point.zero
                center[axis] = Float(sign)
                u[(axis + 1) % 3] = 1
                v[(axis + 2) % 3] = Float(sign)
                triangle(center - u - v, center + u - v, center + u + v)
                triangle(center - u - v, center + u + v, center - u + v)
            }
        }
    }

    private func ring(_ index: Int, z: Float, radius: Float = 1) -> Point {
        let angle = Float(index % 24) * .pi / 12
        return Point(cos(angle) * radius, sin(angle) * radius, z)
    }

    private mutating func cylinder() {
        for i in 0..<24 {
            let a = ring(i, z: -1), b = ring(i + 1, z: -1)
            let c = ring(i + 1, z: 1), d = ring(i, z: 1)
            triangle(a, b, c)
            triangle(a, c, d)
            triangle(Point(0, 0, 1), d, c)
            triangle(Point(0, 0, -1), b, a)
        }
    }

    private func point(_ i: Int, _ j: Int) -> Point {
        if j == 0 { return Point(0, 0, -1) }
        if j == 12 { return Point(0, 0, 1) }
        let angle = Float(j - 6) * .pi / 12
        return ring(i, z: sin(angle), radius: cos(angle))
    }

    private mutating func ellipsoid() {
        for j in 0..<12 {
            for i in 0..<24 {
                let a = point(i, j), c = point(i + 1, j + 1)
                if j != 0 { triangle(a, point(i + 1, j), c) }
                if j != 11 { triangle(a, c, point(i, j + 1)) }
            }
        }
    }
}
