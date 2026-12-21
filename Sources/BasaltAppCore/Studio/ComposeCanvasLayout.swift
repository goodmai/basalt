import BasaltCore
import Foundation

package struct ComposeCanvasLayout: Sendable {
    package let centers: [String: CGPoint]
    package let next: CGPoint
    package let height: Double

    package init(_ nodes: [ComposeBlockNode]) {
        var assigned: [String: CGPoint] = [:]
        var occupied = Set<CGPoint>()
        var free = 0
        var bottom = 220.0
        let limit = max(bottom, Self.cell(nodes.count).y)
        for node in nodes where assigned[node.id] == nil {
            let x = min(642, max(76, node.x))
            let y = max(36, node.y)
            let preferred = CGPoint(x: x, y: y)
            let valid = node.x.isFinite && node.y.isFinite && y <= limit && !occupied.contains(preferred)
            let center = valid ? preferred : Self.cell(free)
            assigned[node.id] = center
            occupied.insert(center)
            bottom = max(bottom, center.y)
            while occupied.contains(Self.cell(free)) { free += 1 }
        }
        centers = assigned
        next = Self.cell(free)
        height = bottom + 36
    }

    private static func cell(_ index: Int) -> CGPoint {
        CGPoint(x: Double(index % 4) * 180 + 90, y: Double(index / 4) * 72 + 120)
    }
}
