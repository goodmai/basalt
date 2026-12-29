package enum D4S4Codebook {
    private typealias Point = SIMD4<Int>

    static let legacy = flatten(lattice().prefix(D4S4Constants.codebookSize))
    package static let centered = makeCentered()

    private static func lattice() -> [Point] {
        var points = [Point]()
        for a in -3 ... 3 {
            for b in -3 ... 3 {
                for c in -3 ... 3 {
                    for d in -3 ... 3 where (a + b + c + d).isMultiple(of: 2) {
                        let point = Point(a, b, c, d)
                        if dot(point, point) <= 10 { points.append(point) }
                    }
                }
            }
        }
        return points.sorted { dot($0, $0) < dot($1, $1) }
    }

    private static func dot(_ a: Point, _ b: Point) -> Int {
        a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
    }

    private static func flatten(_ points: some Sequence<Point>) -> [Int8] {
        points.flatMap { [Int8($0.x), Int8($0.y), Int8($0.z), Int8($0.w)] }
    }

    private static func makeCentered() -> [Int8] {
        let triangle = [Point(-3, -1, 0, 0), Point(1, 2, -2, -1), Point(2, -1, 2, 1)]
        var codes = [Point.zero]
        var outer = [Point]()
        for point in lattice() {
            let opposite = Point.zero &- point
            guard let first = point.indices.first(where: { point[$0] != 0 }), point[first] < 0 else { continue }
            if dot(point, point) < 10 {
                codes.append(point)
                codes.append(opposite)
            } else if !triangle.contains(point), !triangle.contains(opposite) {
                outer.append(point)
            }
        }
        var chosen = triangle
        while codes.count + triangle.count < D4S4Constants.codebookSize {
            let point = outer.remove(at: leastAligned(in: outer, with: chosen))
            chosen.append(point)
            chosen.append(.zero &- point)
            codes.append(point)
            codes.append(.zero &- point)
        }
        return flatten(codes + triangle)
    }

    private static func leastAligned(in candidates: [Point], with chosen: [Point]) -> Int {
        var best = (Int.max, Int.max)
        var index = 0
        for (i, candidate) in candidates.enumerated() {
            var second = 0
            var fourth = 0
            for other in chosen {
                let product = dot(candidate, other)
                let square = product * product
                second += square
                fourth += square * square
            }
            if (second, fourth) < best {
                best = (second, fourth)
                index = i
            }
        }
        return index
    }
}
