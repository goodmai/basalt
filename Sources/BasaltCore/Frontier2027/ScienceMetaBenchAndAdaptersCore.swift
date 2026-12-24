import Foundation

public enum ScientificEntityNamespace: String, Sendable, Codable, Equatable, CaseIterable {
    case hmdb, chebi, kegg, pubchemCID, inchikey, uniprot
}

public enum FrequencyTier: String, Sendable, Codable, Equatable, CaseIterable {
    case head, torso, longTail
}

public enum MetaBenchRejectionReason: Sendable, Codable, Equatable {
    case emptyID, controlOrInvisibleCharacter, forbiddenWhitespace, homoglyphOrNonASCII
    case invalidFormat(namespace: ScientificEntityNamespace)
    case namespaceMismatch, unknownEntity
}

public struct MetaBenchCatalogEntry: Sendable, Codable, Equatable {
    public let id: String; public let namespace: ScientificEntityNamespace; public let tier: FrequencyTier
    public init(id: String, namespace: ScientificEntityNamespace, tier: FrequencyTier) { (self.id, self.namespace, self.tier) = (id, namespace, tier) }
}
public struct MetaBenchPrediction: Sendable, Codable, Equatable {
    public let expectedID: String; public let predictedID: String; public let expectedNamespace: ScientificEntityNamespace; public let predictedNamespace: ScientificEntityNamespace?
    public init(expectedID: String, predictedID: String, expectedNamespace: ScientificEntityNamespace, predictedNamespace: ScientificEntityNamespace? = nil) {
        (self.expectedID, self.predictedID, self.expectedNamespace, self.predictedNamespace) = (expectedID, predictedID, expectedNamespace, predictedNamespace)
    }
}
public struct MetaBenchTierMetrics: Sendable, Codable, Equatable {
    public let total: Int; public let correct: Int; public let hallucinated: Int; public let invalidFormat: Int; public let accuracy: Double
}
public struct MetaBenchReport: Sendable, Codable, Equatable {
    public let overall: MetaBenchTierMetrics; public let byTier: [FrequencyTier: MetaBenchTierMetrics]; public let perPredictionReasons: [MetaBenchRejectionReason?]
}

public enum MetaBenchGrounder: Sendable {
    public static let maxIDLength = 64

    public static func validateID(_ rawID: String, namespace: ScientificEntityNamespace) -> MetaBenchRejectionReason? {
        if rawID.isEmpty { return .emptyID }
        if rawID.unicodeScalars.count > maxIDLength { return .invalidFormat(namespace: namespace) }
        if let scalarRejection = validateStrictASCIIScalars(rawID) { return scalarRejection }
        return matchesNamespaceFormat(Array(rawID.utf8), namespace: namespace) ? nil : .invalidFormat(namespace: namespace)
    }

    public static func isValidID(_ rawID: String, namespace: ScientificEntityNamespace) -> Bool {
        validateID(rawID, namespace: namespace) == nil
    }

    public static func evaluate(
        catalog: [MetaBenchCatalogEntry],
        predictions: [MetaBenchPrediction]
    ) throws(BasaltError) -> MetaBenchReport {
        let index = try buildCatalogIndex(catalog)
        var overall = TierAccumulator()
        var tiers: [FrequencyTier: TierAccumulator] = [.head: .init(), .torso: .init(), .longTail: .init()]
        var reasons: [MetaBenchRejectionReason?] = []
        reasons.reserveCapacity(predictions.count)
        for prediction in predictions {
            let entry = try resolveExpected(prediction, in: index)
            let outcome = classifyPrediction(prediction, expected: entry, catalog: index)
            overall.record(outcome); tiers[entry.tier]?.record(outcome); reasons.append(outcome.reason)
        }
        var tierMetrics: [FrequencyTier: MetaBenchTierMetrics] = [:]
        for tier in FrequencyTier.allCases {
            tierMetrics[tier] = (tiers[tier] ?? TierAccumulator()).finalize()
        }
        return MetaBenchReport(overall: overall.finalize(), byTier: tierMetrics, perPredictionReasons: reasons)
    }
}

extension MetaBenchGrounder {
    private struct TierAccumulator {
        var total = 0
        var correct = 0
        var hallucinated = 0
        var invalidFormat = 0

        mutating func record(_ outcome: PredictionOutcome) {
            total += 1
            if outcome.isCorrect { correct += 1 }
            if outcome.isHallucinated { hallucinated += 1 }
            if outcome.isInvalidFormat { invalidFormat += 1 }
        }

        func finalize() -> MetaBenchTierMetrics {
            MetaBenchTierMetrics(total: total, correct: correct, hallucinated: hallucinated, invalidFormat: invalidFormat, accuracy: total == 0 ? 0.0 : Double(correct) / Double(total))
        }
    }

    private struct PredictionOutcome {
        let isCorrect: Bool
        let isHallucinated: Bool
        let isInvalidFormat: Bool
        let reason: MetaBenchRejectionReason?
    }

    private static func buildCatalogIndex(_ catalog: [MetaBenchCatalogEntry]) throws(BasaltError) -> [String: MetaBenchCatalogEntry] {
        guard !catalog.isEmpty else {
            throw .invalidRequestStructure(details: "metabench: catalog must not be empty")
        }
        var index: [String: MetaBenchCatalogEntry] = [:]
        index.reserveCapacity(catalog.count)
        for entry in catalog {
            if let rejection = validateID(entry.id, namespace: entry.namespace) {
                throw .invalidRequestStructure(details: "metabench: invalid catalog ID '\(entry.id)' (\(rejection))")
            }
            if index.updateValue(entry, forKey: entry.id) != nil {
                throw .invalidRequestStructure(details: "metabench: duplicate catalog ID '\(entry.id)'")
            }
        }
        return index
    }

    private static func resolveExpected(
        _ prediction: MetaBenchPrediction,
        in index: [String: MetaBenchCatalogEntry]
    ) throws(BasaltError) -> MetaBenchCatalogEntry {
        guard let entry = index[prediction.expectedID] else {
            throw .invalidRequestStructure(details: "metabench: expected ID '\(prediction.expectedID)' missing from catalog")
        }
        guard entry.namespace == prediction.expectedNamespace else {
            throw .invalidRequestStructure(details: "metabench: expected namespace mismatch for '\(prediction.expectedID)'")
        }
        return entry
    }

    private static func classifyPrediction(
        _ prediction: MetaBenchPrediction,
        expected: MetaBenchCatalogEntry,
        catalog: [String: MetaBenchCatalogEntry]
    ) -> PredictionOutcome {
        if let predictedNS = prediction.predictedNamespace, predictedNS != expected.namespace {
            return PredictionOutcome(isCorrect: false, isHallucinated: true, isInvalidFormat: false, reason: .namespaceMismatch)
        }
        if let formatRejection = validateID(prediction.predictedID, namespace: expected.namespace) {
            return PredictionOutcome(isCorrect: false, isHallucinated: false, isInvalidFormat: true, reason: formatRejection)
        }
        guard let matched = catalog[prediction.predictedID], matched.namespace == expected.namespace else {
            return PredictionOutcome(isCorrect: false, isHallucinated: true, isInvalidFormat: false, reason: .unknownEntity)
        }
        return PredictionOutcome(isCorrect: matched.id == expected.id, isHallucinated: false, isInvalidFormat: false, reason: nil)
    }

    private static func validateStrictASCIIScalars(_ rawID: String) -> MetaBenchRejectionReason? {
        for scalar in rawID.unicodeScalars {
            let v = scalar.value
            if isControlOrInvisible(scalar) { return .controlOrInvisibleCharacter }
            if scalar.properties.isWhitespace { return .forbiddenWhitespace }
            if v < 0x21 || v > 0x7E { return .homoglyphOrNonASCII }
        }
        return nil
    }

    private static func isControlOrInvisible(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        if v <= 0x1F || (0x7F ... 0x9F).contains(v) || v == 0x00AD || v == 0xFEFF { return true }
        switch scalar.properties.generalCategory {
        case .control, .format, .surrogate, .privateUse, .unassigned: return true
        default: return false
        }
    }
}

extension MetaBenchGrounder {
    private static func matchesNamespaceFormat(_ bytes: [UInt8], namespace: ScientificEntityNamespace) -> Bool {
        switch namespace {
        case .hmdb: matchesHMDB(bytes)
        case .chebi: matchesChEBI(bytes)
        case .kegg: matchesKEGG(bytes)
        case .pubchemCID: matchesPubChemCID(bytes)
        case .inchikey: matchesInChIKey(bytes)
        case .uniprot: matchesUniProt(bytes)
        }
    }

    private static func matchesHMDB(_ b: [UInt8]) -> Bool {
        b.count == 11 && hasPrefix(b, [72, 77, 68, 66]) && allDigits(b, from: 4, to: 11)
    }

    private static func matchesChEBI(_ b: [UInt8]) -> Bool {
        (7 ... 15).contains(b.count) && hasPrefix(b, [67, 72, 69, 66, 73, 58]) && allDigits(b, from: 6, to: b.count)
    }

    private static func matchesKEGG(_ b: [UInt8]) -> Bool {
        b.count == 6 && isKEGGPrefix(b[0]) && allDigits(b, from: 1, to: 6)
    }

    private static func matchesPubChemCID(_ b: [UInt8]) -> Bool {
        (1 ... 12).contains(b.count) && (49 ... 57).contains(b[0]) && allDigits(b, from: 1, to: b.count)
    }

    private static func matchesInChIKey(_ b: [UInt8]) -> Bool {
        guard b.count == 27, b[14] == 45, b[25] == 45 else { return false }
        return allUpper(b, from: 0, to: 14) && allUpper(b, from: 15, to: 25) && isASCIIUpper(b[26])
    }

    private static func matchesUniProt(_ b: [UInt8]) -> Bool {
        if b.count == 6 {
            guard isASCIIDigit(b[1]), isASCIIDigit(b[5]) else { return false }
            let midOK = isASCIIAlnumUpper(b[3]) && isASCIIAlnumUpper(b[4])
            return isOPQ(b[0]) ? (isASCIIAlnumUpper(b[2]) && midOK) : (isASCIIUpper(b[0]) && isASCIIUpper(b[2]) && midOK)
        }
        guard b.count == 10, isASCIIUpper(b[0]), !isOPQ(b[0]), isASCIIDigit(b[1]) else { return false }
        return isUniProtBlock(b, start: 2) && isUniProtBlock(b, start: 6)
    }

    private static func hasPrefix(_ bytes: [UInt8], _ prefix: [UInt8]) -> Bool {
        guard bytes.count >= prefix.count else { return false }
        for idx in prefix.indices where bytes[idx] != prefix[idx] { return false }
        return true
    }

    private static func allDigits(_ b: [UInt8], from s: Int, to e: Int) -> Bool {
        for idx in s ..< e where !isASCIIDigit(b[idx]) { return false }
        return true
    }

    private static func allUpper(_ b: [UInt8], from s: Int, to e: Int) -> Bool {
        for idx in s ..< e where !isASCIIUpper(b[idx]) { return false }
        return true
    }

    private static func isASCIIDigit(_ b: UInt8) -> Bool { (48 ... 57).contains(b) }
    private static func isASCIIUpper(_ b: UInt8) -> Bool { (65 ... 90).contains(b) }
    private static func isASCIIAlnumUpper(_ b: UInt8) -> Bool { isASCIIUpper(b) || isASCIIDigit(b) }
    private static func isKEGGPrefix(_ b: UInt8) -> Bool { [67, 68, 71, 82, 77, 75].contains(b) }
    private static func isOPQ(_ b: UInt8) -> Bool { b == 79 || b == 80 || b == 81 }

    private static func isUniProtBlock(_ b: [UInt8], start s: Int) -> Bool {
        isASCIIUpper(b[s]) && isASCIIAlnumUpper(b[s + 1]) && isASCIIAlnumUpper(b[s + 2]) && isASCIIDigit(b[s + 3])
    }
}

public struct Vec3D: Sendable, Codable, Equatable {
    public let x: Double
    public let y: Double
    public let z: Double

    public init(x: Double, y: Double, z: Double) { self.x = x; self.y = y; self.z = z }

    public var allFinite: Bool { x.isFinite && y.isFinite && z.isFinite }
}

public struct Lattice3x3: Sendable, Codable, Equatable {
    public let a: Vec3D
    public let b: Vec3D
    public let c: Vec3D

    public init(a: Vec3D, b: Vec3D, c: Vec3D) { self.a = a; self.b = b; self.c = c }

    public static let identity = Lattice3x3(
        a: Vec3D(x: 1.0, y: 0.0, z: 0.0),
        b: Vec3D(x: 0.0, y: 1.0, z: 0.0),
        c: Vec3D(x: 0.0, y: 0.0, z: 1.0)
    )

    public func determinant() throws(BasaltError) -> Double {
        guard a.allFinite, b.allFinite, c.allFinite else {
            throw .invalidRequestStructure(details: "field-forge: lattice entries must be finite")
        }
        let cx = b.y * c.z - b.z * c.y
        let cy = b.z * c.x - b.x * c.z
        let cz = b.x * c.y - b.y * c.x
        let det = a.x * cx + a.y * cy + a.z * cz
        guard det.isFinite else {
            throw .invalidRequestStructure(details: "field-forge: lattice determinant is non-finite")
        }
        return det
    }
}

public enum BiomoleculeType: String, Sendable, Codable, Equatable, CaseIterable {
    case protein, rna, dna

    public var tokenRange: Range<Int> {
        switch self {
        case .protein: 0 ..< 20
        case .rna: 20 ..< 24
        case .dna: 24 ..< 28
        }
    }

    public func validTokenMask() -> [Bool] {
        var mask = Array(repeating: false, count: ComplexMPNNCore.totalAlphabetSize)
        for index in tokenRange { mask[index] = true }
        return mask
    }
}

public struct ComplexNode: Sendable, Codable, Equatable {
    public let id: Int
    public let chainID: String
    public let type: BiomoleculeType
    public let position: Vec3D
    public let tokenIndex: Int

    public init(id: Int, chainID: String, type: BiomoleculeType, position: Vec3D, tokenIndex: Int) {
        self.id = id; self.chainID = chainID; self.type = type; self.position = position; self.tokenIndex = tokenIndex
    }
}

public struct ComplexEdge: Sendable, Codable, Equatable {
    public let source: Int
    public let target: Int
    public let distance: Double
    public let isInterface: Bool

    public init(source: Int, target: Int, distance: Double, isInterface: Bool) {
        self.source = source; self.target = target; self.distance = distance; self.isInterface = isInterface
    }
}

public struct ComplexInterfaceGraph: Sendable, Codable, Equatable {
    public let nodeCount: Int
    public let edges: [ComplexEdge]
    public let tokenMasks: [[Bool]]
}

public enum ComplexMPNNCore: Sendable {
    public static let maxNeighborPairs = 1_000_000
    public static let totalAlphabetSize = 28

    public static func validTokenMask(for type: BiomoleculeType) -> [Bool] { type.validTokenMask() }

    public static func validateEdgeIndices(_ edges: [ComplexEdge], nodeCount: Int) throws(BasaltError) {
        guard nodeCount > 0 else {
            throw .invalidRequestStructure(details: "complex-mpnn: nodeCount must be positive")
        }
        for edge in edges {
            guard edge.source >= 0, edge.source < nodeCount, edge.target >= 0, edge.target < nodeCount else {
                throw .invalidRequestStructure(details: "complex-mpnn: edge (\(edge.source), \(edge.target)) out of range 0..<\(nodeCount)")
            }
            guard edge.distance.isFinite, edge.distance >= 0.0 else {
                throw .invalidRequestStructure(details: "complex-mpnn: edge distance must be finite and non-negative")
            }
        }
    }

    public static func buildInterfaceGraph(
        nodes: [ComplexNode],
        maxNeighbors: Int,
        cutoffDistance: Double = 12.0,
        interfaceOnly: Bool = false
    ) throws(BasaltError) -> ComplexInterfaceGraph {
        guard maxNeighbors >= 1, cutoffDistance.isFinite, cutoffDistance > 0.0 else {
            throw .invalidRequestStructure(details: "complex-mpnn: maxNeighbors and cutoffDistance must be finite and positive")
        }
        guard nodes.count <= 4_096 else {
            throw .invalidRequestStructure(details: "complex-mpnn: nodes.count exceeds 4096 quadratic graph limit")
        }
        let (pairCount, overflow) = nodes.count.multipliedReportingOverflow(by: maxNeighbors)
        guard !overflow, pairCount <= maxNeighborPairs else {
            throw .invalidRequestStructure(details: "complex-mpnn: nodes.count * maxNeighbors exceeds \(maxNeighborPairs)")
        }
        try validateNodes(nodes)
        var edges: [ComplexEdge] = []
        edges.reserveCapacity(pairCount)
        var masks: [[Bool]] = []
        masks.reserveCapacity(nodes.count)
        for src in nodes.indices {
            masks.append(nodes[src].type.validTokenMask())
            edges.append(contentsOf: selectNeighbors(for: src, in: nodes, maxNeighbors: maxNeighbors, cutoffDistance: cutoffDistance, interfaceOnly: interfaceOnly))
        }
        return ComplexInterfaceGraph(nodeCount: nodes.count, edges: edges, tokenMasks: masks)
    }

    private static func validateNodes(_ nodes: [ComplexNode]) throws(BasaltError) {
        for node in nodes {
            guard node.position.allFinite else {
                throw .invalidRequestStructure(details: "complex-mpnn: node \(node.id) coordinates must be finite")
            }
            guard node.type.tokenRange.contains(node.tokenIndex) else {
                throw .invalidRequestStructure(details: "complex-mpnn: node \(node.id) tokenIndex \(node.tokenIndex) outside \(node.type.rawValue) range")
            }
        }
    }

    private static func selectNeighbors(
        for src: Int,
        in nodes: [ComplexNode],
        maxNeighbors: Int,
        cutoffDistance: Double,
        interfaceOnly: Bool
    ) -> [ComplexEdge] {
        let origin = nodes[src]
        var candidates: [ComplexEdge] = []
        for dst in nodes.indices where dst != src {
            let other = nodes[dst]
            let isInterface = origin.chainID != other.chainID
            if interfaceOnly && !isInterface { continue }
            let dx = origin.position.x - other.position.x
            let dy = origin.position.y - other.position.y
            let dz = origin.position.z - other.position.z
            let dist = (dx * dx + dy * dy + dz * dz).squareRoot()
            if dist.isFinite && dist <= cutoffDistance {
                candidates.append(ComplexEdge(source: src, target: dst, distance: dist, isInterface: isInterface))
            }
        }
        candidates.sort { $0.distance != $1.distance ? $0.distance < $1.distance : $0.target < $1.target }
        return candidates.count > maxNeighbors ? Array(candidates.prefix(maxNeighbors)) : candidates
    }
}

public enum FieldForgeCore: Sendable {
    public static let minLatticeVolume = 1e-6

    public static func wrapFractional(_ value: Double) throws(BasaltError) -> Double {
        guard value.isFinite else {
            throw .invalidRequestStructure(details: "field-forge: fractional coordinate must be finite")
        }
        let shifted = value - value.rounded(.down)
        return (shifted >= 1.0 || shifted <= 0.0) ? 0.0 : shifted
    }

    public static func wrapFractional(_ point: Vec3D) throws(BasaltError) -> Vec3D {
        Vec3D(x: try wrapFractional(point.x), y: try wrapFractional(point.y), z: try wrapFractional(point.z))
    }

    public static func latticeVolume(_ lattice: Lattice3x3) throws(BasaltError) -> Double {
        let vol = abs(try lattice.determinant())
        guard vol > minLatticeVolume else {
            throw .invalidRequestStructure(details: "field-forge: lattice volume \(vol) is singular (<= \(minLatticeVolume))")
        }
        return vol
    }

    public static func stepFlow(
        positions: [Vec3D],
        velocities: [Vec3D],
        dt: Double,
        lattice: Lattice3x3
    ) throws(BasaltError) -> [Vec3D] {
        _ = try latticeVolume(lattice)
        guard !positions.isEmpty, positions.count == velocities.count, dt.isFinite, dt >= 0.0 else {
            throw .invalidRequestStructure(details: "field-forge: positions, velocities, and dt invalid")
        }
        var next: [Vec3D] = []
        next.reserveCapacity(positions.count)
        for index in positions.indices {
            let p = positions[index]
            let v = velocities[index]
            guard p.allFinite, v.allFinite else {
                throw .invalidRequestStructure(details: "field-forge: non-finite position or velocity at index \(index)")
            }
            next.append(try wrapFractional(Vec3D(x: p.x + dt * v.x, y: p.y + dt * v.y, z: p.z + dt * v.z)))
        }
        return next
    }

    public static func minimumPeriodicDistance(from start: Vec3D, to end: Vec3D, lattice: Lattice3x3) throws(BasaltError) -> Double {
        let det = try lattice.determinant()
        guard abs(det) > minLatticeVolume else { throw .invalidRequestStructure(details: "field-forge: lattice volume \(abs(det)) is singular (<= \(minLatticeVolume))") }
        let wa = try wrapFractional(start), wb = try wrapFractional(end)
        let dCart = cartesianPoint(fx: wa.x - wb.x, fy: wa.y - wb.y, fz: wa.z - wb.z, lattice: lattice)
        let reduced = try reduceLattice(lattice)
        let rDet = try reduced.determinant()
        guard abs(rDet) > minLatticeVolume else { throw .invalidRequestStructure(details: "field-forge: reduced lattice volume \(abs(rDet)) is singular") }
        let rawFrac = try wrapFractional(inverseTimes(dCart, lattice: reduced, det: rDet))
        let rFrac = Vec3D(x: rawFrac.x >= 0.5 ? rawFrac.x - 1.0 : rawFrac.x, y: rawFrac.y >= 0.5 ? rawFrac.y - 1.0 : rawFrac.y, z: rawFrac.z >= 0.5 ? rawFrac.z - 1.0 : rawFrac.z)
        let c0 = cartesianPoint(fx: rFrac.x, fy: rFrac.y, fz: rFrac.z, lattice: reduced)
        let rMax = (c0.x * c0.x + c0.y * c0.y + c0.z * c0.z).squareRoot()
        let radii = try searchRadii(reduced: reduced, rDet: rDet, rMax: rMax)
        var best = rMax
        for ix in -radii.0 ... radii.0 {
            for iy in -radii.1 ... radii.1 {
                for iz in -radii.2 ... radii.2 {
                    let v = cartesianPoint(fx: rFrac.x + Double(ix), fy: rFrac.y + Double(iy), fz: rFrac.z + Double(iz), lattice: reduced)
                    let dist = (v.x * v.x + v.y * v.y + v.z * v.z).squareRoot()
                    guard dist.isFinite else { throw .invalidRequestStructure(details: "field-forge: periodic distance overflow") }
                    if dist < best { best = dist }
                }
            }
        }
        return best
    }

    private static func searchRadii(reduced: Lattice3x3, rDet: Double, rMax: Double) throws(BasaltError) -> (Int, Int, Int) {
        func cross(_ u: Vec3D, _ v: Vec3D) -> Vec3D { Vec3D(x: u.y * v.z - u.z * v.y, y: u.z * v.x - u.x * v.z, z: u.x * v.y - u.y * v.x) }
        func radius(_ g: Vec3D) throws(BasaltError) -> Int {
            let bound = ((dot(g, g).squareRoot() / abs(rDet)) * rMax).rounded(.up)
            guard bound.isFinite, bound >= 0.0, bound <= 16.0 else { throw .invalidRequestStructure(details: "field-forge: lattice geometry exceeds periodic image search bound") }
            return max(1, Int(bound))
        }
        let r0 = try radius(cross(reduced.b, reduced.c)), r1 = try radius(cross(reduced.c, reduced.a)), r2 = try radius(cross(reduced.a, reduced.b))
        guard (2 * r0 + 1) * (2 * r1 + 1) * (2 * r2 + 1) <= 4_096 else { throw .invalidRequestStructure(details: "field-forge: lattice geometry exceeds periodic image search bound") }
        return (r0, r1, r2)
    }

    private static func cartesianPoint(fx: Double, fy: Double, fz: Double, lattice: Lattice3x3) -> Vec3D {
        Vec3D(x: fx * lattice.a.x + fy * lattice.b.x + fz * lattice.c.x, y: fx * lattice.a.y + fy * lattice.b.y + fz * lattice.c.y, z: fx * lattice.a.z + fy * lattice.b.z + fz * lattice.c.z)
    }

    private static func dot(_ u: Vec3D, _ v: Vec3D) -> Double { u.x * v.x + u.y * v.y + u.z * v.z }

    private static func reduceLattice(_ lattice: Lattice3x3) throws(BasaltError) -> Lattice3x3 {
        var basis = [lattice.a, lattice.b, lattice.c]
        for _ in 0 ..< 64 {
            var changed = false
            for i in 0 ..< 3 {
                for j in 0 ..< 3 where i != j {
                    let nn = dot(basis[j], basis[j]); guard nn > 0, nn.isFinite else { throw .invalidRequestStructure(details: "field-forge: degenerate lattice basis") }
                    let ratio = dot(basis[i], basis[j]) / nn
                    guard ratio.isFinite, abs(ratio) < 1e12 else { throw .invalidRequestStructure(details: "field-forge: lattice geometry too skewed for periodic minimum image") }
                    if abs(ratio) <= 0.5 { continue }
                    let mu = ratio.rounded()
                    let cand = Vec3D(x: basis[i].x - mu * basis[j].x, y: basis[i].y - mu * basis[j].y, z: basis[i].z - mu * basis[j].z)
                    let curSq = dot(basis[i], basis[i])
                    if dot(cand, cand) < curSq * (1.0 - 1e-12) { basis[i] = cand; changed = true }
                }
            }
            if !changed { return Lattice3x3(a: basis[0], b: basis[1], c: basis[2]) }
        }
        throw .invalidRequestStructure(details: "field-forge: lattice reduction did not converge")
    }

    private static func inverseTimes(_ p: Vec3D, lattice: Lattice3x3, det: Double) throws(BasaltError) -> Vec3D {
        func cross(_ u: Vec3D, _ v: Vec3D) -> Vec3D { Vec3D(x: u.y * v.z - u.z * v.y, y: u.z * v.x - u.x * v.z, z: u.x * v.y - u.y * v.x) }
        let out = Vec3D(x: dot(p, cross(lattice.b, lattice.c)) / det, y: dot(p, cross(lattice.c, lattice.a)) / det, z: dot(p, cross(lattice.a, lattice.b)) / det)
        guard out.allFinite else { throw .invalidRequestStructure(details: "field-forge: inverse lattice transform overflow") }
        return out
    }
}

public struct SARPConfig: Sendable, Codable, Equatable {
    public static let standard = SARPConfig(uncheckedStdFloor: 1e-6, uncheckedEntropyWeight: 0.0)
    public let stdFloor: Double; public let entropyWeight: Double
    public init(stdFloor: Double = 1e-6, entropyWeight: Double = 0.0) throws(BasaltError) {
        guard stdFloor.isFinite, stdFloor >= RLVRGroupMath.minAllowedStdFloor else { throw .invalidRequestStructure(details: "sarp: stdFloor must be finite and >= 1e-12") }
        guard entropyWeight.isFinite, entropyWeight >= 0.0 else { throw .invalidRequestStructure(details: "sarp: entropyWeight must be finite and >= 0") }
        (self.stdFloor, self.entropyWeight) = (stdFloor, entropyWeight)
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let floor = try c.decodeIfPresent(Double.self, forKey: .stdFloor) ?? 1e-6
        let weight = try c.decodeIfPresent(Double.self, forKey: .entropyWeight) ?? 0.0
        try self.init(stdFloor: floor, entropyWeight: weight)
    }
    private init(uncheckedStdFloor: Double, uncheckedEntropyWeight: Double) { (self.stdFloor, self.entropyWeight) = (uncheckedStdFloor, uncheckedEntropyWeight) }
}
public struct SARPLossResult: Sendable, Codable, Equatable {
    public let loss: Double; public let meanScore: Double; public let stdScore: Double; public let normalizedAdvantages: [Double]; public let collapsedVariance: Bool
}

public enum SARPCore: Sendable {
    public static func normalizeAdvantages(
        searchScores: [Double],
        stdFloor: Double = 1e-6
    ) throws(BasaltError) -> (normalized: [Double], mean: Double, std: Double, collapsedVariance: Bool) {
        guard !searchScores.isEmpty else {
            throw .invalidRequestStructure(details: "sarp: searchScores must not be empty")
        }
        do {
            let norm = try RLVRGroupMath.normalizeTwoPassDouble(searchScores, stdFloor: stdFloor)
            return (norm.normalized, norm.mean, norm.std, norm.skipped)
        } catch {
            throw .invalidRequestStructure(details: "sarp: \(error.localizedDescription)")
        }
    }

    public static func computeLoss(
        policyLogProbs: [Double],
        searchScores: [Double],
        config: SARPConfig = .standard
    ) throws(BasaltError) -> SARPLossResult {
        guard !policyLogProbs.isEmpty, policyLogProbs.count == searchScores.count else {
            throw .invalidRequestStructure(details: "sarp: policyLogProbs and searchScores must be non-empty and equal length")
        }
        for value in policyLogProbs where !value.isFinite {
            throw .invalidRequestStructure(details: "sarp: policyLogProbs contains non-finite values")
        }
        let norm = try normalizeAdvantages(searchScores: searchScores, stdFloor: config.stdFloor)
        var pgSum = 0.0
        var lpSum = 0.0
        for index in policyLogProbs.indices {
            pgSum += -policyLogProbs[index] * norm.normalized[index]
            lpSum += policyLogProbs[index]
        }
        let denom = Double(policyLogProbs.count)
        let loss = (pgSum / denom) + config.entropyWeight * (lpSum / denom)
        guard loss.isFinite else {
            throw .invalidRequestStructure(details: "sarp: computed loss is non-finite")
        }
        return SARPLossResult(loss: loss, meanScore: norm.mean, stdScore: norm.std, normalizedAdvantages: norm.normalized, collapsedVariance: norm.collapsedVariance)
    }
}
