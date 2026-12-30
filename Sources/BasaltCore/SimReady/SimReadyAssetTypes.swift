import Foundation

public enum SimReadyUpAxis: String, Sendable, Codable, Equatable, CaseIterable {
    case y = "Y"
    case z = "Z"
}

public enum SimReadyJointKind: String, Sendable, Codable, Equatable, CaseIterable {
    case revolute
    case prismatic
    case fixed
}

public struct SimReadyPhysicsMaterial: Sendable, Codable, Equatable {
    public let staticFriction: Double
    public let dynamicFriction: Double
    public let restitution: Double

    public init(staticFriction: Double, dynamicFriction: Double, restitution: Double) {
        self.staticFriction = staticFriction
        self.dynamicFriction = dynamicFriction
        self.restitution = restitution
    }
}

public struct SimReadyJointSpec: Sendable, Codable, Equatable {
    public enum AngularUnit: String, Sendable, Codable {
        case degrees, radians
    }

    public fileprivate(set) var angularUnit: AngularUnit?
    public let id: String
    public let kind: SimReadyJointKind
    public let parentPrimPath: String
    public let childPrimPath: String
    public let axis: SIMD3<Double>
    public private(set) var lowerLimit: Double?
    public private(set) var upperLimit: Double?
    public let localAnchor: SIMD3<Double>

    public init(
        id: String,
        kind: SimReadyJointKind,
        parentPrimPath: String,
        childPrimPath: String,
        axis: SIMD3<Double>,
        localAnchor: SIMD3<Double> = .zero
    ) {
        self.id = id
        self.kind = kind
        self.parentPrimPath = parentPrimPath
        self.childPrimPath = childPrimPath
        self.axis = axis
        self.lowerLimit = nil
        self.upperLimit = nil
        self.localAnchor = localAnchor
    }

    public func withLimits(lower: Double?, upper: Double?) -> Self {
        var copy = self
        copy.lowerLimit = lower
        copy.upperLimit = upper
        return copy
    }
}

public struct SimReadyPrimNode: Sendable, Codable, Equatable {
    public let primPath: String
    public let partIndex: Int
    public let primitiveHint: PartGroundPrimitive
    public let sizeMeters: SIMD3<Double>
    public let centerMeters: SIMD3<Double>
    public private(set) var massKg: Double?
    public private(set) var material: SimReadyPhysicsMaterial?
    public private(set) var semanticClass: String?
    public private(set) var wikidataID: String?

    public init(
        primPath: String,
        partIndex: Int,
        primitiveHint: PartGroundPrimitive,
        sizeMeters: SIMD3<Double>,
        centerMeters: SIMD3<Double>
    ) {
        self.primPath = primPath
        self.partIndex = partIndex
        self.primitiveHint = primitiveHint
        self.sizeMeters = sizeMeters
        self.centerMeters = centerMeters
        self.massKg = nil
        self.material = nil
        self.semanticClass = nil
        self.wikidataID = nil
    }

    public func withPhysics(massKg: Double?, material: SimReadyPhysicsMaterial?) -> Self {
        var copy = self
        copy.massKg = massKg
        copy.material = material
        return copy
    }

    public func withSemantics(semanticClass: String?, wikidataID: String?) -> Self {
        var copy = self
        copy.semanticClass = semanticClass
        copy.wikidataID = wikidataID
        return copy
    }
}

public struct SimReadySceneManifest: Sendable, Codable, Equatable {
    public let assetID: String
    public let upAxis: SimReadyUpAxis
    public let metersPerUnit: Double
    public let parts: [SimReadyPrimNode]
    public let joints: [SimReadyJointSpec]
    public let sourceFileBytes: [String: Int]

    public init(
        assetID: String,
        upAxis: SimReadyUpAxis,
        metersPerUnit: Double,
        parts: [SimReadyPrimNode],
        joints: [SimReadyJointSpec],
        sourceFileBytes: [String: Int]
    ) {
        self.assetID = assetID
        self.upAxis = upAxis
        self.metersPerUnit = metersPerUnit
        self.parts = parts
        self.joints = joints
        self.sourceFileBytes = sourceFileBytes
    }
}

struct USDAPrimRecord {
    var primPath: String
    var parentPath: String?
    var typeName: String?
    var hasDef = false
    var isClass = false
    var extent: (min: SIMD3<Double>, max: SIMD3<Double>)?
    var pointsMin, pointsMax, translate, scale: SIMD3<Double>?
    var cubeSize, radius, height: Double?
    var geomAxis: String?
    var massKg, newtonMassKg, pxrMassKg: Double?
    var staticFriction, dynamicFriction, restitution: Double?
    var newtonStaticFriction, newtonDynamicFriction, newtonRestitution: Double?
    var physicsMaterialBinding, materialBinding: String?
    var jointBody0, jointBody1: String?
    var jointAxis, jointLocalPos0: SIMD3<Double>?
    var jointLowerLimit, jointUpperLimit: Double?
    var semanticClass, wikidataID: String?
    var purpose, visibility: String?

    var effectiveMassKg: Double? { newtonMassKg ?? massKg ?? pxrMassKg }
}

struct USDAStageState {
    var upAxis: SimReadyUpAxis?
    var metersPerUnit: Double?
    var prims: [String: USDAPrimRecord] = [:]
}

struct SimReadyMetadataFields {
    var semanticClass: String?
    var wikidataID: String?
}

struct SimReadyMetadataTable {
    var defaultFields = SimReadyMetadataFields()
    var byPrimPath: [String: SimReadyMetadataFields] = [:]

    static func parse(_ data: Data?) throws(BasaltError) -> SimReadyMetadataTable {
        guard let data else { return SimReadyMetadataTable() }
        guard !JSONNesting.containsZero(data),
              JSONNesting.depth(of: data) <= SimReadyUSDAParser.maxNestingDepth,
              let root = OrderedJSON.parse(data),
              case .object(let members) = root else {
            throw .invalidRequestStructure(details: "SimReady metadataJSON must be a valid JSON object")
        }
        var table = SimReadyMetadataTable()
        applyFields(from: members, into: &table.defaultFields)
        for member in members {
            if member.key == "semantics", case .object(let nested) = member.value {
                applyFields(from: nested, into: &table.defaultFields)
            } else if member.key == "prims" || member.key == "parts", case .object(let primMap) = member.value {
                ingestPrimMap(primMap, into: &table.byPrimPath)
            } else if member.key.hasPrefix("/"), case .object(let entry) = member.value {
                var fields = table.byPrimPath[member.key] ?? SimReadyMetadataFields()
                applyFields(from: entry, into: &fields)
                table.byPrimPath[member.key] = fields
            }
        }
        return table
    }

    func resolve(for primPath: String, inlineClass: String?, inlineWikidata: String?) -> (String?, String?) {
        let specific = byPrimPath[primPath]
        return (
            specific?.semanticClass ?? inlineClass ?? defaultFields.semanticClass,
            specific?.wikidataID ?? inlineWikidata ?? defaultFields.wikidataID
        )
    }

    private static func ingestPrimMap(
        _ members: [OrderedJSON.Member],
        into map: inout [String: SimReadyMetadataFields]
    ) {
        for member in members {
            guard case .object(let nested) = member.value else { continue }
            var fields = map[member.key] ?? SimReadyMetadataFields()
            applyFields(from: nested, into: &fields)
            map[member.key] = fields
        }
    }

    private static func applyFields(from members: [OrderedJSON.Member], into fields: inout SimReadyMetadataFields) {
        let classKeys: Set<String> = ["semantic:class", "semantic_class", "semanticClass", "class"]
        let wikiKeys: Set<String> = ["wikidata", "wikidata_id", "wikidataID"]
        for member in members {
            if classKeys.contains(member.key) {
                if let text = extractString(member.value) { fields.semanticClass = text }
            } else if wikiKeys.contains(member.key) {
                if let text = extractString(member.value) { fields.wikidataID = text }
            } else if member.key == "semantics", case .object(let nested) = member.value {
                applyFields(from: nested, into: &fields)
            }
        }
    }

    private static func extractString(_ json: OrderedJSON) -> String? {
        switch json {
        case .scalar(let raw):
            guard raw.hasPrefix("\""), raw.hasSuffix("\""), raw.count >= 2 else { return nil }
            let decoded = OrderedJSON.Reader.decoded(raw).trimmingCharacters(in: .whitespacesAndNewlines)
            return decoded.isEmpty ? nil : decoded
        case .array(let items):
            for item in items {
                if let text = extractString(item) { return text }
            }
            return nil
        case .object:
            return nil
        }
    }
}

enum SimReadySceneAssembler {
    static func assemble(
        assetID: String,
        stage: USDAStageState,
        metadata: SimReadyMetadataTable,
        sourceFileBytes: [String: Int]
    ) throws(BasaltError) -> SimReadySceneManifest {
        let upAxis = stage.upAxis ?? .y
        let mpu = stage.metersPerUnit ?? 1.0
        guard mpu.isFinite, mpu > 0 else {
            throw .invalidRequestStructure(details: "SimReady metersPerUnit must be finite and positive")
        }
        var normalizedStage = stage
        propagateOverChildPhysics(&normalizedStage)
        let joints = try buildJoints(stage: normalizedStage, metersPerUnit: mpu)
        var referencedBodies: Set<String> = []
        for joint in joints {
            if !joint.parentPrimPath.isEmpty { referencedBodies.insert(joint.parentPrimPath) }
            referencedBodies.insert(joint.childPrimPath)
        }
        let parts = try buildParts(
            stage: normalizedStage,
            metersPerUnit: mpu,
            metadata: metadata,
            referencedBodies: referencedBodies
        )
        return SimReadySceneManifest(
            assetID: assetID,
            upAxis: upAxis,
            metersPerUnit: mpu,
            parts: parts,
            joints: joints,
            sourceFileBytes: sourceFileBytes
        )
    }

    private static func buildJoints(
        stage: USDAStageState,
        metersPerUnit: Double
    ) throws(BasaltError) -> [SimReadyJointSpec] {
        var specs: [SimReadyJointSpec] = []
        for prim in stage.prims.values where prim.hasDef && !prim.isClass {
            guard let kind = jointKind(for: prim.typeName) else { continue }
            specs.append(try makeJointSpec(prim: prim, kind: kind, stage: stage, metersPerUnit: metersPerUnit))
        }
        specs.sort { $0.id < $1.id }
        return specs
    }

    private static func makeJointSpec(
        prim: USDAPrimRecord,
        kind: SimReadyJointKind,
        stage: USDAStageState,
        metersPerUnit: Double
    ) throws(BasaltError) -> SimReadyJointSpec {
        guard let rawChild = prim.jointBody1, !rawChild.isEmpty else {
            throw .invalidRequestStructure(details: "Joint '\(prim.primPath)' is missing physics:body1")
        }
        let child = resolveJointBodyPath(rawChild, stage: stage)
        let rawParent = prim.jointBody0 ?? ""
        let parent = rawParent.isEmpty ? "" : resolveJointBodyPath(rawParent, stage: stage)
        guard parent != child else {
            throw .invalidRequestStructure(details: "Joint '\(prim.primPath)' cannot connect prim to itself")
        }
        let scale = kind == .prismatic ? metersPerUnit : 1.0
        let lower = prim.jointLowerLimit.map { $0 * scale }
        let upper = prim.jointUpperLimit.map { $0 * scale }
        if let lower, !lower.isFinite {
            throw .invalidRequestStructure(details: "Joint '\(prim.primPath)' lowerLimit overflow")
        }
        if let upper, !upper.isFinite {
            throw .invalidRequestStructure(details: "Joint '\(prim.primPath)' upperLimit overflow")
        }
        if let lower, let upper, lower > upper {
            throw .invalidRequestStructure(details: "Joint '\(prim.primPath)' has lowerLimit \(lower) > upperLimit \(upper)")
        }
        let defaultAxis = kind == .fixed ? SIMD3<Double>.zero : SIMD3<Double>(1, 0, 0)
        let anchor = (prim.jointLocalPos0 ?? .zero) * metersPerUnit
        guard isFiniteVec3(anchor) else {
            throw .invalidRequestStructure(details: "Joint '\(prim.primPath)' localAnchor is non-finite")
        }
        var joint = SimReadyJointSpec(
            id: prim.primPath,
            kind: kind,
            parentPrimPath: parent,
            childPrimPath: child,
            axis: prim.jointAxis ?? defaultAxis,
            localAnchor: anchor
        ).withLimits(lower: lower, upper: upper)
        if kind == .revolute { joint.angularUnit = .degrees }
        return joint
    }

    private static func buildParts(
        stage: USDAStageState,
        metersPerUnit: Double,
        metadata: SimReadyMetadataTable,
        referencedBodies: Set<String>
    ) throws(BasaltError) -> [SimReadyPrimNode] {
        var geomBounds: [String: (min: SIMD3<Double>, max: SIMD3<Double>)] = [:]
        var partPrims: [USDAPrimRecord] = []
        for prim in stage.prims.values where prim.hasDef && !prim.isClass {
            if isInsideExcludedScope(prim.primPath) { continue }
            if isGeometryType(prim.typeName) {
                if isHiddenGuidePrim(prim), !referencedBodies.contains(prim.primPath) { continue }
                geomBounds[prim.primPath] = try worldBoundsMeters(of: prim, stage: stage, metersPerUnit: metersPerUnit)
                partPrims.append(prim)
            } else if prim.typeName == "Xform", isXformPart(prim, stage: stage, referencedBodies: referencedBodies) {
                partPrims.append(prim)
            }
        }
        partPrims.sort { $0.primPath < $1.primPath }
        var nodes: [SimReadyPrimNode] = []
        nodes.reserveCapacity(partPrims.count)
        for (index, prim) in partPrims.enumerated() {
            let bounds = try resolvedBounds(of: prim, stage: stage, geomBounds: geomBounds, metersPerUnit: metersPerUnit)
            let size = bounds.max - bounds.min
            let center = (bounds.min + bounds.max) * 0.5
            guard isFiniteVec3(size), isFiniteVec3(center) else {
                throw .invalidRequestStructure(details: "Prim '\(prim.primPath)' has non-finite bounds")
            }
            let (inlineClass, inlineWiki) = resolveInlineSemantics(for: prim.primPath, stage: stage)
            let (cls, wiki) = metadata.resolve(for: prim.primPath, inlineClass: inlineClass, inlineWikidata: inlineWiki)
            let node = SimReadyPrimNode(
                primPath: prim.primPath,
                partIndex: index,
                primitiveHint: primitiveHint(for: prim.typeName),
                sizeMeters: size,
                centerMeters: center
            ).withPhysics(massKg: prim.effectiveMassKg, material: resolveMaterial(for: prim, stage: stage))
                .withSemantics(semanticClass: cls, wikidataID: wiki)
            nodes.append(node)
        }
        return nodes
    }
}

extension SimReadySceneAssembler {
    private static func resolvedBounds(
        of prim: USDAPrimRecord,
        stage: USDAStageState,
        geomBounds: [String: (min: SIMD3<Double>, max: SIMD3<Double>)],
        metersPerUnit: Double
    ) throws(BasaltError) -> (min: SIMD3<Double>, max: SIMD3<Double>) {
        if let cached = geomBounds[prim.primPath] { return cached }
        if prim.extent != nil { return try worldBoundsMeters(of: prim, stage: stage, metersPerUnit: metersPerUnit) }
        let prefix = prim.primPath + "/"
        var lo = SIMD3<Double>(repeating: Double.infinity)
        var hi = SIMD3<Double>(repeating: -Double.infinity)
        var matched = false
        for (path, b) in geomBounds where path.hasPrefix(prefix) {
            lo = SIMD3(min(lo.x, b.min.x), min(lo.y, b.min.y), min(lo.z, b.min.z))
            hi = SIMD3(max(hi.x, b.max.x), max(hi.y, b.max.y), max(hi.z, b.max.z))
            matched = true
        }
        return matched ? (lo, hi) : try worldBoundsMeters(of: prim, stage: stage, metersPerUnit: metersPerUnit)
    }

    private static func worldBoundsMeters(
        of prim: USDAPrimRecord,
        stage: USDAStageState,
        metersPerUnit: Double
    ) throws(BasaltError) -> (min: SIMD3<Double>, max: SIMD3<Double>) {
        let (localCenter, localSize) = localGeometry(of: prim)
        var worldT = SIMD3<Double>.zero
        var worldS = SIMD3<Double>(1, 1, 1)
        for ancestor in ancestorChain(of: prim.primPath) {
            if let rec = stage.prims[ancestor] {
                worldT += worldS * (rec.translate ?? .zero)
                worldS *= rec.scale ?? SIMD3<Double>(1, 1, 1)
            }
        }
        let center = (worldT + worldS * localCenter) * metersPerUnit
        let half = SIMD3(abs(worldS.x), abs(worldS.y), abs(worldS.z)) * localSize * (0.5 * metersPerUnit)
        let lo = center - half
        let hi = center + half
        guard isFiniteVec3(lo), isFiniteVec3(hi) else {
            throw .invalidRequestStructure(details: "Transform overflow on prim '\(prim.primPath)'")
        }
        return (lo, hi)
    }

    private static func localGeometry(of prim: USDAPrimRecord) -> (center: SIMD3<Double>, size: SIMD3<Double>) {
        if let ext = prim.extent { return ((ext.min + ext.max) * 0.5, ext.max - ext.min) }
        switch prim.typeName {
        case "Cube":
            let s = prim.cubeSize ?? 2.0
            return (.zero, SIMD3(s, s, s))
        case "Sphere":
            let d = (prim.radius ?? 1.0) * 2.0
            return (.zero, SIMD3(d, d, d))
        case "Cylinder", "Cone":
            return (.zero, axialSize(axis: prim.geomAxis, diameter: (prim.radius ?? 1.0) * 2.0, height: prim.height ?? 2.0))
        case "Capsule":
            let d = (prim.radius ?? 1.0) * 2.0
            return (.zero, axialSize(axis: prim.geomAxis, diameter: d, height: (prim.height ?? 2.0) + d))
        case "Mesh":
            if let lo = prim.pointsMin, let hi = prim.pointsMax { return ((lo + hi) * 0.5, hi - lo) }
            return (.zero, SIMD3(1, 1, 1))
        default:
            return (.zero, SIMD3(1, 1, 1))
        }
    }

    private static func axialSize(axis: String?, diameter: Double, height: Double) -> SIMD3<Double> {
        switch axis {
        case "X": SIMD3(height, diameter, diameter)
        case "Y": SIMD3(diameter, height, diameter)
        default: SIMD3(diameter, diameter, height)
        }
    }

    private static func resolveMaterial(for prim: USDAPrimRecord, stage: USDAStageState) -> SimReadyPhysicsMaterial? {
        var bound: USDAPrimRecord?
        for ancestor in ancestorChain(of: prim.primPath).reversed() {
            if let rec = stage.prims[ancestor],
               let target = rec.physicsMaterialBinding ?? rec.materialBinding,
               let matPrim = stage.prims[target] {
                bound = matPrim
                break
            }
        }
        if bound == nil {
            bound = resolveChildMaterialPrim(for: prim.primPath, stage: stage)
        }
        let sf = prim.newtonStaticFriction ?? prim.staticFriction ?? bound?.newtonStaticFriction ?? bound?.staticFriction
        let df = prim.newtonDynamicFriction ?? prim.dynamicFriction ?? bound?.newtonDynamicFriction ?? bound?.dynamicFriction
        let r = prim.newtonRestitution ?? prim.restitution ?? bound?.newtonRestitution ?? bound?.restitution
        guard sf != nil || df != nil || r != nil else { return nil }
        return SimReadyPhysicsMaterial(staticFriction: sf ?? 0.0, dynamicFriction: df ?? 0.0, restitution: r ?? 0.0)
    }

    private static func isXformPart(
        _ prim: USDAPrimRecord,
        stage: USDAStageState,
        referencedBodies: Set<String>
    ) -> Bool {
        if isInsideExcludedScope(prim.primPath) { return false }
        let isJointBody = referencedBodies.contains(prim.primPath)
        if isHiddenGuidePrim(prim), !isJointBody { return false }
        if hasGeometryScopeParts(under: prim.primPath, stage: stage), !isJointBody { return false }
        if prim.extent != nil || prim.effectiveMassKg != nil || isJointBody { return true }
        let prefix = prim.primPath + "/"
        if stage.prims.values.contains(where: { $0.hasDef && !$0.isClass && $0.primPath.hasPrefix(prefix) && isGeometryType($0.typeName) }) {
            return false
        }
        return prim.scale != nil || prim.staticFriction != nil || prim.newtonStaticFriction != nil
    }

    static func ancestorChain(of primPath: String) -> [String] {
        var chain: [String] = []
        var current = ""
        for part in primPath.split(separator: "/") {
            current += "/\(part)"
            chain.append(current)
        }
        return chain
    }

    static func isGeometryType(_ typeName: String?) -> Bool {
        switch typeName {
        case "Mesh", "Cube", "Cylinder", "Sphere", "Capsule", "Cone": true
        default: false
        }
    }

    private static func jointKind(for typeName: String?) -> SimReadyJointKind? {
        switch typeName {
        case "PhysicsRevoluteJoint": .revolute
        case "PhysicsPrismaticJoint": .prismatic
        case "PhysicsFixedJoint": .fixed
        default: nil
        }
    }

    private static func primitiveHint(for typeName: String?) -> PartGroundPrimitive {
        switch typeName {
        case "Cylinder", "Capsule", "Cone": .cylinder
        case "Sphere": .ellipsoid
        default: .box
        }
    }

    private static func isFiniteVec3(_ v: SIMD3<Double>) -> Bool {
        v.x.isFinite && v.y.isFinite && v.z.isFinite
    }
}
