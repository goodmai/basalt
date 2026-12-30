import Foundation

public struct SimReadyArticulationPose: Sendable, Codable, Equatable {
    public let jointValues: [String: Double]
    public static let neutral = SimReadyArticulationPose(jointValues: [:])

    public init(jointValues: [String: Double]) {
        self.jointValues = jointValues
    }
}

public struct SimReadyPhysicsSidecar: Sendable, Codable, Equatable {
    public let assetID: String
    public let upAxis: SimReadyUpAxis
    public let metersPerUnit: Double
    public let partToPrim: [Int: String]
    public let joints: [SimReadyJointSpec]
    public let massesKg: [String: Double]
    public let materials: [String: SimReadyPhysicsMaterial]
    public let pose: SimReadyArticulationPose
    public let scaleFactorToMM: Double
}

public struct SimReadyScultaBundle: Sendable, Equatable {
    public let program: PartGroundProgram
    public let scultaSource: String
    public let scultaJSON: Data
    public let sidecar: SimReadyPhysicsSidecar

    public init(program: PartGroundProgram, scultaSource: String, scultaJSON: Data, sidecar: SimReadyPhysicsSidecar) {
        self.program = program
        self.scultaSource = scultaSource
        self.scultaJSON = scultaJSON
        self.sidecar = sidecar
    }
}

public enum SimReadyScultaCompiler {
    public static func validateArticulatedScene(
        _ manifest: SimReadySceneManifest,
        pose: SimReadyArticulationPose = .neutral
    ) throws(BasaltError) {
        _ = try SimReadyCompilerValidation.validateAndOrder(manifest, pose: pose)
    }

    public static func compile(
        _ manifest: SimReadySceneManifest,
        pose: SimReadyArticulationPose = .neutral
    ) throws(BasaltError) -> SimReadyScultaBundle {
        let validated = try SimReadyCompilerValidation.validateAndOrder(manifest, pose: pose)
        let laidOut = try SimReadyCompilerLayout.articulateAndScale(
            manifest: manifest,
            validated: validated,
            pose: pose
        )
        let scultaJSON: Data
        do {
            scultaJSON = try PartGroundCore.renderScultaJSON(laidOut.program)
        } catch {
            throw .invalidRequestStructure(details: "Sculta JSON rendering failed: \(error)")
        }
        let scultaSource = try ScultaScene.render(scultaJSON)
        return SimReadyScultaBundle(
            program: laidOut.program,
            scultaSource: scultaSource,
            scultaJSON: scultaJSON,
            sidecar: laidOut.sidecar
        )
    }

    public static func encodeSidecarJSON(_ sidecar: SimReadyPhysicsSidecar) throws(BasaltError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .throw
        do {
            return try encoder.encode(sidecar)
        } catch {
            throw .invalidRequestStructure(details: "SimReady sidecar JSON encoding failed: \(error.localizedDescription)")
        }
    }

    public static func decodeSidecarJSON(_ data: Data) throws(BasaltError) -> SimReadyPhysicsSidecar {
        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .throw
        do {
            return try decoder.decode(SimReadyPhysicsSidecar.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "SimReady sidecar JSON decoding failed: \(error.localizedDescription)")
        }
    }
}

private struct ValidatedSimReadyScene {
    let sortedParts: [SimReadyPrimNode]
    let partsByPrim: [String: SimReadyPrimNode]
    let jointByChild: [String: SimReadyJointSpec]
    let orderedPrims: [String]
}

private enum SimReadyCompilerValidation {
    static let axisEpsilonSquared = 1e-18

    static func validateAndOrder(
        _ manifest: SimReadySceneManifest,
        pose: SimReadyArticulationPose
    ) throws(BasaltError) -> ValidatedSimReadyScene {
        guard !manifest.assetID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "SimReady manifest assetID must not be empty")
        }
        guard manifest.metersPerUnit.isFinite, manifest.metersPerUnit > 0.0 else {
            throw .invalidRequestStructure(details: "SimReady manifest metersPerUnit must be finite and positive")
        }
        guard (1...PartGroundCore.maxParts).contains(manifest.parts.count) else {
            throw .invalidRequestStructure(details: "SimReady manifest parts count \(manifest.parts.count) must be in 1...\(PartGroundCore.maxParts)")
        }
        let partsByPrim = try validateParts(manifest.parts)
        let (jointsByID, jointByChild) = try SimReadyJointGraphValidator.validateJoints(manifest.joints, partsByPrim: partsByPrim)
        let sortedParts = manifest.parts.sorted { $0.partIndex < $1.partIndex }
        let orderedPrims = try SimReadyJointGraphValidator.topologicalPrimOrder(sortedParts: sortedParts, jointByChild: jointByChild)
        try SimReadyJointGraphValidator.validatePose(pose, jointsByID: jointsByID)
        return ValidatedSimReadyScene(
            sortedParts: sortedParts,
            partsByPrim: partsByPrim,
            jointByChild: jointByChild,
            orderedPrims: orderedPrims
        )
    }

    private static func validateParts(_ parts: [SimReadyPrimNode]) throws(BasaltError) -> [String: SimReadyPrimNode] {
        var partsByPrim: [String: SimReadyPrimNode] = [:]
        var seenIndices: Set<Int> = []
        partsByPrim.reserveCapacity(parts.count)
        seenIndices.reserveCapacity(parts.count)
        for part in parts {
            try validatePartFields(part)
            guard partsByPrim[part.primPath] == nil else {
                throw .invalidRequestStructure(details: "Duplicate SimReady primPath '\(part.primPath)'")
            }
            guard seenIndices.insert(part.partIndex).inserted else {
                throw .invalidRequestStructure(details: "Duplicate SimReady partIndex \(part.partIndex)")
            }
            partsByPrim[part.primPath] = part
        }
        return partsByPrim
    }

    private static func validatePartFields(_ part: SimReadyPrimNode) throws(BasaltError) {
        guard !part.primPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "SimReady part primPath must not be empty")
        }
        guard part.partIndex >= 0 else {
            throw .invalidRequestStructure(details: "SimReady partIndex \(part.partIndex) must be non-negative")
        }
        guard isPositiveFiniteVector(part.sizeMeters) else {
            throw .invalidRequestStructure(details: "SimReady part '\(part.primPath)' sizeMeters must be finite and positive")
        }
        guard isFiniteVector(part.centerMeters) else {
            throw .invalidRequestStructure(details: "SimReady part '\(part.primPath)' centerMeters must be finite")
        }
        try validatePartPhysics(part)
    }

    private static func validatePartPhysics(_ part: SimReadyPrimNode) throws(BasaltError) {
        if let mass = part.massKg {
            guard mass.isFinite, mass >= 0.0 else {
                throw .invalidRequestStructure(details: "SimReady part '\(part.primPath)' massKg must be finite and non-negative")
            }
        }
        if let material = part.material {
            guard material.staticFriction.isFinite, material.staticFriction >= 0.0,
                  material.dynamicFriction.isFinite, material.dynamicFriction >= 0.0,
                  material.restitution.isFinite, material.restitution >= 0.0 else {
                throw .invalidRequestStructure(details: "SimReady part '\(part.primPath)' physics material must be finite and non-negative")
            }
        }
    }

    static func isFiniteVector(_ v: SIMD3<Double>) -> Bool {
        v.x.isFinite && v.y.isFinite && v.z.isFinite
    }

    static func isPositiveFiniteVector(_ v: SIMD3<Double>) -> Bool {
        isFiniteVector(v) && v.x > 0.0 && v.y > 0.0 && v.z > 0.0
    }
}

private enum SimReadyJointGraphValidator {
    static func validateJoints(
        _ joints: [SimReadyJointSpec],
        partsByPrim: [String: SimReadyPrimNode]
    ) throws(BasaltError) -> ([String: SimReadyJointSpec], [String: SimReadyJointSpec]) {
        var jointsByID: [String: SimReadyJointSpec] = [:]
        var jointByChild: [String: SimReadyJointSpec] = [:]
        jointsByID.reserveCapacity(joints.count)
        jointByChild.reserveCapacity(joints.count)
        for joint in joints {
            guard !joint.id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidRequestStructure(details: "SimReady joint id must not be empty")
            }
            guard jointsByID[joint.id] == nil else {
                throw .invalidRequestStructure(details: "Duplicate SimReady joint id '\(joint.id)'")
            }
            try validateJointEndpoints(joint, partsByPrim: partsByPrim, jointByChild: jointByChild)
            try validateJointKinematics(joint)
            jointsByID[joint.id] = joint
            jointByChild[joint.childPrimPath] = joint
        }
        return (jointsByID, jointByChild)
    }

    private static func validateJointEndpoints(
        _ joint: SimReadyJointSpec,
        partsByPrim: [String: SimReadyPrimNode],
        jointByChild: [String: SimReadyJointSpec]
    ) throws(BasaltError) {
        guard partsByPrim[joint.parentPrimPath] != nil else {
            throw .invalidRequestStructure(details: "SimReady joint '\(joint.id)' references missing parent prim '\(joint.parentPrimPath)'")
        }
        guard partsByPrim[joint.childPrimPath] != nil else {
            throw .invalidRequestStructure(details: "SimReady joint '\(joint.id)' references missing child prim '\(joint.childPrimPath)'")
        }
        guard joint.parentPrimPath != joint.childPrimPath else {
            throw .invalidRequestStructure(details: "SimReady joint '\(joint.id)' cannot link prim '\(joint.parentPrimPath)' to itself")
        }
        guard jointByChild[joint.childPrimPath] == nil else {
            throw .invalidRequestStructure(details: "SimReady prim '\(joint.childPrimPath)' has multiple parent joints")
        }
    }

    private static func validateJointKinematics(_ joint: SimReadyJointSpec) throws(BasaltError) {
        guard SimReadyCompilerValidation.isFiniteVector(joint.localAnchor),
              SimReadyCompilerValidation.isFiniteVector(joint.axis) else {
            throw .invalidRequestStructure(details: "SimReady joint '\(joint.id)' axis and localAnchor must be finite")
        }
        switch joint.kind {
        case .revolute, .prismatic:
            let normSq = SimReadyRigidTransform.dot(joint.axis, joint.axis)
            guard normSq.isFinite, normSq > SimReadyCompilerValidation.axisEpsilonSquared else {
                throw .invalidRequestStructure(details: "SimReady joint '\(joint.id)' requires a non-zero finite axis")
            }
        case .fixed:
            break
        }
        if let lower = joint.lowerLimit, !lower.isFinite {
            throw .invalidRequestStructure(details: "SimReady joint '\(joint.id)' lowerLimit must be finite")
        }
        if let upper = joint.upperLimit, !upper.isFinite {
            throw .invalidRequestStructure(details: "SimReady joint '\(joint.id)' upperLimit must be finite")
        }
        if let lower = joint.lowerLimit, let upper = joint.upperLimit, lower > upper {
            throw .invalidRequestStructure(details: "SimReady joint '\(joint.id)' lowerLimit exceeds upperLimit")
        }
    }

    static func topologicalPrimOrder(
        sortedParts: [SimReadyPrimNode],
        jointByChild: [String: SimReadyJointSpec]
    ) throws(BasaltError) -> [String] {
        var childrenByParent: [String: [String]] = [:]
        var queue: [String] = []
        queue.reserveCapacity(sortedParts.count)
        for part in sortedParts {
            if let joint = jointByChild[part.primPath] {
                childrenByParent[joint.parentPrimPath, default: []].append(part.primPath)
            } else {
                queue.append(part.primPath)
            }
        }
        var ordered: [String] = []
        ordered.reserveCapacity(sortedParts.count)
        var head = 0
        while head < queue.count {
            let current = queue[head]
            head += 1
            ordered.append(current)
            if let children = childrenByParent[current] {
                for child in children { queue.append(child) }
            }
        }
        guard ordered.count == sortedParts.count else {
            throw .invalidRequestStructure(details: "Cyclic joint graph detected in SimReady manifest")
        }
        return ordered
    }

    static func validatePose(
        _ pose: SimReadyArticulationPose,
        jointsByID: [String: SimReadyJointSpec]
    ) throws(BasaltError) {
        for (jointID, value) in pose.jointValues {
            guard let joint = jointsByID[jointID] else {
                throw .invalidRequestStructure(details: "Pose references unknown SimReady joint '\(jointID)'")
            }
            guard value.isFinite else {
                throw .invalidRequestStructure(details: "Pose value for joint '\(jointID)' must be finite")
            }
            if joint.kind == .fixed, value != 0.0 {
                throw .invalidRequestStructure(details: "Fixed joint '\(jointID)' cannot be articulated to \(value)")
            }
            if let lower = joint.lowerLimit, value < lower {
                throw .invalidRequestStructure(details: "Pose value \(value) for joint '\(jointID)' is below lowerLimit \(lower)")
            }
            if let upper = joint.upperLimit, value > upper {
                throw .invalidRequestStructure(details: "Pose value \(value) for joint '\(jointID)' exceeds upperLimit \(upper)")
            }
        }
    }
}

private struct SimReadyRigidTransform {
    let c0: SIMD3<Double>
    let c1: SIMD3<Double>
    let c2: SIMD3<Double>
    let translation: SIMD3<Double>

    static let identity = SimReadyRigidTransform(
        c0: SIMD3(1.0, 0.0, 0.0),
        c1: SIMD3(0.0, 1.0, 0.0),
        c2: SIMD3(0.0, 0.0, 1.0),
        translation: .zero
    )

    func rotate(_ v: SIMD3<Double>) -> SIMD3<Double> {
        c0 * v.x + c1 * v.y + c2 * v.z
    }

    func apply(_ p: SIMD3<Double>) -> SIMD3<Double> {
        rotate(p) + translation
    }

    func composed(with joint: SimReadyJointSpec, value: Double, upAxis: SimReadyUpAxis) -> SimReadyRigidTransform {
        switch joint.kind {
        case .fixed:
            return self
        case .prismatic:
            let worldAxis = rotate(Self.normalizedUnit(Self.normalizeVector(joint.axis, upAxis: upAxis)))
            return SimReadyRigidTransform(c0: c0, c1: c1, c2: c2, translation: translation + worldAxis * value)
        case .revolute:
            let radians = joint.angularUnit == .degrees ? value * (.pi / 180) : value
            let worldAxis = rotate(Self.normalizedUnit(Self.normalizeVector(joint.axis, upAxis: upAxis)))
            let anchor = apply(Self.normalizeVector(joint.localAnchor, upAxis: upAxis))
            return SimReadyRigidTransform(
                c0: Self.rodrigues(c0, axis: worldAxis, angle: radians),
                c1: Self.rodrigues(c1, axis: worldAxis, angle: radians),
                c2: Self.rodrigues(c2, axis: worldAxis, angle: radians),
                translation: anchor + Self.rodrigues(translation - anchor, axis: worldAxis, angle: radians)
            )
        }
    }

    static func dot(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double {
        a.x * b.x + a.y * b.y + a.z * b.z
    }

    static func cross(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
    }

    static func normalizedUnit(_ v: SIMD3<Double>) -> SIMD3<Double> {
        v * (1.0 / sqrt(dot(v, v)))
    }

    static func rodrigues(_ v: SIMD3<Double>, axis: SIMD3<Double>, angle: Double) -> SIMD3<Double> {
        let c = cos(angle)
        let s = sin(angle)
        return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0 - c))
    }

    static func normalizeVector(_ v: SIMD3<Double>, upAxis: SimReadyUpAxis) -> SIMD3<Double> {
        switch upAxis {
        case .y: SIMD3(v.x, -v.z, v.y)
        case .z: v
        }
    }

    static func normalizeExtent(_ v: SIMD3<Double>, upAxis: SimReadyUpAxis) -> SIMD3<Double> {
        switch upAxis {
        case .y: SIMD3(v.x, v.z, v.y)
        case .z: v
        }
    }
}

private enum SimReadyCompilerLayout {
    static func articulateAndScale(
        manifest: SimReadySceneManifest,
        validated: ValidatedSimReadyScene,
        pose: SimReadyArticulationPose
    ) throws(BasaltError) -> (program: PartGroundProgram, sidecar: SimReadyPhysicsSidecar) {
        let transforms = computeTransforms(
            orderedPrims: validated.orderedPrims,
            jointByChild: validated.jointByChild,
            pose: pose,
            upAxis: manifest.upAxis
        )
        var restSizes: [SIMD3<Double>] = []
        var restCenters: [SIMD3<Double>] = []
        var articulated: [SIMD3<Double>] = []
        restSizes.reserveCapacity(validated.sortedParts.count)
        restCenters.reserveCapacity(validated.sortedParts.count)
        articulated.reserveCapacity(validated.sortedParts.count)
        for part in validated.sortedParts {
            let size = SimReadyRigidTransform.normalizeExtent(part.sizeMeters, upAxis: manifest.upAxis)
            let center = SimReadyRigidTransform.normalizeVector(part.centerMeters, upAxis: manifest.upAxis)
            let moved = (transforms[part.primPath] ?? .identity).apply(center)
            guard SimReadyCompilerValidation.isFiniteVector(moved) else {
                throw .invalidRequestStructure(details: "Articulated center overflow for prim '\(part.primPath)'")
            }
            restSizes.append(size)
            restCenters.append(center)
            articulated.append(moved)
        }
        let grounded = try groundCenters(restSizes: restSizes, restCenters: restCenters, articulated: articulated)
        let scale = try computeUniformScale(sizes: restSizes, centers: grounded)
        let program = try SimReadyScultaQuantizer.buildProgram(
            validated: validated,
            sizes: restSizes,
            centers: grounded,
            scale: scale
        )
        let sidecar = SimReadyScultaQuantizer.buildSidecar(
            manifest: manifest,
            sortedParts: validated.sortedParts,
            pose: pose,
            scaleFactorToMM: scale
        )
        return (program, sidecar)
    }

    private static func computeTransforms(
        orderedPrims: [String],
        jointByChild: [String: SimReadyJointSpec],
        pose: SimReadyArticulationPose,
        upAxis: SimReadyUpAxis
    ) -> [String: SimReadyRigidTransform] {
        var transforms: [String: SimReadyRigidTransform] = [:]
        transforms.reserveCapacity(orderedPrims.count)
        for primPath in orderedPrims {
            if let joint = jointByChild[primPath] {
                let parent = transforms[joint.parentPrimPath] ?? .identity
                transforms[primPath] = parent.composed(with: joint, value: pose.jointValues[joint.id] ?? 0.0, upAxis: upAxis)
            } else {
                transforms[primPath] = .identity
            }
        }
        return transforms
    }

    private static func groundCenters(
        restSizes: [SIMD3<Double>],
        restCenters: [SIMD3<Double>],
        articulated: [SIMD3<Double>]
    ) throws(BasaltError) -> [SIMD3<Double>] {
        var restMinBottomZ = Double.greatestFiniteMagnitude
        for index in restSizes.indices {
            let bottom = restCenters[index].z - restSizes[index].z * 0.5
            guard bottom.isFinite else {
                throw .invalidRequestStructure(details: "Non-finite vertical extent during grounding")
            }
            if bottom < restMinBottomZ { restMinBottomZ = bottom }
        }
        let restLift = restMinBottomZ < 0.0 ? -restMinBottomZ : 0.0
        var lifted: [SIMD3<Double>] = []
        lifted.reserveCapacity(articulated.count)
        var minZ = Double.greatestFiniteMagnitude
        for center in articulated {
            let z = center.z + restLift
            guard z.isFinite else {
                throw .invalidRequestStructure(details: "Ground shift overflowed vertical coordinate")
            }
            if z < minZ { minZ = z }
            lifted.append(SIMD3(center.x, center.y, z))
        }
        guard minZ < 0.0 else { return lifted }
        let extraLift = -minZ
        for index in lifted.indices {
            let z = lifted[index].z + extraLift
            guard z.isFinite else {
                throw .invalidRequestStructure(details: "Ground adjustment overflowed vertical coordinate")
            }
            lifted[index] = SIMD3(lifted[index].x, lifted[index].y, z)
        }
        return lifted
    }

    private static func computeUniformScale(sizes: [SIMD3<Double>], centers: [SIMD3<Double>]) throws(BasaltError) -> Double {
        var maxSize = 0.0
        for size in sizes { maxSize = max(maxSize, max(size.x, max(size.y, size.z))) }
        var maxAbsCenter = 0.0
        for center in centers { maxAbsCenter = max(maxAbsCenter, max(abs(center.x), max(abs(center.y), abs(center.z)))) }
        var scale = 1000.0
        if maxSize > 1.0 { scale = min(scale, 1000.0 / maxSize) }
        if maxAbsCenter > 0.0 { scale = min(scale, 10_000.0 / maxAbsCenter) }
        guard scale.isFinite, scale > 0.0 else {
            throw .invalidRequestStructure(details: "Unable to compute finite positive Sculta fit scale")
        }
        return scale
    }
}

private enum SimReadyScultaQuantizer {
    static func buildProgram(
        validated: ValidatedSimReadyScene,
        sizes: [SIMD3<Double>],
        centers: [SIMD3<Double>],
        scale: Double
    ) throws(BasaltError) -> PartGroundProgram {
        var parts: [PartGroundPart] = []
        parts.reserveCapacity(validated.sortedParts.count)
        for index in validated.sortedParts.indices {
            let node = validated.sortedParts[index]
            let sizeMM = try quantizeSize(sizes[index], scale: scale)
            let centerMM = try quantizeCenter(centers[index], scale: scale)
            var parentID: String?
            if let joint = validated.jointByChild[node.primPath],
               let parentNode = validated.partsByPrim[joint.parentPrimPath] {
                parentID = "part\(parentNode.partIndex)"
            }
            parts.append(PartGroundPart(id: "part\(node.partIndex)", primitive: node.primitiveHint, size: sizeMM, center: centerMM, parentID: parentID))
        }
        return PartGroundProgram(parts: parts)
    }

    static func buildSidecar(
        manifest: SimReadySceneManifest,
        sortedParts: [SimReadyPrimNode],
        pose: SimReadyArticulationPose,
        scaleFactorToMM: Double
    ) -> SimReadyPhysicsSidecar {
        var partToPrim: [Int: String] = [:]
        var massesKg: [String: Double] = [:]
        var materials: [String: SimReadyPhysicsMaterial] = [:]
        partToPrim.reserveCapacity(sortedParts.count)
        for node in sortedParts {
            partToPrim[node.partIndex] = node.primPath
            if let mass = node.massKg { massesKg[node.primPath] = mass }
            if let material = node.material { materials[node.primPath] = material }
        }
        return SimReadyPhysicsSidecar(
            assetID: manifest.assetID,
            upAxis: manifest.upAxis,
            metersPerUnit: manifest.metersPerUnit,
            partToPrim: partToPrim,
            joints: manifest.joints,
            massesKg: massesKg,
            materials: materials,
            pose: pose,
            scaleFactorToMM: scaleFactorToMM
        )
    }

    private static func quantizeSize(_ size: SIMD3<Double>, scale: Double) throws(BasaltError) -> SIMD3<Int> {
        let sx = size.x * scale
        let sy = size.y * scale
        let sz = size.z * scale
        guard sx.isFinite, sy.isFinite, sz.isFinite else {
            throw .invalidRequestStructure(details: "Scaled part size overflowed finite bounds")
        }
        return SIMD3(
            Int(min(1000.0, max(1.0, sx.rounded()))),
            Int(min(1000.0, max(1.0, sy.rounded()))),
            Int(min(1000.0, max(1.0, sz.rounded())))
        )
    }

    private static func quantizeCenter(_ center: SIMD3<Double>, scale: Double) throws(BasaltError) -> SIMD3<Int> {
        let cx = center.x * scale
        let cy = center.y * scale
        let cz = center.z * scale
        guard cx.isFinite, cy.isFinite, cz.isFinite else {
            throw .invalidRequestStructure(details: "Scaled part center overflowed finite bounds")
        }
        return SIMD3(
            Int(min(10_000.0, max(-10_000.0, cx.rounded()))),
            Int(min(10_000.0, max(-10_000.0, cy.rounded()))),
            Int(min(10_000.0, max(0.0, cz.rounded())))
        )
    }
}
