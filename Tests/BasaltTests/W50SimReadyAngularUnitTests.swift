import BasaltCore
import Foundation
import Testing

@Suite("SimReady angular units (#1810)")
struct W50SimReadyAngularUnitTests {
    private static let doorID = "/RootNode/Joints/joint_door_01_joint_00"

    private static func dishwasherWithOffsetCenter() throws -> SimReadySceneManifest {
        let base = LiveDishwasherFixtures.baseUSDA.replacingOccurrences(of: "0.2692890465", with: "0.4692890465")
        return try SimReadyUSDAParser.parse(
            assetID: LiveDishwasherFixtures.assetPath,
            baseUSDA: base,
            physicsUSDA: LiveDishwasherFixtures.physicsUSDA,
            newtonUSDA: LiveDishwasherFixtures.newtonUSDA,
            metadataJSON: nil
        )
    }

    private static func legacy(_ scene: SimReadySceneManifest, door: SimReadyJointSpec) throws -> SimReadySceneManifest {
        let radians = SimReadyJointSpec(
            id: door.id, kind: door.kind, parentPrimPath: door.parentPrimPath, childPrimPath: door.childPrimPath,
            axis: door.axis, localAnchor: door.localAnchor
        ).withLimits(lower: 0, upper: .pi / 2)
        let encoded = try JSONEncoder().encode(radians)
        #expect(!String(decoding: encoded, as: UTF8.self).contains("angularUnit"))
        let old = try JSONDecoder().decode(SimReadyJointSpec.self, from: encoded)
        #expect(old.angularUnit == nil)
        return SimReadySceneManifest(
            assetID: scene.assetID, upAxis: scene.upAxis, metersPerUnit: scene.metersPerUnit, parts: scene.parts,
            joints: scene.joints.map { $0.id == door.id ? old : $0 }, sourceFileBytes: scene.sourceFileBytes
        )
    }

    @Test("Off-axis USDA degree poses match the legacy radian geometry after a manifest round trip", arguments: [45.0, 90.0])
    func articulatedDoor(degrees: Double) throws {
        let encoded = try JSONEncoder().encode(Self.dishwasherWithOffsetCenter())
        let scene = try JSONDecoder().decode(SimReadySceneManifest.self, from: encoded)
        let door = try #require(scene.joints.first { $0.id == Self.doorID })
        #expect(door.angularUnit == .degrees)
        #expect(door.upperLimit == 90)
        #expect(scene.joints.filter { $0.kind != .revolute }.allSatisfy { $0.angularUnit == nil })
        let native = try Self.legacy(scene, door: door)
        let authored = try SimReadyScultaCompiler.compile(scene, pose: .init(jointValues: [door.id: degrees]))
        let original = try SimReadyScultaCompiler.compile(scene, pose: .neutral)
        let radians = try SimReadyScultaCompiler.compile(native, pose: .init(jointValues: [door.id: degrees * .pi / 180]))
        #expect(authored.scultaSource != original.scultaSource)
        #expect(authored.scultaSource == radians.scultaSource)
        #expect(throws: BasaltError.self) {
            _ = try SimReadyScultaCompiler.compile(scene, pose: .init(jointValues: [door.id: 91]))
        }
        #expect(throws: BasaltError.self) {
            _ = try SimReadyScultaCompiler.compile(native, pose: .init(jointValues: [door.id: 45]))
        }
    }
}
