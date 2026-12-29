import Foundation
import Testing
@testable import BasaltCore

@Suite("W48Monograph9WorldsTests")
struct W48Monograph9WorldsTests {
    @Test("Gaussian4DSplatSpec evaluates temporal transport, Gaussian opacity decay, curvature, and extreme-time underflow safely")
    func gaussian4DTemporalEvaluationAndOpacityDecay() throws {
        let q = try World4DQuaternion(w: 2.0, x: 0.0, y: 0.0, z: 2.0)
        let splat = try Gaussian4DSplatSpec(
            position: WorldVec3(x: 1.0, y: 2.0, z: 3.0),
            velocity: WorldVec3(x: 1.5, y: -0.5, z: 0.25),
            temporal: try Gaussian4DTemporalWindow(center: 2.0, scale: 0.5),
            rotation: q,
            logScales: WorldVec3(x: 0.0, y: Foundation.log(2.0), z: Foundation.log(0.5)),
            appearance: try Gaussian4DAppearance(opacity: 0.8, shDC: WorldVec3(x: 0.3, y: 0.6, z: 0.9))
        )
        #expect(splat.temporalCenter == 2.0)
        #expect(splat.temporalScale == 0.5)
        #expect(splat.opacity == 0.8)
        #expect(splat.shDC == WorldVec3(x: 0.3, y: 0.6, z: 0.9))

        let peak = try splat.evaluate(at: 2.0)
        #expect(peak.position == WorldVec3(x: 1.0, y: 2.0, z: 3.0))
        #expect(Swift.abs(peak.temporalWeight - 1.0) < 1e-12)
        #expect(Swift.abs(peak.effectiveOpacity - 0.8) < 1e-12)
        #expect(Swift.abs(peak.temporalCurvature - (-3.2)) < 1e-12)
        #expect(Swift.abs(peak.scales.x - 1.0) < 1e-12)
        #expect(Swift.abs(peak.scales.y - 2.0) < 1e-12)
        #expect(Swift.abs(peak.scales.z - 0.5) < 1e-12)

        let oneSigma = try splat.evaluate(at: 2.5)
        let expectedOneSigmaWeight = Foundation.exp(-0.5)
        #expect(Swift.abs(oneSigma.position.x - 1.75) < 1e-12)
        #expect(Swift.abs(oneSigma.position.y - 1.75) < 1e-12)
        #expect(Swift.abs(oneSigma.position.z - 3.125) < 1e-12)
        #expect(Swift.abs(oneSigma.temporalWeight - expectedOneSigmaWeight) < 1e-12)
        #expect(Swift.abs(oneSigma.effectiveOpacity - 0.8 * expectedOneSigmaWeight) < 1e-12)
        #expect(Swift.abs(oneSigma.temporalCurvature) < 1e-12)

        let twoSigmaBefore = try splat.evaluate(at: 1.0)
        #expect(Swift.abs(twoSigmaBefore.temporalWeight - Foundation.exp(-2.0)) < 1e-12)
        #expect(twoSigmaBefore.temporalCurvature > 0.0)

        let farFuture = try splat.evaluate(at: 1_000.0)
        #expect(farFuture.temporalWeight == 0.0)
        #expect(farFuture.effectiveOpacity == 0.0)
        #expect(farFuture.temporalCurvature == 0.0)
    }

    @Test("Gaussian4DSplatSpec memory budget estimator and strict weak-order back-to-front sorting")
    func gaussian4DMemoryBudgetAndBackToFrontSorting() throws {
        let fp32SH0 = try Gaussian4DSplatSpec.estimateMemoryBudget(splatCount: 1_000, shDegree: 0, precision: .fp32)
        let fp16SH0 = try Gaussian4DSplatSpec.estimateMemoryBudget(splatCount: 1_000, shDegree: 0, precision: .fp16)
        let svqSH0 = try Gaussian4DSplatSpec.estimateMemoryBudget(splatCount: 1_000, shDegree: 0, precision: .svq4Bit)
        #expect(fp32SH0.bytesPerSplat == 76)
        #expect(fp16SH0.bytesPerSplat == 46)
        #expect(svqSH0.bytesPerSplat == 24)
        #expect(svqSH0.totalBytes == 24_000)
        #expect(svqSH0.fitsWithin(budgetBytes: 24_000))
        #expect(!svqSH0.fitsWithin(budgetBytes: 23_999))
        #expect(!svqSH0.fitsWithin(budgetBytes: -1))

        let fp32SH3 = try Gaussian4DSplatSpec.estimateMemoryBudget(splatCount: 1_048_576, shDegree: 3, precision: .fp32)
        let svqSH3 = try Gaussian4DSplatSpec.estimateMemoryBudget(splatCount: 1_048_576, shDegree: 3, precision: .svq4Bit)
        #expect(fp32SH3.bytesPerSplat == 256)
        #expect(Swift.abs(fp32SH3.megabytes - 256.0) < 1e-9)
        #expect(svqSH3.bytesPerSplat == 46)

        #expect(throws: BasaltError.self) { _ = try Gaussian4DSplatSpec.estimateMemoryBudget(splatCount: -1, shDegree: 0, precision: .fp16) }
        #expect(throws: BasaltError.self) { _ = try Gaussian4DSplatSpec.estimateMemoryBudget(splatCount: 10, shDegree: 4, precision: .fp16) }
        #expect(throws: BasaltError.self) { _ = try Gaussian4DSplatSpec.estimateMemoryBudget(splatCount: Int.max, shDegree: 3, precision: .fp32) }

        let near = try Self.makeStaticSplat(position: WorldVec3(x: 0, y: 0, z: 2), colorR: 0.1)
        let tieFirst = try Self.makeStaticSplat(position: WorldVec3(x: 3, y: 0, z: 4), colorR: 0.2)
        let tieSecond = try Self.makeStaticSplat(position: WorldVec3(x: -3, y: 0, z: 4), colorR: 0.3)
        let far = try Self.makeStaticSplat(position: WorldVec3(x: 0, y: 0, z: 10), colorR: 0.4)
        let sorted = try Gaussian4DSplatSpec.evaluateAndSortBackToFront(
            splats: [near, tieFirst, tieSecond, far],
            at: 0.0,
            cameraPosition: WorldVec3(x: 0, y: 0, z: 0)
        )
        #expect(sorted.map(\.shDC.x) == [0.4, 0.2, 0.3, 0.1])
    }

    @Test("World4DQuaternion normalizes non-singular inputs, yields exact SO(3) matrices, and fails closed on singular or non-finite inputs")
    func quaternionNormalizationRotationAndSingularRejection() throws {
        let q = try World4DQuaternion(w: 1e200, x: 0.0, y: 0.0, z: 1e200)
        let rot = q.rotationMatrix()
        #expect(rot.orthogonalityError < 1e-14)
        #expect(Swift.abs(rot.determinant - 1.0) < 1e-14)
        let rotated = rot.multiplying(WorldVec3(x: 1.0, y: 0.0, z: 0.0))
        #expect(Swift.abs(rotated.x) < 1e-14)
        #expect(Swift.abs(rotated.y - 1.0) < 1e-14)
        #expect(Swift.abs(rotated.z) < 1e-14)

        let negQ = try World4DQuaternion(w: -q.w, x: -q.x, y: -q.y, z: -q.z)
        #expect(q.angularDistance(to: negQ) < 1e-14)
        #expect(Swift.abs(World4DQuaternion.identity.angularDistance(to: q) - (.pi / 2.0)) < 1e-14)

        #expect(throws: BasaltError.self) { _ = try World4DQuaternion(w: 0, x: 0, y: 0, z: 0) }
        #expect(throws: BasaltError.self) { _ = try World4DQuaternion(w: 1e-13, x: 0, y: 0, z: 0) }
        #expect(throws: BasaltError.self) { _ = try World4DQuaternion(w: .nan, x: 0, y: 0, z: 0) }
        #expect(throws: BasaltError.self) { _ = try World4DQuaternion(w: .infinity, x: 0, y: 0, z: 0) }
    }
}

extension W48Monograph9WorldsTests {
    @Test("World4DCameraConsistencyCore validates SE(3) orthogonality and rejects reflections, shear, and non-finite poses")
    func cameraSE3OrthogonalityAndBadDeterminantRejection() throws {
        let validPose = World4DCameraExtrinsics(
            rotation: try World4DQuaternion(w: Foundation.cos(0.3), x: 0, y: Foundation.sin(0.3), z: 0).rotationMatrix(),
            translation: WorldVec3(x: 1.0, y: -2.0, z: 3.0),
            timestamp: 0.0
        )
        let ok = World4DCameraConsistencyCore.validateSE3(validPose)
        #expect(ok.isValid)
        #expect(ok.isFinite)
        #expect((ok.orthogonalityError ?? 1.0) < 1e-14)
        #expect(Swift.abs((ok.determinant ?? 0.0) - 1.0) < 1e-14)
        #expect(ok.failureReason == nil)
        try World4DCameraConsistencyCore.requireValidSE3(validPose)

        let reflection = World4DCameraExtrinsics(
            rotation: World4DMatrix3x3(row0: WorldVec3(x: 1, y: 0, z: 0), row1: WorldVec3(x: 0, y: 1, z: 0), row2: WorldVec3(x: 0, y: 0, z: -1)),
            translation: WorldVec3(x: 0, y: 0, z: 0),
            timestamp: 0.0
        )
        let reflReport = World4DCameraConsistencyCore.validateSE3(reflection)
        #expect(!reflReport.isValid)
        #expect(reflReport.isFinite)
        #expect((reflReport.orthogonalityError ?? 1.0) < 1e-14)
        #expect(Swift.abs((reflReport.determinant ?? 0.0) - (-1.0)) < 1e-14)
        #expect(reflReport.failureReason == "determinant_out_of_tolerance")
        #expect(throws: BasaltError.self) { try World4DCameraConsistencyCore.requireValidSE3(reflection) }

        let sheared = World4DCameraExtrinsics(
            rotation: World4DMatrix3x3(row0: WorldVec3(x: 1, y: 0.2, z: 0), row1: WorldVec3(x: 0, y: 1, z: 0), row2: WorldVec3(x: 0, y: 0, z: 1)),
            translation: WorldVec3(x: 0, y: 0, z: 0),
            timestamp: 0.0
        )
        let shearReport = World4DCameraConsistencyCore.validateSE3(sheared)
        #expect(!shearReport.isValid)
        #expect(shearReport.failureReason == "orthogonality_out_of_tolerance")
        #expect(throws: BasaltError.self) { try World4DCameraConsistencyCore.requireValidSE3(sheared) }

        let nanPose = World4DCameraExtrinsics(rotation: .identity, translation: WorldVec3(x: .nan, y: 0, z: 0), timestamp: 0.0)
        let nanReport = World4DCameraConsistencyCore.validateSE3(nanPose)
        #expect(!nanReport.isValid)
        #expect(!nanReport.isFinite)
        #expect(nanReport.orthogonalityError == nil)
        #expect(!World4DCameraConsistencyCore.validateSE3(validPose, tolerance: 0.0).isValid)
        #expect(!World4DCameraConsistencyCore.validateSE3(validPose, tolerance: .nan).isValid)
    }

    @Test("World4DCameraConsistencyCore distinguishes smooth constant-velocity trajectories from linear and angular teleportation")
    func cameraTrajectorySmoothVsTeleportingDetection() throws {
        let limits = try World4DCameraTrajectoryLimits(
            maxLinearSpeed: 5.0, maxLinearAcceleration: 10.0, maxLinearJerk: 50.0,
            maxAngularSpeed: 2.0, maxAngularAcceleration: 5.0, maxAngularJerk: 20.0
        )
        let smoothPoses = try (0 ..< 6).map { idx -> World4DCameraExtrinsics in
            let t = Double(idx) * 0.1
            let angle = 0.5 * t
            let rot = try World4DQuaternion(w: Foundation.cos(angle * 0.5), x: 0, y: 0, z: Foundation.sin(angle * 0.5)).rotationMatrix()
            let center = WorldVec3(x: 2.0 * t, y: 0.0, z: 0.0)
            return World4DCameraExtrinsics(rotation: rot, translation: rot.multiplying(center).scaled(by: -1.0), timestamp: t)
        }
        let smoothReport = try World4DCameraConsistencyCore.evaluateTrajectory(poses: smoothPoses, limits: limits)
        #expect(smoothReport.isSmooth)
        #expect(smoothReport.violatedFrameIndices.isEmpty)
        #expect(Swift.abs(smoothReport.maxLinearSpeed - 2.0) < 1e-9)
        #expect(smoothReport.maxLinearAcceleration < 1e-9)
        #expect(smoothReport.maxLinearJerk < 1e-9)
        #expect(Swift.abs(smoothReport.maxAngularSpeed - 0.5) < 1e-9)
        #expect(smoothReport.maxAngularAcceleration < 1e-9)

        var linearTeleport = smoothPoses
        let jumpRot = linearTeleport[3].rotation
        let jumpCenter = WorldVec3(x: 50.0, y: 0.0, z: 0.0)
        linearTeleport[3] = World4DCameraExtrinsics(rotation: jumpRot, translation: jumpRot.multiplying(jumpCenter).scaled(by: -1.0), timestamp: linearTeleport[3].timestamp)
        let teleportReport = try World4DCameraConsistencyCore.evaluateTrajectory(poses: linearTeleport, limits: limits)
        #expect(!teleportReport.isSmooth)
        #expect(teleportReport.maxLinearSpeed > 400.0)
        #expect(teleportReport.maxLinearJerk > 1000.0)
        #expect(teleportReport.violatedFrameIndices.contains(3))

        let halfTurn = World4DMatrix3x3(row0: WorldVec3(x: -1, y: 0, z: 0), row1: WorldVec3(x: 0, y: -1, z: 0), row2: WorldVec3(x: 0, y: 0, z: 1))
        let flipPoses = [
            World4DCameraExtrinsics(rotation: .identity, translation: WorldVec3(x: 0, y: 0, z: 0), timestamp: 0.0),
            World4DCameraExtrinsics(rotation: .identity, translation: WorldVec3(x: 0, y: 0, z: 0), timestamp: 0.05),
            World4DCameraExtrinsics(rotation: halfTurn, translation: WorldVec3(x: 0, y: 0, z: 0), timestamp: 0.10),
        ]
        let flipReport = try World4DCameraConsistencyCore.evaluateTrajectory(poses: flipPoses, limits: limits)
        #expect(!flipReport.isSmooth)
        #expect(Swift.abs(flipReport.maxAngularSpeed - (.pi / 0.05)) < 1e-9)
        #expect(flipReport.violatedFrameIndices.contains(2))
        try Self.assertCodableRoundTrip(flipReport)

        #expect(throws: BasaltError.self) { _ = try World4DCameraConsistencyCore.evaluateTrajectory(poses: [smoothPoses[0]], limits: limits) }
        #expect(throws: BasaltError.self) { _ = try World4DCameraConsistencyCore.evaluateTrajectory(poses: [smoothPoses[0], smoothPoses[0]], limits: limits) }
    }
}

extension W48Monograph9WorldsTests {
    @Test("World4DCameraConsistencyCore verifies multi-view temporal reprojection and stereo/pure-rotation epipolar geometry")
    func multiViewReprojectionAndEpipolarConsistency() throws {
        let intrinsics = try World4DCameraIntrinsics(fx: 500.0, fy: 500.0, cx: 320.0, cy: 240.0)
        let poseA = World4DCameraExtrinsics(rotation: .identity, translation: WorldVec3(x: 0, y: 0, z: 0), timestamp: 0.0)
        let poseB = World4DCameraExtrinsics(rotation: .identity, translation: WorldVec3(x: -1.0, y: 0, z: 0), timestamp: 0.5)
        let rotC = try World4DQuaternion(w: Foundation.cos(0.1), x: 0, y: Foundation.sin(0.1), z: 0).rotationMatrix()
        let poseC = World4DCameraExtrinsics(rotation: rotC, translation: WorldVec3(x: 0, y: 0, z: 0), timestamp: 1.0)
        let splat = try Gaussian4DSplatSpec(
            position: WorldVec3(x: 0.4, y: -0.2, z: 5.0),
            velocity: WorldVec3(x: 0.2, y: 0.1, z: 0.0),
            temporal: try Gaussian4DTemporalWindow(center: 0.0, scale: 2.0),
            rotation: .identity,
            logScales: WorldVec3(x: -2.0, y: -2.0, z: -2.0),
            appearance: try Gaussian4DAppearance(opacity: 0.9, shDC: WorldVec3(x: 0.5, y: 0.5, z: 0.5))
        )
        let poses = [poseA, poseB, poseC]
        let observations = try poses.enumerated().map { idx, pose -> World4DPointObservation in
            let pt = try splat.evaluate(at: pose.timestamp).position
            return World4DPointObservation(frameIndex: idx, pixel: try intrinsics.project(pose.worldToCamera(pt)), worldPoint: pt)
        }
        let exact = try World4DCameraConsistencyCore.verifyMultiViewReprojection(poses: poses, intrinsics: intrinsics, observations: observations, maxErrorPixels: 1.0)
        #expect(exact.isConsistent)
        #expect(exact.maxErrorPixels < 1e-12)
        #expect(exact.inlierRatio == 1.0)
        try Self.assertCodableRoundTrip(exact)

        var noisy = observations
        noisy[1] = World4DPointObservation(frameIndex: 1, pixel: World4DImagePoint(u: observations[1].pixel.u + 6.0, v: observations[1].pixel.v), worldPoint: observations[1].worldPoint)
        let noisyReport = try World4DCameraConsistencyCore.verifyMultiViewReprojection(poses: poses, intrinsics: intrinsics, observations: noisy, maxErrorPixels: 2.0)
        #expect(!noisyReport.isConsistent)
        #expect(Swift.abs(noisyReport.maxErrorPixels - 6.0) < 1e-12)
        #expect(Swift.abs(noisyReport.inlierRatio - (2.0 / 3.0)) < 1e-12)

        let staticPoint = WorldVec3(x: 0.5, y: 0.25, z: 5.0)
        let pxA = try intrinsics.project(poseA.worldToCamera(staticPoint))
        let pxB = try intrinsics.project(poseB.worldToCamera(staticPoint))
        let pxC = try intrinsics.project(poseC.worldToCamera(staticPoint))
        #expect(try World4DCameraConsistencyCore.epipolarErrorPixels(poseA: poseA, poseB: poseB, intrinsics: intrinsics, pixelA: pxA, pixelB: pxB) < 1e-12)
        let epiOutlier = try World4DCameraConsistencyCore.epipolarErrorPixels(
            poseA: poseA, poseB: poseB, intrinsics: intrinsics,
            pixelA: pxA, pixelB: World4DImagePoint(u: pxB.u, v: pxB.v + 4.0)
        )
        #expect(Swift.abs(epiOutlier - 4.0) < 1e-12)
        #expect(try World4DCameraConsistencyCore.epipolarErrorPixels(poseA: poseA, poseB: poseC, intrinsics: intrinsics, pixelA: pxA, pixelB: pxC) < 1e-12)
        let rotOutlier = try World4DCameraConsistencyCore.epipolarErrorPixels(
            poseA: poseA, poseB: poseC, intrinsics: intrinsics,
            pixelA: pxA, pixelB: World4DImagePoint(u: pxC.u + 3.0, v: pxC.v)
        )
        #expect(Swift.abs(rotOutlier - 3.0) < 1e-12)

        let behindObs = [World4DPointObservation(frameIndex: 0, pixel: pxA, worldPoint: WorldVec3(x: 0, y: 0, z: -1.0))]
        #expect(throws: BasaltError.self) { _ = try World4DCameraConsistencyCore.verifyMultiViewReprojection(poses: poses, intrinsics: intrinsics, observations: behindObs, maxErrorPixels: 1.0) }
    }

    @Test("World4DPhysicsValidatorCore computes exact AABB-AABB, sphere-sphere, and interior/exterior sphere-AABB interpenetration")
    func physicsInterpenetrationAndCollisionBounds() throws {
        let boxA = try World4DRigidBodyState(
            bodyID: "box_a", massKg: 2.0, centerOfMass: WorldVec3(x: 1, y: 1, z: 1), linearVelocity: WorldVec3(x: 0, y: 0, z: 0),
            boundingVolume: .aabb(try World4DAABB(minPoint: WorldVec3(x: 0, y: 0, z: 0), maxPoint: WorldVec3(x: 2, y: 2, z: 2)))
        )
        let boxB = try World4DRigidBodyState(
            bodyID: "box_b", massKg: 2.0, centerOfMass: WorldVec3(x: 2.7, y: 1, z: 1), linearVelocity: WorldVec3(x: 0, y: 0, z: 0),
            boundingVolume: .aabb(try World4DAABB(minPoint: WorldVec3(x: 1.7, y: 0, z: 0), maxPoint: WorldVec3(x: 3.7, y: 2, z: 2)))
        )
        let sphereOuter = try World4DRigidBodyState(
            bodyID: "sphere_outer", massKg: 1.0, centerOfMass: WorldVec3(x: 2.4, y: 1, z: 1), linearVelocity: WorldVec3(x: 0, y: 0, z: 0),
            boundingVolume: .sphere(center: WorldVec3(x: 2.4, y: 1, z: 1), radius: 1.0)
        )
        let sphereInside = try World4DRigidBodyState(
            bodyID: "sphere_inside", massKg: 1.0, centerOfMass: WorldVec3(x: 1.5, y: 1, z: 1), linearVelocity: WorldVec3(x: 0, y: 0, z: 0),
            boundingVolume: .sphere(center: WorldVec3(x: 1.5, y: 1, z: 1), radius: 1.0)
        )
        let staticWallA = try World4DRigidBodyState(
            bodyID: "wall_a", massKg: 100.0, centerOfMass: WorldVec3(x: 10, y: 0, z: 1), linearVelocity: WorldVec3(x: 0, y: 0, z: 0),
            boundingVolume: .sphere(center: WorldVec3(x: 10, y: 0, z: 1), radius: 1.0), isStatic: true
        )
        let staticWallB = try World4DRigidBodyState(
            bodyID: "wall_b", massKg: 100.0, centerOfMass: WorldVec3(x: 10.2, y: 0, z: 1), linearVelocity: WorldVec3(x: 0, y: 0, z: 0),
            boundingVolume: .sphere(center: WorldVec3(x: 10.2, y: 0, z: 1), radius: 1.0), isStatic: true
        )
        #expect(try World4DPhysicsValidatorCore.validateCollisions(bodies: [boxA, staticWallA, staticWallB], maxPenetrationDepth: 1e-3).isEmpty)

        let ab = try World4DPhysicsValidatorCore.validateCollisions(bodies: [boxA, boxB], maxPenetrationDepth: 1e-3)
        #expect(ab.count == 1 && Swift.abs(ab[0].penetrationDepth - 0.3) < 1e-12)

        let outer = try World4DPhysicsValidatorCore.validateCollisions(bodies: [boxA, sphereOuter], maxPenetrationDepth: 1e-3)
        #expect(outer.count == 1 && Swift.abs(outer[0].penetrationDepth - 0.6) < 1e-12)

        let inner = try World4DPhysicsValidatorCore.validateCollisions(bodies: [boxA, sphereInside], maxPenetrationDepth: 1e-3)
        #expect(inner.count == 1 && Swift.abs(inner[0].penetrationDepth - 1.5) < 1e-12)

        let spheres = try World4DPhysicsValidatorCore.validateCollisions(bodies: [sphereOuter, sphereInside], maxPenetrationDepth: 1e-3)
        #expect(spheres.count == 1 && Swift.abs(spheres[0].penetrationDepth - 1.1) < 1e-12)

        #expect(throws: BasaltError.self) { _ = try World4DPhysicsFrame(timestamp: 0.0, bodies: [boxA, boxA]) }
    }
}

extension W48Monograph9WorldsTests {
    @Test("World4DPhysicsValidatorCore validates energy conservation, dissipation modes, and ground-plane support stability")
    func physicsEnergyConservationAndGroundSupportStability() throws {
        let g = 9.80665
        let limits = try World4DPhysicsLimits(maxPenetrationDepth: 1e-3, maxGroundPenetration: 1e-3, maxFloatingGap: 0.05, restingSpeedThreshold: 0.05, gravity: g, maxRelativeEnergyDrift: 1e-4)
        let fallFrames = try [0.5, 1.0].map { t -> World4DPhysicsFrame in
            let z = 10.0 - 0.5 * g * t * t
            let body = try World4DRigidBodyState(
                bodyID: "ball", massKg: 2.0, centerOfMass: WorldVec3(x: 0, y: 0, z: z),
                linearVelocity: WorldVec3(x: 0, y: 0, z: -g * t),
                boundingVolume: .sphere(center: WorldVec3(x: 0, y: 0, z: z), radius: 0.5)
            )
            return try World4DPhysicsFrame(timestamp: t, bodies: [body])
        }
        let freeFall = try World4DPhysicsValidatorCore.validateScene(frames: fallFrames, groundPlane: .zUpZero, limits: limits, allowDissipation: false)
        #expect(freeFall.isValid)
        #expect(freeFall.energyConserved)
        #expect(freeFall.maxEnergyDrift < 1e-12)
        #expect(freeFall.supportViolations.isEmpty)

        let restingBox = try World4DRigidBodyState(
            bodyID: "crate", massKg: 5.0, centerOfMass: WorldVec3(x: 0, y: 0, z: 0.5), linearVelocity: WorldVec3(x: 0, y: 0, z: 0),
            boundingVolume: .aabb(try World4DAABB(minPoint: WorldVec3(x: -0.5, y: -0.5, z: 0.0), maxPoint: WorldVec3(x: 0.5, y: 0.5, z: 1.0)))
        )
        let slidingFast = try World4DRigidBodyState(
            bodyID: "crate", massKg: 5.0, centerOfMass: WorldVec3(x: 0, y: 0, z: 0.5), linearVelocity: WorldVec3(x: 4.0, y: 0, z: 0),
            boundingVolume: .aabb(try World4DAABB(minPoint: WorldVec3(x: -0.5, y: -0.5, z: 0.0), maxPoint: WorldVec3(x: 0.5, y: 0.5, z: 1.0)))
        )
        let damped = [try World4DPhysicsFrame(timestamp: 0.0, bodies: [slidingFast]), try World4DPhysicsFrame(timestamp: 1.0, bodies: [restingBox])]
        #expect(try World4DPhysicsValidatorCore.validateScene(frames: damped, groundPlane: .zUpZero, limits: limits, allowDissipation: true).energyConserved)
        #expect(!(try World4DPhysicsValidatorCore.validateScene(frames: damped, groundPlane: .zUpZero, limits: limits, allowDissipation: false).energyConserved))

        let exploded = [try World4DPhysicsFrame(timestamp: 0.0, bodies: [restingBox]), try World4DPhysicsFrame(timestamp: 1.0, bodies: [slidingFast])]
        let explodedReport = try World4DPhysicsValidatorCore.validateScene(frames: exploded, groundPlane: .zUpZero, limits: limits, allowDissipation: true)
        #expect(!explodedReport.energyConserved && !explodedReport.isValid)

        let sunkBox = try World4DRigidBodyState(
            bodyID: "sunk", massKg: 1.0, centerOfMass: WorldVec3(x: 0, y: 0, z: 0.25), linearVelocity: WorldVec3(x: 0, y: 0, z: 0),
            boundingVolume: .aabb(try World4DAABB(minPoint: WorldVec3(x: 0, y: 0, z: -0.25), maxPoint: WorldVec3(x: 1, y: 1, z: 0.75)))
        )
        let floatingBox = try World4DRigidBodyState(
            bodyID: "hover", massKg: 1.0, centerOfMass: WorldVec3(x: 4, y: 0, z: 2.0), linearVelocity: WorldVec3(x: 0, y: 0, z: 0),
            boundingVolume: .aabb(try World4DAABB(minPoint: WorldVec3(x: 3.5, y: -0.5, z: 1.5), maxPoint: WorldVec3(x: 4.5, y: 0.5, z: 2.5)))
        )
        let badSupport = try World4DPhysicsValidatorCore.validateScene(frames: [try World4DPhysicsFrame(timestamp: 0.0, bodies: [sunkBox, floatingBox])], groundPlane: .zUpZero, limits: limits)
        #expect(!badSupport.isValid)
        #expect(Swift.abs(badSupport.maxGroundPenetration - 0.25) < 1e-12)
        #expect(badSupport.supportViolations.map(\.bodyID) == ["hover", "sunk"])
        #expect(badSupport.supportViolations.map(\.kind) == [.unsupportedFloating, .sunkBelowGround])

        let sloped = try World4DGroundPlane(normal: WorldVec3(x: 0, y: 3, z: 4), offset: 0.0)
        #expect(Swift.abs(sloped.signedHeight(of: WorldVec3(x: 0, y: 3, z: 4)) - 5.0) < 1e-12)
    }

    @Test("All World4D value cores fail closed on NaN, Inf, inverted bounds, and invalid domains")
    func failClosedOnNaNInfAndInvalidDomains() throws {
        #expect(throws: BasaltError.self) { _ = try Gaussian4DTemporalWindow(center: .nan, scale: 1.0) }
        #expect(throws: BasaltError.self) { _ = try Gaussian4DTemporalWindow(center: 0.0, scale: 0.0) }
        #expect(throws: BasaltError.self) { _ = try Gaussian4DAppearance(opacity: 1.1, shDC: WorldVec3(x: 0, y: 0, z: 0)) }
        #expect(throws: BasaltError.self) { _ = try Gaussian4DAppearance(opacity: .nan, shDC: WorldVec3(x: 0, y: 0, z: 0)) }
        let validSplat = try Self.makeStaticSplat(position: WorldVec3(x: 0, y: 0, z: 1), colorR: 0.5)
        #expect(throws: BasaltError.self) { _ = try validSplat.evaluate(at: .nan) }
        #expect(throws: BasaltError.self) { _ = try Gaussian4DSplatSpec.evaluateAndSortBackToFront(splats: [validSplat], at: 0.0, cameraPosition: WorldVec3(x: .infinity, y: 0, z: 0)) }
        #expect(throws: BasaltError.self) { _ = try World4DCameraIntrinsics(fx: 0.0, fy: 500.0, cx: 320.0, cy: 240.0) }
        #expect(throws: BasaltError.self) { _ = try World4DCameraTrajectoryLimits(maxLinearSpeed: -1.0) }
        #expect(throws: BasaltError.self) { _ = try World4DAABB(minPoint: WorldVec3(x: 2, y: 0, z: 0), maxPoint: WorldVec3(x: 1, y: 1, z: 1)) }
        #expect(throws: BasaltError.self) { _ = try World4DGroundPlane(normal: WorldVec3(x: 0, y: 0, z: 0), offset: 0.0) }
        #expect(throws: BasaltError.self) { _ = try World4DRigidBodyState(bodyID: "  ", massKg: 1.0, centerOfMass: WorldVec3(x: 0, y: 0, z: 0), linearVelocity: WorldVec3(x: 0, y: 0, z: 0), boundingVolume: .sphere(center: WorldVec3(x: 0, y: 0, z: 0), radius: 1.0)) }
        #expect(throws: BasaltError.self) { _ = try World4DRigidBodyState(bodyID: "bad_sphere", massKg: 1.0, centerOfMass: WorldVec3(x: 0, y: 0, z: 0), linearVelocity: WorldVec3(x: 0, y: 0, z: 0), boundingVolume: .sphere(center: WorldVec3(x: 0, y: 0, z: 0), radius: -0.5)) }
        #expect(throws: BasaltError.self) { _ = try World4DPhysicsLimits(gravity: .nan) }
        let defaultLimits = try World4DPhysicsLimits()
        #expect(throws: BasaltError.self) { _ = try World4DPhysicsValidatorCore.validateScene(frames: [], groundPlane: .zUpZero, limits: defaultLimits) }
    }

    @Test("All World4D specifications, poses, frames, and validation reports round-trip via Codable and reject corrupt JSON")
    func codableRoundTripsForAll4DWorldTypes() throws {
        let splat = try Self.makeStaticSplat(position: WorldVec3(x: 1, y: 2, z: 3), colorR: 0.7)
        let slice = try splat.evaluate(at: 0.25)
        let budget = try Gaussian4DSplatSpec.estimateMemoryBudget(splatCount: 256, shDegree: 2, precision: .svq4Bit)
        let intrinsics = try World4DCameraIntrinsics(fx: 600, fy: 600, cx: 320, cy: 240)
        let pose = World4DCameraExtrinsics(rotation: .identity, translation: WorldVec3(x: 0, y: 0, z: -5), timestamp: 0.0)
        let se3Valid = World4DCameraConsistencyCore.validateSE3(pose)
        let se3Nan = World4DCameraConsistencyCore.validateSE3(World4DCameraExtrinsics(rotation: .identity, translation: WorldVec3(x: .nan, y: 0, z: 0), timestamp: 0.0))
        let body = try World4DRigidBodyState(
            bodyID: "actor_1", massKg: 3.0, centerOfMass: WorldVec3(x: 0, y: 0, z: 1),
            linearVelocity: WorldVec3(x: 0, y: 0, z: 0), boundingVolume: .sphere(center: WorldVec3(x: 0, y: 0, z: 1), radius: 1.0)
        )
        let frame = try World4DPhysicsFrame(timestamp: 0.0, bodies: [body])
        let physLimits = try World4DPhysicsLimits()
        let physReport = try World4DPhysicsValidatorCore.validateScene(frames: [frame], groundPlane: .zUpZero, limits: physLimits)

        try Self.assertCodableRoundTrip(splat)
        try Self.assertCodableRoundTrip(slice)
        try Self.assertCodableRoundTrip(budget)
        try Self.assertCodableRoundTrip(intrinsics)
        try Self.assertCodableRoundTrip(pose)
        try Self.assertCodableRoundTrip(se3Valid)
        try Self.assertCodableRoundTrip(se3Nan)
        try Self.assertCodableRoundTrip(try World4DCameraTrajectoryLimits())
        try Self.assertCodableRoundTrip(World4DGroundPlane.yUpZero)
        try Self.assertCodableRoundTrip(frame)
        try Self.assertCodableRoundTrip(physLimits)
        try Self.assertCodableRoundTrip(physReport)

        #expect(throws: BasaltError.self) { _ = try JSONDecoder().decode(World4DQuaternion.self, from: Data(#"{"w":0,"x":0,"y":0,"z":0}"#.utf8)) }
        let badSplatJSON = Data(#"{"position":{"x":0,"y":0,"z":0},"velocity":{"x":0,"y":0,"z":0},"logScales":{"x":0,"y":0,"z":0},"temporal":{"center":0,"scale":1},"rotation":{"w":1,"x":0,"y":0,"z":0},"appearance":{"opacity":2.5,"shDC":{"x":0,"y":0,"z":0}}}"#.utf8)
        #expect(throws: BasaltError.self) { _ = try JSONDecoder().decode(Gaussian4DSplatSpec.self, from: badSplatJSON) }
        let bodyJSON = String(decoding: try JSONEncoder().encode(body), as: UTF8.self)
        let dupFrameJSON = Data("{\"timestamp\":0,\"bodies\":[\(bodyJSON),\(bodyJSON)]}".utf8)
        #expect(throws: BasaltError.self) { _ = try JSONDecoder().decode(World4DPhysicsFrame.self, from: dupFrameJSON) }
    }

    private static func makeStaticSplat(position: WorldVec3, colorR: Double) throws -> Gaussian4DSplatSpec {
        try Gaussian4DSplatSpec(
            position: position, velocity: WorldVec3(x: 0, y: 0, z: 0),
            temporal: try Gaussian4DTemporalWindow(center: 0.0, scale: 1.0), rotation: .identity,
            logScales: WorldVec3(x: 0, y: 0, z: 0), appearance: try Gaussian4DAppearance(opacity: 0.9, shDC: WorldVec3(x: colorR, y: 0.5, z: 0.5))
        )
    }

    private static func assertCodableRoundTrip<T: Codable & Equatable>(_ value: T) throws {
        let decoded = try JSONDecoder().decode(T.self, from: try JSONEncoder().encode(value))
        #expect(decoded == value)
    }
}
