import Foundation

public struct World4DQuaternion: Sendable, Codable, Equatable {
    public static let singularNormThreshold: Double = 1e-12
    public static let identity = World4DQuaternion(normalizedW: 1.0, x: 0.0, y: 0.0, z: 0.0)
    public let w, x, y, z: Double

    private init(normalizedW: Double, x: Double, y: Double, z: Double) { self.w = normalizedW; self.x = x; self.y = y; self.z = z }

    public init(w: Double, x: Double, y: Double, z: Double) throws(BasaltError) {
        guard w.isFinite, x.isFinite, y.isFinite, z.isFinite else { throw .invalidRequestStructure(details: "world4d quaternion components must be finite") }
        let scale = max(max(Swift.abs(w), Swift.abs(x)), max(Swift.abs(y), Swift.abs(z)))
        guard scale.isFinite, scale > Self.singularNormThreshold else { throw .invalidRequestStructure(details: "world4d quaternion is singular (norm <= 1e-12)") }
        let sw = w / scale, sx = x / scale, sy = y / scale, sz = z / scale
        let n = Foundation.sqrt(sw * sw + sx * sx + sy * sy + sz * sz)
        guard n.isFinite, n > 0.0 else { throw .invalidRequestStructure(details: "world4d quaternion normalization failed") }
        self.w = sw / n; self.x = sx / n; self.y = sy / n; self.z = sz / n
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self = try Self(w: c.decode(Double.self, forKey: .w), x: c.decode(Double.self, forKey: .x), y: c.decode(Double.self, forKey: .y), z: c.decode(Double.self, forKey: .z))
    }

    public func rotationMatrix() -> World4DMatrix3x3 {
        let xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z
        return World4DMatrix3x3(row0: WorldVec3(x: 1.0 - 2.0 * (yy + zz), y: 2.0 * (xy - wz), z: 2.0 * (xz + wy)), row1: WorldVec3(x: 2.0 * (xy + wz), y: 1.0 - 2.0 * (xx + zz), z: 2.0 * (yz - wx)), row2: WorldVec3(x: 2.0 * (xz - wy), y: 2.0 * (yz + wx), z: 1.0 - 2.0 * (xx + yy)))
    }

    public func angularDistance(to other: World4DQuaternion) -> Double {
        let rw = w * other.w + x * other.x + y * other.y + z * other.z
        let rx = w * other.x - x * other.w - y * other.z + z * other.y
        let ry = w * other.y + x * other.z - y * other.w - z * other.x
        let rz = w * other.z - x * other.y + y * other.x - z * other.w
        return 2.0 * Foundation.atan2(Foundation.sqrt(rx * rx + ry * ry + rz * rz), Swift.abs(rw))
    }
}

public struct Gaussian4DTemporalWindow: Sendable, Codable, Equatable {
    public static let minTemporalScale: Double = 1e-9
    public let center, scale: Double
    public init(center: Double, scale: Double) throws(BasaltError) {
        guard center.isFinite, scale.isFinite, scale >= Self.minTemporalScale else { throw .invalidRequestStructure(details: "gaussian4d temporal window requires finite center and scale >= 1e-9") }
        self.center = center; self.scale = scale
    }
}

public struct Gaussian4DAppearance: Sendable, Codable, Equatable {
    public let opacity: Double
    public let shDC: WorldVec3
    public init(opacity: Double, shDC: WorldVec3) throws(BasaltError) {
        guard opacity.isFinite, (0.0 ... 1.0).contains(opacity), shDC.isFinite else { throw .invalidRequestStructure(details: "gaussian4d appearance requires finite opacity in [0, 1] and finite shDC") }
        self.opacity = opacity; self.shDC = shDC
    }
}

public enum Gaussian4DStoragePrecision: String, Sendable, Codable, Equatable, CaseIterable {
    case fp32, fp16
    case svq4Bit = "svq_4bit"
}

public struct Gaussian4DMemoryBudget: Sendable, Codable, Equatable {
    public let splatCount, shDegree, bytesPerSplat, totalBytes: Int
    public let precision: Gaussian4DStoragePrecision
    public var megabytes: Double { Double(totalBytes) / 1_048_576.0 }
    public func fitsWithin(budgetBytes: Int) -> Bool { budgetBytes >= 0 && totalBytes <= budgetBytes }
}

public struct Gaussian4DSlice: Sendable, Codable, Equatable {
    public let time, temporalWeight, effectiveOpacity, temporalCurvature: Double
    public let position, scales, shDC: WorldVec3
    public let rotation: World4DQuaternion
}

public struct Gaussian4DSplatSpec: Sendable, Codable, Equatable {
    public static let maxAbsLogScale: Double = 30.0
    public static let geometricScalarCount: Int = 16
    public static let fullPrecisionCenterScalars: Int = 4
    public let position, velocity, logScales: WorldVec3
    public let temporal: Gaussian4DTemporalWindow
    public let rotation: World4DQuaternion
    public let appearance: Gaussian4DAppearance
    public var temporalCenter: Double { temporal.center }
    public var temporalScale: Double { temporal.scale }
    public var opacity: Double { appearance.opacity }
    public var shDC: WorldVec3 { appearance.shDC }
    public init(
        position: WorldVec3, velocity: WorldVec3, temporal: Gaussian4DTemporalWindow,
        rotation: World4DQuaternion, logScales: WorldVec3, appearance: Gaussian4DAppearance
    ) throws(BasaltError) {
        guard position.isFinite, velocity.isFinite, logScales.isFinite,
              temporal.center.isFinite, temporal.scale.isFinite, temporal.scale >= Gaussian4DTemporalWindow.minTemporalScale,
              appearance.opacity.isFinite, (0.0 ... 1.0).contains(appearance.opacity), appearance.shDC.isFinite,
              Swift.abs(logScales.x) <= Self.maxAbsLogScale, Swift.abs(logScales.y) <= Self.maxAbsLogScale, Swift.abs(logScales.z) <= Self.maxAbsLogScale
        else { throw .invalidRequestStructure(details: "gaussian4d splat attributes failed validation") }
        self.position = position; self.velocity = velocity; self.temporal = temporal
        self.rotation = rotation; self.logScales = logScales; self.appearance = appearance
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self = try Self(
            position: c.decode(WorldVec3.self, forKey: .position), velocity: c.decode(WorldVec3.self, forKey: .velocity),
            temporal: c.decode(Gaussian4DTemporalWindow.self, forKey: .temporal), rotation: c.decode(World4DQuaternion.self, forKey: .rotation),
            logScales: c.decode(WorldVec3.self, forKey: .logScales), appearance: c.decode(Gaussian4DAppearance.self, forKey: .appearance)
        )
    }

    public func evaluate(at time: Double) throws(BasaltError) -> Gaussian4DSlice {
        guard time.isFinite else { throw .invalidRequestStructure(details: "gaussian4d evaluation time must be finite") }
        let dt = time - temporal.center, moved = position.adding(velocity.scaled(by: dt))
        guard dt.isFinite, moved.isFinite else { throw .invalidRequestStructure(details: "gaussian4d evaluated position overflow") }
        let z = dt / temporal.scale
        let (weight, effOpacity, curvature): (Double, Double, Double)
        if z.isFinite, Swift.abs(z) <= 38.0 {
            let w = Foundation.exp(-0.5 * z * z), op = appearance.opacity * w
            let raw = ((z * z - 1.0) / (temporal.scale * temporal.scale)) * op
            (weight, effOpacity, curvature) = (w, op, raw.isFinite ? raw : 0.0)
        } else { (weight, effOpacity, curvature) = (0.0, 0.0, 0.0) }
        let scales = WorldVec3(x: Foundation.exp(logScales.x), y: Foundation.exp(logScales.y), z: Foundation.exp(logScales.z))
        return Gaussian4DSlice(time: time, temporalWeight: weight, effectiveOpacity: effOpacity, temporalCurvature: curvature, position: moved, scales: scales, shDC: appearance.shDC, rotation: rotation)
    }

    public static func estimateMemoryBudget(
        splatCount: Int, shDegree: Int = 0, precision: Gaussian4DStoragePrecision = .fp16
    ) throws(BasaltError) -> Gaussian4DMemoryBudget {
        guard splatCount >= 0, (0 ... 3).contains(shDegree) else { throw .invalidRequestStructure(details: "gaussian4d memory budget requires splatCount >= 0 and shDegree in 0...3") }
        let totalScalars = Self.geometricScalarCount + 3 * (shDegree + 1) * (shDegree + 1)
        let compressed = totalScalars - Self.fullPrecisionCenterScalars
        let bytesPerSplat = switch precision {
        case .fp32: totalScalars * 4
        case .fp16: Self.fullPrecisionCenterScalars * 4 + compressed * 2
        case .svq4Bit: Self.fullPrecisionCenterScalars * 4 + (compressed + 1) / 2
        }
        let (totalBytes, overflow) = splatCount.multipliedReportingOverflow(by: bytesPerSplat)
        guard !overflow else { throw .invalidRequestStructure(details: "gaussian4d memory budget byte count overflow") }
        return Gaussian4DMemoryBudget(splatCount: splatCount, shDegree: shDegree, bytesPerSplat: bytesPerSplat, totalBytes: totalBytes, precision: precision)
    }

    public static func evaluateAndSortBackToFront(
        splats: [Gaussian4DSplatSpec], at time: Double, cameraPosition: WorldVec3
    ) throws(BasaltError) -> [Gaussian4DSlice] {
        guard cameraPosition.isFinite else { throw .invalidRequestStructure(details: "gaussian4d cameraPosition must be finite") }
        var keyed: [(index: Int, distSq: Double, slice: Gaussian4DSlice)] = []
        keyed.reserveCapacity(splats.count)
        for idx in splats.indices {
            let slice = try splats[idx].evaluate(at: time)
            let diff = slice.position.subtracting(cameraPosition), distSq = diff.dot(diff)
            guard distSq.isFinite else { throw .invalidRequestStructure(details: "gaussian4d distance squared overflow") }
            keyed.append((idx, distSq, slice))
        }
        keyed.sort { $0.distSq != $1.distSq ? $0.distSq > $1.distSq : $0.index < $1.index }
        return keyed.map(\.slice)
    }
}

public struct World4DMatrix3x3: Sendable, Codable, Equatable {
    public static let identity = World4DMatrix3x3(row0: WorldVec3(x: 1, y: 0, z: 0), row1: WorldVec3(x: 0, y: 1, z: 0), row2: WorldVec3(x: 0, y: 0, z: 1))
    public let row0, row1, row2: WorldVec3
    public init(row0: WorldVec3, row1: WorldVec3, row2: WorldVec3) { self.row0 = row0; self.row1 = row1; self.row2 = row2 }
    public var isFinite: Bool { row0.isFinite && row1.isFinite && row2.isFinite }
    public var trace: Double { row0.x + row1.y + row2.z }
    public var transposed: World4DMatrix3x3 {
        World4DMatrix3x3(row0: WorldVec3(x: row0.x, y: row1.x, z: row2.x), row1: WorldVec3(x: row0.y, y: row1.y, z: row2.y), row2: WorldVec3(x: row0.z, y: row1.z, z: row2.z))
    }
    public var determinant: Double {
        row0.x * (row1.y * row2.z - row1.z * row2.y) - row0.y * (row1.x * row2.z - row1.z * row2.x) + row0.z * (row1.x * row2.y - row1.y * row2.x)
    }
    public func multiplying(_ v: WorldVec3) -> WorldVec3 { WorldVec3(x: row0.dot(v), y: row1.dot(v), z: row2.dot(v)) }
    public func multiplying(_ rhs: World4DMatrix3x3) -> World4DMatrix3x3 {
        let c = rhs.transposed
        return World4DMatrix3x3(row0: WorldVec3(x: row0.dot(c.row0), y: row0.dot(c.row1), z: row0.dot(c.row2)), row1: WorldVec3(x: row1.dot(c.row0), y: row1.dot(c.row1), z: row1.dot(c.row2)), row2: WorldVec3(x: row2.dot(c.row0), y: row2.dot(c.row1), z: row2.dot(c.row2)))
    }
    public func frobeniusDistance(to other: World4DMatrix3x3) -> Double {
        let d0 = row0.subtracting(other.row0), d1 = row1.subtracting(other.row1), d2 = row2.subtracting(other.row2)
        return Foundation.sqrt(d0.dot(d0) + d1.dot(d1) + d2.dot(d2))
    }
    public var orthogonalityError: Double { transposed.multiplying(self).frobeniusDistance(to: .identity) }
    public func rotationVectorLog() -> WorldVec3 {
        let skew = WorldVec3(x: 0.5 * (row2.y - row1.z), y: 0.5 * (row0.z - row2.x), z: 0.5 * (row1.x - row0.y))
        let sinTheta = skew.norm, theta = Foundation.atan2(sinTheta, 0.5 * (trace - 1.0))
        if theta < 1e-7 { return skew.scaled(by: 1.0 + (theta * theta) / 6.0) }
        if sinTheta > 1e-7 { return skew.scaled(by: theta / sinTheta) }
        let s01 = 0.5 * (row0.y + row1.x), s02 = 0.5 * (row0.z + row2.x), s12 = 0.5 * (row1.z + row2.y)
        let c0 = WorldVec3(x: row0.x + 1.0, y: s01, z: s02), c1 = WorldVec3(x: s01, y: row1.y + 1.0, z: s12), c2 = WorldVec3(x: s02, y: s12, z: row2.z + 1.0)
        let best = c0.norm >= c1.norm ? (c0.norm >= c2.norm ? c0 : c2) : (c1.norm >= c2.norm ? c1 : c2)
        return best.norm > 1e-12 ? best.scaled(by: theta / best.norm) : WorldVec3(x: theta, y: 0.0, z: 0.0)
    }
}

public struct World4DImagePoint: Sendable, Codable, Equatable {
    public let u, v: Double
    public init(u: Double, v: Double) { self.u = u; self.v = v }
    public var isFinite: Bool { u.isFinite && v.isFinite }
    public func distance(to other: World4DImagePoint) -> Double { Foundation.sqrt((u - other.u) * (u - other.u) + (v - other.v) * (v - other.v)) }
}

public struct World4DCameraIntrinsics: Sendable, Codable, Equatable {
    public let fx, fy, cx, cy: Double
    public init(fx: Double, fy: Double, cx: Double, cy: Double) throws(BasaltError) {
        guard fx.isFinite, fy.isFinite, cx.isFinite, cy.isFinite, fx > 0.0, fy > 0.0 else { throw .invalidRequestStructure(details: "world4d camera intrinsics require finite positive focal lengths") }
        self.fx = fx; self.fy = fy; self.cx = cx; self.cy = cy
    }
    public var isValid: Bool { fx.isFinite && fy.isFinite && cx.isFinite && cy.isFinite && fx > 0.0 && fy > 0.0 }
    public var inverseMatrix: World4DMatrix3x3 {
        World4DMatrix3x3(row0: WorldVec3(x: 1.0 / fx, y: 0, z: -cx / fx), row1: WorldVec3(x: 0, y: 1.0 / fy, z: -cy / fy), row2: WorldVec3(x: 0, y: 0, z: 1))
    }
    public func project(_ cameraPoint: WorldVec3) throws(BasaltError) -> World4DImagePoint {
        guard isValid, cameraPoint.isFinite, cameraPoint.z > 1e-9 else { throw .invalidRequestStructure(details: "world4d projection requires valid intrinsics and depth z > 1e-9") }
        let p = World4DImagePoint(u: fx * (cameraPoint.x / cameraPoint.z) + cx, v: fy * (cameraPoint.y / cameraPoint.z) + cy)
        guard p.isFinite else { throw .invalidRequestStructure(details: "world4d projected pixel overflow") }
        return p
    }
}

public struct World4DCameraExtrinsics: Sendable, Codable, Equatable {
    public let rotation: World4DMatrix3x3
    public let translation: WorldVec3
    public let timestamp: Double
    public init(rotation: World4DMatrix3x3, translation: WorldVec3, timestamp: Double) { self.rotation = rotation; self.translation = translation; self.timestamp = timestamp }
    public var cameraCenter: WorldVec3 { rotation.transposed.multiplying(translation).scaled(by: -1.0) }
    public func worldToCamera(_ point: WorldVec3) -> WorldVec3 { rotation.multiplying(point).adding(translation) }
}

public struct World4DSE3ValidationReport: Sendable, Codable, Equatable {
    public let isValid, isFinite: Bool
    public let orthogonalityError, determinant, determinantError: Double?
    public let failureReason: String?
}

public struct World4DCameraTrajectoryLimits: Sendable, Codable, Equatable {
    public let maxLinearSpeed, maxLinearAcceleration, maxLinearJerk: Double
    public let maxAngularSpeed, maxAngularAcceleration, maxAngularJerk: Double
    public init(
        maxLinearSpeed: Double = 20.0, maxLinearAcceleration: Double = 40.0, maxLinearJerk: Double = 200.0,
        maxAngularSpeed: Double = 6.0, maxAngularAcceleration: Double = 20.0, maxAngularJerk: Double = 100.0
    ) throws(BasaltError) {
        self.maxLinearSpeed = maxLinearSpeed; self.maxLinearAcceleration = maxLinearAcceleration; self.maxLinearJerk = maxLinearJerk
        self.maxAngularSpeed = maxAngularSpeed; self.maxAngularAcceleration = maxAngularAcceleration; self.maxAngularJerk = maxAngularJerk
        guard isValid else { throw .invalidRequestStructure(details: "world4d camera trajectory bounds must be finite and non-negative") }
    }
    public var isValid: Bool { [maxLinearSpeed, maxLinearAcceleration, maxLinearJerk, maxAngularSpeed, maxAngularAcceleration, maxAngularJerk].allSatisfy { $0.isFinite && $0 >= 0.0 } }
}

public struct World4DTrajectoryReport: Sendable, Codable, Equatable {
    public let isSmooth: Bool
    public let maxLinearSpeed, maxLinearAcceleration, maxLinearJerk: Double
    public let maxAngularSpeed, maxAngularAcceleration, maxAngularJerk: Double
    public let violatedFrameIndices: [Int]
}

public struct World4DPointObservation: Sendable, Codable, Equatable {
    public let frameIndex: Int
    public let pixel: World4DImagePoint
    public let worldPoint: WorldVec3
    public init(frameIndex: Int, pixel: World4DImagePoint, worldPoint: WorldVec3) { self.frameIndex = frameIndex; self.pixel = pixel; self.worldPoint = worldPoint }
}

public struct World4DReprojectionReport: Sendable, Codable, Equatable {
    public let isConsistent: Bool
    public let observationCount: Int
    public let meanErrorPixels, rmsErrorPixels, maxErrorPixels, inlierRatio: Double
}

public enum World4DCameraConsistencyCore: Sendable {
    public static func validateSE3(_ extrinsics: World4DCameraExtrinsics, tolerance: Double = 1e-5) -> World4DSE3ValidationReport {
        guard tolerance.isFinite, tolerance > 0.0 else { return invalidSE3("invalid_tolerance") }
        guard extrinsics.rotation.isFinite, extrinsics.translation.isFinite, extrinsics.timestamp.isFinite else { return invalidSE3("non_finite_extrinsics") }
        let orthoErr = extrinsics.rotation.orthogonalityError, det = extrinsics.rotation.determinant, detErr = Swift.abs(det - 1.0)
        guard orthoErr.isFinite, det.isFinite, detErr.isFinite else { return invalidSE3("non_finite_matrix_metrics") }
        let reason = orthoErr > tolerance ? "orthogonality_out_of_tolerance" : (detErr > tolerance ? "determinant_out_of_tolerance" : nil)
        return World4DSE3ValidationReport(isValid: reason == nil, isFinite: true, orthogonalityError: orthoErr, determinant: det, determinantError: detErr, failureReason: reason)
    }

    public static func requireValidSE3(_ extrinsics: World4DCameraExtrinsics, tolerance: Double = 1e-5) throws(BasaltError) {
        let report = validateSE3(extrinsics, tolerance: tolerance)
        guard report.isValid else { throw .invalidRequestStructure(details: "world4d SE(3) validation failed: \(report.failureReason ?? "unknown")") }
    }

    public static func evaluateTrajectory(
        poses: [World4DCameraExtrinsics], limits: World4DCameraTrajectoryLimits, se3Tolerance: Double = 1e-5
    ) throws(BasaltError) -> World4DTrajectoryReport {
        guard poses.count >= 2, limits.isValid else { throw .invalidRequestStructure(details: "world4d trajectory evaluation requires >= 2 poses and valid limits") }
        for pose in poses { try requireValidSE3(pose, tolerance: se3Tolerance) }
        var linVel: [WorldVec3] = [], angVel: [WorldVec3] = [], midTimes: [Double] = []
        linVel.reserveCapacity(poses.count - 1); angVel.reserveCapacity(poses.count - 1); midTimes.reserveCapacity(poses.count - 1)
        for i in 1 ..< poses.count {
            let dt = poses[i].timestamp - poses[i - 1].timestamp
            guard dt.isFinite, dt > 1e-9 else { throw .invalidRequestStructure(details: "world4d trajectory timestamps must be strictly increasing") }
            linVel.append(poses[i].cameraCenter.subtracting(poses[i - 1].cameraCenter).scaled(by: 1.0 / dt))
            angVel.append(poses[i - 1].rotation.transposed.multiplying(poses[i].rotation).rotationVectorLog().scaled(by: 1.0 / dt))
            midTimes.append(0.5 * (poses[i - 1].timestamp + poses[i].timestamp))
        }
        let lin = try derivativeStats(vectors: linVel, times: midTimes, maxV: limits.maxLinearSpeed, maxA: limits.maxLinearAcceleration, maxJ: limits.maxLinearJerk)
        let ang = try derivativeStats(vectors: angVel, times: midTimes, maxV: limits.maxAngularSpeed, maxA: limits.maxAngularAcceleration, maxJ: limits.maxAngularJerk)
        let violated = Array(lin.violated.union(ang.violated)).sorted()
        return World4DTrajectoryReport(isSmooth: violated.isEmpty, maxLinearSpeed: lin.maxV, maxLinearAcceleration: lin.maxA, maxLinearJerk: lin.maxJ, maxAngularSpeed: ang.maxV, maxAngularAcceleration: ang.maxA, maxAngularJerk: ang.maxJ, violatedFrameIndices: violated)
    }

    public static func verifyMultiViewReprojection(
        poses: [World4DCameraExtrinsics], intrinsics: World4DCameraIntrinsics, observations: [World4DPointObservation],
        maxErrorPixels: Double, se3Tolerance: Double = 1e-5
    ) throws(BasaltError) -> World4DReprojectionReport {
        guard !poses.isEmpty, !observations.isEmpty, intrinsics.isValid, maxErrorPixels.isFinite, maxErrorPixels >= 0.0 else {
            throw .invalidRequestStructure(details: "world4d reprojection requires valid intrinsics, non-empty poses/observations, and non-negative maxErrorPixels")
        }
        for pose in poses { try requireValidSE3(pose, tolerance: se3Tolerance) }
        var sumErr = 0.0, sumSq = 0.0, maxErr = 0.0, inliers = 0
        for obs in observations {
            guard poses.indices.contains(obs.frameIndex), obs.pixel.isFinite, obs.worldPoint.isFinite else { throw .invalidRequestStructure(details: "world4d observation out of bounds or non-finite") }
            let err = try intrinsics.project(poses[obs.frameIndex].worldToCamera(obs.worldPoint)).distance(to: obs.pixel)
            guard err.isFinite else { throw .invalidRequestStructure(details: "world4d reprojection error overflow") }
            sumErr += err; sumSq += err * err; maxErr = max(maxErr, err)
            if err <= maxErrorPixels { inliers += 1 }
        }
        let n = Double(observations.count)
        return World4DReprojectionReport(isConsistent: inliers == observations.count, observationCount: observations.count, meanErrorPixels: sumErr / n, rmsErrorPixels: Foundation.sqrt(sumSq / n), maxErrorPixels: maxErr, inlierRatio: Double(inliers) / n)
    }

    public static func epipolarErrorPixels(
        poseA: World4DCameraExtrinsics, poseB: World4DCameraExtrinsics, intrinsics: World4DCameraIntrinsics,
        pixelA: World4DImagePoint, pixelB: World4DImagePoint, se3Tolerance: Double = 1e-5
    ) throws(BasaltError) -> Double {
        try requireValidSE3(poseA, tolerance: se3Tolerance); try requireValidSE3(poseB, tolerance: se3Tolerance)
        guard pixelA.isFinite, pixelB.isFinite, intrinsics.isValid else { throw .invalidRequestStructure(details: "world4d epipolar inputs must be finite with valid intrinsics") }
        let rBA = poseB.rotation.multiplying(poseA.rotation.transposed)
        let tBA = poseB.translation.subtracting(rBA.multiplying(poseA.translation))
        let kInv = intrinsics.inverseMatrix, homA = WorldVec3(x: pixelA.u, y: pixelA.v, z: 1.0)
        if tBA.norm <= 1e-9 { return try intrinsics.project(rBA.multiplying(kInv.multiplying(homA))).distance(to: pixelB) }
        let skew = World4DMatrix3x3(row0: WorldVec3(x: 0, y: -tBA.z, z: tBA.y), row1: WorldVec3(x: tBA.z, y: 0, z: -tBA.x), row2: WorldVec3(x: -tBA.y, y: tBA.x, z: 0))
        let fMat = kInv.transposed.multiplying(skew.multiplying(rBA)).multiplying(kInv)
        let homB = WorldVec3(x: pixelB.u, y: pixelB.v, z: 1.0), lineB = fMat.multiplying(homA), lineA = fMat.transposed.multiplying(homB)
        let nB = Foundation.sqrt(lineB.x * lineB.x + lineB.y * lineB.y), nA = Foundation.sqrt(lineA.x * lineA.x + lineA.y * lineA.y)
        guard nB > 1e-12, nA > 1e-12 else { throw .invalidRequestStructure(details: "world4d degenerate epipole configuration") }
        let res = Swift.abs(homB.dot(lineB))
        let err = 0.5 * res * (1.0 / nB + 1.0 / nA)
        guard err.isFinite else { throw .invalidRequestStructure(details: "world4d epipolar error overflow") }
        return err
    }
}

private extension World4DCameraConsistencyCore {
    static func invalidSE3(_ reason: String) -> World4DSE3ValidationReport {
        World4DSE3ValidationReport(isValid: false, isFinite: false, orthogonalityError: nil, determinant: nil, determinantError: nil, failureReason: reason)
    }
    static func derivativeStats(
        vectors: [WorldVec3], times: [Double], maxV: Double, maxA: Double, maxJ: Double
    ) throws(BasaltError) -> (maxV: Double, maxA: Double, maxJ: Double, violated: Set<Int>) {
        var violated: Set<Int> = []
        let peakV = try scanNorms(vectors: vectors, limit: maxV, frameOffset: 1, violated: &violated)
        let (acc, accTimes) = try differentiate(vectors: vectors, times: times)
        let peakA = try scanNorms(vectors: acc, limit: maxA, frameOffset: 2, violated: &violated)
        let (jerk, _) = try differentiate(vectors: acc, times: accTimes)
        return (peakV, peakA, try scanNorms(vectors: jerk, limit: maxJ, frameOffset: 3, violated: &violated), violated)
    }
    static func differentiate(vectors: [WorldVec3], times: [Double]) throws(BasaltError) -> ([WorldVec3], [Double]) {
        guard vectors.count >= 2 else { return ([], []) }
        var out: [WorldVec3] = [], mid: [Double] = []
        out.reserveCapacity(vectors.count - 1); mid.reserveCapacity(vectors.count - 1)
        for i in 1 ..< vectors.count {
            let dt = times[i] - times[i - 1]
            guard dt.isFinite, dt > 1e-9 else { throw .invalidRequestStructure(details: "world4d derivative timestamp step invalid") }
            out.append(vectors[i].subtracting(vectors[i - 1]).scaled(by: 1.0 / dt))
            mid.append(0.5 * (times[i - 1] + times[i]))
        }
        return (out, mid)
    }
    static func scanNorms(vectors: [WorldVec3], limit: Double, frameOffset: Int, violated: inout Set<Int>) throws(BasaltError) -> Double {
        var peak = 0.0
        for i in vectors.indices {
            let mag = vectors[i].norm
            guard mag.isFinite else { throw .invalidRequestStructure(details: "world4d trajectory derivative overflow") }
            peak = max(peak, mag)
            if mag > limit { violated.insert(i + frameOffset) }
        }
        return peak
    }
}

public struct World4DAABB: Sendable, Codable, Equatable {
    public let minPoint, maxPoint: WorldVec3
    public init(minPoint: WorldVec3, maxPoint: WorldVec3) throws(BasaltError) {
        self.minPoint = minPoint; self.maxPoint = maxPoint
        guard isValid else { throw .invalidRequestStructure(details: "world4d AABB requires finite minPoint <= maxPoint") }
    }
    public var isValid: Bool { minPoint.isFinite && maxPoint.isFinite && minPoint.x <= maxPoint.x && minPoint.y <= maxPoint.y && minPoint.z <= maxPoint.z }
    public func penetrationDepth(with other: World4DAABB) -> Double {
        let ox = min(maxPoint.x, other.maxPoint.x) - max(minPoint.x, other.minPoint.x)
        let oy = min(maxPoint.y, other.maxPoint.y) - max(minPoint.y, other.minPoint.y)
        let oz = min(maxPoint.z, other.maxPoint.z) - max(minPoint.z, other.minPoint.z)
        return (ox > 0.0 && oy > 0.0 && oz > 0.0) ? min(ox, min(oy, oz)) : 0.0
    }
    public func supportSignedDistance(to plane: World4DGroundPlane) -> Double {
        let n = plane.normal
        return plane.signedHeight(of: WorldVec3(x: n.x >= 0 ? minPoint.x : maxPoint.x, y: n.y >= 0 ? minPoint.y : maxPoint.y, z: n.z >= 0 ? minPoint.z : maxPoint.z))
    }
}

public enum World4DBoundingVolume: Sendable, Codable, Equatable {
    case aabb(World4DAABB)
    case sphere(center: WorldVec3, radius: Double)
    public var isValid: Bool {
        switch self {
        case .aabb(let box): box.isValid
        case .sphere(let center, let radius): center.isFinite && radius.isFinite && radius > 0.0
        }
    }
    public func penetrationDepth(with other: World4DBoundingVolume) -> Double {
        switch (self, other) {
        case (.aabb(let a), .aabb(let b)): return a.penetrationDepth(with: b)
        case (.sphere(let ca, let ra), .sphere(let cb, let rb)): return max(0.0, (ra + rb) - ca.subtracting(cb).norm)
        case (.sphere(let c, let r), .aabb(let b)), (.aabb(let b), .sphere(let c, let r)):
            let clamped = WorldVec3(x: min(max(c.x, b.minPoint.x), b.maxPoint.x), y: min(max(c.y, b.minPoint.y), b.maxPoint.y), z: min(max(c.z, b.minPoint.z), b.maxPoint.z))
            let dist = c.subtracting(clamped).norm
            if dist > 0.0 { return max(0.0, r - dist) }
            return r + min(min(c.x - b.minPoint.x, b.maxPoint.x - c.x), min(min(c.y - b.minPoint.y, b.maxPoint.y - c.y), min(c.z - b.minPoint.z, b.maxPoint.z - c.z)))
        }
    }
    public func supportSignedDistance(to plane: World4DGroundPlane) -> Double {
        switch self {
        case .aabb(let box): box.supportSignedDistance(to: plane)
        case .sphere(let center, let radius): plane.signedHeight(of: center) - radius
        }
    }
}

public struct World4DGroundPlane: Sendable, Codable, Equatable {
    public static let zUpZero = World4DGroundPlane(unitNormal: WorldVec3(x: 0, y: 0, z: 1), offset: 0)
    public static let yUpZero = World4DGroundPlane(unitNormal: WorldVec3(x: 0, y: 1, z: 0), offset: 0)
    public let normal: WorldVec3
    public let offset: Double
    private init(unitNormal: WorldVec3, offset: Double) { self.normal = unitNormal; self.offset = offset }
    public init(normal: WorldVec3, offset: Double) throws(BasaltError) {
        guard offset.isFinite else { throw .invalidRequestStructure(details: "world4d ground plane offset must be finite") }
        self.normal = try normal.normalized(); self.offset = offset
    }
    public var isValid: Bool { normal.isFinite && offset.isFinite && Swift.abs(normal.norm - 1.0) <= 1e-6 }
    public func signedHeight(of point: WorldVec3) -> Double { normal.dot(point) + offset }
}

public struct World4DRigidBodyState: Sendable, Codable, Equatable {
    public let bodyID: String
    public let massKg: Double
    public let centerOfMass, linearVelocity: WorldVec3
    public let boundingVolume: World4DBoundingVolume
    public let isStatic: Bool
    public init(
        bodyID: String, massKg: Double, centerOfMass: WorldVec3,
        linearVelocity: WorldVec3, boundingVolume: World4DBoundingVolume, isStatic: Bool = false
    ) throws(BasaltError) {
        self.bodyID = bodyID; self.massKg = massKg; self.centerOfMass = centerOfMass
        self.linearVelocity = linearVelocity; self.boundingVolume = boundingVolume; self.isStatic = isStatic
        guard isValid else { throw .invalidRequestStructure(details: "world4d rigid body requires valid bodyID, mass, kinematics, and volume") }
    }
    public var isValid: Bool {
        !bodyID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && massKg.isFinite && massKg > 0.0
            && centerOfMass.isFinite && linearVelocity.isFinite && boundingVolume.isValid
    }
}

public struct World4DPhysicsFrame: Sendable, Codable, Equatable {
    public let timestamp: Double
    public let bodies: [World4DRigidBodyState]
    public init(timestamp: Double, bodies: [World4DRigidBodyState]) throws(BasaltError) {
        guard timestamp.isFinite else { throw .invalidRequestStructure(details: "world4d physics frame timestamp must be finite") }
        var seen: Set<String> = []
        seen.reserveCapacity(bodies.count)
        for body in bodies {
            guard body.isValid, seen.insert(body.bodyID).inserted else { throw .invalidRequestStructure(details: "world4d invalid or duplicate rigid bodyID '\(body.bodyID)'") }
        }
        self.timestamp = timestamp; self.bodies = bodies
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self = try Self(timestamp: c.decode(Double.self, forKey: .timestamp), bodies: c.decode([World4DRigidBodyState].self, forKey: .bodies))
    }
}

public struct World4DPhysicsLimits: Sendable, Codable, Equatable {
    public let maxPenetrationDepth, maxGroundPenetration, maxFloatingGap: Double
    public let restingSpeedThreshold, gravity, maxRelativeEnergyDrift: Double
    public init(
        maxPenetrationDepth: Double = 1e-3, maxGroundPenetration: Double = 1e-3, maxFloatingGap: Double = 0.05,
        restingSpeedThreshold: Double = 0.05, gravity: Double = 9.80665, maxRelativeEnergyDrift: Double = 0.05
    ) throws(BasaltError) {
        self.maxPenetrationDepth = maxPenetrationDepth; self.maxGroundPenetration = maxGroundPenetration; self.maxFloatingGap = maxFloatingGap
        self.restingSpeedThreshold = restingSpeedThreshold; self.gravity = gravity; self.maxRelativeEnergyDrift = maxRelativeEnergyDrift
        guard isValid else { throw .invalidRequestStructure(details: "world4d physics limits must be finite and non-negative") }
    }
    public var isValid: Bool { [maxPenetrationDepth, maxGroundPenetration, maxFloatingGap, restingSpeedThreshold, gravity, maxRelativeEnergyDrift].allSatisfy { $0.isFinite && $0 >= 0.0 } }
}

public struct World4DCollisionContact: Sendable, Codable, Equatable {
    public let frameIndex: Int
    public let bodyA, bodyB: String
    public let penetrationDepth: Double
}

public enum World4DSupportViolationKind: String, Sendable, Codable, Equatable, CaseIterable {
    case sunkBelowGround = "sunk_below_ground"
    case unsupportedFloating = "unsupported_floating"
}

public struct World4DSupportViolation: Sendable, Codable, Equatable {
    public let frameIndex: Int
    public let bodyID: String
    public let kind: World4DSupportViolationKind
    public let signedClearance: Double
}

public struct World4DPhysicsValidationReport: Sendable, Codable, Equatable {
    public let isValid, energyConserved: Bool
    public let maxObservedPenetration, maxGroundPenetration, maxEnergyDrift: Double
    public let collisionViolations: [World4DCollisionContact]
    public let supportViolations: [World4DSupportViolation]
}

public enum World4DPhysicsValidatorCore: Sendable {
    public static func validateCollisions(bodies: [World4DRigidBodyState], maxPenetrationDepth: Double, frameIndex: Int = 0) throws(BasaltError) -> [World4DCollisionContact] {
        guard maxPenetrationDepth.isFinite, maxPenetrationDepth >= 0.0, bodies.allSatisfy(\.isValid) else { throw .invalidRequestStructure(details: "world4d collisions require valid bodies and finite tolerance") }
        var contacts: [World4DCollisionContact] = []
        for i in bodies.indices {
            for j in (i + 1) ..< bodies.count where !(bodies[i].isStatic && bodies[j].isStatic) {
                let depth = bodies[i].boundingVolume.penetrationDepth(with: bodies[j].boundingVolume)
                guard depth.isFinite else { throw .invalidRequestStructure(details: "world4d non-finite interpenetration depth") }
                if depth > maxPenetrationDepth { contacts.append(World4DCollisionContact(frameIndex: frameIndex, bodyA: min(bodies[i].bodyID, bodies[j].bodyID), bodyB: max(bodies[i].bodyID, bodies[j].bodyID), penetrationDepth: depth)) }
            }
        }
        contacts.sort { $0.penetrationDepth != $1.penetrationDepth ? $0.penetrationDepth > $1.penetrationDepth : ($0.bodyA != $1.bodyA ? $0.bodyA < $1.bodyA : $0.bodyB < $1.bodyB) }
        return contacts
    }

    public static func validateGroundSupport(bodies: [World4DRigidBodyState], groundPlane: World4DGroundPlane, limits: World4DPhysicsLimits, frameIndex: Int = 0) throws(BasaltError) -> [World4DSupportViolation] {
        guard bodies.allSatisfy(\.isValid), groundPlane.isValid, limits.isValid else { throw .invalidRequestStructure(details: "world4d ground support requires valid bodies, plane, and limits") }
        var violations: [World4DSupportViolation] = []
        for body in bodies where !body.isStatic {
            let clearance = body.boundingVolume.supportSignedDistance(to: groundPlane)
            guard clearance.isFinite else { throw .invalidRequestStructure(details: "world4d non-finite ground clearance") }
            if clearance < -limits.maxGroundPenetration { violations.append(World4DSupportViolation(frameIndex: frameIndex, bodyID: body.bodyID, kind: .sunkBelowGround, signedClearance: clearance)) }
            else if body.linearVelocity.norm <= limits.restingSpeedThreshold, clearance > limits.maxFloatingGap { violations.append(World4DSupportViolation(frameIndex: frameIndex, bodyID: body.bodyID, kind: .unsupportedFloating, signedClearance: clearance)) }
        }
        violations.sort { $0.bodyID != $1.bodyID ? $0.bodyID < $1.bodyID : $0.kind.rawValue < $1.kind.rawValue }
        return violations
    }

    public static func totalMechanicalEnergy(bodies: [World4DRigidBodyState], gravity: Double, groundPlane: World4DGroundPlane) throws(BasaltError) -> Double {
        guard gravity.isFinite, gravity >= 0.0, groundPlane.isValid, bodies.allSatisfy(\.isValid) else { throw .invalidRequestStructure(details: "world4d energy requires valid bodies, plane, and non-negative gravity") }
        var total = 0.0
        for body in bodies where !body.isStatic {
            let e = 0.5 * body.massKg * body.linearVelocity.dot(body.linearVelocity) + body.massKg * gravity * groundPlane.signedHeight(of: body.centerOfMass)
            guard e.isFinite else { throw .invalidRequestStructure(details: "world4d mechanical energy overflow") }
            total += e
        }
        guard total.isFinite else { throw .invalidRequestStructure(details: "world4d scene mechanical energy overflow") }
        return total
    }

    public static func validateScene(
        frames: [World4DPhysicsFrame], groundPlane: World4DGroundPlane, limits: World4DPhysicsLimits,
        allowDissipation: Bool = true, maxAbsoluteEnergyDrift: Double = 1e-3
    ) throws(BasaltError) -> World4DPhysicsValidationReport {
        guard !frames.isEmpty, groundPlane.isValid, limits.isValid, maxAbsoluteEnergyDrift.isFinite, maxAbsoluteEnergyDrift >= 0.0 else {
            throw .invalidRequestStructure(details: "world4d physics validation requires valid non-empty frames, plane, limits, and drift bound")
        }
        var contacts: [World4DCollisionContact] = [], support: [World4DSupportViolation] = []
        var maxPen = 0.0, maxGround = 0.0, maxDrift = 0.0, energyOK = true
        var baseline: Double? = nil
        for idx in frames.indices {
            guard frames[idx].timestamp.isFinite else { throw .invalidRequestStructure(details: "world4d physics frame timestamp must be finite") }
            if idx > 0, frames[idx].timestamp <= frames[idx - 1].timestamp { throw .invalidRequestStructure(details: "world4d physics frame timestamps must be strictly increasing") }
            let fc = try validateCollisions(bodies: frames[idx].bodies, maxPenetrationDepth: limits.maxPenetrationDepth, frameIndex: idx)
            maxPen = fc.reduce(maxPen) { max($0, $1.penetrationDepth) }
            contacts.append(contentsOf: fc)
            let fs = try validateGroundSupport(bodies: frames[idx].bodies, groundPlane: groundPlane, limits: limits, frameIndex: idx)
            maxGround = fs.reduce(maxGround) { $1.kind == .sunkBelowGround ? max($0, -$1.signedClearance) : $0 }
            support.append(contentsOf: fs)
            let energy = try totalMechanicalEnergy(bodies: frames[idx].bodies, gravity: limits.gravity, groundPlane: groundPlane)
            let base = baseline ?? energy
            if baseline == nil { baseline = base }
            let drift = allowDissipation ? max(0.0, energy - base) : Swift.abs(energy - base)
            maxDrift = max(maxDrift, drift)
            if drift > maxAbsoluteEnergyDrift + limits.maxRelativeEnergyDrift * max(Swift.abs(base), 1.0) { energyOK = false }
        }
        return World4DPhysicsValidationReport(isValid: contacts.isEmpty && support.isEmpty && energyOK, energyConserved: energyOK, maxObservedPenetration: maxPen, maxGroundPenetration: maxGround, maxEnergyDrift: maxDrift, collisionViolations: contacts, supportViolations: support)
    }
}
