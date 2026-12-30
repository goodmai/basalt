import Foundation

enum USDAPropertyApplier {
    private static let axisVectors: [String: SIMD3<Double>] = [
        "X": SIMD3(1, 0, 0), "Y": SIMD3(0, 1, 0), "Z": SIMD3(0, 0, 1),
        "-X": SIMD3(-1, 0, 0), "-Y": SIMD3(0, -1, 0), "-Z": SIMD3(0, 0, -1),
    ]
    private static let breakThresholdKeys: Set<String> = [
        "physics:breakForce",
        "physics:breakTorque",
        "pxr:usd:physics:breakForce",
        "pxr:usd:physics:breakTorque",
    ]
    private static let semanticClassKeys: Set<String> = [
        "semantic:class",
        "semantics:labels:class",
        "semantics:labels:wikidata_class",
        "semantic:wikidata_class:params:semanticData",
    ]
    private static let wikidataKeys: Set<String> = [
        "wikidata",
        "semantics:labels:wikidata",
        "semantics:labels:wikidata_qcode",
        "semantic:wikidata_qcode:params:semanticData",
    ]

    static func apply(name: String, value: USDAValue, to record: inout USDAPrimRecord) throws(BasaltError) {
        if case .word("None") = value { return }
        if try applyGeometry(name: name, value: value, to: &record) { return }
        if try applyPhysics(name: name, value: value, to: &record) { return }
        if try applyMaterialAndBreak(name: name, value: value, to: &record) { return }
        if try applyJoint(name: name, value: value, to: &record) { return }
        applySemanticsAndVisibility(name: name, value: value, to: &record)
    }

    private static func applyGeometry(name: String, value: USDAValue, to record: inout USDAPrimRecord) throws(BasaltError) -> Bool {
        switch name {
        case "extent": record.extent = try parseExtent(value)
        case "points": try applyPoints(value, to: &record)
        case "xformOp:translate": record.translate = try parseVec3(value, name: name)
        case "xformOp:scale": record.scale = try parseVec3(value, name: name)
        case "size": record.cubeSize = try parseBounded(value, name: name, positive: true)
        case "radius": record.radius = try parseBounded(value, name: name, positive: true)
        case "height": record.height = try parseBounded(value, name: name, positive: true)
        case "axis":
            guard case .string(let s) = value, s == "X" || s == "Y" || s == "Z" else {
                throw SimReadyUSDAParser.invalid("Property 'axis' must be \"X\", \"Y\", or \"Z\"")
            }
            record.geomAxis = s
        default: return false
        }
        return true
    }

    private static func applyPhysics(name: String, value: USDAValue, to record: inout USDAPrimRecord) throws(BasaltError) -> Bool {
        switch name {
        case "physics:mass": record.massKg = try parseBounded(value, name: name, positive: false)
        case "newton:mass": record.newtonMassKg = try parseBounded(value, name: name, positive: false)
        case "pxr:usd:physics_mass": record.pxrMassKg = try parseBounded(value, name: name, positive: false)
        case "physics:staticFriction": record.staticFriction = try parseBounded(value, name: name, positive: false)
        case "physics:dynamicFriction": record.dynamicFriction = try parseBounded(value, name: name, positive: false)
        case "physics:restitution": record.restitution = try parseRestitution(value, name: name)
        case "newton:staticFriction": record.newtonStaticFriction = try parseBounded(value, name: name, positive: false)
        case "newton:dynamicFriction": record.newtonDynamicFriction = try parseBounded(value, name: name, positive: false)
        case "newton:restitution": record.newtonRestitution = try parseRestitution(value, name: name)
        default: return false
        }
        return true
    }

    private static func applyMaterialAndBreak(name: String, value: USDAValue, to record: inout USDAPrimRecord) throws(BasaltError) -> Bool {
        if breakThresholdKeys.contains(name) {
            try validateBreakThreshold(value, name: name)
            return true
        }
        switch name {
        case "material:binding:physics":
            record.physicsMaterialBinding = try parseTargetPath(value, name: name, allowEmpty: true)
        case "material:binding":
            record.materialBinding = try parseTargetPath(value, name: name, allowEmpty: true)
        case "newton:rollingFriction", "newton:torsionalFriction":
            _ = try parseBounded(value, name: name, positive: false)
        default:
            return false
        }
        return true
    }

    private static func applyJoint(name: String, value: USDAValue, to record: inout USDAPrimRecord) throws(BasaltError) -> Bool {
        switch name {
        case "physics:body0": record.jointBody0 = try parseTargetPath(value, name: name, allowEmpty: true)
        case "physics:body1": record.jointBody1 = try parseTargetPath(value, name: name, allowEmpty: false)
        case "physics:axis": record.jointAxis = try parseJointAxis(value)
        case "physics:lowerLimit": record.jointLowerLimit = try parseJointLimit(value, name: name, isLower: true)
        case "physics:upperLimit": record.jointUpperLimit = try parseJointLimit(value, name: name, isLower: false)
        case "physics:localPos0": record.jointLocalPos0 = try parseVec3(value, name: name)
        default: return false
        }
        return true
    }

    private static func applySemanticsAndVisibility(name: String, value: USDAValue, to record: inout USDAPrimRecord) {
        if semanticClassKeys.contains(name) {
            if let text = extractSemanticString(value) { record.semanticClass = text }
        } else if wikidataKeys.contains(name) {
            if let text = extractSemanticString(value) { record.wikidataID = text }
        } else if name == "purpose", case .string(let s) = value {
            record.purpose = s
        } else if name == "visibility", case .string(let s) = value {
            record.visibility = s
        }
    }
}

extension USDAPropertyApplier {
    private static func parseNumber(_ value: USDAValue, name: String) throws(BasaltError) -> Double {
        guard case .number(let v) = value, v.isFinite else {
            throw SimReadyUSDAParser.invalid("Property '\(name)' must be a finite number")
        }
        return v
    }

    private static func parseJointLimit(_ value: USDAValue, name: String, isLower: Bool) throws(BasaltError) -> Double? {
        switch value {
        case .unbounded(let positive):
            guard positive == !isLower else {
                throw SimReadyUSDAParser.invalid("Property '\(name)' has invalid unbounded infinity sign")
            }
            return nil
        case .number(let v) where v.isFinite:
            return v
        default:
            throw SimReadyUSDAParser.invalid("Property '\(name)' must be a finite number")
        }
    }

    private static func validateBreakThreshold(_ value: USDAValue, name: String) throws(BasaltError) {
        switch value {
        case .unbounded(let positive):
            guard positive else {
                throw SimReadyUSDAParser.invalid("Property '\(name)' cannot be negative infinity")
            }
        case .number(let v) where v.isFinite && v >= 0:
            break
        default:
            throw SimReadyUSDAParser.invalid("Property '\(name)' must be a non-negative finite number or inf")
        }
    }

    private static func parseBounded(_ value: USDAValue, name: String, positive: Bool) throws(BasaltError) -> Double {
        let v = try parseNumber(value, name: name)
        guard positive ? v > 0 : v >= 0 else {
            throw SimReadyUSDAParser.invalid("Property '\(name)' must be \(positive ? "> 0" : ">= 0")")
        }
        return v
    }

    private static func parseRestitution(_ value: USDAValue, name: String) throws(BasaltError) -> Double {
        let v = try parseNumber(value, name: name)
        guard (0.0 ... 1.0).contains(v) else {
            throw SimReadyUSDAParser.invalid("Property '\(name)' must be in [0, 1]")
        }
        return v
    }

    private static func parseVec3(_ value: USDAValue, name: String) throws(BasaltError) -> SIMD3<Double> {
        guard case .tuple(let items) = value, items.count == 3 else {
            throw SimReadyUSDAParser.invalid("Property '\(name)' must be a 3-element numeric tuple")
        }
        return SIMD3(try parseNumber(items[0], name: name), try parseNumber(items[1], name: name), try parseNumber(items[2], name: name))
    }

    private static func parseExtent(_ value: USDAValue) throws(BasaltError) -> (min: SIMD3<Double>, max: SIMD3<Double>) {
        guard case .array(let pair) = value, pair.count == 2 else {
            throw SimReadyUSDAParser.invalid("Property 'extent' must contain [min, max] 3-tuples")
        }
        let lo = try parseVec3(pair[0], name: "extent"), hi = try parseVec3(pair[1], name: "extent")
        guard lo.x <= hi.x, lo.y <= hi.y, lo.z <= hi.z else {
            throw SimReadyUSDAParser.invalid("Property 'extent' has min > max")
        }
        return (lo, hi)
    }

    private static func applyPoints(_ value: USDAValue, to record: inout USDAPrimRecord) throws(BasaltError) {
        guard case .array(let items) = value, !items.isEmpty else { return }
        var lo = SIMD3<Double>(repeating: Double.infinity), hi = SIMD3<Double>(repeating: -Double.infinity)
        for item in items {
            let p = try parseVec3(item, name: "points")
            lo = SIMD3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
            hi = SIMD3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
        }
        (record.pointsMin, record.pointsMax) = (lo, hi)
    }

    private static func parseJointAxis(_ value: USDAValue) throws(BasaltError) -> SIMD3<Double> {
        if case .string(let token) = value {
            guard let axis = axisVectors[token] else {
                throw SimReadyUSDAParser.invalid("Invalid physics:axis token '\(token)'")
            }
            return axis
        }
        let v = try parseVec3(value, name: "physics:axis")
        let mag = (v.x * v.x + v.y * v.y + v.z * v.z).squareRoot()
        guard mag.isFinite, mag > 0 else {
            throw SimReadyUSDAParser.invalid("physics:axis vector must be non-zero and finite")
        }
        return v / mag
    }

    private static func parseTargetPath(_ value: USDAValue, name: String, allowEmpty: Bool) throws(BasaltError) -> String? {
        let raw: String
        switch value {
        case .path(let p): raw = p
        case .array(let items):
            if items.isEmpty, allowEmpty { return nil }
            guard let first = items.first, case .path(let p) = first else {
                throw SimReadyUSDAParser.invalid("Relationship '\(name)' must reference a prim path")
            }
            raw = p
        default: throw SimReadyUSDAParser.invalid("Relationship '\(name)' must reference a prim path")
        }
        let normalized = raw.count > 1 && raw.hasSuffix("/") ? String(raw.dropLast()) : raw
        guard normalized.hasPrefix("/"), !normalized.contains("//"), normalized.utf8.allSatisfy({ $0 >= 0x20 && $0 != 0x7F }) else {
            throw SimReadyUSDAParser.invalid("Relationship '\(name)' has invalid prim path '\(raw)'")
        }
        return normalized
    }

    private static func extractSemanticString(_ value: USDAValue) -> String? {
        switch value {
        case .string(let s):
            let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        case .array(let items):
            for item in items {
                if let text = extractSemanticString(item) { return text }
            }
            return nil
        default:
            return nil
        }
    }
}
