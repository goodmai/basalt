import CoreFoundation
import Foundation

extension ExtendedExternalQuantDetector {
    static func parseStrictInt(_ raw: Any?, key: String, path: String) throws(BasaltError) -> Int? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let num = raw as? NSNumber else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid integer for '\(key)'")
        }
        if CFGetTypeID(num) == CFBooleanGetTypeID() || CFNumberIsFloatType(num) {
            throw .modelConfigurationInvalid(path: path, reason: "invalid integer type for '\(key)'")
        }
        let dec = NSDecimalNumber(decimal: num.decimalValue)
        guard let intVal = Int(exactly: dec.int64Value),
              dec.compare(NSDecimalNumber(value: intVal)) == .orderedSame else {
            throw .modelConfigurationInvalid(path: path, reason: "non-exact integer for '\(key)'")
        }
        return intVal
    }

    static func parseStrictDouble(_ raw: Any?, key: String, path: String) throws(BasaltError) -> Double? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid number for '\(key)'")
        }
        let val = num.doubleValue
        guard val.isFinite else {
            throw .modelConfigurationInvalid(path: path, reason: "non-finite number for '\(key)'")
        }
        return val
    }

    static func parseStrictBool(_ raw: Any?, key: String, path: String) throws(BasaltError) -> Bool? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let num = raw as? NSNumber, CFGetTypeID(num) == CFBooleanGetTypeID() else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid boolean for '\(key)'")
        }
        return num.boolValue
    }
}
