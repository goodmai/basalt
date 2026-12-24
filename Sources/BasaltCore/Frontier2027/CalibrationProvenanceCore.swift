import CryptoKit
import Foundation

public struct CalibrationProvenance: Sendable, Codable, Equatable {
    public var backend: String
    public var device: String
    public var seed: UInt64
    public var calibrationOrderSHA256: String
    public var recipeSpec: String

    public init(
        backend: String,
        device: String,
        seed: UInt64,
        calibrationOrderSHA256: String,
        recipeSpec: String
    ) {
        self.backend = backend
        self.device = device
        self.seed = seed
        self.calibrationOrderSHA256 = calibrationOrderSHA256.lowercased()
        self.recipeSpec = recipeSpec
    }

    enum CodingKeys: String, CodingKey {
        case backend
        case device
        case seed
        case calibrationOrderSHA256 = "calibration_order_sha256"
        case recipeSpec = "recipe_spec"
    }

    public static func computeOrderSHA256(sampleIdentifiers: [String]) -> String {
        var hasher = SHA256()
        for identifier in sampleIdentifiers {
            let utf8 = Data(identifier.utf8)
            var length = UInt64(utf8.count).littleEndian
            withUnsafeBytes(of: &length) { hasher.update(bufferPointer: $0) }
            hasher.update(data: utf8)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public func validate() throws(BasaltError) {
        let fields = [backend, device, recipeSpec]
        for field in fields {
            let trimmed = field.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, trimmed.utf8.count <= 256,
                  !field.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }) else {
                throw .invalidRequestStructure(details: "provenance: backend, device, and recipe_spec must be non-empty printable strings (<=256 bytes)")
            }
        }
        guard BasaltLockfile.isValidSHA256Hex(calibrationOrderSHA256) else {
            throw .invalidRequestStructure(details: "provenance: calibration_order_sha256 must be 64 lowercase hex characters")
        }
    }

    public func toJSONDictionary() -> [String: Any] {
        [
            "backend": backend,
            "device": device,
            "seed": seed,
            "calibration_order_sha256": calibrationOrderSHA256,
            "recipe_spec": recipeSpec,
        ]
    }
}
