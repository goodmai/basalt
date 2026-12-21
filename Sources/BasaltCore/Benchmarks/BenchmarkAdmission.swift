import Foundation

package struct BenchmarkAdmission: Sendable, Equatable {
    package let model: String
    package let epoch: Int
    package let maxTokens: Int
    package let cachePolicy: String

    init?(_ request: GenerationRequest, model: String, epoch: Int) {
        guard request.origin.source == "benchmark", let limit = request.maxTokens, epoch > 0 else { return nil }
        self.model = Self.identifier(model) ?? "local@\(epoch)"
        self.epoch = epoch
        maxTokens = limit
        cachePolicy = "reuse:" + (request.kvPrecision?.description ?? "default")
    }

    package static func identifier(_ value: String) -> String? {
        let parts = value.split(separator: "/", omittingEmptySubsequences: false)
        guard (1...2).contains(parts.count), value.utf8.count <= 192,
              parts.allSatisfy({ part in
                  !part.isEmpty && !part.hasPrefix(".") &&
                  part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "-_.".contains($0)) }
              }) else { return nil }
        return value
    }
}
