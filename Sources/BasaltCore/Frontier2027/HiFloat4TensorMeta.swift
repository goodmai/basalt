import Foundation

package struct HiFloat4TensorMeta: Sendable, Codable, Equatable {
    package static let metadataPrefix = "hifloat4."

    package var layout: HiFloat4Layout
    package var originalDType: String
    package var is3D: Bool?

    package init(layout: HiFloat4Layout, originalDType: String, is3D: Bool? = nil) {
        self.layout = layout
        self.originalDType = originalDType
        self.is3D = is3D
    }

    package static func descriptor(_ entry: String, decoder: JSONDecoder) -> Self? {
        guard let meta = try? decoder.decode(HiFloat4TensorMeta.self, from: Data(entry.utf8)),
              meta.layout.group1Size == HiFloat4Config.defaultGroup1Size,
              meta.layout.group2Size == HiFloat4Config.defaultGroup2Size,
              ["bfloat16", "bf16", "float16", "f16", "float32", "f32"].contains(meta.originalDType.lowercased()) else {
            return nil
        }
        return meta
    }

    package func validateStorage(codes: [Int], s0: [Int], s1: [Int], s2: [Int]) throws(FisherQuantError) {
        let is3D = self.is3D ?? (layout.experts > 1)
        let padded = try FisherQuantHiFloat4Core.paddedColumnCount(columns: layout.originalColumns, group1Size: layout.group1Size)
        guard layout.paddedColumns == padded, padded.isMultiple(of: 2), layout.group2Size > 0,
              layout.experts > 0, layout.originalRows > 0, is3D || layout.experts == 1,
              layout.paddedColumns.isMultiple(of: layout.group1Size),
              layout.group1Size.isMultiple(of: layout.group2Size) else {
            throw .corruptedPayload(reason: "invalid HiFloat4 layout")
        }
        let codeShape = is3D ? [layout.experts, layout.originalRows, layout.paddedColumns / 2] : [layout.originalRows, layout.paddedColumns / 2]
        let g1Shape = is3D ? [layout.experts, layout.originalRows, layout.paddedColumns / layout.group1Size] : [layout.originalRows, layout.paddedColumns / layout.group1Size]
        let g2Shape = is3D ? [layout.experts, layout.originalRows, layout.paddedColumns / layout.group2Size] : [layout.originalRows, layout.paddedColumns / layout.group2Size]
        guard codes == codeShape, s0 == [layout.experts], s1 == g1Shape, s2 == g2Shape else {
            throw .corruptedPayload(reason: "unexpected HiFloat4 tensor shape")
        }
    }
}
