import MLX

struct BatchCacheSnapshot {
    enum Part {
        case tensors([MLXArray])
        case metadata([String])
    }

    let tensors: [MLXArray]
    let metadata: [String]
    let rows: Int
    let length: Int

    static func receive(_ part: Part, pending: inout Part?) -> Self? {
        switch (pending, part) {
        case (.tensors(let tensors)?, .metadata(let metadata)), (.metadata(let metadata)?, .tensors(let tensors)):
            pending = nil
            return Self(tensors, metadata)
        default:
            pending = part
            return nil
        }
    }

    private init?(_ arrays: [MLXArray], _ metadata: [String]) {
        self.metadata = metadata
        guard let first = arrays.first else {
            tensors = []
            rows = 0
            length = 0
            return
        }
        let dimensions = first.shape
        guard [2, 4, 6].contains(arrays.count), dimensions.count == 4, dimensions.allSatisfy({ $0 > 0 }),
              arrays.allSatisfy({
                  $0.ndim == 4 && $0.dim(3) > 0 && $0.shape.prefix(3) == dimensions.prefix(3)
              }) else { return nil }
        rows = dimensions[0]
        length = dimensions[2]
        tensors = arrays.map { $0[.ellipsis] }
    }

    var dense: Bool {
        tensors.isEmpty || (tensors.count == 2 && tensors[0].dtype.isRealInferenceFloat && tensors[0].dtype == tensors[1].dtype)
    }

    func padding(after header: [String], withPositions: Bool = false) -> [Int]? {
        if rows == 0 && metadata.isEmpty { return [] }
        guard metadata.count == header.count + rows * (withPositions ? 2 : 1),
              metadata.starts(with: header) else { return nil }
        let result = metadata.dropFirst(header.count).prefix(rows).compactMap(Int.init)
        guard result.count == rows, result.allSatisfy({ (0 ... length).contains($0) }) else { return nil }
        return result
    }

    func pagedPadding(blockTokens: Int) -> [Int]? {
        let header = ["paged-v1", String(blockTokens), String(length)]
        if tensors.isEmpty {
            if metadata.isEmpty { return [] }
            guard metadata.starts(with: header),
                  metadata.dropFirst(header.count).allSatisfy({ $0 == "0" }) else { return nil }
            return Array(repeating: 0, count: metadata.count - header.count)
        }
        guard dense, let result = padding(after: header), result.contains(0) else { return nil }
        return result
    }
}
