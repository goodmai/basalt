extension KVCacheGeometry {
    public func bytes(tokens: TokenCount, kvPrecision: KVPrecision? = nil, zones: KVZones? = nil) -> ByteCount {
        if let lastKV { return lastKV.reservedBytes(tokens: tokens) }
        let count = max(0, tokens.rawValue)
        let windowed = Double(window > 0 ? min(count, window) : count)
        let exact = kvPrecision == nil || keepsNativeKVPrecision ? count : min(count, zones?.maxFullPrecisionTokens ?? 0)
        let middle = zones?.keptMiddleTokens(count - exact) ?? (count - exact)
        let precision = zones?.middleStaysFullPrecision == true ? nil : kvPrecision
        let growing = Double(exact) * bytesPerToken(nil) + Double(middle) * bytesPerToken(precision)
        return Self.totalBytes(growing + windowedElementsPerToken * windowed * Self.activationBytes, fixed: fixedStateBytes)
    }

    private static func totalBytes(_ variable: Double, fixed: Int64) -> ByteCount {
        guard variable >= 0, variable < Double(Int64.max) else { return ByteCount(Int64.max) }
        return ByteCount(Int64(clamping: Int128(Int64(variable)) + Int128(fixed)))
    }

    public func conversionPeakBytes(tokens: TokenCount, kvPrecision: KVPrecision?, zones: KVZones? = nil) -> ByteCount {
        guard permitsKVQuantization, kvPrecision != nil, zones == nil else { return bytes(tokens: tokens, kvPrecision: kvPrecision, zones: zones) }
        let quantizedCopy = Double(max(0, tokens.rawValue)) * bytesPerToken(kvPrecision)
        return Self.totalBytes(quantizedCopy, fixed: bytes(tokens: tokens).rawValue)
    }

    public func maxPromptTokens(fitting budget: ByteCount, kvPrecision: KVPrecision?, zones: KVZones? = nil) -> TokenCount {
        let unquantized = maxTokens(fitting: budget)
        guard permitsKVQuantization, kvPrecision != nil else { return unquantized }
        if zones != nil { return maxTokens(fitting: budget, kvPrecision: kvPrecision, zones: zones) }
        var fits = 0
        var tooMany = unquantized.rawValue + 1
        while tooMany - fits > 1 {
            let mid = fits + (tooMany - fits) / 2
            if conversionPeakBytes(tokens: TokenCount(mid), kvPrecision: kvPrecision) <= budget { fits = mid } else { tooMany = mid }
        }
        return TokenCount(fits)
    }

    public func maxTokens(
        fitting budget: ByteCount, kvPrecision: KVPrecision?, promptTokens: TokenCount, quantizedKVStart: Int = defaultQuantizedKVStart,
        zones: KVZones? = nil
    ) -> TokenCount {
        if zones != nil { return maxTokens(fitting: budget, kvPrecision: kvPrecision, zones: zones) }
        let unquantized = maxTokens(fitting: budget)
        guard permitsKVQuantization, kvPrecision != nil, unquantized.rawValue > quantizedKVStart else { return unquantized }
        let convertedAt = TokenCount(max(promptTokens.rawValue, quantizedKVStart + 1))
        guard conversionPeakBytes(tokens: convertedAt, kvPrecision: kvPrecision) <= budget else { return TokenCount(quantizedKVStart) }
        return maxTokens(fitting: budget, kvPrecision: kvPrecision)
    }

    public func maxTokens(fitting budget: ByteCount, kvPrecision: KVPrecision? = nil, zones: KVZones?) -> TokenCount {
        let uniform = maxTokens(fitting: budget, kvPrecision: kvPrecision).rawValue
        guard permitsKVQuantization, kvPrecision != nil, let zones, uniform < Int(Int32.max) else { return TokenCount(uniform) }
        var fits = min(uniform, maxTokens(fitting: budget).rawValue)
        var tooMany = Int(min(Double(uniform) / (1 - zones.evictedMiddleFraction), Double(Int32.max))) + 1
        while tooMany - fits > 1 {
            let mid = fits + (tooMany - fits) / 2
            if bytes(tokens: TokenCount(mid), kvPrecision: kvPrecision, zones: zones) <= budget { fits = mid } else { tooMany = mid }
        }
        return TokenCount(fits)
    }

    public func maxTokens(fitting budget: ByteCount, kvPrecision: KVPrecision? = nil) -> TokenCount {
        if let lastKV { return lastKV.maxTokens(fitting: budget) }
        let room = Double(Int128(budget.rawValue) - Int128(fixedStateBytes))
        guard room > 0 else { return 0 }
        let growing = bytesPerToken(kvPrecision)
        let windowed = windowedElementsPerToken * Self.activationBytes
        let tokens: Double
        if window > 0, windowed > 0, room >= (growing + windowed) * Double(window) {
            tokens = growing > 0 ? Double(window) + (room - (growing + windowed) * Double(window)) / growing : .infinity
        } else {
            tokens = growing + windowed > 0 ? room / (growing + windowed) : .infinity
        }
        return TokenCount(Int(min(tokens, Double(Int32.max))))
    }
}
