import Foundation

struct KVRoom: Sendable, Equatable {
    let promptTokens: Int
    let fitting: Int
    let kvPrecision: KVPrecision?

    var room: Int { Int(clamping: Int128(fitting) - Int128(promptTokens)) }

    func refusal(under directive: MemoryDirective) -> BasaltError? {
        if directive.limitsAdmission, promptTokens >= MemoryDirective.longContextTokens || room <= 0 {
            return .memoryPressure(retryAfterSeconds: MemoryDirective.retryAfterSeconds)
        }
        return room > 0 ? nil : .contextLengthExceeded(maxTokens: fitting, requested: Int(clamping: Int128(promptTokens) + 1))
    }
}

struct KVPlanner: Sendable {
    let maxTokens: Int
    let precisionLadder: [KVPrecision?]
    let zones: KVZones?
    var takesZones = true
    var takesEviction = true
    var takesQuantization = true
    var takesFullPrecisionEviction = false
    var geometry = KVCacheGeometry(parameterProxy: 4)

    var isAdaptive: Bool { geometry.lastKV == nil && precisionLadder.count > 1 }

    var activeZones: KVZones? {
        guard geometry.lastKV == nil else { return nil }
        guard takesZones else { return takesFullPrecisionEviction ? zones?.keepingMiddleFullPrecision() : nil }
        return takesEviction ? zones : zones?.evicting(0)
    }

    func fit(promptTokens: Int, wantedTokens: Int, budget: ByteCount) -> KVRoom {
        let zones = activeZones
        let fits = (takesQuantization && geometry.lastKV == nil ? precisionLadder : [nil]).map { wanted in
            let precision = zones == nil ? wanted?.uniform : wanted
            let fitting = geometry.maxTokens(
                fitting: budget, kvPrecision: precision, promptTokens: TokenCount(promptTokens), zones: zones).rawValue
            return KVRoom(promptTokens: promptTokens, fitting: fitting, kvPrecision: precision)
        }
        return fits.first { $0.fitting >= wantedTokens }
            ?? fits.max { $0.fitting < $1.fitting }
            ?? KVRoom(promptTokens: promptTokens, fitting: 0, kvPrecision: nil)
    }

    func room(promptTokens: Int, requestedMaxTokens: Int?, budget: ByteCount) -> KVRoom {
        let wanted = Int128(promptTokens) + Int128(min(requestedMaxTokens ?? 1, maxTokens))
        return fit(promptTokens: promptTokens, wantedTokens: Int(clamping: wanted), budget: budget)
    }

    func cap(for room: KVRoom) -> Int {
        min(maxTokens, room.room)
    }

    func effectiveMaxTokens(requested: Int?, room: KVRoom) -> Int {
        max(0, min(requested ?? maxTokens, maxTokens, room.room))
    }

    func validated(_ request: GenerationRequest, in room: KVRoom) throws(BasaltError) -> GenerationRequest {
        let cap = cap(for: room)
        let validated = try request.validated(defaultMaxTokens: cap).withKVPrecision(room.kvPrecision)
        guard let wanted = request.maxTokens, wanted > cap else { return validated }
        return validated.withMaxTokens(cap)
    }

    func reservationBytes(promptTokens: Int, for request: GenerationRequest) -> ByteCount {
        let count = Int128(promptTokens) + Int128(request.maxTokens ?? maxTokens)
        return geometry.bytes(tokens: TokenCount(Int(clamping: count)), kvPrecision: request.kvPrecision, zones: activeZones)
    }
}

struct KVReservations: Sendable {
    private(set) var bytes: [Int: ByteCount] = [:]

    var held: ByteCount { bytes.values.reduce(.zero, +) }

    mutating func reserve(_ wanted: ByteCount, for ticket: Int, within budget: ByteCount) -> Bool {
        let held = held
        guard wanted >= 0, held == 0 || Int128(held.rawValue) + Int128(wanted.rawValue) <= Int128(budget.rawValue) else {
            return false
        }
        bytes[ticket] = wanted
        return true
    }

    mutating func release(_ ticket: Int) {
        bytes[ticket] = nil
    }
}
