import BasaltCore
import Foundation

public enum PrefixPinPriority: Int, Sendable, Codable, Comparable {
    case low = 0
    case normal = 1
    case agentTool = 2
    case systemPrompt = 3

    public static func < (lhs: PrefixPinPriority, rhs: PrefixPinPriority) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

public struct ProgrammaticPinRequest: Sendable, Equatable {
    public var namespace: String
    public var tokens: [Int]
    public var ttlSeconds: Double
    public var priority: PrefixPinPriority

    public init(
        namespace: String,
        tokens: [Int],
        ttlSeconds: Double = 300,
        priority: PrefixPinPriority = .agentTool
    ) {
        self.namespace = namespace
        self.tokens = tokens
        self.ttlSeconds = ttlSeconds
        self.priority = priority
    }
}

extension PromptCacheTree {
    mutating func store(
        _ namespace: String,
        tokens: [Int],
        cache: PromptCache,
        policy: CacheStorePolicy,
        drainSource: Bool = false
    ) {
        guard policy.allowStore else { return }
        store(namespace, tokens: tokens, cache: cache, drainSource: drainSource)
    }

    mutating func pinTokenPrefix(
        _ request: ProgrammaticPinRequest,
        now: Double
    ) -> PrefixPinToken? {
        _ = expirePrefixPins(now: now)
        let effectiveMaxTTL = prefixPins.policy.maxTTLSeconds
        guard prefixPins.policy.enabled,
              prefixPins.policy.maxPins > 0,
              effectiveMaxTTL.isFinite, effectiveMaxTTL > 0,
              request.ttlSeconds.isFinite, request.ttlSeconds > 0,
              now.isFinite,
              !request.tokens.isEmpty,
              let root = roots[request.namespace]
        else { return nil }

        let path = Self.walk(from: root, along: request.tokens)
        guard let last = path.last else { return nil }
        let matchedTokens = path.reduce(0) { $0 + $1.used }
        guard matchedTokens == request.tokens.count else { return nil }

        let targetNode = last.used < last.node.tokens.count ? splitNodeForPin(last.node, at: last.used) : last.node
        let expiresAt = now + min(request.ttlSeconds, effectiveMaxTTL)
        guard expiresAt.isFinite else { return nil }

        let existingIndex = prefixPins.records.firstIndex(where: { $0.namespace == request.namespace })
        let neededSlots = existingIndex == nil ? prefixPins.records.count + 1 : prefixPins.records.count
        guard neededSlots <= prefixPins.policy.maxPins else { return nil }
        var replacedOther = false
        if let existingIndex {
            let previous = prefixPins.records.remove(at: existingIndex)
            previous.node.pins -= 1
            replacedOther = previous.node !== targetNode
        }
        prefixPins.nextID += 1
        let id = PrefixPinID(prefixPins.nextID)
        targetNode.pins += 1
        let record = PrefixPinRecord(
            id: id,
            namespace: request.namespace,
            node: targetNode,
            pinnedTokens: matchedTokens,
            expiresAtSeconds: expiresAt
        )
        prefixPins.records.append(record)
        if replacedOther { evict() }
        return PrefixPinToken(id: id, namespace: request.namespace, pinnedTokens: matchedTokens, expiresAtSeconds: expiresAt)
    }

    @discardableResult
    mutating func evictNamespace(_ namespace: String, forcePinned: Bool = false) -> ByteCount {
        var freed: ByteCount = .zero
        if qwenTail?.namespace == namespace {
            freed += dropQwenTail()
        }
        guard let root = roots[namespace] else { return freed }
        if forcePinned {
            var remaining: [PrefixPinRecord] = []
            for record in prefixPins.records {
                if record.namespace == namespace {
                    record.node.pins -= 1
                } else {
                    remaining.append(record)
                }
            }
            prefixPins.records = remaining
        }
        return freed + purgeUnpinnedLeaves(under: root)
    }

    @discardableResult
    mutating func evictPrefix(_ tokens: [Int], in namespace: String) -> ByteCount {
        guard !tokens.isEmpty else { return .zero }
        var freed: ByteCount = .zero
        if let tail = qwenTail,
           tail.namespace == namespace,
           tail.tokens.starts(with: tokens) || tokens.starts(with: tail.tokens)
        {
            freed += dropQwenTail()
        }
        guard let root = roots[namespace] else { return freed }
        let path = Self.walk(from: root, along: tokens)
        guard let last = path.last else { return freed }
        let matched = path.reduce(0) { $0 + $1.used }
        guard matched == tokens.count else { return freed }
        let node = last.used < last.node.tokens.count ? splitNodeForPin(last.node, at: last.used) : last.node
        return freed + purgeUnpinnedLeaves(under: node)
    }

    @discardableResult
    mutating func evictUnpinned(toTargetBytes target: ByteCount) -> ByteCount {
        let clamped = max(.zero, target)
        guard byteCount > clamped else { return .zero }
        return makeRoom(max(.zero, byteBudget - clamped))
    }

    static func firstUnpinnedLeaf(under subtree: PromptCacheNode) -> PromptCacheNode? {
        var stack: [PromptCacheNode] = [subtree]
        while let node = stack.popLast() {
            if node.children.isEmpty {
                if node.pins == 0, !node.tokens.isEmpty { return node }
            } else {
                stack.append(contentsOf: node.children.values)
            }
        }
        return nil
    }
}
