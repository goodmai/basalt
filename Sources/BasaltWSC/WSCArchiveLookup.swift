import Foundation

public protocol WSCArchiveLookup: Sendable {
    var minOrder: Int { get }
    var maxOrder: Int { get }
    var tier1MaxOrder: Int { get }
    func tryLookupSync(contextTokens: [UInt32]) -> WSCContextEntry?
    func tryLookupTier1Sync(contextTokens: [UInt32]) -> WSCContextEntry?
    func prefetch(contextTokens: [UInt32], epoch: UInt64)
    func prefetchTier1(contextTokens: [UInt32])
    func close() async
}

extension WSCArchiveLookup {
    public var tier1MaxOrder: Int { min(3, maxOrder) }

    public func tryLookupTier1Sync(contextTokens: [UInt32]) -> WSCContextEntry? {
        guard !contextTokens.isEmpty, contextTokens.count + 1 <= tier1MaxOrder else {
            return nil
        }
        return tryLookupSync(contextTokens: contextTokens)
    }

    public func prefetchTier1(contextTokens: [UInt32]) {}
    public func close() async {}
}
