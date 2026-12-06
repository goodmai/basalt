import Foundation

public protocol WSCArchiveLookup: Sendable {
    var minOrder: Int { get }
    var maxOrder: Int { get }
    func tryLookupSync(contextTokens: [UInt32]) -> WSCContextEntry?
    func prefetch(contextTokens: [UInt32], epoch: UInt64)
    func close() async
}

extension WSCArchiveLookup {
    public func close() async {}
}
