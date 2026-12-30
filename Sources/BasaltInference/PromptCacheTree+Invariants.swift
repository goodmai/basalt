import BasaltCore

extension PromptCacheTree {
    func checkInvariants(leases: Int? = nil) -> [String] {
        var problems: [String] = []
        let tailBytes = qwenTail?.bytes ?? 0
        let tailSnapshots = qwenTail?.snapshotBytes ?? 0
        var (bytes, snapshots, pins) = (tailBytes, tailSnapshots, 0)
        var pending = Array(roots.values)
        while let node = pending.popLast() {
            bytes += node.bytes
            snapshots += node.snapshot?.bytes ?? 0
            pins += node.pins
            if node.pins < 0 { problems.append("a \(node.tokens.count)-token node has \(node.pins) pins") }
            if let orphan = node.orphanOffset, orphan < 0 || orphan >= node.tokens.count {
                problems.append("a \(node.tokens.count)-token node has orphanOffset \(orphan)")
            }
            pending.append(contentsOf: node.children.values)
        }
        if bytes != byteCount { problems.append("byteCount is \(byteCount.rawValue) but the nodes hold \(bytes.rawValue) bytes") }
        if snapshots != snapshotByteCount { problems.append("snapshotByteCount is \(snapshotByteCount.rawValue) but the snapshots hold \(snapshots.rawValue) bytes") }
        if leafCount != leaves().count { problems.append("leafCount is \(leafCount) but the tree has \(leaves().count) leaves") }
        if let leases, pins != leases + prefixPins.count {
            problems.append("\(pins) pins in the tree for \(leases) live leases and \(prefixPins.count) prefix pins: a pinned node left the tree")
        }
        problems.append(contentsOf: checkPrefixPinInvariants())
        return problems
    }
}
