import Foundation

public struct TreeKnapsackNode: Sendable, Equatable {
    public let name: String
    public let path: String
    public let isDirectory: Bool
    public let recencyScore: Double
    public let lineTokens: TokenCount?
    public let children: [TreeKnapsackNode]

    public init(
        name: String,
        path: String,
        isDirectory: Bool = false,
        recencyScore: Double = 0,
        lineTokens: TokenCount? = nil,
        children: [TreeKnapsackNode] = []
    ) {
        self.name = name
        self.path = path
        self.isDirectory = isDirectory || !children.isEmpty
        self.recencyScore = max(0, recencyScore)
        self.lineTokens = lineTokens
        self.children = children
    }
}

public struct TreePruneResult: Sendable, Equatable {
    public let rendered: String
    public let tokensUsed: TokenCount
    public let includedPaths: [String]
    public let omittedCount: Int
    public let totalScore: Double
}

public enum TreeKnapsackPruner {
    private static let ellipsisCostTokens = 2
    private static let maxDPBuckets = 1024

    private struct SolveNode {
        let costs: [Int: Double]
        let allIncluded: [Int: Double]
        let someOmitted: [Int: Double]
        let allChoices: [[Int: Int]]
        let someChoices: [[Int: (fromAll: Bool, childCost: Int)]]
        let childSolutions: [SolveNode]
    }

    private struct BuilderNode {
        var children: [String: BuilderNode] = [:]
        var recencyScore: Double = 0
        var isFile: Bool = false
    }

    private struct RenderState {
        let included: Set<String>
        var lines: [String] = []
        var includedPaths: [String] = []
        var omittedCount: Int = 0
        var actualTokens: Int = 0
    }

    public static func buildTree(
        entries: [(path: String, recencyScore: Double)],
        rootName: String = "."
    ) -> TreeKnapsackNode {
        var root = BuilderNode()
        for entry in entries {
            let parts = entry.path.split(separator: "/").map(String.init).filter { !$0.isEmpty && $0 != "." }
            guard !parts.isEmpty else { continue }
            insert(parts: parts, index: 0, score: max(0, entry.recencyScore), into: &root)
        }
        return freeze(name: rootName, path: rootName, node: root)
    }

    public static func prune(root: TreeKnapsackNode, budget: TokenCount) -> TreePruneResult {
        let rawBudget = max(0, budget.rawValue)
        guard rawBudget > 0 else {
            return TreePruneResult(rendered: "", tokensUsed: .zero, includedPaths: [], omittedCount: countNodes(root), totalScore: 0)
        }
        let step = rawBudget > maxDPBuckets ? (rawBudget + maxDPBuckets - 1) / maxDPBuckets : 1
        let cap = rawBudget / step
        let solution = solve(node: root, depth: 0, cap: cap, step: step)
        guard let best = solution.costs.filter({ $0.key > 0 }).max(by: { lhs, rhs in
            lhs.value == rhs.value ? lhs.key > rhs.key : lhs.value < rhs.value
        }) else {
            return TreePruneResult(rendered: "", tokensUsed: .zero, includedPaths: [], omittedCount: countNodes(root), totalScore: 0)
        }
        var included = Set<String>()
        collectIncluded(node: root, solution: solution, targetCost: best.key, ellipsisCost: scaledCost(ellipsisCostTokens, step: step), into: &included)
        var renderState = RenderState(included: included)
        renderNode(root, depth: 0, state: &renderState)
        return TreePruneResult(
            rendered: renderState.lines.joined(separator: "\n"),
            tokensUsed: TokenCount(renderState.actualTokens),
            includedPaths: renderState.includedPaths,
            omittedCount: renderState.omittedCount,
            totalScore: best.value
        )
    }

    private static func insert(parts: [String], index: Int, score: Double, into node: inout BuilderNode) {
        let key = parts[index]
        var child = node.children[key] ?? BuilderNode()
        if index + 1 == parts.count {
            child.isFile = true
            child.recencyScore = max(child.recencyScore, score)
        } else {
            insert(parts: parts, index: index + 1, score: score, into: &child)
        }
        node.children[key] = child
    }

    private static func freeze(name: String, path: String, node: BuilderNode) -> TreeKnapsackNode {
        let sortedKeys = node.children.keys.sorted()
        let children = sortedKeys.map { key -> TreeKnapsackNode in
            let childPath = path == "." ? key : "\(path)/\(key)"
            return freeze(name: key, path: childPath, node: node.children[key]!)
        }
        return TreeKnapsackNode(
            name: name,
            path: path,
            isDirectory: !children.isEmpty || !node.isFile,
            recencyScore: node.recencyScore,
            children: children
        )
    }

    private static func solve(node: TreeKnapsackNode, depth: Int, cap: Int, step: Int) -> SolveNode {
        let selfCost = scaledCost(lineTokenCost(node, depth: depth), step: step)
        let utility = nodeUtility(node)
        guard selfCost <= cap else {
            return SolveNode(costs: [0: 0], allIncluded: [:], someOmitted: [:], allChoices: [], someChoices: [], childSolutions: [])
        }
        if node.children.isEmpty {
            return SolveNode(costs: [0: 0, selfCost: utility], allIncluded: [selfCost: utility], someOmitted: [:], allChoices: [], someChoices: [], childSolutions: [])
        }
        let childSolutions = node.children.map { solve(node: $0, depth: depth + 1, cap: cap, step: step) }
        let ellipsisCost = scaledCost(ellipsisCostTokens, step: step)
        var allIncluded: [Int: Double] = [selfCost: utility]
        var someOmitted: [Int: Double] = selfCost + ellipsisCost <= cap ? [selfCost + ellipsisCost: utility] : [:]
        var allChoices: [[Int: Int]] = []
        var someChoices: [[Int: (fromAll: Bool, childCost: Int)]] = []
        for child in childSolutions {
            let merged = mergeChild(allIncluded: allIncluded, someOmitted: someOmitted, childCosts: child.costs, ellipsisCost: ellipsisCost, cap: cap)
            allIncluded = merged.nextAll
            someOmitted = merged.nextSome
            allChoices.append(merged.allChoices)
            someChoices.append(merged.someChoices)
        }
        var combined: [Int: Double] = [0: 0]
        for (cost, val) in allIncluded { combined[cost] = max(combined[cost] ?? -.infinity, val) }
        for (cost, val) in someOmitted { combined[cost] = max(combined[cost] ?? -.infinity, val) }
        return SolveNode(costs: combined, allIncluded: allIncluded, someOmitted: someOmitted, allChoices: allChoices, someChoices: someChoices, childSolutions: childSolutions)
    }

    private static func mergeChild(
        allIncluded: [Int: Double],
        someOmitted: [Int: Double],
        childCosts: [Int: Double],
        ellipsisCost: Int,
        cap: Int
    ) -> (nextAll: [Int: Double], nextSome: [Int: Double], allChoices: [Int: Int], someChoices: [Int: (fromAll: Bool, childCost: Int)]) {
        var nextAll: [Int: Double] = [:]
        var nextSome: [Int: Double] = [:]
        var allChoices: [Int: Int] = [:]
        var someChoices: [Int: (fromAll: Bool, childCost: Int)] = [:]
        let nonZeroChild = childCosts.filter { $0.key > 0 }

        for (baseCost, baseVal) in allIncluded {
            for (cw, cv) in nonZeroChild where baseCost + cw <= cap {
                let total = baseCost + cw
                let candidate = baseVal + cv
                if candidate > (nextAll[total] ?? -.infinity) {
                    nextAll[total] = candidate
                    allChoices[total] = cw
                }
            }
            let omitCost = baseCost + ellipsisCost
            if omitCost <= cap, baseVal > (nextSome[omitCost] ?? -.infinity) {
                nextSome[omitCost] = baseVal
                someChoices[omitCost] = (true, 0)
            }
        }
        for (baseCost, baseVal) in someOmitted {
            for (cw, cv) in childCosts where baseCost + cw <= cap {
                let total = baseCost + cw
                let candidate = baseVal + cv
                if candidate > (nextSome[total] ?? -.infinity) {
                    nextSome[total] = candidate
                    someChoices[total] = (false, cw)
                }
            }
        }
        return (nextAll, nextSome, allChoices, someChoices)
    }
}

extension TreeKnapsackPruner {
    private static func collectIncluded(
        node: TreeKnapsackNode,
        solution: SolveNode,
        targetCost: Int,
        ellipsisCost: Int,
        into included: inout Set<String>
    ) {
        guard targetCost > 0 else { return }
        included.insert(node.path)
        guard !node.children.isEmpty else { return }
        let allScore = solution.allIncluded[targetCost] ?? -.infinity
        let someScore = solution.someOmitted[targetCost] ?? -.infinity
        var inSome = someScore > allScore
        var remaining = targetCost
        for index in stride(from: node.children.count - 1, through: 0, by: -1) {
            if !inSome {
                let cw = solution.allChoices[index][remaining] ?? 0
                if cw > 0 {
                    collectIncluded(node: node.children[index], solution: solution.childSolutions[index], targetCost: cw, ellipsisCost: ellipsisCost, into: &included)
                    remaining -= cw
                }
            } else if let choice = solution.someChoices[index][remaining] {
                if choice.childCost > 0 {
                    collectIncluded(node: node.children[index], solution: solution.childSolutions[index], targetCost: choice.childCost, ellipsisCost: ellipsisCost, into: &included)
                    remaining -= choice.childCost
                } else if choice.fromAll {
                    remaining -= ellipsisCost
                    inSome = false
                }
            }
        }
    }

    private static func lineTokenCost(_ node: TreeKnapsackNode, depth: Int) -> Int {
        if let explicit = node.lineTokens {
            return max(1, explicit.rawValue)
        }
        let chars = depth * 2 + node.name.utf8.count + (node.isDirectory ? 2 : 1)
        return max(1, (chars + 3) / 4)
    }

    private static func scaledCost(_ cost: Int, step: Int) -> Int {
        (cost + step - 1) / step
    }

    private static func nodeUtility(_ node: TreeKnapsackNode) -> Double {
        let desc = descendantScore(node)
        return Foundation.log1p(node.recencyScore) + 0.3 * Foundation.log1p(desc) + 0.01
    }

    private static func descendantScore(_ node: TreeKnapsackNode) -> Double {
        node.children.reduce(0.0) { $0 + $1.recencyScore + descendantScore($1) }
    }

    private static func countNodes(_ node: TreeKnapsackNode) -> Int {
        1 + node.children.reduce(0) { $0 + countNodes($1) }
    }

    private static func renderNode(_ node: TreeKnapsackNode, depth: Int, state: inout RenderState) {
        guard state.included.contains(node.path) else {
            state.omittedCount += countNodes(node)
            return
        }
        let indent = String(repeating: "  ", count: depth)
        let suffix = node.isDirectory ? "/" : ""
        state.lines.append("\(indent)\(node.name)\(suffix)")
        state.includedPaths.append(node.path)
        state.actualTokens += lineTokenCost(node, depth: depth)
        var omittedChildren = 0
        for child in node.children {
            if state.included.contains(child.path) {
                renderNode(child, depth: depth + 1, state: &state)
            } else {
                omittedChildren += 1
                state.omittedCount += countNodes(child)
            }
        }
        if omittedChildren > 0 {
            let childIndent = String(repeating: "  ", count: depth + 1)
            state.lines.append("\(childIndent)... (\(omittedChildren) more)")
            state.actualTokens += ellipsisCostTokens
        }
    }
}
