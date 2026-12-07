import Foundation
import GraphQL
import BasaltCore

enum GraphQLQueryLimits {
    static let maxBodyBytes = 16 * 1024
    static let maxDepth = 12
    static let maxSelectedFields = 300
    static let maxListArgument = 64
    static let timeout = Duration.seconds(2)

    private struct WalkState {
        var fieldCount = 0
        var maxDepthSeen = 0
        var activeFragments: Set<String> = []
    }

    static func validate(
        document: Document,
        operationName: String?,
        variables: [String: Map],
        allowMutations: Bool
    ) throws(BasaltError) {
        let fragments = fragmentMap(in: document)
        let operations = selectedOperations(in: document, named: operationName)
        var state = WalkState()
        for operation in operations {
            if operation.operation == .subscription {
                throw .invalidRequestStructure(details: "GraphQL subscriptions are not supported")
            }
            if operation.operation == .mutation, !allowMutations {
                throw .invalidRequestStructure(details: "basalt_query accepts query operations only; use basalt_mutate for mutations")
            }
            try walk(
                selectionSet: operation.selectionSet,
                depth: 0,
                fragments: fragments,
                variables: variables,
                state: &state
            )
        }
    }

    private static func fragmentMap(in document: Document) -> [String: FragmentDefinition] {
        var map: [String: FragmentDefinition] = [:]
        for definition in document.definitions {
            if let fragment = definition as? FragmentDefinition {
                map[fragment.name.value] = fragment
            }
        }
        return map
    }

    private static func selectedOperations(in document: Document, named: String?) -> [OperationDefinition] {
        let all = document.definitions.compactMap { $0 as? OperationDefinition }
        guard let named, !named.isEmpty else { return all }
        let matched = all.filter { $0.name?.value == named }
        return matched.isEmpty ? all : matched
    }

    private static func walk(
        selectionSet: SelectionSet,
        depth: Int,
        fragments: [String: FragmentDefinition],
        variables: [String: Map],
        state: inout WalkState
    ) throws(BasaltError) {
        for selection in selectionSet.selections {
            if let field = selection as? Field {
                try visitField(field, depth: depth + 1, fragments: fragments, variables: variables, state: &state)
            } else if let inline = selection as? InlineFragment {
                try walk(selectionSet: inline.selectionSet, depth: depth, fragments: fragments, variables: variables, state: &state)
            } else if let spread = selection as? FragmentSpread {
                try visitFragment(spread, depth: depth, fragments: fragments, variables: variables, state: &state)
            }
        }
    }

    private static func visitField(
        _ field: Field,
        depth: Int,
        fragments: [String: FragmentDefinition],
        variables: [String: Map],
        state: inout WalkState
    ) throws(BasaltError) {
        if depth > state.maxDepthSeen { state.maxDepthSeen = depth }
        guard state.maxDepthSeen <= maxDepth else {
            throw .invalidRequestStructure(details: "GraphQL query depth exceeds limit of \(maxDepth)")
        }
        state.fieldCount += 1
        guard state.fieldCount <= maxSelectedFields else {
            throw .invalidRequestStructure(details: "GraphQL query selected fields exceed limit of \(maxSelectedFields)")
        }
        try checkArguments(field.arguments, variables: variables)
        if let nested = field.selectionSet {
            try walk(selectionSet: nested, depth: depth, fragments: fragments, variables: variables, state: &state)
        }
    }

    private static func visitFragment(
        _ spread: FragmentSpread,
        depth: Int,
        fragments: [String: FragmentDefinition],
        variables: [String: Map],
        state: inout WalkState
    ) throws(BasaltError) {
        let name = spread.name.value
        guard !state.activeFragments.contains(name) else {
            throw .invalidRequestStructure(details: "GraphQL fragment cycle detected on '\(name)'")
        }
        guard let fragment = fragments[name] else { return }
        state.activeFragments.insert(name)
        defer { state.activeFragments.remove(name) }
        try walk(selectionSet: fragment.selectionSet, depth: depth, fragments: fragments, variables: variables, state: &state)
    }

    private static func checkArguments(_ arguments: [Argument], variables: [String: Map]) throws(BasaltError) {
        for arg in arguments {
            try checkArgumentValue(arg.name.value, value: arg.value, variables: variables)
        }
    }

    private static func checkArgumentValue(_ name: String, value: Value, variables: [String: Map]) throws(BasaltError) {
        if let list = value as? ListValue {
            guard list.values.count <= maxListArgument else {
                throw .invalidRequestStructure(details: "GraphQL list argument '\(name)' exceeds cap of \(maxListArgument)")
            }
        } else if let variable = value as? Variable, let bound = variables[variable.name.value] {
            if case .array(let items) = bound, items.count > maxListArgument {
                throw .invalidRequestStructure(details: "GraphQL list argument '\(name)' exceeds cap of \(maxListArgument)")
            }
            if name == "last", case .number(let num) = bound {
                try checkLastLimit(num.intValue)
            }
        } else if name == "last", let intAst = value as? IntValue, let parsed = Int(intAst.value) {
            try checkLastLimit(parsed)
        }
    }

    private static func checkLastLimit(_ value: Int) throws(BasaltError) {
        guard (0...maxListArgument).contains(value) else {
            throw .invalidRequestStructure(details: "GraphQL 'last' argument must be between 0 and \(maxListArgument)")
        }
    }
}
