import Foundation
import MLX
import Testing

private final class CompiledStateCell: Updatable {
    var value: MLXArray

    init(_ value: MLXArray) {
        self.value = value
    }

    func innerState() -> [MLXArray] {
        [value]
    }
}

@Suite("MLX Swift #536 compiled state-array return parity (#1861, #1862)", .serialized)
struct MLXCompileStateReturnTests {
    @Test("Compiled function returning read-only input state matches fresh eager snapshots and preserves earlier returned handles")
    func compiledReturnsInputStateMatchesEager() throws {
        let compiledState = CompiledStateCell(MLXArray([Float(2), -1, 4]))
        let compiled = MLX.compile(inputs: [compiledState]) { inputs in
            [inputs[0] + compiledState.value, compiledState.value]
        }

        let rounds: [(state: [Float], input: [Float])] = [
            ([2, -1, 4], [5, 3, -2]),
            ([8, 0.5, -3], [3, -1.5, 6]),
            ([-4, 7, 1.25], [0.5, 2, -0.25]),
        ]
        var snapshots: [[Float]] = []
        var returnedHandles: [MLXArray] = []
        for round in rounds {
            compiledState.value = MLXArray(round.state)
            let input = MLXArray(round.input)
            let compiledOut = compiled([input])
            try #require(compiledOut.count == 2)
            eval(compiledOut)

            let eagerState = MLXArray(round.state)
            let eagerSum = input + eagerState
            eval(eagerSum, eagerState)

            #expect(compiledOut[0].asArray(Float.self) == eagerSum.asArray(Float.self))
            #expect(compiledOut[1].asArray(Float.self) == eagerState.asArray(Float.self))
            snapshots.append(compiledOut[1].asArray(Float.self))
            returnedHandles.append(compiledOut[1])
        }
        #expect(snapshots == rounds.map(\.state))
        #expect(returnedHandles.map { $0.asArray(Float.self) } == rounds.map(\.state))
    }

    @Test("Compiled function mutating and returning input+output state matches fresh eager recurrence and preserves earlier returned handles")
    func compiledReturnsMutatedStateMatchesEager() throws {
        let initial: [Float] = [2, -3, 0.5]
        let compiledState = CompiledStateCell(MLXArray(initial))
        var eagerState = MLXArray(initial)
        let compiled = MLX.compile(inputs: [compiledState], outputs: [compiledState]) { inputs in
            compiledState.value *= Float(2)
            compiledState.value += inputs[0]
            return [compiledState.value, compiledState.value + Float(1)]
        }

        let deltas: [[Float]] = [
            [3, 1, -0.5],
            [4, -2, 1.5],
            [-1, 5, 0.25],
            [0.5, 0.5, -2],
        ]
        var compiledSnapshots: [[Float]] = []
        var eagerSnapshots: [[Float]] = []
        var eagerShiftedSnapshots: [[Float]] = []
        var returnedStateHandles: [MLXArray] = []
        var returnedShiftedHandles: [MLXArray] = []
        for delta in deltas {
            let input = MLXArray(delta)
            let compiledOut = compiled([input])
            try #require(compiledOut.count == 2)
            eval(compiledOut[0], compiledOut[1], compiledState.value)

            eagerState = eagerState * Float(2) + input
            let eagerShifted = eagerState + Float(1)
            eval(eagerState, eagerShifted)

            let returnedState = compiledOut[0].asArray(Float.self)
            let expectedState = eagerState.asArray(Float.self)
            let expectedShifted = eagerShifted.asArray(Float.self)
            #expect(returnedState == expectedState)
            #expect(compiledState.value.asArray(Float.self) == expectedState)
            #expect(compiledOut[1].asArray(Float.self) == expectedShifted)
            compiledSnapshots.append(returnedState)
            eagerSnapshots.append(expectedState)
            eagerShiftedSnapshots.append(expectedShifted)
            returnedStateHandles.append(compiledOut[0])
            returnedShiftedHandles.append(compiledOut[1])
        }
        #expect(compiledSnapshots == eagerSnapshots)
        #expect(returnedStateHandles.map { $0.asArray(Float.self) } == eagerSnapshots)
        #expect(returnedShiftedHandles.map { $0.asArray(Float.self) } == eagerShiftedSnapshots)
    }
}
