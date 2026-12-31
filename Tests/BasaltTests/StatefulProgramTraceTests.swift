import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Pure stateful trace bindings", .serialized)
struct StatefulProgramTraceTests {
    private func makeRunner(returnUpdatedState: Bool = true) -> CompiledStatefulDecodeStep {
        CompiledStatefulDecodeStep(
            stateBox: CompiledRecurrentStateBox(states: [MLXArray([Float(2)])]),
            initialEpoch: 1,
            returnUpdatedState: returnUpdatedState
        )
    }

    @Test
    func differentBodySameShapeAndEpoch() throws {
        try Device.withDefaultDevice(.cpu) {
            let runner = makeRunner()
            let options = CompiledStatefulStepOptions(family: .aldersonState, epoch: 1)
            let inputs = [MLXArray([Float(3)])]
            let add = PureStatefulProgram { x, s in
                let y = s[0] + x[0]
                return ([y], [y])
            }
            let multiply = PureStatefulProgram { x, s in
                let y = s[0] * x[0]
                return ([y], [y])
            }
            let first = runner.executePureStep(inputs: inputs, options: options, program: add)
            let second = runner.executePureStep(inputs: inputs, options: options, program: multiply)
            let third = runner.executePureStep(inputs: inputs, options: options, program: multiply)
            try #require(first.executedCompiled && second.executedCompiled && third.executedCompiled)
            try #require([first, second, third].allSatisfy { $0.outputs.count == 1 && $0.updatedStates.count == 1 })
            #expect(second.outputs[0].item(Float.self) == 15)
            #expect(third.updatedStates[0].item(Float.self) == 45)
            #expect(first.outputs[0].item(Float.self) == 5)
            #expect(runner.metrics.compilationCount == 2)
        }
    }

    @Test
    func togglingStateReturnPreservesLogits() throws {
        try Device.withDefaultDevice(.cpu) {
            let runner = makeRunner(returnUpdatedState: false)
            let options = CompiledStatefulStepOptions(family: .aldersonState, epoch: 1)
            let inputs = [MLXArray([Float(3)])]
            let body = PureStatefulProgram { x, s in
                ([x[0] - s[0]], [x[0] + s[0]])
            }
            for (index, enabled) in [false, true, true, false].enumerated() {
                runner.returnUpdatedState = enabled
                let result = runner.executePureStep(inputs: inputs, options: options, program: body)
                try #require(result.executedCompiled)
                try #require(result.outputs.count == 1 && result.updatedStates.count == 1)
                #expect(result.outputs[0].item(Float.self) == Float(1 - 3 * index))
                #expect(result.updatedStates[0].item(Float.self) == Float(5 + 3 * index))
            }
            #expect(runner.metrics.compilationCount == 3)
        }
    }

    @Test
    func oneShotClosuresCannotReuseADifferentModule() throws {
        try Device.withDefaultDevice(.cpu) {
            let runner = makeRunner()
            let options = CompiledStatefulStepOptions(family: .aldersonState, epoch: 1)
            let inputs = [MLXArray([Float(3)])]
            for factor: Float in [2, 4] {
                let projection = Linear(weight: MLXArray([factor]).reshaped(1, 1))
                projection.train(false)
                let result = runner.executePureStep(inputs: inputs, options: options, trackedModules: [projection]) {
                    x, state in
                    ([projection(x[0])], [state[0] + x[0]])
                }
                try #require(result.executedCompiled && result.outputs.count == 1)
                #expect(result.outputs[0].item(Float.self) == 3 * factor)
            }
            #expect(runner.metrics.compilationCount == 2)
        }
    }
}
