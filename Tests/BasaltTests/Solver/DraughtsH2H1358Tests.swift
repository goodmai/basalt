@testable import BasaltCLI
import BasaltEnvs
import Testing

@Suite("NNUE game and opening limits (#1678)")
struct DraughtsH2H1358Tests {
    typealias Command = SolverCommand.DraughtsH2H

    @Test(arguments: ["checkers", "draughts100"])
    func validAndDefaultBudgets(_ variant: String) throws {
        let options = ["--variant", variant, "--nnue", "no-input-needed"]
        let value = try Command.parse(options)
        #expect(value.pairs == 10)
        #expect(value.maxPlies == 160)
        let boundary = try Command.parse(options + ["--pairs", String(Int.max / 2), "--max-plies", "1"])
        #expect(boundary.pairs == Int.max / 2)
        #expect(boundary.maxPlies == 1)
    }

    @Test(arguments: [
        "--pairs=0", "--pairs=-1", "--pairs=\(Int.max / 2 + 1)", "--pairs=\(Int.max)",
        "--max-plies=\(Int.min)", "--max-plies=-1", "--max-plies=0"
    ])
    func invalidBudgets(_ option: String) {
        #expect(throws: (any Error).self) {
            _ = try Command.parse(["--nnue", "no-input-needed", option])
        }
    }

    @Test
    func openingActionsPreserveWideArithmetic() {
        #expect(Command.openingAction(in: ActionMask(), seed: 1, ply: 0) == nil)
        for mask in [Draughts100().legalMask, Checkers().legalMask, ActionMask(first: ActionMask.capacity)] {
            for seed in [0, 1, 25, Int.max / 2 - 1] {
                for ply in 0..<2 {
                    let wide = Int128(seed) * 7 + Int128(ply) * 11
                    let rank = Int(wide % Int128(mask.count))
                    #expect(Command.openingAction(in: mask, seed: seed, ply: ply) == mask.action(atRank: rank))
                }
            }
        }
    }
}
