import BasaltEnvs
import Foundation

extension ArenaStore {
    public func solveCurrentPuzzleWithModel() async {
        guard !isThinking, let gateway = makeGateway() else { return }
        isThinking = true
        defer { isThinking = false }
        puzzlesAttempted += 1
        if game == .chess, let puzzle = currentChessPuzzle() {
            let prompts = ArenaNotationParser.chessPuzzlePrompt(puzzle: puzzle)
            await runPuzzleQuery(gateway: gateway, system: prompts.system, user: prompts.user) { reply in
                let check = ArenaNotationParser.verifyChessPuzzleResponse(reply, puzzle: puzzle)
                applyChessVerification(puzzle: puzzle, ucis: check.ucis, solved: check.solved)
            }
        } else if game == .checkers, let puzzle = currentCheckersPuzzle() {
            let prompts = ArenaNotationParser.checkersPuzzlePrompt(puzzle: puzzle)
            await runPuzzleQuery(gateway: gateway, system: prompts.system, user: prompts.user) { reply in
                let check = ArenaNotationParser.verifyCheckersPuzzleResponse(reply, puzzle: puzzle)
                applyCheckersVerification(puzzle: puzzle, hops: check.hops, solved: check.solved)
            }
        }
    }

    public func replayExpectedSolution() {
        applyCurrentPuzzlePosition()
        if game == .chess, let puzzle = currentChessPuzzle() {
            for uci in puzzle.solutionUCI {
                if let action = try? chess.action(uci: Substring(uci)) {
                    performChessMove(action: action, uci: uci, actor: chess.whiteToMove ? "Solution (W)" : "Solution (B)")
                }
            }
        } else if game == .checkers, let puzzle = currentCheckersPuzzle() {
            for hop in puzzle.solutionPDN {
                if let action = try? checkers.action(pdnHop: Substring(hop)) {
                    performCheckersHop(action: action, notation: hop, actor: "Solution")
                }
            }
        }
    }
}
