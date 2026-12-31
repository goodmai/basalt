import ArgumentParser
import BasaltCore
import Foundation

struct CaleServeOptions: ParsableArguments {
    @Option(
        name: .customLong("cartridge"),
        help: "Initial CALE cartridge alias from \(CaleCartridgeCatalog.manifestFileName) to activate on startup"
    )
    var cartridge: String?

    @Option(
        name: .customLong("cartridge-dir"),
        help: "Directory containing \(CaleCartridgeCatalog.manifestFileName) (defaults to the loaded checkpoint directory)"
    )
    var cartridgeDir: String?

    @Option(
        name: .customLong("micro-jev-head"),
        help: "Optional MicroJevLinearHead JSON for /v1/guardrails/micro-jev/*. To authorize shell_guard, set labels to [\"SAFE\", \"INJECTION\"] in trained output order."
    )
    var microJevHead: String?

    func validate() throws {
        if let cartridge {
            do {
                try CaleCartridgeCatalog.validateAlias(cartridge)
            } catch {
                throw ValidationError("Invalid --cartridge alias '\(cartridge)': \(error.localizedDescription)")
            }
        }
        if let cartridgeDir, cartridgeDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--cartridge-dir must be a non-empty directory path")
        }
        if let microJevHead, microJevHead.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--micro-jev-head must be a non-empty JSON file path")
        }
    }
}
