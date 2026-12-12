import ArgumentParser
import BasaltCLI
import BasaltInference
import Foundation

@main
@available(macOS 14.0, *)
struct AppEntry {
    static func main() {
        MetallibOverride.apply()
        Task {
            await BasaltCLI.runEntryPoint()
            Darwin.exit(0)
        }

        RunLoop.main.run()
    }
}
