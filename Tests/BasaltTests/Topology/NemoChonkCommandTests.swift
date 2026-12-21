import ArgumentParser
import BasaltInference
import Testing
@testable import BasaltCLI

@Suite("Nano route CLI admission")
struct NemoChonkCommandTests {
    @Test
    func decoderAndMTP() throws {
        let command = try NanoRouteSubcommand.parse(["local", "--route", "12:7,0,7", "--route", "mtp:511", "--cache-mib", "0"])
        #expect(command.cacheMiB == 0)
        #expect(command.route.map(\.ids) == [[7, 0, 7], [511]])
        #expect(command.route.map(\.layer) == [.decoder(12), .mtp])
    }

    @Test(arguments: ["", "12", "mtp:", "mtp:512", "12:,1", "12:1,", "0:1", "12:-1", "12:0,1,2,3,4,5,6,7,8,9,10"])
    func badRoute(_ value: String) {
        #expect(NanoRouteSubcommand.Route(argument: value) == nil)
    }

    @Test
    func budget() {
        #expect(throws: (any Error).self) { try NanoRouteSubcommand.parse(["local"]) }
        #expect(throws: (any Error).self) {
            try NanoRouteSubcommand.parse(["local", "--route", "12:7", "--cache-mib", String(Int.max)])
        }
    }
}
