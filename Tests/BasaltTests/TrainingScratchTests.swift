import Foundation
import Testing

@Suite(TrainingScratch())
struct TrainingScratchTests {
    struct Interrupted: Error {
        let path: URL
    }

    @Test(arguments: 0 ..< 4)
    func isolatesNestedScopes(_ value: Int) async throws {
        let outer = try TrainingScratch.make()
        let marker = outer.appending(path: "marker")
        try Data([UInt8(value)]).write(to: marker)
        let test = try #require(Test.current)
        do {
            try await TrainingScratch().provideScope(for: test, testCase: nil) {
                let child = try TrainingScratch.make()
                let parent = child.deletingLastPathComponent()
                #expect(parent != outer.deletingLastPathComponent())
                try FileManager.default.createSymbolicLink(at: child.appending(path: "link"), withDestinationURL: outer)
                throw Interrupted(path: parent)
            }
            Issue.record("The nested scope swallowed an error")
        } catch let failure as Interrupted {
            #expect(!FileManager.default.fileExists(atPath: failure.path.path))
        }
        let sibling = try TrainingScratch.make()
        #expect(sibling != outer)
        #expect(sibling.deletingLastPathComponent() == outer.deletingLastPathComponent())
        #expect(try Data(contentsOf: marker) == Data([UInt8(value)]))
    }
}
