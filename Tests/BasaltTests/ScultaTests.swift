import ArgumentParser
import Darwin
import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Sculta numeric plan, file publication and command routing")
struct ScultaTests {
    static let plan = #"{"parts":[[0,60,30,4,0,0,2],[1,8,8,12,-20,0,10],[2,8,8,8,20,0,8]]}"#

    @Test func deterministicAssembly() throws {
        let scene = try ScultaScene.render(Data(Self.plan.utf8))
        #expect(scene == """
        units("mm")
        part0 = box(1,1,1) | scale(60,30,4) | move(0,0,2)
        part1 = cyl(0.5,1) | scale(8,8,12) | move(-20,0,10)
        part2 = sphere(0.5) | scale(8,8,8) | move(20,0,8)

        """)
        let request = ScultaGeneration.request(prompt: "pillars", images: [])
        #expect(request.maxTokens == 1024)
        #expect(request.enableThinking == false)
        _ = try #require(request.responseFormat).prepared()
    }

    @Test(arguments: [
        "{}", "[]", #"{"parts":[]}"#, #"{"parts":[[0,1,1,1,0,0,0]],"parts":[]}"#,
        #"{"parts":[[1,2,3,4,5,6,7]],"file":"a"}"#, #"{"parts":[[1,2,3,4,5,6,7]]}!"#,
        #"{"parts":[[3,1,1,1,0,0,0]]}"#, #"{"parts":[[0,1,1,0,0,0,0]]}"#,
        #"{"parts":[[0,1,1,1,10001,0,0]]}"#, #"{"parts":[[0,1,1,1,0,0,"0) | move("]]}"#,
        #"{"parts":[[0,1,1,1,0,0,1.0]]}"#, #"{"parts":[[0,1,1,1,0,0,1e999]]}"#,
        #"{"parts":[[0,1,1,1,0,0,true]]}"#, #"{"parts":[[0,1,1,1,0,0]]}"#
    ])
    func invalidPlan(_ json: String) {
        #expect(throws: BasaltError.self) { try ScultaScene.render(Data(json.utf8)) }
    }

    @Test func limits() throws {
        let part = "[2,1000,1,1,-10000,0,10000]"
        let parts = Array(repeating: part, count: 32).joined(separator: ",")
        let limit = Data("{\"parts\":[\(parts)]}".utf8)
        _ = try ScultaScene.render(limit)
        let extra = Data("{\"parts\":[\(parts),\(part)]}".utf8)
        #expect(throws: BasaltError.self) { try ScultaScene.render(extra) }
        #expect(throws: BasaltError.self) {
            try ScultaScene.render(limit + Data(repeating: 32, count: ScultaScene.planLimit))
        }
    }

    @Test func offlinePlan() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let source = dir.appendingPathComponent("plan.json")
        let output = dir.appendingPathComponent("kit.sculta")
        let link = dir.appendingPathComponent("link.sculta")
        try Data(Self.plan.utf8).write(to: source)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: source)
        let command = try ScultaCommand.parse(["--plan", source.path, "--out", output.path])
        let directory = try ScultaOptions.destination(output)
        try await command.run()
        #expect(try String(contentsOf: output, encoding: .utf8) == ScultaScene.render(Data(Self.plan.utf8)))
        #expect(throws: (any Error).self) { try ScultaOptions.publish("ignored", in: directory, name: output.lastPathComponent) }
        #expect(throws: (any Error).self) { try ScultaOptions.publish("ignored", in: directory, name: link.lastPathComponent) }
        #expect(throws: (any Error).self) { try ScultaOptions.readImage(link.path) }
        let linked = try ScultaCommand.parse(["--plan", link.path, "--out", dir.appendingPathComponent("x.sculta").path])
        await #expect(throws: BasaltError.self) { try await linked.run() }
        await #expect(throws: ValidationError.self) { try await command.run() }
        #expect(try String(contentsOf: source, encoding: .utf8) == Self.plan)
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).count == 3)
    }

    @Test("Direct relative directories and explicit Compose paths have deterministic cache priority", TrainingScratch())
    func relativeModelDirectory() throws {
        let root = try TrainingScratch.make()
        let relative = "org/checkpoint"
        let args = ["--model", relative, "--prompt", "box", "--out", "box.sculta"]
        let options = try ScultaCommand.parse(args).options
        let alias = try ScultaCommand.parse(["--model", "cad", "--prompt", "box", "--out", "box.sculta"]).options
        let local = ComposeSpec.Model(source: .local(relative))
        var spec = ComposeSpec(name: "demo", models: ["cad": local], answer: "cad")
        let cached = ModelCache.cacheDir(for: relative, root: root)
        func exists(_ path: String) -> Bool {
            path == relative || path == "./" + relative || PosixIO.isDirectory(path: path)
        }
        #expect(try options.modelPath(spec: nil, cacheRoot: root, isDirectory: exists) == "./" + relative)
        #expect(throws: ValidationError.self) {
            try alias.modelPath(spec: spec, cacheRoot: root, isDirectory: exists)
        }
        try FileManager.default.createDirectory(at: cached, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: cached.appending(path: "config.json"))
        #expect(try options.modelPath(spec: nil, cacheRoot: root, isDirectory: exists) == cached.path)
        #expect(try alias.modelPath(spec: spec, cacheRoot: root, isDirectory: exists) == cached.path)
        spec.models["cad"]?.source = .local("./" + relative)
        #expect(try alias.modelPath(spec: spec, cacheRoot: root, isDirectory: exists) == "./" + relative)
    }

    @Test func composeAlias() throws {
        let args = ["--model", "cad", "--tensor", "m.weight", "--row", "2", "--out", "tiles.sculta"]
        let direct = try BasaltCLI.parseAsRoot(["sculta"] + args)
        #expect(direct is ScultaCommand)
        let command = try #require(
            BasaltCLI.parseAsRoot(["compose", "sculta", "-f", "scene.yaml"] + args) as? ComposeCommand.Sculta)
        let local = ComposeSpec.Model(source: .local("/tmp"))
        let remote = ComposeSpec.Model(source: .cloud(provider: "gemini", model: "remote"))
        var spec = ComposeSpec(name: "demo", models: ["cad": local], answer: "cad")
        #expect(try command.options.modelPath(spec: spec) == "/tmp")
        spec.models["cad"] = remote
        #expect(throws: ValidationError.self) { try command.options.modelPath(spec: spec) }
        spec.models["cad"] = nil
        #expect(throws: ValidationError.self) { try command.options.modelPath(spec: spec) }
    }

    @Test(arguments: [
        ["--prompt", "part"], ["--model", "m", "--prompt", " "],
        ["--model", "m", "--prompt", "a", "--tensor", "b"], ["--plan", "a", "--model", "b"],
        ["--plan", "a", "--grid", "1"], ["--plan", "a", "--image", "ref"],
        ["--model", "m", "--tensor", "t", "--grid", "17"]
    ])
    func unsupported(_ args: [String]) {
        #expect(throws: (any Error).self) { try ScultaCommand.parse(args + ["--out", "out.sculta"]) }
    }
}
