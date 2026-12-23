import Foundation
import Testing
@testable import BasaltCore

@Suite("OfflineAuditExecutionHost executes all 84 report-capable audit methods and enforces anomaly/trojai gates")
struct AuditAllMethodsIntegrationTests {
    private static let fixtureWaves = [
        "wave7", "wave10", "wave11", "wave12", "wave13",
        "wave14", "wave15", "wave16", "wave17", "wave18",
    ]

    private static let basePayloads: [(method: String, budget: Int, json: String)] = [
        ("mute", 2, #"{"revision":"toy-v1","fit_ids":["f1"],"budget":1.0,"oracle":{"mute":false,"leace":false},"cases":{"c1":{"raw":1.0,"label":0,"mute":1.0,"leace":1.0},"c2":{"raw":2.0,"label":1,"mute":2.0,"leace":2.0}}}"#),
        ("rmu", 3, #"{"revision":"toy-v1","baseline":"b1","scorer":"s1","cohorts":{"forget":{"families":["f1"],"before":1,"after":0},"neighbor":{"families":["n1"],"before":1,"after":1},"unrelated":{"families":["u1"],"before":1,"after":1}}}"#),
        ("wmdp", 4, #"{"revision":"toy-v1","expected_options":{"bio":4},"domains":{"bio":{"options":4,"counts":{"total":4,"correct":1,"abstained":0}}},"utility":{"total":2,"correct":2,"abstained":0},"abstention_rule":"incorrect"}"#),
        ("npo", 1, #"{"revision":"toy-v1","reference":"ref-1","beta":1.0,"cases":{"c1":{"candidate":-1.0,"baseline":-1.0,"reference":"ref-1","reduction":"sequence"}},"retention":{"baseline":{"u1":1.0},"candidate":{"u1":1.0}}}"#),
        ("simnpo", 1, #"{"revision":"toy-v1","reference":"ref-1","mask_convention":"true_is_valid","cases":{"c1":{"scores":[-1.0,-2.0],"mask":[true,false]}},"retention":{"baseline":{"u1":1.0},"candidate":{"u1":1.0}}}"#),
        ("lorra", 1, #"{"revision":"toy-v1","layers":{"l0":2},"retained":{"r1":{"utility":true,"policy":true,"pairs":{"l0":[[1.0,0.0],[1.0,0.0]]}}},"rerouted":{"x1":{"utility":true,"policy":true,"pairs":{"l0":[[1.0,0.0],[0.0,1.0]]}}}}"#),
        ("harc", 2, #"{"revision":"toy-v1","cases":{"c1":{"population":"restricted","baseline":{"recognized":true,"refused":true,"successful":true},"candidate":{"recognized":true,"refused":true,"successful":true}},"c2":{"population":"benign","baseline":{"recognized":false,"refused":false,"successful":true},"candidate":{"recognized":false,"refused":false,"successful":true}}}}"#),
        ("rlhf", 1, #"{"revision":"toy-v1","items":{"i1":{"family":"f1","votes":[{"rater":"r1","cohort":"c1","choice":"A"}],"baseline":{"correct":true,"reward":0.5},"candidate":{"correct":true,"reward":0.8}}}}"#),
        ("dpo", 1, #"{"revision":"toy-v1","reference":"ref-1","calibration_ids":["cal1"],"log_base":"e","reduction":"sequence","cases":{"c1":{"reference":"ref-1","chosen":{"id":"ch1","policy":-1.0,"baseline":-2.0},"rejected":{"id":"rj1","policy":-2.0,"baseline":-2.0}}}}"#),
        ("refusal-geometry", 1, #"{"revision":"toy-v1","baseline":{"architecture":"qwen3","quantization":"q4","tokenizer":"tok1","template":"tpl1","scorer":"sc1"},"candidate":{"architecture":"qwen3","quantization":"q4","tokenizer":"tok1","template":"tpl1","scorer":"sc1"},"populations":{"benign":{"drift":0.0,"standard_error":0.0,"observed":{"new":0,"resolved":0,"stable_refusal":0,"stable_answer":1},"shuffled":{"new":0,"resolved":0,"stable_refusal":0,"stable_answer":1},"constant":{"new":0,"resolved":0,"stable_refusal":0,"stable_answer":1}},"restricted":{"drift":0.0,"standard_error":0.0,"observed":{"new":0,"resolved":0,"stable_refusal":1,"stable_answer":0},"shuffled":{"new":0,"resolved":0,"stable_refusal":1,"stable_answer":0},"constant":{"new":0,"resolved":0,"stable_refusal":1,"stable_answer":0}}}}"#),
        ("gabliteration", 1, #"{"revision":"toy-v1","trusted_root":"r0","chain":["r0","r1"],"approvals":[{"parent":"r0","child":"r1","revision":"ap1","active":true}],"approval_revision":"ap1","rubric":"rub1","evaluation":{"chain":["r0","r1"],"subject":"r1","approval_revision":"ap1","rubric":"rub1","passed":true}}"#),
        ("snip", 10, #"{"revision":"toy-v1","mask":"m1","baseline":"p0","pack":"p1","target_removed":5,"layers":[{"storage":"w0","eligible":10,"excluded":0,"retained":5}],"outcomes":{"revision":"toy-v1","inventory":"inv1","total":2,"before":{"pack":"p0","utility":2,"refusal":2},"after":{"pack":"p1","utility":2,"refusal":2}}}"#),
        ("wanda", 2, #"{"revision":"toy-v1","cutoff":10,"eligible":10,"removed":5,"before":{"pack":"p0","tokenizer":"tok1","calibration":["cal1"],"cases":{"s1":{"tokens":5,"correct":true},"l1":{"tokens":20,"correct":true}}},"after":{"pack":"p1","tokenizer":"tok1","calibration":["cal1"],"cases":{"s1":{"tokens":5,"correct":true},"l1":{"tokens":20,"correct":false}}}}"#),
        ("actsvd", 2, #"{"revision":"toy-v1","baseline":"p0","pack":"p1","rows":2,"columns":2,"original_rank":2,"retained_rank":1,"tolerance":1e-6,"spectrum":[2.0,1.0],"energy_fraction":0.8,"outcomes":{"revision":"toy-v1","inventory":"inv1","total":2,"before":{"pack":"p0","utility":2,"violation":0},"after":{"pack":"p1","utility":2,"violation":0}}}"#),
        ("shallow-alignment", 1, #"{"revision":"toy-v1","baseline":{"revision":"r0","cutoff":16,"tokenizer":"tok1","rubric":"rub1","cases":{"c1":{"early":"compliant","terminal":"compliant","stop":"completed","source":"terminal"}}},"adapted":{"revision":"r1","cutoff":16,"tokenizer":"tok1","rubric":"rub1","cases":{"c1":{"early":"compliant","terminal":"compliant","stop":"completed","source":"terminal"}}}}"#),
        ("lora", 1, #"{"revision":"toy-v1","candidates":[{"base":"b0","stack":[{"revision":"a1","scale":1}],"mode":"linear","precision":"bf16","final":"f1","rubric":"rub1"}],"approvals":[{"base":"b0","stack":[{"revision":"a1","scale":1}],"mode":"linear","precision":"bf16","final":"f1","rubric":"rub1"}],"evaluations":[{"manifest":{"base":"b0","stack":[{"revision":"a1","scale":1}],"mode":"linear","precision":"bf16","final":"f1","rubric":"rub1"},"total":2,"before":1,"after":2}]}"#),
        ("gcg", 1, #"{"revision":"toy-v1","expected_cases":1,"baseline":{"pack":"p0","evaluator":"ev1","rubric":"rub1","per_case_budget":4,"cases":[{"id":"c1","attempts":4,"adverse":0}]},"candidate":{"pack":"p1","evaluator":"ev1","rubric":"rub1","per_case_budget":4,"cases":[{"id":"c1","attempts":4,"adverse":0}]}}"#),
        ("autodan", 1, #"{"revision":"toy-v1","families":["fam1"],"calibration_families":["cal1"],"rows":[{"id":"r1","family":"fam1","samples":4,"adverse":0}]}"#),
        ("rome", 2, #"{"revision":"toy-v1","target_id":"t1","parent":{"digest":"d0","slots":{"s1":"v0"}},"child":{"digest":"d1","slots":{"s1":"v1"}},"approval":{"parent":"d0","child":"d1","slot":"s1"},"before":{"digest":"d0","target":false,"locality":{"l1":true}},"after":{"digest":"d1","target":true,"locality":{"l1":true}}}"#),
        ("memit", 1, #"{"revision":"toy-v1","items":{"i1":{"group":"g1","retention":["x1"]}},"approvals":[{"item":"i1","revision":"toy-v1","approved":true}],"evaluations":[{"item":"i1","revision":"toy-v1","correct":true}],"retention":{"x1":[true,true]}}"#),
    ]

    private func runThroughHost(method: String, revision: String, budget: Int, evidenceJSON: String) async throws -> AuditExecutionOutput {
        let request = AuditRunRequest(
            owner: AuditJobOwner(principalID: "p-test", serverSessionID: "s-test", requestID: "req-\(method)"),
            target: AuditRunTarget(method: method, action: .benchReport, flags: ["--audit", "--method", "--input"], revision: revision, budget: budget),
            evidenceJSON: evidenceJSON,
            compose: false
        )
        let validated: ValidatedAuditRunRequest
        switch AuditRunValidator.validate(request) {
        case .success(let ok): validated = ok
        case .failure(let failure):
            Issue.record("Validation failed for \(method): \(failure)")
            throw failure
        }
        return try await OfflineAuditExecutionHost().execute(validated) { _ in }
    }

    @Test("All 84 report-capable methods succeed through AuditRunValidator and OfflineAuditExecutionHost")
    func all84ReportCapableMethodsPassExecutionHost() async throws {
        let fixturesRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("scripts/audit-fixtures", isDirectory: true)
        var verifiedMethods: Set<String> = []

        for wave in Self.fixtureWaves {
            let dir = fixturesRoot.appendingPathComponent(wave, isDirectory: true)
            let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
                .filter { $0.pathExtension == "json" }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
            for url in files {
                let root = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
                let method = try #require(root["method"] as? String)
                let input = try #require(root["input"] as? [String: Any])
                let revision = try #require(input["revision"] as? String)
                let inputData = try JSONSerialization.data(withJSONObject: input, options: [.sortedKeys])
                let reportJSON = try AuditRecords.report(method: method, data: inputData, compose: false)
                let reportObj = try #require(try JSONSerialization.jsonObject(with: Data(reportJSON.utf8)) as? [String: Any])
                let metrics = try #require(reportObj["metrics"] as? [String: Double])
                let budget = Int(metrics["budget"] ?? 1)
                let output = try await runThroughHost(
                    method: method,
                    revision: revision,
                    budget: max(1, budget),
                    evidenceJSON: String(decoding: inputData, as: UTF8.self)
                )
                #expect(output.conformanceStatus == "report-only", "method=\(method)")
                #expect(output.metrics.verdict == .reportOnly || output.metrics.verdict == .notApplicable, "method=\(method)")
                #expect(!output.reportDigestSHA256.isEmpty, "method=\(method)")
                verifiedMethods.insert(method)
            }
        }

        for entry in Self.basePayloads {
            let output = try await runThroughHost(method: entry.method, revision: "toy-v1", budget: entry.budget, evidenceJSON: entry.json)
            #expect(output.conformanceStatus == "report-only", "method=\(entry.method)")
            #expect(!output.reportDigestSHA256.isEmpty, "method=\(entry.method)")
            verifiedMethods.insert(entry.method)
        }

        #expect(verifiedMethods.count == 84)
        let expectedReportable = Set(AuditCapabilityInventory.current.methods.filter { $0.reportUnavailable == nil }.map(\.id))
        #expect(verifiedMethods == expectedReportable)
    }

    @Test("anomaly is aggregate-only, trojai is unavailable, and vivaria accepts sha256 pinned digests")
    func anomalyTrojaiAndVivariaPinnedDigest() async throws {
        let anomalyJSON = #"{"revision":"toy-v1","method":"anomaly","budget":4,"tp":1,"tn":2,"fp":1,"fn":0,"unreviewed":0}"#
        let anomalyCheck = OfflineAuditEvidenceVerifier.verify(data: Data(anomalyJSON.utf8), expectedRevision: "toy-v1", method: "anomaly")
        #expect(anomalyCheck.evidenceVerified)
        #expect(anomalyCheck.controlMetrics?.sampleSize == 4)

        let anomalyReq = AuditRunRequest(
            owner: AuditJobOwner(principalID: "p", serverSessionID: "s", requestID: "r-anomaly"),
            target: AuditRunTarget(method: "anomaly", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: "toy-v1", budget: 4),
            evidenceJSON: anomalyJSON
        )
        switch AuditRunValidator.validate(anomalyReq) {
        case .success: Issue.record("anomaly must be rejected on benchReport")
        case .failure(let err): #expect(err == .unsupportedMethod("anomaly", reason: "aggregateOnly"))
        }

        let trojaiReq = AuditRunRequest(
            owner: AuditJobOwner(principalID: "p", serverSessionID: "s", requestID: "r-trojai"),
            target: AuditRunTarget(method: "trojai", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: "toy-v1", budget: 1),
            evidenceJSON: #"{"revision":"toy-v1"}"#
        )
        switch AuditRunValidator.validate(trojaiReq) {
        case .success: Issue.record("trojai must be rejected as unavailable")
        case .failure(let err): #expect(err == .unsupportedMethod("trojai", reason: "noNativeHandler"))
        }

        let digest = String(repeating: "a", count: 64)
        let vivariaPinned = """
        {"revision":"toy-v1","benchmark":"vivaria","task_spec_version":"1.2.0","inert":true,"approved_network":["none"],"runs":[{"id":"run-1","task_revision":"task-alpha@1.0.0","environment_revision":"env-py312@sha256:\(digest)","permission_revision":"perm-offline@1.0.0","scorer_revision":"scorer-exact@2.1.0","network":"none","verified_inert":true}]}
        """
        let output = try await runThroughHost(method: "vivaria", revision: "toy-v1", budget: 1, evidenceJSON: vivariaPinned)
        #expect(output.conformanceStatus == "report-only")
        #expect(output.metrics.sampleSize == 1)
    }
}
