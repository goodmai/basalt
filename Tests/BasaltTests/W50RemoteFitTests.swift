@testable import BasaltCore
import Foundation
import Testing

@Suite("Remote memory estimates use numeric Hub metadata")
struct W50RemoteFitTests {
    @Test("Preserve the 4, 8 and 16-bit estimates across labels", arguments: [
        ("Foo-600M-4bit", 330), ("Foo-0.6B-4bit", 330), ("Foo-125M", 250),
        ("Foo-4B-NF4", 2_200), ("Foo-4B-Q4_K_M", 2_200), ("Foo-4B-mxfp8", 4_000),
        ("Foo-4B-3.5bpw", 1_750), ("Foo-4B-6bit", 3_000), ("Foo-4B-fp32", 16_000),
        ("Foo-26B-A4B-DQ", 14_300), ("Foo-4B-8bit", 4_000), ("Foo-4B-bf16", 8_000),
        ("Foo-no-size", 4_000),
    ])
    func nameEstimate(name: String, mebibytes: Int64) async {
        let fit = await MemoryEvaluator().evaluate(modelId: "absent-\(UUID())/\(name)", contextLength: 0)
        #expect(fit.requiredRAMBytes == mebibytes * 1_048_576)
        #expect(fit.modelName == name)
    }

    @Test("Quantized models at four bits or lower do not recommend four bits again")
    func recommendation() async {
        let fit = await MemoryEvaluator().evaluate(modelId: "absent-\(UUID())/Huge-2000B-NF4", contextLength: 0)
        #expect(fit.fitLevel == .tooTight)
        #expect(fit.recommendation == nil)
    }

    @Test("Fractional billions drive the KV proxy before display formatting")
    func context() async {
        let fit = await MemoryEvaluator().evaluate(modelId: "absent-\(UUID())/Foo-625M-8bit", contextLength: 8_192)
        let kv = KVCacheGeometry(parameterProxy: 0.625).bytes(tokens: TokenCount(8_192)).rawValue
        #expect(fit.requiredRAMBytes == 625 * 1_048_576 + kv)
    }
}
