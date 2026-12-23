import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("HFDatasetStreamer Hub shard and split selection hardening (#1711)")
struct HFDatasetStreamerSelectionTests {
    @Test("H2: selectHubShards enforces exact components, subset and split intersection, prefers train, and fails closed")
    func strictHubShardSelection() throws {
        #expect(throws: BasaltError.self) {
            _ = try HFDatasetStreamer.selectHubShards(["en-train.jsonl", "fr-test.jsonl"], subset: "fr", split: "train", repo: "acme/x")
        }
        #expect(throws: BasaltError.self) {
            _ = try HFDatasetStreamer.selectHubShards(["test.jsonl"], subset: nil, split: "train", repo: "acme/x")
        }
        let trainOnly = try HFDatasetStreamer.selectHubShards(["train.jsonl", "test.jsonl"], subset: nil, split: nil, repo: "acme/x")
        #expect(trainOnly.files == ["train.jsonl"] && trainOnly.split == "train")
        #expect(throws: BasaltError.self) {
            _ = try HFDatasetStreamer.selectHubShards(["validation.jsonl", "test.jsonl"], subset: nil, split: nil, repo: "acme/x")
        }
        let split0 = try HFDatasetStreamer.selectHubShards(["data/split_0.jsonl", "data/split_1.jsonl"], subset: nil, split: "split_0", repo: "acme/x")
        #expect(split0.files == ["data/split_0.jsonl"] && split0.split == "split_0")
        #expect(throws: BasaltError.self) {
            _ = try HFDatasetStreamer.selectHubShards(["en/train.jsonl", "fr/train.jsonl"], subset: "default", split: "train", repo: "acme/multi")
        }
        #expect(throws: BasaltError.self) {
            _ = try HFDatasetStreamer.selectHubShards(["en-train.jsonl", "fr-train.jsonl"], subset: "default", split: "train", repo: "acme/multi")
        }
        #expect(throws: BasaltError.self) {
            _ = try HFDatasetStreamer.selectHubShards(["train.jsonl", "fr/train.jsonl"], subset: "default", split: "train", repo: "acme/multi")
        }
        let multiPart = try HFDatasetStreamer.selectHubShards(
            ["train-00000-of-00002.jsonl", "train-00001-of-00002.jsonl"],
            subset: "default", split: "train", repo: "acme/parts"
        )
        #expect(multiPart.files == ["train-00000-of-00002.jsonl", "train-00001-of-00002.jsonl"] && multiPart.split == "train")
        let explicitEn = try HFDatasetStreamer.selectHubShards(["en/train.jsonl", "fr/train.jsonl"], subset: "en", split: "train", repo: "acme/multi")
        #expect(explicitEn.files == ["en/train.jsonl"] && explicitEn.config == "en" && explicitEn.split == "train")
        let explicitTest = try HFDatasetStreamer.selectHubShards(["train.jsonl", "test.jsonl"], subset: nil, split: "test", repo: "acme/x")
        #expect(explicitTest.files == ["test.jsonl"] && explicitTest.split == "test")
    }

    @Test("H2: selectDatasetSplit prefers train before config selection and rejects test-only or ambiguous multi-config splits")
    func strictDatasetSplitSelection() throws {
        let glueSplits: [[String: Any]] = [
            ["config": "ax", "split": "test"],
            ["config": "cola", "split": "train"],
            ["config": "sst2", "split": "train"],
        ]
        #expect(throws: BasaltError.self) {
            _ = try HFDatasetStreamer.selectDatasetSplit(glueSplits, subset: nil, split: nil, repo: "nyu-mll/glue")
        }
        let colaTrain = try HFDatasetStreamer.selectDatasetSplit(glueSplits, subset: "cola", split: nil, repo: "nyu-mll/glue")
        #expect(colaTrain.config == "cola" && colaTrain.split == "train")
        let axTest = try HFDatasetStreamer.selectDatasetSplit(glueSplits, subset: "ax", split: "test", repo: "nyu-mll/glue")
        #expect(axTest.config == "ax" && axTest.split == "test")
        #expect(throws: BasaltError.self) {
            _ = try HFDatasetStreamer.selectDatasetSplit([["config": "ax", "split": "test"]], subset: nil, split: nil, repo: "nyu-mll/glue")
        }
    }
}
