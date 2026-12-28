import BasaltCore
import Foundation

struct NativeCheckpointConfiguration {
    let url: URL
    let data: Data
    let fields: [String: Any]

    var modelType: String? {
        fields["model_type"] as? String ?? (fields["text_config"] as? [String: Any])?["model_type"] as? String
    }

    init?(in directory: URL) throws(BasaltError) {
        url = directory.appending(component: "config.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        data = try HubPathContainment.readContainedFile(url, under: directory)
        guard let fields = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return nil }
        self.fields = fields
    }
}
