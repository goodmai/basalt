import Foundation
import MLXLMCommon
@testable import BasaltInference

extension TinyModel.Family {
    var frontierModel: (any LanguageModel)? {
        get throws {
            let data = Data(config.utf8)
            return switch self {
            case .llama4: try Llama4Model(configurationData: data)
            case .kimiK2: try KimiK2Model(configurationData: data)
            case .frontierSparseMoE: try FrontierSparseMoEModel(configurationData: data)
            default: nil
            }
        }
    }

    var frontierConfig: String? {
        switch self {
        case .llama4: Llama4Model.tinyConfigJSON
        case .kimiK2: KimiK2Model.tinyConfigJSON
        case .frontierSparseMoE: FrontierSparseMoEModel.tinyConfigJSON
        default: nil
        }
    }
}
