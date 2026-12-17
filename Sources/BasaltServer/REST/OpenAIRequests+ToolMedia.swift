import BasaltCore
import Foundation

extension OpenAIController.MessageContent {
    func resolvedToolMediaImages(cache: ToolMediaCache) async throws(BasaltError) -> (images: [ImageInput], omittedNotes: [String]) {
        guard case .blocks(let blocks) = self else { return ([], []) }
        var images: [ImageInput] = []
        var notes: [String] = []
        for block in blocks where block.isImage {
            guard let url = block.imageUrl?.url else {
                throw .invalidRequestStructure(details: "an image content part needs an image_url")
            }
            if url.hasPrefix(ToolMediaCache.referencePrefix) {
                switch await RESTServer.resolveToolMediaReference(url, cache: cache) {
                case .image(let img):
                    images.append(img)
                case .omittedNote(let note):
                    notes.append(note)
                }
            } else {
                images.append(try ImageInput(url: url))
            }
        }
        return (images, notes)
    }
}
