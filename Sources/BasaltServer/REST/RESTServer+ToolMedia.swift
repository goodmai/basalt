import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

public enum ToolMediaTurnResolution: Sendable, Equatable {
    case image(ImageInput)
    case omittedNote(String)
}

extension RESTServer {
    func addToolMediaRoutes(to router: Router<BasicRequestContext>, cache: ToolMediaCache) {
        router.get("/tool-media/{name}") { _, context in
            guard let name = context.parameters.get("name"),
                  ToolMediaCache.isValidBasename(name),
                  let fileURL = await cache.resolveBasename(name),
                  let data = try? Data(contentsOf: fileURL) else {
                return Response(status: .notFound)
            }
            return Response(
                status: .ok,
                headers: [
                    .contentType: ToolMediaCache.mimeType(forBasename: name),
                    .cacheControl: "private, max-age=3600",
                ],
                body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
            )
        }
    }

    package static func resolveToolMediaReference(
        _ ref: String,
        cache: ToolMediaCache
    ) async -> ToolMediaTurnResolution {
        guard let url = await cache.resolve(reference: ref),
              let data = try? Data(contentsOf: url) else {
            return .omittedNote("[tool image omitted: \(ref) unavailable]")
        }
        let mime = ToolMediaCache.mimeType(forBasename: url.lastPathComponent)
        if let input = try? ImageInput(data: data, mime: mime) {
            return .image(input)
        }
        return .omittedNote("[tool image omitted: \(ref) invalid]")
    }
}
