import Darwin
import Foundation
import UniformTypeIdentifiers
import BasaltCore

enum MCPImages {
    static func parse(_ raw: Any?, allowedIn directories: [URL]) throws(MCPFailure) -> [ImageInput] {
        guard let raw, !(raw is NSNull) else { return [] }
        guard let entries = raw as? [[String: Any]] else {
            throw .invalidParams("images must be an array of {data, mime} or {path} objects")
        }
        do throws(BasaltError) {
            try ImageInput.checkCount(entries.count)
            var images: [ImageInput] = []
            for entry in entries { images.append(try image(entry, allowedIn: directories)) }
            try ImageInput.checkLimits(images)
            return images
        } catch {
            throw MCPFailure(error)
        }
    }

    static func image(_ entry: [String: Any], allowedIn directories: [URL]) throws(BasaltError) -> ImageInput {
        if let path = entry["path"] as? String { return try file(path, allowedIn: directories) }
        guard let data = entry["data"] as? String, let mime = entry["mime"] as? String else {
            throw .invalidRequestStructure(details: "each image needs data and mime, or a path")
        }
        return try ImageInput(base64: data, mime: mime)
    }

    static func file(_ path: String, allowedIn directories: [URL]) throws(BasaltError) -> ImageInput {
        let (target, data) = try read(path, allowedIn: directories, maxBytes: ImageInput.maxBytes)
        return try ImageInput(data: data, mime: UTType(filenameExtension: target.pathExtension)?.preferredMIMEType ?? target.pathExtension)
    }

    static func read(_ path: String, allowedIn directories: [URL], maxBytes: Int = OCRDocument.maxBytes) throws(BasaltError) -> (url: URL, data: Data) {
        let resolvedRoots = directories.map(resolved)
        let target = resolved(URL(fileURLWithPath: path))
        guard !resolvedRoots.isEmpty, resolvedRoots.contains(where: { contains($0, target) }) else {
            throw .invalidRequestStructure(details: "the image path \(path) is not inside a directory given with serve --image-dir")
        }
        let fd = Darwin.open(target.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .invalidRequestStructure(details: "the image at \(path) cannot be read")
        }
        defer { Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .invalidRequestStructure(details: "the image at \(path) cannot be read")
        }
        if st.st_size > Int64(maxBytes) {
            throw .invalidRequestStructure(details: "the file at \(path) of \(st.st_size) bytes is over the limit of \(maxBytes >> 20) MB")
        }
        var pathBuf = [UInt8](repeating: 0, count: Int(MAXPATHLEN))
        guard Darwin.fcntl(fd, F_GETPATH, &pathBuf) != -1 else {
            throw .invalidRequestStructure(details: "the image at \(path) cannot be read")
        }
        let openedURL = URL(fileURLWithPath: String(decoding: pathBuf.prefix(while: { $0 != 0 }), as: UTF8.self)).standardizedFileURL
        guard resolvedRoots.contains(where: { contains($0, openedURL) }) else {
            throw .invalidRequestStructure(details: "the image path \(path) is not inside a directory given with serve --image-dir")
        }
        let data = try readBounded(fd: fd, path: path, maxBytes: maxBytes)
        return (target, data)
    }

    private static func readBounded(fd: Int32, path: String, maxBytes: Int) throws(BasaltError) -> Data {
        var out = Data()
        var buf = [UInt8](repeating: 0, count: 16_384)
        while true {
            let n = Darwin.read(fd, &buf, buf.count)
            if n > 0 {
                if out.count + n > maxBytes {
                    throw .invalidRequestStructure(details: "the file at \(path) of \(out.count + n) bytes is over the limit of \(maxBytes >> 20) MB")
                }
                out.append(contentsOf: buf[0 ..< n])
            } else if n == 0 {
                return out
            } else if errno == EINTR {
                continue
            } else {
                throw .invalidRequestStructure(details: "the image at \(path) cannot be read")
            }
        }
    }

    static func resolved(_ url: URL) -> URL {
        url.standardizedFileURL.resolvingSymlinksInPath()
    }

    static func contains(_ directory: URL, _ file: URL) -> Bool {
        let (root, parts) = (directory.pathComponents, file.pathComponents)
        return parts.count > root.count && Array(parts.prefix(root.count)) == root
    }
}
