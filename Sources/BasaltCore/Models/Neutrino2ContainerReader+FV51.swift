import Foundation

extension Neutrino2ContainerReader {
    public static func parsePrefix(
        _ raw: RawSpan, fileSize: UInt64, maxHeaderBytes: UInt64 = maxHeaderByteLimit
    ) throws(Neutrino2ContainerError) -> Neutrino2ContainerPrefix {
        let cap = min(maxHeaderBytes, maxHeaderByteLimit)
        let available = min(UInt64(raw.byteCount), fileSize)
        guard cap > 0 else { throw .headerTooLarge(length: 1, limit: 0) }
        guard available >= NeutrinoFV51Constants.prefixBytes else {
            throw .truncated(expected: prefixByteCount, actual: available)
        }
        let magic = (0 ..< Neutrino2ContainerKind.magicByteCount).map { raw.unsafeLoadUnaligned(fromByteOffset: $0, as: UInt8.self) }
        guard let kind = Neutrino2ContainerKind(magicBytes: magic) else { throw .invalidMagic(formatMagicBytes(magic)) }
        let length = UInt64(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: 8, as: UInt64.self))
        let nativeLength = length > UInt64(kind.supportedVersions.upperBound) && length <= UInt32.max
        if available < prefixByteCount || (nativeLength && raw.unsafeLoadUnaligned(fromByteOffset: 16, as: UInt32.self) != 0) {
            return try checkedPrefix(
                kind, version: kind.supportedVersions.upperBound, prefixLength: NeutrinoFV51Constants.prefixBytes,
                headerLength: length, cap: min(cap, NeutrinoFV51Constants.maxHeaderBytes), fileSize: fileSize)
        }
        let version = UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: 8, as: UInt32.self))
        guard kind.supportedVersions.contains(version) else { throw .unsupportedVersion(kind: kind, version: version) }
        let headerLength = UInt64(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: 12, as: UInt64.self))
        return try checkedPrefix(
            kind, version: version, prefixLength: prefixByteCount, headerLength: headerLength, cap: cap, fileSize: fileSize)
    }

    private static func checkedPrefix(
        _ kind: Neutrino2ContainerKind, version: UInt32, prefixLength: UInt64,
        headerLength: UInt64, cap: UInt64, fileSize: UInt64
    ) throws(Neutrino2ContainerError) -> Neutrino2ContainerPrefix {
        guard headerLength > 0 else { throw .malformedHeader("JSON header length must be positive") }
        guard headerLength <= cap else { throw .headerTooLarge(length: headerLength, limit: cap) }
        let headerEnd = prefixLength + headerLength
        guard headerEnd <= fileSize else { throw .truncated(expected: headerEnd, actual: fileSize) }
        return Neutrino2ContainerPrefix(kind: kind, version: version, headerLength: headerLength, headerEndOffset: headerEnd)
    }

    static func nativeDirectory(
        _ data: Data, kind: Neutrino2ContainerKind, fileSize: UInt64
    ) throws(Neutrino2ContainerError) -> [Neutrino2TensorDescriptor] {
        if kind == .feag3M01 {
            do throws(NeutrinoEagle3Error) {
                let draft = try NeutrinoEagle3Header.parseDirectory(data, fileSize: fileSize, publishedOnly: true)
                return draft.tensors.map {
                    Neutrino2TensorDescriptor(
                        name: $0.name, dtype: $0.dtype, shape: $0.shape,
                        offset: draft.payloadOffset + $0.offset, nbytes: $0.nbytes)
                }
            } catch {
                throw .malformedHeader(error.description)
            }
        }
        do throws(NeutrinoFV51Error) {
            let container = try NeutrinoFV51Container.parseDirectory(data, fileSize: fileSize)
            return container.orderedTensors.map {
                Neutrino2TensorDescriptor(name: $0.name, dtype: $0.dtype.rawValue, shape: $0.shape, offset: $0.offset, nbytes: $0.nbytes)
            }
        } catch {
            throw .malformedHeader(error.description)
        }
    }

    package static func uniqueHeaderFields(_ data: Data) throws(Neutrino2ContainerError) -> [String: OrderedJSON] {
        try parseUniqueFields(parseStrictJSONObject(data))
    }

    private static func formatMagicBytes(_ bytes: [UInt8]) -> String {
        if bytes.allSatisfy({ (0x20 ... 0x7E).contains($0) }), let text = String(bytes: bytes, encoding: .ascii) { return text }
        return bytes.map { String(format: "%02x", $0) }.joined()
    }
}
