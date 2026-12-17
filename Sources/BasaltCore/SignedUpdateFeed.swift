import CryptoKit
import Foundation

public struct SignedUpdateFeedEntry: Codable, Sendable, Equatable {
    public let version: String
    public let assetName: String
    public let sha256: String
    public let sizeBytes: Int64
    public let mirrorURLs: [String]

    public init(
        version: String,
        assetName: String,
        sha256: String,
        sizeBytes: Int64,
        mirrorURLs: [String]
    ) {
        self.version = version
        self.assetName = assetName
        self.sha256 = sha256.lowercased()
        self.sizeBytes = sizeBytes
        self.mirrorURLs = mirrorURLs
    }
}

public struct SignedUpdateFeed: Codable, Sendable, Equatable {
    public let schemaVersion: Int
    public let sequence: UInt64
    public let issuedAtEpoch: Double
    public let expiresAtEpoch: Double
    public let entries: [SignedUpdateFeedEntry]

    public init(
        schemaVersion: Int = 1,
        sequence: UInt64,
        issuedAtEpoch: Double,
        expiresAtEpoch: Double,
        entries: [SignedUpdateFeedEntry]
    ) {
        self.schemaVersion = schemaVersion
        self.sequence = sequence
        self.issuedAtEpoch = issuedAtEpoch
        self.expiresAtEpoch = expiresAtEpoch
        self.entries = entries
    }
}

public enum SignedUpdateFeedVerifier {
    public static func verify(
        feedData: Data,
        signatureData: Data,
        publicKeyRaw: Data,
        lastAcceptedSequence: UInt64,
        nowEpoch: Double = Date().timeIntervalSince1970
    ) throws(SelfUpdateError) -> SignedUpdateFeed {
        let publicKey: Curve25519.Signing.PublicKey
        do {
            publicKey = try Curve25519.Signing.PublicKey(rawRepresentation: publicKeyRaw)
        } catch {
            throw .verificationFailed("invalid Ed25519 public key")
        }
        guard publicKey.isValidSignature(signatureData, for: feedData) else {
            throw .verificationFailed("Ed25519 feed signature mismatch")
        }
        let feed: SignedUpdateFeed
        do {
            feed = try JSONDecoder().decode(SignedUpdateFeed.self, from: feedData)
        } catch {
            throw .verificationFailed("malformed signed update feed JSON")
        }
        guard feed.schemaVersion == 1 else {
            throw .verificationFailed("unsupported signed update feed schemaVersion \(feed.schemaVersion)")
        }
        guard feed.expiresAtEpoch > nowEpoch else {
            throw .verificationFailed("signed update feed expired")
        }
        guard feed.sequence >= lastAcceptedSequence else {
            throw .verificationFailed("anti-replay rejected feed sequence \(feed.sequence) < \(lastAcceptedSequence)")
        }
        return feed
    }

    public static func verifyDownloadedMirrorArtifact(
        data: Data,
        expectedSHA256: String,
        expectedSizeBytes: Int64
    ) throws(SelfUpdateError) {
        guard Int64(data.count) == expectedSizeBytes else {
            throw .verificationFailed("mirror artifact byte size \(data.count) != expected \(expectedSizeBytes)")
        }
        let actual = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        let expected = expectedSHA256.lowercased()
        guard actual == expected else {
            throw .checksumMismatch(expected: expected, actual: actual)
        }
    }

    public static func selectFastestPinnedMirror(
        mirrors: [URL],
        expectedSHA256: String,
        expectedSizeBytes: Int64,
        fetcher: @escaping @Sendable (URL) async throws -> Data
    ) async throws(SelfUpdateError) -> (url: URL, data: Data) {
        let trusted = mirrors.filter { $0.scheme?.lowercased() == "https" }
        guard !trusted.isEmpty else {
            throw .untrustedURL("no HTTPS mirror URLs provided")
        }
        let outcome: Result<(URL, Data), SelfUpdateError> = await withTaskGroup(
            of: Result<(URL, Data), SelfUpdateError>.self
        ) { group in
            for url in trusted {
                group.addTask {
                    do {
                        let data = try await fetcher(url)
                        try verifyDownloadedMirrorArtifact(
                            data: data,
                            expectedSHA256: expectedSHA256,
                            expectedSizeBytes: expectedSizeBytes
                        )
                        return .success((url, data))
                    } catch let err as SelfUpdateError {
                        return .failure(err)
                    } catch {
                        return .failure(.downloadFailed(error.localizedDescription))
                    }
                }
            }
            var lastError: SelfUpdateError = .downloadFailed("all mirrors failed")
            while let next = await group.next() {
                switch next {
                case .success(let winner):
                    group.cancelAll()
                    return .success(winner)
                case .failure(let err):
                    lastError = err
                }
            }
            return .failure(lastError)
        }
        return try outcome.get()
    }
}
