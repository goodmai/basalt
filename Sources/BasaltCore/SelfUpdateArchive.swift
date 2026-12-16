import Foundation

extension SelfUpdateInstaller {
    static func makeStagingDirectory(root: URL, version: String) throws(SelfUpdateError) -> URL {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: root.path)
            let safeVer = ReleaseUpdateCheckCore.normalizeVersion(version)
                .replacingOccurrences(of: "/", with: "-")
            let dir = root.appending(path: "\(safeVer)-\(UUID().uuidString)")
            try fm.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            return dir
        } catch {
            throw .installFailed("cannot create staging directory: \(error.localizedDescription)")
        }
    }

    static func cleanupStaleStaging(root: URL, keeping keepDir: URL) {
        let fm = FileManager.default
        guard let children = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else { return }
        for child in children where child.standardizedFileURL != keepDir.standardizedFileURL {
            try? fm.removeItem(at: child)
        }
    }

    static func downloadAndVerify(
        asset: ReleaseAsset,
        release: ReleaseUpdate,
        stagingDir: URL,
        filename: String,
        downloadClient: UpdateDownloadClient,
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws(SelfUpdateError) -> URL {
        guard asset.size <= SelfUpdateCore.maxDownloadBytes else {
            throw .downloadTooLarge(asset.size)
        }
        let expected = try await resolveChecksum(asset: asset, release: release, downloadClient: downloadClient)
        let archiveURL = stagingDir.appending(path: filename)
        do {
            try await downloadClient.downloadFile(asset.downloadURL, archiveURL, SelfUpdateCore.maxDownloadBytes, onProgress)
        } catch let error as SelfUpdateError {
            throw error
        } catch {
            throw .downloadFailed(error.localizedDescription)
        }
        let actual = try SelfUpdateCore.sha256Hex(ofFileAt: archiveURL)
        guard actual == expected else {
            throw .checksumMismatch(expected: expected, actual: actual)
        }
        return archiveURL
    }

    private static func resolveChecksum(
        asset: ReleaseAsset,
        release: ReleaseUpdate,
        downloadClient: UpdateDownloadClient
    ) async throws(SelfUpdateError) -> String {
        var manifestText: String?
        if let manifestAsset = SelfUpdateCore.selectChecksumManifestAsset(in: release) {
            do {
                let data = try await downloadClient.fetchData(manifestAsset.downloadURL, SelfUpdateCore.maxManifestBytes)
                manifestText = String(data: data, encoding: .utf8)
            } catch {
                if SelfUpdateCore.parseDigest(asset.digest) == nil {
                    throw .missingChecksum("failed to fetch \(manifestAsset.name): \(error.localizedDescription)")
                }
            }
        }
        guard let expected = SelfUpdateCore.resolveExpectedSHA256(for: asset, manifestText: manifestText) else {
            throw .missingChecksum("no verified SHA-256 digest for \(asset.name)")
        }
        return expected
    }

    static func inspectAndExtractTar(archiveURL: URL, stagingDir: URL) async throws(SelfUpdateError) -> URL {
        let listing = try await SelfUpdateSubprocess.run(
            executable: "/usr/bin/tar",
            arguments: ["-tvzf", archiveURL.path],
            timeout: .seconds(20)
        )
        guard listing.exitCode == 0 else {
            throw .unsafeArchive("failed to list tar archive: \(listing.stderr)")
        }
        try SelfUpdateCore.validateTarListing(listing.stdout)
        let extracted = stagingDir.appending(path: "extracted")
        try createCleanDirectory(at: extracted)
        let extract = try await SelfUpdateSubprocess.run(
            executable: "/usr/bin/tar",
            arguments: ["-xzf", archiveURL.path, "-C", extracted.path, "--no-same-owner"],
            timeout: .seconds(60)
        )
        guard extract.exitCode == 0 else {
            throw .extractionFailed("tar extraction failed: \(extract.stderr)")
        }
        try verifyContainedSymlinks(inside: extracted)
        return extracted
    }

    static func inspectAndExtractZip(archiveURL: URL, stagingDir: URL) async throws(SelfUpdateError) -> URL {
        let listing = try await SelfUpdateSubprocess.run(
            executable: "/usr/bin/zipinfo",
            arguments: ["-l", archiveURL.path],
            timeout: .seconds(20)
        )
        guard listing.exitCode == 0 else {
            throw .unsafeArchive("failed to list zip archive: \(listing.stderr)")
        }
        let symlinks = try SelfUpdateCore.validateZipInfoListing(listing.stdout)
        for symlinkPath in symlinks {
            let targetRes = try await SelfUpdateSubprocess.run(
                executable: "/usr/bin/unzip",
                arguments: ["-p", archiveURL.path, symlinkPath],
                timeout: .seconds(10),
                maxOutputBytes: 4096
            )
            guard targetRes.exitCode == 0,
                  SelfUpdateCore.validateArchiveSymlink(entryPath: symlinkPath, linkTarget: targetRes.stdout) else {
                throw .unsafeArchive("escaping zip symlink: \(symlinkPath)")
            }
        }
        let extracted = stagingDir.appending(path: "extracted")
        try createCleanDirectory(at: extracted)
        let extract = try await SelfUpdateSubprocess.run(
            executable: "/usr/bin/ditto",
            arguments: ["-x", "-k", archiveURL.path, extracted.path],
            timeout: .seconds(60)
        )
        guard extract.exitCode == 0 else {
            throw .extractionFailed("ditto extraction failed: \(extract.stderr)")
        }
        try verifyContainedSymlinks(inside: extracted)
        return extracted
    }
}

extension SelfUpdateInstaller {
    private static func createCleanDirectory(at url: URL) throws(SelfUpdateError) {
        do {
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        } catch {
            throw .extractionFailed("cannot create extract dir: \(error.localizedDescription)")
        }
    }

    static func verifyContainedSymlinks(inside root: URL) throws(SelfUpdateError) {
        let canonicalRoot = root.resolvingSymlinksInPath().standardizedFileURL.path
        let rootPrefix = canonicalRoot.hasSuffix("/") ? canonicalRoot : canonicalRoot + "/"
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.isSymbolicLinkKey],
            options: []
        ) else {
            return
        }
        for case let itemURL as URL in enumerator {
            let values = try? itemURL.resourceValues(forKeys: [.isSymbolicLinkKey])
            guard values?.isSymbolicLink == true else { continue }
            let resolved = itemURL.resolvingSymlinksInPath().standardizedFileURL.path
            guard resolved == canonicalRoot || resolved.hasPrefix(rootPrefix) else {
                throw .unsafeArchive("extracted symlink escapes staging root: \(itemURL.path)")
            }
        }
    }
}

extension SelfUpdateInstaller {
    static func locateCLIContentRoot(in extracted: URL) throws(SelfUpdateError) -> URL {
        let direct = extracted.appending(path: "basalt")
        if FileManager.default.fileExists(atPath: direct.path) {
            return extracted
        }
        let nested = extracted.appending(path: "basalt-macos-arm64")
        if FileManager.default.fileExists(atPath: nested.appending(path: "basalt").path) {
            return nested
        }
        if let children = try? FileManager.default.contentsOfDirectory(at: extracted, includingPropertiesForKeys: nil) {
            for child in children where FileManager.default.fileExists(atPath: child.appending(path: "basalt").path) {
                return child
            }
        }
        throw .extractionFailed("basalt executable not found in archive")
    }

    static func locateAppBundle(in extracted: URL) throws(SelfUpdateError) -> URL {
        let direct = extracted.appending(path: "Basalt.app")
        if FileManager.default.fileExists(atPath: direct.path) {
            return direct
        }
        if let children = try? FileManager.default.contentsOfDirectory(at: extracted, includingPropertiesForKeys: nil),
           let app = children.first(where: { $0.pathExtension.lowercased() == "app" }) {
            return app
        }
        throw .extractionFailed("Basalt.app bundle not found in archive")
    }

    static func validateAppBundle(at appURL: URL, expectedVersion: String) throws(SelfUpdateError) {
        let fm = FileManager.default
        let plistURL = appURL.appending(path: "Contents/Info.plist")
        guard let plistData = ReleaseUpdateCheckCore.readRegularFile(at: plistURL, maxBytes: 1024 * 1024),
              let plist = try? PropertyListSerialization.propertyList(from: plistData, format: nil) as? [String: Any] else {
            throw .verificationFailed("missing or invalid Info.plist in staged app")
        }
        guard (plist["CFBundleIdentifier"] as? String) == "app.basalt.mac" else {
            throw .verificationFailed("unexpected bundle identifier in staged app")
        }
        let bundleVersion = ReleaseUpdateCheckCore.normalizeVersion(plist["CFBundleShortVersionString"] as? String ?? "")
        let targetVersion = ReleaseUpdateCheckCore.normalizeVersion(expectedVersion)
        guard !bundleVersion.isEmpty, bundleVersion == targetVersion else {
            throw .verificationFailed("staged app version '\(bundleVersion)' does not match '\(targetVersion)'")
        }
        let mainExec = appURL.appending(path: "Contents/MacOS/Basalt")
        let helperExec = appURL.appending(path: "Contents/Helpers/basalt")
        try ensureExecutable(at: mainExec)
        try ensureExecutable(at: helperExec)
        guard fm.isExecutableFile(atPath: mainExec.path), fm.isExecutableFile(atPath: helperExec.path) else {
            throw .verificationFailed("staged app binaries are not executable")
        }
    }

    static func ensureExecutable(at url: URL) throws(SelfUpdateError) {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw .verificationFailed("missing executable at \(url.path)")
        }
        try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        guard FileManager.default.isExecutableFile(atPath: url.path) else {
            throw .verificationFailed("file is not executable: \(url.path)")
        }
    }
}
