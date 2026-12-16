import BasaltAppCore
import BasaltCore
import SwiftUI

public struct UpdateBannerView: View {
    public let update: AvailableUpdate
    public let currentVersion: String
    public let selfUpdatePhase: SelfUpdatePhase
    public let onWhatsNew: () -> Void
    public let onInstallAndRestart: (() -> Void)?
    public let onDismiss: () -> Void

    @Namespace private var glassNamespace
    @Environment(\.glassSurfacePolicy) private var policy
    @Environment(\.colorScheme) private var colorScheme

    public init(
        update: AvailableUpdate,
        currentVersion: String = HealthResponse.version,
        selfUpdatePhase: SelfUpdatePhase = .idle,
        onWhatsNew: @escaping () -> Void,
        onInstallAndRestart: (() -> Void)? = nil,
        onDismiss: @escaping () -> Void
    ) {
        self.update = update
        self.currentVersion = currentVersion
        self.selfUpdatePhase = selfUpdatePhase
        self.onWhatsNew = onWhatsNew
        self.onInstallAndRestart = onInstallAndRestart
        self.onDismiss = onDismiss
    }

    public var body: some View {
        GlassEffectContainer(spacing: 8) {
            HStack(spacing: 12) {
                leadingIcon
                VStack(alignment: .leading, spacing: 2) {
                    Text(headlineText)
                        .font(.callout.weight(.semibold))
                        .lineLimit(1)
                    subtitleView
                }
                Spacer(minLength: 8)
                actionButtons
                Button(action: onDismiss) {
                    Image(systemName: "xmark")
                        .font(.caption.weight(.semibold))
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text("Dismiss update notice"))
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
            .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 16))
            .glassEffectID("update-banner-pill", in: glassNamespace)
            .glassEffectTransition(policy.usesMorphAnimation ? .matchedGeometry : .identity)
        }
        .frame(maxWidth: 760)
        .padding(.horizontal, 16)
        .padding(.top, 8)
        .padding(.bottom, 4)
    }

    @ViewBuilder
    private var leadingIcon: some View {
        switch selfUpdatePhase {
        case .readyToRestart, .installed:
            Image(systemName: "checkmark.circle.fill")
                .font(.title3)
                .foregroundStyle(Color.green)
        case .failed:
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.title3)
                .foregroundStyle(Color.orange)
        default:
            Image(systemName: "arrow.down.circle.fill")
                .font(.title3)
                .foregroundStyle(Color.accentColor)
        }
    }

    private var headlineText: LocalizedStringKey {
        switch selfUpdatePhase {
        case .readyToRestart(let version, _):
            return "Basalt \(version) is ready to install"
        case .downloading(let progress):
            return "Downloading Basalt \(update.version)… \(Int((progress * 100).rounded()))%"
        case .verifying:
            return "Verifying Basalt \(update.version)…"
        case .installed(let version):
            return "Basalt \(version) installed"
        default:
            return "Basalt \(update.version) is available"
        }
    }

    @ViewBuilder
    private var subtitleView: some View {
        switch selfUpdatePhase {
        case .downloading(let progress):
            ProgressView(value: progress)
                .progressViewStyle(.linear)
                .frame(maxWidth: 220)
        case .readyToRestart(let version, _):
            Text("Verified v\(currentVersion) → v\(version)")
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        case .failed(let message):
            Text("Update failed: \(message)")
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        default:
            Text("Installed: v\(currentVersion)")
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
    }

    @ViewBuilder
    private var actionButtons: some View {
        if case .readyToRestart = selfUpdatePhase, let onInstallAndRestart {
            Button(action: onInstallAndRestart) {
                Text("Install & Restart")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(Color.white)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 5)
                    .background(Color.accentColor, in: .capsule)
            }
            .buttonStyle(.plain)
            secondaryButton("What's New", action: onWhatsNew)
        } else {
            Button(action: onWhatsNew) {
                Text("What's New")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(Color.white)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 5)
                    .background(Color.accentColor, in: .capsule)
            }
            .buttonStyle(.plain)
            if !selfUpdatePhase.isBusy {
                Link(destination: update.url) {
                    Text("Download")
                        .font(.callout.weight(.medium))
                        .foregroundStyle(colorScheme == .dark ? Color.white : Color.primary)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 5)
                        .background(secondaryFill, in: .capsule)
                        .overlay { Capsule().strokeBorder(secondaryStroke, lineWidth: 0.75) }
                }
                .buttonStyle(.plain)
            }
        }
    }

    private func secondaryButton(_ title: LocalizedStringKey, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.callout.weight(.medium))
                .foregroundStyle(colorScheme == .dark ? Color.white : Color.primary)
                .padding(.horizontal, 12)
                .padding(.vertical, 5)
                .background(secondaryFill, in: .capsule)
                .overlay { Capsule().strokeBorder(secondaryStroke, lineWidth: 0.75) }
        }
        .buttonStyle(.plain)
    }

    private var secondaryFill: Color {
        colorScheme == .dark ? Color.white.opacity(0.14) : Color.black.opacity(0.07)
    }

    private var secondaryStroke: Color {
        colorScheme == .dark ? Color.white.opacity(0.22) : Color.black.opacity(0.14)
    }
}

private extension SelfUpdatePhase {
    var isBusy: Bool {
        switch self {
        case .checking, .downloading, .verifying: return true
        default: return false
        }
    }
}

public struct ReleaseNotesSheet: View {
    public let update: AvailableUpdate
    public let currentVersion: String
    public let selfUpdatePhase: SelfUpdatePhase
    public let onInstallAndRestart: (() -> Void)?
    public let onDismiss: () -> Void

    public init(
        update: AvailableUpdate,
        currentVersion: String = HealthResponse.version,
        selfUpdatePhase: SelfUpdatePhase = .idle,
        onInstallAndRestart: (() -> Void)? = nil,
        onDismiss: @escaping () -> Void
    ) {
        self.update = update
        self.currentVersion = currentVersion
        self.selfUpdatePhase = selfUpdatePhase
        self.onInstallAndRestart = onInstallAndRestart
        self.onDismiss = onDismiss
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
                .padding(.horizontal, 22)
                .padding(.vertical, 18)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if !update.notes.isEmpty {
                        MarkdownBlocksView(markdown: update.notes)
                    } else {
                        Text("No release notes were included with this release. Open GitHub Releases for full details.")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(22)
            }
            Divider()
            footer
                .padding(.horizontal, 22)
                .padding(.vertical, 14)
        }
        .frame(width: 580, height: 500)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                ZStack {
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(Color.accentColor.opacity(0.16))
                    Image(systemName: "arrow.down.circle.fill")
                        .font(.title2)
                        .foregroundStyle(Color.accentColor)
                }
                .frame(width: 42, height: 42)
                VStack(alignment: .leading, spacing: 4) {
                    Text("What's New in Basalt")
                        .font(.title3.weight(.semibold))
                    HStack(spacing: 8) {
                        Text(verbatim: "v\(currentVersion) → v\(update.version)")
                            .font(.caption.monospaced().weight(.semibold))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(Color.accentColor.opacity(0.14), in: .capsule)
                            .foregroundStyle(Color.accentColor)
                        if let publishedAt = update.publishedAt {
                            Text(verbatim: publishedAt.formatted(date: .abbreviated, time: .omitted))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                Spacer()
            }
            if !update.title.isEmpty,
               update.title != update.version,
               update.title != "v\(update.version)" {
                Text(verbatim: update.title)
                    .font(.headline)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var footer: some View {
        HStack(spacing: 10) {
            Link("View on GitHub", destination: update.url)
                .font(.callout)
            Spacer()
            if case .readyToRestart = selfUpdatePhase, let onInstallAndRestart {
                Button(action: onInstallAndRestart) {
                    Text("Install & Restart")
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(Color.white)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6)
                        .background(Color.accentColor, in: .rect(cornerRadius: 7))
                }
                .buttonStyle(.plain)
            } else {
                Link(destination: update.url) {
                    Text("Download")
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(Color.white)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6)
                        .background(Color.accentColor, in: .rect(cornerRadius: 7))
                }
                .buttonStyle(.plain)
            }
            Button("Close", action: onDismiss)
                .keyboardShortcut(.cancelAction)
        }
    }
}
