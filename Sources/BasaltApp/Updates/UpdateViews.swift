import BasaltAppCore
import BasaltCore
import SwiftUI

public struct UpdateBannerView: View {
    public let update: AvailableUpdate
    public let currentVersion: String
    public let onWhatsNew: () -> Void
    public let onDismiss: () -> Void

    @Namespace private var glassNamespace
    @Environment(\.glassSurfacePolicy) private var policy
    @Environment(\.colorScheme) private var colorScheme

    public init(
        update: AvailableUpdate,
        currentVersion: String = HealthResponse.version,
        onWhatsNew: @escaping () -> Void,
        onDismiss: @escaping () -> Void
    ) {
        self.update = update
        self.currentVersion = currentVersion
        self.onWhatsNew = onWhatsNew
        self.onDismiss = onDismiss
    }

    public var body: some View {
        GlassEffectContainer(spacing: 8) {
            HStack(spacing: 12) {
                Image(systemName: "arrow.down.circle.fill")
                    .font(.title3)
                    .foregroundStyle(Color.accentColor)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Basalt \(update.version) is available")
                        .font(.callout.weight(.semibold))
                        .lineLimit(1)
                    Text("Installed: v\(currentVersion)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer(minLength: 8)
                Button(action: onWhatsNew) {
                    Text("What's New")
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(Color.white)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 5)
                        .background(Color.accentColor, in: .capsule)
                }
                .buttonStyle(.plain)
                Link(destination: update.url) {
                    Text("Download")
                        .font(.callout.weight(.medium))
                        .foregroundStyle(colorScheme == .dark ? Color.white : Color.primary)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 5)
                        .background(
                            colorScheme == .dark ? Color.white.opacity(0.14) : Color.black.opacity(0.07),
                            in: .capsule
                        )
                        .overlay {
                            Capsule().strokeBorder(
                                colorScheme == .dark ? Color.white.opacity(0.22) : Color.black.opacity(0.14),
                                lineWidth: 0.75
                            )
                        }
                }
                .buttonStyle(.plain)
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
}

public struct ReleaseNotesSheet: View {
    public let update: AvailableUpdate
    public let currentVersion: String
    public let onDismiss: () -> Void

    public init(
        update: AvailableUpdate,
        currentVersion: String = HealthResponse.version,
        onDismiss: @escaping () -> Void
    ) {
        self.update = update
        self.currentVersion = currentVersion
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
            Link(destination: update.url) {
                Text("Download")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(Color.white)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 6)
                    .background(Color.accentColor, in: .rect(cornerRadius: 7))
            }
            .buttonStyle(.plain)
            Button("Close", action: onDismiss)
                .keyboardShortcut(.cancelAction)
        }
    }
}
