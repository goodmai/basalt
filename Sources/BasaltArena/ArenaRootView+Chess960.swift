import BasaltEnvs
import BasaltSolver
import SwiftUI

extension ArenaRootView {
    var chess960Bar: some View {
        HStack(spacing: 6) {
            Text("Scharnagl #")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            ForEach(ArenaStore.chess960QuickPresets, id: \.self) { preset in
                Button("#\(preset)") { store.selectScharnaglIndex(preset) }
                    .buttonStyle(.bordered)
                    .tint(store.scharnaglIndex == preset ? .accentColor : .secondary)
                    .controlSize(.mini)
            }
            Stepper(value: Binding(
                get: { store.scharnaglIndex },
                set: { store.selectScharnaglIndex($0) }
            ), in: 0 ... 959) {
                Text("\(store.scharnaglIndex)")
                    .font(.system(.caption, design: .monospaced).bold())
                    .frame(minWidth: 32)
            }
            .controlSize(.mini)
            Button("Random 960") { store.selectRandomScharnaglIndex() }
                .buttonStyle(.bordered)
                .controlSize(.mini)
        }
    }

    var rapidClockHUD: some View {
        HStack(spacing: 8) {
            Toggle("Rapid Clock", isOn: Binding(
                get: { store.rapidClockEnabled },
                set: { store.toggleRapidClock($0) }
            ))
            .toggleStyle(.switch)
            .controlSize(.mini)
            .font(.caption.weight(.semibold))

            ForEach(RapidTimePreset.allCases) { preset in
                Button(preset.displayName) { store.selectRapidPreset(preset) }
                    .buttonStyle(.bordered)
                    .tint(store.rapidPreset == preset && store.rapidClockEnabled ? .accentColor : .secondary)
                    .controlSize(.mini)
            }
            Spacer()
            if store.rapidClockEnabled {
                clockBadge(label: "W", white: true)
                clockBadge(label: "B", white: false)
            }
        }
    }

    private func clockBadge(label: String, white: Bool) -> some View {
        let active = store.chess.whiteToMove == white && store.chess.outcome == .ongoing
        let flagged = store.rapidClock.isFlagged(whiteToMove: white)
        let text = flagged ? "Flagged" : store.rapidClock.formattedClock(whiteToMove: white)
        return Text("\(label) \(text)")
            .font(.system(.caption, design: .monospaced).bold())
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(flagged ? Color.red.opacity(0.25) : (active ? Color.accentColor.opacity(0.2) : Color.secondary.opacity(0.1)))
            .foregroundStyle(flagged ? Color.red : Color.primary)
            .clipShape(RoundedRectangle(cornerRadius: 4))
    }
}
