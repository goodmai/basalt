import BasaltAppCore
import BasaltCore
import SwiftUI

struct ScultaStage: View {
    let current: ScultaArtifact
    let before: ScultaArtifact?
    @State private var camera = ScultaCamera()
    @State private var unavailable = false
    @State private var motion: Motion?
    @GestureState private var drag = CGSize.zero
    @GestureState private var magnification = 1.0
    @FocusState private var focused: Bool
    @Environment(\.appearsActive) private var activity

    struct Motion: Equatable {
        let direction: SIMD2<Float>
        let held: Bool
        let start = ContinuousClock.now
    }

    private var pose: ScultaCamera {
        var next = camera
        next.orbit(dx: Float(drag.width), dy: Float(drag.height))
        next.magnify(Float(magnification))
        return next
    }

    var body: some View {
        let frame = ScultaFrame(current.plan, comparing: before?.plan)
        let projection = ScultaProjection(plan: current.plan, frame: frame, camera: pose)
        VStack(spacing: 12) {
            ScultaViewport(comparing: before != nil) {
                if unavailable {
                    Label("3D preview unavailable", systemImage: "cube.transparent")
                } else {
                    ScultaSurface(scene: projection, before: before?.plan, unavailable: $unavailable)
                        .allowsHitTesting(false)
                }
            }
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0).updating($drag) { value, state, _ in state = value.translation }
                .onChanged { _ in
                    motion = nil
                    focused = true
                }
                .onEnded { camera.orbit(dx: Float($0.translation.width), dy: Float($0.translation.height)) })
            .simultaneousGesture(MagnifyGesture().updating($magnification) { value, state, _ in state = value.magnification }
                .onEnded { camera.magnify(Float($0.magnification)) })
            .focusable()
            .focused($focused)
            .onKeyPress(phases: [.down, .repeat, .up], action: key)
            .onModifierKeysChanged(mask: .option) { _, keys in
                if motion?.held == true && !keys.contains(.option) { motion = nil }
            }
            .onChange(of: focused) { if !focused { motion = nil } }
            .onChange(of: activity) { if !activity { motion = nil } }
            .onAppear { focused = true }
            .onDisappear { motion = nil }
            .task(id: motion) { if let motion { await turn(motion) } }
            ScultaControls(camera: $camera) { direction in
                focused = true
                motion = direction.map { Motion(direction: $0, held: false) }
            }
        }
    }

    private func key(_ event: KeyPress) -> KeyPress.Result {
        Self.handleOrbitKey(event.key, phase: event.phase, modifiers: event.modifiers, motion: &motion)
    }

    static func handleOrbitKey(
        _ key: KeyEquivalent, phase: KeyPress.Phases, modifiers: EventModifiers, motion: inout Motion?
    ) -> KeyPress.Result {
        let direction: SIMD2<Float>
        switch key {
        case .leftArrow: direction = [-1, 0]
        case .rightArrow: direction = [1, 0]
        case .upArrow: direction = [0, 1]
        case .downArrow: direction = [0, -1]
        default: return .ignored
        }
        if phase == .up {
            guard motion?.held == true, motion?.direction == direction else { return .ignored }
            motion = nil
        } else if modifiers.contains(.option) {
            if phase == .down { motion = Motion(direction: direction, held: true) }
        } else {
            if motion?.held == true { motion = nil }
            return .ignored
        }
        return .handled
    }

    private func turn(_ input: Motion) async {
        var previous = input.start
        while !Task.isCancelled && motion == input {
            let now = ContinuousClock.now
            let stop = input.start + .milliseconds(160)
            let end = input.held ? now : min(now, stop)
            let seconds = min((end - previous) / .seconds(1), 0.05)
            let delta = input.direction * Float(seconds * 140)
            camera.orbit(dx: delta.x, dy: delta.y)
            if !input.held && now >= stop {
                motion = nil
                return
            }
            previous = end
            do { try await Task.sleep(for: .milliseconds(8)) } catch { return }
        }
    }
}

struct ScultaControls: View {
    @Binding var camera: ScultaCamera
    let turn: (SIMD2<Float>?) -> Void

    var body: some View {
        HStack(spacing: 10) {
            Button("Rotate left", systemImage: "arrow.left") { turn([-1, 0]) }
                .help("Rotate left")
            Button("Rotate right", systemImage: "arrow.right") { turn([1, 0]) }
                .help("Rotate right")
            Button("Tilt up", systemImage: "arrow.up") { turn([0, 1]) }
                .help("Tilt up")
            Button("Tilt down", systemImage: "arrow.down") { turn([0, -1]) }
                .help("Tilt down")
            Divider().frame(height: 16)
            Button("Zoom out", systemImage: "minus.magnifyingglass") { turn(nil); camera.magnify(0.8) }
                .help("Zoom out")
            Button("Zoom in", systemImage: "plus.magnifyingglass") { turn(nil); camera.magnify(1.25) }
                .help("Zoom in")
            Button("Reset camera", systemImage: "arrow.counterclockwise") {
                turn(nil)
                camera = ScultaCamera()
            }
            .keyboardShortcut("0", modifiers: [.option]).help("Reset camera")
        }
        .labelStyle(.iconOnly)
    }
}

struct ScultaViewport<Content: View>: View {
    let comparing: Bool
    @ViewBuilder let content: () -> Content

    var body: some View {
        panels.foregroundStyle(.quaternary.opacity(0.65))
            .overlay { content().mask { panels } }
            .overlay {
                HStack(spacing: 10) {
                    if comparing { label("Before") }
                    label(comparing ? "After" : "Model")
                }
                .allowsHitTesting(false)
            }
    }

    private var panels: some View {
        HStack(spacing: 10) {
            if comparing { RoundedRectangle(cornerRadius: 16) }
            RoundedRectangle(cornerRadius: 16)
        }
    }

    private func label(_ name: LocalizedStringKey) -> some View {
        Text(name).font(.caption.weight(.medium))
            .padding(.horizontal, 8).padding(.vertical, 4)
            .background(.regularMaterial, in: Capsule())
            .padding(10)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }
}
