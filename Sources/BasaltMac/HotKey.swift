import AppKit
import BasaltAppCore
import Carbon.HIToolbox

@MainActor
final class HotKey {
    static let signature = OSType(0x4253_4C54)
    static let identifier: UInt32 = 1

    private var hotKey: EventHotKeyRef?
    private var handler: EventHandlerRef?
    private let action: @MainActor () -> Void

    convenience init(binding: HotKeyBinding, action: @escaping @MainActor () -> Void) {
        self.init(
            keyCode: Int(binding.keyCode),
            modifiers: Self.carbonModifiers(from: binding.modifiers),
            action: action
        )
    }

    static func carbonModifiers(from modifiers: HotKeyModifiers) -> Int {
        var flags = 0
        if modifiers.contains(.command) { flags |= cmdKey }
        if modifiers.contains(.option) { flags |= optionKey }
        if modifiers.contains(.control) { flags |= controlKey }
        if modifiers.contains(.shift) { flags |= shiftKey }
        return flags
    }

    init(keyCode: Int = kVK_Space, modifiers: Int = optionKey, action: @escaping @MainActor () -> Void) {
        self.action = action
        var type = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        let context = Unmanaged.passUnretained(self).toOpaque()
        InstallEventHandler(GetApplicationEventTarget(), { _, event, context in
            guard let event, let context else { return OSStatus(eventNotHandledErr) }
            var incoming = EventHotKeyID()
            let status = GetEventParameter(
                event,
                EventParamName(kEventParamDirectObject),
                EventParamType(typeEventHotKeyID),
                nil,
                MemoryLayout<EventHotKeyID>.size,
                nil,
                &incoming
            )
            guard status == noErr, incoming.signature == HotKey.signature, incoming.id == HotKey.identifier else {
                return OSStatus(eventNotHandledErr)
            }
            let hotKey = Unmanaged<HotKey>.fromOpaque(context).takeUnretainedValue()
            MainActor.assumeIsolated { hotKey.action() }
            return noErr
        }, 1, &type, context, &handler)
        RegisterEventHotKey(
            UInt32(keyCode), UInt32(modifiers),
            EventHotKeyID(signature: Self.signature, id: Self.identifier),
            GetApplicationEventTarget(), 0, &hotKey
        )
    }

    isolated deinit {
        unregister()
    }

    func unregister() {
        if let hotKey { UnregisterEventHotKey(hotKey) }
        if let handler { RemoveEventHandler(handler) }
        (hotKey, handler) = (nil, nil)
    }
}
