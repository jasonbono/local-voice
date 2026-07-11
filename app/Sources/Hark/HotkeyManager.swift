import AppKit
import Carbon.HIToolbox

/// Registers a single global hotkey via Carbon `RegisterEventHotKey`.
/// No special permissions required, works everywhere, battle-tested.
final class HotkeyManager {
    var onPress: (() -> Void)?

    private var hotKeyRef: EventHotKeyRef?
    private var eventHandler: EventHandlerRef?
    private let signature: OSType = 0x48_52_4B_31 // 'HRK1'

    init() {
        var eventType = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed))
        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        InstallEventHandler(
            GetApplicationEventTarget(),
            { _, event, userData -> OSStatus in
                guard let userData, let event else { return noErr }
                var hkID = EventHotKeyID()
                GetEventParameter(
                    event,
                    EventParamName(kEventParamDirectObject),
                    EventParamType(typeEventHotKeyID),
                    nil,
                    MemoryLayout<EventHotKeyID>.size,
                    nil,
                    &hkID)
                let manager = Unmanaged<HotkeyManager>.fromOpaque(userData).takeUnretainedValue()
                if hkID.signature == manager.signature {
                    DispatchQueue.main.async { manager.onPress?() }
                }
                return noErr
            },
            1,
            &eventType,
            selfPtr,
            &eventHandler)
    }

    private var currentChoice: HotkeyChoice?

    /// Registers the hotkey. On failure (e.g. combo claimed by another app)
    /// the previous working hotkey is restored and `false` is returned.
    @discardableResult
    func register(_ choice: HotkeyChoice) -> Bool {
        let previous = currentChoice
        unregister()
        if attach(choice) {
            currentChoice = choice
            return true
        }
        NSLog("Hark: RegisterEventHotKey failed for \(choice.label)")
        if let previous, attach(previous) {
            currentChoice = previous
        }
        return false
    }

    private func attach(_ choice: HotkeyChoice) -> Bool {
        let hkID = EventHotKeyID(signature: signature, id: 1)
        let status = RegisterEventHotKey(
            choice.keyCode,
            choice.carbonModifiers,
            hkID,
            GetApplicationEventTarget(),
            0,
            &hotKeyRef)
        return status == noErr
    }

    func unregister() {
        if let ref = hotKeyRef {
            UnregisterEventHotKey(ref)
            hotKeyRef = nil
        }
    }

    deinit {
        unregister()
        if let handler = eventHandler {
            RemoveEventHandler(handler)
        }
    }
}
