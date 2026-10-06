import AppKit
import Carbon.HIToolbox

/// Registers a single global hotkey. Key combos go through Carbon
/// `RegisterEventHotKey` (no special permissions, battle-tested); the
/// modifier-only chord uses NSEvent flagsChanged monitors.
final class HotkeyManager {
    var onPress: (() -> Void)?

    private var hotKeyRef: EventHotKeyRef?
    private var eventHandler: EventHandlerRef?
    private var globalFlagsMonitor: Any?
    private var localFlagsMonitor: Any?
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
        switch choice.trigger {
        case let .keyCombo(keyCode, carbonModifiers):
            let hkID = EventHotKeyID(signature: signature, id: 1)
            let status = RegisterEventHotKey(
                keyCode,
                carbonModifiers,
                hkID,
                GetApplicationEventTarget(),
                0,
                &hotKeyRef)
            return status == noErr
        case .rightOptionThenRightCommand:
            // Global monitor sees other apps' events (needs Accessibility,
            // which selection grabbing already requires); the local one
            // covers the case where Hark itself is frontmost.
            globalFlagsMonitor = NSEvent.addGlobalMonitorForEvents(matching: .flagsChanged) {
                [weak self] event in self?.handleFlagsChanged(event)
            }
            localFlagsMonitor = NSEvent.addLocalMonitorForEvents(matching: .flagsChanged) {
                [weak self] event in
                self?.handleFlagsChanged(event)
                return event
            }
            return globalFlagsMonitor != nil
        }
    }

    // Device-dependent (left/right) modifier bits from IOLLEvent.h.
    private static let leftCommandBit: UInt = 0x08
    private static let rightCommandBit: UInt = 0x10
    private static let leftOptionBit: UInt = 0x20
    private static let rightOptionBit: UInt = 0x40

    /// Fires when right ⌘ goes down while right ⌥ is already held and no
    /// other modifiers are. Plain right ⌘ (e.g. another app's push-to-talk)
    /// and ⌘-then-⌥ are left alone.
    private func handleFlagsChanged(_ event: NSEvent) {
        guard event.keyCode == UInt16(kVK_RightCommand) else { return }
        let raw = event.modifierFlags.rawValue
        guard raw & Self.rightCommandBit != 0,
              raw & Self.rightOptionBit != 0,
              raw & (Self.leftCommandBit | Self.leftOptionBit) == 0,
              event.modifierFlags.isDisjoint(with: [.shift, .control])
        else { return }
        onPress?()
    }

    func unregister() {
        if let ref = hotKeyRef {
            UnregisterEventHotKey(ref)
            hotKeyRef = nil
        }
        if let monitor = globalFlagsMonitor {
            NSEvent.removeMonitor(monitor)
            globalFlagsMonitor = nil
        }
        if let monitor = localFlagsMonitor {
            NSEvent.removeMonitor(monitor)
            localFlagsMonitor = nil
        }
    }

    deinit {
        unregister()
        if let handler = eventHandler {
            RemoveEventHandler(handler)
        }
    }
}
