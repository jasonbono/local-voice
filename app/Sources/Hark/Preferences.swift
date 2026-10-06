import Foundation
import Carbon.HIToolbox

/// A user-selectable global hotkey.
struct HotkeyChoice: Equatable {
    enum Trigger: Equatable {
        /// A regular key plus modifiers, registered via Carbon.
        case keyCombo(keyCode: UInt32, carbonModifiers: UInt32)
        /// Hold right ⌥, then press right ⌘. Modifier-only, so Carbon can't
        /// register it — watched via an NSEvent flagsChanged monitor instead.
        case rightOptionThenRightCommand
    }

    let id: String
    let label: String
    let trigger: Trigger

    static let optionEscape = HotkeyChoice(
        id: "opt-esc", label: "⌥ Escape",
        trigger: .keyCombo(keyCode: UInt32(kVK_Escape), carbonModifiers: UInt32(optionKey)))
    static let ctrlOptionSpace = HotkeyChoice(
        id: "ctrl-opt-space", label: "⌃⌥ Space",
        trigger: .keyCombo(keyCode: UInt32(kVK_Space), carbonModifiers: UInt32(controlKey | optionKey)))
    static let cmdShiftY = HotkeyChoice(
        id: "cmd-shift-y", label: "⌘⇧ Y",
        trigger: .keyCombo(keyCode: UInt32(kVK_ANSI_Y), carbonModifiers: UInt32(cmdKey | shiftKey)))
    static let rightOptionCommand = HotkeyChoice(
        id: "right-opt-cmd", label: "Right ⌥ then Right ⌘",
        trigger: .rightOptionThenRightCommand)

    static let all: [HotkeyChoice] = [.optionEscape, .ctrlOptionSpace, .cmdShiftY, .rightOptionCommand]
}

/// UserDefaults-backed settings.
enum Prefs {
    private static let d = UserDefaults.standard

    static var voiceId: String {
        get { d.string(forKey: "voiceId") ?? "af_heart" }
        set { d.set(newValue, forKey: "voiceId") }
    }

    static var playbackRate: Float {
        get {
            let v = d.float(forKey: "playbackRate")
            return v > 0 ? v : 1.0
        }
        set { d.set(newValue, forKey: "playbackRate") }
    }

    static var hotkey: HotkeyChoice {
        get {
            let id = d.string(forKey: "hotkeyId") ?? HotkeyChoice.optionEscape.id
            return HotkeyChoice.all.first { $0.id == id } ?? .optionEscape
        }
        set { d.set(newValue.id, forKey: "hotkeyId") }
    }

    /// Explicit override for the daemon launch command (path to executable).
    static var daemonCommand: String? {
        get { d.string(forKey: "daemonCommand") }
        set { d.set(newValue, forKey: "daemonCommand") }
    }

    static var daemonPort: Int {
        let v = d.integer(forKey: "daemonPort")
        return v > 0 ? v : 8787
    }

    static var hasCompletedOnboarding: Bool {
        get { d.bool(forKey: "hasCompletedOnboarding") }
        set { d.set(newValue, forKey: "hasCompletedOnboarding") }
    }
}
