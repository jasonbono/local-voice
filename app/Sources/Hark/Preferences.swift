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

/// Playback speeds offered in the menu and stepped through by the HUD's
/// −/+ buttons. Fine steps around 1× where small changes are audible,
/// coarser above. Edit this list to change the choices everywhere.
enum PlaybackSpeed {
    static let steps: [Float] = [0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]

    /// "1×", "1.1×", "1.75×" — no rounding, no trailing zeros.
    static func label(_ rate: Float) -> String {
        String(format: "%g×", rate)
    }

    /// The next step above (delta > 0) or below (delta < 0) `rate`, clamped
    /// to the ends of the list. Works for rates between steps too.
    static func step(from rate: Float, by delta: Int) -> Float {
        if delta > 0 {
            return steps.first { $0 > rate + 0.01 } ?? steps.last!
        } else {
            return steps.last { $0 < rate - 0.01 } ?? steps.first!
        }
    }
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
            let id = d.string(forKey: "hotkeyId") ?? HotkeyChoice.rightOptionCommand.id
            return HotkeyChoice.all.first { $0.id == id } ?? .rightOptionCommand
        }
        set { d.set(newValue.id, forKey: "hotkeyId") }
    }

    /// Where the user dragged the HUD (window origin, screen coordinates).
    /// nil means the default bottom-center spot.
    static var hudOrigin: CGPoint? {
        get {
            guard let xy = d.array(forKey: "hudOrigin") as? [Double], xy.count == 2 else { return nil }
            return CGPoint(x: xy[0], y: xy[1])
        }
        set {
            if let p = newValue {
                d.set([Double(p.x), Double(p.y)], forKey: "hudOrigin")
            } else {
                d.removeObject(forKey: "hudOrigin")
            }
        }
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

    /// Whether Start at Login has been turned on by default (done once).
    static var didDefaultLoginItem: Bool {
        get { d.bool(forKey: "didDefaultLoginItem") }
        set { d.set(newValue, forKey: "didDefaultLoginItem") }
    }
}
