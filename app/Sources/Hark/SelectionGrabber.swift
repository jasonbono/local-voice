import AppKit
import ApplicationServices
import Carbon.HIToolbox

/// Grabs the currently selected text from whatever app is frontmost.
///
/// Strategy 1: the Accessibility API (`kAXSelectedTextAttribute` on the
/// focused element). Instant, no side effects. Works in native apps.
///
/// Strategy 2: synthesize ⌘C, read the pasteboard, restore it. Works in
/// Chromium/Electron and other AX holdouts. The user's clipboard is saved
/// and restored, so this is invisible.
///
/// All pasteboard access happens on the main queue (NSPasteboard is not
/// documented thread-safe); the poll loop only sleeps off-main.
enum SelectionGrabber {
    private static var isGrabbing = false

    static var isTrusted: Bool { AXIsProcessTrusted() }

    static func promptForTrust() {
        let opts = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        AXIsProcessTrustedWithOptions(opts)
    }

    /// Completion fires on the main queue with the selection, or nil.
    static func grab(completion: @escaping (String?) -> Void) {
        dispatchPrecondition(condition: .onQueue(.main))
        guard !isGrabbing else {
            completion(nil)
            return
        }
        if let text = grabViaAX(), !text.isEmpty {
            completion(text)
            return
        }
        isGrabbing = true
        grabViaClipboard { text in
            isGrabbing = false
            completion(text)
        }
    }

    // MARK: - Accessibility

    private static func grabViaAX() -> String? {
        let system = AXUIElementCreateSystemWide()
        // Don't let a hung frontmost app block us for the ~6 s default.
        AXUIElementSetMessagingTimeout(system, 0.5)
        var focusedRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            system, kAXFocusedUIElementAttribute as CFString, &focusedRef) == .success,
            let focusedRef,
            CFGetTypeID(focusedRef) == AXUIElementGetTypeID()
        else { return nil }
        let element = focusedRef as! AXUIElement
        AXUIElementSetMessagingTimeout(element, 0.5)

        var selectedRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(
            element, kAXSelectedTextAttribute as CFString, &selectedRef) == .success,
            let text = selectedRef as? String, !text.isEmpty {
            return text
        }
        return nil
    }

    // MARK: - Clipboard fallback

    private static func grabViaClipboard(completion: @escaping (String?) -> Void) {
        let pb = NSPasteboard.general
        let savedItems = snapshot(pb)
        let baseline = pb.changeCount

        postCmdC()

        // Poll for the pasteboard to change, up to ~400 ms.
        let deadline = DispatchTime.now() + .milliseconds(400)
        pollPasteboard(pb, baseline: baseline, deadline: deadline) { changed in
            if changed {
                let text = pb.string(forType: .string)
                restore(pb, items: savedItems)
                completion(text?.isEmpty == false ? text : nil)
            } else {
                // Timed out: the pasteboard is untouched, so there is
                // nothing to restore. But the target app may still service
                // the ⌘C late — if it does, put the user's clipboard back.
                let countAtTimeout = pb.changeCount
                DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(700)) {
                    if pb.changeCount != countAtTimeout {
                        restore(pb, items: savedItems)
                    }
                }
                completion(nil)
            }
        }
    }

    /// Sleeps off-main between checks; reads changeCount on main.
    private static func pollPasteboard(
        _ pb: NSPasteboard, baseline: Int, deadline: DispatchTime,
        completion: @escaping (Bool) -> Void
    ) {
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + .milliseconds(30)) {
            DispatchQueue.main.async {
                if pb.changeCount != baseline {
                    completion(true)
                } else if DispatchTime.now() >= deadline {
                    completion(false)
                } else {
                    pollPasteboard(pb, baseline: baseline, deadline: deadline, completion: completion)
                }
            }
        }
    }

    private static func postCmdC() {
        guard let source = CGEventSource(stateID: .combinedSessionState) else { return }
        let cKey = keyCode(for: "c") ?? CGKeyCode(kVK_ANSI_C)
        let down = CGEvent(keyboardEventSource: source, virtualKey: cKey, keyDown: true)
        let up = CGEvent(keyboardEventSource: source, virtualKey: cKey, keyDown: false)
        down?.flags = .maskCommand
        up?.flags = .maskCommand
        down?.post(tap: .cghidEventTap)
        up?.post(tap: .cghidEventTap)
    }

    /// Finds the key that produces `character` in the CURRENT keyboard
    /// layout — kVK_ANSI_C is only "C" on QWERTY, not Dvorak/Turkish-F.
    private static func keyCode(for character: Character) -> CGKeyCode? {
        guard let sourceRef = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
              let layoutPtr = TISGetInputSourceProperty(sourceRef, kTISPropertyUnicodeKeyLayoutData)
        else { return nil }
        let layoutData = Unmanaged<CFData>.fromOpaque(layoutPtr).takeUnretainedValue() as Data
        return layoutData.withUnsafeBytes { raw -> CGKeyCode? in
            guard let layout = raw.baseAddress?.assumingMemoryBound(to: UCKeyboardLayout.self)
            else { return nil }
            for code: UInt16 in 0..<128 {
                var deadKeys: UInt32 = 0
                var chars = [UniChar](repeating: 0, count: 4)
                var length = 0
                let err = UCKeyTranslate(
                    layout, code, UInt16(kUCKeyActionDown), 0, UInt32(LMGetKbdType()),
                    OptionBits(kUCKeyTranslateNoDeadKeysBit), &deadKeys,
                    chars.count, &length, &chars)
                if err == noErr, length > 0,
                   let scalar = Unicode.Scalar(chars[0]), Character(scalar) == character {
                    return CGKeyCode(code)
                }
            }
            return nil
        }
    }

    /// Ordered snapshot: pasteboard flavor order is fidelity order.
    private static func snapshot(_ pb: NSPasteboard) -> [[(NSPasteboard.PasteboardType, Data)]] {
        (pb.pasteboardItems ?? []).map { item in
            item.types.compactMap { type in
                item.data(forType: type).map { (type, $0) }
            }
        }
    }

    private static func restore(_ pb: NSPasteboard, items: [[(NSPasteboard.PasteboardType, Data)]]) {
        pb.clearContents()
        guard !items.isEmpty else { return }
        let restored: [NSPasteboardItem] = items.map { pairs in
            let item = NSPasteboardItem()
            for (type, data) in pairs {
                item.setData(data, forType: type)
            }
            return item
        }
        pb.writeObjects(restored)
    }
}
