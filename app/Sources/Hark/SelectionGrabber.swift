import AppKit
import ApplicationServices
import Carbon.HIToolbox

/// A grabbed selection plus where it came from.
struct GrabbedSelection {
    let text: String
    let source: SelectionSource
}

/// Where a selection came from. The daemon uses the app as a prior on which
/// line breaks are structural (Notes: every break is; Preview: they're wraps).
/// Hark's own phrases (voice previews) carry none.
struct SelectionSource {
    enum Via: String { case ax, clipboard }
    let bundleID: String?   // nil when the app can't be identified, or is Hark
    let via: Via
}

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
    static func grab(completion: @escaping (GrabbedSelection?) -> Void) {
        dispatchPrecondition(condition: .onQueue(.main))
        guard !isGrabbing else {
            completion(nil)
            return
        }
        if let selection = grabViaAX() {
            NSLog("Hark: grab via AX ok (%d chars, %@)",
                  selection.text.count, selection.source.bundleID ?? "unknown app")
            completion(selection)
            return
        }
        NSLog("Hark: AX grab empty — trying clipboard fallback")
        // ⌘C goes to the active app, so that's the source. Read it before
        // the synthetic copy, while it's certainly still the one in front.
        let source = SelectionSource(
            bundleID: bundleID(of: NSWorkspace.shared.frontmostApplication), via: .clipboard)
        isGrabbing = true
        grabViaClipboard { text in
            isGrabbing = false
            if let text {
                NSLog("Hark: grab via clipboard ok (%d chars, %@)",
                      text.count, source.bundleID ?? "unknown app")
            } else {
                NSLog("Hark: clipboard fallback empty — nothing to speak")
            }
            completion(text.map { GrabbedSelection(text: $0, source: source) })
        }
    }

    // MARK: - Accessibility

    private static func grabViaAX() -> GrabbedSelection? {
        let system = AXUIElementCreateSystemWide()
        // Don't let a hung frontmost app block us for the ~6 s default.
        // NB: a timeout on the system-wide element is process-GLOBAL, so
        // restore the default (0) before returning.
        AXUIElementSetMessagingTimeout(system, 0.5)
        defer { AXUIElementSetMessagingTimeout(system, 0) }
        var focusedRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            system, kAXFocusedUIElementAttribute as CFString, &focusedRef) == .success,
            let focusedRef,
            CFGetTypeID(focusedRef) == AXUIElementGetTypeID()
        else { return nil }
        let element = focusedRef as! AXUIElement
        AXUIElementSetMessagingTimeout(element, 0.5)

        var selectedRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            element, kAXSelectedTextAttribute as CFString, &selectedRef) == .success,
            let text = selectedRef as? String, !text.isEmpty
        else { return nil }
        // Web editors that draw their own text (Google Slides, Docs) keep
        // focus on a hidden input whose AX "selection" is a placeholder —
        // spaces or zero-width characters. Accepting it would skip the ⌘C
        // fallback, which is the path that actually works there.
        guard hasSpeakableContent(text) else {
            NSLog("Hark: AX selection has nothing speakable (%d scalars) — ignoring",
                  text.unicodeScalars.count)
            return nil
        }
        // Local lookup — no message to the target app.
        var pid: pid_t = 0
        let bundleID = AXUIElementGetPid(element, &pid) == .success ? owningAppBundleID(pid: pid) : nil
        return GrabbedSelection(text: text, source: SelectionSource(bundleID: bundleID, via: .ax))
    }

    /// True when `text` has at least one letter or digit to say.
    private static func hasSpeakableContent(_ text: String) -> Bool {
        text.unicodeScalars.contains { CharacterSet.alphanumerics.contains($0) }
    }

    // MARK: - Source app

    /// Bundle id of the app the user sees for `pid`. The focused element can
    /// belong to a helper whose own id means nothing to the daemon.
    private static func owningAppBundleID(pid: pid_t) -> String? {
        guard pid != ProcessInfo.processInfo.processIdentifier else { return nil }
        let app = NSRunningApplication(processIdentifier: pid)
        // Regular apps are themselves, even when shipped inside another
        // (Xcode's Simulator).
        if let app, app.activationPolicy == .regular { return app.bundleIdentifier }
        // Helpers — Chromium/Electron renderers (not registered apps at all),
        // app extensions, an app's XPC services — belong to the outermost
        // .app around them. A system service with none (WebKit's WebContent)
        // serves the focused app, which is frontmost.
        let path = app?.bundleURL?.path ?? executablePath(pid: pid)
        let parts = path.map { ($0 as NSString).pathComponents } ?? []
        if let outer = parts.firstIndex(where: { $0.hasSuffix(".app") }) {
            let owner = URL(fileURLWithPath: NSString.path(withComponents: Array(parts[...outer])))
            return Bundle(url: owner)?.bundleIdentifier
        }
        return bundleID(of: NSWorkspace.shared.frontmostApplication)
    }

    private static func executablePath(pid: pid_t) -> String? {
        var buffer = [CChar](repeating: 0, count: 4 * Int(MAXPATHLEN))  // PROC_PIDPATHINFO_MAXSIZE
        guard proc_pidpath(pid, &buffer, UInt32(buffer.count)) > 0 else { return nil }
        return String(cString: buffer)
    }

    /// Hark's own windows (the onboarding "Try it" paragraph) get no prior.
    private static func bundleID(of app: NSRunningApplication?) -> String? {
        guard let app, app.processIdentifier != ProcessInfo.processInfo.processIdentifier
        else { return nil }
        return app.bundleIdentifier
    }

    // MARK: - Clipboard fallback

    private static func grabViaClipboard(completion: @escaping (String?) -> Void) {
        let pb = NSPasteboard.general
        let savedItems = snapshot(pb)
        let baseline = pb.changeCount

        postCmdC()

        // Poll for the pasteboard to change, up to ~600 ms. Web apps run
        // their own copy handlers (Google Slides/Docs), which can be slow.
        let deadline = DispatchTime.now() + .milliseconds(600)
        pollPasteboard(pb, baseline: baseline, deadline: deadline) { changed in
            if changed {
                let text = plainText(from: pb)
                restore(pb, items: savedItems)
                completion(text.flatMap { hasSpeakableContent($0) ? $0 : nil })
            } else {
                // Timed out: the pasteboard is untouched — nothing to
                // restore. If the target app services the ⌘C late, the
                // selection lands on the clipboard; we accept that rare
                // outcome rather than run a deferred "restore watchdog",
                // which cannot tell a late copy from the user's own next
                // copy and would destroy fresh clipboard content.
                completion(nil)
            }
        }
    }

    /// Plain text from whatever the copy produced. Some web apps' copy
    /// handlers put only rich text on the pasteboard, so fall back to
    /// flattening RTF or HTML when there's no plain-string flavor.
    private static func plainText(from pb: NSPasteboard) -> String? {
        if let s = pb.string(forType: .string), !s.isEmpty { return s }
        if let data = pb.data(forType: .rtf),
           let attr = NSAttributedString(rtf: data, documentAttributes: nil) {
            return attr.string
        }
        if let data = pb.data(forType: .html),
           let attr = NSAttributedString(html: data, documentAttributes: nil) {
            return attr.string
        }
        return nil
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
        guard let source = CGEventSource(stateID: .combinedSessionState) else {
            NSLog("Hark: no CGEventSource — clipboard fallback unavailable")
            return
        }
        // The hotkey (e.g. ⌥⎋) is almost always still physically held when
        // this fires, so the hardware modifier state includes Option/Control.
        // A synthetic ⌘C would combine with it into ⌥⌘C etc. — NOT Copy —
        // and the clipboard would never update. Release the held modifier
        // keys first so the OS sees a clean ⌘C.
        let modifiers: [CGKeyCode] = [
            CGKeyCode(kVK_Option), CGKeyCode(kVK_RightOption),
            CGKeyCode(kVK_Control), CGKeyCode(kVK_RightControl),
            CGKeyCode(kVK_Shift), CGKeyCode(kVK_RightShift),
            CGKeyCode(kVK_Command), CGKeyCode(kVK_RightCommand),
        ]
        for key in modifiers {
            let up = CGEvent(keyboardEventSource: source, virtualKey: key, keyDown: false)
            up?.flags = []
            up?.post(tap: .cghidEventTap)
        }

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

    /// Flavors worth materializing for restore. Reading data(forType:)
    /// synchronously resolves lazily-promised flavors via the source app —
    /// exotic promise types (Excel ranges, Photoshop layers) can hang for
    /// seconds, so we bound the snapshot to common types and accept losing
    /// app-private flavors in the rare clipboard-fallback path.
    private static let snapshotTypes: [NSPasteboard.PasteboardType] = [
        .string, .rtf, .rtfd, .html, .URL, .fileURL, .png, .tiff, .pdf, .tabularText,
    ]

    /// Ordered snapshot: pasteboard flavor order is fidelity order.
    private static func snapshot(_ pb: NSPasteboard) -> [[(NSPasteboard.PasteboardType, Data)]] {
        (pb.pasteboardItems ?? []).map { item in
            item.types.compactMap { type in
                guard snapshotTypes.contains(type) else { return nil }
                return item.data(forType: type).map { (type, $0) }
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
