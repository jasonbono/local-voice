import AppKit
import ServiceManagement

/// Menubar item: status, voices, speed, hotkey, login item, quit.
final class StatusBarController: NSObject, NSMenuDelegate {
    private let statusItem: NSStatusItem
    private let speech: SpeechController
    private let daemon: DaemonManager
    /// Returns whether the new hotkey actually registered.
    private let onHotkeyChange: (HotkeyChoice) -> Bool
    private let onShowSetup: () -> Void

    init(
        speech: SpeechController,
        daemon: DaemonManager,
        onHotkeyChange: @escaping (HotkeyChoice) -> Bool,
        onShowSetup: @escaping () -> Void
    ) {
        self.speech = speech
        self.daemon = daemon
        self.onHotkeyChange = onHotkeyChange
        self.onShowSetup = onShowSetup
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        super.init()

        setIcon(speaking: false)
        let menu = NSMenu()
        menu.autoenablesItems = false // we manage isEnabled by hand
        menu.delegate = self
        statusItem.menu = menu
    }

    func setIcon(speaking: Bool) {
        guard let button = statusItem.button else { return }
        let name = speaking ? "waveform.circle.fill" : "waveform"
        let image = NSImage(systemSymbolName: name, accessibilityDescription: "Hark")
        image?.isTemplate = true
        button.image = image
    }

    // MARK: - Menu building (rebuilt each open so state is always fresh)

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()

        let status = NSMenuItem(title: statusLine, action: nil, keyEquivalent: "")
        status.isEnabled = false
        menu.addItem(status)
        menu.addItem(.separator())

        let speak = NSMenuItem(
            title: "Speak Selection", action: #selector(speakSelection), keyEquivalent: "")
        speak.target = self
        menu.addItem(speak)

        let stopItem = NSMenuItem(title: "Stop Speaking", action: #selector(stopSpeaking), keyEquivalent: "")
        stopItem.target = self
        stopItem.isEnabled = speech.model.phase != .hidden
        menu.addItem(stopItem)
        menu.addItem(.separator())

        // Voices
        let voicesItem = NSMenuItem(title: "Voice", action: nil, keyEquivalent: "")
        let voicesMenu = NSMenu()
        for voice in Voices.all {
            let item = NSMenuItem(
                title: "\(voice.flag) \(voice.name) — \(voice.blurb)",
                action: #selector(pickVoice(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = voice.id
            item.state = voice.id == Prefs.voiceId ? .on : .off
            voicesMenu.addItem(item)
        }
        voicesItem.submenu = voicesMenu
        menu.addItem(voicesItem)

        // Speed
        let speedItem = NSMenuItem(title: "Speed", action: nil, keyEquivalent: "")
        let speedMenu = NSMenu()
        for rate in PlaybackSpeed.steps {
            let item = NSMenuItem(
                title: PlaybackSpeed.label(rate), action: #selector(pickSpeed(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = NSNumber(value: rate)
            item.state = abs(rate - Prefs.playbackRate) < 0.01 ? .on : .off
            speedMenu.addItem(item)
        }
        speedItem.submenu = speedMenu
        menu.addItem(speedItem)

        // Hotkey
        let hotkeyItem = NSMenuItem(title: "Hotkey", action: nil, keyEquivalent: "")
        let hotkeyMenu = NSMenu()
        for choice in HotkeyChoice.all {
            let item = NSMenuItem(title: choice.label, action: #selector(pickHotkey(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = choice.id
            item.state = choice.id == Prefs.hotkey.id ? .on : .off
            hotkeyMenu.addItem(item)
        }
        hotkeyItem.submenu = hotkeyMenu
        menu.addItem(hotkeyItem)

        let resetHUD = NSMenuItem(
            title: "Reset Window Position", action: #selector(resetHUDPosition), keyEquivalent: "")
        resetHUD.target = self
        menu.addItem(resetHUD)
        menu.addItem(.separator())

        if case .failed = daemon.status {
            let restart = NSMenuItem(
                title: "Restart Voice Engine", action: #selector(restartEngine), keyEquivalent: "")
            restart.target = self
            menu.addItem(restart)
            menu.addItem(.separator())
        }

        let login = NSMenuItem(
            title: "Start at Login", action: #selector(toggleLogin), keyEquivalent: "")
        login.target = self
        login.state = SMAppService.mainApp.status == .enabled ? .on : .off
        menu.addItem(login)

        let setup = NSMenuItem(title: "Setup Guide…", action: #selector(showSetup), keyEquivalent: "")
        setup.target = self
        menu.addItem(setup)
        menu.addItem(.separator())

        let quit = NSMenuItem(title: "Quit Hark", action: #selector(quit), keyEquivalent: "q")
        quit.target = self
        menu.addItem(quit)
    }

    private var statusLine: String {
        switch daemon.status {
        case .ready:
            return "Ready — \(Voices.displayName(for: Prefs.voiceId)) · press \(Prefs.hotkey.label)"
        case .launching:
            return "Warming up the voice engine…"
        case .searching:
            return "Looking for the voice engine…"
        case .notInstalled:
            return "Voice engine not installed — see Setup Guide"
        case .failed(let msg):
            return "Engine error: \(msg)"
        }
    }

    // MARK: - Actions

    @objc private func speakSelection() { speech.speakSelection() }
    @objc private func stopSpeaking() { speech.stop() }

    @objc private func pickVoice(_ sender: NSMenuItem) {
        guard let id = sender.representedObject as? String else { return }
        speech.previewVoice(id)
    }

    @objc private func pickSpeed(_ sender: NSMenuItem) {
        guard let n = sender.representedObject as? NSNumber else { return }
        speech.setRate(n.floatValue)
    }

    @objc private func pickHotkey(_ sender: NSMenuItem) {
        guard let id = sender.representedObject as? String,
              let choice = HotkeyChoice.all.first(where: { $0.id == id }) else { return }
        // Only persist if registration succeeded — otherwise the old
        // hotkey stays active and selected.
        if onHotkeyChange(choice) {
            Prefs.hotkey = choice
        }
    }

    @objc private func resetHUDPosition() { speech.resetHUDPosition() }

    @objc private func restartEngine() { daemon.restartEngine() }

    @objc private func toggleLogin() {
        do {
            if SMAppService.mainApp.status == .enabled {
                try SMAppService.mainApp.unregister()
            } else {
                try SMAppService.mainApp.register()
            }
        } catch {
            NSLog("Hark: login item toggle failed: \(error)")
        }
    }

    @objc private func showSetup() { onShowSetup() }

    @objc private func quit() { NSApp.terminate(nil) }
}
