import AppKit
import ServiceManagement

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var daemon: DaemonManager!
    private var speech: SpeechController!
    private var statusBar: StatusBarController!
    private var hotkeys: HotkeyManager!
    private var onboarding: OnboardingWindowController!
    private var trustTimer: Timer?

    func applicationDidFinishLaunching(_ notification: Notification) {
        daemon = DaemonManager()
        speech = SpeechController(daemon: daemon)
        onboarding = OnboardingWindowController(daemon: daemon)

        statusBar = StatusBarController(
            speech: speech,
            daemon: daemon,
            onHotkeyChange: { [weak self] choice in self?.hotkeys.register(choice) ?? false },
            onShowSetup: { [weak self] in self?.onboarding.show() })

        speech.onSpeakingChanged = { [weak self] speaking in
            self?.statusBar.setIcon(speaking: speaking)
        }

        daemon.onStatusChange = { [weak self] status in
            guard let self else { return }
            if status == .ready {
                Voices.refresh(from: self.daemon.baseURL)
            }
            self.speech.daemonStatusChanged(status)
        }

        hotkeys = HotkeyManager()
        hotkeys.onPress = { [weak self] in self?.speech.toggle() }
        hotkeys.register(Prefs.hotkey)
        reRegisterHotkeyOnceTrusted()

        daemon.start()
        startAtLoginByDefault()

        if !Prefs.hasCompletedOnboarding || !SelectionGrabber.isTrusted {
            onboarding.show()
            Prefs.hasCompletedOnboarding = true
        }
    }

    /// The modifier-only hotkey's global monitor sees other apps' keys only
    /// if it was added after Accessibility was granted. On first run it's
    /// added before, so add it again as soon as the grant lands; otherwise
    /// the hotkey would stay dead until Hark is relaunched.
    private func reRegisterHotkeyOnceTrusted() {
        guard !SelectionGrabber.isTrusted else { return }
        trustTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] timer in
            guard SelectionGrabber.isTrusted, let self else { return }
            timer.invalidate()
            self.trustTimer = nil
            self.hotkeys.register(Prefs.hotkey)
        }
    }

    /// Turn on Start at Login once, on the first launch from /Applications,
    /// so Hark is still running after a restart. If the user turns it off in
    /// the menu later, it stays off.
    private func startAtLoginByDefault() {
        guard !Prefs.didDefaultLoginItem,
              Bundle.main.bundlePath.hasPrefix("/Applications/") else { return }
        Prefs.didDefaultLoginItem = true
        do {
            try SMAppService.mainApp.register()
        } catch {
            NSLog("Hark: couldn't turn on Start at Login: \(error)")
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        speech.stop()
        daemon.stop()
    }
}
