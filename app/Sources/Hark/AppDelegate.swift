import AppKit

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var daemon: DaemonManager!
    private var speech: SpeechController!
    private var statusBar: StatusBarController!
    private var hotkeys: HotkeyManager!
    private var onboarding: OnboardingWindowController!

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

        daemon.start()

        if !Prefs.hasCompletedOnboarding || !SelectionGrabber.isTrusted {
            onboarding.show()
            Prefs.hasCompletedOnboarding = true
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        speech.stop()
        daemon.stop()
    }
}
