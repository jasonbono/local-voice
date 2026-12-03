import AppKit
import SwiftUI

/// First-run setup: engine status, Accessibility grant, try-it sample.
final class OnboardingWindowController {
    private var window: NSWindow?
    private let model: OnboardingModel

    init(daemon: DaemonManager) {
        model = OnboardingModel(daemon: daemon)
    }

    func show() {
        model.startPolling()
        if window == nil {
            let win = NSWindow(
                contentRect: NSRect(x: 0, y: 0, width: 480, height: 470),
                styleMask: [.titled, .closable, .fullSizeContentView],
                backing: .buffered, defer: false)
            win.titlebarAppearsTransparent = true
            win.titleVisibility = .hidden
            win.isReleasedWhenClosed = false
            win.contentView = NSHostingView(rootView: OnboardingView(model: model))
            win.center()
            // Stop the 1 Hz status polling when the window closes.
            NotificationCenter.default.addObserver(
                forName: NSWindow.willCloseNotification, object: win, queue: .main
            ) { [weak self] _ in
                self?.model.stopPolling()
            }
            window = win
        }
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }
}

final class OnboardingModel: ObservableObject {
    @Published var accessibilityGranted = SelectionGrabber.isTrusted
    @Published var engineStatus: DaemonManager.Status

    private let daemon: DaemonManager
    private var timer: Timer?

    init(daemon: DaemonManager) {
        self.daemon = daemon
        self.engineStatus = daemon.status
    }

    func startPolling() {
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            guard let self else { return }
            self.accessibilityGranted = SelectionGrabber.isTrusted
            self.engineStatus = self.daemon.status
        }
    }

    func stopPolling() {
        timer?.invalidate()
        timer = nil
    }

    func requestAccessibility() {
        SelectionGrabber.promptForTrust()
        // Also deep-link straight to the right Settings pane.
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }
}

struct OnboardingView: View {
    @ObservedObject var model: OnboardingModel

    var body: some View {
        VStack(alignment: .leading, spacing: 22) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Hark")
                    .font(.system(size: 34, weight: .bold, design: .rounded))
                Text("Select text anywhere. Press \(Prefs.hotkey.label). Listen.")
                    .font(.system(size: 14))
                    .foregroundStyle(.secondary)
            }
            .padding(.top, 16)

            VStack(alignment: .leading, spacing: 14) {
                step(
                    done: model.engineStatus == .ready,
                    busy: model.engineStatus == .launching || model.engineStatus == .searching,
                    title: "Voice engine",
                    detail: engineDetail
                ) { EmptyView() }

                step(
                    done: model.accessibilityGranted,
                    busy: false,
                    title: "Accessibility access",
                    detail: model.accessibilityGranted
                        ? "Granted — Hark can read your selection."
                        : "Needed to read the text you select."
                ) {
                    if !model.accessibilityGranted {
                        Button("Grant Access…") { model.requestAccessibility() }
                            .controlSize(.small)
                    }
                }
            }

            Divider()

            VStack(alignment: .leading, spacing: 8) {
                Text("Try it")
                    .font(.system(size: 13, weight: .semibold))
                Text("Select the paragraph below, then press \(Prefs.hotkey.label).")
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
                Text("The years teach much which the days never know. Life is a train of moods like a string of beads, and as we pass through them they prove to be many-colored lenses which paint the world their own hue.")
                    .font(.system(size: 13, design: .serif))
                    .italic()
                    .textSelection(.enabled)
                    .padding(14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
            }

            Spacer(minLength: 0)

            HStack {
                Text("Runs 100% on this Mac — nothing leaves your machine.")
                    .font(.system(size: 11))
                    .foregroundStyle(.tertiary)
                Spacer()
            }
            .padding(.bottom, 14)
        }
        .padding(.horizontal, 28)
        .frame(width: 480, height: 470)
    }

    private var engineDetail: String {
        switch model.engineStatus {
        case .ready: return "Kokoro is warm — speech starts in about half a second."
        case .launching: return "Loading the neural voice (first run downloads ~350 MB)…"
        case .searching: return "Connecting…"
        case .notInstalled: return "Not found. Run the Hark install command in Terminal again."
        case .failed(let msg): return msg
        }
    }

    @ViewBuilder
    private func step<Trailing: View>(
        done: Bool, busy: Bool, title: String, detail: String,
        @ViewBuilder trailing: () -> Trailing
    ) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Group {
                if done {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundStyle(.green)
                } else if busy {
                    ProgressView().controlSize(.small)
                } else {
                    Image(systemName: "circle.dashed")
                        .foregroundStyle(.secondary)
                }
            }
            .font(.system(size: 18))
            .frame(width: 22)

            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 13, weight: .semibold))
                Text(detail).font(.system(size: 12)).foregroundStyle(.secondary)
            }
            Spacer()
            trailing()
        }
    }
}
