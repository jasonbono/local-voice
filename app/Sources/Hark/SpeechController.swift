import AppKit
import Combine

/// Observable state the HUD renders.
final class SpeechModel: ObservableObject {
    enum Phase: Equatable {
        case hidden
        case connecting      // grabbed text, waiting for first audio
        case speaking
        case paused
        case toast(String)   // transient message ("No text selected")
    }

    @Published var phase: Phase = .hidden
    @Published var sentence: String = ""
    @Published var progress: Double = 0
    @Published var elapsed: String = "0:00"
    @Published var duration: String = "0:00"
    @Published var rate: Float = Prefs.playbackRate
    @Published var voiceName: String = ""
}

/// Orchestrates: hotkey → selection → daemon stream → audio → HUD.
/// Main-thread only.
final class SpeechController {
    let model = SpeechModel()

    private var client: SpeechClient?
    private let player = AudioPlayer()
    private let daemon: DaemonManager
    private let hud: HUDPanelController

    private var chunks: [SpeechChunk] = []
    /// Start offset in master samples for each chunk, filled as audio arrives.
    private var chunkOffsets: [Int64] = []
    private var pendingChunkIndex: Int?
    private var streamEnded = false
    private var progressTimer: Timer?
    private var toastWorkItem: DispatchWorkItem?
    /// Utterance queued while the engine is still warming up.
    private var queued: (text: String, source: SelectionSource?)?

    var onSpeakingChanged: ((Bool) -> Void)?

    init(daemon: DaemonManager) {
        self.daemon = daemon
        self.hud = HUDPanelController(model: model)
        wireHUD()
    }

    // MARK: - Entry points

    /// Hotkey behavior: idle → speak selection; active → stop.
    func toggle() {
        switch model.phase {
        case .speaking, .paused, .connecting:
            stop()
        default:
            speakSelection()
        }
    }

    func speakSelection() {
        SelectionGrabber.grab { [weak self] selection in
            guard let self else { return }
            guard let selection,
                  !selection.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                self.showToast(SelectionGrabber.isTrusted
                    ? "No text selected"
                    : "Grant Accessibility access in Setup Guide")
                return
            }
            self.speak(text: selection.text, source: selection.source)
        }
    }

    /// `source` is where the text came from; nil for Hark's own phrases.
    func speak(text: String, source: SelectionSource?) {
        stopInternals()
        model.voiceName = Voices.displayName(for: Prefs.voiceId)
        model.sentence = ""
        model.progress = 0
        model.elapsed = "0:00"
        model.duration = "0:00"
        model.phase = .connecting
        hud.show()
        onSpeakingChanged?(true)

        switch daemon.status {
        case .ready:
            startStream(text: text, source: source)
        case .failed(let message):
            queued = nil
            showToast(message)
            onSpeakingChanged?(false)
        case .notInstalled:
            queued = nil
            showToast("Voice engine not installed — see Setup Guide")
            onSpeakingChanged?(false)
        default:
            queued = (text, source)
            model.sentence = "Warming up the voice engine…"
        }
    }

    /// Called by AppDelegate on daemon status transitions.
    func daemonStatusChanged(_ status: DaemonManager.Status) {
        switch status {
        case .ready:
            if let utterance = queued {
                queued = nil
                startStream(text: utterance.text, source: utterance.source)
            }
        case .failed(let message):
            if queued != nil || model.phase == .connecting {
                stopInternals()
                showToast(message)
                onSpeakingChanged?(false)
            }
        case .notInstalled:
            if queued != nil || model.phase == .connecting {
                stopInternals()
                showToast("Voice engine not installed — see Setup Guide")
                onSpeakingChanged?(false)
            }
        default:
            break
        }
    }

    func previewVoice(_ voiceId: String) {
        Prefs.voiceId = voiceId
        speak(text: Voices.previewLine(for: voiceId), source: nil)
    }

    func stop() {
        stopInternals()
        model.phase = .hidden
        hud.hide()
        onSpeakingChanged?(false)
    }

    func resetHUDPosition() { hud.resetPosition() }

    // MARK: - Transport controls (HUD)

    func togglePause() {
        switch model.phase {
        case .speaking:
            player.pause()
            model.phase = .paused
        case .paused:
            player.resume()
            model.phase = .speaking
        default:
            break
        }
    }

    func setRate(_ rate: Float) {
        player.rate = rate
        Prefs.playbackRate = rate
        model.rate = rate
    }

    /// One step faster (+1) or slower (−1) through `PlaybackSpeed.steps`.
    func stepRate(by delta: Int) {
        setRate(PlaybackSpeed.step(from: model.rate, by: delta))
    }

    func previousSentence() { jump(by: -1) }
    func nextSentence() { jump(by: +1) }

    private func jump(by delta: Int) {
        guard !chunkOffsets.isEmpty else { return }
        let pos = player.position
        var current = currentChunkIndex(at: pos)
        // "Previous" within the first second of a sentence goes to the one before.
        if delta < 0, current > 0, pos - chunkOffsets[current] < Int64(AudioPlayer.sampleRate) {
            current -= 1
        } else if delta > 0 {
            current = min(current + 1, chunkOffsets.count - 1)
        }
        player.seek(to: chunkOffsets[max(current, 0)])
        updateProgress()
    }

    // MARK: - Streaming

    private func startStream(text: String, source: SelectionSource?) {
        let c = SpeechClient()
        client = c

        c.onStart = { [weak self] chunks in
            guard let self else { return }
            self.chunks = chunks
            self.chunkOffsets = []
            self.streamEnded = false
            self.player.begin()
            self.player.rate = self.model.rate
            self.startProgressTimer()
        }
        c.onChunkStart = { [weak self] index in
            self?.pendingChunkIndex = index
        }
        c.onAudio = { [weak self] data in
            guard let self else { return }
            if let idx = self.pendingChunkIndex {
                while self.chunkOffsets.count <= idx {
                    self.chunkOffsets.append(self.player.totalSamples)
                }
                self.pendingChunkIndex = nil
            }
            self.player.append(data)
            if self.model.phase == .connecting {
                self.model.phase = .speaking
            }
        }
        c.onEnd = { [weak self] in
            self?.streamEnded = true
        }
        c.onError = { [weak self] message in
            guard let self else { return }
            self.daemon.checkNow() // the daemon may have died mid-stream
            // Synthesis runs ~10× faster than playback, so an error at
            // chunk N usually arrives while the playhead is far behind.
            // Keep playing what we already have; just stop expecting more.
            if self.player.totalSamples > 0,
               self.model.phase == .speaking || self.model.phase == .paused {
                self.streamEnded = true
                self.client?.cancelAndDetach()
                self.client = nil
                return
            }
            self.stopInternals()
            self.showToast(message)
            self.onSpeakingChanged?(false)
        }

        c.start(text: text, voice: Prefs.voiceId, source: source, baseURL: daemon.baseURL)
    }

    private func wireHUD() {
        hud.onPlayPause = { [weak self] in self?.togglePause() }
        hud.onStop = { [weak self] in self?.stop() }
        hud.onPrevious = { [weak self] in self?.previousSentence() }
        hud.onNext = { [weak self] in self?.nextSentence() }
        hud.onStepRate = { [weak self] delta in self?.stepRate(by: delta) }
        hud.onResetRate = { [weak self] in self?.setRate(1.0) }
    }

    // MARK: - Progress

    private func startProgressTimer() {
        progressTimer?.invalidate()
        // .common mode so the HUD keeps updating while a menu is open.
        let timer = Timer(timeInterval: 0.05, repeats: true) { [weak self] _ in
            self?.updateProgress()
        }
        RunLoop.main.add(timer, forMode: .common)
        progressTimer = timer
    }

    private func updateProgress() {
        let pos = player.position
        let total = player.totalSamples
        guard total > 0 else { return }

        model.progress = Double(pos) / Double(total)
        model.elapsed = Self.timestamp(samples: pos)
        model.duration = Self.timestamp(samples: total) + (streamEnded ? "" : "+")

        let idx = currentChunkIndex(at: pos)
        if idx >= 0, idx < chunks.count, model.sentence != chunks[idx].text {
            model.sentence = chunks[idx].text
        }

        if streamEnded, pos >= total, model.phase == .speaking {
            finishGracefully()
        }
    }

    private func currentChunkIndex(at position: Int64) -> Int {
        var idx = 0
        for (i, offset) in chunkOffsets.enumerated() where offset <= position {
            idx = i
        }
        return idx
    }

    private var finishPending = false

    private func finishGracefully() {
        guard !finishPending else { return }
        finishPending = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { [weak self] in
            guard let self else { return }
            self.finishPending = false
            // Re-check: a pause or seek during the grace window wins.
            guard self.streamEnded,
                  self.model.phase == .speaking,
                  self.player.position >= self.player.totalSamples
            else { return }
            self.stop()
        }
    }

    private func stopInternals() {
        queued = nil
        client?.cancelAndDetach()
        client = nil
        player.stop()
        progressTimer?.invalidate()
        progressTimer = nil
        chunks = []
        chunkOffsets = []
        pendingChunkIndex = nil
        streamEnded = false
        finishPending = false
    }

    private func showToast(_ message: String) {
        toastWorkItem?.cancel()
        model.phase = .toast(message)
        hud.show()
        let work = DispatchWorkItem { [weak self] in
            guard let self, case .toast = self.model.phase else { return }
            self.model.phase = .hidden
            self.hud.hide()
        }
        toastWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.8, execute: work)
    }

    private static func timestamp(samples: Int64) -> String {
        let seconds = Int(Double(samples) / AudioPlayer.sampleRate)
        return String(format: "%d:%02d", seconds / 60, seconds % 60)
    }
}
