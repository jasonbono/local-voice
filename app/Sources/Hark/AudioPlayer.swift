import AVFoundation

/// Gapless streaming playback of float32 24 kHz mono PCM with
/// pitch-preserving speed control and sentence-level seeking.
///
/// Scheduling is windowed: at most `windowSamples` of audio sits in the
/// player's queue at once, topped up as buffers finish. Seeking therefore
/// never copies the whole remaining document into buffers, and a failed
/// buffer allocation is retried instead of silently skipping audio.
///
/// The player node's clock only runs while real audio is queued. Whenever
/// the queue would run dry (synthesis slower than playback, seek to the
/// live edge) the node is paused — "starved" — so `position` never counts
/// rendered silence. This keeps sentence highlighting and end-of-utterance
/// detection honest.
///
/// All methods must be called on the main queue.
final class AudioPlayer {
    static let sampleRate: Double = 24_000

    /// Max samples in one AVAudioPCMBuffer (~30 s).
    private static let maxSliceFrames = Int(sampleRate) * 30
    /// Max samples queued ahead of the playhead (~60 s).
    private static let windowSamples = Int64(sampleRate) * 60

    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let timePitch = AVAudioUnitTimePitch()
    private let format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: AudioPlayer.sampleRate,
        channels: 1, interleaved: false)!

    /// Every sample received so far, contiguous. ~5.5 MB per minute of audio.
    private var master: [Float] = []
    /// master-index the player's own timeline zero corresponds to.
    private var base: Int64 = 0
    private var lastKnownPosition: Int64 = 0
    private(set) var isPaused = false

    /// First master index not yet handed to the player.
    private var scheduledUpTo = 0
    private var inFlightBuffers = 0
    /// True when the node is stopped/paused because there was nothing left
    /// to play. Cleared by the next append (or a seek that finds audio).
    private var starved = false
    /// Bumped on begin/seek/stop so completions from a previous schedule
    /// generation are ignored.
    private var scheduleGeneration = 0

    var rate: Float {
        get { timePitch.rate }
        set { timePitch.rate = min(max(newValue, 0.5), 3.0) }
    }

    init() {
        engine.attach(player)
        engine.attach(timePitch)
        engine.connect(player, to: timePitch, format: format)
        engine.connect(timePitch, to: engine.mainMixerNode, format: format)
        timePitch.rate = Prefs.playbackRate

        // Output device changed (AirPods connected, headphones unplugged):
        // the engine stops itself. Recover playback at the same position.
        NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main
        ) { [weak self] _ in
            self?.recoverFromConfigurationChange()
        }
    }

    var totalSamples: Int64 { Int64(master.count) }

    /// Current playhead in master-sample coordinates.
    var position: Int64 {
        if !starved,
           let nodeTime = player.lastRenderTime,
           let playerTime = player.playerTime(forNodeTime: nodeTime) {
            lastKnownPosition = min(base + playerTime.sampleTime, totalSamples)
        }
        return lastKnownPosition
    }

    // MARK: - Lifecycle

    func begin() {
        scheduleGeneration += 1
        player.stop()
        engine.stop()
        master.removeAll(keepingCapacity: false)
        base = 0
        lastKnownPosition = 0
        scheduledUpTo = 0
        inFlightBuffers = 0
        isPaused = false
        starved = false
        startEngineIfNeeded()
    }

    func append(_ data: Data) {
        let count = data.count / MemoryLayout<Float>.size
        guard count > 0 else { return }
        data.withUnsafeBytes { raw in
            master.append(contentsOf: raw.bindMemory(to: Float.self).prefix(count))
        }
        topUpScheduling()
        startEngineIfNeeded()
        // Only un-starve when audio actually made it into the queue.
        if inFlightBuffers > 0 {
            if starved {
                starved = false
                if !isPaused { player.play() }
            } else if !player.isPlaying && !isPaused {
                player.play()
            }
        }
    }

    func pause() {
        _ = position // refresh lastKnownPosition while the clock is valid
        isPaused = true
        player.pause()
    }

    func resume() {
        isPaused = false
        // Nothing queued (starved mid-stream, or at the live edge): playing
        // would free-run the clock through silence. Stay starved; the next
        // append will start playback.
        guard !starved else { return }
        startEngineIfNeeded()
        player.play()
    }

    func stop() {
        scheduleGeneration += 1
        inFlightBuffers = 0
        player.stop()
        engine.stop()
        master.removeAll(keepingCapacity: false)
        base = 0
        lastKnownPosition = 0
        scheduledUpTo = 0
        isPaused = false
        starved = false
    }

    /// Jump to an absolute sample position (e.g. a sentence boundary).
    func seek(to sample: Int64) {
        let target = min(max(sample, 0), totalSamples)
        scheduleGeneration += 1
        inFlightBuffers = 0
        player.stop()
        base = target
        lastKnownPosition = target
        scheduledUpTo = Int(target)
        starved = false
        topUpScheduling()
        if scheduledUpTo == Int(target) {
            // Nothing to play yet (seek to the live edge of a stream still
            // synthesizing) — park until the next append.
            starved = true
            return
        }
        if !isPaused {
            startEngineIfNeeded()
            player.play()
        }
    }

    // MARK: - Internals

    private func startEngineIfNeeded() {
        guard !engine.isRunning else { return }
        do {
            try engine.start()
        } catch {
            NSLog("Hark: audio engine failed to start: \(error)")
        }
    }

    /// Keep up to `windowSamples` queued ahead of the playhead.
    private func topUpScheduling() {
        while scheduledUpTo < master.count,
              Int64(scheduledUpTo) - position < Self.windowSamples {
            let upper = min(scheduledUpTo + Self.maxSliceFrames, master.count)
            guard scheduleSlice(range: scheduledUpTo..<upper) else { return }
            scheduledUpTo = upper
        }
    }

    /// Returns false if the buffer couldn't be allocated (retried later —
    /// scheduledUpTo is not advanced, so no audio is ever skipped).
    private func scheduleSlice(range: Range<Int>) -> Bool {
        let count = range.count
        guard count > 0 else { return true }
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))
        else { return false }
        master.withUnsafeBufferPointer { src in
            buffer.floatChannelData![0].update(from: src.baseAddress! + range.lowerBound, count: count)
        }
        buffer.frameLength = AVAudioFrameCount(count)
        inFlightBuffers += 1
        let generation = scheduleGeneration
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            DispatchQueue.main.async {
                self?.bufferPlayedBack(generation: generation)
            }
        }
        return true
    }

    private func bufferPlayedBack(generation: Int) {
        guard generation == scheduleGeneration else { return }
        inFlightBuffers = max(0, inFlightBuffers - 1)
        topUpScheduling()
        if inFlightBuffers == 0 && scheduledUpTo >= master.count {
            // Out of audio (underrun or natural end): freeze the clock so
            // the HUD and sentence tracking stay honest. Set starved even
            // when user-paused, so resume() knows the queue is empty.
            _ = position
            starved = true
            if player.isPlaying { player.pause() }
        }
    }

    private func recoverFromConfigurationChange() {
        let target = position
        let wasPaused = isPaused
        scheduleGeneration += 1
        inFlightBuffers = 0
        player.stop()
        engine.stop()
        guard !master.isEmpty else { return }
        isPaused = wasPaused
        seek(to: target) // reschedules; plays only if not paused; parks if at live edge
    }
}
