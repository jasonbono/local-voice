import AVFoundation

/// Gapless streaming playback of float32 24 kHz mono PCM with
/// pitch-preserving speed control and sentence-level seeking.
///
/// All methods must be called on the main queue.
final class AudioPlayer {
    static let sampleRate: Double = 24_000

    /// Cap the size of a single scheduled buffer (~30 s of audio) so a
    /// seek near the start of a long document doesn't allocate one giant
    /// AVAudioPCMBuffer for the entire remaining tail.
    private static let maxSliceFrames = Int(sampleRate) * 30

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

    /// Buffers in flight; used to detect underrun (synthesis slower than
    /// playback). When the queue drains before the stream ends we pause the
    /// node so its clock — and therefore `position` — stops advancing
    /// through silence, then resume on the next append.
    private var inFlightBuffers = 0
    private var starved = false
    /// Bumped on begin/seek/stop so completion handlers from a previous
    /// schedule generation can't be mistaken for real underrun.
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

        // Output device changed (AirPods connected, headphones unplugged,
        // sample rate switched): the engine stops itself. Recover playback
        // at the same position.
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
        resetState()
        startEngineIfNeeded()
    }

    func append(_ data: Data) {
        let count = data.count / MemoryLayout<Float>.size
        guard count > 0 else { return }
        let start = master.count
        data.withUnsafeBytes { raw in
            master.append(contentsOf: raw.bindMemory(to: Float.self).prefix(count))
        }
        schedule(range: start..<(start + count))
        startEngineIfNeeded()
        if starved {
            starved = false
            if !isPaused { player.play() }
        } else if !player.isPlaying && !isPaused {
            player.play()
        }
    }

    func pause() {
        _ = position // refresh lastKnownPosition while the clock is valid
        isPaused = true
        player.pause()
    }

    func resume() {
        isPaused = false
        startEngineIfNeeded()
        player.play()
    }

    func stop() {
        scheduleGeneration += 1
        player.stop()
        engine.stop()
        resetState()
    }

    /// Jump to an absolute sample position (e.g. a sentence boundary).
    func seek(to sample: Int64) {
        let target = min(max(sample, 0), totalSamples)
        scheduleGeneration += 1
        inFlightBuffers = 0 // old completions are ignored by generation
        starved = false
        player.stop()
        base = target
        lastKnownPosition = target
        if target < totalSamples {
            schedule(range: Int(target)..<master.count)
        }
        if !isPaused {
            startEngineIfNeeded()
            player.play()
        }
    }

    // MARK: - Internals

    private func resetState() {
        player.stop()
        master.removeAll(keepingCapacity: false)
        base = 0
        lastKnownPosition = 0
        isPaused = false
        starved = false
        inFlightBuffers = 0
    }

    private func startEngineIfNeeded() {
        guard !engine.isRunning else { return }
        do {
            try engine.start()
        } catch {
            NSLog("Hark: audio engine failed to start: \(error)")
        }
    }

    private func schedule(range: Range<Int>) {
        var lower = range.lowerBound
        while lower < range.upperBound {
            let upper = min(lower + Self.maxSliceFrames, range.upperBound)
            scheduleSlice(range: lower..<upper)
            lower = upper
        }
    }

    private func scheduleSlice(range: Range<Int>) {
        let count = range.count
        guard count > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))
        else { return }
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
    }

    private func bufferPlayedBack(generation: Int) {
        guard generation == scheduleGeneration else { return }
        inFlightBuffers = max(0, inFlightBuffers - 1)
        if inFlightBuffers == 0 && !isPaused && player.isPlaying {
            // Underrun (or natural end): freeze the clock at real audio time
            // so the HUD and sentence tracking stay honest.
            _ = position
            starved = true
            player.pause()
        }
    }

    private func recoverFromConfigurationChange() {
        let target = position
        let wasPaused = isPaused
        scheduleGeneration += 1
        player.stop()
        engine.stop()
        guard !master.isEmpty else { return }
        isPaused = wasPaused
        seek(to: target) // reschedules the tail; plays only if not paused
    }
}
