import Foundation

/// One sentence/chunk of the utterance, as announced by the daemon.
struct SpeechChunk {
    let index: Int
    let text: String
}

/// Streams ONE utterance from harkd, parsing the HKM1/HKA1 frame protocol.
///
/// Thread model: one instance per utterance. All mutable state is confined
/// to the session's serial delegate queue. `start()` is called once, before
/// any delegate callback can exist; `cancel()` only touches thread-safe
/// URLSession APIs plus queue-confined state via the queue itself.
///
/// Staleness: callbacks hop to the main queue and read the closure
/// properties *at execution time* — after `detach()` runs on main, any
/// still-queued blocks see nil callbacks and become no-ops. This is the
/// generation fence that keeps a cancelled stream from touching a new one.
final class SpeechClient: NSObject, URLSessionDataDelegate {
    var onStart: (([SpeechChunk]) -> Void)?
    var onChunkStart: ((Int) -> Void)?          // chunk index about to stream
    var onAudio: ((Data) -> Void)?              // float32 PCM @ 24 kHz mono
    var onEnd: (() -> Void)?
    var onError: ((String) -> Void)?

    private var session: URLSession!
    private var task: URLSessionDataTask?

    // Queue-confined state (the session's serial delegate queue).
    private var buffer = Data()
    private var finished = false
    private var httpStatus = 200
    private var errorBody = Data()

    override init() {
        super.init()
        let delegateQueue = OperationQueue()
        delegateQueue.maxConcurrentOperationCount = 1
        delegateQueue.name = "ai.lucor.hark.speech-client"
        let config = URLSessionConfiguration.ephemeral
        // Idle (inter-byte) timeout. The daemon bounds chunks to ~500 chars,
        // so healthy gaps between frames are a few seconds — 60 s of silence
        // means the engine is truly wedged.
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 3600
        session = URLSession(configuration: config, delegate: self, delegateQueue: delegateQueue)
    }

    /// Call exactly once, immediately after init.
    func start(text: String, voice: String, source: SelectionSource?, baseURL: URL) {
        var req = URLRequest(url: baseURL.appendingPathComponent("speak"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        var body: [String: Any] = ["text": text, "voice": voice]
        // Optional line-break prior; daemons that predate it ignore the keys.
        if let source {
            body["via"] = source.via.rawValue
            if let bundleID = source.bundleID { body["source"] = bundleID }
        }
        req.httpBody = try? JSONSerialization.data(withJSONObject: body)
        let t = session.dataTask(with: req)
        task = t
        t.resume()
    }

    /// Stop the stream and neutralize any queued callbacks. Main thread.
    func cancelAndDetach() {
        onStart = nil
        onChunkStart = nil
        onAudio = nil
        onEnd = nil
        onError = nil
        task?.cancel()
        // Breaks the session→delegate(self) retain cycle.
        session.invalidateAndCancel()
    }

    // MARK: - URLSessionDataDelegate (serial delegate queue)

    func urlSession(
        _ session: URLSession, dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        if dataTask == task {
            httpStatus = (response as? HTTPURLResponse)?.statusCode ?? 200
        }
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard dataTask == task else { return }
        if httpStatus != 200 {
            errorBody.append(data)
            return
        }
        buffer.append(data)
        drainFrames()
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard task == self.task else { return }
        if httpStatus != 200 {
            let detail = (try? JSONSerialization.jsonObject(with: errorBody) as? [String: Any])
                .flatMap { $0["detail"] as? String }
            emitError(detail ?? "voice engine returned HTTP \(httpStatus)")
            return
        }
        if let error, (error as NSError).code != NSURLErrorCancelled, !finished {
            emitError(error.localizedDescription)
        }
    }

    // MARK: - Frame parsing (delegate queue)

    private func drainFrames() {
        while buffer.count >= 8 {
            let magic = buffer.prefix(4)
            let length = buffer.dropFirst(4).prefix(4).reduce(UInt32(0)) { ($0 << 8) | UInt32($1) }
            let total = 8 + Int(length)
            guard buffer.count >= total else { return }
            let payload = buffer.subdata(in: 8..<total)
            buffer.removeSubrange(0..<total)

            if magic.elementsEqual("HKM1".utf8) {
                handleMeta(payload)
            } else if magic.elementsEqual("HKA1".utf8) {
                DispatchQueue.main.async { self.onAudio?(payload) }
            }
        }
    }

    private func handleMeta(_ payload: Data) {
        guard let obj = try? JSONSerialization.jsonObject(with: payload) as? [String: Any],
              let type = obj["type"] as? String else { return }
        switch type {
        case "start":
            let chunks = ((obj["chunks"] as? [[String: Any]]) ?? []).compactMap { c -> SpeechChunk? in
                guard let i = c["i"] as? Int, let t = c["text"] as? String else { return nil }
                return SpeechChunk(index: i, text: t)
            }
            DispatchQueue.main.async { self.onStart?(chunks) }
        case "chunk":
            if let i = obj["i"] as? Int {
                DispatchQueue.main.async { self.onChunkStart?(i) }
            }
        case "end":
            finished = true
            DispatchQueue.main.async { self.onEnd?() }
        case "error":
            finished = true
            emitError((obj["detail"] as? String) ?? "synthesis failed")
        default:
            break
        }
    }

    private func emitError(_ message: String) {
        DispatchQueue.main.async { self.onError?(message) }
    }
}
