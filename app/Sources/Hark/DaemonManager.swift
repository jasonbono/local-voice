import AppKit

/// Finds, launches, and babysits the harkd TTS daemon.
final class DaemonManager {
    enum Status: Equatable {
        case searching        // looking for a daemon binary / existing server
        case launching        // process spawned, model loading
        case ready
        case notInstalled     // no binary found and nothing listening
        case failed(String)
    }

    private(set) var status: Status = .searching {
        didSet { if status != oldValue { DispatchQueue.main.async { self.onStatusChange?(self.status) } } }
    }
    var onStatusChange: ((Status) -> Void)?

    private var process: Process?
    private var pollTimer: Timer?
    private var respawnAttempts = 0
    private let port = Prefs.daemonPort

    var baseURL: URL { URL(string: "http://127.0.0.1:\(port)")! }

    func start() {
        pollHealth(interval: 1.0)
    }

    func stop() {
        pollTimer?.invalidate()
        if let p = process, p.isRunning {
            p.terminate()
        }
    }

    /// Re-check health immediately (e.g. a stream just failed) and fall
    /// back to fast polling until the engine is ready again.
    func checkNow() {
        if status == .ready { status = .searching }
        pollHealth(interval: 1.0)
    }

    /// User-initiated recovery from the .failed state.
    func restartEngine() {
        respawnAttempts = 0
        if let p = process, p.isRunning { p.terminate() }
        status = .searching
        pollHealth(interval: 1.0)
    }

    // MARK: - Discovery

    /// Candidate launch commands, most specific first.
    private func daemonExecutable() -> URL? {
        var candidates: [String] = []
        if let override = Prefs.daemonCommand { candidates.append(override) }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        candidates.append("\(home)/.hark/bin/harkd")
        for path in candidates where FileManager.default.isExecutableFile(atPath: path) {
            return URL(fileURLWithPath: path)
        }
        return nil
    }

    private func spawn() {
        guard process == nil || process?.isRunning == false else { return }
        guard let exe = daemonExecutable() else {
            status = .notInstalled
            return
        }
        let p = Process()
        p.executableURL = exe
        p.arguments = ["--port", String(port), "--log-level", "info"]

        let logDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/Hark", isDirectory: true)
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        let logURL = logDir.appendingPathComponent("harkd.log")
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        if let handle = try? FileHandle(forWritingTo: logURL) {
            handle.seekToEndOfFile()
            p.standardOutput = handle
            p.standardError = handle
        }
        p.terminationHandler = { [weak self] proc in
            DispatchQueue.main.async {
                guard let self else { return }
                self.process = nil
                if self.respawnAttempts < 3 {
                    self.respawnAttempts += 1
                    NSLog("Hark: daemon exited (\(proc.terminationStatus)), respawn #\(self.respawnAttempts)")
                    self.spawn()
                } else {
                    self.status = .failed("Voice engine keeps crashing — see ~/Library/Logs/Hark/harkd.log")
                }
            }
        }
        do {
            try p.run()
            process = p
            status = .launching
        } catch {
            status = .failed("Couldn't launch voice engine: \(error.localizedDescription)")
        }
    }

    // MARK: - Health

    private func pollHealth(interval: TimeInterval) {
        pollTimer?.invalidate()
        checkHealth()
        // .common mode so polling continues while a menu is open.
        let timer = Timer(timeInterval: interval, repeats: true) { [weak self] _ in
            self?.checkHealth()
        }
        RunLoop.main.add(timer, forMode: .common)
        pollTimer = timer
    }

    private func checkHealth() {
        var req = URLRequest(url: baseURL.appendingPathComponent("health"))
        req.timeoutInterval = 2
        URLSession.shared.dataTask(with: req) { [weak self] data, _, _ in
            DispatchQueue.main.async {
                guard let self else { return }
                if let data,
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let s = obj["status"] as? String {
                    switch s {
                    case "ok":
                        self.respawnAttempts = 0
                        if self.status != .ready {
                            self.status = .ready
                            self.pollHealth(interval: 10.0)
                        }
                    case "loading":
                        if self.status != .launching { self.status = .launching }
                    default:
                        let err = (obj["error"] as? String) ?? "unknown engine error"
                        self.status = .failed(err)
                    }
                } else {
                    // Nothing listening.
                    if self.status == .ready {
                        // Daemon vanished; go back to fast polling and respawn.
                        self.status = .searching
                        self.pollHealth(interval: 1.0)
                    }
                    // Never auto-spawn out of .failed — that would defeat the
                    // respawn cap and crash-loop forever. (.notInstalled is
                    // retried: the user may have just run `make install`.)
                    if case .failed = self.status { return }
                    if self.process == nil || self.process?.isRunning == false {
                        self.spawn()
                    }
                }
            }
        }.resume()
    }
}
