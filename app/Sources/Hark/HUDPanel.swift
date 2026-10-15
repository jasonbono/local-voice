import AppKit
import SwiftUI

/// Floating, non-activating glass panel that shows what's being read.
final class HUDPanelController {
    var onPlayPause: (() -> Void)?
    var onStop: (() -> Void)?
    var onPrevious: (() -> Void)?
    var onNext: (() -> Void)?
    var onStepRate: ((Int) -> Void)?
    var onResetRate: (() -> Void)?

    private let panel: NSPanel
    private let model: SpeechModel
    /// Bumped on every show/hide so a hide animation's completion can tell
    /// whether it was superseded by a newer show().
    private var visibilityGeneration = 0
    /// Mouse and panel positions when the current drag began.
    private var dragStart: (mouse: NSPoint, origin: NSPoint)?

    init(model: SpeechModel) {
        self.model = model
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 480, height: 132),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered, defer: false)
        panel.isFloatingPanel = true
        panel.level = .floating
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.hasShadow = true
        panel.hidesOnDeactivate = false
        // Not isMovableByWindowBackground: SwiftUI content doesn't honor it,
        // so HUDView's drag gesture moves the panel instead.
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.animationBehavior = .utilityWindow

        let host = NSHostingView(rootView: HUDView(
            model: model,
            playPause: { [weak self] in self?.onPlayPause?() },
            stop: { [weak self] in self?.onStop?() },
            previous: { [weak self] in self?.onPrevious?() },
            next: { [weak self] in self?.onNext?() },
            stepRate: { [weak self] delta in self?.onStepRate?(delta) },
            resetRate: { [weak self] in self?.onResetRate?() },
            dragChanged: { [weak self] in self?.dragChanged() },
            dragEnded: { [weak self] in self?.dragEnded() }))
        host.frame = panel.contentRect(forFrameRect: panel.frame)
        panel.contentView = host
    }

    func show() {
        visibilityGeneration += 1
        if !panel.isVisible {
            positionForShow()
            panel.alphaValue = 0
            panel.orderFrontRegardless()
        }
        // Always animate to full opacity — this also rescues a panel that
        // was mid fade-out when a new utterance started.
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.18
            panel.animator().alphaValue = 1
        }
    }

    func hide() {
        guard panel.isVisible else { return }
        visibilityGeneration += 1
        let generation = visibilityGeneration
        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.22
            panel.animator().alphaValue = 0
        }, completionHandler: { [weak self] in
            guard let self, self.visibilityGeneration == generation else { return }
            self.panel.orderOut(nil)
        })
    }

    /// Where the user last dragged it, or bottom center if they never have
    /// or that spot is no longer on any screen.
    private func positionForShow() {
        let size = panel.frame.size
        if let topLeft = Prefs.hudTopLeft,
           let frame = Self.fitOnScreen(NSRect(x: topLeft.x, y: topLeft.y - size.height,
                                               width: size.width, height: size.height)) {
            panel.setFrameTopLeftPoint(NSPoint(x: frame.minX, y: frame.maxY))
        } else {
            positionBottomCenter()
        }
    }

    private func positionBottomCenter() {
        guard let screen = NSScreen.main else { return }
        let vis = screen.visibleFrame
        let size = panel.frame.size
        let x = vis.midX - size.width / 2
        let y = vis.minY + 96
        panel.setFrameOrigin(NSPoint(x: x, y: y))
    }

    /// `rect` slid fully onto the screen it overlaps most, or nil if it
    /// overlaps none (a display was unplugged or rearranged since).
    private static func fitOnScreen(_ rect: NSRect) -> NSRect? {
        func area(_ r: NSRect) -> CGFloat { r.isNull ? 0 : r.width * r.height }
        guard let vis = NSScreen.screens.map(\.visibleFrame)
                .max(by: { area($0.intersection(rect)) < area($1.intersection(rect)) }),
              area(vis.intersection(rect)) > 0
        else { return nil }
        var fitted = rect
        fitted.origin.x = min(max(rect.minX, vis.minX), vis.maxX - rect.width)
        fitted.origin.y = min(max(rect.minY, vis.minY), vis.maxY - rect.height)
        return fitted
    }

    private func dragChanged() {
        // Screen coordinates, not the gesture's: its space moves with the panel.
        let mouse = NSEvent.mouseLocation
        guard let start = dragStart else {
            dragStart = (mouse, panel.frame.origin)
            return
        }
        panel.setFrameOrigin(NSPoint(x: start.origin.x + mouse.x - start.mouse.x,
                                     y: start.origin.y + mouse.y - start.mouse.y))
    }

    private func dragEnded() {
        guard dragStart != nil else { return }
        dragStart = nil
        Prefs.hudTopLeft = NSPoint(x: panel.frame.minX, y: panel.frame.maxY)
    }
}

// MARK: - SwiftUI content

struct HUDView: View {
    @ObservedObject var model: SpeechModel
    let playPause: () -> Void
    let stop: () -> Void
    let previous: () -> Void
    let next: () -> Void
    let stepRate: (Int) -> Void
    let resetRate: () -> Void
    let dragChanged: () -> Void
    let dragEnded: () -> Void

    var body: some View {
        Group {
            switch model.phase {
            case .toast(let message):
                toast(message)
            default:
                card
            }
        }
        .frame(width: 480)
        // Drag anywhere that isn't a button to move the panel.
        .gesture(DragGesture(minimumDistance: 2)
            .onChanged { _ in dragChanged() }
            .onEnded { _ in dragEnded() })
    }

    private func toast(_ message: String) -> some View {
        HStack(spacing: 10) {
            Image(systemName: "text.cursor")
                .foregroundStyle(.secondary)
            Text(message)
                .font(.system(size: 14, weight: .medium))
                .foregroundStyle(.primary)
        }
        .padding(.horizontal, 22)
        .padding(.vertical, 14)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(.white.opacity(0.08)))
        .contentShape(Capsule())
        .padding(.vertical, 40)
    }

    private var card: some View {
        VStack(spacing: 10) {
            // Header: voice · spacer · rate · close
            HStack(spacing: 8) {
                if model.phase == .connecting {
                    ProgressView().controlSize(.small).scaleEffect(0.7)
                } else {
                    Image(systemName: "waveform")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .symbolEffect(.variableColor.iterative, isActive: model.phase == .speaking)
                }
                Text(model.voiceName)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .textCase(.uppercase)
                    .kerning(0.6)
                Spacer()
                rateControl
                Button(action: stop) {
                    Image(systemName: "xmark")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.secondary)
                        .padding(5)
                        .background(.white.opacity(0.08), in: Circle())
                }
                .buttonStyle(.plain)
                .help("Stop")
            }

            // Current sentence
            Text(model.sentence.isEmpty ? " " : model.sentence)
                .font(.system(size: 14, weight: .regular))
                .foregroundStyle(.primary)
                .lineLimit(2)
                .multilineTextAlignment(.leading)
                .frame(maxWidth: .infinity, alignment: .leading)
                .frame(height: 36, alignment: .topLeading)
                .contentTransition(.opacity)
                .animation(.easeInOut(duration: 0.25), value: model.sentence)

            // Progress + transport
            HStack(spacing: 12) {
                Text(model.elapsed)
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundStyle(.tertiary)
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        Capsule().fill(.white.opacity(0.10))
                        Capsule()
                            .fill(.white.opacity(0.55))
                            .frame(width: max(4, geo.size.width * model.progress))
                            .animation(.linear(duration: 0.08), value: model.progress)
                    }
                }
                .frame(height: 4)
                Text(model.duration)
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundStyle(.tertiary)

                HStack(spacing: 14) {
                    Button(action: previous) {
                        Image(systemName: "backward.fill").font(.system(size: 11))
                    }
                    .buttonStyle(.plain)
                    .help("Previous sentence")
                    Button(action: playPause) {
                        Image(systemName: model.phase == .paused ? "play.fill" : "pause.fill")
                            .font(.system(size: 15))
                            .frame(width: 18)
                    }
                    .buttonStyle(.plain)
                    .help(model.phase == .paused ? "Resume" : "Pause")
                    Button(action: next) {
                        Image(systemName: "forward.fill").font(.system(size: 11))
                    }
                    .buttonStyle(.plain)
                    .help("Next sentence")
                }
                .foregroundStyle(.primary.opacity(0.85))
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 14)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(.white.opacity(0.08))
        )
        .contentShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    /// − 1.1× +  — step through PlaybackSpeed.steps; click the number for 1×.
    private var rateControl: some View {
        HStack(spacing: 0) {
            rateStepButton("minus", delta: -1, help: "Slower",
                           enabled: model.rate > PlaybackSpeed.steps.first! + 0.01)
            Button(action: resetRate) {
                Text(PlaybackSpeed.label(model.rate))
                    .font(.system(size: 11, weight: .bold, design: .rounded))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    .frame(minWidth: 34)
            }
            .buttonStyle(.plain)
            .help("Playback speed — click for 1×")
            rateStepButton("plus", delta: +1, help: "Faster",
                           enabled: model.rate < PlaybackSpeed.steps.last! - 0.01)
        }
        .padding(.vertical, 3)
        .background(.white.opacity(0.08), in: Capsule())
    }

    private func rateStepButton(_ symbol: String, delta: Int, help: String, enabled: Bool) -> some View {
        Button { stepRate(delta) } label: {
            Image(systemName: symbol)
                .font(.system(size: 9, weight: .bold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 7)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
        .opacity(enabled ? 1 : 0.35)
        .help(help)
    }
}
