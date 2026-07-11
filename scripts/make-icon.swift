// Renders the Hark app icon: deep indigo gradient, soft waveform bars.
// Usage: swift make-icon.swift <output-dir>
import AppKit

let sizes = [16, 32, 64, 128, 256, 512, 1024]
let outDir = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "."

func drawIcon(size: Int) -> NSImage {
    let s = CGFloat(size)
    let image = NSImage(size: NSSize(width: s, height: s))
    image.lockFocus()
    defer { image.unlockFocus() }

    guard let ctx = NSGraphicsContext.current?.cgContext else { return image }

    // Squircle-ish rounded rect (macOS icon grid: ~22.4% corner radius,
    // with ~10% margin like modern macOS icons).
    let margin = s * 0.09
    let rect = CGRect(x: margin, y: margin, width: s - margin * 2, height: s - margin * 2)
    let radius = rect.width * 0.224
    let path = CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil)

    // Background gradient: midnight → indigo.
    ctx.saveGState()
    ctx.addPath(path)
    ctx.clip()
    let colors = [
        CGColor(red: 0.10, green: 0.09, blue: 0.22, alpha: 1),
        CGColor(red: 0.28, green: 0.20, blue: 0.62, alpha: 1),
    ] as CFArray
    let gradient = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: [0, 1])!
    ctx.drawLinearGradient(
        gradient,
        start: CGPoint(x: rect.minX, y: rect.minY),
        end: CGPoint(x: rect.maxX, y: rect.maxY),
        options: [])

    // Waveform bars, symmetric heights like a spoken word.
    let heights: [CGFloat] = [0.22, 0.42, 0.68, 0.92, 0.60, 0.78, 0.36, 0.18]
    let barCount = CGFloat(heights.count)
    let span = rect.width * 0.62
    let barWidth = span / (barCount * 1.9)
    let gap = (span - barWidth * barCount) / (barCount - 1)
    let maxBar = rect.height * 0.46
    var x = rect.midX - span / 2
    ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.96))
    for h in heights {
        let barH = max(maxBar * h, barWidth)
        let barRect = CGRect(x: x, y: rect.midY - barH / 2, width: barWidth, height: barH)
        let barPath = CGPath(
            roundedRect: barRect, cornerWidth: barWidth / 2, cornerHeight: barWidth / 2, transform: nil)
        ctx.addPath(barPath)
        ctx.fillPath()
        x += barWidth + gap
    }
    ctx.restoreGState()
    return image
}

let fm = FileManager.default
let iconset = "\(outDir)/AppIcon.iconset"
try? fm.createDirectory(atPath: iconset, withIntermediateDirectories: true)

for size in sizes {
    let image = drawIcon(size: size)
    guard let tiff = image.tiffRepresentation,
          let rep = NSBitmapImageRep(data: tiff),
          let png = rep.representation(using: .png, properties: [:]) else { continue }
    let base = size == 1024 ? 512 : size
    let suffix = size == 1024 || size == 32 && false ? "@2x" : ""
    _ = suffix
    // Write both 1x and 2x names per iconset convention.
    if size <= 512 {
        try? png.write(to: URL(fileURLWithPath: "\(iconset)/icon_\(size)x\(size).png"))
    }
    if size >= 32 {
        try? png.write(to: URL(fileURLWithPath: "\(iconset)/icon_\(size / 2)x\(size / 2)@2x.png"))
    }
    _ = base
}
print("iconset written to \(iconset)")
