// Generates Wind's icon assets with CoreGraphics (no external tools):
//   Resources/AppIcon.iconset  -> AppIcon.icns (via `iconutil -c icns`)
//   Resources/wind.pdf         -> vector PDF used as the input-method menu icon
//   Resources/wind.tiff        -> multi-resolution TIFF (16/32/48/64 px) for the menu / palette
// Usage: swift Tools/make_icons.swift Resources
import AppKit
import CoreGraphics

/// Draws the Wind glyph (rounded gradient square + wind swoosh + bold W) into `ctx`,
/// which must be a flipped-free (y-up) context covering `size` x `size` points.
func drawWind(in ctx: CGContext, size s: CGFloat, menu: Bool) {
    if menu {
        // Menu / menu-bar icons are template images: macOS uses only the alpha outline and tints
        // it (white on a dark menu bar, black on a light one), so draw a bare glyph on a
        // transparent background — no filled square, no colours.
        ctx.setStrokeColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        ctx.setLineJoin(.round)
        ctx.setLineCap(.round)
        // Bold "W".
        let w: [(CGFloat, CGFloat)] = [(0.20, 0.62), (0.34, 0.20), (0.50, 0.46), (0.66, 0.20), (0.80, 0.62)]
        ctx.setLineWidth(s * 0.135)
        ctx.move(to: CGPoint(x: w[0].0 * s, y: w[0].1 * s))
        for p in w.dropFirst() {
            ctx.addLine(to: CGPoint(x: p.0 * s, y: p.1 * s))
        }
        ctx.strokePath()
        // Wind swoosh above it.
        ctx.setLineWidth(s * 0.085)
        ctx.move(to: CGPoint(x: s * 0.26, y: s * 0.80))
        ctx.addCurve(to: CGPoint(x: s * 0.74, y: s * 0.80),
                     control1: CGPoint(x: s * 0.42, y: s * 0.93),
                     control2: CGPoint(x: s * 0.58, y: s * 0.93))
        ctx.strokePath()
        return
    }
    let inset: CGFloat = s * 0.085
    let rect = CGRect(x: inset, y: inset, width: s - 2 * inset, height: s - 2 * inset)
    let radius = rect.width * 0.225
    let box = CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil)

    if !menu {
        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 0, height: -s * 0.012), blur: s * 0.03,
                      color: CGColor(red: 0, green: 0, blue: 0, alpha: 0.28))
        ctx.addPath(box)
        ctx.setFillColor(CGColor(red: 0.10, green: 0.25, blue: 0.65, alpha: 1))
        ctx.fillPath()
        ctx.restoreGState()
    }

    ctx.saveGState()
    ctx.addPath(box)
    ctx.clip()
    let colors = [CGColor(red: 0.36, green: 0.62, blue: 1.0, alpha: 1),
                  CGColor(red: 0.08, green: 0.22, blue: 0.62, alpha: 1)] as CFArray
    let gradient = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: [0, 1])!
    ctx.drawLinearGradient(gradient,
                           start: CGPoint(x: rect.minX, y: rect.maxY),
                           end: CGPoint(x: rect.maxX, y: rect.minY),
                           options: [])

    // Wind swoosh above the letter.
    ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.40))
    ctx.setLineWidth(s * 0.034)
    ctx.setLineCap(.round)
    ctx.move(to: CGPoint(x: s * 0.24, y: s * 0.775))
    ctx.addCurve(to: CGPoint(x: s * 0.76, y: s * 0.765),
                 control1: CGPoint(x: s * 0.42, y: s * 0.865),
                 control2: CGPoint(x: s * 0.60, y: s * 0.865))
    ctx.strokePath()

    // Bold "W" drawn as strokes so it stays sharp in vector PDF.
    let points: [(CGFloat, CGFloat)] = [(0.26, 0.62), (0.37, 0.30), (0.50, 0.53), (0.63, 0.30), (0.74, 0.62)]
    ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
    ctx.setLineWidth(s * 0.105)
    ctx.setLineJoin(.round)
    ctx.setLineCap(.round)
    ctx.move(to: CGPoint(x: points[0].0 * s, y: points[0].1 * s))
    for p in points.dropFirst() {
        ctx.addLine(to: CGPoint(x: p.0 * s, y: p.1 * s))
    }
    ctx.strokePath()
    ctx.restoreGState()
}

func renderBitmap(pixels: Int, menu: Bool) -> NSBitmapImageRep {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
                               bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                               colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    rep.size = NSSize(width: pixels, height: pixels)
    let ctx = NSGraphicsContext(bitmapImageRep: rep)!.cgContext
    drawWind(in: ctx, size: CGFloat(pixels), menu: menu)
    return rep
}

let outDir = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "Resources"
let fm = FileManager.default

// 1. App icon iconset (1024 down to 16 px).
let iconset = outDir + "/AppIcon.iconset"
try? fm.removeItem(atPath: iconset)
try fm.createDirectory(atPath: iconset, withIntermediateDirectories: true)
let sizes: [(String, Int)] = [("icon_16x16", 16), ("icon_16x16@2x", 32), ("icon_32x32", 32), ("icon_32x32@2x", 64),
                              ("icon_128x128", 128), ("icon_128x128@2x", 256), ("icon_256x256", 256), ("icon_256x256@2x", 512),
                              ("icon_512x512", 512), ("icon_512x512@2x", 1024)]
for (name, px) in sizes {
    let png = renderBitmap(pixels: px, menu: false).representation(using: .png, properties: [:])!
    try png.write(to: URL(fileURLWithPath: "\(iconset)/\(name).png"))
}

// 2. Vector PDF menu icon (64 x 64 pt page).
let pdfURL = URL(fileURLWithPath: outDir + "/wind.pdf")
var mediaBox = CGRect(x: 0, y: 0, width: 64, height: 64)
let pdfInfo: [CFString: Any] = [kCGPDFContextTitle: "Wind", kCGPDFContextCreator: "Wind make_icons.swift"]
guard let pdfCtx = CGContext(pdfURL as CFURL, mediaBox: &mediaBox, pdfInfo as CFDictionary) else {
    fatalError("cannot create PDF context")
}
pdfCtx.beginPDFPage(nil)
drawWind(in: pdfCtx, size: 64, menu: true)
pdfCtx.endPDFPage()
pdfCtx.closePDF()

// 3. Multi-resolution TIFF menu icon.
let tiffImage = NSImage(size: NSSize(width: 64, height: 64))
for px in [16, 32, 48, 64] {
    tiffImage.addRepresentation(renderBitmap(pixels: px, menu: true))
}
if let tiff = tiffImage.tiffRepresentation {
    try tiff.write(to: URL(fileURLWithPath: outDir + "/wind.tiff"))
}
print("icons written to \(outDir)")
