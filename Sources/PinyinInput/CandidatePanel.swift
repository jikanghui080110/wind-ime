import Cocoa

/// Owns the mouse hit targets so that every action retains the presentation that created it.
/// This panel never becomes key: IMK still delivers typing to the application's text client.
final class CandidatePanel {
    private final class Window: NSPanel {
        override var canBecomeKey: Bool { false }
        override var canBecomeMain: Bool { false }
    }

    private final class Cell: NSView {
        private let label: NSTextField
        private let onHover: () -> Void
        private let onClick: () -> Void
        var presentedAt: TimeInterval = .infinity
        private var pressed = false
        private var area: NSTrackingArea?

        init(title: String, onHover: @escaping () -> Void, onClick: @escaping () -> Void) {
            self.onHover = onHover
            self.onClick = onClick
            label = NSTextField(labelWithString: title)
            super.init(frame: .zero)
            label.font = NSFont(name: "PingFangSC-Regular", size: 16) ?? .systemFont(ofSize: 16)
            label.lineBreakMode = .byTruncatingTail
            label.maximumNumberOfLines = 1
            toolTip = title
            label.translatesAutoresizingMaskIntoConstraints = false
            wantsLayer = true
            layer?.cornerRadius = 5
            addSubview(label)
            NSLayoutConstraint.activate([
                label.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 6),
                label.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -6),
                label.centerYAnchor.constraint(equalTo: centerYAnchor),
            ])
            setAccessibilityElement(true)
            setAccessibilityRole(.button)
            setAccessibilityLabel(title)
        }

        required init?(coder: NSCoder) { fatalError("Candidate cells are created in code") }

        var idealWidth: CGFloat { ceil(label.intrinsicContentSize.width) + 14 }

        func highlight(_ selected: Bool) {
            let lavender = NSColor(srgbRed: 0.83, green: 0.76, blue: 0.94, alpha: 1)
            let deepPurple = NSColor(srgbRed: 0.25, green: 0.19, blue: 0.36, alpha: 1)
            layer?.backgroundColor = selected ? lavender.cgColor : nil
            label.textColor = selected ? deepPurple : .labelColor
        }

        override func updateTrackingAreas() {
            super.updateTrackingAreas()
            if let area { removeTrackingArea(area) }
            // A new area may report mouseEntered under a stationary pointer after a redraw.
            // Only pointer motion is a hover; entering a newly installed tracking area is not.
            let tracking = NSTrackingArea(rect: .zero, options: [.mouseMoved, .activeAlways, .inVisibleRect],
                                          owner: self, userInfo: nil)
            addTrackingArea(tracking)
            area = tracking
        }

        override func hitTest(_ point: NSPoint) -> NSView? {
            // The label is decorative; the cell owns the whole click target.
            super.hitTest(point) == nil ? nil : self
        }

        override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

        override func mouseMoved(with event: NSEvent) {
            guard contains(event) else { return }
            onHover()
        }

        override func mouseDown(with event: NSEvent) { pressed = contains(event) }

        override func mouseUp(with event: NSEvent) {
            let shouldClick = pressed && contains(event)
            pressed = false
            if shouldClick { onClick() }
        }

        override func accessibilityPerformPress() -> Bool {
            guard window?.isVisible == true else { return false }
            onClick()
            return true
        }

        private func contains(_ event: NSEvent) -> Bool {
            // AppKit can route an already queued event to a replacement view in the same window.
            guard event.timestamp >= presentedAt, let window, window.isVisible,
                  event.window === window else { return false }
            return bounds.contains(convert(event.locationInWindow, from: nil))
        }
    }

    private lazy var window: NSPanel = {
        let panel = Window(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel],
                           backing: .buffered, defer: true)
        panel.level = .popUpMenu
        panel.collectionBehavior = [.moveToActiveSpace, .fullScreenAuxiliary, .transient, .ignoresCycle]
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.hasShadow = true
        panel.hidesOnDeactivate = false
        panel.acceptsMouseMovedEvents = true
        return panel
    }()
    private var cells: [Cell] = []

    func show(words: [String], highlighted: Int, anchor: NSRect,
              onHover: @escaping (Int) -> Void, onClick: @escaping (Int) -> Void) {
        guard !words.isEmpty, anchor.height > 0,
              let screen = NSScreen.screens.first(where: { $0.frame.intersects(anchor.insetBy(dx: -1, dy: 0)) })
        else { hide(); return }

        let visible = screen.visibleFrame
        let padding: CGFloat = 4
        let rowHeight: CGFloat = 27
        cells = words.enumerated().map { index, word in
            Cell(title: "\(index + 1). \(word)", onHover: { onHover(index) }, onClick: { onClick(index) })
        }
        // Wrap long candidates rather than squeezing nine nearly identical sentence prefixes
        // into one row. Preserve all numbered targets even when the display is narrow.
        let available = visible.width - 2 * padding
        var x: CGFloat = 0
        var row: CGFloat = 0
        var usedWidth: CGFloat = 0
        for cell in cells {
            let width = min(max(40, cell.idealWidth), available)
            if x + width > available {
                row += 1
                x = 0
            }
            cell.frame = NSRect(x: padding + x, y: row * rowHeight, width: width, height: rowHeight)
            x += width
            usedWidth = max(usedWidth, x)
        }
        let height = (row + 1) * rowHeight + 2 * padding
        let content = NSView(frame: NSRect(x: 0, y: 0, width: usedWidth + 2 * padding, height: height))
        content.wantsLayer = true
        content.layer?.backgroundColor = NSColor.windowBackgroundColor.cgColor
        content.layer?.cornerRadius = 10
        content.layer?.masksToBounds = true
        for cell in cells {
            cell.frame.origin.y = height - padding - cell.frame.maxY
            content.addSubview(cell)
        }
        self.highlight(highlighted)
        // Installing the content view resizes it to the old window, so keep the measured size.
        let width = usedWidth + 2 * padding
        let left = min(max(anchor.minX, visible.minX), visible.maxX - width)
        let below = anchor.minY - height - 2
        let bottom = below >= visible.minY ? below : max(visible.minY, min(anchor.maxY + 2, visible.maxY - height))
        window.setFrame(NSRect(x: left, y: bottom, width: width, height: height), display: false)
        window.contentView = content
        let presentedAt = ProcessInfo.processInfo.systemUptime
        for cell in cells { cell.presentedAt = presentedAt }
        window.orderFrontRegardless()
    }

    func highlight(_ index: Int) {
        for (i, cell) in cells.enumerated() { cell.highlight(i == index) }
    }

    func hide() {
        guard !cells.isEmpty else { return }
        window.orderOut(nil)
        window.contentView = nil
        cells.removeAll()
    }
}
