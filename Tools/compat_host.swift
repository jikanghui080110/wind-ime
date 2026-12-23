import Cocoa
import WebKit
import Carbon

setbuf(stdout, nil)
var outputLines: [String] = []
func emit(_ s: String) {
    outputLines.append(s)
    print(s)
}
func writeOutput() {
    if let path = ProcessInfo.processInfo.environment["WIND_COMPAT_OUT"], !path.isEmpty {
        try? (outputLines.joined(separator: "\n") + "\n").write(
            toFile: path, atomically: true, encoding: .utf8)
    }
}
func finish(_ code: Int32) -> Never {
    writeOutput()
    exit(code)
}

let windSourceID = "local.pinyininput.inputmethod.PinyinInput.Pinyin"

func propString(_ src: TISInputSource, _ key: CFString) -> String {
    guard let v = TISGetInputSourceProperty(src, key) else { return "-" }
    return Unmanaged<CFString>.fromOpaque(v).takeUnretainedValue() as String
}
func currentInputSourceID() -> String {
    guard let src = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue() else { return "-" }
    return propString(src, kTISPropertyInputSourceID)
}
func selectInputSource(_ id: String) -> Bool {
    let all = (TISCreateInputSourceList(nil, false)?.takeRetainedValue() as? [TISInputSource]) ?? []
    guard let src = all.first(where: { propString($0, kTISPropertyInputSourceID) == id }) else { return false }
    _ = TISEnableInputSource(src)
    let status = TISSelectInputSource(src)
    Thread.sleep(forTimeInterval: 0.25)
    return status == 0
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    var window: NSWindow!
    var textView: NSTextView!
    var field: NSTextField!
    var webView: WKWebView!
    var failures = 0
    var originalInputSource = "-"
    var timeline: [(Double, () -> Void)] = []

    let keyMap: [Character: CGKeyCode] = [
        "a": 0, "s": 1, "d": 2, "f": 3, "g": 5, "h": 4, "z": 6, "x": 7, "c": 8, "v": 9,
        "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "o": 31, "u": 32,
        "i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45, "m": 46,
        "1": 18, "2": 19, "3": 20, "4": 21, "5": 23, "6": 22, "7": 26, "8": 28, "9": 25,
        ".": 47, " ": 49, "'": 39,
    ]

    /// Synthesizes a hardware-backed key event and puts it into our own AppKit event queue.
    /// Attaching a real CGEvent is what makes NSTextInputContext route the key to the IMK server.
    func postKey(_ code: CGKeyCode, _ chars: String) {
        for down in [true, false] {
            if let cg = CGEvent(keyboardEventSource: CGEventSource(stateID: .hidSystemState),
                                virtualKey: code, keyDown: down) {
                cg.flags = []
                if let event = NSEvent(cgEvent: cg) {
                    NSApp.postEvent(event, atStart: false)
                }
            }
        }
    }

    func add(_ delay: Double, _ block: @escaping () -> Void) {
        timeline.append((delay, block))
    }

    func addType(_ text: String) {
        for ch in text {
            if ch == "\u{7f}" {
                add(0.04) { self.postKey(51, "\u{7f}") }
            } else if let code = keyMap[ch] {
                add(0.06) { self.postKey(code, String(ch)) }
            }
        }
    }

    func addCheck(_ delay: Double, _ name: String, _ want: @escaping () -> (Bool, String)) {
        add(delay) {
            let (ok, got) = want()
            if ok {
                emit("PASS \(name)")
            } else {
                self.failures += 1
                emit("FAIL \(name) got=[\(got)]")
            }
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        originalInputSource = currentInputSourceID()
        _ = selectInputSource(windSourceID)
        emit("input source: \(currentInputSourceID())")

        window = NSWindow(contentRect: NSRect(x: 120, y: 120, width: 820, height: 700),
                          styleMask: [.titled, .closable, .resizable], backing: .buffered, defer: false)
        window.title = "Wind Compatibility Host"
        let content = NSView(frame: NSRect(x: 0, y: 0, width: 820, height: 700))
        window.contentView = content

        let scroll = NSScrollView(frame: NSRect(x: 20, y: 460, width: 780, height: 210))
        scroll.hasVerticalScroller = true
        let tv = NSTextView(frame: NSRect(x: 0, y: 0, width: 780, height: 210))
        tv.isEditable = true
        tv.isRichText = false
        scroll.documentView = tv
        content.addSubview(scroll)
        textView = tv

        let tf = NSTextField(frame: NSRect(x: 20, y: 410, width: 780, height: 30))
        content.addSubview(tf)
        field = tf

        let config = WKWebViewConfiguration()
        let wv = WKWebView(frame: NSRect(x: 20, y: 20, width: 780, height: 370), configuration: config)
        content.addSubview(wv)
        webView = wv
        let html = """
        <!doctype html><html><head><meta charset="utf-8"><style>
        body{margin:0;font:16px sans-serif} #editable{height:120px;border:1px solid #888;padding:6px;margin:6px}
        #ta{width:96%;height:120px;margin:6px;font:16px sans-serif}
        </style></head><body>
        <div id="editable" contenteditable="true"></div>
        <textarea id="ta"></textarea>
        </body></html>
        """
        wv.loadHTMLString(html, baseURL: nil)
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        window.makeFirstResponder(textView)
        schedule(3.0) { self.runScenarios() }
    }

    func schedule(_ delay: Double, _ block: @escaping () -> Void) {
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: block)
    }

    func runScenarios() {
        emit("active=\(NSApp.isActive) key=\(window.isKeyWindow) selected=\(textView.inputContext?.selectedKeyboardInputSource ?? "nil")")

        // 1. NSTextView: preedit + Space
        add(0.0) { self.window.makeFirstResponder(self.textView); self.textView.string = "" }
        addType("nihao")
        add(0.2) {
            let marked = self.textView.markedRange()
            let text = self.textView.string
            if marked.length > 0 && text.contains("ni'hao") {
                emit("PASS NSTextView preedit shows ni'hao for nihao")
            } else {
                self.failures += 1
                emit("FAIL NSTextView preedit shows ni'hao for nihao got=[marked=\(marked) text=[\(text)]]")
            }
        }
        add(0.05) { self.postKey(49, " ") }
        addCheck(0.25, "NSTextView nihao + Space -> 你好") { (self.textView.string == "你好", self.textView.string) }

        // 2. NSTextView: Delete removes one letter, then Space commits
        add(0.05) { self.textView.string = "" }
        addType("nihaoo")
        add(0.15) { self.postKey(51, "\u{7f}") }
        add(0.1) { self.postKey(49, " ") }
        addCheck(0.25, "NSTextView nihaoo + Delete + Space -> 你好") { (self.textView.string == "你好", self.textView.string) }

        // 3. NSTextView: arrow key moves highlight, Space commits the highlighted candidate
        add(0.05) { self.textView.string = "" }
        addType("nihao")
        add(0.15) { self.postKey(124, "") }  // right arrow
        add(0.08) { self.postKey(49, " ") }
        addCheck(0.25, "NSTextView nihao + Right + Space -> 你好啊") { (self.textView.string == "你好啊", self.textView.string) }

        // 4. Escape cancels composition without inserting anything
        add(0.05) { self.textView.string = "" }
        addType("nihao")
        add(0.15) { self.postKey(53, "") }  // escape
        addCheck(0.2, "NSTextView nihao + Esc cancels composition") {
            (self.textView.string.isEmpty && self.textView.markedRange().length == 0,
             "text=[\(self.textView.string)] marked=\(self.textView.markedRange())")
        }

        // 5. Digit selects the second N-best sentence candidate
        add(0.05) { self.textView.string = "" }
        addType("tashiwojiejie")
        add(0.15) { self.postKey(19, "2") }
        addCheck(0.25, "NSTextView tashiwojiejie + 2 commits a 姐姐 sentence") {
            let got = self.textView.string
            return (["他是我姐姐", "她是我姐姐", "它是我姐姐"].contains(got), got)
        }

        // 6. Punctuation commits composition and inserts full-width punctuation.
        // Use a fresh word (zhongguo -> 中国) here: earlier scenarios already picked 你好啊 once
        // for nihao, and active learning now switches the preferred candidate immediately.
        add(0.05) { self.textView.string = "" }
        addType("zhongguo")
        add(0.12) { self.postKey(47, ".") }
        addCheck(0.25, "NSTextView zhongguo + . -> 中国。") { (self.textView.string == "中国。", self.textView.string) }

        // 7. Long sentence (deferred typo repair path) + Space
        add(0.05) { self.textView.string = "" }
        addType("wojintianzaoshangqichuangyihoufaxianwaimianxiayulesuoyiwoyaodaiyusanqushangban")
        add(0.25) { self.postKey(49, " ") }
        addCheck(0.4, "NSTextView 78-letter long sentence + Space") {
            let want = "我今天早上起床以后发现外面下雨了所以我要带雨伞去上班"
            return (self.textView.string == want, self.textView.string)
        }

        // 8. Long sentence with a last-letter slip (n -> m): deferred repair + Space commits corrected text
        add(0.05) { self.textView.string = "" }
        addType("wojintianzaoshangqichuangyihoufaxianwaimianxiayulesuoyiwoyaodaiyusanqushangbam")
        add(0.25) { self.postKey(49, " ") }
        addCheck(0.4, "NSTextView long sentence with final-letter typo + Space repairs it") {
            let want = "我今天早上起床以后发现外面下雨了所以我要带雨伞去上班"
            return (self.textView.string == want, self.textView.string)
        }

        // 9. NSTextField
        add(0.05) {
            self.field.stringValue = ""
            self.window.makeFirstResponder(self.field)
        }
        addType("zhongguo")
        add(0.15) { self.postKey(49, " ") }
        addCheck(0.25, "NSTextField zhongguo + Space -> 中国") {
            (self.field.stringValue == "中国", self.field.stringValue)
        }

        // 10. WKWebView contenteditable
        add(0.05) { self.window.makeFirstResponder(self.webView) }
        add(0.25) {
            self.webView.evaluateJavaScript("document.getElementById('editable').focus()") { _, error in
                if let error { emit("JS focus error: \(error)") }
            }
        }
        addType("womenmingtianzaijian")
        add(0.15) { self.postKey(49, " ") }
        add(0.4) {
            self.webView.evaluateJavaScript("document.getElementById('editable').innerText") { value, error in
                let got = (value as? String) ?? "<js-error:\(String(describing: error))>"
                if got == "我们明天再见" {
                    emit("PASS WKWebView contenteditable womenmingtianzaijian + Space -> 我们明天再见")
                } else {
                    self.failures += 1
                    emit("FAIL WKWebView contenteditable womenmingtianzaijian + Space -> 我们明天再见 got=[\(got)]")
                }
            }
        }

        // 11. WKWebView textarea
        add(0.35) {
            self.webView.evaluateJavaScript("document.getElementById('ta').focus()") { _, _ in }
        }
        addType("nizaishangbanma")
        add(0.15) { self.postKey(19, "2") }
        add(0.4) {
            self.webView.evaluateJavaScript("document.getElementById('ta').value") { value, error in
                let got = (value as? String) ?? "<js-error:\(String(describing: error))>"
                let ok = ["你在上班吗", "你在上班嘛", "你再上班吗"].contains(got)
                if ok {
                    emit("PASS WKWebView textarea nizaishangbanma + 2 commits a candidate")
                } else {
                    self.failures += 1
                    emit("FAIL WKWebView textarea nizaishangbanma + 2 commits a candidate got=[\(got)]")
                }
                if self.originalInputSource != "-" && self.originalInputSource != currentInputSourceID() {
                    _ = selectInputSource(self.originalInputSource)
                }
                emit("compat summary: \(self.failures == 0 ? "ALL PASSED" : "\(self.failures) FAILED")")
                finish(self.failures == 0 ? 0 : 1)
            }
        }

        runNextStep(0)
    }

    func runNextStep(_ index: Int) {
        guard index < timeline.count else { return }
        let (delay, block) = timeline[index]
        schedule(delay) {
            block()
            self.runNextStep(index + 1)
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
