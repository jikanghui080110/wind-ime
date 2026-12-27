import Cocoa
import InputMethodKit
import PinyinCore
import os

private let windDebugLogger = Logger(subsystem: "local.pinyininput.Wind", category: "debug")

/// Performs only dictionary decoding off the main thread. Its dictionary is private to this
/// serial queue because PinyinDictionary owns a mutable, unguarded sentence-path cache.
private enum DeferredTypoRepairWorker {
    private static let queue = DispatchQueue(label: "local.pinyininput.Wind.deferred-typo", qos: .userInitiated)
    private static let tokenLock = NSLock()
    private static var latestGeneration: [UUID: Int] = [:]
    private static var dictionary: PinyinDictionary?

    static func invalidate(owner: UUID, generation: Int) {
        tokenLock.lock()
        latestGeneration[owner] = generation
        tokenLock.unlock()
    }

    static func cancel(owner: UUID) {
        tokenLock.lock()
        latestGeneration.removeValue(forKey: owner)
        tokenLock.unlock()
    }

    static func repair(owner: UUID, generation: Int, raw: String, dictionaryURL: URL, typoBonuses: [String: Double],
                       completion: @escaping ([Candidate]) -> Void) {
        invalidate(owner: owner, generation: generation)
        queue.async {
            tokenLock.lock()
            let isCurrent = latestGeneration[owner] == generation
            tokenLock.unlock()
            guard isCurrent else { return }
            if dictionary == nil {
                dictionary = try? PinyinDictionary(contentsOf: dictionaryURL)
            }
            let candidates = dictionary?.deferredTypoRepairCandidates(for: raw, typoBonuses: typoBonuses) ?? []
            DispatchQueue.main.async {
                tokenLock.lock()
                let isCurrent = latestGeneration[owner] == generation
                tokenLock.unlock()
                if isCurrent { completion(candidates) }
            }
        }
    }
}

/// One instance per text client (created by IMKServer). Owns the composition engine for that client.
final class InputController: IMKInputController {
    private let engine = InputEngine(dictionary: Shared.dictionary, userModel: Shared.userModel)
    private var punctuation = PunctuationConverter()
    private var typoRepairGeneration = 0
    private let typoRepairOwner = UUID()
    /// Ignore IMKCandidates selection callbacks caused by our own programmatic panel sync.
    private var isSyncingCandidates = false

    /// Diagnostics are written to the unified log only while the file /tmp/wind-debug exists.
    private func debugLog(_ message: @autoclosure () -> String) {
        if FileManager.default.fileExists(atPath: "/tmp/wind-debug") {
            let text = message()
            windDebugLogger.log("Wind[dbg]: \(text, privacy: .public)")
        }
    }

    // MARK: - Key events

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event, event.type == .keyDown else { return false }
        invalidateDeferredTypoRepair()

        debugLog("keyDown keyCode=\(event.keyCode) chars=[\(event.characters ?? "nil")] ignor=[\(event.charactersIgnoringModifiers ?? "nil")] flags=\(event.modifierFlags.rawValue) client=\(textInput(from: sender)?.bundleIdentifier() ?? "?") composing=\(engine.isComposing)")

        // Leave menu / system shortcuts (⌘, ⌃, ⌥) untouched for the application.
        let flags = event.modifierFlags
        if flags.contains(.command) || flags.contains(.control) || flags.contains(.option) {
            return false
        }

        // Chinese punctuation: while this input source is active, punctuation keys produce
        // full-width Chinese punctuation. During composition the highlighted candidate is
        // committed first (standard IME behaviour); `'` stays the syllable separator while composing.
        let typed = eventCharacters(event)
        if !(engine.isComposing && typed == "'"), let chinese = punctuation.convert(typed) {
            if engine.isComposing {
                if case .commitThenPassThrough(let word) = engine.handle(.other) {
                    commitWord(word + chinese, to: sender)
                }
            } else if let textInput = textInput(from: sender) {
                textInput.insertText(chinese, replacementRange: NSRange(location: NSNotFound, length: 0))
            }
            // Punctuation breaks the sentence-local context for the next candidate ranking,
            // while the document topic cache survives across clauses of the same field.
            engine.breakSentenceContext()
            return true
        }

        guard let command = keyCommand(for: event) else { return false }
        if command == .other && !engine.isComposing {
            // Nothing to interrupt: let the application have the key without bothering the engine.
            return false
        }
        // Read the real text before the cursor when starting a new composition, so context
        // ranking follows the actual document even after the user clicks or moves the cursor.
        if !engine.isComposing, case .letter = command, let input = textInput(from: sender),
           let before = InputController.textBeforeCursor(input) {
            engine.updateContext(before: before)
        }

        let output = engine.handle(command)
        debugLog("command=\(command) output=\(output) raw=[\(engine.raw)] top=[\(engine.candidates.first?.word ?? "-")]")
        switch output {
        case .passThrough:
            return false
        case .consumed:
            syncUI(client: sender)
            if engine.hasPendingTypoRepair {
                scheduleDeferredTypoRepair()
            } else {
                invalidateDeferredTypoRepair()
            }
            return true
        case .commit(let word):
            commitWord(word, to: sender)
            return true
        case .commitThenPassThrough(let word):
            // Insert the chosen word, hide the panel, then let the original key reach the app.
            commitWord(word, to: sender)
            return false
        }
    }

    /// Best-effort printable characters of a key event. Some applications deliver key events with
    /// an empty `characters`; fall back to `charactersIgnoringModifiers`, then to a US-layout
    /// keyCode table so letters and punctuation still compose there.
    /// Text immediately before the cursor (up to 256 UTF-16 units), when the client exposes it.
    /// 256 units covers the last 256 CJK characters used by the document topic cache across
    /// clauses, the character/word trigram context and the preceding-word context.
    private static func textBeforeCursor(_ input: IMKTextInput) -> String? {
        let selected = input.selectedRange()
        guard selected.location != NSNotFound, selected.location > 0 else { return nil }
        let length = min(256, selected.location)
        let range = NSRange(location: selected.location - length, length: length)
        guard let attributed = input.attributedSubstring(from: range) else { return nil }
        return attributed.string
    }

    private func eventCharacters(_ event: NSEvent) -> String {
        if let s = event.characters, !s.isEmpty { return s }
        if let s = event.charactersIgnoringModifiers, !s.isEmpty { return s }
        return InputController.usKeyCodeCharacters(for: event.keyCode, shifted: event.modifierFlags.contains(.shift))
    }

    private static let usPlainKeys: [UInt16: String] = [
        0: "a", 1: "s", 2: "d", 3: "f", 4: "h", 5: "g", 6: "z", 7: "x", 8: "c", 9: "v", 11: "b",
        12: "q", 13: "w", 14: "e", 15: "r", 16: "y", 17: "t", 31: "o", 32: "u", 34: "i", 35: "p",
        37: "l", 38: "j", 40: "k", 45: "n", 46: "m",
        18: "1", 19: "2", 20: "3", 21: "4", 23: "5", 22: "6", 26: "7", 28: "8", 25: "9", 29: "0",
        27: "-", 24: "=", 33: "[", 30: "]", 41: ";", 39: "'", 43: ",", 47: ".", 44: "/", 42: "\\", 50: "`",
    ]
    private static let usShiftedKeys: [UInt16: String] = [
        18: "!", 19: "@", 20: "#", 21: "$", 23: "%", 22: "^", 26: "&", 28: "*", 25: "(", 29: ")",
        27: "_", 24: "+", 33: "{", 30: "}", 41: ":", 39: "\"", 43: "<", 47: ">", 44: "?", 42: "|", 50: "~",
    ]
    private static func usKeyCodeCharacters(for keyCode: UInt16, shifted: Bool) -> String {
        if shifted, let shiftedChar = usShiftedKeys[keyCode] { return shiftedChar }
        return usPlainKeys[keyCode] ?? ""
    }

    /// Translates a key-down event into the engine's logical key command.
    /// Returns `nil` only when the event is not a key we know about at all; unrecognised keys are `.other`.
    private func keyCommand(for event: NSEvent) -> KeyCommand? {
        switch event.keyCode {
        case 36, 76: return .enter        // Return, keypad Enter
        case 53: return .escape           // Esc
        case 51: return .backspace        // Delete (Backspace)
        case 49: return .space            // Space
        case 123: return .moveLeft        // ←
        case 124: return .moveRight       // →
        case 126: return .previousPage    // ↑
        case 125: return .nextPage        // ↓
        default: break
        }

        let characters = eventCharacters(event)
        guard characters.count == 1, let ch = characters.first else { return .other }

        switch ch {
        case "'": return .separator
        case "-": return .previousPage
        case "=": return .nextPage
        default: break
        }
        if ch.isASCII, ch.isNumber, let digit = ch.wholeNumberValue, (1...InputEngine.pageSize).contains(digit) {
            return .digit(digit)
        }
        if ch.isASCII, ch.isLetter {
            return .letter(Character(ch.lowercased()))
        }
        return .other
    }

    // MARK: - UI synchronisation

    /// Long compositions defer typo repair to keep each keystroke fast. If the user pauses while
    /// still composing, run the full repair query once and refresh the candidate panel.
    private func scheduleDeferredTypoRepair() {
        typoRepairGeneration += 1
        let generation = typoRepairGeneration
        let raw = engine.raw
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) { [weak self] in
            guard let self, self.typoRepairGeneration == generation,
                  self.engine.isComposing, self.engine.hasPendingTypoRepair,
                  self.engine.raw == raw,
                  let url = Bundle.main.url(forResource: "dict", withExtension: "bin") else { return }
            let typoBonuses = Shared.userModel.typoBonusSnapshot()
            DeferredTypoRepairWorker.repair(owner: self.typoRepairOwner, generation: generation,
                                             raw: raw, dictionaryURL: url, typoBonuses: typoBonuses) { [weak self] repaired in
                guard let self, self.typoRepairGeneration == generation,
                      self.engine.isComposing, self.engine.hasPendingTypoRepair,
                      self.engine.raw == raw else { return }
                if self.engine.applyDeferredTypoRepairCandidates(repaired, for: raw) {
                    self.syncUI(client: self.client())
                }
            }
        }
    }

    private func invalidateDeferredTypoRepair() {
        typoRepairGeneration += 1
        DeferredTypoRepairWorker.invalidate(owner: typoRepairOwner, generation: typoRepairGeneration)
    }

    private func cancelDeferredTypoRepair() {
        typoRepairGeneration += 1
        DeferredTypoRepairWorker.cancel(owner: typoRepairOwner)
    }

    /// Mirrors the engine state into the client's marked text and the candidate panel.
    private func syncUI(client sender: Any!) {
        let textInput = self.textInput(from: sender)
        let noRange = NSRange(location: NSNotFound, length: 0)
        if engine.isComposing {
            let marked = engine.markedText
            textInput?.setMarkedText(
                marked,
                selectionRange: NSRange(location: (marked as NSString).length, length: 0),
                replacementRange: noRange
            )
            let page = engine.pageCandidates
            if page.isEmpty {
                hideCandidates()   // marked text still shows the raw input
            } else {
                showCandidates(page)
            }
        } else {
            textInput?.setMarkedText("", selectionRange: NSRange(location: 0, length: 0), replacementRange: noRange)
            hideCandidates()
        }
    }

    private func showCandidates(_ page: [Candidate]) {
        guard let panel = Shared.candidates else { return }
        Shared.panelOwner = self
        let words = page.map(\.word)
        // Capture the engine highlight before touching IMKCandidates: setCandidateData/show can
        // synchronously report selectionChanged with the panel's old first item, which must not
        // reset the engine's highlight (otherwise ←/→ navigation snaps back to the first item).
        let index = engine.highlightedInPage
        isSyncingCandidates = true
        panel.setCandidateData(words)
        panel.show(IMKCandidatesLocationHint(kIMKLocateCandidatesBelowHint))
        if words.indices.contains(index) {
            let identifier = panel.candidateStringIdentifier(words[index])
            _ = panel.selectCandidate(withIdentifier: identifier)
        }
        isSyncingCandidates = false
        debugLog("showCandidates highlighted=\(engine.highlighted) index=\(index)")
    }

    private func hideCandidates() {
        if Shared.panelOwner === self { Shared.panelOwner = nil }
        Shared.hideCandidates()
    }

    /// Inserts a finished word into the client and tears down the composition UI.
    /// The engine has already reset itself and recorded the word in the user model.
    private func commitWord(_ word: String, to sender: Any!) {
        invalidateDeferredTypoRepair()
        Shared.hasUnsavedSelections = true
        hideCandidates()
        guard let textInput = textInput(from: sender) else { return }
        let noRange = NSRange(location: NSNotFound, length: 0)
        // Committing via insertText replaces whatever marked text the client is showing.
        textInput.insertText(word, replacementRange: noRange)
        // Normally insertText already replaced the marked text; if the client still reports
        // marked text (or we cleared nothing), make sure nothing is left behind.
        if textInput.markedRange().location != NSNotFound {
            textInput.setMarkedText("", selectionRange: NSRange(location: 0, length: 0), replacementRange: noRange)
        }
    }

    private func textInput(from sender: Any!) -> IMKTextInput? {
        if let input = sender as? IMKTextInput { return input }
        return client()
    }

    /// Moves the engine's highlight to an absolute candidate index inside the current page
    /// using only the engine's public key commands.
    private func moveHighlight(to target: Int) {
        let last = max(0, engine.candidates.count - 1)
        let clamped = min(max(0, target), last)
        if engine.highlighted < clamped {
            for _ in engine.highlighted..<clamped {
                guard case .consumed = engine.handle(.moveRight) else { break }
            }
        } else if engine.highlighted > clamped {
            for _ in clamped..<engine.highlighted {
                guard case .consumed = engine.handle(.moveLeft) else { break }
            }
        }
    }

    // MARK: - Candidate panel callbacks (mouse)

    /// Called when the user clicks a candidate in the panel.
    override func candidateSelected(_ candidateString: NSAttributedString!) {
        if Shared.panelOwner !== self, let owner = Shared.panelOwner {
            owner.candidateSelected(candidateString)
            return
        }
        guard engine.isComposing else {
            hideCandidates()
            return
        }
        let page = engine.pageCandidates
        let selected = candidateString?.string ?? ""
        if let index = page.firstIndex(where: { $0.word == selected }) {
            // Drive the engine so the choice is committed and recorded in the user model.
            moveHighlight(to: engine.page * InputEngine.pageSize + index)
            if case .commit(let word) = engine.handle(.space) {
                commitWord(word, to: client())
            }
        } else if !selected.isEmpty {
            // The panel reported a string that is not on the current page; commit it as-is.
            Shared.userModel.record(selected)
            engine.reset()
            commitWord(selected, to: client())
        } else if case .commit(let word) = engine.handle(.space) {
            commitWord(word, to: client())
        }
        hideCandidates()
    }

    /// Called when the hovered candidate in the panel changes, so Space commits what the user pointed at.
    override func candidateSelectionChanged(_ candidateString: NSAttributedString!) {
        if isSyncingCandidates {
            debugLog("candidateSelectionChanged ignored during panel sync")
            return
        }
        if Shared.panelOwner !== self, let owner = Shared.panelOwner {
            owner.candidateSelectionChanged(candidateString)
            return
        }
        guard engine.isComposing, let selected = candidateString?.string else { return }
        let page = engine.pageCandidates
        guard let index = page.firstIndex(where: { $0.word == selected }) else { return }
        moveHighlight(to: engine.page * InputEngine.pageSize + index)
        debugLog("candidateSelectionChanged highlighted=\(engine.highlighted)")
    }

    // MARK: - Session lifecycle

    override func activateServer(_ sender: Any!) {
        invalidateDeferredTypoRepair()
        super.activateServer(sender)
        debugLog("activateServer client=\(textInput(from: sender)?.bundleIdentifier() ?? "?")")
        engine.reset()
        engine.endSession()
        hideCandidates()
    }

    override func deactivateServer(_ sender: Any!) {
        cancelDeferredTypoRepair()
        let input = textInput(from: sender)
        // Make sure the client is not left showing marked text for a composition we are dropping.
        if engine.isComposing || (input?.markedRange().location ?? NSNotFound) != NSNotFound {
            input?.setMarkedText("", selectionRange: NSRange(location: 0, length: 0), replacementRange: NSRange(location: NSNotFound, length: 0))
        }
        engine.reset()
        engine.endSession()
        hideCandidates()
        Shared.flushIfNeeded()
        super.deactivateServer(sender)
    }

    override func inputControllerWillClose() {
        cancelDeferredTypoRepair()
        engine.reset()
        hideCandidates()
        Shared.flushIfNeeded()
        super.inputControllerWillClose()
    }

    /// The client asks us to end composition (e.g. the user clicked somewhere else in the text).
    override func commitComposition(_ sender: Any!) {
        invalidateDeferredTypoRepair()
        guard engine.isComposing else {
            hideCandidates()
            return
        }
        // Same semantics as Space: the highlighted candidate, or the literal letters if there are none.
        if case .commit(let word) = engine.handle(.space) {
            if let input = textInput(from: sender) {
                commitWord(word, to: input)
            } else {
                hideCandidates()
            }
        } else {
            engine.reset()
            hideCandidates()
        }
    }

    /// IMK tells us that any visible UI should be closed.
    override func hidePalettes() {
        invalidateDeferredTypoRepair()
        super.hidePalettes()
        hideCandidates()
    }
}
