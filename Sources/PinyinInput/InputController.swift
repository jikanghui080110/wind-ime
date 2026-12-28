import Cocoa
import InputMethodKit
import PinyinCore
import os

private let windDebugLogger = Logger(subsystem: "local.pinyininput.Wind", category: "debug")

/// Opt-in debug logging policy, read once when the process starts. The previous trigger
/// (`/tmp/wind-debug` existing) was removed because /tmp is world-writable: any local user could
/// create it and cause .public unified-log entries to record the user's typed text.
private enum WindDebugLog {
    static let isEnabled: Bool = ProcessInfo.processInfo.environment["PINYIN_DEBUG_LOG"] == "1"
}

/// Performs only dictionary decoding off the main thread using the process-wide Shared.dictionary.
///
/// Thread-safety invariant (must stay true if this code is changed):
/// - PinyinDictionary model tables are immutable after loading.
/// - The request decodes without reading or writing `sentencePathCache`. Diagnostic sinks must
///   remain nil on Shared.dictionary while the worker runs.
/// - Mutable UserModel state is never touched here; the request captures values on the main thread.
/// - The serial queue bounds background CPU/memory use to one repair decode at a time, and stale
///   queued work is skipped before decoding starts.
private enum DeferredTypoRepairWorker {
    private static let queue = DispatchQueue(label: "local.pinyininput.Wind.deferred-typo", qos: .userInitiated)
    private static let tokenLock = NSLock()
    private static var latestGeneration: [UUID: Int] = [:]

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

    static func repair(owner: UUID, generation: Int, request: InputEngine.DeferredTypoRepairRequest,
                       dictionary: PinyinDictionary, completion: @escaping ([Candidate]) -> Void) {
        invalidate(owner: owner, generation: generation)
        queue.async {
            tokenLock.lock()
            let isCurrent = latestGeneration[owner] == generation
            tokenLock.unlock()
            guard isCurrent else { return }
            let candidates = request.decode(using: dictionary)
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
    private static weak var activeController: InputController?
    private let engine = InputEngine(dictionary: Shared.dictionary, userModel: Shared.userModel)
    let panelOwnershipToken = UUID()
    private var punctuation = PunctuationConverter()
    private var typoRepairGeneration = 0
    private let typoRepairOwner = UUID()
    /// Minted on every render, including a redraw with the same candidate texts.
    private var candidatePresentation: UUID?

    /// Logs non-sensitive metadata only. Sensitive text (typed characters, raw pinyin, candidate
    /// words, client bundle ids) must use the structured `log...` helpers with `privacy: .private`
    /// or be omitted; public fields are limited to metadata such as key codes, command types,
    /// counts and highlight indices. Disabled unless PINYIN_DEBUG_LOG=1 at process start.
    private func debugLog(_ message: @autoclosure () -> String) {
        guard WindDebugLog.isEnabled else { return }
        let text = message()
        windDebugLogger.log("Wind[dbg]: \(text, privacy: .public)")
    }

    private static func commandKind(_ command: KeyCommand) -> String {
        switch command {
        case .letter: return "letter"
        case .separator: return "separator"
        case .backspace: return "backspace"
        case .space: return "space"
        case .enter: return "enter"
        case .escape: return "escape"
        case .digit: return "digit"
        case .previousPage: return "previousPage"
        case .nextPage: return "nextPage"
        case .moveLeft: return "moveLeft"
        case .moveRight: return "moveRight"
        case .other: return "other"
        }
    }

    private static func outputKind(_ output: EngineOutput) -> String {
        switch output {
        case .consumed: return "consumed"
        case .commit: return "commit"
        case .commitThenPassThrough: return "commitThenPassThrough"
        case .passThrough: return "passThrough"
        }
    }

    private func logKeyEvent(_ event: NSEvent, clientID: String) {
        guard WindDebugLog.isEnabled else { return }
        windDebugLogger.log("Wind[dbg]: keyDown keyCode=\(event.keyCode, privacy: .public) chars=\(event.characters ?? "nil", privacy: .private) ignor=\(event.charactersIgnoringModifiers ?? "nil", privacy: .private) flags=\(event.modifierFlags.rawValue, privacy: .public) client=\(clientID, privacy: .private) composing=\(self.engine.isComposing, privacy: .public)")
    }

    private func logEngineOutput(_ command: KeyCommand, _ output: EngineOutput) {
        guard WindDebugLog.isEnabled else { return }
        windDebugLogger.log("Wind[dbg]: command=\(Self.commandKind(command), privacy: .public) outputKind=\(Self.outputKind(output), privacy: .public) output=\(String(describing: output), privacy: .private) raw=\(self.engine.raw, privacy: .private) top=\(self.engine.candidates.first?.word ?? "-", privacy: .private) candidateCount=\(self.engine.candidates.count, privacy: .public) highlighted=\(self.engine.highlighted, privacy: .public)")
    }

    // MARK: - Key events

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event, event.type == .keyDown else { return false }
        invalidateDeferredTypoRepair()

        logKeyEvent(event, clientID: textInput(from: sender)?.bundleIdentifier() ?? "?")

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
        logEngineOutput(command, output)
        switch output {
        case .passThrough:
            return false
        case .consumed:
            syncUI(client: sender)
            if engine.canRequestDeferredTypoRepair {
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
                  Self.activeController == nil || Self.activeController === self,
                  self.engine.isComposing, self.engine.canRequestDeferredTypoRepair,
                  self.engine.raw == raw else { return }
            // The worker shares Shared.dictionary and may only read immutable model tables.
            // If diagnostic sinks were installed on the dictionary (offline CLI tools only),
            // skip the background path; Space still runs the synchronous repair fallback.
            guard Shared.dictionary.featureSink == nil,
                  Shared.dictionary.sentenceRecallSink == nil else { return }
            guard let request = self.engine.deferredTypoRepairRequest() else { return }
            DeferredTypoRepairWorker.repair(owner: self.typoRepairOwner, generation: generation,
                                            request: request, dictionary: Shared.dictionary) { [weak self] repaired in
                guard let self, self.typoRepairGeneration == generation,
                      Self.activeController == nil || Self.activeController === self,
                      self.engine.isComposing, Shared.panelOwner == nil || Shared.panelOwner === self,
                      self.engine.raw == raw else { return }
                if self.engine.applyDeferredTypoRepair(repaired, from: request) {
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
        let presentation = UUID()
        candidatePresentation = presentation
        let textInput = self.textInput(from: sender)
        let noRange = NSRange(location: NSNotFound, length: 0)
        if engine.isComposing {
            let marked = engine.markedText
            textInput?.setMarkedText(
                marked,
                selectionRange: NSRange(location: (marked as NSString).length, length: 0),
                replacementRange: noRange
            )
            guard candidatePresentation == presentation else { return }
            let page = engine.pageCandidates
            if page.isEmpty {
                hideCandidates()   // marked text still shows the raw input
            } else {
                showCandidates(page, for: presentation, client: textInput)
            }
        } else {
            textInput?.setMarkedText("", selectionRange: NSRange(location: 0, length: 0), replacementRange: noRange)
            if candidatePresentation == presentation { hideCandidates() }
        }
    }

    private func showCandidates(_ page: [Candidate], for presentation: UUID, client: IMKTextInput?) {
        guard Self.activeController === self, let client else {
            hideCandidates()
            return
        }
        var anchor = NSRect.zero
        _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &anchor)
        // Client queries can call back into the controller. Do not replace a newer presentation.
        guard candidatePresentation == presentation, Self.activeController === self,
              engine.isComposing else { return }
        let panel = Shared.candidates
        Shared.claimCandidates(owner: self)
        panel.show(words: page.map(\.word), highlighted: engine.highlightedInPage, anchor: anchor,
                   onHover: { [weak self] index in self?.hoverCandidate(at: index, in: presentation) },
                   onClick: { [weak self] index in
                       self?.clickCandidate(at: index, in: presentation, client: client)
                   })
        debugLog("showCandidates highlighted=\(engine.highlighted) index=\(engine.highlightedInPage)")
    }

    private func hideCandidates() {
        candidatePresentation = nil
        Shared.hideCandidates(owner: self)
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

    // MARK: - Candidate panel callbacks (mouse)

    // IMK supplies only text here: it cannot prove the display, client, or input round that
    // originated the callback, or distinguish a programmatic selection change from a hover.
    // Wind's panel instead delivers events from its own cells, scoped to a single presentation.
    override func candidateSelected(_ candidateString: NSAttributedString!) {}
    override func candidateSelectionChanged(_ candidateString: NSAttributedString!) {}

    private func engineIndex(for index: Int, in presentation: UUID) -> Int? {
        guard candidatePresentation == presentation, Self.activeController === self,
              Shared.panelOwner === self, engine.isComposing,
              engine.pageCandidates.indices.contains(index) else { return nil }
        return engine.page * InputEngine.pageSize + index
    }

    private func hoverCandidate(at index: Int, in presentation: UUID) {
        guard let absoluteIndex = engineIndex(for: index, in: presentation) else { return }
        if engine.highlightCandidate(at: absoluteIndex) {
            invalidateDeferredTypoRepair()
            Shared.candidates.highlight(index)
        }
    }

    private func clickCandidate(at index: Int, in presentation: UUID, client: IMKTextInput) {
        guard let absoluteIndex = engineIndex(for: index, in: presentation),
              case .commit(let word) = engine.selectCandidate(at: absoluteIndex) else { return }
        commitWord(word, to: client)
    }

    // MARK: - Session lifecycle

    override func activateServer(_ sender: Any!) {
        if let prior = Self.activeController, prior !== self { prior.cancelDeferredTypoRepair() }
        candidatePresentation = nil
        Self.activeController = self
        invalidateDeferredTypoRepair()
        super.activateServer(sender)
        if WindDebugLog.isEnabled {
            let clientID = textInput(from: sender)?.bundleIdentifier() ?? "?"
            windDebugLogger.log("Wind[dbg]: activateServer client=\(clientID, privacy: .private)")
        }
        engine.reset()
        engine.endSession()
        // A newly active controller supersedes whichever controller owned the shared panel.
        Shared.hideCandidates()
    }

    override func deactivateServer(_ sender: Any!) {
        if Self.activeController === self { Self.activeController = nil }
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
        if Self.activeController === self { Self.activeController = nil }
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

    /// Dismiss this controller's panel if it owns it. The IMK declaration only says that visible
    /// UI should close; it does not establish that a callback to a non-owner should dismiss UI
    /// currently owned by another client. activateServer remains the explicit global switch.
    override func hidePalettes() {
        invalidateDeferredTypoRepair()
        super.hidePalettes()
        hideCandidates()
    }

    deinit {
        // Release a panel this controller still owns, then remove our UUID entry from the
        // worker's generation table when the client goes away.
        hideCandidates()
        cancelDeferredTypoRepair()
    }
}
