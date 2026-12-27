import Foundation

/// Logical key input, independent of AppKit so the engine can be driven from a terminal.
public enum KeyCommand: Equatable {
    case letter(Character)
    case separator        // '
    case backspace
    case space
    case enter
    case escape
    case digit(Int)       // 1...9
    case previousPage
    case nextPage
    case moveLeft
    case moveRight
    case other            // any other key pressed while composing
}

public enum EngineOutput: Equatable {
    case consumed          // key handled; UI should refresh marked text and candidates
    case commit(String)    // insert text, composition cleared
    case commitThenPassThrough(String) // insert text, then let the original key reach the app
    case passThrough       // not handled; app should receive the key
}

/// Composition state machine: raw letters -> marked text + paged candidates -> committed word.
public final class InputEngine {
    public static let pageSize = 9

    private let dictionary: PinyinDictionary
    private let userModel: UserModel?

    public private(set) var raw: String = ""
    public private(set) var candidates: [Candidate] = []
    public private(set) var highlighted: Int = 0

    public init(dictionary: PinyinDictionary, userModel: UserModel? = nil) {
        self.dictionary = dictionary
        self.userModel = userModel
    }

    public var isComposing: Bool { !raw.isEmpty }

    /// Text shown in the app as marked (pre-edit) text, e.g. "nihao" -> "ni'hao".
    public var markedText: String {
        guard !raw.isEmpty else { return "" }
        var display = Pinyin.displayForm(raw, syllables: dictionary.syllables) ?? raw
        if raw.hasSuffix("'"), !display.hasSuffix("'") { display += "'" }
        return display
    }

    public var pageCount: Int {
        max(1, (candidates.count + InputEngine.pageSize - 1) / InputEngine.pageSize)
    }

    public var page: Int { highlighted / InputEngine.pageSize }

    public var pageCandidates: [Candidate] {
        let start = page * InputEngine.pageSize
        guard start < candidates.count else { return [] }
        let end = min(start + InputEngine.pageSize, candidates.count)
        return Array(candidates[start..<end])
    }

    public var highlightedInPage: Int { highlighted - page * InputEngine.pageSize }

    public var highlightedWord: String? {
        candidates.indices.contains(highlighted) ? candidates[highlighted].word : nil
    }

    /// Raw letters without separators, used when committing a literal (English/Enter).
    public var literalText: String {
        raw.replacingOccurrences(of: "'", with: "")
    }

    /// Globally unique token for the current composition so the shared dictionary's DP cache
    /// can never be reused across different InputEngine instances/clients.
    private static let decodeSessionLock = NSLock()
    private static var nextDecodeSessionValue = 0
    private static func makeDecodeSession() -> Int {
        decodeSessionLock.lock()
        defer { decodeSessionLock.unlock() }
        nextDecodeSessionValue += 1
        return nextDecodeSessionValue
    }
    private var decodeSession = InputEngine.makeDecodeSession()

    public func reset() {
        raw = ""
        candidates = []
        highlighted = 0
        pendingTypoRepair = false
        decodeSession = InputEngine.makeDecodeSession()
        dictionary.clearSentencePathCache()
    }

    /// Long compositions skip typo repair during each keystroke (it decodes several repaired
    /// sentence variants) and run it once after a brief pause, or before Space commits the top
    /// candidate. This keeps typing responsive without losing the repair.
    private var pendingTypoRepair = false
    public var hasPendingTypoRepair: Bool { pendingTypoRepair }
    // Keep multi-variant typo decoding out of the 10–19 letter interactive
    // range, where it can multiply the cost of an otherwise normal query.
    // Short typo repairs still happen immediately; longer ones run on pause
    // or before Space commits.
    private static let deferredTypoRepairLetterThreshold = 9

    private func letterCount(_ text: String) -> Int {
        text.reduce(0) { $0 + ($1 == "'" ? 0 : 1) }
    }

    public func handle(_ command: KeyCommand) -> EngineOutput {
        switch command {
        case .letter(let ch):
            guard ch.isASCII, ch.isLetter else { return handle(.other) }
            // The input method is Chinese-only: any letter starts (or extends) a composition.
            raw.append(Character(ch.lowercased()))
            let deferRepair = letterCount(raw) > InputEngine.deferredTypoRepairLetterThreshold
            pendingTypoRepair = deferRepair
            refresh(repairTypos: !deferRepair)
            return .consumed

        case .separator:
            if raw.isEmpty { return .passThrough }
            if raw.hasSuffix("'") { return .consumed }
            raw.append("'")
            pendingTypoRepair = false
            refresh()
            return .consumed

        case .backspace:
            if raw.isEmpty { return .passThrough }
            raw.removeLast()
            if raw.last == "'" { raw.removeLast() }
            if raw.isEmpty {
                reset()
            } else {
                let deferRepair = letterCount(raw) > InputEngine.deferredTypoRepairLetterThreshold
                pendingTypoRepair = deferRepair
                refresh(repairTypos: !deferRepair)
            }
            return .consumed

        case .space:
            if raw.isEmpty { return .passThrough }
            if pendingTypoRepair, highlighted == 0 {
                pendingTypoRepair = false
                refresh(repairTypos: true)
            }
            if candidates.indices.contains(highlighted) {
                return commit(candidates[highlighted].word, chosen: candidates[highlighted])
            }
            return commit(literalText)

        case .enter:
            if raw.isEmpty { return .passThrough }
            return commit(literalText)

        case .escape:
            if raw.isEmpty { return .passThrough }
            reset()
            return .consumed

        case .digit(let n):
            if raw.isEmpty { return .passThrough }
            guard n >= 1, n <= InputEngine.pageSize else { return .consumed }
            let index = page * InputEngine.pageSize + (n - 1)
            guard candidates.indices.contains(index) else { return .consumed }
            return commit(candidates[index].word, chosen: candidates[index])

        case .previousPage:
            if raw.isEmpty { return .passThrough }
            let target = max(0, page - 1)
            highlighted = min(target * InputEngine.pageSize, max(0, candidates.count - 1))
            return .consumed

        case .nextPage:
            if raw.isEmpty { return .passThrough }
            let target = min(pageCount - 1, page + 1)
            highlighted = min(target * InputEngine.pageSize, max(0, candidates.count - 1))
            return .consumed

        case .moveLeft:
            if raw.isEmpty { return .passThrough }
            highlighted = max(0, highlighted - 1)
            return .consumed

        case .moveRight:
            if raw.isEmpty { return .passThrough }
            highlighted = min(max(0, candidates.count - 1), highlighted + 1)
            return .consumed

        case .other:
            if raw.isEmpty { return .passThrough }
            if pendingTypoRepair, highlighted == 0 {
                pendingTypoRepair = false
                refresh(repairTypos: true)
            }
            let word = highlightedWord ?? literalText
            let chosen = candidates.indices.contains(highlighted) ? candidates[highlighted] : nil
            remember(word, chosen: chosen)
            reset()
            return .commitThenPassThrough(word)
        }
    }

    /// Runs the deferred typo-repair query for a long composition (called after a short pause in
    /// InputController). Returns true when it changed the candidate list, so the UI can refresh.
    @discardableResult
    public func applyDeferredTypoRepair() -> Bool {
        guard isComposing, pendingTypoRepair else { return false }
        pendingTypoRepair = false
        let previousTop = candidates.first?.word
        let oldHighlight = highlighted
        refresh(repairTypos: true)
        if oldHighlight != 0 {
            highlighted = min(oldHighlight, max(0, candidates.count - 1))
        }
        return candidates.first?.word != previousTop
    }

    /// Applies candidates produced by an isolated background dictionary for this exact
    /// composition. The caller must check its request generation before calling this method.
    /// Repaired candidates are appended at the end of the first page so they are visible
    /// without displacing the existing personalized candidate order.
    @discardableResult
    public func applyDeferredTypoRepairCandidates(_ repaired: [Candidate], for expectedRaw: String) -> Bool {
        guard isComposing, pendingTypoRepair, raw == expectedRaw else { return false }
        let previousCandidates = candidates
        let highlightedWord = highlightedWord
        let existingWords = Set(candidates.map(\.word))
        let admitted = repaired
            .filter { $0.typoVariant != nil && !existingWords.contains($0.word) }
            .sorted { a, b in a.score != b.score ? a.score > b.score : a.word < b.word }
        // Keep the synchronous commit fallback available. Worker candidates do not carry the
        // live engine's context and choice bonuses, so they must not suppress exact Space repair.
        guard !admitted.isEmpty else { return false }
        // Worker scores do not include the live engine's user/context bonuses. Keep every
        // existing candidate in its original order and place repairs after the visible page.
        let insertionIndex = min(InputEngine.pageSize - 1, candidates.count)
        candidates.insert(contentsOf: admitted, at: insertionIndex)
        if candidates.count > 120 { candidates.removeLast(candidates.count - 120) }
        if let highlightedWord, let selected = candidates.firstIndex(where: { $0.word == highlightedWord }) {
            highlighted = selected
        } else {
            highlighted = 0
        }
        return candidates != previousCandidates
    }

    private func commit(_ word: String, chosen: Candidate? = nil) -> EngineOutput {
        let output = word.isEmpty ? literalText : word
        remember(output, chosen: chosen)
        reset()
        return .commit(output)
    }

    // MARK: - Learning

    /// Recent commits of this session, used to learn phrases the user builds chunk by chunk
    /// and word pairs from the trailing word of one commit to the leading word of the next.
    private struct RecentCommit {
        let letters: String
        let text: String
        let lastWord: String?
        let time: Date
    }
    private var recentCommits: [RecentCommit] = []
    private let phraseJoinInterval: TimeInterval = 60

    /// Sentence-local context for 上下文调频: the last CJK character and the word-bigram id of
    /// the last committed word/chunk, used to rank the next candidate or sentence. Cleared by
    /// punctuation/Latin/space and ignored after `contextLifetime`.
    private var contextScalar: UInt32 = 0
    private var contextPreviousScalar: UInt32 = 0
    private var contextWordId: Int32 = -1
    private var contextStamp: Date?
    private let contextLifetime: TimeInterval = 60
    /// Document topic context: CJK runs from up to 256 characters before the cursor, kept
    /// across punctuation within the same text field and used for the topic cache (words that
    /// already occurred in the current document get a ranking lift later on). It survives for
    /// `documentContextLifetime` and is cleared on session/field changes.
    private var contextRuns: [[Character]] = []
    private var contextNgrams: Set<String> = []
    private var documentStamp: Date?
    /// True after punctuation/cursor context with a non-CJK tail: the next commit starts a new
    /// CJK run instead of continuing the previous one, so topic n-grams never cross punctuation.
    private var startsNewContextRun = false
    private let documentContextLifetime: TimeInterval = 600
    private static let documentContextMaxCharacters = 256
    private static let documentNgramMaxLength = 4

    /// Called when the text context goes away, so picks from different apps are never joined.
    public func endSession() {
        recentCommits.removeAll()
        clearContext()
    }

    /// Drops all remembered context (sentence-local and document topic), e.g. on session change.
    public func clearContext() {
        contextScalar = 0
        contextPreviousScalar = 0
        contextWordId = -1
        contextRuns.removeAll()
        contextNgrams.removeAll()
        contextStamp = nil
        documentStamp = nil
        startsNewContextRun = false
    }

    /// Breaks only the sentence-local context (trained trigram / word-bigram / personal choice
    /// context), as punctuation does. The document topic cache survives so words and names
    /// already mentioned earlier in the same text field stay available to later clauses.
    public func breakSentenceContext() {
        contextScalar = 0
        contextPreviousScalar = 0
        contextWordId = -1
        contextStamp = nil
        startsNewContextRun = true
    }

    private static func isCJK(_ scalar: UnicodeScalar) -> Bool {
        scalar.value >= 0x3400 && scalar.value <= 0x9FFF
    }

    /// Splits text into contiguous CJK runs (punctuation/Latin/whitespace break a run, so topic
    /// n-grams never span across a comma or a space).
    private static func cjkRuns(in text: String) -> [[Character]] {
        var runs: [[Character]] = []
        var current: [Character] = []
        for scalar in text.unicodeScalars {
            if isCJK(scalar) {
                current.append(Character(String(scalar)))
            } else if !current.isEmpty {
                runs.append(current)
                current.removeAll(keepingCapacity: true)
            }
        }
        if !current.isEmpty { runs.append(current) }
        return runs
    }

    private static func trimRuns(_ runs: [[Character]], maxChars: Int) -> [[Character]] {
        var remaining = maxChars
        var result: [[Character]] = []
        for run in runs.reversed() where remaining > 0 {
            if run.count <= remaining {
                result.append(run)
                remaining -= run.count
            } else {
                result.append(Array(run.suffix(remaining)))
                remaining = 0
            }
        }
        return result.reversed()
    }

    private static func makeNgrams(fromRuns runs: [[Character]]) -> Set<String> {
        var result = Set<String>()
        for run in runs where run.count >= 2 {
            for i in 0..<run.count {
                let maxLen = min(documentNgramMaxLength, run.count - i)
                if maxLen < 2 { continue }
                for len in 2...maxLen {
                    result.insert(String(run[i..<(i + len)]))
                }
            }
        }
        return result
    }

    /// Last `maxChars` CJK characters in the current uninterrupted run.
    private func contextSuffix(_ maxChars: Int) -> String {
        guard let run = contextRuns.last else { return "" }
        return String(run.suffix(maxChars))
    }

    /// Updates the context from the real text before the cursor (read from the client app),
    /// as mainstream IMEs do.
    /// - Sentence-local context (previous 1–2 characters, previous word) is only set when the
    ///   character immediately before the cursor is CJK; punctuation/Latin breaks it rather
    ///   than pretending the earlier Chinese character is adjacent.
    /// - Document topic context is built from up to 256 CJK characters before the cursor in
    ///   contiguous CJK runs, regardless of trailing punctuation, so earlier terms keep helping
    ///   later clauses of the same field. If there is no CJK at all, everything is cleared.
    public func updateContext(before text: String) {
        let runs = InputEngine.trimRuns(InputEngine.cjkRuns(in: text),
                                        maxChars: InputEngine.documentContextMaxCharacters)
        guard !runs.isEmpty else {
            clearContext()
            return
        }
        let now = Date()
        contextRuns = runs
        contextNgrams = InputEngine.makeNgrams(fromRuns: runs)
        documentStamp = now
        let scalars = text.unicodeScalars
        if let last = scalars.last, InputEngine.isCJK(last) {
            contextScalar = last.value
            let previous = scalars.dropLast().last
            contextPreviousScalar = previous.flatMap { InputEngine.isCJK($0) ? $0.value : nil } ?? 0
            contextWordId = dictionary.contextWordId(forEndingOf: text)
            contextStamp = now
            startsNewContextRun = false
        } else {
            breakSentenceContext()
        }
    }

    /// Extends the cached document context with text just committed by the user.
    private func extendContextCache(with output: String) {
        var newRuns = InputEngine.cjkRuns(in: output)
        guard !newRuns.isEmpty else { return }
        // Consecutive commits continue the same CJK run; after punctuation (startsNewContextRun)
        // the commit starts a fresh run so topic n-grams never span across the punctuation.
        if !startsNewContextRun, !contextRuns.isEmpty {
            contextRuns[contextRuns.count - 1].append(contentsOf: newRuns.removeFirst())
        }
        contextRuns.append(contentsOf: newRuns)
        startsNewContextRun = false
        contextRuns = InputEngine.trimRuns(contextRuns,
                                           maxChars: InputEngine.documentContextMaxCharacters)
        contextNgrams = InputEngine.makeNgrams(fromRuns: contextRuns)
        documentStamp = Date()
    }

    private func lastWordText(of text: String) -> String? {
        guard let wordModel = dictionary.wordModel else { return nil }
        let id = dictionary.contextWordId(forEndingOf: text)
        guard id >= 0 else { return nil }
        let word = wordModel.wordText(id)
        return word.isEmpty ? nil : word
    }

    private func firstWordText(of text: String) -> String? {
        guard let wordModel = dictionary.wordModel else { return nil }
        let chars = Array(text)
        guard chars.count >= 2 else { return nil }
        let maxLen = min(8, chars.count)
        for len in stride(from: maxLen, through: 2, by: -1) {
            let prefix = String(chars[0..<len])
            if wordModel.wordId(prefix) >= 0 { return prefix }
        }
        return nil
    }

    /// Feeds the user's choice into the learning model: overall word frequency, the per-input
    /// choice memory ("for this pinyin, the user picked this candidate"), and self-learned
    /// phrases built by committing several chunks in a row (搞 + 了 -> 搞了 with pinyin gaole).
    private func remember(_ output: String, chosen: Candidate? = nil) {
        guard !output.isEmpty else { return }
        // Capture the preceding context before it is replaced by this commit: it keys the
        // context-conditioned choice memory (小 + li -> 丽 vs other contexts).
        let previousContextForChoice: String = {
            guard contextScalar != 0, let stamp = contextStamp,
                  Date().timeIntervalSince(stamp) <= contextLifetime else { return "" }
            return contextSuffix(2)
        }()
        // Remember the last CJK characters / word of what was committed so the next query can
        // rank candidates with the preceding text as context (上下文调频), including the second
        // last character for the trigram grammar model.
        let cjk = Array(output.unicodeScalars.filter { $0.value >= 0x3400 && $0.value <= 0x9FFF })
        if let lastCJK = cjk.last {
            let oldActive = contextStamp.map { Date().timeIntervalSince($0) <= contextLifetime } ?? false
            if cjk.count >= 2 {
                contextPreviousScalar = cjk[cjk.count - 2].value
            } else {
                contextPreviousScalar = oldActive ? contextScalar : 0
            }
            contextScalar = lastCJK.value
            contextWordId = dictionary.contextWordId(forEndingOf: output)
            contextStamp = Date()
            extendContextCache(with: output)
        } else {
            clearContext()
        }
        guard let userModel else { return }
        let rawKey = literalText
        let hasCJK = output.unicodeScalars.contains { $0.value >= 0x3400 && $0.value <= 0x9FFF }
        guard hasCJK, !rawKey.isEmpty else { return } // literal letters (Enter commit) teach nothing
        if !previousContextForChoice.isEmpty {
            userModel.recordContextChoice(previousContext: previousContextForChoice,
                                          raw: rawKey, text: output)
        }
        userModel.record(output)
        userModel.recordChoice(raw: rawKey, text: output)
        userModel.recordTextBigrams(output)
        // A picked typo-repaired candidate also teaches which adjacent-key slips this user makes.
        if let variant = chosen?.typoVariant {
            userModel.recordTypo(rawLetters: rawKey, variant: variant)
        }

        let now = Date()
        recentCommits.removeAll { now.timeIntervalSince($0.time) > phraseJoinInterval }
        if let previous = recentCommits.last {
            // Learn the word pair the way the decoder consumes it: trailing word of the previous
            // commit -> leading word of this commit (so committing a whole sentence still teaches
            // 公园 -> 散步 rather than only 我今天去公园 -> 散步). Keep the full-chunk pair too
            // when it differs, for two-word chunks that are their own phrase in the word model.
            let previousWord = previous.lastWord ?? previous.text
            if let nextWord = firstWordText(of: output) {
                userModel.recordWordPair(previous: previousWord, next: nextWord)
                if nextWord != output, output.count >= 2 {
                    userModel.recordWordPair(previous: previousWord, next: output)
                }
            } else if output.count >= 2 {
                userModel.recordWordPair(previous: previousWord, next: output)
            }
        }
        var combinedLetters = rawKey
        var combinedText = output
        for previous in recentCommits.reversed() {
            let nextLetters = previous.letters + combinedLetters
            let nextText = previous.text + combinedText
            if nextText.count > 8 || nextLetters.count > 40 { break }
            userModel.recordPhrase(pinyin: nextLetters, text: nextText)
            combinedLetters = nextLetters
            combinedText = nextText
        }
        recentCommits.append(RecentCommit(letters: rawKey, text: output,
                                          lastWord: lastWordText(of: output), time: now))
        if recentCommits.count > 4 {
            recentCommits.removeFirst(recentCommits.count - 4)
        }
    }

    private func refresh(repairTypos: Bool = true) {
        let now = Date()
        let contextActive = contextStamp.map { now.timeIntervalSince($0) <= contextLifetime } ?? false
        let documentActive = documentStamp.map { now.timeIntervalSince($0) <= documentContextLifetime } ?? false
        let ctxScalar = contextActive ? contextScalar : 0
        let ctxPrevScalar = contextActive ? contextPreviousScalar : 0
        let ctxWord = contextActive ? contextWordId : -1
        // Topic cache applies while a sentence-local context is active; the document n-grams
        // themselves were collected over the wider 256-character window and survive commas,
        // so once a word is committed in the new clause the topic cache resumes immediately.
        let ctxNgrams = contextActive && documentActive ? contextNgrams : []
        let ctxChoiceSuffix = contextActive && contextScalar != 0 ? contextSuffix(2) : ""
        if let userModel {
            let rawKey = raw
            let letters = UserModel.normalize(rawKey)
            candidates = dictionary.query(
                raw,
                boost: { [weak userModel] word in userModel?.boost(for: word) ?? 1.0 },
                choiceBonus: { [weak userModel] text in
                    guard let userModel else { return 0 }
                    var bonus = userModel.choiceBonus(raw: rawKey, text: text)
                    if !ctxChoiceSuffix.isEmpty {
                        bonus += userModel.contextChoiceBonus(previousContext: ctxChoiceSuffix,
                                                              raw: rawKey, text: text)
                    }
                    return bonus
                },
                typoBonus: { [weak userModel] typed, intended in userModel?.typoBonus(from: typed, to: intended) ?? 0 },
                userBigramBonus: { [weak userModel] previous, next in userModel?.userBigramBonus(previous, next) ?? 0 },
                userWordBigramBonus: { [weak userModel] previous, next in userModel?.wordPairBonus(previous: previous, next: next) ?? 0 },
                learnedPhrases: userModel.phrases(forPinyin: letters),
                contextScalar: ctxScalar, contextPreviousScalar: ctxPrevScalar, contextWordId: ctxWord,
                contextNgrams: ctxNgrams,
                repairTypos: repairTypos,
                decodeCacheToken: decodeSession
            )
        } else {
            candidates = dictionary.query(raw, contextScalar: ctxScalar,
                                          contextPreviousScalar: ctxPrevScalar, contextWordId: ctxWord,
                                          contextNgrams: ctxNgrams,
                                          repairTypos: repairTypos,
                                          decodeCacheToken: decodeSession)
        }
        // Keep the default and the first eight shortcuts. Do not move an
        // existing candidate or turn an invalid input into an automatic commit.
        if let userModel, !candidates.isEmpty, raw.utf8.count < 40,
           let phrase = userModel.phraseCompletion(for: raw),
           !candidates.contains(where: { $0.word == phrase.text }) {
            let completion = Candidate(word: phrase.text, plainKey: phrase.key,
                                       segKey: phrase.key, weight: 0,
                                       isAbbreviation: false, score: 0)
            candidates.insert(completion, at: min(InputEngine.pageSize - 1, candidates.count))
            if candidates.count > 120 { candidates.removeLast() }
        }
        highlighted = 0
    }
}
