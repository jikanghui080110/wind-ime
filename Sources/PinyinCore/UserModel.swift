import Foundation

/// Remembers how often each word was chosen so frequently picked words rank higher, and
/// remembers which candidate was picked for a given raw pinyin spelling so that the same
/// spelling offers that choice first next time ("active learning").
public final class UserModel {
    /// Immutable per-composition copy used by deferred decoding. It contains only the
    /// ranking data the live query reads, so the worker never touches this mutable model.
    struct QuerySnapshot {
        private let counts: [String: Int]
        private let choices: [String: [String: Int]]
        private let lastChoice: [String: String]
        private let phrases: [String: [String: Int]]
        private let typos: [String: Int]
        private let bigrams: [String: Int]
        private let lastUsed: [String: Double]
        private let wordBigrams: [String: [String: Int]]
        private let contextChoices: [String: [String: Int]]
        private let contextLastChoice: [String: String]
        private let timestamp: Double

        fileprivate init(model: UserModel, now: Date) {
            counts = model.counts
            choices = model.choices
            lastChoice = model.lastChoice
            phrases = model.phrases
            typos = model.typos
            bigrams = model.bigrams
            lastUsed = model.lastUsed
            wordBigrams = model.wordBigrams
            contextChoices = model.contextChoices
            contextLastChoice = model.contextLastChoice
            timestamp = now.timeIntervalSince1970
        }

        func boost(_ word: String) -> Double {
            UserModel.frequencyBoost(count: counts[word], stamp: lastUsed[word], now: timestamp)
        }

        func choiceBonus(normalizedRaw key: String, text: String) -> Double {
            UserModel.selectionBonus(count: choices[key]?[text], isLast: lastChoice[key] == text)
        }

        func lastPicked(normalizedRaw key: String) -> String? { lastChoice[key] }

        func hasChoice(normalizedRaw key: String, text: String) -> Bool {
            (choices[key]?[text] ?? 0) > 0
        }

        func contextChoiceBonus(key: String, text: String) -> Double {
            guard !key.isEmpty else { return 0 }
            return min(12, UserModel.selectionBonus(count: contextChoices[key]?[text],
                                                     isLast: contextLastChoice[key] == text))
        }

        func typoBonus(_ typed: Character, _ intended: Character) -> Double {
            UserModel.typoDiscount(count: typos["\(typed)\(intended)"])
        }

        func userBigramBonus(_ previous: UInt32, _ next: UInt32) -> Double {
            UserModel.characterPairBonus(previous, next, counts: bigrams)
        }

        func wordPairBonus(_ previous: String, _ next: String) -> Double {
            UserModel.wordPairScore(count: wordBigrams[previous]?[next])
        }

        func phrases(normalizedRaw key: String) -> [(text: String, count: Int)] {
            UserModel.sortedPhrases(phrases[key])
        }
    }

    public static var defaultURL: URL {
        if let override = ProcessInfo.processInfo.environment["PINYIN_USER_MODEL_PATH"], !override.isEmpty {
            return URL(fileURLWithPath: override)
        }
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        return base.appendingPathComponent("PinyinInput", isDirectory: true).appendingPathComponent("user.json")
    }

    private struct Stored: Codable {
        var version: Int
        var counts: [String: Int]
        var choices: [String: [String: Int]]
        var lastChoice: [String: String]
        /// Learned phrases: combined pinyin letters -> phrase text -> times built from consecutive picks
        var phrases: [String: [String: Int]]?
        /// Learned adjacent-key slips: "typed+intended" letter pair -> times a typo repair using it was picked
        var typos: [String: Int]?
        /// Personalized character bigrams from committed text ("前+后") -> count
        var bigrams: [String: Int]?
        /// Word -> Unix timestamp of its most recent selection (dynamic frequency recency)
        var lastUsed: [String: Double]?
        /// Personalized word/chunk bigrams: previous word -> next word -> count
        var wordBigrams: [String: [String: Int]]?
        /// Context-conditioned choices: "previous 2 CJK chars\u{1F}pinyin" -> candidate -> count
        var contextChoices: [String: [String: Int]]?
        var contextLastChoice: [String: String]?
    }

    private let url: URL?
    private var counts: [String: Int] = [:]
    /// raw pinyin letters -> chosen candidate text -> how many times it was picked for this input
    private var choices: [String: [String: Int]] = [:]
    /// raw pinyin letters -> most recently picked candidate text
    private var lastChoice: [String: String] = [:]
    /// learned phrases: combined pinyin letters -> phrase text (built from consecutive commits)
    private var phrases: [String: [String: Int]] = [:] {
        didSet { completionKeys = nil }
    }
    // Derived from the local phrase store. Loading or merging resets this cache.
    private var completionKeys: [String]?

    /// Offer one repeated phrase when only a short suffix is missing. Keys are
    /// normalized Latin letters. Bound the work for very common prefixes.
    func phraseCompletion(for prefix: String) -> (key: String, text: String)? {
        let length = prefix.utf8.count
        guard (5..<40).contains(length), !phrases.isEmpty, !prefix.contains("'") else { return nil }
        if completionKeys == nil {
            completionKeys = phrases.compactMap { key, values in
                values.values.contains(where: { $0 >= 2 }) ? key : nil
            }.sorted()
        }
        guard let keys = completionKeys, !keys.isEmpty else { return nil }
        var low = 0, high = keys.count
        while low < high {
            let mid = (low + high) / 2
            if keys[mid] <= prefix { low = mid + 1 } else { high = mid }
        }
        var best: (key: String, text: String, count: Int)?
        for key in keys[low..<min(low + 32, keys.count)] {
            guard key.hasPrefix(prefix) else { break }
            guard key.utf8.count - length <= min(5, length / 2), let words = phrases[key] else { continue }
            for (text, count) in words where count >= 2 && (3...8).contains(text.count) {
                if let prior = best {
                    if prior.count > count { continue }
                    if prior.count == count {
                        if prior.key.utf8.count < key.utf8.count { continue }
                        if prior.key.utf8.count == key.utf8.count && prior.text <= text { continue }
                    }
                }
                best = (key, text, count)
            }
        }
        guard let winner = best else { return nil }
        return (winner.key, winner.text)
    }
    /// typed+intended letter pair (e.g. "bh" for b typed instead of h) -> confirmed count
    private var typos: [String: Int] = [:]
    /// personalized character bigrams from committed text -> count
    private var bigrams: [String: Int] = [:]
    /// word -> Unix timestamp of its most recent selection
    private var lastUsed: [String: Double] = [:]
    /// personalized word/chunk pairs: previous word -> next word -> count
    private var wordBigrams: [String: [String: Int]] = [:]
    /// choices remembered for a specific preceding context: context+pinyin -> text -> count
    private var contextChoices: [String: [String: Int]] = [:]
    private var contextLastChoice: [String: String] = [:]
    private var saveWork: DispatchWorkItem?
    private let saveDelay: TimeInterval
    private(set) var rankingRevision = 0

    public init(url: URL? = UserModel.defaultURL, saveDelay: TimeInterval = 1.5) {
        self.url = url
        self.saveDelay = saveDelay
        load()
    }

    private func load() {
        guard let url, let data = try? Data(contentsOf: url) else { return }
        if let stored = try? JSONDecoder().decode(Stored.self, from: data) {
            counts = stored.counts
            choices = stored.choices
            lastChoice = stored.lastChoice
            phrases = stored.phrases ?? [:]
            typos = stored.typos ?? [:]
            bigrams = stored.bigrams ?? [:]
            lastUsed = stored.lastUsed ?? [:]
            wordBigrams = stored.wordBigrams ?? [:]
            contextChoices = stored.contextChoices ?? [:]
            contextLastChoice = stored.contextLastChoice ?? [:]
        } else if let legacy = try? JSONDecoder().decode([String: Int].self, from: data) {
            // Version 1 files were a flat word -> count map.
            counts = legacy
        }
    }

    /// Lowercased letters only, so "gao'le" and "gaole" share learning.
    public static func normalize(_ raw: String) -> String {
        String(raw.lowercased().filter { $0 >= "a" && $0 <= "z" })
    }

    /// Multiplier applied to a candidate's base frequency: how often the user picked the word,
    /// plus a recency bonus that decays with a one-week time constant (dynamic frequency
    /// adjustment: recently used words rank higher even before their count dominates).
    public func boost(for word: String) -> Double {
        Self.frequencyBoost(count: counts[word], stamp: lastUsed[word], now: Date().timeIntervalSince1970)
    }

    private static func frequencyBoost(count: Int?, stamp: Double?, now: Double) -> Double {
        guard let n = count, n > 0 else { return 1.0 }
        let frequency = 1.0 + 0.3 * log(1.0 + Double(n))
        guard let stamp, stamp > 0 else { return frequency }
        let age = now - stamp
        guard age >= 0 else { return frequency }
        let recency = exp(-age / (7 * 24 * 3600))
        return frequency * (1.0 + 0.4 * recency)
    }

    public func count(for word: String) -> Int {
        counts[word] ?? 0
    }

    public func record(_ word: String) {
        guard !word.isEmpty else { return }
        counts[word, default: 0] += 1
        lastUsed[word] = Date().timeIntervalSince1970
        scheduleSave()
    }

    /// Records the character bigrams of committed Chinese text, building the personalized
    /// language model: pairs the user has actually typed are boosted in later sentence decoding.
    public func recordTextBigrams(_ text: String) {
        let scalars = Array(text.unicodeScalars)
        guard scalars.count >= 2 else { return }
        var changed = false
        for i in 1..<scalars.count {
            let a = scalars[i - 1].value
            let b = scalars[i].value
            guard a >= 0x3400, a <= 0x9FFF, b >= 0x3400, b <= 0x9FFF else { continue }
            bigrams[UserModel.bigramKey(a, b), default: 0] += 1
            changed = true
        }
        if changed { scheduleSave() }
    }

    private static func bigramKey(_ a: UInt32, _ b: UInt32) -> String {
        String(UnicodeScalar(a) ?? "?") + String(UnicodeScalar(b) ?? "?")
    }

    /// Log-space bonus for a character pair that appears in the user's committed text.
    public func userBigramBonus(_ previous: UInt32, _ next: UInt32) -> Double {
        Self.characterPairBonus(previous, next, counts: bigrams)
    }

    private static func characterPairBonus(_ previous: UInt32, _ next: UInt32, counts: [String: Int]) -> Double {
        guard previous >= 0x3400, previous <= 0x9FFF, next >= 0x3400, next <= 0x9FFF else { return 0 }
        guard let n = counts[bigramKey(previous, next)], n > 0 else { return 0 }
        return min(10.0, 4.5 * log(1.0 + Double(n)))
    }

    public func userBigramCount(_ previous: UInt32, _ next: UInt32) -> Int {
        bigrams[UserModel.bigramKey(previous, next)] ?? 0
    }

    /// Records that the user committed `next` right after `previous` (whole words/chunks, each
    /// at least two characters). This builds a personalized word-pair model next to the
    /// character-bigram model, so repeated multi-character personal phrases rank first.
    public func recordWordPair(previous: String, next: String) {
        let a = previous.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = next.trimmingCharacters(in: .whitespacesAndNewlines)
        guard a.count >= 2, b.count >= 2, a != b else { return }
        wordBigrams[a, default: [:]][b, default: 0] += 1
        scheduleSave()
    }

    /// Log-space bonus for a word pair the user has committed consecutively before.
    /// Calibration: the first observation is deliberately gentle (≈0.69, ~half of the old
    /// 2.08 one-shot bonus) so a single accidental co-occurrence does not override a strong
    /// lexical preference; repeated confirmations grow quickly (n=2 ≈1.93, n=3 ≈2.70, n=5 ≈3.72,
    /// saturating at 5.0). This keeps habitual personal phrases strong while reducing the
    /// one-shot counterfactual harm measured in Tools/eval_adaptation.py.
    public func wordPairBonus(previous: String, next: String) -> Double {
        Self.wordPairScore(count: wordBigrams[previous]?[next])
    }

    private static func wordPairScore(count: Int?) -> Double {
        guard let n = count, n > 0 else { return 0 }
        let count = Double(n)
        return min(5.0, 1.0 * log(1.0 + count) + 1.2 * log(max(1.0, count)))
    }

    public func wordPairCount(previous: String, next: String) -> Int {
        wordBigrams[previous]?[next] ?? 0
    }

    // MARK: - Cross-device sync (manual export / merge)

    /// Writes the full user model to `url` (e.g. a file in iCloud Drive / Dropbox) using the
    /// same JSON format as the local store.
    public func export(to url: URL) throws {
        let stored = snapshot()
        let data = try JSONEncoder().encode(stored)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    /// Merges another exported user model into this one. Counters keep the larger value so
    /// syncing the same file back and forth does not double-count. Returns true when anything
    /// changed. The merged state is saved on the normal debounce schedule.
    @discardableResult
    public func merge(from url: URL) throws -> Bool {
        let data = try Data(contentsOf: url)
        let other = try JSONDecoder().decode(Stored.self, from: data)
        var changed = false
        func mergeInt(_ lhs: inout [String: Int], _ rhs: [String: Int]) {
            for (k, v) in rhs where v > (lhs[k] ?? 0) {
                lhs[k] = v
                changed = true
            }
        }
        func mergeNested(_ lhs: inout [String: [String: Int]], _ rhs: [String: [String: Int]]) {
            for (k, map) in rhs {
                var target = lhs[k] ?? [:]
                for (t, v) in map where v > (target[t] ?? 0) {
                    target[t] = v
                    changed = true
                }
                lhs[k] = target
            }
        }
        func mergeDouble(_ lhs: inout [String: Double], _ rhs: [String: Double]) {
            for (k, v) in rhs where v > (lhs[k] ?? 0) {
                lhs[k] = v
                changed = true
            }
        }
        mergeInt(&counts, other.counts)
        mergeNested(&choices, other.choices)
        for (k, v) in other.lastChoice where lastChoice[k] != v {
            lastChoice[k] = v
            changed = true
        }
        mergeNested(&phrases, other.phrases ?? [:])
        mergeInt(&typos, other.typos ?? [:])
        mergeInt(&bigrams, other.bigrams ?? [:])
        mergeDouble(&lastUsed, other.lastUsed ?? [:])
        mergeNested(&wordBigrams, other.wordBigrams ?? [:])
        mergeNested(&contextChoices, other.contextChoices ?? [:])
        for (k, v) in other.contextLastChoice ?? [:] where contextLastChoice[k] != v {
            contextLastChoice[k] = v
            changed = true
        }
        if changed { scheduleSave() }
        return changed
    }

    private func snapshot() -> Stored {
        Stored(version: 8, counts: counts, choices: choices, lastChoice: lastChoice,
               phrases: phrases, typos: typos, bigrams: bigrams, lastUsed: lastUsed,
               wordBigrams: wordBigrams, contextChoices: contextChoices,
               contextLastChoice: contextLastChoice)
    }

    /// Records that `text` was committed while the user had typed `raw`.
    public func recordChoice(raw: String, text: String) {
        let key = UserModel.normalize(raw)
        guard !key.isEmpty, !text.isEmpty, text.lowercased() != key else { return }
        recordChoice(normalizedRaw: key, text: text)
    }

    // Called only for an explicit, validated dictionary choice at a protected English key.
    func recordExactEnglishChoice(key: String, text: String) {
        recordChoice(normalizedRaw: key, text: text)
    }

    private func recordChoice(normalizedRaw key: String, text: String) {
        // The user changed their pick for this exact pinyin. Decay older candidates for the same
        // pinyin to 1 so the new choice (which also gets the latest-pick bonus) takes over at
        // once, even if the old candidate had been picked many times before. Picking the old
        // candidate again flips the preference back the same way.
        if let existing = choices[key] {
            for (other, count) in existing where other != text {
                choices[key]![other] = min(count, 1)
            }
        }
        choices[key, default: [:]][text, default: 0] += 1
        lastChoice[key] = text
        scheduleSave()
    }

    /// Log-space bonus for a candidate text that was picked for this exact raw input before.
    /// Zero when there is no history. Scales as 4·ln(1+count) (+0.5 for the most recent pick),
    /// so one selection (≈2.8) is already enough to overcome a typical homophone gap (~2) and
    /// flipping back simply means picking the other candidate once.
    public func choiceBonus(raw: String, text: String) -> Double {
        choiceBonus(normalizedRaw: UserModel.normalize(raw), text: text)
    }

    /// Same as `choiceBonus(raw:text:)` when the caller already normalized the raw input once
    /// for the current query (avoids repeating the allocation per candidate).
    func choiceBonus(normalizedRaw key: String, text: String) -> Double {
        Self.selectionBonus(count: choices[key]?[text], isLast: lastChoice[key] == text)
    }

    private static func selectionBonus(count: Int?, isLast: Bool) -> Double {
        guard let n = count, n > 0 else { return 0 }
        return 4.0 * log(1.0 + Double(n)) + (isLast ? 0.5 : 0.0)
    }

    public func choiceCount(raw: String, text: String) -> Int {
        choices[UserModel.normalize(raw)]?[text] ?? 0
    }

    func lastPicked(normalizedRaw key: String) -> String? { lastChoice[key] }

    // MARK: - Context-conditioned choices (上下文相关的选词记忆)

    /// Last `maxChars` non-whitespace characters of the text before the cursor, used as the
    /// context key for personal choices (e.g. the preceding word/character of the same sentence).
    public static func contextSuffix(_ text: String, maxChars: Int = 2) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        return String(trimmed.suffix(maxChars))
    }

    private static func contextChoiceKey(previousContext: String, raw: String) -> String {
        contextChoiceKey(previousContextSuffix: contextSuffix(previousContext),
                         normalizedRaw: normalize(raw))
    }

    /// Builds the context-choice key from an already extracted context suffix and normalized raw
    /// input, so a query can compute it once instead of per candidate.
    static func contextChoiceKey(previousContextSuffix suffix: String, normalizedRaw key: String) -> String {
        guard !suffix.isEmpty, !key.isEmpty else { return "" }
        return suffix + "\u{1F}" + key
    }

    /// Records that the user picked `text` for `raw` right after `previousContext`
    /// (for example 小 + li -> 丽). The same pinyin can have different habitual picks after
    /// different preceding words; this memory only applies when that context matches.
    public func recordContextChoice(previousContext: String, raw: String, text: String) {
        let key = UserModel.contextChoiceKey(previousContext: previousContext, raw: raw)
        guard !key.isEmpty, !text.isEmpty, text.lowercased() != UserModel.normalize(raw) else { return }
        if let existing = contextChoices[key] {
            for (other, count) in existing where other != text {
                contextChoices[key]![other] = min(count, 1)
            }
        }
        contextChoices[key, default: [:]][text, default: 0] += 1
        contextLastChoice[key] = text
        scheduleSave()
    }

    /// Log-space bonus for a candidate picked before for this pinyin *in this context*.
    public func contextChoiceBonus(previousContext: String, raw: String, text: String) -> Double {
        let key = UserModel.contextChoiceKey(previousContext: previousContext, raw: raw)
        return contextChoiceBonus(key: key, text: text)
    }

    func contextChoiceBonus(key: String, text: String) -> Double {
        guard !key.isEmpty else { return 0 }
        return min(12.0, Self.selectionBonus(count: contextChoices[key]?[text], isLast: contextLastChoice[key] == text))
    }

    public func contextChoiceCount(previousContext: String, raw: String, text: String) -> Int {
        let key = UserModel.contextChoiceKey(previousContext: previousContext, raw: raw)
        return contextChoices[key]?[text] ?? 0
    }

    /// Records a phrase built from consecutive user picks (e.g. 搞 + 了 -> 搞了 with pinyin gaole).
    public func recordPhrase(pinyin: String, text: String) {
        let key = UserModel.normalize(pinyin)
        guard key.count >= 2, !text.isEmpty else { return }
        // Only a second occurrence can add a key to the sorted lookup.
        // Read the current counts from phrases when resolving a completion.
        let previousKeys = completionKeys
        phrases[key, default: [:]][text, default: 0] += 1
        if phrases[key]?[text] != 2 { completionKeys = previousKeys }
        scheduleSave()
    }

    /// Learned phrases for this full pinyin spelling, most-built first.
    public func phrases(forPinyin pinyin: String) -> [(text: String, count: Int)] {
        let key = UserModel.normalize(pinyin)
        return Self.sortedPhrases(phrases[key])
    }

    private static func sortedPhrases(_ phrases: [String: Int]?) -> [(text: String, count: Int)] {
        guard let map = phrases else { return [] }
        return map.sorted { a, b in a.value != b.value ? a.value > b.value : a.key < b.key }
            .map { (text: $0.key, count: $0.value) }
    }

    public func phraseCount(pinyin: String, text: String) -> Int {
        phrases[UserModel.normalize(pinyin)]?[text] ?? 0
    }

    /// Records that the user confirmed a typo repair: they typed `rawLetters` and chose a
    /// candidate spelled `variant`. Every differing letter pair (typed -> intended) is counted
    /// (e.g. nibao -> nihao teaches b -> h), so similar slips elsewhere are repaired more readily.
    public func recordTypo(rawLetters: String, variant: String) {
        let rawChars = Array(UserModel.normalize(rawLetters))
        let variantChars = Array(UserModel.normalize(variant))
        guard rawChars.count == variantChars.count else { return }
        var changed = false
        for i in rawChars.indices where rawChars[i] != variantChars[i] {
            let key = "\(rawChars[i])\(variantChars[i])"
            typos[key, default: 0] += 1
            changed = true
        }
        if changed { scheduleSave() }
    }

    /// Log-space discount for the typo penalty when the user has confirmed this slip before.
    /// One confirmation ≈ 0.8, saturating at 3.0.
    public func typoBonus(from typed: Character, to intended: Character) -> Double {
        Self.typoDiscount(count: typos["\(typed)\(intended)"])
    }

    private static func typoDiscount(count: Int?) -> Double {
        guard let n = count, n > 0 else { return 0 }
        return min(3.0, 1.2 * log(1.0 + Double(n)))
    }

    /// Copies the small directional typo model for a background query. The caller must capture
    /// this value on the owning thread; workers use the copy without touching this mutable model.
    public func typoBonusSnapshot() -> [String: Double] {
        typos.mapValues { min(3.0, 1.2 * log(1.0 + Double($0))) }
    }

    func querySnapshot(now: Date) -> QuerySnapshot {
        QuerySnapshot(model: self, now: now)
    }

    public func typoCount(from typed: Character, to intended: Character) -> Int {
        typos["\(typed)\(intended)"] ?? 0
    }

    private func scheduleSave() {
        rankingRevision += 1
        guard url != nil else { return }
        saveWork?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.save() }
        saveWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + saveDelay, execute: work)
    }

    /// Writes the counts to disk synchronously.
    public func flush() {
        saveWork?.cancel()
        saveWork = nil
        save()
    }

    private func save() {
        guard let url else { return }
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let data = try JSONEncoder().encode(snapshot())
            try data.write(to: url, options: .atomic)
        } catch {
            NSLog("Wind: failed to save user model: \(error)")
        }
    }
}
