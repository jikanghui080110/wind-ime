import Foundation

public struct Candidate: Equatable {
    public let word: String
    public let plainKey: String
    public let segKey: String
    public let weight: Int64
    public let isAbbreviation: Bool
    /// True for a whole-sentence candidate assembled by `sentenceCandidate(letters:forcedBoundaries:)`.
    public let isSentence: Bool
    public let score: Double
    /// For a candidate found by adjacent-key typo repair (相邻键纠错): the corrected spelling
    /// of the typed letters (e.g. "nihao" when the user typed "nibao"). Nil otherwise.
    public var typoVariant: String? = nil

    public init(word: String, plainKey: String, segKey: String, weight: Int64,
                isAbbreviation: Bool, isSentence: Bool = false, score: Double,
                typoVariant: String? = nil) {
        self.word = word
        self.plainKey = plainKey
        self.segKey = segKey
        self.weight = weight
        self.isAbbreviation = isAbbreviation
        self.isSentence = isSentence
        self.score = score
        self.typoVariant = typoVariant
    }
}

public struct DictionaryEntry {
    public let word: String
    public let plain: String
    public let seg: String
    public let initials: String
    public let weight: Int64
}

public enum DictionaryError: Error, CustomStringConvertible {
    case badMagic
    case truncated
    case unsupportedVersion

    public var description: String {
        switch self {
        case .badMagic: return "dict.bin: bad magic (not a PinyinInput dictionary)"
        case .truncated: return "dict.bin: unexpected end of file"
        case .unsupportedVersion: return "dict.bin: unsupported format"
        }
    }
}

/// Loads `dict.bin` produced by Tools/build_dict.py and answers prefix queries.
public final class PinyinDictionary {
    public static let fileMagic: [UInt8] = Array("PYD1".utf8)

    public let syllables: Set<String>
    /// Complete syllables indexed by the spelling left after one internal key is omitted.
    private let syllablesByMissingLetter: [String: [String]]
    /// All non-empty prefixes of the dictionary's syllables; used to recognize a trailing
    /// partial syllable in O(1) instead of scanning every syllable.
    private let syllablePrefixes: Set<String>
    private let syllableMaxLength: Int
    /// Packed ASCII syllable spelling (length in the top byte) -> canonical fuzzy form.
    /// Lets `canonicalInput` test candidate spans without allocating a String per length.
    private let syllableCanonicalByCode: [UInt64: String]

    private static func packSyllable(_ syllable: String) -> UInt64? {
        let bytes = Array(syllable.utf8)
        guard !bytes.isEmpty, bytes.count <= 6, bytes.allSatisfy({ $0 < 128 }) else { return nil }
        var code = UInt64(bytes.count)
        for byte in bytes { code = (code << 8) | UInt64(byte) }
        return code
    }

    private static func makeSyllableIndexes(for syllables: Set<String>) -> (prefixes: Set<String>, maxLength: Int, canonical: [UInt64: String]) {
        var prefixes = Set<String>()
        var maxLength = 0
        var canonical: [UInt64: String] = [:]
        canonical.reserveCapacity(syllables.count)
        for syllable in syllables {
            var prefix = ""
            for ch in syllable {
                prefix.append(ch)
                prefixes.insert(prefix)
            }
            maxLength = max(maxLength, syllable.count)
            if let code = packSyllable(syllable) {
                canonical[code] = PinyinDictionary.canonicalSyllable(syllable)
            }
        }
        return (prefixes, maxLength, canonical)
    }

    private static func makeMissingLetterIndex(for syllables: Set<String>) -> [String: [String]] {
        var matches: [String: [String]] = [:]
        for syllable in syllables.sorted() where syllable.count >= 2 {
            let letters = Array(syllable)
            var shortened = Set<String>()
            for i in letters.indices {
                var fragment = letters
                fragment.remove(at: i)
                shortened.insert(String(fragment))
            }
            for fragment in shortened { matches[fragment, default: []].append(syllable) }
        }
        return matches
    }
    let entries: [DictionaryEntry]                  // sorted by plain asc, weight desc
    private let initialsOrder: [Int]                // indices sorted by initials asc, weight desc
    /// plain key -> index into `entries` of the heaviest word with that reading (used by the sentence decoder).
    private let bestByPlain: [String: Int]
    /// initials key -> index of the heaviest word with those initials, for the sentence decoder.
    /// Multi-character words use their initials ("nh", "cf"); single characters use the first
    /// letter of their syllable ("n" → 你, "h" → 好 …).
    private let bestByInitials: [String: Int]
    /// initials key -> the heaviest few words with those initials (weight descending). The
    /// sentence decoder lets them compete on context instead of locking each span to one word
    /// (single letters: 的/都/到 …; `sj` → 世界/时间/手机 …).
    private let initialsGroups: [String: [Int]]
    /// Optional character bigram model used to score sentences in context.
    public let languageModel: CharBigramModel?
    /// Optional character trigram model interpolated with the bigram model for grammar context.
    public let trigramModel: TrigramModel?
    /// Optional word bigram model (word after word) used next to the character model.
    public let wordModel: WordBigramModel?
    /// Optional POS tag bigram model for grammar-sensitive transitions.
    public let tagLanguageModel: TagLanguageModel?
    /// Optional word trigram lift model (previous two words -> next word).
    public let wordTrigramModel: WordTrigramModel?
    /// Optional static word embeddings for semantic coherence reranking.
    public let wordEmbeddingModel: WordEmbeddingModel?
    /// Optional bidirectional masked-word model for same-reading WSD reranking.
    public let maskedWordModel: MaskedWordLM?
    /// Optional sparse word-context PMI association model.
    public let wordAssocModel: WordAssocModel?
    /// Optional learned linear sentence reranker weights (rerank.bin).
    public let rerankWeights: [Float]?
    /// Debug/feature-export hook: when set, sentence candidate generation invokes it with
    /// (feature vector, candidate text, heuristic score) for every pooled candidate.
    public var featureSink: (([Double], String, Double) -> Void)?
    /// Offline diagnostics only. Reports the initial decoder paths and the complete
    /// generated sentence pool before presentation truncation, without extracting features.
    public var sentenceRecallSink: ((String, [String]) -> Void)?
    /// entry index -> embedding row (-1 when the word has no vector).
    let entryEmbeddingRows: [Int32]
    /// entry index -> POS tag id (UInt8.max when unknown).
    let entryTagIds: [UInt8]
    /// word-bigram model id -> POS tag id (0 when unknown).
    let wordModelTagIds: [UInt8]
    /// Optional word -> POS lexicon used by the grammar reranker.
    public let posLexicon: PosLexicon?
    /// entry index -> word bigram model id (-1 when the word is unknown to the model).
    let wordModelIds: [Int32]
    /// entry index -> word model ids of the word's individual characters (for backoff
    /// association scoring when the whole-word row is sparse).
    let entryCharModelIds: [[Int32]]

    /// Cached DP layers for incremental decoding while one composition grows or shrinks
    /// (see Sentence.swift); cleared when a composition ends.
    var sentencePathCache: SentencePathCache?

    public func clearSentencePathCache() { sentencePathCache = nil }

    /// Fuzzy-pinyin indexes: canonical reading -> entry, for the sentence decoder and for queries.
    private let bestByCanon: [String: Int]
    private let bestByCanonInitials: [String: Int]
    private let canonOrder: [(key: String, index: Int)]              // sorted by canonical key
    private let canonInitialsOrder: [(key: String, index: Int)]      // sorted by canonical initials

    /// Loads a dictionary file. A `lm.bin` / `word_lm.bin` sitting next to `dict.bin` is picked
    /// up automatically unless `languageModelURL` / `wordModelURL` says otherwise (pass an empty
    /// URL to disable that model).
    public convenience init(contentsOf url: URL, languageModelURL: URL? = nil, wordModelURL: URL? = nil,
                            trigramModelURL: URL? = nil, posLexiconURL: URL? = nil,
                            tagLanguageModelURL: URL? = nil,
                            wordEmbeddingModelURL: URL? = nil,
                            wordTrigramModelURL: URL? = nil,
                            maskedWordModelURL: URL? = nil,
                            wordAssocModelURL: URL? = nil) throws {
        let data = try Data(contentsOf: url)
        let lmURL = languageModelURL ?? url.deletingLastPathComponent().appendingPathComponent("lm.bin")
        var model: CharBigramModel? = nil
        if FileManager.default.fileExists(atPath: lmURL.path) {
            model = try? CharBigramModel(contentsOf: lmURL)
        }
        let wordLMURL = wordModelURL ?? url.deletingLastPathComponent().appendingPathComponent("word_lm.bin")
        var wordModel: WordBigramModel? = nil
        if FileManager.default.fileExists(atPath: wordLMURL.path) {
            wordModel = try? WordBigramModel(contentsOf: wordLMURL)
        }
        let triURL = trigramModelURL ?? url.deletingLastPathComponent().appendingPathComponent("tri_lm.bin")
        var triModel: TrigramModel? = nil
        if model != nil, FileManager.default.fileExists(atPath: triURL.path) {
            triModel = try? TrigramModel(contentsOf: triURL)
        }
        let wordTriURL = wordTrigramModelURL ?? url.deletingLastPathComponent().appendingPathComponent("word_tri_lm.bin")
        var wordTriModel: WordTrigramModel? = nil
        if wordModel != nil, FileManager.default.fileExists(atPath: wordTriURL.path) {
            wordTriModel = try? WordTrigramModel(contentsOf: wordTriURL)
        }
        let embedURL = wordEmbeddingModelURL ?? url.deletingLastPathComponent().appendingPathComponent("emb.bin")
        var embedModel: WordEmbeddingModel? = nil
        if wordModel != nil, FileManager.default.fileExists(atPath: embedURL.path) {
            embedModel = try? WordEmbeddingModel(contentsOf: embedURL)
        }
        let tagURL = tagLanguageModelURL ?? url.deletingLastPathComponent().appendingPathComponent("tag_lm.bin")
        var tagModel: TagLanguageModel? = nil
        if FileManager.default.fileExists(atPath: tagURL.path) {
            tagModel = try? TagLanguageModel(contentsOf: tagURL)
        }
        let posURL = posLexiconURL ?? url.deletingLastPathComponent().appendingPathComponent("pos.bin")
        var posLexicon: PosLexicon? = nil
        if FileManager.default.fileExists(atPath: posURL.path) {
            posLexicon = try? PosLexicon(contentsOf: posURL)
        }
        let maskedURL = maskedWordModelURL ?? url.deletingLastPathComponent().appendingPathComponent("masked_lm.bin")
        var maskedModel: MaskedWordLM? = nil
        if model != nil, FileManager.default.fileExists(atPath: maskedURL.path) {
            maskedModel = try? MaskedWordLM(contentsOf: maskedURL)
        }
        let assocURL = wordAssocModelURL ?? url.deletingLastPathComponent().appendingPathComponent("assoc_lm.bin")
        var assocModel: WordAssocModel? = nil
        if wordModel != nil, FileManager.default.fileExists(atPath: assocURL.path) {
            do { assocModel = try WordAssocModel(contentsOf: assocURL) }
            catch { if ProcessInfo.processInfo.environment["PINYIN_DEBUG_MODELS"] == "1" { FileHandle.standardError.write(Data("assoc load error: \(error)\n".utf8)) } }
        }
        var rerank: [Float]? = nil
        let rerankURL = url.deletingLastPathComponent().appendingPathComponent("rerank.bin")
        // The learned reranker is experimental: it improves a few legacy blind
        // cases but currently adds substantial latency to long continuous input
        // without a consistent gain on the independent/sealed sets.  Keep the
        // model load opt-in until its performance is improved.
        if ProcessInfo.processInfo.environment["PINYIN_RERANK"] == "1",
           FileManager.default.fileExists(atPath: rerankURL.path),
           let data = try? Data(contentsOf: rerankURL),
           data.count >= 8, Array(data.prefix(4)) == Array("RRK1".utf8) {
            let bytes = [UInt8](data)
            let count = Int(bytes[4]) | (Int(bytes[5]) << 8) | (Int(bytes[6]) << 16) | (Int(bytes[7]) << 24)
            if count > 0, bytes.count >= 8 + count * 4 {
                var w = [Float](repeating: 0, count: count)
                for i in 0..<count {
                    let base = 8 + i * 4
                    let bits = UInt32(bytes[base]) | (UInt32(bytes[base + 1]) << 8)
                        | (UInt32(bytes[base + 2]) << 16) | (UInt32(bytes[base + 3]) << 24)
                    w[i] = Float(bitPattern: bits)
                }
                rerank = w
            }
        }
        try self.init(data: data, languageModel: model, wordModel: wordModel, trigramModel: triModel,
                      posLexicon: posLexicon, tagLanguageModel: tagModel,
                      wordEmbeddingModel: embedModel, wordTrigramModel: wordTriModel,
                      maskedWordModel: maskedModel, wordAssocModel: assocModel,
                      rerankWeights: rerank)
    }

    public convenience init(data: Data) throws {
        try self.init(data: data, languageModel: nil, wordModel: nil, trigramModel: nil)
    }

    public init(data: Data, languageModel: CharBigramModel?, wordModel: WordBigramModel? = nil,
                trigramModel: TrigramModel? = nil, posLexicon: PosLexicon? = nil,
                tagLanguageModel: TagLanguageModel? = nil,
                wordEmbeddingModel: WordEmbeddingModel? = nil,
                wordTrigramModel: WordTrigramModel? = nil,
                maskedWordModel: MaskedWordLM? = nil,
                wordAssocModel: WordAssocModel? = nil,
                rerankWeights: [Float]? = nil) throws {
        var reader = ByteReader(bytes: [UInt8](data))
        let magic = try reader.bytes(count: 4)
        guard magic == PinyinDictionary.fileMagic else { throw DictionaryError.badMagic }

        let syllableCount = Int(try reader.u16())
        var syls = Set<String>()
        syls.reserveCapacity(syllableCount)
        for _ in 0..<syllableCount {
            syls.insert(try reader.string())
        }
        let count = Int(try reader.u32())
        var loaded: [DictionaryEntry] = []
        loaded.reserveCapacity(count)
        for _ in 0..<count {
            let word = try reader.string()
            let plain = try reader.string()
            let seg = try reader.string()
            let initials = try reader.string()
            let weight = Int64(try reader.u32())
            loaded.append(DictionaryEntry(word: word, plain: plain, seg: seg, initials: initials, weight: weight))
        }
        self.syllables = syls
        self.syllablesByMissingLetter = Self.makeMissingLetterIndex(for: syls)
        let syllableIndexes = Self.makeSyllableIndexes(for: syls)
        self.syllablePrefixes = syllableIndexes.prefixes
        self.syllableMaxLength = syllableIndexes.maxLength
        self.syllableCanonicalByCode = syllableIndexes.canonical
        self.entries = loaded
        // Alphabetical by initials; within the same initials keep heavier entries first.
        self.initialsOrder = loaded.indices
            .filter { !loaded[$0].initials.isEmpty }
            .sorted { a, b in
                let ia = loaded[a].initials, ib = loaded[b].initials
                if ia != ib { return ia < ib }
                return loaded[a].weight > loaded[b].weight
            }
        var lookup: [String: Int] = [:]
        lookup.reserveCapacity(loaded.count)
        var initialsLookup: [String: Int] = [:]
        initialsLookup.reserveCapacity(loaded.count)
        for (index, entry) in loaded.enumerated() {
            if let existing = lookup[entry.plain] {
                if loaded[existing].weight < entry.weight { lookup[entry.plain] = index }
            } else {
                lookup[entry.plain] = index
            }
            let initialsKey = entry.initials.isEmpty ? String(entry.plain.prefix(1)) : entry.initials
            if let first = initialsKey.first, first.isASCII, first.isLetter {
                if let existing = initialsLookup[initialsKey] {
                    if loaded[existing].weight < entry.weight { initialsLookup[initialsKey] = index }
                } else {
                    initialsLookup[initialsKey] = index
                }
            }
        }
        // Group entries by initials key, heaviest first (at most `maxInitialsPerKey` kept).
        let maxInitialsPerKey = 8
        var grouped: [String: [Int]] = [:]
        for (index, entry) in loaded.enumerated() {
            let initialsKey = entry.initials.isEmpty ? String(entry.plain.prefix(1)) : entry.initials
            guard let first = initialsKey.first, first.isASCII, first.isLetter else { continue }
            grouped[initialsKey, default: []].append(index)
        }
        var groups: [String: [Int]] = [:]
        groups.reserveCapacity(grouped.count)
        for (key, indices) in grouped {
            let sorted = indices.sorted { a, b in
                if loaded[a].weight != loaded[b].weight { return loaded[a].weight > loaded[b].weight }
                return loaded[a].word < loaded[b].word
            }
            groups[key] = Array(sorted.prefix(maxInitialsPerKey))
        }
        self.bestByPlain = lookup
        self.bestByInitials = initialsLookup
        self.initialsGroups = groups
        self.languageModel = languageModel
        self.trigramModel = trigramModel
        self.wordModel = wordModel
        self.tagLanguageModel = tagLanguageModel
        self.wordEmbeddingModel = wordEmbeddingModel
        self.wordTrigramModel = wordTrigramModel
        self.maskedWordModel = maskedWordModel
        self.wordAssocModel = wordAssocModel
        self.rerankWeights = rerankWeights
        self.posLexicon = posLexicon
        if let wordModel {
            self.wordModelIds = loaded.map { wordModel.wordId($0.word) }
            self.entryCharModelIds = loaded.map { entry in
                guard entry.word.count >= 2 else { return [] }
                var ids: [Int32] = []
                for ch in entry.word {
                    let id = wordModel.wordId(String(ch))
                    if id >= 0 { ids.append(id) }
                }
                return ids
            }
        } else {
            self.wordModelIds = [Int32](repeating: -1, count: loaded.count)
            self.entryCharModelIds = [[Int32]](repeating: [], count: loaded.count)
        }
        if let wordEmbeddingModel {
            self.entryEmbeddingRows = self.wordModelIds.map { wordEmbeddingModel.row(forWordId: $0) }
        } else {
            self.entryEmbeddingRows = [Int32](repeating: -1, count: loaded.count)
        }
        if let tagLanguageModel, let wordModel {
            let entryTags = loaded.map { tagLanguageModel.tagId(for: $0.word) }
            self.entryTagIds = entryTags
            var modelTags = [UInt8](repeating: tagLanguageModel.unknownTagId, count: wordModel.wordCount)
            for (i, wid) in self.wordModelIds.enumerated() where wid >= 0 && Int(wid) < modelTags.count {
                modelTags[Int(wid)] = entryTags[i]
            }
            self.wordModelTagIds = modelTags
        } else {
            self.entryTagIds = [UInt8](repeating: UInt8.max, count: loaded.count)
            let count = wordModel?.wordCount ?? 0
            self.wordModelTagIds = [UInt8](repeating: UInt8.max, count: count)
        }

        // Fuzzy-pinyin indexes.
        var canonPairs: [(key: String, index: Int)] = []
        var canonInitialsPairs: [(key: String, index: Int)] = []
        canonPairs.reserveCapacity(loaded.count)
        canonInitialsPairs.reserveCapacity(loaded.count)
        var bestCanon: [String: Int] = [:]
        var bestCanonInitials: [String: Int] = [:]
        bestCanon.reserveCapacity(loaded.count)
        for (index, entry) in loaded.enumerated() {
            let canonicalKey = entry.seg.split(separator: "'")
                .map { PinyinDictionary.canonicalSyllable(String($0)) }
                .joined()
            canonPairs.append((canonicalKey, index))
            if let existing = bestCanon[canonicalKey] {
                if loaded[existing].weight < entry.weight { bestCanon[canonicalKey] = index }
            } else {
                bestCanon[canonicalKey] = index
            }
            let rawInitials = entry.initials.isEmpty ? String(entry.plain.prefix(1)) : entry.initials
            let canonicalInitials = rawInitials.map { PinyinDictionary.canonicalInitialLetter($0) }.reduce(into: "") { $0.append($1) }
            canonInitialsPairs.append((canonicalInitials, index))
            if let existing = bestCanonInitials[canonicalInitials] {
                if loaded[existing].weight < entry.weight { bestCanonInitials[canonicalInitials] = index }
            } else {
                bestCanonInitials[canonicalInitials] = index
            }
        }
        canonPairs.sort { a, b in
            if a.key != b.key { return a.key < b.key }
            return loaded[a.index].weight > loaded[b.index].weight
        }
        canonInitialsPairs.sort { a, b in
            if a.key != b.key { return a.key < b.key }
            return loaded[a.index].weight > loaded[b.index].weight
        }
        self.bestByCanon = bestCanon
        self.bestByCanonInitials = bestCanonInitials
        self.canonOrder = canonPairs
        self.canonInitialsOrder = canonInitialsPairs
    }

    // MARK: - Fuzzy pinyin (模糊音)

    /// Canonical form of a syllable under the fuzzy rules:
    /// zh/z, ch/c, sh/s, n/l, r/l, hu/fu, iang/ian, uang/uan, ang/an, eng/en, ing/in.
    public static func canonicalSyllable(_ syllable: String) -> String {
        var t = syllable
        if t.hasPrefix("zh") || t.hasPrefix("ch") || t.hasPrefix("sh") {
            t = String(t.first!) + String(t.dropFirst(2))
        } else if t.hasPrefix("n") || t.hasPrefix("r") {
            t = "l" + t.dropFirst(1)
        }
        if t.hasSuffix("iang") {
            t = String(t.dropLast(4)) + "ian"
        } else if t.hasSuffix("uang") {
            t = String(t.dropLast(4)) + "uan"
        } else if t.hasSuffix("ang") {
            t = String(t.dropLast(3)) + "an"
        } else if t.hasSuffix("eng") {
            t = String(t.dropLast(3)) + "en"
        } else if t.hasSuffix("ing") {
            t = String(t.dropLast(3)) + "in"
        }
        if t == "hu" { t = "fu" }
        return t
    }

    static func canonicalInitialLetter(_ ch: Character) -> Character {
        (ch == "n" || ch == "r") ? "l" : ch
    }

    static func canonicalInitials(_ initials: String) -> String {
        String(initials.map { canonicalInitialLetter($0) })
    }

    /// Canonical form of a typed letter string (complete syllables plus an optional trailing
    /// partial syllable). Returns nil when the string cannot be read as pinyin at all.
    /// Inputs are lowercase ASCII pinyin letters from normalizedQuery (or substrings of them).
    func canonicalInput(_ letters: String) -> String? {
        let bytes = Array(letters.utf8)
        let n = bytes.count
        guard n > 0 else { return nil }
        var out = ""
        out.reserveCapacity(n)
        var i = 0
        while i < n {
            var matched = 0
            var matchedCanonical: String? = nil
            var len = min(6, n - i)
            while len >= 1 {
                var packed = UInt64(len)
                for k in 0..<len { packed = (packed << 8) | UInt64(bytes[i + k]) }
                if let canonical = syllableCanonicalByCode[packed] {
                    matched = len
                    matchedCanonical = canonical
                    break
                }
                len -= 1
            }
            if matched > 0, let canonical = matchedCanonical {
                out += canonical
                i += matched
                continue
            }
            // No complete syllable here: only acceptable as the trailing partial syllable.
            if n - i > syllableMaxLength { return nil }
            let tail = String(decoding: bytes[i..<n], as: UTF8.self)
            guard syllablePrefixes.contains(tail) else { return nil }
            var t = tail
            if t.hasPrefix("zh") || t.hasPrefix("ch") || t.hasPrefix("sh") {
                t = String(t.first!) + String(t.dropFirst(2))
            } else if t.hasPrefix("n") || t.hasPrefix("r") {
                t = "l" + t.dropFirst(1)
            }
            out += t
            i = n
        }
        return out
    }

    public var entryCount: Int { entries.count }

    func entry(at index: Int) -> DictionaryEntry { entries[index] }

    /// Word-bigram model id of the last word-like suffix of `text` (longest CJK suffix seen in
    /// the word model, falling back to the final character), used to carry the previous
    /// committed context into the next sentence decode. Returns -1 when no word model is loaded
    /// or the text has no CJK characters.
    public func contextWordId(forEndingOf text: String) -> Int32 {
        guard let wordModel else { return -1 }
        let scalars = Array(text.unicodeScalars)
        func isCJK(_ value: UInt32) -> Bool { value >= 0x3400 && value <= 0x9FFF }
        var end = scalars.count
        while end > 0, !isCJK(scalars[end - 1].value) { end -= 1 }
        guard end > 0 else { return -1 }
        var start = end
        while start > 0, isCJK(scalars[start - 1].value) { start -= 1 }
        let maxLen = min(4, end - start)
        for len in stride(from: maxLen, through: 1, by: -1) {
            let suffix = String(String.UnicodeScalarView(scalars[(end - len)..<end]))
            let id = wordModel.wordId(suffix)
            if id >= 0 { return id }
        }
        return -1
    }

    /// Up to `limit` heaviest entries reading `key` whose syllable boundaries include every offset
    /// in `alignedBoundaries`. Used by the sentence decoder so homophones with the same reading
    /// (de → 的/得/地, zai → 在/再, renshi → 认识/人士/人事 …) can compete on context.
    func bestEntryIndices(forPlainKey key: String, alignedBoundaries: [Int], limit: Int) -> [Int] {
        guard let first = bestByPlain[key], limit > 0 else { return [] }
        if limit == 1 { return bestEntryIndex(forPlainKey: key, alignedBoundaries: alignedBoundaries).map { [$0] } ?? [] }
        let needed: Set<Int>? = alignedBoundaries.isEmpty ? nil : Set(alignedBoundaries)
        var result: [Int] = []
        var index = first
        while index < entries.count, entries[index].plain == key {
            if let needed, !PinyinDictionary.syllableBoundaries(of: entries[index].seg).isSuperset(of: needed) {
                index += 1
                continue
            }
            result.append(index)
            if result.count >= limit { break }
            index += 1
        }
        return result
    }

    /// Heaviest entry whose initials key (see `bestByInitials`) equals `key`.
    func bestInitialsEntryIndex(forKey key: String) -> Int? { bestByInitials[key] }

    /// Up to `limit` heaviest entries whose initials key equals `key` (weight descending).
    func bestInitialsEntryIndices(forKey key: String, limit: Int) -> [Int] {
        guard let group = initialsGroups[key], limit > 0 else { return [] }
        return Array(group.prefix(limit))
    }

    /// All entries whose full reading equals `key`, heaviest first (entries are sorted that way).
    func entries(withPlainKey key: String) -> [Int] {
        guard let first = bestByPlain[key] else { return [] }
        var result: [Int] = []
        var index = first
        while index < entries.count, entries[index].plain == key {
            result.append(index)
            index += 1
        }
        return result
    }

    /// Exact English glossary entries on keys also used as Chinese initials. The
    /// glossary stores plain == seg and the non-Chinese sentinel; requiring a
    /// Latin letter in the display text excludes the symbol glossary.
    func protectedEnglishChoices(for key: String) -> [String] {
        guard key.utf8.count >= 2, !syllables.contains(key), initialsGroups[key] != nil else { return [] }
        return entries(withPlainKey: key).compactMap { index in
            let entry = entries[index]
            guard entry.initials == "-", entry.seg == key, entry.weight >= 40_000,
                  entry.word.utf8.contains(where: { (65...90).contains($0) || (97...122).contains($0) })
            else { return nil }
            return entry.word
        }
    }

    /// Heaviest entry whose canonical (fuzzy) reading equals the canonical key.
    func bestCanonEntryIndex(forKey canonicalKey: String) -> Int? { bestByCanon[canonicalKey] }

    /// Heaviest entry whose canonical initials equal `canonicalKey`.
    func bestCanonInitialsEntryIndex(forKey canonicalKey: String) -> Int? { bestByCanonInitials[canonicalKey] }

    /// Heaviest entry reading `key` whose syllable boundaries include every offset in `alignedBoundaries`
    /// (offsets counted in letters, e.g. 西安's `xi'an` has a boundary at 2; 先's `xian` has none).
    func bestEntryIndex(forPlainKey key: String, alignedBoundaries: [Int]) -> Int? {
        guard let first = bestByPlain[key] else { return nil }
        if alignedBoundaries.isEmpty { return first }
        var bestIndex: Int? = nil
        var bestWeight: Int64 = -1
        var index = first
        while index < entries.count, entries[index].plain == key {
            if PinyinDictionary.syllableBoundaries(of: entries[index].seg).isSuperset(of: alignedBoundaries),
               entries[index].weight > bestWeight {
                bestIndex = index
                bestWeight = entries[index].weight
            }
            index += 1
        }
        return bestIndex
    }

    /// Score multiplier applied to fuzzy-pinyin word candidates (exact matches use 1.0 or more).
    static let fuzzyFactor: Double = 0.05

    /// Typo repair (相邻键纠错): longest input (in letters) for which adjacent-key variants are tried.
    static let typoMaxLetters = 120

    /// Extra cost subtracted from a sentence composed from a typo-repaired input.
    static let typoPenalty: Double = {
        if let raw = ProcessInfo.processInfo.environment["PINYIN_TYPO_PENALTY"], let v = Double(raw) { return v }
        return 7.5
    }()
    /// Words at least this frequent count as a real reading: when the literal input already composes
    /// such a word, typo repair stays out of the way.
    static let typoStrongWordWeight: Double = 1000

    // An ablation switch for replaying the same workload with the extra recall path off.
    private static let shortMissingWordRecall = ProcessInfo.processInfo.environment["PINYIN_SHORT_MISSING_WORD_RECALL"] == "1"

    /// Letter offsets at which the pronunciation `seg` (syllables joined by `'`) has a syllable boundary.
    static func syllableBoundaries(of seg: String) -> Set<Int> {
        var offsets = Set<Int>()
        var letters = 0
        for ch in seg {
            if ch == "'" {
                offsets.insert(letters)
            } else {
                letters += 1
            }
        }
        offsets.insert(letters)
        return offsets
    }

    static func normalizedQuery(_ raw: String) -> String {
        var cleaned: [Character] = []
        for ch in raw.lowercased() where ch == "'" || (ch >= "a" && ch <= "z") {
            cleaned.append(ch)
        }
        // Accept both common keyboard spellings of üe: lve/nve as well as the dictionary's
        // lue/nue (gonglve → gonglue → 攻略, nvedai → nuedai → 虐待). Do not rewrite "nver":
        // that is nv + er (女儿) followed by another syllable, not an nve spelling.
        var normalized: [Character] = []
        let cleanedArray = Array(cleaned)
        var ci = 0
        while ci < cleanedArray.count {
            let c0 = cleanedArray[ci]
            if ci + 2 < cleanedArray.count, cleanedArray[ci + 1] == "v", cleanedArray[ci + 2] == "e",
               c0 == "l" || c0 == "n" {
                let nextIsR = ci + 3 < cleanedArray.count && cleanedArray[ci + 3] == "r"
                if !(c0 == "n" && nextIsR) {
                    normalized.append(c0)
                    normalized.append("u")
                    normalized.append("e")
                    ci += 3
                    continue
                }
            }
            normalized.append(c0)
            ci += 1
        }
        return String(normalized)
    }

    /// Queries candidates for a raw composition (letters a-z and optional `'`).
    /// `choiceBonus` returns a log-space bonus for a candidate text the user picked for this exact
    /// input before (see UserModel.choiceBonus); it is applied to sentence and word candidates.
    /// `typoBonus` returns a discount for a letter substitution the user has picked a typo
    /// repair for before (typed, intended: `b`,`h` after nibao → 你好); it lowers the typo penalty.
    public func query(_ raw: String, boost: (String) -> Double = { _ in 1.0 },
                      choiceBonus: (String) -> Double = { _ in 0.0 },
                      typoBonus: (Character, Character) -> Double = { _, _ in 0.0 },
                      userBigramBonus: (UInt32, UInt32) -> Double = { _, _ in 0.0 },
                      userWordBigramBonus: (String, String) -> Double = { _, _ in 0.0 },
                      learnedPhrases: [(text: String, count: Int)] = [],
                      contextScalar: UInt32 = 0, contextPreviousScalar: UInt32 = 0,
                      contextWordId: Int32 = -1, contextNgrams: Set<String> = [],
                      limit: Int = 120, repairTypos: Bool = true, decodeCacheToken: Int? = nil,
                      typoRepairTrace: ((String, String, String?) -> Void)? = nil) -> [Candidate] {
        let q = Self.normalizedQuery(raw)
        let letters = q.replacingOccurrences(of: "'", with: "")
        guard !letters.isEmpty else { return [] }
        let hasSeparator = q.contains("'")
        var forcedBoundaries = Set<Int>()
        if hasSeparator {
            var offset = 0
            for ch in q {
                if ch == "'" { forcedBoundaries.insert(offset) } else { offset += 1 }
            }
        }

        var best: [String: Candidate] = [:]
        func consider(_ candidate: Candidate) {
            if let existing = best[candidate.word] {
                if candidate.score > existing.score { best[candidate.word] = candidate }
            } else {
                best[candidate.word] = candidate
            }
        }

        // 1. Full-pinyin prefix matches against `plain`, filtered by `seg` when `'` is used.
        var lo = 0, hi = entries.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if entries[mid].plain < letters { lo = mid + 1 } else { hi = mid }
        }
        var i = lo
        while i < entries.count, entries[i].plain.hasPrefix(letters) {
            let e = entries[i]
            if !hasSeparator || e.seg.hasPrefix(q) {
                consider(scoreFull(e, letters: letters, boost: boost))
            }
            i += 1
        }

        // 2. Abbreviation (initial letters) matches, e.g. "nh" -> 你好.
        if !hasSeparator, letters.count >= 2 {
            var lo2 = 0, hi2 = initialsOrder.count
            while lo2 < hi2 {
                let mid = (lo2 + hi2) / 2
                if entries[initialsOrder[mid]].initials < letters { lo2 = mid + 1 } else { hi2 = mid }
            }
            var j = lo2
            while j < initialsOrder.count, entries[initialsOrder[j]].initials.hasPrefix(letters) {
                let e = entries[initialsOrder[j]]
                let extra = e.initials.count - letters.count
                let score = Double(max(e.weight, 1)) * 0.75 / (1.0 + 0.15 * Double(extra)) * boost(e.word)
                consider(Candidate(word: e.word, plainKey: e.plain, segKey: e.seg, weight: e.weight,
                                   isAbbreviation: true, score: score))
                j += 1
            }
        }

        // 3. Fuzzy pinyin (模糊音): readings that become equal after canonicalisation, ranked below
        //    every exact match. Skipped when the user typed `'` (that requests exact syllables).
        if !hasSeparator, let canonQ = canonicalInput(letters) {
            var flo = 0, fhi = canonOrder.count
            while flo < fhi {
                let mid = (flo + fhi) / 2
                if canonOrder[mid].key < canonQ { flo = mid + 1 } else { fhi = mid }
            }
            var k = flo
            var scanned = 0
            while k < canonOrder.count, canonOrder[k].key.hasPrefix(canonQ), scanned < 3000 {
                let entry = entries[canonOrder[k].index]
                if !entry.plain.hasPrefix(letters) {
                    let extra = max(0, canonOrder[k].key.count - canonQ.count)
                    let score = Double(max(entry.weight, 1)) * PinyinDictionary.fuzzyFactor
                        / (1.0 + 0.2 * Double(extra)) * boost(entry.word)
                    consider(Candidate(word: entry.word, plainKey: entry.plain, segKey: entry.seg,
                                       weight: entry.weight, isAbbreviation: false, score: score))
                }
                k += 1
                scanned += 1
            }
            if letters.count >= 2 {
                let canonInitialsQ = PinyinDictionary.canonicalInitials(letters)
                var ilo = 0, ihi = canonInitialsOrder.count
                while ilo < ihi {
                    let mid = (ilo + ihi) / 2
                    if canonInitialsOrder[mid].key < canonInitialsQ { ilo = mid + 1 } else { ihi = mid }
                }
                var j = ilo
                var seen = 0
                while j < canonInitialsOrder.count, canonInitialsOrder[j].key.hasPrefix(canonInitialsQ), seen < 3000 {
                    let entry = entries[canonInitialsOrder[j].index]
                    let exactInitials = !entry.initials.isEmpty && entry.initials.hasPrefix(letters)
                    if !exactInitials && !entry.plain.hasPrefix(letters) {
                        let extra = entry.initials.isEmpty ? 0 : max(0, entry.initials.count - letters.count)
                        let score = Double(max(entry.weight, 1)) * PinyinDictionary.fuzzyFactor * 0.75
                            / (1.0 + 0.15 * Double(extra)) * boost(entry.word)
                        consider(Candidate(word: entry.word, plainKey: entry.plain, segKey: entry.seg,
                                           weight: entry.weight, isAbbreviation: true, score: score))
                    }
                    j += 1
                    seen += 1
                }
            }
        }

        // Word candidates: the remembered-choice bonus multiplies the linear word score; words
        // already seen in the recent document context get a small topic-cache lift, and a word
        // pair learned from this user's earlier choices (previous word -> this word) adds a
        // context-conditioned bonus to direct candidates as well as to sentence paths.
        let contextPrevWordText: String? = {
            guard contextWordId >= 0, let wordModel else { return nil }
            let text = wordModel.wordText(contextWordId)
            return text.isEmpty ? nil : text
        }()
        let ranked = best.values.map { candidate -> Candidate in
            let bonus = choiceBonus(candidate.word)
            var score = candidate.score * exp(bonus)
            if candidate.word.count >= 2, contextNgrams.contains(candidate.word) {
                score *= PinyinDictionary.sentenceTopicWordMultiplier
            }
            if candidate.word.count >= 2, let prevText = contextPrevWordText, prevText.count >= 2,
               PinyinDictionary.sentenceUserWordContextWeight != 0 {
                let pairBonus = PinyinDictionary.sentenceUserWordContextWeight
                    * userWordBigramBonus(prevText, candidate.word)
                if pairBonus > 0 { score *= exp(pairBonus) }
            }
            guard score != candidate.score else { return candidate }
            return Candidate(word: candidate.word, plainKey: candidate.plainKey, segKey: candidate.segKey,
                             weight: candidate.weight, isAbbreviation: candidate.isAbbreviation,
                             isSentence: candidate.isSentence, score: score)
        }.sorted { a, b in
            if a.score != b.score { return a.score > b.score }
            if a.word.count != b.word.count { return a.word.count < b.word.count }
            return a.word < b.word
        }

        // 3. Whole-sentence candidates (Viterbi over dictionary words, best first, followed by
        //    homophone-substitution alternatives) lead the list when the typed letters can be
        //    covered completely.
        var sentenceList = sentenceCandidates(letters: letters, forcedBoundaries: forcedBoundaries,
                                              userBigramBonus: userBigramBonus,
                                              userWordBigramBonus: userWordBigramBonus,
                                              wordBoost: boost,
                                              contextScalar: contextScalar,
                                              contextPreviousScalar: contextPreviousScalar,
                                              contextWordId: contextWordId, contextNgrams: contextNgrams,
                                              cacheToken: decodeCacheToken)

        // 4. Typo repair: score a bounded set of one-key edits as alternative readings.
        // Keep useful prefix completions and confident literal readings ahead of speculative fixes.
        var missingWordAlternatives: [Candidate] = []
        if repairTypos, PinyinDictionary.typoRepairEnabled, !hasSeparator,
           letters.count >= 2, letters.count <= PinyinDictionary.typoMaxLetters {
            let literalPieces = bestSentencePieces(letters: letters, forcedBoundaries: forcedBoundaries)?.pieces ?? []
            let stillTyping = literalPieces.isEmpty && canonicalInput(letters) != nil
            // Trust the literal reading only when every piece is a reasonably common multi-character
            // word (记得 | 吃饭); a mix such as 是 | 经济 | 嗯 still looks like a typo to repair.
            let literalIsStrong = !literalPieces.isEmpty && literalPieces.allSatisfy { piece in
                let word = entry(at: piece.entryIndex)
                return word.word.count >= 2 && Double(word.weight) >= PinyinDictionary.typoStrongWordWeight
            }
            // A whole input that is itself a common dictionary word (班味, 尊嘟假嘟 …) is never
            // "repaired" into a different word (捍卫, …).
            let wholeExactIsCommon = entries(withPlainKey: letters).contains { index in
                let word = entry(at: index)
                return word.word.count >= 2 && Double(word.weight) >= PinyinDictionary.typoStrongWordWeight
            }
            // Positions inside pieces whose literal reading is not an exact full-pinyin word
            // (initials abbreviations, fuzzy matches, rare words) are the likeliest typo spots;
            // long inputs only run the (costlier) typo search when such a piece exists, so a
            // correctly typed long sentence is not re-decoded a dozen times on every keystroke.
            let letterChars = Array(letters)
            var priorityOffsets: [Int] = []
            var literalHasInexactPiece = false
            var literalHasRarePiece = false
            for piece in literalPieces {
                let word = entry(at: piece.entryIndex)
                let span = String(letterChars[piece.start..<piece.end])
                let exactFullPinyin = word.plain == span
                let weakWord = word.word.count >= 2 && Double(word.weight) < PinyinDictionary.typoStrongWordWeight
                let rareSingle = word.word.count == 1 && Double(word.weight) < 500
                if !exactFullPinyin { literalHasInexactPiece = true }
                if Double(word.weight) < 50 { literalHasRarePiece = true }
                if !exactFullPinyin || weakWord || rareSingle {
                    priorityOffsets.append(contentsOf: piece.start..<piece.end)
                }
            }
            // Cost control: repairing a long input runs the full sentence decoder for each variant.
            // Beyond a short phrase, only do that when the literal string is not even valid pinyin
            // or its parse relies on a suspicious piece (initials/fuzzy match or a very rare word);
            // a normally typed long sentence is therefore decoded once per keystroke.
            let segmentable = PinyinDictionary.isSegmentable(letters, syllables: syllables)
            let literalLooksBroken = literalHasInexactPiece || literalHasRarePiece
            let typoRepairAllowed = !segmentable || letters.count <= 12
                || (letters.count <= PinyinDictionary.typoMaxLetters && literalLooksBroken)
            let trailingPartialShort = letters.count <= 12
                && PinyinDictionary.endsWithPartialSyllable(letters, syllables: syllables)
            if let trace = typoRepairTrace {
                for (blocked, reason) in [(stillTyping, "still-typing"), (trailingPartialShort, "trailing-partial"),
                                          (literalIsStrong, "strong-literal"), (wholeExactIsCommon, "common-exact"),
                                          (!typoRepairAllowed, "segmentable-literal")] where blocked {
                    trace("gate", reason, nil)
                }
                if segmentable { trace("segmentable", letters, nil) }
            }
            if !stillTyping, !trailingPartialShort, !literalIsStrong, !wholeExactIsCommon, typoRepairAllowed {
                let originalTop = sentenceList.first?.score ?? -Double.greatestFiniteMagnitude
                var repaired: [Candidate] = []
                var repairedSeen = Set(sentenceList.map(\.word))
                let variantLimit = letters.count > 24 ? 12 : 32
                let standardVariants = typoVariants(letters, priorityOffsets: priorityOffsets, limit: variantLimit)
                // A complete literal syllable sequence could be intentional. Only try inserting
                // a missing key if the literal spelling cannot be split into full syllables.
                let insertionVariants = !segmentable && letters.count >= 5
                    ? missingLetterVariants(letterChars, limit: letters.count > 24 ? 4 : 8) : []
                if !segmentable && letters.count >= 5 {
                    typoRepairTrace?("insertion-enabled", letters, nil)
                }
                for variant in standardVariants + insertionVariants {
                    typoRepairTrace?("decoded-variant", variant, nil)
                    // Learned adjacent-key slips of this user (e.g. b typed for h) shrink the penalty.
                    var learned = 0.0
                    let typedChars = Array(letters)
                    let variantChars = Array(variant)
                    if typedChars.count == variantChars.count {
                        for i in typedChars.indices where typedChars[i] != variantChars[i] {
                            learned += max(0.0, typoBonus(typedChars[i], variantChars[i]))
                        }
                    }
                    let insertionCost = variantChars.count > typedChars.count ? 2.0 : 0.0
                    let penalty = max(0.0, PinyinDictionary.typoPenalty + insertionCost - learned)
                    for candidate in sentenceCandidates(letters: variant, forcedBoundaries: [], wholeWordBonus: false,
                                                        userBigramBonus: userBigramBonus,
                                                        userWordBigramBonus: userWordBigramBonus,
                                                        wordBoost: boost,
                                                        contextScalar: contextScalar,
                                                        contextPreviousScalar: contextPreviousScalar,
                                                        contextWordId: contextWordId, contextNgrams: contextNgrams,
                                                        useNBest: false,
                                                         limit: 2) {
                        typoRepairTrace?("decoded-text", variant, candidate.word)
                        guard !repairedSeen.contains(candidate.word) else { continue }
                        repairedSeen.insert(candidate.word)
                        repaired.append(Candidate(word: candidate.word, plainKey: letters, segKey: candidate.segKey,
                                                  weight: 0, isAbbreviation: false, isSentence: true,
                                                  score: candidate.score - penalty, typoVariant: variant))
                    }
                }
                repaired.sort { $0.score != $1.score ? $0.score > $1.score : $0.word < $1.word }
                let admitted = repaired.filter { $0.score > originalTop }
                if let trace = typoRepairTrace {
                    for candidate in admitted { trace("admitted", candidate.typoVariant ?? "", candidate.word) }
                }
                if !admitted.isEmpty { sentenceList = admitted + sentenceList }

                // Short inputs can still spell a different sequence of legal syllables after an
                // omission. In the cases where the normal insertion path is closed, offer a
                // couple of common exact words as alternatives. Never decode extra sentences or
                // replace the current reading, and keep the common-literal/partial-input gates.
                if Self.shortMissingWordRecall, letters.count <= 9,
                   (segmentable || letters.count < 5), !literalIsStrong, !wholeExactIsCommon,
                   !trailingPartialShort, !stillTyping {
                    typoRepairTrace?("insertion-enabled", letters, nil)
                    for variant in missingLetterVariants(letterChars, limit: 2) {
                        typoRepairTrace?("decoded-variant", variant, nil)
                        guard let index = bestByPlain[variant] else { continue }
                        let word = entries[index]
                        guard word.word.count >= 2, Double(word.weight) >= Self.typoStrongWordWeight else { continue }
                        typoRepairTrace?("decoded-text", variant, word.word)
                        missingWordAlternatives.append(Candidate(word: word.word, plainKey: letters,
                            segKey: word.seg, weight: word.weight, isAbbreviation: false, isSentence: false,
                            score: log(Double(word.weight)), typoVariant: variant))
                    }
                }
            }
        } else {
            typoRepairTrace?("gate", "length-separator-or-disabled", nil)
        }

        // 4a. 的/得/地 grammar disambiguation: high-confidence rules (verb + degree complement →
        //     得, manner adverb + verb → 地) add a bonus to correctly used particles, and a
        //     corrected spelling is added if the Viterbi list did not already contain it.
        if !sentenceList.isEmpty {
            var expanded = sentenceList
            var knownTexts = Set(sentenceList.map(\.word))
            var changed = false
            for candidate in sentenceList where candidate.isSentence {
                let corrected = PinyinDictionary.grammarCorrectedParticleText(candidate.word)
                if corrected != candidate.word, !knownTexts.contains(corrected) {
                    knownTexts.insert(corrected)
                    expanded.append(Candidate(word: corrected, plainKey: candidate.plainKey,
                                              segKey: candidate.segKey, weight: candidate.weight,
                                              isAbbreviation: false, isSentence: true, score: candidate.score))
                    changed = true
                }
            }
            sentenceList = expanded.map { candidate -> Candidate in
                let bonus = PinyinDictionary.grammarParticleBonus(in: candidate.word)
                guard bonus > 0, candidate.isSentence else { return candidate }
                changed = true
                return Candidate(word: candidate.word, plainKey: candidate.plainKey,
                                 segKey: candidate.segKey, weight: candidate.weight,
                                 isAbbreviation: candidate.isAbbreviation,
                                 isSentence: candidate.isSentence,
                                 score: candidate.score + bonus,
                                 typoVariant: candidate.typoVariant)
            }
            if changed {
                sentenceList.sort { a, b in
                    if a.score != b.score { return a.score > b.score }
                    return a.word < b.word
                }
            }
        }

        // 4b. Self-learned phrases: phrases the user built by committing several chunks in a row
        //     (搞 then 了 -> "gaole" -> 搞了) get a preference when the full pinyin matches.
        if !learnedPhrases.isEmpty {
            let base = sentenceList.first?.score ?? 0.0
            for phrase in learnedPhrases {
                let text = phrase.text
                guard text.count >= 2 else { continue }
                let bonus = 3.0 * log(1.0 + Double(phrase.count)) + 0.5
                if let index = sentenceList.firstIndex(where: { $0.word == text }) {
                    let existing = sentenceList[index]
                    sentenceList[index] = Candidate(word: existing.word, plainKey: existing.plainKey,
                                                    segKey: existing.segKey, weight: existing.weight,
                                                    isAbbreviation: existing.isAbbreviation,
                                                    isSentence: existing.isSentence,
                                                    // A learned phrase can already be one of the
                                                    // lower homophone alternatives; lift it from
                                                    // the top base so it reliably leads.
                                                    score: max(existing.score, base) + bonus,
                                                    typoVariant: existing.typoVariant)
                } else {
                    sentenceList.append(Candidate(word: text, plainKey: letters, segKey: letters, weight: 0,
                                                  isAbbreviation: false, isSentence: true, score: base + bonus))
                }
            }
            sentenceList.sort { a, b in
                if a.score != b.score { return a.score > b.score }
                return a.word < b.word
            }
        }

        // 5. Active learning: sentence candidates picked for this exact input before get their
        //    remembered bonus and are re-sorted; afterwards the whole list is stably reordered so
        //    any candidate with a remembered choice bonus (sentence or word) comes first.
        sentenceList = sentenceList.map { candidate -> Candidate in
            let bonus = choiceBonus(candidate.word)
            guard bonus > 0 else { return candidate }
            return Candidate(word: candidate.word, plainKey: candidate.plainKey, segKey: candidate.segKey,
                             weight: candidate.weight, isAbbreviation: candidate.isAbbreviation,
                             isSentence: candidate.isSentence, score: candidate.score + bonus,
                             typoVariant: candidate.typoVariant)
        }.sorted { a, b in
            if a.score != b.score { return a.score > b.score }
            return a.word < b.word
        }

        // Prefix-completion promotion (候选排序): while the user is still typing a word
        // (niha → 你好, zhongg → 中国, shangh → 上海, zhongguor → 中国人民), strong longer words
        // whose full pinyin starts with the typed letters should lead the list instead of a
        // speculative sentence or typo repair the literal letters happened to cover (你把/你哈,
        // 山谷/山更好, 中国俄). Only apply when the input itself is not already a whole dictionary
        // word: zhongguo must keep 中国 first even though 中国特色/中国人民 share its prefix.
        var promotedWords: [Candidate] = []
        if !hasSeparator {
            let hasExactWord = ranked.contains { !$0.isAbbreviation && $0.plainKey == letters }
            // An uncommon character can make a complete multi-syllable name lose
            // to a weak split (e.g. 中山 + 山). Compare only sentence log scores;
            // direct dictionary scores use a different scale. Keep contextual,
            // learned, ambiguous and corrected readings in their usual order.
            if hasExactWord, contextScalar == 0, contextWordId < 0, contextNgrams.isEmpty, learnedPhrases.isEmpty,
               letters.utf8.count >= 7, let lead = sentenceList.first, lead.typoVariant == nil,
               choiceBonus(lead.word) == 0,
               let exact = ranked.first(where: { !$0.isAbbreviation && $0.plainKey == letters }),
               exact.weight >= 800, exact.word != lead.word, exact.word.count >= 3,
               exact.segKey.split(separator: "'").joined() == letters,
               lead.score < -6.0 * Double(exact.word.count),
               !ranked.contains(where: { !$0.isAbbreviation && $0.plainKey == letters && $0.word != exact.word }) {
                promotedWords.append(exact)
            }
            if !hasExactWord {
                for candidate in ranked where !candidate.isAbbreviation
                    && candidate.plainKey.hasPrefix(letters)
                    && candidate.plainKey.count > letters.count
                    && Double(candidate.weight) >= PinyinDictionary.typoStrongWordWeight {
                    promotedWords.append(candidate)
                }
            }
            // Non-CJK promotion: when the highest-ranked word candidate is an exact
            // key match for a non-CJK entry (English term or symbol) with sufficient
            // weight, it is likely what the user intended and should lead the list.
            // This fires only when no CJK word shares the same exact key (the CJK
            // word would outrank the non-CJK one in `ranked` and block the rule).
            // Requires ≥ 2 letters to avoid affecting single-character inputs.
            if letters.count >= 2, let top = ranked.first,
               top.plainKey == letters, !top.isAbbreviation,
               let firstScalar = top.word.unicodeScalars.first, firstScalar.value < 0x3400,
               Double(top.weight) >= 40000 {
                promotedWords.append(top)
            }
        }

        // `'` requests exact syllable boundaries. For a chunk that is itself a valid syllable
        // (xi'an → xi + an, woyao'chi'fan → … + fan), reject sentence candidates that split
        // that syllable further (xi + a + n), while still allowing unseparated chunks such as
        // woyaochi'fan to contain several syllables.
        if hasSeparator {
            let chunks = q.split(separator: "'", omittingEmptySubsequences: false).map(String.init)
            var requiredSyllableAt: [Int: String] = [:]
            var offset = 0
            for (index, chunk) in chunks.enumerated() {
                if index > 0, syllables.contains(chunk) {
                    requiredSyllableAt[offset] = chunk
                }
                offset += chunk.count
            }
            if !requiredSyllableAt.isEmpty {
                sentenceList = sentenceList.filter { candidate in
                    var starts: [Int: String] = [:]
                    var syllableOffset = 0
                    for syllable in candidate.segKey.split(separator: "'") {
                        starts[syllableOffset] = String(syllable)
                        syllableOffset += syllable.count
                    }
                    for (boundary, expected) in requiredSyllableAt where starts[boundary] != expected {
                        return false
                    }
                    return true
                }
            }
        }

        // Ranking order: prefix-completed words (when still typing mid-word), the best sentence,
        // then ordinary dictionary words and remaining sentence alternatives interleaved in
        // blocks. Alternatives are valuable, but burying a common phrase such as 你好啊 or
        // 搞了 under either dozens of homophones or dozens of prefix completions hurts more.
        let leadSentence = sentenceList.first.map { [$0] } ?? []
        let restSentences = Array(sentenceList.dropFirst())
        var merged: [Candidate] = promotedWords + leadSentence
        let wordBlockSize = 6
        let sentenceBlockSize = 4
        var wordIndex = 0
        var sentenceIndex = 0
        while wordIndex < ranked.count || sentenceIndex < restSentences.count {
            for _ in 0..<wordBlockSize where wordIndex < ranked.count {
                merged.append(ranked[wordIndex])
                wordIndex += 1
            }
            for _ in 0..<sentenceBlockSize where sentenceIndex < restSentences.count {
                merged.append(restSentences[sentenceIndex])
                sentenceIndex += 1
            }
        }
        var result: [Candidate] = []
        var seenWords = Set<String>()
        for candidate in merged where !seenWords.contains(candidate.word) {
            seenWords.insert(candidate.word)
            result.append(candidate)
        }
        if !result.isEmpty {
            let alternatives = missingWordAlternatives.filter { seenWords.insert($0.word).inserted }
            for candidate in alternatives {
                typoRepairTrace?("admitted", candidate.typoVariant ?? "", candidate.word)
            }
            result.insert(contentsOf: alternatives, at: min(5, result.count))
        }
        result = Array(result.prefix(limit))
        // Compute each candidate's remembered-choice bonus once instead of re-calling the
        // (possibly user-model backed) closure from the sort comparator.
        let resultChoiceBonuses = result.map { choiceBonus($0.word) }
        if resultChoiceBonuses.contains(where: { $0 > 0 }) {
            result = result.indices.sorted { lhs, rhs in
                let left = resultChoiceBonuses[lhs]
                let right = resultChoiceBonuses[rhs]
                if (left > 0) != (right > 0) { return left > 0 }
                if left != right { return left > right }
                return lhs < rhs
            }.map { result[$0] }
        }
        return result
    }

    /// Runs the bounded typo-repair path and returns only repaired candidates.
    ///
    /// The input method calls this for the shared live dictionary on a serial background queue,
    /// concurrently with main-thread queries. It therefore MUST stay read-only with respect to
    /// mutable dictionary state: keep `decodeCacheToken: nil` so Sentence.sentencePaths never
    /// reads or writes `sentencePathCache`, and never touch `featureSink` / `sentenceRecallSink`
    /// here (the caller also skips the worker when those diagnostic hooks are installed). All
    /// other dictionary tables are immutable after loading. Do not add a cache token or make
    /// this method call a path that writes to the dictionary.
    public func deferredTypoRepairCandidates(for raw: String,
                                             typoBonuses: [String: Double] = [:]) -> [Candidate] {
        query(raw, typoBonus: { typed, intended in
            typoBonuses["\(typed)\(intended)"] ?? 0
        }, repairTypos: true, decodeCacheToken: nil).filter { $0.typoVariant != nil }
    }

    /// Enumerates the existing single-insertion search before its decode cap, for diagnostics.
    public func uncappedMissingLetterVariants(for raw: String) -> [String] {
        let letters = Self.normalizedQuery(raw)
        guard (2...Self.typoMaxLetters).contains(letters.count), !letters.contains("'") else { return [] }
        return missingLetterVariants(Array(letters), limit: .max)
    }

    /// Locate a single broken syllable between two fully readable spans. This bounds the
    /// search without trying all 26 keys at every position or repairing partial syllables by
    /// appending a letter after the cursor.
    private func missingLetterVariants(_ chars: [Character], limit: Int) -> [String] {
        let count = chars.count
        var prefix = [Bool](repeating: false, count: count + 1)
        var suffix = prefix
        prefix[0] = true
        suffix[count] = true
        for start in chars.indices where prefix[start] {
            for end in (start + 1)...min(count, start + 6) {
                if syllables.contains(String(chars[start..<end])) { prefix[end] = true }
            }
        }
        for end in stride(from: count, through: 1, by: -1) where suffix[end] {
            for start in max(0, end - 6)..<end {
                if syllables.contains(String(chars[start..<end])) { suffix[start] = true }
            }
        }

        var variants: [String: (weight: Int64, span: Int)] = [:]
        for start in chars.indices where prefix[start] {
            for end in (start + 1)...min(count, start + 5) where suffix[end] {
                let fragment = String(chars[start..<end])
                for syllable in syllablesByMissingLetter[fragment] ?? [] {
                    if end == count, syllable.hasPrefix(fragment) { continue }
                    let variant = String(chars[..<start]) + syllable + String(chars[end...])
                    let weight = bestByPlain[variant].map { entries[$0].weight } ?? 0
                    let span = end - start
                    if span > (variants[variant]?.span ?? 0) { variants[variant] = (weight, span) }
                }
            }
        }
        return variants.keys.sorted { left, right in
            let a = variants[left]!
            let b = variants[right]!
            if a.weight != b.weight { return a.weight > b.weight }
            if a.span != b.span { return a.span > b.span }
            return left < right
        }.prefix(limit).map { $0 }
    }

    // MARK: - Adjacent-key typo repair (相邻键纠错)

    /// QWERTY neighbours per letter, closest first (same row first, then the rows above/below).
    static let qwertyNeighbors: [Character: [Character]] = {
        let layout: [(row: String, offset: Double, y: Int)] = [
            ("qwertyuiop", 0.0, 0), ("asdfghjkl", 0.5, 1), ("zxcvbnm", 1.0, 2),
        ]
        var keys: [(ch: Character, x: Double, y: Int)] = []
        for (row, offset, y) in layout {
            for (i, ch) in row.enumerated() { keys.append((ch, Double(i) + offset, y)) }
        }
        var map: [Character: [Character]] = [:]
        for key in keys {
            var found: [(other: Character, distance: Double)] = []
            for other in keys where other.ch != key.ch {
                let dy = abs(Double(other.y - key.y))
                let dx = abs(other.x - key.x)
                if dy == 0 && dx == 1.0 {
                    found.append((other.ch, 1.0))
                } else if dy == 1 && dx <= 1.0 {
                    found.append((other.ch, 1.0 + dx))
                }
            }
            found.sort { $0.distance != $1.distance ? $0.distance < $1.distance : $0.other < $1.other }
            map[key.ch] = found.map(\.other)
        }
        return map
    }()

    /// True when `letters` ends in a partial syllable the user is probably still typing
    /// (e.g. `woxiangq` on the way to `woxiangqu`, `zhongg` on the way to `zhongguo`).
    /// A clean complete final syllable returns false even if a shorter suffix could also be a
    /// prefix (e.g. `nibao` ends in the complete syllable `bao`).
    static func endsWithPartialSyllable(_ letters: String, syllables: Set<String>) -> Bool {
        let chars = Array(letters)
        let n = chars.count
        guard n >= 2 else { return false }
        for len in 1...min(6, n) where syllables.contains(String(chars[(n - len)..<n])) {
            return false
        }
        for len in 1...min(6, n) {
            let tail = String(chars[(n - len)..<n])
            if syllables.contains(where: { $0.hasPrefix(tail) }) { return true }
        }
        return false
    }

    /// True when `letters` can be split completely into known pinyin syllables.
    static func isSegmentable(_ letters: String, syllables: Set<String>) -> Bool {
        let chars = Array(letters)
        let n = chars.count
        guard n > 0 else { return false }
        var reachable = [Bool](repeating: false, count: n + 1)
        reachable[0] = true
        var end = 1
        while end <= n {
            var len = min(6, end)
            while len >= 1 {
                if reachable[end - len], syllables.contains(String(chars[(end - len)..<end])) {
                    reachable[end] = true
                    break
                }
                len -= 1
            }
            end += 1
        }
        return reachable[n]
    }

    /// Inputs produced by changing exactly one letter of `letters` to an adjacent QWERTY key, or by
    /// swapping two adjacent letters (typing-order slips such as `wokna` → `wokan`, or
    /// `zhongguo` → `zhognguo`), keeping the result fully segmentable as pinyin
    /// (e.g. `nibao` → `nihao`, `shijje` → `shijie`, `zhonggiu` → `zhongguo`).
    func typoVariants(_ letters: String, priorityOffsets: [Int] = [], limit: Int = 24) -> [String] {
        let chars = Array(letters)
        let n = chars.count
        guard n >= 2, n <= PinyinDictionary.typoMaxLetters else { return [] }
        var seen = Set<String>([letters])
        var result: [String] = []
        func consider(_ variant: [Character]) {
            let candidate = String(variant)
            if seen.contains(candidate) { return }
            guard PinyinDictionary.isSegmentable(candidate, syllables: syllables) else { return }
            seen.insert(candidate)
            result.append(candidate)
        }
        // Try suspicious positions first, then every other position, round-robin over neighbour
        // rank (closest key first). Walking position by position and spending the whole budget on
        // the first few letters would leave a slip near the end of a long sentence unrepaired.
        var seenPositions = Set<Int>()
        var order: [Int] = []
        for p in priorityOffsets where p >= 0 && p < n && !seenPositions.contains(p) {
            seenPositions.insert(p)
            order.append(p)
        }
        for i in 0..<n where !seenPositions.contains(i) { order.append(i) }
        // Transpositions: swapping two adjacent letters is a common typing-order slip even when
        // the keys are not physically next to each other (`wokna` → `wokan`). Swaps touching a
        // suspicious position are tried first, then the neighbour substitutions, then the rest.
        func trySwap(at i: Int) {
            guard i >= 0, i < n - 1, chars[i] != chars[i + 1] else { return }
            var variant = chars
            variant.swapAt(i, i + 1)
            consider(variant)
        }
        func tryDelete(at i: Int) {
            guard n >= 3, i >= 0, i < n else { return }
            var variant = chars
            variant.remove(at: i)
            consider(variant)
        }
        // An accidentally doubled key (nihhao, zhonggguo) is repaid by deleting one of the
        // repeated letters; try these first so they are not crowded out by the budget.
        for i in 0..<(n - 1) where chars[i] == chars[i + 1] && result.count < limit {
            tryDelete(at: i)
        }
        if !seenPositions.isEmpty {
            for i in 0..<(n - 1) where result.count < limit {
                if seenPositions.contains(i) || seenPositions.contains(i + 1) { trySwap(at: i) }
            }
        }
        let maxNeighbors = PinyinDictionary.qwertyNeighbors.values.map(\.count).max() ?? 0
        for rank in 0..<maxNeighbors {
            for i in order where result.count < limit {
                guard let neighbors = PinyinDictionary.qwertyNeighbors[chars[i]], rank < neighbors.count else { continue }
                var variant = chars
                variant[i] = neighbors[rank]
                consider(variant)
            }
        }
        for i in 0..<(n - 1) where result.count < limit {
            if !seenPositions.contains(i) && !seenPositions.contains(i + 1) { trySwap(at: i) }
        }
        // Single extra letter near the end of a short phrase: try deleting one letter (the
        // decoded sentence result competes with the same penalty, so valid inputs are safe).
        if n <= 24 {
            for i in order where result.count < limit {
                tryDelete(at: i)
            }
        }
        return result
    }

    private func scoreFull(_ e: DictionaryEntry, letters: String, boost: (String) -> Double) -> Candidate {
        let m = letters.count
        let length = e.plain.count
        let extra = max(0, length - m)
        let exact = length == m
        var boundary = exact
        if !exact {
            // Is there a syllable separator right after the m-th letter?
            var seen = 0
            for ch in e.seg {
                if ch == "'" {
                    if seen == m { boundary = true; break }
                } else {
                    seen += 1
                    if seen > m { break }
                }
            }
        }
        let factor: Double = exact ? 20.0 : (boundary ? 2.5 : 1.0)
        let damp = 1.0 / (1.0 + 0.2 * Double(extra))
        let score = Double(max(e.weight, 1)) * factor * damp * boost(e.word)
        return Candidate(word: e.word, plainKey: e.plain, segKey: e.seg, weight: e.weight,
                         isAbbreviation: false, score: score)
    }
}

private struct ByteReader {
    let bytes: [UInt8]
    var pos = 0

    init(bytes: [UInt8]) { self.bytes = bytes }

    mutating func bytes(count: Int) throws -> [UInt8] {
        guard pos + count <= bytes.count else { throw DictionaryError.truncated }
        let slice = Array(bytes[pos..<(pos + count)])
        pos += count
        return slice
    }

    mutating func u16() throws -> UInt16 {
        let b = try bytes(count: 2)
        return UInt16(b[0]) | (UInt16(b[1]) << 8)
    }

    mutating func u32() throws -> UInt32 {
        let b = try bytes(count: 4)
        return UInt32(b[0]) | (UInt32(b[1]) << 8) | (UInt32(b[2]) << 16) | (UInt32(b[3]) << 24)
    }

    mutating func string() throws -> String {
        let len = Int(try u16())
        let raw = try bytes(count: len)
        return String(decoding: raw, as: UTF8.self)
    }
}
