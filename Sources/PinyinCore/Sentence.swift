import Foundation

/// Character bigram language model trained offline from an open corpus (see Tools/build_lm.py).
/// Stores natural-log conditional probabilities P(next | previous) plus unigram log-probabilities
/// used when a bigram was pruned or never occurred in the corpus. Context scalar 0 means
/// start of sentence (BOS).
public struct CharBigramModel {
    public static let magic: [UInt8] = Array("PYL1".utf8)
    private static let backoffPenalty: Float = -2.302585 // ln(0.1)
    private static let unknownFloor: Float = -13.81551 // ln(1e-6)

    private let bigrams: [UInt32: [UInt32: Float]]
    private let unigrams: [UInt32: Float]

    public init(bigrams: [UInt32: [UInt32: Float]], unigrams: [UInt32: Float]) {
        self.bigrams = bigrams
        self.unigrams = unigrams
    }

    public init(contentsOf url: URL) throws {
        try self.init(data: try Data(contentsOf: url))
    }

    public init(data: Data) throws {
        let bytes = [UInt8](data)
        var reader = LMBReader(bytes: bytes)
        guard try reader.bytes(count: 4) == CharBigramModel.magic else { throw DictionaryError.badMagic }
        let contextCount = Int(try reader.u32())
        var bigrams: [UInt32: [UInt32: Float]] = [:]
        bigrams.reserveCapacity(contextCount)
        for _ in 0..<contextCount {
            let context = try reader.u32()
            let followerCount = Int(try reader.u32())
            var followers: [UInt32: Float] = [:]
            followers.reserveCapacity(followerCount)
            for _ in 0..<followerCount {
                let next = try reader.u32()
                followers[next] = try reader.f32()
            }
            if !followers.isEmpty { bigrams[context] = followers }
        }
        let unigramCount = Int(try reader.u32())
        var unigrams: [UInt32: Float] = [:]
        unigrams.reserveCapacity(unigramCount)
        for _ in 0..<unigramCount {
            let scalar = try reader.u32()
            unigrams[scalar] = try reader.f32()
        }
        self.bigrams = bigrams
        self.unigrams = unigrams
    }

    public var contextCount: Int { bigrams.count }
    public var unigramCount: Int { unigrams.count }

    /// Natural log of P(next | context), with backoff to the unigram distribution.
    public func score(next: UInt32, after context: UInt32) -> Float {
        if let followers = bigrams[context], let value = followers[next] { return value }
        let uni = unigrams[next] ?? CharBigramModel.unknownFloor
        return uni + CharBigramModel.backoffPenalty
    }

    /// Natural log of the unigram probability of `scalar` (0 if unknown).
    public func unigramScore(_ scalar: UInt32) -> Float {
        unigrams[scalar] ?? CharBigramModel.unknownFloor
    }
}

private struct LMBReader {
    let bytes: [UInt8]
    var pos = 0

    init(bytes: [UInt8]) { self.bytes = bytes }

    mutating func bytes(count: Int) throws -> [UInt8] {
        guard pos + count <= bytes.count else { throw DictionaryError.truncated }
        let slice = Array(bytes[pos..<(pos + count)])
        pos += count
        return slice
    }

    mutating func u32() throws -> UInt32 {
        let b = try bytes(count: 4)
        return UInt32(b[0]) | (UInt32(b[1]) << 8) | (UInt32(b[2]) << 16) | (UInt32(b[3]) << 24)
    }

    mutating func f32() throws -> Float {
        Float(bitPattern: try u32())
    }
}

/// DP state identity: the last two produced characters (0 = start of sentence), the last
/// word's id, and whether the last word was typed in full pinyin (used to tell initials from
/// a half-typed full-pinyin syllable). Two characters of history let the decoder score the
/// trigram model at word boundaries and across words.
struct SentenceStateKey: Hashable {
    let prevLast: UInt32
    let last: UInt32
    /// word-bigram model id of the last word (-1 when there is no word model or the word is unknown)
    let lastWord: Int32
    /// word id of the most recent content word, for embedding coherence across function words
    let lastContent: Int32
    /// word id of the second-to-last word, for the word trigram lift model
    let prevWord: Int32
    let lastWasPlain: Bool

    func precedes(_ other: Self) -> Bool {
        if last != other.last { return last < other.last }
        if prevLast != other.prevLast { return prevLast < other.prevLast }
        if lastWord != other.lastWord { return lastWord < other.lastWord }
        if lastContent != other.lastContent { return lastContent < other.lastContent }
        if prevWord != other.prevWord { return prevWord < other.prevWord }
        return !lastWasPlain && other.lastWasPlain
    }
}

struct SentenceNode {
    let score: Double
    let prevPos: Int
    let prevKey: SentenceStateKey
    let prevRank: Int
    let entryIndex: Int
    let isInitials: Bool
    let isFuzzy: Bool

    // Equal scores must not depend on the iteration order of the preceding DP layer.
    func ranksBefore(_ other: Self) -> Bool {
        if score != other.score { return score > other.score }
        if prevPos != other.prevPos { return prevPos < other.prevPos }
        if entryIndex != other.entryIndex { return entryIndex < other.entryIndex }
        if isInitials != other.isInitials { return !isInitials }
        if isFuzzy != other.isFuzzy { return !isFuzzy }
        if prevKey != other.prevKey { return prevKey.precedes(other.prevKey) }
        return prevRank < other.prevRank
    }

    /// Keep a state's ranked paths in place. The masked second pass only keeps one.
    func insertRanked(into paths: inout [Self], limit: Int) {
        if limit == 1, let best = paths.first {
            if ranksBefore(best) { paths[0] = self }
            return
        }
        if paths.count >= limit, score < paths[paths.count - 1].score { return }
        let position = paths.firstIndex(where: { ranksBefore($0) }) ?? paths.count
        guard position < limit else { return }
        paths.insert(self, at: position)
        if paths.count > limit { paths.removeLast() }
    }
}

/// Signature of every input that influences the DP layers of `sentencePaths`. The cached
/// layers are reused only while all of these stay identical and the new letter string shares
/// a prefix with the cached one (typing appends letters, Backspace removes them).
struct SentencePathCacheSignature: Equatable {
    let forcedBoundaries: Set<Int>
    let wholeWordBonus: Bool
    let contextScalar: UInt32
    let contextPreviousScalar: UInt32
    let contextWordId: Int32
    let contextNgrams: Set<String>
    let perStateLimit: Int
    let longPlainRegime: Bool
}

final class SentencePathCache {
    let token: Int
    var signature: SentencePathCacheSignature
    var chars: [Character]
    var layers: [[SentenceStateKey: [SentenceNode]]]

    init(token: Int, signature: SentencePathCacheSignature, chars: [Character],
         layers: [[SentenceStateKey: [SentenceNode]]]) {
        self.token = token
        self.signature = signature
        self.chars = chars
        self.layers = layers
    }
}

extension PinyinDictionary {
    /// Reads a tunable from the environment (used by offline tuning runs; absent in normal use).
    private static func tuningValue(_ name: String, default value: Double) -> Double {
        guard let raw = ProcessInfo.processInfo.environment[name], let parsed = Double(raw) else { return value }
        return parsed
    }

    /// Per-word cost subtracted from each word's log-frequency in the sentence decoder.
    /// This acts as the "probability of starting a new word" term: it is what makes a
    /// two-character word such as 你好 beat 你 + 好.
    static let sentenceWordPenalty: Double = tuningValue("PINYIN_WORD_PENALTY", default: 16.6)

    /// Weight of the character-bigram language model relative to the word-frequency term.
    static let sentenceContextWeight: Double = tuningValue("PINYIN_CONTEXT_WEIGHT", default: 1.1)

    /// Blend weight of the interpolated character trigram model when `tri_lm.bin` is loaded
    /// (0 = bigram only, 1 = full trigram score, which itself backs off to the bigram model
    /// for unseen contexts). Absolute discount D backs off mass to P_bigram(c | b).
    static let sentenceTrigramWeight: Double = tuningValue("PINYIN_TRIGRAM_WEIGHT", default: 0.7)
    static let sentenceTrigramDiscount: Float = Float(tuningValue("PINYIN_TRIGRAM_DISCOUNT",
                                                                  default: 1.0))

    /// Weight of the word-bigram language model P(word | previous word) in the sentence score.
    static let sentenceWordContextWeight: Double = tuningValue("PINYIN_WORD_LM_WEIGHT", default: 0.8)


    /// Weight of the personalized user language model (character bigrams from text the user has
    /// committed) alongside the offline character model.
    static let sentenceUserContextWeight: Double = tuningValue("PINYIN_USER_CONTEXT_WEIGHT", default: 1.0)

    /// Use the word model as a PMI lift on multi-character words only: a word gets credit only
    /// when its (previous word, word) bigram was seen in the corpora, and unseen pairs or
    /// single-character transitions add nothing. This avoids the sparse-bigram traps of the raw
    /// log-probability score (向/想 after 有没有, 和+水 beating 喝水, 顶级+的 beating 一定+记得).
    static let wordLMUsesLift = tuningValue("PINYIN_WORD_LM_LIFT", default: 1.0) != 0

    /// Floor applied to the word-bigram PMI lift. A seen-but-negatively-correlated pair
    /// (在 → 加油 in the conversational corpus, lift -2.06) must not be punished so heavily that
    /// an unseen competitor with no evidence (在 → 家有, lift 0) wins by default.
    static let wordLMLiftFloor: Double = tuningValue("PINYIN_WORD_LM_LIFT_FLOOR", default: -1.0)

    /// Down-weight word-bigram lifts whose *previous* word is a single character. Those are
    /// highly frequent function words (我/的/在/了) whose PMI estimates are noisy and otherwise
    /// let improbable splits such as 我|在家|有 beat the learned multi-character word 我在|加油.
    static let wordLMSinglePrevScale: Double = tuningValue("PINYIN_WORD_LM_SINGLE_PREV_SCALE",
                                                           default: 0.25)
    /// Only high-frequency single-character function words get the down-weight/cap; content
    /// characters (吃/教/聊…) keep their full collocation lift.
    static let wordLMFunctionSingleChars: Set<String> = Set([
        "的", "了", "我", "你", "他", "她", "它", "们", "是", "在", "有", "不", "也", "都",
        "就", "和", "与", "很", "这", "那", "一", "个", "会", "能", "要", "又", "再", "才",
    ])
    /// Comma-separated single-character words exempted from the down-weight (diagnostic tuning;
    /// e.g. 很/不 are strongly predictive of the following adjective/verb: 很实惠/很安静).
    static let wordLMSinglePrevBypass: Set<String> = Set(
        (ProcessInfo.processInfo.environment["PINYIN_SINGLE_PREV_BYPASS"] ?? "了,在,又,有,没,不,要,会,能,和,很")
            .split(separator: ",").map(String.init))
    /// Possessive/attributive 的 is a strong predictor of the following noun (的条理/的景点/
    /// 的商业街); keep its full word-bigram lift before nominal words instead of down-weighting.
    static let wordLMDeBeforeNominalBypass: Bool =
        (ProcessInfo.processInfo.environment["PINYIN_DE_NOUN_BYPASS"] ?? "1") != "0"

    /// Also let single-character words receive a word-bigram lift. Off by default: single
    /// characters are already scored by the character model, and frequent function-word
    /// sequences (和 + 水) must not get a spurious bonus.
    static let wordLMLiftsSingleChars = tuningValue("PINYIN_WORD_LM_SINGLE", default: 1.0) != 0

    /// Weight of the character bigram terms *inside* a multi-character word. Inside a word both
    /// characters are already accounted for by the word's own frequency and the word model, so
    /// counting the internal char bigram at full strength double-counts common words (大学 beats
    /// 大雪 twice). The boundary bigram (last char of the previous word → first char of this
    /// word) always keeps full weight.
    static let sentenceInternalContextWeight: Double = tuningValue("PINYIN_INTERNAL_WEIGHT", default: 0.6)

    /// Maximum number of DP states kept per letter position (beam width). Keeps very long
    /// inputs fast; the states are ranked by score, so only clearly worse paths are dropped.
    /// 48 gives identical results to 96 on every dev and sealed evaluation set while roughly
    /// halving long-sentence per-keystroke latency.
    static let sentenceMaxStates = Int(tuningValue("PINYIN_MAX_STATES", default: 48.0))

    /// Extra cost subtracted per fuzzy-pinyin edge (exact readings always beat fuzzy ones).
    static let sentenceFuzzyPenalty: Double = tuningValue("PINYIN_FUZZY_PENALTY", default: 16.0)

    /// Enables adjacent-key typo repair (off only for diagnostic benchmarks via PINYIN_TYPO_REPAIR=0).
    static let typoRepairEnabled: Bool = tuningValue("PINYIN_TYPO_REPAIR", default: 1.0) != 0

    /// How many same-reading homophone entries compete for one full-pinyin span in the sentence
    /// decoder (de -> 的/得/地, zai -> 在/再, …). The context model chooses between them.
    static let sentencePlainAlternatives = Int(tuningValue("PINYIN_PLAIN_ALTS", default: 16.0))

    /// Same-reading competitors for long inputs (more than `sentencePlainAlternativesShortInput`
    /// letters). Long sentences carry enough context that the extra low-frequency homophones
    /// rarely win, while every extra edge is multiplied across the whole beam.
    static let sentencePlainAlternativesLong = Int(tuningValue("PINYIN_PLAIN_ALTS_LONG", default: 8.0))
    static let sentencePlainAlternativesShortInput = 40

    static func plainAlternatives(forLength letters: Int) -> Int {
        letters <= sentencePlainAlternativesShortInput ? sentencePlainAlternatives : sentencePlainAlternativesLong
    }

    /// Bonus for a dictionary word that covers the entire input: typing a whole word's pinyin
    /// (including slang the language model has never seen, e.g. 尊嘟假嘟) should prefer the word
    /// itself over a chain of look-alike single characters.
    static let sentenceWholeWordBonus: Double = tuningValue("PINYIN_WHOLE_WORD_BONUS", default: 12.0)

    /// How many entries sharing one initials key compete in the sentence decoder
    /// (a single letter `y` → 有/也/要/用 …; `sj` → 世界/时间/手机 …). The context model picks.
    static let sentenceInitialsAlternatives = Int(tuningValue("PINYIN_INITIALS_ALTS", default: 1.0))

    /// Longest input (in letters) the sentence decoder will try to cover.
    static let sentenceMaxLetters = 6000
    static let sentenceMaxKeyLength = 24

    func sentencePlainLimit(for key: String, letters: Int) -> Int {
        let limit = Self.plainAlternatives(forLength: letters)
        return syllables.contains(key) ? max(limit, Self.sentenceSingleSyllableAlternatives) : limit
    }

    /// How many whole-sentence candidates are offered ahead of ordinary word candidates:
    /// the best path plus variants from N-best decoding, single homophone swaps and
    /// two-position swaps. 40 fills several 9-candidate pages so long sentences and phrases
    /// offer real alternatives instead of one or two results.
    static let sentenceAlternativeCount = max(1, Int(tuningValue("PINYIN_SENTENCE_ALTS", default: 40.0)))
    /// Internal candidate pool size used when generating sentences before the final
    /// presentation/reranking cut. Generation (pair swaps, local search) must not be limited by
    /// how many candidates are shown, otherwise correcting two errors late in a sentence can
    /// disappear simply because the visible list was already filled.
    static let sentenceCandidatePoolSize = max(40, Int(tuningValue(
        "PINYIN_CANDIDATE_POOL", default: 240.0)))
    /// Maximum number of pooled sentence candidates that get full feature extraction and
    /// linear reranking (sorted by heuristic score before the cut).
    static let sentenceFeaturePoolSize = max(20, Int(tuningValue(
        "PINYIN_FEATURE_POOL", default: 200.0)))
    /// Bound the expensive learned reranker during interactive long input.
    static let sentenceRerankMaxLetters = max(1, Int(tuningValue(
        "PINYIN_RERANK_MAX_LETTERS", default: 160.0)))
    /// Whether a two-position swap is capped below its better single-swap component. Capping
    /// protects some measure-word confusions but prevents combining two independently correct
    /// corrections (她+钥匙, 豆浆和油条+队), so it is off by default and available for ablation.
    static let sentencePairCap = tuningValue("PINYIN_PAIR_CAP", default: 0.0) != 0
    /// Generate three-position homophone swaps on long/medium inputs (experimental; disabled
    /// by default while evaluating recall vs. latency trade-offs).
    static let sentenceTripleSwaps = tuningValue("PINYIN_TRIPLE_SWAPS", default: 0.0) != 0
    /// Generate two-position variants even when single swaps already fill most of the list, so
    /// higher-scoring pairs can compete for the remaining slots.
    private static let pairOverflow = 16

    /// N-best Viterbi decoding: keep up to this many paths per DP state, and ask for this many
    /// distinct complete paths from the lattice. The first path is identical to the single-best
    /// Viterbi path; the extra paths let the reranker consider different word segmentations
    /// (实在 + 对不起 vs 是 + 在 + 对不起, 合作 vs 和 + 做) instead of only homophone swaps on
    /// the winning path.
    /// Per-state width 6 keeps decoding CPU close to the single-best path (the wider path list
    /// and drop margin below only affect which alternatives are collected after decoding).
    static let sentenceNBestPerState = max(1, Int(tuningValue("PINYIN_NBEST_PER_STATE", default: 6.0)))
    /// Very long continuous input (hundreds of characters in one composition) uses one path per
    /// state so the cached DP layers stay small; the per-state alternatives are still generated
    /// from the best path by the homophone/combination generator below.
    static let sentenceLongPerStateLetters = Int(tuningValue("PINYIN_LONG_PER_STATE_LETTERS", default: 240.0))
    static func effectiveNBestPerState(forLength letters: Int) -> Int {
        letters > sentenceLongPerStateLetters ? 1 : sentenceNBestPerState
    }
    static let sentenceNBestPaths = max(1, Int(tuningValue("PINYIN_NBEST_PATHS", default: 48.0)))
    /// N-best paths are kept when they score within this margin of the best path; the final
    /// ranking still puts the best path first, so a wider margin only adds alternatives.
    static let sentenceNBestMaxDrop: Double = tuningValue("PINYIN_NBEST_MAXDROP", default: 60.0)

    /// Bonus for a multi-character word that already appeared in the recent document context
    /// (the last ~64 CJK characters before the cursor). Mainstream IMEs keep a context cache
    /// language model so names and topic words typed earlier keep ranking first later on.
    /// Chosen on LCCC dialogue contexts (`Tools/eval_adaptation.py`): 5.0 lifted top-1 on 300
    /// repeated-topic cases from 182 to 192 with no regressions, versus +2 at the old 1.5; 300
    /// unrelated contexts were unchanged.
    static let sentenceTopicBonus: Double = tuningValue("PINYIN_TOPIC_BONUS", default: 5.0)
    /// Multiplier for a direct word candidate already present in the recent document context
    /// (1.0 disables the direct-word side of the topic cache).
    static let sentenceTopicWordMultiplier: Double = tuningValue("PINYIN_TOPIC_WORD_MULT", default: 1.25)

    /// Weight of the user's own committed word-pair model (previous committed chunk -> next
    /// committed chunk). Complements the character-bigram user model with whole-word phrases.
    static let sentenceUserWordContextWeight: Double = tuningValue("PINYIN_USER_WORD_WEIGHT", default: 1.0)

    /// Weight of the POS tag bigram lift (previous word's tag -> current word's tag).
    static let sentenceTagLMWeight: Double = tuningValue("PINYIN_TAG_LM_WEIGHT", default: 0.5)
    static let tagLMLiftFloor: Double = tuningValue("PINYIN_TAG_LM_LIFT_FLOOR", default: 0.0)

    /// Weight of the static word-embedding semantic coherence term between consecutive
    /// content words (skipping function words). Baseline subtracts the average cosine.
    static let sentenceEmbeddingDPWeight: Double = tuningValue("PINYIN_EMBED_DP_WEIGHT", default: 1.5)
    static let sentenceEmbeddingBaseline: Double = tuningValue("PINYIN_EMBED_BASELINE", default: 0.08)
    static let sentenceEmbeddingSingleScale: Double = tuningValue("PINYIN_EMBED_SINGLE_SCALE", default: 0.6)

    /// Weight of the whole-sentence contextual embedding score used to rerank the final
    /// sentence candidates (each content word is compared against the bag of surrounding
    /// content words, skipping function words, instead of only its immediate predecessor).
    static let sentenceContextEmbedWeight: Double = tuningValue("PINYIN_CONTEXT_EMB_WEIGHT", default: 4.0)
    /// Half-window (in content words) used to build the local topic context for each word.
    static let sentenceContextEmbedWindow = max(1, Int(tuningValue("PINYIN_CONTEXT_EMB_WINDOW", default: 4.0)))
    static let sentenceContextEmbedLocal = tuningValue("PINYIN_CONTEXT_EMB_LOCAL", default: 1.0) != 0

    /// How many same-reading candidates a single full syllable (one Chinese character) may
    /// compete with in the DP. Single-character homophones such as zhang -> 张/章/账 or
    /// zhi -> 织/只/知 were previously capped at the same 16-word limit as multi-character
    /// words, which dropped ordinary characters from the lattice entirely.
    static let sentenceSingleSyllableAlternatives = max(1, Int(tuningValue(
        "PINYIN_SINGLE_SYLLABLE_ALTS", default: 16.0)))

    /// Weight of the bidirectional masked-word model's logit difference when reranking
    /// same-reading alternatives (calculated on the difference of two raw logits).
    static let sentenceMaskedLMWeight: Double = tuningValue("PINYIN_MASKED_LM_WEIGHT", default: 1.0)
    /// Weight of the full-path masked score used to compare N-best paths with different
    /// segmentations (swap deltas use `sentenceMaskedLMWeight`).
    static let sentenceMaskedPathWeight: Double = tuningValue("PINYIN_MASKED_PATH_WEIGHT", default: 0.15)
    /// Weight of the masked-LM bonuses applied in the second DP pass (same-span refinement).
    static let sentenceMaskedRepassWeight: Double = tuningValue("PINYIN_MASKED_REPASS_WEIGHT", default: 1.0)
    /// Weight of the sparse word-context PMI association term on same-reading swaps.
    static let sentenceAssocWeight: Double = tuningValue("PINYIN_ASSOC_WEIGHT", default: 1.0)
    static let sentenceAssocWindow = max(1, Int(tuningValue("PINYIN_ASSOC_WINDOW", default: 6.0)))
    static let sentenceAssocContentOnly = tuningValue("PINYIN_ASSOC_CONTENT_ONLY", default: 1.0) != 0
    /// Per-token offset subtracted from the summed masked-LM logits when comparing paths
    /// with different token counts (the average true-token logit in the training stream is
    /// about 3.8; a positive offset prevents over-segmentation from winning by logit count).
    static let sentenceMaskedTokenPenalty: Double = tuningValue(
        "PINYIN_MASKED_TOKEN_PENALTY", default: 3.0)
    /// Inputs at most this many letters get a second DP pass that adds masked-LM word
    /// preferences for the spans of the first-pass path; long paragraphs keep the cached
    /// single-pass decoder for latency.
    static let sentenceMaskedRepassMaxLetters = Int(tuningValue(
        "PINYIN_MASKED_REPASS_LETTERS", default: 200.0))
    static let sentenceMaskedRepassMinLetters = Int(tuningValue(
        "PINYIN_MASKED_REPASS_MIN_LETTERS", default: 25.0))

    /// Weight of the word-trigram lift model on top of the word-bigram model.
    static let sentenceWordTrigramWeight: Double = tuningValue("PINYIN_WORD_TRIGRAM_WEIGHT", default: 1.2)
    static let wordTrigramLiftFloor: Double = tuningValue("PINYIN_WORD_TRIGRAM_LIFT_FLOOR", default: -1.0)
    /// State-history toggles used to profile latency / ablation; both default on.
    static let sentenceStateWordTrigram: Bool = tuningValue("PINYIN_STATE_WORD_TRIGRAM", default: 1.0) != 0
    static let sentenceStateEmbedding: Bool = tuningValue("PINYIN_STATE_EMBEDDING", default: 1.0) != 0



    /// Weight of the POS-based grammar reranker (particle patterns, invalid function-word
    /// sequences such as 再+了 / 吧+noun / 和+verb, and missing-predicate checks).
    static let sentencePOSGrammarWeight: Double = tuningValue("PINYIN_POS_GRAMMAR_WEIGHT", default: 1.0)

    /// Local-search candidate expansion: re-segment small windows of the winning path
    /// (split/merge/shift syllable boundaries and swap homophones inside the new pieces),
    /// then repeat on the best intermediate states for several rounds. This generates
    /// candidates that reach beyond the single/pair swap pool (multi-error long sentences
    /// and segmentation mistakes such as 土拍 → 图|拍, 只|助 → 植株, 将|案件|时 → 见|干|见|湿).
    /// Local re-segmentation is kept as an opt-in experiment. Its candidate
    /// expansion cost dominates long interactive typing while the current
    /// evaluation sets show no top-1 gain from enabling it.
    static let sentenceLocalSearch = tuningValue("PINYIN_LOCAL_SEARCH", default: 0.0) != 0
    static let sentenceLocalSearchMaxLetters = Int(tuningValue(
        "PINYIN_LOCAL_SEARCH_LETTERS", default: 64.0))
    static let sentenceLocalSearchRounds = max(1, Int(tuningValue(
        "PINYIN_LOCAL_ROUNDS", default: 3.0)))
    static let sentenceLocalSearchBeam = max(1, Int(tuningValue(
        "PINYIN_LOCAL_BEAM", default: 4.0)))
    static let sentenceLocalSearchMaxDrop = tuningValue(
        "PINYIN_LOCAL_MAXDROP", default: 38.0)
    static let sentenceLocalSearchFrontierDrop = tuningValue(
        "PINYIN_LOCAL_FRONTIER_DROP", default: 52.0)
    static let sentenceLocalSearchMaxSpan = Int(tuningValue(
        "PINYIN_LOCAL_MAX_SPAN", default: 16.0))
    static let sentenceLocalSearchSingleEntries = max(2, Int(tuningValue(
        "PINYIN_LOCAL_SINGLE_ENTRIES", default: 16.0)))
    static let sentenceLocalSearchMultiEntries = max(1, Int(tuningValue(
        "PINYIN_LOCAL_MULTI_ENTRIES", default: 8.0)))
    static let sentenceLocalSearchBeamWidth = max(2, Int(tuningValue(
        "PINYIN_LOCAL_BEAM_WIDTH", default: 14.0)))
    static let sentenceLocalSearchMaxResults = max(1, Int(tuningValue(
        "PINYIN_LOCAL_MAX_RESULTS", default: 36.0)))
    static let sentenceLocalSearchRescoreBudget = max(4, Int(tuningValue(
        "PINYIN_LOCAL_RESCORE", default: 160.0)))
    static let sentenceLocalSearchUseMasked = tuningValue(
        "PINYIN_LOCAL_MASKED", default: 0.0) != 0

    /// A homophone replacement is only offered when its word frequency is at least this much
    /// smaller than the original's (keeps obscure characters out of the alternatives). 5000
    /// admits rarer same-reading words as lower-ranked alternatives for users who want more
    /// combinations (水饺/睡觉, 买/卖, 在/再 …) while `sentenceAlternativeMaxDrop` still cuts
    /// the implausible tail.
    static let sentenceReplacementMinWeightRatio: Double = tuningValue("PINYIN_ALT_MIN_RATIO", default: 5000.0)

    /// Alternatives scoring further than this below the best sentence are not offered
    /// (removes implausible swaps such as 天气 → 田七).
    static let sentenceAlternativeMaxDrop: Double = tuningValue("PINYIN_ALT_MAXDROP", default: 24.0)

    /// Rule-based 的/得/地 grammar disambiguation (the classic IME grammar correction): a verb
    /// followed by a degree/complement starter takes 得 (做得真不错), and a manner adverb
    /// before a verb takes 地 (认真地学习). Correct particles get a score bonus so they beat a
    /// wrong homophone that the statistical model happened to prefer.
    static let grammarParticleBonus: Double = 8.0
    private static let particleVerbChars: Set<Character> = Set("做作说写走跑吃喝看听讲学教笑哭叫喊唱跳画算读背记想坐站拿抓推拉抬问送买卖借用穿带找等陪爱怕恨起来去放打玩睡长变搞弄干帮助答")
    private static let degreeStarterChars: Set<Character> = Set("很真太最更非常特别好快慢多少极够")
    /// Multi-character degree/complement starters used by the POS grammar reranker.
    static let degreeStarterWords: Set<String> = Set([
        "很", "真", "太", "最", "更", "非常", "特别", "十分", "相当", "比较", "极其",
        "格外", "分外", "多么", "如此", "这么", "那么", "挺", "好", "快", "慢", "多", "少", "极", "够",
    ])
    static let degreePhrasePrefixes: [String] = [
        "很", "真", "太", "最", "更", "挺", "颇", "非常", "特别", "十分", "相当", "比较",
        "极其", "格外", "分外", "多么", "如此", "这么", "那么",
    ]
    static func startsWithDegreeAdverb(_ text: String) -> Bool {
        guard let first = text.first else { return false }
        if text.count == 1, degreeStarterWords.contains(text) { return true }
        if degreeStarterChars.contains(first) { return true }
        return degreePhrasePrefixes.contains { $0.count > 1 && text.hasPrefix($0) }
    }
    private static let mannerAdverbs: Set<String> = Set([
        "认真", "仔细", "努力", "高兴", "快乐", "慢慢", "轻轻", "偷偷", "悄悄", "静静", "渐渐",
        "顺利", "平安", "健康", "大声", "小声", "主动", "积极", "不断", "逐渐", "飞快", "热情",
        "耐心", "细心", "专心", "用力", "拼命", "开心", "幸福", "安静", "清楚", "详细", "自然",
        "轻松", "自由", "快速", "迅速", "温柔", "坚定", "勇敢", "冷静", "熟练", "流利", "顺手",
    ])
    /// Emotion/state words that, followed by a degree/result complement, take 得
    /// (开心得跳了起来, 紧张得手心出汗, 激动得掉眼泪).
    private static let emotionStativeWords: Set<String> = Set([
        "开心", "高兴", "紧张", "激动", "兴奋", "难过", "伤心", "生气", "害怕", "着急", "感动",
        "惊讶", "失望", "尴尬", "害羞", "骄傲", "后悔", "担心", "累", "忙", "疼", "痛", "冷", "热", "饿", "困",
    ])
    private static let stativeSingleChars: Set<String> = Set(["蓝", "红", "绿", "白", "黑", "黄", "紫", "灰", "亮", "暗", "高", "矮", "长", "短", "快", "慢", "大", "小", "多", "少", "好", "坏", "累", "忙", "冷", "热"])
    private static let degreeComplementCues: Set<String> = Set([
        "像", "起来", "出来", "下去", "下来", "都", "极", "死", "要命", "不得了", "差点", "发抖", "出汗", "流泪",
    ])

    /// Content words that jieba tags as conjunction/preposition despite normally ending an
    /// adjective predicate (及时真及时, 比 compared). Kept out of the final-function-word penalty.
    static let sentenceFinalFunctionWordExceptions: Set<String> = Set(["及时"])

    private static let emotionalReactionVerbs: Set<Character> = Set("跳蹦笑哭叫喊抖")

    /// An emotional state can cause an involuntary reaction. In this construction,
    /// the reaction is a result complement, even though it starts with a verb.
    private static func hasEmotionalReactionComplement(_ chars: [Character], at particle: Int) -> Bool {
        guard particle >= 2, particle + 4 < chars.count,
              emotionalReactionVerbs.contains(chars[particle + 1]),
              chars[particle + 2] == "了", chars[particle + 3] == "起", chars[particle + 4] == "来"
        else { return false }
        return emotionStativeWords.contains(String(chars[(particle - 2)..<particle]))
    }

    /// Counts particles in a sentence that satisfy the high-confidence 得/地 grammar patterns.
    static func grammarParticleBonus(in text: String) -> Double {
        let chars = Array(text)
        guard chars.count >= 2 else { return 0 }
        var matches = 0
        for i in chars.indices where chars[i] == "的" || chars[i] == "得" || chars[i] == "地" {
            if hasEmotionalReactionComplement(chars, at: i) {
                if chars[i] == "得" { matches += 1 }
                continue
            }
            let prev = i > 0 ? chars[i - 1] : nil
            let next = i + 1 < chars.count ? chars[i + 1] : nil
            let prev2 = i >= 2 ? String(chars[(i - 2)..<i]) : ""
            if chars[i] == "得" || chars[i] == "的" {
                if let prev, let next, particleVerbChars.contains(prev),
                   degreeStarterChars.contains(next), chars[i] == "得" {
                    matches += 1
                    continue
                }
            }
            if chars[i] == "地" || chars[i] == "的" {
                if let next, mannerAdverbs.contains(prev2),
                   particleVerbChars.contains(next), chars[i] == "地" {
                    matches += 1
                }
            }
        }
        return grammarParticleBonus * Double(matches)
    }

    /// Applies the same high-confidence 的/得/地 rules to produce a corrected sentence text.
    static func grammarCorrectedParticleText(_ text: String) -> String {
        var chars = Array(text)
        guard chars.count >= 2 else { return text }
        for i in chars.indices where chars[i] == "的" || chars[i] == "得" || chars[i] == "地" {
            if hasEmotionalReactionComplement(chars, at: i) {
                // Let scoring prefer 得 when both readings are present. Keep 地
                // available for sentences where the speaker intends a manner reading.
                continue
            }
            let prev = i > 0 ? chars[i - 1] : nil
            let next = i + 1 < chars.count ? chars[i + 1] : nil
            let prev2 = i >= 2 ? String(chars[(i - 2)..<i]) : ""
            if chars[i] == "的" || chars[i] == "得" {
                if let prev, let next, particleVerbChars.contains(prev),
                   degreeStarterChars.contains(next) {
                    chars[i] = "得"
                    continue
                }
            }
            if chars[i] == "的" || chars[i] == "地" {
                if let next, mannerAdverbs.contains(prev2), particleVerbChars.contains(next) {
                    chars[i] = "地"
                }
            }
        }
        return String(chars)
    }

    /// One word of the decoded sentence and the letter span (`start..<end`) it covers in the input.
    struct SentencePiece {
        let entryIndex: Int
        let start: Int
        let end: Int
        var isInitials: Bool = false
        var isFuzzy: Bool = false
    }

    /// Character language-model score for one transition: the bigram conditional, blended with
    /// the interpolated trigram conditional P(next | afterPrev, afterLast) when tri_lm.bin is
    /// loaded. With no trigram model this is exactly the old bigram score.
    private func charLanguageScore(next: UInt32, afterLast: UInt32, afterPrev: UInt32,
                                   lm: CharBigramModel) -> Double {
        let bi = Double(lm.score(next: next, after: afterLast))
        guard let trigram = trigramModel else { return bi }
        let tri = Double(trigram.score(next: next, afterSecondLast: afterPrev, afterLast: afterLast,
                                       bigram: lm, discount: PinyinDictionary.sentenceTrigramDiscount))
        let weight = PinyinDictionary.sentenceTrigramWeight
        return (1.0 - weight) * bi + weight * tri
    }

    /// Character-model scores of a decoded sentence: boundary predictors at full weight, internal
    /// predictors of multi-character words scaled by `sentenceInternalContextWeight`. Returns the
    /// offline character-model score and the personalized user-model score separately.
    private func sentencePathLMScore(_ pieces: [SentencePiece], lm: CharBigramModel,
                                     userBigramBonus: (UInt32, UInt32) -> Double,
                                     contextScalar: UInt32 = 0,
                                     contextPreviousScalar: UInt32 = 0) -> (lm: Double, user: Double) {
        let internalWeight = PinyinDictionary.sentenceInternalContextWeight
        var total = 0.0
        var userTotal = 0.0
        var prevPrev: UInt32 = contextPreviousScalar
        var previous: UInt32 = contextScalar
        for piece in pieces {
            let scalars = entry(at: piece.entryIndex).word.unicodeScalars.map(\.value)
            guard let first = scalars.first, let last = scalars.last else { continue }
            total += charLanguageScore(next: first, afterLast: previous, afterPrev: prevPrev, lm: lm)
            if previous != 0 { userTotal += userBigramBonus(previous, first) }
            if scalars.count > 1 {
                total += internalWeight * charLanguageScore(next: scalars[1], afterLast: first,
                                                           afterPrev: previous, lm: lm)
                if scalars.count > 2 {
                    for t in 2..<scalars.count {
                        total += internalWeight * charLanguageScore(next: scalars[t],
                                                                    afterLast: scalars[t - 1],
                                                                    afterPrev: scalars[t - 2], lm: lm)
                    }
                }
                for t in 1..<scalars.count {
                    userTotal += userBigramBonus(scalars[t - 1], scalars[t])
                }
            }
            if scalars.count >= 2 {
                prevPrev = scalars[scalars.count - 2]
                previous = last
            } else {
                prevPrev = previous
                previous = last
            }
        }
        return (total, userTotal)
    }

    /// N-best Viterbi paths over dictionary words, best first. An empty array means no word
    /// sequence covers the input.
    ///
    /// Each word edge is scored by `ln(weight) - penalty` plus (when a character bigram model is
    /// loaded) the character bigram log-probability of the word's characters given the previous
    /// character. Word edges match either the word's full pinyin (e.g. `nihao` → 你好) or its
    /// initials (e.g. `nh` → 你好, `cf` → 吃饭, single letters for single characters), so pure
    /// initials, pure full pinyin and mixed input (e.g. `jintiantq` → 今天天气) all work. A
    /// one-letter initials edge may not directly follow a full-pinyin edge: that keeps `nih` on
    /// the path to 你好 instead of composing 你 + (some h-initial character).
    ///
    /// With `perStateLimit == 1` and `maxPaths == 1` this is exactly the single-best Viterbi
    /// decoder. Larger limits keep several back-pointers per state and return several distinct
    /// complete paths for the two-pass reranker.
    func sentencePaths(letters: String, forcedBoundaries: Set<Int>, wholeWordBonus: Bool = true,
                       userBigramBonus: (UInt32, UInt32) -> Double = { _, _ in 0.0 },
                       userWordBigramBonus: (String, String) -> Double = { _, _ in 0.0 },
                       wordBoost: (String) -> Double = { _ in 1.0 },
                       contextScalar: UInt32 = 0, contextPreviousScalar: UInt32 = 0,
                       contextWordId: Int32 = -1, contextNgrams: Set<String> = [],
                       maxPaths: Int = 1, perStateLimit: Int = 1,
                       cacheToken: Int? = nil,
                       maskedEdgeBonuses: [Int: [Int: Double]]? = nil) -> [(score: Double, pieces: [SentencePiece])] {
        let chars = Array(letters)
        let n = chars.count
        guard n > 0, n <= PinyinDictionary.sentenceMaxLetters else { return [] }
        let pathLimit = max(1, maxPaths)
        let statePaths = max(1, perStateLimit)

        let penalty = PinyinDictionary.sentenceWordPenalty
        let contextWeight = PinyinDictionary.sentenceContextWeight
        let userContextWeight = PinyinDictionary.sentenceUserContextWeight
        let lm = languageModel
        let wordLM = wordModel
        let wordTriLM = wordTrigramModel
        let wordTriWeight = PinyinDictionary.sentenceWordTrigramWeight
        let embedLM = wordEmbeddingModel
        let embedDPWeight = PinyinDictionary.sentenceEmbeddingDPWeight
        let tagLM = tagLanguageModel
        let tagWeight = PinyinDictionary.sentenceTagLMWeight
        let wordContextWeight = PinyinDictionary.sentenceWordContextWeight
        let internalWeight = PinyinDictionary.sentenceInternalContextWeight
        let wordIds = wordModelIds
        let maxKeyLength = Self.sentenceMaxKeyLength
        let trigramActive = trigramModel != nil && PinyinDictionary.sentenceTrigramWeight > 0

        let cacheSignature = SentencePathCacheSignature(
            forcedBoundaries: forcedBoundaries, wholeWordBonus: wholeWordBonus,
            contextScalar: contextScalar, contextPreviousScalar: contextPreviousScalar,
            contextWordId: contextWordId, contextNgrams: contextNgrams,
            perStateLimit: statePaths,
            longPlainRegime: n > PinyinDictionary.sentencePlainAlternativesShortInput)
        var layers: [[SentenceStateKey: [SentenceNode]]] = []
        var firstNewEnd = 1
        var reusedCache = false
        if let cacheToken, let cache = sentencePathCache, cache.token == cacheToken,
           cache.signature == cacheSignature {
            let cachedCount = cache.chars.count
            let common = min(cachedCount, n)
            if common > 0, cache.chars[0..<common].elementsEqual(chars[0..<common]) {
                layers = cache.layers
                if n == cachedCount {
                    // Same length and same prefix: layers are exactly reusable.
                    firstNewEnd = n + 1
                } else if n > cachedCount {
                    // Only a full-input edge can depend on whether this is the final layer
                    // (whole-word bonus and fuzzy suppression). After the maximum edge span,
                    // the old final layer is also valid as an internal layer.
                    if cachedCount <= maxKeyLength { layers.removeLast() }
                    firstNewEnd = layers.count
                } else {
                    // Backspace: apply full-input edge rules at n if a full span fits there.
                    if layers.count > n + 1 { layers.removeLast(layers.count - (n + 1)) }
                    if n <= maxKeyLength {
                        layers.removeLast()
                        firstNewEnd = n
                    } else {
                        firstNewEnd = layers.count
                    }
                }
                reusedCache = true
            }
        }
        if !reusedCache {
            layers = [[SentenceStateKey: [SentenceNode]]](repeating: [:], count: n + 1)
            let bos = SentenceStateKey(prevLast: trigramActive ? contextPreviousScalar : 0,
                                       last: contextScalar, lastWord: contextWordId, lastContent: -1,
                                       prevWord: -1, lastWasPlain: false)
            layers[0][bos] = [SentenceNode(score: 0, prevPos: -1, prevKey: bos, prevRank: -1,
                                           entryIndex: -1, isInitials: false, isFuzzy: false)]
            firstNewEnd = 1
        }

        if firstNewEnd <= n {
        for end in firstNewEnd...n {
            let minStart = max(0, end - maxKeyLength)
            var current: [SentenceStateKey: [SentenceNode]] = [:]
            for start in minStart..<end {
                let previous = layers[start]
                if previous.isEmpty { continue }
                let key = String(chars[start..<end])

                // Candidate word edges for this span. Exact readings (full pinyin, or initials) are
                // free; fuzzy-pinyin (模糊音) readings compete with an extra penalty so exact ones win
                // ties. A full-pinyin reading and an initials reading may coexist for one span.
                var edges: [(index: Int, isInitials: Bool, isFuzzy: Bool)] = []
                var needed: [Int] = []
                for boundary in forcedBoundaries where boundary > start && boundary < end {
                    needed.append(boundary - start)
                }
                let plainLimit = sentencePlainLimit(for: key, letters: n)
                let exactPlain = bestEntryIndices(forPlainKey: key, alignedBoundaries: needed,
                                                 limit: plainLimit)
                for index in exactPlain {
                    edges.append((index, false, false))
                }
                // A span of two or more letters that is itself a complete pinyin syllable
                // (e.g. "ta") must be matched by full-pinyin words, not by the initials of an
                // unrelated longer word (提案 has initials "ta" too, which would inject 提案 for
                // "ta shi …"). Single-letter spans keep initials matching for n/m (你/能/吗/没).
                let initialsAllowedForSpan = !(key.count >= 2 && syllables.contains(key))
                let exactInitialsList = initialsAllowedForSpan
                    ? bestInitialsEntryIndices(forKey: key, limit: PinyinDictionary.sentenceInitialsAlternatives)
                    : []
                let exactInitials = exactInitialsList.first
                for index in exactInitialsList where !exactPlain.contains(index) {
                    edges.append((index, true, false))
                }
                // When the whole input is itself an exact word, a fuzzy reading must not take
                // its place as the leading candidate (typing `li` should still lead with 里, not 你).
                let wholeInputHasExactWord = start == 0 && end == n && !exactPlain.isEmpty
                if needed.isEmpty, !wholeInputHasExactWord, let canonical = canonicalInput(key) {
                    if let fuzzyPlain = bestCanonEntryIndex(forKey: canonical), !exactPlain.contains(fuzzyPlain) {
                        edges.append((fuzzyPlain, false, true))
                    }
                    if initialsAllowedForSpan, key.count >= 2 {
                        let canonicalInitialsKey = PinyinDictionary.canonicalInitials(key)
                        if let fuzzyInitials = bestCanonInitialsEntryIndex(forKey: canonicalInitialsKey),
                           !exactPlain.contains(fuzzyInitials), fuzzyInitials != exactInitials {
                            edges.append((fuzzyInitials, true, true))
                        }
                    }
                }
                if edges.isEmpty { continue }

                for edge in edges {
                    let entry = entry(at: edge.index)
                    let singleInitials = edge.isInitials && key.count == 1
                    let scalars = Array(entry.word.unicodeScalars)
                    guard let lastScalar = scalars.last?.value else { continue }
                    var wordScore = log(Double(max(entry.weight, 1))) - penalty
                    // Dynamic frequency adjustment: words the user has picked before get their
                    // learned multiplier in sentence decoding too, not only in word candidates.
                    let learnedBoost = wordBoost(entry.word)
                    if learnedBoost > 1.0 { wordScore += log(learnedBoost) }
                    if edge.isFuzzy { wordScore -= PinyinDictionary.sentenceFuzzyPenalty }
                    if wholeWordBonus, start == 0, end == n, !exactPlain.isEmpty, !edge.isInitials, !edge.isFuzzy,
                       Double(entry.weight) >= PinyinDictionary.typoStrongWordWeight {
                        wordScore += PinyinDictionary.sentenceWholeWordBonus
                    }
                    // Document topic cache: a multi-character word that already occurred in
                    // the recent context is likely being repeated (names, project terms, …).
                    if scalars.count >= 2, !contextNgrams.isEmpty, contextNgrams.contains(entry.word) {
                        wordScore += PinyinDictionary.sentenceTopicBonus
                    }
                    if let maskedEdgeBonuses,
                       let spanBonuses = maskedEdgeBonuses[(start << 16) | end],
                       let bonus = spanBonuses[edge.index] {
                        wordScore += bonus
                    }

                    // State-independent internal scores: character indices 2+ for the language
                    // model and every internal bigram for the user model. Index 0 (word boundary)
                    // and index 1 also depend on the two previous characters of the DP state.
                    var internalLMScore = 0.0
                    var internalUserScore = 0.0
                    if scalars.count > 1 {
                        if lm != nil, scalars.count > 2 {
                            for t in 2..<scalars.count {
                                internalLMScore += charLanguageScore(next: scalars[t].value,
                                                                     afterLast: scalars[t - 1].value,
                                                                     afterPrev: scalars[t - 2].value, lm: lm!)
                            }
                        }
                        for t in 1..<scalars.count {
                            internalUserScore += userBigramBonus(scalars[t - 1].value, scalars[t].value)
                        }
                    }
                    let firstScalar = scalars[0].value
                    let curWord: Int32 = wordLM != nil ? wordIds[edge.index] : -1
                    let wordLength = entry.word.count
                    let wordCat = posLexicon?.category(of: entry.word) ?? .unknown
                    let isContentWord: Bool
                    if wordLength < 2 {
                        isContentWord = wordCat == .noun || wordCat == .verb
                            || wordCat == .adjective || wordCat == .idiom
                    } else {
                        isContentWord = !(wordCat == .particle || wordCat == .preposition
                            || wordCat == .conjunction || wordCat == .pronoun || wordCat == .modal
                            || wordCat == .measure || wordCat == .numeral)
                    }
                    let curEmbedRow = entryEmbeddingRows[edge.index]
                    // Initials (简拼) edges are abbreviations whose word-bigram evidence is too
                    // noisy (nbn -> 你不能 would beat the custom phrase 能不能); only full-pinyin
                    // edges take the word model.
                    let wordLMApplies = wordLM != nil && !edge.isInitials
                        && (!PinyinDictionary.wordLMUsesLift
                            || scalars.count >= 2 || PinyinDictionary.wordLMLiftsSingleChars)

                    for (prevKey, prevNodes) in previous {
                        if singleInitials && prevKey.lastWasPlain { continue }
                        var lmScore = internalWeight * internalLMScore
                        if lm != nil {
                            lmScore += charLanguageScore(next: firstScalar, afterLast: prevKey.last,
                                                         afterPrev: prevKey.prevLast, lm: lm!)
                            if scalars.count > 1 {
                                lmScore += internalWeight * charLanguageScore(next: scalars[1].value,
                                                                              afterLast: firstScalar,
                                                                              afterPrev: prevKey.last, lm: lm!)
                            }
                        }
                        var userScore = internalUserScore
                        if prevKey.last != 0 {
                            userScore += userBigramBonus(prevKey.last, firstScalar)
                        }
                        var wordContextBonus = 0.0
                        if let wordLM, wordLMApplies {
                            if PinyinDictionary.wordLMUsesLift {
                                let rawLift = Double(wordLM.lift(next: curWord, after: prevKey.lastWord) ?? 0)
                                var lift = max(rawLift, PinyinDictionary.wordLMLiftFloor)
                                if prevKey.lastWord >= 0 {
                                    let prevText = wordLM.wordText(prevKey.lastWord)
                                    var deBeforeNominal = false
                                    if PinyinDictionary.wordLMDeBeforeNominalBypass, prevText == "的" {
                                        deBeforeNominal = posLexicon?.category(of: entry.word).isNominal ?? false
                                    }
                                    if PinyinDictionary.wordLMFunctionSingleChars.contains(prevText),
                                       !PinyinDictionary.wordLMSinglePrevBypass.contains(prevText),
                                       !deBeforeNominal {
                                        lift *= PinyinDictionary.wordLMSinglePrevScale
                                    }
                                }
                                wordContextBonus = wordContextWeight * lift
                            } else {
                                wordContextBonus = wordContextWeight * Double(wordLM.score(next: curWord, after: prevKey.lastWord))
                            }
                        }
                        // User word-pair model: whole chunks the user committed consecutively.
                        var userWordBonus = 0.0
                        if PinyinDictionary.sentenceUserWordContextWeight != 0, prevKey.lastWord >= 0,
                           let wordLM {
                            let prevText = wordLM.wordText(prevKey.lastWord)
                            if prevText.count >= 2, entry.word.count >= 2 {
                                userWordBonus = PinyinDictionary.sentenceUserWordContextWeight
                                    * userWordBigramBonus(prevText, entry.word)
                            }
                        }
                        // POS tag bigram lift: generalises grammar patterns beyond lexical
                        // word bigrams (function/content word transitions). Unknown tags or
                        // unseen transition evidence contribute nothing.
                        var tagBonus = 0.0
                        if let tagLM, tagWeight != 0, !edge.isInitials, !edge.isFuzzy,
                           prevKey.lastWord >= 0, Int(prevKey.lastWord) < wordModelTagIds.count {
                            let curTag = entryTagIds[edge.index]
                            let prevTag = wordModelTagIds[Int(prevKey.lastWord)]
                            if curTag != UInt8.max, prevTag != UInt8.max {
                                let rawLift = Double(tagLM.lift(previous: prevTag, current: curTag))
                                let lift = max(rawLift, PinyinDictionary.tagLMLiftFloor)
                                tagBonus = tagWeight * lift
                            }
                        }
                        var embedBonus = 0.0
                        if PinyinDictionary.sentenceStateEmbedding,
                           let embedLM, embedDPWeight != 0, isContentWord, curEmbedRow >= 0,
                           prevKey.lastContent >= 0 {
                            let prevRow = embedLM.row(forWordId: prevKey.lastContent)
                            if prevRow >= 0 {
                                let sim = Double(embedLM.similarity(rowA: prevRow, rowB: curEmbedRow))
                                let scale = wordLength == 1 ? PinyinDictionary.sentenceEmbeddingSingleScale : 1.0
                                embedBonus = embedDPWeight * scale
                                    * (sim - PinyinDictionary.sentenceEmbeddingBaseline)
                            }
                        }
                        var wordTrigramBonus = 0.0
                        if PinyinDictionary.sentenceStateWordTrigram,
                           let wordTriLM, wordTriWeight != 0, wordLMApplies,
                           curWord >= 0, prevKey.lastWord >= 0, prevKey.prevWord >= 0,
                           let rawTriLift = wordTriLM.lift(next: curWord, afterSecondLast: prevKey.prevWord,
                                                           afterLast: prevKey.lastWord) {
                            let triLift = max(Double(rawTriLift), PinyinDictionary.wordTrigramLiftFloor)
                            wordTrigramBonus = wordTriWeight * triLift
                        }
                        let nextLastContent = (PinyinDictionary.sentenceStateEmbedding && isContentWord && curWord >= 0)
                            ? curWord : (PinyinDictionary.sentenceStateEmbedding ? prevKey.lastContent : -1)
                        let newPrevLast: UInt32
                        if trigramActive {
                            newPrevLast = scalars.count >= 2
                                ? scalars[scalars.count - 2].value : prevKey.last
                        } else {
                            newPrevLast = 0
                        }
                        let stateKey = SentenceStateKey(prevLast: newPrevLast, last: lastScalar,
                                                        lastWord: curWord, lastContent: nextLastContent,
                                                        prevWord: PinyinDictionary.sentenceStateWordTrigram ? prevKey.lastWord : -1,
                                                        lastWasPlain: !edge.isInitials)
                        let baseScore = wordScore + contextWeight * lmScore
                            + userContextWeight * userScore + wordContextBonus + userWordBonus
                            + tagBonus + embedBonus + wordTrigramBonus
                        for (prevRank, prevNode) in prevNodes.enumerated() {
                            let total = prevNode.score + baseScore
                            let node = SentenceNode(score: total, prevPos: start, prevKey: prevKey,
                                                    prevRank: prevRank, entryIndex: edge.index,
                                                    isInitials: edge.isInitials, isFuzzy: edge.isFuzzy)
                            node.insertRanked(into: &current[stateKey, default: []], limit: statePaths)
                        }
                    }
                }
            }
            if current.count > PinyinDictionary.sentenceMaxStates {
                let kept = current.sorted { a, b in
                    let aScore = a.value.first?.score ?? -Double.greatestFiniteMagnitude
                    let bScore = b.value.first?.score ?? -Double.greatestFiniteMagnitude
                    if aScore != bScore { return aScore > bScore }
                    return a.key.precedes(b.key)
                }.prefix(PinyinDictionary.sentenceMaxStates)
                var pruned: [SentenceStateKey: [SentenceNode]] = [:]
                pruned.reserveCapacity(kept.count)
                for (key, nodes) in kept { pruned[key] = nodes }
                current = pruned
            }
            if end < layers.count { layers[end] = current } else { layers.append(current) }
        }
        }
        if let cacheToken {
            if let cache = sentencePathCache, cache.token == cacheToken {
                cache.signature = cacheSignature
                cache.chars = chars
                cache.layers = layers
            } else {
                sentencePathCache = SentencePathCache(token: cacheToken, signature: cacheSignature,
                                                      chars: chars, layers: layers)
            }
        }

        // Gather the best complete paths across all final states.
        var finals: [(score: Double, key: SentenceStateKey, rank: Int)] = []
        for (key, nodes) in layers[n] {
            for (rank, node) in nodes.enumerated() {
                finals.append((node.score, key, rank))
            }
        }
        finals.sort { a, b in
            if a.score != b.score { return a.score > b.score }
            if a.key != b.key { return a.key.precedes(b.key) }
            return a.rank < b.rank
        }

        var results: [(score: Double, pieces: [SentencePiece])] = []
        var seenTexts = Set<String>()
        for final in finals {
            var pieces: [SentencePiece] = []
            var position = n
            var stateKey = final.key
            var rank = final.rank
            var valid = true
            while position > 0 {
                guard let nodes = layers[position][stateKey], rank < nodes.count else {
                    valid = false
                    break
                }
                let node = nodes[rank]
                guard node.prevPos >= 0 else {
                    valid = false
                    break
                }
                pieces.append(SentencePiece(entryIndex: node.entryIndex, start: node.prevPos, end: position,
                                            isInitials: node.isInitials, isFuzzy: node.isFuzzy))
                position = node.prevPos
                stateKey = node.prevKey
                rank = node.prevRank
            }
            guard valid else { continue }
            pieces.reverse()
            let text = pieces.map { entry(at: $0.entryIndex).word }.joined()
            guard seenTexts.insert(text).inserted else { continue }
            results.append((final.score, pieces))
            if results.count >= pathLimit { break }
        }
        return results
    }

    /// Single-best Viterbi path over dictionary words; nil when no word sequence covers the input.
    func bestSentencePieces(letters: String, forcedBoundaries: Set<Int>, wholeWordBonus: Bool = true,
                            userBigramBonus: (UInt32, UInt32) -> Double = { _, _ in 0.0 },
                            wordBoost: (String) -> Double = { _ in 1.0 },
                            contextScalar: UInt32 = 0, contextPreviousScalar: UInt32 = 0,
                            contextWordId: Int32 = -1) -> (score: Double, pieces: [SentencePiece])? {
        sentencePaths(letters: letters, forcedBoundaries: forcedBoundaries, wholeWordBonus: wholeWordBonus,
                      userBigramBonus: userBigramBonus, wordBoost: wordBoost,
                      contextScalar: contextScalar, contextPreviousScalar: contextPreviousScalar,
                      contextWordId: contextWordId, maxPaths: 1, perStateLimit: 1).first
    }

    /// Whole-sentence candidates covering all of `letters`, best first.
    ///
    /// The first candidate is the best Viterbi path. The following ones are **homophone
    /// substitutions**: one word of that path is replaced by another dictionary word with exactly
    /// the same reading (e.g. 他 → 她/它, 在 → 再, 的 → 得/地, 喝水 → 和谁…), re-scored with the
    /// character bigram model so the most plausible variants come first. Obscure replacements
    /// (much lower word frequency) are dropped.
    ///
    /// - Parameters:
    ///   - letters: lowercase `a`–`z` only (no separators).
    ///   - forcedBoundaries: letter offsets where the user typed `'`; every full-pinyin word
    ///     covering such an offset must have a syllable boundary there (so `xi'an` matches 西安 but
    ///     never 先).
    ///   - limit: maximum number of distinct sentence candidates to return.
    func sentenceCandidates(letters: String, forcedBoundaries: Set<Int>, wholeWordBonus: Bool = true,
                            userBigramBonus: (UInt32, UInt32) -> Double = { _, _ in 0.0 },
                            userWordBigramBonus: (String, String) -> Double = { _, _ in 0.0 },
                            wordBoost: (String) -> Double = { _ in 1.0 },
                            contextScalar: UInt32 = 0, contextPreviousScalar: UInt32 = 0,
                            contextWordId: Int32 = -1, contextNgrams: Set<String> = [],
                            useNBest: Bool = true, cacheToken: Int? = nil,
                            limit: Int = PinyinDictionary.sentenceAlternativeCount) -> [Candidate] {
        guard limit > 0 else { return [] }
        let poolLimit = useNBest ? max(limit, PinyinDictionary.sentenceCandidatePoolSize) : limit
        struct SentenceAltCandidate {
            let score: Double
            let text: String
            let seg: String
            let pieces: [SentencePiece]
            let source: Int
        }
        let initialPaths = sentencePaths(letters: letters, forcedBoundaries: forcedBoundaries,
                                         wholeWordBonus: wholeWordBonus, userBigramBonus: userBigramBonus,
                                         userWordBigramBonus: userWordBigramBonus,
                                         wordBoost: wordBoost, contextScalar: contextScalar,
                                         contextPreviousScalar: contextPreviousScalar,
                                         contextWordId: contextWordId, contextNgrams: contextNgrams,
                                         maxPaths: useNBest ? PinyinDictionary.sentenceNBestPaths : 1,
                                         perStateLimit: useNBest ? PinyinDictionary.effectiveNBestPerState(forLength: letters.count) : 1,
                                         cacheToken: cacheToken)
        guard let initialBest = initialPaths.first, !initialBest.pieces.isEmpty else { return [] }
        if useNBest, let sink = sentenceRecallSink {
            sink("decoder", initialPaths.map { path in
                path.pieces.map { entry(at: $0.entryIndex).word }.joined()
            })
        }

        // Second DP pass with bidirectional masked-LM word preferences. The first pass gives a
        // full-sentence context; the masked model then scores every same-reading alternative
        // for the spans of that path, and a second Viterbi pass can change several positions at
        // once instead of being limited to one/two post-hoc swaps.
        var paths = initialPaths
        var best = initialBest
        if let maskedLM = maskedWordModel,
           PinyinDictionary.sentenceMaskedLMWeight != 0,
           limit > 2,
           letters.count >= PinyinDictionary.sentenceMaskedRepassMinLetters,
           letters.count <= PinyinDictionary.sentenceMaskedRepassMaxLetters,
           initialBest.pieces.count <= 24 {
            let half = maskedLM.window
            let ids = initialBest.pieces.map { wordModelIds[$0.entryIndex] }
            var spanBonuses: [Int: [Int: Double]] = [:]
            for i in initialBest.pieces.indices {
                let origId = ids[i]
                guard origId >= 0 else { continue }
                var contextIds = [Int32](repeating: -1, count: 2 * half)
                for k in 0..<half {
                    let j = i - half + k
                    if j >= 0, j < ids.count { contextIds[k] = ids[j] }
                }
                for k in 0..<half {
                    let j = i + 1 + k
                    if j >= 0, j < ids.count { contextIds[half + k] = ids[j] }
                }
                guard let q = maskedLM.query(contextWordIds: contextIds),
                      let origScore = maskedLM.score(query: q, wordModelId: origId) else { continue }
                let orig = entry(at: initialBest.pieces[i].entryIndex)
                var map: [Int: Double] = [:]
                for altIndex in entries(withPlainKey: orig.plain) {
                    let alt = entry(at: altIndex)
                    if alt.seg != orig.seg { continue }
                    let altId = wordModelIds[altIndex]
                    guard altId >= 0,
                          let altScore = maskedLM.score(query: q, wordModelId: altId) else { continue }
                    let bonus = PinyinDictionary.sentenceMaskedRepassWeight * Double(altScore - origScore)
                    if abs(bonus) > 1e-9 { map[altIndex] = bonus }
                }
                if !map.isEmpty {
                    let piece = initialBest.pieces[i]
                    spanBonuses[(piece.start << 16) | piece.end] = map
                }
            }
            if !spanBonuses.isEmpty {
                let refined = sentencePaths(
                    letters: letters, forcedBoundaries: forcedBoundaries,
                    wholeWordBonus: wholeWordBonus, userBigramBonus: userBigramBonus,
                    userWordBigramBonus: userWordBigramBonus, wordBoost: wordBoost,
                    contextScalar: contextScalar, contextPreviousScalar: contextPreviousScalar,
                    contextWordId: contextWordId, contextNgrams: contextNgrams,
                    maxPaths: useNBest ? 4 : 1,
                    perStateLimit: 1,
                    cacheToken: nil, maskedEdgeBonuses: spanBonuses)
                if let refinedBest = refined.first, !refinedBest.pieces.isEmpty {
                    // Keep the refined best path plus the original N-best paths as alternative
                    // candidates (the second pass only needs a cheap single-path Viterbi).
                    var merged = refined
                    for path in initialPaths.dropFirst() { merged.append(path) }
                    paths = merged
                    best = refinedBest
                }
            }
        }

        let contextWeight = PinyinDictionary.sentenceContextWeight
        let userContextWeight = PinyinDictionary.sentenceUserContextWeight
        let userWordContextWeight = PinyinDictionary.sentenceUserWordContextWeight
        let lm = languageModel

        func text(of pieces: [SentencePiece]) -> String {
            pieces.map { entry(at: $0.entryIndex).word }.joined()
        }
        func seg(of pieces: [SentencePiece]) -> String {
            pieces.map { entry(at: $0.entryIndex).seg }.joined(separator: "'")
        }
        func pathScores(_ pieces: [SentencePiece]) -> (lm: Double, user: Double, userWord: Double) {
            guard let lm else { return (0, 0, 0) }
            let base = sentencePathLMScore(pieces, lm: lm, userBigramBonus: userBigramBonus,
                                           contextScalar: contextScalar,
                                           contextPreviousScalar: contextPreviousScalar)
            var userWord = 0.0
            if userWordContextWeight != 0, let wordModel {
                var prevText: String? = contextWordId >= 0 ? wordModel.wordText(contextWordId) : nil
                for piece in pieces {
                    let word = entry(at: piece.entryIndex).word
                    if let prevText, prevText.count >= 2, word.count >= 2 {
                        userWord += userWordBigramBonus(prevText, word)
                    }
                    prevText = word
                }
            }
            return (base.lm, base.user, userWord)
        }
        let posWeight = PinyinDictionary.sentencePOSGrammarWeight
        let posModel = posLexicon
        func posGrammarScore(_ pieces: [SentencePiece]) -> Double {
            guard let posModel, posWeight != 0, !pieces.isEmpty else { return 0 }
            let words = pieces.map { entry(at: $0.entryIndex).word }
            let cats = words.map { posModel.category(of: $0) }
            func isVerbish(_ i: Int) -> Bool {
                if cats[i] == .verb { return true }
                // Compound verb phrases absent from the jieba lexicon (做得, 做完…) inherit the
                // class of their first character.
                if cats[i] == .unknown, words[i].count >= 2, let first = words[i].first {
                    return posModel.category(of: String(first)) == .verb
                }
                return false
            }
            func isDegreeComplementContext(nextWord: String, words: [String], at index: Int) -> Bool {
                if PinyinDictionary.degreeComplementCues.contains(nextWord) { return true }
                let stop = min(words.count, index + 4)
                if index < stop {
                    for k in index..<stop {
                        let w = words[k]
                        if PinyinDictionary.degreeComplementCues.contains(w)
                            || w.hasSuffix("起来") || w.hasSuffix("出来")
                            || w.hasSuffix("下来") || w.hasSuffix("下去") { return true }
                    }
                }
                return false
            }
            var total = 0.0
            for i in words.indices {
                let word = words[i]
                let cat = cats[i]
                // An adverb cannot be followed directly by the aspect particle 了 (再了/才了…);
                // an adjective + 了 is a natural change-of-state predicate (高了/冷了/贵了).
                if cat == .adverb, i + 1 < words.count, words[i + 1] == "了" {
                    total -= 8.0
                }
                if cat == .adjective, i + 1 < words.count, words[i + 1] == "了" {
                    total += 1.0
                }
                // 在了 is only valid after a verb (放在了桌子上); after a bare time/noun phrase it
                // is a mis-segmentation or mis-choice (我们下次在了).
                if word == "在", i + 1 < words.count, words[i + 1] == "了",
                   i == 0 || !isVerbish(i - 1) {
                    total -= 8.0
                }
                // The modal particle 吧 cannot take a nominal complement directly (吧店/吧明天),
                // and a single 吧 almost never starts a declarative sentence (吧手中… vs 把手中…).
                if word == "吧", i == 0, words.count > 1 {
                    total -= 6.0
                }
                // 再+(adverb)+verb+一下/一遍 is the standard pattern; progressive 在+(adverb)+verb
                // +一下/一遍 (在仔细检查一遍) is not (你在仔细检查一遍吧 → 再仔细检查一遍吧).
                if word == "在", i > 0, i + 1 < words.count {
                    var j = i + 1
                    if j < words.count, cats[j].isModifierLike { j += 1 }
                    if j < words.count, isVerbish(j), j + 1 < words.count,
                       ["一下", "一遍", "一次", "一回", "一声", "一趟", "一边"].contains(words[j + 1]) {
                        total -= 6.0
                    }
                }
                // A degree adverb cannot directly modify a numeral (真几十 vs 真及时).
                if cat == .numeral, i > 0, PinyinDictionary.degreeStarterWords.contains(words[i - 1]) {
                    total -= 4.0
                }
                if word == "吧" || cat == .modal, i + 1 < words.count {
                    let next = cats[i + 1]
                    if next == .noun || next == .time || next == .numeral || next == .measure || next == .locative {
                        total -= 4.0
                    }
                }

                // Conjunction 和/与/跟/同 cannot be followed immediately by a bare verb
                // (我们和做… vs 我们合作…).
                if cat == .conjunction, ["和", "与", "跟", "同"].contains(word),
                   i + 1 < words.count, isVerbish(i + 1) {
                    total -= 8.0
                }
                // After a verb, the frequency complement is 一遍 (检查一遍/再说一遍); 一边
                // immediately after a verb is the adverb "while", not a classifier.
                if word == "一边", i > 0, isVerbish(i - 1) { total -= 4.0 }
                if word == "一遍", i > 0, isVerbish(i - 1) { total += 1.0 }
                // POS-generalised 的/得/地 patterns: verb + degree/adjective complement → 得;
                // modifier/adverb + verb → 地. Include dictionary compound particle words
                // (得很/得很好) whose reading starts with de and whose tail is a degree phrase
                // (安排得很充实), while leaving lexical 得-verbs (得到/得知/得分) alone.
                if i > 0, i + 1 < words.count {
                    var particleChar: Character? = nil
                    var particleDegreeTail = false
                    var particleStem: String? = nil
                    if word == "的" || word == "得" || word == "地" {
                        particleChar = word.first
                    } else if word.count >= 2, let first = word.first,
                              first == "的" || first == "得" || first == "地" {
                        let seg = entry(at: pieces[i].entryIndex).seg
                        let firstSyllable = seg.split(separator: "'").first.map(String.init) ?? ""
                        if firstSyllable == "de", first == "得" {
                            let tail = String(word.dropFirst())
                            if PinyinDictionary.startsWithDegreeAdverb(tail) {
                                particleChar = "得"
                                particleDegreeTail = true
                            }
                        }
                    } else if word.count >= 2, let last = word.last,
                              last == "的" || last == "得" || last == "地" {
                        let stem = String(word.dropLast())
                        if PinyinDictionary.mannerAdverbs.contains(stem)
                            || PinyinDictionary.emotionStativeWords.contains(stem)
                            || (stem.count == 1 && PinyinDictionary.stativeSingleChars.contains(stem)) {
                            particleChar = last
                            particleStem = stem
                        }
                    }
                    if let particleChar {
                        let prevCat = cats[i - 1]
                        let nextCat = cats[i + 1]
                        let nextWord = words[i + 1]
                        let stemWord = particleStem ?? words[i - 1]
                        let stemCat = particleStem != nil ? posModel.category(of: stemWord) : prevCat
                        let stemIsManner = PinyinDictionary.mannerAdverbs.contains(stemWord)
                        let stemIsEmotion = PinyinDictionary.emotionStativeWords.contains(stemWord)
                        let stemIsStativeSingle = stemWord.count == 1
                            && PinyinDictionary.stativeSingleChars.contains(stemWord)
                        var degreeCue = false
                        let stop = min(words.count, i + 4)
                        if i + 1 < stop {
                            for k in (i + 1)..<stop {
                                let w = words[k]
                                if PinyinDictionary.degreeComplementCues.contains(w)
                                    || w.hasSuffix("起来") || w.hasSuffix("出来")
                                    || w.hasSuffix("下去") || w.hasSuffix("下来") {
                                    degreeCue = true
                                    break
                                }
                            }
                        }
                        var wanted: String? = nil
                        var strongParticle = false
                        if particleStem != nil, (stemIsEmotion || stemIsStativeSingle || stemCat == .adjective) {
                            if degreeCue {
                                wanted = "得"
                                strongParticle = nextWord == "像" || nextWord == "起来" || nextWord == "出来"
                                    || words[(i + 1)..<stop].contains(where: { $0.hasSuffix("起来") || $0.hasSuffix("出来") || $0 == "像" })
                            } else if stemIsManner, isVerbish(i + 1) {
                                wanted = "地"
                            } else if stemIsEmotion, nextCat.isNominal {
                                wanted = "得"
                            }
                        } else if particleStem != nil, stemWord.count >= 2,
                                  (stemIsManner || stemCat.isModifierLike), isVerbish(i + 1) {
                            wanted = "地"
                        } else if particleStem == nil, isDegreeComplementContext(nextWord: nextWord, words: words, at: i + 1)
                                    && (stemIsEmotion || stemIsStativeSingle || stemCat == .adjective || isVerbish(i - 1)) {
                            wanted = "得"
                        } else if isVerbish(i - 1) && (particleDegreeTail || nextCat.isModifierLike
                                                  || PinyinDictionary.degreeStarterWords.contains(nextWord)) {
                            wanted = "得"
                        } else if prevCat == .adjective, i + 2 < words.count, cats[i + 1].isNominal,
                                  ((i + 2)..<min(words.count, i + 5)).contains(where: { isVerbish($0) }) {
                            // 紧张的手心都出汗了 → 紧张得手心都出汗了 (degree complement clause).
                            wanted = "得"
                        } else if prevCat.isModifierLike, words[i - 1].count >= 2, isVerbish(i + 1) {
                            // Two-character manner modifiers take 地 (认真地学习), but a single
                            // character such as 快 must not turn 快递说 into 快地说.
                            wanted = "地"
                        }
                        if let wanted {
                            let match = String(particleChar) == wanted
                            let magnitude = strongParticle ? 8.0 : 6.0
                            total += match ? magnitude : (strongParticle ? -5.0 : -2.0)
                        }
                    }
                }
                // 的 followed by a bare bound noun (时/是/有) usually signals a missing content
                // noun (美好的事 vs 美好的时/是).
                if word == "的", i + 1 < words.count {
                    let nextWord = words[i + 1]
                    if nextWord == "时" || nextWord == "是" || nextWord == "有" {
                        total -= 3.0
                    }
                }
            }
            if let lastWord = words.last, let lastCat = cats.last {
                // Sentence-final 是 / adverb / preposition-conjunction is incomplete
                // (这是一件美好的是, 我想去看看还, 今天由于).
                if words.count > 1 {
                    if lastWord == "是" {
                        total -= 5.0
                    }

                    if lastCat == .adverb, lastWord.count == 1 {
                        total -= 7.0
                    }
                    if (lastCat == .preposition || lastCat == .conjunction),
                       !PinyinDictionary.sentenceFinalFunctionWordExceptions.contains(lastWord) {
                        total -= 5.0
                    }
                }
            }
            // A preposition 向 needs a predicate somewhere in the sentence (他向我的哥哥 is not a
            // sentence; 他像我的哥哥 has verb 像).
            if words.contains("向"), !(0..<words.count).contains(where: { cats[$0] == .adjective || cats[$0] == .idiom || isVerbish($0) }) {
                total -= 4.0
            }
            return total * posWeight
        }

        let topScores = pathScores(best.pieces)
        // Word-level feature terms for alternative ranking: word bigram lift, word trigram
        // lift, POS tag lift and embedding coherence. These are decomposed per word position so
        // a single/pair homophone swap only re-evaluates the handful of terms touching the
        // changed positions (crucial for keeping medium/long inputs fast).
        let wordFeatureWeight = PinyinDictionary.sentenceWordContextWeight
        let wordFeatureUsesLift = PinyinDictionary.wordLMUsesLift
        let wordFeatureLiftFloor = PinyinDictionary.wordLMLiftFloor
        let wordFeatureTriWeight = PinyinDictionary.sentenceWordTrigramWeight
        let wordFeatureTriFloor = PinyinDictionary.wordTrigramLiftFloor
        let wordFeatureTagWeight = PinyinDictionary.sentenceTagLMWeight
        let wordFeatureTagFloor = PinyinDictionary.tagLMLiftFloor
        let wordFeatureEmbedWeight = PinyinDictionary.sentenceEmbeddingDPWeight
        let wordFeatureEmbedBaseline = PinyinDictionary.sentenceEmbeddingBaseline
        let wordFeatureEmbedSingle = PinyinDictionary.sentenceEmbeddingSingleScale

        func wordBigramTerm(_ pieces: [SentencePiece], _ i: Int, prevWordId: Int32) -> Double {
            guard let wm = wordModel else { return 0 }
            let piece = pieces[i]
            let e = entry(at: piece.entryIndex)
            let word = e.word
            let curWordId = wordModelIds[piece.entryIndex]
            let scalarCount = word.unicodeScalars.count
            let appliesWordLM = !piece.isInitials
                && (!wordFeatureUsesLift || scalarCount >= 2 || PinyinDictionary.wordLMLiftsSingleChars)
            guard appliesWordLM else { return 0 }
            if wordFeatureUsesLift {
                let rawLift = Double(wm.lift(next: curWordId, after: prevWordId) ?? 0)
                var lift = max(rawLift, wordFeatureLiftFloor)
                if prevWordId >= 0 {
                    let prevText = wm.wordText(prevWordId)
                    var deBeforeNominal = false
                    if PinyinDictionary.wordLMDeBeforeNominalBypass, prevText == "的" {
                        deBeforeNominal = posLexicon?.category(of: word).isNominal ?? false
                    }
                    if PinyinDictionary.wordLMFunctionSingleChars.contains(prevText),
                       !PinyinDictionary.wordLMSinglePrevBypass.contains(prevText),
                       !deBeforeNominal {
                        lift *= PinyinDictionary.wordLMSinglePrevScale
                    }
                }
                return wordFeatureWeight * lift
            }
            return wordFeatureWeight * Double(wm.score(next: curWordId, after: prevWordId))
        }

        func wordTrigramTerm(_ pieces: [SentencePiece], _ i: Int,
                             prevPrevWordId: Int32, prevWordId: Int32) -> Double {
            guard let wtri = wordTrigramModel, wordFeatureTriWeight != 0 else { return 0 }
            let piece = pieces[i]
            let word = entry(at: piece.entryIndex).word
            let scalarCount = word.unicodeScalars.count
            let appliesWordLM = !piece.isInitials
                && (!wordFeatureUsesLift || scalarCount >= 2 || PinyinDictionary.wordLMLiftsSingleChars)
            let curWordId = wordModelIds[piece.entryIndex]
            guard appliesWordLM, curWordId >= 0, prevWordId >= 0, prevPrevWordId >= 0,
                  let raw = wtri.lift(next: curWordId, afterSecondLast: prevPrevWordId,
                                      afterLast: prevWordId) else { return 0 }
            return wordFeatureTriWeight * max(Double(raw), wordFeatureTriFloor)
        }

        func tagTerm(_ pieces: [SentencePiece], _ i: Int, prevWordId: Int32) -> Double {
            guard let tm = tagLanguageModel, wordFeatureTagWeight != 0 else { return 0 }
            let piece = pieces[i]
            guard !piece.isInitials, !piece.isFuzzy,
                  prevWordId >= 0, Int(prevWordId) < wordModelTagIds.count else { return 0 }
            let curTag = entryTagIds[piece.entryIndex]
            let prevTag = wordModelTagIds[Int(prevWordId)]
            guard curTag != UInt8.max, prevTag != UInt8.max else { return 0 }
            let lift = max(Double(tm.lift(previous: prevTag, current: curTag)), wordFeatureTagFloor)
            return wordFeatureTagWeight * lift
        }

        func embeddingFeatureTotal(_ pieces: [SentencePiece]) -> Double {
            guard let em = wordEmbeddingModel, wordFeatureEmbedWeight != 0 else { return 0 }
            var total = 0.0
            var lastContentId: Int32 = -1
            for piece in pieces {
                let word = entry(at: piece.entryIndex).word
                let curWordId = wordModelIds[piece.entryIndex]
                let cat = posLexicon?.category(of: word) ?? .unknown
                let isContent: Bool
                if word.count < 2 {
                    isContent = cat == .noun || cat == .verb || cat == .adjective || cat == .idiom
                } else {
                    isContent = !(cat == .particle || cat == .preposition || cat == .conjunction
                        || cat == .pronoun || cat == .modal || cat == .measure || cat == .numeral)
                }
                let curRow = entryEmbeddingRows[piece.entryIndex]
                if isContent, curRow >= 0, lastContentId >= 0 {
                    let prevRow = em.row(forWordId: lastContentId)
                    if prevRow >= 0 {
                        let sim = Double(em.similarity(rowA: prevRow, rowB: curRow))
                        let scale = word.count == 1 ? wordFeatureEmbedSingle : 1.0
                        total += wordFeatureEmbedWeight * scale * (sim - wordFeatureEmbedBaseline)
                    }
                }
                if isContent, curWordId >= 0 { lastContentId = curWordId }
            }
            return total
        }

        let featurePieceCount = best.pieces.count
        var oldBigramTerms = [Double](repeating: 0, count: featurePieceCount)
        var oldTriTerms = [Double](repeating: 0, count: featurePieceCount)
        var oldTagTerms = [Double](repeating: 0, count: featurePieceCount)
        for i in 0..<featurePieceCount {
            let prev: Int32 = i == 0 ? contextWordId : wordModelIds[best.pieces[i - 1].entryIndex]
            let pp: Int32 = i == 0 ? -1 : (i == 1 ? contextWordId : wordModelIds[best.pieces[i - 2].entryIndex])
            oldBigramTerms[i] = wordBigramTerm(best.pieces, i, prevWordId: prev)
            oldTriTerms[i] = wordTrigramTerm(best.pieces, i, prevPrevWordId: pp, prevWordId: prev)
            oldTagTerms[i] = tagTerm(best.pieces, i, prevWordId: prev)
        }
        let oldEmbedTotal = embeddingFeatureTotal(best.pieces)

        func localWordFeatureDelta(_ newPieces: [SentencePiece], changed: Set<Int>) -> Double {
            let nP = newPieces.count
            var total = 0.0
            var edgeIndices = Set<Int>()
            for k in changed {
                if k >= 0 && k < nP { edgeIndices.insert(k) }
                if k + 1 >= 0 && k + 1 < nP { edgeIndices.insert(k + 1) }
            }
            // Accumulate in text order: Set iteration can perturb floating-point ties.
            for i in edgeIndices.sorted() {
                let newPrev: Int32 = i == 0 ? contextWordId : wordModelIds[newPieces[i - 1].entryIndex]
                total += wordBigramTerm(newPieces, i, prevWordId: newPrev) - oldBigramTerms[i]
                total += tagTerm(newPieces, i, prevWordId: newPrev) - oldTagTerms[i]
            }
            var triIndices = Set<Int>()
            for k in changed {
                for add in 0...2 {
                    let i = k + add
                    if i >= 0 && i < nP { triIndices.insert(i) }
                }
            }
            for i in triIndices.sorted() {
                let prev: Int32 = i == 0 ? contextWordId : wordModelIds[newPieces[i - 1].entryIndex]
                let pp: Int32 = i == 0 ? -1 : (i == 1 ? contextWordId : wordModelIds[newPieces[i - 2].entryIndex])
                total += wordTrigramTerm(newPieces, i, prevPrevWordId: pp, prevWordId: prev) - oldTriTerms[i]
            }
            total += embeddingFeatureTotal(newPieces) - oldEmbedTotal
            return total
        }

        // Precompute per-piece context and prefix scores once so a single homophone swap can be
        // scored in O(changed piece + neighbours) instead of re-scoring the whole sentence. This
        // matters for multi-hundred-character compositions where there are hundreds of swaps.
        let pieceCount = best.pieces.count
        var pieceScalars: [[UInt32]] = []
        pieceScalars.reserveCapacity(pieceCount)
        var pieceWords: [String] = []
        pieceWords.reserveCapacity(pieceCount)
        for piece in best.pieces {
            let word = entry(at: piece.entryIndex).word
            pieceWords.append(word)
            pieceScalars.append(word.unicodeScalars.map(\.value))
        }
        let maskedLM = maskedWordModel
        let maskedWeight = PinyinDictionary.sentenceMaskedLMWeight
        let maskedPathWeight = PinyinDictionary.sentenceMaskedPathWeight
        let assocModel = wordAssocModel
        let assocWeight = PinyinDictionary.sentenceAssocWeight
        let assocWindow = PinyinDictionary.sentenceAssocWindow
        let maskedTokenPenalty = PinyinDictionary.sentenceMaskedTokenPenalty
        let bestModelIds: [Int32] = best.pieces.map { wordModelIds[$0.entryIndex] }
        var maskedContextQueryCache: [[Int32]: [Float]] = [:]
        func maskedContextIds(_ ids: [Int32], at index: Int, half: Int) -> [Int32] {
            var contextIds = [Int32](repeating: -1, count: 2 * half)
            for k in 0..<half {
                let j = index - half + k
                if j >= 0, j < ids.count { contextIds[k] = ids[j] }
            }
            for k in 0..<half {
                let j = index + 1 + k
                if j >= 0, j < ids.count { contextIds[half + k] = ids[j] }
            }
            return contextIds
        }
        func maskedQuery(forContext contextIds: [Int32]) -> [Float]? {
            guard let maskedLM, maskedWeight != 0 else { return nil }
            if let cached = maskedContextQueryCache[contextIds] { return cached }
            guard let q = maskedLM.query(contextWordIds: contextIds) else { return nil }
            maskedContextQueryCache[contextIds] = q
            return q
        }
        func maskedQueryAtBest(_ index: Int) -> [Float]? {
            guard let maskedLM, maskedWeight != 0, index >= 0, index < bestModelIds.count else { return nil }
            let contextIds = maskedContextIds(bestModelIds, at: index, half: maskedLM.window)
            return maskedQuery(forContext: contextIds)
        }
        func maskedDelta(at index: Int, altIndex: Int) -> Double {
            guard let maskedLM, maskedWeight != 0, index >= 0, index < bestModelIds.count,
                  let q = maskedQueryAtBest(index) else { return 0 }
            let origId = bestModelIds[index]
            let altId = wordModelIds[altIndex]
            guard origId >= 0, altId >= 0,
                  let origScore = maskedLM.score(query: q, wordModelId: origId),
                  let altScore = maskedLM.score(query: q, wordModelId: altId) else { return 0 }
            return maskedWeight * Double(altScore - origScore)
        }
        func assocDelta(at index: Int, altIndex: Int) -> Double {
            guard let assocModel, assocWeight != 0, index >= 0, index < bestModelIds.count else { return 0 }
            let altId = wordModelIds[altIndex]
            let origId = bestModelIds[index]
            guard altId >= 0 || origId >= 0 else { return 0 }
            var context: [Int32] = []
            context.reserveCapacity(2 * assocWindow)
            func usableContext(_ j: Int) -> Int32 {
                let id = bestModelIds[j]
                guard id >= 0 else { return -1 }
                guard PinyinDictionary.sentenceAssocContentOnly else { return id }
                let cat = posLexicon?.category(of: entry(at: best.pieces[j].entryIndex).word) ?? .unknown
                switch cat {
                case .particle, .preposition, .conjunction, .pronoun, .modal, .numeral, .measure, .adverb:
                    return -1
                default:
                    return id
                }
            }
            let lo = max(0, index - assocWindow)
            if lo < index {
                for j in lo..<index {
                    let id = usableContext(j)
                    if id >= 0 { context.append(id) }
                }
            }
            let hi = min(bestModelIds.count - 1, index + assocWindow)
            if index < hi {
                for j in (index + 1)...hi {
                    let id = usableContext(j)
                    if id >= 0 { context.append(id) }
                }
            }
            guard !context.isEmpty else { return 0 }
            func entryAssoc(_ entryIndex: Int, wordId: Int32) -> Float {
                var total: Float = wordId >= 0
                    ? assocModel.contextScore(wordId: wordId, contextIds: context) : 0
                for charId in entryCharModelIds[entryIndex] {
                    total += 0.5 * assocModel.contextScore(wordId: charId, contextIds: context)
                }
                return total
            }
            let origScore = entryAssoc(best.pieces[index].entryIndex, wordId: origId)
            let altScore = entryAssoc(altIndex, wordId: altId)
            return assocWeight * Double(altScore - origScore)
        }

        /// Sum of masked-LM logits over all scored positions of `pieces`, minus a per-token
        /// offset so paths with different token counts compare fairly.
        func maskedFullAdjusted(_ pieces: [SentencePiece]) -> Double {
            guard let maskedLM, pieces.count >= 2 else { return 0 }
            let ids = pieces.map { wordModelIds[$0.entryIndex] }
            let half = maskedLM.window
            var sum = 0.0
            var count = 0
            for i in ids.indices {
                guard ids[i] >= 0 else { continue }
                let contextIds = maskedContextIds(ids, at: i, half: half)
                guard let q = maskedQuery(forContext: contextIds),
                      let score = maskedLM.score(query: q, wordModelId: ids[i]) else { continue }
                sum += Double(score)
                count += 1
            }
            guard count > 0 else { return 0 }
            return sum - maskedTokenPenalty * Double(count)
        }

        var enteringPrevPrev = [UInt32](repeating: 0, count: pieceCount)
        var enteringPrev = [UInt32](repeating: 0, count: pieceCount)
        var prefixLM = [Double](repeating: 0, count: pieceCount + 1)
        var prefixUser = [Double](repeating: 0, count: pieceCount + 1)
        if let lm {
            let internalWeight = PinyinDictionary.sentenceInternalContextWeight
            var pp = contextPreviousScalar
            var pv = contextScalar
            for i in 0..<pieceCount {
                enteringPrevPrev[i] = pp
                enteringPrev[i] = pv
                let scalars = pieceScalars[i]
                var l = 0.0
                var u = 0.0
                if let first = scalars.first, let last = scalars.last {
                    l += charLanguageScore(next: first, afterLast: pv, afterPrev: pp, lm: lm)
                    if pv != 0 { u += userBigramBonus(pv, first) }
                    if scalars.count > 1 {
                        l += internalWeight * charLanguageScore(next: scalars[1], afterLast: first,
                                                               afterPrev: pv, lm: lm)
                        if scalars.count > 2 {
                            for t in 2..<scalars.count {
                                l += internalWeight * charLanguageScore(next: scalars[t],
                                                                        afterLast: scalars[t - 1],
                                                                        afterPrev: scalars[t - 2], lm: lm)
                            }
                        }
                        for t in 1..<scalars.count { u += userBigramBonus(scalars[t - 1], scalars[t]) }
                    }
                    if scalars.count >= 2 {
                        pp = scalars[scalars.count - 2]
                        pv = last
                    } else {
                        pp = pv
                        pv = last
                    }
                }
                prefixLM[i + 1] = prefixLM[i] + l
                prefixUser[i + 1] = prefixUser[i] + u
            }
        }
        let origLM = prefixLM[pieceCount]
        let origUser = prefixUser[pieceCount]
        func scoresAfterReplacing(_ index: Int, with altIndex: Int) -> (lm: Double, user: Double, userWord: Double) {
            guard let lm else { return (0, 0, 0) }
            let altScalars = entry(at: altIndex).word.unicodeScalars.map(\.value)
            let internalWeight = PinyinDictionary.sentenceInternalContextWeight
            var pp = enteringPrevPrev[index]
            var pv = enteringPrev[index]
            var localLM = 0.0
            var localUser = 0.0
            var j = index
            while j < pieceCount {
                let scalars = j == index ? altScalars : pieceScalars[j]
                if let first = scalars.first, let last = scalars.last {
                    localLM += charLanguageScore(next: first, afterLast: pv, afterPrev: pp, lm: lm)
                    if pv != 0 { localUser += userBigramBonus(pv, first) }
                    if scalars.count > 1 {
                        localLM += internalWeight * charLanguageScore(next: scalars[1], afterLast: first,
                                                                     afterPrev: pv, lm: lm)
                        if scalars.count > 2 {
                            for t in 2..<scalars.count {
                                localLM += internalWeight * charLanguageScore(next: scalars[t],
                                                                             afterLast: scalars[t - 1],
                                                                             afterPrev: scalars[t - 2], lm: lm)
                            }
                        }
                        for t in 1..<scalars.count { localUser += userBigramBonus(scalars[t - 1], scalars[t]) }
                    }
                    if scalars.count >= 2 {
                        pp = scalars[scalars.count - 2]
                        pv = last
                    } else {
                        pp = pv
                        pv = last
                    }
                }
                j += 1
                if j < pieceCount, pp == enteringPrevPrev[j], pv == enteringPrev[j] { break }
            }
            let newLM = prefixLM[index] + localLM + (origLM - prefixLM[j])
            let newUser = prefixUser[index] + localUser + (origUser - prefixUser[j])
            var newUserWord = topScores.userWord
            if userWordContextWeight != 0, let wordModel {
                func pairBonus(_ prev: String?, _ next: String) -> Double {
                    guard let prev, prev.count >= 2, next.count >= 2 else { return 0 }
                    return userWordBigramBonus(prev, next)
                }
                let altWord = entry(at: altIndex).word
                let prevText: String?
                if index > 0 {
                    prevText = pieceWords[index - 1]
                } else if contextWordId >= 0 {
                    prevText = wordModel.wordText(contextWordId)
                } else {
                    prevText = nil
                }
                newUserWord += pairBonus(prevText, altWord) - pairBonus(prevText, pieceWords[index])
                if index + 1 < pieceCount {
                    newUserWord += pairBonus(altWord, pieceWords[index + 1])
                        - pairBonus(pieceWords[index], pieceWords[index + 1])
                }
            }
            return (newLM, newUser, newUserWord)
        }

        let contextEmbedWeight = PinyinDictionary.sentenceContextEmbedWeight
        let contextEmbedWindow = PinyinDictionary.sentenceContextEmbedWindow
        let contextEmbedBaseline = PinyinDictionary.sentenceEmbeddingBaseline
        let contextEmbedSingle = PinyinDictionary.sentenceEmbeddingSingleScale

        /// Content-word embedding info (nil for function words / words without an embedding).
        func embeddingContentInfo(entryIndex: Int) -> (row: Int32, scale: Double)? {
            guard wordEmbeddingModel != nil, contextEmbedWeight != 0 else { return nil }
            let row = entryEmbeddingRows[entryIndex]
            guard row >= 0 else { return nil }
            let word = entry(at: entryIndex).word
            let cat = posLexicon?.category(of: word) ?? .unknown
            let isContent: Bool
            if word.count < 2 {
                isContent = cat == .noun || cat == .verb || cat == .adjective || cat == .idiom
            } else {
                isContent = !(cat == .particle || cat == .preposition || cat == .conjunction
                    || cat == .pronoun || cat == .modal || cat == .measure || cat == .numeral)
            }
            guard isContent else { return nil }
            return (row, word.count == 1 ? contextEmbedSingle : 1.0)
        }

        /// Whole-sentence semantic coherence: each content word is compared with the local
        /// bag of surrounding content words (function words are skipped), instead of only
        /// its immediate predecessor. This is the main signal for word-sense ambiguities
        /// (座位/作为, 练习/联系, 备份/悲愤, 钥匙/要是 …) where the topic words can be several
        /// positions away from the ambiguous word.
        func contextualSemanticScore(_ pieces: [SentencePiece]) -> Double {
            guard let em = wordEmbeddingModel, contextEmbedWeight != 0 else { return 0 }
            var rows: [(row: Int32, scale: Double)] = []
            rows.reserveCapacity(pieces.count)
            for piece in pieces {
                if let info = embeddingContentInfo(entryIndex: piece.entryIndex) {
                    rows.append((info.row, info.scale))
                }
            }
            guard rows.count >= 2 else { return 0 }
            var total = 0.0
            var scaleTotal = 0.0
            for i in rows.indices {
                let lo = max(0, i - contextEmbedWindow)
                let hi = min(rows.count - 1, i + contextEmbedWindow)
                var simSum = 0.0
                var weightSum = 0.0
                for j in lo...hi where j != i {
                    let distance = abs(j - i)
                    let weight = 1.0 / Double(distance)
                    simSum += weight * Double(em.similarity(rowA: rows[i].row, rowB: rows[j].row))
                    weightSum += weight
                }
                guard weightSum > 0 else { continue }
                let scale = rows[i].scale
                total += scale * (simSum / weightSum - contextEmbedBaseline)
                scaleTotal += scale
            }
            guard scaleTotal > 0 else { return 0 }
            return contextEmbedWeight * total
        }

        let topGrammar = posGrammarScore(best.pieces)
        let topContext = contextualSemanticScore(best.pieces)

        // Precompute content-word positions of the best path so a single same-reading swap can
        // be scored in O(window) instead of rescoring the whole sentence. This keeps long
        // compositions fast while remaining exact when the swapped word stays in the same
        // content/non-content class.
        struct TopContentInfo { let row: Int32; let scale: Double }
        var topContentList: [TopContentInfo] = []
        var contentIndexByPiece: [Int: Int] = [:]
        for (i, piece) in best.pieces.enumerated() {
            if let info = embeddingContentInfo(entryIndex: piece.entryIndex) {
                contentIndexByPiece[i] = topContentList.count
                topContentList.append(TopContentInfo(row: info.row, scale: info.scale))
            }
        }
        func localSemanticDelta(at pieceIndex: Int, altEntryIndex: Int,
                                origEntryIndex: Int) -> Double {
            guard contextEmbedWeight != 0, let em = wordEmbeddingModel else { return 0 }
            let origInfo = embeddingContentInfo(entryIndex: origEntryIndex)
            let altInfo = embeddingContentInfo(entryIndex: altEntryIndex)
            if origInfo == nil && altInfo == nil { return 0 }
            guard let origInfo, let altInfo, let c = contentIndexByPiece[pieceIndex] else {
                return Double.nan
            }
            let lo = max(0, c - contextEmbedWindow)
            let hi = min(topContentList.count - 1, c + contextEmbedWindow)
            var weightSum = 0.0
            var simOrigSum = 0.0
            var simAltSum = 0.0
            for j in lo...hi where j != c {
                let weight = 1.0 / Double(abs(j - c))
                let rowJ = topContentList[j].row
                simOrigSum += weight * Double(em.similarity(rowA: origInfo.row, rowB: rowJ))
                simAltSum += weight * Double(em.similarity(rowA: altInfo.row, rowB: rowJ))
                weightSum += weight
            }
            var ownOrig = 0.0
            var ownAlt = 0.0
            if weightSum > 0 {
                ownOrig = origInfo.scale * (simOrigSum / weightSum - contextEmbedBaseline)
                ownAlt = altInfo.scale * (simAltSum / weightSum - contextEmbedBaseline)
            }
            var neighborDelta = 0.0
            for j in topContentList.indices where j != c && abs(j - c) <= contextEmbedWindow {
                let jLo = max(0, j - contextEmbedWindow)
                let jHi = min(topContentList.count - 1, j + contextEmbedWindow)
                var neighborWeightSum = 0.0
                for k in jLo...jHi where k != j {
                    neighborWeightSum += 1.0 / Double(abs(k - j))
                }
                guard neighborWeightSum > 0 else { continue }
                let weightJC = 1.0 / Double(abs(j - c))
                let rowJ = topContentList[j].row
                let simDelta = Double(em.similarity(rowA: altInfo.row, rowB: rowJ)
                    - em.similarity(rowA: origInfo.row, rowB: rowJ))
                neighborDelta += topContentList[j].scale * (weightJC / neighborWeightSum) * simDelta
            }
            return contextEmbedWeight * ((ownAlt - ownOrig) + neighborDelta)
        }

        let topScore = best.score + topGrammar + topContext
        let topPath = Candidate(word: text(of: best.pieces), plainKey: letters, segKey: seg(of: best.pieces),
                                weight: 0, isAbbreviation: false, isSentence: true,
                                score: topScore)
        var results: [Candidate] = [topPath]
        var seen = Set<String>([topPath.word])
        var candidatePool: [SentenceAltCandidate] = [
            SentenceAltCandidate(score: topScore, text: topPath.word, seg: topPath.segKey,
                                 pieces: best.pieces, source: 0)
        ]
        var rerankedOutput: [Candidate]? = nil
        let bestBoundaries = best.pieces.map { "\($0.start)-\($0.end)" }
        let usePathMasked = maskedLM != nil && maskedPathWeight != 0
            && letters.count <= PinyinDictionary.sentenceMaskedRepassMaxLetters
        let topMaskedAdjusted = usePathMasked ? maskedFullAdjusted(best.pieces) : 0.0
        for path in paths.dropFirst() {
            let boundaries = path.pieces.map { "\($0.start)-\($0.end)" }
            guard boundaries != bestBoundaries else { continue }
            let word = text(of: path.pieces)
            guard !seen.contains(word) else { continue }
            var pathScore = path.score + posGrammarScore(path.pieces) + contextualSemanticScore(path.pieces)
            if usePathMasked {
                pathScore += maskedPathWeight * (maskedFullAdjusted(path.pieces) - topMaskedAdjusted)
            }
            guard pathScore >= topScore - PinyinDictionary.sentenceNBestMaxDrop else { continue }
            guard seen.insert(word).inserted else { continue }
            results.append(Candidate(word: word, plainKey: letters, segKey: seg(of: path.pieces),
                                     weight: 0, isAbbreviation: false, isSentence: true,
                                     score: pathScore))
            candidatePool.append(SentenceAltCandidate(score: pathScore, text: word,
                                                      seg: seg(of: path.pieces),
                                                      pieces: path.pieces, source: 0))
        }
        // Internal typo-repair lookups only need the leading sentence (limit 2, no N-best);
        // skip the much costlier homophone swap / pair pool generation for them.
        if !useNBest && limit <= 2 {
            results.sort { a, b in
                if a.score != b.score { return a.score > b.score }
                return a.word < b.word
            }
            return Array(results.prefix(limit))
        }

        // Homophone substitutions, one word position at a time, then pairs of two positions.
        // Two-position variants recover sentences where the context model misread two
        // homophones together (那家…买 → 哪家…卖); each single swap of the pair is usually a
        // plausible alternative on its own, so pairing the near-miss singles stays cheap.
        let maxDrop = PinyinDictionary.sentenceAlternativeMaxDrop
        struct SingleSwap {
            let finalScore: Double     // path score + grammar + contextual semantics
            let text: String
            let seg: String
            let index: Int
            let altIndex: Int
            let originalWeight: Double
            let altWeight: Double
        }
        var singlePool: [SingleSwap] = []
        var alternatives: [SentenceAltCandidate] = []
        struct PendingSwap {
            let index: Int
            let altIndex: Int
            let cheapDelta: Double
            let approxFinal: Double
        }
        var pending: [PendingSwap] = []
        // For long paths, score grammar/text only for the most promising swaps; iterating
        // every same-reading word across a 300+ word paragraph would run the grammar scorer
        // thousands of times per keystroke.
        let pendingBudget = pieceCount <= 36 ? Int.max : max(120, poolLimit * 3)
        for index in best.pieces.indices {
            let piece = best.pieces[index]
            let original = entry(at: piece.entryIndex)
            let originalWeight = Double(max(original.weight, 1))
            for altIndex in entries(withPlainKey: original.plain) {
                let alt = entry(at: altIndex)
                // Entries are sorted by weight descending for one reading, so once the ratio
                // fails no later alternative can qualify either.
                if Double(alt.weight) * PinyinDictionary.sentenceReplacementMinWeightRatio < originalWeight {
                    break
                }
                if alt.word == original.word { continue }
                // Same reading including syllable boundaries (excludes 先 vs 西安 style pairs).
                if alt.seg != original.seg { continue }
                let newScores = scoresAfterReplacing(index, with: altIndex)
                // Cheap delta first (O(1) local scores) so long paragraphs can prune the
                // pending swaps to a small budget before paying O(sentence length) word-level
                // feature scoring for each survivor.
                let cheapDelta = log(Double(max(alt.weight, 1))) - log(originalWeight)
                    + log(max(wordBoost(alt.word), 1.0)) - log(max(wordBoost(original.word), 1.0))
                    + contextWeight * (newScores.lm - topScores.lm)
                    + userContextWeight * (newScores.user - topScores.user)
                    + userWordContextWeight * (newScores.userWord - topScores.userWord)
                    + maskedDelta(at: index, altIndex: altIndex)
                    + assocDelta(at: index, altIndex: altIndex)
                let approxNewScore = min(best.score + cheapDelta, best.score - 0.001)
                let localSemantic = localSemanticDelta(at: index, altEntryIndex: altIndex,
                                                       origEntryIndex: piece.entryIndex)
                let approxFinal = approxNewScore + topGrammar + topContext
                    + (localSemantic.isNaN ? 0 : localSemantic)
                if pending.count < pendingBudget || pieceCount <= 36 {
                    pending.append(PendingSwap(index: index, altIndex: altIndex,
                                               cheapDelta: cheapDelta, approxFinal: approxFinal))
                } else if approxFinal >= topScore - maxDrop - 30.0 {
                    pending.append(PendingSwap(index: index, altIndex: altIndex,
                                               cheapDelta: cheapDelta, approxFinal: approxFinal))
                }
            }
        }
        if pending.count > pendingBudget {
            // Keep entries that could pass the grammar margin as well as the best approximate
            // ones; sort by approximate score and keep the budget.
            pending.sort { a, b in
                a.approxFinal != b.approxFinal ? a.approxFinal > b.approxFinal
                    : (a.index, a.altIndex) < (b.index, b.altIndex)
            }
            pending = Array(pending.prefix(pendingBudget))
        }
        for item in pending {
            let index = item.index
            let altIndex = item.altIndex
            let piece = best.pieces[index]
            let original = entry(at: piece.entryIndex)
            let alt = entry(at: altIndex)
            let originalWeight = Double(max(original.weight, 1))
            var replaced = best.pieces
            replaced[index] = SentencePiece(entryIndex: altIndex, start: piece.start, end: piece.end)
            let newText = text(of: replaced)
            if seen.contains(newText) { continue }
            // Full word-level feature delta (word bigram/trigram, POS tag, embeddings) only
            // for swaps that survived the pending budget.
            let wordFeatureDelta = localWordFeatureDelta(replaced, changed: [index])
            let newScore = min(best.score + item.cheapDelta + wordFeatureDelta, best.score - 0.001)
            // Judge alternatives by their *final* score (LM + grammar + semantics), so a
            // correction such as 的→得 or 公正→工整 is not filtered out before its bonus applies.
            let altGrammar = posGrammarScore(replaced)
            let localSemantic = localSemanticDelta(at: index, altEntryIndex: altIndex,
                                                   origEntryIndex: piece.entryIndex)
            let altContext = (localSemantic.isNaN || !PinyinDictionary.sentenceContextEmbedLocal)
                ? contextualSemanticScore(replaced)
                : topContext + localSemantic
            let finalAlt = newScore + altGrammar + altContext
            if finalAlt >= topScore - maxDrop {
                alternatives.append(SentenceAltCandidate(score: finalAlt, text: newText, seg: seg(of: replaced), pieces: replaced, source: 1))
            }
            // Keep near misses as pair material: two swaps can lift each other (e.g. 哪
            // makes 卖 more likely after it).
            if finalAlt >= topScore - maxDrop - 4.0 {
                singlePool.append(SingleSwap(finalScore: finalAlt,
                                             text: newText, seg: seg(of: replaced), index: index,
                                             altIndex: altIndex, originalWeight: originalWeight,
                                             altWeight: Double(max(alt.weight, 1))))
            }
        }
        // Two-position variants. Enumerating every pair and re-scoring the whole sentence for
        // each one is O(pool² × sentence length), which made long sentences sluggish once the
        // alternative pool grew. Instead combine the single-swap deltas to rank all pairs
        // cheaply, then exactly re-score only the most promising ones (LM/user context at the
        // boundary between two swapped positions can shift a pair's true score slightly).
        var pairs: [SentenceAltCandidate] = []
        if singlePool.count > 1, pieceCount <= 40, seen.count + alternatives.count < poolLimit + PinyinDictionary.pairOverflow {
            singlePool.sort { a, b in
                a.finalScore != b.finalScore ? a.finalScore > b.finalScore : a.text < b.text
            }
            let pairPool = Array(singlePool.prefix(32))
            let approximateSlack = 3.0
            var approximate: [(approx: Double, i: Int, j: Int)] = []
            approximate.reserveCapacity(pairPool.count * (pairPool.count - 1) / 2)
            for i in 0..<pairPool.count {
                for j in (i + 1)..<pairPool.count {
                    let a = pairPool[i]
                    let b = pairPool[j]
                    if a.index == b.index { continue }
                    // Single-swap total deltas (grammar + semantics included) add up well
                    // enough to rank pairs before exact re-scoring.
                    let approx = a.finalScore + b.finalScore - topScore
                    guard approx >= topScore - maxDrop - approximateSlack else { continue }
                    approximate.append((approx, i, j))
                }
            }
            approximate.sort { a, b in
                a.approx != b.approx ? a.approx > b.approx : (pairPool[a.i].text, pairPool[a.j].text) < (pairPool[b.i].text, pairPool[b.j].text)
            }
            let exactBudget = min(approximate.count, max(48, poolLimit))
            for item in approximate.prefix(exactBudget) {
                let a = pairPool[item.i]
                let b = pairPool[item.j]
                var replaced = best.pieces
                let pieceA = best.pieces[a.index]
                let pieceB = best.pieces[b.index]
                replaced[a.index] = SentencePiece(entryIndex: a.altIndex, start: pieceA.start, end: pieceA.end)
                replaced[b.index] = SentencePiece(entryIndex: b.altIndex, start: pieceB.start, end: pieceB.end)
                let newText = text(of: replaced)
                if seen.contains(newText) { continue }
                let newScores = pathScores(replaced)
                let aOriginalWord = entry(at: best.pieces[a.index].entryIndex).word
                let bOriginalWord = entry(at: best.pieces[b.index].entryIndex).word
                let delta = log(a.altWeight) - log(a.originalWeight) + log(b.altWeight) - log(b.originalWeight)
                    + log(max(wordBoost(entry(at: a.altIndex).word), 1.0)) - log(max(wordBoost(aOriginalWord), 1.0))
                    + log(max(wordBoost(entry(at: b.altIndex).word), 1.0)) - log(max(wordBoost(bOriginalWord), 1.0))
                    + contextWeight * (newScores.lm - topScores.lm)
                    + userContextWeight * (newScores.user - topScores.user)
                    + userWordContextWeight * (newScores.userWord - topScores.userWord)
                    + maskedDelta(at: a.index, altIndex: a.altIndex)
                    + maskedDelta(at: b.index, altIndex: b.altIndex)
                    + assocDelta(at: a.index, altIndex: a.altIndex)
                    + assocDelta(at: b.index, altIndex: b.altIndex)
                    + localWordFeatureDelta(replaced, changed: [a.index, b.index])
                let newScore = min(best.score + delta, best.score - 0.001)
                let pairGrammar = posGrammarScore(replaced)
                let pairContext = contextualSemanticScore(replaced)
                let pairTotal = newScore + pairGrammar + pairContext
                guard pairTotal >= topScore - maxDrop else { continue }
                // A two-position variant must not jump ahead of its better single-swap
                // component (一边/一遍 and similar measure-word confusions would otherwise
                // get promoted just because both words are individually frequent).
                let cappedScore: Double
                if PinyinDictionary.sentencePairCap {
                    let bestSingleFinal = max(a.finalScore, b.finalScore)
                    cappedScore = min(pairTotal, bestSingleFinal - 0.001)
                } else {
                    cappedScore = pairTotal
                }
                guard cappedScore >= topScore - maxDrop else { continue }
                pairs.append(SentenceAltCandidate(score: cappedScore, text: newText, seg: seg(of: replaced), pieces: replaced, source: 2))
            }
            // Three-position swaps recover long sentences with three independent homophones
            // (豆浆和油条…排队, 同事昨天请…). Rank triples by the sum of their single-swap
            // deltas, then exactly re-score only the most promising few.
            if PinyinDictionary.sentenceTripleSwaps, pieceCount <= 40, singlePool.count >= 3,
               letters.count <= PinyinDictionary.sentenceMaskedRepassMaxLetters {
                let triplePool = Array(singlePool.prefix(16))
                var approxTriples: [(approx: Double, i: Int, j: Int, k: Int)] = []
                if triplePool.count >= 3 {
                    for i in 0..<(triplePool.count - 2) {
                        for j in (i + 1)..<(triplePool.count - 1) {
                            for k in (j + 1)..<triplePool.count {
                                let a = triplePool[i], b = triplePool[j], c = triplePool[k]
                                if a.index == b.index || a.index == c.index || b.index == c.index { continue }
                                let approx = a.finalScore + b.finalScore + c.finalScore - 2.0 * topScore
                                guard approx >= topScore - maxDrop - approximateSlack else { continue }
                                approxTriples.append((approx, i, j, k))
                            }
                        }
                    }
                }
                approxTriples.sort { a, b in
                    if a.approx != b.approx { return a.approx > b.approx }
                    return (triplePool[a.i].text, triplePool[a.j].text, triplePool[a.k].text)
                        < (triplePool[b.i].text, triplePool[b.j].text, triplePool[b.k].text)
                }
                let tripleBudget = min(approxTriples.count, 32)
                for item in approxTriples.prefix(tripleBudget) {
                    let swaps = [triplePool[item.i], triplePool[item.j], triplePool[item.k]]
                    var replaced = best.pieces
                    for s in swaps {
                        let piece = best.pieces[s.index]
                        replaced[s.index] = SentencePiece(entryIndex: s.altIndex, start: piece.start, end: piece.end)
                    }
                    let newText = text(of: replaced)
                    if seen.contains(newText) { continue }
                    let newScores = pathScores(replaced)
                    var delta = 0.0
                    for s in swaps {
                        let originalWord = entry(at: best.pieces[s.index].entryIndex).word
                        let altWord = entry(at: s.altIndex).word
                        delta += log(s.altWeight) - log(s.originalWeight)
                            + log(max(wordBoost(altWord), 1.0)) - log(max(wordBoost(originalWord), 1.0))
                        delta += maskedDelta(at: s.index, altIndex: s.altIndex)
                        delta += assocDelta(at: s.index, altIndex: s.altIndex)
                    }
                    delta += contextWeight * (newScores.lm - topScores.lm)
                        + userContextWeight * (newScores.user - topScores.user)
                        + userWordContextWeight * (newScores.userWord - topScores.userWord)
                        + localWordFeatureDelta(replaced, changed: Set(swaps.map { $0.index }))
                    let newScore = min(best.score + delta, best.score - 0.001)
                    let tripleGrammar = posGrammarScore(replaced)
                    let tripleContext = contextualSemanticScore(replaced)
                    let total = newScore + tripleGrammar + tripleContext
                    guard total >= topScore - maxDrop else { continue }
                    pairs.append(SentenceAltCandidate(score: total, text: newText, seg: seg(of: replaced), pieces: replaced, source: 3))
                }
            }
            pairs.sort { a, b in a.score != b.score ? a.score > b.score : a.text < b.text }
        }

        // Local-search expansion: re-segment windows of the winning path and of the best
        // intermediate states, then repeat. Existing single/pair swaps only replace a piece by
        // another word with exactly the same syllable boundaries; this pass also allows splits,
        // merges and boundary shifts (土拍 → 图|拍, 只|助 → 植株, 将|案件|时 → 见|干|见|湿) and
        // can combine such edits with homophone fixes elsewhere (multi-error long sentences).
        var localAlternatives: [SentenceAltCandidate] = []
        if PinyinDictionary.sentenceLocalSearch, useNBest, limit > 2,
           letters.count <= PinyinDictionary.sentenceLocalSearchMaxLetters,
           best.pieces.allSatisfy({ !$0.isInitials && !$0.isFuzzy }) {
            let localChars = Array(letters)
            let localPenalty = PinyinDictionary.sentenceWordPenalty
            let localContextWeight = PinyinDictionary.sentenceContextWeight
            let localInternalWeight = PinyinDictionary.sentenceInternalContextWeight
            let localFuzzyPenalty = PinyinDictionary.sentenceFuzzyPenalty
            let localTrigramActive = trigramModel != nil && PinyinDictionary.sentenceTrigramWeight > 0
            let localWordLM = wordModel
            let localWordTriLM = wordTrigramModel
            let localWordTriWeight = PinyinDictionary.sentenceWordTrigramWeight
            let localEmbedLM = wordEmbeddingModel
            let localEmbedWeight = PinyinDictionary.sentenceEmbeddingDPWeight
            let localEmbedBaseline = PinyinDictionary.sentenceEmbeddingBaseline
            let localEmbedSingle = PinyinDictionary.sentenceEmbeddingSingleScale
            let localTagLM = tagLanguageModel
            let localTagWeight = PinyinDictionary.sentenceTagLMWeight
            let localCharLM = languageModel
            let localWordContextWeight = PinyinDictionary.sentenceWordContextWeight
            let localWordUsesLift = PinyinDictionary.wordLMUsesLift
            let localLiftFloor = PinyinDictionary.wordLMLiftFloor
            let localTriFloor = PinyinDictionary.wordTrigramLiftFloor
            let localTagFloor = PinyinDictionary.tagLMLiftFloor
            let localSingleEntries = PinyinDictionary.sentenceLocalSearchSingleEntries
            let localMultiEntries = PinyinDictionary.sentenceLocalSearchMultiEntries
            let localBeamWidth = PinyinDictionary.sentenceLocalSearchBeamWidth
            let localWindowResults = PinyinDictionary.sentenceLocalSearchMaxResults
            let localMaxSpan = PinyinDictionary.sentenceLocalSearchMaxSpan
            // Local search is most valuable on short/medium sentences. Long
            // prefixes are typed repeatedly, so use a smaller adaptive budget
            // instead of paying the full search cost on every keystroke.
            let localScale = letters.count > 96 ? 0.5 : (letters.count > 64 ? 0.75 : 1.0)
            let localRounds = max(1, Int(ceil(Double(PinyinDictionary.sentenceLocalSearchRounds) * localScale)))
            let localBeam = max(1, Int(ceil(Double(PinyinDictionary.sentenceLocalSearchBeam) * localScale)))
            let localMaxDrop = PinyinDictionary.sentenceLocalSearchMaxDrop
            let localFrontierDrop = PinyinDictionary.sentenceLocalSearchFrontierDrop
            let localRescoreBudget = max(24, Int(Double(PinyinDictionary.sentenceLocalSearchRescoreBudget) * localScale))
            let localUseMasked = PinyinDictionary.sentenceLocalSearchUseMasked
            let localMaskedActive = usePathMasked && localUseMasked
            let localMaskedWeight = maskedPathWeight
            let localMaskedTop = topMaskedAdjusted

            // Exact recomputation of the DP base-score components (word frequencies, char LM,
            // word bigram/trigram, POS tag bigram, embedding coherence) for an arbitrary piece
            // sequence, anchored at the same left context as sentencePaths.
            struct LocalParts {
                var lex = 0.0
                var charLM = 0.0
                var userLM = 0.0
                var wordBigram = 0.0
                var wordTrigram = 0.0
                var tagLM = 0.0
                var embedDP = 0.0
                var maskedAdj = 0.0
                var maskedMean = 0.0
                var maskedCount = 0.0
                var grammar = 0.0
                var semantic = 0.0
                var pieceCount = 0.0
                var singleCount = 0.0
                var contentCount = 0.0
                var lowWeightCount = 0.0
                var rareWeightCount = 0.0
                var minLogWeight = 0.0
                var meanLogWeight = 0.0
                var total: Double { lex + charLM + userLM + wordBigram + wordTrigram + tagLM + embedDP }
            }
            func piecesBreakdown(_ pieces: [SentencePiece]) -> LocalParts {
                var parts = LocalParts()
                var prevPrevLast: UInt32 = localTrigramActive ? contextPreviousScalar : 0
                var prevLast: UInt32 = contextScalar
                var prevWordId: Int32 = contextWordId
                var prevPrevWordId: Int32 = -1
                var prevContent: Int32 = -1
                let totalLetters = localChars.count
                var sumLogWeight = 0.0
                var minLogWeight = Double.greatestFiniteMagnitude
                for piece in pieces {
                    let e = entry(at: piece.entryIndex)
                    let scalars = e.word.unicodeScalars.map(\.value)
                    guard let firstScalar = scalars.first, let lastScalar = scalars.last else { continue }
                    let logWeight = log(Double(max(e.weight, 1)))
                    sumLogWeight += logWeight
                    if logWeight < minLogWeight { minLogWeight = logWeight }
                    parts.pieceCount += 1
                    if e.word.count == 1 { parts.singleCount += 1 }
                    if e.weight < 500 { parts.lowWeightCount += 1 }
                    if e.weight < 50 { parts.rareWeightCount += 1 }
                    var wordScore = logWeight - localPenalty
                    let learnedBoost = wordBoost(e.word)
                    if learnedBoost > 1.0 { wordScore += log(learnedBoost) }
                    if piece.isFuzzy { wordScore -= localFuzzyPenalty }
                    if wholeWordBonus, pieces.count == 1, piece.start == 0, piece.end == totalLetters,
                       !piece.isInitials, !piece.isFuzzy,
                       Double(e.weight) >= PinyinDictionary.typoStrongWordWeight {
                        wordScore += PinyinDictionary.sentenceWholeWordBonus
                    }
                    if scalars.count >= 2, !contextNgrams.isEmpty, contextNgrams.contains(e.word) {
                        wordScore += PinyinDictionary.sentenceTopicBonus
                    }
                    parts.lex += wordScore
                    var internalLMScore = 0.0
                    if scalars.count > 2, let localCharLM {
                        for t in 2..<scalars.count {
                            internalLMScore += charLanguageScore(next: scalars[t],
                                                                 afterLast: scalars[t - 1],
                                                                 afterPrev: scalars[t - 2],
                                                                 lm: localCharLM)
                        }
                    }
                    var lmScore = localInternalWeight * internalLMScore
                    if let localCharLM {
                        lmScore += charLanguageScore(next: firstScalar, afterLast: prevLast,
                                                     afterPrev: prevPrevLast, lm: localCharLM)
                        if scalars.count > 1 {
                            lmScore += localInternalWeight * charLanguageScore(
                                next: scalars[1], afterLast: firstScalar,
                                afterPrev: prevLast, lm: localCharLM)
                        }
                    }
                    parts.charLM += localContextWeight * lmScore
                    var userScore = 0.0
                    if prevLast != 0 {
                        let firstUnscaled = scalars[0]
                        userScore += userBigramBonus(prevLast, firstUnscaled)
                    }
                    if scalars.count > 1 {
                        for t in 1..<scalars.count {
                            userScore += userBigramBonus(scalars[t - 1], scalars[t])
                        }
                    }
                    let curWord: Int32 = localWordLM != nil ? wordModelIds[piece.entryIndex] : -1
                    let wordLength = e.word.count
                    let wordCat = posLexicon?.category(of: e.word) ?? .unknown
                    let isContentWord: Bool
                    if wordLength < 2 {
                        isContentWord = wordCat == .noun || wordCat == .verb
                            || wordCat == .adjective || wordCat == .idiom
                    } else {
                        isContentWord = !(wordCat == .particle || wordCat == .preposition
                            || wordCat == .conjunction || wordCat == .pronoun || wordCat == .modal
                            || wordCat == .measure || wordCat == .numeral)
                    }
                    if isContentWord { parts.contentCount += 1 }
                    let curEmbedRow = entryEmbeddingRows[piece.entryIndex]
                    let wordLMApplies = localWordLM != nil && !piece.isInitials
                        && (!localWordUsesLift || scalars.count >= 2
                            || PinyinDictionary.wordLMLiftsSingleChars)
                    var wordContextBonus = 0.0
                    if let localWordLM, wordLMApplies {
                        if localWordUsesLift {
                            let rawLift = Double(localWordLM.lift(next: curWord, after: prevWordId) ?? 0)
                            var lift = max(rawLift, localLiftFloor)
                            if prevWordId >= 0 {
                                let prevText = localWordLM.wordText(prevWordId)
                                var deBeforeNominal = false
                                if PinyinDictionary.wordLMDeBeforeNominalBypass, prevText == "的" {
                                    deBeforeNominal = posLexicon?.category(of: e.word).isNominal ?? false
                                }
                                if PinyinDictionary.wordLMFunctionSingleChars.contains(prevText),
                                   !PinyinDictionary.wordLMSinglePrevBypass.contains(prevText),
                                   !deBeforeNominal {
                                    lift *= PinyinDictionary.wordLMSinglePrevScale
                                }
                            }
                            wordContextBonus = localWordContextWeight * lift
                        } else {
                            wordContextBonus = localWordContextWeight
                                * Double(localWordLM.score(next: curWord, after: prevWordId))
                        }
                    }
                    parts.wordBigram += wordContextBonus
                    var userWordBonus = 0.0
                    if PinyinDictionary.sentenceUserWordContextWeight != 0, prevWordId >= 0,
                       let localWordLM {
                        let prevText = localWordLM.wordText(prevWordId)
                        if prevText.count >= 2, e.word.count >= 2 {
                            userWordBonus = PinyinDictionary.sentenceUserWordContextWeight
                                * userWordBigramBonus(prevText, e.word)
                        }
                    }
                    parts.userLM += PinyinDictionary.sentenceUserContextWeight * userScore + userWordBonus
                    var tagBonus = 0.0
                    if let localTagLM, localTagWeight != 0, !piece.isInitials, !piece.isFuzzy,
                       prevWordId >= 0, Int(prevWordId) < wordModelTagIds.count {
                        let curTag = entryTagIds[piece.entryIndex]
                        let prevTag = wordModelTagIds[Int(prevWordId)]
                        if curTag != UInt8.max, prevTag != UInt8.max {
                            tagBonus = localTagWeight
                                * max(Double(localTagLM.lift(previous: prevTag, current: curTag)),
                                      localTagFloor)
                        }
                    }
                    parts.tagLM += tagBonus
                    var embedBonus = 0.0
                    if PinyinDictionary.sentenceStateEmbedding,
                       let localEmbedLM, localEmbedWeight != 0, isContentWord, curEmbedRow >= 0,
                       prevContent >= 0 {
                        let prevRow = localEmbedLM.row(forWordId: prevContent)
                        if prevRow >= 0 {
                            let sim = Double(localEmbedLM.similarity(rowA: prevRow, rowB: curEmbedRow))
                            let scale = wordLength == 1 ? localEmbedSingle : 1.0
                            embedBonus = localEmbedWeight * scale * (sim - localEmbedBaseline)
                        }
                    }
                    parts.embedDP += embedBonus
                    var wordTrigramBonus = 0.0
                    if PinyinDictionary.sentenceStateWordTrigram,
                       let localWordTriLM, localWordTriWeight != 0, wordLMApplies,
                       curWord >= 0, prevWordId >= 0, prevPrevWordId >= 0,
                       let rawTri = localWordTriLM.lift(next: curWord,
                                                        afterSecondLast: prevPrevWordId,
                                                        afterLast: prevWordId) {
                        wordTrigramBonus = localWordTriWeight
                            * max(Double(rawTri), localTriFloor)
                    }
                    parts.wordTrigram += wordTrigramBonus
                    // Advance DP state history.
                    let nextPrevLast: UInt32
                    if localTrigramActive {
                        nextPrevLast = scalars.count >= 2 ? scalars[scalars.count - 2] : prevLast
                    } else {
                        nextPrevLast = 0
                    }
                    let nextLastContent: Int32
                    if PinyinDictionary.sentenceStateEmbedding {
                        nextLastContent = (isContentWord && curWord >= 0) ? curWord : prevContent
                    } else {
                        nextLastContent = -1
                    }
                    prevPrevWordId = PinyinDictionary.sentenceStateWordTrigram ? prevWordId : -1
                    prevPrevLast = nextPrevLast
                    prevLast = lastScalar
                    prevWordId = curWord
                    prevContent = nextLastContent
                }
                if parts.pieceCount > 0 {
                    parts.meanLogWeight = sumLogWeight / parts.pieceCount
                    parts.minLogWeight = minLogWeight
                }
                return parts
            }
            func piecesBaseScore(_ pieces: [SentencePiece]) -> Double {
                piecesBreakdown(pieces).total
            }

            let localDebug = ProcessInfo.processInfo.environment["PINYIN_LOCAL_DEBUG"] != nil
            if localDebug {
                let desc = best.pieces.map { p -> String in
                    let e = entry(at: p.entryIndex)
                    return "\(e.word)[\(e.plain):\(p.start)-\(p.end)]"
                }.joined(separator: " ")
                print("LOCAL best=\(desc) topScore=\(topScore)")
            }
            let localTopBase = piecesBaseScore(best.pieces)
            func localFullScore(_ pieces: [SentencePiece]) -> Double {
                var delta = piecesBaseScore(pieces) - localTopBase
                delta += posGrammarScore(pieces) - topGrammar
                delta += contextualSemanticScore(pieces) - topContext
                if localMaskedActive {
                    delta += localMaskedWeight * (maskedFullAdjusted(pieces) - localMaskedTop)
                }
                return topScore + delta
            }
            func localCheapScore(_ pieces: [SentencePiece]) -> Double {
                piecesBaseScore(pieces) + posGrammarScore(pieces)
            }

            // Dictionary entry lists for every letter span touched by the search, cached.
            var spanEntryCache: [Int: [Int]] = [:]
            var entryScalarsCache: [Int: [UInt32]] = [:]
            func scalarList(_ entryIndex: Int) -> [UInt32] {
                if let cached = entryScalarsCache[entryIndex] { return cached }
                let list = entry(at: entryIndex).word.unicodeScalars.map(\.value)
                entryScalarsCache[entryIndex] = list
                return list
            }
            func entriesForSpan(_ start: Int, _ end: Int) -> [Int] {
                let key = (start << 16) | end
                if let cached = spanEntryCache[key] { return cached }
                let str = String(localChars[start..<end])
                let needed = forcedBoundaries.filter { $0 > start && $0 < end }
                    .map { $0 - start }
                let limit = syllables.contains(str) ? localSingleEntries : localMultiEntries
                let list = bestEntryIndices(forPlainKey: str, alignedBoundaries: needed, limit: limit)
                spanEntryCache[key] = list
                return list
            }

            struct LocalPartial {
                var pieces: [SentencePiece]
                var score: Double
                var pp: UInt32
                var pv: UInt32
            }
            struct RepCacheKey: Hashable {
                let start: Int
                let end: Int
                let maxOut: Int
                let pp: UInt32
                let pv: UInt32
                let bounds: [Int]
                let allowSame: Bool
            }
            var repsCache: [RepCacheKey: [(score: Double, pieces: [SentencePiece])]] = [:]
            // Re-segment one letter span into 1...maxOutPieces dictionary words. A small
            // character-LM beam keeps the promising combinations without enumerating the
            // Cartesian product of all homophones for every sub-span.
            func reSegmentations(spanStart: Int, spanEnd: Int, maxOutPieces: Int,
                                 entryPP: UInt32, entryPV: UInt32,
                                 originalBoundaries: Set<Int>,
                                 allowSameBoundary: Bool) -> [(score: Double, pieces: [SentencePiece])] {
                var byPos: [Int: [LocalPartial]] = [:]
                byPos[spanStart] = [LocalPartial(pieces: [], score: 0, pp: entryPP, pv: entryPV)]
                var pos = spanStart
                while pos < spanEnd {
                    guard let rawStates = byPos[pos], !rawStates.isEmpty else {
                        pos += 1
                        continue
                    }
                    var states = rawStates
                    if states.count > localBeamWidth {
                        states.sort { $0.score > $1.score }
                        states.removeLast(states.count - localBeamWidth)
                    }
                    for state in states {
                        if state.pieces.count >= maxOutPieces { continue }
                        let maxEnd = min(spanEnd, pos + 24)
                        for end in (pos + 1)...maxEnd {
                            let candidates = entriesForSpan(pos, end)
                            if candidates.isEmpty { continue }
                            for entryIndex in candidates {
                                let scalars = scalarList(entryIndex)
                                guard let first = scalars.first, let last = scalars.last else { continue }
                                var charScore = 0.0
                                if let localCharLM {
                                    charScore += charLanguageScore(next: first, afterLast: state.pv,
                                                                   afterPrev: state.pp, lm: localCharLM)
                                    if scalars.count > 1 {
                                        charScore += localInternalWeight * charLanguageScore(
                                            next: scalars[1], afterLast: first,
                                            afterPrev: state.pv, lm: localCharLM)
                                        if scalars.count > 2 {
                                            for t in 2..<scalars.count {
                                                charScore += localInternalWeight * charLanguageScore(
                                                    next: scalars[t], afterLast: scalars[t - 1],
                                                    afterPrev: scalars[t - 2], lm: localCharLM)
                                            }
                                        }
                                    }
                                }
                                let e = entry(at: entryIndex)
                                var partialScore = state.score
                                    + log(Double(max(e.weight, 1))) - localPenalty
                                    + localContextWeight * charScore
                                let boost = wordBoost(e.word)
                                if boost > 1.0 { partialScore += log(boost) }
                                let newPP: UInt32 = scalars.count >= 2 ? scalars[scalars.count - 2] : state.pv
                                let newPV: UInt32 = last
                                var newPieces = state.pieces
                                newPieces.append(SentencePiece(entryIndex: entryIndex,
                                                               start: pos, end: end))
                                var list = byPos[end] ?? []
                                list.append(LocalPartial(pieces: newPieces, score: partialScore,
                                                         pp: newPP, pv: newPV))
                                if list.count > localBeamWidth * 3 {
                                    list.sort { $0.score > $1.score }
                                    list.removeLast(list.count - localBeamWidth * 2)
                                }
                                byPos[end] = list
                            }
                        }
                    }
                    pos += 1
                }
                guard var finals = byPos[spanEnd], !finals.isEmpty else { return [] }
                finals.sort { a, b in
                    if a.score != b.score { return a.score > b.score }
                    if a.pieces.count != b.pieces.count { return a.pieces.count < b.pieces.count }
                    return (a.pieces.first?.start ?? 0) < (b.pieces.first?.start ?? 0)
                }
                var changed: [LocalPartial] = []
                var same: [LocalPartial] = []
                for item in finals {
                    var bounds = Set<Int>()
                    for p in item.pieces { bounds.insert(p.start) }
                    bounds.insert(spanEnd)
                    if bounds == originalBoundaries { same.append(item) } else { changed.append(item) }
                }
                var kept: [LocalPartial] = []
                kept.append(contentsOf: changed.prefix(localWindowResults))
                if allowSameBoundary {
                    kept.append(contentsOf: same.prefix(4))
                }
                kept.sort { a, b in
                    if a.score != b.score { return a.score > b.score }
                    if a.pieces.count != b.pieces.count { return a.pieces.count < b.pieces.count }
                    return (a.pieces.first?.start ?? 0) < (b.pieces.first?.start ?? 0)
                }
                return kept.map { ($0.score, $0.pieces) }
            }

            // The same lexical + character-LM window score for the pieces already in the
            // parent path, so a re-segmentation's local gain can be computed without rescoring
            // the whole sentence for every generated neighbour.
            func localSpanScore<S: Sequence>(_ slice: S,
                                             entryPP: UInt32, entryPV: UInt32) -> Double
                where S.Element == SentencePiece {
                var pp = entryPP
                var pv = entryPV
                var total = 0.0
                for piece in slice {
                    let scalars = scalarList(piece.entryIndex)
                    guard let first = scalars.first, let last = scalars.last else { continue }
                    var charScore = 0.0
                    if let localCharLM {
                        charScore += charLanguageScore(next: first, afterLast: pv,
                                                       afterPrev: pp, lm: localCharLM)
                        if scalars.count > 1 {
                            charScore += localInternalWeight * charLanguageScore(
                                next: scalars[1], afterLast: first,
                                afterPrev: pv, lm: localCharLM)
                            if scalars.count > 2 {
                                for t in 2..<scalars.count {
                                    charScore += localInternalWeight * charLanguageScore(
                                        next: scalars[t], afterLast: scalars[t - 1],
                                        afterPrev: scalars[t - 2], lm: localCharLM)
                                }
                            }
                        }
                    }
                    let e = entry(at: piece.entryIndex)
                    total += log(Double(max(e.weight, 1))) - localPenalty
                        + localContextWeight * charScore
                    let boost = wordBoost(e.word)
                    if boost > 1.0 { total += log(boost) }
                    if scalars.count >= 2 {
                        pp = scalars[scalars.count - 2]
                        pv = last
                    } else {
                        pp = pv
                        pv = last
                    }
                }
                return total
            }

            func enteringCharState(before index: Int, in pieces: [SentencePiece]) -> (UInt32, UInt32) {
                var pp: UInt32 = contextPreviousScalar
                var pv: UInt32 = contextScalar
                if index > 0 {
                    for k in 0..<index {
                        let scalars = scalarList(pieces[k].entryIndex)
                        guard let last = scalars.last else { continue }
                        if scalars.count >= 2 {
                            pp = scalars[scalars.count - 2]
                            pv = last
                        } else {
                            pp = pv
                            pv = last
                        }
                    }
                }
                return (pp, pv)
            }

            // Seeds: the best path plus the best few N-best paths with a different word
            // segmentation (so the search can also start from an alternative parse).
            var localFrontier: [[SentencePiece]] = [best.pieces]
            var localSeenTexts = seen
            localSeenTexts.insert(text(of: best.pieces))
            for path in paths.dropFirst() {
                if localFrontier.count >= 3 { break }
                let count = path.pieces.count
                guard count > 0, count <= 48,
                      path.pieces.allSatisfy({ !$0.isInitials && !$0.isFuzzy }) else { continue }
                let pathText = text(of: path.pieces)
                if localSeenTexts.insert(pathText).inserted {
                    localFrontier.append(path.pieces)
                }
            }

            struct LocalGenerated {
                let cheap: Double
                let pieces: [SentencePiece]
                let text: String
            }

            for _ in 0..<localRounds {
                if localFrontier.isEmpty { break }
                let roundStart = CFAbsoluteTimeGetCurrent()
                var generated: [LocalGenerated] = []
                var generatedTexts = Set<String>()
                for parent in localFrontier {
                    let nPieces = parent.count
                    if nPieces == 0 { continue }
                    let parentApproxBase = piecesBaseScore(parent) + posGrammarScore(parent)
                    // Precompute the character-LM state entering every piece once.
                    var enterStates = [(pp: UInt32, pv: UInt32)](repeating: (0, 0), count: nPieces)
                    var runPP: UInt32 = contextPreviousScalar
                    var runPV: UInt32 = contextScalar
                    for k in 0..<nPieces {
                        enterStates[k] = (runPP, runPV)
                        let scalars = scalarList(parent[k].entryIndex)
                        guard let last = scalars.last else { continue }
                        if scalars.count >= 2 {
                            runPP = scalars[scalars.count - 2]
                            runPV = last
                        } else {
                            runPP = runPV
                            runPV = last
                        }
                    }
                    for i in 0..<nPieces {
                        for w in 1...3 {
                            if i + w > nPieces { break }
                            let spanStart = parent[i].start
                            let spanEnd = parent[i + w - 1].end
                            guard spanEnd > spanStart, spanEnd - spanStart <= localMaxSpan else { continue }
                            let maxOut = min(w == 1 ? 3 : w + 1, 5)
                            let (entryPP, entryPV) = enterStates[i]
                            let originalSpanScore = localSpanScore(parent[i..<(i + w)],
                                                                   entryPP: entryPP, entryPV: entryPV)
                            var originalBoundaries = Set<Int>()
                            for k in 0..<w { originalBoundaries.insert(parent[i + k].start) }
                            originalBoundaries.insert(spanEnd)
                            let spanString = String(localChars[spanStart..<spanEnd])
                            var reps: [(score: Double, pieces: [SentencePiece])] = []
                            var handledFast = false
                            if w == 1, syllables.contains(spanString) {
                                // A single syllable can only be re-segmented if it splits into
                                // two valid readings (e.g. xian -> xi|an). Most single-char
                                // pieces need just the four best same-span alternatives.
                                var canSplit = false
                                if spanEnd - spanStart >= 2 {
                                    for mid in (spanStart + 1)..<spanEnd {
                                        if !entriesForSpan(spanStart, mid).isEmpty,
                                           !entriesForSpan(mid, spanEnd).isEmpty {
                                            canSplit = true
                                            break
                                        }
                                    }
                                }
                                if !canSplit {
                                    let direct = entriesForSpan(spanStart, spanEnd).prefix(4)
                                    reps = direct.map { idx in
                                        let p = SentencePiece(entryIndex: idx, start: spanStart, end: spanEnd)
                                        let sc = localSpanScore([p], entryPP: entryPP, entryPV: entryPV)
                                        return (sc, [p])
                                    }
                                    handledFast = true
                                }
                            }
                            if handledFast {
                                // reps filled above
                            } else {
                                let cacheKey = RepCacheKey(start: spanStart, end: spanEnd,
                                                           maxOut: maxOut, pp: entryPP, pv: entryPV,
                                                           bounds: originalBoundaries.sorted(),
                                                           allowSame: w == 1)
                                if let cached = repsCache[cacheKey] {
                                    reps = cached
                                } else {
                                    let computed = reSegmentations(
                                        spanStart: spanStart, spanEnd: spanEnd,
                                        maxOutPieces: maxOut,
                                        entryPP: entryPP, entryPV: entryPV,
                                        originalBoundaries: originalBoundaries,
                                        allowSameBoundary: w == 1)
                                    repsCache[cacheKey] = computed
                                    reps = computed
                                }
                            }
                            if localDebug, let dbgSpan = ProcessInfo.processInfo.environment["PINYIN_LOCAL_DEBUG_SPAN"],
                               spanString == dbgSpan {
                                let texts = reps.map { r in
                                    r.pieces.map { entry(at: $0.entryIndex).word }.joined() + "(\(String(format: "%.1f", r.score)))"
                                }
                                print("LOCAL span \(spanString) reps=\(reps.count) \(texts)")
                            }
                            for rep in reps {
                                if rep.pieces.count == w {
                                    var identical = true
                                    for k in 0..<w {
                                        let a = rep.pieces[k]
                                        let b = parent[i + k]
                                        if a.entryIndex != b.entryIndex || a.start != b.start || a.end != b.end {
                                            identical = false
                                            break
                                        }
                                    }
                                    if identical { continue }
                                }
                                var newPieces: [SentencePiece] = []
                                newPieces.reserveCapacity(nPieces - w + rep.pieces.count)
                                if i > 0 { newPieces.append(contentsOf: parent[0..<i]) }
                                newPieces.append(contentsOf: rep.pieces)
                                if i + w < nPieces { newPieces.append(contentsOf: parent[(i + w)...]) }
                                let newText = text(of: newPieces)
                                if localSeenTexts.contains(newText) { continue }
                                if !generatedTexts.insert(newText).inserted { continue }
                                let approx = parentApproxBase + (rep.score - originalSpanScore)
                                generated.append(LocalGenerated(cheap: approx,
                                                                pieces: newPieces, text: newText))
                            }
                        }
                    }
                }
                if generated.isEmpty { break }
                generated.sort { a, b in
                    if a.cheap != b.cheap { return a.cheap > b.cheap }
                    return a.text < b.text
                }
                if localDebug {
                    let sample = generated.prefix(5).map { "\($0.text)(\(String(format: "%.1f", $0.cheap)))" }
                    var extra = ""
                    if let needle = ProcessInfo.processInfo.environment["PINYIN_LOCAL_DEBUG_SUB"],
                       let idx = generated.firstIndex(where: { $0.text.contains(needle) }) {
                        extra = " needleRank=\(idx) needleApprox=\(String(format: "%.1f", generated[idx].cheap)) needleText=\(generated[idx].text)"
                    } else if ProcessInfo.processInfo.environment["PINYIN_LOCAL_DEBUG_SUB"] != nil {
                        extra = " needleAbsent"
                    }
                    print("LOCAL round generated=\(generated.count) sample=\(sample)\(extra) genMs=\(String(format: "%.1f", (CFAbsoluteTimeGetCurrent() - roundStart) * 1000))")
                }
                let rescoreStart = CFAbsoluteTimeGetCurrent()
                let evaluate = generated.prefix(localRescoreBudget)
                var frontierNext: [(score: Double, pieces: [SentencePiece], text: String)] = []
                for item in evaluate {
                    let score = localFullScore(item.pieces)
                    let drop = topScore - score
                    if localDebug, let needle = ProcessInfo.processInfo.environment["PINYIN_LOCAL_DEBUG_SUB"],
                       item.text.contains(needle) {
                        print("LOCAL hit \(item.text) score=\(score) drop=\(drop) cheap=\(item.cheap)")
                    }
                    if drop <= localFrontierDrop {
                        frontierNext.append((score, item.pieces, item.text))
                    }
                    if drop <= localMaxDrop {
                        localSeenTexts.insert(item.text)
                        localAlternatives.append(SentenceAltCandidate(
                            score: score, text: item.text, seg: seg(of: item.pieces),
                            pieces: item.pieces, source: 4))
                    }
                }
                frontierNext.sort { a, b in
                    if a.score != b.score { return a.score > b.score }
                    return a.text < b.text
                }
                if frontierNext.count > localBeam {
                    frontierNext.removeLast(frontierNext.count - localBeam)
                }
                localFrontier = frontierNext.map { $0.pieces }
                if localDebug {
                    print("LOCAL round rescored=\(evaluate.count) ms=\(String(format: "%.1f", (CFAbsoluteTimeGetCurrent() - rescoreStart) * 1000)) frontier=\(localFrontier.count)")
                }
            }

            // Unified candidate features and learned linear reranker. Every pooled candidate
            // (best path, N-best parses, single/pair swaps and local-search results) gets the
            // same feature vector computed from its word sequence, so the learned model can
            // compare candidates from different generators on one scale.
            let shouldExtractFeatures = featureSink != nil ||
                (rerankWeights != nil && letters.count <= PinyinDictionary.sentenceRerankMaxLetters)
            if shouldExtractFeatures {
                func maskedRaw(_ pieces: [SentencePiece]) -> (sum: Double, count: Int) {
                    guard let maskedLM, pieces.count >= 2 else { return (0, 0) }
                    let ids = pieces.map { wordModelIds[$0.entryIndex] }
                    let half = maskedLM.window
                    var sum = 0.0
                    var count = 0
                    for i in ids.indices {
                        guard ids[i] >= 0 else { continue }
                        let contextIds = maskedContextIds(ids, at: i, half: half)
                        guard let q = maskedQuery(forContext: contextIds),
                              let s = maskedLM.score(query: q, wordModelId: ids[i]) else { continue }
                        sum += Double(s)
                        count += 1
                    }
                    return (sum, count)
                }
                func makeParts(_ pieces: [SentencePiece]) -> LocalParts {
                    var p = piecesBreakdown(pieces)
                    p.grammar = posGrammarScore(pieces)
                    p.semantic = contextualSemanticScore(pieces)
                    if maskedLM != nil, maskedWeight != 0, pieces.count >= 2 {
                        let raw = maskedRaw(pieces)
                        if raw.count > 0 {
                            p.maskedAdj = raw.sum - PinyinDictionary.sentenceMaskedTokenPenalty * Double(raw.count)
                            p.maskedMean = raw.sum / Double(raw.count)
                            p.maskedCount = Double(raw.count)
                        }
                    }
                    return p
                }
                let topParts = makeParts(best.pieces)
                var topBoundarySet = Set<Int>()
                for p in best.pieces { topBoundarySet.insert(p.start) }
                topBoundarySet.insert(localChars.count)
                func makeFeatureVector(_ pieces: [SentencePiece]) -> [Double] {
                    let p = makeParts(pieces)
                    var bounds = Set<Int>()
                    for piece in pieces { bounds.insert(piece.start) }
                    bounds.insert(localChars.count)
                    let boundaryDiff = Double(bounds.symmetricDifference(topBoundarySet).count)
                    let pc = max(p.pieceCount, 1.0)
                    let content = max(p.contentCount, 1.0)
                    let letterDenom = max(Double(localChars.count), 1.0)
                    let semDelta = p.semantic - topParts.semantic
                    let gramDelta = p.grammar - topParts.grammar
                    let lexDelta = p.lex - topParts.lex
                    let wordBiDelta = p.wordBigram - topParts.wordBigram
                    let charDelta = p.charLM - topParts.charLM
                    let maskedDelta = p.maskedAdj - topParts.maskedAdj
                    return [
                        lexDelta,
                        charDelta,
                        p.userLM - topParts.userLM,
                        wordBiDelta,
                        p.wordTrigram - topParts.wordTrigram,
                        p.tagLM - topParts.tagLM,
                        p.embedDP - topParts.embedDP,
                        gramDelta,
                        semDelta,
                        maskedDelta,
                        p.maskedMean - topParts.maskedMean,
                        p.maskedCount - topParts.maskedCount,
                        p.pieceCount - topParts.pieceCount,
                        p.singleCount - topParts.singleCount,
                        p.contentCount - topParts.contentCount,
                        p.lowWeightCount - topParts.lowWeightCount,
                        p.rareWeightCount - topParts.rareWeightCount,
                        p.minLogWeight - topParts.minLogWeight,
                        p.meanLogWeight - topParts.meanLogWeight,
                        p.singleCount / pc,
                        p.contentCount / pc,
                        p.lowWeightCount / pc,
                        p.rareWeightCount / pc,
                        boundaryDiff,
                        boundaryDiff > 0 ? 1.0 : 0.0,
                        semDelta / content,
                        wordBiDelta / pc,
                        charDelta / letterDenom,
                        maskedDelta / pc,
                        gramDelta / pc,
                        lexDelta / pc,
                        p.minLogWeight,
                        p.meanLogWeight,
                    ]
                }
                var allPool: [SentenceAltCandidate] = candidatePool
                allPool.append(contentsOf: alternatives)
                allPool.append(contentsOf: pairs)
                allPool.append(contentsOf: localAlternatives)
                allPool.sort { a, b in
                    if a.score != b.score { return a.score > b.score }
                    return a.text < b.text
                }
                var deduped: [SentenceAltCandidate] = []
                var seenPool = Set<String>()
                deduped.reserveCapacity(allPool.count)
                for c in allPool where seenPool.insert(c.text).inserted { deduped.append(c) }
                let featureLimit = PinyinDictionary.sentenceFeaturePoolSize
                if deduped.count > featureLimit {
                    deduped.removeLast(deduped.count - featureLimit)
                }
                if !deduped.isEmpty {
                    let featureStart = CFAbsoluteTimeGetCurrent()
                    var featuresList: [[Double]] = []
                    featuresList.reserveCapacity(deduped.count)
                    for c in deduped {
                        let fv = makeFeatureVector(c.pieces)
                        featuresList.append(fv)
                        if let sink = featureSink { sink(fv, c.text, c.score) }
                    }
                    if localDebug {
                        print("LOCAL features n=\(deduped.count) ms=\(String(format: "%.1f", (CFAbsoluteTimeGetCurrent() - featureStart) * 1000))")
                    }
                    if let weights = rerankWeights, !weights.isEmpty,
                       weights.count == featuresList[0].count {
                        var rawScores = [Double](repeating: 0, count: deduped.count)
                        for i in deduped.indices {
                            let fv = featuresList[i]
                            var s = 0.0
                            for k in 0..<weights.count { s += Double(weights[k]) * fv[k] }
                            rawScores[i] = s
                        }
                        var topRaw = rawScores[0]
                        if let idx = deduped.firstIndex(where: { $0.text == topPath.word }) {
                            topRaw = rawScores[idx]
                        }
                        var scored: [(score: Double, candidate: SentenceAltCandidate)] = []
                        scored.reserveCapacity(deduped.count)
                        for i in deduped.indices {
                            scored.append((topScore + (rawScores[i] - topRaw), deduped[i]))
                        }
                        scored.sort { a, b in
                            if a.score != b.score { return a.score > b.score }
                            return a.candidate.text < b.candidate.text
                        }
                        rerankedOutput = scored.prefix(limit).map { item in
                            Candidate(word: item.candidate.text, plainKey: letters,
                                      segKey: item.candidate.seg, weight: 0,
                                      isAbbreviation: false, isSentence: true,
                                      score: item.score)
                        }
                    }
                }
            }
        }
        if let rerankedOutput, sentenceRecallSink == nil { return rerankedOutput }
        alternatives.sort { a, b in a.score != b.score ? a.score > b.score : a.text < b.text }
        for alt in alternatives + pairs + localAlternatives {
            if seen.contains(alt.text) { continue }
            seen.insert(alt.text)
            results.append(Candidate(word: alt.text, plainKey: letters, segKey: alt.seg, weight: 0,
                                     isAbbreviation: false, isSentence: true,
                                     score: alt.score))
        }
        results.sort { a, b in
            if a.score != b.score { return a.score > b.score }
            return a.word < b.word
        }
        if useNBest, let sink = sentenceRecallSink {
            sink("pool", results.map(\.word))
        }
        return rerankedOutput ?? Array(results.prefix(limit))
    }
}
