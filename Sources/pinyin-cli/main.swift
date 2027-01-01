import Foundation
import PinyinCore
#if canImport(Darwin)
import Darwin
#endif

final class DeferredBenchTokenState {
    private let lock = NSLock()
    private var latest = 0
    private var skippedCount = 0

    func setLatest(_ token: Int) {
        lock.lock(); latest = token; lock.unlock()
    }

    func isCurrent(_ token: Int) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return latest == token
    }

    func recordSkipped() {
        lock.lock(); skippedCount += 1; lock.unlock()
    }

    var skipped: Int {
        lock.lock(); defer { lock.unlock() }
        return skippedCount
    }
}

final class DeferredRepairResultBox {
    private let lock = NSLock()
    private var stored: [[Candidate]] = []

    func set(_ results: [[Candidate]]) {
        lock.lock(); stored = results; lock.unlock()
    }

    var value: [[Candidate]] {
        lock.lock(); defer { lock.unlock() }
        return stored
    }
}

// pinyin-cli: terminal harness for the PinyinCore engine.
//   pinyin-cli --selftest [--dict path]
//   pinyin-cli --keystroke-bench <cases.tsv> ...   (per-keystroke latency distribution)
//   pinyin-cli [--dict path]            (interactive; type like in any app, Esc to cancel, Ctrl-C to quit)

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

var args = Array(CommandLine.arguments.dropFirst())
var selftest = false
var showScores = false
var queries: [String] = []
var keystrokeBenchFiles: [String] = []
var deferredRepairBenchFiles: [String] = []
var typoRobustnessEvalFiles: [String] = []
var typoEvalSyllables = false
var cacheAuditPath: String?
var queryContext: String?
var contextEvalPath: String?
var featureEvalPath: String?
var recallEvalPath: String?
var featureOutPath: String?
var pairEvalPath: String?
var passageEvalPath: String?
var dictPath = ProcessInfo.processInfo.environment["PINYIN_DICT"] ?? "Resources/dict.bin"
var exportUserPath: String?
var importUserPath: String?
var i = 0
while i < args.count {
    switch args[i] {
    case "--selftest":
        selftest = true
    case "--scores":
        showScores = true
    case "--query":
        var found = false
        while i + 1 < args.count, !args[i + 1].hasPrefix("--") {
            i += 1
            queries.append(args[i])
            found = true
        }
        guard found else { fail("--query needs pinyin") }
    case "--keystroke-bench":
        var found = false
        while i + 1 < args.count, !args[i + 1].hasPrefix("--") {
            i += 1
            keystrokeBenchFiles.append(args[i])
            found = true
        }
        guard found else { fail("--keystroke-bench needs at least one cases TSV path") }
    case "--context":
        i += 1
        guard i < args.count else { fail("--context needs the text before the cursor") }
        queryContext = args[i]
    case "--deferred-repair-bench":
        i += 1
        while i < args.count, !args[i].hasPrefix("--") {
            deferredRepairBenchFiles.append(args[i])
            i += 1
        }
        guard !deferredRepairBenchFiles.isEmpty else { fail("--deferred-repair-bench needs at least one cases TSV path") }
    case "--typo-robustness-eval":
        while i + 1 < args.count, !args[i + 1].hasPrefix("--") {
            i += 1
            typoRobustnessEvalFiles.append(args[i])
        }
        guard !typoRobustnessEvalFiles.isEmpty else { fail("--typo-robustness-eval needs at least one cases TSV path") }
    case "--typo-eval-syllables":
        typoEvalSyllables = true
    case "--context-eval":
        i += 1
        guard i < args.count else { fail("--context-eval needs a TSV path") }
        contextEvalPath = args[i]
    case "--feature-eval":
        i += 1
        guard i < args.count else { fail("--feature-eval needs a TSV path") }
        featureEvalPath = args[i]
    case "--recall-eval":
        i += 1
        guard i < args.count else { fail("--recall-eval needs a TSV path") }
        recallEvalPath = args[i]
    case "--cache-audit":
        i += 1
        guard i < args.count else { fail("--cache-audit needs a TSV path") }
        cacheAuditPath = args[i]
    case "--feature-out":
        i += 1
        guard i < args.count else { fail("--feature-out needs an output path") }
        featureOutPath = args[i]
    case "--pair-eval":
        i += 1
        guard i < args.count else { fail("--pair-eval needs a TSV path") }
        pairEvalPath = args[i]
    case "--passage-eval":
        i += 1
        guard i < args.count else { fail("--passage-eval needs a TSV path") }
        passageEvalPath = args[i]
    case "--dict":
        i += 1
        guard i < args.count else { fail("--dict needs a path") }
        dictPath = args[i]
    case "--export-user":
        i += 1
        guard i < args.count else { fail("--export-user needs a path") }
        exportUserPath = args[i]
    case "--import-user":
        i += 1
        guard i < args.count else { fail("--import-user needs a path") }
        importUserPath = args[i]
    default:
        fail("usage: pinyin-cli [--selftest] [--dict path] | --query <pinyin> ... [--context text] | --recall-eval <tsv> | --cache-audit <tsv> | --keystroke-bench <cases.tsv> ... | --context-eval <tsv> | --feature-eval <tsv> --feature-out <tsv> | --pair-eval <tsv> | --passage-eval <tsv> | --export-user path | --import-user path")
    }
    i += 1
}

// Manual cross-device sync: merge an exported user.json from a shared/synced folder, or write
// the current model to one. Counts merge by taking the larger value, so syncing repeatedly
// never double-counts.
if let importUserPath {
    let model = UserModel()
    do {
        let changed = try model.merge(from: URL(fileURLWithPath: importUserPath))
        if changed { model.flush() }
        print("imported user model from \(importUserPath) (changed=\(changed))")
    } catch {
        fail("cannot import user model from \(importUserPath): \(error)")
    }
    exit(0)
}
if let exportUserPath {
    let model = UserModel()
    do {
        try model.export(to: URL(fileURLWithPath: exportUserPath))
        print("exported user model to \(exportUserPath)")
    } catch {
        fail("cannot export user model to \(exportUserPath): \(error)")
    }
    exit(0)
}

let dictionary: PinyinDictionary
do {
    dictionary = try PinyinDictionary(contentsOf: URL(fileURLWithPath: dictPath))
} catch {
    fail("cannot load dictionary at \(dictPath): \(error)\n(build it with Tools/build_dict.py)")
}

// Keep the sealed holdout on its dedicated aggregate evaluation entry point.
func rejectSealedDiagnostics(_ path: String) {
    let resolved = URL(fileURLWithPath: path).resolvingSymlinksInPath().pathComponents
    for i in resolved.indices.dropLast() where resolved[i] == "Tests" && resolved[i + 1] == "sealed" {
        fail("use Tools/eval_sealed.py for the sealed holdout")
    }
}

func rejectHoldoutTypoDiagnostics(_ path: String) {
    rejectSealedDiagnostics(path)
    let name = URL(fileURLWithPath: path).resolvingSymlinksInPath().lastPathComponent
    guard !name.hasPrefix("independent_"), !name.hasPrefix("blind_") else {
        fail("typo diagnostics require development cases")
    }
}

// Recall diagnostics report aggregate counts, never individual hits or misses.
if let recallEvalPath {
    rejectSealedDiagnostics(recallEvalPath)
    guard let content = try? String(contentsOfFile: recallEvalPath, encoding: .utf8) else {
        fail("cannot read recall cases")
    }
    var counts = ["rows": 0, "exact_lexicon": 0, "exact_admitted": 0,
                  "decoder": 0, "pool": 0, "top1": 0, "top3": 0, "top5": 0, "visible": 0]
    var generated = 0
    for line in content.split(whereSeparator: \.isNewline) {
        if line.trimmingCharacters(in: .whitespaces).isEmpty || line.hasPrefix("#") { continue }
        let columns = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
        guard columns.count >= 2, !columns[0].isEmpty, !columns[1].isEmpty else {
            fail("malformed recall cases row")
        }
        let target = columns[1]
        let coverage = dictionary.exactSentenceCoverage(columns[0], target: target)
        counts["rows", default: 0] += 1
        if coverage.lexicon { counts["exact_lexicon", default: 0] += 1 }
        if coverage.admitted { counts["exact_admitted", default: 0] += 1 }
        var recalled = Set<String>()
        dictionary.sentenceRecallSink = { stage, candidates in
            if candidates.contains(target) { recalled.insert(stage) }
            if stage == "pool" { generated += candidates.count }
        }
        let candidates = dictionary.query(columns[0])
        dictionary.sentenceRecallSink = nil
        for stage in recalled { counts[stage, default: 0] += 1 }
        if let rank = candidates.firstIndex(where: { $0.word == target }) {
            counts["visible", default: 0] += 1
            for k in [1, 3, 5] where rank < k { counts["top\(k)", default: 0] += 1 }
        }
    }
    guard counts["rows", default: 0] > 0 else { fail("no recall cases") }
    let output: [String: Any] = ["aggregate_only": true, "counts": counts,
                               "generated_candidates": generated,
                               "coverage_scope": "exact full-pinyin edges, without fuzzy/typo/initials"]
    guard let data = try? JSONSerialization.data(withJSONObject: output, options: [.sortedKeys]) else {
        fail("cannot encode recall summary")
    }
    FileHandle.standardOutput.write(data)
    print("")
    exit(0)
}

// Feature export for training the learned sentence reranker. The cases TSV has the same
// pinyin<TAB>expected format as the evaluation sets; for each case every pooled sentence
// candidate is written as: case_index<TAB>label<TAB>heuristic_score<TAB>f0<TAB>f1...
if let featureEvalPath {
    guard let featureOutPath else { fail("--feature-eval needs --feature-out <tsv>") }
    let content: String
    do { content = try String(contentsOfFile: featureEvalPath, encoding: .utf8) }
    catch { fail("cannot read feature eval cases: \(error)") }
    var cases: [(String, String)] = []
    for rawLine in content.split(separator: "\n", omittingEmptySubsequences: false) {
        let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        if line.isEmpty || line.hasPrefix("#") { continue }
        let cols = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
        guard cols.count >= 2 else { continue }
        cases.append((cols[0], cols[1]))
    }
    FileManager.default.createFile(atPath: featureOutPath, contents: nil)
    guard let handle = FileHandle(forWritingAtPath: featureOutPath) else {
        fail("cannot open feature output: \(featureOutPath)")
    }
    defer { try? handle.close() }
    for (caseIndex, item) in cases.enumerated() {
        let query = item.0
        let expected = item.1
        var rows: [(String, Int, Double, [Double])] = []
        dictionary.featureSink = { features, text, score in
            rows.append((text, text == expected ? 1 : 0, score, features))
        }
        _ = dictionary.query(query)
        dictionary.featureSink = nil
        var buffer = ""
        buffer.reserveCapacity(rows.count * 240)
        for row in rows {
            buffer += "\(caseIndex)\t\(row.1)\t\(String(format: "%.5f", row.2))"
            for value in row.3 { buffer += "\t\(String(format: "%.6f", value))" }
            buffer += "\n"
        }
        if let data = buffer.data(using: .utf8) { handle.write(data) }
    }
    FileHandle.standardError.write(Data("wrote features for \(cases.count) cases to \(featureOutPath)\n".utf8))
    exit(0)
}

// MARK: - Self test

func runSelfTest() -> Never {
    setbuf(stdout, nil)
    var failures = 0
    func check(_ condition: Bool, _ name: String) {
        if condition {
            print("  ok   \(name)")
        } else {
            print("  FAIL \(name)")
            failures += 1
        }
    }
    func keys(_ text: String, _ engine: InputEngine) -> [String] {
        var commits: [String] = []
        for ch in text {
            let out: EngineOutput
            switch ch {
            case " ": out = engine.handle(.space)
            case "'": out = engine.handle(.separator)
            case "-": out = engine.handle(.previousPage)
            case "=": out = engine.handle(.nextPage)
            case "<": out = engine.handle(.moveLeft)
            case ">": out = engine.handle(.moveRight)
            case "#": out = engine.handle(.backspace)
            case "\u{1b}": out = engine.handle(.escape)
            case "\r", "\n": out = engine.handle(.enter)
            default:
                if let d = ch.wholeNumberValue, ch.isNumber, d >= 1, d <= 9 {
                    out = engine.handle(.digit(d))
                } else {
                    out = engine.handle(.letter(ch))
                }
            }
            if case .commit(let w) = out { commits.append(w) }
        }
        return commits
    }

    print("== pinyin segmentation ==")
    print("== candidate panel ownership state ==")
    var panelOwnership = CandidatePanelOwnership()
    let firstPanelOwner = UUID()
    let secondPanelOwner = UUID()
    panelOwnership.claim(firstPanelOwner)
    check(panelOwnership.isOwner(firstPanelOwner),
          "panel ownership: claimant owns the shared panel")
    panelOwnership.claim(secondPanelOwner)
    check(!panelOwnership.release(firstPanelOwner) && panelOwnership.isOwner(secondPanelOwner),
          "panel ownership: stale non-owner release preserves current owner")
    check(panelOwnership.release(secondPanelOwner) && !panelOwnership.isOwner(secondPanelOwner),
          "panel ownership: current owner can release the shared panel")
    panelOwnership.claim(firstPanelOwner)
    panelOwnership.releaseAll()
    check(!panelOwnership.isOwner(firstPanelOwner),
          "panel ownership: global activation release clears ownership")

    check(Pinyin.segment("nihao", syllables: dictionary.syllables) == ["ni", "hao"], "segment nihao -> ni hao")
    check(Pinyin.displayForm("nihao", syllables: dictionary.syllables) == "ni'hao", "display nihao -> ni'hao")
    check(Pinyin.displayForm("xian", syllables: dictionary.syllables) == "xian", "display xian -> xian")
    check(Pinyin.displayForm("xi'an", syllables: dictionary.syllables) == "xi'an", "display xi'an -> xi'an")
    check(Pinyin.segment("fangan", syllables: dictionary.syllables) == ["fang", "an"], "segment fangan -> fang an")
    check(Pinyin.segment("xi'an", syllables: dictionary.syllables) == ["xi", "an"], "segment xi'an -> xi an")
    check(Pinyin.displayForm("nih", syllables: dictionary.syllables) == nil, "display nih has no valid segmentation")
    check(Pinyin.segment("nih", syllables: dictionary.syllables) == nil, "segment nih -> nil")
    check(Pinyin.segment("zzz", syllables: dictionary.syllables) == nil, "segment zzz -> nil")
    check(Pinyin.segment("xianzai", syllables: dictionary.syllables) == ["xian", "zai"], "segment xianzai -> xian zai")

    print("== chinese punctuation ==")
    var punct = PunctuationConverter()
    let punctuationMap: [(String, String)] = [
        (",", "，"), (".", "。"), ("?", "？"), ("!", "！"), (":", "："), (";", "；"),
        ("(", "（"), (")", "）"), ("[", "【"), ("]", "】"), ("<", "《"), (">", "》"),
        ("\\", "、"), ("~", "～"),
    ]
    for (ascii, chinese) in punctuationMap {
        check(punct.convert(ascii) == chinese, "punctuation \(ascii) -> \(chinese)")
    }
    check(punct.convert("\"") == "“" && punct.convert("\"") == "”" && punct.convert("\"") == "“", "double quote alternates “ ” “")
    check(punct.convert("'") == "‘" && punct.convert("'") == "’" && punct.convert("'") == "‘", "single quote alternates ‘ ’ ‘")
    check(punct.convert("a") == nil && punct.convert(" ") == nil && punct.convert("") == nil, "letters and space are not punctuation")
    check(punct.convert("1") == nil && punct.convert("@") == nil, "digits and @ stay untouched")

    print("== dictionary queries ==")
    check(dictionary.query("nihao").first?.word == "你好", "nihao -> 你好 first")
    check(dictionary.query("ni").first?.word == "你", "ni -> 你 first")
    check(dictionary.query("hao").first?.word == "好", "hao -> 好 first")
    check(dictionary.query("xian").first?.word == "先", "xian -> 先 first")
    check(dictionary.query("xian").contains { $0.word == "现" }, "xian contains 现")
    check(dictionary.query("xian").contains { $0.word == "现在" }, "xian contains 现在 (prefix)")
    let nih = dictionary.query("nih").map(\.word)
    check(nih.contains("你好"), "nih contains 你好 (mid-syllable prefix)")
    let nh = dictionary.query("nh").map(\.word)
    check(nh.contains("你好"), "nh contains 你好 (abbreviation)")
    let xianSep = dictionary.query("xi'an").map(\.word)
    check(xianSep.first == "西安", "xi'an -> 西安 first")
    check(!xianSep.contains("现") && !xianSep.contains("先"), "xi'an excludes xian-only words")
    check(!dictionary.query("xi'an").contains { !$0.segKey.hasPrefix("xi'an") }, "xi'an respects syllable boundary")
    check(dictionary.query("vvv").isEmpty, "vvv has no candidates")
    check(dictionary.query("nv").first?.word == "女", "nv -> 女 first")
    check(dictionary.query("lv").contains { $0.word == "绿" }, "lv contains 绿")
    let zzz = dictionary.query("zzz").map(\.word)
    check(zzz.contains("转载自"), "zzz matches abbreviation of zhuan zai zi")
    let all = dictionary.query("a")
    check(all.count == 120, "query capped at 120 candidates")

    print("== sentence composition ==")
    let sentenceCases: [(String, String)] = [
        ("woyaochifan", "我要吃饭"),
        ("woyaochi", "我要吃"),
        ("jintiantianqizhenhao", "今天天气真好"),
        ("womingtianqubeijing", "我明天去北京"),
        ("nizhidaoma", "你知道吗"),
        ("womenshihaopengyou", "我们是好朋友"),
        ("xiexienidebangzhu", "谢谢你的帮助"),
        ("woxihuanchifan", "我喜欢吃饭"),
        ("mingtiantianqizenmeyang", "明天天气怎么样"),
        ("niyoukongma", "你有空吗"),
        ("woyebuzhidao", "我也不知道"),
        ("jintianwanshangchishenme", "今天晚上吃什么"),
        ("wozaijiayou", "我在加油"),
        ("nihaoma", "你好吗"),
        ("nizaishangbanma", "你在上班吗"),
        ("woshizhongguoren", "我是中国人"),
        ("xianzai", "现在"),
        ("zhongguorenmin", "中国人民"),
    ]
    for (input, expected) in sentenceCases {
        let top = dictionary.query(input).first
        check(top?.word == expected && top?.isSentence == true, "\(input) -> \(expected) (got \(top?.word ?? "nil"))")
    }
    check(dictionary.wordEmbeddingModel != nil, "semantic embedding model (emb.bin) is loaded")
    check(dictionary.tagLanguageModel != nil, "POS tag bigram model (tag_lm.bin) is loaded")
    check(dictionary.wordTrigramModel != nil, "word trigram model (word_tri_lm.bin) is loaded")
    check(dictionary.query("womengongsixinlaileyigejingli").first?.word == "我们公司新来了一个经理",
          "semantic coherence: 我们公司新来了一个经理 beats 经历 via embedding features")
    check(dictionary.query("woyaochifan").first?.segKey == "wo'yao'chi'fan", "sentence candidate carries full segKey")
    check(dictionary.query("woyaochifan").first?.plainKey == "woyaochifan", "sentence candidate carries full plainKey")
    check(dictionary.query("nih").first?.isSentence != true, "nih has no sentence candidate (incomplete syllable)")
    check(dictionary.query("vvv").isEmpty, "vvv still has no candidates")
    check(dictionary.query("woyaochi'fan").first?.word == "我要吃饭", "separator between words keeps the sentence (woyaochi'fan)")
    check(dictionary.query("wo'yao'chi'fan").first?.word == "我要吃饭", "fully separated input gives the same sentence")
    check(dictionary.query("xi'an").first?.word == "西安", "xi'an still prefers 西安 over a sentence")
    check(dictionary.query("diyi").first?.isSentence == true, "sentence flag set for single-word results too")
    // Sentence candidates form a prefix of the list; ordinary word candidates follow, no duplicates.
    let mixed = dictionary.query("tashiwojiejie")
    let firstWord = mixed.firstIndex(where: { !$0.isSentence }) ?? mixed.count
    check(firstWord >= 2, "several sentence candidates lead the list")
    check(mixed[..<firstWord].allSatisfy(\.isSentence), "all sentence candidates come first")
    check(mixed[firstWord...].allSatisfy { !$0.isSentence }, "word candidates follow the sentences")
    check(Set(mixed.map(\.word)).count == mixed.count, "no duplicate words in the candidate list")

    print("== sentence alternatives (homophone substitution) ==")
    let taChoices = dictionary.query("tashiwojiejie").prefix(3).map(\.word)
    check(taChoices == ["他是我姐姐", "她是我姐姐", "它是我姐姐"], "tashiwojiejie offers 他/她/它是我姐姐 (got \(taChoices))")
    let shengqiChoices = dictionary.query("tahenshengqi").prefix(3).map(\.word)
    check(shengqiChoices == ["他很生气", "她很生气", "它很生气"], "tahenshengqi offers 他/她/它很生气 (got \(shengqiChoices))")
    check(dictionary.query("woxiangheshui").prefix(3).map(\.word).contains("我想和谁"), "woxiangheshui offers 我想和谁 (喝水/和谁)")
    check(dictionary.query("nizaishangbanma").prefix(3).map(\.word).contains("你再上班吗"), "nizaishangbanma offers 你再上班吗 (在/再)")
    // Longer sentences keep the best reading first while offering several homophone variants below.
    let zhenhaoChoices = dictionary.query("jintiantianqizhenhao").filter(\.isSentence)
    check(zhenhaoChoices.first?.word == "今天天气真好" && zhenhaoChoices.count > 1,
          "今天天气真好 leads and offers alternative sentences")
    let xiayuleChoices = dictionary.query("waimianxiayule").filter(\.isSentence)
    check(xiayuleChoices.first?.word == "外面下雨了" && xiayuleChoices.count > 1,
          "外面下雨了 leads and offers alternative sentences")
    // Expanded alternatives span several 9-candidate pages and carry the full segmentation key.
    let choices = dictionary.query("tashiwojiejie").filter(\.isSentence)
    check(choices.count >= 10 && choices.count <= 40,
          "multiple sentence alternatives are offered across pages (got \(choices.count))")
    check(choices.allSatisfy { $0.segKey.hasPrefix("ta'shi'wo'jie'jie") }, "alternative candidates carry the full segKey")

    print("== adjacent-key typo repair, question phrases ==")
    check(dictionary.query("nibao").first?.word == "你好", "typo h→b: nibao -> 你好")
    check(dictionary.query("shijje").first?.word == "世界", "typo i→j: shijje -> 世界")
    check(dictionary.query("woyaocjifan").first?.word == "我要吃饭", "typo h→j inside a sentence: woyaocjifan -> 我要吃饭")
    check(dictionary.query("wokna").first?.word == "我看", "typo letter-order swap: wokna -> 我看")
    check(dictionary.query("zhognguo").first?.word == "中国", "typo letter-order swap inside a word: zhognguo -> 中国")
    check(dictionary.query("nihhao").first?.word == "你好", "typo doubled key: nihhao -> 你好")
    check(dictionary.query("zhonggguo").first?.word == "中国", "typo doubled key: zhonggguo -> 中国")
    check(dictionary.query("jintiantianqqi").first?.word == "今天天气", "typo extra key in a short phrase: jintiantianqqi -> 今天天气")
    check(dictionary.query("woyaochfan").first?.word == "我要吃饭",
          "typo missing key: woyaochfan -> 我要吃饭")
    check(dictionary.query("wojintianqushngban").first?.word == "我今天去上班",
          "typo missing key in sentence: wojintianqushngban -> 我今天去上班")
    check(dictionary.query("nbn").first?.word == "能不能", "initials: nbn -> 能不能 first")
    check(dictionary.query("sbs").first?.word == "是不是", "initials: sbs -> 是不是 first")
    check(dictionary.query("yby").first?.word == "要不要", "initials: yby -> 要不要 first")
    check(dictionary.query("nengbuneng").first?.word == "能不能", "full pinyin: nengbuneng -> 能不能")
    // Normal inputs must not be disturbed by typo repair.
    check(dictionary.query("jidechifan").first?.word == "记得吃饭", "typo repair leaves jidechifan -> 记得吃饭")
    check(dictionary.query("jintiantq").first?.word == "今天天气", "typo repair leaves mixed input jintiantq -> 今天天气")
    check(dictionary.query("nih").first?.word == "你好" && dictionary.query("nih").first?.isSentence != true, "half-typed nih still offers 你好 without typo noise")
    check(dictionary.query("woyaoch").first?.word != "我要吃饭",
          "typo missing key does not complete an unfinished prefix")
    check(dictionary.query("woyaochifan").first?.word == "我要吃饭", "correct input unaffected by typo repair")

    print("== candidate ranking: prefix completion and type priority ==")
    check(dictionary.query("niha").first?.word == "你好", "ranking: niha leads with 你好 instead of typo/sentence guesses")
    check(dictionary.query("zhongg").first?.word == "中国", "ranking: zhongg leads with 中国")
    check(dictionary.query("wom").first?.word == "我们", "ranking: wom leads with 我们")
    check(dictionary.query("shangh").first?.word == "上海", "ranking: shangh leads with 上海")
    check(dictionary.query("zhongguor").first?.word == "中国人民", "ranking: zhongguor leads with 中国人民")
    check(dictionary.query("zhongguo").first?.word == "中国", "ranking: exact word zhongguo keeps 中国 first")
    check(dictionary.query("woxiang").first?.word == "我想", "ranking: coherent sentence woxiang keeps 我想 first")
    check(dictionary.query("gaole").first?.word == "高了", "ranking: complete phrase gaole keeps 高了 first")
    check(dictionary.query("nbn").first?.word == "能不能" && dictionary.query("sbs").first?.word == "是不是",
          "ranking: initials keep sentence phrase 能不能/是不是 ahead of long abbreviation words")

    print("== context-aware ranking (上下文调频) ==")
    let ctxEngine = InputEngine(dictionary: dictionary)
    _ = keys("xia", ctxEngine)
    check(ctxEngine.candidates.first?.word == "下", "context: xia leads with 下")
    _ = ctxEngine.handle(.space)
    _ = keys("yu", ctxEngine)
    check(ctxEngine.candidates.first?.word == "雨", "context: after 下, yu ranks 雨 above 与")
    _ = ctxEngine.handle(.escape)
    ctxEngine.endSession()
    _ = keys("yu", ctxEngine)
    check(ctxEngine.candidates.first?.word == "与", "context: endSession resets yu to 与")
    _ = ctxEngine.handle(.escape)
    _ = keys("chi", ctxEngine)
    check(ctxEngine.candidates.first?.word == "吃", "context: chi leads with 吃")
    _ = ctxEngine.handle(.space)
    _ = keys("fan", ctxEngine)
    check(ctxEngine.candidates.first?.word == "饭", "context: after 吃, fan ranks 饭 above 反")
    _ = ctxEngine.handle(.escape)
    ctxEngine.clearContext()
    _ = keys("fan", ctxEngine)
    check(ctxEngine.candidates.first?.word == "反", "context: cleared context resets fan to 反")
    _ = ctxEngine.handle(.escape)
    // Context can also come from the real text before the cursor.
    ctxEngine.updateContext(before: "今天下")
    _ = keys("yu", ctxEngine)
    check(ctxEngine.candidates.first?.word == "雨", "context: surrounding text 下 makes yu lead with 雨")
    _ = ctxEngine.handle(.escape)
    ctxEngine.updateContext(before: "你好，")
    _ = keys("yu", ctxEngine)
    check(ctxEngine.candidates.first?.word == "与", "context: punctuation before the cursor breaks context")
    _ = ctxEngine.handle(.escape)

    ctxEngine.updateContext(before: "明")
    _ = keys("li", ctxEngine)
    let contiguousCandidates = ctxEngine.candidates
    for separated in ["小，明", "小A明", "小 明"] {
        ctxEngine.reset()
        ctxEngine.updateContext(before: separated)
        _ = keys("li", ctxEngine)
        check(ctxEngine.candidates == contiguousCandidates,
              "context: only adjacent characters count after a separator (\(separated))")
    }

    print("== context, fuzzy pinyin, initials and long sentences ==")
    check(dictionary.languageModel != nil, "character bigram language model is loaded")
    check(dictionary.trigramModel != nil && (dictionary.trigramModel?.trigramCount ?? 0) > 10000,
          "character trigram language model is loaded")
    // Trigram context and 的/得/地 grammar rules resolve common grammar/particle errors.
    check(dictionary.query("womenyinggairenzhendexuexi").first?.word == "我们应该认真地学习",
          "grammar: 认真地学习 (manner adverb + verb takes 地)")
    check(dictionary.query("zhejianshinizuodezhenbucuo").first?.word == "这件事你做得真不错",
          "grammar: 做得真不错 (verb + degree complement takes 得)")
    check(dictionary.query("tajidongdexiaoleqilai").first?.word.hasSuffix("激动得笑了起来") == true,
          "grammar: emotional reaction takes 得 before 笑了起来")
    check(dictionary.query("tashangxindekuleqilai").first?.word.hasSuffix("伤心得哭了起来") == true,
          "grammar: emotional reaction takes 得 before 哭了起来")
    let mannerReactionCandidates = dictionary.query("taqingqingdetiaoleqilai")
    check(mannerReactionCandidates.first?.word.hasSuffix("轻轻地跳了起来") == true,
          "grammar: manner modifier keeps 地 before 跳了起来")
    let emotionalReactionCandidates = dictionary.query("takaixindetiaoleqilai")
    check(emotionalReactionCandidates.first?.word.hasSuffix("开心得跳了起来") == true
          && emotionalReactionCandidates.prefix(5).contains { $0.word.hasSuffix("开心地跳了起来") },
          "grammar: emotional result leads while the manner reading remains selectable")
    let reactionEngine = InputEngine(dictionary: dictionary)
    let reactionCommits = keys("takaixindetiaoleqilai ", reactionEngine)
    check(reactionCommits == ["他开心得跳了起来"],
          "grammar: typed emotional result commits the expected sentence with Space")
    check(dictionary.posLexicon != nil && (dictionary.posLexicon?.wordCount ?? 0) > 10000,
          "word POS lexicon is loaded")
    check(dictionary.query("womenbajihuazaiquerenyixia").first?.word == "我们把计划再确认一下",
          "grammar: 在+verb+一下 is corrected to 再确认一下")
    check(dictionary.query("kuaidishuojintianxiawunengsongdao").first?.word == "快递说今天下午能送到",
          "grammar: single-character modifier does not take 地 (快递说 vs 快地说)")
    check(dictionary.query("zhechangyuxiadezhenjishi").first?.word == "这场雨下得真及时",
          "grammar: 得+真及时 beats 真几十 and jieba-mistagged 及时")
    check(dictionary.query("nizaizixijianchayibianba").first?.word == "你再仔细检查一遍吧",
          "grammar: 再仔细检查一遍 beats 在仔细检查一遍")
    check(dictionary.query("tahezuodefeichangchuse").first?.word == "他合作得非常出色",
          "POS grammar: verb + degree complement + N-best rerank resolves 合作得非常出色")
    check(dictionary.query("danshianpaidehenchongshi").first?.word == "但是安排得很充实",
          "grammar: compound 得很 complement after 安排 is corrected from 的很")
    check(dictionary.query("suirandoushixiepingchangdexiaoshi").first?.word == "虽然都是些平常的小事",
          "semantic ranking: 的 + noun word-bigram lift prefers 小事 over 小时")
    check(dictionary.query("gonglve").first?.word == "攻略" && dictionary.query("nvedai").first?.word == "虐待",
          "pinyin: lve/nve keyboard spellings map to lue/nue (攻略, 虐待)")
    check(dictionary.query("wodenverhenkeai").first?.word == "我的女儿很可爱",
          "pinyin: nver stays nv + er (女儿), not rewritten as nue")
    check(dictionary.query("womenhezuodehenyukuai").first?.word == "我们合作得很愉快",
          "POS grammar: conjunction 和 cannot combine with a bare verb")
    check(dictionary.query("womenxiacizailiao").first?.word == "我们下次再聊",
          "POS grammar: adverb + 了 and 在了 mis-segmentations are rejected")
    check(dictionary.query("zheshiyijianmeihaodeshi").first?.word == "这是一件美好的事",
          "POS grammar: sentence-final 是 is rejected in favour of 事")
    check(dictionary.query("woxiangjiale").first?.word == "我想家了",
          "grammar: trigram context resolves 我想家了")
    check(dictionary.query("zhejiadianmaishenme").first?.word == "这家店卖什么",
          "word context: 这家店卖什么 resolves 卖什/买什")
    check(dictionary.wordModel != nil && (dictionary.wordModel?.contextCount ?? 0) > 1000,
          "word bigram language model is loaded")
    // Context (bigram model) resolves homophones that unigram weights get wrong.
    let contextCases: [(String, String)] = [
        ("waimianxiayule", "外面下雨了"),
        ("jidechifan", "记得吃饭"),
        ("niyidingjidechifan", "你一定记得吃饭"),
        ("wohengaoxingrenshini", "我很高兴认识你"),
        ("zhelidefengjinghenmei", "这里的风景很美"),
        ("womenmingtianzaijian", "我们明天再见"),
    ]
    for (input, expected) in contextCases {
        let got = dictionary.query(input).first?.word
        check(got == expected, "context: \(input) -> \(expected) (got \(got ?? "nil"))")
    }
    // 有没有想我 / 有没有像我 are near-tied in the training corpora; accept 想我 in the top 2.
    check(dictionary.query("niyoumeiyouxiangwo").prefix(2).contains { $0.word == "你有没有想我" },
          "context: niyoumeiyouxiangwo offers 你有没有想我 in the top 2")
    // Fuzzy pinyin (模糊音): non-standard spellings still find the intended words.
    check(dictionary.query("zongguo").first?.word == "中国", "fuzzy: zongguo -> 中国")
    check(dictionary.query("zong").first?.word == "总", "fuzzy: exact 总 still leads for zong")
    check(dictionary.query("zong").contains { $0.word == "中" }, "fuzzy: 中 is offered for zong")
    check(dictionary.query("li").first?.word == "里", "fuzzy: exact 里 still leads for li")
    check(dictionary.query("li").contains { $0.word == "你" }, "fuzzy: 你 (n/l) is offered for li")
    check(dictionary.query("ni").contains { $0.word == "里" }, "fuzzy: 里 (l/n) is offered for ni")
    check(dictionary.query("ying").contains { $0.word == "因" } || dictionary.query("yin").contains { $0.word == "应" },
          "fuzzy: in/ing are interchangeable")
    check(dictionary.query("zang").contains { $0.word == "张" } || dictionary.query("zhang").contains { $0.word == "脏" },
          "fuzzy: z/zh are interchangeable")
    // Initials (简拼) sentences and mixed full-pinyin + initials input.
    check(dictionary.query("wszgr").first?.word == "我是中国人", "initials: wszgr -> 我是中国人")
    check(dictionary.query("nzsm").first?.word == "你做什么", "initials: nzsm -> 你做什么")
    check(dictionary.query("wmen").first?.word == "我们", "initials: wmen -> 我们")
    check(dictionary.query("jintiantq").first?.word == "今天天气" || dictionary.query("jintiantq").first?.word == "今天提前",
          "mixed input: jintiantq composes 今天 + a 天气/提前 reading")
    check(dictionary.query("nih").first?.isSentence == false, "half-typed full syllable: nih does not compose 你+和")
    // Long sentences (well beyond 48 letters) still compose.
    let repeated = String(repeating: "woyaochifan", count: 6) // 66 letters
    check(dictionary.query(repeated).first?.word == String(repeating: "我要吃饭", count: 6), "long sentence of 66 letters composes")
    let longInput = String(repeating: "woyaochifan", count: 30) // 330 letters (past the old 240 cap)
    check(dictionary.query(longInput).first?.word == String(repeating: "我要吃饭", count: 30),
          "long sentences beyond 240 letters are composed")
    let tooLong = String(repeating: "woyaochifan", count: 700) // 7700 letters > 6000 cap
    check(dictionary.query(tooLong).first?.isSentence != true, "inputs longer than the 6000-letter cap are not composed")
    // Realistic long sentences (15–35 characters) benefit from the word bigram model.
    let longCases: [(String, String)] = [
        ("womenmingtianxiawusandianzaigongsimenkoudengniyiqiqukandianying", "我们明天下午三点在公司门口等你一起去看电影"),
        ("qingnimingtianshangwujiudiandaowodebangongshibazhefenwenjianjiaogeiwo", "请你明天上午九点到我的办公室把这份文件交给我"),
        ("wojintianzaoshangqichuangyihoufaxianwaimianxiayulesuoyiwoyaodaiyusanqushangban", "我今天早上起床以后发现外面下雨了所以我要带雨伞去上班"),
        ("zhegewentiwomenmingtiankaihuideshihouzaitaolunyixiaba", "这个问题我们明天开会的时候再讨论一下吧"),
    ]
    for (input, expected) in longCases {
        let got = dictionary.query(input).first?.word
        check(got == expected, "long sentence: \(input.prefix(18))… -> \(expected) (got \(got ?? "nil"))")
    }

    print("== engine basics ==")
    let engine = InputEngine(dictionary: dictionary)
    check(engine.handle(.space) == .passThrough, "space with empty composition passes through")
    check(engine.handle(.backspace) == .passThrough, "backspace with empty composition passes through")
    check(engine.handle(.digit(1)) == .passThrough, "digit with empty composition passes through")
    check(engine.handle(.other) == .passThrough, "other key with empty composition passes through")

    _ = engine.handle(.letter("n"))
    _ = engine.handle(.letter("i"))
    check(engine.markedText == "ni", "marked text ni")
    _ = engine.handle(.letter("h"))
    _ = engine.handle(.letter("a"))
    _ = engine.handle(.letter("o"))
    check(engine.markedText == "ni'hao", "marked text ni'hao")
    check(engine.candidates.first?.word == "你好", "candidates first 你好")
    check(engine.handle(.space) == .commit("你好"), "space commits 你好")
    check(!engine.isComposing, "composition cleared after commit")

    _ = keys("nihao ", engine)
    check(engine.raw.isEmpty, "no residual state")

    // Sentence composition through the engine.
    _ = keys("woyaochifan", engine)
    check(engine.candidates.first?.word == "我要吃饭", "typed woyaochifan offers 我要吃饭 first")
    check(engine.markedText == "wo'yao'chi'fan", "sentence pre-edit shows syllable boundaries")
    check(engine.handle(.space) == .commit("我要吃饭"), "space commits the composed sentence")
    check(engine.handle(.space) == .passThrough, "nothing left to compose after sentence commit")
    _ = keys("jintiantianqizhenhao", engine)
    check(engine.handle(.digit(1)) == .commit("今天天气真好"), "digit 1 commits the sentence")
    _ = keys("woyaochifan", engine)
    _ = engine.handle(.escape)
    check(!engine.isComposing, "escape cancels a sentence composition")
    _ = keys("woyaochifan", engine)
    check(engine.handle(.space) == .commit("我要吃饭"), "sentence commit leaves engine clean")
    check(engine.raw.isEmpty && engine.candidates.isEmpty, "engine fully reset after sentence commit")
    // Sentence alternatives are selectable with number keys.
    _ = keys("tashiwojiejie", engine)
    check(engine.candidates.prefix(3).map(\.word) == ["他是我姐姐", "她是我姐姐", "它是我姐姐"], "engine offers sentence alternatives")
    check(engine.markedText == "ta'shi'wo'jie'jie", "pre-edit for sentence with alternatives")
    check(engine.handle(.digit(2)) == .commit("她是我姐姐"), "digit 2 commits the second sentence alternative")
    check(engine.raw.isEmpty, "engine reset after committing an alternative")
    // Typo-repaired input through the engine.
    _ = keys("nibao", engine)
    check(engine.candidates.first?.word == "你好", "engine offers 你好 for typoed nibao")
    check(engine.handle(.space) == .commit("你好"), "space commits typo-repaired 你好")
    check(engine.raw.isEmpty, "engine reset after committing typo-repaired word")

    // Enter commits the literal letters.
    check(keys("nihao\r", engine) == ["nihao"], "Enter commits literal nihao")
    check(keys("xi'an\r", engine) == ["xian"], "Enter on xi'an commits xian without separators")

    // Escape cancels.
    _ = keys("ni", engine)
    let escOut = engine.handle(.escape)
    check(escOut == .consumed && !engine.isComposing, "Escape cancels composition")

    // Backspace edits the composition and removes stray separators.
    _ = keys("nih", engine)
    _ = engine.handle(.backspace)
    check(engine.raw == "ni", "backspace removes last letter")
    _ = engine.handle(.separator)
    check(engine.raw == "ni'", "separator appended")
    _ = engine.handle(.backspace)
    check(engine.raw == "ni", "backspace removes trailing separator")
    _ = engine.handle(.backspace)
    _ = engine.handle(.backspace)
    check(!engine.isComposing, "backspace down to empty resets composition")
    check(engine.handle(.backspace) == .passThrough, "backspace on empty passes through")

    // Separator rules.
    _ = keys("xi'an", engine)
    check(engine.candidates.first?.word == "西安", "engine xi'an -> 西安")
    check(engine.markedText == "xi'an", "marked text xi'an")
    _ = engine.handle(.escape)
    _ = keys("xi'", engine)
    check(engine.markedText == "xi'", "marked text keeps trailing separator")
    check(engine.handle(.separator) == .consumed && engine.raw == "xi'", "double separator ignored")
    _ = engine.handle(.escape)

    // Digit selection on the first page.
    _ = keys("hao", engine)
    let second = engine.candidates[1].word
    check(engine.handle(.digit(2)) == .commit(second), "digit 2 commits second candidate")
    check(engine.handle(.digit(1)) == .passThrough, "digit with no composition passes through")

    // Paging + digits select within the current page.
    _ = keys("a", engine)
    let expected = engine.candidates[InputEngine.pageSize].word
    check(engine.pageCount > 1, "more than one page for a")
    check(engine.handle(.nextPage) == .consumed, "next page consumed")
    check(engine.page == 1, "page 1 after nextPage")
    check(engine.highlightedWord == expected, "highlight moved to first of page 2")
    check(engine.handle(.previousPage) == .consumed && engine.page == 0, "previousPage back to 0")
    check(engine.handle(.previousPage) == .consumed && engine.page == 0, "previousPage clamps at 0")
    _ = engine.handle(.nextPage)
    let page2First = engine.candidates[InputEngine.pageSize].word
    check(engine.handle(.digit(1)) == .commit(page2First), "digit 1 on page 2 commits its first candidate")

    // Arrow movement & clamping.
    _ = keys("hao", engine)
    let total = engine.candidates.count
    check(engine.handle(.moveLeft) == .consumed && engine.highlighted == 0, "moveLeft clamps at 0")
    check(engine.handle(.moveRight) == .consumed && engine.highlighted == 1, "moveRight highlights second")
    _ = engine.handle(.moveRight)
    _ = engine.handle(.moveLeft)
    check(engine.highlighted == 1, "moveLeft returns to second")
    var steps = 0
    while steps < total + 5 && engine.handle(.moveRight) == .consumed {
        steps += 1
        if engine.highlighted == total - 1 { break }
    }
    check(engine.highlighted == total - 1, "moveRight clamps at last candidate")
    _ = engine.handle(.escape)

    // Other keys commit the highlighted candidate and pass the key through.
    _ = keys("nihao", engine)
    check(engine.handle(.other) == .commitThenPassThrough("你好"), "other key commits highlighted")
    check(!engine.isComposing, "reset after commitThenPassThrough")

    // Input with no candidates still commits the literal text.
    _ = keys("vvv", engine)
    check(engine.candidates.isEmpty, "vvv produces no candidates while composing")
    check(engine.handle(.space) == .commit("vvv"), "space on vvv commits literal")
    _ = keys("vvv", engine)
    check(engine.handle(.enter) == .commit("vvv"), "enter on vvv commits literal")
    _ = keys("vvv", engine)
    check(engine.markedText == "vvv" && engine.isComposing, "unparseable input keeps raw marked text")

    print("== user model ==")
    let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("pinyin-cli-selftest-\(getpid())")
    defer { try? FileManager.default.removeItem(at: tmpDir) }
    let userURL = tmpDir.appendingPathComponent("user.json")
    let user = UserModel(url: userURL, saveDelay: 0.05)
    let memEngine = InputEngine(dictionary: dictionary, userModel: user)

    let plainOrder = dictionary.query("hao").map(\.word)
    let targetIndex = min(19, plainOrder.count - 1)
    let target = plainOrder[targetIndex]
    for _ in 0..<80 { user.record(target) }
    let boostedOrder = dictionary.query("hao", boost: { user.boost(for: $0) }).map(\.word)
    let newIndex = boostedOrder.firstIndex(of: target) ?? Int.max
    check(newIndex < targetIndex, "frequent selection moves \(target) up (rank \(targetIndex + 1) -> \(newIndex + 1))")
    check(user.boost(for: target) > 1.5, "boost grows with selection count")
    check(user.boost(for: "没选过的词") == 1.0, "unseen word has neutral boost")
    user.record("最近选过的词")
    check(user.boost(for: "最近选过的词") > 1.35, "dynamic frequency: recent selection gets a recency boost")

    // Selecting through the engine is recorded, and survives a reload.
    _ = keys("hao", memEngine)
    let word = memEngine.candidates[1].word
    let before = user.count(for: word)
    _ = memEngine.handle(.digit(2))
    check(user.count(for: word) == before + 1, "engine selection is recorded")
    user.flush()
    let reloaded = UserModel(url: userURL)
    check(reloaded.count(for: word) == before + 1, "counts persist to disk")
    check(reloaded.count(for: target) == 80, "all recorded counts persist")
    _ = keys("nihao", memEngine)
    check(memEngine.handle(.space) == .commit("你好"), "user model does not break normal commit")

    user.flush()

    print("== active learning (choice memory) ==")
    do {
        let url = tmpDir.appendingPathComponent("initials.json")
        let profile = UserModel(url: url)
        for (key, fullKey, word) in [("css", "changshashi", "长沙市"), ("aws", "aiwensi", "埃文斯"),
                                    ("gpt", "gaopintou", "高频头"), ("pdf", "paodafen", "泡打粉"),
                                    ("sql", "shouqilai", "收起来")] {
            let model = UserModel(url: nil)
            func input(_ raw: String) -> InputEngine {
                let engine = InputEngine(dictionary: dictionary, userModel: model)
                _ = keys(raw, engine)
                return engine
            }
            let full = input(fullKey)
            guard let i = full.candidates.firstIndex(where: { $0.word == word }) else {
                check(false, "missing full reading for \(word)"); continue
            }
            check(full.selectCandidate(at: i) == .commit(word) && model.choiceCount(raw: key, text: word) == 0,
                  "initials: avoid automatic preference for \(key)")
            let short = input(key)
            check(short.highlightedWord == key.uppercased(), "initials: protect \(key)")
            if key == "css" || key == "aws" {
                check(short.candidates.dropFirst().first?.word == word && short.selectCandidate(at: 1) == .commit(word)
                      && input(key).candidates.prefix(2).map(\.word) == [word, key.uppercased()],
                      "initials: explicit selection wins for \(key)")
            }
            if input(key).candidates.contains(where: { $0.word == word }) {
                let contextual = InputEngine(dictionary: dictionary, userModel: model)
                for _ in 0..<3 {
                    contextual.updateContext(before: "现在讨论")
                    _ = keys(key, contextual)
                    if let index = contextual.candidates.firstIndex(where: { $0.word == word }) {
                        _ = contextual.selectCandidate(at: index)
                    }
                }
                let literal = input(key)
                check(literal.handle(.enter) == .commit(key) && model.choiceCount(raw: key, text: key.uppercased()) == 0,
                      "initials: literal Enter does not restore \(key)")
                let restore = input(key)
                if let index = restore.candidates.firstIndex(where: { $0.word == key.uppercased() }) {
                    check(restore.selectCandidate(at: index) == .commit(key.uppercased()), "initials: select English for \(key)")
                    contextual.updateContext(before: "现在讨论")
                    _ = keys(key, contextual)
                    check(contextual.highlightedWord == key.uppercased() && model.count(for: key.uppercased()) == 0,
                          "initials: restore English despite contextual Chinese history for \(key)")
                } else { check(false, "initials: missing English during restore for \(key)") }
            } else { check(false, "initials: missing competing candidates for \(key)") }
        }
        let full = InputEngine(dictionary: dictionary, userModel: profile)
        _ = keys("jiaohu", full)
        check(full.handle(.digit(1)) == .commit("交互"), "initials: select exact full reading")
        profile.flush()
        let saved = UserModel(url: url)
        for (reading, initials, other) in [("pianyi", "py", "by"), ("bian'yi", "by", "py")] {
            let model = UserModel(url: nil)
            let polyphonic = InputEngine(dictionary: dictionary, userModel: model)
            _ = keys(reading, polyphonic)
            if let index = polyphonic.candidates.firstIndex(where: { $0.word == "便宜" }) {
                check(polyphonic.selectCandidate(at: index) == .commit("便宜") &&
                      model.choiceCount(raw: initials, text: "便宜") == 1 && model.choiceCount(raw: other, text: "便宜") == 0,
                      "initials: use the selected reading \(reading) only")
            } else { check(false, "initials: missing polyphonic fixture for \(reading)") }
        }
        check(saved.choiceCount(raw: "jh", text: "交互") == 1 && saved.count(for: "交互") == 1,
              "initials: persisted preference without double frequency")
        let short = InputEngine(dictionary: dictionary, userModel: saved)
        _ = keys("jh", short)
        check(short.handle(.space) == .commit("交互") && saved.choiceCount(raw: "jh", text: "交互") == 2,
              "initials: preference leads and short input learns once")
        for (key, text, initials) in [("woyaochifan", "我要吃饭", "wycf"), ("niha", "你好", "nh"),
                                      ("nibao", "你好", "nh"), ("ni", "你", "n"),
                                      ("fangan", "方案", "fa"), ("aini", "爱你", "an")] {
            let isolated = UserModel(url: nil)
            let input = InputEngine(dictionary: dictionary, userModel: isolated)
            _ = keys(key, input)
            check(input.handle(.space) == .commit(text) && isolated.choiceCount(raw: initials, text: text) == 0,
                  "initials: no secondary preference for \(key)")
        }
    }
    do {
        let url = tmpDir.appendingPathComponent("initials-conflict.json")
        let model = UserModel(url: url)
        func input(_ raw: String, using profile: UserModel, context: String = "") -> InputEngine {
            let engine = InputEngine(dictionary: dictionary, userModel: profile)
            engine.updateContext(before: context)
            _ = keys(raw, engine)
            return engine
        }
        func select(_ word: String, in engine: InputEngine) -> Bool {
            guard let index = engine.candidates.firstIndex(where: { $0.word == word }) else { return false }
            return engine.selectCandidate(at: index) == .commit(word)
        }

        check(select("工作流", in: input("gongzuoliu", using: model))
              && model.choiceCount(raw: "gzl", text: "工作流") == 1,
              "initials conflict: full reading establishes a new preference")
        check(input("gzl", using: model, context: "讨论").handle(.space) == .commit("工作流")
              && model.choiceCount(raw: "gzl", text: "工作流") == 2,
              "initials conflict: default Space under the initials still learns")
        check(select("高质量", in: input("gaozhiliang", using: model, context: "计划"))
              && model.choiceCount(raw: "gzl", text: "工作流") == 2
              && model.choiceCount(raw: "gzl", text: "高质量") == 0
              && model.choiceCount(raw: "gaozhiliang", text: "高质量") == 1
              && model.count(for: "高质量") == 1,
              "initials conflict: conflicting full reading learns its own key only")
        model.flush()
        let saved = UserModel(url: url)
        for context in ["", "讨论", "计划"] {
            check(input("gzl", using: saved, context: context).highlightedWord == "工作流",
                  "initials conflict: retained preference after reload (\(context))")
        }
        check(select("高质量", in: input("gzl", using: saved))
              && input("gzl", using: saved).highlightedWord == "高质量",
              "initials conflict: selection under initials can switch preference")
        check(select("工作流", in: input("gongzuoliu", using: saved))
              && select("高质量", in: input("gaozhiliang", using: saved))
              && input("gzl", using: saved).highlightedWord == "高质量"
              && saved.choiceCount(raw: "gzl", text: "工作流") == 1
              && saved.choiceCount(raw: "gzl", text: "高质量") == 2
              && saved.count(for: "高质量") == 3,
              "initials conflict: preferred word reinforces once; competing full reading cannot switch back")
    }
    let learnDir = FileManager.default.temporaryDirectory.appendingPathComponent("pinyin-learn-\(getpid())")
    defer { try? FileManager.default.removeItem(at: learnDir) }
    let learnURL = learnDir.appendingPathComponent("user.json")
    let learnModel = UserModel(url: learnURL, saveDelay: 0.05)
    let learnEngine = InputEngine(dictionary: dictionary, userModel: learnModel)
    // An ambiguous spelling must leave both readings available and respect
    // the user's explicit selection across composition sessions.
    do {
        let personal = InputEngine(dictionary: dictionary, userModel: learnModel)
        _ = keys("tahenshengqi", personal)
        let page = personal.pageCandidates.map(\.word)
        check(page.contains("他很生气") && page.contains("她很生气"), "pronouns: both readings on first page")
        if let index = page.firstIndex(of: "她很生气") {
            check(personal.handle(.digit(index + 1)) == .commit("她很生气"), "pronouns: numeric selection commits the displayed phrase")
            personal.endSession()
            _ = keys("tahenshengqi", personal)
            check(personal.candidates.first?.word == "她很生气", "pronouns: personal selection outranks the default")
            _ = personal.handle(.escape)
        }
    }
    // Exercise the public typing path with a synthetic user profile.
    do {
        let prefix = "lanjinggongf"
        let full = "lanjinggongfang"
        let phrase = "蓝鲸工坊"
        let probe = InputEngine(dictionary: dictionary, userModel: learnModel)
        func typeFresh(_ spelling: String) -> [String] {
            probe.reset()
            _ = keys(spelling, probe)
            return probe.pageCandidates.map(\.word)
        }
        let first = Array(typeFresh(prefix).prefix(8))
        check(!first.isEmpty, "completion: nonempty prefix baseline")
        learnModel.recordPhrase(pinyin: full, text: phrase)
        check(!typeFresh(prefix).contains(phrase), "completion: ignore one-off joins")
        learnModel.recordPhrase(pinyin: full, text: phrase)
        check(!typeFresh("lanjing").contains(phrase) && !typeFresh("lan'jinggongf").contains(phrase),
              "completion: distant and explicitly separated inputs excluded")
        let page = typeFresh(prefix)
        check(Array(page.prefix(first.count)) == first, "completion: preserve leading shortcuts")
        check(page.last == phrase && probe.candidates.filter { $0.word == phrase }.count == 1 && probe.candidates.count <= 120,
              "completion: repeat creates one bounded first-page suggestion")
        _ = probe.handle(.letter("a"))
        _ = probe.handle(.backspace)
        check(probe.pageCandidates.map(\.word) == page, "completion: backspace restores the same page")
        _ = probe.applyDeferredTypoRepair()
        let index = probe.pageCandidates.firstIndex { $0.word == phrase }
        check(index != nil, "completion: survives deferred repair")
        if let index {
            check(probe.handle(.digit(index + 1)) == .commit(phrase), "completion: numeric choice commits the complete phrase")
        }
        probe.endSession()
        _ = typeFresh(full)
        check(probe.candidates.filter { $0.word == phrase }.count == 1, "completion: exact spelling has no duplicates")
        _ = probe.handle(.escape)
    }
    _ = keys("gaole", learnEngine)
    check(learnEngine.candidates.first?.word == "高了", "before learning: gaole leads with 高了")
    let gaoLeIndex = learnEngine.candidates.prefix(InputEngine.pageSize).firstIndex { $0.word == "搞了" }
    check(gaoLeIndex != nil, "搞了 is offered on the first page for gaole")
    if let gaoLeIndex {
        check(learnEngine.handle(.digit(gaoLeIndex + 1)) == .commit("搞了"), "digit selects 搞了")
    }
    check(learnModel.choiceCount(raw: "gaole", text: "搞了") == 1, "choice is recorded for gaole")
    _ = keys("gaole", learnEngine)
    check(learnEngine.candidates.first?.word == "搞了", "after learning: gaole leads with 搞了")
    check(learnEngine.handle(.escape) == .consumed, "escape clears composition")
    check(UserModel.normalize("gao'le") == "gaole" && UserModel.normalize("GaoLe") == "gaole", "normalize lowercases and keeps letters only")

    // The learned choice survives a reload from disk.
    learnModel.flush()
    let reloadedModel = UserModel(url: learnURL)
    let reloadedEngine = InputEngine(dictionary: dictionary, userModel: reloadedModel)
    _ = keys("gaole", reloadedEngine)
    check(reloadedEngine.candidates.first?.word == "搞了", "learned choice survives reload")
    // Picking the other candidate flips the preference back.
    if let hiIndex = reloadedEngine.candidates.prefix(InputEngine.pageSize).firstIndex(where: { $0.word == "高了" }) {
        check(reloadedEngine.handle(.digit(hiIndex + 1)) == .commit("高了"), "digit selects 高了 again")
    }
    _ = keys("gaole", reloadedEngine)
    check(reloadedEngine.candidates.first?.word == "高了", "flipping back works: gaole leads with 高了 again")
    _ = reloadedEngine.handle(.escape)

    // Ordinary word candidates are learned too (not only sentences).
    _ = keys("nihao", learnEngine)
    check(learnEngine.candidates.first?.word == "你好", "before learning: nihao leads with 你好")
    if let idx = learnEngine.candidates.prefix(InputEngine.pageSize).firstIndex(where: { $0.word == "你好啊" }) {
        check(learnEngine.handle(.digit(idx + 1)) == .commit("你好啊"), "digit selects word 你好啊")
        _ = keys("nihao", learnEngine)
        check(learnEngine.candidates.first?.word == "你好啊", "learned word candidate leads for nihao")
        _ = learnEngine.handle(.escape)
    } else {
        check(false, "你好啊 should be on the first page for nihao")
    }
    learnModel.flush()

    // Switching to another candidate for the same pinyin decays the old choice so the new
    // preference takes over immediately even after repeated earlier picks.
    let switchModel = UserModel(url: learnDir.appendingPathComponent("switch.json"), saveDelay: 0.05)
    let switchEngine = InputEngine(dictionary: dictionary, userModel: switchModel)
    func pickFirstPage(_ word: String, _ engine: InputEngine) -> Bool {
        guard let idx = engine.candidates.prefix(InputEngine.pageSize).firstIndex(where: { $0.word == word }) else {
            return false
        }
        _ = engine.handle(.digit(idx + 1))
        return true
    }
    _ = keys("gaole", switchEngine)
    check(pickFirstPage("搞了", switchEngine), "preference switch: 搞了 selectable")
    _ = keys("gaole", switchEngine)
    check(pickFirstPage("搞了", switchEngine), "preference switch: 搞了 selectable again")
    _ = keys("gaole", switchEngine)
    check(pickFirstPage("搞了", switchEngine), "preference switch: 搞了 selected three times")
    check(switchModel.choiceCount(raw: "gaole", text: "搞了") == 3, "preference switch: repeated same pick counts up")
    _ = keys("gaole", switchEngine)
    check(pickFirstPage("高了", switchEngine), "preference switch: 高了 selectable after 搞了 history")
    check(switchModel.choiceCount(raw: "gaole", text: "搞了") == 1,
          "preference switch: old candidate count is decayed after switching")
    _ = keys("gaole", switchEngine)
    check(switchEngine.candidates.first?.word == "高了", "preference switch: new choice leads immediately")
    _ = switchEngine.handle(.escape)
    _ = keys("gaole", switchEngine)
    check(pickFirstPage("搞了", switchEngine), "preference switch: 搞了 selectable for flipping back")
    _ = keys("gaole", switchEngine)
    check(switchEngine.candidates.first?.word == "搞了", "preference switch: flipping back works immediately")
    _ = switchEngine.handle(.escape)
    switchModel.flush()

    // Self-learned phrases: committing chunks one by one teaches the combined phrase.
    let phraseURL = learnDir.appendingPathComponent("phrase.json")
    let phraseModel = UserModel(url: phraseURL, saveDelay: 0.05)
    let phraseEngine = InputEngine(dictionary: dictionary, userModel: phraseModel)
    _ = keys("gao", phraseEngine)
    if let gaoIndex = phraseEngine.candidates.prefix(InputEngine.pageSize).firstIndex(where: { $0.word == "搞" }) {
        check(phraseEngine.handle(.digit(gaoIndex + 1)) == .commit("搞"), "pick 搞 for gao")
    } else {
        check(false, "搞 should be on the first page for gao")
    }
    _ = keys("le", phraseEngine)
    check(phraseEngine.handle(.space) == .commit("了"), "pick 了 for le")
    check(phraseModel.phraseCount(pinyin: "gaole", text: "搞了") == 1, "phrase 搞了 learned from committing 搞 + 了")
    _ = keys("gaole", phraseEngine)
    check(phraseEngine.candidates.first?.word == "搞了", "learned phrase 搞了 leads for gaole")
    _ = phraseEngine.handle(.escape)
    phraseModel.flush()
    let phraseReloaded = UserModel(url: phraseURL)
    check(phraseReloaded.phraseCount(pinyin: "gaole", text: "搞了") == 1, "learned phrase persists on disk")
    let phraseEngine2 = InputEngine(dictionary: dictionary, userModel: phraseReloaded)
    _ = keys("gaole", phraseEngine2)
    check(phraseEngine2.candidates.first?.word == "搞了", "learned phrase survives reload")
    _ = phraseEngine2.handle(.escape)
    // Committing three chunks in a row also learns the longer combination.
    _ = keys("wo", phraseEngine2); _ = phraseEngine2.handle(.space)
    _ = keys("yao", phraseEngine2); _ = phraseEngine2.handle(.space)
    _ = keys("chi", phraseEngine2); _ = phraseEngine2.handle(.space)
    check(phraseReloaded.phraseCount(pinyin: "woyao", text: "我要") == 1, "pair 我要 learned from 我 + 要")
    check(phraseReloaded.phraseCount(pinyin: "woyaochi", text: "我要吃") == 1, "3-chunk phrase 我要吃 learned")
    _ = keys("woyaochi", phraseEngine2)
    check(phraseEngine2.candidates.first?.word == "我要吃", "learned 3-chunk phrase leads for woyaochi")
    _ = phraseEngine2.handle(.escape)
    phraseEngine2.endSession()
    // Ending the session prevents picks from different apps/fields being glued together.
    _ = keys("gao", phraseEngine2)
    if let i = phraseEngine2.candidates.prefix(InputEngine.pageSize).firstIndex(where: { $0.word == "搞" }) {
        _ = phraseEngine2.handle(.digit(i + 1))
    }
    phraseEngine2.endSession()
    _ = keys("le", phraseEngine2); _ = phraseEngine2.handle(.space)
    check(phraseReloaded.phraseCount(pinyin: "gaole", text: "搞了") == 1, "endSession stops cross-session phrase joining")
    phraseModel.flush()

    print("== adjacent-key typo learning ==")
    let typoURL = learnDir.appendingPathComponent("typo.json")
    let typoModel = UserModel(url: typoURL, saveDelay: 0.05)
    let typoEngine = InputEngine(dictionary: dictionary, userModel: typoModel)
    _ = keys("nibao", typoEngine)
    check(typoEngine.candidates.first?.word == "你好", "typo learning: nibao first offers 你好")
    check(typoEngine.candidates.first?.typoVariant == "nihao", "typo learning: repaired candidate keeps its corrected spelling")
    check(typoEngine.handle(.space) == .commit("你好"), "typo learning: space commits repaired 你好")
    check(typoModel.typoCount(from: "b", to: "h") == 1, "typo learning: picking 你好 for nibao records the b→h slip")
    check(typoModel.typoBonus(from: "b", to: "h") > 0 && typoModel.typoBonus(from: "h", to: "b") == 0,
          "typo learning: learned slip has a directional bonus")
    check(typoModel.choiceCount(raw: "nibao", text: "你好") == 1, "typo learning: choice memory also records nibao → 你好")
    // A learned b→h slip lowers the typo penalty for other inputs with the same slip.
    let plainTypo = dictionary.query("nibaoma").first { $0.word == "你好吗" }
    let boostedTypo = dictionary.query("nibaoma", typoBonus: { typed, intended in
        typoModel.typoBonus(from: typed, to: intended)
    }).first { $0.word == "你好吗" }
    check(plainTypo != nil && boostedTypo != nil && boostedTypo!.score > plainTypo!.score,
          "typo learning: learned b→h bonus raises the repaired 你好吗 score for nibaoma")
    // Ordinary picks must not teach any typo pairs.
    _ = keys("nihao", typoEngine); _ = typoEngine.handle(.space)
    check(typoModel.typoCount(from: "b", to: "h") == 1, "typo learning: ordinary choices leave typo counts alone")
    // Persistence across reload.
    typoModel.flush()
    let typoReloaded = UserModel(url: typoURL)
    check(typoReloaded.typoCount(from: "b", to: "h") == 1
            && abs(typoReloaded.typoBonus(from: "b", to: "h") - typoModel.typoBonus(from: "b", to: "h")) < 1e-9,
          "typo learning: learned slip persists on disk")
    let typoReloadedEngine = InputEngine(dictionary: dictionary, userModel: typoReloaded)
    _ = keys("nibao", typoReloadedEngine)
    check(typoReloadedEngine.candidates.first?.word == "你好", "typo learning: learned choice survives reload")
    _ = typoReloadedEngine.handle(.escape)

    print("== personalized user language model ==")
    let userLMURL = learnDir.appendingPathComponent("userlm.json")
    let userLMModel = UserModel(url: userLMURL, saveDelay: 0.05)
    let userLMEngine = InputEngine(dictionary: dictionary, userModel: userLMModel)
    _ = keys("tongshi", userLMEngine)
    check(userLMEngine.candidates.first?.word == "同时", "user LM: baseline tongshi leads with 同时")
    if let idx = userLMEngine.candidates.prefix(InputEngine.pageSize).firstIndex(where: { $0.word == "同事" }) {
        _ = userLMEngine.handle(.digit(idx + 1))
    } else {
        check(false, "user LM: baseline tongshi offers 同事")
    }
    check(userLMModel.userBigramCount(0x540C, 0x4E8B) == 1,
          "user LM: committing 同事 records the 同→事 bigram")
    let personalizedRaw = "tashiwo" + "detongshi"
    _ = keys(personalizedRaw, userLMEngine)
    check(userLMEngine.candidates.first?.word == "他是我的同事",
          "user LM: learned 同事 bigram lifts it inside a sentence (同事 over 同时)")
    _ = userLMEngine.handle(.escape)
    // The learned user language model survives a reload.
    userLMModel.flush()
    let userLMReloaded = UserModel(url: userLMURL)
    check(userLMReloaded.userBigramCount(0x540C, 0x4E8B) == 1, "user LM: bigram persists on disk")
    let userLMReloadedEngine = InputEngine(dictionary: dictionary, userModel: userLMReloaded)
    _ = keys(personalizedRaw, userLMReloadedEngine)
    check(userLMReloadedEngine.candidates.first?.word == "他是我的同事",
          "user LM: personalization survives reload")
    _ = userLMReloadedEngine.handle(.escape)

    print("== context-conditioned choice memory (上下文选词记忆) ==")
    let ctxChoiceURL = learnDir.appendingPathComponent("ctxchoice.json")
    let ctxChoiceModel = UserModel(url: ctxChoiceURL, saveDelay: 0.05)
    // Baseline score for 丽 with and without context, using an empty model.
    let ctxBlankModel = UserModel(url: nil, saveDelay: 3600)
    let blockCtxEngine = InputEngine(dictionary: dictionary, userModel: ctxBlankModel)
    blockCtxEngine.updateContext(before: "小明")
    _ = keys("li", blockCtxEngine)
    let plainLiRank = blockCtxEngine.candidates.firstIndex { $0.word == "丽" } ?? Int.max
    check(plainLiRank > 0 && plainLiRank < 20, "context choice: 丽 is offered near the top for li before learning")
    _ = blockCtxEngine.handle(.escape)
    ctxChoiceModel.recordContextChoice(previousContext: "小明", raw: "li", text: "丽")
    check(ctxChoiceModel.contextChoiceCount(previousContext: "小明", raw: "li", text: "丽") == 1,
          "context choice: recorded for 小明 + li -> 丽")
    let ctxMemEngine = InputEngine(dictionary: dictionary, userModel: ctxChoiceModel)
    ctxMemEngine.updateContext(before: "小明")
    _ = keys("li", ctxMemEngine)
    let ctxLiRank = ctxMemEngine.candidates.firstIndex { $0.word == "丽" } ?? Int.max
    check(ctxLiRank < plainLiRank,
          "context choice: 小明 + li ranks 丽 higher than baseline (\(ctxLiRank) vs \(plainLiRank))")
    _ = ctxMemEngine.handle(.escape)
    blockCtxEngine.updateContext(before: "小，明")
    ctxMemEngine.updateContext(before: "小，明")
    _ = keys("li", blockCtxEngine)
    _ = keys("li", ctxMemEngine)
    check(ctxMemEngine.candidates == blockCtxEngine.candidates,
          "context choice: 小，明 cannot borrow the personal preference for 小明")
    _ = ctxMemEngine.handle(.escape)
    ctxMemEngine.updateContext(before: "大王")
    _ = keys("li", ctxMemEngine)
    let otherCtxLiRank = ctxMemEngine.candidates.firstIndex { $0.word == "丽" } ?? Int.max
    check(otherCtxLiRank == plainLiRank,
          "context choice: unrelated preceding context does not receive the 小明 bonus")
    _ = ctxMemEngine.handle(.escape)
    // Switching the pick for the same context decays the old candidate, and flipping back works.
    ctxChoiceModel.recordContextChoice(previousContext: "小明", raw: "li", text: "李")
    check(ctxChoiceModel.contextChoiceBonus(previousContext: "小明", raw: "li", text: "李")
            > ctxChoiceModel.contextChoiceBonus(previousContext: "小明", raw: "li", text: "丽"),
          "context choice: changing the pick in the same context switches the preference")
    ctxChoiceModel.recordContextChoice(previousContext: "小明", raw: "li", text: "丽")
    check(ctxChoiceModel.contextChoiceBonus(previousContext: "小明", raw: "li", text: "丽")
            > ctxChoiceModel.contextChoiceBonus(previousContext: "小明", raw: "li", text: "李"),
          "context choice: flipping the context-specific pick back works")
    check(ctxChoiceModel.contextChoiceCount(previousContext: "小明", raw: "li", text: "丽") == 2,
          "context choice: repeated pick count is kept")
    // A full engine commit in context records the contextual choice automatically.
    let ctxCommitModel = UserModel(url: learnDir.appendingPathComponent("ctxcommit.json"), saveDelay: 0.05)
    let ctxCommitEngine = InputEngine(dictionary: dictionary, userModel: ctxCommitModel)
    ctxCommitEngine.updateContext(before: "小明")
    _ = keys("li", ctxCommitEngine)
    let liIndex = ctxCommitEngine.candidates.prefix(InputEngine.pageSize).firstIndex(where: { $0.word == "丽" })
    check(liIndex != nil, "context choice: 丽 is selectable on the first page for li")
    if let liIndex {
        check(ctxCommitEngine.handle(.digit(liIndex + 1)) == .commit("丽"),
              "context choice: selecting 丽 in context commits it")
        check(ctxCommitModel.contextChoiceCount(previousContext: "小明", raw: "li", text: "丽") == 1,
              "context choice: engine commit automatically records previous context + pinyin -> word")
    }
    ctxChoiceModel.flush()
    let ctxChoiceReloaded = UserModel(url: ctxChoiceURL)
    check(ctxChoiceReloaded.contextChoiceCount(previousContext: "小明", raw: "li", text: "丽") == 2,
          "context choice: memory survives reload")
    let ctxMergeURL = learnDir.appendingPathComponent("ctxmerge.json")
    let ctxExported = learnDir.appendingPathComponent("ctxexport.json")
    try? ctxChoiceModel.export(to: ctxExported)
    let ctxMerged = UserModel(url: ctxMergeURL, saveDelay: 0.05)
    let ctxMergeChanged = (try? ctxMerged.merge(from: ctxExported)) ?? false
    check(ctxMergeChanged && ctxMerged.contextChoiceCount(previousContext: "小明", raw: "li", text: "丽") == 2,
          "context choice: export/merge keeps contextual choices")

    print("== long context cache and word-pair personalization ==")
    let plainGongsi = dictionary.query("gongsi").first?.score ?? 0
    let topicGongsi = dictionary.query("gongsi", contextNgrams: ["公司", "开会"]).first?.score ?? 0
    check(topicGongsi > plainGongsi, "topic cache: 公司 in recent context raises its candidate score")
    let contextText = "我们今天下午在公司开会，公司那边"
    let noTopicScore = dictionary.query("gongsi", contextScalar: 0x8FB9, contextPreviousScalar: 0x90A3,
                                        contextWordId: dictionary.contextWordId(forEndingOf: contextText),
                                        contextNgrams: []).first?.score ?? 0
    let topicEngine = InputEngine(dictionary: dictionary)
    topicEngine.updateContext(before: contextText)
    _ = keys("gongsi", topicEngine)
    check((topicEngine.candidates.first?.score ?? 0) > noTopicScore,
          "long context: text before cursor feeds the topic cache")
    let pairCal = UserModel(url: learnDir.appendingPathComponent("wordpair-cal.json"), saveDelay: 0.05)
    pairCal.recordWordPair(previous: "我们", next: "同事")
    let oneShotBonus = pairCal.wordPairBonus(previous: "我们", next: "同事")
    pairCal.recordWordPair(previous: "我们", next: "同事")
    pairCal.recordWordPair(previous: "我们", next: "同事")
    let repeatedBonus = pairCal.wordPairBonus(previous: "我们", next: "同事")
    check(oneShotBonus > 0.5 && oneShotBonus < 1.2,
          "word-pair LM: one confirmation gives a gentle calibrated bonus")
    check(repeatedBonus > oneShotBonus + 1.2 && repeatedBonus <= 5.0,
          "word-pair LM: repeated confirmations grow the bonus toward the cap")
    let pairModel = UserModel(url: learnDir.appendingPathComponent("wordpair.json"), saveDelay: 0.05)
    let pairEngine = InputEngine(dictionary: dictionary, userModel: pairModel)
    _ = keys("women", pairEngine); _ = pairEngine.handle(.space)
    _ = keys("mingtian", pairEngine); _ = pairEngine.handle(.space)
    check(pairModel.wordPairCount(previous: "我们", next: "明天") == 1,
          "word-pair LM: consecutive commits record 我们 → 明天")
    pairModel.recordWordPair(previous: "我们", next: "同事")
    let pairContextWord = dictionary.contextWordId(forEndingOf: "我们")
    let plainPair = dictionary.query("tongshi", contextWordId: pairContextWord)
        .filter { $0.word == "同事" && $0.isSentence }.map(\.score).max() ?? 0
    let boostedPair = dictionary.query("tongshi",
                                       userWordBigramBonus: { previous, next in
        previous == "我们" && next == "同事" ? 5.0 : 0.0
    }, contextWordId: pairContextWord).filter { $0.word == "同事" && $0.isSentence }.map(\.score).max() ?? 0
    check(boostedPair > plainPair, "word-pair LM: learned pair raises 同事 in sentence scoring")
    // A partial-syllable prefix ("tongsh") exposes direct word candidates; the learned pair
    // 我们 -> 同事 must lift 同事 above 同时 there too (not only in sentence scoring).
    let plainPrefixPair = dictionary.query("tongsh", contextWordId: pairContextWord)
        .first { $0.word == "同事" }?.score ?? 0
    let boostedPrefix = dictionary.query("tongsh",
                                         userWordBigramBonus: { previous, next in
        previous == "我们" && next == "同事" ? 5.0 : 0.0
    }, contextWordId: pairContextWord)
    let boostedPrefixPair = boostedPrefix.first { $0.word == "同事" }?.score ?? 0
    check(plainPrefixPair > 0 && boostedPrefixPair > plainPrefixPair,
          "word-pair LM: learned pair also lifts a direct word candidate after the previous word")
    check(boostedPrefix.first?.word == "同事",
          "word-pair LM: learned pair lets the direct word candidate lead the prefix list")

    // A whole-sentence commit teaches trailing word -> next leading word (公园 -> 散步),
    // not only the unusable whole sentence -> next chunk pair.
    let sentencePairModel = UserModel(url: learnDir.appendingPathComponent("sentencepair.json"), saveDelay: 0.05)
    let sentencePairEngine = InputEngine(dictionary: dictionary, userModel: sentencePairModel)
    _ = keys("wojintianqugongyuan", sentencePairEngine)
    check(sentencePairEngine.handle(.space) == .commit("我今天去公园"),
          "word-pair LM: baseline sentence 我今天去公园 commits")
    _ = keys("sanbu", sentencePairEngine)
    check(sentencePairEngine.handle(.space) == .commit("散步"),
          "word-pair LM: following word 散步 commits")
    check(sentencePairModel.wordPairCount(previous: "公园", next: "散步") == 1,
          "word-pair LM: sentence commit learns trailing word -> next leading word")

    // Wide document context: a topic word more than 64 characters back still feeds the topic
    // cache, and the topic survives a comma once the next clause has started.
    let filler = String(repeating: "今天天气很好我们出去走走", count: 12)
    let longCtxEngine = InputEngine(dictionary: dictionary)
    longCtxEngine.updateContext(before: "公司" + filler + "那边")
    _ = keys("gongsi", longCtxEngine)
    let longCtxScore = longCtxEngine.candidates.first?.score ?? 0
    let shortCtxEngine = InputEngine(dictionary: dictionary)
    shortCtxEngine.updateContext(before: "那边")
    _ = keys("gongsi", shortCtxEngine)
    let shortCtxScore = shortCtxEngine.candidates.first?.score ?? 0
    check(longCtxScore > shortCtxScore,
          "wide context: term >64 characters back still feeds the topic cache")

    let docCtxEngine = InputEngine(dictionary: dictionary)
    docCtxEngine.updateContext(before: "我们今天下午在公司开会，")
    _ = keys("women", docCtxEngine)
    guard docCtxEngine.handle(.space) == .commit("我们") else { check(false, "wide context: first clause word commits"); exit(1) }
    _ = keys("gongsi", docCtxEngine)
    let docCtxScore = docCtxEngine.candidates.first?.score ?? 0
    let controlCtxEngine = InputEngine(dictionary: dictionary)
    controlCtxEngine.updateContext(before: "我们")
    _ = keys("gongsi", controlCtxEngine)
    let controlCtxScore = controlCtxEngine.candidates.first?.score ?? 0
    check(docCtxScore > controlCtxScore,
          "wide context: document topic survives punctuation and resumes after a word is committed")
    _ = docCtxEngine.handle(.escape)
    docCtxEngine.clearContext()
    _ = keys("gongsi", docCtxEngine)
    let clearedDocScore = docCtxEngine.candidates.first?.score ?? 0
    check(abs(clearedDocScore - shortCtxScore) < 1e-6 || clearedDocScore < docCtxScore,
          "wide context: clearContext drops the document topic cache")
    _ = docCtxEngine.handle(.escape)
    // Export and merge simulate syncing the model across devices through a shared folder.
    let syncExport = learnDir.appendingPathComponent("sync-export.json")
    let syncImport = learnDir.appendingPathComponent("sync-import.json")
    pairModel.flush()
    try? pairModel.export(to: syncExport)
    let mergedModel = UserModel(url: syncImport, saveDelay: 0.05)
    let mergedChanged = (try? mergedModel.merge(from: syncExport)) ?? false
    check(mergedChanged && mergedModel.wordPairCount(previous: "我们", next: "同事") == 1,
          "sync: exported user model merges counts into another device profile")
    let secondMerge = (try? mergedModel.merge(from: syncExport)) ?? true
    check(!secondMerge, "sync: re-merging the same export does not double-count")

    // Long sentences: a slip at the very end (n typed as the neighbouring m) is still repaired.
    let longClean = "wojintianzaoshangqichuangyihoufaxianwaimianxiayulesuoyiwoyaodaiyusanqushangban"
    let longTypo = String(longClean.dropLast()) + "m"
    let longCleanText = dictionary.query(longClean).first?.word
    check(longCleanText == "我今天早上起床以后发现外面下雨了所以我要带雨伞去上班",
          "long sentence: 57-letter everyday sentence composes")
    check(dictionary.query(longTypo).first?.word == longCleanText,
          "typo repair: a slip at the end of a long sentence is repaired")
    let longTypoEngine = InputEngine(dictionary: dictionary)
    _ = keys(longTypo, longTypoEngine)
    check(longTypoEngine.hasPendingTypoRepair, "typo repair: long composition defers costly repair while typing")
    _ = longTypoEngine.applyDeferredTypoRepair()
    check(longTypoEngine.candidates.first?.word == longCleanText,
          "typo repair: deferred repair finds the corrected long sentence")
    longTypoEngine.reset()
    let longTypoEngine2 = InputEngine(dictionary: dictionary)
    _ = keys(longTypo, longTypoEngine2)
    check(longTypoEngine2.handle(.space) == .commit(longCleanText ?? ""),
          "typo repair: Space performs the deferred long-sentence repair before committing")
    _ = longTypoEngine2.handle(.escape)
    let missingKeyEngine = InputEngine(dictionary: dictionary)
    _ = keys("woyaochfan", missingKeyEngine)
    _ = missingKeyEngine.applyDeferredTypoRepair()
    check(missingKeyEngine.candidates.first?.word == "我要吃饭",
          "engine repairs a missing key before commit")
    check(missingKeyEngine.candidates.first?.typoVariant == "woyaochifan",
          "missing-key repair keeps the corrected spelling")
    check(missingKeyEngine.handle(.space) == .commit("我要吃饭"),
          "Space commits a missing-key repair")
    let shortMissingModel = UserModel(url: nil, saveDelay: 3600)
    let shortMissingEngine = InputEngine(dictionary: dictionary, userModel: shortMissingModel)
    _ = keys("kfei", shortMissingEngine)
    let shortRecallEnabled = ProcessInfo.processInfo.environment["PINYIN_SHORT_MISSING_WORD_RECALL"] == "1"
    check(shortMissingEngine.candidates.first?.word == "非",
          "short missing-key recall leaves the original default first")
    if shortRecallEnabled {
        let recalled = shortMissingEngine.pageCandidates.firstIndex { $0.word == "咖啡" && $0.typoVariant == "kafei" }
        check(recalled == 5, "short missing-key recall offers the exact word at digit six")
        check(shortMissingEngine.handle(.digit((recalled ?? 5) + 1)) == .commit("咖啡"),
              "short missing-key recall commits the visible word with its digit")
        check(shortMissingModel.choiceBonus(raw: "kfei", text: "咖啡") > 0
                  && shortMissingModel.typoBonusSnapshot().isEmpty,
              "short missing-key recall records the choice without learning a replacement key")
    } else {
        check(!shortMissingEngine.candidates.contains { $0.word == "咖啡" },
              "short missing-key recall switch restores the original list")
    }
    let staleRepairEngine = InputEngine(dictionary: dictionary)
    _ = keys("woyaochfan", staleRepairEngine)
    let staleRaw = staleRepairEngine.raw
    _ = staleRepairEngine.handle(.letter("x"))
    let staleCandidates = dictionary.deferredTypoRepairCandidates(for: staleRaw)
    check(!staleRepairEngine.applyDeferredTypoRepairCandidates(staleCandidates, for: staleRaw)
              && staleRepairEngine.hasPendingTypoRepair,
          "deferred typo repair: stale result is rejected after input changes")
    let currentRaw = staleRepairEngine.raw
    let currentCandidates = dictionary.deferredTypoRepairCandidates(for: currentRaw)
    _ = staleRepairEngine.applyDeferredTypoRepairCandidates(currentCandidates, for: currentRaw)
    check(staleRepairEngine.hasPendingTypoRepair,
          "deferred typo repair: empty result preserves synchronous commit fallback")
    let asyncRepairEngine = InputEngine(dictionary: dictionary)
    _ = keys(longTypo, asyncRepairEngine)
    let asyncRaw = asyncRepairEngine.raw
    let asyncOriginalTop = asyncRepairEngine.candidates.first?.word
    let asyncRepairCandidates = dictionary.deferredTypoRepairCandidates(for: asyncRaw)
    let repairedExpected = asyncRepairCandidates.first { $0.word == longCleanText }
    check(repairedExpected != nil, "deferred typo repair: worker returns the long corrected sentence")
    _ = asyncRepairEngine.applyDeferredTypoRepairCandidates(asyncRepairCandidates, for: asyncRaw)
    let repairedIndex = asyncRepairEngine.candidates.firstIndex { $0.word == longCleanText }
    check(repairedIndex != nil && repairedIndex! < InputEngine.pageSize,
          "deferred typo repair: corrected sentence is visible on first page")
    check(asyncRepairEngine.candidates.first?.word == asyncOriginalTop,
          "deferred typo repair: original personalized top remains first")
    let repairedPageIndex = (repairedIndex ?? 0) % InputEngine.pageSize
    check(asyncRepairEngine.handle(.digit(repairedPageIndex + 1)) == .commit(longCleanText ?? ""),
          "deferred typo repair: numeric selection commits the visible correction")

    let navRepairEngine = InputEngine(dictionary: dictionary)
    _ = keys(longTypo, navRepairEngine)
    _ = navRepairEngine.applyDeferredTypoRepairCandidates(
        dictionary.deferredTypoRepairCandidates(for: navRepairEngine.raw), for: navRepairEngine.raw)
    let navTarget = navRepairEngine.candidates.firstIndex { $0.word == longCleanText } ?? 0
    for _ in 0..<navTarget { _ = navRepairEngine.handle(.moveRight) }
    check(navRepairEngine.highlightedWord == longCleanText,
          "deferred typo repair: keyboard navigation reaches the visible correction")
    check(navRepairEngine.handle(.space) == .commit(longCleanText ?? ""),
          "deferred typo repair: keyboard navigation commits the correction")

    let asyncLearnModel = UserModel(url: nil, saveDelay: 3600)
    asyncLearnModel.recordTypo(rawLetters: "nibao", variant: "nihao")
    let typoCountBeforeAsyncPick = asyncLearnModel.typoCount(from: "b", to: "h")
    let bonusSnapshot = asyncLearnModel.typoBonusSnapshot()
    let bonusRepairCandidates = dictionary.deferredTypoRepairCandidates(for: "nibao", typoBonuses: bonusSnapshot)
    check((bonusSnapshot["bh"] ?? 0) > 0 && bonusRepairCandidates.contains { $0.word == "你好" },
          "deferred typo repair: immutable user bonus snapshot reaches worker query")
    let learnedRepairEngine = InputEngine(dictionary: dictionary, userModel: asyncLearnModel)
    _ = keys("nibao", learnedRepairEngine)
    let learnedExpected = dictionary.deferredTypoRepairCandidates(
        for: learnedRepairEngine.raw, typoBonuses: asyncLearnModel.typoBonusSnapshot())
    _ = learnedRepairEngine.applyDeferredTypoRepairCandidates(learnedExpected, for: learnedRepairEngine.raw)
    let learnedIndex = learnedRepairEngine.candidates.firstIndex { $0.word == "你好" } ?? 0
    check(learnedRepairEngine.handle(.digit(learnedIndex + 1)) == .commit("你好"),
          "deferred typo repair: learned correction remains selectable and teachable")
    check(asyncLearnModel.typoCount(from: "b", to: "h") == typoCountBeforeAsyncPick + 1,
          "deferred typo repair: selected correction records typo learning")

    print("== deferred typo repair: shared dictionary cache integrity ==")
    let sharedCacheEngine = InputEngine(dictionary: dictionary)
    _ = keys(longClean, sharedCacheEngine)
    let cachedBeforeWorker = sharedCacheEngine.candidates
    _ = dictionary.deferredTypoRepairCandidates(for: sharedCacheEngine.raw)
    check(sharedCacheEngine.candidates.map(\.word) == cachedBeforeWorker.map(\.word)
              && sharedCacheEngine.raw == longClean,
          "shared dictionary cache: worker query leaves the live engine unchanged")
    _ = sharedCacheEngine.handle(.letter("a"))
    let continuedWords = sharedCacheEngine.candidates.map(\.word)
    let freshContinuedWords = dictionary.query(sharedCacheEngine.raw, repairTypos: false).map(\.word)
    check(continuedWords == freshContinuedWords,
          "shared dictionary cache: continuing to type after a worker query matches a fresh full decode")
    _ = sharedCacheEngine.handle(.backspace)
    let backedWords = sharedCacheEngine.candidates.map(\.word)
    let freshBackedWords = dictionary.query(sharedCacheEngine.raw, repairTypos: false).map(\.word)
    check(sharedCacheEngine.raw == longClean && backedWords == freshBackedWords
              && backedWords == cachedBeforeWorker.map(\.word),
          "shared dictionary cache: Backspace after a worker query matches a fresh full decode")
    check(sharedCacheEngine.handle(.space) == .commit(longCleanText ?? ""),
          "shared dictionary cache: commit after a worker query still selects the same candidate")

    print("== deferred typo repair: highlight preservation ==")
    let highlightEngine = InputEngine(dictionary: dictionary)
    _ = keys(longTypo, highlightEngine)
    check(highlightEngine.candidates.count >= 3, "highlight preservation: long typo input has alternatives")
    _ = highlightEngine.handle(.moveRight)
    _ = highlightEngine.handle(.moveRight)
    let highlightedBefore = highlightEngine.highlightedWord
    check(highlightEngine.highlighted == 2 && highlightedBefore != nil,
          "highlight preservation: moved highlight to a non-zero candidate")
    let highlightRepairs = dictionary.deferredTypoRepairCandidates(for: highlightEngine.raw)
    check(highlightEngine.applyDeferredTypoRepairCandidates(highlightRepairs, for: highlightEngine.raw),
          "highlight preservation: worker repairs are applied to the live engine")
    check(highlightEngine.highlightedWord == highlightedBefore,
          "highlight preservation: highlighted word is unchanged after applying repairs")
    check(highlightEngine.candidates.contains { $0.word == longCleanText },
          "highlight preservation: repaired sentence is present")
    let preservedIndex = highlightEngine.highlighted
    _ = highlightEngine.handle(.moveLeft)
    check(highlightEngine.highlighted == max(0, preservedIndex - 1)
              && highlightEngine.highlightedWord == highlightEngine.candidates[highlightEngine.highlighted].word,
          "highlight preservation: keyboard navigation moves from the preserved highlight")
    _ = highlightEngine.handle(.moveRight)
    check(highlightEngine.highlighted == preservedIndex && highlightEngine.highlightedWord == highlightedBefore,
          "highlight preservation: navigating back returns to the preserved candidate")
    check(highlightEngine.handle(.space) == .commit(highlightedBefore ?? ""),
          "highlight preservation: Space commits the preserved highlighted candidate")

    let cappedRepairEngine = InputEngine(dictionary: dictionary)
    _ = keys(longTypo, cappedRepairEngine)
    let cappedRepairFixtures = (0..<119).map { index in
        Candidate(word: "repair-fixture-\(index)", plainKey: longTypo, segKey: longClean,
                  weight: 0, isAbbreviation: false, isSentence: true,
                  score: -Double(index), typoVariant: longClean)
    }
    _ = cappedRepairEngine.applyDeferredTypoRepairCandidates(cappedRepairFixtures, for: longTypo)
    for _ in 1..<cappedRepairEngine.pageCount { _ = cappedRepairEngine.handle(.nextPage) }
    for _ in 0..<InputEngine.pageSize { _ = cappedRepairEngine.handle(.moveRight) }
    let cappedSelection = cappedRepairEngine.highlightedWord
    check(cappedRepairEngine.candidates.count == 120 && cappedRepairEngine.highlighted == 119,
          "highlight preservation: fixture reaches the last slot of the last page")
    let incoming = Candidate(word: "another-repair-fixture", plainKey: longTypo, segKey: longClean,
                             weight: 0, isAbbreviation: false, isSentence: true,
                             score: 1, typoVariant: longClean)
    check(cappedRepairEngine.applyDeferredTypoRepairCandidates([incoming], for: longTypo)
              && cappedRepairEngine.candidates.count == 120 && cappedRepairEngine.highlightedWord == cappedSelection,
          "highlight preservation: the 120-candidate cap retains a selected tail candidate")
    check(cappedRepairEngine.handle(.space) == .commit(cappedSelection ?? ""),
          "highlight preservation: Space commits the selected tail candidate after trimming")

    print("== deferred typo repair: cancellation and staleness ==")
    let escapeRepairEngine = InputEngine(dictionary: dictionary)
    _ = keys(longTypo, escapeRepairEngine)
    let escapeRaw = escapeRepairEngine.raw
    let escapeRepairs = dictionary.deferredTypoRepairCandidates(for: escapeRaw)
    check(escapeRepairEngine.hasPendingTypoRepair, "cancellation: long typo composition has pending repair")
    check(escapeRepairEngine.handle(.escape) == .consumed, "cancellation: Escape cancels composition")
    check(!escapeRepairEngine.isComposing && !escapeRepairEngine.hasPendingTypoRepair
              && escapeRepairEngine.candidates.isEmpty && escapeRepairEngine.highlighted == 0,
          "cancellation: Escape clears composition, candidates and pending repair")
    check(!escapeRepairEngine.applyDeferredTypoRepairCandidates(escapeRepairs, for: escapeRaw),
          "cancellation: stale deferred result is rejected after Escape")
    check(!escapeRepairEngine.isComposing && escapeRepairEngine.raw.isEmpty
              && escapeRepairEngine.candidates.isEmpty && escapeRepairEngine.highlighted == 0
              && !escapeRepairEngine.hasPendingTypoRepair,
          "cancellation: rejected Escape result leaves state unpolluted")
    let resetRepairEngine = InputEngine(dictionary: dictionary)
    _ = keys(longTypo, resetRepairEngine)
    let resetRaw = resetRepairEngine.raw
    let resetRepairs = dictionary.deferredTypoRepairCandidates(for: resetRaw)
    resetRepairEngine.reset()
    check(!resetRepairEngine.applyDeferredTypoRepairCandidates(resetRepairs, for: resetRaw),
          "cancellation: stale deferred result is rejected after reset")
    check(!resetRepairEngine.isComposing && resetRepairEngine.raw.isEmpty
              && resetRepairEngine.candidates.isEmpty && resetRepairEngine.highlighted == 0
              && !resetRepairEngine.hasPendingTypoRepair,
          "cancellation: rejected reset result leaves state unpolluted")
    let rearmedEngine = InputEngine(dictionary: dictionary)
    _ = keys(longTypo, rearmedEngine)
    check(rearmedEngine.hasPendingTypoRepair && rearmedEngine.isComposing,
          "cancellation: a fresh long composition re-arms deferred repair")

    if InputEngine.deferredTypoConsistencyEnabled, let corrected = longCleanText {
        print("== deferred typo consistency: production request and isolated learning ==")
        let profile = tmpDir.appendingPathComponent("consistency/user.json")
        let model = UserModel(url: profile)
        func typed(_ raw: String = longTypo, context: String = "", model: UserModel? = nil) -> InputEngine {
            let engine = InputEngine(dictionary: dictionary, userModel: model)
            if !context.isEmpty { engine.updateContext(before: context) }
            _ = keys(raw, engine)
            return engine
        }
        func pause(_ engine: InputEngine) -> Bool {
            guard let request = engine.deferredTypoRepairRequest() else { return false }
            return engine.applyDeferredTypoRepair(request.decode(using: dictionary), from: request)
        }
        let automatic = typed(model: model)
        let typoPair = longTypo.last ?? "m"
        let intended = longClean.last ?? "n"
        check(pause(automatic) && automatic.candidates.first?.word == corrected
                  && automatic.hasPendingTypoRepair, "consistent ranking: promotes the full-query winner and keeps fallback")
        check(model.choiceCount(raw: longTypo, text: corrected) == 0, "consistent ranking: a pause does not learn")
        check(automatic.handle(.space) == .commit(corrected)
                  && model.typoCount(from: typoPair, to: intended) == 1
                  && model.choiceCount(raw: longTypo, text: corrected) == 1,
              "consistent ranking: real Space records both choice and typo")

        for (label, commands, commitKey) in [
            ("arrows back to first", [KeyCommand.moveRight, .moveLeft], KeyCommand.space),
            ("pages back to first", [.nextPage, .previousPage], .other)
        ] {
            let engine = typed()
            guard let request = engine.deferredTypoRepairRequest(), let first = engine.highlightedWord else {
                check(false, "selection: \(label) fixture"); continue
            }
            let decoded = request.decode(using: dictionary)
            let alternatives = commitKey == .space ? engine.candidates.count > 1 : engine.pageCount > 1
            for command in commands { _ = engine.handle(command) }
            check(alternatives && engine.highlighted == 0 && !engine.canRequestDeferredTypoRepair
                      && !engine.applyDeferredTypoRepair(decoded, from: request),
                  "selection: \(label) freezes the current list")
            check(engine.handle(commitKey) == (commitKey == .space ? .commit(first) : .commitThenPassThrough(first)),
                  "selection: \(label) commits the visible first")
        }
        let hovered = typed()
        if let request = hovered.deferredTypoRepairRequest(), let first = hovered.highlightedWord {
            let decoded = request.decode(using: dictionary)
            let selected = hovered.highlightCandidate(at: 0)
            let repaired = hovered.applyDeferredTypoRepair(decoded, from: request)
            check(selected && !repaired && hovered.handle(.space) == .commit(first),
                  "selection: mouse hover of index zero is explicit")
        } else { check(false, "selection: mouse hover fixture") }
        for index in [0, 1] {
            let mouseHover = typed()
            let expected = mouseHover.pageCandidates[index].word
            let selected = mouseHover.highlightCandidate(at: index)
            _ = mouseHover.applyDeferredTypoRepair()
            let committed = mouseHover.handle(.space)
            check(selected && committed == .commit(expected),
                  "selection: synchronous Space repair preserves mouse hover slot \(index + 1)")
        }
        let clicked = typed(model: model)
        if let first = clicked.highlightedWord {
            let before = model.count(for: first)
            check(clicked.selectCandidate(at: 0) == .commit(first) && model.count(for: first) == before + 1,
                  "selection: mouse click commits and learns the first visible item")
        } else { check(false, "selection: mouse click fixture") }

        let tail = typed()
        _ = tail.applyDeferredTypoRepairCandidates(cappedRepairFixtures, for: longTypo)
        if let request = tail.deferredTypoRepairRequest(), tail.highlightCandidate(at: 119),
           let last = tail.highlightedWord {
            let decoded = request.decode(using: dictionary)
            check(!tail.applyDeferredTypoRepair(decoded, from: request) && tail.highlighted == 119
                      && tail.handle(.space) == .commit(last), "selection: production request protects item 120")
        } else { check(false, "selection: production item 120 fixture") }

        let stale = typed(model: model)
        if let request = stale.deferredTypoRepairRequest() {
            let decoded = request.decode(using: dictionary)
            _ = stale.highlightCandidate(at: 0)
            _ = stale.handle(.letter("x"))
            _ = stale.handle(.backspace)
            check(stale.raw == longTypo && stale.canRequestDeferredTypoRepair
                      && !stale.applyDeferredTypoRepair(decoded, from: request),
                  "staleness: editing back to identical raw re-arms repair and rejects the old request")
            check(!typed(model: model).applyDeferredTypoRepair(decoded, from: request),
                  "staleness: another engine with identical raw rejects the request")
        } else { check(false, "staleness: identical raw fixture") }
        let changedContext = typed(context: "今天", model: model)
        if let request = changedContext.deferredTypoRepairRequest() {
            let decoded = request.decode(using: dictionary)
            changedContext.breakSentenceContext()
            check(!changedContext.applyDeferredTypoRepair(decoded, from: request),
                  "staleness: rejects a request after context changes")
        } else { check(false, "staleness: context fixture") }

        // Use a phrase absent from the dictionary and learn it in a temporary profile.
        let raw = "liangzixiangganjishuyanzheng"
        let term = "量子相干技术验证"
        let preceding = "项目"
        let professional = typed(raw, context: preceding, model: model)
        if let request = professional.deferredTypoRepairRequest() {
            let before = request.decode(using: dictionary)
            for _ in 0..<12 {
                model.record(term)
                model.recordPhrase(pinyin: raw, text: term)
                model.recordChoice(raw: raw, text: term)
                model.recordContextChoice(previousContext: preceding, raw: raw, text: term)
                model.recordTextBigrams(preceding + term)
                model.recordWordPair(previous: preceding, next: term)
            }
            check(request.decode(using: dictionary).map(\.word) == before.map(\.word),
                  "learning: deferred request uses an immutable user-model snapshot")
            check(!professional.applyDeferredTypoRepair(before, from: request),
                  "learning: changed user revision rejects the stale request")
            let learned = typed(raw, context: preceding, model: model)
            _ = pause(learned)
            check(learned.highlightedWord == term && learned.handle(.space) == .commit(term),
                  "learning: contextual professional term aligns display and live Space")
            model.flush()
            let reloaded = UserModel(url: profile)
            check(reloaded.phraseCount(pinyin: raw, text: term) == 12
                      && reloaded.contextChoiceCount(previousContext: preceding, raw: raw, text: term) == 13
                      && reloaded.wordPairCount(previous: preceding, next: term) >= 12,
                  "learning: professional term and context persist in the isolated profile")
        } else { check(false, "learning: professional term fixture") }
    }

    print("== deferred typo repair: concurrent shared dictionary reads ==")
    let concurrentEngine = InputEngine(dictionary: dictionary)
    _ = keys(longTypo, concurrentEngine)
    let concurrentBox = DeferredRepairResultBox()
    let concurrentGroup = DispatchGroup()
    let queryEntered = DispatchSemaphore(value: 0)
    let allowQueryToContinue = DispatchSemaphore(value: 0)
    let syncLock = NSLock()
    var signaledQueryEntry = false
    concurrentGroup.enter()
    DispatchQueue.global(qos: .userInitiated).async {
        // The boost callback runs inside the query; signal once it has really entered the decode
        // path, then mirror the worker's nil-token read followed by real deferred worker calls.
        let synchronizedQuery = dictionary.query(longTypo, boost: { _ in
            syncLock.lock()
            if !signaledQueryEntry {
                signaledQueryEntry = true
                syncLock.unlock()
                queryEntered.signal()
                allowQueryToContinue.wait()
            } else {
                syncLock.unlock()
            }
            return 1.0
        }, repairTypos: true, decodeCacheToken: nil).filter { $0.typoVariant != nil }
        var results = [synchronizedQuery]
        for _ in 0..<3 {
            results.append(dictionary.deferredTypoRepairCandidates(for: longTypo))
        }
        concurrentBox.set(results)
        concurrentGroup.leave()
    }
    // Wait until the background query is provably inside dictionary.query (the boost closure
    // runs during its decode path), then mutate the main thread's cached composition while that
    // query is still active. No sleeps or scheduler assumptions.
    let enteredInTime = queryEntered.wait(timeout: .now() + 5) == .success
    check(enteredInTime, "shared dictionary concurrency: background query entered decode path")
    for _ in 0..<3 {
        _ = concurrentEngine.handle(.letter("a"))
        _ = concurrentEngine.handle(.backspace)
    }
    allowQueryToContinue.signal()
    concurrentGroup.wait()
    let backgroundResults = concurrentBox.value
    let expectedConcurrentRepairs = dictionary.deferredTypoRepairCandidates(for: longTypo).map(\.word)
    check(backgroundResults.count == 4 && backgroundResults.allSatisfy { $0.map(\.word) == expectedConcurrentRepairs },
          "shared dictionary concurrency: background repair matches fresh result")
    check(backgroundResults.allSatisfy { $0.contains(where: { $0.word == longCleanText }) },
          "shared dictionary concurrency: background repair still finds the corrected sentence")
    check(concurrentEngine.raw == longTypo
              && concurrentEngine.candidates.map(\.word) == dictionary.query(longTypo, repairTypos: false).map(\.word),
          "shared dictionary concurrency: main-thread cache stays consistent after background reads")

    print("== incremental decode cache consistency ==")
    let cachedLong = InputEngine(dictionary: dictionary)
    _ = keys(longClean, cachedLong)
    let cachedLongWords = cachedLong.candidates.map(\.word)
    check(cachedLongWords == dictionary.query(longClean).map(\.word),
          "incremental cache: typed long sentence matches a fresh full decode")
    let thresholdRaw = String(repeating: "woyaochifan", count: 25) // 250 letters crosses the long-input regime
    let cachedThreshold = InputEngine(dictionary: dictionary)
    _ = keys(thresholdRaw, cachedThreshold)
    check(cachedThreshold.candidates.first?.word == dictionary.query(thresholdRaw).first?.word,
          "incremental cache: crossing the long-input regime keeps the same top candidate")
    let editEngine = InputEngine(dictionary: dictionary)
    _ = keys("nihaoma", editEngine)
    _ = editEngine.handle(.backspace)
    _ = editEngine.handle(.backspace)
    let editedWords = editEngine.candidates.map(\.word)
    let freshEdit = InputEngine(dictionary: dictionary)
    _ = keys("nihao", freshEdit)
    check(editEngine.raw == "nihao" && editedWords == freshEdit.candidates.map(\.word),
          "incremental cache: Backspace reuses a valid prefix and matches fresh decode")

    print(failures == 0 ? "ALL TESTS PASSED (\(dictionary.entryCount) entries)" : "\(failures) TEST(S) FAILED")
    exit(failures == 0 ? 0 : 1)
}

if selftest { runSelfTest() }

// MARK: - Adaptation evaluation (topic context cache, user word pairs)

typealias AdaptRow = (context: String, pinyin: String, expected: String, learned: String)

func loadAdaptationRows(_ path: String, spec: String, allowLearned: Bool = false) -> [AdaptRow] {
    guard let content = try? String(contentsOfFile: path, encoding: .utf8) else {
        fail("cannot read eval file: \(path)")
    }
    var rows: [AdaptRow] = []
    for rawLine in content.split(whereSeparator: { $0 == "\n" || $0 == "\r" }) {
        let line = String(rawLine)
        if line.trimmingCharacters(in: .whitespaces).isEmpty || line.hasPrefix("#") { continue }
        let cols = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
        guard cols.count >= 3 else { fail("\(path): expected 3 columns (\(spec))") }
        if allowLearned, cols.count >= 4 {
            rows.append((cols[0], cols[1], cols[2], cols[3]))
        } else {
            rows.append((cols[0], cols[1], cols[2], cols[2]))
        }
    }
    return rows
}

func runAdaptationEval(_ rows: [AdaptRow], label: String,
                       makeEngine: (AdaptRow) -> InputEngine) -> Never {
    var top1 = 0, top3 = 0, top5 = 0
    let dumpPath = ProcessInfo.processInfo.environment["PINYIN_EVAL_PREDICTIONS"]
    var predictions: [String] = []
    for row in rows {
        let engine = makeEngine(row)
        engine.updateContext(before: row.context)
        for ch in row.pinyin { _ = engine.handle(ch == "'" ? .separator : .letter(ch)) }
        let words = engine.candidates.map(\.word)
        let top = words.first ?? ""
        if dumpPath != nil { predictions.append(top) }
        if top == row.expected { top1 += 1 }
        if words.prefix(3).contains(row.expected) { top3 += 1 }
        if words.prefix(5).contains(row.expected) { top5 += 1 }
    }
    if let dumpPath {
        do {
            try (predictions.joined(separator: "\n") + "\n").write(toFile: dumpPath, atomically: true, encoding: .utf8)
        } catch {
            fail("cannot write predictions to \(dumpPath): \(error)")
        }
    }
    print("\(label): rows=\(rows.count) top1=\(top1) top3=\(top3) top5=\(top5)")
    exit(0)
}

if let contextEvalPath {
    let rows = loadAdaptationRows(contextEvalPath, spec: "context<TAB>pinyin<TAB>expected")
    runAdaptationEval(rows, label: "context eval") { _ in
        InputEngine(dictionary: dictionary)
    }
}

if let pairEvalPath {
    let rows = loadAdaptationRows(pairEvalPath, spec: "previous_word<TAB>pinyin<TAB>expected[<TAB>learned_next]",
                                  allowLearned: true)
    runAdaptationEval(rows, label: "pair eval") { row in
        let model = UserModel(url: nil, saveDelay: 3600)
        // Simulate that the user previously committed previous -> learned N times
        // (N defaults to 1; PINYIN_PAIR_EVAL_CONFIRMATIONS lets adaptation evaluation
        // compare one-shot memory against repeated confirmation).
        let confirmations = max(1, Int(ProcessInfo.processInfo.environment["PINYIN_PAIR_EVAL_CONFIRMATIONS"] ?? "") ?? 1)
        for _ in 0..<confirmations {
            model.recordWordPair(previous: row.context, next: row.learned)
        }
        return InputEngine(dictionary: dictionary, userModel: model)
    }
}

// MARK: - Per-keystroke latency benchmark

func percentile(_ sorted: [Double], _ p: Double) -> Double {
    guard !sorted.isEmpty else { return 0 }
    let rank = max(1, min(sorted.count, Int((p * Double(sorted.count)).rounded(.up))))
    return sorted[rank - 1]
}

func keystrokeBucket(_ prefixLength: Int) -> String {
    switch prefixLength {
    case 1: return "1"
    case 2...4: return "2-4"
    case 5...8: return "5-8"
    case 9: return "9"
    case 10: return "10"
    case 11...19: return "11-19"
    case 20...29: return "20-29"
    default: return "30+"
    }
}

func loadKeystrokeQueries(path: String) -> [String] {
    guard let content = try? String(contentsOfFile: path, encoding: .utf8) else {
        fail("cannot read cases file: \(path)")
    }
    var result: [String] = []
    var seen = Set<String>()
    for rawLine in content.split(whereSeparator: { $0 == "\n" || $0 == "\r" }) {
        let line = String(rawLine)
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty || trimmed.hasPrefix("#") { continue }
        let columns = line.split(separator: "\t", omittingEmptySubsequences: false)
        guard columns.count >= 2 else {
            fail("\(path): expected 'pinyin<TAB>expected_sentence' rows")
        }
        let pinyin = columns[0].trimmingCharacters(in: .whitespaces)
        guard !pinyin.isEmpty, !pinyin.contains(where: { $0.isWhitespace }) else {
            fail("\(path): invalid pinyin column")
        }
        if seen.insert(pinyin).inserted { result.append(pinyin) }
    }
    guard !result.isEmpty else { fail("no queries found in \(path)") }
    return result
}

if let cacheAuditPath {
    rejectSealedDiagnostics(cacheAuditPath)
    let cases = loadKeystrokeQueries(path: cacheAuditPath)
    guard let coldDictionary = try? PinyinDictionary(contentsOf: URL(fileURLWithPath: dictPath)) else {
        fail("cannot load comparison dictionary")
    }
    let warm = InputEngine(dictionary: dictionary)
    let cold = InputEngine(dictionary: coldDictionary)
    let traceCacheDifferences = ProcessInfo.processInfo.environment["PINYIN_CACHE_AUDIT_TRACE"] == "1"
    var checks = 0, topDifferences = 0, orderDifferences = 0, candidateDifferences = 0
    for keys in cases {
        warm.reset()
        cold.reset()
        var context = "刚才我们还在讨论这件事"
        func step(_ command: KeyCommand) {
            // Cold replay can take long enough for live context to expire between
            // the two engines. Compare the cache with identical fresh context.
            warm.updateContext(before: context)
            _ = warm.handle(command)
            coldDictionary.clearSentencePathCache()
            cold.updateContext(before: context)
            _ = cold.handle(command)
            checks += 1
            if warm.candidates.first?.word != cold.candidates.first?.word { topDifferences += 1 }
            if warm.candidates.map(\.word) != cold.candidates.map(\.word) { orderDifferences += 1 }
            if warm.candidates != cold.candidates { candidateDifferences += 1 }
            if traceCacheDifferences, warm.candidates != cold.candidates {
                let rank = zip(warm.candidates, cold.candidates).prefix(while: { $0.0 == $0.1 }).count
                let warmCandidate = warm.candidates.indices.contains(rank) ? String(describing: warm.candidates[rank]) : "missing"
                let coldCandidate = cold.candidates.indices.contains(rank) ? String(describing: cold.candidates[rank]) : "missing"
                print("cache difference prefix=\(warm.raw) rank=\(rank + 1) warm=\(warmCandidate) cold=\(coldCandidate)")
            }
        }
        for (index, ch) in keys.enumerated() {
            let key: KeyCommand = ch == "'" ? .separator : .letter(ch)
            step(key)
            if index == 3 || index == 24 || index == 40 || index == 240,
               ch != "'", !warm.raw.dropLast().hasSuffix("'") {
                step(.backspace)
                step(key)
            }
            if index == 8 {
                context = "后来他又提起了这件事"
            }
        }
    }
    print("cache audit: rows=\(cases.count) checks=\(checks) top1_differences=\(topDifferences) order_differences=\(orderDifferences) candidate_differences=\(candidateDifferences)")
    exit(candidateDifferences == 0 ? 0 : 1)
}

func runKeystrokeBench(_ files: [String]) -> Never {
    setbuf(stdout, nil)
    let bucketOrder = ["1", "2-4", "5-8", "9", "10", "11-19", "20-29", "30+"]
    let env = ProcessInfo.processInfo.environment
    let trace = env["PINYIN_KEYSTROKE_TRACE"] == "1"
    let limit = Int(env["PINYIN_KEYSTROKE_LIMIT"] ?? "") ?? Int.max
    for path in files {
        let allCases = loadKeystrokeQueries(path: path)
        let cases = Array(allCases.prefix(max(1, limit)))
        // Warm up model caches and allocator before the measured keystrokes.
        let warmEngine = InputEngine(dictionary: dictionary)
        for q in allCases.prefix(12) {
            warmEngine.reset()
            for ch in q { _ = warmEngine.handle(ch == "'" ? .separator : .letter(ch)) }
        }
        warmEngine.reset()
        var all: [Double] = []
        var buckets: [String: [Double]] = [:]
        var deferred: [Double] = []
        var spaceCommit: [Double] = []
        var repairedOnSpace = 0
        var pendingLengths: [Int] = []
        let engine = InputEngine(dictionary: dictionary)
        for q in cases {
            engine.reset()
            var prefix = ""
            for (idx, ch) in q.enumerated() {
                prefix.append(ch)
                let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                _ = engine.handle(ch == "'" ? .separator : .letter(ch))
                let elapsedMs = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started) / 1_000_000.0
                all.append(elapsedMs)
                buckets[keystrokeBucket(idx + 1), default: []].append(elapsedMs)
                if trace, elapsedMs >= 50.0 {
                    print(String(format: "  slow keystroke: len=%d %.1fms  %@", idx + 1, elapsedMs, prefix))
                }
            }
            if engine.hasPendingTypoRepair {
                // Model the 120 ms pause path immediately after typing, before the separate
                // Space replay can warm the dictionary's shared sentence-decode cache.
                let pauseStarted = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                _ = engine.applyDeferredTypoRepair()
                deferred.append(Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - pauseStarted) / 1_000_000.0)

                // Measure the actual synchronous fallback used when Space is pressed before
                // the 120 ms UI pause callback fires, including candidate commit bookkeeping.
                let commitEngine = InputEngine(dictionary: dictionary)
                for ch in q { _ = commitEngine.handle(ch == "'" ? .separator : .letter(ch)) }
                let previousTop = commitEngine.candidates.first?.word
                let commitStarted = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                let commit = commitEngine.handle(.space)
                spaceCommit.append(Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - commitStarted) / 1_000_000.0)
                if case .commit(let text) = commit, text != previousTop { repairedOnSpace += 1 }
                pendingLengths.append(q.filter { $0 != "'" }.count)
            }
        }
        engine.reset()
        func line(_ label: String, _ values: [Double]) -> String {
            let s = values.sorted()
            let m = values.reduce(0, +) / Double(max(1, values.count))
            let padded = label.padding(toLength: 18, withPad: " ", startingAt: 0)
            return String(format: "  %@ n=%-5d p50=%6.2fms p90=%6.2fms p95=%6.2fms p99=%6.2fms max=%7.2fms mean=%6.2fms",
                          padded, values.count,
                          percentile(s, 0.50), percentile(s, 0.90), percentile(s, 0.95),
                          percentile(s, 0.99), s.last ?? 0, m)
        }
        print("keystroke latency: \(path)\(cases.count < allCases.count ? " (limited to \(cases.count) of \(allCases.count) sentences)" : "")")
        print("  sentences: \(cases.count), keystrokes: \(all.count)")
        print(line("all", all))
        print(line("first (len 1)", buckets["1"] ?? []))
        for bucket in bucketOrder where bucket != "1" {
            if let values = buckets[bucket], !values.isEmpty { print(line("prefix len \(bucket)", values)) }
        }
        let over167 = all.filter { $0 > 16.7 }.count
        let over333 = all.filter { $0 > 33.3 }.count
        let over50 = all.filter { $0 > 50.0 }.count
        let over100 = all.filter { $0 > 100.0 }.count
        let over200 = all.filter { $0 > 200.0 }.count
        print(String(format: "  slow keystrokes: >16.7ms %d (%.1f%%), >33.3ms %d (%.1f%%), >50ms %d, >100ms %d, >200ms %d",
                      over167, 100.0 * Double(over167) / Double(max(1, all.count)),
                      over333, 100.0 * Double(over333) / Double(max(1, all.count)),
                      over50, over100, over200))
        if !deferred.isEmpty { print(line("pause engine", deferred) + " (repair query only; controller schedules after 120 ms pause)") }
        if !spaceCommit.isEmpty {
            let sortedLengths = pendingLengths.sorted()
            print(line("space engine", spaceCommit)
                  + String(format: " (sync repair + commit; changed committed text %d/%d, input letters p50=%d p95=%d)",
                           repairedOnSpace, spaceCommit.count,
                           Int(percentile(sortedLengths.map(Double.init), 0.50)),
                           Int(percentile(sortedLengths.map(Double.init), 0.95))))
        }
    }
    exit(0)
}

if !keystrokeBenchFiles.isEmpty { runKeystrokeBench(keystrokeBenchFiles) }

if !deferredRepairBenchFiles.isEmpty {
    struct RepairBenchCase {
        let pinyin: String
        let expected: String
    }
    var cases: [RepairBenchCase] = []
    for path in deferredRepairBenchFiles {
        guard let content = try? String(contentsOfFile: path, encoding: .utf8) else {
            fail("cannot read cases file: \(path)")
        }
        for rawLine in content.split(whereSeparator: { $0 == "\n" || $0 == "\r" }) {
            let line = String(rawLine)
            if line.trimmingCharacters(in: .whitespaces).isEmpty || line.hasPrefix("#") { continue }
            let columns = line.split(separator: "\t", omittingEmptySubsequences: false)
            guard columns.count >= 2 else { fail("\(path): expected 'pinyin<TAB>expected_sentence' rows") }
            cases.append(RepairBenchCase(pinyin: String(columns[0]), expected: String(columns[1])))
        }
    }
    guard !cases.isEmpty else { fail("no cases found") }
    // The input method worker now shares the live dictionary instead of loading a second copy.
    let workerDictionary = dictionary
    var timings: [Double] = []
    var beforeTop1 = 0, afterTop1 = 0, beforeTop5 = 0, afterTop5 = 0
    var changed = 0, pendingCases = 0, pendingExpectedBefore = 0
    var pendingExpectedAfter = 0, pendingRepairCandidates = 0, nonPendingChanged = 0
    let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
    for item in cases {
        let engine = InputEngine(dictionary: workerDictionary)
        for ch in item.pinyin { _ = engine.handle(ch == "'" ? .separator : .letter(ch)) }
        let previous = engine.candidates
        guard engine.hasPendingTypoRepair else {
            let repaired = workerDictionary.deferredTypoRepairCandidates(for: item.pinyin)
            let applied = engine.applyDeferredTypoRepairCandidates(repaired, for: item.pinyin)
            if applied || engine.candidates != previous { nonPendingChanged += 1 }
            if previous.first?.word == item.expected { beforeTop1 += 1; afterTop1 += 1 }
            if previous.prefix(5).contains(where: { $0.word == item.expected }) {
                beforeTop5 += 1; afterTop5 += 1
            }
            continue
        }
        pendingCases += 1
        if previous.prefix(InputEngine.pageSize).contains(where: { $0.word == item.expected }) {
            pendingExpectedBefore += 1
        }
        let queryStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let repaired = workerDictionary.deferredTypoRepairCandidates(for: item.pinyin)
        timings.append(Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - queryStart) / 1_000_000.0)
        if repaired.contains(where: { $0.word == item.expected && $0.typoVariant != nil }) {
            pendingRepairCandidates += 1
        }
        let didChange = engine.applyDeferredTypoRepairCandidates(repaired, for: item.pinyin)
        let after = engine.candidates
        if previous.first?.word == item.expected { beforeTop1 += 1 }
        if after.first?.word == item.expected { afterTop1 += 1 }
        if previous.prefix(5).contains(where: { $0.word == item.expected }) { beforeTop5 += 1 }
        if after.prefix(5).contains(where: { $0.word == item.expected }) { afterTop5 += 1 }
        if after.prefix(InputEngine.pageSize).contains(where: { $0.word == item.expected }) {
            pendingExpectedAfter += 1
        }
        if didChange { changed += 1 }
    }
    let sorted = timings.sorted()
    func percentile(_ p: Double) -> Double {
        guard !sorted.isEmpty else { return 0 }
        let index = max(0, min(sorted.count - 1, Int((p * Double(sorted.count)).rounded(.up)) - 1))
        return sorted[index]
    }
    let total = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1_000_000_000.0
    print(String(format: "deferred typo query (shared dictionary): n=%d p50=%.2fms p95=%.2fms p99=%.2fms max=%.2fms total=%.2fs",
                 timings.count, percentile(0.50), percentile(0.95), percentile(0.99), sorted.last ?? 0, total))
    print("deferred repair dataset: cases=\(cases.count), pending typo cases=\(pendingCases), worker repaired expected=\(pendingRepairCandidates)/\(pendingCases), expected visible first page=\(pendingExpectedBefore)/\(pendingCases) -> \(pendingExpectedAfter)/\(pendingCases), pending candidate list changed=\(changed)/\(pendingCases), non-pending list changed=\(nonPendingChanged)")
    print("deferred repair accuracy (all cases): top1 \(beforeTop1)/\(cases.count) -> \(afterTop1)/\(cases.count), top5 \(beforeTop5)/\(cases.count) -> \(afterTop5)/\(cases.count)")
    let queue = DispatchQueue(label: "pinyin-cli.deferred-repair-coalescing-bench")
    let tokenState = DeferredBenchTokenState()
    let queueDone = DispatchSemaphore(value: 0)
    let latestQuery = cases.last!.pinyin
    let queueStarted = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
    for token in 1...8 {
        tokenState.setLatest(token)
        queue.async {
            guard tokenState.isCurrent(token) else {
                tokenState.recordSkipped()
                return
            }
            _ = workerDictionary.deferredTypoRepairCandidates(for: latestQuery)
        }
    }
    tokenState.setLatest(9)
    queue.async {
        if tokenState.isCurrent(9) { _ = workerDictionary.deferredTypoRepairCandidates(for: latestQuery) }
        queueDone.signal()
    }
    queueDone.wait()
    let queueWaitMs = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - queueStarted) / 1_000_000.0
    print(String(format: "deferred queue coalescing: stale queued=8 skipped=%d latest wait+query=%.2fms (one shared dictionary, serial queue)",
                 tokenState.skipped, queueWaitMs))
    exit(0)
}

if typoEvalSyllables {
    print(dictionary.syllables.sorted().joined(separator: "\n"))
    exit(0)
}

if !typoRobustnessEvalFiles.isEmpty && ProcessInfo.processInfo.environment["PINYIN_TYPO_DETAIL"] == "1" {
    let pauseOnly = ProcessInfo.processInfo.environment["PINYIN_TYPO_PAUSE_ONLY"] == "1"
    let verifyDigits = ProcessInfo.processInfo.environment["PINYIN_TYPO_VERIFY_DIGITS"] == "1"
    func replay(_ raw: String) -> (InputEngine, [Double]) {
        let engine = InputEngine(dictionary: dictionary)
        let times = raw.map { letter in
            let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            _ = engine.handle(letter == "'" ? .separator : .letter(letter))
            return Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e6
        }
        return (engine, times)
    }
    func commit(_ engine: InputEngine, _ command: KeyCommand) -> (String?, Double) {
        let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let output = engine.handle(command)
        let elapsed = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e6
        if case .commit(let text) = output { return (text, elapsed) }
        return (nil, elapsed)
    }
    func fields(_ engine: InputEngine, target: String) -> [String: Any] {
        let words = engine.candidates.map(\.word)
        return ["first": words.first as Any? ?? NSNull(),
                "rank": words.firstIndex(of: target).map { $0 + 1 } ?? 0,
                "digits": engine.pageCandidates.map(\.word),
                "topTypo": engine.candidates.first?.typoVariant != nil]
    }
    func apply(_ repairs: [Candidate], to engine: InputEngine) -> Bool {
        guard let request = engine.deferredTypoRepairRequest() else { return false }
        return engine.applyDeferredTypoRepair(repairs, from: request)
    }
    func digitCommits(_ raw: String, repairs: [Candidate]?, page: Int) -> [Any] {
        (1...InputEngine.pageSize).map { digit in
            let (engine, _) = replay(raw)
            if let repairs { _ = apply(repairs, to: engine) }
            for _ in 0..<page { _ = engine.handle(.nextPage) }
            let (word, _) = commit(engine, .digit(digit))
            return word as Any? ?? NSNull()
        }
    }
    var cleanRanks: [String: [String]] = [:]
    for path in typoRobustnessEvalFiles {
        rejectHoldoutTypoDiagnostics(path)
        guard let input = try? String(contentsOfFile: path, encoding: .utf8) else { fail("expected development TSV") }
        for (index, line) in input.split(whereSeparator: \.isNewline).enumerated() where !line.hasPrefix("#") {
            let cols = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
            guard cols.count >= 4 else { fail("expected typed / target / category / clean columns") }
            let (raw, target, category, clean) = (cols[0], cols[1], cols[2], cols[3])
            let (engine, keys) = replay(raw)
            let last = fields(engine, target: target)
            let literalWords = engine.candidates.map(\.word)
            let pending = engine.hasPendingTypoRepair
            let workerStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let request = engine.deferredTypoRepairRequest()
            let repairs = request?.decode(using: dictionary) ?? []
            let applied = request.map { engine.applyDeferredTypoRepair(repairs, from: $0) } ?? false
            let workerMs = pending ? Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - workerStart) / 1e6 : 0
            let paused = fields(engine, target: target)
            let pausedWords = engine.candidates.map(\.word)
            if pauseOnly {
                // Replicate R3's original first-page-tail merge with no active selection.
                let existing = Set(literalWords)
                let inserted = repairs.filter { !existing.contains($0.word) }.sorted {
                    $0.score != $1.score ? $0.score > $1.score : $0.word < $1.word
                }.map(\.word)
                var legacy = literalWords
                legacy.insert(contentsOf: inserted, at: min(InputEngine.pageSize - 1, legacy.count))
                if cleanRanks[clean] == nil { cleanRanks[clean] = replay(clean).0.candidates.map(\.word) }
                let entry: [String: Any] = ["row": index + 1, "category": category,
                    "eligible": cleanRanks[clean]?.prefix(5).contains(target) == true,
                    "legacyRank": legacy.prefix(120).firstIndex(of: target).map { $0 + 1 } ?? 0,
                    "pauseRank": paused["rank"] ?? 0]
                guard let data = try? JSONSerialization.data(withJSONObject: entry),
                      let text = String(data: data, encoding: .utf8) else { fail("could not serialize pause replay") }
                print(text)
                continue
            }
            // Commit while this engine still owns the live incremental decode cache.
            let (waited, waitedMs) = commit(engine, .space)
            let (immediateEngine, _) = replay(raw)
            let (immediate, immediateMs) = commit(immediateEngine, .space)

            let (selectedEngine, _) = replay(raw)
            let selectedRequest = selectedEngine.deferredTypoRepairRequest()
            if selectedEngine.pageCount > 1 { _ = selectedEngine.handle(.nextPage) }
            else { _ = selectedEngine.handle(.moveRight) }
            let selectedIndex = selectedEngine.highlighted
            let selectedPage = selectedEngine.page
            let selected = selectedEngine.highlightedWord
            if let selectedRequest { _ = selectedEngine.applyDeferredTypoRepair(repairs, from: selectedRequest) }
            let afterSelectedIndex = selectedEngine.highlighted
            let afterSelectedPage = selectedEngine.page
            let afterSelected = selectedEngine.highlightedWord
            let (selectedCommit, _) = commit(selectedEngine, .space)

            let (afterRepairEngine, _) = replay(raw)
            _ = apply(repairs, to: afterRepairEngine)
            if afterRepairEngine.pageCount > 1 { _ = afterRepairEngine.handle(.nextPage) }
            else { _ = afterRepairEngine.handle(.moveRight) }
            let afterRepairSelection = afterRepairEngine.highlightedWord
            let afterRepairSelectionIndex = afterRepairEngine.highlighted
            let afterRepairSelectionPage = afterRepairEngine.page
            let (afterRepairSelectedCommit, _) = commit(afterRepairEngine, .space)

            if cleanRanks[clean] == nil { cleanRanks[clean] = replay(clean).0.candidates.map(\.word) }
            var record: [String: Any] = ["row": index + 1, "raw": raw, "clean": clean, "target": target,
                "category": category, "eligible": cleanRanks[clean]?.prefix(5).contains(target) == true,
                "last": last, "pause": paused, "pending": pending, "applied": applied,
                "keysMs": keys, "workerMs": workerMs, "immediateMs": immediateMs, "waitedMs": waitedMs,
                "immediate": immediate as Any? ?? NSNull(), "waited": waited as Any? ?? NSNull(),
                "selected": selected as Any? ?? NSNull(), "selectedAfter": afterSelected as Any? ?? NSNull(),
                "selectedCommit": selectedCommit as Any? ?? NSNull(), "selectedIndex": selectedIndex,
                "selectedIndexAfter": afterSelectedIndex, "selectedPage": selectedPage,
                "selectedPageAfter": afterSelectedPage,
                "afterRepairSelected": afterRepairSelection as Any? ?? NSNull(),
                "afterRepairSelectedCommit": afterRepairSelectedCommit as Any? ?? NSNull(),
                "afterRepairSelectedIndex": afterRepairSelectionIndex,
                "afterRepairSelectedPage": afterRepairSelectionPage]
            record["waitedDisplayedRank"] = waited.flatMap { pausedWords.firstIndex(of: $0).map { $0 + 1 } } ?? 0

            if verifyDigits {
                let pages = [0, selectedPage]
                record["digitChecks"] = Array(Set(pages)).sorted().map { page in
                    ["page": page, "before": digitCommits(raw, repairs: nil, page: page),
                     "after": digitCommits(raw, repairs: repairs, page: page),
                     "beforeMap": literalWords.dropFirst(page * InputEngine.pageSize).prefix(InputEngine.pageSize).map { $0 },
                     "afterMap": pausedWords.dropFirst(page * InputEngine.pageSize).prefix(InputEngine.pageSize).map { $0 }] as [String: Any]
                }
            }

            if ["missing", "unfinished-one", "unfinished-two", "unfinished", "partial-syllable"].contains(category) {
                var gates: [String] = []
                var decodedPinyin = false
                var decodedTarget = false
                var admittedTarget = false
                var insertionEnabled = false
                var segmentable = false
                let normalizedClean = clean.replacingOccurrences(of: "'", with: "")
                _ = dictionary.query(raw, typoRepairTrace: { stage, spelling, text in
                    if stage == "gate" { gates.append(spelling) }
                    if stage == "insertion-enabled" { insertionEnabled = true }
                    if stage == "segmentable" { segmentable = true }
                    if stage == "decoded-variant", spelling == normalizedClean { decodedPinyin = true }
                    if stage == "decoded-text", text == target { decodedTarget = true }
                    if stage == "admitted", text == target { admittedTarget = true }
                })
                let generated = dictionary.uncappedMissingLetterVariants(for: raw).contains(normalizedClean)
                record["diagnosis"] = ["gates": gates, "segmentable": segmentable, "insertionEnabled": insertionEnabled,
                                       "uncappedGenerated": generated, "decodedPinyin": decodedPinyin,
                                       "decodedTarget": decodedTarget, "admittedTarget": admittedTarget] as [String: Any]
            }
            guard let data = try? JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]),
                  let text = String(data: data, encoding: .utf8) else { fail("could not serialize typo replay") }
            print(text)
        }
    }
    exit(0)
}

if !typoRobustnessEvalFiles.isEmpty {
    struct RobustnessCase {
        let pinyin: String
        let expected: String
        let category: String
        let cleanPinyin: String
    }
    var cases: [RobustnessCase] = []
    for path in typoRobustnessEvalFiles {
        rejectHoldoutTypoDiagnostics(path)
        guard let content = try? String(contentsOfFile: path, encoding: .utf8) else {
            fail("cannot read typo robustness cases: \(path)")
        }
        for rawLine in content.split(whereSeparator: \.isNewline) {
            let line = String(rawLine)
            if line.trimmingCharacters(in: .whitespaces).isEmpty || line.hasPrefix("#") { continue }
            let columns = line.split(separator: "\t", omittingEmptySubsequences: false)
            guard columns.count >= 4 else { fail("\(path): expected pinyin<TAB>expected<TAB>category<TAB>clean-pinyin") }
            cases.append(RobustnessCase(pinyin: String(columns[0]), expected: String(columns[1]),
                                        category: String(columns[2]), cleanPinyin: String(columns[3])))
        }
    }
    guard !cases.isEmpty else { fail("no typo robustness cases found") }

    struct StageCounts {
        var rows = 0
        var eligible = 0
        var top1 = 0
        var top3 = 0
        var top5 = 0
        var page = 0
        var absent = 0
        var committed = 0
        var correctCommits = 0
        var eligibleCommits = 0
        var eligibleCorrectCommits = 0
        var keyTimes: [Double] = []
        var repairTimes: [Double] = []
        var spaceTimes: [Double] = []
    }
    var stages: [String: [String: StageCounts]] = [:]
    func add(_ engine: InputEngine, expected: String, category: String, stage: String,
             keyTimes: [Double], repairTime: Double = 0, eligible: Bool = true,
             committed: String? = nil, spaceTime: Double = 0,
             rankedCandidates: [Candidate]? = nil) {
        var values = stages[category, default: [:]][stage, default: StageCounts()]
        values.rows += 1
        let candidates = rankedCandidates ?? engine.candidates
        let found = candidates.firstIndex { $0.word == expected }
        if eligible { values.eligible += 1 }
        if let found {
            if eligible && found < 1 { values.top1 += 1 }
            if eligible && found < 3 { values.top3 += 1 }
            if eligible && found < 5 { values.top5 += 1 }
            if eligible && found < InputEngine.pageSize { values.page += 1 }
        } else {
            if eligible { values.absent += 1 }
        }
        if let committed {
            values.committed += 1
            if committed == expected { values.correctCommits += 1 }
            if eligible {
                values.eligibleCommits += 1
                if committed == expected { values.eligibleCorrectCommits += 1 }
            }
        }
        values.keyTimes.append(contentsOf: keyTimes)
        if repairTime > 0 { values.repairTimes.append(repairTime) }
        if spaceTime > 0 { values.spaceTimes.append(spaceTime) }
        stages[category, default: [:]][stage] = values
    }
    func replay(_ item: RobustnessCase) -> (InputEngine, [Double]) {
        let engine = InputEngine(dictionary: dictionary)
        var times: [Double] = []
        for ch in item.pinyin {
            let start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            _ = engine.handle(ch == "'" ? .separator : .letter(ch))
            times.append(Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1_000_000.0)
        }
        return (engine, times)
    }
    for item in cases {
        let (cleanEngine, _) = replay(RobustnessCase(pinyin: item.cleanPinyin,
                                                     expected: item.expected,
                                                     category: item.category,
                                                     cleanPinyin: item.cleanPinyin))
        let eligible = cleanEngine.candidates.prefix(5).contains { $0.word == item.expected }
        let (engine, keyTimes) = replay(item)
        add(engine, expected: item.expected, category: item.category, stage: "last-key",
            keyTimes: keyTimes, eligible: eligible)
        let pauseStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        if let request = engine.deferredTypoRepairRequest() {
            _ = engine.applyDeferredTypoRepair(request.decode(using: dictionary), from: request)
        }
        let pauseTime = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - pauseStart) / 1_000_000.0
        add(engine, expected: item.expected, category: item.category, stage: "pause",
            keyTimes: keyTimes, repairTime: pauseTime, eligible: eligible)
        let (spaceRankEngine, _) = replay(item)
        if spaceRankEngine.hasPendingTypoRepair {
            _ = spaceRankEngine.applyDeferredTypoRepair()
        }
        let spaceCandidates = spaceRankEngine.candidates
        let (commitEngine, _) = replay(item)
        let spaceStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let output = commitEngine.handle(.space)
        let spaceTime = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - spaceStart) / 1_000_000.0
        let committed: String? = if case .commit(let text) = output { text } else { nil }
        add(commitEngine, expected: item.expected, category: item.category, stage: "synchronous-repair-rank",
            keyTimes: keyTimes, eligible: eligible, committed: committed, spaceTime: spaceTime,
            rankedCandidates: spaceCandidates)
    }
    for category in stages.keys.sorted() {
        print("typo robustness category: \(category)")
        for stage in ["last-key", "pause", "synchronous-repair-rank"] {
            guard let counts = stages[category]?[stage] else { continue }
            let s = counts.keyTimes.sorted()
            let repair = counts.repairTimes.sorted()
            let space = counts.spaceTimes.sorted()
            let denom = max(1, counts.eligible)
            print(String(format: "  %@ rows=%d eligible=%d eligible-top1=%d eligible-top3=%d eligible-top5=%d eligible-first-page=%d eligible-absent=%d key-ms-p50=%.2f p95=%.2f p99=%.2f max=%.2f repair-p95=%.2f",
                         stage, counts.rows, counts.eligible, counts.top1, counts.top3, counts.top5,
                         counts.page, counts.absent,
                         percentile(s, 0.50), percentile(s, 0.95), percentile(s, 0.99),
                         s.last ?? 0, percentile(repair, 0.95)))
            print(String(format: "    eligible=%d top1=%.1f%% top3=%.1f%% top5=%.1f%% page=%.1f%% absent=%.1f%%",
                         counts.eligible, 100 * Double(counts.top1) / Double(denom),
                         100 * Double(counts.top3) / Double(denom),
                         100 * Double(counts.top5) / Double(denom),
                          100 * Double(counts.page) / Double(denom),
                          100 * Double(counts.absent) / Double(denom)))
            if stage == "synchronous-repair-rank" {
                print(String(format: "    immediate-space rows=%d commits=%d correct=%d eligible-commits=%d eligible-correct=%d ms-p50=%.2f p95=%.2f",
                             counts.rows, counts.committed, counts.correctCommits,
                             counts.eligibleCommits, counts.eligibleCorrectCommits,
                             percentile(space, 0.50), percentile(space, 0.95)))
            }
        }
    }
    exit(0)
}

// MARK: - Multi-hundred-character passage evaluation

struct PassageRow {
    let id: String
    let expected: String
    let pinyin: String
    let clauses: [String]
    let tag: String
}

func isHanCharacter(_ ch: Character) -> Bool {
    guard ch.unicodeScalars.count == 1, let scalar = ch.unicodeScalars.first else { return false }
    return scalar.value >= 0x3400 && scalar.value <= 0x9FFF
}

func hanCharacters(_ text: String) -> String {
    String(text.filter(isHanCharacter))
}

func editDistance(_ a: [Character], _ b: [Character]) -> Int {
    if a.isEmpty { return b.count }
    if b.isEmpty { return a.count }
    var previous = Array(0...b.count)
    var current = [Int](repeating: 0, count: b.count + 1)
    for i in 1...a.count {
        current[0] = i
        for j in 1...b.count {
            let cost = a[i - 1] == b[j - 1] ? 0 : 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
        }
        swap(&previous, &current)
    }
    return previous[b.count]
}

func loadPassages(_ path: String) -> [PassageRow] {
    guard let content = try? String(contentsOfFile: path, encoding: .utf8) else {
        fail("cannot read passage file: \(path)")
    }
    var rows: [PassageRow] = []
    for rawLine in content.split(whereSeparator: { $0 == "\n" || $0 == "\r" }) {
        let line = String(rawLine)
        if line.isEmpty || line.hasPrefix("#") { continue }
        let cols = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
        guard cols.count >= 6 else { fail("\(path): expected 6 columns (id, expected, pinyin, clauses, han_count, tag)") }
        let clauses = cols[3].split(separator: "|").map(String.init)
        let pinyin = cols[2]
        guard clauses.joined() == pinyin else { fail("\(path): \(cols[0]) clause pinyin does not join to continuous pinyin") }
        rows.append(PassageRow(id: cols[0], expected: cols[1], pinyin: pinyin, clauses: clauses, tag: cols[5]))
    }
    guard !rows.isEmpty else { fail("no passages found in \(path)") }
    return rows
}

@discardableResult
func reportTiming(_ label: String, _ values: [Double]) -> Double {
    let s = values.sorted()
    let m = values.isEmpty ? 0 : values.reduce(0, +) / Double(values.count)
    print(String(format: "  %@ n=%d p50=%.2fms p90=%.2fms p95=%.2fms p99=%.2fms max=%.2fms mean=%.2fms",
                 label.padding(toLength: 26, withPad: " ", startingAt: 0), values.count,
                 percentile(s, 0.50), percentile(s, 0.90), percentile(s, 0.95),
                 percentile(s, 0.99), s.last ?? 0, m))
    return m
}

func runPassageEval(_ path: String) -> Never {
    setbuf(stdout, nil)
    let env = ProcessInfo.processInfo.environment
    let limit = Int(env["PINYIN_PASSAGE_LIMIT"] ?? "") ?? Int.max
    let skipContinuous = env["PINYIN_PASSAGE_SKIP_CONTINUOUS"] == "1"
    let skipClause = env["PINYIN_PASSAGE_SKIP_CLAUSE"] == "1"
    let passages = Array(loadPassages(path).prefix(max(1, limit)))

    print("passage eval: \(path) (\(passages.count) passage\(passages.count == 1 ? "" : "s"); natural clause typing + continuous stress test)")
    var totalHan = 0
    var clauseEdits = 0
    var clauseExact = 0
    var clauseCount = 0
    var clauseTop5 = 0
    var clauseKeystrokes: [Double] = []
    var clauseCommit: [Double] = []
    var clauseCandidates: [Int] = []

    for row in passages {
        let expectedChars = Array(row.expected)
        var tokens: [(isHan: Bool, text: String)] = []
        var idx = 0
        while idx < expectedChars.count {
            let han = isHanCharacter(expectedChars[idx])
            var j = idx + 1
            while j < expectedChars.count, isHanCharacter(expectedChars[j]) == han { j += 1 }
            tokens.append((han, String(expectedChars[idx..<j])))
            idx = j
        }
        let clauseTokens = tokens.filter(\.isHan)
        guard clauseTokens.count == row.clauses.count else {
            fail("\(row.id): \(clauseTokens.count) Han runs but \(row.clauses.count) pinyin clauses")
        }

        // Natural mode: type each clause, press Space to commit the top candidate, apply punctuation,
        // and break the sentence-local context at punctuation exactly like InputController does
        // (the document topic cache survives across clauses).
        let engine = InputEngine(dictionary: dictionary)
        var output = ""
        var clauseIndex = 0
        var passageKeystrokes: [Double] = []
        var passageFoundTop5 = 0
        var passageExact = 0
        var passageClauses = 0
        if !skipClause {
        for token in tokens {
            if token.isHan {
                let pinyin = row.clauses[clauseIndex]
                clauseIndex += 1
                for ch in pinyin {
                    let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                    _ = engine.handle(.letter(ch))
                    let ms = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started) / 1_000_000.0
                    passageKeystrokes.append(ms)
                    clauseKeystrokes.append(ms)
                }
                clauseCandidates.append(engine.candidates.count)
                let expectedClause = token.text
                let topWords = engine.candidates.prefix(5).map(\.word)
                clauseCount += 1
                passageClauses += 1
                clauseEdits += editDistance(Array(engine.candidates.first?.word ?? ""), Array(expectedClause))
                if engine.candidates.first?.word == expectedClause { clauseExact += 1; passageExact += 1 }
                if topWords.contains(expectedClause) { clauseTop5 += 1; passageFoundTop5 += 1 }
                if env["PINYIN_PASSAGE_SHOW_FAILURES"] == "1", engine.candidates.first?.word != expectedClause {
                    print("    miss \(row.id)#\(clauseIndex): got=\(engine.candidates.first?.word ?? "") expected=\(expectedClause)")
                }
                let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                let result = engine.handle(.space)
                let ms = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started) / 1_000_000.0
                clauseCommit.append(ms)
                if case .commit(let word) = result { output += word }
            } else {
                engine.breakSentenceContext()
                output += token.text
            }
        }
        }
        if skipClause {
            print("  \(row.id) [\(row.tag)] \(hanCharacters(row.expected).count) Han chars (clause mode skipped)")
            totalHan += hanCharacters(row.expected).count
            continue
        }
        let chars = Array(hanCharacters(row.expected))
        let outChars = Array(hanCharacters(output))
        let edits = editDistance(chars, outChars)
        let acc = chars.isEmpty ? 0 : 100.0 * Double(max(0, chars.count - edits)) / Double(chars.count)
        let passageK = passageKeystrokes.sorted()
        print(String(format: "  %@ [%@] %d Han chars, clauses=%d exact=%d/%d top5=%d/%d, char-acc=%.2f%% (edit=%d), keystrokes=%d p95=%.1fms max=%.1fms",
                     row.id, row.tag, chars.count, passageClauses, passageExact, passageClauses, passageFoundTop5, passageClauses,
                     acc, edits, passageKeystrokes.count,
                     percentile(passageK, 0.95), passageK.last ?? 0))
        totalHan += chars.count
    }
    print("  clause mode summary: \(clauseCount) clauses / \(totalHan) Han chars")
    print(String(format: "    clause top-1 exact %d/%d, top-5 exact %d/%d, character accuracy %.2f%% (edit distance %d/%d)",
                 clauseExact, clauseCount, clauseTop5, clauseCount,
                 100.0 * Double(max(0, totalHan - clauseEdits)) / Double(max(1, totalHan)), clauseEdits, totalHan))
    reportTiming("clause keystrokes", clauseKeystrokes)
    reportTiming("clause Space commit", clauseCommit)
    let candSorted = clauseCandidates.sorted()
    let candP50 = percentile(candSorted.map(Double.init), 0.5)
    print(String(format: "    candidates per clause: min=%d p50=%.0f max=%d", candSorted.first ?? 0, candP50, candSorted.last ?? 0))

    if skipContinuous { exit(0) }

    var continuousEdits = 0
    var continuousTop5Edits = 0
    var continuousExact = 0
    var continuousKeystrokes: [Double] = []
    var continuousBuckets: [String: [Double]] = [:]
    for row in passages {
        let engine = InputEngine(dictionary: dictionary)
        let startedAll = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        var lastMs = 0.0
        for (letterIndex, ch) in row.pinyin.enumerated() {
            let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            _ = engine.handle(.letter(ch))
            lastMs = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started) / 1_000_000.0
            continuousKeystrokes.append(lastMs)
            let bucket: String
            switch letterIndex + 1 {
            case ...49: bucket = "1-49"
            case 50...99: bucket = "50-99"
            case 100...199: bucket = "100-199"
            case 200...399: bucket = "200-399"
            default: bucket = "400+"
            }
            continuousBuckets[bucket, default: []].append(lastMs)
        }
        let totalMs = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - startedAll) / 1_000_000.0
        let expected = Array(hanCharacters(row.expected))
        let top = Array(engine.candidates.first?.word ?? "")
        let edits = editDistance(expected, top)
        var bestTop5 = edits
        for candidate in engine.candidates.prefix(5).dropFirst() {
            bestTop5 = min(bestTop5, editDistance(expected, Array(candidate.word)))
        }
        if top == expected { continuousExact += 1 }
        continuousEdits += edits
        continuousTop5Edits += bestTop5
        let acc = 100.0 * Double(max(0, expected.count - edits)) / Double(max(1, expected.count))
        print(String(format: "  %@ [continuous] %d Han chars, %d letters, candidates=%d, char-acc=%.2f%% (edit=%d), top5-best-edit=%d, total=%.1fs, last-key=%.1fms",
                     row.id, expected.count, row.pinyin.count, engine.candidates.count, acc, edits, bestTop5, totalMs / 1000.0, lastMs))
    }
    reportTiming("continuous keystrokes", continuousKeystrokes)
    for bucket in ["1-49", "50-99", "100-199", "200-399", "400+"] {
        if let values = continuousBuckets[bucket], !values.isEmpty {
            reportTiming("  len \(bucket)", values)
        }
    }
    print(String(format: "  continuous summary: exact passages %d/%d, top-1 char accuracy %.2f%% (edit %d/%d), best-of-top5 char accuracy %.2f%% (edit %d/%d)",
                 continuousExact, passages.count,
                 100.0 * Double(max(0, totalHan - continuousEdits)) / Double(max(1, totalHan)), continuousEdits, totalHan,
                 100.0 * Double(max(0, totalHan - continuousTop5Edits)) / Double(max(1, totalHan)), continuousTop5Edits, totalHan))
    exit(0)
}

if let passageEvalPath { runPassageEval(passageEvalPath) }

if !queries.isEmpty {
    let contextEngine: InputEngine? = queryContext.map { text in
        let engine = InputEngine(dictionary: dictionary)
        engine.updateContext(before: text)
        return engine
    }
    for q in queries {
        let shown = Pinyin.displayForm(q, syllables: dictionary.syllables) ?? q
        let candidates: [Candidate]
        if let contextEngine {
            contextEngine.reset()
            for ch in q {
                _ = contextEngine.handle(ch == "'" ? .separator : .letter(ch))
            }
            candidates = contextEngine.candidates
        } else {
            candidates = dictionary.query(q)
        }
        let top = candidates
        if showScores {
            let list = top.map { String(format: "%@(%.1f%@)", $0.word, $0.score, $0.isSentence ? "S" : "") }.joined(separator: " ")
            print("\(q) [\(shown)] -> \(list)")
        } else {
            let list = top.map(\.word).joined(separator: " ")
            print("\(q) [\(shown)] -> \(list)")
        }
    }
    exit(0)
}

// MARK: - Interactive mode

let engine = InputEngine(dictionary: dictionary)

func restoreTerminal(_ original: inout termios) {
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &original)
}

func readByte() -> UInt8? {
    var byte: UInt8 = 0
    let n = read(STDIN_FILENO, &byte, 1)
    return n == 1 ? byte : nil
}

func pendingInput(milliseconds: Int32) -> Bool {
    var fds = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
    return poll(&fds, 1, milliseconds) > 0
}

func render() {
    if !engine.isComposing {
        fputs("\r\u{1B}[K", stdout)
        fflush(stdout)
        return
    }
    var line = "预编辑: \(engine.markedText)"
    if engine.candidates.isEmpty {
        line += "   (无候选)"
    } else {
        line += "   页 \(engine.page + 1)/\(engine.pageCount):"
        for (idx, c) in engine.pageCandidates.enumerated() {
            let mark = idx == engine.highlightedInPage ? "▶" : " "
            line += " \(mark)\(idx + 1).\(c.word)"
        }
    }
    fputs("\r\u{1B}[K" + line, stdout)
    fflush(stdout)
}

func finishLine(_ text: String) {
    fputs("\r\u{1B}[K上屏: \(text)\n", stdout)
    fflush(stdout)
}

print("拼音输入法引擎演排（Ctrl-C 退出；a-z 输入，空格/回车/数字选词，' 分隔，- / = 翻页，← → 移高亮，Esc 取消）")
render()

var original = termios()
if tcgetattr(STDIN_FILENO, &original) != 0 { fail("stdin is not a terminal") }
var rawMode = original
rawMode.c_lflag &= ~tcflag_t(ICANON | ECHO | ISIG)
withUnsafeMutablePointer(to: &rawMode.c_cc) { ptr in
    ptr.withMemoryRebound(to: cc_t.self, capacity: Int(NCCS)) { cc in
        cc[Int(VMIN)] = 1
        cc[Int(VTIME)] = 0
    }
}
tcsetattr(STDIN_FILENO, TCSAFLUSH, &rawMode)
defer { restoreTerminal(&original) }

func process(_ command: KeyCommand, label: String) {
    let output = engine.handle(command)
    switch output {
    case .consumed:
        render()
    case .commit(let word):
        finishLine(word)
    case .commitThenPassThrough(let word):
        finishLine("\(word)（然后 \(label) 原样交给 App）")
    case .passThrough:
        fputs("\r\u{1B}[K[交给 App] \(label)\n", stdout)
        fflush(stdout)
        render()
    }
}

loop: while true {
    guard let byte = readByte() else { break }
    switch byte {
    case 0x03, 0x04: // Ctrl-C / Ctrl-D
        break loop
    case 0x7F, 0x08:
        process(.backspace, label: "Backspace")
    case 0x20:
        process(.space, label: "Space")
    case 0x0D, 0x0A:
        process(.enter, label: "Enter")
    case 0x27:
        process(.separator, label: "'")
    case UInt8(ascii: "-"):
        process(.previousPage, label: "-")
    case UInt8(ascii: "="):
        process(.nextPage, label: "=")
    case 0x31...0x39:
        let n = Int(byte - 0x30)
        process(.digit(n), label: "\(n)")
    case 0x1B:
        // Escape or an arrow-key escape sequence.
        if pendingInput(milliseconds: 30) {
            let second = readByte()
            if second == UInt8(ascii: "["), let third = readByte() {
                switch third {
                case UInt8(ascii: "A"): process(.previousPage, label: "↑")
                case UInt8(ascii: "B"): process(.nextPage, label: "↓")
                case UInt8(ascii: "C"): process(.moveRight, label: "→")
                case UInt8(ascii: "D"): process(.moveLeft, label: "←")
                default: break
                }
            }
        } else {
            process(.escape, label: "Esc")
        }
    case UInt8(ascii: "a")...UInt8(ascii: "z"):
        process(.letter(Character(UnicodeScalar(byte))), label: String(UnicodeScalar(byte)))
    case UInt8(ascii: "A")...UInt8(ascii: "Z"):
        process(.letter(Character(UnicodeScalar(byte + 32))), label: String(UnicodeScalar(byte)))
    default:
        if byte >= 0x21 && byte <= 0x7E {
            process(.other, label: String(UnicodeScalar(byte)))
        }
    }
}

print("\nbye")
