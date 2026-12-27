import Foundation

extension PinyinDictionary {
    /// Tests whether the target can be assembled from exact full-pinyin dictionary
    /// edges. The second result also applies the production decoder's span length
    /// and per-reading limits. Neither result promises survival of beam pruning.
    /// Typo and fuzzy paths are deliberately outside this exact-reading diagnostic.
    public func exactSentenceCoverage(_ raw: String, target: String) -> (lexicon: Bool, admitted: Bool) {
        var letters: [Character] = []
        var boundaries = Set<Int>()
        for ch in Self.normalizedQuery(raw) {
            if ch == "'" {
                boundaries.insert(letters.count)
            } else {
                letters.append(ch)
            }
        }
        let text = Array(target)
        guard !letters.isEmpty, !text.isEmpty else { return (false, false) }
        var reachable = [Set<Int>](repeating: [], count: letters.count + 1)
        var admitted = reachable
        reachable[0].insert(0)
        admitted[0].insert(0)
        for start in letters.indices where !reachable[start].isEmpty {
            for end in (start + 1)...letters.count {
                let key = String(letters[start..<end])
                let needed = boundaries.filter { $0 > start && $0 < end }.map { $0 - start }
                let all = bestEntryIndices(forPlainKey: key, alignedBoundaries: needed, limit: Int.max)
                if all.isEmpty { continue }
                let limit = sentencePlainLimit(for: key, letters: letters.count)
                for (rank, index) in all.enumerated() {
                    let word = Array(entry(at: index).word)
                    for position in reachable[start] {
                        let next = position + word.count
                        guard next <= text.count, text[position..<next].elementsEqual(word) else { continue }
                        reachable[end].insert(next)
                        if end - start <= Self.sentenceMaxKeyLength, letters.count <= Self.sentenceMaxLetters,
                           rank < limit, admitted[start].contains(position) {
                            admitted[end].insert(next)
                        }
                    }
                }
            }
        }
        return (reachable[letters.count].contains(text.count), admitted[letters.count].contains(text.count))
    }
}
