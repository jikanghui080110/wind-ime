import Foundation

/// Segmentation helpers for toneless pinyin strings.
public enum Pinyin {
    /// Splits `raw` into syllables using `syllables`, preferring the fewest
    /// syllables and, among those, the longest syllable first.
    /// Returns nil when some part cannot be fully segmented.
    public static func segment(_ raw: String, syllables: Set<String>) -> [String]? {
        var result: [String] = []
        for part in raw.split(separator: "'", omittingEmptySubsequences: false) {
            if part.isEmpty { continue }
            guard let seg = segmentPart(String(part), syllables: syllables) else { return nil }
            result.append(contentsOf: seg)
        }
        return result
    }

    private static func segmentPart(_ part: String, syllables: Set<String>) -> [String]? {
        let chars = Array(part)
        let n = chars.count
        guard n > 0 else { return [] }
        let maxLen = min(6, n)
        // best[i] = segmentation of chars[i...], or nil if impossible.
        var best = [[String]?](repeating: nil, count: n + 1)
        var reachable = [Bool](repeating: false, count: n + 1)
        best[n] = []
        reachable[n] = true
        var i = n - 1
        while i >= 0 {
            var chosen: [String]? = nil
            // Prefer longer syllables first; `reachable` lets us backtrack out of dead ends.
            for len in stride(from: min(maxLen, n - i), through: 1, by: -1) {
                let piece = String(chars[i..<(i + len)])
                if syllables.contains(piece), reachable[i + len], let tail = best[i + len] {
                    chosen = [piece] + tail
                    break
                }
            }
            best[i] = chosen
            reachable[i] = chosen != nil
            i -= 1
        }
        return best[0]
    }

    /// Display form of the composition, e.g. "nihao" -> "ni'hao", "xi'an" -> "xi'an".
    /// Returns nil if the input is not fully segmentable.
    public static func displayForm(_ raw: String, syllables: Set<String>) -> String? {
        if raw.contains("'") {
            // Keep user-provided separators; only annotate the parts that are not separated.
            var pieces: [String] = []
            for part in raw.split(separator: "'", omittingEmptySubsequences: false) {
                if part.isEmpty { continue }
                if let seg = segmentPart(String(part), syllables: syllables) {
                    pieces.append(seg.joined(separator: "'"))
                } else {
                    pieces.append(String(part))
                }
            }
            return pieces.joined(separator: "'")
        }
        guard let seg = segmentPart(raw, syllables: syllables) else { return nil }
        return seg.joined(separator: "'")
    }
}
