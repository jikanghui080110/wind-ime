import Foundation

/// Character trigram model trained offline from the same corpora as the bigram model
/// (see Tools/build_tri_lm.py). Stores raw counts per (previous-previous, previous) context so
/// the decoder can interpolate on the fly with the bigram distribution:
///
///     P_tri(c | a, b) = (count(a, b, c) + alpha * P_bigram(c | b)) / (N(a, b) + alpha)
///
/// An unseen (a, b) context simply falls back to the bigram score with no extra penalty.
public struct TrigramModel {
    public static let magic: [UInt8] = Array("PYT1".utf8)

    /// Sorted context keys, parallel total counts and follower slices.
    private let contextKeys: [UInt32]
    private let contextTotals: [Float]
    private let contextKeptTotals: [Float]
    private let contextTypeCounts: [Float]
    private let contextStarts: [Int32]
    private let contextCounts: [Int32]
    private let contextIndexByKey: [UInt32: Int32]
    /// Flat follower arrays: next character (Unicode scalar) and raw weighted count.
    private let nextChars: [UInt16]
    private let counts: [UInt32]

    public struct Error: Swift.Error {}

    private struct Reader {
        let bytes: [UInt8]
        var pos = 0
        mutating func take(_ count: Int) throws -> ArraySlice<UInt8> {
            guard count >= 0, pos + count <= bytes.count else { throw Error() }
            defer { pos += count }
            return bytes[pos..<(pos + count)]
        }
        mutating func u16() throws -> UInt16 {
            let b = try take(2)
            let i = b.startIndex
            return UInt16(b[i]) | (UInt16(b[i + 1]) << 8)
        }
        mutating func u32() throws -> UInt32 {
            let b = try take(4)
            let i = b.startIndex
            return UInt32(b[i]) | (UInt32(b[i + 1]) << 8)
                | (UInt32(b[i + 2]) << 16) | (UInt32(b[i + 3]) << 24)
        }
    }

    public init(contentsOf url: URL) throws {
        try self.init(data: try Data(contentsOf: url))
    }

    public init(data: Data) throws {
        var reader = Reader(bytes: [UInt8](data))
        guard Array(try reader.take(4)) == TrigramModel.magic else { throw Error() }
        let contextCount = Int(try reader.u32())
        var keys = [UInt32]()
        var totals = [Float]()
        var keptTotals = [Float]()
        var typeCounts = [Float]()
        var starts = [Int32]()
        var lens = [Int32]()
        var flatChars = [UInt16]()
        var flatCounts = [UInt32]()
        keys.reserveCapacity(contextCount)
        totals.reserveCapacity(contextCount)
        keptTotals.reserveCapacity(contextCount)
        typeCounts.reserveCapacity(contextCount)
        starts.reserveCapacity(contextCount)
        lens.reserveCapacity(contextCount)
        // Reserve once from the remaining file size instead of re-reserving per context.
        let remaining = max(0, reader.bytes.count - reader.pos)
        let estimate = min(remaining / 6 + 1, 8_000_000)
        flatChars.reserveCapacity(estimate)
        flatCounts.reserveCapacity(estimate)
        for _ in 0..<contextCount {
            let key = try reader.u32()
            let total = try reader.u32()
            let followerCount = Int(try reader.u32())
            let start = flatChars.count
            var kept = 0.0
            for _ in 0..<followerCount {
                flatChars.append(try reader.u16())
                let c = try reader.u32()
                flatCounts.append(c)
                kept += Double(c)
            }
            keys.append(key)
            totals.append(Float(total))
            keptTotals.append(Float(kept))
            typeCounts.append(Float(followerCount))
            starts.append(Int32(start))
            lens.append(Int32(followerCount))
        }
        self.contextKeys = keys
        self.contextTotals = totals
        self.contextKeptTotals = keptTotals
        self.contextTypeCounts = typeCounts
        self.contextStarts = starts
        self.contextCounts = lens
        var indexMap = [UInt32: Int32]()
        indexMap.reserveCapacity(keys.count)
        for (i, key) in keys.enumerated() { indexMap[key] = Int32(i) }
        self.contextIndexByKey = indexMap
        self.nextChars = flatChars
        self.counts = flatCounts
    }

    public var contextCount: Int { contextKeys.count }
    public var trigramCount: Int { nextChars.count }

    /// Natural log of the interpolated trigram probability P(next | a, b), falling back to the
    /// bigram model when the (a, b) context was not observed.
    ///
    /// Uses absolute discounting over the stored followers and backs off the discounted mass
    /// (plus any pruned-count mass) to P_bigram(c | b). This avoids the bias of additive
    /// smoothing when a context has many pruned low-count followers.
    public func score(next: UInt32, afterSecondLast a: UInt32, afterLast b: UInt32,
                      bigram: CharBigramModel, discount: Float) -> Float {
        let biLog = bigram.score(next: next, after: b)
        guard a <= 0xFFFF, b <= 0xFFFF, !contextKeys.isEmpty else { return biLog }
        let key = (a << 16) | b
        guard let foundIndex = contextIndexByKey[key] else { return biLog }
        let found = Int(foundIndex)
        var count: UInt32 = 0
        let start = Int(contextStarts[found])
        let len = Int(contextCounts[found])
        var fLo = start
        var fHi = start + len - 1
        let key16 = UInt16(next)
        if next <= 0xFFFF {
            while fLo <= fHi {
                let mid = (fLo + fHi) / 2
                let value = nextChars[mid]
                if value < key16 {
                    fLo = mid + 1
                } else if value > key16 {
                    fHi = mid - 1
                } else {
                    count = counts[mid]
                    break
                }
            }
        }
        let total = max(contextTotals[found], 1.0)
        let keptTotal = contextKeptTotals[found]
        let types = contextTypeCounts[found]
        let unseenMass = max(0.0, Double(total) - Double(keptTotal))
        let backoffMass = unseenMass + Double(discount) * Double(types)
        let lambda = Float(min(1.0, max(0.0, backoffMass / Double(total))))
        let biProb = exp(biLog)
        let discounted = max(Float(count) - discount, 0.0) / total
        let p = discounted + lambda * biProb
        return log(max(p, 1e-12))
    }
}
