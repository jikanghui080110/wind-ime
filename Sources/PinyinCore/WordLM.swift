import Foundation

/// Word-level bigram language model trained offline from the same open corpora as the
/// character model (see Tools/build_word_lm.py). Stores natural-log conditional probabilities
/// P(word | previous word) plus word unigram log-probabilities, read from a compact "PYW1" file.
public struct WordBigramModel {
    public static let magic: [UInt8] = Array("PYW1".utf8)
    private static let backoffPenalty: Float = -2.302585 // ln(0.1)
    private static let unknownFloor: Float = -13.81551 // ln(1e-6)

    private let wordIds: [String: UInt32]
    private let unigrams: [Float]
    private let wordLengths: [UInt8]
    private let wordTexts: [String]
    /// context word id -> slice of `followerIds` / `followerLogs` sorted by follower id
    private let contextSlices: [UInt32: (start: Int, count: Int)]
    private let followerIds: [UInt32]
    private let followerLogs: [Float]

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
            return UInt16(b[b.startIndex]) | (UInt16(b[b.startIndex + 1]) << 8)
        }
        mutating func u32() throws -> UInt32 {
            let b = try take(4)
            let i = b.startIndex
            return UInt32(b[i]) | (UInt32(b[i + 1]) << 8) | (UInt32(b[i + 2]) << 16) | (UInt32(b[i + 3]) << 24)
        }
        mutating func f32() throws -> Float {
            Float(bitPattern: try u32())
        }
    }

    public init(contentsOf url: URL) throws {
        try self.init(data: try Data(contentsOf: url))
    }

    public init(data: Data) throws {
        var reader = Reader(bytes: [UInt8](data))
        let start = try reader.take(4)
        guard Array(start) == WordBigramModel.magic else { throw Error() }

        let vocabCount = Int(try reader.u32())
        var ids: [String: UInt32] = [:]
        ids.reserveCapacity(vocabCount)
        var unigrams = [Float]()
        unigrams.reserveCapacity(vocabCount)
        var lengths = [UInt8]()
        lengths.reserveCapacity(vocabCount)
        var texts = [String]()
        texts.reserveCapacity(vocabCount)
        for id in 0..<vocabCount {
            let length = Int(try reader.u16())
            let slice = try reader.take(length)
            let word = String(decoding: slice, as: UTF8.self)
            let logUni = try reader.f32()
            ids[word] = UInt32(id)
            unigrams.append(logUni)
            lengths.append(UInt8(min(255, word.unicodeScalars.count)))
            texts.append(word)
        }

        let contextCount = Int(try reader.u32())
        var slices: [UInt32: (start: Int, count: Int)] = [:]
        slices.reserveCapacity(contextCount)
        // One upfront reservation from the remaining file size; calling reserveCapacity with
        // an increasing offset for every context made the flat arrays reallocate repeatedly
        // and blew startup peak memory from ~70 MB to >400 MB.
        let remaining = max(0, reader.bytes.count - reader.pos)
        let estimate = min(remaining / 8 + 1, 16_000_000)
        var flatIds: [UInt32] = []
        var flatLogs: [Float] = []
        flatIds.reserveCapacity(estimate)
        flatLogs.reserveCapacity(estimate)
        for _ in 0..<contextCount {
            let context = try reader.u32()
            let followerCount = Int(try reader.u32())
            let offset = flatIds.count
            for _ in 0..<followerCount {
                flatIds.append(try reader.u32())
                flatLogs.append(try reader.f32())
            }
            slices[context] = (offset, followerCount)
        }
        self.wordIds = ids
        self.unigrams = unigrams
        self.wordLengths = lengths
        self.wordTexts = texts
        self.contextSlices = slices
        self.followerIds = flatIds
        self.followerLogs = flatLogs
    }

    public var wordCount: Int { unigrams.count }
    public var contextCount: Int { contextSlices.count }
    public var bigramCount: Int { followerIds.count }

    /// Model id of `word`, or -1 when the word never occurs in the training corpora.
    public func wordId(_ word: String) -> Int32 {
        wordIds[word].map { Int32($0) } ?? -1
    }

    /// Number of Unicode scalars in the training word with this model id (0 if unknown).
    public func wordScalarCount(_ id: Int32) -> Int {
        guard id >= 0, Int(id) < wordLengths.count else { return 0 }
        return Int(wordLengths[Int(id)])
    }

    /// Text of the training word with this model id (empty if unknown).
    public func wordText(_ id: Int32) -> String {
        guard id >= 0, Int(id) < wordTexts.count else { return "" }
        return wordTexts[Int(id)]
    }

    /// Natural log of P(next | after). `next` < 0 (unknown word) gets the unknown floor;
    /// `after` < 0 means start of sentence and returns the word unigram probability.
    public func score(next: Int32, after context: Int32) -> Float {
        guard next >= 0, Int(next) < unigrams.count else { return WordBigramModel.unknownFloor }
        let nextIndex = Int(next)
        guard context >= 0 else { return unigrams[nextIndex] }
        if let value = observed(next: nextIndex, after: context) { return value }
        return unigrams[nextIndex] + WordBigramModel.backoffPenalty
    }

    /// PMI lift ln(P(next | after) / P(next)) for a bigram that was actually seen in the
    /// training corpora, or nil when it was not. Unseen pairs stay neutral (score 0): a valid
    /// but unattested pair (想, 喝水) must not be punished just because the corpus tokenised it
    /// differently, and frequent single-character sequences (和, 水) must not be rewarded.
    public func lift(next: Int32, after context: Int32) -> Float? {
        guard next >= 0, context >= 0, Int(next) < unigrams.count else { return nil }
        guard let value = observed(next: Int(next), after: context) else { return nil }
        return value - unigrams[Int(next)]
    }

    private func observed(next nextIndex: Int, after context: Int32) -> Float? {
        guard let slice = contextSlices[UInt32(context)] else { return nil }
        var lo = slice.start
        var hi = slice.start + slice.count - 1
        let key = UInt32(nextIndex)
        while lo <= hi {
            let mid = (lo + hi) / 2
            let value = followerIds[mid]
            if value < key {
                lo = mid + 1
            } else if value > key {
                hi = mid - 1
            } else {
                return followerLogs[mid]
            }
        }
        return nil
    }
}

/// Static word embeddings trained offline with skip-gram negative sampling
/// (Tools/train_word_embeddings.py -> Resources/emb.bin, magic "EMB1").
/// Vectors are L2-normalised and int8-quantized; rows are looked up by word-bigram model id.
public struct WordEmbeddingModel {
    public static let magic: [UInt8] = Array("EMB1".utf8)

    public let dim: Int
    private let rowForWordId: [Int32]
    private let vectors: [Float]  // flat rows, already L2-normalised

    public struct Error: Swift.Error {}

    private struct Reader {
        let bytes: [UInt8]
        var pos = 0
        mutating func take(_ count: Int) throws -> ArraySlice<UInt8> {
            guard count >= 0, pos + count <= bytes.count else { throw Error() }
            defer { pos += count }
            return bytes[pos..<(pos + count)]
        }
        mutating func u32() throws -> UInt32 {
            let b = try take(4)
            let i = b.startIndex
            return UInt32(b[i]) | (UInt32(b[i + 1]) << 8) | (UInt32(b[i + 2]) << 16) | (UInt32(b[i + 3]) << 24)
        }
        mutating func f32() throws -> Float {
            Float(bitPattern: try u32())
        }
    }

    public init(contentsOf url: URL) throws {
        try self.init(data: try Data(contentsOf: url))
    }

    public init(data: Data) throws {
        var reader = Reader(bytes: [UInt8](data))
        guard Array(try reader.take(4)) == WordEmbeddingModel.magic else { throw Error() }
        let count = Int(try reader.u32())
        let dim = Int(try reader.u32())
        guard dim > 0, dim <= 512 else { throw Error() }
        var maxWordId: Int32 = -1
        var entries: [(id: Int32, row: Int)] = []
        entries.reserveCapacity(count)
        var flat: [Float] = []
        flat.reserveCapacity(count * dim)
        for row in 0..<count {
            let wordId = Int32(bitPattern: try reader.u32())
            let scale = try reader.f32()
            let slice = try reader.take(dim)
            let base = slice.startIndex
            for i in 0..<dim {
                flat.append(Float(Int8(bitPattern: slice[base + i])) * scale)
            }
            entries.append((wordId, row))
            if wordId > maxWordId { maxWordId = wordId }
        }
        var map = [Int32](repeating: -1, count: Int(max(maxWordId, 0)) + 1)
        for entry in entries where entry.id >= 0 {
            map[Int(entry.id)] = Int32(entry.row)
        }
        self.dim = dim
        self.rowForWordId = map
        self.vectors = flat
    }

    public var vectorCount: Int { dim > 0 ? vectors.count / dim : 0 }

    public func row(forWordId wordId: Int32) -> Int32 {
        guard wordId >= 0, Int(wordId) < rowForWordId.count else { return -1 }
        return rowForWordId[Int(wordId)]
    }

    /// Cosine similarity (dot product of unit vectors) between two rows, or 0 if missing.
    public func similarity(rowA: Int32, rowB: Int32) -> Float {
        guard rowA >= 0, rowB >= 0 else { return 0 }
        let a = Int(rowA) * dim
        let b = Int(rowB) * dim
        guard a >= 0, b >= 0, a + dim <= vectors.count, b + dim <= vectors.count else { return 0 }
        var sum: Float = 0
        for i in 0..<dim {
            sum += vectors[a + i] * vectors[b + i]
        }
        return sum
    }
}

/// Word-level trigram lift model trained offline from the same corpora as the word bigram
/// model (see Tools/build_word_tri.py). For each seen triple (prevPrev, prev, next) it stores
/// the extra log-lift over the smoothed word bigram probability; unseen trigrams return nil so
/// they stay neutral, matching `WordBigramModel.lift`.
public struct WordTrigramModel {
    public static let magic: [UInt8] = Array("PYW2".utf8)

    private let contextKeys: [UInt64]
    private let contextStarts: [Int32]
    private let contextCounts: [Int32]
    private let followerIds: [UInt32]
    private let followerLifts: [Float]

    public struct Error: Swift.Error {}

    private struct Reader {
        let bytes: [UInt8]
        var pos = 0
        mutating func take(_ count: Int) throws -> ArraySlice<UInt8> {
            guard count >= 0, pos + count <= bytes.count else { throw Error() }
            defer { pos += count }
            return bytes[pos..<(pos + count)]
        }
        mutating func u32() throws -> UInt32 {
            let b = try take(4)
            let i = b.startIndex
            return UInt32(b[i]) | (UInt32(b[i + 1]) << 8) | (UInt32(b[i + 2]) << 16) | (UInt32(b[i + 3]) << 24)
        }
        mutating func f32() throws -> Float {
            Float(bitPattern: try u32())
        }
    }

    public init(contentsOf url: URL) throws {
        try self.init(data: try Data(contentsOf: url))
    }

    public init(data: Data) throws {
        var reader = Reader(bytes: [UInt8](data))
        guard Array(try reader.take(4)) == WordTrigramModel.magic else { throw Error() }
        let contextCount = Int(try reader.u32())
        let remaining = max(0, reader.bytes.count - reader.pos)
        let estimate = min(remaining / 8 + 1, 8_000_000)
        var keys: [UInt64] = []
        var starts: [Int32] = []
        var counts: [Int32] = []
        var flatIds: [UInt32] = []
        var flatLifts: [Float] = []
        keys.reserveCapacity(contextCount)
        starts.reserveCapacity(contextCount)
        counts.reserveCapacity(contextCount)
        flatIds.reserveCapacity(estimate)
        flatLifts.reserveCapacity(estimate)
        for _ in 0..<contextCount {
            let prevPrev = try reader.u32()
            let prev = try reader.u32()
            let followerCount = Int(try reader.u32())
            keys.append((UInt64(prevPrev) << 32) | UInt64(prev))
            starts.append(Int32(flatIds.count))
            counts.append(Int32(followerCount))
            for _ in 0..<followerCount {
                flatIds.append(try reader.u32())
                flatLifts.append(try reader.f32())
            }
        }
        self.contextKeys = keys
        self.contextStarts = starts
        self.contextCounts = counts
        self.followerIds = flatIds
        self.followerLifts = flatLifts
    }

    public var contextCount: Int { contextKeys.count }
    public var trigramCount: Int { followerIds.count }

    public func lift(next: Int32, afterSecondLast prevPrev: Int32, afterLast prev: Int32) -> Float? {
        guard next >= 0, prevPrev >= 0, prev >= 0 else { return nil }
        let key = (UInt64(UInt32(bitPattern: prevPrev)) << 32) | UInt64(UInt32(bitPattern: prev))
        var lo = 0
        var hi = contextKeys.count - 1
        var found = -1
        while lo <= hi {
            let mid = (lo + hi) / 2
            let value = contextKeys[mid]
            if value < key {
                lo = mid + 1
            } else if value > key {
                hi = mid - 1
            } else {
                found = mid
                break
            }
        }
        guard found >= 0 else { return nil }
        let start = Int(contextStarts[found])
        let count = Int(contextCounts[found])
        var fLo = start
        var fHi = start + count - 1
        let target = UInt32(next)
        while fLo <= fHi {
            let mid = (fLo + fHi) / 2
            let value = followerIds[mid]
            if value < target {
                fLo = mid + 1
            } else if value > target {
                fHi = mid - 1
            } else {
                return followerLifts[mid]
            }
        }
        return nil
    }
}
