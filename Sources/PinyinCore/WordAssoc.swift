import Foundation

/// Sparse word-context association model (PMI) built from the token cache by
/// Tools/build_word_assoc.py. Each ambiguous target word stores its top context words with
/// positive PMI scores (fixed point *1000). Used as a high-precision complement to the dense
/// embeddings and neural masked LM for word-sense disambiguation.
public struct WordAssocModel {
    public static let magic: [UInt8] = Array("PWA1".utf8)

    private let rowStart: [Int32]   // indexed by word_lm id, -1 when absent
    private let rowLengths: [Int32]
    private let contextIds: [UInt32]
    private let contextScores: [Int16]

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
        mutating func i16() throws -> Int16 {
            Int16(bitPattern: try u16())
        }
    }

    public init(contentsOf url: URL) throws {
        try self.init(data: try Data(contentsOf: url))
    }

    public init(data: Data) throws {
        var reader = Reader(bytes: [UInt8](data))
        guard Array(try reader.take(4)) == WordAssocModel.magic else { throw Error() }
        let rowTotal = Int(try reader.u32())
        var rows: [(wid: Int32, start: Int32, count: Int32, pairs: [(UInt32, Float)])] = []
        rows.reserveCapacity(rowTotal)
        var maxId: Int32 = -1
        var flatIds: [UInt32] = []
        var flatScores: [Int16] = []
        flatIds.reserveCapacity(rowTotal * 32)
        flatScores.reserveCapacity(rowTotal * 32)
        for _ in 0..<rowTotal {
            let wid = Int32(bitPattern: try reader.u32())
            let count = Int(try reader.u16())
            let start = Int32(flatIds.count)
            for _ in 0..<count {
                let cid = try reader.u32()
                let score = try reader.i16()
                flatIds.append(cid)
                flatScores.append(score)
            }
            rows.append((wid, start, Int32(count), []))
            if wid > maxId { maxId = wid }
        }
        var starts = [Int32](repeating: -1, count: Int(max(maxId, 0)) + 1)
        var counts = [Int32](repeating: 0, count: Int(max(maxId, 0)) + 1)
        for row in rows where row.wid >= 0 {
            starts[Int(row.wid)] = row.start
            counts[Int(row.wid)] = row.count
        }
        self.rowStart = starts
        self.rowLengths = counts
        self.contextIds = flatIds
        self.contextScores = flatScores
    }

    public var rowCount: Int {
        var n = 0
        for c in rowLengths where c > 0 { n += 1 }
        return n
    }

    /// Association lift of `contextId` with `wordId` (0 when absent).
    public func lift(wordId: Int32, contextId: Int32) -> Float {
        guard wordId >= 0, contextId >= 0, Int(wordId) < rowStart.count else { return 0 }
        let start = Int(rowStart[Int(wordId)])
        guard start >= 0 else { return 0 }
        let count = Int(rowLengths[Int(wordId)])
        let target = UInt32(contextId)
        var lo = start
        var hi = start + count - 1
        while lo <= hi {
            let mid = (lo + hi) / 2
            let value = contextIds[mid]
            if value < target {
                lo = mid + 1
            } else if value > target {
                hi = mid - 1
            } else {
                return Float(contextScores[mid]) / 1000.0
            }
        }
        return 0
    }

    /// Sum of association lifts between `wordId` and all ids in `contextIds`.
    public func contextScore(wordId: Int32, contextIds context: [Int32]) -> Float {
        guard wordId >= 0, !context.isEmpty else { return 0 }
        var total: Float = 0
        for cid in context where cid >= 0 {
            total += lift(wordId: wordId, contextId: cid)
        }
        return total
    }
}
