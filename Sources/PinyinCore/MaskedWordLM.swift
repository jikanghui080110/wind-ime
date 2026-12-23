import Foundation

/// Small bidirectional masked-word language model trained with NumPy
/// (Tools/train_masked_lm.py -> Resources/masked_lm.bin, magic "MWL1").
///
/// Given the window of words around a position (center excluded), it produces a query
/// vector that scores candidate words for that position. Used to rerank same-reading
/// alternatives using both left and right context.
public struct MaskedWordLM {
    public static let magic: [UInt8] = Array("MWL1".utf8)

    public let dim: Int
    public let hidden: Int
    public let window: Int
    private let rowForWordId: [Int32]
    private let inputVectors: [Int8]
    private let inputScales: [Float]
    private let outputVectors: [Int8]
    private let outputScales: [Float]
    private let w1: [Float]          // inputDim * hidden
    private let b1: [Float]          // hidden
    private let w2: [Float]          // hidden * dim
    private let b2: [Float]          // dim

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
            return UInt32(b[i]) | (UInt32(b[i + 1]) << 8)
                | (UInt32(b[i + 2]) << 16) | (UInt32(b[i + 3]) << 24)
        }
        mutating func f32() throws -> Float {
            Float(bitPattern: try u32())
        }
        mutating func floats(_ count: Int) throws -> [Float] {
            guard count >= 0, pos + count * 4 <= bytes.count else { throw Error() }
            var result = [Float](repeating: 0, count: count)
            for i in 0..<count {
                let base = pos + i * 4
                let bits = UInt32(bytes[base]) | (UInt32(bytes[base + 1]) << 8)
                    | (UInt32(bytes[base + 2]) << 16) | (UInt32(bytes[base + 3]) << 24)
                result[i] = Float(bitPattern: bits)
            }
            pos += count * 4
            return result
        }
    }

    public init(contentsOf url: URL) throws {
        try self.init(data: try Data(contentsOf: url))
    }

    public init(data: Data) throws {
        var reader = Reader(bytes: [UInt8](data))
        guard Array(try reader.take(4)) == MaskedWordLM.magic else { throw Error() }
        let count = Int(try reader.u32())
        let dim = Int(try reader.u32())
        let hidden = Int(try reader.u32())
        let window = Int(try reader.u32())
        guard count > 0, dim > 0, dim <= 512, hidden > 0, hidden <= 1024, window > 0, window <= 16 else {
            throw Error()
        }
        var maxWordId: Int32 = -1
        var wordIds = [Int32](repeating: -1, count: count)
        var inScales = [Float](repeating: 1, count: count)
        var outScales = [Float](repeating: 1, count: count)
        var inVecs = [Int8](repeating: 0, count: count * dim)
        var outVecs = [Int8](repeating: 0, count: count * dim)
        for row in 0..<count {
            let wid = Int32(bitPattern: try reader.u32())
            inScales[row] = try reader.f32()
            let slice = try reader.take(dim)
            let base = row * dim
            for i in 0..<dim { inVecs[base + i] = Int8(bitPattern: slice[slice.startIndex + i]) }
            wordIds[row] = wid
            if wid > maxWordId { maxWordId = wid }
        }
        for row in 0..<count {
            _ = try reader.u32() // repeated word id, already recorded above
            outScales[row] = try reader.f32()
            let slice = try reader.take(dim)
            let base = row * dim
            for i in 0..<dim { outVecs[base + i] = Int8(bitPattern: slice[slice.startIndex + i]) }
        }
        let inputDim = 2 * window * dim
        let w1 = try reader.floats(inputDim * hidden)
        let b1 = try reader.floats(hidden)
        let w2 = try reader.floats(hidden * dim)
        let b2 = try reader.floats(dim)
        var map = [Int32](repeating: -1, count: Int(max(maxWordId, 0)) + 1)
        for row in 0..<count where wordIds[row] >= 0 {
            map[Int(wordIds[row])] = Int32(row)
        }
        self.dim = dim
        self.hidden = hidden
        self.window = window
        self.rowForWordId = map
        self.inputVectors = inVecs
        self.inputScales = inScales
        self.outputVectors = outVecs
        self.outputScales = outScales
        self.w1 = w1
        self.b1 = b1
        self.w2 = w2
        self.b2 = b2
    }

    public var wordCount: Int { inputScales.count }
    public var inputDimension: Int { 2 * window * dim }

    public func row(forWordId wordId: Int32) -> Int32 {
        guard wordId >= 0, Int(wordId) < rowForWordId.count else { return -1 }
        return rowForWordId[Int(wordId)]
    }

    /// Query vector for the center position given `contextWordIds` of length `2 * window`
    /// (offsets -window...-1 followed by +1...+window). Unknown ids (-1) contribute zeros.
    public func query(contextWordIds: [Int32]) -> [Float]? {
        guard contextWordIds.count == 2 * window else { return nil }
        let inDim = inputDimension
        var x = [Float](repeating: 0, count: inDim)
        var any = false
        for c in 0..<(2 * window) {
            let row = row(forWordId: contextWordIds[c])
            guard row >= 0 else { continue }
            any = true
            let scale = inputScales[Int(row)]
            let base = Int(row) * dim
            let offset = c * dim
            for d in 0..<dim {
                x[offset + d] = Float(inputVectors[base + d]) * scale
            }
        }
        guard any else { return nil }
        var z = b1
        for j in 0..<inDim {
            let xj = x[j]
            if xj == 0 { continue }
            let wBase = j * hidden
            for h in 0..<hidden {
                z[h] += xj * w1[wBase + h]
            }
        }
        for h in 0..<hidden {
            z[h] = tanh(z[h])
        }
        var q = b2
        for h in 0..<hidden {
            let zh = z[h]
            if zh == 0 { continue }
            let wBase = h * dim
            for d in 0..<dim {
                q[d] += zh * w2[wBase + d]
            }
        }
        return q
    }

    /// Raw masked-LM score of a dictionary word (word_lm id) for a precomputed query.
    /// Returns nil when the word has no output embedding in the model.
    public func score(query q: [Float], wordModelId: Int32) -> Float? {
        let row = row(forWordId: wordModelId)
        guard row >= 0 else { return nil }
        let scale = outputScales[Int(row)]
        let base = Int(row) * dim
        var sum: Float = 0
        for d in 0..<dim {
            sum += q[d] * Float(outputVectors[base + d])
        }
        return sum * scale
    }
}
