import Foundation

/// Part-of-speech tag bigram model trained offline from the tokenised corpora
/// (Tools/build_tag_lm.py -> Resources/tag_lm.bin, magic "TGL1").
/// Provides a PMI-style tag transition lift to complement the word/character models.
public struct TagLanguageModel {
    public static let magic: [UInt8] = Array("TGL1".utf8)

    public let tags: [String]
    private let unigramLogP: [Float]
    private let bigramLogP: [Float]  // tagCount * tagCount, row = previous tag
    private let wordTag: [String: UInt8]
    public let unknownTagId: UInt8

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
        mutating func f32() throws -> Float {
            Float(bitPattern: try u32())
        }
        mutating func floats(_ count: Int) throws -> [Float] {
            guard count >= 0, pos + count * 4 <= bytes.count else { throw Error() }
            var result = [Float]()
            result.reserveCapacity(count)
            var i = pos
            for _ in 0..<count {
                let bits = UInt32(bytes[i]) | (UInt32(bytes[i + 1]) << 8)
                    | (UInt32(bytes[i + 2]) << 16) | (UInt32(bytes[i + 3]) << 24)
                result.append(Float(bitPattern: bits))
                i += 4
            }
            pos = i
            return result
        }
    }

    public init(contentsOf url: URL) throws {
        try self.init(data: try Data(contentsOf: url))
    }

    public init(data: Data) throws {
        var reader = Reader(bytes: [UInt8](data))
        guard Array(try reader.take(4)) == TagLanguageModel.magic else { throw Error() }
        let count = Int(try reader.u16())
        guard count >= 1, count <= 255 else { throw Error() }
        var tagList: [String] = []
        tagList.reserveCapacity(count)
        for _ in 0..<count {
            let len = Int(try reader.take(1).first ?? 0)
            let bytes = try reader.take(len)
            tagList.append(String(decoding: bytes, as: UTF8.self))
        }
        let uni = try reader.floats(count)
        let bi = try reader.floats(count * count)
        let wordCount = Int(try reader.u32())
        var map: [String: UInt8] = [:]
        map.reserveCapacity(wordCount)
        for _ in 0..<wordCount {
            let len = Int(try reader.u16())
            let word = String(decoding: try reader.take(len), as: UTF8.self)
            let tag = try reader.take(1).first ?? 0
            map[word] = tag
        }
        self.tags = tagList
        self.unigramLogP = uni
        self.bigramLogP = bi
        self.wordTag = map
        self.unknownTagId = UInt8(tagList.firstIndex(of: "x") ?? 0)
    }

    public func tagId(for word: String) -> UInt8 {
        wordTag[word] ?? unknownTagId
    }

    /// Log P(tag | previous) from the smoothed bigram table.
    public func transitionLogP(previous: UInt8, current: UInt8) -> Float {
        let p = Int(previous), c = Int(current)
        let n = tags.count
        guard p >= 0, p < n, c >= 0, c < n else { return unigramLogP[Int(current)] }
        return bigramLogP[p * n + c]
    }

    public func unigramLogP(tag: UInt8) -> Float {
        let i = Int(tag)
        guard i >= 0, i < unigramLogP.count else { return 0 }
        return unigramLogP[i]
    }

    /// PMI-style lift ln P(current | previous) - ln P(current).
    public func lift(previous: UInt8, current: UInt8) -> Float {
        transitionLogP(previous: previous, current: current) - unigramLogP(tag: current)
    }
}
