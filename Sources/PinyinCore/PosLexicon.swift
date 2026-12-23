import Foundation

/// Coarse part-of-speech categories derived from the jieba POS lexicon
/// (Tools/build_pos.py -> Resources/pos.bin, MIT-licensed source).
public enum PosCategory: String {
    case verb
    case adjective
    case adverb
    case noun
    case pronoun
    case preposition
    case conjunction
    case particle
    case modal
    case numeral
    case measure
    case time
    case locative
    case idiom
    case other
    case unknown
}

extension PosCategory {
    var isVerbLike: Bool { self == .verb }
    var isModifierLike: Bool { self == .adjective || self == .adverb }
    var isNominal: Bool { self == .noun || self == .pronoun || self == .time || self == .locative || self == .numeral || self == .measure }
}

/// Word -> POS category lookup loaded from `pos.bin` next to the dictionary.
public struct PosLexicon {
    public static let magic: [UInt8] = Array("POS1".utf8)
    private let categories: [String: PosCategory]

    public struct Error: Swift.Error {}

    private struct Reader {
        let bytes: [UInt8]
        var pos = 0
        mutating func take(_ count: Int) throws -> ArraySlice<UInt8> {
            guard count >= 0, pos + count <= bytes.count else { throw Error() }
            defer { pos += count }
            return bytes[pos..<(pos + count)]
        }
        mutating func u8() throws -> UInt8 { try take(1).first ?? 0 }
        mutating func u16() throws -> UInt16 {
            let b = try take(2)
            return UInt16(b[b.startIndex]) | (UInt16(b[b.startIndex + 1]) << 8)
        }
        mutating func u32() throws -> UInt32 {
            let b = try take(4)
            let i = b.startIndex
            return UInt32(b[i]) | (UInt32(b[i + 1]) << 8) | (UInt32(b[i + 2]) << 16) | (UInt32(b[i + 3]) << 24)
        }
    }

    public init(contentsOf url: URL) throws {
        try self.init(data: try Data(contentsOf: url))
    }

    public init(data: Data) throws {
        var reader = Reader(bytes: [UInt8](data))
        guard Array(try reader.take(4)) == PosLexicon.magic else { throw Error() }
        let count = Int(try reader.u32())
        var map: [String: PosCategory] = [:]
        map.reserveCapacity(count)
        for _ in 0..<count {
            let wordLen = Int(try reader.u16())
            let word = String(decoding: try reader.take(wordLen), as: UTF8.self)
            let tagLen = Int(try reader.u8())
            let tag = String(decoding: try reader.take(tagLen), as: UTF8.self)
            map[word] = PosLexicon.classify(tag)
        }
        self.categories = map
    }

    public var wordCount: Int { categories.count }

    public func category(of word: String) -> PosCategory {
        categories[word] ?? .unknown
    }

    private static func classify(_ tag: String) -> PosCategory {
        if tag.isEmpty { return .unknown }
        if tag.hasPrefix("v") { return .verb }
        if tag.hasPrefix("u") { return .particle }
        if tag == "y" { return .modal }
        if tag == "p" { return .preposition }
        if tag == "c" { return .conjunction }
        if tag.hasPrefix("r") { return .pronoun }
        if tag.hasPrefix("a") || tag == "b" || tag == "z" { return .adjective }
        if tag.hasPrefix("d") { return .adverb }
        if tag.hasPrefix("n") || tag == "an" { return .noun }
        if tag.hasPrefix("m") { return .numeral }
        if tag.hasPrefix("q") { return .measure }
        if tag.hasPrefix("t") { return .time }
        if tag == "f" { return .locative }
        if tag.hasPrefix("i") || tag == "l" { return .idiom }
        return .other
    }
}
