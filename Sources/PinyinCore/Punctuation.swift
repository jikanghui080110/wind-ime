import Foundation

/// Converts half-width ASCII punctuation typed in Chinese mode into Chinese punctuation.
/// Straight quotes alternate between opening and closing curly quotes.
public struct PunctuationConverter {
    private var expectingClosingDouble = false
    private var expectingClosingSingle = false

    public init() {}

    private static let simpleMap: [String: String] = [
        ",": "，",
        ".": "。",
        "?": "？",
        "!": "！",
        ":": "：",
        ";": "；",
        "(": "（",
        ")": "）",
        "[": "【",
        "]": "】",
        "<": "《",
        ">": "》",
        "\\": "、",
        "~": "～",
    ]

    /// Returns the Chinese punctuation for `text`, or nil when `text` is not a punctuation key
    /// this converter handles (so the key should be handled as usual).
    public mutating func convert(_ text: String) -> String? {
        if let mapped = PunctuationConverter.simpleMap[text] { return mapped }
        switch text {
        case "\"":
            let closing = expectingClosingDouble
            expectingClosingDouble.toggle()
            return closing ? "”" : "“"
        case "'":
            let closing = expectingClosingSingle
            expectingClosingSingle.toggle()
            return closing ? "’" : "‘"
        default:
            return nil
        }
    }
}
