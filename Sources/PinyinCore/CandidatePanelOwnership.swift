import Foundation

/// Tracks the controller token that currently owns a process-wide candidate panel.
/// This state is independent of InputMethodKit so ownership transitions can be tested directly.
public struct CandidatePanelOwnership {
    private var currentOwner: UUID?

    public init() {}

    public func isOwner(_ token: UUID) -> Bool {
        currentOwner == token
    }

    public mutating func claim(_ token: UUID) {
        currentOwner = token
    }

    @discardableResult
    public mutating func release(_ token: UUID) -> Bool {
        guard currentOwner == token else { return false }
        currentOwner = nil
        return true
    }

    public mutating func releaseAll() {
        currentOwner = nil
    }
}
