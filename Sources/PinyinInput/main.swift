import Cocoa
import Carbon
import InputMethodKit
import PinyinCore

// MARK: - Registration helper

// `PinyinInput --register-input-source` registers this bundle with the Carbon Text Input Source
// registry, enables its selectable sources, and exits immediately (it must not stay resident).
if CommandLine.arguments.contains("--register-input-source") {
    let bundleURL = Bundle.main.bundleURL
    let identifier = Bundle.main.bundleIdentifier ?? "local.pinyininput.inputmethod.PinyinInput"
    let status = TISRegisterInputSource(bundleURL as CFURL)
    let filter = [kTISPropertyBundleID as String: identifier] as CFDictionary
    let sources = (TISCreateInputSourceList(filter, true)?.takeRetainedValue() as? [TISInputSource]) ?? []
    var enabledCount = 0
    for source in sources {
        func flag(_ key: CFString) -> Bool {
            guard let value = TISGetInputSourceProperty(source, key) else { return false }
            return CFBooleanGetValue(Unmanaged<CFBoolean>.fromOpaque(value).takeUnretainedValue())
        }
        if flag(kTISPropertyInputSourceIsSelectCapable), !flag(kTISPropertyInputSourceIsEnabled) {
            _ = TISEnableInputSource(source)
        }
        if flag(kTISPropertyInputSourceIsSelectCapable), flag(kTISPropertyInputSourceIsEnabled) { enabledCount += 1 }
    }
    print("register \(identifier): status=\(status) sources=\(sources.count) enabledSelectable=\(enabledCount)")
    exit(status == 0 && sources.count > 0 ? 0 : 1)
}

// MARK: - Shared state

/// Process-wide state shared by every `InputController` (IMK creates one controller per text client).
/// Everything runs on the main thread, so no locking is needed.
enum Shared {
    /// The dictionary, loaded once from the app bundle. A failure here is fatal.
    static let dictionary: PinyinDictionary = loadDictionary()

    /// User selection counts, debounced to ~/Library/Application Support/PinyinInput/user.json.
    static let userModel = UserModel()

    /// True once a word has been recorded in `userModel` since the last flush.
    static var hasUnsavedSelections = false

    /// The IMK server; kept alive for the lifetime of the process.
    static var server: IMKServer?

    /// The controller that last populated the shared candidate panel.
    static weak var panelOwner: InputController?
    /// Token ownership survives weak-reference teardown during controller deinitialization.
    private static var panelOwnership = CandidatePanelOwnership()

    /// The single, lazily created candidate window shared by all controllers.
    static let candidates = CandidatePanel()

    static func claimCandidates(owner: InputController) {
        panelOwner = owner
        panelOwnership.claim(owner.panelOwnershipToken)
    }

    /// Hides the shared panel only when `owner` currently owns it. A non-owning controller
    /// (e.g. one whose unfocused client window is closing) must not dismiss another client's
    /// candidate panel. The token remains available even after the weak controller reference
    /// has been cleared during deinitialization.
    static func hideCandidates(owner: InputController) {
        guard panelOwnership.release(owner.panelOwnershipToken) else { return }
        panelOwner = nil
        candidates.hide()
    }

    /// Process-wide dismissal for a confirmed global switch, such as new controller activation.
    /// Clears ownership regardless of which controller currently owns the shared panel.
    static func hideCandidates() {
        panelOwner = nil
        panelOwnership.releaseAll()
        candidates.hide()
    }

    /// Persist the user model if anything was recorded since the last flush.
    static func flushIfNeeded() {
        guard hasUnsavedSelections else { return }
        hasUnsavedSelections = false
        userModel.flush()
    }

    private static func loadDictionary() -> PinyinDictionary {
        guard let url = Bundle.main.url(forResource: "dict", withExtension: "bin") else {
            NSLog("Wind: dict.bin not found in app bundle at \(Bundle.main.bundlePath)")
            exit(1)
        }
        do {
            let dictionary = try PinyinDictionary(contentsOf: url)
            let lmNote = dictionary.languageModel.map { "language model: \($0.contextCount) contexts" } ?? "no language model"
            NSLog("Wind: loaded dictionary (\(dictionary.entryCount) entries, \(lmNote)) from \(url.path)")
            return dictionary
        } catch {
            NSLog("Wind: failed to load dictionary at \(url.path): \(error)")
            exit(1)
        }
    }
}

// MARK: - Entry point

// Load eagerly so a missing or broken dictionary fails loudly at launch.
_ = Shared.dictionary

// Reference the controller class from code as well as from Info.plist, so it is always linked
// into the binary. IMK instantiates it by name: InputMethodServerControllerClass = "PinyinInput.InputController".
let controllerClass: AnyClass = InputController.self
if let controllerName = Bundle.main.infoDictionary?["InputMethodServerControllerClass"] as? String {
    let resolved: AnyClass? = NSClassFromString(controllerName)
    if resolved == nil || resolved !== controllerClass {
        NSLog("Wind: warning: InputMethodServerControllerClass %@ does not resolve to %@", controllerName, NSStringFromClass(controllerClass))
    }
}

// macOS 27 only accepts an input method whose connection name is "<bundle identifier>_Connection".
let connectionName = Bundle.main.infoDictionary?["InputMethodConnectionName"] as? String ?? "local.pinyininput.inputmethod.PinyinInput_Connection"
let bundleIdentifier = Bundle.main.bundleIdentifier ?? "local.pinyininput.PinyinInput"
// IMKServer(name:bundleIdentifier:) makes the server use our app bundle (identifier from
// Bundle.main) and read the controller class ("PinyinInput.InputController") from its Info.plist.
// Note: the 3-argument IMKServer(name:controllerClass:delegateClass:) crashes with macOS 27.3's
// InputMethodKit when delegateClass is nil, so the bundle-based initializer is used instead.
guard let server = IMKServer(name: connectionName, bundleIdentifier: bundleIdentifier) else {
    NSLog("Wind: failed to create IMKServer named \(connectionName) for bundle \(bundleIdentifier)")
    exit(1)
}
Shared.server = server

// Persist pending user-model changes when the process terminates normally.
NotificationCenter.default.addObserver(
    forName: NSApplication.willTerminateNotification,
    object: nil,
    queue: .main
) { _ in
    Shared.flushIfNeeded()
}

NSApplication.shared.run()
