#!/usr/bin/env swift
// Registers an installed input method bundle with the Carbon Text Input Source registry
// and verifies that the registry actually lists it afterwards.
//
// Usage: swift Tools/register_input_source.swift <bundle path> <bundle identifier>
// Exit codes: 0 = listed in the registry, 1 = not listed, 2 = bad usage.

import Carbon
import Foundation

let args = CommandLine.arguments
guard args.count == 3 else {
    FileHandle.standardError.write("usage: register_input_source.swift <bundle path> <bundle identifier>\n".data(using: .utf8)!)
    exit(2)
}
let bundlePath = args[1]
let identifier = args[2]

func sourcesInRegistry() -> [TISInputSource] {
    let filter = [kTISPropertyBundleID as String: identifier] as CFDictionary
    return (TISCreateInputSourceList(filter, true)?.takeRetainedValue() as? [TISInputSource]) ?? []
}

// The first call right after replacing a bundle can be answered from a stale LaunchServices
// entry; a second call once LaunchServices has settled is the reliable one.
for attempt in 1...3 {
    let status = TISRegisterInputSource(URL(fileURLWithPath: bundlePath) as CFURL)
    let found = sourcesInRegistry()
    if status == 0, !found.isEmpty {
        print("registered \(identifier) (attempt \(attempt)), \(found.count) source(s) in registry")
        for source in found {
            func flag(_ key: CFString) -> String {
                guard let value = TISGetInputSourceProperty(source, key) else { return "-" }
                return CFBooleanGetValue(Unmanaged<CFBoolean>.fromOpaque(value).takeUnretainedValue()) ? "1" : "0"
            }
            func str(_ key: CFString) -> String {
                guard let value = TISGetInputSourceProperty(source, key) else { return "-" }
                return Unmanaged<CFString>.fromOpaque(value).takeUnretainedValue() as String
            }
            print("  \(str(kTISPropertyInputSourceID))  enabled=\(flag(kTISPropertyInputSourceIsEnabled)) selectable=\(flag(kTISPropertyInputSourceIsSelectCapable))")
        }
        exit(0)
    }
    print("attempt \(attempt): TISRegisterInputSource status \(status), registry entries \(found.count)")
    Thread.sleep(forTimeInterval: 2)
}
exit(1)
