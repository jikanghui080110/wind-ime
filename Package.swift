// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "PinyinInput",
    platforms: [.macOS(.v13)],
    products: [
        .library(name: "PinyinCore", targets: ["PinyinCore"]),
        .executable(name: "pinyin-cli", targets: ["pinyin-cli"]),
        .executable(name: "PinyinInput", targets: ["PinyinInput"]),
    ],
    targets: [
        .target(name: "PinyinCore"),
        .executableTarget(
            name: "pinyin-cli",
            dependencies: ["PinyinCore"]
        ),
        .executableTarget(
            name: "PinyinInput",
            dependencies: ["PinyinCore"],
            linkerSettings: [.linkedFramework("InputMethodKit")]
        ),
    ]
)
