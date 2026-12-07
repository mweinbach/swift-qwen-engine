// swift-tools-version: 6.4

import Foundation
import PackageDescription

let localSwiftRunePath: String? = {
    let fm = FileManager.default
    let dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    var candidates: [String] = []
    if let env = ProcessInfo.processInfo.environment["QWEN_SWIFT_RUNE_PATH"], !env.isEmpty {
        candidates.append(env)
    }
    candidates.append(dir.appendingPathComponent("Vendor/swift-rune").path)
    candidates.append(dir.deletingLastPathComponent().appendingPathComponent("swift-rune").path)
    let home = fm.homeDirectoryForCurrentUser
    candidates.append(home.appendingPathComponent("Projects/swift-rune").path)
    for path in candidates {
        let pkg = (path as NSString).appendingPathComponent("Package.swift")
        if fm.fileExists(atPath: pkg) {
            return path
        }
    }
    return nil
}()

var products: [Product] = [
    .library(name: "QwenCUDA", targets: ["QwenCUDA"]),
    .library(name: "QwenTokenizer", targets: ["QwenTokenizer"]),
    .library(name: "QwenNGram", targets: ["QwenNGram"]),
    .library(name: "QwenCore", targets: ["QwenCore"]),
    .executable(name: "qwen-engine", targets: ["QwenEngineCLI"]),
]

var dependencies: [Package.Dependency] = []

var targets: [Target] = [
    .target(
        name: "CCudaBridge",
        path: "Sources/CCudaBridge",
        publicHeadersPath: "include",
        cSettings: [
            .define("_CRT_SECURE_NO_WARNINGS", .when(platforms: [.windows])),
            .define("_GNU_SOURCE", .when(platforms: [.linux])),
        ],
        linkerSettings: [
            .linkedLibrary("ws2_32", .when(platforms: [.windows])),
            .linkedLibrary("dl", .when(platforms: [.linux])),
        ]
    ),
    .target(
        name: "QwenCUDA",
        dependencies: ["CCudaBridge"],
        path: "Sources/QwenCUDA",
        resources: [
            .copy("Kernels"),
        ]
    ),
    .target(
        name: "QwenTokenizer",
        path: "Sources/QwenTokenizer"
    ),
    .target(
        name: "QwenNGram",
        dependencies: ["CCudaBridge"],
        path: "Sources/QwenNGram"
    ),
    .target(
        name: "QwenCore",
        dependencies: [
            "CCudaBridge",
            "QwenCUDA",
            "QwenTokenizer",
            "QwenNGram",
        ],
        path: "Sources/QwenCore"
    ),
    .executableTarget(
        name: "QwenEngineCLI",
        dependencies: [
            "CCudaBridge",
            "QwenCUDA",
            "QwenTokenizer",
            "QwenNGram",
            "QwenCore",
        ],
        path: "Sources/QwenEngineCLI"
    ),
]

if let runePath = localSwiftRunePath {
    products.append(.library(name: "QwenUI", targets: ["QwenUI"]))
    products.append(.executable(name: "qwen-studio", targets: ["QwenStudioApp"]))
    dependencies.append(.package(path: runePath, traits: []))
    targets.append(
        .target(
            name: "QwenUI",
            dependencies: [
                "QwenCUDA",
                "QwenTokenizer",
                "QwenNGram",
                "QwenCore",
                .product(name: "Rune", package: "swift-rune"),
                .product(name: "RuneKit", package: "swift-rune"),
                .product(name: "RuneMotion", package: "swift-rune"),
            ],
            path: "Sources/QwenUI"
        )
    )
    targets.append(
        .executableTarget(
            name: "QwenStudioApp",
            dependencies: [
                "QwenCore",
                "QwenUI",
            ],
            path: "Sources/QwenStudioApp"
        )
    )
}

let package = Package(
    name: "QwenEngine",
    products: products,
    dependencies: dependencies,
    targets: targets
)
