// swift-tools-version: 6.4
import PackageDescription

let swiftSettings: [SwiftSetting] = [.swiftLanguageMode(.v6)]

let package = Package(
    name: "BasaltColabTrainer",
    platforms: [
        .macOS(.v27)
    ],
    products: [
        .library(name: "ColabTrainerCore", targets: ["ColabTrainerCore"]),
        .library(name: "ColabTrainerRuntime", targets: ["ColabTrainerRuntime"]),
        .executable(name: "basalt-colab-trainer", targets: ["BasaltColabTrainerCLI"]),
    ],
    targets: [
        .target(
            name: "ColabTrainerCore",
            path: "Sources/ColabTrainerCore",
            swiftSettings: swiftSettings
        ),
        .target(
            name: "ColabTrainerRuntime",
            dependencies: ["ColabTrainerCore"],
            path: "Sources/ColabTrainerRuntime",
            swiftSettings: swiftSettings
        ),
        .executableTarget(
            name: "BasaltColabTrainerCLI",
            dependencies: ["ColabTrainerCore", "ColabTrainerRuntime"],
            path: "Sources/BasaltColabTrainerCLI",
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "ColabTrainerTests",
            dependencies: ["ColabTrainerCore", "ColabTrainerRuntime"],
            path: "Tests/ColabTrainerTests",
            swiftSettings: swiftSettings
        ),
    ]
)
