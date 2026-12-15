// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SpeakerID",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "speakerid", targets: ["SpeakerID"])
    ],
    dependencies: [
        .package(url: "https://github.com/FluidInference/FluidAudio.git", exact: "0.15.7"),
        .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.5.0"),
    ],
    targets: [
        .executableTarget(
            name: "SpeakerID",
            dependencies: [
                .product(name: "FluidAudio", package: "FluidAudio"),
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        )
    ]
)
