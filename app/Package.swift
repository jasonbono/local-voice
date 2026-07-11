// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Hark",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "Hark",
            path: "Sources/Hark"
        )
    ]
)
