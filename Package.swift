// swift-tools-version:5.9
import PackageDescription
let package = Package(
    name: "RyuMetal",
    platforms: [.macOS(.v14)],
    targets: [
        .target(name: "CFFmpeg", path: "Sources/CFFmpeg",
                cSettings: [.unsafeFlags(["-I/opt/homebrew/include"])],
                linkerSettings: [.unsafeFlags(["-L/opt/homebrew/lib", "-Xlinker","-rpath","-Xlinker","/opt/homebrew/lib",
                    "-lavformat","-lavcodec","-lavutil","-lswscale","-lswresample"])]),
        .executableTarget(name: "RyuMetal", dependencies: ["CFFmpeg"], path: "Sources/RyuMetal",
                swiftSettings: [.unsafeFlags(["-Xcc","-I/opt/homebrew/include"])]),
    ]
)
