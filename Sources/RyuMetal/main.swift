import AppKit
import Accelerate
import AVFoundation
import CoreAudio
import AudioUnit
import Metal
import MetalKit
import MetalFX
import QuartzCore
import Vision
import UniformTypeIdentifiers
import IOKit.pwr_mgt
import CoreVideo
import VideoToolbox
import CoreMedia
import CoreML
import simd
import CFFmpeg

// RyuMetal: FFmpeg decode (VideoToolbox hw, software fallback) -> BGRA texture
// -> chroma reconstruction -> MetalFX temporal/spatial upscale -> madVR post.
// Audio via AVAudioEngine, audio clock is master. Embedded text subtitles overlay.

struct DOVIParams {
    var hasRPU = false
    var sourceMinPQ: Float = 0      // 0..1 PQ code
    var sourceMaxPQ: Float = 1
    var targetMaxPQ: Float = 0.75   // ~1000 nits
    var l1MinPQ: Float = 0
    var l1MaxPQ: Float = 0
    var l1AvgPQ: Float = 0
    var trimSlope: Float = 1
    var trimOffset: Float = 0
    var trimPower: Float = 1
    var trimChroma: Float = 0       // delta, neutral 0 (ETSI decode below)
    var trimSaturation: Float = 0   // delta, neutral 0
    // Profile 5 polynomial reshaping, per channel: pivots[3][9], coef[3][8][3]
    var reshapeEnabled: Int32 = 0
    var numPivots: [Int32] = [0,0,0]
    var pivots: [Float] = Array(repeating: 0, count: 27)
    var polyCoef: [Float] = Array(repeating: 0, count: 72)
}
struct VideoFrame {
    var pts: Double
    var width: Int
    var height: Int
    var bgra: Data // SDR: BGRA8 stride w*4. HDR fallback: RGBA64LE stride w*8.
    // HDR planar (P010): bgra empty, planes tightly packed 16-bit samples;
    // YUV->RGB + tone map fused in Metal (no 4K swscale RGBA64 on CPU).
    var yPlane: Data? = nil   // w*h*2
    var uvPlane: Data? = nil  // ceil(w/2)*ceil(h/2)*4, interleaved CbCr
    // Zero-copy VideoToolbox frame: CVPixelBuffer retained here until the
    // frame is presented (struct copies retain it); renderer wraps its
    // IOSurface planes as Metal textures via CVMetalTextureCache, so no
    // plane copy to CPU and no texture upload. bgra/yPlane/uvPlane empty.
    var pixelBuffer: CVPixelBuffer? = nil
    var pixelFormat: OSType = 0 // CVPixelBuffer format (P010/NV12/BGRA)
    var colorMatrix: Int32 = 1  // 0=BT.601 1=BT.709 2=BT.2020 (SDR YUV->RGB)
    var fullRange = false
    var isZeroCopy: Bool { pixelBuffer != nil }
    var generation = 0        // seek/track-reset epoch this frame was decoded in
    // A planar frame is only usable with BOTH planes at exact size.
    // Presenting Y alone through the generic post pass reads r16 as
    // (Y,0,0) -- the red frame seen while seeking.
    var isComplete: Bool {
        guard width > 0, height > 0 else { return false }
        if let pixelBuffer {
            // Logical size may be smaller than the coded buffer (crop
            // right/bottom); renderer creates cropped plane textures.
            guard CVPixelBufferGetWidth(pixelBuffer) >= width,
                  CVPixelBufferGetHeight(pixelBuffer) >= height else { return false }
            if pixelFormat == kCVPixelFormatType_32BGRA {
                return CVPixelBufferGetPlaneCount(pixelBuffer) <= 1
            }
            return CVPixelBufferGetPlaneCount(pixelBuffer) >= 2
                && CVPixelBufferGetWidthOfPlane(pixelBuffer, 0) >= width
                && CVPixelBufferGetHeightOfPlane(pixelBuffer, 0) >= height
                && CVPixelBufferGetWidthOfPlane(pixelBuffer, 1) >= (width + 1) / 2
                && CVPixelBufferGetHeightOfPlane(pixelBuffer, 1) >= (height + 1) / 2
        }
        if yPlane != nil || uvPlane != nil {
            guard let yPlane, let uvPlane else { return false }
            return yPlane.count == width * height * 2
                && uvPlane.count == ((width + 1) / 2) * ((height + 1) / 2) * 4
        }
        return bgra.count == width * height * (isHDR ? 8 : 4)
    }
    var planarHDR: Bool {
        isComplete && isHDR
            && ((yPlane != nil && uvPlane != nil)
                || pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
    }
    // Zero-copy SDR YUV (NV12 / 10-bit P010 anime): converted to BGRA in
    // Metal before interp/chroma/scaler, which all expect BGRA input.
    var planarSDR: Bool {
        isComplete && !isHDR && pixelBuffer != nil
            && pixelFormat != kCVPixelFormatType_32BGRA
    }
    var isHDR: Bool = false
    var isHLG: Bool = false
    var peakNits: Double = 1000
    var dovi = DOVIParams()
}
struct SubtitleCue { var start: Double; var end: Double; var text: String }
struct TrackInfo { var index: Int; var label: String; var isTextSubtitle: Bool }
struct ChapterInfo { var title: String; var start: Double; var end: Double }
struct PlaybackStats {
    var videoCodec = "-", audioCodec = "-", subtitleLabel = "Off"
    var width = 0, height = 0
    var fps: Double = 0, bitrate: Int64 = 0
    var hardwareDecode = false
    var zeroCopy = false
    var audioSampleRate = 0, audioChannels = 0
    var audioOutputRate = 0 // stereo float32 output rate (native, clamped)
    var queueDepth = 0
    var queueCap = 0
    var bufferSeconds: Double = 0 // queued video span (lookahead)
    var decodeMsAvg: Double = 0
}
// One cached VT-SR upscale. PTS/generation/dims ride along so a cache
// miss can hold the nearest already-upscaled frame (<=2 frames away)
// instead of alternating VT-SR/Temporal, which flickered visibly.
struct VTSRCacheEntry {
    var buffer: CVPixelBuffer
    var pts: Double
    var generation: Int
    var width: Int
    var height: Int
    var outW: Int
    var outH: Int
}

// One saved settings template (scaler/smooth/post/EDR/expansion/blur).
// Definitions persist in state.json under "__global__"; per-file
// entries keep their own concrete settings, which win over templates.
struct TemplateSettings: Codable {
    var scaler: String = "temporal" // spatial|temporal|vtsr|bypass
    var smooth: String = "vt"
    var postProfile: String = "anime"
    var edrEnabled: Bool = true
    var sdrExpansion: String = "off"
    var motionBlur: String = "off"
    // Ryu's anime chain (2026-12-26): Spatial + VT interpolation +
    // Anime post + EDR + SDR->HDR Strong + motion blur High.
    static let animeDefault = TemplateSettings(
        scaler: "spatial", smooth: "vt", postProfile: "anime",
        edrEnabled: true, sdrExpansion: "strong", motionBlur: "high")
    // 4K HDR film: native bypass, VT interpolation, Film post, EDR,
    // no expansion (HDR source), no motion blur.
    static let hdrDefault = TemplateSettings(
        scaler: "bypass", smooth: "vt", postProfile: "film",
        edrEnabled: true, sdrExpansion: "off", motionBlur: "off")
}

// Per-file resume state: ~/.config/ryumetal/state.json
struct FileState: Codable {
    var position: Double = 0
    var duration: Double = 0
    var volume: Float = 1
    var speed: Float = 1
    var smooth: String = "off"
    var scaler: String = "temporal"
    var postProfile: String = "anime" // anime|film|clean|off
    var audioTrack: Int? = nil
    var subtitleTrack: Int? = nil // -1 = off
    var statsEnabled: Bool = false
    var edrEnabled: Bool = false // EDR HDR output surface toggle
    var sdrExpansion: String = "off" // off|mild|strong SDR->HDR highlight expansion
    var motionBlur: String = "off" // off|low|medium|high temporal accumulation
    var subtitleDelay: Double = 0 // seconds; + = subtitles later
    var lastPlayed: Double? = nil // epoch seconds; nil = legacy entry
    var settingsSaved: Bool = false // true once real settings written (vs history touch)
    // Template system (definitions meaningful on "__global__" only):
    var templateMode: String = "auto" // auto|anime|4khdr|custom
    var animeTemplate: TemplateSettings? = nil
    var hdrTemplate: TemplateSettings? = nil
    var customTemplate: TemplateSettings? = nil
    // Frame graph opt-in (meaningful on "__global__" only; per-file
    // entries encode the default and are never read back for this).
    var graphEnabled: Bool = false
    // Quality governor opt-out (meaningful on "__global__" only).
    // Default on: GPU budget 7.5ms at 120Hz, stepwise degrade.
    var governorEnabled: Bool = true
    // Per-player audio output override by device UID (meaningful on
    // "__global__" only; nil = follow system default output).
    var audioOutputDeviceUID: String? = nil

    enum CodingKeys: String, CodingKey {
        case position, duration, volume, speed, smooth, scaler
        case postProfile, post // legacy Bool
        case audioTrack, subtitleTrack, statsEnabled, edrEnabled, sdrExpansion, motionBlur, subtitleDelay, lastPlayed
        case settingsSaved, templateMode, animeTemplate, hdrTemplate, customTemplate, graphEnabled, governorEnabled, audioOutputDeviceUID
    }
    init(position: Double = 0, duration: Double = 0, volume: Float = 1, speed: Float = 1,
         smooth: String = "off", scaler: String = "temporal", postProfile: String = "anime",
         audioTrack: Int? = nil, subtitleTrack: Int? = nil, statsEnabled: Bool = false,
         edrEnabled: Bool = false, sdrExpansion: String = "off",
         motionBlur: String = "off",
         subtitleDelay: Double = 0, lastPlayed: Double? = nil,
         settingsSaved: Bool = false, templateMode: String = "auto",
         graphEnabled: Bool = false, governorEnabled: Bool = true) {
        self.position = position; self.duration = duration; self.volume = volume
        self.speed = speed; self.smooth = smooth; self.scaler = scaler
        self.postProfile = postProfile; self.audioTrack = audioTrack
        self.subtitleTrack = subtitleTrack; self.statsEnabled = statsEnabled
        self.edrEnabled = edrEnabled; self.sdrExpansion = sdrExpansion
        self.motionBlur = motionBlur
        self.subtitleDelay = subtitleDelay; self.lastPlayed = lastPlayed
        self.settingsSaved = settingsSaved; self.templateMode = templateMode
        self.graphEnabled = graphEnabled; self.governorEnabled = governorEnabled
    }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        position = try c.decodeIfPresent(Double.self, forKey: .position) ?? 0
        duration = try c.decodeIfPresent(Double.self, forKey: .duration) ?? 0
        volume = try c.decodeIfPresent(Float.self, forKey: .volume) ?? 1
        speed = try c.decodeIfPresent(Float.self, forKey: .speed) ?? 1
        smooth = try c.decodeIfPresent(String.self, forKey: .smooth) ?? "off"
        scaler = try c.decodeIfPresent(String.self, forKey: .scaler) ?? "temporal"
        if let profile = try c.decodeIfPresent(String.self, forKey: .postProfile) {
            postProfile = profile
        } else if let legacy = try c.decodeIfPresent(Bool.self, forKey: .post) {
            postProfile = legacy ? "anime" : "off" // migrate binary post on/off
        } else { postProfile = "anime" }
        audioTrack = try c.decodeIfPresent(Int.self, forKey: .audioTrack)
        subtitleTrack = try c.decodeIfPresent(Int.self, forKey: .subtitleTrack)
        statsEnabled = try c.decodeIfPresent(Bool.self, forKey: .statsEnabled) ?? false
        edrEnabled = try c.decodeIfPresent(Bool.self, forKey: .edrEnabled) ?? false
        sdrExpansion = try c.decodeIfPresent(String.self, forKey: .sdrExpansion) ?? "off"
        motionBlur = try c.decodeIfPresent(String.self, forKey: .motionBlur) ?? "off"
        subtitleDelay = try c.decodeIfPresent(Double.self, forKey: .subtitleDelay) ?? 0
        lastPlayed = try c.decodeIfPresent(Double.self, forKey: .lastPlayed)
        settingsSaved = try c.decodeIfPresent(Bool.self, forKey: .settingsSaved) ?? false
        templateMode = try c.decodeIfPresent(String.self, forKey: .templateMode) ?? "auto"
        animeTemplate = try c.decodeIfPresent(TemplateSettings.self, forKey: .animeTemplate)
        hdrTemplate = try c.decodeIfPresent(TemplateSettings.self, forKey: .hdrTemplate)
        customTemplate = try c.decodeIfPresent(TemplateSettings.self, forKey: .customTemplate)
        graphEnabled = try c.decodeIfPresent(Bool.self, forKey: .graphEnabled) ?? false
        governorEnabled = try c.decodeIfPresent(Bool.self, forKey: .governorEnabled) ?? true
        audioOutputDeviceUID = try c.decodeIfPresent(String.self, forKey: .audioOutputDeviceUID)
    }
    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(position, forKey: .position)
        try c.encode(duration, forKey: .duration)
        try c.encode(volume, forKey: .volume)
        try c.encode(speed, forKey: .speed)
        try c.encode(smooth, forKey: .smooth)
        try c.encode(scaler, forKey: .scaler)
        try c.encode(postProfile, forKey: .postProfile)
        try c.encodeIfPresent(audioTrack, forKey: .audioTrack)
        try c.encodeIfPresent(subtitleTrack, forKey: .subtitleTrack)
        try c.encode(statsEnabled, forKey: .statsEnabled)
        try c.encode(edrEnabled, forKey: .edrEnabled)
        try c.encode(sdrExpansion, forKey: .sdrExpansion)
        try c.encode(motionBlur, forKey: .motionBlur)
        try c.encode(subtitleDelay, forKey: .subtitleDelay)
        try c.encodeIfPresent(lastPlayed, forKey: .lastPlayed)
        try c.encode(settingsSaved, forKey: .settingsSaved)
        try c.encode(templateMode, forKey: .templateMode)
        try c.encodeIfPresent(animeTemplate, forKey: .animeTemplate)
        try c.encodeIfPresent(hdrTemplate, forKey: .hdrTemplate)
        try c.encodeIfPresent(customTemplate, forKey: .customTemplate)
        try c.encode(graphEnabled, forKey: .graphEnabled)
        try c.encode(governorEnabled, forKey: .governorEnabled)
        try c.encodeIfPresent(audioOutputDeviceUID, forKey: .audioOutputDeviceUID)
    }
}
enum StateStore {
    // Schema v1 (legacy): bare [String: FileState] dictionary, no
    // version field. Schema v2: {"schemaVersion":2,"entries":{...}}.
    // A corrupt file, or one written by a newer schema than this
    // build understands, is backed up to state.json.bak and state
    // starts fresh — never silently discarded/overwritten.
    static let schemaVersion = 2
    private struct Wrapper: Codable {
        var schemaVersion: Int
        var entries: [String: FileState]
    }
    private struct VersionProbe: Decodable { var schemaVersion: Int? }
    private static let ioLock = NSLock()
    private static var lastBackedUp: Data? = nil // avoid re-copying same bad file on every load()
    static var url: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".config/ryumetal/state.json")
    }
    private static func backupBadFile(_ data: Data, reason: String) {
        if lastBackedUp == data { return }
        lastBackedUp = data
        let bak = url.appendingPathExtension("bak")
        if (try? Data(contentsOf: bak)) != data {
            try? data.write(to: bak, options: .atomic)
        }
        print("RyuMetal state.json \(reason); backed up to state.json.bak, starting fresh")
        fflush(stdout)
    }
    static func load() -> [String: FileState] {
        ioLock.lock(); defer { ioLock.unlock() }
        guard let data = try? Data(contentsOf: url) else { return [:] } // no file yet: fresh, nothing to back up
        if let probe = try? JSONDecoder().decode(VersionProbe.self, from: data),
           let version = probe.schemaVersion {
            guard version >= 1, version <= schemaVersion,
                  let wrapper = try? JSONDecoder().decode(Wrapper.self, from: data)
            else {
                backupBadFile(data, reason: "has unsupported schemaVersion \(version) (this build: \(schemaVersion)) or is corrupt")
                return [:]
            }
            return wrapper.entries
        }
        // No version field: legacy v1 bare dictionary.
        if let dict = try? JSONDecoder().decode([String: FileState].self, from: data) {
            return dict
        }
        backupBadFile(data, reason: "is corrupt/unreadable")
        return [:]
    }
    static func save(_ dict: [String: FileState]) {
        ioLock.lock(); defer { ioLock.unlock() }
        try? FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let enc = JSONEncoder(); enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let wrapper = Wrapper(schemaVersion: schemaVersion, entries: dict)
        if let data = try? enc.encode(wrapper) { try? data.write(to: url, options: .atomic) }
    }
}

final class Player {
    let path: String
    // FFmpeg state (decode thread only, except seekRequest/stopFlag)
    var fmt: UnsafeMutablePointer<AVFormatContext>?
    var vCtx: UnsafeMutablePointer<AVCodecContext>?
    var aCtx: UnsafeMutablePointer<AVCodecContext>?
    var sCtx: UnsafeMutablePointer<AVCodecContext>?
    var vStream = -1, aStream = -1, sStream = -1
    var vTimeBase = AVRational(num: 1, den: 1000)
    var aTimeBase = AVRational(num: 1, den: 1000)
    var sTimeBase = AVRational(num: 1, den: 1000)
    var duration: Double = 0
    var sws: UnsafeMutablePointer<SwsContext>?
    var swsSrcFmt: AVPixelFormat = AV_PIX_FMT_NONE
    var swsW = 0, swsH = 0
    var swsDstFmt: AVPixelFormat = AV_PIX_FMT_NONE
    var swr: OpaquePointer?
    var hwDevice: UnsafeMutablePointer<AVBufferRef>?

    // Shared state
    let lock = NSCondition()
    var videoQueue: [VideoFrame] = []
    var cues: [SubtitleCue] = []
    var paused = false
    var stopFlag = false
    var seekRequest: Double? = nil
    var seekGeneration = 0       // bumped on every seek/track reset request (lock)
    var activeFrameGeneration = 0 // decode thread: epoch stamped on queued frames
    var prerollTarget: Double? = nil // decode thread: while paused, decode until a frame at/after this PTS is queued
    var prerollPackets = 0
    // Paused-seek presentation hold (lock): renderer must not present
    // intermediate preroll frames; only the frame at/after the target
    // (or last due <= target once preroll completes) may present.
    var pausedSeekTarget: Double? = nil
    var pausedSeekGeneration = -1
    var pausedSeekReady = false // preroll done: target frame queued / EOF / cap
    var finished = false
    var ended = false // EOF reached, no next file: paused at duration (lock)
    var volume: Float = 1.0
    var speed: Float = 1.0
    var audioSwitchRequest: Int? = nil
    var subtitleSwitchRequest: Int? = nil // -1 = off
    var audioTracks: [TrackInfo] = []
    var subtitleTracks: [TrackInfo] = []
    var chapters: [ChapterInfo] = []
    var subLogCount = 0
    var subtitleDelay: Double = 0 // + = later; guarded by lock
    var timelineOffset: Double = 0 // container start_time (s); all PTS normalized by subtracting it

    // Audio
    let engine = AVAudioEngine()
    let node = AVAudioPlayerNode()
    let timePitch = AVAudioUnitTimePitch()
    // Stereo float32 at the source's native rate (clamped 8k-192k).
    // Starts at 48kHz until setupSwr knows the track rate and
    // reconfigures the engine graph to match.
    var audioFormat = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!
    var audioOutputRate: Double = 48000
    var engineConfigured = false
    var audioBasePTS: Double? = nil   // PTS of first scheduled sample after (re)start
    var audioStartSample: Int64 = 0    // node sampleTime at that point (approx 0 after stop)
    var scheduledSamples: Int64 = 0
    // Audio batching (decode thread only): converted stereo float32 is
    // accumulated and scheduled in ~0.5s buffers instead of one
    // AVAudioPCMBuffer per decoded frame (~21-42ms), cutting
    // scheduleBuffer/render wakeups ~12-24x. First batch after a
    // (re)start flushes at ~0.1s so seek/start latency stays low;
    // partial batches flush on EOF and when decode stalls on a full
    // video queue, and are discarded on seek/track switch.
    var pendingAudio = Data()
    var pendingAudioFrames = 0
    var pendingAudioPTS: Double? = nil
    var wallStart = Date()
    var wallBasePTS: Double = 0
    var hasAudio = false
    // Audio-device change handling (main thread only): observer token,
    // coalescing work item (a switch often posts 2+ notifications),
    // and the media time captured at the first notification.
    var configChangeObserver: NSObjectProtocol? = nil
    var configChangeWork: DispatchWorkItem? = nil
    var configChangeResumeTime: Double? = nil
    // Per-player output override (main thread only): device UID, nil =
    // system default. Setting the output unit's device can itself post
    // AVAudioEngineConfigurationChange; suppress those self-triggered
    // notifications briefly so our own rebuild is not done twice.
    var preferredOutputDeviceUID: String? = nil
    var appliedOutputDeviceID: AudioObjectID = AudioObjectID(kAudioObjectUnknown)
    var suppressConfigChangeUntil = Date.distantPast
    var threadDone = DispatchSemaphore(value: 0)

    var preferredAudioTrack: Int? = nil
    var preferredSubtitleTrack: Int? = nil
    // HDR detection (set in openAll from codecpar, refined per-frame)
    var isHDR = false
    var isHLG = false
    var peakNits: Double = 1000
    var dvProfile: Int = -1
    var onHDRDetected: ((String) -> Void)?
    var rpuLogCount = 0
    var checkpointConvert = 0
    var checkpointAudio = 0
    var checkpointSubCue = 0
    var rpuMissingLogged = false
    // Playback statistics (metadata written on decode thread, read via lock)
    var statVideoCodec = "-", statAudioCodec = "-", statSubtitleLabel = "Off"
    var statWidth = 0, statHeight = 0
    var statFPS: Double = 0
    var statBitrate: Int64 = 0
    var statHardwareDecode = false
    var statZeroCopy = false
    // Zero-copy decode: renderer enables when its CVMetalTextureCache
    // exists (set before start); renderer disables (lock) if texture
    // creation ever fails, and decode falls back to the copy path.
    var zeroCopyEnabled = false
    var zeroCopyDisabled = false // guarded by lock
    var zeroCopyLogCount = 0
    func disableZeroCopy(reason: String) {
        lock.lock(); let already = zeroCopyDisabled; zeroCopyDisabled = true; lock.unlock()
        if !already {
            print("RyuMetal zero-copy disabled (\(reason)); falling back to copy path")
            fflush(stdout)
        }
    }
    var statAudioSampleRate = 0, statAudioChannels = 0
    var decodeMsAvg: Double = 0
    init(path: String) { self.path = path }

    // MARK: clock
    func clock() -> Double {
        // Never report past the end once decode hit EOF: the audio
        // node / wall clock keep running after the last buffer, which
        // showed e.g. 2:17 / 1:50 when no next file auto-advanced.
        lock.lock(); let fin = finished, end = ended; lock.unlock()
        if end, duration > 0 { return duration }
        let raw: Double
        if paused {
            raw = wallBasePTS
        } else if hasAudio, let base = audioBasePTS,
                  let nodeTime = node.lastRenderTime,
                  let playerTime = node.playerTime(forNodeTime: nodeTime) {
            raw = base + Double(playerTime.sampleTime - audioStartSample) / audioOutputRate
        } else {
            raw = wallBasePTS + Date().timeIntervalSince(wallStart) * Double(speed)
        }
        if fin, duration > 0 { return min(max(0, raw), duration) }
        return raw
    }

    /// EOF with no next file: stop at duration and pause (last frame
    /// stays up). Returns true only on the transition, so the caller
    /// can show the bar / OSD once instead of every tick.
    @discardableResult
    func pauseAtEnd() -> Bool {
        let now = clock()
        lock.lock()
        if ended { lock.unlock(); return false }
        ended = true
        paused = true
        pausedSeekTarget = nil; pausedSeekReady = false
        lock.broadcast()
        lock.unlock()
        wallBasePTS = duration > 0 ? duration : now
        node.pause()
        print("RyuMetal EOF: paused at \(wallBasePTS)s (duration \(duration)s, no next file)")
        fflush(stdout)
        return true
    }
    var isEnded: Bool { lock.lock(); defer { lock.unlock() }; return ended }
    /// PTS where scheduled audio runs out (unknown-duration EOF guard,
    /// so a drained video queue doesn't cut the audio tail).
    var scheduledAudioEnd: Double? {
        lock.lock(); defer { lock.unlock() }
        guard hasAudio, let base = audioBasePTS, audioOutputRate > 0 else { return nil }
        return base + Double(scheduledSamples) / audioOutputRate
    }

    func togglePause() {
        if isEnded {
            // Play pressed at EOF: restart from the beginning instead
            // of resuming past the end and re-triggering EOF.
            seek(to: 0) // clears ended/finished; paused seek prerolls
        }
        let now = clock() // capture before paused flips clock() to wallBasePTS
        lock.lock()
        paused.toggle()
        let p = paused
        if !p { pausedSeekTarget = nil; pausedSeekReady = false } // playing: no hold
        lock.unlock()
        if p {
            wallBasePTS = now
            node.pause()
        } else {
            wallStart = Date()
            if hasAudio {
                if !engine.isRunning { engine.prepare(); try? engine.start() }
                node.play()
            }
        }
        lock.lock(); lock.broadcast(); lock.unlock()
    }

    func seek(to target: Double) {
        lock.lock()
        ended = false
        finished = false // decode thread re-sets at real EOF
        seekGeneration += 1
        seekRequest = max(0, min(duration > 0 ? duration : target, target))
        if paused {
            wallBasePTS = seekRequest! // frame selection/UI target now
            pausedSeekTarget = seekRequest
            pausedSeekGeneration = seekGeneration
            pausedSeekReady = false
        } else {
            pausedSeekTarget = nil; pausedSeekReady = false
        }
        lock.broadcast()
        lock.unlock()
    }
    var seekGenerationSnapshot: Int { lock.lock(); defer { lock.unlock() }; return seekGeneration }

    var isPaused: Bool { lock.lock(); defer { lock.unlock() }; return paused }
    var currentSpeed: Float { lock.lock(); defer { lock.unlock() }; return speed }
    func trackLists() -> (audio: [TrackInfo], subs: [TrackInfo], aIdx: Int, sIdx: Int) {
        lock.lock(); defer { lock.unlock() }
        return (audioTracks, subtitleTracks, aStream, sStream)
    }
    func chapterList() -> [ChapterInfo] {
        lock.lock(); defer { lock.unlock() }
        return chapters
    }
    /// Index of chapter containing t (last start <= t), nil before first.
    func chapterIndex(at t: Double) -> Int? {
        let list = chapterList()
        var idx: Int? = nil
        for (i, c) in list.enumerated() where c.start <= t + 0.001 { idx = i }
        return idx
    }
    func setSpeed(_ r: Float) {
        let now = clock()
        lock.lock(); speed = r; lock.unlock()
        wallBasePTS = now; wallStart = Date()
        timePitch.rate = r
        print("RyuMetal speed \(r)"); fflush(stdout)
    }
    func requestAudioTrack(_ idx: Int) {
        // Track switch re-seeks + flushes: same frame-epoch treatment as seek.
        let target = max(0, clock() - 0.3)
        lock.lock(); seekGeneration += 1; audioSwitchRequest = idx
        if paused { pausedSeekTarget = target; pausedSeekGeneration = seekGeneration; pausedSeekReady = false }
        lock.broadcast(); lock.unlock()
    }
    func requestSubtitleTrack(_ idx: Int) { // -1 = off
        let target = max(0, clock() - 0.3)
        lock.lock(); seekGeneration += 1; subtitleSwitchRequest = idx; cues.removeAll()
        if paused { pausedSeekTarget = target; pausedSeekGeneration = seekGeneration; pausedSeekReady = false }
        lock.broadcast(); lock.unlock()
    }
    var currentSubtitleDelay: Double { lock.lock(); defer { lock.unlock() }; return subtitleDelay }
    func setSubtitleDelay(_ d: Double) {
        lock.lock(); subtitleDelay = max(-10, min(10, d)); lock.unlock()
    }
    func adjustSubtitleDelay(_ delta: Double) -> Double {
        lock.lock(); subtitleDelay = max(-10, min(10, subtitleDelay + delta))
        let d = subtitleDelay; lock.unlock(); return d
    }

    // Lookahead decode depth: ~2s / 48 frames for SDR <=1920 wide
    // (24fps anime; 60fps gets 0.8s, still deep), less as frame
    // bytes grow: 1440p/HDR 24, 4K 12 (~0.5s; P010 4K ~25MB/frame).
    // Copy-path BGRA frames are RAM-heavy (1080p ~8MB), so cap
    // those lower. Zero-copy pins VT IOSurfaces (~3MB NV12 1080p).
    static func lookaheadCap(width: Int, hdr: Bool, zeroCopy: Bool) -> Int {
        if width > 2560 { return 12 }
        if hdr || width > 1920 { return 24 }
        if !zeroCopy && width > 1280 { return 32 }
        return 48
    }
    func statsSnapshot() -> PlaybackStats {
        lock.lock(); defer { lock.unlock() }
        var st = PlaybackStats()
        st.videoCodec = statVideoCodec; st.audioCodec = statAudioCodec
        st.subtitleLabel = statSubtitleLabel
        st.width = statWidth; st.height = statHeight
        st.fps = statFPS; st.bitrate = statBitrate
        st.hardwareDecode = statHardwareDecode
        st.zeroCopy = statZeroCopy
        st.audioSampleRate = statAudioSampleRate; st.audioChannels = statAudioChannels
        st.audioOutputRate = Int(audioOutputRate)
        st.queueDepth = videoQueue.count
        st.queueCap = Self.lookaheadCap(
            width: videoQueue.first?.width ?? statWidth,
            hdr: videoQueue.first?.isHDR ?? isHDR,
            zeroCopy: videoQueue.first?.isZeroCopy ?? statZeroCopy)
        if let first = videoQueue.first, let last = videoQueue.last {
            let frameDur = statFPS > 1 ? 1.0 / statFPS : 1.0 / 24.0
            st.bufferSeconds = max(0, last.pts - first.pts + frameDur)
        }
        st.decodeMsAvg = decodeMsAvg
        return st
    }
    // Decode thread only: refresh codec/res/fps/bitrate/audio/sub stats.
    func refreshStatsMetadata() {
        guard let fmt else { return }
        var vc = "-", ac = "-", sub = "Off"
        var w = 0, h = 0, sr = 0, ch = 0
        var fps: Double = 0
        var br = fmt.pointee.bit_rate
        if vStream >= 0, let st = fmt.pointee.streams?[vStream], let par = st.pointee.codecpar {
            vc = codecName(par.pointee.codec_id)
            w = Int(par.pointee.width); h = Int(par.pointee.height)
            let avg = st.pointee.avg_frame_rate, r = st.pointee.r_frame_rate
            if avg.den > 0 && avg.num > 0 { fps = Double(avg.num) / Double(avg.den) }
            else if r.den > 0 && r.num > 0 { fps = Double(r.num) / Double(r.den) }
            if br <= 0 { br = par.pointee.bit_rate }
        }
        if aStream >= 0, let st = fmt.pointee.streams?[aStream], let par = st.pointee.codecpar {
            ac = codecName(par.pointee.codec_id)
            sr = Int(par.pointee.sample_rate)
            ch = Int(par.pointee.ch_layout.nb_channels)
            if let aCtx {
                if aCtx.pointee.sample_rate > 0 { sr = Int(aCtx.pointee.sample_rate) }
                if aCtx.pointee.ch_layout.nb_channels > 0 { ch = Int(aCtx.pointee.ch_layout.nb_channels) }
            }
        }
        lock.lock()
        if sStream >= 0 {
            sub = subtitleTracks.first(where: { $0.index == sStream })?.label ?? "#\(sStream)"
        }
        statVideoCodec = vc; statAudioCodec = ac; statSubtitleLabel = sub
        statWidth = w; statHeight = h; statFPS = fps; statBitrate = br
        statHardwareDecode = vCtx?.pointee.hw_device_ctx != nil
        statAudioSampleRate = sr; statAudioChannels = ch
        lock.unlock()
    }

    func stop() {
        if let obs = configChangeObserver {
            NotificationCenter.default.removeObserver(obs)
            configChangeObserver = nil
        }
        configChangeWork?.cancel(); configChangeWork = nil
        lock.lock(); stopFlag = true; lock.broadcast(); lock.unlock()
        node.stop()
        engine.stop()
        _ = threadDone.wait(timeout: .now() + 3)
    }

    // MARK: per-player audio output device
    // The Out button sets the device on this engine's output unit
    // only (kAudioOutputUnitProperty_CurrentDevice); the system
    // default output is never changed, so other apps are unaffected.
    static func coreAudioAddress(_ selector: AudioObjectPropertySelector)
        -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: selector,
                                   mScope: kAudioObjectPropertyScopeGlobal,
                                   mElement: kAudioObjectPropertyElementMain)
    }
    static func systemDefaultOutputID() -> AudioObjectID {
        var id = AudioObjectID(kAudioObjectUnknown)
        var addr = coreAudioAddress(kAudioHardwarePropertyDefaultOutputDevice)
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        _ = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject),
                                       &addr, 0, nil, &size, &id)
        return id
    }
    static func deviceUID(_ id: AudioObjectID) -> String? {
        var addr = coreAudioAddress(kAudioDevicePropertyDeviceUID)
        var cf: Unmanaged<CFString>? = nil
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(id, &addr, 0, nil, &size, &cf) == noErr,
              let cf else { return nil }
        return cf.takeRetainedValue() as String
    }
    static func deviceID(forUID uid: String) -> AudioObjectID? {
        let system = AudioObjectID(kAudioObjectSystemObject)
        var addr = coreAudioAddress(kAudioHardwarePropertyDevices)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(system, &addr, 0, nil, &size) == noErr,
              size > 0 else { return nil }
        var ids = [AudioObjectID](repeating: 0,
            count: Int(size) / MemoryLayout<AudioObjectID>.size)
        guard AudioObjectGetPropertyData(system, &addr, 0, nil, &size, &ids) == noErr
        else { return nil }
        return ids.first { deviceUID($0) == uid }
    }
    /// Set device on the output unit. Engine must be stopped.
    /// Returns noErr on success.
    @discardableResult
    func applyOutputDevice(id: AudioObjectID) -> OSStatus {
        guard id != AudioObjectID(kAudioObjectUnknown),
              let unit = engine.outputNode.audioUnit else {
            return kAudioHardwareBadObjectError
        }
        if id == appliedOutputDeviceID { return noErr } // already set on unit; re-setting can stall engine start
        suppressConfigChangeUntil = Date().addingTimeInterval(1.5)
        var deviceID = id
        let status = AudioUnitSetProperty(
            unit, kAudioOutputUnitProperty_CurrentDevice,
            kAudioUnitScope_Global, 0, &deviceID,
            UInt32(MemoryLayout<AudioObjectID>.size))
        if status == noErr { appliedOutputDeviceID = id }
        return status
    }
    /// Apply the persisted override if that device still exists,
    /// else the current system default (override kept for replug).
    @discardableResult
    func applyPreferredOutputDevice() -> OSStatus {
        if let uid = preferredOutputDeviceUID {
            if let id = Self.deviceID(forUID: uid) {
                return applyOutputDevice(id: id)
            }
            print("RyuMetal audio output device \(uid) not present; using system default")
            fflush(stdout)
        }
        return applyOutputDevice(id: Self.systemDefaultOutputID())
    }
    /// Reconnect graph, restart engine, resync if playing. Engine
    /// stopped and output device already applied by the caller.
    func reconnectEngineAndResync(resumeTime: Double, wasPlaying: Bool) {
        suppressConfigChangeUntil = Date().addingTimeInterval(1.5)
        engine.disconnectNodeOutput(node)
        engine.disconnectNodeOutput(timePitch)
        engine.connect(node, to: timePitch, format: audioFormat)
        engine.connect(timePitch, to: engine.mainMixerNode, format: audioFormat)
        timePitch.rate = currentSpeed
        node.volume = volume
        engine.prepare()
        try? engine.start()
        if wasPlaying && hasAudio && audioBasePTS != nil {
            wallBasePTS = resumeTime
            wallStart = Date()
            seek(to: resumeTime)
        } else if !wasPlaying {
            node.pause() // stay paused; engine ready for resume
        }
    }
    /// Switch this player's output only. uid nil = System Default
    /// (clears the override; follows future system changes via the
    /// config-change handler re-applying the then-current default).
    /// Main thread. Returns false (and restores the old device) on
    /// failure. Other apps / system default are untouched.
    @discardableResult
    func switchOutputDevice(uid: String?, id: AudioObjectID?) -> Bool {
        let resumeTime = clock()
        let wasPlaying = !isPaused && !isEnded
        let oldUID = preferredOutputDeviceUID
        configChangeWork?.cancel(); configChangeWork = nil
        configChangeResumeTime = nil
        node.stop()
        if engine.isRunning { engine.stop() }
        let target = id ?? Self.systemDefaultOutputID()
        let status = applyOutputDevice(id: target)
        if status != noErr {
            print("RyuMetal: per-player audio output switch failed, status \(status); restoring previous device")
            fflush(stdout)
            preferredOutputDeviceUID = oldUID
            _ = applyPreferredOutputDevice()
            reconnectEngineAndResync(resumeTime: resumeTime, wasPlaying: wasPlaying)
            return false
        }
        preferredOutputDeviceUID = uid
        print("RyuMetal audio output (player only) -> \(uid ?? "system default") playing=\(wasPlaying) resume=\(resumeTime)s")
        fflush(stdout)
        reconnectEngineAndResync(resumeTime: resumeTime, wasPlaying: wasPlaying)
        return true
    }

    // Output device changed externally (HDMI unplug/replug, system
    // default switched, Bluetooth): AVAudioEngine stops itself and
    // scheduled buffers / node sampleTime can no longer be trusted,
    // so the audio-master clock would stall or jump. Rebuild the
    // graph (re-applying our per-player override, or the new system
    // default when following it) and, if playing, resync by seeking
    // to the media time captured when the change began. If paused,
    // just rebuild/prepare. Notifications are coalesced (0.35s)
    // because one switch commonly posts several, and self-triggered
    // ones from our own device set / rebuild are suppressed.
    func handleAudioConfigChange() {
        // Notification is delivered on main (queue: .main below).
        if Date() < suppressConfigChangeUntil { return }
        if configChangeResumeTime == nil { configChangeResumeTime = clock() }
        configChangeWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            if Date() < self.suppressConfigChangeUntil {
                self.configChangeResumeTime = nil
                self.configChangeWork = nil
                return
            }
            let resumeTime = self.configChangeResumeTime ?? self.clock()
            self.configChangeResumeTime = nil
            self.configChangeWork = nil
            self.lock.lock(); let stopped = self.stopFlag; self.lock.unlock()
            if stopped { return }
            let wasPlaying = !self.isPaused && !self.isEnded
            self.node.stop()
            if self.engine.isRunning { self.engine.stop() }
            _ = self.applyPreferredOutputDevice()
            print("RyuMetal audio device changed: engine rebuilt, playing=\(wasPlaying) resume=\(resumeTime)s")
            fflush(stdout)
            self.reconnectEngineAndResync(resumeTime: resumeTime, wasPlaying: wasPlaying)
        }
        configChangeWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35, execute: work)
    }

    func start() {
        if configChangeObserver == nil {
            configChangeObserver = NotificationCenter.default.addObserver(
                forName: .AVAudioEngineConfigurationChange, object: engine,
                queue: .main) { [weak self] _ in self?.handleAudioConfigChange() }
        }
        print("RyuMetal player start: attaching audio graph"); fflush(stdout)
        engine.attach(node)
        engine.attach(timePitch)
        timePitch.rate = speed
        engine.connect(node, to: timePitch, format: audioFormat)
        engine.connect(timePitch, to: engine.mainMixerNode, format: audioFormat)
        // Apply override only when one is set: touching the output
        // unit's device on every file open (even to the system
        // default) hung file picking. Graph connected first.
        if preferredOutputDeviceUID != nil {
            print("RyuMetal player start: applying output override \(preferredOutputDeviceUID!)"); fflush(stdout)
            _ = applyPreferredOutputDevice()
        }
        engineConfigured = true
        print("RyuMetal player start: starting engine"); fflush(stdout)
        try? engine.start()
        print("RyuMetal player start: engine started"); fflush(stdout)
        wallStart = Date()
        let t = Thread { [self] in decodeLoop(); threadDone.signal() }
        t.stackSize = 1 << 20
        t.start()
    }

    // MARK: open helpers
    func streamLanguage(_ stream: UnsafeMutablePointer<AVStream>) -> String {
        guard let e = av_dict_get(stream.pointee.metadata, "language", nil, 0),
              let v = e.pointee.value else { return "" }
        return String(cString: v)
    }
    func streamTitle(_ stream: UnsafeMutablePointer<AVStream>) -> String {
        guard let e = av_dict_get(stream.pointee.metadata, "title", nil, 0),
              let v = e.pointee.value else { return "" }
        return String(cString: v)
    }
    // 0 = text subtitle we can render, 1 = unknown, 2 = bitmap (PGS/DVD/DVB: no text)
    func subtitleCodecRank(_ id: AVCodecID) -> Int {
        switch id {
        case AV_CODEC_ID_ASS, AV_CODEC_ID_SUBRIP, AV_CODEC_ID_MOV_TEXT,
             AV_CODEC_ID_WEBVTT, AV_CODEC_ID_TEXT, AV_CODEC_ID_MICRODVD,
             AV_CODEC_ID_MPL2, AV_CODEC_ID_JACOSUB, AV_CODEC_ID_SAMI,
             AV_CODEC_ID_REALTEXT, AV_CODEC_ID_STL, AV_CODEC_ID_SUBVIEWER,
             AV_CODEC_ID_SUBVIEWER1, AV_CODEC_ID_VPLAYER, AV_CODEC_ID_PJS,
             AV_CODEC_ID_EIA_608, AV_CODEC_ID_TTML:
            return 0
        case AV_CODEC_ID_HDMV_PGS_SUBTITLE, AV_CODEC_ID_DVD_SUBTITLE,
             AV_CODEC_ID_DVB_SUBTITLE, AV_CODEC_ID_XSUB, AV_CODEC_ID_HDMV_TEXT_SUBTITLE:
            return 2
        default:
            return 1
        }
    }
    func codecName(_ id: AVCodecID) -> String {
        guard let n = avcodec_get_name(id) else { return "?" }
        return String(cString: n)
    }
    func pickStream(type: CFFmpeg.AVMediaType) -> Int {
        guard let fmt else { return -1 }
        var first = -1
        let prefs = ["jpn", "ja", "eng", "en"]
        var bestScore = Int.max
        for i in 0..<Int(fmt.pointee.nb_streams) {
            guard let st = fmt.pointee.streams?[i],
                  let par = st.pointee.codecpar,
                  par.pointee.codec_type == type else { continue }
            if first < 0 { first = i }
            if type == AVMEDIA_TYPE_VIDEO { return i }
            let lang = streamLanguage(st)
            var score = prefs.firstIndex(of: lang) ?? 99
            if type == AVMEDIA_TYPE_SUBTITLE {
                // A bitmap (PGS) track in the preferred language must not
                // beat a text track: bitmap rects carry no text at all.
                score += subtitleCodecRank(par.pointee.codec_id) * 1000
            }
            if score < bestScore { bestScore = score; first = i }
        }
        return first
    }
    func openCodec(stream idx: Int, hw: Bool) -> UnsafeMutablePointer<AVCodecContext>? {
        guard let fmt, idx >= 0, let st = fmt.pointee.streams?[idx],
              let par = st.pointee.codecpar,
              let codec = avcodec_find_decoder(par.pointee.codec_id) else { return nil }
        guard let ctx = avcodec_alloc_context3(codec) else { return nil }
        if avcodec_parameters_to_context(ctx, par) < 0 { var c: UnsafeMutablePointer<AVCodecContext>? = ctx; avcodec_free_context(&c); return nil }
        ctx.pointee.thread_count = 0
        if hw {
            var hwRef: UnsafeMutablePointer<AVBufferRef>?
            if av_hwdevice_ctx_create(&hwRef, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, nil, nil, 0) >= 0 {
                hwDevice = hwRef
                ctx.pointee.hw_device_ctx = av_buffer_ref(hwRef)
                ctx.pointee.get_format = { _, fmts in
                    var p = fmts
                    while let f = p?.pointee, f != AV_PIX_FMT_NONE {
                        if f == AV_PIX_FMT_VIDEOTOOLBOX { return f }
                        p = p?.advanced(by: 1)
                    }
                    return fmts?.pointee ?? AV_PIX_FMT_NONE
                }
            }
        }
        if avcodec_open2(ctx, codec, nil) < 0 {
            var c: UnsafeMutablePointer<AVCodecContext>? = ctx; avcodec_free_context(&c); return nil
        }
        return ctx
    }

    // Rebuild the engine graph at the track's native rate. Called from
    // the decode thread (openAll / audio track switch) before any buffer
    // of the new format is scheduled; graph surgery runs on main.
    // Node is stopped here; scheduleAudio restarts play/pause per state,
    // and resetAfterSeek (track switch) also stops/resets the node.
    func configureAudioEngine(rate: Int) {
        let apply = { [self] in
            if engineConfigured && audioOutputRate == Double(rate) { return }
            let fmt = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 2)!
            suppressConfigChangeUntil = Date().addingTimeInterval(1.5)
            node.stop()
            if engine.isRunning { engine.stop() }
            if preferredOutputDeviceUID != nil { _ = applyPreferredOutputDevice() }
            engine.disconnectNodeOutput(node)
            engine.disconnectNodeOutput(timePitch)
            audioFormat = fmt
            audioOutputRate = Double(rate)
            engine.connect(node, to: timePitch, format: fmt)
            engine.connect(timePitch, to: engine.mainMixerNode, format: fmt)
            timePitch.rate = speed
            node.volume = volume
            engineConfigured = true
            try? engine.start()
            print("RyuMetal audio engine -> stereo float32 \(rate) Hz"); fflush(stdout)
        }
        if Thread.isMainThread { apply() }
        else { DispatchQueue.main.sync(execute: apply) }
    }

    func setupSwr() {
        discardPendingAudio() // old rate/track samples are not schedulable
        if let old = swr { var o: OpaquePointer? = old; swr_free(&o); swr = nil }
        guard let aCtx else { hasAudio = false; return }
        let inRate = Int(aCtx.pointee.sample_rate)
        guard inRate > 0, aCtx.pointee.ch_layout.nb_channels > 0,
              aCtx.pointee.sample_fmt != AV_SAMPLE_FMT_NONE else { hasAudio = false; return }
        // Native rate preserved; resample only outside 8k-192k.
        let outRate = min(max(inRate, 8000), 192000)
        configureAudioEngine(rate: outRate)
        var outLayout = AVChannelLayout(); av_channel_layout_default(&outLayout, 2)
        var inLayout = aCtx.pointee.ch_layout
        var swrPtr: OpaquePointer?
        let r = swr_alloc_set_opts2(&swrPtr, &outLayout, AV_SAMPLE_FMT_FLT, Int32(outRate),
                                    &inLayout, aCtx.pointee.sample_fmt,
                                    aCtx.pointee.sample_rate, 0, nil)
        if r >= 0, let s = swrPtr {
            // Proper stereo downmix, explicit (was implicit defaults):
            // center/surround at -3dB (0.7071) into L/R, LFE at unity
            // (preserves the 5.1 balance already verified by ear), and
            // rematrix normalization to max 1.0 so summed channels cannot
            // clip the float output. Float32 output: no dither needed.
            av_opt_set_double(UnsafeMutableRawPointer(s), "center_mix_level", 0.70710678, 0)
            av_opt_set_double(UnsafeMutableRawPointer(s), "surround_mix_level", 0.70710678, 0)
            av_opt_set_double(UnsafeMutableRawPointer(s), "lfe_mix_level", 1.0, 0)
            av_opt_set_double(UnsafeMutableRawPointer(s), "rematrix_maxval", 1.0, 0)
            if swr_init(s) >= 0 { swr = s; hasAudio = true }
            else { var o: OpaquePointer? = s; swr_free(&o); hasAudio = false }
        } else { hasAudio = false }
    }

    func openAll() -> Bool {
        // Attachment streams (fonts/cover art in MKV) have no codec;
        // avformat_find_stream_info warns per attachment ("Could not
        // find codec parameters ... unknown codec" + probesize hint),
        // flooding the terminal on font-heavy anime MKVs. Errors
        // still print; RyuMetal's own stream log covers the rest.
        av_log_set_level(AV_LOG_ERROR)
        var f: UnsafeMutablePointer<AVFormatContext>?
        if avformat_open_input(&f, path, nil, nil) < 0 { return false }
        fmt = f
        if avformat_find_stream_info(fmt, nil) < 0 { return false }
        // Normalize timeline: MP4 edit lists / TS can carry a nonzero
        // container start_time; video/audio/subtitle/chapter PTS all sit
        // on that absolute timeline while clock/seek/UI expect 0-based.
        // Subtract it everywhere (seek adds it back for av_seek_frame).
        if let fmt, fmt.pointee.start_time != Int64(bitPattern: 0x8000_0000_0000_0000) {
            let off = Double(fmt.pointee.start_time) / Double(AV_TIME_BASE)
            if off.isFinite, abs(off) < 86400 { timelineOffset = off }
        }
        if timelineOffset != 0 {
            print("RyuMetal timeline offset \(timelineOffset)s (container start_time)"); fflush(stdout)
        }
        if let fmt, fmt.pointee.duration > 0 { duration = Double(fmt.pointee.duration) / Double(AV_TIME_BASE) }
        parseChapters()
        vStream = pickStream(type: AVMEDIA_TYPE_VIDEO)
        aStream = pickStream(type: AVMEDIA_TYPE_AUDIO)
        sStream = pickStream(type: AVMEDIA_TYPE_SUBTITLE)
        // Resume: restore saved track choices when still valid
        if let pref = preferredAudioTrack, pref >= 0,
           let st = fmt?.pointee.streams?[pref], st.pointee.codecpar?.pointee.codec_type == AVMEDIA_TYPE_AUDIO {
            aStream = pref
        }
        if let pref = preferredSubtitleTrack {
            if pref < 0 { sStream = -1 }
            else if let st = fmt?.pointee.streams?[pref], st.pointee.codecpar?.pointee.codec_type == AVMEDIA_TYPE_SUBTITLE {
                sStream = pref
            }
        }
        detectHDR()
        guard vStream >= 0, let fmt else { return false }
        vTimeBase = fmt.pointee.streams![vStream]!.pointee.time_base
        if aStream >= 0 { aTimeBase = fmt.pointee.streams![aStream]!.pointee.time_base }
        if sStream >= 0 { sTimeBase = fmt.pointee.streams![sStream]!.pointee.time_base }
        vCtx = openCodec(stream: vStream, hw: true) ?? openCodec(stream: vStream, hw: false)
        guard vCtx != nil else { return false }
        aCtx = openCodec(stream: aStream, hw: false)
        hasAudio = aCtx != nil
        sCtx = openCodec(stream: sStream, hw: false)
        setupSwr()
        // log every stream + build UI track lists
        var aTracks: [TrackInfo] = []
        var sTracks: [TrackInfo] = []
        for i in 0..<Int(fmt.pointee.nb_streams) {
            guard let st = fmt.pointee.streams?[i], let par = st.pointee.codecpar else { continue }
            let lang = streamLanguage(st)
            let title = streamTitle(st)
            let name = codecName(par.pointee.codec_id)
            print("RyuMetal stream \(i): type=\(par.pointee.codec_type.rawValue) codec=\(name) lang=\(lang) title=\(title)")
            let labelParts = [lang.isEmpty ? nil : lang, title.isEmpty ? nil : title, name].compactMap { $0 }
            let label = "#\(i) " + labelParts.joined(separator: " · ")
            if par.pointee.codec_type == AVMEDIA_TYPE_AUDIO {
                aTracks.append(TrackInfo(index: i, label: label, isTextSubtitle: false))
            } else if par.pointee.codec_type == AVMEDIA_TYPE_SUBTITLE {
                let rank = subtitleCodecRank(par.pointee.codec_id)
                sTracks.append(TrackInfo(index: i,
                                         label: label + (rank == 2 ? " (bitmap, unsupported)" : ""),
                                         isTextSubtitle: rank == 0))
            }
        }
        lock.lock(); audioTracks = aTracks; subtitleTracks = sTracks; lock.unlock()
        refreshStatsMetadata()
        print("RyuMetal open v=\(vStream) a=\(aStream) s=\(sStream) dur=\(duration) hw=\(hwDevice != nil)")
        if sStream >= 0, let st = fmt.pointee.streams?[sStream], let par = st.pointee.codecpar,
           subtitleCodecRank(par.pointee.codec_id) == 2 {
            print("RyuMetal WARNING: chosen subtitle stream \(sStream) is bitmap (\(codecName(par.pointee.codec_id))); no text will render")
        }
        fflush(stdout)
        return true
    }

    func parseChapters() {
        guard let fmt, fmt.pointee.nb_chapters > 0, let list = fmt.pointee.chapters else { return }
        var out: [ChapterInfo] = []
        for i in 0..<Int(fmt.pointee.nb_chapters) {
            guard let ch = list[i] else { continue }
            let tb = ch.pointee.time_base
            guard tb.den > 0 else { continue }
            let scale = Double(tb.num) / Double(tb.den)
            let start = max(0, Double(ch.pointee.start) * scale - timelineOffset)
            var end = Double(ch.pointee.end) * scale - timelineOffset
            guard start.isFinite, start >= 0 else { continue }
            if !end.isFinite || end <= start { end = duration > start ? duration : start }
            var title = ""
            if let e = av_dict_get(ch.pointee.metadata, "title", nil, 0), let v = e.pointee.value {
                title = String(cString: v).trimmingCharacters(in: .whitespaces)
            }
            out.append(ChapterInfo(title: title.isEmpty ? "Chapter \(out.count + 1)" : title,
                                   start: start, end: end))
        }
        out.sort { $0.start < $1.start }
        lock.lock(); chapters = out; lock.unlock()
        print("RyuMetal chapters \(out.count): " + out.map { "\(Int($0.start))s \($0.title)" }.joined(separator: " | "))
        fflush(stdout)
    }

    func detectHDR() {
        guard let fmt, vStream >= 0, let st = fmt.pointee.streams?[vStream],
              let par = st.pointee.codecpar else { return }
        let trc = par.pointee.color_trc
        let prim = par.pointee.color_primaries
        isHLG = trc == AVCOL_TRC_ARIB_STD_B67
        isHDR = trc == AVCOL_TRC_SMPTE2084 || isHLG
            || (prim == AVCOL_PRI_BT2020 && par.pointee.bits_per_raw_sample >= 10
                && trc != AVCOL_TRC_BT709 && trc != AVCOL_TRC_UNSPECIFIED)
        // Side data: DV config + mastering display peak
        if let side = par.pointee.coded_side_data {
            for i in 0..<Int(par.pointee.nb_coded_side_data) {
                let sd = side.advanced(by: i).pointee
                if sd.type == AV_PKT_DATA_DOVI_CONF, let data = sd.data {
                    let cfg = data.withMemoryRebound(to: AVDOVIDecoderConfigurationRecord.self, capacity: 1) { $0.pointee }
                    dvProfile = Int(cfg.dv_profile)
                    isHDR = true
                }
                if sd.type == AV_PKT_DATA_MASTERING_DISPLAY_METADATA, let data = sd.data {
                    let md = data.withMemoryRebound(to: AVMasteringDisplayMetadata.self, capacity: 1) { $0.pointee }
                    if md.has_luminance != 0, md.max_luminance.den > 0 {
                        peakNits = Double(md.max_luminance.num) / Double(md.max_luminance.den)
                    }
                }
            }
        }
        if isHDR {
            let label = dvProfile >= 0 ? "Dolby Vision P\(dvProfile) (RPU)"
                        : isHLG ? "HLG" : "HDR10"
            print("RyuMetal HDR: \(label) peak=\(peakNits) trc=\(trc.rawValue) prim=\(prim.rawValue)")
            fflush(stdout)
            DispatchQueue.main.async { [weak self] in self?.onHDRDetected?(label) }
        }
    }

    func ptsSeconds(_ ts: Int64, _ tb: AVRational) -> Double {
        if ts == Int64(bitPattern: 0x8000_0000_0000_0000) { return -1 } // AV_NOPTS_VALUE
        return Double(av_rescale_q(ts, tb, AVRational(num: 1, den: 1_000_000))) / 1_000_000.0
    }


    // Dolby Vision RPU per-frame metadata (AV_FRAME_DATA_DOVI_METADATA).
    // Struct layout per libavutil/dovi_meta.h: AVDOVIMetadata holds offsets to
    // header/mapping/color + ext blocks; helpers av_dovi_get_* / av_dovi_find_level.
    // PQ fields are 12-bit codes (divide 4095). Trim decoding per
    // ETSI TS 103 572 / ST 2094-10: slope/power = 0.5 + code/4096
    // (range 0.5...1.5, neutral 1), offset/chroma/saturation =
    // code/4096 - 0.5 (range -0.5...0.5, neutral 0). The old
    // code/2048 decode doubled every trim's deviation.
    func extractDOVI(_ frame: UnsafeMutablePointer<AVFrame>) -> DOVIParams {
        var out = DOVIParams()
        guard let sd = av_frame_get_side_data(frame, AV_FRAME_DATA_DOVI_METADATA),
              let data = sd.pointee.data else {
            if dvProfile >= 0 && !rpuMissingLogged {
                rpuMissingLogged = true
                print("RyuMetal DV: no RPU side data on frame (hw decode may strip it); HDR10 base only")
                fflush(stdout)
            }
            return out
        }
        let meta = data.withMemoryRebound(to: AVDOVIMetadata.self, capacity: 1) { $0 }
        out.hasRPU = true
        isHDR = true
        if let color = av_dovi_get_color(meta) {
            out.sourceMinPQ = Float(color.pointee.source_min_pq) / 4095.0
            out.sourceMaxPQ = Float(color.pointee.source_max_pq) / 4095.0
        }
        if let l1 = av_dovi_find_level(meta, 1) {
            out.l1MinPQ = Float(l1.pointee.l1.min_pq) / 4095.0
            out.l1MaxPQ = Float(l1.pointee.l1.max_pq) / 4095.0
            out.l1AvgPQ = Float(l1.pointee.l1.avg_pq) / 4095.0
        }
        // Prefer L8 (extended trim), fall back to L2. Multiple L2/L8 may exist
        // for different targets; av_dovi_find_level returns the first.
        if let l8 = av_dovi_find_level(meta, 8) {
            out.trimSlope = 0.5 + Float(l8.pointee.l8.trim_slope) / 4096.0
            out.trimOffset = Float(l8.pointee.l8.trim_offset) / 4096.0 - 0.5
            out.trimPower = 0.5 + Float(l8.pointee.l8.trim_power) / 4096.0
            out.trimChroma = Float(l8.pointee.l8.trim_chroma_weight) / 4096.0 - 0.5
            out.trimSaturation = Float(l8.pointee.l8.trim_saturation_gain) / 4096.0 - 0.5
        } else if let l2 = av_dovi_find_level(meta, 2) {
            out.targetMaxPQ = Float(l2.pointee.l2.target_max_pq) / 4095.0
            out.trimSlope = 0.5 + Float(l2.pointee.l2.trim_slope) / 4096.0
            out.trimOffset = Float(l2.pointee.l2.trim_offset) / 4096.0 - 0.5
            out.trimPower = 0.5 + Float(l2.pointee.l2.trim_power) / 4096.0
            out.trimChroma = Float(l2.pointee.l2.trim_chroma_weight) / 4096.0 - 0.5
            out.trimSaturation = Float(l2.pointee.l2.trim_saturation_gain) / 4096.0 - 0.5
        }
        if let l10 = av_dovi_find_level(meta, 10), l10.pointee.l10.target_max_pq > 0 {
            out.targetMaxPQ = Float(l10.pointee.l10.target_max_pq) / 4095.0
        }
        // Profile 5 polynomial reshaping (MMR pieces -> identity, logged once).
        if dvProfile == 5, let header = av_dovi_get_header(meta),
           let mapping = av_dovi_get_mapping(meta) {
            let blDepth = max(8, Int(header.pointee.bl_bit_depth))
            let pivotScale = Float((1 << blDepth) - 1)
            let coefScale = Float(1 << Int(header.pointee.coef_log2_denom))
            let curves = [mapping.pointee.curves.0, mapping.pointee.curves.1, mapping.pointee.curves.2]
            var anyPoly = false
            for ch in 0..<3 {
                let c = curves[ch]
                let np = min(9, max(0, Int(c.num_pivots)))
                out.numPivots[ch] = Int32(np)
                let piv = [c.pivots.0,c.pivots.1,c.pivots.2,c.pivots.3,c.pivots.4,
                           c.pivots.5,c.pivots.6,c.pivots.7,c.pivots.8]
                for i in 0..<9 { out.pivots[ch*9+i] = Float(piv[i]) / pivotScale }
                let methods = [c.mapping_idc.0,c.mapping_idc.1,c.mapping_idc.2,c.mapping_idc.3,
                               c.mapping_idc.4,c.mapping_idc.5,c.mapping_idc.6,c.mapping_idc.7]
                let coefs = [c.poly_coef.0,c.poly_coef.1,c.poly_coef.2,c.poly_coef.3,
                             c.poly_coef.4,c.poly_coef.5,c.poly_coef.6,c.poly_coef.7]
                for piece in 0..<8 {
                    if methods[piece] == AV_DOVI_MAPPING_POLYNOMIAL {
                        anyPoly = true
                        out.polyCoef[(ch*8+piece)*3+0] = Float(coefs[piece].0) / coefScale
                        out.polyCoef[(ch*8+piece)*3+1] = Float(coefs[piece].1) / coefScale
                        out.polyCoef[(ch*8+piece)*3+2] = Float(coefs[piece].2) / coefScale
                    } else {
                        // MMR unsupported: identity for this piece
                        out.polyCoef[(ch*8+piece)*3+0] = 0
                        out.polyCoef[(ch*8+piece)*3+1] = 1
                        out.polyCoef[(ch*8+piece)*3+2] = 0
                        if rpuLogCount == 0 { print("RyuMetal DV: MMR reshaping piece ch\(ch) p\(piece) -> identity (unsupported)") }
                    }
                }
            }
            out.reshapeEnabled = anyPoly ? 1 : 0
        }
        if rpuLogCount < 8 {
            rpuLogCount += 1
            print("RyuMetal RPU #\(rpuLogCount): srcPQ \(out.sourceMinPQ)-\(out.sourceMaxPQ) L1 min/max/avg \(out.l1MinPQ)/\(out.l1MaxPQ)/\(out.l1AvgPQ) targetMaxPQ \(out.targetMaxPQ) trim slope \(out.trimSlope) off \(out.trimOffset) pow \(out.trimPower) reshape \(out.reshapeEnabled)")
            fflush(stdout)
        }
        return out
    }

    // MARK: frame conversion
    static func fourCC(_ t: OSType) -> String {
        let bytes = [UInt8((t >> 24) & 0xff), UInt8((t >> 16) & 0xff),
                     UInt8((t >> 8) & 0xff), UInt8(t & 0xff)]
        return String(bytes: bytes.map { (32...126).contains($0) ? $0 : 63 },
                      encoding: .ascii) ?? "????"
    }
    func logDecodePath(zeroCopy: Bool, _ detail: String) {
        lock.lock(); statZeroCopy = zeroCopy; lock.unlock()
        if zeroCopyLogCount < 3 {
            zeroCopyLogCount += 1
            print("RyuMetal decode path: \(zeroCopy ? "zero-copy" : "copy") \(detail)")
            fflush(stdout)
        }
    }
    func convertVideo(_ frame: UnsafeMutablePointer<AVFrame>) -> VideoFrame? {
        let dovi = extractDOVI(frame)
        // Zero-copy: FFmpeg VideoToolbox frames carry the CVPixelBuffer in
        // data[3]. Retain it in the VideoFrame; the renderer wraps its
        // IOSurface planes as Metal textures (CVMetalTextureCache), so
        // there is no av_hwframe_transfer_data, no plane copy, no upload.
        // Any format/dimension mismatch falls through to the copy path.
        if frame.pointee.format == AV_PIX_FMT_VIDEOTOOLBOX.rawValue {
            let w = Int(frame.pointee.width), h = Int(frame.pointee.height)
            if frame.pointee.color_trc == AVCOL_TRC_SMPTE2084 { isHDR = true; isHLG = false }
            if frame.pointee.color_trc == AVCOL_TRC_ARIB_STD_B67 { isHDR = true; isHLG = true }
            lock.lock(); let zcDisabled = zeroCopyDisabled; lock.unlock()
            if zeroCopyEnabled, !zcDisabled, w > 0, h > 0,
               frame.pointee.crop_left == 0, frame.pointee.crop_top == 0,
               let pbPtr = frame.pointee.data.3 {
                // data[3] is a borrowed CVPixelBufferRef owned by the
                // AVFrame; takeUnretainedValue + storing it in the
                // VideoFrame retains it past av_frame_unref.
                let pb = Unmanaged<CVPixelBuffer>
                    .fromOpaque(UnsafeRawPointer(pbPtr)).takeUnretainedValue()
                let fmt = CVPixelBufferGetPixelFormatType(pb)
                let p010Limited = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                let supported: Bool
                if isHDR {
                    // Tone-map kernel assumes limited-range P010 BT.2020.
                    supported = fmt == p010Limited
                } else {
                    supported = fmt == p010Limited
                        || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
                        || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                        || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                        || fmt == kCVPixelFormatType_32BGRA
                }
                let planesOK = fmt == kCVPixelFormatType_32BGRA
                    ? CVPixelBufferGetPlaneCount(pb) <= 1
                    : CVPixelBufferGetPlaneCount(pb) >= 2
                        && CVPixelBufferGetWidthOfPlane(pb, 0) >= w
                        && CVPixelBufferGetHeightOfPlane(pb, 0) >= h
                        && CVPixelBufferGetWidthOfPlane(pb, 1) >= (w + 1) / 2
                        && CVPixelBufferGetHeightOfPlane(pb, 1) >= (h + 1) / 2
                if supported, planesOK,
                   CVPixelBufferGetWidth(pb) >= w, CVPixelBufferGetHeight(pb) >= h {
                    var pts = ptsSeconds(frame.pointee.best_effort_timestamp, vTimeBase)
                    if pts < 0 { pts = ptsSeconds(frame.pointee.pts, vTimeBase) }
                    if pts >= 0 { pts = max(0, pts - timelineOffset) }
                    let matrix: Int32
                    switch frame.pointee.colorspace {
                    case AVCOL_SPC_BT2020_NCL, AVCOL_SPC_BT2020_CL: matrix = 2
                    case AVCOL_SPC_BT709: matrix = 1
                    case AVCOL_SPC_SMPTE170M, AVCOL_SPC_BT470BG: matrix = 0
                    default: matrix = isHDR ? 2 : (w >= 1280 || h >= 720 ? 1 : 0)
                    }
                    let fullRange = fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
                        || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                        || frame.pointee.color_range == AVCOL_RANGE_JPEG
                    logDecodePath(zeroCopy: true,
                        "\(Self.fourCC(fmt)) \(w)x\(h) buf=\(CVPixelBufferGetWidth(pb))x\(CVPixelBufferGetHeight(pb)) hdr=\(isHDR)")
                    return VideoFrame(pts: max(0, pts), width: w, height: h, bgra: Data(),
                                      pixelBuffer: pb, pixelFormat: fmt,
                                      colorMatrix: matrix, fullRange: fullRange,
                                      isHDR: isHDR, isHLG: isHLG,
                                      peakNits: peakNits, dovi: dovi)
                }
                logDecodePath(zeroCopy: false,
                    "unsupported VT format \(Self.fourCC(fmt)) hdr=\(isHDR) planesOK=\(planesOK)")
            } else {
                logDecodePath(zeroCopy: false,
                    "VT frame, zeroCopyEnabled=\(zeroCopyEnabled) disabled=\(zcDisabled)")
            }
        } else {
            logDecodePath(zeroCopy: false, "software decode fmt=\(frame.pointee.format)")
        }
        var src = frame
        var hwFrame: UnsafeMutablePointer<AVFrame>?
        if frame.pointee.format == AV_PIX_FMT_VIDEOTOOLBOX.rawValue {
            guard let sw = av_frame_alloc() else { return nil }
            if av_hwframe_transfer_data(sw, frame, 0) < 0 { var s: UnsafeMutablePointer<AVFrame>? = sw; av_frame_free(&s); return nil }
            sw.pointee.pts = frame.pointee.pts
            sw.pointee.best_effort_timestamp = frame.pointee.best_effort_timestamp
            hwFrame = sw; src = sw
        }
        defer { if hwFrame != nil { var s = hwFrame; av_frame_free(&s) } }
        let w = Int(src.pointee.width), h = Int(src.pointee.height)
        guard w > 0, h > 0 else { return nil }
        // Per-frame metadata can refine container-level detection
        if src.pointee.color_trc == AVCOL_TRC_SMPTE2084 { isHDR = true; isHLG = false }
        if src.pointee.color_trc == AVCOL_TRC_ARIB_STD_B67 { isHDR = true; isHLG = true }
        let fmtPix = AVPixelFormat(rawValue: src.pointee.format)
        var pts = ptsSeconds(src.pointee.best_effort_timestamp, vTimeBase)
        if pts < 0 { pts = ptsSeconds(src.pointee.pts, vTimeBase) }
        if pts >= 0 { pts = max(0, pts - timelineOffset) }
        // HDR planar fast path: P010 (VideoToolbox 10-bit output) planes are
        // copied tight (stride strip only, ~18MB at 4K vs 62MB RGBA64) and
        // uploaded as r16/rg16 textures; YUV->RGB2020 + RPU tone map is one
        // Metal pass. This was the 22ms decode-CPU bottleneck at 4K.
        if checkpointConvert < 3 {
            checkpointConvert += 1
            print("RyuMetal checkpoint convert #\(checkpointConvert) \(w)x\(h) fmt=\(src.pointee.format) linesize=\(src.pointee.linesize.0)/\(src.pointee.linesize.1) hdr=\(isHDR)"); fflush(stdout)
        }
        if isHDR, fmtPix == AV_PIX_FMT_P010LE,
           Int(src.pointee.linesize.0) >= w * 2,
           Int(src.pointee.linesize.1) >= ((w + 1) / 2) * 4,
           let ySrc = src.pointee.data.0, let uvSrc = src.pointee.data.1 {
            let uvW = (w + 1) / 2, uvH = (h + 1) / 2
            var yData = Data(count: w * h * 2)
            var uvData = Data(count: uvW * uvH * 4)
            yData.withUnsafeMutableBytes { raw in
                let dst = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
                for row in 0..<h {
                    memcpy(dst.advanced(by: row * w * 2),
                           ySrc.advanced(by: row * Int(src.pointee.linesize.0)), w * 2)
                }
            }
            uvData.withUnsafeMutableBytes { raw in
                let dst = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
                for row in 0..<uvH {
                    memcpy(dst.advanced(by: row * uvW * 4),
                           uvSrc.advanced(by: row * Int(src.pointee.linesize.1)), uvW * 4)
                }
            }
            return VideoFrame(pts: max(0, pts), width: w, height: h, bgra: Data(),
                              yPlane: yData, uvPlane: uvData,
                              isHDR: true, isHLG: isHLG, peakNits: peakNits, dovi: dovi)
        }
        // HDR fallback (non-P010, e.g. software yuv420p10): RGBA64LE via
        // swscale, tone mapping in Metal. SDR path unchanged (BGRA8).
        let dstFmt = isHDR ? AV_PIX_FMT_RGBA64LE : AV_PIX_FMT_BGRA
        let bytesPerPixel = isHDR ? 8 : 4
        if sws == nil || swsSrcFmt != fmtPix || swsW != w || swsH != h || swsDstFmt != dstFmt {
            if let old = sws { sws_freeContext(old) }
            sws = sws_getContext(Int32(w), Int32(h), fmtPix, Int32(w), Int32(h),
                                 dstFmt, Int32(bitPattern: (isHDR ? SWS_FAST_BILINEAR : SWS_BILINEAR).rawValue), nil, nil, nil)
            if isHDR, let sws {
                // Keep BT.2020 primaries + PQ/HLG transfer in RGB values;
                // shader does EOTF, gamut conversion and tone mapping.
                sws_setColorspaceDetails(sws,
                    sws_getCoefficients(SWS_CS_BT2020), 0,
                    sws_getCoefficients(SWS_CS_BT2020), 1, 0, 1 << 16, 1 << 16)
            }
            swsSrcFmt = fmtPix; swsW = w; swsH = h; swsDstFmt = dstFmt
        }
        guard let sws else { return nil }
        var data = Data(count: w * h * bytesPerPixel)
        let srcData: [UnsafePointer<UInt8>?] = [
            src.pointee.data.0.map { UnsafePointer($0) },
            src.pointee.data.1.map { UnsafePointer($0) },
            src.pointee.data.2.map { UnsafePointer($0) },
            src.pointee.data.3.map { UnsafePointer($0) },
        ]
        let srcStride: [Int32] = [src.pointee.linesize.0, src.pointee.linesize.1,
                                  src.pointee.linesize.2, src.pointee.linesize.3]
        data.withUnsafeMutableBytes { raw in
            var dst: [UnsafeMutablePointer<UInt8>?] = [raw.baseAddress?.assumingMemoryBound(to: UInt8.self), nil, nil, nil]
            var dstStride: [Int32] = [Int32(w * bytesPerPixel), 0, 0, 0]
            _ = sws_scale(sws, srcData, srcStride, 0, Int32(h), &dst, &dstStride)
        }
        return VideoFrame(pts: max(0, pts), width: w, height: h, bgra: data,
                          isHDR: isHDR, isHLG: isHLG, peakNits: peakNits, dovi: dovi)
    }

    func scheduleAudio(_ frame: UnsafeMutablePointer<AVFrame>) {
        guard let swr, hasAudio else { return }
        let inSamples = Int(frame.pointee.nb_samples)
        guard inSamples > 0, inSamples < 1_000_000 else { return }
        if checkpointAudio < 3 {
            checkpointAudio += 1
            print("RyuMetal checkpoint audio #\(checkpointAudio) samples=\(inSamples) fmt=\(frame.pointee.format) ch=\(frame.pointee.ch_layout.nb_channels) rate=\(frame.pointee.sample_rate)"); fflush(stdout)
        }
        let outCapacity = max(1, Int(swr_get_out_samples(swr, Int32(inSamples)))) + 64
        var pcm = Data(count: outCapacity * 2 * 4) // stereo float32 interleaved
        var produced = 0
        pcm.withUnsafeMutableBytes { raw in
            var outPtrs: [UnsafeMutablePointer<UInt8>?] = [raw.baseAddress?.assumingMemoryBound(to: UInt8.self)]
            // Planar formats (eac3/aac fltp) need one pointer PER CHANNEL.
            // Passing only data.0/data.1 made swr_convert read past the
            // array for 5.1 eac3 (6 planes) -> segfault. Use extended_data
            // with the real channel count; packed formats use 1 pointer.
            let chCount = max(1, Int(frame.pointee.ch_layout.nb_channels))
            let planar = av_sample_fmt_is_planar(AVSampleFormat(rawValue: frame.pointee.format)) != 0
            var inPtrs: [UnsafePointer<UInt8>?] = []
            if planar, let ext = frame.pointee.extended_data {
                for c in 0..<chCount { inPtrs.append(ext[c].map { UnsafePointer($0) }) }
            } else {
                inPtrs = [frame.pointee.data.0.map { UnsafePointer($0) }]
            }
            guard inPtrs.allSatisfy({ $0 != nil }) else { produced = 0; return }
            produced = Int(swr_convert(swr, &outPtrs, Int32(outCapacity), inPtrs, Int32(inSamples)))
        }
        guard produced > 0, produced <= outCapacity else { return }
        var pts = ptsSeconds(frame.pointee.best_effort_timestamp, aTimeBase)
        if pts < 0 { pts = ptsSeconds(frame.pointee.pts, aTimeBase) }
        if pts >= 0 { pts = max(0, pts - timelineOffset) }
        if paused && pts < wallBasePTS - 0.05 { return } // paused-seek preroll: pre-target audio
        if pendingAudioPTS == nil { pendingAudioPTS = max(0, pts) }
        pendingAudio.append(pcm.prefix(produced * 2 * 4))
        pendingAudioFrames += produced
        // ~0.5s batches; ~0.1s for the first batch after (re)start so
        // audio clock starts promptly after open/seek/track switch.
        let threshold = Int(audioOutputRate * (audioBasePTS == nil ? 0.1 : 0.5))
        if pendingAudioFrames >= threshold { flushAudioBatch() }
    }

    /// Schedule the accumulated batch as one AVAudioPCMBuffer.
    /// Decode thread only (scheduleAudio / EOF / queue-full stall).
    func flushAudioBatch() {
        let frames = pendingAudioFrames
        guard frames > 0, let pts = pendingAudioPTS else { return }
        let pcm = pendingAudio
        pendingAudio = Data(); pendingAudioFrames = 0; pendingAudioPTS = nil
        guard let buffer = AVAudioPCMBuffer(pcmFormat: audioFormat,
                                            frameCapacity: AVAudioFrameCount(frames)) else { return }
        buffer.frameLength = AVAudioFrameCount(frames)
        pcm.withUnsafeBytes { raw in
            let flt = raw.baseAddress!.assumingMemoryBound(to: Float.self)
            for ch in 0..<2 {
                guard let dst = buffer.floatChannelData?[ch] else { continue }
                for i in 0..<frames { dst[i] = flt[i * 2 + ch] }
            }
        }
        lock.lock()
        if audioBasePTS == nil {
            audioBasePTS = pts
            audioStartSample = 0
            scheduledSamples = 0
            node.volume = volume
            if paused { node.pause() } else { node.play() }
            if !paused { wallBasePTS = audioBasePTS! }
            wallStart = Date()
        }
        scheduledSamples += Int64(frames)
        lock.unlock()
        node.scheduleBuffer(buffer, completionHandler: nil)
    }

    func discardPendingAudio() {
        pendingAudio = Data(); pendingAudioFrames = 0; pendingAudioPTS = nil
    }

    func stripASS(_ raw: String) -> String {
        var text = raw
        if text.hasPrefix("Dialogue:") {
            // script line: "Dialogue: layer,start,end,style,name,ml,mr,mv,effect,text"
            let parts = text.split(separator: ",", maxSplits: 9, omittingEmptySubsequences: false)
            if parts.count == 10 { text = String(parts[9]) }
        } else {
            // libavcodec ASS rect format (the common case):
            // "ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text"
            let parts = text.split(separator: ",", maxSplits: 8, omittingEmptySubsequences: false)
            if parts.count == 9, Int(parts[0]) != nil, Int(parts[1]) != nil {
                text = String(parts[8])
            }
        }
        text = text.replacingOccurrences(of: "\\N", with: "\n")
                   .replacingOccurrences(of: "\\n", with: "\n")
                   .replacingOccurrences(of: "\\h", with: " ")
        // Remove {...} override tags only (contents start with '\':
        // {\an8}, {\pos(...)}, {\fad(...)} positioning/style codes from
        // ASS/mov_text). Braces that are real dialogue stay.
        var out = ""
        var rest = Substring(text)
        while let open = rest.firstIndex(of: "{") {
            out += rest[..<open]
            let after = rest[rest.index(after: open)...]
            if after.first == "\\", let close = after.firstIndex(of: "}") {
                rest = after[after.index(after: close)...]
            } else {
                out.append("{")
                rest = after
            }
        }
        out += rest
        return cleanSubtitleText(stripHTMLTags(out))
    }

    func stripHTMLTags(_ raw: String) -> String {
        // SRT/WebVTT inline tags: <i>, <b>, <font ...>, etc.
        var out = ""
        var inTag = false
        for ch in raw {
            if ch == "<" { inTag = true }
            else if ch == ">" { inTag = false }
            else if !inTag { out.append(ch) }
        }
        return out
    }

    // Final cleanup for every cue source (mov_text tx3g especially):
    // BOM / zero-width / control chars, HTML entities, unicode spaces,
    // tabs and runs of whitespace, blank lines. Each line is trimmed so
    // leading spaces can't shove a centred line off the left edge.
    func cleanSubtitleText(_ raw: String) -> String {
        var text = raw
        for (entity, ch) in [("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"),
                             ("&gt;", ">"), ("&quot;", "\""), ("&apos;", "'"),
                             ("&#39;", "'"), ("&hellip;", "…")] {
            text = text.replacingOccurrences(of: entity, with: ch)
        }
        var scalars = String.UnicodeScalarView()
        for sc in text.unicodeScalars {
            switch sc.value {
            case 0xFEFF, 0x200B, 0x200C, 0x200D, 0x2060, 0x00AD: continue // BOM/ZW/soft hyphen
            case 0x00A0, 0x2000...0x200A, 0x202F, 0x205F, 0x3000: scalars.append(" ")
            case 0x0A, 0x0D: scalars.append("\n")
            case 0x09: scalars.append(" ")
            case 0x00...0x1F, 0x7F...0x9F: continue // other controls
            default: scalars.append(sc)
            }
        }
        text = String(scalars)
        let lines = text.components(separatedBy: "\n").map { line in
            line.split(whereSeparator: { $0 == " " }).joined(separator: " ")
        }.filter { !$0.isEmpty }
        return lines.joined(separator: "\n")
    }

    // mov_text (tx3g) marks cue end with an EMPTY sample between cues.
    // Truncate any cue still open at that time instead of letting it
    // linger to its packet-duration / fallback end (sync drift).
    func endCues(at t: Double) {
        lock.lock()
        for i in cues.indices where cues[i].start < t && cues[i].end > t {
            cues[i].end = t
        }
        lock.unlock()
    }

    func handleSubtitle(_ pkt: UnsafeMutablePointer<AVPacket>) {
        guard let sCtx else { return }
        var pktStart = ptsSeconds(pkt.pointee.pts, sTimeBase)
        if pktStart < 0 { pktStart = ptsSeconds(pkt.pointee.dts, sTimeBase) }
        if pktStart >= 0 { pktStart = max(0, pktStart - timelineOffset) }
        var sub = AVSubtitle()
        var got: Int32 = 0
        let r = avcodec_decode_subtitle2(sCtx, &sub, &got, pkt)
        guard r >= 0, got != 0 else {
            if pktStart >= 0 { endCues(at: pktStart) } // empty sample = cue end
            if subLogCount < 5 {
                subLogCount += 1
                print("RyuMetal sub: decode r=\(r) got=\(got) stream=\(sStream)"); fflush(stdout)
            }
            return
        }
        defer { avsubtitle_free(&sub) }
        var start = pktStart
        if start < 0 { start = 0 }
        // start_display_time is relative ms; decoders that already bake
        // it into pts leave it 0. Cap it so a bogus value can't shift
        // the cue seconds away from the dialogue.
        let startDisp = Double(sub.start_display_time) / 1000.0
        if startDisp > 0 && startDisp < 2 { start += startDisp }
        // End time, most reliable source first: packet duration, then
        // end_display_time (ms, relative; some decoders leave 0 or huge).
        var end = start + 4
        let pktDur = ptsSeconds(pkt.pointee.duration, sTimeBase)
        if pktDur > 0.1 && pktDur < 60 {
            end = start + pktDur
        } else if sub.end_display_time > 0 && sub.end_display_time < 60000 {
            end = start + Double(sub.end_display_time) / 1000.0
        }
        if end <= start { end = start + 4 }
        end = min(end, start + 30)
        var texts: [String] = []
        var rectTypes: [Int] = []
        guard sub.num_rects >= 0, sub.num_rects <= 16, sub.rects != nil else { return }
        for i in 0..<Int(sub.num_rects) {
            guard let rect = sub.rects?[i] else { continue }
            rectTypes.append(Int(rect.pointee.type.rawValue))
            switch rect.pointee.type {
            case SUBTITLE_ASS:
                if let a = rect.pointee.ass { texts.append(stripASS(String(cString: a))) }
                else if let t = rect.pointee.text { texts.append(stripASS(String(cString: t))) }
            case SUBTITLE_TEXT:
                if let t = rect.pointee.text { texts.append(cleanSubtitleText(stripHTMLTags(String(cString: t)))) }
                else if let a = rect.pointee.ass { texts.append(stripASS(String(cString: a))) }
            default:
                // bitmap rect: no text fields; try anyway, else ignore
                if let t = rect.pointee.text { texts.append(cleanSubtitleText(stripHTMLTags(String(cString: t)))) }
                else if let a = rect.pointee.ass { texts.append(stripASS(String(cString: a))) }
            }
        }
        let text = texts.filter { !$0.isEmpty }.joined(separator: "\n")
        if checkpointSubCue < 3 {
            checkpointSubCue += 1
            print("RyuMetal checkpoint subcue #\(checkpointSubCue) rects=\(sub.num_rects) types=\(rectTypes) len=\(text.count)"); fflush(stdout)
        }
        if subLogCount < 8 {
            subLogCount += 1
            print("RyuMetal sub cue stream=\(sStream) rects=\(sub.num_rects) types=\(rectTypes) start=\(start) end=\(end) clock=\(clock()) text=\"\(text.prefix(60))\"")
            fflush(stdout)
        }
        guard !text.isEmpty else { endCues(at: start); return }
        lock.lock()
        // A cue never outlives the next cue's start (mov_text packet
        // duration is often 0 or spans the gap to the next sample).
        for i in cues.indices where cues[i].start < start && cues[i].end > start {
            cues[i].end = start
        }
        cues.append(SubtitleCue(start: start, end: end, text: text))
        cues.sort { $0.start < $1.start }
        if cues.count > 400 { cues.removeFirst(cues.count - 400) }
        lock.unlock()
    }

    func resetAfterSeek() {
        if let vCtx { avcodec_flush_buffers(vCtx) }
        if let aCtx { avcodec_flush_buffers(aCtx) }
        if let sCtx { avcodec_flush_buffers(sCtx) }
        lock.lock()
        videoQueue.removeAll()
        cues.removeAll()
        audioBasePTS = nil
        finished = false
        ended = false
        lock.unlock()
        discardPendingAudio() // pre-seek samples must not leak into new position
        node.stop()
        if hasAudio { node.reset() }
    }

    func decodeLoop() {
        guard openAll(), let fmt else {
            print("RyuMetal: cannot open \(path)"); fflush(stdout); return
        }
        let pkt = av_packet_alloc()!
        let frame = av_frame_alloc()!
        defer {
            var p: UnsafeMutablePointer<AVPacket>? = pkt; av_packet_free(&p)
            var fr: UnsafeMutablePointer<AVFrame>? = frame; av_frame_free(&fr)
        }
        while true {
            lock.lock()
            while paused && prerollTarget == nil && !stopFlag && seekRequest == nil
                    && audioSwitchRequest == nil && subtitleSwitchRequest == nil { lock.wait() }
            if stopFlag { lock.unlock(); break }
            if audioSwitchRequest != nil || subtitleSwitchRequest != nil {
                let aSwitch = audioSwitchRequest; audioSwitchRequest = nil
                let sSwitch = subtitleSwitchRequest; subtitleSwitchRequest = nil
                activeFrameGeneration = seekGeneration
                lock.unlock()
                let target = max(0, clock() - 0.3)
                if let idx = aSwitch {
                    aStream = idx
                    var ac = aCtx; avcodec_free_context(&ac); aCtx = nil
                    aCtx = openCodec(stream: idx, hw: false)
                    if idx >= 0 { aTimeBase = fmt.pointee.streams![idx]!.pointee.time_base }
                    setupSwr()
                    print("RyuMetal audio track -> \(idx) ok=\(aCtx != nil)"); fflush(stdout)
                }
                if let idx = sSwitch {
                    sStream = idx
                    var sc = sCtx; avcodec_free_context(&sc); sCtx = nil
                    subLogCount = 0
                    if idx >= 0 {
                        sCtx = openCodec(stream: idx, hw: false)
                        sTimeBase = fmt.pointee.streams![idx]!.pointee.time_base
                    }
                    print("RyuMetal subtitle track -> \(idx) ok=\(idx < 0 || sCtx != nil)"); fflush(stdout)
                }
                // re-seek to current position so new track data flows from here
                av_seek_frame(fmt, -1, Int64((target + timelineOffset) * Double(AV_TIME_BASE)), AVSEEK_FLAG_BACKWARD)
                refreshStatsMetadata()
                resetAfterSeek()
                wallBasePTS = target; wallStart = Date()
                if isPaused {
                    prerollTarget = target; prerollPackets = 0
                    lock.lock()
                    pausedSeekTarget = target; pausedSeekGeneration = activeFrameGeneration; pausedSeekReady = false
                    lock.unlock()
                }
                continue
            }
            if let target = seekRequest {
                seekRequest = nil
                activeFrameGeneration = seekGeneration
                if paused {
                    prerollTarget = target; prerollPackets = 0
                    pausedSeekTarget = target; pausedSeekGeneration = seekGeneration; pausedSeekReady = false
                }
                lock.unlock()
                let ts = Int64((target + timelineOffset) * Double(AV_TIME_BASE))
                av_seek_frame(fmt, -1, ts, AVSEEK_FLAG_BACKWARD)
                resetAfterSeek()
                wallBasePTS = target; wallStart = Date()
                continue
            }
            // Lookahead backpressure (see lookaheadCap): decode ~2s
            // ahead SDR so VT interpolation / VT-SR / flow precompute
            // several pairs ahead and decode spikes never starve the
            // pair. Audio is scheduled equally far ahead (PCM buffers
            // ~1.5MB at 2s; seek/track reset stops the node, dropping
            // them). Paused-seek preroll is unaffected: its decision
            // path discards intermediates so the queue cannot stall it.
            let queueCap = Self.lookaheadCap(
                width: videoQueue.first?.width ?? statWidth,
                hdr: videoQueue.first?.isHDR ?? isHDR,
                zeroCopy: videoQueue.first?.isZeroCopy ?? statZeroCopy)
            let queueFull = videoQueue.count >= queueCap
            lock.unlock()
            if queueFull {
                flushAudioBatch() // decode stalled: don't hold audio hostage
                Thread.sleep(forTimeInterval: 0.02); continue
            }

            let r = av_read_frame(fmt, pkt)
            if r < 0 {
                flushAudioBatch() // EOF: schedule the final partial batch
                prerollTarget = nil
                lock.lock(); finished = true; pausedSeekReady = true; lock.unlock()
                Thread.sleep(forTimeInterval: 0.1)
                lock.lock(); let stop = stopFlag; let seek = seekRequest != nil; lock.unlock()
                if stop { break }
                if seek { continue }
                if finished && videoQueue.isEmpty { /* keep thread for seek */ }
                continue
            }
            defer { av_packet_unref(pkt) }
            if prerollTarget != nil {
                prerollPackets += 1
                if prerollPackets > 4000 { // no usable video frame found
                    prerollTarget = nil
                    lock.lock(); pausedSeekReady = true; lock.unlock()
                }
            }
            let idx = Int(pkt.pointee.stream_index)
            if idx == vStream, let vCtx {
                if avcodec_send_packet(vCtx, pkt) >= 0 {
                    while true {
                        let decodeStart = Date.timeIntervalSinceReferenceDate
                        guard avcodec_receive_frame(vCtx, frame) >= 0 else { break }
                        var vf = convertVideo(frame)
                        vf?.generation = activeFrameGeneration
                        let decodeMs = (Date.timeIntervalSinceReferenceDate - decodeStart) * 1000
                        lock.lock()
                        decodeMsAvg = decodeMsAvg == 0 ? decodeMs
                            : decodeMsAvg + (decodeMs - decodeMsAvg) * 0.05
                        if let vf { videoQueue.append(vf) }
                        lock.unlock()
                        if let pt = prerollTarget, let vf, vf.isComplete, vf.pts >= pt - 0.001 {
                            // Present frame (last due <= target, or this
                            // first frame past it) is queued; renderer
                            // picks it next draw even while paused.
                            prerollTarget = nil
                            lock.lock(); pausedSeekReady = true; lock.unlock()
                        }
                        av_frame_unref(frame)
                    }
                }
            } else if idx == aStream, let aCtx {
                if avcodec_send_packet(aCtx, pkt) >= 0 {
                    while avcodec_receive_frame(aCtx, frame) >= 0 {
                        scheduleAudio(frame)
                        av_frame_unref(frame)
                    }
                }
            } else if idx == sStream {
                handleSubtitle(pkt)
            }
        }
        // cleanup
        if let sws { sws_freeContext(sws) }
        if let swr { var s: OpaquePointer? = swr; swr_free(&s) }
        var vc = vCtx; avcodec_free_context(&vc)
        var ac = aCtx; avcodec_free_context(&ac)
        var sc = sCtx; avcodec_free_context(&sc)
        var f: UnsafeMutablePointer<AVFormatContext>? = fmt; avformat_close_input(&f)
        if hwDevice != nil { var h = hwDevice; av_buffer_unref(&h) }
    }

    // called from draw (main thread)
    func nextFrame(clock: Double) -> VideoFrame? {
        lock.lock(); defer { lock.unlock() }
        var chosen: VideoFrame?
        while let first = videoQueue.first, first.pts <= clock + 0.04 {
            chosen = videoQueue.removeFirst()
        }
        return chosen
    }
    func popDueFrames(clock: Double, tolerance: Double) -> [VideoFrame] {
        lock.lock(); defer { lock.unlock() }
        var due: [VideoFrame] = []
        while let first = videoQueue.first, first.pts <= clock + tolerance {
            due.append(videoQueue.removeFirst())
        }
        return due
    }
    func peekFrame() -> VideoFrame? {
        lock.lock(); defer { lock.unlock() }
        return videoQueue.first
    }
    func peekFrames(_ count: Int) -> [VideoFrame] {
        lock.lock(); defer { lock.unlock() }
        return Array(videoQueue.prefix(count))
    }
    /// Pop the queue head only if it belongs to `generation` (used to
    /// accept the first complete post-seek frame even before its PTS
    /// is due, e.g. seeking while paused).
    func popFirstFrame(generation: Int) -> VideoFrame? {
        lock.lock(); defer { lock.unlock() }
        guard let first = videoQueue.first, first.generation == generation else { return nil }
        return videoQueue.removeFirst()
    }
    /// While holding for a post-seek frame, drop queue heads that can
    /// never be presented (pre-seek generation or incomplete planes)
    /// so they cannot block the first complete frame behind them --
    /// e.g. an incomplete head while paused, whose PTS never comes due.
    func discardUnusableHeads(generation: Int) {
        lock.lock(); defer { lock.unlock() }
        while let first = videoQueue.first,
              first.generation != generation || !first.isComplete {
            videoQueue.removeFirst()
        }
    }
    /// Paused-seek presentation gate, called from draw (main thread).
    /// Returns nil when no paused seek is in flight (normal frame
    /// selection). While preroll is still decoding toward the target,
    /// returns hold=true: renderer presents nothing (last good frame
    /// stays on screen) and intermediate frames are discarded here --
    /// keeping only the latest due frame -- so the queue cannot fill
    /// and stall preroll. Once ready (frame at/after target queued,
    /// EOF, or packet cap), returns the single present frame: last
    /// complete frame due at the target, else first complete frame
    /// past it. Playing seeks never enter this path.
    func pausedSeekDecision(generation: Int, tolerance: Double)
        -> (hold: Bool, frame: VideoFrame?)? {
        lock.lock(); defer { lock.unlock() }
        guard paused, let target = pausedSeekTarget,
              pausedSeekGeneration == generation else { return nil }
        let ready = pausedSeekReady || videoQueue.contains {
            $0.generation == generation && $0.isComplete && $0.pts >= target - 0.001
        }
        if !ready {
            // Drop pre-seek/incomplete heads and all intermediate
            // preroll frames except the latest due one (the eventual
            // present frame if preroll ends at EOF/cap).
            var keepIndex: Int? = nil
            for (i, f) in videoQueue.enumerated()
            where f.generation == generation && f.isComplete && f.pts <= target + tolerance {
                keepIndex = i
            }
            videoQueue = videoQueue.enumerated().compactMap { i, f in
                if i == keepIndex { return f }
                // Keep future frames of this generation (none expected
                // before ready, but never discard the target frame).
                if f.generation == generation && f.pts > target + tolerance { return f }
                return nil
            }
            return (hold: true, frame: nil)
        }
        // Ready: pick present frame and clear the hold exactly once.
        pausedSeekTarget = nil; pausedSeekReady = false
        var candidateIndex: Int? = nil
        for (i, f) in videoQueue.enumerated()
        where f.generation == generation && f.isComplete && f.pts <= target + tolerance {
            candidateIndex = i // last due
        }
        if candidateIndex == nil {
            candidateIndex = videoQueue.firstIndex {
                $0.generation == generation && $0.isComplete
            } // first complete past target
        }
        guard let idx = candidateIndex else { return (hold: false, frame: nil) }
        let frame = videoQueue[idx]
        videoQueue.removeFirst(idx + 1) // intermediates + candidate
        return (hold: false, frame: frame)
    }
    func subtitleText(clock: Double) -> String {
        lock.lock(); defer { lock.unlock() }
        if sStream < 0 { return "" }
        let t = clock - subtitleDelay // +delay = subtitles shown later
        return cues.last(where: { t >= $0.start && t <= $0.end })?.text ?? ""
    }
    var isFinishedDrained: Bool {
        lock.lock(); defer { lock.unlock() }
        return finished && videoQueue.isEmpty
    }
    func setVolume(_ v: Float) {
        volume = max(0, min(1, v))
        node.volume = volume
    }
}


// MARK: - Frame graph (opt-in parallel path, SDR root chain first)
//
// One node = one stage of the frame pipeline. Dependencies are named
// resources: a node consuming "warpOut" runs after the node producing
// it. cost/quality are relative estimates (0...1) recorded for future
// scheduling/fusion decisions; ordering today is purely topological.
// Fusion: a node with fusedInto set has its work already inside the
// target node's kernel (blur mix inside post), so the executor skips
// its execute closure entirely instead of encoding a separate pass.
struct GraphNode {
    var name: String
    var inputs: [String]
    var outputs: [String]
    var fusableWithNext: Bool
    var fusedInto: String? // e.g. "post": skip execute, work is in post
    var cost: Double
    var quality: Double
    var execute: (MTLCommandBuffer) -> Bool
}

// Topological executor + texture pool + per-node GPU timing EMA.
// Execution model: one command buffer per node on the caller's queue,
// committed in plan order (same queue = GPU order = commit order, so
// inter-node dependencies hold without explicit fences). A node
// returning false does not abort the plan: later nodes guard their
// own inputs, and the caller decides on old-path fallback from the
// results / stage state. Fused nodes get no command buffer.
final class FrameGraph {
    private let lock = NSLock()
    private var timingEMA: [String: Double] = [:] // guarded by lock
    private var lastOrder: [String] = []          // guarded by lock
    private var lastPlanNames: Set<String> = []   // guarded by lock
    private var lastCycleFallback = false         // guarded by lock
    private var lastActive = false                // guarded by lock
    private var loggedCycleFallback = false       // guarded by lock
    // Texture pool: free textures by exact size/format, reused across
    // frames. Only transient graph intermediates live here; cached
    // per-PTS slots (upscaled/chroma/accum) stay with the Renderer.
    private struct PoolKey: Hashable {
        var width: Int; var height: Int; var format: UInt
    }
    private var freeTextures: [PoolKey: [MTLTexture]] = [:] // lock
    private var poolHits = 0, poolMisses = 0                // lock

    // Kahn topological sort, stable by declaration order on ties.
    // Edges: producer -> consumer per named resource, plus
    // fusion-target -> fused node. Cycle or duplicate names fall
    // back to declaration order (flagged, never a hang/crash).
    static func topologicalOrder(_ nodes: [GraphNode]) -> (ordered: [GraphNode], cycleFallback: Bool) {
        guard Set(nodes.map(\.name)).count == nodes.count else {
            return (nodes, true)
        }
        var producer: [String: Int] = [:]
        for (i, node) in nodes.enumerated() {
            for out in node.outputs where producer[out] == nil {
                producer[out] = i
            }
        }
        let indexByName = Dictionary(uniqueKeysWithValues:
            nodes.enumerated().map { ($0.element.name, $0.offset) })
        var indegree = [Int](repeating: 0, count: nodes.count)
        var edges = [[Int]](repeating: [], count: nodes.count)
        var seen = Set<String>()
        func addEdge(_ from: Int, _ to: Int) {
            guard from != to, seen.insert("\(from)->\(to)").inserted else { return }
            edges[from].append(to)
            indegree[to] += 1
        }
        for (j, node) in nodes.enumerated() {
            for input in node.inputs {
                if let i = producer[input] { addEdge(i, j) }
            }
            if let target = node.fusedInto, let i = indexByName[target] {
                addEdge(i, j)
            }
        }
        var ready = nodes.indices.filter { indegree[$0] == 0 }
        var ordered: [GraphNode] = []
        while !ready.isEmpty {
            let i = ready.removeFirst()
            ordered.append(nodes[i])
            for j in edges[i] {
                indegree[j] -= 1
                if indegree[j] == 0 {
                    let pos = ready.firstIndex(where: { $0 > j }) ?? ready.endIndex
                    ready.insert(j, at: pos)
                }
            }
        }
        if ordered.count != nodes.count { return (nodes, true) }
        return (ordered, false)
    }

    // Sort and remember the plan (order/stats/fusion targets).
    func plan(_ nodes: [GraphNode]) -> [GraphNode] {
        let (ordered, fallback) = Self.topologicalOrder(nodes)
        lock.lock()
        lastOrder = ordered.map {
            $0.fusedInto != nil ? "\($0.name)(fused)" : $0.name
        }
        lastPlanNames = Set(nodes.map(\.name))
        lastCycleFallback = fallback
        let shouldLog = fallback && !loggedCycleFallback
        if fallback { loggedCycleFallback = true }
        lock.unlock()
        if shouldLog {
            print("RyuMetal frame graph: cycle/duplicate in plan, declaration-order fallback")
            fflush(stdout)
        }
        return ordered
    }

    // Whether the most recent draw actually presented via the graph
    // (vs old-path fallback / HDR / bypass), for the stats line.
    func noteActive(_ active: Bool) {
        lock.lock(); lastActive = active; lock.unlock()
    }

    // Run nodes in the given (planned) order, one command buffer
    // each. onNodeMs fires from completion handlers with each node's
    // GPU time; the same value feeds the per-node EMA here.
    @discardableResult
    func execute(_ nodes: [GraphNode], queue: MTLCommandQueue,
                 onNodeMs: @escaping (String, Double) -> Void) -> [String: Bool] {
        lock.lock(); let planNames = lastPlanNames; lock.unlock()
        var results: [String: Bool] = [:]
        for node in nodes {
            if let target = node.fusedInto, planNames.contains(target) {
                results[node.name] = true // fused: already in target kernel
                continue
            }
            guard let cmd = queue.makeCommandBuffer() else {
                results[node.name] = false
                continue
            }
            results[node.name] = node.execute(cmd)
            let name = node.name
            cmd.addCompletedHandler { [weak self] buf in
                let ms = (buf.gpuEndTime - buf.gpuStartTime) * 1000
                guard ms >= 0, ms < 1000 else { return }
                if let self {
                    self.lock.lock()
                    let prev = self.timingEMA[name] ?? 0
                    self.timingEMA[name] = prev == 0 ? ms
                        : prev + (ms - prev) * 0.05
                    self.lock.unlock()
                }
                onNodeMs(name, ms)
            }
            cmd.commit()
        }
        return results
    }

    func acquireTexture(device: MTLDevice, width: Int, height: Int,
                        format: MTLPixelFormat) -> MTLTexture? {
        let key = PoolKey(width: width, height: height, format: format.rawValue)
        lock.lock()
        if var list = freeTextures[key], let tex = list.popLast() {
            freeTextures[key] = list
            poolHits += 1
            lock.unlock()
            return tex
        }
        poolMisses += 1
        lock.unlock()
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: width, height: height, mipmapped: false)
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private
        return device.makeTexture(descriptor: desc)
    }

    // Return a pooled texture for reuse. Call only after every node
    // reading it has been committed on the queue: reuse next frame is
    // then ordered after those reads by commit order. Capped per key
    // so size changes cannot grow the pool without bound.
    func releaseTexture(_ tex: MTLTexture) {
        let key = PoolKey(width: tex.width, height: tex.height,
                          format: tex.pixelFormat.rawValue)
        lock.lock()
        // Per-key cap plus a total cap: a resize drag releases a
        // different output size per draw, none of which will recur.
        let total = freeTextures.values.reduce(0) { $0 + $1.count }
        if (freeTextures[key]?.count ?? 0) < 3, total < 6 {
            freeTextures[key, default: []].append(tex)
        }
        lock.unlock()
    }

    func statsLine(enabled: Bool) -> String {
        if !enabled { return "Graph: off" }
        lock.lock()
        let order = lastOrder, ema = timingEMA, active = lastActive
        let cycle = lastCycleFallback
        let hits = poolHits, misses = poolMisses
        let pooled = freeTextures.values.reduce(0) { $0 + $1.count }
        lock.unlock()
        if order.isEmpty {
            return "Graph: on (no SDR root draw yet) | pool \(hits) hit/\(misses) miss"
        }
        let msNames = ema["warp+post"] != nil
            ? ["scaler", "warp", "warp+post", "blurAccum"]
            : ["scaler", "warp", "post", "blurAccum"]
        let ms = msNames
            .compactMap { name in ema[name].map {
                "\(name) \(String(format: "%.2f", $0))" } }
            .joined(separator: " ")
        return "Graph: on\(active ? "" : " (last draw old path)") "
            + order.joined(separator: ">")
            + (cycle ? " [cycle fallback]" : "")
            + "\nGraph ms: \(ms.isEmpty ? "-" : ms)"
            + " | pool \(hits) hit/\(misses) miss (\(pooled) pooled)"
    }
}

// MARK: - Renderer (MetalFX + post, from RyuMetal v0.1)
final class Renderer: NSObject, MTKViewDelegate {
    let device: MTLDevice
    let queue: MTLCommandQueue
    var scaler: MTLFXSpatialScaler?
    var temporalScaler: MTLFXTemporalScaler?
    enum ScalerMode { case spatial, temporal, vtsr
        var label: String {
            switch self {
            case .spatial: return "Spatial"
            case .temporal: return "Temporal"
            case .vtsr: return "VT-SR"
            }
        }
        var persistenceName: String {
            switch self {
            case .spatial: return "spatial"
            case .temporal: return "temporal"
            case .vtsr: return "vtsr"
            }
        }
        var next: ScalerMode {
            // Cycle order: Temporal -> Spatial -> VT-SR -> Temporal.
            switch self {
            case .temporal: return .spatial
            case .spatial: return .vtsr
            case .vtsr: return .temporal
            }
        }
    }
    static func scalerMode(from string: String?) -> ScalerMode {
        switch string {
        case "spatial": return .spatial
        case "vtsr": return .vtsr
        default: return .temporal
        }
    }
    var scalerMode: ScalerMode = .temporal // user/restored preference; VT-SR rejection falls back to Temporal
    // Adaptive scaler quality (safety net only since the root cached-
    // upscale + output-warp path; it should rarely engage now): with
    // Smooth Blend/Flow running, Temporal
    // MetalFX at 4K output can push GPU time past the 8.33ms vsync
    // budget on heavy scenes (observed 13-14ms, Display dropping to
    // ~111Hz). If GPU EMA stays >9ms for ~2s, temporarily encode with
    // Spatial instead; restore Temporal when EMA stays <7ms for ~5s
    // (hysteresis band 7-9ms + sustained timers = no flapping), or
    // immediately when Smooth turns Off. scalerMode itself is never
    // rewritten by adaptive, so resume state keeps the user's
    // preference. A manual scaler toggle overrides adaptive for the
    // rest of the app session.
    var adaptiveSpatialActive = false
    var adaptiveOverrideForSession = false
    var adaptiveHighSince: Double? = nil // monotonic time GPU EMA first >9ms
    var adaptiveLowSince: Double? = nil  // monotonic time GPU EMA first <7ms
    var effectiveScalerMode: ScalerMode {
        // Governor stage 3 (or legacy adaptive) : Temporal -> Spatial.
        // User preference in scalerMode is never rewritten.
        (scalerMode == .temporal
            && ((adaptiveSpatialActive && smoothMode != .off)
                || (governorEnabled && governorLevel >= 3)))
            ? .spatial : scalerMode
    }
    // Quality governor: GPU budget 7.5ms at 120Hz (90% of vsync,
    // scaled with refresh, capped 15ms). Degrade requires BOTH
    // sustained EMA over budget AND actually missing vsync
    // (draw fps >1.5 under refresh): GPU 7.6ms at a steady
    // 119.9fps fits the 8.34ms interval and must not degrade
    // (Ryu's DV8+VT test, 2026-12-26, reached L2 at full fps).
    // One stage at a time, cheapest quality loss first:
    //   1 motion blur off (saves the accum pass; a step down in
    //     alpha would save nothing, the pass cost is fixed)
    //   2 post sharpen+deband off (kernels skip neighbour taps;
    //     sharpen amount alone would also save nothing)
    //   3 scaler Temporal -> Spatial
    // Restore is the reverse, one stage per sustained-headroom
    // window. Hysteresis: degrade >budget for 1.5s, restore
    // <budget-1.5ms for 5s, 2s cooldown after any change, so a
    // scene hovering at the budget cannot flap. No-op stages
    // (blur already off, Clean/Off post, Spatial/VT-SR/bypass
    // scaler) are skipped in the same transition. Supersedes the
    // adaptive scaler while enabled (that stays as the fallback
    // when the governor is toggled off). Persisted globally.
    var governorEnabled = true
    var governorDirty = false
    var governorLevel = 0 // 0 full ... 3 max degrade
    // Leaky accumulators, not since-timers: a single non-qualifying
    // draw must not reset 1.5s of evidence (VRR flicker did exactly
    // that, 2026-12-26: GPU 17.36ms, Draw 96.9, Governor stayed L0).
    var governorHighAccum: Double = 0
    var governorLowAccum: Double = 0
    var governorLastCheck: Double = 0
    var governorCooldownUntil: Double = 0
    // Nominal vsync interval + missed-vsync fraction from the
    // presented-interval ring. refreshInterval EMA follows missed
    // intervals (16.69ms), so refreshHz sinks toward drawFPS under
    // VRR and "draw < refresh-1.5" flickers. Nominal = p10 of ring
    // (8.34ms at 119.88Hz even while missing; 16.67 on a 60Hz panel).
    var govNominalMs: Double = 0
    var govMissedFrac: Double = 0
    var govRingCheckedAt: Double = 0
    var governorBudgetMs: Double {
        govNominalMs > 0 ? min(15, max(4, govNominalMs * 0.9))
            : (refreshInterval > 0
                ? min(15, max(4, refreshInterval * 900)) : 7.5)
    }
    var governorButtonTitle: String {
        if !governorEnabled { return "Gov" }
        return governorLevel > 0 ? "Gov:L\(governorLevel)" : "Gov\u{2713}"
    }
    var effectiveMotionBlur: MotionBlurMode {
        (governorEnabled && governorLevel >= 1) ? .off : motionBlur
    }
    // Post params with governor stage 2 applied. Only the three
    // uniform-building sites use this; chroma/grain eligibility
    // keeps reading postProfile.params (unchanged by governor).
    var effectivePostParams: (sharpen: Float, deband: Float, sigmoid: Float,
                              grain: Float, dither: Float, chroma: Float) {
        var pp = postProfile.params
        if governorEnabled && governorLevel >= 2 {
            pp.sharpen = 0; pp.deband = 0
        }
        return pp
    }
    func governorStageApplicable(_ level: Int) -> Bool {
        switch level {
        case 1: return motionBlur != .off
        case 2: return postProfile.params.sharpen > 0
                    || postProfile.params.deband > 0
        case 3: return scalerMode == .temporal && !scalerBypass
        default: return false
        }
    }
    func governorStageName(_ level: Int) -> String {
        switch level {
        case 1: return "Motion Blur off"
        case 2: return "Post sharpen/deband off"
        case 3: return "Scaler Spatial"
        default: return "Full quality"
        }
    }
    func resetGovernor() {
        governorLevel = 0
        governorHighAccum = 0; governorLowAccum = 0
        governorCooldownUntil = 0
    }
    // Per draw, after scalerBypass is known (stage 3 applicability).
    func updateGovernor(now: Double) {
        guard governorEnabled, staticFrame == nil,
              let player, !player.isPaused else {
            governorHighAccum = 0; governorLowAccum = 0
            governorLastCheck = now
            return
        }
        gpuStatsLock.lock(); let gpuAvg = gpuMsAvg
        let intervals = presentedIntervals; gpuStatsLock.unlock()
        guard gpuAvg > 0 else { governorLastCheck = now; return }
        // Refresh nominal/missed evidence at 4Hz from the ring.
        if now - govRingCheckedAt >= 0.25, intervals.count >= 30 {
            govRingCheckedAt = now
            let recent = Array(intervals.suffix(240)).sorted()
            govNominalMs = recent[max(0, recent.count / 10)]
            let missLine = govNominalMs * 1.5
            govMissedFrac = Double(recent.filter { $0 > missLine }.count)
                / Double(recent.count)
        }
        let budget = governorBudgetMs
        let nominalHz = govNominalMs > 0 ? 1000.0 / govNominalMs
            : (refreshInterval > 0 ? 1.0 / refreshInterval : 120)
        // Missing vsync = presented intervals actually spanning
        // >1.5 nominal periods, or draw rate well under nominal.
        // GPU 9.99ms at Draw 119.8/p99 8.34: missed ~0, no degrade
        // (preserved 2026-12-26 fix). GPU 17.36/Draw 96.9/p99 16.69:
        // missed ~19%, degrade.
        let missingVsync = govMissedFrac > 0.02
            || (drawFPS > 0 && drawFPS < nominalHz - 4)
        let healthyFPS = govMissedFrac < 0.005
            && drawFPS >= nominalHz - 1.5
        let dt = governorLastCheck > 0
            ? min(0.1, max(0, now - governorLastCheck)) : 0
        governorLastCheck = now
        if gpuAvg > budget && missingVsync {
            governorLowAccum = 0
            governorHighAccum += dt
            guard governorHighAccum >= 1.5,
                  now >= governorCooldownUntil else { return }
            var next = governorLevel + 1
            while next <= 3 && !governorStageApplicable(next) { next += 1 }
            governorHighAccum = 0
            guard next <= 3 else { return } // already max useful degrade
            governorLevel = next
            governorCooldownUntil = now + 2
            if next == 3 { needsTemporalReset = true }
            accumValid = false
            print(String(format: "RyuMetal governor: L%d %@ (GPU EMA %.2fms > budget %.2fms, draw %.1ffps, missed %.0f%%)",
                         next, governorStageName(next), gpuAvg, budget,
                         drawFPS, govMissedFrac * 100))
            fflush(stdout)
            onOSD?(String(format: "Governor L%d: %@ (GPU %.1fms)",
                          next, governorStageName(next), gpuAvg))
        } else if gpuAvg < budget - 1.5
                    || (healthyFPS && govNominalMs > 0
                        && gpuAvg < govNominalMs) {
            // Restore on real headroom, or on sustained full fps
            // with GPU inside the nominal interval (a degrade that
            // fixed fps must not stick in the hysteresis band).
            governorHighAccum = max(0, governorHighAccum - dt * 0.5)
            guard governorLevel > 0 else { governorLowAccum = 0; return }
            governorLowAccum += dt
            guard governorLowAccum >= 5,
                  now >= governorCooldownUntil else { return }
            var next = governorLevel - 1
            while next > 0 && !governorStageApplicable(next + 1) { next -= 1 }
            governorLevel = next
            governorLowAccum = 0
            governorCooldownUntil = now + 2
            if next < 3 { needsTemporalReset = true }
            accumValid = false
            print(String(format: "RyuMetal governor: restore L%d (GPU EMA %.2fms < %.2fms)",
                         next, gpuAvg, budget - 1.5))
            fflush(stdout)
            onOSD?(next == 0 ? "Governor: Full quality restored"
                             : "Governor L\(next): \(governorStageName(next))")
        } else {
            // Hysteresis band: evidence decays, never hard-resets.
            governorHighAccum = max(0, governorHighAccum - dt * 0.5)
            governorLowAccum = max(0, governorLowAccum - dt * 0.5)
        }
    }
    func toggleGovernor() -> String {
        governorEnabled.toggle()
        governorDirty = true
        resetGovernor()
        accumValid = false
        cachedFrameTexture = nil; cachedFrameKey = nil
        cacheCandidateKey = nil; cacheCandidateCount = 0
        saveState()
        print("RyuMetal governor -> \(governorEnabled ? "on" : "off")")
        fflush(stdout)
        return governorEnabled
            ? String(format: "Governor: On (budget %.1fms)", governorBudgetMs)
            : "Governor: Off (full quality)"
    }
    var scalerButtonTitle: String {
        if scalerBypass || forceScalerBypass { return "Byp" }
        if (adaptiveSpatialActive || (governorEnabled && governorLevel >= 3))
            && effectiveScalerMode == .spatial { return "Spat*" }
        if scalerMode == .vtsr && !vtSRFallbackReason.isEmpty { return "VT-SR*" }
        switch effectiveScalerMode {
        case .temporal: return "Temp"
        case .spatial: return "Spat"
        case .vtsr: return "VT-SR"
        }
    }
    // Evaluated per draw (after scalerBypass is known). OSD on both
    // transitions; Smooth-Off restore is silent here because the Smooth
    // toggle already shows its own OSD.
    func updateAdaptiveScaler(now: Double) {
        if governorEnabled {
            // Governor owns degrade/restore (incl. Temporal->Spatial
            // at stage 3); adaptive would double-OSD the same move.
            if adaptiveSpatialActive {
                adaptiveSpatialActive = false
                needsTemporalReset = true
            }
            adaptiveHighSince = nil; adaptiveLowSince = nil
            return
        }
        if smoothMode == .off {
            if adaptiveSpatialActive {
                adaptiveSpatialActive = false
                needsTemporalReset = true
                print("RyuMetal adaptive scaler: Temporal restored (Smooth Off)")
                fflush(stdout)
            }
            adaptiveHighSince = nil; adaptiveLowSince = nil
            return
        }
        guard !adaptiveOverrideForSession, scalerMode == .temporal,
              !temporalFailed, staticFrame == nil else {
            adaptiveHighSince = nil; adaptiveLowSince = nil
            return
        }
        gpuStatsLock.lock(); let gpuAvg = gpuMsAvg; gpuStatsLock.unlock()
        if !adaptiveSpatialActive {
            // Only count sustained overload while actually encoding
            // Temporal for a playing video (not bypass/paused cache).
            guard !scalerBypass, let player, !player.isPaused else {
                adaptiveHighSince = nil
                return
            }
            if gpuAvg > 9 {
                if let since = adaptiveHighSince {
                    if now - since >= 2 {
                        adaptiveSpatialActive = true
                        adaptiveHighSince = nil; adaptiveLowSince = nil
                        print(String(format: "RyuMetal adaptive scaler: Spatial (GPU EMA %.2fms >9ms for 2s)", gpuAvg))
                        fflush(stdout)
                        onOSD?("Scaler: Spatial (adaptive)")
                    }
                } else {
                    adaptiveHighSince = now
                }
            } else {
                adaptiveHighSince = nil
            }
        } else {
            // Restore only on sustained headroom. gpuAvg==0 means no
            // samples yet, not headroom.
            if gpuAvg > 0 && gpuAvg < 7 {
                if let since = adaptiveLowSince {
                    if now - since >= 5 {
                        adaptiveSpatialActive = false
                        adaptiveHighSince = nil; adaptiveLowSince = nil
                        needsTemporalReset = true
                        print(String(format: "RyuMetal adaptive scaler: Temporal restored (GPU EMA %.2fms <7ms for 5s)", gpuAvg))
                        fflush(stdout)
                        onOSD?("Scaler: Temporal (adaptive)")
                    }
                } else {
                    adaptiveLowSince = now
                }
            } else {
                adaptiveLowSince = nil
            }
        }
    }
    // Final-frame cache: paused/static (and repeated-frame Spatial) draws
    // blit the last rendered drawable instead of re-running the chain.
    var cachedFrameTexture: MTLTexture?
    var cachedFrameKey: String?
    var cacheCandidateKey: String?
    var cacheCandidateCount = 0
    var temporalFailed = false
    var needsTemporalReset = true
    var frameIndex = 0
    var prevClock: Double = -1
    var depthTexture: MTLTexture?   // constant depth (video has none)
    var motionTexture: MTLTexture?  // zero motion vectors (video has none)
    var chromaTexture: MTLTexture?  // input-sized, chroma-reconstructed frame
    var chromaPipeline: MTLComputePipelineState?
    var scalerInW = 0, scalerInH = 0, scalerOutW = 0, scalerOutH = 0
    var scalerTextureFormat: MTLPixelFormat = .bgra8Unorm // bgra8 SDR / rgba16Float EDR HDR
    var postPipeline: MTLComputePipelineState?
    var warpPostPipeline: MTLComputePipelineState? // graph: warp fused into post
    var player: Player?
    var displaySleepAssertionID: IOPMAssertionID = 0 // 0 = not held
    var srcTexture: MTLTexture?
    var midTexture: MTLTexture?
    var subtitleLabel: NSTextField?
    var lastSubtitle = "\u{1}"
    // Post-process profiles (middle-click / Post button cycles):
    // Anime = chroma reconstruction + strong deband/sharpen + mild sigmoid
    // Film  = no chroma sharpen, light deband/sharpen, no sigmoid, slight grain
    // Clean = deband + dither only. Off = identity.
    enum PostProfile: String, CaseIterable {
        case anime, film, clean, off
        var label: String { rawValue.capitalized }
        var params: (sharpen: Float, deband: Float, sigmoid: Float,
                     grain: Float, dither: Float, chroma: Float) {
            switch self {
            case .anime: return (0.9, 1.0, 0.25, 0, 1, 1)
            case .film:  return (0.35, 0.4, 0, 0.012, 1, 0)
            case .clean: return (0, 1.0, 0, 0, 1, 0)
            case .off:   return (0, 0, 0, 0, 0, 0)
            }
        }
        var next: PostProfile {
            let all = Self.allCases
            return all[(all.firstIndex(of: self)! + 1) % all.count]
        }
    }
    var postProfile: PostProfile = .anime
    var staticFrame: VideoFrame? // non-nil = static image mode (no player/clock)
    var currentURL: URL?
    var currentLastPlayed: Double? = nil
    var historySuppressedPath: String? = nil // after Clear History, don't re-add current file until next open
    var playlist: [URL] = []
    var onOSD: ((String) -> Void)?
    var screenshotRequested = false
    // Playback statistics overlay state/counters
    var statsEnabled = false
    // Frame graph parallel path (opt-in, default off = old path
    // exactly). Persisted globally in state.json "__global__" only,
    // not template-covered: toggling never switches template mode.
    var graphEnabled = false
    var graphDirty = false // toggled, needs save even with no file open
    let frameGraph = FrameGraph()
    var graphButtonTitle: String { graphEnabled ? "Graph\u{2713}" : "Graph" }
    // EDR HDR output: user preference (persisted per file + global
    // default) vs the surface actually configured. Active only when
    // the screen reports EDR headroom > 1 (TV in HDR mode / XDR);
    // otherwise playback falls back to the SDR tone-map exactly as
    // before, with the preference kept for when headroom appears.
    var edrEnabled = false
    var edrActive = false
    var edrHeadroom: Float = 1 // NSScreen EDR headroom, 1 = SDR only
    var globalEDRDefault: Bool? = nil
    // SDR->HDR highlight expansion (inverse tone map), only on SDR
    // source + active EDR surface. Default off (anime-safe); right-
    // click HDR button cycles Off -> Mild -> Strong.
    enum SDRExpansion: String, CaseIterable {
        case off, mild, strong
        var label: String { rawValue.capitalized }
        var next: SDRExpansion {
            let all = Self.allCases
            return all[(all.firstIndex(of: self)! + 1) % all.count]
        }
        // Target peak for SDR white, capped by live headroom.
        func peak(headroom: Float) -> Float {
            switch self {
            case .off: return 0
            case .mild: return min(1.6, headroom)
            case .strong: return min(2.8, headroom)
            }
        }
    }
    var sdrExpansion: SDRExpansion = .off
    var globalSDRExpansionDefault: SDRExpansion? = nil
    // Motion blur (temporal accumulation final pass; VT motion blur
    // is an editing effect with no low-latency variant, so realtime
    // playback uses accumulation).
    enum MotionBlurMode: String { case off, low, medium, high
        var label: String { rawValue.capitalized }
        var alpha: Float { // previous-frame weight per 120Hz vsync
            switch self { case .off: return 0; case .low: return 0.30
                          case .medium: return 0.50; case .high: return 0.68 }
        }
        var next: MotionBlurMode {
            switch self { case .off: return .low; case .low: return .medium
                          case .medium: return .high; case .high: return .off }
        }
        var buttonTitle: String {
            switch self { case .off: return "Blur"; case .low: return "Blur+"
                          case .medium: return "Blur++"; case .high: return "Blur+++" }
        }
    }
    var motionBlur: MotionBlurMode = .off
    var globalMotionBlurDefault: MotionBlurMode? = nil
    // Settings templates: Auto picks Anime vs 4K HDR from content
    // (HDR/DV or >=2560 wide -> 4K HDR, else Anime) on open; a
    // per-file saved entry overrides the template; any manual toggle
    // of a covered setting switches mode to Custom and re-saves the
    // current settings as the Custom definition. Definitions persist
    // in state.json "__global__" (see TemplateSettings defaults).
    enum TemplateMode: String {
        case auto, anime, hdr4k = "4khdr", custom
        var label: String {
            switch self {
            case .auto: return "Auto"
            case .anime: return "Anime"
            case .hdr4k: return "4K HDR"
            case .custom: return "Custom"
            }
        }
        var shortLabel: String {
            switch self {
            case .auto: return "Auto"
            case .anime: return "Anime"
            case .hdr4k: return "4K"
            case .custom: return "Cust"
            }
        }
    }
    var templateMode: TemplateMode = .auto
    var animeTemplate = TemplateSettings.animeDefault
    var hdrTemplate = TemplateSettings.hdrDefault
    var customTemplate: TemplateSettings? = nil
    var templatePending = false // apply on first known frame (open)
    var appliedTemplateName = "" // Anime | 4K HDR | Custom | Per-file
    var templateDirty = false // definitions/mode changed, needs save
    var forceScalerBypass = false // template "bypass" scaler
    var scalerPersistenceName: String {
        forceScalerBypass ? "bypass" : scalerMode.persistenceName
    }
    var templateButtonTitle: String {
        appliedTemplateName == "Per-file" ? "Tpl:File"
            : "Tpl:\(templateMode.shortLabel)"
    }
    func currentTemplateSettings() -> TemplateSettings {
        TemplateSettings(scaler: scalerPersistenceName,
                         smooth: smoothMode.persistenceName,
                         postProfile: postProfile.rawValue,
                         edrEnabled: edrEnabled,
                         sdrExpansion: sdrExpansion.rawValue,
                         motionBlur: motionBlur.rawValue)
    }
    // Manual toggle of a template-covered setting: mode becomes
    // Custom and the Custom definition tracks the current settings.
    // Callers saveState() right after, persisting both.
    func markManualOverride() {
        templateMode = .custom
        customTemplate = currentTemplateSettings()
        appliedTemplateName = "Custom"
        templatePending = false
        templateDirty = true
    }
    func applyTemplate(_ t: TemplateSettings, name: String) -> String {
        forceScalerBypass = t.scaler == "bypass"
        scalerMode = Self.scalerMode(from: t.scaler)
        smoothMode = Self.smoothMode(from: t.smooth) ?? .off
        postProfile = PostProfile(rawValue: t.postProfile) ?? .anime
        edrEnabled = t.edrEnabled
        sdrExpansion = SDRExpansion(rawValue: t.sdrExpansion) ?? .off
        motionBlur = MotionBlurMode(rawValue: t.motionBlur) ?? .off
        // Keep the legacy global defaults in sync with what is live.
        globalSmoothDefault = smoothMode
        globalEDRDefault = edrEnabled
        globalSDRExpansionDefault = sdrExpansion
        globalMotionBlurDefault = motionBlur
        // Invalidate everything the individual toggles would.
        resetGovernor()
        adaptiveSpatialActive = false
        adaptiveHighSince = nil; adaptiveLowSince = nil
        needsTemporalReset = true
        upscaledCurPTS = -1; upscaledNextPTS = -1; upscaledCacheKey = ""
        accumValid = false
        cachedFrameTexture = nil; cachedFrameKey = nil
        cacheCandidateKey = nil; cacheCandidateCount = 0
        alphaLogCount = 0; lastAlphaPair = nil; lastAlpha = -1
        appliedTemplateName = name
        templatePending = false
        applyEDRSurface()
        if smoothMode == .vt || smoothMode == .rife { maybeComputeGenerated() }
        if smoothMode == .flow { maybeComputeFlow() }
        if scalerMode == .vtsr, !forceScalerBypass,
           scalerOutW > 0, scalerOutH > 0 {
            maybeComputeVTSR(outW: scalerOutW, outH: scalerOutH)
        }
        print("RyuMetal template applied: \(name) scaler=\(t.scaler) smooth=\(t.smooth) post=\(t.postProfile) edr=\(t.edrEnabled) expansion=\(t.sdrExpansion) blur=\(t.motionBlur)")
        fflush(stdout)
        return "Template: \(name)"
    }
    // Auto resolution from the actual content.
    func resolvedAutoTemplate() -> (TemplateSettings, String)? {
        guard let f = curFrame else { return nil }
        return (f.isHDR || f.width >= 2560)
            ? (hdrTemplate, "4K HDR") : (animeTemplate, "Anime")
    }
    // Called from the UI tick (between draws, so the EDR surface
    // switch never lands mid-draw) once the first frame is known.
    func applyPendingTemplateIfReady() {
        guard templatePending, curFrame != nil else { return }
        let osd: String
        switch templateMode {
        case .auto:
            guard let (t, name) = resolvedAutoTemplate() else { return }
            osd = applyTemplate(t, name: name) + " (Auto)"
        case .anime: osd = applyTemplate(animeTemplate, name: "Anime")
        case .hdr4k: osd = applyTemplate(hdrTemplate, name: "4K HDR")
        case .custom:
            osd = applyTemplate(customTemplate ?? currentTemplateSettings(),
                                name: "Custom")
        }
        templateDirty = true
        saveState()
        onOSD?(osd)
    }
    func selectTemplate(_ mode: TemplateMode) -> String {
        templateMode = mode
        templateDirty = true
        let osd: String
        switch mode {
        case .auto:
            if let (t, name) = resolvedAutoTemplate() {
                osd = applyTemplate(t, name: name) + " (Auto)"
            } else {
                templatePending = currentURL != nil
                osd = "Template: Auto"
            }
        case .anime: osd = applyTemplate(animeTemplate, name: "Anime")
        case .hdr4k: osd = applyTemplate(hdrTemplate, name: "4K HDR")
        case .custom:
            if let customTemplate {
                osd = applyTemplate(customTemplate, name: "Custom")
            } else {
                customTemplate = currentTemplateSettings()
                appliedTemplateName = "Custom"
                osd = "Template: Custom (saved current)"
            }
        }
        saveState()
        return osd
    }
    // Save-current into a definition slot (Custom / Anime / 4K HDR).
    func saveCurrentAsTemplate(_ mode: TemplateMode) -> String {
        let t = currentTemplateSettings()
        switch mode {
        case .custom: customTemplate = t
        case .anime: animeTemplate = t
        case .hdr4k: hdrTemplate = t
        case .auto: return "Template: Auto"
        }
        templateMode = mode
        appliedTemplateName = mode.label
        templatePending = false
        templateDirty = true
        saveState()
        print("RyuMetal template saved: \(mode.label)"); fflush(stdout)
        return "Template: \(mode.label) saved"
    }
    func restoreScaler(from string: String) {
        forceScalerBypass = string == "bypass"
        scalerMode = Self.scalerMode(from: string)
    }
    var finalEffectsPipeline: MTLComputePipelineState?
    // Half-res ping-pong accumulation: prev blurred frame average.
    // One in-place pass over the drawable (2x2 block per thread)
    // replaces the old drawable->src blit + full-res compute +
    // drawable->accum blit (two extra 4K copies per vsync).
    var accumTextures: [MTLTexture?] = [nil, nil]
    var accumIndex = 0 // slot holding the previous frame
    var accumValid = false
    var accumKey = ""
    var accumLastPTS: Double = -1
    // Seek-bar scene thumbnails: background keyframe decode, own
    // FFmpeg context, evenly spaced slots, nearest-slot hover lookup.
    let thumbLock = NSLock()
    var thumbImages: [Int: NSImage] = [:]
    var thumbSlotCount = 0
    var thumbDuration: Double = 0
    var thumbGeneration = 0
    let thumbQueue = DispatchQueue(label: "ryumetal.thumbnails", qos: .utility)
    var sdrExpansionActive: Bool {
        edrActive && sdrExpansion != .off && curFrame?.isHDR != true
    }
    var edrButtonTitle: String {
        let base = edrActive ? "EDR" : "HDR"
        switch sdrExpansion {
        case .off: return base
        case .mild: return base + "+"
        case .strong: return base + "++"
        }
    }
    var droppedFrames = 0   // decoded frames superseded before display
    var lateFrames = 0      // displayed >50ms after PTS
    var drawFPS: Double = 0
    // Presented-interval ring (last ~5s at 120Hz) for p50/p99/max
    // frame time in Stats: averages hide the spikes that read as
    // stutter. Guarded by gpuStatsLock (presented handler queue).
    var presentedIntervals: [Double] = []
    var drawCountWindow = 0
    var checkpointDraw = 0
    var drawWindowStart = Date.timeIntervalSinceReferenceDate
    var gpuMsAvg: Double = 0
    // Per-pass GPU EMA (ms), filled only while Stats is on: draw()
    // then splits into stage command buffers (scaler/warp/post/blur/
    // prep) on the same queue and times each via gpuStart/EndTime.
    // Stats off = single command buffer, zero timing overhead.
    // Guarded by gpuStatsLock.
    var gpuStageMsAvg: [String: Double] = [:]
    final class GPUStageBox { var totalMs: Double = 0 }
    var lastStateSave = Date.distantPast
    var hdrPipeline: MTLComputePipelineState?
    var hdrPlanarPipeline: MTLComputePipelineState? // P010 Y/UV -> tone-mapped BGRA8
    var hdrPlanarPostPipeline: MTLComputePipelineState? // fused P010 -> tone map + post -> drawable
    var hdrPlanarBlendPostPipeline: MTLComputePipelineState? // fused cur+next P010 blend + tone map + post
    var hdrPostPipeline: MTLComputePipelineState? // fused RGBA16 -> tone map + post -> drawable
    var hdrOutTexture: MTLTexture? // tone-mapped BGRA8, input-sized
    var hdrNextTexture: MTLTexture? // tone-mapped next frame (HDR blend)
    var yTexture: MTLTexture?; var uvTexture: MTLTexture?       // cur P010 planes
    var nextYTexture: MTLTexture?; var nextUVTexture: MTLTexture?
    // Zero-copy: CVMetalTextureCache wraps VT IOSurface planes directly.
    // CVMetalTexture refs must stay alive while their MTLTextures are in
    // use; slots mirror cur/next, and draw() also captures them in the
    // command buffer completion handler (slots may swap before the GPU
    // finishes the previous frame).
    var textureCache: CVMetalTextureCache?
    var curCVTextures: [CVMetalTexture] = []
    var nextCVTextures: [CVMetalTexture] = []
    var sdrPlanarPipeline: MTLComputePipelineState? // NV12/P010 SDR -> BGRA8
    var sdrConvertedCurPTS: Double = -1
    var sdrConvertedNextPTS: Double = -1
    var scalerBypass = false // input >= output: no MetalFX, post downsamples
    var flowCapNoted = false
    var tonemappedCurPTS: Double = -1 // avoid re-tonemapping same frame at 120Hz redraw
    var tonemappedNextPTS: Double = -1
    var smoothedPeak: Float = 1000
    var smoothedTrim = (slope: Float(1), offset: Float(0), power: Float(1))
    var lastDOVIPTS: Double = -1
    // Frame interpolation to display rate (120Hz)
    // MetalFX frame interpolation glitched on real content (2026-12-26):
    // removed from the cycle; encodeMetalFXInterpolator stays dormant.
    enum SmoothMode { case off, blend, flow, vt, rife
        var name: String { switch self { case .off: return "Off"; case .blend: return "Blend"
            case .flow: return "Flow"; case .vt: return "VT"
            case .rife: return "RIFE" } }
        var persistenceName: String { name.lowercased() }
    }
    var isFlowMode: Bool { smoothMode == .flow }
    // Generated-frame modes fall back to Flow warp while their cache
    // for the current pair is cold / unavailable / errored.
    var isGeneratedMode: Bool { smoothMode == .vt || smoothMode == .rife }
    var smoothMode: SmoothMode = .off
    // Last explicit Smooth choice (button/right-click), persisted under a
    // reserved state.json key and used as the default for files with no
    // per-file state. The 4K cap and per-file restores do NOT update it. nil = never chosen -> new files Blend
    // (safer than Flow on live action: no warp flicker).
    var globalSmoothDefault: SmoothMode? = nil
    var audioOutputDeviceUID: String? = nil // per-player output override, nil = system default
    var smoothName: String { smoothMode.name }
    var smoothButtonTitle: String { "Sm:\(smoothName)" }
    static func smoothMode(from string: String?) -> SmoothMode? {
        switch string { case "off": return .off; case "blend": return .blend
                        case "flow": return .flow; case "vt": return .vt
                        case "metalfx": return .vt // legacy persisted value maps to VT
                        case "rife": return .rife
                        default: return nil }
    }
    var onSmoothNotice: ((String) -> Void)? // OSD for cap / flow-slow warning
    var curFrame: VideoFrame?
    var nextFrameData: VideoFrame?
    // Seek hold: after a seek/track reset, keep presenting nothing new
    // (last good drawable stays on screen) until the first complete
    // frame of the new generation has both planes uploaded.
    var lastSeenSeekGeneration = -1
    var awaitingCompleteFrame = false
    var forcePresentAfterSeek = false // bypass final-frame cache for first post-seek present
    var hasPresentedGoodFrame = false
    var nextTexture: MTLTexture?
    var interpTexture: MTLTexture?
    var flowTexture: MTLTexture?
    var interpPipeline: MTLComputePipelineState?
    var outputInterpPipeline: MTLComputePipelineState? // warp/blend in output space (root Flow+Temporal fix)
    // Root Flow+Temporal fix: chroma + MetalFX run only on real source
    // frames, cached per PTS in output-sized textures; the 120Hz
    // interpolation warp then samples the upscaled cur/next pair.
    // Previously every vsync generated an interpolated input frame and
    // re-ran chroma + Temporal upscale to 4K (5x per 24fps source
    // frame), which is what pushed GPU to 13-14ms on heavy scenes.
    var upscaledCurTexture: MTLTexture?
    var upscaledNextTexture: MTLTexture?
    var upscaledCurPTS: Double = -1
    var upscaledNextPTS: Double = -1
    var upscaledCacheKey = "" // generation|in|out|scaler|chroma, shared by both slots
    var chromaCurTexture: MTLTexture?
    var chromaNextTexture: MTLTexture?
    var chromaCurPTS: Double = -1
    var chromaNextPTS: Double = -1
    var warpTexture: MTLTexture? // output-sized interpolation result
    var scalerEncodeIndex = 0 // jitter advances per real frame encoded, not per vsync
    var rootPathActive = false // last draw used cached-upscale + output warp
    var loggedRootPath = false
    var loggedWarpPost = false
    var fusedInterpChromaPipeline: MTLComputePipelineState? // interp warp/blend + chroma, one pass (shared-memory tile)
    var loggedFusedInterpChroma = false
    var pairCut = false
    var flowReadyPair: (Double, Double)?
    var flowComputingKeys: Set<String> = [] // pairs queued/computing (2-pair lookahead)
    var flowTimes: [Double] = []
    let flowLock = NSLock()
    var flowCache: [String: (texture: MTLTexture?, cut: Bool)] = [:] // keyed by pair PTS, computed up to 2 pairs ahead
    // Presentation-time clock: alpha must describe the frame at the moment
    // it hits the screen, not when draw() ran. Audio clock() is quantized
    // to render quanta (~10.7ms > 8.33ms vsync at 120Hz) and draw->present
    // latency varies, so raw clock alpha repeats/skips -> judder.
    var clockOffset: Double? = nil      // mediaTime - speed*hostTime, EMA-smoothed
    var lastPresentedHost: Double = 0   // CAMetalDrawable.presentedTime of last frame
    var refreshInterval: Double = 1.0/120.0
    var lastAlphaPair: (Double, Double)? = nil
    var lastAlpha: Double = -1
    var alphaLogCount = 0
    // .default, not .userInitiated: flow is computed a pair ahead, so it
    // must not compete with draw/UI for performance cores in bursts.
    let flowQueue = DispatchQueue(label: "ryumetal.opticalflow", qos: .default)
    // VT / RIFE generated intermediates, computed a pair ahead like
    // Vision flow: phases [0.25, 0.5, 0.75] BGRA pixel buffers per pair.
    let genQueue = DispatchQueue(label: "ryumetal.generated", qos: .default, attributes: .concurrent) // VT pool of 2: 55ms/pair serial cannot hold 41.7ms interval
    let genLock = NSLock()
    var genCache: [String: [CVPixelBuffer]] = [:]
    var genComputingKeys: Set<String> = []
    var genEpoch = 0 // bumped on seek/open: queued lookahead work is stale
    func genKey(_ a: VideoFrame, _ b: VideoFrame) -> String {
        "\(smoothMode.persistenceName):\(a.generation):\(flowKey((a.pts, b.pts)))"
    }
    // Oldest-PTS eviction (genLock held). The old removeAll() past
    // the cap wiped every precomputed pair at once -- with deeper
    // lookahead that would guarantee periodic Blend fallbacks.
    func pruneGenCacheLocked(limit: Int) {
        while genCache.count > limit {
            let oldest = genCache.keys.min { x, y in
                func pts(_ k: String) -> Double {
                    // mode:generation:ptsA-ptsB
                    let parts = k.split(separator: ":")
                    guard parts.count == 3,
                          let a = parts[2].split(separator: "-").first
                    else { return 0 }
                    return Double(a) ?? 0
                }
                return pts(x) < pts(y)
            }
            guard let oldest else { break }
            genCache.removeValue(forKey: oldest)
        }
    }
    var genFailedModes: Set<String> = [] // log/fallback once per mode+reason class
    var vtProcessor: Any? = nil // legacy single session, unused by pool
    var vtPool: [(id: Int, proc: Any, w: Int, h: Int, fmt: OSType, busy: Bool)] = [] // genLock
    var vtPoolCreating = 0 // sessions being started, genLock: reserve
    // the slot BEFORE startSession, else concurrent first jobs all
    // see count<2, create >2 wrong-dims sessions (rejected-size
    // attempt first), and the winning canvas attempt then waits
    // forever for a pool slot that can never free (2026-12-26:
    // VT avg 0.0, no-gen, Blend fallback all run).
    var vtPoolNextID = 0 // genLock; index shifts on evict, id doesn't
    let vtPoolSem = DispatchSemaphore(value: 0)
    var genHitCount = 0 // generatedPhaseBuffer hits, genLock
    var genMissCount = 0 // generatedPhaseBuffer misses, genLock
    let rifeSem = DispatchSemaphore(value: 1) // RIFE model stays serial
    var vtSessionSize: (Int, Int)? = nil
    var vtSessionFormat: OSType = 0 // BGRA/P010 attempted first, NV12 420v in practice
    var vtMsAvg: Double = 0 // EMA of computeVT, guarded by genLock
    var vtPrepMsAvg: Double = 0 // EMA CPU input conversion, genLock
    var vtProcessMsAvg: Double = 0 // EMA VT process() wait, genLock
    var vtGPUPipeline: MTLComputePipelineState? = nil // genLock
    var vtGPUPipelineFailed = false // genLock; CPU prep fallback
    var vtGPUQueue: MTLCommandQueue? = nil // genLock; dedicated so
    // prep waitUntilCompleted never queues behind draw buffers
    var vtPrepSource = "" // "GPU"/"CPU" last VT input path, genLock
    // One-entry converted VT input cache: pair (A,B) then (B,C)
    // would reconvert B; the buffer is read-only VT input, reuse
    // is safe. Keyed by pts+generation+dims+format+range, genLock.
    var vtInputCacheKey = ""
    var vtInputCacheBuffer: CVPixelBuffer? = nil
    var vtHardFailKeys: Set<String> = [] // dims|hdr VT rejected: don't retry every pair
    var vtFallbackReason = "" // last VT rejection, shown in stats (main thread)
    // Successful VT attempt per native dims|hdr (native, or downscaled
    // <=1920 wide when native/P010 is rejected): don't re-probe the
    // rejected native config on every pair. Guarded by genLock.
    struct VTAttempt { var width: Int; var height: Int; var format: OSType
                       var label: String
                       // Padded-canvas attempts: width/height are the
                       // standard canvas VT sees (1920x1080/1280x720),
                       // content is letterboxed inside it and cropped
                       // back out of generated frames. Equal otherwise.
                       var contentWidth: Int = 0; var contentHeight: Int = 0 }
    var vtAttemptCache: [String: VTAttempt] = [:]
    var vtInputLabel = "" // e.g. "1920x872 1080p-input" (main thread, stats)
    // Dedicated Spatial scaler for downscaled VT generated frames
    // (1920x872 -> output) while the main scaler is bypassed at 4K.
    var vtSpatialScaler: MTLFXSpatialScaler?
    var vtSpatialKey = ""
    var vtUpscaledTexture: MTLTexture?
    // VT-SR scaler (VTLowLatencySuperResolutionScaler, Neural Engine):
    // real frames are upscaled a pair ahead on a background queue and
    // cached per PTS, exactly like the root cached-upscale path; draw
    // converts the cached buffer to a texture and Spatial-resizes to
    // output only if the VT scale factor doesn't land on it. Cache
    // miss / rejection -> Temporal encode that draw (never a stall).
    let vtSRQueue = DispatchQueue(label: "ryumetal.vtsr", qos: .userInitiated)
    let vtSRLock = NSLock()
    var vtSRCache: [String: VTSRCacheEntry] = [:] // gen|pts|in->out
    var vtSRCacheOrder: [String] = [] // insertion order, evict oldest
    var vtSRMissCount = 0 // distinct frames with no exact cache hit
    var vtSRHeldCount = 0 // of those, held nearest VT-SR frame instead
    var vtSRMissCountedKeys: Set<String> = []
    var vtSRHeldCountedKeys: Set<String> = []
    var vtSRCurrentPTS: Double = -1 // cur frame PTS (stale-work gate)
    var vtSRCurrentGeneration = -1
    var vtSRFrameInterval: Double = 0 // source frame duration estimate
    var vtSREpoch = 0 // bumped on seek/open: queued work is discarded
    var vtSRComputingKeys: Set<String> = []
    var vtSRFailedKeys: Set<String> = [] // dims|out rejected: Temporal, no retry
    var vtSRLoggedFactorKeys: Set<String> = [] // canvas|out factor log once
    var vtSRAttemptCache: [String: String] = [:] // src->out: winning canvas
    var vtSRProcessor: Any? = nil // VTFrameProcessor (macOS 26)
    var vtSRSessionKey = "" // in dims|factor|format
    var vtSRMsAvg: Double = 0 // EMA, guarded by vtSRLock
    var vtSRLabel = "" // e.g. "2.0x 1920x1080->3840x2160 420v" (main, stats)
    var vtSRFallbackReason = "" // last rejection (main, stats/button)
    var vtSRConvertedTexture: MTLTexture? // NV12 SR output -> BGRA intermediate
    var metalFXInterpolator: Any? = nil // MTLFXFrameInterpolator (macOS 26)
    var metalFXTemporalScaler: Any? = nil // dedicated scaler if effective is Spatial
    var metalFXKey = ""
    var metalFXEncodedPair: (Double, Double)? = nil
    var rifeModel: MLModel? = nil
    var rifeModelChecked = false
    var genChromaTexture: MTLTexture?
    var genConvertedTexture: MTLTexture? // NV12 generated -> BGRA intermediate
    var genUpscaledTextures: [MTLTexture?] = [nil, nil, nil]
    var genUpscaledKey = ""
    weak var metalView: MTKView?
    var lastEnergyFPS = 120
    var lastSubtitleRenderKey = "" 
    var flowMsAvg: Double = 0 // EMA, guarded by flowLock
    var flowSlowWarned = false // guarded by flowLock; warn once per slow episode
    let gpuStatsLock = NSLock()
    let saveQueue = DispatchQueue(label: "ryumetal.statesave", qos: .utility)

    init(device: MTLDevice) {
        self.device = device
        self.queue = device.makeCommandQueue()!
        super.init()
        let globalState = StateStore.load()["__global__"]
        globalSmoothDefault = Self.smoothMode(from: globalState?.smooth)
        globalEDRDefault = globalState?.edrEnabled
        edrEnabled = globalEDRDefault ?? false // surface applied on open/tick
        globalSDRExpansionDefault = globalState.flatMap {
            SDRExpansion(rawValue: $0.sdrExpansion) }
        sdrExpansion = globalSDRExpansionDefault ?? .off
        globalMotionBlurDefault = globalState.flatMap {
            MotionBlurMode(rawValue: $0.motionBlur) }
        motionBlur = globalMotionBlurDefault ?? .off
        templateMode = globalState.flatMap {
            TemplateMode(rawValue: $0.templateMode) } ?? .auto
        animeTemplate = globalState?.animeTemplate ?? .animeDefault
        hdrTemplate = globalState?.hdrTemplate ?? .hdrDefault
        customTemplate = globalState?.customTemplate
        graphEnabled = globalState?.graphEnabled ?? false
        governorEnabled = globalState?.governorEnabled ?? true
        audioOutputDeviceUID = globalState?.audioOutputDeviceUID
        var cache: CVMetalTextureCache?
        if CVMetalTextureCacheCreate(nil, nil, device, nil, &cache) == kCVReturnSuccess {
            textureCache = cache
        } else {
            print("RyuMetal zero-copy: CVMetalTextureCacheCreate failed; copy path only")
            fflush(stdout)
        }
        makePostPipeline()
        makeChromaPipeline()
        makeInterpPipeline()
        makeFusedInterpChromaPipeline()
        makeOutputInterpPipeline()
        makeWarpPostPipeline()
        makeHDRPipeline()
        makeSDRPlanarPipeline()
        makeFinalEffectsPipeline()
    }
    func gpuPassesLine() -> String {
        gpuStatsLock.lock(); let stages = gpuStageMsAvg; gpuStatsLock.unlock()
        func v(_ k: String) -> Double { stages[k] ?? 0 }
        return String(format: "GPU passes:  scaler %.2f  warp %.2f\n             post %.2f  blur %.2f  prep %.2f ms",
                      v("scaler"), v("warp"), v("post"), v("blur"), v("prep"))
    }
    func statsText() -> String {
        // Readability layout (2026-12-27): grouped sections, one fact
        // per line; short related pairs share a line (Ryu 2026-12-27).
        // Aligned label column. Panel wraps, never clips.
        func row(_ label: String, _ value: String) -> String {
            let l = label + ":"
            return l + String(repeating: " ", count: max(1, 13 - l.count)) + value
        }
        func cont(_ value: String) -> String {
            String(repeating: " ", count: 13) + value
        }
        let file = currentURL?.lastPathComponent ?? "-"
        let refresh = refreshInterval > 0 ? 1.0 / refreshInterval : 0
        let scalerName: String
        if scalerBypass {
            scalerName = "Bypass (native)"
        } else if governorEnabled && governorLevel >= 3
                    && effectiveScalerMode == .spatial {
            scalerName = "Spatial (governor)"
        } else if adaptiveSpatialActive && effectiveScalerMode == .spatial {
            scalerName = "Spatial (adaptive)"
        } else if scalerMode == .vtsr && staticFrame == nil {
            vtSRLock.lock()
            let srAvg = vtSRMsAvg
            let srMiss = vtSRMissCount, srHeld = vtSRHeldCount
            vtSRLock.unlock()
            var name = String(format: "VT-SR (avg %.1f ms", srAvg)
            if !vtSRLabel.isEmpty { name += ", \(vtSRLabel)" }
            name += ", miss \(srMiss) held \(srHeld))"
            if !vtSRFallbackReason.isEmpty {
                name += " fallback Temporal: \(vtSRFallbackReason)"
            }
            scalerName = name
        } else if staticFrame == nil && effectiveScalerMode == .temporal
                    && temporalScaler != nil {
            scalerName = "Temporal"
        } else {
            scalerName = "Spatial"
        }
        let inW = curFrame?.width ?? scalerInW, inH = curFrame?.height ?? scalerInH
        _ = refreshEDRHeadroom()
        // OUTPUT section rows
        var outputRows: [String] = []
        outputRows.append(row("Output", edrActive
            ? String(format: "EDR rgba16Float extendedLinearSRGB  headroom %.2fx", edrHeadroom)
            : String(format: "SDR bgra8%@  headroom %.2fx",
                     edrEnabled ? " (EDR unavailable)" : "", edrHeadroom)))
        if sdrExpansion != .off {
            outputRows.append(row("SDR->HDR", sdrExpansionActive
                ? String(format: "%@ peak %.2fx", sdrExpansion.label,
                         sdrExpansion.peak(headroom: edrHeadroom))
                : "\(sdrExpansion.label) (inactive: \(curFrame?.isHDR == true ? "HDR source" : "EDR off"))"))
        }
        // Plain-words verdict, not format names: future Ryu should not
        // need to remember what rgba16Float/bgra8 mean (2026-12-26).
        if !edrActive {
            outputRows.append(row("Precision", edrEnabled
                ? "8-BIT OUTPUT — EDR unavailable; check TV HDR mode / headroom"
                : "8-BIT OUTPUT — turn EDR on; smoother gradients"))
        } else if smoothMode == .vt || smoothMode == .rife {
            outputRows.append(row("Precision", "MOSTLY FULL — nothing to change (\(smoothMode.name) gen frames 8-bit, dithered)"))
        } else {
            outputRows.append(row("Precision", "FULL — nothing to change (float to display, smooth gradients)"))
        }
        // QUALITY tail rows (effects/template/governor/graph)
        thumbLock.lock(); let thumbReady = thumbImages.count
        let thumbTotal = thumbSlotCount; thumbLock.unlock()
        var qualityTail: [String] = []
        qualityTail.append(row("Blur", "\(effectiveMotionBlur.label)\(governorEnabled && governorLevel >= 1 && motionBlur != .off ? " (governor, pref \(motionBlur.label))" : "")  Thumbs \(thumbReady)/\(thumbTotal)"))
        let templateText = "\(templateMode.label)\(appliedTemplateName.isEmpty ? "" : " -> \(appliedTemplateName)")\(templatePending ? " (pending)" : "")"
        gpuStatsLock.lock(); let govGPU = gpuMsAvg; gpuStatsLock.unlock()
        if governorEnabled {
            qualityTail.append(row("Governor", String(
                format: "On L%d/3%@  budget %.1f ms  GPU %.2f ms",
                governorLevel,
                governorLevel > 0 ? " (\(governorStageName(governorLevel)))" : "",
                governorBudgetMs, govGPU)))
            qualityTail[qualityTail.count - 1] += govMissedFrac > 0.02
                ? String(format: " — missing vsync %.0f%%, will degrade to recover fps",
                         govMissedFrac * 100)
                : " — holding vsync, full quality kept"
        } else {
            qualityTail.append(row("Governor", "Off"))
        }
        for gl in frameGraph.statsLine(enabled: graphEnabled).split(separator: "\n") {
            var s = String(gl)
            if s.hasPrefix("Graph ms: ") {
                let rest = String(s.dropFirst("Graph ms: ".count))
                if let r = rest.range(of: " | pool ") {
                    qualityTail.append(row("Graph ms", String(rest[..<r.lowerBound]) + "  pool " + String(rest[r.upperBound...])))
                } else {
                    qualityTail.append(row("Graph ms", rest))
                }
            } else if s.hasPrefix("Graph: ") {
                s = String(s.dropFirst("Graph: ".count))
                qualityTail.append(row("Graph", s))
            } else {
                qualityTail.append(cont(s))
            }
        }
        func section(_ title: String, _ rows: [String]) -> String {
            ([title] + rows).joined(separator: "\n")
        }
        var sections: [String] = []
        if let player {
            let st = player.statsSnapshot()
            let fps = st.fps > 0 ? String(format: "%.3f fps", st.fps) : "- fps"
            let br = st.bitrate > 0 ? String(format: "%.1f Mb/s", Double(st.bitrate) / 1_000_000) : "- Mb/s"
            let avText = curFrame.map { String(format: "  A/V %+.0f ms", ($0.pts - player.clock()) * 1000) } ?? ""
            sections.append(section("FILE", [
                row("File", file),
                row("Video", "\(st.videoCodec) \(st.width)x\(st.height)  \(fps)  \(br)"),
                row("Decoder", (st.hardwareDecode
                    ? "VideoToolbox (hw\(st.zeroCopy ? ", zero-copy" : ", copy"))"
                    : "Software") + avText),
            ]))
            var play: [String] = [
                row("Display", String(format: "%.1f Hz  Draw %.1f fps", refresh, drawFPS)),
            ]
            gpuStatsLock.lock(); let intervals = presentedIntervals; gpuStatsLock.unlock()
            if intervals.count >= 30 {
                let sorted = intervals.sorted()
                let p50 = sorted[sorted.count / 2]
                let p99 = sorted[min(sorted.count - 1,
                                     Int(Double(sorted.count) * 0.99))]
                play.append(row("Frame time", String(
                    format: "p50 %.2f  p99 %.2f  max %.2f ms (last %d)", p50, p99, sorted.last ?? 0, sorted.count)))
            }
            play.append(row("Frames", String(format: "dropped %d  late %d  queue %d/%d  buffer %.2f s",
                                            droppedFrames, lateFrames, st.queueDepth, st.queueCap, st.bufferSeconds)))
            sections.append(section("PLAYBACK", play))
            var quality: [String] = [
                row("Scaler", "\(scalerName)\(rootPathActive ? " (cached)" : "")  \(inW)x\(inH) -> \(scalerOutW)x\(scalerOutH)"),
            ]
            if smoothMode == .flow {
                flowLock.lock(); let avg = flowMsAvg; flowLock.unlock()
                quality.append(row("Smooth", String(format: "Flow (flow avg %.1f ms)", avg)))
            } else if smoothMode == .vt {
                genLock.lock()
                let avg = vtMsAvg, prep = vtPrepMsAvg, proc = vtProcessMsAvg
                let prepSrc = vtPrepSource
                genLock.unlock()
                let fmt = vtSessionFormat == 0 ? "-" : Player.fourCC(vtSessionFormat)
                quality.append(row("Smooth", String(format: "VT avg %.1f ms = prep %.1f %@ + process %.1f ms  %@%@",
                                           avg, prep, prepSrc, proc, fmt,
                                           vtInputLabel.isEmpty ? "" : "  \(vtInputLabel)")))
                if !vtFallbackReason.isEmpty {
                    quality.append(cont("fallback Blend: \(vtFallbackReason)"))
                }
                genLock.lock()
                let hits = genHitCount, misses = genMissCount
                let cacheN = genCache.count, computingN = genComputingKeys.count
                let poolN = vtPool.count
                genLock.unlock()
                let total = hits + misses
                let hitPct = total > 0 ? hits * 100 / total : 0
                quality.append(row("Gen frames", "hit \(hitPct)% (\(hits)/\(misses))  cache \(cacheN)  computing \(computingN)  pool \(poolN)"))
                quality.append(cont(total == 0 ? "no generated draws yet"
                    : hitPct >= 80 ? "VT keeping up"
                    : "VT behind, Blend fallback on misses"))
            } else {
                quality.append(row("Smooth", smoothMode.name))
            }
            quality.append(row("Post", "\(postProfile.label)  Template \(templateText)"))
            quality += qualityTail
            sections.append(section("QUALITY", quality))
            var out = outputRows
            if player.isHDR {
                let kind = player.dvProfile >= 0 ? "Dolby Vision P\(player.dvProfile)"
                    : player.isHLG ? "HLG" : "HDR10"
                out.append(row("HDR", String(format: "%@  peak %.0f nits",
                                             kind, Double(smoothedPeak))))
                if let dovi = curFrame?.dovi, dovi.hasRPU {
                    out.append(row("DV trim", String(
                        format: "s %.2f  o %+.2f  p %.2f  sat %+.2f",
                        Double(smoothedTrim.slope), Double(smoothedTrim.offset),
                        Double(smoothedTrim.power), Double(dovi.trimSaturation))))
                }
            } else {
                out.append(row("HDR", "SDR"))
            }
            sections.append(section("OUTPUT", out))
            var audio: [String] = []
            if st.audioChannels > 0 {
                audio.append(row("Audio", "\(st.audioCodec) \(st.audioSampleRate) Hz \(st.audioChannels)ch -> stereo float32 \(st.audioOutputRate) Hz"))
            } else {
                audio.append(row("Audio", st.audioCodec))
            }
            audio.append(row("Subs", st.subtitleLabel))
            sections.append(section("AUDIO", audio))
            gpuStatsLock.lock(); let gpuAvg = gpuMsAvg; gpuStatsLock.unlock()
            var perf = [row("GPU", String(format: "%.2f ms  Decode CPU %.2f ms", gpuAvg, st.decodeMsAvg))]
            if !graphEnabled { perf.append(gpuPassesLine()) }
            sections.append(section("PERFORMANCE", perf))
        } else {
            sections.append(section("FILE", [
                row("File", file),
                row("Video", "image \(inW)x\(inH)"),
            ]))
            sections.append(section("PLAYBACK", [
                row("Display", String(format: "%.1f Hz  Draw %.1f fps", refresh, drawFPS)),
            ]))
            sections.append(section("QUALITY", [
                row("Scaler", "\(scalerName)  \(inW)x\(inH) -> \(scalerOutW)x\(scalerOutH)"),
                row("Post", "\(postProfile.label)  Template \(templateText)"),
            ] + qualityTail))
            sections.append(section("OUTPUT", outputRows))
            gpuStatsLock.lock(); let gpuAvg = gpuMsAvg; gpuStatsLock.unlock()
            var perf = [row("GPU", String(format: "%.2f ms", gpuAvg))]
            if !graphEnabled { perf.append(gpuPassesLine()) }
            sections.append(section("PERFORMANCE", perf))
        }
        return sections.joined(separator: "\n\n")
    }
    func toggleScaler() -> String {
        if scalerBypass && !forceScalerBypass {
            return "Scaler: Bypass (native)"
        }
        // Manual choice wins: cycle Temporal -> Spatial -> VT-SR from
        // the effective (possibly adaptive-Spatial) mode and disable
        // adaptive for the session. Leaving a template bypass counts.
        forceScalerBypass = false
        scalerMode = effectiveScalerMode.next
        adaptiveSpatialActive = false
        adaptiveOverrideForSession = true
        adaptiveHighSince = nil; adaptiveLowSince = nil
        needsTemporalReset = true
        // Root cache identity includes the mode, but drop slots now so
        // the first draw in the new mode can't reuse the old upscale.
        upscaledCurPTS = -1; upscaledNextPTS = -1; upscaledCacheKey = ""
        if scalerMode == .vtsr, scalerOutW > 0, scalerOutH > 0 {
            maybeComputeVTSR(outW: scalerOutW, outH: scalerOutH)
        }
        resetGovernor()
        print("RyuMetal scaler manual -> \(scalerMode.label) (adaptive overridden for session)")
        fflush(stdout)
        markManualOverride()
        saveState()
        return "Scaler: \(scalerMode.label)"
    }
    func cyclePostProfile() -> String {
        postProfile = postProfile.next
        resetGovernor()
        markManualOverride()
        saveState()
        print("RyuMetal post -> \(postProfile.rawValue)"); fflush(stdout)
        return "Post: \(postProfile.label)"
    }
    // Current screen EDR headroom (1.0 = SDR-only surface). The
    // maximum* value tracks display brightness/HDR mode; potential*
    // is the panel ceiling. Use the live value: it is what the
    // compositor will actually grant this window right now.
    func refreshEDRHeadroom() -> Float {
        let screen = metalView?.window?.screen ?? NSScreen.main
        let v = screen?.maximumExtendedDynamicRangeColorComponentValue ?? 1
        edrHeadroom = Float(max(1, v))
        return edrHeadroom
    }
    // Configure (or tear down) the EDR drawable surface. Must run on
    // the main thread (all callers are UI/open/tick). Switching the
    // pixel format invalidates every format-sensitive cache: final
    // frame, tone-mapped intermediates, scaler/mid, VT upscales.
    func applyEDRSurface() {
        guard let view = metalView else { return }
        let headroom = refreshEDRHeadroom()
        let wantEDR = edrEnabled && headroom > 1.01
        if wantEDR == edrActive
            && view.colorPixelFormat == (wantEDR ? .rgba16Float : .bgra8Unorm) {
            return // already configured; headroom value still refreshed
        }
        edrActive = wantEDR
        view.colorPixelFormat = wantEDR ? .rgba16Float : .bgra8Unorm
        if let layer = view.layer as? CAMetalLayer {
            layer.wantsExtendedDynamicRangeContent = wantEDR
            // extendedLinearSRGB: 1.0 = SDR diffuse white, >1 =
            // highlights up to headroom. SDR content is linearized
            // in the post pass so it looks unchanged; HDR tone-map
            // outputs linear nits/100 (see tonemapRGB EDR branch).
            layer.colorspace = CGColorSpace(
                name: wantEDR ? CGColorSpace.extendedLinearSRGB
                              : CGColorSpace.sRGB)
        }
        cachedFrameTexture = nil; cachedFrameKey = nil
        cacheCandidateKey = nil; cacheCandidateCount = 0
        hdrOutTexture = nil; hdrNextTexture = nil; interpTexture = nil
        tonemappedCurPTS = -1; tonemappedNextPTS = -1
        scaler = nil; temporalScaler = nil; midTexture = nil
        scalerInW = 0; scalerInH = 0; scalerOutW = 0; scalerOutH = 0
        needsTemporalReset = true
        vtSpatialScaler = nil; vtSpatialKey = ""
        genUpscaledTextures = [nil, nil, nil]; genUpscaledKey = ""
        print("RyuMetal EDR: \(wantEDR ? "active rgba16Float extendedLinearSRGB" : "SDR bgra8") headroom=\(String(format: "%.2f", headroom))x pref=\(edrEnabled)")
        fflush(stdout)
    }
    func toggleEDR() -> String {
        edrEnabled.toggle()
        globalEDRDefault = edrEnabled // explicit choice = new-file default
        applyEDRSurface()
        markManualOverride()
        saveState()
        if edrEnabled && !edrActive {
            return String(format: "HDR EDR unavailable (headroom %.2fx), SDR tone-map", edrHeadroom)
        }
        return edrActive
            ? String(format: "HDR: EDR (headroom %.2fx)", edrHeadroom)
            : "HDR: SDR tone-map"
    }
    func cycleSDRExpansion() -> String {
        sdrExpansion = sdrExpansion.next
        globalSDRExpansionDefault = sdrExpansion
        cachedFrameTexture = nil; cachedFrameKey = nil
        cacheCandidateKey = nil; cacheCandidateCount = 0
        markManualOverride()
        saveState()
        print("RyuMetal SDR->HDR expansion -> \(sdrExpansion.rawValue)")
        fflush(stdout)
        if sdrExpansion == .off { return "SDR->HDR: Off" }
        if curFrame?.isHDR == true {
            return "SDR->HDR: \(sdrExpansion.label) (HDR source: no expansion)"
        }
        if !edrActive {
            return "SDR->HDR: \(sdrExpansion.label) (enable HDR:EDR to apply)"
        }
        return String(format: "SDR->HDR: %@ (peak %.2fx)",
                      sdrExpansion.label,
                      sdrExpansion.peak(headroom: edrHeadroom))
    }
    func toggleGraph() -> String {
        graphEnabled.toggle()
        graphDirty = true
        // Re-render the next draw through the newly chosen path even
        // if paused/static (final-frame cache would blit the old one).
        cachedFrameTexture = nil; cachedFrameKey = nil
        cacheCandidateKey = nil; cacheCandidateCount = 0
        saveState()
        print("RyuMetal frame graph -> \(graphEnabled ? "on" : "off")")
        fflush(stdout)
        return graphEnabled ? "Frame Graph: On (SDR root chain)"
                            : "Frame Graph: Off"
    }
    func cycleMotionBlur() -> String {
        motionBlur = motionBlur.next
        resetGovernor()
        globalMotionBlurDefault = motionBlur
        accumValid = false
        cachedFrameTexture = nil; cachedFrameKey = nil
        markManualOverride()
        saveState()
        print("RyuMetal motion blur -> \(motionBlur.rawValue)"); fflush(stdout)
        return "Motion Blur: \(motionBlur.label)"
    }
    func toggleSmooth() -> String {
        // Cycle Off -> Blend -> Flow -> VT -> (RIFE if a model file
        // exists) -> Off. Right-click = Off from any state. Synchronous:
        // a click takes effect immediately, nothing switches modes
        // behind the user's back (flow-slow only warns).
        let tooWide = (curFrame?.width ?? 0) > 2560
        switch smoothMode {
        case .off: smoothMode = .blend; nextFrameData = nil // draw refills pair
        case .blend:
            if tooWide {
                // 4K test path: Flow/RIFE stay capped, VT is allowed.
                smoothMode = .vt; maybeComputeGenerated()
            } else {
                smoothMode = .flow; maybeComputeFlow()
            }
        case .flow: smoothMode = .vt; maybeComputeGenerated(); maybeComputeFlow()
        case .vt:
            if !tooWide, Self.rifeModelURL() != nil {
                smoothMode = .rife; maybeComputeGenerated(); maybeComputeFlow()
            } else {
                smoothMode = .off
                print("RyuMetal smooth: RIFE skipped (no RIFE.mlpackage in ~/Library/Application Support/RyuMetal or ~/.config/ryumetal)"); fflush(stdout)
            }
        case .rife: smoothMode = .off
        }
        alphaLogCount = 0; lastAlphaPair = nil; lastAlpha = -1
        flowLock.lock(); flowSlowWarned = false; flowLock.unlock()
        globalSmoothDefault = smoothMode // explicit choice = new-file default
        markManualOverride()
        saveState()
        print("RyuMetal smooth -> \(smoothMode)"); fflush(stdout)
        return "Smooth: \(smoothName)"
    }
    // One-click Off (right-click on Smooth button), from any state.
    func setSmoothOff() -> String {
        smoothMode = .off
        alphaLogCount = 0; lastAlphaPair = nil; lastAlpha = -1
        flowLock.lock(); flowSlowWarned = false; flowLock.unlock()
        globalSmoothDefault = .off
        markManualOverride()
        saveState()
        print("RyuMetal smooth -> off (right-click)"); fflush(stdout)
        return "Smooth: Off"
    }
    func makeInterpPipeline() {
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        struct InterpUniforms { float alpha; int useFlow; float flowScale; float flowSign; };
        // FP16 colour math (optimization 3): positions/flow/alpha stay
        // float; only sampled colour is half. Output is bgra8/rgba16, and
        // dither downstream covers the ~1/2048 half step near 1.0.
        static half4 sampleBilinear(texture2d<float, access::read> tex, float2 pos) {
            float2 maxPos = float2(tex.get_width() - 1, tex.get_height() - 1);
            pos = clamp(pos, float2(0.0), maxPos);
            uint2 p0 = uint2(pos);
            uint2 p1 = min(p0 + 1, uint2(maxPos));
            float2 f = pos - float2(p0);
            half4 a = half4(tex.read(uint2(p0.x, p0.y)));
            half4 b = half4(tex.read(uint2(p1.x, p0.y)));
            half4 c = half4(tex.read(uint2(p0.x, p1.y)));
            half4 d = half4(tex.read(uint2(p1.x, p1.y)));
            return mix(mix(a, b, half(f.x)), mix(c, d, half(f.x)), half(f.y));
        }
        kernel void interp(texture2d<float, access::read> prevTex [[texture(0)]],
                           texture2d<float, access::read> nextTex [[texture(1)]],
                           texture2d<float, access::read> flowTex [[texture(2)]],
                           texture2d<float, access::write> outTex [[texture(3)]],
                           constant InterpUniforms &u [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
            if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
            float2 pos = float2(gid);
            if (u.useFlow == 0) { // Blend: direct mix, no bilinear taps
                outTex.write(float4(mix(half4(prevTex.read(gid)),
                                        half4(nextTex.read(gid)), half(u.alpha))), gid);
                return;
            }
            float2 flow = float2(0.0);
            if (u.useFlow != 0) {
                // Bilinear-sample the quarter-res flow field. Nearest lookup
                // (gid/4) made displacement jump in 4x4 blocks, so generated
                // frames stepped against real ones even with the right sign.
                float2 fpos = (pos + 0.5) / 4.0 - 0.5;
                float2 fmax = float2(flowTex.get_width() - 1, flowTex.get_height() - 1);
                fpos = clamp(fpos, float2(0.0), fmax);
                uint2 fp0 = uint2(fpos);
                uint2 fp1 = min(fp0 + 1, uint2(fmax));
                float2 ff = fpos - float2(fp0);
                float2 fa = flowTex.read(uint2(fp0.x, fp0.y)).rg;
                float2 fb = flowTex.read(uint2(fp1.x, fp0.y)).rg;
                float2 fc = flowTex.read(uint2(fp0.x, fp1.y)).rg;
                float2 fd = flowTex.read(uint2(fp1.x, fp1.y)).rg;
                flow = mix(mix(fa, fb, ff.x), mix(fc, fd, ff.x), ff.y)
                     * u.flowScale * u.flowSign; // flowSign=-1: Vision vectors point next->prev in this setup (verified by A/B, FlowInv won)
            }
            // After flowSign negation, flow = prev->next displacement.
            // Vision (targeted=prev, handler=next) actually returns the
            // reverse direction here — user A/B test 2026-12-25: negated
            // (former FlowInv) definitely better, so negation is standard.
            // Object at p in prev is at p+flow in next, p+alpha*flow midway:
            // sample prev behind, next ahead.
            // Clamp wild vectors (quarter-res low-accuracy flow on live
            // action): a spurious huge vector warps a pixel across the
            // frame for one generated frame = visible flicker.
            float mag = length(flow);
            if (mag > 96.0) flow *= 96.0 / mag;
            half4 a = sampleBilinear(prevTex, pos - u.alpha * flow);
            half4 b = sampleBilinear(nextTex, pos + (1.0 - u.alpha) * flow);
            half4 warped = mix(a, b, half(u.alpha));
            // Occlusion handling: where the forward/backward warped
            // samples disagree, the flow is wrong there (object edge,
            // disocclusion, grain) and warped output flickers/ghosts
            // against the neighbouring real frames. Fall back per-pixel
            // to plain Blend, cross-faded by disagreement so the switch
            // itself doesn't pop. Large displacement is also trusted
            // less (occlusion area grows with motion).
            float diff = float(max(max(abs(a.r - b.r), abs(a.g - b.g)), abs(a.b - b.b)));
            float occ = smoothstep(0.07, 0.30, diff);
            occ = max(occ, smoothstep(36.0, 96.0, mag) * 0.65);
            half4 blend = mix(half4(prevTex.read(gid)), half4(nextTex.read(gid)), half(u.alpha));
            outTex.write(float4(mix(blend, warped, half(1.0 - occ))), gid);
        }
        """
        if let lib = try? device.makeLibrary(source: src, options: nil),
           let fn = lib.makeFunction(name: "interp") {
            interpPipeline = try? device.makeComputePipelineState(function: fn)
        }
    }

    // Fused interpolation + chroma reconstruction (optimization 2):
    // one kernel instead of interp -> texture -> chroma -> texture.
    // Each 16x16 threadgroup computes the interpolated (Blend mix or
    // Flow warp incl. occlusion fallback) 18x18 tile with 1px halo
    // into threadgroup memory, barriers, then runs the exact guided
    // chroma reconstruction from shared memory, writing straight to
    // the scaler-input texture. Math is identical to the two passes
    // (only difference: no bgra8 quantization of the intermediate).
    // Eligible: SDR, Anime chroma, source below output (scaler on),
    // alpha strictly between frames. HDR / no-chroma profiles /
    // alpha 0|1 keep the separate passes.
    func makeFusedInterpChromaPipeline() {
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        struct FusedUniforms { float alpha; int useFlow; float flowScale;
                               float flowSign; float chromaAmt;
                               float pad0; float pad1; float pad2; };
        static half4 sampleBilinear(texture2d<float, access::read> tex, float2 pos) {
            float2 maxPos = float2(tex.get_width() - 1, tex.get_height() - 1);
            pos = clamp(pos, float2(0.0), maxPos);
            uint2 p0 = uint2(pos);
            uint2 p1 = min(p0 + 1, uint2(maxPos));
            float2 f = pos - float2(p0);
            half4 a = half4(tex.read(uint2(p0.x, p0.y)));
            half4 b = half4(tex.read(uint2(p1.x, p0.y)));
            half4 c = half4(tex.read(uint2(p0.x, p1.y)));
            half4 d = half4(tex.read(uint2(p1.x, p1.y)));
            return mix(mix(a, b, half(f.x)), mix(c, d, half(f.x)), half(f.y));
        }
        // Identical to the interp kernel's per-pixel result (FP16 colour).
        static half4 interpSample(texture2d<float, access::read> prevTex,
                                   texture2d<float, access::read> nextTex,
                                   texture2d<float, access::read> flowTex,
                                   constant FusedUniforms &u, uint2 gid) {
            if (u.useFlow == 0) {
                return mix(half4(prevTex.read(gid)), half4(nextTex.read(gid)), half(u.alpha));
            }
            float2 pos = float2(gid);
            float2 fpos = (pos + 0.5) / 4.0 - 0.5;
            float2 fmax = float2(flowTex.get_width() - 1, flowTex.get_height() - 1);
            fpos = clamp(fpos, float2(0.0), fmax);
            uint2 fp0 = uint2(fpos);
            uint2 fp1 = min(fp0 + 1, uint2(fmax));
            float2 ff = fpos - float2(fp0);
            float2 fa = flowTex.read(uint2(fp0.x, fp0.y)).rg;
            float2 fb = flowTex.read(uint2(fp1.x, fp0.y)).rg;
            float2 fc = flowTex.read(uint2(fp0.x, fp1.y)).rg;
            float2 fd = flowTex.read(uint2(fp1.x, fp1.y)).rg;
            float2 flow = mix(mix(fa, fb, ff.x), mix(fc, fd, ff.x), ff.y)
                        * u.flowScale * u.flowSign;
            float mag = length(flow);
            if (mag > 96.0) flow *= 96.0 / mag;
            half4 a = sampleBilinear(prevTex, pos - u.alpha * flow);
            half4 b = sampleBilinear(nextTex, pos + (1.0 - u.alpha) * flow);
            half4 warped = mix(a, b, half(u.alpha));
            float diff = float(max(max(abs(a.r - b.r), abs(a.g - b.g)), abs(a.b - b.b)));
            float occ = smoothstep(0.07, 0.30, diff);
            occ = max(occ, smoothstep(36.0, 96.0, mag) * 0.65);
            half4 blend = mix(half4(prevTex.read(gid)), half4(nextTex.read(gid)), half(u.alpha));
            return mix(blend, warped, half(1.0 - occ));
        }
        static half3 toYCbCr(half3 rgb) {
            half y = dot(rgb, half3(0.2126h, 0.7152h, 0.0722h));
            return half3(y, (rgb.b - y) * 0.5389h, (rgb.r - y) * 0.6350h);
        }
        kernel void interpChroma(texture2d<float, access::read> prevTex [[texture(0)]],
                                 texture2d<float, access::read> nextTex [[texture(1)]],
                                 texture2d<float, access::read> flowTex [[texture(2)]],
                                 texture2d<float, access::write> outTex [[texture(3)]],
                                 constant FusedUniforms &u [[buffer(0)]],
                                 uint2 groupPos [[threadgroup_position_in_grid]],
                                 uint2 localPos [[thread_position_in_threadgroup]]) {
            threadgroup half4 tile[18 * 18]; // FP16 tile: half the shared memory
            int2 tileOrigin = int2(groupPos) * 16 - 1;
            uint tid = localPos.y * 16 + localPos.x;
            int2 maxCoord = int2(prevTex.get_width() - 1, prevTex.get_height() - 1);
            for (uint i = tid; i < 18 * 18; i += 256) {
                int2 coord = tileOrigin + int2(int(i % 18), int(i / 18));
                uint2 g = uint2(clamp(coord, int2(0), maxCoord));
                tile[i] = interpSample(prevTex, nextTex, flowTex, u, g);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint2 gid = groupPos * 16 + localPos;
            if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
            uint cx = localPos.x + 1, cy = localPos.y + 1;
            half3 center = toYCbCr(tile[cy * 18 + cx].rgb);
            half2 chromaSum = half2(0.0h);
            half weightSum = 0.0h;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    half3 n = toYCbCr(tile[(int(cy) + dy) * 18 + (int(cx) + dx)].rgb);
                    half lumaDiff = n.x - center.x;
                    half w = exp(-lumaDiff * lumaDiff * 400.0h)
                           * (dx == 0 && dy == 0 ? 1.0h : (dx == 0 || dy == 0 ? 0.7h : 0.5h));
                    chromaSum += n.yz * w;
                    weightSum += w;
                }
            }
            half2 guided = chromaSum / max(weightSum, 0.00001h);
            half2 sharpChroma = center.yz + (center.yz - guided) * 1.6h * half(u.chromaAmt);
            half y = center.x;
            half3 rgb = half3(y + 1.5748h * sharpChroma.y,
                              y - 0.1873h * sharpChroma.x - 0.4681h * sharpChroma.y,
                              y + 1.8556h * sharpChroma.x);
            outTex.write(float4(half4(saturate(rgb), 1.0h)), gid);
        }
        """
        if let lib = try? device.makeLibrary(source: src, options: nil),
           let fn = lib.makeFunction(name: "interpChroma") {
            fusedInterpChromaPipeline = try? device.makeComputePipelineState(function: fn)
        }
        if fusedInterpChromaPipeline == nil {
            print("RyuMetal fused interp+chroma pipeline unavailable; separate passes")
            fflush(stdout)
        }
    }
    // Encode interpolation, optionally fused with chroma reconstruction
    // writing to `out` (chromaTexture = scaler input when fused, else
    // interpTexture). Returns false if the requested pipeline is
    // missing so the caller can fall back to separate passes.
    func encodeInterp(cmd: MTLCommandBuffer, prev: MTLTexture, next: MTLTexture,
                      flow: MTLTexture, alpha: Float, useFlow: Bool,
                      fusedChromaAmt: Float?, out: MTLTexture) -> Bool {
        // Fused chroma is BGRA-only; plain interp also serves RGBA16 HDR blend.
        if fusedChromaAmt != nil {
            guard prev.pixelFormat == .bgra8Unorm, next.pixelFormat == .bgra8Unorm,
                  out.pixelFormat == .bgra8Unorm else { return false }
        }
        guard out.width == prev.width, out.height == prev.height,
              let enc = cmd.makeComputeCommandEncoder() else { return false }
        if let chromaAmt = fusedChromaAmt {
            guard let fusedInterpChromaPipeline else { enc.endEncoding(); return false }
            struct FusedUniforms { var alpha: Float; var useFlow: Int32
                                   var flowScale: Float; var flowSign: Float
                                   var chromaAmt: Float
                                   var pad0: Float; var pad1: Float; var pad2: Float }
            var u = FusedUniforms(alpha: alpha, useFlow: useFlow ? 1 : 0,
                                  flowScale: 4.0, flowSign: -1.0,
                                  chromaAmt: chromaAmt, pad0: 0, pad1: 0, pad2: 0)
            enc.setComputePipelineState(fusedInterpChromaPipeline)
            enc.setTexture(prev, index: 0); enc.setTexture(next, index: 1)
            enc.setTexture(flow, index: 2); enc.setTexture(out, index: 3)
            enc.setBytes(&u, length: MemoryLayout<FusedUniforms>.size, index: 0)
            enc.dispatchThreadgroups(
                MTLSize(width: (out.width + 15) / 16, height: (out.height + 15) / 16, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        } else {
            guard let interpPipeline else { enc.endEncoding(); return false }
            struct InterpUniforms { var alpha: Float; var useFlow: Int32
                                    var flowScale: Float; var flowSign: Float }
            var u = InterpUniforms(alpha: alpha, useFlow: useFlow ? 1 : 0,
                                   flowScale: 4.0, flowSign: -1.0)
            enc.setComputePipelineState(interpPipeline)
            enc.setTexture(prev, index: 0); enc.setTexture(next, index: 1)
            enc.setTexture(flow, index: 2); enc.setTexture(out, index: 3)
            enc.setBytes(&u, length: MemoryLayout<InterpUniforms>.size, index: 0)
            enc.dispatchThreads(MTLSize(width: out.width, height: out.height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        }
        enc.endEncoding()
        if fusedChromaAmt != nil, !loggedFusedInterpChroma {
            loggedFusedInterpChroma = true
            print("RyuMetal fused interp+chroma active \(out.width)x\(out.height) flow=\(useFlow)")
            fflush(stdout)
        }
        return true
    }

    // Output-space interpolation (root Flow+Temporal fix): prev/next are
    // already-upscaled (output-sized) cached textures. Flow vectors are
    // sampled from the quarter-res source-space field and scaled by
    // out/src per axis; warp offsets and occlusion magnitude thresholds
    // therefore live in output pixels. Blend is a direct mix. One 4K
    // kernel with 2 bilinear taps replaces chroma+Temporal at 120Hz.
    func makeOutputInterpPipeline() {
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        struct OutInterpUniforms { float alpha; int useFlow; float flowScale;
                                   float flowSign; float scaleX; float scaleY;
                                   float pad0; float pad1; };
        static half4 sampleBilinear(texture2d<float, access::read> tex, float2 pos) {
            float2 maxPos = float2(tex.get_width() - 1, tex.get_height() - 1);
            pos = clamp(pos, float2(0.0), maxPos);
            uint2 p0 = uint2(pos);
            uint2 p1 = min(p0 + 1, uint2(maxPos));
            float2 f = pos - float2(p0);
            half4 a = half4(tex.read(uint2(p0.x, p0.y)));
            half4 b = half4(tex.read(uint2(p1.x, p0.y)));
            half4 c = half4(tex.read(uint2(p0.x, p1.y)));
            half4 d = half4(tex.read(uint2(p1.x, p1.y)));
            return mix(mix(a, b, half(f.x)), mix(c, d, half(f.x)), half(f.y));
        }
        kernel void interpOut(texture2d<float, access::read> prevTex [[texture(0)]],
                              texture2d<float, access::read> nextTex [[texture(1)]],
                              texture2d<float, access::read> flowTex [[texture(2)]],
                              texture2d<float, access::write> outTex [[texture(3)]],
                              constant OutInterpUniforms &u [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
            if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
            if (u.useFlow == 0) {
                outTex.write(float4(mix(half4(prevTex.read(gid)),
                                        half4(nextTex.read(gid)), half(u.alpha))), gid);
                return;
            }
            float2 pos = float2(gid);
            // Source-space position for flow-field lookup.
            float2 srcPos = (pos + 0.5) / float2(u.scaleX, u.scaleY) - 0.5;
            float2 fpos = (srcPos + 0.5) / 4.0 - 0.5;
            float2 fmax = float2(flowTex.get_width() - 1, flowTex.get_height() - 1);
            fpos = clamp(fpos, float2(0.0), fmax);
            uint2 fp0 = uint2(fpos);
            uint2 fp1 = min(fp0 + 1, uint2(fmax));
            float2 ff = fpos - float2(fp0);
            float2 fa = flowTex.read(uint2(fp0.x, fp0.y)).rg;
            float2 fb = flowTex.read(uint2(fp1.x, fp0.y)).rg;
            float2 fc = flowTex.read(uint2(fp0.x, fp1.y)).rg;
            float2 fd = flowTex.read(uint2(fp1.x, fp1.y)).rg;
            float2 flow = mix(mix(fa, fb, ff.x), mix(fc, fd, ff.x), ff.y)
                        * u.flowScale * u.flowSign
                        * float2(u.scaleX, u.scaleY); // source px -> output px
            float mag = length(flow);
            float clampMag = 96.0 * max(u.scaleX, u.scaleY);
            if (mag > clampMag) flow *= clampMag / mag;
            half4 a = sampleBilinear(prevTex, pos - u.alpha * flow);
            half4 b = sampleBilinear(nextTex, pos + (1.0 - u.alpha) * flow);
            half4 warped = mix(a, b, half(u.alpha));
            float diff = float(max(max(abs(a.r - b.r), abs(a.g - b.g)), abs(a.b - b.b)));
            float occ = smoothstep(0.07, 0.30, diff);
            occ = max(occ, smoothstep(36.0 * u.scaleX, 96.0 * u.scaleX, mag) * 0.65);
            half4 blend = mix(half4(prevTex.read(gid)), half4(nextTex.read(gid)), half(u.alpha));
            outTex.write(float4(mix(blend, warped, half(1.0 - occ))), gid);
        }
        """
        if let lib = try? device.makeLibrary(source: src, options: nil),
           let fn = lib.makeFunction(name: "interpOut") {
            outputInterpPipeline = try? device.makeComputePipelineState(function: fn)
        }
        if outputInterpPipeline == nil {
            print("RyuMetal output-space interp pipeline unavailable; old path")
            fflush(stdout)
        }
    }

    // Graph-path warp+post fusion: output-space warp (flow/alpha/
    // occlusion, identical math to interpOut) computed into an 18x18
    // threadgroup tile, then the full post chain (deband/sharpen/
    // sigmoid/dither/grain/EDR-expand/blur-mix, identical to post)
    // reads centre+neighbours from the tile. Eliminates the 4K
    // warpTexture write + post's 5 reads of it every vsync; tile
    // halo means neighbours are warped once, not 5x. SDR root chain
    // only (graph candidate); old path keeps interpOut + post.
    func makeWarpPostPipeline() {
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        struct WarpPostUniforms { int2 offset; int2 outSize;
            float sharpenAmt; float debandAmt; float sigmoidAmt;
            float grainAmt; float ditherAmt; float seed; float edrMode;
            float expandPeak; float blurAlpha; float pad;
            float alpha; int useFlow; float scaleX; float scaleY; };
        static float4 sampleBilinearWP(texture2d<float, access::read> tex, float2 pos) {
            float2 maxPos = float2(tex.get_width() - 1, tex.get_height() - 1);
            pos = clamp(pos, float2(0.0), maxPos);
            uint2 p0 = uint2(pos);
            uint2 p1 = min(p0 + 1, uint2(maxPos));
            float2 f = pos - float2(p0);
            return mix(mix(tex.read(uint2(p0.x,p0.y)), tex.read(uint2(p1.x,p0.y)), f.x),
                       mix(tex.read(uint2(p0.x,p1.y)), tex.read(uint2(p1.x,p1.y)), f.x), f.y);
        }
        static float4 warpSample(texture2d<float, access::read> prevTex,
                                 texture2d<float, access::read> nextTex,
                                 texture2d<float, access::read> flowTex,
                                 constant WarpPostUniforms &u, uint2 gid) {
            if (u.useFlow == 0) {
                return mix(prevTex.read(gid), nextTex.read(gid), u.alpha);
            }
            float2 pos = float2(gid);
            float2 srcPos = (pos + 0.5) / float2(u.scaleX, u.scaleY) - 0.5;
            float2 fpos = (srcPos + 0.5) / 4.0 - 0.5;
            float2 fmax = float2(flowTex.get_width() - 1, flowTex.get_height() - 1);
            fpos = clamp(fpos, float2(0.0), fmax);
            uint2 fp0 = uint2(fpos);
            uint2 fp1 = min(fp0 + 1, uint2(fmax));
            float2 ff = fpos - float2(fp0);
            float2 fa = flowTex.read(uint2(fp0.x, fp0.y)).rg;
            float2 fb = flowTex.read(uint2(fp1.x, fp0.y)).rg;
            float2 fc = flowTex.read(uint2(fp0.x, fp1.y)).rg;
            float2 fd = flowTex.read(uint2(fp1.x, fp1.y)).rg;
            float2 flow = mix(mix(fa, fb, ff.x), mix(fc, fd, ff.x), ff.y)
                        * 4.0 * -1.0 * float2(u.scaleX, u.scaleY);
            float mag = length(flow);
            float clampMag = 96.0 * max(u.scaleX, u.scaleY);
            if (mag > clampMag) flow *= clampMag / mag;
            float4 a = sampleBilinearWP(prevTex, pos - u.alpha * flow);
            float4 b = sampleBilinearWP(nextTex, pos + (1.0 - u.alpha) * flow);
            float4 warped = mix(a, b, u.alpha);
            float diff = max(max(abs(a.r - b.r), abs(a.g - b.g)), abs(a.b - b.b));
            float occ = smoothstep(0.07, 0.30, diff);
            occ = max(occ, smoothstep(36.0 * u.scaleX, 96.0 * u.scaleX, mag) * 0.65);
            float4 blend = mix(prevTex.read(gid), nextTex.read(gid), u.alpha);
            return mix(blend, warped, 1.0 - occ);
        }
        kernel void postWarp(texture2d<float, access::read> prevTex [[texture(0)]],
                             texture2d<float, access::read> nextTex [[texture(1)]],
                             texture2d<float, access::read> flowTex [[texture(2)]],
                             texture2d<float, access::write> outTex [[texture(3)]],
                             texture2d<float, access::read> blurPrev [[texture(4)]],
                             constant WarpPostUniforms &u [[buffer(0)]],
                             uint2 groupPos [[threadgroup_position_in_grid]],
                             uint2 localPos [[thread_position_in_threadgroup]]) {
            threadgroup float4 tile[18 * 18];
            int2 tileOrigin = int2(groupPos) * 16 - 1;
            uint tid = localPos.y * 16 + localPos.x;
            int2 maxCoord = int2(prevTex.get_width() - 1, prevTex.get_height() - 1);
            for (uint i = tid; i < 18 * 18; i += 256) {
                int2 coord = tileOrigin + int2(int(i % 18), int(i / 18));
                uint2 g = uint2(clamp(coord, int2(0), maxCoord));
                tile[i] = warpSample(prevTex, nextTex, flowTex, u, g);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint2 gid = groupPos * 16 + localPos;
            if (int(gid.x) >= u.outSize.x || int(gid.y) >= u.outSize.y) return;
            uint cx = localPos.x + 1, cy = localPos.y + 1;
            float4 c = tile[cy * 18 + cx];
            bool edrLinear = u.edrMode > 1.5;
            float3 rgb = c.rgb;
            if (u.debandAmt > 0.001 || u.sharpenAmt > 0.001) {
                float4 avg = (tile[cy * 18 + cx + 1] + tile[cy * 18 + cx - 1]
                            + tile[(cy + 1) * 18 + cx] + tile[(cy - 1) * 18 + cx]) * 0.25;
                float edge = edrLinear
                    ? length(sqrt(max(c.rgb, 0.0)) - sqrt(max(avg.rgb, 0.0)))
                    : length(c.rgb - avg.rgb);
                float3 debanded = u.debandAmt > 0.001
                    ? mix(c.rgb, mix(avg.rgb, c.rgb, smoothstep(0.0, 0.03, edge)), u.debandAmt)
                    : c.rgb;
                float sharpAmt = u.sharpenAmt * (1.0 - smoothstep(0.05, 0.25, edge));
                rgb = debanded + (debanded - avg.rgb) * sharpAmt;
            }
            if (u.sigmoidAmt > 0.001) {
                float3 cl = clamp(rgb, 0.0, 1.0);
                float3 sig = cl * cl * (3.0 - 2.0 * cl);
                float3 amt = u.sigmoidAmt * (1.0 - smoothstep(0.9, 1.1, rgb));
                rgb = mix(rgb, sig, amt);
            }
            float3 out = rgb;
            if (!edrLinear && u.ditherAmt > 0.001) {
                uint h = gid.x * 374761393u + gid.y * 668265263u;
                h = (h ^ (h >> 13)) * 1274126177u;
                out += (float(h >> 8) * (1.0 / 16777216.0) - 0.5) / 255.0 * u.ditherAmt;
            }
            if (u.grainAmt > 0.0001) {
                uint h = gid.x * 374761393u + gid.y * 668265263u
                       + uint(u.seed) * 2246822519u;
                h = (h ^ (h >> 13)) * 1274126177u;
                float gScale = edrLinear
                    ? clamp(2.0 * sqrt(max(dot(out, float3(0.2126, 0.7152, 0.0722)), 0.0)), 0.15, 2.0)
                    : 1.0;
                out += (float(h >> 8) * (1.0 / 16777216.0) - 0.5) * 2.0 * u.grainAmt * gScale;
            }
            if (u.edrMode > 0.5 && !edrLinear) {
                out = pow(max(out, 0.0), float3(2.2));
                if (u.expandPeak > 1.01) {
                    float y = dot(out, float3(0.2126, 0.7152, 0.0722));
                    float t = smoothstep(0.45, 1.0, y);
                    float mx = max(out.r, max(out.g, out.b));
                    float mn = min(out.r, min(out.g, out.b));
                    float sat = mx > 0.001 ? (mx - mn) / mx : 0.0;
                    float satGuard = 1.0 - 0.5 * smoothstep(0.5, 0.9, sat);
                    float gain = 1.0 + (u.expandPeak - 1.0) * t * t * satGuard;
                    out *= gain;
                    float cap = u.expandPeak;
                    float omx = max(out.r, max(out.g, out.b));
                    if (omx > cap) {
                        float over = omx / cap;
                        out *= (1.0 + (over - 1.0) * 0.25) / over;
                    }
                }
            }
            if (u.blurAlpha > 0.001) {
                float2 hp = (float2(gid) + 0.5)
                    * float2(blurPrev.get_width(), blurPrev.get_height())
                    / float2(max(u.outSize, int2(1))) - 0.5;
                out = mix(out, sampleBilinearWP(blurPrev, hp).rgb, u.blurAlpha);
            }
            uint2 dst = uint2(int2(gid) + u.offset);
            if (dst.x < outTex.get_width() && dst.y < outTex.get_height())
                outTex.write(float4(out, 1.0), dst);
        }
        """
        if let lib = try? device.makeLibrary(source: src, options: nil),
           let fn = lib.makeFunction(name: "postWarp") {
            warpPostPipeline = try? device.makeComputePipelineState(function: fn)
        }
        if warpPostPipeline == nil {
            print("RyuMetal warp+post fused pipeline unavailable; graph uses warpTexture pass")
            fflush(stdout)
        }
    }
    func makeBGRAtexture(width: Int, height: Int) -> MTLTexture? {
        makeTexture(format: .bgra8Unorm, width: width, height: height)
    }
    func makeTexture(format: MTLPixelFormat, width: Int, height: Int) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: width, height: height, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .private
        return device.makeTexture(descriptor: d)
    }
    // Tone-mapped HDR intermediate: bgra8 gamma in SDR mode,
    // rgba16Float linear (>1 highlights) in EDR mode.
    var hdrIntermediateFormat: MTLPixelFormat {
        edrActive ? .rgba16Float : .bgra8Unorm
    }
    func ensureTexture(_ tex: inout MTLTexture?, format: MTLPixelFormat,
                       width: Int, height: Int) {
        if tex == nil || tex!.width != width || tex!.height != height
            || tex!.pixelFormat != format {
            tex = makeTexture(format: format, width: width, height: height)
        }
    }
    // Chroma-reconstruct one real frame into its cache slot (Anime only),
    // or return the base texture untouched for other profiles. Slots swap
    // when the next frame becomes current, so each PTS is done once.
    func chromaCached(cmd: MTLCommandBuffer, frame: VideoFrame, base: MTLTexture,
                      amt: Float, next: Bool) -> MTLTexture? {
        if amt <= 0 { return base }
        guard let chromaPipeline else { return nil }
        // Cross-slot hit: frame was prepared as next, now current (or v.v.)
        if next, chromaCurPTS == frame.pts, let t = chromaCurTexture {
            swap(&chromaCurTexture, &chromaNextTexture)
            swap(&chromaCurPTS, &chromaNextPTS)
            return t
        }
        if !next, chromaNextPTS == frame.pts, let t = chromaNextTexture {
            swap(&chromaCurTexture, &chromaNextTexture)
            swap(&chromaCurPTS, &chromaNextPTS)
            return t
        }
        if next, chromaNextPTS == frame.pts, let t = chromaNextTexture,
           t.width == base.width, t.height == base.height { return t }
        if !next, chromaCurPTS == frame.pts, let t = chromaCurTexture,
           t.width == base.width, t.height == base.height { return t }
        var slot: MTLTexture? = next ? chromaNextTexture : chromaCurTexture
        if slot == nil || slot!.width != base.width || slot!.height != base.height {
            slot = makeBGRAtexture(width: base.width, height: base.height)
        }
        guard let slot, let enc = cmd.makeComputeCommandEncoder() else { return nil }
        var a = amt
        enc.setComputePipelineState(chromaPipeline)
        enc.setTexture(base, index: 0)
        enc.setTexture(slot, index: 1)
        enc.setBytes(&a, length: MemoryLayout<Float>.size, index: 0)
        enc.dispatchThreads(MTLSize(width: base.width, height: base.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        if next { chromaNextTexture = slot; chromaNextPTS = frame.pts }
        else { chromaCurTexture = slot; chromaCurPTS = frame.pts }
        return slot
    }
    // Upscale one real frame into its output-sized cache slot. Temporal
    // encode happens in PTS order (caller ensures cur before next) and
    // exactly once per PTS: accumulation now advances at source rate
    // with real frames only, which is also what Temporal expects —
    // interpolated frames polluted its history before.
    func upscaledCached(cmd: MTLCommandBuffer, frame: VideoFrame, input: MTLTexture,
                        outW: Int, outH: Int, next: Bool) -> MTLTexture? {
        if next, upscaledCurPTS == frame.pts, let t = upscaledCurTexture {
            swap(&upscaledCurTexture, &upscaledNextTexture)
            swap(&upscaledCurPTS, &upscaledNextPTS)
            return t
        }
        if !next, upscaledNextPTS == frame.pts, let t = upscaledNextTexture {
            swap(&upscaledCurTexture, &upscaledNextTexture)
            swap(&upscaledCurPTS, &upscaledNextPTS)
            return t
        }
        if next, upscaledNextPTS == frame.pts, let t = upscaledNextTexture,
           t.width == outW, t.height == outH { return t }
        if !next, upscaledCurPTS == frame.pts, let t = upscaledCurTexture,
           t.width == outW, t.height == outH { return t }
        var slot: MTLTexture? = next ? upscaledNextTexture : upscaledCurTexture
        if slot == nil || slot!.width != outW || slot!.height != outH {
            slot = makeBGRAtexture(width: outW, height: outH)
        }
        guard let slot else { return nil }
        if effectiveScalerMode == .vtsr {
            // NE-upscaled real frame from the lookahead cache. Hit
            // (exact, or nearest held frame on a miss): convert/resize
            // into the slot. Hard rejection: fall through to the
            // Temporal encode below. Miss with nothing held nearby:
            // return nil so the caller falls back this draw instead
            // of stalling on the Neural Engine.
            let (buffer, hardFailed, _) = vtSRBuffer(frame: frame,
                                                  outW: outW, outH: outH)
            if let buffer {
                if encodeVTSR(cmd: cmd, buffer: buffer, frame: frame,
                              slot: slot, outW: outW, outH: outH) {
                    if next { upscaledNextTexture = slot; upscaledNextPTS = frame.pts }
                    else { upscaledCurTexture = slot; upscaledCurPTS = frame.pts }
                    return slot
                }
                // Conversion failure: Temporal below, same draw.
            } else if !hardFailed {
                return nil
            }
        }
        if effectiveScalerMode == .temporal || effectiveScalerMode == .vtsr,
           let temporalScaler,
           let depthTexture, let motionTexture {
            let halton: [(Float, Float)] = [(0.5,0.333),(0.25,0.667),(0.75,0.111),(0.125,0.444),
                                            (0.625,0.778),(0.375,0.222),(0.875,0.556),(0.0625,0.889)]
            let j = halton[scalerEncodeIndex % halton.count]
            scalerEncodeIndex += 1
            temporalScaler.colorTexture = input
            temporalScaler.depthTexture = depthTexture
            temporalScaler.motionTexture = motionTexture
            temporalScaler.outputTexture = slot
            temporalScaler.jitterOffsetX = j.0 - 0.5
            temporalScaler.jitterOffsetY = j.1 - 0.5
            temporalScaler.reset = needsTemporalReset
            needsTemporalReset = false
            temporalScaler.encode(commandBuffer: cmd)
        } else if let scaler {
            scaler.colorTexture = input
            scaler.outputTexture = slot
            scaler.encode(commandBuffer: cmd)
        } else {
            return nil
        }
        if next { upscaledNextTexture = slot; upscaledNextPTS = frame.pts }
        else { upscaledCurTexture = slot; upscaledCurPTS = frame.pts }
        return slot
    }

    // MARK: VT-SR scaler (VideoToolbox low-latency super resolution)
    func vtSRKey(_ f: VideoFrame, _ outW: Int, _ outH: Int) -> String {
        "\(f.generation)|\(f.pts)|\(f.width)x\(f.height)->\(outW)x\(outH)"
    }
    func vtSRFailKey(_ f: VideoFrame, _ outW: Int, _ outH: Int) -> String {
        "\(f.width)x\(f.height)->\(outW)x\(outH)|hdr=\(f.isHDR)"
    }
    // Queue NE upscales for cur + next + up to 10 upcoming frames.
    // Called from draw (knows output size) and the scaler toggle.
    // SDR only: VT-SR formats are 8-bit-class (420v in practice, like
    // VT interpolation), so HDR keeps the Temporal path untouched.
    // Lookahead is the anti-flicker fix: with only cur/next queued,
    // NE jitter made exact-cache hits alternate with Temporal draws.
    func maybeComputeVTSR(outW: Int, outH: Int) {
        guard scalerMode == .vtsr, staticFrame == nil,
              let c = curFrame, !c.isHDR,
              outW > c.width || outH > c.height else { return }
        var frames: [VideoFrame] = [c]
        if let n = nextFrameData, !n.isHDR,
           n.width == c.width, n.height == c.height,
           n.generation == c.generation { frames.append(n) }
        // peekFrames includes the next frame (queue head), hence 12:
        // cur + next + 10 upcoming after dedupe by PTS (lookahead).
        if let upcoming = player?.peekFrames(12) {
            for f in upcoming where !f.isHDR && f.width == c.width
                && f.height == c.height && f.generation == c.generation {
                frames.append(f)
            }
        }
        var seen = Set<Double>()
        frames = frames.filter { seen.insert($0.pts).inserted }
            .sorted { $0.pts < $1.pts }
        if frames.count > 12 { frames = Array(frames.prefix(12)) }
        vtSRLock.lock()
        vtSRCurrentPTS = c.pts
        vtSRCurrentGeneration = c.generation
        if frames.count > 1 {
            let d = frames[1].pts - frames[0].pts
            if d > 0.001, d < 0.5 { vtSRFrameInterval = d }
        }
        let epoch = vtSREpoch
        vtSRLock.unlock()
        for f in frames {
            let key = vtSRKey(f, outW, outH)
            vtSRLock.lock()
            let skip = vtSRCache[key] != nil
                || vtSRComputingKeys.contains(key)
                || vtSRFailedKeys.contains(vtSRFailKey(f, outW, outH))
                || vtSRComputingKeys.count >= 12 // lookahead + slack, no stale backlog
            if !skip { vtSRComputingKeys.insert(key) }
            vtSRLock.unlock()
            if skip { continue }
            vtSRQueue.async { [weak self] in
                guard let self else { return }
                // Drop work a seek/open superseded, or that playback
                // already passed: NE time belongs to upcoming frames.
                self.vtSRLock.lock()
                let stale = epoch != self.vtSREpoch
                    || f.generation != self.vtSRCurrentGeneration
                    || f.pts < self.vtSRCurrentPTS - 0.001
                if stale { self.vtSRComputingKeys.remove(key) }
                self.vtSRLock.unlock()
                if stale { return }
                let buffer = self.computeVTSR(frame: f, outW: outW, outH: outH)
                self.vtSRLock.lock()
                if let buffer, epoch == self.vtSREpoch {
                    if self.vtSRCache[key] == nil {
                        self.vtSRCacheOrder.append(key)
                    }
                    self.vtSRCache[key] = VTSRCacheEntry(
                        buffer: buffer, pts: f.pts,
                        generation: f.generation,
                        width: f.width, height: f.height,
                        outW: outW, outH: outH)
                    // Evict oldest first, preferring entries playback
                    // has passed (keep the hold-nearest window). The
                    // old code removeAll()'d past 8 entries, wiping
                    // the whole cache every few frames -- the flicker.
                    while self.vtSRCache.count > 24,
                          !self.vtSRCacheOrder.isEmpty {
                        let horizon = self.vtSRCurrentPTS
                            - 2.05 * self.vtSRFrameInterval
                        let idx = self.vtSRCacheOrder.firstIndex { k in
                            guard let e = self.vtSRCache[k] else { return true }
                            return e.pts < horizon
                                || e.generation != self.vtSRCurrentGeneration
                        } ?? 0
                        let old = self.vtSRCacheOrder.remove(at: idx)
                        self.vtSRCache.removeValue(forKey: old)
                    }
                }
                self.vtSRComputingKeys.remove(key)
                self.vtSRLock.unlock()
            }
        }
    }
    // Exact hit, else hold the nearest cached VT-SR frame within
    // 2 source frames (same generation/dims/output). Alternating
    // VT-SR and Temporal on jittery misses flickered; holding a
    // neighbour for one frame interval is invisible by comparison.
    // Misses/held are counted once per distinct frame for stats.
    func vtSRBuffer(frame: VideoFrame, outW: Int, outH: Int)
        -> (CVPixelBuffer?, Bool, Bool) {
        let key = vtSRKey(frame, outW, outH)
        vtSRLock.lock(); defer { vtSRLock.unlock() }
        if let e = vtSRCache[key] { return (e.buffer, false, false) }
        if vtSRFailedKeys.contains(vtSRFailKey(frame, outW, outH)) {
            return (nil, true, false)
        }
        if vtSRMissCountedKeys.insert(key).inserted {
            vtSRMissCount += 1
            if vtSRMissCountedKeys.count > 256 {
                vtSRMissCountedKeys = [key]
            }
        }
        guard vtSRFrameInterval > 0 else { return (nil, false, false) }
        let maxDelta = 2.05 * vtSRFrameInterval
        var best: VTSRCacheEntry? = nil
        var bestDelta = Double.greatestFiniteMagnitude
        for e in vtSRCache.values
        where e.generation == frame.generation
            && e.width == frame.width && e.height == frame.height
            && e.outW == outW && e.outH == outH {
            let d = abs(e.pts - frame.pts)
            // Tie: prefer the earlier frame (hold) over a future one.
            if d < bestDelta - 0.000_001
                || (abs(d - bestDelta) <= 0.000_001
                    && e.pts < (best?.pts ?? .greatestFiniteMagnitude)) {
                best = e; bestDelta = d
            }
        }
        guard let best, bestDelta <= maxDelta else {
            return (nil, false, false)
        }
        if vtSRHeldCountedKeys.insert(key).inserted {
            vtSRHeldCount += 1
            if vtSRHeldCountedKeys.count > 256 {
                vtSRHeldCountedKeys = [key]
            }
        }
        return (best.buffer, false, true)
    }
    // Seek/open: drop cache + invalidate queued NE work. Miss/held
    // counters reset only on open (per-file stats), not per seek.
    func clearVTSRCache(resetCounters: Bool) {
        vtSRLock.lock()
        vtSRCache.removeAll(); vtSRCacheOrder.removeAll()
        vtSRMissCountedKeys.removeAll(); vtSRHeldCountedKeys.removeAll()
        vtSRCurrentPTS = -1; vtSRCurrentGeneration = -1
        vtSREpoch += 1
        if resetCounters { vtSRMissCount = 0; vtSRHeldCount = 0 }
        vtSRLock.unlock()
    }
    func vtSRFail(_ f: VideoFrame, _ outW: Int, _ outH: Int, _ reason: String) {
        vtSRLock.lock()
        let first = !vtSRFailedKeys.contains(vtSRFailKey(f, outW, outH))
        vtSRFailedKeys.insert(vtSRFailKey(f, outW, outH))
        vtSRLock.unlock()
        guard first else { return }
        print("RyuMetal VT-SR: \(reason), falling back to Temporal")
        fflush(stdout)
        DispatchQueue.main.async { [weak self] in
            guard let self, self.scalerMode == .vtsr else { return }
            self.vtSRFallbackReason = reason
            self.onOSD?("Scaler: VT-SR unavailable (\(reason)), Temporal fallback")
        }
    }
    // One NE upscale of a real frame. Runs on vtSRQueue; session is
    // reused while input dims/factor/format match.
    //
    // Attempt chain: native input first, then the frame downscaled
    // into 1280x720 / 960x540 / 640x360 canvases (aspect preserved,
    // letterboxed). supportedScaleFactors is empty at 1920x1080 on
    // macOS 26 (seen 2026-12-26: "no scale factors"), so smaller
    // inputs are queried in turn; the first canvas offering a factor
    // whose output reaches at least half the output size wins, and
    // draw Spatial-resizes the remainder to full output. Factors are
    // logged once per canvas size. The winning canvas is cached per
    // source->output so rejected sizes aren't re-probed every frame;
    // a process/session failure falls through to the next canvas.
    func computeVTSR(frame f: VideoFrame, outW: Int, outH: Int) -> CVPixelBuffer? {
        let t0 = Date()
        guard #available(macOS 26.0, *) else {
            vtSRFail(f, outW, outH, "needs macOS 26"); return nil
        }
        guard VTLowLatencySuperResolutionScalerConfiguration.isSupported else {
            vtSRFail(f, outW, outH, "not supported on this Mac"); return nil
        }
        // Candidate canvases: native, then standard smaller sizes
        // that actually downscale this source.
        var canvases: [(Int, Int)] = [(f.width, f.height)]
        for (cw, ch) in [(1280, 720), (960, 540), (640, 360)]
        where cw < f.width || ch < f.height {
            if !canvases.contains(where: { $0.0 == cw && $0.1 == ch }) {
                canvases.append((cw, ch))
            }
        }
        // Cached winner first; the rest stay as chain if it regresses.
        let cacheKey = "\(f.width)x\(f.height)->\(outW)x\(outH)"
        vtSRLock.lock(); let winner = vtSRAttemptCache[cacheKey]; vtSRLock.unlock()
        if let winner,
           let idx = canvases.firstIndex(where: {
               "\($0.0)x\($0.1)" == winner }) {
            let w = canvases.remove(at: idx)
            canvases.insert(w, at: 0)
        }
        let nv12 = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        let bgra = kCVPixelFormatType_32BGRA
        var reasons: [String] = []
        for (canvasW, canvasH) in canvases {
            // Content fitted into the canvas, aspect preserved, even.
            let fit = min(1.0, min(Double(canvasW) / Double(f.width),
                                   Double(canvasH) / Double(f.height)))
            let contentW = max(2, Int((Double(f.width) * fit).rounded()) & ~1)
            let contentH = max(2, Int((Double(f.height) * fit).rounded()) & ~1)
            let factors = VTLowLatencySuperResolutionScalerConfiguration
                .supportedScaleFactors(frameWidth: canvasW,
                                       frameHeight: canvasH)
                .filter { $0 > 1.0 }
                .sorted()
            let logKey = "\(canvasW)x\(canvasH)->\(outW)x\(outH)"
            vtSRLock.lock()
            let logFactors = !vtSRLoggedFactorKeys.contains(logKey)
            if logFactors { vtSRLoggedFactorKeys.insert(logKey) }
            vtSRLock.unlock()
            if logFactors {
                print("RyuMetal VT-SR: factors for \(canvasW)x\(canvasH): "
                      + (factors.isEmpty ? "none"
                         : factors.map { String(format: "%.2f", $0) }
                             .joined(separator: ",")))
                fflush(stdout)
            }
            // Eligible: generated content reaches >= half the output.
            let eligible = factors.filter {
                Double(contentW) * Double($0) >= Double(outW) / 2.0
                    && Double(contentH) * Double($0) >= Double(outH) / 2.0
            }
            guard !eligible.isEmpty else {
                reasons.append(factors.isEmpty
                    ? "no scale factors for \(canvasW)x\(canvasH)"
                    : "factors \(factors) at \(canvasW)x\(canvasH) below half output")
                continue
            }
            // Smallest factor reaching full output, else the largest
            // eligible (Spatial finishes the rest in draw).
            let desired = max(Float(outW) / Float(contentW),
                              Float(outH) / Float(contentH))
            let factor = eligible.first(where: { $0 >= desired })
                ?? eligible.last!
            let config = VTLowLatencySuperResolutionScalerConfiguration(
                frameWidth: canvasW, frameHeight: canvasH,
                scaleFactor: factor)
            let supported = config.supportedPixelFormats
            let format: OSType
            if supported.contains(nv12) { format = nv12 }
            else if supported.contains(bgra) { format = bgra }
            else {
                reasons.append(
                    "formats \(supported.map { Player.fourCC($0) }.joined(separator: ",")) unsupported at \(canvasW)x\(canvasH)")
                continue
            }
            let sessionKey = "\(canvasW)x\(canvasH)|\(factor)|\(format)"
            let processor: VTFrameProcessor
            if let existing = vtSRProcessor as? VTFrameProcessor,
               vtSRSessionKey == sessionKey {
                processor = existing
            } else {
                let proc = VTFrameProcessor()
                do { try proc.startSession(configuration: config) } catch {
                    reasons.append("session failed \(canvasW)x\(canvasH): \(error)")
                    continue
                }
                vtSRProcessor = proc; vtSRSessionKey = sessionKey
                processor = proc
                print("RyuMetal VT-SR: session \(canvasW)x\(canvasH) factor \(factor) format \(Player.fourCC(format))")
                fflush(stdout)
            }
            // Downscale to content size, letterbox into canvas.
            let contentPB: CVPixelBuffer? = format == nv12
                ? makeScaledNV12Buffer(f, tw: contentW, th: contentH)
                : makeScaledBGRABuffer(f, tw: contentW, th: contentH)
            let srcPB: CVPixelBuffer?
            if contentW == canvasW && contentH == canvasH {
                srcPB = contentPB
            } else if let contentPB {
                srcPB = format == nv12
                    ? embedNV12InCanvas(contentPB, canvasW: canvasW,
                                        canvasH: canvasH,
                                        hdr: false, hlg: false)
                    : embedBGRAInCanvas(contentPB, canvasW: canvasW,
                                        canvasH: canvasH)
            } else { srcPB = nil }
            let dstCanvasW = Int((Double(canvasW) * Double(factor)).rounded())
            let dstCanvasH = Int((Double(canvasH) * Double(factor)).rounded())
            let dstW = Int((Double(contentW) * Double(factor)).rounded())
            let dstH = Int((Double(contentH) * Double(factor)).rounded())
            guard let srcPB,
                  let dstPB = makeVTBuffer(width: dstCanvasW,
                                           height: dstCanvasH,
                                           format: format,
                                           hdr: false, hlg: false),
                  let srcFrame = VTFrameProcessorFrame(
                    buffer: srcPB,
                    presentationTimeStamp: CMTime(seconds: f.pts,
                                                  preferredTimescale: 600)),
                  let dstFrame = VTFrameProcessorFrame(
                    buffer: dstPB,
                    presentationTimeStamp: CMTime(seconds: f.pts,
                                                  preferredTimescale: 600))
            else {
                reasons.append("buffer allocation failed \(canvasW)x\(canvasH)")
                continue
            }
            CVBufferPropagateAttachments(srcPB, dstPB)
            let parameters = VTLowLatencySuperResolutionScalerParameters(
                sourceFrame: srcFrame, destinationFrame: dstFrame)
            // process() is an AsyncSequence; drain via semaphore on
            // this background queue (same pattern as VT interpolation).
            let sem = DispatchSemaphore(value: 0)
            var processError: Error? = nil
            Task {
                if #available(macOS 26.0, *) {
                    do {
                        for try await _ in processor.process(parameters: parameters) {}
                    } catch { processError = error }
                }
                sem.signal()
            }
            if sem.wait(timeout: .now() + 2.0) == .timedOut {
                reasons.append("process timed out \(canvasW)x\(canvasH)")
                continue
            }
            if let processError {
                reasons.append("process failed \(canvasW)x\(canvasH): \(processError)")
                continue
            }
            // Crop letterbox back out; downstream sees content-sized
            // buffer and Spatial-resizes to output if still short.
            let outPB: CVPixelBuffer?
            if dstW == dstCanvasW && dstH == dstCanvasH {
                outPB = dstPB
            } else {
                // Embed offset scaled by the SR factor (centered-crop
                // arithmetic would drift by a row or two).
                let embedOX = ((canvasW - contentW) / 2) & ~1
                let embedOY = ((canvasH - contentH) / 2) & ~1
                var dstOX = Int((Double(embedOX) * Double(factor)).rounded())
                var dstOY = Int((Double(embedOY) * Double(factor)).rounded())
                if format == nv12 { dstOX &= ~1; dstOY &= ~1 }
                dstOX = min(max(0, dstOX), max(0, dstCanvasW - dstW))
                dstOY = min(max(0, dstOY), max(0, dstCanvasH - dstH))
                outPB = format == nv12
                    ? cropNV12FromCanvas(dstPB, contentW: dstW,
                                         contentH: dstH,
                                         hdr: false, hlg: false,
                                         offsetX: dstOX, offsetY: dstOY)
                    : cropBGRAFromCanvas(dstPB, contentW: dstW,
                                         contentH: dstH,
                                         offsetX: dstOX, offsetY: dstOY)
            }
            guard let outPB else {
                reasons.append("crop failed \(canvasW)x\(canvasH)")
                continue
            }
            vtSRLock.lock()
            vtSRAttemptCache[cacheKey] = "\(canvasW)x\(canvasH)"
            vtSRLock.unlock()
            let ms = Date().timeIntervalSince(t0) * 1000
            vtSRLock.lock()
            vtSRMsAvg = vtSRMsAvg == 0 ? ms : vtSRMsAvg + (ms - vtSRMsAvg) * 0.1
            vtSRLock.unlock()
            var label = String(format: "%.1fx %dx%d canvas (%dx%d content)->%dx%d %@",
                               factor, canvasW, canvasH, contentW, contentH,
                               dstW, dstH, Player.fourCC(format))
            if dstW != outW || dstH != outH { label += " +Spatial" }
            DispatchQueue.main.async { [weak self] in
                self?.vtSRLabel = label
                self?.vtSRFallbackReason = ""
            }
            return outPB
        }
        vtSRFail(f, outW, outH,
                 "all attempts rejected [" + reasons.joined(separator: " -> ") + "]")
        return nil
    }
    // Cached VT-SR buffer -> output-sized slot. NV12 converts through
    // the planar SDR kernel; a final Spatial resize runs only when
    // the VT factor didn't land exactly on output size. Anime chroma
    // reconstruction is skipped: VT-SR input is the original NV12 and
    // the ML upscale handles chroma (post sharpen still applies).
    func encodeVTSR(cmd: MTLCommandBuffer, buffer pb: CVPixelBuffer,
                    frame f: VideoFrame, slot: MTLTexture,
                    outW: Int, outH: Int) -> Bool {
        let bw = CVPixelBufferGetWidth(pb), bh = CVPixelBufferGetHeight(pb)
        if CVPixelBufferGetPixelFormatType(pb)
            == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
            guard sdrPlanarPipeline != nil,
                  let (yRef, yTex) = makeCVTexture(pb, plane: 0,
                                                   format: .r8Unorm,
                                                   width: bw, height: bh),
                  let (uvRef, uvTex) = makeCVTexture(
                    pb, plane: 1, format: .rg8Unorm,
                    width: (bw + 1) / 2, height: (bh + 1) / 2)
            else { return false }
            var gf = f
            gf.pixelFormat = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            gf.fullRange = false
            if bw == outW && bh == outH {
                encodeSDRPlanar(cmd, y: yTex, uv: uvTex, out: slot, frame: gf)
            } else {
                ensureBGRAtexture(&vtSRConvertedTexture, width: bw, height: bh)
                guard let mid = vtSRConvertedTexture else { return false }
                encodeSDRPlanar(cmd, y: yTex, uv: uvTex, out: mid, frame: gf)
                guard encodeVTSpatial(cmd: cmd, input: mid,
                                      outW: outW, outH: outH,
                                      existing: slot) != nil else { return false }
            }
            cmd.addCompletedHandler { _ in _ = yRef; _ = uvRef; _ = pb }
            return true
        }
        guard CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_32BGRA,
              let (ref, tex) = makeCVTexture(pb, plane: 0,
                                             format: .bgra8Unorm,
                                             width: bw, height: bh)
        else { return false }
        if bw == outW && bh == outH {
            guard let blit = cmd.makeBlitCommandEncoder() else { return false }
            blit.copy(from: tex, to: slot)
            blit.endEncoding()
        } else {
            guard encodeVTSpatial(cmd: cmd, input: tex,
                                  outW: outW, outH: outH,
                                  existing: slot) != nil else { return false }
        }
        cmd.addCompletedHandler { _ in _ = ref; _ = pb }
        return true
    }
    // Mean abs BGRA diff, sampled; scene-cut detector for Blend mode.
    func frameDiff(_ a: VideoFrame, _ b: VideoFrame) -> Double {
        if a.isZeroCopy || b.isZeroCopy {
            // Sampled luma diff straight from the IOSurface planes
            // (read-only lock; ~1/16 of pixels, no copy retained).
            guard a.width == b.width, a.height == b.height,
                  a.pixelFormat == b.pixelFormat,
                  let pa = a.pixelBuffer, let pb = b.pixelBuffer else { return 255 }
            CVPixelBufferLockBaseAddress(pa, .readOnly)
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer {
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                CVPixelBufferUnlockBaseAddress(pa, .readOnly)
            }
            let bgra = a.pixelFormat == kCVPixelFormatType_32BGRA
            guard let ba = bgra ? CVPixelBufferGetBaseAddress(pa)
                                : CVPixelBufferGetBaseAddressOfPlane(pa, 0),
                  let bb = bgra ? CVPixelBufferGetBaseAddress(pb)
                                : CVPixelBufferGetBaseAddressOfPlane(pb, 0)
            else { return 255 }
            let ra = bgra ? CVPixelBufferGetBytesPerRow(pa)
                          : CVPixelBufferGetBytesPerRowOfPlane(pa, 0)
            let rb = bgra ? CVPixelBufferGetBytesPerRow(pb)
                          : CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
            let tenBit = a.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                || a.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
            var sum = 0.0; var n = 0
            var y = 0
            while y < a.height {
                var x = 0
                while x < a.width {
                    let va: Int, vb: Int
                    if bgra {
                        va = Int(ba.load(fromByteOffset: y * ra + x * 4 + 1, as: UInt8.self))
                        vb = Int(bb.load(fromByteOffset: y * rb + x * 4 + 1, as: UInt8.self))
                    } else if tenBit {
                        va = Int(ba.load(fromByteOffset: y * ra + x * 2 + 1, as: UInt8.self))
                        vb = Int(bb.load(fromByteOffset: y * rb + x * 2 + 1, as: UInt8.self))
                    } else {
                        va = Int(ba.load(fromByteOffset: y * ra + x, as: UInt8.self))
                        vb = Int(bb.load(fromByteOffset: y * rb + x, as: UInt8.self))
                    }
                    sum += Double(abs(va - vb)); n += 1
                    x += 16
                }
                y += 4
            }
            // Scale to the 0..255-ish range the cut threshold expects;
            // 10-bit high byte is already ~8-bit scale.
            return n > 0 ? sum / Double(n) : 0
        }
        let aData = a.yPlane ?? a.bgra, bData = b.yPlane ?? b.bgra
        guard a.width == b.width, a.height == b.height, aData.count == bData.count, !aData.isEmpty else { return 255 }
        var sum = 0.0; var n = 0
        let planar = a.yPlane != nil
        aData.withUnsafeBytes { ra in bData.withUnsafeBytes { rb in
            let pa = ra.baseAddress!.assumingMemoryBound(to: UInt8.self)
            let pb = rb.baseAddress!.assumingMemoryBound(to: UInt8.self)
            // Sample every 16th pixel. BGRA: rotate B/G/R per sample
            // (old fixed byte stride landed on the blue channel only, so
            // cuts with little blue change slipped through and warped).
            // Y plane is 16-bit: high byte only (odd offset = MSB).
            var pixel = 0
            while pixel < a.width * a.height {
                let off = planar ? pixel * 2 + 1 : pixel * 4 + (n % 3)
                if off < aData.count {
                    sum += Double(abs(Int(pa[off]) - Int(pb[off]))); n += 1
                }
                pixel += 16
            }
        } }
        return n > 0 ? sum / Double(n) : 0
    }
    func pairChanged() {
        pairCut = false
        flowReadyPair = nil
        if let c = curFrame, let n = nextFrameData {
            pairCut = frameDiff(c, n) > 34 // live-action cuts: was 45 on blue-only diff
        }
        // Generated first: maybeComputeFlow checks genCache/
        // genComputingKeys to decide if Flow fallback is needed at all.
        maybeComputeGenerated()
        maybeComputeFlow()
    }
    func flowKey(_ pair: (Double, Double)) -> String { "\(pair.0)-\(pair.1)" }
    func maybeComputeFlow() {
        // Flow fallback only where Flow itself is allowed (SDR <=2560).
        // VT at 4K/HDR falls back to Blend, never Flow.
        guard isFlowMode || (isGeneratedMode && (curFrame?.width ?? 0) <= 2560),
              let c = curFrame, let n = nextFrameData, !c.isHDR, c.width <= 2560 else { return }
        if isGeneratedMode {
            // VT/RIFE serving generated frames (cache hit or pair
            // already computing) makes Vision flow pure waste: it was
            // running every pair in the background behind VT. Only
            // compute Flow when the generated path has hard-failed
            // (VT rejection latched for these dims, or a RIFE load/
            // predict failure) or when nothing is cached/computing
            // (backlog cap, dims mismatch) so a fallback is actually
            // needed. Transient cache misses while VT computes fall
            // through to Blend in draw for a pair, not Flow.
            genLock.lock()
            let hardFailed = smoothMode == .vt
                && vtHardFailKeys.contains("\(c.width)x\(c.height)|\(c.isHDR)")
            let rifeFailed = smoothMode == .rife
                && genFailedModes.contains { $0.hasPrefix("rife-") }
            let genPathAvailable = !genCache.isEmpty || !genComputingKeys.isEmpty
            genLock.unlock()
            if !hardFailed && !rifeFailed && genPathAvailable { return }
        }
        // Current pair + up to 3 pairs ahead (lookahead queue).
        // Vision jobs are ~15-22ms on .default QoS; the computing
        // cap keeps the burst bounded while flow lands well before
        // its pair starts.
        var chain: [VideoFrame] = [c, n]
        if let upcoming = player?.peekFrames(5) {
            for f in upcoming where f.generation == c.generation
                && f.width == c.width && f.height == c.height
                && !f.isHDR && f.pts > chain.last!.pts {
                chain.append(f)
            }
        }
        var pairs: [(VideoFrame, VideoFrame)] = []
        for i in 0..<(chain.count - 1) where pairs.count < 4 {
            pairs.append((chain[i], chain[i + 1]))
        }
        for (a, b) in pairs {
            let pair = (a.pts, b.pts)
            let key = flowKey(pair)
            flowLock.lock()
            let skip = flowCache[key] != nil || flowComputingKeys.contains(key)
                || flowComputingKeys.count >= 4
            if !skip { flowComputingKeys.insert(key) }
            flowLock.unlock()
            if skip { continue }
            flowQueue.async { [weak self] in self?.computeFlow(prev: a, next: b, pair: pair) }
        }
    }
    // Downsampled BGRA copy for Vision flow; divisor 4 = quarter res
    // (480x270 for 1080p), 16x fewer pixels than full frame.
    func makePixelBuffer(_ f: VideoFrame, divisor: Int) -> CVPixelBuffer? {
        if let srcPB = f.pixelBuffer {
            // Zero-copy SDR: quarter-res BGRA for Vision, sampled +
            // YUV-converted on CPU (480x270 for 1080p, trivial).
            let w = max(2, f.width / divisor), h = max(2, f.height / divisor)
            var pb: CVPixelBuffer?
            let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:]]
            guard CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA,
                                      attrs as CFDictionary, &pb) == kCVReturnSuccess,
                  let pb else { return nil }
            CVPixelBufferLockBaseAddress(srcPB, .readOnly)
            CVPixelBufferLockBaseAddress(pb, [])
            defer {
                CVPixelBufferUnlockBaseAddress(pb, [])
                CVPixelBufferUnlockBaseAddress(srcPB, .readOnly)
            }
            guard let dstBase = CVPixelBufferGetBaseAddress(pb) else { return nil }
            let dstRow = CVPixelBufferGetBytesPerRow(pb)
            let tenBit = f.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                || f.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
            let codeMax: Float = tenBit ? 1023 : 255
            let yOff: Float = f.fullRange ? 0 : (tenBit ? 64 : 16)
            let yScale: Float = f.fullRange ? 1 / codeMax : 1 / (tenBit ? 876 : 219)
            let cOff: Float = tenBit ? 512 : 128
            let cScale: Float = f.fullRange ? 1 / codeMax : 1 / (tenBit ? 896 : 224)
            let (rCr, gCb, gCr, bCb): (Float, Float, Float, Float) =
                f.colorMatrix == 2 ? (1.4746, -0.16455, -0.57135, 1.8814)
                : f.colorMatrix == 0 ? (1.402, -0.344136, -0.714136, 1.772)
                : (1.5748, -0.187324, -0.468124, 1.8556)
            if f.pixelFormat == kCVPixelFormatType_32BGRA {
                guard let srcBase = CVPixelBufferGetBaseAddress(srcPB) else { return nil }
                let srcRow = CVPixelBufferGetBytesPerRow(srcPB)
                for y in 0..<h {
                    let sy = min(f.height - 1, y * divisor)
                    let dst = dstBase.advanced(by: y * dstRow).assumingMemoryBound(to: UInt8.self)
                    for x in 0..<w {
                        let sx = min(f.width - 1, x * divisor)
                        let sOff = sy * srcRow + sx * 4
                        dst[x*4] = srcBase.load(fromByteOffset: sOff, as: UInt8.self)
                        dst[x*4+1] = srcBase.load(fromByteOffset: sOff + 1, as: UInt8.self)
                        dst[x*4+2] = srcBase.load(fromByteOffset: sOff + 2, as: UInt8.self)
                        dst[x*4+3] = 255
                    }
                }
                return pb
            }
            guard let yBase = CVPixelBufferGetBaseAddressOfPlane(srcPB, 0),
                  let uvBase = CVPixelBufferGetBaseAddressOfPlane(srcPB, 1) else { return nil }
            let yRow = CVPixelBufferGetBytesPerRowOfPlane(srcPB, 0)
            let uvRow = CVPixelBufferGetBytesPerRowOfPlane(srcPB, 1)
            func code(_ base: UnsafeMutableRawPointer, _ off: Int) -> Float {
                tenBit ? Float(base.load(fromByteOffset: off, as: UInt16.self) >> 6)
                       : Float(base.load(fromByteOffset: off, as: UInt8.self))
            }
            for y in 0..<h {
                let sy = min(f.height - 1, y * divisor)
                let dst = dstBase.advanced(by: y * dstRow).assumingMemoryBound(to: UInt8.self)
                for x in 0..<w {
                    let sx = min(f.width - 1, x * divisor)
                    let yv = (code(yBase, sy * yRow + sx * (tenBit ? 2 : 1)) - yOff) * yScale
                    let uvOff = (sy / 2) * uvRow + (sx / 2) * (tenBit ? 4 : 2)
                    let cb = (code(uvBase, uvOff) - cOff) * cScale
                    let cr = (code(uvBase, uvOff + (tenBit ? 2 : 1)) - cOff) * cScale
                    let r = min(1, max(0, yv + rCr * cr))
                    let g = min(1, max(0, yv + gCb * cb + gCr * cr))
                    let b = min(1, max(0, yv + bCb * cb))
                    dst[x*4] = UInt8(b * 255); dst[x*4+1] = UInt8(g * 255)
                    dst[x*4+2] = UInt8(r * 255); dst[x*4+3] = 255
                }
            }
            return pb
        }
        guard !f.bgra.isEmpty else { return nil } // planar HDR: Flow capped to Blend
        let w = max(2, f.width / divisor)
        let h = max(2, f.height / divisor)
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:]]
        guard CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA,
                                  attrs as CFDictionary, &pb) == kCVReturnSuccess, let pb else { return nil }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        f.bgra.withUnsafeBytes { raw in
            let src = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            for y in 0..<h {
                let sy = min(f.height - 1, y * divisor)
                let dst = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt8.self)
                if divisor == 1 {
                    memcpy(dst, src.advanced(by: sy * f.width * 4), f.width * 4)
                } else {
                    for x in 0..<w {
                        let sOff = (sy * f.width + min(f.width - 1, x * divisor)) * 4
                        dst[x*4] = src[sOff]; dst[x*4+1] = src[sOff+1]
                        dst[x*4+2] = src[sOff+2]; dst[x*4+3] = 255
                    }
                }
            }
        }
        return pb
    }
    // MARK: Generated-frame modes (VT / RIFE; MetalFX dormant)
    static func rifeModelURL() -> URL? {
        let fm = FileManager.default
        let candidates = [
            fm.homeDirectoryForCurrentUser
                .appendingPathComponent("Library/Application Support/RyuMetal/RIFE.mlpackage"),
            fm.homeDirectoryForCurrentUser
                .appendingPathComponent(".config/ryumetal/RIFE.mlpackage"),
        ]
        return candidates.first { fm.fileExists(atPath: $0.path) }
    }
    func genLogOnce(_ key: String, _ message: String) {
        genLock.lock()
        let first = !genFailedModes.contains(key)
        if first { genFailedModes.insert(key) }
        genLock.unlock()
        if first { print(message); fflush(stdout) }
    }

    // VT rejection: log once per key + OSD once, stats keep the reason.
    // Draw then falls back to Blend (4K/HDR) or Flow (SDR <=2560).
    func vtFail(_ key: String, _ reason: String, hard: Bool = false,
                width: Int = 0, height: Int = 0, hdr: Bool = false) {
        if hard {
            genLock.lock()
            vtHardFailKeys.insert("\(width)x\(height)|\(hdr)")
            genLock.unlock()
        }
        genLock.lock()
        let first = !genFailedModes.contains(key)
        if first { genFailedModes.insert(key) }
        genLock.unlock()
        guard first else { return }
        print("RyuMetal VT: \(reason), falling back to \(hdr || width > 2560 ? "Blend" : "Flow")")
        fflush(stdout)
        DispatchQueue.main.async { [weak self] in
            guard let self, self.smoothMode == .vt else { return }
            self.vtFallbackReason = reason
            let fb = hdr || width > 2560 ? "Blend" : "Flow"
            self.onSmoothNotice?("Smooth: VT unavailable (\(reason)), \(fb) fallback")
        }
    }
    func attachHDRColor(_ pb: CVPixelBuffer, hlg: Bool) {
        CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey,
                              kCVImageBufferColorPrimaries_ITU_R_2020, .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey,
                              hlg ? kCVImageBufferTransferFunction_ITU_R_2100_HLG
                                  : kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ,
                              .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey,
                              kCVImageBufferYCbCrMatrix_ITU_R_2020, .shouldPropagate)
    }
    func makeVTBuffer(width: Int, height: Int, format: OSType, hdr: Bool, hlg: Bool) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        guard CVPixelBufferCreate(nil, width, height, format,
                                  attrs as CFDictionary, &pb) == kCVReturnSuccess,
              let pb else { return nil }
        if hdr { attachHDRColor(pb, hlg: hlg) }
        return pb
    }
    // Tight P010 copy of a VideoFrame (zero-copy cropped buffer or
    // yPlane/uvPlane copy path). Exact-size zero-copy P010 is passed
    // through untouched by computeVT, so this is the crop/copy case.
    func makeP010Buffer(_ f: VideoFrame) -> CVPixelBuffer? {
        guard let pb = makeVTBuffer(width: f.width, height: f.height,
                                    format: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                                    hdr: true, hlg: f.isHLG) else { return nil }
        let uvW = (f.width + 1) / 2, uvH = (f.height + 1) / 2
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let dstY = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
              let dstUV = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return nil }
        let dstYRow = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let dstUVRow = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        if let src = f.pixelBuffer {
            guard CVPixelBufferGetPlaneCount(src) >= 2 else { return nil }
            CVPixelBufferLockBaseAddress(src, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(src, .readOnly) }
            guard let srcY = CVPixelBufferGetBaseAddressOfPlane(src, 0),
                  let srcUV = CVPixelBufferGetBaseAddressOfPlane(src, 1) else { return nil }
            let srcYRow = CVPixelBufferGetBytesPerRowOfPlane(src, 0)
            let srcUVRow = CVPixelBufferGetBytesPerRowOfPlane(src, 1)
            for y in 0..<f.height {
                memcpy(dstY.advanced(by: y * dstYRow),
                       srcY.advanced(by: y * srcYRow), f.width * 2)
            }
            for y in 0..<uvH {
                memcpy(dstUV.advanced(by: y * dstUVRow),
                       srcUV.advanced(by: y * srcUVRow), uvW * 4)
            }
            return pb
        }
        guard let yData = f.yPlane, let uvData = f.uvPlane,
              yData.count == f.width * f.height * 2,
              uvData.count == uvW * uvH * 4 else { return nil }
        yData.withUnsafeBytes { raw in
            let src = raw.baseAddress!
            for y in 0..<f.height {
                memcpy(dstY.advanced(by: y * dstYRow),
                       src.advanced(by: y * f.width * 2), f.width * 2)
            }
        }
        uvData.withUnsafeBytes { raw in
            let src = raw.baseAddress!
            for y in 0..<uvH {
                memcpy(dstUV.advanced(by: y * dstUVRow),
                       src.advanced(by: y * uvW * 4), uvW * 4)
            }
        }
        return pb
    }
    // VT input size when native is rejected: <=1920 wide, aspect
    // preserved, even dims (3840x1744 -> 1920x872).
    static func vtScaledSize(_ w: Int, _ h: Int) -> (Int, Int) {
        guard w > 1920 else { return (max(2, w & ~1), max(2, h & ~1)) }
        let scale = 1920.0 / Double(w)
        let tw = min(1920, max(2, Int((Double(w) * scale).rounded()) & ~1))
        let th = max(2, Int((Double(h) * scale).rounded()) & ~1)
        return (tw, th)
    }
    // vImage plane/interleaved scaling (SIMD, tiled): CPU downscale of
    // a 4K pair must not eat the 41.7ms pair interval.
    func vScaleARGB8888(src: UnsafeRawPointer, srcRow: Int, sw: Int, sh: Int,
                        dst: UnsafeMutableRawPointer, dstRow: Int,
                        tw: Int, th: Int) -> Bool {
        var s = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: src),
                              height: vImagePixelCount(sh),
                              width: vImagePixelCount(sw), rowBytes: srcRow)
        var d = vImage_Buffer(data: dst, height: vImagePixelCount(th),
                              width: vImagePixelCount(tw), rowBytes: dstRow)
        return vImageScale_ARGB8888(&s, &d, nil, 0) == kvImageNoError
    }
    func vScalePlanar8(src: UnsafeRawPointer, srcRow: Int, sw: Int, sh: Int,
                       dst: UnsafeMutableRawPointer, dstRow: Int,
                       tw: Int, th: Int) -> Bool {
        var s = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: src),
                              height: vImagePixelCount(sh),
                              width: vImagePixelCount(sw), rowBytes: srcRow)
        var d = vImage_Buffer(data: dst, height: vImagePixelCount(th),
                              width: vImagePixelCount(tw), rowBytes: dstRow)
        return vImageScale_Planar8(&s, &d, nil, 0) == kvImageNoError
    }
    func vScalePlanar16U(src: UnsafeRawPointer, srcRow: Int, sw: Int, sh: Int,
                         dst: UnsafeMutableRawPointer, dstRow: Int,
                         tw: Int, th: Int) -> Bool {
        var s = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: src),
                              height: vImagePixelCount(sh),
                              width: vImagePixelCount(sw), rowBytes: srcRow)
        var d = vImage_Buffer(data: dst, height: vImagePixelCount(th),
                              width: vImagePixelCount(tw), rowBytes: dstRow)
        return vImageScale_Planar16U(&s, &d, nil, 0) == kvImageNoError
    }
    // Source Y/UV plane pointers for a planar frame (zero-copy buffer
    // or tightly packed yPlane/uvPlane), valid only inside body.
    func withFramePlanes<T>(_ f: VideoFrame,
                            _ body: (UnsafeRawPointer, Int,
                                     UnsafeRawPointer, Int) -> T?) -> T? {
        if let src = f.pixelBuffer {
            guard CVPixelBufferGetPlaneCount(src) >= 2 else { return nil }
            CVPixelBufferLockBaseAddress(src, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(src, .readOnly) }
            guard let y = CVPixelBufferGetBaseAddressOfPlane(src, 0),
                  let uv = CVPixelBufferGetBaseAddressOfPlane(src, 1) else { return nil }
            return body(y, CVPixelBufferGetBytesPerRowOfPlane(src, 0),
                        uv, CVPixelBufferGetBytesPerRowOfPlane(src, 1))
        }
        guard let yData = f.yPlane, let uvData = f.uvPlane else { return nil }
        let uvW = (f.width + 1) / 2
        return yData.withUnsafeBytes { yRaw in
            uvData.withUnsafeBytes { uvRaw in
                guard let y = yRaw.baseAddress, let uv = uvRaw.baseAddress
                else { return nil }
                return body(y, f.width * 2, uv, uvW * 4)
            }
        }
    }
    // Downscaled tight P010 copy (<=1920 wide VT input from 4K HDR).
    // Y scales as Planar16U; interleaved CbCr is deinterleaved,
    // scaled per channel, reinterleaved (scaling the packed pair as
    // one plane would mix Cb/Cr horizontally).
    func makeScaledP010Buffer(_ f: VideoFrame, tw: Int, th: Int) -> CVPixelBuffer? {
        if tw == f.width && th == f.height { return makeP010Buffer(f) }
        guard let pb = makeVTBuffer(
            width: tw, height: th,
            format: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
            hdr: true, hlg: f.isHLG) else { return nil }
        let uvW = (f.width + 1) / 2, uvH = (f.height + 1) / 2
        let tUvW = (tw + 1) / 2, tUvH = (th + 1) / 2
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let dstY = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
              let dstUV = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return nil }
        let dstYRow = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let dstUVRow = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        let ok: Bool? = withFramePlanes(f) { srcY, srcYRow, srcUV, srcUVRow in
            guard vScalePlanar16U(src: srcY, srcRow: srcYRow,
                                  sw: f.width, sh: f.height,
                                  dst: dstY, dstRow: dstYRow,
                                  tw: tw, th: th) else { return false }
            var cb = [UInt16](repeating: 0, count: uvW * uvH)
            var cr = [UInt16](repeating: 0, count: uvW * uvH)
            cb.withUnsafeMutableBufferPointer { cbBuf in
                cr.withUnsafeMutableBufferPointer { crBuf in
                    let cbP = cbBuf.baseAddress!, crP = crBuf.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: uvH) { y in
                        let row = srcUV.advanced(by: y * srcUVRow)
                        for x in 0..<uvW {
                            cbP[y * uvW + x] = row.load(
                                fromByteOffset: x * 4, as: UInt16.self)
                            crP[y * uvW + x] = row.load(
                                fromByteOffset: x * 4 + 2, as: UInt16.self)
                        }
                    }
                }
            }
            var tCb = [UInt16](repeating: 0, count: tUvW * tUvH)
            var tCr = [UInt16](repeating: 0, count: tUvW * tUvH)
            let scaled = cb.withUnsafeBufferPointer { cbBuf in
                cr.withUnsafeBufferPointer { crBuf in
                    tCb.withUnsafeMutableBufferPointer { tCbBuf in
                        tCr.withUnsafeMutableBufferPointer { tCrBuf in
                            vScalePlanar16U(
                                src: UnsafeRawPointer(cbBuf.baseAddress!),
                                srcRow: uvW * 2, sw: uvW, sh: uvH,
                                dst: UnsafeMutableRawPointer(tCbBuf.baseAddress!),
                                dstRow: tUvW * 2, tw: tUvW, th: tUvH)
                            && vScalePlanar16U(
                                src: UnsafeRawPointer(crBuf.baseAddress!),
                                srcRow: uvW * 2, sw: uvW, sh: uvH,
                                dst: UnsafeMutableRawPointer(tCrBuf.baseAddress!),
                                dstRow: tUvW * 2, tw: tUvW, th: tUvH)
                        }
                    }
                }
            }
            guard scaled else { return false }
            tCb.withUnsafeBufferPointer { cbBuf in
                tCr.withUnsafeBufferPointer { crBuf in
                    let cbP = cbBuf.baseAddress!, crP = crBuf.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: tUvH) { y in
                        let row = dstUV.advanced(by: y * dstUVRow)
                        for x in 0..<tUvW {
                            row.storeBytes(of: cbP[y * tUvW + x],
                                           toByteOffset: x * 4, as: UInt16.self)
                            row.storeBytes(of: crP[y * tUvW + x],
                                           toByteOffset: x * 4 + 2, as: UInt16.self)
                        }
                    }
                }
            }
            return true
        }
        return ok == true ? pb : nil
    }

    // NV12 (420v, limited range) copy at tw x th. This is the only
    // format VTLowLatencyFrameInterpolation accepts on macOS 26
    // (log 2026-12-26: "has 420v" for BGRA and P010 attempts), so it
    // is the last-resort VT attempt for both SDR and HDR. HDR keeps
    // PQ/HLG BT.2020 code values in 8-bit (dithered 10->8 conversion
    // for generated frames only; real frames stay P010) with HDR color
    // attachments; generated NV12 is converted back through the
    // planar SDR kernel (BT.2020) + HDR RGB tone-map in draw.
    func makeScaledNV12Buffer(_ f: VideoFrame, tw: Int, th: Int) -> CVPixelBuffer? {
        let nv12 = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        // Exact-size zero-copy NV12 limited passes through untouched.
        if tw == f.width, th == f.height, !f.fullRange,
           let pb = f.pixelBuffer,
           CVPixelBufferGetPixelFormatType(pb) == nv12,
           CVPixelBufferGetWidth(pb) == tw,
           CVPixelBufferGetHeight(pb) == th {
            return pb
        }
        guard let pb = makeVTBuffer(width: tw, height: th, format: nv12,
                                    hdr: f.isHDR, hlg: f.isHLG) else { return nil }
        if !f.isHDR {
            CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey,
                                  kCVImageBufferColorPrimaries_ITU_R_709_2,
                                  .shouldPropagate)
            CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey,
                                  kCVImageBufferTransferFunction_ITU_R_709_2,
                                  .shouldPropagate)
            CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey,
                                  f.colorMatrix == 0
                                    ? kCVImageBufferYCbCrMatrix_ITU_R_601_4
                                    : kCVImageBufferYCbCrMatrix_ITU_R_709_2,
                                  .shouldPropagate)
        }
        let tUvW = (tw + 1) / 2, tUvH = (th + 1) / 2
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let dstY = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
              let dstUV = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return nil }
        let dstYRow = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let dstUVRow = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        // Planar sources (NV12 / P010 / yPlane): scale planes, then
        // convert code depth/range into limited 8-bit.
        let planar = f.pixelBuffer.map {
            CVPixelBufferGetPlaneCount($0) >= 2
                && f.pixelFormat != kCVPixelFormatType_32BGRA
        } ?? (f.yPlane != nil)
        if planar {
            let tenBit = f.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                || f.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
                || f.yPlane != nil
            let uvW = (f.width + 1) / 2, uvH = (f.height + 1) / 2
            // Dithered 16->8 conversion (2026-12-26): plain >>8
            // truncation banded generated frames and biased them
            // half a code dark. Adding a per-pixel hash threshold
            // before the shift keeps sub-8-bit detail spatially;
            // upscale/deband/post average it back to smooth
            // gradients. Seed varies per frame (pts) so the pattern
            // does not sit fixed on screen; prev/next seeds differ,
            // so VT interpolation averages the noise further.
            let ditherSeed = UInt32(truncatingIfNeeded: Int(f.pts * 24000))
                &* 0x27D4EB2F
            func dithered8(_ v16: UInt16, _ x: Int, _ y: Int,
                           _ seed: UInt32, full: Bool,
                           chroma: Bool) -> UInt8 {
                var h = UInt32(truncatingIfNeeded: x) &* 0x9E3779B1
                    ^ UInt32(truncatingIfNeeded: y) &* 0x85EBCA6B ^ seed
                h ^= h >> 13; h &*= 0xC2B2AE35; h ^= h >> 16
                let thr = Int(h & 0xFF)
                let v = Int(v16)
                let limited16: Int
                if !full {
                    limited16 = v
                } else if chroma {
                    limited16 = 128 * 256 + (v - 32768) * 224 / 255
                } else {
                    limited16 = 16 * 256 + v * 219 / 255
                }
                return UInt8(min(255, max(0, (limited16 + thr) >> 8)))
            }
            let ok: Bool? = withFramePlanes(f) { srcY, srcYRow, srcUV, srcUVRow in
                if tenBit {
                    // Scale 16-bit, then >>8 of MSB-packed P010 =
                    // 10-bit code >>2 = limited 8-bit code directly
                    // (64->16, 940->235, 512->128). Full-range P010
                    // needs range compression after the shift.
                    var tY = [UInt16](repeating: 0, count: tw * th)
                    let yOK = tY.withUnsafeMutableBufferPointer { buf in
                        vScalePlanar16U(src: srcY, srcRow: srcYRow,
                                        sw: f.width, sh: f.height,
                                        dst: UnsafeMutableRawPointer(buf.baseAddress!),
                                        dstRow: tw * 2, tw: tw, th: th)
                    }
                    guard yOK else { return false }
                    DispatchQueue.concurrentPerform(iterations: th) { y in
                        let dRow = dstY.advanced(by: y * dstYRow)
                            .assumingMemoryBound(to: UInt8.self)
                        for x in 0..<tw {
                            dRow[x] = dithered8(tY[y * tw + x], x, y,
                                                ditherSeed,
                                                full: f.fullRange,
                                                chroma: false)
                        }
                    }
                    var cb = [UInt16](repeating: 0, count: uvW * uvH)
                    var cr = [UInt16](repeating: 0, count: uvW * uvH)
                    cb.withUnsafeMutableBufferPointer { cbBuf in
                        cr.withUnsafeMutableBufferPointer { crBuf in
                            let cbP = cbBuf.baseAddress!, crP = crBuf.baseAddress!
                            DispatchQueue.concurrentPerform(iterations: uvH) { y in
                                let row = srcUV.advanced(by: y * srcUVRow)
                                for x in 0..<uvW {
                                    cbP[y * uvW + x] = row.load(
                                        fromByteOffset: x * 4, as: UInt16.self)
                                    crP[y * uvW + x] = row.load(
                                        fromByteOffset: x * 4 + 2, as: UInt16.self)
                                }
                            }
                        }
                    }
                    var tCb = [UInt16](repeating: 0, count: tUvW * tUvH)
                    var tCr = [UInt16](repeating: 0, count: tUvW * tUvH)
                    let uvOK = cb.withUnsafeBufferPointer { cbBuf in
                        cr.withUnsafeBufferPointer { crBuf in
                            tCb.withUnsafeMutableBufferPointer { tCbBuf in
                                tCr.withUnsafeMutableBufferPointer { tCrBuf in
                                    vScalePlanar16U(
                                        src: UnsafeRawPointer(cbBuf.baseAddress!),
                                        srcRow: uvW * 2, sw: uvW, sh: uvH,
                                        dst: UnsafeMutableRawPointer(tCbBuf.baseAddress!),
                                        dstRow: tUvW * 2, tw: tUvW, th: tUvH)
                                    && vScalePlanar16U(
                                        src: UnsafeRawPointer(crBuf.baseAddress!),
                                        srcRow: uvW * 2, sw: uvW, sh: uvH,
                                        dst: UnsafeMutableRawPointer(tCrBuf.baseAddress!),
                                        dstRow: tUvW * 2, tw: tUvW, th: tUvH)
                                }
                            }
                        }
                    }
                    guard uvOK else { return false }
                    DispatchQueue.concurrentPerform(iterations: tUvH) { y in
                        let dRow = dstUV.advanced(by: y * dstUVRow)
                            .assumingMemoryBound(to: UInt8.self)
                        for x in 0..<tUvW {
                            dRow[x * 2] = dithered8(
                                tCb[y * tUvW + x], x, y,
                                ditherSeed ^ 0x9E3779B9,
                                full: f.fullRange, chroma: true)
                            dRow[x * 2 + 1] = dithered8(
                                tCr[y * tUvW + x], x, y,
                                ditherSeed ^ 0x85EBCA6B,
                                full: f.fullRange, chroma: true)
                        }
                    }
                    return true
                }
                // 8-bit NV12: scale Y, deinterleave/scale/reinterleave
                // UV; full-range (420f) compresses to limited.
                guard vScalePlanar8(src: srcY, srcRow: srcYRow,
                                    sw: f.width, sh: f.height,
                                    dst: dstY, dstRow: dstYRow,
                                    tw: tw, th: th) else { return false }
                if f.fullRange {
                    DispatchQueue.concurrentPerform(iterations: th) { y in
                        let dRow = dstY.advanced(by: y * dstYRow)
                            .assumingMemoryBound(to: UInt8.self)
                        for x in 0..<tw {
                            dRow[x] = UInt8(16 + Int(dRow[x]) * 219 / 255)
                        }
                    }
                }
                var cb = [UInt8](repeating: 0, count: uvW * uvH)
                var cr = [UInt8](repeating: 0, count: uvW * uvH)
                cb.withUnsafeMutableBufferPointer { cbBuf in
                    cr.withUnsafeMutableBufferPointer { crBuf in
                        let cbP = cbBuf.baseAddress!, crP = crBuf.baseAddress!
                        DispatchQueue.concurrentPerform(iterations: uvH) { y in
                            let row = srcUV.advanced(by: y * srcUVRow)
                                .assumingMemoryBound(to: UInt8.self)
                            for x in 0..<uvW {
                                cbP[y * uvW + x] = row[x * 2]
                                crP[y * uvW + x] = row[x * 2 + 1]
                            }
                        }
                    }
                }
                var tCb = [UInt8](repeating: 0, count: tUvW * tUvH)
                var tCr = [UInt8](repeating: 0, count: tUvW * tUvH)
                let uvOK = cb.withUnsafeBufferPointer { cbBuf in
                    cr.withUnsafeBufferPointer { crBuf in
                        tCb.withUnsafeMutableBufferPointer { tCbBuf in
                            tCr.withUnsafeMutableBufferPointer { tCrBuf in
                                vScalePlanar8(
                                    src: UnsafeRawPointer(cbBuf.baseAddress!),
                                    srcRow: uvW, sw: uvW, sh: uvH,
                                    dst: UnsafeMutableRawPointer(tCbBuf.baseAddress!),
                                    dstRow: tUvW, tw: tUvW, th: tUvH)
                                && vScalePlanar8(
                                    src: UnsafeRawPointer(crBuf.baseAddress!),
                                    srcRow: uvW, sw: uvW, sh: uvH,
                                    dst: UnsafeMutableRawPointer(tCrBuf.baseAddress!),
                                    dstRow: tUvW, tw: tUvW, th: tUvH)
                            }
                        }
                    }
                }
                guard uvOK else { return false }
                DispatchQueue.concurrentPerform(iterations: tUvH) { y in
                    let dRow = dstUV.advanced(by: y * dstUVRow)
                        .assumingMemoryBound(to: UInt8.self)
                    for x in 0..<tUvW {
                        var cbv = Int(tCb[y * tUvW + x])
                        var crv = Int(tCr[y * tUvW + x])
                        if f.fullRange {
                            cbv = 128 + (cbv - 128) * 224 / 255
                            crv = 128 + (crv - 128) * 224 / 255
                        }
                        dRow[x * 2] = UInt8(min(255, max(0, cbv)))
                        dRow[x * 2 + 1] = UInt8(min(255, max(0, crv)))
                    }
                }
                return true
            }
            return ok == true ? pb : nil
        }
        // BGRA / RGBA64 sources: scale to BGRA first (existing path
        // handles SDR display BGRA and HDR PQ RGB), then RGB->NV12
        // limited with the matching matrix, 2x2 chroma average.
        guard let bgraPB = makeScaledBGRABuffer(f, tw: tw, th: th) else { return nil }
        CVPixelBufferLockBaseAddress(bgraPB, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(bgraPB, .readOnly) }
        guard let srcBase = CVPixelBufferGetBaseAddress(bgraPB) else { return nil }
        let srcRow = CVPixelBufferGetBytesPerRow(bgraPB)
        let (kr, kb): (Float, Float) = f.isHDR || f.colorMatrix == 2
            ? (0.2627, 0.0593)
            : f.colorMatrix == 0 ? (0.299, 0.114) : (0.2126, 0.0722)
        let kg = 1 - kr - kb
        DispatchQueue.concurrentPerform(iterations: th) { y in
            let sRow = srcBase.advanced(by: y * srcRow)
                .assumingMemoryBound(to: UInt8.self)
            let dRow = dstY.advanced(by: y * dstYRow)
                .assumingMemoryBound(to: UInt8.self)
            for x in 0..<tw {
                let b = Float(sRow[x * 4]) / 255
                let g = Float(sRow[x * 4 + 1]) / 255
                let r = Float(sRow[x * 4 + 2]) / 255
                let yv = kr * r + kg * g + kb * b
                dRow[x] = UInt8(min(255, max(0, 16 + yv * 219)))
            }
        }
        DispatchQueue.concurrentPerform(iterations: tUvH) { cy in
            let dRow = dstUV.advanced(by: cy * dstUVRow)
                .assumingMemoryBound(to: UInt8.self)
            for cx in 0..<tUvW {
                var cbSum: Float = 0, crSum: Float = 0
                for dy in 0..<2 {
                    let sy = min(th - 1, cy * 2 + dy)
                    let sRow = srcBase.advanced(by: sy * srcRow)
                        .assumingMemoryBound(to: UInt8.self)
                    for dx in 0..<2 {
                        let sx = min(tw - 1, cx * 2 + dx)
                        let b = Float(sRow[sx * 4]) / 255
                        let g = Float(sRow[sx * 4 + 1]) / 255
                        let r = Float(sRow[sx * 4 + 2]) / 255
                        let yv = kr * r + kg * g + kb * b
                        cbSum += (b - yv) / (2 * (1 - kb))
                        crSum += (r - yv) / (2 * (1 - kr))
                    }
                }
                dRow[cx * 2] = UInt8(min(255, max(0, 128 + cbSum / 4 * 224)))
                dRow[cx * 2 + 1] = UInt8(min(255, max(0, 128 + crSum / 4 * 224)))
            }
        }
        return pb
    }
    // Downscaled BGRA copy at tw x th. SDR: display-referred BGRA as
    // before. HDR: PQ/HLG-encoded BT.2020 RGB in 8-bit (generated
    // frame is tone-mapped after VT, same RPU path as P010); 8-bit
    // PQ bands more than P010, which is why this is the last attempt.
    func makeScaledBGRABuffer(_ f: VideoFrame, tw: Int, th: Int) -> CVPixelBuffer? {
        guard let pb = makeVTBuffer(width: tw, height: th,
                                    format: kCVPixelFormatType_32BGRA,
                                    hdr: f.isHDR, hlg: f.isHLG) else { return nil }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let dst = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let dstRow = CVPixelBufferGetBytesPerRow(pb)
        // Already-BGRA sources scale directly.
        if let src = f.pixelBuffer,
           f.pixelFormat == kCVPixelFormatType_32BGRA {
            CVPixelBufferLockBaseAddress(src, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(src, .readOnly) }
            guard let srcBase = CVPixelBufferGetBaseAddress(src),
                  vScaleARGB8888(src: srcBase,
                                 srcRow: CVPixelBufferGetBytesPerRow(src),
                                 sw: f.width, sh: f.height,
                                 dst: dst, dstRow: dstRow, tw: tw, th: th)
            else { return nil }
            return pb
        }
        if f.pixelBuffer == nil, f.yPlane == nil, !f.bgra.isEmpty {
            if f.isHDR {
                // RGBA64LE PQ: bilinear sample + 16->8 bit, reorder.
                guard f.bgra.count == f.width * f.height * 8 else { return nil }
                let done: Bool = f.bgra.withUnsafeBytes { raw in
                    guard let src = raw.baseAddress else { return false }
                    DispatchQueue.concurrentPerform(iterations: th) { y in
                        let sy = min(f.height - 1,
                                     Int((Double(y) + 0.5) * Double(f.height)
                                         / Double(th)))
                        let dRow = dst.advanced(by: y * dstRow)
                            .assumingMemoryBound(to: UInt8.self)
                        for x in 0..<tw {
                            let sx = min(f.width - 1,
                                         Int((Double(x) + 0.5) * Double(f.width)
                                             / Double(tw)))
                            let off = (sy * f.width + sx) * 8
                            let r = src.load(fromByteOffset: off, as: UInt16.self)
                            let g = src.load(fromByteOffset: off + 2, as: UInt16.self)
                            let b = src.load(fromByteOffset: off + 4, as: UInt16.self)
                            dRow[x * 4] = UInt8(b >> 8)
                            dRow[x * 4 + 1] = UInt8(g >> 8)
                            dRow[x * 4 + 2] = UInt8(r >> 8)
                            dRow[x * 4 + 3] = 255
                        }
                    }
                    return true
                }
                return done ? pb : nil
            }
            guard f.bgra.count == f.width * f.height * 4 else { return nil }
            let done: Bool = f.bgra.withUnsafeBytes { raw in
                guard let src = raw.baseAddress else { return false }
                return vScaleARGB8888(src: src, srcRow: f.width * 4,
                                      sw: f.width, sh: f.height,
                                      dst: dst, dstRow: dstRow, tw: tw, th: th)
            }
            return done ? pb : nil
        }
        // Planar YUV (NV12 / P010, SDR or HDR): scale planes first,
        // then convert at the small size.
        let tenBit = f.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            || f.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
            || f.yPlane != nil
        let uvW = (f.width + 1) / 2, uvH = (f.height + 1) / 2
        let tUvW = (tw + 1) / 2, tUvH = (th + 1) / 2
        let ok: Bool? = withFramePlanes(f) { srcY, srcYRow, srcUV, srcUVRow in
            // Scaled Y + Cb + Cr as Float code values (10-bit domain
            // for tenBit, 8-bit otherwise), then one convert loop.
            var yCodes = [Float](repeating: 0, count: tw * th)
            var cbCodes = [Float](repeating: 0, count: tUvW * tUvH)
            var crCodes = [Float](repeating: 0, count: tUvW * tUvH)
            if tenBit {
                var tY = [UInt16](repeating: 0, count: tw * th)
                let yOK = tY.withUnsafeMutableBufferPointer { buf in
                    vScalePlanar16U(src: srcY, srcRow: srcYRow,
                                    sw: f.width, sh: f.height,
                                    dst: UnsafeMutableRawPointer(buf.baseAddress!),
                                    dstRow: tw * 2, tw: tw, th: th)
                }
                guard yOK else { return false }
                for i in 0..<(tw * th) { yCodes[i] = Float(tY[i] >> 6) }
                var cb = [UInt16](repeating: 0, count: uvW * uvH)
                var cr = [UInt16](repeating: 0, count: uvW * uvH)
                cb.withUnsafeMutableBufferPointer { cbBuf in
                    cr.withUnsafeMutableBufferPointer { crBuf in
                        let cbP = cbBuf.baseAddress!, crP = crBuf.baseAddress!
                        DispatchQueue.concurrentPerform(iterations: uvH) { y in
                            let row = srcUV.advanced(by: y * srcUVRow)
                            for x in 0..<uvW {
                                cbP[y * uvW + x] = row.load(
                                    fromByteOffset: x * 4, as: UInt16.self)
                                crP[y * uvW + x] = row.load(
                                    fromByteOffset: x * 4 + 2, as: UInt16.self)
                            }
                        }
                    }
                }
                var tCb = [UInt16](repeating: 0, count: tUvW * tUvH)
                var tCr = [UInt16](repeating: 0, count: tUvW * tUvH)
                let uvOK = cb.withUnsafeBufferPointer { cbBuf in
                    cr.withUnsafeBufferPointer { crBuf in
                        tCb.withUnsafeMutableBufferPointer { tCbBuf in
                            tCr.withUnsafeMutableBufferPointer { tCrBuf in
                                vScalePlanar16U(
                                    src: UnsafeRawPointer(cbBuf.baseAddress!),
                                    srcRow: uvW * 2, sw: uvW, sh: uvH,
                                    dst: UnsafeMutableRawPointer(tCbBuf.baseAddress!),
                                    dstRow: tUvW * 2, tw: tUvW, th: tUvH)
                                && vScalePlanar16U(
                                    src: UnsafeRawPointer(crBuf.baseAddress!),
                                    srcRow: uvW * 2, sw: uvW, sh: uvH,
                                    dst: UnsafeMutableRawPointer(tCrBuf.baseAddress!),
                                    dstRow: tUvW * 2, tw: tUvW, th: tUvH)
                            }
                        }
                    }
                }
                guard uvOK else { return false }
                for i in 0..<(tUvW * tUvH) {
                    cbCodes[i] = Float(tCb[i] >> 6)
                    crCodes[i] = Float(tCr[i] >> 6)
                }
            } else {
                var tY = [UInt8](repeating: 0, count: tw * th)
                let yOK = tY.withUnsafeMutableBufferPointer { buf in
                    vScalePlanar8(src: srcY, srcRow: srcYRow,
                                  sw: f.width, sh: f.height,
                                  dst: UnsafeMutableRawPointer(buf.baseAddress!),
                                  dstRow: tw, tw: tw, th: th)
                }
                guard yOK else { return false }
                for i in 0..<(tw * th) { yCodes[i] = Float(tY[i]) }
                var cb = [UInt8](repeating: 0, count: uvW * uvH)
                var cr = [UInt8](repeating: 0, count: uvW * uvH)
                cb.withUnsafeMutableBufferPointer { cbBuf in
                    cr.withUnsafeMutableBufferPointer { crBuf in
                        let cbP = cbBuf.baseAddress!, crP = crBuf.baseAddress!
                        DispatchQueue.concurrentPerform(iterations: uvH) { y in
                            let row = srcUV.advanced(by: y * srcUVRow)
                                .assumingMemoryBound(to: UInt8.self)
                            for x in 0..<uvW {
                                cbP[y * uvW + x] = row[x * 2]
                                crP[y * uvW + x] = row[x * 2 + 1]
                            }
                        }
                    }
                }
                var tCb = [UInt8](repeating: 0, count: tUvW * tUvH)
                var tCr = [UInt8](repeating: 0, count: tUvW * tUvH)
                let uvOK = cb.withUnsafeBufferPointer { cbBuf in
                    cr.withUnsafeBufferPointer { crBuf in
                        tCb.withUnsafeMutableBufferPointer { tCbBuf in
                            tCr.withUnsafeMutableBufferPointer { tCrBuf in
                                vScalePlanar8(
                                    src: UnsafeRawPointer(cbBuf.baseAddress!),
                                    srcRow: uvW, sw: uvW, sh: uvH,
                                    dst: UnsafeMutableRawPointer(tCbBuf.baseAddress!),
                                    dstRow: tUvW, tw: tUvW, th: tUvH)
                                && vScalePlanar8(
                                    src: UnsafeRawPointer(crBuf.baseAddress!),
                                    srcRow: uvW, sw: uvW, sh: uvH,
                                    dst: UnsafeMutableRawPointer(tCrBuf.baseAddress!),
                                    dstRow: tUvW, tw: tUvW, th: tUvH)
                            }
                        }
                    }
                }
                guard uvOK else { return false }
                for i in 0..<(tUvW * tUvH) {
                    cbCodes[i] = Float(tCb[i]); crCodes[i] = Float(tCr[i])
                }
            }
            let codeMax: Float = tenBit ? 1023 : 255
            let yOff: Float = f.fullRange ? 0 : (tenBit ? 64 : 16)
            let yScale: Float = f.fullRange ? 1 / codeMax
                : 1 / (tenBit ? 876 : 219)
            let cOff: Float = tenBit ? 512 : 128
            let cScale: Float = f.fullRange ? 1 / codeMax
                : 1 / (tenBit ? 896 : 224)
            let (rCr, gCb, gCr, bCb): (Float, Float, Float, Float) =
                f.colorMatrix == 2 || f.isHDR
                ? (1.4746, -0.16455, -0.57135, 1.8814)
                : f.colorMatrix == 0 ? (1.402, -0.344136, -0.714136, 1.772)
                : (1.5748, -0.187324, -0.468124, 1.8556)
            yCodes.withUnsafeBufferPointer { yBuf in
                cbCodes.withUnsafeBufferPointer { cbBuf in
                    crCodes.withUnsafeBufferPointer { crBuf in
                        let yP = yBuf.baseAddress!
                        let cbP = cbBuf.baseAddress!, crP = crBuf.baseAddress!
                        DispatchQueue.concurrentPerform(iterations: th) { y in
                            let dRow = dst.advanced(by: y * dstRow)
                                .assumingMemoryBound(to: UInt8.self)
                            let uvY = min(tUvH - 1, y / 2)
                            for x in 0..<tw {
                                let yv = (yP[y * tw + x] - yOff) * yScale
                                let uvIdx = uvY * tUvW + min(tUvW - 1, x / 2)
                                let cb = (cbP[uvIdx] - cOff) * cScale
                                let cr = (crP[uvIdx] - cOff) * cScale
                                let r = min(1, max(0, yv + rCr * cr))
                                let g = min(1, max(0, yv + gCb * cb + gCr * cr))
                                let b = min(1, max(0, yv + bCb * cb))
                                dRow[x * 4] = UInt8(b * 255)
                                dRow[x * 4 + 1] = UInt8(g * 255)
                                dRow[x * 4 + 2] = UInt8(r * 255)
                                dRow[x * 4 + 3] = 255
                            }
                        }
                    }
                }
            }
            return true
        }
        return ok == true ? pb : nil
    }
    // Cached VT/RIFE buffers for the current pair, nearest phase.
    func generatedPhaseBuffer(_ c: VideoFrame, _ n: VideoFrame,
                              alpha: Float) -> [CVPixelBuffer]? {
        let key = genKey(c, n)
        genLock.lock()
        let buffers = genCache[key]
        if buffers?.count == 3 { genHitCount += 1 } else { genMissCount += 1 }
        genLock.unlock()
        guard let buffers, buffers.count == 3 else {
            maybeComputeGenerated()
            return nil
        }
        return buffers
    }
    static func phaseIndex(_ alpha: Float) -> Int {
        alpha < 0.375 ? 0 : alpha < 0.625 ? 1 : 2 // .2->.25 .4/.6->.5 .8->.75
    }
    func ensureBGRAtexture(_ tex: inout MTLTexture?, width: Int, height: Int) {
        if tex == nil || tex!.width != width || tex!.height != height
            || tex!.pixelFormat != .bgra8Unorm {
            tex = makeBGRAtexture(width: width, height: height)
        }
    }
    // Already Spatial-upscaled VT phase for this pair, if cached.
    // Phase-repeat draws (alpha .4/.6 both map to phase .5 at
    // 24->120Hz) reuse it and skip the NV12->BGRA + tone-map
    // conversion entirely: its result would be discarded anyway
    // because the upscale cache hits (2026-12-26 GPU audit).
    func cachedGenUpscaled(c: VideoFrame, n: VideoFrame, alpha: Float,
                           outW: Int, outH: Int,
                           format: MTLPixelFormat) -> MTLTexture? {
        let prefix = "vt:\(flowKey((c.pts, n.pts)))|vt|"
        guard genUpscaledKey.hasPrefix(prefix),
              genUpscaledKey.hasSuffix("|\(outW)x\(outH)"),
              let tex = genUpscaledTextures[Self.phaseIndex(alpha)],
              tex.width == outW, tex.height == outH,
              tex.pixelFormat == format else { return nil }
        return tex
    }
    // SDR generated BGRA/NV12 -> BGRA texture for post/scaler.
    // Buffer dims, not source dims: downscaled VT input (<=1920 wide
    // from 4K) generates smaller phases, Spatial-upscaled in draw.
    func generatedSDRTexture(cmd: MTLCommandBuffer, c: VideoFrame,
                             n: VideoFrame, alpha: Float) -> MTLTexture? {
        guard let buffers = generatedPhaseBuffer(c, n, alpha: alpha) else { return nil }
        let pb = buffers[Self.phaseIndex(alpha)]
        let bw = CVPixelBufferGetWidth(pb), bh = CVPixelBufferGetHeight(pb)
        if CVPixelBufferGetPixelFormatType(pb)
            == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
            // VT NV12 (only format macOS 26 VT accepts): planar SDR
            // kernel -> BGRA intermediate, limited range, source matrix.
            guard sdrPlanarPipeline != nil,
                  let (yRef, yTex) = makeCVTexture(pb, plane: 0,
                                                   format: .r8Unorm,
                                                   width: bw, height: bh),
                  let (uvRef, uvTex) = makeCVTexture(
                    pb, plane: 1, format: .rg8Unorm,
                    width: (bw + 1) / 2, height: (bh + 1) / 2)
            else { return nil }
            ensureBGRAtexture(&genConvertedTexture, width: bw, height: bh)
            guard let out = genConvertedTexture else { return nil }
            var gf = c
            gf.pixelFormat = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            gf.fullRange = false
            encodeSDRPlanar(cmd, y: yTex, uv: uvTex, out: out, frame: gf)
            cmd.addCompletedHandler { _ in _ = yRef; _ = uvRef; _ = buffers }
            return out
        }
        guard CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_32BGRA,
              let (ref, tex) = makeCVTexture(
                pb, plane: 0, format: .bgra8Unorm,
                width: bw, height: bh)
        else { return nil }
        cmd.addCompletedHandler { _ in _ = ref; _ = buffers }
        return tex
    }
    // HDR generated frame -> existing RPU tone-map into BGRA, then
    // post. P010 (native or downscaled VT input) tone-maps planar;
    // BGRA is PQ/HLG-encoded BT.2020 RGB (last-resort VT attempt)
    // and tone-maps through the RGB kernel. Buffer dims throughout:
    // downscaled phases are Spatial-upscaled to output in draw.
    // Cur frame supplies RPU/peak uniforms (generated frame has none);
    // smoothing not updated again (cur tone-map already did, or the
    // EMA simply holds for this draw when we skip it).
    func generatedHDRTexture(cmd: MTLCommandBuffer, c: VideoFrame,
                             n: VideoFrame, alpha: Float,
                             out: inout MTLTexture?) -> Bool {
        guard let buffers = generatedPhaseBuffer(c, n, alpha: alpha)
        else { return false }
        let pb = buffers[Self.phaseIndex(alpha)]
        let bw = CVPixelBufferGetWidth(pb), bh = CVPixelBufferGetHeight(pb)
        if CVPixelBufferGetPixelFormatType(pb)
            == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange {
            guard hdrPlanarPipeline != nil,
                  let (yRef, yTex) = makeCVTexture(pb, plane: 0,
                                                   format: .r16Unorm,
                                                   width: bw, height: bh),
                  let (uvRef, uvTex) = makeCVTexture(
                    pb, plane: 1, format: .rg16Unorm,
                    width: (bw + 1) / 2, height: (bh + 1) / 2)
            else { return false }
            ensureTexture(&out, format: hdrIntermediateFormat, width: bw, height: bh)
            guard let out else { return false }
            encodeHDRPlanar(cmd, y: yTex, uv: uvTex, out: out,
                            frame: c, updateSmoothing: false)
            cmd.addCompletedHandler { _ in _ = yRef; _ = uvRef; _ = buffers }
            return true
        }
        if CVPixelBufferGetPixelFormatType(pb)
            == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
            // VT NV12 HDR: PQ/HLG BT.2020 codes in 8-bit. Planar SDR
            // kernel (BT.2020, limited) -> PQ RGB BGRA intermediate,
            // then the HDR RGB tone-map kernel into out.
            guard sdrPlanarPipeline != nil, let hdrPipeline,
                  let (yRef, yTex) = makeCVTexture(pb, plane: 0,
                                                   format: .r8Unorm,
                                                   width: bw, height: bh),
                  let (uvRef, uvTex) = makeCVTexture(
                    pb, plane: 1, format: .rg8Unorm,
                    width: (bw + 1) / 2, height: (bh + 1) / 2)
            else { return false }
            ensureBGRAtexture(&genConvertedTexture, width: bw, height: bh)
            ensureTexture(&out, format: hdrIntermediateFormat, width: bw, height: bh)
            guard let mid = genConvertedTexture, let out
            else { return false }
            var gf = c
            gf.pixelFormat = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            gf.fullRange = false
            gf.colorMatrix = 2 // BT.2020
            // Encoder must be created AFTER encodeSDRPlanar: it makes
            // its own encoder on cmd, and a second encoder while this
            // one was open asserted in Metal (crash 2026-12-26,
            // tryCoalescingPreviousComputeCommandEncoder).
            encodeSDRPlanar(cmd, y: yTex, uv: uvTex, out: mid, frame: gf)
            guard let enc = cmd.makeComputeCommandEncoder()
            else { return false }
            enc.setComputePipelineState(hdrPipeline)
            enc.setTexture(mid, index: 0)
            enc.setTexture(out, index: 1)
            let uniformData = hdrUniformData(frame: c, updateSmoothing: false)
            uniformData.withUnsafeBytes { raw in
                enc.setBytes(raw.baseAddress!, length: uniformData.count, index: 0)
            }
            enc.dispatchThreads(MTLSize(width: bw, height: bh, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16,
                                                               depth: 1))
            enc.endEncoding()
            cmd.addCompletedHandler { _ in _ = yRef; _ = uvRef; _ = buffers }
            return true
        }
        guard CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_32BGRA,
              let hdrPipeline,
              let (ref, tex) = makeCVTexture(pb, plane: 0,
                                             format: .bgra8Unorm,
                                             width: bw, height: bh)
        else { return false }
        ensureTexture(&out, format: hdrIntermediateFormat, width: bw, height: bh)
        guard let out, let enc = cmd.makeComputeCommandEncoder()
        else { return false }
        enc.setComputePipelineState(hdrPipeline)
        enc.setTexture(tex, index: 0)
        enc.setTexture(out, index: 1)
        let uniformData = hdrUniformData(frame: c, updateSmoothing: false)
        uniformData.withUnsafeBytes { raw in
            enc.setBytes(raw.baseAddress!, length: uniformData.count, index: 0)
        }
        enc.dispatchThreads(MTLSize(width: bw, height: bh, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16,
                                                           depth: 1))
        enc.endEncoding()
        cmd.addCompletedHandler { _ in _ = ref; _ = buffers }
        return true
    }
    // Spatial-upscale a (possibly downscaled) VT generated frame to
    // output size. Dedicated scaler: the main scaler is bypassed at
    // 4K and its descriptor is source->output, not generated->output.
    // Returns nil on scaler creation failure; caller then lets the
    // post pass bilinear-sample the smaller input (still correct).
    func encodeVTSpatial(cmd: MTLCommandBuffer, input: MTLTexture,
                         outW: Int, outH: Int,
                         existing: MTLTexture?) -> MTLTexture? {
        let key = "\(input.width)x\(input.height)->\(outW)x\(outH)|\(input.pixelFormat.rawValue)"
        if vtSpatialScaler == nil || vtSpatialKey != key {
            let desc = MTLFXSpatialScalerDescriptor()
            desc.inputWidth = input.width; desc.inputHeight = input.height
            desc.outputWidth = outW; desc.outputHeight = outH
            desc.colorTextureFormat = input.pixelFormat
            desc.outputTextureFormat = input.pixelFormat
            // Linear HDR (EDR) must not get perceptual processing.
            desc.colorProcessingMode = input.pixelFormat == .rgba16Float
                ? .linear : .perceptual
            vtSpatialScaler = desc.makeSpatialScaler(device: device)
            vtSpatialKey = key
            if vtSpatialScaler == nil {
                genLogOnce("vt-spatial-\(key)",
                           "RyuMetal VT: Spatial scaler \(key) unavailable, post bilinear fallback")
            }
        }
        guard let vtSpatialScaler else { return nil }
        var slot = existing
        if slot == nil || slot!.width != outW || slot!.height != outH
            || slot!.pixelFormat != input.pixelFormat {
            slot = makeTexture(format: input.pixelFormat, width: outW, height: outH)
        }
        guard let slot else { return nil }
        vtSpatialScaler.colorTexture = input
        vtSpatialScaler.outputTexture = slot
        vtSpatialScaler.encode(commandBuffer: cmd)
        return slot
    }
    // Energy mode: only paused/static/no-file cap the draw rate.
    // Playing always draws at 120Hz (Smooth Off included: the old
    // 60Hz cap made 4K material refresh at 60Hz on the 120Hz TV).
    func updateEnergyMode() {
        let target: Int
        if staticFrame != nil || (player?.isPaused ?? false) || player == nil {
            target = 15
        } else {
            target = 120
        }
        if target != lastEnergyFPS {
            lastEnergyFPS = target
            metalView?.preferredFramesPerSecond = target
            print("RyuMetal energy: draw cap \(target) fps"); fflush(stdout)
        }
    }
    func maybeComputeGenerated() {
        guard smoothMode == .vt || smoothMode == .rife,
              let c = curFrame, let n = nextFrameData,
              c.width == n.width, c.height == n.height, c.isHDR == n.isHDR else { return }
        // VT: any width, HDR included (P010 in, tone-map after).
        // RIFE: unchanged cap (SDR, <=2560).
        if smoothMode == .rife, c.isHDR || c.width > 2560 { return }
        if smoothMode == .vt {
            genLock.lock()
            let hardFailed = vtHardFailKeys.contains("\(c.width)x\(c.height)|\(c.isHDR)")
            genLock.unlock()
            if hardFailed { return }
        }
        // Lookahead: with ~2s decoded ahead, precompute up to 6
        // pairs SDR (~250ms at 24fps, NE jitter absorbed) / 3 pairs
        // wide-or-HDR (VT there may run slower than realtime; stale
        // backlog helps nobody, Blend covers while behind).
        let wide = c.width > 2560 || c.isHDR
        let maxPairs = 6 // deeper lead: pair compute ~55ms > interval
        var chain: [VideoFrame] = [c, n]
        if let upcoming = player?.peekFrames(maxPairs + 1) {
            for f in upcoming where f.generation == c.generation
                && f.width == c.width && f.height == c.height
                && f.isHDR == c.isHDR && f.pts > chain.last!.pts {
                chain.append(f)
            }
        }
        var pairs: [(VideoFrame, VideoFrame)] = []
        for i in 0..<(chain.count - 1) where pairs.count < maxPairs {
            pairs.append((chain[i], chain[i + 1]))
        }
        genLock.lock(); let epoch = genEpoch; genLock.unlock()
        for (a, b) in pairs {
            let key = genKey(a, b)
            genLock.lock()
            let skip = genCache[key] != nil || genComputingKeys.contains(key)
                || genComputingKeys.count >= maxPairs
            if !skip { genComputingKeys.insert(key) }
            genLock.unlock()
            if skip { continue }
            let mode = smoothMode
            genQueue.async { [weak self] in
                guard let self else { return }
                // Seek/open superseded this pair: don't burn NE time.
                self.genLock.lock()
                let stale = epoch != self.genEpoch
                if stale { self.genComputingKeys.remove(key) }
                self.genLock.unlock()
                if stale { return }
                let buffers: [CVPixelBuffer]?
                if mode == .vt {
                    buffers = self.computeVT(prev: a, next: b)
                } else {
                    self.rifeSem.wait()
                    buffers = self.computeRIFE(prev: a, next: b)
                    self.rifeSem.signal()
                }
                self.genLock.lock()
                if let buffers, buffers.count == 3, epoch == self.genEpoch {
                    self.genCache[key] = buffers
                }
                self.genComputingKeys.remove(key)
                let genFailed = buffers == nil
                // 4K/HDR phases are ~28MB/pair: keep fewer cached.
                self.pruneGenCacheLocked(limit: wide ? 8 : 12)
                self.genLock.unlock()
                if genFailed {
                    // Hard-fail/fallback: start Vision flow now instead
                    // of waiting for the next pair change. The gate in
                    // maybeComputeFlow re-checks failure state.
                    DispatchQueue.main.async { [weak self] in
                        self?.maybeComputeFlow()
                    }
                }
            }
        }
    }
    // Letterbox an NV12 content buffer into a standard-size canvas
    // (limited-range black: Y=16, UV=128), centered, even offsets.
    // VT process() rejected 1920x872 with -19740/-50 (2026-12-26)
    // although the config accepted it: likely only standard dims
    // (1920x1080, 1280x720) actually run.
    func embedNV12InCanvas(_ content: CVPixelBuffer, canvasW: Int,
                           canvasH: Int, hdr: Bool,
                           hlg: Bool) -> CVPixelBuffer? {
        let cw = CVPixelBufferGetWidth(content)
        let ch = CVPixelBufferGetHeight(content)
        guard cw <= canvasW, ch <= canvasH,
              let canvas = makeVTBuffer(
                width: canvasW, height: canvasH,
                format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                hdr: hdr, hlg: hlg) else { return nil }
        CVBufferPropagateAttachments(content, canvas)
        let ox = ((canvasW - cw) / 2) & ~1
        let oy = ((canvasH - ch) / 2) & ~1
        CVPixelBufferLockBaseAddress(content, .readOnly)
        CVPixelBufferLockBaseAddress(canvas, [])
        defer {
            CVPixelBufferUnlockBaseAddress(canvas, [])
            CVPixelBufferUnlockBaseAddress(content, .readOnly)
        }
        guard let srcY = CVPixelBufferGetBaseAddressOfPlane(content, 0),
              let srcUV = CVPixelBufferGetBaseAddressOfPlane(content, 1),
              let dstY = CVPixelBufferGetBaseAddressOfPlane(canvas, 0),
              let dstUV = CVPixelBufferGetBaseAddressOfPlane(canvas, 1)
        else { return nil }
        let srcYRow = CVPixelBufferGetBytesPerRowOfPlane(content, 0)
        let srcUVRow = CVPixelBufferGetBytesPerRowOfPlane(content, 1)
        let dstYRow = CVPixelBufferGetBytesPerRowOfPlane(canvas, 0)
        let dstUVRow = CVPixelBufferGetBytesPerRowOfPlane(canvas, 1)
        for y in 0..<canvasH {
            memset(dstY.advanced(by: y * dstYRow), 16, canvasW)
        }
        for y in 0..<(canvasH / 2) {
            memset(dstUV.advanced(by: y * dstUVRow), 128, canvasW)
        }
        for y in 0..<ch {
            memcpy(dstY.advanced(by: (oy + y) * dstYRow + ox),
                   srcY.advanced(by: y * srcYRow), cw)
        }
        for y in 0..<(ch / 2) {
            memcpy(dstUV.advanced(by: (oy / 2 + y) * dstUVRow + ox),
                   srcUV.advanced(by: y * srcUVRow), cw)
        }
        return canvas
    }
    // GPU-written VT NV12 input (2026-12-26): Metal kernel scales
    // the zero-copy source planes and writes dithered 420v directly
    // into the IOSurface planes VT reads, replacing the CPU
    // conversion measured at 11.2ms/pair (4K DV8) / 6.1ms (anime).
    // Same geometry/dither/range semantics as makeScaledNV12Buffer
    // + embedNV12InCanvas (bilinear, hash-threshold dither with pts
    // seed, full-range compression in the limited domain, canvas
    // borders Y=16 UV=128). Any failure returns nil and the caller
    // falls back to the CPU path; non-zero-copy sources (yPlane /
    // BGRA) always take CPU. Runs on the gen queue: own command
    // buffer on the shared queue, waited before VT process().
    func makeGPUNV12Buffer(_ f: VideoFrame, canvasW: Int, canvasH: Int,
                           contentW: Int, contentH: Int) -> CVPixelBuffer? {
        let nv12 = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        guard let srcPB = f.pixelBuffer,
              CVPixelBufferGetPlaneCount(srcPB) >= 2,
              f.pixelFormat != kCVPixelFormatType_32BGRA else {
            genLogOnce("vt-gpu-input-src",
                       "RyuMetal VT: GPU NV12 input unavailable (non-zero-copy source), CPU prep")
            return nil
        }
        let tenBit = f.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            || f.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        genLock.lock()
        var pipeline = vtGPUPipeline
        let pipelineFailed = vtGPUPipelineFailed
        genLock.unlock()
        if pipeline == nil && !pipelineFailed {
            let src = """
            #include <metal_stdlib>
            using namespace metal;
            struct VTNV12Uniforms { int srcW; int srcH;
                                    int contentW; int contentH;
                                    int offsetX; int offsetY;
                                    int tenBit; int fullRange;
                                    int chroma; uint seed; };
            static uint vtHash(uint x, uint y, uint seed) {
                uint h = x * 0x9E3779B1u ^ y * 0x85EBCA6Bu ^ seed;
                h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
                return h & 0xFFu;
            }
            // Hardware bilinear: manual 4-read sampling was the prep
            // cost (uncached reads per output texel).
            constexpr sampler vtSampler(coord::normalized,
                                        filter::linear,
                                        address::clamp_to_edge);
            kernel void vtNV12(texture2d<float, access::sample> srcTex [[texture(0)]],
                               texture2d<float, access::write> dstTex [[texture(1)]],
                               constant VTNV12Uniforms &u [[buffer(0)]],
                               uint2 gid [[thread_position_in_grid]]) {
                if (gid.x >= dstTex.get_width()
                    || gid.y >= dstTex.get_height()) return;
                int cx = int(gid.x) - u.offsetX;
                int cy = int(gid.y) - u.offsetY;
                if (cx < 0 || cy < 0 || cx >= u.contentW
                    || cy >= u.contentH) {
                    float border = u.chroma != 0 ? 128.0 / 255.0
                                                 : 16.0 / 255.0;
                    dstTex.write(float4(border, border, 0.0, 1.0), gid);
                    return;
                }
                float2 pos = (float2(cx, cy) + 0.5)
                    * float2(u.srcW, u.srcH)
                    / float2(u.contentW, u.contentH) - 0.5;
                float2 s = srcTex.sample(
                    vtSampler,
                    (pos + 0.5) / float2(u.srcW, u.srcH)).rg;
                float2 out;
                if (u.tenBit != 0) {
                    float2 v16 = s * 65535.0;
                    float2 limited16;
                    if (u.fullRange == 0) {
                        limited16 = v16;
                    } else if (u.chroma != 0) {
                        limited16 = 32768.0
                            + (v16 - 32768.0) * (224.0 / 255.0);
                    } else {
                        limited16 = 4096.0 + v16 * (219.0 / 255.0);
                    }
                    uint salt = u.chroma != 0 ? 0x9E3779B9u : 0u;
                    float thr0 = float(vtHash(uint(cx), uint(cy),
                                              u.seed ^ salt));
                    float thr1 = float(vtHash(uint(cx), uint(cy),
                                              u.seed ^ 0x85EBCA6Bu));
                    out = clamp(floor((limited16
                                       + float2(thr0, thr1)) / 256.0),
                                0.0, 255.0) / 255.0;
                } else {
                    float2 v8 = s * 255.0;
                    float2 limited8;
                    if (u.fullRange == 0) {
                        limited8 = v8;
                    } else if (u.chroma != 0) {
                        limited8 = 128.0
                            + (v8 - 128.0) * (224.0 / 255.0);
                    } else {
                        limited8 = 16.0 + v8 * (219.0 / 255.0);
                    }
                    out = clamp(limited8, 0.0, 255.0) / 255.0;
                }
                dstTex.write(float4(out.x, out.y, 0.0, 1.0), gid);
            }
            """
            if let lib = try? device.makeLibrary(source: src, options: nil),
               let fn = lib.makeFunction(name: "vtNV12") {
                pipeline = try? device.makeComputePipelineState(function: fn)
            }
            genLock.lock()
            vtGPUPipeline = pipeline
            if pipeline == nil { vtGPUPipelineFailed = true }
            genLock.unlock()
            if pipeline == nil {
                genLogOnce("vt-gpu-input-pipeline",
                           "RyuMetal VT: GPU NV12 input pipeline failed, CPU prep")
                return nil
            }
        }
        guard let pipeline else { return nil }
        genLock.lock()
        if vtGPUQueue == nil { vtGPUQueue = device.makeCommandQueue() }
        let prepQueue = vtGPUQueue
        genLock.unlock()
        guard let prepQueue else { return nil }
        guard let pb = makeVTBuffer(width: canvasW, height: canvasH,
                                    format: nv12, hdr: f.isHDR,
                                    hlg: f.isHLG) else {
            genLogOnce("vt-gpu-input-alloc",
                       "RyuMetal VT: GPU NV12 input alloc failed, CPU prep")
            return nil
        }
        if !f.isHDR {
            CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey,
                                  kCVImageBufferColorPrimaries_ITU_R_709_2,
                                  .shouldPropagate)
            CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey,
                                  kCVImageBufferTransferFunction_ITU_R_709_2,
                                  .shouldPropagate)
            CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey,
                                  f.colorMatrix == 0
                                    ? kCVImageBufferYCbCrMatrix_ITU_R_601_4
                                    : kCVImageBufferYCbCrMatrix_ITU_R_709_2,
                                  .shouldPropagate)
        }
        let srcUvW = (f.width + 1) / 2, srcUvH = (f.height + 1) / 2
        let dstUvW = CVPixelBufferGetWidthOfPlane(pb, 1)
        let dstUvH = CVPixelBufferGetHeightOfPlane(pb, 1)
        let yFmt: MTLPixelFormat = tenBit ? .r16Unorm : .r8Unorm
        let uvFmt: MTLPixelFormat = tenBit ? .rg16Unorm : .rg8Unorm
        guard let (srcYRef, srcY) = makeCVTexture(
                srcPB, plane: 0, format: yFmt,
                width: f.width, height: f.height),
              let (srcUVRef, srcUV) = makeCVTexture(
                srcPB, plane: 1, format: uvFmt,
                width: srcUvW, height: srcUvH),
              let (dstYRef, dstY) = makeCVTexture(
                pb, plane: 0, format: .r8Unorm,
                width: canvasW, height: canvasH),
              let (dstUVRef, dstUV) = makeCVTexture(
                pb, plane: 1, format: .rg8Unorm,
                width: dstUvW, height: dstUvH),
              let cmd = prepQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            genLogOnce("vt-gpu-input-texture",
                       "RyuMetal VT: GPU NV12 input texture failed, CPU prep")
            return nil
        }
        _ = (srcYRef, srcUVRef, dstYRef, dstUVRef) // keep alive to wait
        struct VTNV12Uniforms {
            var srcW: Int32; var srcH: Int32
            var contentW: Int32; var contentH: Int32
            var offsetX: Int32; var offsetY: Int32
            var tenBit: Int32; var fullRange: Int32
            var chroma: Int32; var seed: UInt32
        }
        let seed = UInt32(truncatingIfNeeded: Int(f.pts * 24000))
            &* 0x27D4EB2F
        let ox = ((canvasW - contentW) / 2) & ~1
        let oy = ((canvasH - contentH) / 2) & ~1
        enc.setComputePipelineState(pipeline)
        var yU = VTNV12Uniforms(
            srcW: Int32(f.width), srcH: Int32(f.height),
            contentW: Int32(contentW), contentH: Int32(contentH),
            offsetX: Int32(ox), offsetY: Int32(oy),
            tenBit: tenBit ? 1 : 0, fullRange: f.fullRange ? 1 : 0,
            chroma: 0, seed: seed)
        enc.setTexture(srcY, index: 0)
        enc.setTexture(dstY, index: 1)
        enc.setBytes(&yU, length: MemoryLayout<VTNV12Uniforms>.size,
                     index: 0)
        enc.dispatchThreads(
            MTLSize(width: canvasW, height: canvasH, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        var uvU = VTNV12Uniforms(
            srcW: Int32(srcUvW), srcH: Int32(srcUvH),
            contentW: Int32((contentW + 1) / 2),
            contentH: Int32((contentH + 1) / 2),
            offsetX: Int32(ox / 2), offsetY: Int32(oy / 2),
            tenBit: tenBit ? 1 : 0, fullRange: f.fullRange ? 1 : 0,
            chroma: 1, seed: seed)
        enc.setTexture(srcUV, index: 0)
        enc.setTexture(dstUV, index: 1)
        enc.setBytes(&uvU, length: MemoryLayout<VTNV12Uniforms>.size,
                     index: 0)
        enc.dispatchThreads(
            MTLSize(width: dstUvW, height: dstUvH, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if cmd.status == .error {
            genLogOnce("vt-gpu-input-cmd",
                       "RyuMetal VT: GPU NV12 input command failed, CPU prep")
            return nil
        }
        genLogOnce("vt-gpu-input-active",
                   "RyuMetal VT: GPU NV12 input active")
        return pb
    }
    // Crop the letterboxed content back out of a generated canvas
    // frame, so downstream sees plain content-sized NV12 as before.
    func cropNV12FromCanvas(_ canvas: CVPixelBuffer, contentW: Int,
                            contentH: Int, hdr: Bool,
                            hlg: Bool, offsetX: Int? = nil,
                            offsetY: Int? = nil) -> CVPixelBuffer? {
        let canvasW = CVPixelBufferGetWidth(canvas)
        let canvasH = CVPixelBufferGetHeight(canvas)
        guard contentW <= canvasW, contentH <= canvasH,
              let out = makeVTBuffer(
                width: contentW, height: contentH,
                format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                hdr: hdr, hlg: hlg) else { return nil }
        CVBufferPropagateAttachments(canvas, out)
        let ox = offsetX ?? (((canvasW - contentW) / 2) & ~1)
        let oy = offsetY ?? (((canvasH - contentH) / 2) & ~1)
        CVPixelBufferLockBaseAddress(canvas, .readOnly)
        CVPixelBufferLockBaseAddress(out, [])
        defer {
            CVPixelBufferUnlockBaseAddress(out, [])
            CVPixelBufferUnlockBaseAddress(canvas, .readOnly)
        }
        guard let srcY = CVPixelBufferGetBaseAddressOfPlane(canvas, 0),
              let srcUV = CVPixelBufferGetBaseAddressOfPlane(canvas, 1),
              let dstY = CVPixelBufferGetBaseAddressOfPlane(out, 0),
              let dstUV = CVPixelBufferGetBaseAddressOfPlane(out, 1)
        else { return nil }
        let srcYRow = CVPixelBufferGetBytesPerRowOfPlane(canvas, 0)
        let srcUVRow = CVPixelBufferGetBytesPerRowOfPlane(canvas, 1)
        let dstYRow = CVPixelBufferGetBytesPerRowOfPlane(out, 0)
        let dstUVRow = CVPixelBufferGetBytesPerRowOfPlane(out, 1)
        for y in 0..<contentH {
            memcpy(dstY.advanced(by: y * dstYRow),
                   srcY.advanced(by: (oy + y) * srcYRow + ox), contentW)
        }
        for y in 0..<(contentH / 2) {
            memcpy(dstUV.advanced(by: y * dstUVRow),
                   srcUV.advanced(by: (oy / 2 + y) * srcUVRow + ox),
                   contentW)
        }
        return out
    }
    // BGRA equivalents of the NV12 canvas embed/crop, for VT-SR
    // attempts where the scaler only offers BGRA.
    func embedBGRAInCanvas(_ content: CVPixelBuffer, canvasW: Int,
                           canvasH: Int) -> CVPixelBuffer? {
        let cw = CVPixelBufferGetWidth(content)
        let ch = CVPixelBufferGetHeight(content)
        guard cw <= canvasW, ch <= canvasH,
              let canvas = makeVTBuffer(
                width: canvasW, height: canvasH,
                format: kCVPixelFormatType_32BGRA,
                hdr: false, hlg: false) else { return nil }
        CVBufferPropagateAttachments(content, canvas)
        let ox = ((canvasW - cw) / 2) & ~1
        let oy = ((canvasH - ch) / 2) & ~1
        CVPixelBufferLockBaseAddress(content, .readOnly)
        CVPixelBufferLockBaseAddress(canvas, [])
        defer {
            CVPixelBufferUnlockBaseAddress(canvas, [])
            CVPixelBufferUnlockBaseAddress(content, .readOnly)
        }
        guard let src = CVPixelBufferGetBaseAddress(content),
              let dst = CVPixelBufferGetBaseAddress(canvas)
        else { return nil }
        let srcRow = CVPixelBufferGetBytesPerRow(content)
        let dstRow = CVPixelBufferGetBytesPerRow(canvas)
        for y in 0..<canvasH {
            memset(dst.advanced(by: y * dstRow), 0, canvasW * 4)
        }
        for y in 0..<ch {
            memcpy(dst.advanced(by: (oy + y) * dstRow + ox * 4),
                   src.advanced(by: y * srcRow), cw * 4)
        }
        return canvas
    }
    func cropBGRAFromCanvas(_ canvas: CVPixelBuffer, contentW: Int,
                            contentH: Int, offsetX: Int? = nil,
                            offsetY: Int? = nil) -> CVPixelBuffer? {
        let canvasW = CVPixelBufferGetWidth(canvas)
        let canvasH = CVPixelBufferGetHeight(canvas)
        guard contentW <= canvasW, contentH <= canvasH,
              let out = makeVTBuffer(
                width: contentW, height: contentH,
                format: kCVPixelFormatType_32BGRA,
                hdr: false, hlg: false) else { return nil }
        CVBufferPropagateAttachments(canvas, out)
        let ox = offsetX ?? (((canvasW - contentW) / 2) & ~1)
        let oy = offsetY ?? (((canvasH - contentH) / 2) & ~1)
        CVPixelBufferLockBaseAddress(canvas, .readOnly)
        CVPixelBufferLockBaseAddress(out, [])
        defer {
            CVPixelBufferUnlockBaseAddress(out, [])
            CVPixelBufferUnlockBaseAddress(canvas, .readOnly)
        }
        guard let src = CVPixelBufferGetBaseAddress(canvas),
              let dst = CVPixelBufferGetBaseAddress(out)
        else { return nil }
        let srcRow = CVPixelBufferGetBytesPerRow(canvas)
        let dstRow = CVPixelBufferGetBytesPerRow(out)
        for y in 0..<contentH {
            memcpy(dst.advanced(by: y * dstRow),
                   src.advanced(by: (oy + y) * srcRow + ox * 4),
                   contentW * 4)
        }
        return out
    }
    // VideoToolbox low-latency frame interpolation (macOS 26, Neural
    // Engine): phases 0.25/0.5/0.75 between prev and next.
    // Attempt chain (rejection of one tries the next, chain logged):
    //   SDR: native BGRA -> downscaled BGRA -> native NV12 -> downscaled NV12
    //   HDR: native P010 -> downscaled P010 -> downscaled BGRA (PQ)
    //        -> downscaled NV12 (PQ BT.2020, 8-bit)
    //        -> NV12 letterboxed into 1920x1080 canvas, then
    //           1280x720 canvas (process() rejected 1920x872
    //           -19740/-50; standard dims only, apparently)
    // e.g. 3840x1744 DV: x420 unsupported at native (seen 2026-12-26)
    // -> 1920x872 P010 -> 1920x872 BGRA. Downscaled generated phases
    // are Spatial-upscaled to output in draw, then post. The winning
    // attempt is cached per native dims|hdr so rejected configs are
    // not re-probed every pair. All attempts failing -> Blend (4K/
    // HDR) or Flow (SDR <=2560) fallback in draw, hard-fail latched.
    func computeVT(prev: VideoFrame, next: VideoFrame) -> [CVPixelBuffer]? {
        let t0 = Date()
        let w = prev.width, h = prev.height, hdr = prev.isHDR
        guard #available(macOS 26.0, *) else {
            vtFail("vt-os-\(w)x\(h)", "needs macOS 26", hard: true,
                   width: w, height: h, hdr: hdr)
            return nil
        }
        let p010 = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        let bgra = kCVPixelFormatType_32BGRA
        let nv12 = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        let (sw, sh) = Self.vtScaledSize(w, h)
        let downscaled = sw < w
        func attempt(_ aw: Int, _ ah: Int, _ format: OSType) -> VTAttempt {
            VTAttempt(width: aw, height: ah, format: format,
                      label: aw < w ? "\(aw)x\(ah) 1080p-input"
                                    : "\(aw)x\(ah) native-input",
                      contentWidth: aw, contentHeight: ah)
        }
        // NV12 content (<=1920 wide) letterboxed into a standard
        // canvas; generated frames are center-cropped back out.
        func paddedAttempt(_ canvasW: Int, _ canvasH: Int) -> VTAttempt? {
            var cw = sw, ch = sh
            if cw > canvasW || ch > canvasH {
                let scale = min(Double(canvasW) / Double(cw),
                                Double(canvasH) / Double(ch))
                cw = max(2, Int((Double(cw) * scale).rounded()) & ~1)
                ch = max(2, Int((Double(ch) * scale).rounded()) & ~1)
            }
            // Already exactly this canvas: plain attempt covers it.
            if cw == canvasW && ch == canvasH { return nil }
            return VTAttempt(
                width: canvasW, height: canvasH, format: nv12,
                label: "\(canvasW)x\(canvasH) canvas "
                    + "(\(cw)x\(ch) content)",
                contentWidth: cw, contentHeight: ch)
        }
        // Existing formats first; 420v (NV12) last -- it is the only
        // format VT actually accepts on macOS 26 (2026-12-26 log:
        // BGRA/P010 rejected, "has 420v"), so in practice the chain
        // walks to it once and the winner cache then goes straight
        // there. HDR NV12 is downscaled-only (<=1920 wide).
        var attempts: [VTAttempt] = []
        if hdr {
            attempts.append(attempt(w, h, p010))
            if downscaled { attempts.append(attempt(sw, sh, p010)) }
            attempts.append(attempt(sw, sh, bgra))
            attempts.append(attempt(sw, sh, nv12))
            if let a = paddedAttempt(1920, 1080) { attempts.append(a) }
            if let a = paddedAttempt(1280, 720) { attempts.append(a) }
        } else {
            attempts.append(attempt(w, h, bgra))
            if downscaled { attempts.append(attempt(sw, sh, bgra)) }
            attempts.append(attempt(w, h, nv12))
            if downscaled { attempts.append(attempt(sw, sh, nv12)) }
            if let a = paddedAttempt(1920, 1080) { attempts.append(a) }
            if let a = paddedAttempt(1280, 720) { attempts.append(a) }
        }
        // Cached winner first; the rest stay as chain if it regresses.
        let cacheKey = "\(w)x\(h)|\(hdr)"
        genLock.lock(); let cached = vtAttemptCache[cacheKey]; genLock.unlock()
        if let cached,
           let idx = attempts.firstIndex(where: {
               $0.width == cached.width && $0.height == cached.height
                   && $0.format == cached.format
                   && $0.contentWidth == cached.contentWidth
                   && $0.contentHeight == cached.contentHeight }) {
            let winner = attempts.remove(at: idx)
            attempts.insert(winner, at: 0)
        }
        var reasons: [String] = []
        for att in attempts {
            let (buffers, reason) = computeVTAttempt(prev: prev, next: next,
                                                     att: att)
            if let buffers {
                genLock.lock(); vtAttemptCache[cacheKey] = att; genLock.unlock()
                let ms = Date().timeIntervalSince(t0) * 1000
                genLock.lock()
                vtMsAvg = vtMsAvg == 0 ? ms : vtMsAvg + (ms - vtMsAvg) * 0.1
                genLock.unlock()
                if !reasons.isEmpty {
                    genLogOnce("vt-chain-\(cacheKey)-\(att.label)",
                               "RyuMetal VT: rejection chain ["
                               + reasons.joined(separator: " -> ")
                               + "] -> using \(att.label) "
                               + Player.fourCC(att.format))
                }
                let label = att.label
                DispatchQueue.main.async { [weak self] in
                    self?.vtFallbackReason = ""
                    self?.vtInputLabel = label
                }
                return buffers
            }
            reasons.append("\(att.label) \(Player.fourCC(att.format)): "
                           + (reason ?? "failed"))
        }
        genLock.lock(); vtAttemptCache.removeValue(forKey: cacheKey)
        genLock.unlock()
        vtFail("vt-chain-\(cacheKey)",
               "all attempts rejected [" + reasons.joined(separator: " -> ")
               + "]",
               hard: true, width: w, height: h, hdr: hdr)
        return nil
    }
    // One VT attempt at att dims/format. Returns (buffers, nil) or
    // (nil, reason); never latches hard-fail itself — the chain in
    // computeVT decides. Session is reused when dims/format match.
    @available(macOS 26.0, *)
    func computeVTAttempt(prev: VideoFrame, next: VideoFrame,
                          att: VTAttempt) -> ([CVPixelBuffer]?, String?) {
        let w = prev.width, h = prev.height, hdr = prev.isHDR
        let aw = att.width, ah = att.height, wanted = att.format
        let p010 = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        guard VTLowLatencyFrameInterpolationConfiguration.isSupported,
              let config = VTLowLatencyFrameInterpolationConfiguration(
                  frameWidth: aw, frameHeight: ah,
                  numberOfInterpolatedFrames: 3)
        else {
            return (nil, "config rejected \(aw)x\(ah)\(hdr ? " HDR" : "")")
        }
        guard config.supportedPixelFormats.contains(wanted) else {
            let supported = config.supportedPixelFormats
                .map { Player.fourCC($0) }.joined(separator: ",")
            return (nil, "\(Player.fourCC(wanted)) unsupported at "
                    + "\(aw)x\(ah) (has \(supported))")
        }
        // Session pool (2): one VT pair takes ~55ms > 41.7ms pair
        // interval, so a single serial session falls behind forever
        // and generated frames never reach the draw (no-gen).
        let processor: VTFrameProcessor
        var poolID = -1
        while true {
            genLock.lock()
            if let i = vtPool.firstIndex(where: {
                !$0.busy && $0.w == aw && $0.h == ah && $0.fmt == wanted }) {
                vtPool[i].busy = true; poolID = vtPool[i].id
                processor = vtPool[i].proc as! VTFrameProcessor
                genLock.unlock(); break
            }
            // Create if a slot is free counting in-flight creations,
            // or evict an idle wrong-dims session to make room --
            // never wait for a matching session nobody can create.
            var canCreate = vtPool.count + vtPoolCreating < 2
            if !canCreate,
               let i = vtPool.firstIndex(where: { !$0.busy }) {
                vtPool.remove(at: i)
                canCreate = true
            }
            if canCreate { vtPoolCreating += 1 }
            genLock.unlock()
            if canCreate {
                let proc = VTFrameProcessor()
                do { try proc.startSession(configuration: config) } catch {
                    genLock.lock(); vtPoolCreating -= 1; genLock.unlock()
                    vtPoolSem.signal() // wake a waiter to retry create
                    return (nil, "session failed \(aw)x\(ah): \(error)")
                }
                genLock.lock()
                vtPoolCreating -= 1
                vtPoolNextID += 1
                poolID = vtPoolNextID
                vtPool.append((id: poolID, proc: proc, w: aw, h: ah,
                               fmt: wanted, busy: true))
                vtSessionFormat = wanted
                genLock.unlock()
                processor = proc
                print("RyuMetal VT: low-latency interpolation session "
                      + "\(att.label) \(Player.fourCC(wanted))"
                      + "\(hdr ? " HDR" : "") phases 0.25/0.5/0.75")
                fflush(stdout)
                break
            }
            vtPoolSem.wait()
        }
        defer {
            genLock.lock()
            if let i = vtPool.firstIndex(where: { $0.id == poolID }) {
                vtPool[i].busy = false
            }
            genLock.unlock()
            vtPoolSem.signal()
        }
        func inputBuffer(_ f: VideoFrame) -> CVPixelBuffer? {
            if wanted == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
                let cw = att.contentWidth > 0 ? att.contentWidth : aw
                let ch = att.contentHeight > 0 ? att.contentHeight : ah
                // Exact-size NV12 limited passes through untouched.
                if cw == aw, ch == ah, cw == f.width, ch == f.height,
                   !f.fullRange, let pb = f.pixelBuffer,
                   CVPixelBufferGetPixelFormatType(pb) == wanted,
                   CVPixelBufferGetWidth(pb) == cw,
                   CVPixelBufferGetHeight(pb) == ch {
                    return pb
                }
                let cacheKey = "\(f.pts)|\(f.generation)|\(f.width)x\(f.height)"
                    + "|\(aw)x\(ah)|\(cw)x\(ch)|\(f.pixelFormat)"
                    + "|\(f.fullRange)|\(f.isHDR)|\(f.isHLG)"
                genLock.lock()
                let cached = vtInputCacheKey == cacheKey
                    ? vtInputCacheBuffer : nil
                genLock.unlock()
                if let cached {
                    genLock.lock(); vtPrepSource = "GPU"; genLock.unlock()
                    return cached
                }
                if let gpu = makeGPUNV12Buffer(f, canvasW: aw,
                                               canvasH: ah,
                                               contentW: cw,
                                               contentH: ch) {
                    genLock.lock()
                    vtPrepSource = "GPU"
                    vtInputCacheKey = cacheKey
                    vtInputCacheBuffer = gpu
                    genLock.unlock()
                    return gpu
                }
                genLock.lock(); vtPrepSource = "CPU"; genLock.unlock()
                guard let content = makeScaledNV12Buffer(f, tw: cw, th: ch)
                else { return nil }
                if cw == aw && ch == ah { return content }
                return embedNV12InCanvas(content, canvasW: aw,
                                         canvasH: ah, hdr: hdr,
                                         hlg: f.isHLG)
            }
            if wanted == p010 {
                // Exact-size zero-copy P010 passes through untouched.
                if aw == w, ah == h, let pb = f.pixelBuffer,
                   CVPixelBufferGetPixelFormatType(pb) == wanted,
                   CVPixelBufferGetWidth(pb) == w,
                   CVPixelBufferGetHeight(pb) == h {
                    return pb
                }
                return makeScaledP010Buffer(f, tw: aw, th: ah)
            }
            if aw == w, ah == h, !hdr {
                return makePixelBuffer(f, divisor: 1)
            }
            return makeScaledBGRABuffer(f, tw: aw, th: ah)
        }
        let prepT0 = Date()
        guard let prevPB = inputBuffer(prev), let nextPB = inputBuffer(next)
        else {
            return (nil, wanted == p010 ? "HDR source is not P010"
                                        : "input conversion failed \(Player.fourCC(wanted))")
        }
        let prepMs = Date().timeIntervalSince(prepT0) * 1000
        let phases: [Float] = [0.25, 0.5, 0.75]
        var destinations: [CVPixelBuffer] = []
        for _ in phases {
            guard let pb = makeVTBuffer(width: aw, height: ah, format: wanted,
                                        hdr: hdr, hlg: prev.isHLG)
            else { return (nil, "destination alloc failed \(aw)x\(ah)") }
            CVBufferPropagateAttachments(prevPB, pb)
            destinations.append(pb)
        }
        guard let prevFrame = VTFrameProcessorFrame(
            buffer: prevPB,
            presentationTimeStamp: CMTime(seconds: prev.pts,
                                          preferredTimescale: 600)),
              let nextFrame = VTFrameProcessorFrame(
            buffer: nextPB,
            presentationTimeStamp: CMTime(seconds: next.pts,
                                          preferredTimescale: 600))
        else { return (nil, "frame wrap rejected \(aw)x\(ah)") }
        let destFrames: [VTFrameProcessorFrame] =
            zip(destinations, phases).compactMap { pb, phase in
                VTFrameProcessorFrame(
                    buffer: pb,
                    presentationTimeStamp: CMTime(
                        seconds: prev.pts
                            + Double(phase) * (next.pts - prev.pts),
                        preferredTimescale: 600))
            }
        guard destFrames.count == phases.count else {
            return (nil, "destination frame wrap rejected \(aw)x\(ah)")
        }
        guard let parameters = VTLowLatencyFrameInterpolationParameters(
            sourceFrame: nextFrame, previousFrame: prevFrame,
            interpolationPhase: phases, destinationFrames: destFrames)
        else {
            return (nil, "parameters rejected \(aw)x\(ah)")
        }
        // process() is an AsyncSequence; drain it on this background
        // queue via a semaphore so pair-ahead ordering is preserved.
        let sem = DispatchSemaphore(value: 0)
        var processError: Error? = nil
        let processT0 = Date()
        Task {
            do {
                for try await _ in processor.process(parameters: parameters) {}
            } catch { processError = error }
            sem.signal()
        }
        if sem.wait(timeout: .now() + 2.0) == .timedOut {
            return (nil, "process timed out \(aw)x\(ah)")
        }
        if let processError {
            return (nil, "process failed \(aw)x\(ah): \(processError)")
        }
        let processMs = Date().timeIntervalSince(processT0) * 1000
        genLock.lock()
        vtPrepMsAvg = vtPrepMsAvg == 0 ? prepMs
            : vtPrepMsAvg + (prepMs - vtPrepMsAvg) * 0.1
        vtProcessMsAvg = vtProcessMsAvg == 0 ? processMs
            : vtProcessMsAvg + (processMs - vtProcessMsAvg) * 0.1
        genLock.unlock()
        // Padded canvas: crop generated phases back to content size.
        let cw = att.contentWidth > 0 ? att.contentWidth : aw
        let ch = att.contentHeight > 0 ? att.contentHeight : ah
        if cw != aw || ch != ah {
            var cropped: [CVPixelBuffer] = []
            for pb in destinations {
                guard let c = cropNV12FromCanvas(pb, contentW: cw,
                                                 contentH: ch, hdr: hdr,
                                                 hlg: prev.isHLG)
                else {
                    return (nil, "canvas crop failed \(aw)x\(ah)"
                            + "->\(cw)x\(ch)")
                }
                cropped.append(c)
            }
            return (cropped, nil)
        }
        return (destinations, nil)
    }
    // Optional RIFE CoreML: only if the user placed RIFE.mlpackage in
    // ~/Library/Application Support/RyuMetal or ~/.config/ryumetal.
    // Never downloads. IO is probed from the model description: first
    // two image inputs = prev/next, optional timestep input, first
    // image output = interpolated frame. Mismatch -> Flow fallback.
    func computeRIFE(prev: VideoFrame, next: VideoFrame) -> [CVPixelBuffer]? {
        if rifeModel == nil {
            if rifeModelChecked { return nil }
            rifeModelChecked = true
            guard let url = Self.rifeModelURL() else {
                genLogOnce("rife-missing", "RyuMetal RIFE: no model file, falling back to Flow")
                return nil
            }
            do {
                let compiled = try MLModel.compileModel(at: url)
                let config = MLModelConfiguration()
                config.computeUnits = .all // Neural Engine + GPU + CPU
                rifeModel = try MLModel(contentsOf: compiled, configuration: config)
                let desc = rifeModel!.modelDescription
                print("RyuMetal RIFE: loaded \(url.path) inputs=\(desc.inputDescriptionsByName.keys.sorted()) outputs=\(desc.outputDescriptionsByName.keys.sorted())")
                fflush(stdout)
            } catch {
                genLogOnce("rife-load", "RyuMetal RIFE: load failed \(error), falling back to Flow")
                return nil
            }
        }
        guard let model = rifeModel,
              let prevPB = makePixelBuffer(prev, divisor: 1),
              let nextPB = makePixelBuffer(next, divisor: 1) else { return nil }
        let desc = model.modelDescription
        let imageInputs = desc.inputDescriptionsByName
            .filter { $0.value.type == .image }.map { $0.key }.sorted()
        let imageOutputs = desc.outputDescriptionsByName
            .filter { $0.value.type == .image }.map { $0.key }.sorted()
        guard imageInputs.count >= 2, let outputName = imageOutputs.first else {
            genLogOnce("rife-io", "RyuMetal RIFE: need >=2 image inputs + image output, got in=\(imageInputs) out=\(imageOutputs), falling back to Flow")
            return nil
        }
        let timestepName = desc.inputDescriptionsByName.keys
            .first { $0.lowercased().contains("timestep") || $0.lowercased() == "t" }
        var results: [CVPixelBuffer] = []
        for phase in [0.25, 0.5, 0.75] {
            var features: [String: MLFeatureValue] = [
                imageInputs[0]: MLFeatureValue(pixelBuffer: prevPB),
                imageInputs[1]: MLFeatureValue(pixelBuffer: nextPB),
            ]
            if let timestepName {
                features[timestepName] = MLFeatureValue(double: phase)
            }
            do {
                let provider = try MLDictionaryFeatureProvider(dictionary: features)
                let out = try model.prediction(from: provider)
                guard let pb = out.featureValue(for: outputName)?.imageBufferValue,
                      CVPixelBufferGetWidth(pb) == prev.width,
                      CVPixelBufferGetHeight(pb) == prev.height else {
                    genLogOnce("rife-out", "RyuMetal RIFE: output size/format mismatch, falling back to Flow")
                    return nil
                }
                results.append(pb)
            } catch {
                genLogOnce("rife-predict", "RyuMetal RIFE: prediction failed \(error), falling back to Flow")
                return nil
            }
        }
        return results
    }
    // DORMANT (removed from Smooth cycle 2026-12-26, glitched):
    // MetalFX frame interpolator (macOS 26): encodes one generated
    // frame (midpoint) from chroma-applied cur/next input textures
    // into warpTexture, once per pair. Zero motion + constant depth
    // (video has neither; Vision flow is quarter-res rg32, format-
    // incompatible with rg16 motion without a conversion pass).
    // Returns false on any unavailability -> Flow warp fallback.
    func encodeMetalFXInterpolator(cmd: MTLCommandBuffer, curIn: MTLTexture,
                                   nextIn: MTLTexture, outW: Int, outH: Int,
                                   pair: (Double, Double), interval: Double) -> Bool {
        guard #available(macOS 26.0, *) else {
            genLogOnce("mfx-os", "RyuMetal MetalFX interp: needs macOS 26, falling back to Flow")
            return false
        }
        if metalFXEncodedPair != nil, metalFXEncodedPair! == pair,
           warpTexture != nil, warpTexture!.width == outW, warpTexture!.height == outH {
            return true // already encoded for this pair
        }
        guard MTLFXFrameInterpolatorDescriptor.supportsDevice(device),
              let depthTexture, let motionTexture else {
            genLogOnce("mfx-support", "RyuMetal MetalFX interp: unsupported device or no depth/motion, falling back to Flow")
            return false
        }
        // Interpolator needs a temporal scaler; reuse the renderer's
        // when Temporal is effective, else a dedicated one.
        let scalerObj: MTLFXTemporalScaler
        if effectiveScalerMode == .temporal, let temporalScaler {
            scalerObj = temporalScaler
        } else if let existing = metalFXTemporalScaler as? MTLFXTemporalScaler,
                  metalFXKey.hasPrefix("\(curIn.width)x\(curIn.height)->\(outW)x\(outH)") {
            scalerObj = existing
        } else {
            let tDesc = MTLFXTemporalScalerDescriptor()
            tDesc.inputWidth = curIn.width; tDesc.inputHeight = curIn.height
            tDesc.outputWidth = outW; tDesc.outputHeight = outH
            tDesc.colorTextureFormat = .bgra8Unorm
            tDesc.depthTextureFormat = .r32Float
            tDesc.motionTextureFormat = .rg16Float
            tDesc.outputTextureFormat = .bgra8Unorm
            guard let created = tDesc.makeTemporalScaler(device: device) else {
                genLogOnce("mfx-scaler", "RyuMetal MetalFX interp: temporal scaler creation failed, falling back to Flow")
                return false
            }
            metalFXTemporalScaler = created
            scalerObj = created
        }
        let key = "\(curIn.width)x\(curIn.height)->\(outW)x\(outH)"
        let interpolator: MTLFXFrameInterpolator
        if let existing = metalFXInterpolator as? MTLFXFrameInterpolator, metalFXKey == key {
            interpolator = existing
        } else {
            let desc = MTLFXFrameInterpolatorDescriptor()
            desc.scaler = scalerObj
            desc.inputWidth = curIn.width; desc.inputHeight = curIn.height
            desc.outputWidth = outW; desc.outputHeight = outH
            desc.colorTextureFormat = .bgra8Unorm
            desc.depthTextureFormat = .r32Float
            desc.motionTextureFormat = .rg16Float
            desc.outputTextureFormat = .bgra8Unorm
            guard let created = desc.makeFrameInterpolator(device: device) else {
                genLogOnce("mfx-create", "RyuMetal MetalFX interp: creation failed, falling back to Flow")
                return false
            }
            metalFXInterpolator = created
            metalFXKey = key
            interpolator = created
            print("RyuMetal MetalFX interp: created \(key)")
            fflush(stdout)
        }
        if warpTexture == nil || warpTexture!.width != outW || warpTexture!.height != outH {
            warpTexture = makeBGRAtexture(width: outW, height: outH)
        }
        guard let warpTexture else { return false }
        interpolator.colorTexture = nextIn
        interpolator.prevColorTexture = curIn
        interpolator.depthTexture = depthTexture
        interpolator.motionTexture = motionTexture
        interpolator.outputTexture = warpTexture
        interpolator.deltaTime = Float(interval)
        if #available(macOS 27.0, *) {
            interpolator.worldToViewMatrix = matrix_identity_float4x4
            interpolator.viewToClipMatrix = matrix_identity_float4x4
        }
        interpolator.nearPlane = 0.1
        interpolator.farPlane = 100
        interpolator.fieldOfView = 60
        interpolator.aspectRatio = Float(outW) / Float(max(1, outH))
        interpolator.jitterOffsetX = 0
        interpolator.jitterOffsetY = 0
        interpolator.shouldResetHistory = pairCut
        interpolator.encode(commandBuffer: cmd)
        metalFXEncodedPair = pair
        return true
    }
    func computeFlow(prev: VideoFrame, next: VideoFrame, pair: (Double, Double)) {
        let t0 = Date()
        var texture: MTLTexture?
        var cut = false
        if let prevPB = makePixelBuffer(prev, divisor: 4),
           let nextPB = makePixelBuffer(next, divisor: 4) {
            // Vision: flow vectors transform targeted image (prev) into handler image (next)
            let request = VNGenerateOpticalFlowRequest(targetedCVPixelBuffer: prevPB, options: [:])
            request.computationAccuracy = .low
            request.outputPixelFormat = kCVPixelFormatType_TwoComponent32Float
            let handler = VNImageRequestHandler(cvPixelBuffer: nextPB, options: [:])
            do {
                try handler.perform([request])
                if let obs = request.results?.first as? VNPixelBufferObservation {
                    let flowPB = obs.pixelBuffer
                    let fw = CVPixelBufferGetWidth(flowPB), fh = CVPixelBufferGetHeight(flowPB)
                    CVPixelBufferLockBaseAddress(flowPB, .readOnly)
                    if let base = CVPixelBufferGetBaseAddress(flowPB) {
                        let rowBytes = CVPixelBufferGetBytesPerRow(flowPB)
                        var data = Data(count: fw * fh * 8) // rg32Float
                        var magSum = 0.0; var magN = 0; var magLarge = 0
                        data.withUnsafeMutableBytes { raw in
                            let dst = raw.baseAddress!.assumingMemoryBound(to: Float.self)
                            for y in 0..<fh {
                                let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float.self)
                                memcpy(dst.advanced(by: y * fw * 2), row, fw * 8)
                                var x = 0
                                while x < fw {
                                    let m = Double(hypot(row[x*2], row[x*2+1]))
                                    magSum += m; magN += 1; if m > 12 { magLarge += 1 }; x += 8
                                }
                            }
                        }
                        // Quarter-res px. Mean alone missed cuts where most
                        // of the frame is static; large-vector fraction
                        // catches those. Fast pans stay under both bars.
                        if magN > 0 {
                            let mean = magSum / Double(magN)
                            if mean > 12 || (mean > 7 && Double(magLarge) / Double(magN) > 0.45) { cut = true }
                        }
                        let desc = MTLTextureDescriptor.texture2DDescriptor(
                            pixelFormat: .rg32Float, width: fw, height: fh, mipmapped: false)
                        desc.usage = [.shaderRead]
                        texture = device.makeTexture(descriptor: desc)
                        if let texture {
                            data.withUnsafeBytes { raw in
                                texture.replace(region: MTLRegionMake2D(0, 0, fw, fh),
                                                mipmapLevel: 0, withBytes: raw.baseAddress!,
                                                bytesPerRow: fw * 8)
                            }
                        }
                    }
                    CVPixelBufferUnlockBaseAddress(flowPB, .readOnly)
                }
            } catch {
                genLogOnce("flow-vision-fail",
                           "RyuMetal smooth: Vision flow failed \(error), blending")
            }
        }
        let ms = Date().timeIntervalSince(t0) * 1000
        flowLock.lock()
        flowCache[flowKey(pair)] = (texture: texture, cut: cut)
        flowComputingKeys.remove(flowKey(pair))
        // Oldest-PTS eviction, not removeAll (lookahead pairs).
        while flowCache.count > 16 {
            let oldest = flowCache.keys.min {
                (Double($0.split(separator: "-").first ?? "0") ?? 0)
                    < (Double($1.split(separator: "-").first ?? "0") ?? 0)
            }
            guard let oldest else { break }
            flowCache.removeValue(forKey: oldest)
        }
        flowTimes.append(ms)
        if flowTimes.count > 8 { flowTimes.removeFirst() }
        flowMsAvg = flowMsAvg == 0 ? ms : flowMsAvg + (ms - flowMsAvg) * 0.15
        let avg = flowMsAvg
        let sampleCount = flowTimes.count
        // Warn once per slow episode; re-arm only after the average
        // clearly recovers (<=30ms), so hovering at the threshold
        // cannot re-warn repeatedly.
        var warnSlow = false
        if avg <= 30 {
            flowSlowWarned = false
        } else if sampleCount >= 3, avg > 35, !flowSlowWarned {
            flowSlowWarned = true
            warnSlow = true
        }
        flowLock.unlock()
        // No per-pair timing log (was spamming Terminal ~24x/sec);
        // only the slow-episode warning below prints. Timing still
        // feeds flowMsAvg for stats/warn logic.
        // Flow is computed a pair ahead, so it only needs to beat the pair
        // rate (41.7ms at 24fps), not the 120Hz frame rate. Slow flow
        // warns ONCE and stays on Flow: no auto-drop to Blend, so the
        // mode never changes under the user and a toggle click always
        // cycles from the mode the button shows.
        if warnSlow {
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                // User already toggled away (or slow flow is only the
                // VT/RIFE fallback): drop the stale warning. Latch stays
                // set so this cannot re-fire every pair; the next toggle
                // into Flow re-arms it.
                guard self.isFlowMode else { return }
                print(String(format: "RyuMetal smooth: flow slow (avg %.1fms), staying on Flow", avg))
                fflush(stdout)
                self.onSmoothNotice?(String(format: "Smooth: Flow slow (avg %.0f ms), staying on Flow", avg))
            }
        }
    }
    @discardableResult
    func upload(_ vf: VideoFrame, into texture: inout MTLTexture?) -> Bool {
        guard vf.isComplete, vf.yPlane == nil, vf.uvPlane == nil,
              vf.pixelBuffer == nil else {
            texture = nil; return false
        }
        let format: MTLPixelFormat = vf.isHDR ? .rgba16Unorm : .bgra8Unorm
        if texture == nil || texture!.width != vf.width || texture!.height != vf.height
            || texture!.pixelFormat != format {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: format, width: vf.width, height: vf.height, mipmapped: false)
            desc.usage = [.shaderRead]
            texture = device.makeTexture(descriptor: desc)
        }
        guard let tex = texture else { return false }
        vf.bgra.withUnsafeBytes { raw in
            tex.replace(region: MTLRegionMake2D(0, 0, vf.width, vf.height),
                        mipmapLevel: 0, withBytes: raw.baseAddress!,
                        bytesPerRow: vf.width * (vf.isHDR ? 8 : 4))
        }
        return true
    }
    // Upload P010 planes as r16 (Y) + rg16 (UV) textures. Both planes
    // or neither: an incomplete frame must never reach the drawable.
    @discardableResult
    func uploadPlanar(_ vf: VideoFrame, y: inout MTLTexture?, uv: inout MTLTexture?) -> Bool {
        guard vf.planarHDR, let yData = vf.yPlane, let uvData = vf.uvPlane else {
            y = nil; uv = nil; return false
        }
        let uvW = (vf.width + 1) / 2, uvH = (vf.height + 1) / 2
        if y == nil || y!.width != vf.width || y!.height != vf.height || y!.pixelFormat != .r16Unorm {
            let d = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r16Unorm, width: vf.width, height: vf.height, mipmapped: false)
            d.usage = [.shaderRead]; y = device.makeTexture(descriptor: d)
        }
        var uvCreated = false
        if uv == nil || uv!.width != uvW || uv!.height != uvH || uv!.pixelFormat != .rg16Unorm {
            let d = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rg16Unorm, width: uvW, height: uvH, mipmapped: false)
            d.usage = [.shaderRead]; uv = device.makeTexture(descriptor: d)
            uvCreated = uv != nil
        }
        guard let yTex = y, let uvTex = uv else { y = nil; uv = nil; return false }
        if uvCreated {
            // Neutral chroma (512 << 6 = 32768 in P010 MSB packing), not
            // zero: a fresh/recreated UV texture must never tint red if
            // it is ever sampled before its first full upload. Seek
            // invalidation nils these textures, so post-seek reuse goes
            // through this creation path; same-size reuse in normal
            // playback is fully overwritten by the replace below.
            let neutral = [UInt16](repeating: 32768, count: uvW * uvH * 2)
            neutral.withUnsafeBytes { raw in
                uvTex.replace(region: MTLRegionMake2D(0, 0, uvW, uvH),
                              mipmapLevel: 0, withBytes: raw.baseAddress!,
                              bytesPerRow: uvW * 4)
            }
        }
        yData.withUnsafeBytes { raw in
            yTex.replace(region: MTLRegionMake2D(0, 0, vf.width, vf.height),
                         mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: vf.width * 2) }
        uvData.withUnsafeBytes { raw in
            uvTex.replace(region: MTLRegionMake2D(0, 0, uvW, uvH),
                          mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: uvW * 4) }
        return true
    }
    // Zero-copy plane/BGRA textures from a VT CVPixelBuffer. Created on
    // the render thread (draw); texture cache itself is thread-safe but
    // slot ownership is main-thread state. Cropped texture dimensions
    // (logical size <= coded buffer) handle right/bottom crop.
    func makeCVTexture(_ pb: CVPixelBuffer, plane: Int, format: MTLPixelFormat,
                       width: Int, height: Int) -> (CVMetalTexture, MTLTexture)? {
        guard let textureCache else { return nil }
        var cvTex: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            nil, textureCache, pb, nil, format, width, height, plane, &cvTex)
        guard status == kCVReturnSuccess, let cvTex,
              let tex = CVMetalTextureGetTexture(cvTex) else { return nil }
        return (cvTex, tex)
    }
    @discardableResult
    func uploadZeroCopy(_ vf: VideoFrame, next: Bool) -> Bool {
        guard let pb = vf.pixelBuffer, vf.isComplete else { return false }
        // No SDR conversion kernel -> cannot present YUV planes safely.
        if vf.planarSDR, sdrPlanarPipeline == nil { return zeroCopyFailed(vf, next: next) }
        let tenBit = vf.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            || vf.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        var refs: [CVMetalTexture] = []
        var yTex: MTLTexture?, uvTex: MTLTexture?, bgraTex: MTLTexture?
        if vf.pixelFormat == kCVPixelFormatType_32BGRA {
            guard let (ref, tex) = makeCVTexture(pb, plane: 0, format: .bgra8Unorm,
                                                 width: vf.width, height: vf.height)
            else { return zeroCopyFailed(vf, next: next) }
            refs = [ref]; bgraTex = tex
        } else {
            let yFmt: MTLPixelFormat = tenBit ? .r16Unorm : .r8Unorm
            let uvFmt: MTLPixelFormat = tenBit ? .rg16Unorm : .rg8Unorm
            guard let (yRef, y) = makeCVTexture(pb, plane: 0, format: yFmt,
                                                width: vf.width, height: vf.height),
                  let (uvRef, uv) = makeCVTexture(pb, plane: 1, format: uvFmt,
                                                  width: (vf.width + 1) / 2,
                                                  height: (vf.height + 1) / 2)
            else { return zeroCopyFailed(vf, next: next) }
            refs = [yRef, uvRef]; yTex = y; uvTex = uv
        }
        if next {
            nextCVTextures = refs
            nextYTexture = yTex; nextUVTexture = uvTex
            nextTexture = bgraTex ?? yTex
        } else {
            curCVTextures = refs
            yTexture = yTex; uvTexture = uvTex
            srcTexture = bgraTex ?? yTex
        }
        return true
    }
    // Texture creation failed (non-Metal IOSurface etc.): drop this
    // frame, disable zero-copy so queued/future frames use the copy
    // path, and let the seek-hold logic keep the last good frame up.
    func zeroCopyFailed(_ vf: VideoFrame, next: Bool) -> Bool {
        player?.disableZeroCopy(reason: "CVMetalTexture creation failed fmt=\(Player.fourCC(vf.pixelFormat))")
        if next { nextTexture = nil; nextYTexture = nil; nextUVTexture = nil; nextCVTextures = [] }
        else { srcTexture = nil; yTexture = nil; uvTexture = nil; curCVTextures = [] }
        return false
    }
    @discardableResult
    func uploadFrame(_ vf: VideoFrame, next: Bool) -> Bool {
        if vf.isZeroCopy { return uploadZeroCopy(vf, next: next) }
        if next { nextCVTextures = [] } else { curCVTextures = [] }
        if vf.planarHDR {
            if next {
                let ok = uploadPlanar(vf, y: &nextYTexture, uv: &nextUVTexture)
                nextTexture = ok ? nextYTexture : nil
                return ok
            }
            let ok = uploadPlanar(vf, y: &yTexture, uv: &uvTexture)
            srcTexture = ok ? yTexture : nil
            return ok
        }
        guard vf.isComplete else {
            if next { nextTexture = nil; nextYTexture = nil; nextUVTexture = nil }
            else { srcTexture = nil; yTexture = nil; uvTexture = nil }
            return false
        }
        if next {
            nextYTexture = nil; nextUVTexture = nil
            return upload(vf, into: &nextTexture)
        }
        yTexture = nil; uvTexture = nil
        return upload(vf, into: &srcTexture)
    }
    /// Drop every texture/cache that could show a pre-seek or partial
    /// frame: current/next planes (no next-frame reuse across a seek),
    /// tone-mapped intermediates, final-frame cache, flow pair.
    /// The last presented drawable is untouched and stays on screen
    /// while awaitingCompleteFrame holds new presents.
    func invalidateFrameStateForSeek() {
        curFrame = nil; nextFrameData = nil
        srcTexture = nil; yTexture = nil; uvTexture = nil
        nextTexture = nil; nextYTexture = nil; nextUVTexture = nil
        curCVTextures = []; nextCVTextures = []
        if let textureCache { CVMetalTextureCacheFlush(textureCache, 0) }
        hdrOutTexture = nil; hdrNextTexture = nil; interpTexture = nil
        upscaledCurTexture = nil; upscaledNextTexture = nil
        upscaledCurPTS = -1; upscaledNextPTS = -1; upscaledCacheKey = ""
        chromaCurTexture = nil; chromaNextTexture = nil
        chromaCurPTS = -1; chromaNextPTS = -1; warpTexture = nil
        rootPathActive = false
        tonemappedCurPTS = -1; tonemappedNextPTS = -1
        sdrConvertedCurPTS = -1; sdrConvertedNextPTS = -1
        cachedFrameTexture = nil; cachedFrameKey = nil
        cacheCandidateKey = nil; cacheCandidateCount = 0
        flowReadyPair = nil; flowTexture = nil; pairCut = false
        genLock.lock(); genCache.removeAll(); genEpoch += 1; genLock.unlock()
        clearVTSRCache(resetCounters: false)
        genUpscaledTextures = [nil, nil, nil]; genUpscaledKey = ""
        metalFXEncodedPair = nil
        flowLock.lock(); flowCache.removeAll(); flowLock.unlock()
        lastAlphaPair = nil; lastAlpha = -1
        adaptiveHighSince = nil; adaptiveLowSince = nil // seek hold time must not count as sustained GPU load/headroom
        governorHighAccum = 0; governorLowAccum = 0 // governor level kept, evidence restarts
        needsTemporalReset = true
        awaitingCompleteFrame = true
        forcePresentAfterSeek = true
    }
    // HDR uniforms incl. RPU dynamic peak/trim smoothing (once per PTS).
    func hdrUniformData(frame: VideoFrame?, updateSmoothing: Bool) -> Data {
        let dovi = frame?.dovi ?? DOVIParams()
        var targetPeak = Float(frame?.peakNits ?? 1000)
        if dovi.hasRPU, dovi.l1MaxPQ > 0 {
            let e = Double(dovi.l1MaxPQ)
            let m1 = 2610.0/16384.0, m2 = 2523.0/4096.0*128.0
            let c1 = 3424.0/4096.0, c2 = 2413.0/4096.0*32.0, c3 = 2392.0/4096.0*32.0
            let ep = pow(e, 1.0/m2)
            let lin = pow(max(ep - c1, 0) / max(c2 - c3*ep, 1e-6), 1.0/m1)
            targetPeak = Float(min(10000, max(100, lin * 10000)))
        }
        if updateSmoothing, let cf = frame, cf.pts != lastDOVIPTS {
            lastDOVIPTS = cf.pts
            let a: Float = 0.35
            smoothedPeak += (targetPeak - smoothedPeak) * a
            smoothedTrim.slope += (dovi.trimSlope - smoothedTrim.slope) * a
            smoothedTrim.offset += (dovi.trimOffset - smoothedTrim.offset) * a
            smoothedTrim.power += (dovi.trimPower - smoothedTrim.power) * a
        }
        var data = Data()
        func put<T>(_ v: T) { withUnsafeBytes(of: v) { data.append(contentsOf: $0) } }
        put(dovi.hasRPU ? smoothedPeak : Float(frame?.peakNits ?? 1000))
        put(Int32((frame?.isHLG ?? false) ? 1 : 0)); put(Int32(dovi.hasRPU ? 1 : 0)); put(dovi.reshapeEnabled)
        for v in [dovi.sourceMinPQ, dovi.sourceMaxPQ, dovi.targetMaxPQ, dovi.l1MaxPQ,
                  smoothedTrim.slope, smoothedTrim.offset, smoothedTrim.power, dovi.trimSaturation] { put(v) }
        for v in [dovi.numPivots[0], dovi.numPivots[1], dovi.numPivots[2], Int32(0)] { put(v) }
        for v in dovi.pivots { put(v) }
        for v in dovi.polyCoef { put(v) }
        // EDR output: linear values >1 (100 nits = 1.0), soft rolloff
        // at the screen headroom cap. Inactive = SDR tone-map as before.
        put(Int32(edrActive ? 1 : 0)); put(edrHeadroom)
        put(dovi.trimChroma); put(Float(0))
        return data
    }
    func encodeHDRPlanar(_ cmd: MTLCommandBuffer, y: MTLTexture, uv: MTLTexture,
                         out: MTLTexture, frame: VideoFrame?, updateSmoothing: Bool) {
        guard let hdrPlanarPipeline, let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(hdrPlanarPipeline)
        enc.setTexture(y, index: 0); enc.setTexture(uv, index: 1); enc.setTexture(out, index: 2)
        let uniforms = hdrUniformData(frame: frame, updateSmoothing: updateSmoothing)
        uniforms.withUnsafeBytes { raw in enc.setBytes(raw.baseAddress!, length: uniforms.count, index: 0) }
        enc.dispatchThreads(MTLSize(width: y.width, height: y.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
    }
    func makeHDRPipeline() {
        // HDR10 (PQ) / HLG -> BT.709 primaries for display. Two output
        // modes (HDRUniforms.edrMode): 0 = SDR-range gamma (bgra8
        // drawable, original behaviour), 1 = EDR linear (rgba16Float
        // extendedLinearSRGB drawable, 100 nits diffuse white = 1.0,
        // highlights >1 up to the screen headroom cap).
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        struct HDRUniforms {
            float peakNits; int isHLG; int hasRPU; int reshapeEnabled;
            float sourceMinPQ; float sourceMaxPQ; float targetMaxPQ; float l1MaxPQ;
            float trimSlope; float trimOffset; float trimPower; float trimSaturation;
            int numPivots0; int numPivots1; int numPivots2; int pad;
            float pivots[27];
            float polyCoef[72];
            int edrMode; float edrHeadroom; float trimChroma; float pad3;
        };
        static float reshapeChannel(float x, int ch, constant HDRUniforms &u) {
            int np = ch == 0 ? u.numPivots0 : (ch == 1 ? u.numPivots1 : u.numPivots2);
            if (np < 2) return x;
            float lo = u.pivots[ch*9];
            float hi = u.pivots[ch*9 + np - 1];
            float v = clamp(x, lo, hi);
            int piece = 0;
            for (int i = 0; i < np - 1 && i < 8; i++) {
                if (v >= u.pivots[ch*9+i]) piece = i;
            }
            int base = (ch*8 + piece) * 3;
            float y = u.polyCoef[base] + u.polyCoef[base+1]*v + u.polyCoef[base+2]*v*v;
            return saturate(y);
        }
        static float pqEOTF(float e) {
            float m1 = 2610.0/16384.0, m2 = 2523.0/4096.0*128.0;
            float c1 = 3424.0/4096.0, c2 = 2413.0/4096.0*32.0, c3 = 2392.0/4096.0*32.0;
            float ep = pow(max(e, 0.0), 1.0/m2);
            return pow(max(ep - c1, 0.0) / max(c2 - c3*ep, 1e-6), 1.0/m1); // 0..1 = 0..10000 nits
        }
        static float hlgEOTF(float e) {
            float a = 0.17883277, b = 0.28466892, c = 0.55991073;
            return e <= 0.5 ? e*e/3.0 : (exp((e-c)/a) + b) / 12.0; // scene linear, 1.0 = 1000 nits nominal
        }
        static float pqEncode(float nits) {
            float m1 = 2610.0/16384.0, m2 = 2523.0/4096.0*128.0;
            float c1 = 3424.0/4096.0, c2 = 2413.0/4096.0*32.0, c3 = 2392.0/4096.0*32.0;
            float y = pow(max(nits, 0.0) / 10000.0, m1);
            return pow((c1 + c2*y) / (1.0 + c3*y), m2);
        }
        // Restrained DV trim on display-normalized linear (1 = target
        // max), in normalized PQ domain: pq = PQ(disp*target)/PQ(target).
        // Influence clamps (trims are authored for one target display;
        // ours differs, and extreme test trims must not crush/lift the
        // whole scene): slope/power deviations halved, clamped to
        // [0.9, 1.1]; offset scaled 0.1 in PQ units (max +-0.05, so
        // trim_offset -0.5 darkens 10 nits to ~7, not to black;
        // +0.5 lifts it to ~14). Chroma+saturation (ST 2094-10 eq. 9
        // direction) as a luma-relative factor, clamped [0.75, 1.25].
        static float3 applyTrim(float3 disp, float targetNits,
                                constant HDRUniforms &u) {
            float pqT = pqEncode(targetNits);
            float3 pq = float3(pqEncode(disp.r * targetNits),
                               pqEncode(disp.g * targetNits),
                               pqEncode(disp.b * targetNits)) / pqT;
            float slope = clamp(1.0 + (u.trimSlope - 1.0) * 0.5, 0.9, 1.1);
            float offset = clamp(u.trimOffset, -0.5, 0.5) * 0.1;
            float power = clamp(1.0 + (u.trimPower - 1.0) * 0.5, 0.9, 1.1);
            pq = pow(saturate(pq * slope + offset), float3(power));
            float3 out = float3(pqEOTF(pq.r * pqT), pqEOTF(pq.g * pqT),
                                pqEOTF(pq.b * pqT)) * 10000.0 / targetNits;
            float sat = clamp(1.0 + 0.5 * (clamp(u.trimChroma, -0.5, 0.5)
                                           + clamp(u.trimSaturation, -0.5, 0.5)),
                              0.75, 1.25);
            float luma = dot(out, float3(0.2627, 0.6780, 0.0593));
            return max(mix(float3(luma), out, sat), float3(0.0));
        }
        // Float throughout: PQ EOTF, nits, gamut and RPU trims (half
        // would crush highlight steps, and EDR output exceeds 1.0).
        static float3 tonemapRGB(float3 e, constant HDRUniforms &u) {
            // e = BT.2020 PQ/HLG encoded RGB
            if (u.reshapeEnabled != 0) {
                e = float3(reshapeChannel(e.r, 0, u),
                           reshapeChannel(e.g, 1, u),
                           reshapeChannel(e.b, 2, u));
            }
            float3 lin;
            if (u.isHLG != 0) {
                lin = float3(hlgEOTF(e.r), hlgEOTF(e.g), hlgEOTF(e.b)) * 1000.0;
            } else {
                lin = float3(pqEOTF(e.r), pqEOTF(e.g), pqEOTF(e.b)) * 10000.0; // nits
            }
            // BT.2020 -> BT.709 gamut (linear)
            float3 rgb709 = float3(
                dot(lin, float3( 1.6605, -0.5876, -0.0728)),
                dot(lin, float3(-0.1246,  1.1329, -0.0083)),
                dot(lin, float3(-0.0182, -0.1006,  1.1187)));
            rgb709 = max(rgb709, float3(0.0));
            // Base tone map first, trim second. ST 2094-10 eq. (8)
            // applies slope/offset/power to the value ALREADY mapped
            // to the target display, normalized by target max:
            //   F = clamp((E/y3)*g + o, 0, 1)^P * y3
            // The old code applied trims to rgb/peak (source-linear,
            // most pixels < 0.1), so a -0.5 offset saturated nearly
            // everything to black. libplacebo restrains further: it
            // ignores L2/L8 SOP entirely and tone-maps from L1.
            // We keep a restrained trim (below) in normalized PQ
            // domain, where offset is perceptually uniform.
            float peak = max(u.peakNits, 100.0);
            float3 disp;        // display-normalized linear, 1 = target max
            float targetNits;
            if (u.edrMode != 0) {
                // EDR linear: diffuse white 100 nits = 1.0, highlights
                // keep their real luminance ratio. Soft knee only near
                // the screen headroom cap so speculars roll off instead
                // of clipping at the compositor.
                float3 lin = rgb709 / 100.0;
                float cap = max(u.edrHeadroom, 1.0);
                float knee = cap * 0.75;
                float3 over = cap - (cap - knee) * (cap - knee)
                            / max(lin - knee + (cap - knee), 1e-4);
                disp = select(lin, over, lin > knee) / cap;
                targetNits = cap * 100.0;
            } else {
                float3 x = rgb709 / peak;             // 0..1 at mastering peak
                float knee = 0.75;
                float3 over = 1.0 - (1.0-knee)*(1.0-knee) / max(x - knee + (1.0-knee), 1e-4);
                float3 y = select(x, over, x > knee);
                // Reinhard fallback blend for very bright peaks keeps highlights
                disp = mix(y, x / (x + 0.25), 0.25);
                targetNits = 100.0;
            }
            if (u.hasRPU != 0) {
                disp = applyTrim(disp, targetNits, u);
            }
            if (u.edrMode != 0) {
                return disp * max(u.edrHeadroom, 1.0);
            }
            // BT.709 OETF (approx gamma)
            return pow(saturate(disp), float3(1.0/2.2));
        }
        kernel void tonemap(texture2d<float, access::read> inTex [[texture(0)]],
                            texture2d<float, access::write> outTex [[texture(1)]],
                            constant HDRUniforms &u [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
            if (gid.x >= inTex.get_width() || gid.y >= inTex.get_height()) return;
            outTex.write(float4(tonemapRGB(inTex.read(gid).rgb, u), 1.0), gid);
        }
        // P010 planar: Y r16 + UV rg16 (10-bit in MSB of 16-bit, limited
        // range, BT.2020) -> RGB2020 -> same tone map. One pass, no swscale.
        kernel void tonemapPlanar(texture2d<float, access::read> yTex [[texture(0)]],
                                  texture2d<float, access::read> uvTex [[texture(1)]],
                                  texture2d<float, access::write> outTex [[texture(2)]],
                                  constant HDRUniforms &u [[buffer(0)]],
                                  uint2 gid [[thread_position_in_grid]]) {
            if (gid.x >= yTex.get_width() || gid.y >= yTex.get_height()) return;
            half y = half((yTex.read(gid).r * 1023.0 - 64.0) / 876.0);
            // bilinear UV (half res); positions float, colour half
            float2 uvPos = (float2(gid) + 0.5) * 0.5 - 0.5;
            float2 uvMax = float2(uvTex.get_width() - 1, uvTex.get_height() - 1);
            uvPos = clamp(uvPos, float2(0.0), uvMax);
            uint2 p0 = uint2(uvPos);
            uint2 p1 = min(p0 + 1, uint2(uvMax));
            float2 f = uvPos - float2(p0);
            half2 cbcr = mix(mix(half2(uvTex.read(uint2(p0.x,p0.y)).rg), half2(uvTex.read(uint2(p1.x,p0.y)).rg), half(f.x)),
                             mix(half2(uvTex.read(uint2(p0.x,p1.y)).rg), half2(uvTex.read(uint2(p1.x,p1.y)).rg), half(f.x)), half(f.y));
            cbcr = (cbcr * 1023.0h - 512.0h) / 896.0h;
            half3 e = half3(y + 1.4746h * cbcr.y,
                            y - 0.16455h * cbcr.x - 0.57135h * cbcr.y,
                            y + 1.8814h * cbcr.x);
            outTex.write(float4(tonemapRGB(float3(saturate(e)), u), 1.0), gid);
        }

        // ---- Fused tone-map + post (HDR + scaler bypass) ----
        // One pass P010/RGBA16 -> drawable: no intermediate 4K BGRA
        // write+read, no separate post dispatch. Neighbour average is
        // taken in encoded YUV/RGB domain (YUV->RGB is linear, so the
        // average converts exactly) and tone-mapped once, instead of
        // tone-mapping 5 taps: deband/sharpen then operate on
        // tone-mapped centre vs tone-mapped average, as before.
        struct FusedUniforms { int2 offset; int2 outSize;
            float sharpenAmt; float debandAmt; float sigmoidAmt; float grainAmt;
            float ditherAmt; float seed; float alpha; float pad0; float pad1; float pad2; };
        // fu.pad0 = EDR linear input flag (values may exceed 1.0).
        // fu.pad1 = motion-blur alpha (prev-frame weight, 0 = off);
        // prev blurred frame is bound at texture(5) on all fused
        // kernels, sampled bilinear from half-res accumulation.
        static float3 samplePrevBlur(texture2d<float, access::read> tex, float2 pos) {
            float2 maxPos = float2(tex.get_width() - 1, tex.get_height() - 1);
            pos = clamp(pos, float2(0.0), maxPos);
            uint2 p0 = uint2(pos);
            uint2 p1 = min(p0 + 1, uint2(maxPos));
            float2 f = pos - float2(p0);
            return mix(mix(tex.read(uint2(p0.x,p0.y)).rgb,
                           tex.read(uint2(p1.x,p0.y)).rgb, f.x),
                       mix(tex.read(uint2(p0.x,p1.y)).rgb,
                           tex.read(uint2(p1.x,p1.y)).rgb, f.x), f.y);
        }
        static float3 applyPost(float3 rgb, float3 avg, uint2 gid,
                                texture2d<float, access::read> prevTex,
                                constant FusedUniforms &u) {
            bool edr = u.pad0 > 0.5;
            if (u.debandAmt > 0.001 || u.sharpenAmt > 0.001) {
                // Edge thresholds were tuned in gamma domain; in EDR
                // linear, judge edges on sqrt (approx gamma) so the
                // same thresholds mean the same perceptual step.
                float edge = edr
                    ? length(sqrt(max(rgb, 0.0)) - sqrt(max(avg, 0.0)))
                    : length(rgb - avg);
                float3 debanded = u.debandAmt > 0.001
                    ? mix(rgb, mix(avg, rgb, smoothstep(0.0, 0.03, edge)), u.debandAmt)
                    : rgb;
                float sharpAmt = u.sharpenAmt * (1.0 - smoothstep(0.05, 0.25, edge));
                rgb = debanded + (debanded - avg) * sharpAmt;
            }
            if (u.sigmoidAmt > 0.001) {
                // Sigmoid is a [0,1] curve; above 1.0 (EDR highlights)
                // it would fold back down, so fade it out there.
                float3 c = clamp(rgb, 0.0, 1.0);
                float3 sig = c * c * (3.0 - 2.0 * c);
                float3 amt = u.sigmoidAmt * (1.0 - smoothstep(0.9, 1.1, rgb));
                rgb = mix(rgb, sig, amt);
            }
            float3 out = rgb;
            // Dither hides 8-bit banding; rgba16Float EDR needs none.
            if (!edr && u.ditherAmt > 0.001) {
                uint h = gid.x * 374761393u + gid.y * 668265263u;
                h = (h ^ (h >> 13)) * 1274126177u;
                out += (float(h >> 8) * (1.0 / 16777216.0) - 0.5) / 255.0 * u.ditherAmt;
            }
            if (u.grainAmt > 0.0001) {
                uint h = gid.x * 374761393u + gid.y * 668265263u
                       + uint(u.seed) * 2246822519u;
                h = (h ^ (h >> 13)) * 1274126177u;
                // Grain amplitude was tuned in gamma domain; in EDR
                // linear scale by ~d(lin)/d(gamma) so shadows don't
                // sparkle and highlights keep visible grain.
                float gScale = edr
                    ? clamp(2.0 * sqrt(max(dot(out, float3(0.2126, 0.7152, 0.0722)), 0.0)), 0.15, 2.0)
                    : 1.0;
                out += (float(h >> 8) * (1.0 / 16777216.0) - 0.5) * 2.0 * u.grainAmt * gScale;
            }
            // Motion blur fused into tone-map+post (see post kernel).
            if (u.pad1 > 0.001) {
                float2 hp = (float2(gid) + 0.5)
                    * float2(prevTex.get_width(), prevTex.get_height())
                    / float2(max(u.outSize, int2(1))) - 0.5;
                out = mix(out, samplePrevBlur(prevTex, hp), u.pad1);
            }
            return out;
        }
        static half3 samplePlanarEncoded(texture2d<float, access::read> yTex,
                                         texture2d<float, access::read> uvTex,
                                         float2 pos) {
            float2 maxPos = float2(yTex.get_width() - 1, yTex.get_height() - 1);
            pos = clamp(pos, float2(0.0), maxPos);
            half y = half((yTex.read(uint2(round(pos))).r * 1023.0 - 64.0) / 876.0);
            float2 uvPos = clamp((pos + 0.5) * 0.5 - 0.5, float2(0.0),
                                 float2(uvTex.get_width() - 1, uvTex.get_height() - 1));
            uint2 p0 = uint2(uvPos);
            uint2 p1 = min(p0 + 1, uint2(uvTex.get_width() - 1, uvTex.get_height() - 1));
            float2 f = uvPos - float2(p0);
            half2 cbcr = mix(mix(half2(uvTex.read(uint2(p0.x,p0.y)).rg), half2(uvTex.read(uint2(p1.x,p0.y)).rg), half(f.x)),
                             mix(half2(uvTex.read(uint2(p0.x,p1.y)).rg), half2(uvTex.read(uint2(p1.x,p1.y)).rg), half(f.x)), half(f.y));
            cbcr = (cbcr * 1023.0h - 512.0h) / 896.0h;
            return saturate(half3(y + 1.4746h * cbcr.y,
                                  y - 0.16455h * cbcr.x - 0.57135h * cbcr.y,
                                  y + 1.8814h * cbcr.x));
        }
        static half3 planarNeighbourAvg(texture2d<float, access::read> yTex,
                                        texture2d<float, access::read> uvTex,
                                        float2 pos, float2 step) {
            return (samplePlanarEncoded(yTex, uvTex, pos + float2(step.x, 0.0)) +
                    samplePlanarEncoded(yTex, uvTex, pos - float2(step.x, 0.0)) +
                    samplePlanarEncoded(yTex, uvTex, pos + float2(0.0, step.y)) +
                    samplePlanarEncoded(yTex, uvTex, pos - float2(0.0, step.y))) * 0.25h;
        }
        kernel void tonemapPlanarPost(texture2d<float, access::read> yTex [[texture(0)]],
                                      texture2d<float, access::read> uvTex [[texture(1)]],
                                      texture2d<float, access::write> outTex [[texture(2)]],
                                      texture2d<float, access::read> prevTex [[texture(5)]],
                                      constant HDRUniforms &u [[buffer(0)]],
                                      constant FusedUniforms &fu [[buffer(1)]],
                                      uint2 gid [[thread_position_in_grid]]) {
            if (int(gid.x) >= fu.outSize.x || int(gid.y) >= fu.outSize.y) return;
            float2 scale = float2(yTex.get_width(), yTex.get_height())
                         / float2(max(fu.outSize, int2(1)));
            float2 pos = (float2(gid) + 0.5) * scale - 0.5;
            float3 centre = tonemapRGB(float3(samplePlanarEncoded(yTex, uvTex, pos)), u);
            float3 avg = centre;
            if (fu.debandAmt > 0.001 || fu.sharpenAmt > 0.001)
                avg = tonemapRGB(float3(planarNeighbourAvg(yTex, uvTex, pos, scale)), u);
            uint2 dst = uint2(int2(gid) + fu.offset);
            if (dst.x < outTex.get_width() && dst.y < outTex.get_height())
                outTex.write(float4(applyPost(centre, avg, gid, prevTex, fu), 1.0), dst);
        }
        kernel void tonemapPlanarBlendPost(texture2d<float, access::read> y0 [[texture(0)]],
                                           texture2d<float, access::read> uv0 [[texture(1)]],
                                           texture2d<float, access::read> y1 [[texture(2)]],
                                           texture2d<float, access::read> uv1 [[texture(3)]],
                                           texture2d<float, access::write> outTex [[texture(4)]],
                                           texture2d<float, access::read> prevTex [[texture(5)]],
                                           constant HDRUniforms &u [[buffer(0)]],
                                           constant FusedUniforms &fu [[buffer(1)]],
                                           uint2 gid [[thread_position_in_grid]]) {
            if (int(gid.x) >= fu.outSize.x || int(gid.y) >= fu.outSize.y) return;
            float2 scale = float2(y0.get_width(), y0.get_height())
                         / float2(max(fu.outSize, int2(1)));
            float2 pos = (float2(gid) + 0.5) * scale - 0.5;
            // Blend in encoded domain, tone-map once (was: tone-map both
            // frames to BGRA, interp pass, then post pass).
            half3 enc = mix(samplePlanarEncoded(y0, uv0, pos),
                            samplePlanarEncoded(y1, uv1, pos), half(fu.alpha));
            float3 centre = tonemapRGB(float3(enc), u);
            float3 avg = centre;
            if (fu.debandAmt > 0.001 || fu.sharpenAmt > 0.001) {
                half3 encAvg = mix(planarNeighbourAvg(y0, uv0, pos, scale),
                                   planarNeighbourAvg(y1, uv1, pos, scale), half(fu.alpha));
                avg = tonemapRGB(float3(encAvg), u);
            }
            uint2 dst = uint2(int2(gid) + fu.offset);
            if (dst.x < outTex.get_width() && dst.y < outTex.get_height())
                outTex.write(float4(applyPost(centre, avg, gid, prevTex, fu), 1.0), dst);
        }
        kernel void tonemapPost(texture2d<float, access::read> inTex [[texture(0)]],
                                texture2d<float, access::write> outTex [[texture(1)]],
                                texture2d<float, access::read> prevTex [[texture(5)]],
                                constant HDRUniforms &u [[buffer(0)]],
                                constant FusedUniforms &fu [[buffer(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
            if (int(gid.x) >= fu.outSize.x || int(gid.y) >= fu.outSize.y) return;
            float2 scale = float2(inTex.get_width(), inTex.get_height())
                         / float2(max(fu.outSize, int2(1)));
            float2 pos = (float2(gid) + 0.5) * scale - 0.5;
            float2 maxPos = float2(inTex.get_width() - 1, inTex.get_height() - 1);
            float3 centre = tonemapRGB(inTex.read(uint2(clamp(round(pos), float2(0.0), maxPos))).rgb, u);
            float3 avg = centre;
            if (fu.debandAmt > 0.001 || fu.sharpenAmt > 0.001) {
                half3 encAvg = (half3(inTex.read(uint2(clamp(round(pos + float2(scale.x,0.0)), float2(0.0), maxPos))).rgb) +
                                half3(inTex.read(uint2(clamp(round(pos - float2(scale.x,0.0)), float2(0.0), maxPos))).rgb) +
                                half3(inTex.read(uint2(clamp(round(pos + float2(0.0,scale.y)), float2(0.0), maxPos))).rgb) +
                                half3(inTex.read(uint2(clamp(round(pos - float2(0.0,scale.y)), float2(0.0), maxPos))).rgb)) * 0.25h;
                avg = tonemapRGB(float3(encAvg), u);
            }
            uint2 dst = uint2(int2(gid) + fu.offset);
            if (dst.x < outTex.get_width() && dst.y < outTex.get_height())
                outTex.write(float4(applyPost(centre, avg, gid, prevTex, fu), 1.0), dst);
        }
        """
        if let lib = try? device.makeLibrary(source: src, options: nil) {
            if let fn = lib.makeFunction(name: "tonemap") {
                hdrPipeline = try? device.makeComputePipelineState(function: fn)
            }
            if let fn = lib.makeFunction(name: "tonemapPlanar") {
                hdrPlanarPipeline = try? device.makeComputePipelineState(function: fn)
            }
            if let fn = lib.makeFunction(name: "tonemapPlanarPost") {
                hdrPlanarPostPipeline = try? device.makeComputePipelineState(function: fn)
            }
            if let fn = lib.makeFunction(name: "tonemapPlanarBlendPost") {
                hdrPlanarBlendPostPipeline = try? device.makeComputePipelineState(function: fn)
            }
            if let fn = lib.makeFunction(name: "tonemapPost") {
                hdrPostPipeline = try? device.makeComputePipelineState(function: fn)
            }
        }
    }
    // Zero-copy SDR planar (NV12 8-bit / P010 10-bit) -> BGRA8.
    // texture2d<float> reads unorm normalized, so one kernel serves
    // r8/rg8 and r16/rg16; uniforms carry code scale/range/matrix.
    func makeSDRPlanarPipeline() {
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        struct SDRUniforms { float codeMax; float yOffset; float yScale;
            float cbcrOffset; float cbcrScale;
            float rCr; float gCb; float gCr; float bCb; };
        kernel void planarSDRToBGRA(texture2d<float, access::read> yTex [[texture(0)]],
                                    texture2d<float, access::read> uvTex [[texture(1)]],
                                    texture2d<float, access::write> outTex [[texture(2)]],
                                    constant SDRUniforms &u [[buffer(0)]],
                                    uint2 gid [[thread_position_in_grid]]) {
            if (gid.x >= yTex.get_width() || gid.y >= yTex.get_height()) return;
            half y = half((yTex.read(gid).r * u.codeMax - u.yOffset) * u.yScale);
            float2 uvPos = clamp((float2(gid) + 0.5) * 0.5 - 0.5, float2(0.0),
                                 float2(uvTex.get_width() - 1, uvTex.get_height() - 1));
            uint2 p0 = uint2(uvPos);
            uint2 p1 = min(p0 + 1, uint2(uvTex.get_width() - 1, uvTex.get_height() - 1));
            float2 f = uvPos - float2(p0);
            half2 cbcr = mix(mix(half2(uvTex.read(uint2(p0.x,p0.y)).rg), half2(uvTex.read(uint2(p1.x,p0.y)).rg), half(f.x)),
                             mix(half2(uvTex.read(uint2(p0.x,p1.y)).rg), half2(uvTex.read(uint2(p1.x,p1.y)).rg), half(f.x)), half(f.y));
            cbcr = (cbcr * half(u.codeMax) - half(u.cbcrOffset)) * half(u.cbcrScale);
            half3 rgb = half3(y + half(u.rCr) * cbcr.y,
                              y + half(u.gCb) * cbcr.x + half(u.gCr) * cbcr.y,
                              y + half(u.bCb) * cbcr.x);
            outTex.write(float4(half4(saturate(rgb), 1.0h)), gid);
        }
        """
        if let lib = try? device.makeLibrary(source: src, options: nil),
           let fn = lib.makeFunction(name: "planarSDRToBGRA") {
            sdrPlanarPipeline = try? device.makeComputePipelineState(function: fn)
        }
    }
    func encodeSDRPlanar(_ cmd: MTLCommandBuffer, y: MTLTexture, uv: MTLTexture,
                         out: MTLTexture, frame: VideoFrame) {
        guard let sdrPlanarPipeline, let enc = cmd.makeComputeCommandEncoder() else { return }
        let tenBit = frame.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            || frame.pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        struct SDRUniforms { var codeMax: Float; var yOffset: Float; var yScale: Float
                             var cbcrOffset: Float; var cbcrScale: Float
                             var rCr: Float; var gCb: Float; var gCr: Float; var bCb: Float }
        let codeMax: Float = tenBit ? 1023 : 255
        var u = SDRUniforms(codeMax: codeMax, yOffset: 0, yScale: 0,
                            cbcrOffset: 0, cbcrScale: 0,
                            rCr: 0, gCb: 0, gCr: 0, bCb: 0)
        if frame.fullRange {
            u.yOffset = 0; u.yScale = 1 / codeMax
            u.cbcrOffset = tenBit ? 512 : 128; u.cbcrScale = 1 / codeMax
        } else {
            u.yOffset = tenBit ? 64 : 16
            u.yScale = 1 / (tenBit ? 876 : 219)
            u.cbcrOffset = tenBit ? 512 : 128
            u.cbcrScale = 1 / (tenBit ? 896 : 224)
        }
        switch frame.colorMatrix {
        case 2: u.rCr = 1.4746; u.gCb = -0.16455; u.gCr = -0.57135; u.bCb = 1.8814 // BT.2020
        case 0: u.rCr = 1.402; u.gCb = -0.344136; u.gCr = -0.714136; u.bCb = 1.772 // BT.601
        default: u.rCr = 1.5748; u.gCb = -0.187324; u.gCr = -0.468124; u.bCb = 1.8556 // BT.709
        }
        enc.setComputePipelineState(sdrPlanarPipeline)
        enc.setTexture(y, index: 0); enc.setTexture(uv, index: 1); enc.setTexture(out, index: 2)
        enc.setBytes(&u, length: MemoryLayout<SDRUniforms>.size, index: 0)
        enc.dispatchThreads(MTLSize(width: y.width, height: y.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
    }

    // MARK: Motion blur (fused into post / fused tone-map)
    // The mix with the half-res previous blurred frame happens
    // inside the post kernel (SDR/root) and applyPost (fused HDR),
    // eliminating the old separate full-res drawable read+write
    // pass every vsync. What remains separate is the accumulation
    // update: quarter threads, reads the just-written drawable
    // (L2-hot) 2x2 per texel, writes half-res average; the mix
    // bilinear-upsamples it. Quarter-res accum was tried
    // 2026-12-26 (blurAccum 1.45->0.60ms) but Ryu's eye clearly
    // saw worse anime quality, so half-res is the floor. prepare
    // decides reset/alpha and allocates ping-pong slots before the
    // post encode; encodeAccumUpdate runs after it and swaps slots.
    struct MotionBlurState {
        var prev: MTLTexture
        var accum: MTLTexture
        var alpha: Float
    }
    func makeFinalEffectsPipeline() {
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        struct Uniforms { int4 rect; };
        kernel void accumUpdate(texture2d<float, access::read> tex [[texture(0)]],
                                texture2d<float, access::write> accumTex [[texture(1)]],
                                constant Uniforms &u [[buffer(0)]],
                                uint2 gid [[thread_position_in_grid]]) {
            if (gid.x >= accumTex.get_width() || gid.y >= accumTex.get_height()) return;
            int2 base = u.rect.xy + int2(gid) * 2;
            float3 sum = float3(0.0);
            float count = 0.0;
            for (int dy = 0; dy < 2; dy++) {
                for (int dx = 0; dx < 2; dx++) {
                    int2 g = base + int2(dx, dy);
                    if (g.x < u.rect.x || g.y < u.rect.y
                        || g.x >= u.rect.x + u.rect.z
                        || g.y >= u.rect.y + u.rect.w) continue;
                    sum += tex.read(uint2(g)).rgb;
                    count += 1.0;
                }
            }
            if (count > 0.0)
                accumTex.write(float4(sum / count, 1.0), gid);
        }
        """
        if let lib = try? device.makeLibrary(source: src, options: nil),
           let fn = lib.makeFunction(name: "accumUpdate") {
            finalEffectsPipeline = try? device.makeComputePipelineState(function: fn)
        }
    }
    // nil = blur off / not playing (paused/static stills stay clean;
    // accumulation resets for the next play). Zero cost when nil:
    // post kernels branch on blurAlpha 0 and skip the prev sample.
    func prepareMotionBlur(drawable: MTLTexture,
                           offX: Int, offY: Int, outW: Int, outH: Int,
                           playing: Bool) -> MotionBlurState? {
        guard effectiveMotionBlur != .off, playing, outW > 0, outH > 0,
              finalEffectsPipeline != nil else {
            if !playing { accumValid = false }
            return nil
        }
        let halfW = (outW + 1) / 2, halfH = (outH + 1) / 2 // quarter-res tried 2026-12-26, Ryu eye: anime clearly worse, reverted
        for i in accumTextures.indices {
            if accumTextures[i]?.width != halfW
                || accumTextures[i]?.height != halfH
                || accumTextures[i]?.pixelFormat != drawable.pixelFormat {
                let d = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: drawable.pixelFormat, width: halfW,
                    height: halfH, mipmapped: false)
                d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
                accumTextures[i] = device.makeTexture(descriptor: d)
                accumValid = false
            }
        }
        guard let prevTex = accumTextures[accumIndex],
              let accumTex = accumTextures[1 - accumIndex] else { return nil }
        // Reset (alpha 0 this frame, accumulation reseeds from the
        // current frame) on file/size/format/rect change or seek.
        let key = "\(currentURL?.path ?? "-")|\(drawable.width)x\(drawable.height)"
            + "|\(drawable.pixelFormat.rawValue)|\(offX),\(offY),\(outW)x\(outH)"
        let pts = curFrame?.pts ?? -1
        let reset = !accumValid || key != accumKey
            || (accumLastPTS >= 0 && abs(pts - accumLastPTS) > 0.5)
        accumValid = true; accumKey = key; accumLastPTS = pts
        // Alpha is per-120Hz-vsync; scale for other refresh rates.
        let alpha: Float = reset ? 0
            : pow(effectiveMotionBlur.alpha, Float(max(0.25, refreshInterval * 120)))
        return MotionBlurState(prev: prevTex, accum: accumTex, alpha: alpha)
    }
    func encodeAccumUpdate(cmd: MTLCommandBuffer, drawable: MTLTexture,
                           offX: Int, offY: Int, outW: Int, outH: Int,
                           state: MotionBlurState) {
        guard let finalEffectsPipeline,
              let enc = cmd.makeComputeCommandEncoder() else {
            accumValid = false; return
        }
        struct Uniforms { var rect: SIMD4<Int32> }
        var uniforms = Uniforms(
            rect: SIMD4<Int32>(Int32(offX), Int32(offY), Int32(outW), Int32(outH)))
        enc.setComputePipelineState(finalEffectsPipeline)
        enc.setTexture(drawable, index: 0)
        enc.setTexture(state.accum, index: 1)
        enc.setBytes(&uniforms, length: MemoryLayout<Uniforms>.size, index: 0)
        enc.dispatchThreads(MTLSize(width: state.accum.width,
                                    height: state.accum.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        accumIndex = 1 - accumIndex // just-written slot is next prev
    }

    // MARK: Seek thumbnails (background keyframe decode)
    func startThumbnails(url: URL?) {
        thumbLock.lock(); thumbGeneration += 1
        let gen = thumbGeneration
        thumbImages = [:]; thumbSlotCount = 0; thumbDuration = 0
        thumbLock.unlock()
        guard let url, !Self.isImage(url) else { return }
        let path = url.path
        thumbQueue.async { [weak self] in
            self?.generateThumbnails(path: path, generation: gen)
        }
    }
    func thumbnail(at time: Double) -> NSImage? {
        thumbLock.lock(); defer { thumbLock.unlock() }
        guard thumbSlotCount > 0, thumbDuration > 0 else { return nil }
        let idx = min(thumbSlotCount - 1,
                      max(0, Int(time / thumbDuration * Double(thumbSlotCount))))
        if let img = thumbImages[idx] { return img }
        // Nearest ready slot (generation fills in order).
        var best: NSImage? = nil; var bestDist = Int.max
        for (i, img) in thumbImages where abs(i - idx) < bestDist {
            bestDist = abs(i - idx); best = img
        }
        return best
    }
    private func generateThumbnails(path: String, generation gen: Int) {
        var fmt: UnsafeMutablePointer<AVFormatContext>?
        guard avformat_open_input(&fmt, path, nil, nil) >= 0, let fmt else { return }
        defer { var f: UnsafeMutablePointer<AVFormatContext>? = fmt
                avformat_close_input(&f) }
        guard avformat_find_stream_info(fmt, nil) >= 0 else { return }
        let duration = fmt.pointee.duration > 0
            ? Double(fmt.pointee.duration) / Double(AV_TIME_BASE) : 0
        guard duration > 5 else { return }
        var vStream = -1, bestArea = 0
        for i in 0..<Int(fmt.pointee.nb_streams) {
            guard let st = fmt.pointee.streams?[i],
                  let par = st.pointee.codecpar,
                  par.pointee.codec_type == AVMEDIA_TYPE_VIDEO,
                  st.pointee.disposition & AV_DISPOSITION_ATTACHED_PIC == 0 else { continue }
            let area = Int(par.pointee.width) * Int(par.pointee.height)
            if area > bestArea { bestArea = area; vStream = i }
        }
        guard vStream >= 0, let st = fmt.pointee.streams?[vStream],
              let par = st.pointee.codecpar,
              let codec = avcodec_find_decoder(par.pointee.codec_id),
              let ctx = avcodec_alloc_context3(codec) else { return }
        defer { var c: UnsafeMutablePointer<AVCodecContext>? = ctx
                avcodec_free_context(&c) }
        guard avcodec_parameters_to_context(ctx, par) >= 0 else { return }
        ctx.pointee.thread_count = 2
        ctx.pointee.skip_loop_filter = AVDISCARD_ALL
        guard avcodec_open2(ctx, codec, nil) >= 0 else { return }
        let srcW = Int(par.pointee.width), srcH = Int(par.pointee.height)
        guard srcW > 0, srcH > 0 else { return }
        let thumbW = 192
        let thumbH = max(54, min(192, thumbW * srcH / srcW)) & ~1
        let slots = max(24, min(120, Int(duration / 10)))
        thumbLock.lock()
        if gen == thumbGeneration {
            thumbSlotCount = slots; thumbDuration = duration
        }
        thumbLock.unlock()
        guard let pkt = av_packet_alloc(), let frame = av_frame_alloc()
        else { return }
        defer { var p: UnsafeMutablePointer<AVPacket>? = pkt; av_packet_free(&p)
                var fr: UnsafeMutablePointer<AVFrame>? = frame; av_frame_free(&fr) }
        var sws: UnsafeMutablePointer<SwsContext>? = nil
        var swsFmt: AVPixelFormat = AV_PIX_FMT_NONE
        defer { if let sws { sws_freeContext(sws) } }
        let tb = st.pointee.time_base
        for slot in 0..<slots {
            thumbLock.lock(); let stale = gen != thumbGeneration; thumbLock.unlock()
            if stale { return }
            let target = (Double(slot) + 0.5) * duration / Double(slots)
            let ts = tb.den > 0
                ? Int64(target * Double(tb.den) / Double(max(1, tb.num))) : Int64(target)
            av_seek_frame(fmt, Int32(vStream), ts, AVSEEK_FLAG_BACKWARD)
            avcodec_flush_buffers(ctx)
            var image: NSImage? = nil
            var packets = 0
            while image == nil, packets < 300 {
                if av_read_frame(fmt, pkt) < 0 { break }
                packets += 1
                defer { av_packet_unref(pkt) }
                guard Int(pkt.pointee.stream_index) == vStream else { continue }
                guard avcodec_send_packet(ctx, pkt) >= 0 else { continue }
                while avcodec_receive_frame(ctx, frame) >= 0 {
                    defer { av_frame_unref(frame) }
                    let fw = Int(frame.pointee.width), fh = Int(frame.pointee.height)
                    guard fw > 0, fh > 0 else { continue }
                    let fmtPix = AVPixelFormat(rawValue: frame.pointee.format)
                    if sws == nil || swsFmt != fmtPix {
                        if let old = sws { sws_freeContext(old) }
                        sws = sws_getContext(Int32(fw), Int32(fh), fmtPix,
                                             Int32(thumbW), Int32(thumbH),
                                             AV_PIX_FMT_BGRA,
                                             Int32(bitPattern: SWS_BILINEAR.rawValue),
                                             nil, nil, nil)
                        swsFmt = fmtPix
                    }
                    guard let sws else { continue }
                    var data = Data(count: thumbW * thumbH * 4)
                    let srcData: [UnsafePointer<UInt8>?] = [
                        frame.pointee.data.0.map { UnsafePointer($0) },
                        frame.pointee.data.1.map { UnsafePointer($0) },
                        frame.pointee.data.2.map { UnsafePointer($0) },
                        frame.pointee.data.3.map { UnsafePointer($0) },
                    ]
                    let srcStride: [Int32] = [frame.pointee.linesize.0,
                                              frame.pointee.linesize.1,
                                              frame.pointee.linesize.2,
                                              frame.pointee.linesize.3]
                    data.withUnsafeMutableBytes { raw in
                        var dst: [UnsafeMutablePointer<UInt8>?] = [
                            raw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            nil, nil, nil]
                        var dstStride: [Int32] = [Int32(thumbW * 4), 0, 0, 0]
                        _ = sws_scale(sws, srcData, srcStride, 0, Int32(fh),
                                      &dst, &dstStride)
                    }
                    if let rep = NSBitmapImageRep(
                        bitmapDataPlanes: nil, pixelsWide: thumbW,
                        pixelsHigh: thumbH, bitsPerSample: 8,
                        samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                        colorSpaceName: .deviceRGB, bytesPerRow: thumbW * 4,
                        bitsPerPixel: 32),
                       let dst = rep.bitmapData {
                        data.withUnsafeBytes { raw in
                            memcpy(dst, raw.baseAddress!, thumbW * thumbH * 4)
                        }
                        // BGRA -> RGBA swap for NSBitmapImageRep.
                        for i in stride(from: 0, to: thumbW * thumbH * 4, by: 4) {
                            swap(&dst[i], &dst[i + 2]); dst[i + 3] = 255
                        }
                        let img = NSImage(size: NSSize(width: thumbW, height: thumbH))
                        img.addRepresentation(rep)
                        image = img
                    }
                    break // first decoded frame at/after keyframe
                }
            }
            if let image {
                thumbLock.lock()
                if gen == thumbGeneration { thumbImages[slot] = image }
                thumbLock.unlock()
            }
        }
        thumbLock.lock(); let ready = thumbImages.count; thumbLock.unlock()
        print("RyuMetal thumbnails ready \(ready)/\(slots)"); fflush(stdout)
    }

    func makePostPipeline() {
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        // edrMode: 0 = SDR drawable (gamma in, gamma out, unchanged),
        // 1 = EDR drawable with gamma input (SDR content: post in
        // gamma, then linearize so 1.0 stays SDR white),
        // 2 = EDR drawable with linear HDR input (values >1 kept).
        struct Uniforms { int2 offset; int2 outSize; float sharpenAmt; float debandAmt;
                          float sigmoidAmt; float grainAmt; float ditherAmt; float seed;
                          float edrMode; float expandPeak; float blurAlpha; float pad; };
        static float4 sampleBilinear(texture2d<float, access::read> tex, float2 pos) {
            float2 maxPos = float2(tex.get_width() - 1, tex.get_height() - 1);
            pos = clamp(pos, float2(0.0), maxPos);
            uint2 p0 = uint2(pos);
            uint2 p1 = min(p0 + 1, uint2(maxPos));
            float2 f = pos - float2(p0);
            return mix(mix(tex.read(uint2(p0.x,p0.y)), tex.read(uint2(p1.x,p0.y)), f.x),
                       mix(tex.read(uint2(p0.x,p1.y)), tex.read(uint2(p1.x,p1.y)), f.x), f.y);
        }
        kernel void post(texture2d<float, access::read> inTex [[texture(0)]],
                         texture2d<float, access::write> outTex [[texture(1)]],
                         texture2d<float, access::read> prevTex [[texture(2)]],
                         constant Uniforms &u [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
            if (int(gid.x) >= u.outSize.x || int(gid.y) >= u.outSize.y) return;
            // Input may be native 4K with scaler bypassed: sample scaled.
            // scale == 1 in the normal upscale path (mid == outSize).
            float2 scale = float2(inTex.get_width(), inTex.get_height())
                         / float2(max(u.outSize, int2(1)));
            float2 pos = (float2(gid) + 0.5) * scale - 0.5;
            bool unitScale = abs(scale.x - 1.0) < 0.001 && abs(scale.y - 1.0) < 0.001;
            // Fast path: at unit scale bilinear degenerates to one texel, so
            // read directly (5 reads/pixel instead of 20). This pass runs at
            // output res (4K) every vsync; it was a major slice of GPU time.
            float4 c = unitScale ? inTex.read(gid) : sampleBilinear(inTex, pos);
            bool edrLinear = u.edrMode > 1.5;
            // Neighbour average only feeds deband/sharpen; skip its 4 taps
            // entirely when both are off (Off profile / identity).
            float3 rgb = c.rgb;
            if (u.debandAmt > 0.001 || u.sharpenAmt > 0.001) {
                float4 avg;
                if (unitScale) {
                    uint2 maxGid = uint2(inTex.get_width() - 1, inTex.get_height() - 1);
                    avg = (inTex.read(uint2(min(gid.x + 1, maxGid.x), gid.y)) +
                           inTex.read(uint2(gid.x > 0 ? gid.x - 1 : 0, gid.y)) +
                           inTex.read(uint2(gid.x, min(gid.y + 1, maxGid.y))) +
                           inTex.read(uint2(gid.x, gid.y > 0 ? gid.y - 1 : 0))) * 0.25;
                } else {
                    avg = (sampleBilinear(inTex, pos + float2(scale.x, 0.0)) +
                           sampleBilinear(inTex, pos - float2(scale.x, 0.0)) +
                           sampleBilinear(inTex, pos + float2(0.0, scale.y)) +
                           sampleBilinear(inTex, pos - float2(0.0, scale.y))) * 0.25;
                }
                // Gamma-tuned thresholds; sqrt approx in EDR linear.
                float edge = edrLinear
                    ? length(sqrt(max(c.rgb, 0.0)) - sqrt(max(avg.rgb, 0.0)))
                    : length(c.rgb - avg.rgb);
                float3 debanded = u.debandAmt > 0.001
                    ? mix(c.rgb, mix(avg.rgb, c.rgb, smoothstep(0.0, 0.03, edge)), u.debandAmt)
                    : c.rgb;
                float sharpAmt = u.sharpenAmt * (1.0 - smoothstep(0.05, 0.25, edge));
                rgb = debanded + (debanded - avg.rgb) * sharpAmt;
            }
            if (u.sigmoidAmt > 0.001) {
                float3 cl = clamp(rgb, 0.0, 1.0);
                float3 sig = cl * cl * (3.0 - 2.0 * cl);
                float3 amt = u.sigmoidAmt * (1.0 - smoothstep(0.9, 1.1, rgb));
                rgb = mix(rgb, sig, amt);
            }
            float3 out = rgb;
            // Cheap integer hash (was sin-based, per 4K pixel) and only
            // when dither/grain are actually on.
            if (!edrLinear && u.ditherAmt > 0.001) { // static hash; EDR float needs no dither
                uint h = gid.x * 374761393u + gid.y * 668265263u;
                h = (h ^ (h >> 13)) * 1274126177u;
                out += (float(h >> 8) * (1.0 / 16777216.0) - 0.5) / 255.0 * u.ditherAmt;
            }
            if (u.grainAmt > 0.0001) { // seeded hash: grain animates
                uint h = gid.x * 374761393u + gid.y * 668265263u
                       + uint(u.seed) * 2246822519u;
                h = (h ^ (h >> 13)) * 1274126177u;
                float gScale = edrLinear
                    ? clamp(2.0 * sqrt(max(dot(out, float3(0.2126, 0.7152, 0.0722)), 0.0)), 0.15, 2.0)
                    : 1.0;
                out += (float(h >> 8) * (1.0 / 16777216.0) - 0.5) * 2.0 * u.grainAmt * gScale;
            }
            if (u.edrMode > 0.5 && !edrLinear) {
                // SDR gamma -> EDR linear (extendedLinearSRGB):
                // SDR white stays 1.0, picture unchanged on HDR surface.
                out = pow(max(out, 0.0), float3(2.2));
                if (u.expandPeak > 1.01) {
                    // SDR->HDR inverse tone map: scalar (hue-preserving)
                    // gain only above a knee at linear ~0.45 (gamma
                    // ~0.70), so skin/midtones/shadows are untouched.
                    // SDR white (Y=1) reaches expandPeak; saturated
                    // colours expand less (no neon), and a uniform
                    // soft cap keeps channels in headroom without
                    // hue shift from per-channel clipping.
                    float y = dot(out, float3(0.2126, 0.7152, 0.0722));
                    float t = smoothstep(0.45, 1.0, y);
                    float mx = max(out.r, max(out.g, out.b));
                    float mn = min(out.r, min(out.g, out.b));
                    float sat = mx > 0.001 ? (mx - mn) / mx : 0.0;
                    float satGuard = 1.0 - 0.5 * smoothstep(0.5, 0.9, sat);
                    float gain = 1.0 + (u.expandPeak - 1.0) * t * t * satGuard;
                    out *= gain;
                    float cap = u.expandPeak;
                    float omx = max(out.r, max(out.g, out.b));
                    if (omx > cap) {
                        float over = omx / cap;
                        out *= (1.0 + (over - 1.0) * 0.25) / over; // soft rolloff
                    }
                }
            }
            // Motion blur fused into post: mix with half-res prev
            // blurred frame here instead of a separate full-res
            // drawable read+write pass (accum update stays separate,
            // 1/16 threads). Drawable domain, after EDR expansion,
            // exactly where the old final pass mixed.
            if (u.blurAlpha > 0.001) {
                float2 hp = (float2(gid) + 0.5)
                    * float2(prevTex.get_width(), prevTex.get_height())
                    / float2(max(u.outSize, int2(1))) - 0.5;
                out = mix(out, sampleBilinear(prevTex, hp).rgb, u.blurAlpha);
            }
            uint2 dst = uint2(int2(gid) + u.offset);
            if (dst.x < outTex.get_width() && dst.y < outTex.get_height())
                outTex.write(float4(out, 1.0), dst);
        }
        """
        if let lib = try? device.makeLibrary(source: src, options: nil),
           let fn = lib.makeFunction(name: "post") {
            postPipeline = try? device.makeComputePipelineState(function: fn)
        }
    }

    func makeChromaPipeline() {
        // Guided chroma reconstruction: frames arrive BGRA with chroma already
        // bilinear-upscaled by swscale. Decompose to YCbCr, joint-bilateral
        // filter Cb/Cr guided by luma (3x3), then unsharp chroma against that
        // guided average so chroma edges re-align with luma edges.
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        static half3 toYCbCr(half3 rgb) {
            half y = dot(rgb, half3(0.2126h, 0.7152h, 0.0722h));
            return half3(y, (rgb.b - y) * 0.5389h, (rgb.r - y) * 0.6350h);
        }
        kernel void chroma(texture2d<float, access::read> inTex [[texture(0)]],
                           texture2d<float, access::write> outTex [[texture(1)]],
                           constant float &chromaAmt [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
            if (gid.x >= inTex.get_width() || gid.y >= inTex.get_height()) return;
            half4 c = half4(inTex.read(gid));
            half3 center = toYCbCr(c.rgb);
            half2 chromaSum = half2(0.0h);
            half weightSum = 0.0h;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    uint2 g = uint2(clamp(int2(gid) + int2(dx, dy),
                                          int2(0), int2(inTex.get_width() - 1, inTex.get_height() - 1)));
                    half3 n = toYCbCr(half3(inTex.read(g).rgb));
                    half lumaDiff = n.x - center.x;
                    half w = exp(-lumaDiff * lumaDiff * 400.0h) // range weight (luma guidance)
                           * (dx == 0 && dy == 0 ? 1.0h : (dx == 0 || dy == 0 ? 0.7h : 0.5h));
                    chromaSum += n.yz * w;
                    weightSum += w;
                }
            }
            half2 guided = chromaSum / max(weightSum, 0.00001h);
            half2 sharpChroma = center.yz + (center.yz - guided) * 1.6h * half(chromaAmt);
            half y = center.x;
            // BT.709 inverse: R=Y+1.5748Cr, G=Y-0.1873Cb-0.4681Cr, B=Y+1.8556Cb
            half3 rgb = half3(y + 1.5748h * sharpChroma.y,
                              y - 0.1873h * sharpChroma.x - 0.4681h * sharpChroma.y,
                              y + 1.8556h * sharpChroma.x);
            rgb = saturate(rgb);
            outTex.write(float4(half4(rgb, 1.0h)), gid);
        }
        """
        if let lib = try? device.makeLibrary(source: src, options: nil),
           let fn = lib.makeFunction(name: "chroma") {
            chromaPipeline = try? device.makeComputePipelineState(function: fn)
        }
    }
    static func subtitleAttributed(_ text: String) -> NSAttributedString {
        let shadow = NSShadow()
        shadow.shadowColor = NSColor.black.withAlphaComponent(0.9)
        shadow.shadowBlurRadius = 3
        shadow.shadowOffset = NSSize(width: 0, height: -1)
        let para = NSMutableParagraphStyle()
        para.alignment = .center // always centred, whatever the cue says
        para.baseWritingDirection = .leftToRight
        para.firstLineHeadIndent = 0
        para.headIndent = 0
        para.tailIndent = 0
        para.lineBreakMode = .byWordWrapping
        return NSAttributedString(string: text, attributes: [
            .font: NSFont.systemFont(ofSize: 28, weight: .semibold),
            .foregroundColor: NSColor.white,
            .shadow: shadow,
            .paragraphStyle: para,
        ])
    }
    static let videoExtensions: Set<String> = ["mkv","mp4","mov","m4v","avi","webm","ts","m2ts","wmv","flv"]
    static let imageExtensions: Set<String> = ["jpg","jpeg","png","webp"]
    static func isImage(_ url: URL) -> Bool { imageExtensions.contains(url.pathExtension.lowercased()) }
    func scanPlaylist(around url: URL) {
        let dir = url.deletingLastPathComponent()
        let files = (try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: nil)) ?? []
        playlist = files
            .filter { Self.videoExtensions.contains($0.pathExtension.lowercased())
                   || Self.isImage($0) }
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
        if !playlist.contains(url) { playlist = [url] }
    }
    var nextURL: URL? {
        guard let currentURL, let i = playlist.firstIndex(of: currentURL),
              i + 1 < playlist.count else { return nil }
        return playlist[i + 1]
    }
    // Static image ("play static"): decode via ImageIO/AppKit to BGRA,
    // shown through the same chroma -> MetalFX -> post chain, no clock.
    func loadStaticImage(_ url: URL) -> VideoFrame? {
        guard let image = NSImage(contentsOf: url),
              let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil)
        else { return nil }
        let w = cg.width, h = cg.height
        guard w > 0, h > 0 else { return nil }
        var data = Data(count: w * h * 4)
        let ok: Bool = data.withUnsafeMutableBytes { raw in
            guard let ctx = CGContext(data: raw.baseAddress, width: w, height: h,
                                      bitsPerComponent: 8, bytesPerRow: w * 4,
                                      space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                                                | CGBitmapInfo.byteOrder32Little.rawValue)
            else { return false }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return nil }
        print("RyuMetal static image \(url.lastPathComponent) \(w)x\(h)"); fflush(stdout)
        return VideoFrame(pts: 0, width: w, height: h, bgra: data)
    }
    func open(url: URL) {
        saveState()
        player?.stop()
        currentURL = url
        historySuppressedPath = nil
        currentLastPlayed = Date().timeIntervalSince1970
        // Touch history now (merge, keep resume fields) so the file
        // shows in History even if quit before the first periodic save.
        let touchPath = url.path, touchTime = currentLastPlayed
        saveQueue.sync {
            var dict = StateStore.load()
            var st = dict[touchPath] ?? FileState()
            st.lastPlayed = touchTime
            dict[touchPath] = st
            StateStore.save(dict)
        }
        scanPlaylist(around: url)
        scaler = nil; temporalScaler = nil
        prevClock = -1; staticFrame = nil
        droppedFrames = 0; lateFrames = 0; flowCapNoted = false; scalerBypass = false
        forceScalerBypass = false; templatePending = false; appliedTemplateName = ""
        vtFallbackReason = ""; vtInputLabel = ""
        vtSRFallbackReason = ""; vtSRLabel = ""
        clearVTSRCache(resetCounters: true)
        vtSRLock.lock(); vtSRFailedKeys.removeAll()
        vtSRLoggedFactorKeys.removeAll(); vtSRAttemptCache.removeAll()
        vtSRLock.unlock()
        genLock.lock(); vtHardFailKeys.removeAll(); vtAttemptCache.removeAll()
        genFailedModes = genFailedModes.filter { !$0.hasPrefix("vt-") }; genLock.unlock()
        flowLock.lock(); flowSlowWarned = false; flowLock.unlock()
        adaptiveSpatialActive = false; adaptiveHighSince = nil; adaptiveLowSince = nil
        resetGovernor() // new file re-earns degrade from full quality
        gpuStatsLock.lock(); gpuMsAvg = 0; gpuStatsLock.unlock() // stale EMA must not downgrade the new file
        lastSeenSeekGeneration = -1; hasPresentedGoodFrame = false
        invalidateFrameStateForSeek() // also nils plane/next/cache textures
        accumValid = false; accumLastPTS = -1
        startThumbnails(url: Self.isImage(url) ? nil : url)
        subtitleLabel?.isHidden = true; lastSubtitle = "\u{1}"; lastSubtitleRenderKey = ""
        if Self.isImage(url) {
            player = nil
            let st = StateStore.load()[url.path]
            if let st, st.settingsSaved {
                // Per-file override wins over the template.
                postProfile = PostProfile(rawValue: st.postProfile) ?? .anime
                restoreScaler(from: st.scaler)
                statsEnabled = st.statsEnabled
                edrEnabled = st.edrEnabled
                sdrExpansion = SDRExpansion(rawValue: st.sdrExpansion) ?? .off
                motionBlur = MotionBlurMode(rawValue: st.motionBlur) ?? .off
                appliedTemplateName = "Per-file"
            } else {
                if let st { statsEnabled = st.statsEnabled }
                if let globalEDRDefault { edrEnabled = globalEDRDefault }
                if let globalSDRExpansionDefault {
                    sdrExpansion = globalSDRExpansionDefault
                }
                if let globalMotionBlurDefault { motionBlur = globalMotionBlurDefault }
                templatePending = true
            }
            applyEDRSurface()
            staticFrame = loadStaticImage(url)
            curFrame = staticFrame
            applyPendingTemplateIfReady() // image dims known immediately
            if staticFrame == nil { onOSD?("Could not open image") }
            updateDisplaySleepAssertion() // static: never hold
            return
        }
        let p = Player(path: url.path)
        p.zeroCopyEnabled = textureCache != nil
        p.preferredOutputDeviceUID = audioOutputDeviceUID
        player = p
        // No per-file state: last explicit global choice, else Blend
        // (Flow warp flickers on live action; Blend is the safe default).
        smoothMode = globalSmoothDefault ?? .vt
        if let globalEDRDefault { edrEnabled = globalEDRDefault }
        if let globalSDRExpansionDefault {
            sdrExpansion = globalSDRExpansionDefault
        }
        if let globalMotionBlurDefault { motionBlur = globalMotionBlurDefault }
        // Resume restore. A real per-file entry (settings actually
        // saved, or a legacy entry with duration) overrides the
        // template; a history-touch-only entry does not, and the
        // template applies once the first frame reveals HDR/width.
        if let st = StateStore.load()[url.path] {
            p.volume = st.volume
            p.speed = st.speed
            p.preferredAudioTrack = st.audioTrack
            p.preferredSubtitleTrack = st.subtitleTrack
            p.setSubtitleDelay(st.subtitleDelay)
            statsEnabled = st.statsEnabled
            if st.settingsSaved || st.duration > 0 {
                smoothMode = Self.smoothMode(from: st.smooth) ?? .off
                restoreScaler(from: st.scaler)
                postProfile = PostProfile(rawValue: st.postProfile) ?? .anime
                edrEnabled = st.edrEnabled
                sdrExpansion = SDRExpansion(rawValue: st.sdrExpansion) ?? .off
                motionBlur = MotionBlurMode(rawValue: st.motionBlur) ?? .off
                appliedTemplateName = "Per-file"
            } else {
                templatePending = true
            }
            if st.position > 10, st.duration <= 0 || st.position < st.duration - 30 {
                p.seek(to: st.position)
                print("RyuMetal resume \(url.lastPathComponent) at \(st.position)s"); fflush(stdout)
            }
        } else {
            templatePending = true
        }
        applyEDRSurface()
        p.onHDRDetected = { [weak self] label in self?.onOSD?(label) }
        p.start()
        updateDisplaySleepAssertion()
    }
    func openNext() -> Bool {
        guard let next = nextURL else { return false }
        open(url: next)
        onOSD?("Next: \(next.lastPathComponent)")
        return true
    }
    func saveState(background: Bool = false) {
        let path = currentURL?.path ?? ""
        let globalSmooth = globalSmoothDefault.map { $0.persistenceName }
        let globalEDR = globalEDRDefault
        let globalExpansion = globalSDRExpansionDefault?.rawValue
        let globalBlur = globalMotionBlurDefault?.rawValue
        let tplMode = templateMode.rawValue
        let tplAnime = animeTemplate, tplHDR = hdrTemplate
        let tplCustom = customTemplate
        let tplDirty = templateDirty
        let graphOn = graphEnabled
        let graphWasDirty = graphDirty
        graphDirty = false
        let govOn = governorEnabled
        let outputUID = audioOutputDeviceUID
        let govWasDirty = governorDirty
        governorDirty = false
        let tplPending = templatePending
        templateDirty = false
        // Snapshot everything needed on the calling (main) thread; the
        // disk load/merge/write then runs off-main for periodic saves.
        // Was: JSON load + encode + atomic write on main every 5s.
        var entry: FileState?
        var staticPatch: (post: String, stats: Bool, scaler: String, edr: Bool, expansion: String, blur: String)?
        if let player {
            let lists = player.trackLists()
            entry = FileState(
                position: player.clock(), duration: player.duration,
                volume: player.volume, speed: player.currentSpeed,
                smooth: smoothMode.persistenceName,
                scaler: scalerPersistenceName,
                postProfile: postProfile.rawValue,
                audioTrack: lists.aIdx >= 0 ? lists.aIdx : nil,
                subtitleTrack: lists.sIdx, statsEnabled: statsEnabled,
                edrEnabled: edrEnabled, sdrExpansion: sdrExpansion.rawValue,
                motionBlur: motionBlur.rawValue,
                subtitleDelay: player.currentSubtitleDelay,
                lastPlayed: currentLastPlayed,
                settingsSaved: !tplPending, templateMode: tplMode)
        } else if staticFrame != nil {
            staticPatch = (postProfile.rawValue, statsEnabled,
                           scalerPersistenceName,
                           edrEnabled, sdrExpansion.rawValue,
                           motionBlur.rawValue)
        } else if globalSmooth == nil && globalEDR == nil && globalExpansion == nil && globalBlur == nil && !tplDirty && !graphWasDirty && !govWasDirty { return }
        // else: no file open, global-default-only save (Smooth toggled
        // before opening anything)
        lastStateSave = Date()
        let work = {
            var dict = StateStore.load()
            // Template mode/definitions always ride along on a save.
            var g = dict["__global__"] ?? FileState()
            if let globalSmooth { g.smooth = globalSmooth }
            if let globalEDR { g.edrEnabled = globalEDR }
            if let globalExpansion { g.sdrExpansion = globalExpansion }
            if let globalBlur { g.motionBlur = globalBlur }
            g.templateMode = tplMode
            g.animeTemplate = tplAnime
            g.hdrTemplate = tplHDR
            g.customTemplate = tplCustom
            g.graphEnabled = graphOn
            g.governorEnabled = govOn
            g.audioOutputDeviceUID = outputUID
            dict["__global__"] = g
            if path != self.historySuppressedPath {
                if let entry {
                    dict[path] = entry
                } else if let staticPatch {
                    var st = dict[path] ?? FileState()
                    st.postProfile = staticPatch.post
                    st.statsEnabled = staticPatch.stats
                    st.scaler = staticPatch.scaler
                    st.edrEnabled = staticPatch.edr
                    st.sdrExpansion = staticPatch.expansion
                    st.motionBlur = staticPatch.blur
                    st.settingsSaved = !tplPending
                    st.templateMode = tplMode
                    st.lastPlayed = self.currentLastPlayed
                    dict[path] = st
                }
            }
            StateStore.save(dict)
        }
        // Serial queue either way: an explicit save can't race a periodic
        // background save and lose the newer snapshot.
        if background { saveQueue.async(execute: work) }
        else { saveQueue.sync(execute: work) }
    }
    /// History entries newest first (max 20). Legacy entries without
    /// lastPlayed fall back to the file's modification date.
    func historyEntries() -> [(path: String, state: FileState, date: Date, exists: Bool)] {
        let fm = FileManager.default
        return StateStore.load()
            .filter { $0.key != "__global__" }
            .map { (path, st) -> (path: String, state: FileState, date: Date, exists: Bool) in
                let exists = fm.fileExists(atPath: path)
                let date: Date
                if let lp = st.lastPlayed {
                    date = Date(timeIntervalSince1970: lp)
                } else if exists,
                          let attrs = try? fm.attributesOfItem(atPath: path),
                          let mtime = attrs[.modificationDate] as? Date {
                    date = mtime // legacy migration fallback
                } else { date = .distantPast }
                return (path, st, date, exists)
            }
            .sorted { $0.date > $1.date }
            .prefix(20)
            .map { $0 }
    }
    /// Clear all per-file state (history + resume), keeping __global__.
    /// Current file is suppressed from re-saving until next open, so the
    /// periodic save doesn't immediately resurrect it in History.
    func clearHistory() {
        historySuppressedPath = currentURL?.path
        saveQueue.sync {
            let dict = StateStore.load()
            var kept: [String: FileState] = [:]
            if let g = dict["__global__"] { kept["__global__"] = g }
            StateStore.save(kept)
        }
    }
    func periodicSave() {
        if Date().timeIntervalSince(lastStateSave) > 5 {
            saveState(background: true)
        }
    }
    /// Hold a PreventUserIdleDisplaySleep assertion while a video is
    /// actually playing, so the Mac display doesn't idle-sleep / start
    /// the screensaver mid-movie (mouse-only viewing = no input events
    /// to reset the idle timer). Released on pause, EOF, static image,
    /// and quit. Driven from the UI tick (0.25s) plus open/terminate,
    /// so every state transition is covered without plumbing callbacks
    /// through Player.
    func updateDisplaySleepAssertion() {
        let eof: Bool
        if let p = player {
            eof = p.isFinishedDrained && (p.duration <= 0 || p.clock() >= p.duration - 1.0)
        } else { eof = false }
        let shouldHold = staticFrame == nil && player != nil
            && !(player?.isPaused ?? true) && !eof
        if shouldHold, displaySleepAssertionID == 0 {
            var id: IOPMAssertionID = 0
            let result = IOPMAssertionCreateWithName(
                kIOPMAssertionTypePreventUserIdleDisplaySleep as CFString,
                IOPMAssertionLevel(kIOPMAssertionLevelOn),
                "RyuMetal playing video" as CFString, &id)
            if result == kIOReturnSuccess {
                displaySleepAssertionID = id
                print("RyuMetal display-sleep assertion created id=\(id)"); fflush(stdout)
            } else {
                print("RyuMetal display-sleep assertion FAILED result=\(result)"); fflush(stdout)
            }
        } else if !shouldHold {
            releaseDisplaySleepAssertion(reason: staticFrame != nil ? "static"
                                         : player == nil ? "no file"
                                         : eof ? "EOF" : "paused")
        }
    }
    func releaseDisplaySleepAssertion(reason: String) {
        guard displaySleepAssertionID != 0 else { return }
        IOPMAssertionRelease(displaySleepAssertionID)
        print("RyuMetal display-sleep assertion released id=\(displaySleepAssertionID) (\(reason))")
        fflush(stdout)
        displaySleepAssertionID = 0
    }
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) { scaler = nil; temporalScaler = nil; midTexture = nil; needsTemporalReset = true }

    // Media time at the predicted presentation instant of the drawable
    // being built now: last presentedTime + one refresh interval,
    // mapped through the smoothed host->media offset calibration.
    func presentationClock(player: Player) -> Double {
        let hostNow = CACurrentMediaTime()
        let speed = Double(player.currentSpeed)
        let sampled = player.clock()
        if player.isPaused {
            clockOffset = sampled - speed * hostNow
            return sampled
        }
        let offsetSample = sampled - speed * hostNow
        if let off = clockOffset, abs(offsetSample - off) < 0.25 {
            // EMA: audio clock quantizes to render quanta; smoothing over
            // ~50 draws recovers the true line without chasing steps.
            clockOffset = off + (offsetSample - off) * 0.02
        } else {
            clockOffset = offsetSample // first sample / seek / speed change
        }
        var presentHost = hostNow + refreshInterval
        if lastPresentedHost > 0 {
            presentHost = lastPresentedHost + refreshInterval
            while presentHost < hostNow + 0.001 { presentHost += refreshInterval }
        }
        return (clockOffset ?? offsetSample) + speed * presentHost
    }

    func draw(in view: MTKView) {
        if checkpointDraw < 3 {
            checkpointDraw += 1
            print("RyuMetal checkpoint draw #\(checkpointDraw)"); fflush(stdout)
        }
        guard let drawable = view.currentDrawable,
              var cmd = queue.makeCommandBuffer() else { return }
        // Per-pass GPU timing (Stats on only): split the frame into
        // stage command buffers on the same queue (sequential, so
        // dependencies hold) and EMA each stage's gpuStart->gpuEnd.
        // MetalFX encodes its own encoders, so sample buffers can't
        // see inside it; CB boundaries can. Stats off: rotateStage
        // is a no-op and the frame stays one command buffer.
        let stageTiming = statsEnabled
        let stageBox = GPUStageBox()
        var currentStage = "prep"
        // Frame graph: executor owns per-node command buffers, so
        // rotateStage must not split them; prep+node GPU times feed
        // stageBox and finishDraw adds the tail, keeping gpuMsAvg
        // (adaptive scaler) a whole-frame number in graph mode too.
        var graphActiveThisDraw = false
        var graphAccounting = false
        func commitStage(final: Bool) {
            let name = currentStage
            let buf = cmd
            buf.addCompletedHandler { [weak self] b in
                let ms = (b.gpuEndTime - b.gpuStartTime) * 1000
                guard let self, ms >= 0, ms < 1000 else { return }
                self.gpuStatsLock.lock()
                let prev = self.gpuStageMsAvg[name] ?? 0
                self.gpuStageMsAvg[name] = prev == 0 ? ms
                    : prev + (ms - prev) * 0.05
                if final {
                    let total = stageBox.totalMs + ms
                    self.gpuMsAvg = self.gpuMsAvg == 0 ? total
                        : self.gpuMsAvg + (total - self.gpuMsAvg) * 0.05
                } else {
                    stageBox.totalMs += ms
                }
                self.gpuStatsLock.unlock()
            }
            buf.commit()
        }
        func rotateStage(_ next: String) {
            guard !graphActiveThisDraw, stageTiming, next != currentStage,
                  let fresh = queue.makeCommandBuffer() else {
                currentStage = next; return
            }
            commitStage(final: false)
            cmd = fresh
            currentStage = next
        }
        func finishDraw() {
            cmd.present(drawable)
            if stageTiming {
                if graphAccounting { currentStage = "tail" }
                commitStage(final: true)
                return
            }
            // Whole-frame GPU EMA for the adaptive scaler. Attached
            // here (not at draw start) so graph draws, which commit
            // prep/node buffers early, are not timed on prep alone.
            let buf = cmd
            let accounting = graphAccounting
            buf.addCompletedHandler { [weak self] b in
                let ms = (b.gpuEndTime - b.gpuStartTime) * 1000
                guard let self, ms > 0, ms < 1000 else { return }
                self.gpuStatsLock.lock()
                let total = accounting ? stageBox.totalMs + ms : ms
                self.gpuMsAvg = self.gpuMsAvg == 0 ? total
                    : self.gpuMsAvg + (total - self.gpuMsAvg) * 0.05
                self.gpuStatsLock.unlock()
            }
            cmd.commit()
        }
        // stats: draw fps over a 0.5s window + GPU time from command buffer
        drawCountWindow += 1
        let drawNow = Date.timeIntervalSinceReferenceDate
        if drawNow - drawWindowStart >= 0.5 {
            drawFPS = Double(drawCountWindow) / (drawNow - drawWindowStart)
            drawCountWindow = 0; drawWindowStart = drawNow
        }
        let player = self.player // nil in static-image mode
        drawable.addPresentedHandler { [weak self] d in
            guard let self, d.presentedTime > 0 else { return }
            if self.lastPresentedHost > 0 {
                let dt = d.presentedTime - self.lastPresentedHost
                if dt > 0.004 && dt < 0.02 {
                    self.refreshInterval += (dt - self.refreshInterval) * 0.1
                }
                if dt > 0.001 && dt < 0.1 {
                    self.gpuStatsLock.lock()
                    self.presentedIntervals.append(dt * 1000)
                    if self.presentedIntervals.count > 600 {
                        self.presentedIntervals.removeFirst(
                            self.presentedIntervals.count - 600)
                    }
                    self.gpuStatsLock.unlock()
                }
            }
            self.lastPresentedHost = d.presentedTime
        }
        let clock = player.map { presentationClock(player: $0) } ?? 0
        // Seek/track-reset epoch changed: invalidate everything that
        // could present a pre-seek or partial (Y-only -> red) frame and
        // hold the last good drawable until a complete frame of the new
        // generation is uploaded. Generation tagging also discards old
        // queued frames the decode thread hasn't flushed yet.
        let seekGeneration = player?.seekGenerationSnapshot ?? 0
        var invalidatedThisDraw = false
        if player != nil, seekGeneration != lastSeenSeekGeneration {
            lastSeenSeekGeneration = seekGeneration
            invalidateFrameStateForSeek()
            clockOffset = nil
            droppedFrames = 0; lateFrames = 0
            invalidatedThisDraw = true
        }
        if player != nil, prevClock >= 0 && abs(clock - prevClock) > 1.5 {
            if !invalidatedThisDraw { invalidateFrameStateForSeek() }
            clockOffset = nil // seek/track change
            droppedFrames = 0; lateFrames = 0
        }
        prevClock = clock
        if (isFlowMode || smoothMode == .rife), let c = curFrame, c.width > 2560 {
            // Flow/RIFE stay capped at 4K; VT is allowed (test path).
            smoothMode = .blend
            if !flowCapNoted {
                flowCapNoted = true
                print("RyuMetal smooth: Flow/RIFE capped to Blend above 2560 wide (\(c.width))"); fflush(stdout)
                onSmoothNotice?("Smooth: Blend (Flow/RIFE capped at 4K)")
            }
        }
        updateEnergyMode()
        // Frame pair for interpolation: cur = latest frame due, next = peeked future frame.
        // Only complete frames of the current seek generation may become
        // current; pre-seek queued frames and incomplete (missing/short
        // plane) frames are discarded, never uploaded or presented.
        var candidate: VideoFrame? = nil
        if let player, player.isPaused,
           let decision = player.pausedSeekDecision(
               generation: seekGeneration,
               tolerance: smoothMode == .off ? 0.04 : 0) {
            // Paused seek: hold last good frame through preroll; only
            // the target frame may present (no intermediate flashes).
            if decision.hold { return }
            candidate = decision.frame
            if candidate == nil { awaitingCompleteFrame = true }
        } else {
            let due = player?.popDueFrames(clock: clock, tolerance: smoothMode == .off ? 0.04 : 0) ?? []
            let acceptableDue = due.filter { $0.generation == seekGeneration && $0.isComplete }
            if acceptableDue.count > 1 { droppedFrames += acceptableDue.count - 1 }
            if due.contains(where: { $0.generation == seekGeneration && !$0.isComplete }) {
                awaitingCompleteFrame = true
            }
            candidate = acceptableDue.last
            if candidate == nil, awaitingCompleteFrame {
                player?.discardUnusableHeads(generation: seekGeneration)
            }
            if candidate == nil, awaitingCompleteFrame, let player,
               let first = player.peekFrame(),
               first.generation == seekGeneration, first.isComplete {
                // First complete post-seek frame: accept even if its PTS
                // is not due yet (keyframe ahead of clock).
                candidate = player.popFirstFrame(generation: seekGeneration)
            }
        }
        if let last = candidate {
            if player != nil, !(player?.isPaused ?? true), clock - last.pts > 0.05 {
                lateFrames += 1
            }
            let sizeChanged = srcTexture == nil || srcTexture!.width != last.width || srcTexture!.height != last.height
            // Next-frame texture reuse only within the same generation
            // and only with both planes present (seek invalidation has
            // already nilled next* textures, so no cross-seek reuse).
            let canReuseNext = nextFrameData?.pts == last.pts
                && nextFrameData?.generation == seekGeneration
                && nextTexture != nil
                && (!(last.planarHDR || last.planarSDR)
                    || (nextYTexture != nil && nextUVTexture != nil))
            var uploaded = false
            if canReuseNext {
                // Transfer ownership; old current textures become the
                // next buffers so uploading the new next frame cannot
                // overwrite the frame being presented.
                let oldSrc = srcTexture, oldY = yTexture, oldUV = uvTexture
                let oldCV = curCVTextures
                srcTexture = nextTexture; yTexture = nextYTexture; uvTexture = nextUVTexture
                curCVTextures = nextCVTextures
                nextTexture = oldSrc; nextYTexture = oldY; nextUVTexture = oldUV
                nextCVTextures = oldCV
                nextFrameData = nil
                uploaded = srcTexture != nil
                    && (!(last.planarHDR || last.planarSDR)
                        || (yTexture != nil && uvTexture != nil))
            } else {
                uploaded = uploadFrame(last, next: false)
            }
            if uploaded {
                curFrame = last
                awaitingCompleteFrame = false
            } else {
                curFrame = nil; srcTexture = nil; yTexture = nil; uvTexture = nil
                curCVTextures = []
                awaitingCompleteFrame = true
            }
            if sizeChanged {
                scaler = nil; temporalScaler = nil; chromaTexture = nil
                depthTexture = nil; motionTexture = nil; interpTexture = nil; needsTemporalReset = true
                tonemappedCurPTS = -1; tonemappedNextPTS = -1
                sdrConvertedCurPTS = -1; sdrConvertedNextPTS = -1
            }
            if uploaded, smoothMode != .off {
                nextFrameData = nil
                if let n = player?.peekFrame(),
                   n.generation == seekGeneration, n.isComplete, n.pts > last.pts,
                   uploadFrame(n, next: true) {
                    nextFrameData = n
                } else {
                    nextTexture = nil; nextYTexture = nil; nextUVTexture = nil
                    nextCVTextures = []
                }
                pairChanged()
            }
        } else if player != nil {
            // Validate any retained next frame before it can be used for
            // interpolation/fused blend; stale or incomplete -> drop it.
            if let n = nextFrameData,
               n.generation != seekGeneration || !n.isComplete
                || (curFrame != nil && n.pts <= curFrame!.pts)
                || nextTexture == nil
                || ((n.planarHDR || n.planarSDR)
                    && (nextYTexture == nil || nextUVTexture == nil)) {
                nextFrameData = nil
                nextTexture = nil; nextYTexture = nil; nextUVTexture = nil
                nextCVTextures = []
            }
            if nextFrameData == nil, curFrame != nil, smoothMode != .off,
               let n = player?.peekFrame(),
               n.generation == seekGeneration, n.isComplete,
               n.pts > curFrame!.pts, uploadFrame(n, next: true) {
                nextFrameData = n
                pairChanged()
            }
        }
        // Hold last good frame across a seek: present nothing new until
        // the first complete post-seek frame is uploaded. Returning
        // without present/commit leaves the previous drawable on screen.
        // (No last good frame yet -> fall through to the black clear.)
        if player != nil, awaitingCompleteFrame, hasPresentedGoodFrame {
            return
        }
        // collect finished optical flow for current pair
        if isFlowMode || isGeneratedMode, let c = curFrame, let n = nextFrameData {
            flowLock.lock()
            let hit = flowCache[flowKey((c.pts, n.pts))]
            flowLock.unlock()
            if let hit {
                flowTexture = hit.texture
                flowReadyPair = hit.texture != nil ? (c.pts, n.pts) : nil
                if hit.cut { pairCut = true }
            }
        }
        if let staticFrame, srcTexture == nil {
            curFrame = staticFrame
            if upload(staticFrame, into: &srcTexture) { awaitingCompleteFrame = false }
            scaler = nil; temporalScaler = nil; chromaTexture = nil
            depthTexture = nil; motionTexture = nil; interpTexture = nil
            needsTemporalReset = true
        }
        // subtitle overlay
        let sub = player?.subtitleText(clock: clock) ?? ""
        // Subtitle rendering cache: rebuild the attributed string only
        // when text or label size (wrap) actually changes.
        let subKey = "\(sub)|\(Int(view.bounds.width))x\(Int(view.bounds.height))"
        if subKey != lastSubtitleRenderKey {
            lastSubtitleRenderKey = subKey
            lastSubtitle = sub
            subtitleLabel?.alignment = .center
            subtitleLabel?.cell?.alignment = .center
            subtitleLabel?.attributedStringValue = Self.subtitleAttributed(sub)
            subtitleLabel?.isHidden = sub.isEmpty
        }
        // Final completeness guard: a planar frame without both plane
        // textures at exact size must never reach post/fused kernels
        // (Y-only reads as red). Hold last good, else black below.
        if player != nil, curFrame == nil {
            // No current frame but possibly stale plane textures: never
            // let srcTexture (the Y plane) fall through to generic post.
            srcTexture = nil; yTexture = nil; uvTexture = nil
            awaitingCompleteFrame = true
            if hasPresentedGoodFrame { return }
        }
        if player != nil, let c = curFrame {
            let planesOK = !(c.planarHDR || c.planarSDR)
                || (yTexture?.width == c.width && yTexture?.height == c.height
                    && uvTexture?.width == (c.width + 1) / 2
                    && uvTexture?.height == (c.height + 1) / 2)
            let srcOK = srcTexture?.width == c.width && srcTexture?.height == c.height
            if !c.isComplete || !planesOK || !srcOK {
                curFrame = nil; srcTexture = nil; yTexture = nil; uvTexture = nil
                curCVTextures = []
                awaitingCompleteFrame = true
                if hasPresentedGoodFrame { return }
            }
        }
        guard let srcTex = srcTexture else {
            // clear to black
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = drawable.texture
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
            pass.colorAttachments[0].storeAction = .store
            cmd.makeRenderCommandEncoder(descriptor: pass)?.endEncoding()
            finishDraw(); return
        }
        // letterbox fit
        let drawW = Int(view.drawableSize.width), drawH = Int(view.drawableSize.height)
        guard drawW > 0, drawH > 0 else { return }
        let scale = min(Double(drawW) / Double(srcTex.width), Double(drawH) / Double(srcTex.height))
        let outW = max(2, Int(Double(srcTex.width) * scale) & ~1)
        let outH = max(2, Int(Double(srcTex.height) * scale) & ~1)
        let offX = (drawW - outW) / 2, offY = (drawH - outH) / 2

        // Native/downscale: MetalFX identity upscale is pure GPU waste
        // (3840->3840 Temporal was a large slice of 20.9ms GPU). Bypass:
        // post pass samples input directly at output size.
        scalerBypass = forceScalerBypass
            || (Double(srcTex.width) >= Double(outW) * 0.95 && Double(srcTex.height) >= Double(outH) * 0.95) // near-native: no MetalFX for a few px
        updateAdaptiveScaler(now: Date.timeIntervalSinceReferenceDate)
        updateGovernor(now: Date.timeIntervalSinceReferenceDate)
        if scalerMode == .vtsr && !scalerBypass {
            maybeComputeVTSR(outW: outW, outH: outH)
        }
        // Final-frame cache eligibility: paused/static always (alpha and
        // frame frozen); playing only when the same source frame would be
        // re-rendered identically (Smooth Off + Spatial + no animated
        // grain — Temporal accumulation and grain must keep evolving).
        let pausedOrStatic = staticFrame != nil || (player?.isPaused ?? false)
        let repeatFrameCacheable = smoothMode == .off && postProfile.params.grain == 0
            && effectiveMotionBlur == .off // accumulation must keep evolving
            && (scalerBypass || effectiveScalerMode == .spatial)
        let cacheEligible = !screenshotRequested && !forcePresentAfterSeek && curFrame != nil
            && (pausedOrStatic || repeatFrameCacheable)
        let flowReady = flowReadyPair != nil && curFrame != nil && nextFrameData != nil
            && flowReadyPair! == (curFrame!.pts, nextFrameData!.pts)
        let rawCacheKey: String? = cacheEligible ? [
            currentURL?.path ?? "-", "\(curFrame!.pts)",
            pausedOrStatic ? "\(nextFrameData?.pts ?? -1)" : "-",
            pausedOrStatic ? String(format: "%.4f", clock) : "-",
            "\(smoothMode)", postProfile.rawValue,
            "\(effectiveScalerMode)", "\(adaptiveSpatialActive)", "\(scalerBypass)",
            "\(drawW)x\(drawH)", "\(outW)x\(outH)+\(offX)+\(offY)",
            "\(srcTex.width)x\(srcTex.height)", "\(srcTex.pixelFormat.rawValue)",
            "\(flowReady)", "\(pairCut)", "\(edrActive)",
            sdrExpansion.rawValue, effectiveMotionBlur.rawValue,
            "\(governorEnabled ? governorLevel : -1)",
        ].joined(separator: "|") : nil
        // Paused Temporal/grain: let ~8 draws (67ms) accumulate/animate
        // before freezing into the cache, so paused quality is unchanged.
        if rawCacheKey == cacheCandidateKey {
            cacheCandidateCount += 1
        } else {
            cacheCandidateKey = rawCacheKey
            cacheCandidateCount = rawCacheKey == nil ? 0 : 1
        }
        let frameCacheKey: String? = (pausedOrStatic && !repeatFrameCacheable
            && cacheCandidateCount < 8) ? nil : rawCacheKey
        if let frameCacheKey, frameCacheKey == cachedFrameKey,
           let cachedFrameTexture,
           cachedFrameTexture.width == drawable.texture.width,
           cachedFrameTexture.height == drawable.texture.height,
           cachedFrameTexture.pixelFormat == drawable.texture.pixelFormat,
           let blit = cmd.makeBlitCommandEncoder() {
            // Identical frame: one 4K copy instead of interp+chroma+
            // MetalFX+post. Subtitles/stats/UI are AppKit layers above.
            blit.copy(from: cachedFrameTexture, to: drawable.texture)
            blit.endEncoding()
            hasPresentedGoodFrame = true
            finishDraw(); return
        }
        // Chroma texture only allocated when the Anime pass will run.
        let needsChroma = postProfile.params.chroma > 0 && srcTex.width <= 2560
        // VT-SR keeps Temporal allocated as its rejection/miss fallback.
        let needsTemporal = !scalerBypass && staticFrame == nil
            && (effectiveScalerMode == .temporal
                || effectiveScalerMode == .vtsr) && !temporalFailed
        // EDR HDR below output upscales linear rgba16Float; everything
        // else stays bgra8 gamma (SDR linearized later in post).
        let desiredScalerFormat: MTLPixelFormat =
            (edrActive && curFrame?.isHDR == true) ? .rgba16Float : .bgra8Unorm
        if scalerInW != srcTex.width || scalerInH != srcTex.height
            || scalerOutW != outW || scalerOutH != outH
            || scalerTextureFormat != desiredScalerFormat
            || (!scalerBypass && midTexture != nil
                && midTexture!.pixelFormat != desiredScalerFormat)
            || (!scalerBypass && (midTexture == nil || scaler == nil))
            || (needsChroma && chromaTexture == nil)
            || (needsTemporal && (temporalScaler == nil
                                  || depthTexture == nil || motionTexture == nil)) {
          if scalerBypass {
            scaler = nil; temporalScaler = nil; midTexture = nil
            depthTexture = nil; motionTexture = nil
          } else {
            let desc = MTLFXSpatialScalerDescriptor()
            desc.inputWidth = srcTex.width; desc.inputHeight = srcTex.height
            desc.outputWidth = outW; desc.outputHeight = outH
            desc.colorTextureFormat = desiredScalerFormat
            desc.outputTextureFormat = desiredScalerFormat
            desc.colorProcessingMode = desiredScalerFormat == .rgba16Float
                ? .linear : .perceptual
            scaler = desc.makeSpatialScaler(device: device)
            if scaler == nil {
                print("RyuMetal scaler: Spatial \(desiredScalerFormat) unavailable \(srcTex.width)x\(srcTex.height)->\(outW)x\(outH)")
                fflush(stdout)
            }
            if needsTemporal {
            // Temporal scaler: video has no depth/motion, so feed constant
            // depth + zero motion; accumulation still stabilises edges/shimmer.
            let tDesc = MTLFXTemporalScalerDescriptor()
            tDesc.inputWidth = srcTex.width; tDesc.inputHeight = srcTex.height
            tDesc.outputWidth = outW; tDesc.outputHeight = outH
            tDesc.colorTextureFormat = desiredScalerFormat
            tDesc.depthTextureFormat = .r32Float
            tDesc.motionTextureFormat = .rg16Float
            tDesc.outputTextureFormat = desiredScalerFormat
            temporalScaler = tDesc.makeTemporalScaler(device: device)
            if temporalScaler == nil && !temporalFailed {
                // An rgba16Float (EDR HDR) Temporal failure must not
                // permanently disable Temporal for SDR bgra8 content.
                if desiredScalerFormat == .bgra8Unorm { temporalFailed = true }
                print("RyuMetal: MTLFXTemporalScaler unavailable (\(desiredScalerFormat)), using Spatial"); fflush(stdout)
            }
            } else {
                temporalScaler = nil; depthTexture = nil; motionTexture = nil
            }
          }
            needsTemporalReset = true
            scalerInW = srcTex.width; scalerInH = srcTex.height
            scalerOutW = outW; scalerOutH = outH
            scalerTextureFormat = desiredScalerFormat
            if !scalerBypass {
                let midDesc = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: desiredScalerFormat, width: outW, height: outH, mipmapped: false)
                midDesc.usage = [.shaderRead, .shaderWrite]
                midDesc.storageMode = .private
                midTexture = device.makeTexture(descriptor: midDesc)
            }
            // input-sized helper textures, allocated once per size change
            if needsChroma {
                let inDesc = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: .bgra8Unorm, width: srcTex.width, height: srcTex.height, mipmapped: false)
                inDesc.usage = [.shaderRead, .shaderWrite]
                inDesc.storageMode = .private
                chromaTexture = device.makeTexture(descriptor: inDesc)
            } else {
                chromaTexture = nil
            }
          if needsTemporal {
            let dDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r32Float, width: srcTex.width, height: srcTex.height, mipmapped: false)
            dDesc.usage = [.shaderRead]
            depthTexture = device.makeTexture(descriptor: dDesc)
            if let depthTexture {
                let depth = [Float](repeating: 1.0, count: srcTex.width * srcTex.height)
                depth.withUnsafeBytes { raw in
                    depthTexture.replace(region: MTLRegionMake2D(0, 0, srcTex.width, srcTex.height),
                                         mipmapLevel: 0, withBytes: raw.baseAddress!,
                                         bytesPerRow: srcTex.width * 4)
                }
            }
            let mDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rg16Float, width: srcTex.width, height: srcTex.height, mipmapped: false)
            mDesc.usage = [.shaderRead]
            motionTexture = device.makeTexture(descriptor: mDesc)
            if let motionTexture {
                let motion = [UInt16](repeating: 0, count: srcTex.width * srcTex.height * 2) // half-float zeros
                motion.withUnsafeBytes { raw in
                    motionTexture.replace(region: MTLRegionMake2D(0, 0, srcTex.width, srcTex.height),
                                          mipmapLevel: 0, withBytes: raw.baseAddress!,
                                          bytesPerRow: srcTex.width * 4)
                }
            }
          }
        }
        // Motion blur state for this draw: post / fused tone-map
        // kernels mix prev in-line; accum update encodes after post.
        let blurState = prepareMotionBlur(
            drawable: drawable.texture, offX: offX, offY: offY,
            outW: outW, outH: outH,
            playing: staticFrame == nil && !(player?.isPaused ?? true))
        // Clear drawable (letterbox bars) only when bars exist: at
        // exact-aspect fullscreen post writes every pixel, so the
        // full-screen clear was a redundant 4K write per vsync.
        let fillsDrawable = offX == 0 && offY == 0
            && outW == drawW && outH == drawH
            && (scalerBypass || midTexture != nil)
        if !fillsDrawable {
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = drawable.texture
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
            pass.colorAttachments[0].storeAction = .store
            cmd.makeRenderCommandEncoder(descriptor: pass)?.endEncoding()
        }

        if !scalerBypass && midTexture == nil {
            finishDraw(); return
        }

        // ROOT Flow+Temporal path (SDR below output, Smooth on): chroma +
        // MetalFX encode only real cur/next frames (cached per PTS,
        // ~24/s), interpolation warps/blends the upscaled pair at output
        // resolution every vsync, post runs after as before. Any miss
        // (HDR, bypass, no pair, pipeline/scaler unavailable, invalid
        // interval) falls through to the existing multi-pass path.
        // The two stages are local functions so the frame graph can
        // drive the identical code as nodes (own command buffer each)
        // while the old path calls them inline on the frame buffer.
        var rootDone = false
        var rootPostInput: MTLTexture? = nil
        rootPathActive = false
        // Shared root context: scaler stage fills, warp stage consumes.
        var rootPair: (c: VideoFrame, n: VideoFrame)? = nil
        var rootUpCur: MTLTexture? = nil
        var rootUpNext: MTLTexture? = nil
        var rootAlpha: Float = 0
        var rootAmt: Float = 0
        var graphPooledWarp: MTLTexture? = nil
        var graphPostEncoded = false
        var rootWarpFusedPending = false // graph: warp deferred into warp+post kernel
        var graphRemaining: [GraphNode]? = nil
        func graphNodeMs(_ name: String, _ ms: Double) {
            self.gpuStatsLock.lock()
            stageBox.totalMs += ms
            if stageTiming {
                let stage = name == "blurAccum" ? "blur"
                    : name == "warp+post" ? "post" : name
                let prev = self.gpuStageMsAvg[stage] ?? 0
                self.gpuStageMsAvg[stage] = prev == 0 ? ms
                    : prev + (ms - prev) * 0.05
            }
            self.gpuStatsLock.unlock()
        }
        // Post stage (shared old/graph): post kernel with the motion
        // blur mix fused in-line (blurState alpha/prev), straight to
        // the drawable. Returns false only if no encoder/pipeline.
        func encodePost(cmd: MTLCommandBuffer, postInput: MTLTexture) -> Bool {
            guard let postPipeline else { return false }
            struct PostUniforms { var offset: SIMD2<Int32>; var outSize: SIMD2<Int32>
                                  var sharpenAmt: Float; var debandAmt: Float
                                  var sigmoidAmt: Float; var grainAmt: Float
                                  var ditherAmt: Float; var seed: Float
                                  var edrMode: Float; var expandPeak: Float
                                  var blurAlpha: Float; var pad: Float }
            let pp = effectivePostParams
            // 0 SDR drawable, 1 EDR + gamma input (SDR content),
            // 2 EDR + linear HDR input (rgba16Float tone-map output).
            let postEDRMode: Float = !edrActive ? 0
                : (postInput.pixelFormat == .rgba16Float
                   && curFrame?.isHDR == true) ? 2 : 1
            let expandPeak: Float = sdrExpansionActive
                ? sdrExpansion.peak(headroom: edrHeadroom) : 0
            guard let enc = cmd.makeComputeCommandEncoder() else { return false }
            var uniforms = PostUniforms(offset: SIMD2<Int32>(Int32(offX), Int32(offY)),
                                        outSize: SIMD2<Int32>(Int32(outW), Int32(outH)),
                                        sharpenAmt: pp.sharpen, debandAmt: pp.deband,
                                        sigmoidAmt: pp.sigmoid, grainAmt: pp.grain,
                                        ditherAmt: pp.dither,
                                        seed: Float(frameIndex % 1024) * 17.0,
                                        edrMode: postEDRMode,
                                        expandPeak: expandPeak,
                                        blurAlpha: blurState?.alpha ?? 0,
                                        pad: 0)
            enc.setComputePipelineState(postPipeline)
            enc.setTexture(postInput, index: 0)
            enc.setTexture(drawable.texture, index: 1)
            enc.setTexture(blurState?.prev ?? postInput, index: 2)
            enc.setBytes(&uniforms, length: MemoryLayout<PostUniforms>.size, index: 0)
            enc.dispatchThreads(MTLSize(width: outW, height: outH, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.endEncoding()
            return true
        }

        // Graph warp+post: post kernel sampling upCur/upNext with
        // flow/alpha/occlusion directly (tiled), no warpTexture.
        func encodeWarpPost(cmd: MTLCommandBuffer) -> Bool {
            guard let warpPostPipeline, let (c, n) = rootPair,
                  let upCur = rootUpCur, let upNext = rootUpNext,
                  upCur.width == outW, upCur.height == outH,
                  upNext.width == outW, upNext.height == outH,
                  let enc = cmd.makeComputeCommandEncoder()
            else { return false }
            struct WarpPostUniforms { var offset: SIMD2<Int32>; var outSize: SIMD2<Int32>
                                      var sharpenAmt: Float; var debandAmt: Float
                                      var sigmoidAmt: Float; var grainAmt: Float
                                      var ditherAmt: Float; var seed: Float
                                      var edrMode: Float; var expandPeak: Float
                                      var blurAlpha: Float; var pad: Float
                                      var alpha: Float; var useFlow: Int32
                                      var scaleX: Float; var scaleY: Float }
            let pp = effectivePostParams
            let useFlow = (isFlowMode || isGeneratedMode) && flowTexture != nil
                && flowReadyPair != nil
                && flowReadyPair! == (c.pts, n.pts) && !pairCut
            var uniforms = WarpPostUniforms(
                offset: SIMD2<Int32>(Int32(offX), Int32(offY)),
                outSize: SIMD2<Int32>(Int32(outW), Int32(outH)),
                sharpenAmt: pp.sharpen, debandAmt: pp.deband,
                sigmoidAmt: pp.sigmoid, grainAmt: pp.grain,
                ditherAmt: pp.dither,
                seed: Float(frameIndex % 1024) * 17.0,
                edrMode: edrActive ? 1 : 0, // SDR gamma input (graph = SDR root)
                expandPeak: sdrExpansionActive
                    ? sdrExpansion.peak(headroom: edrHeadroom) : 0,
                blurAlpha: blurState?.alpha ?? 0, pad: 0,
                alpha: rootAlpha, useFlow: useFlow ? 1 : 0,
                scaleX: Float(outW) / Float(srcTex.width),
                scaleY: Float(outH) / Float(srcTex.height))
            enc.setComputePipelineState(warpPostPipeline)
            enc.setTexture(upCur, index: 0)
            enc.setTexture(upNext, index: 1)
            enc.setTexture(flowTexture ?? upNext, index: 2)
            enc.setTexture(drawable.texture, index: 3)
            enc.setTexture(blurState?.prev ?? upCur, index: 4)
            enc.setBytes(&uniforms, length: MemoryLayout<WarpPostUniforms>.size, index: 0)
            enc.dispatchThreadgroups(
                MTLSize(width: (outW + 15) / 16, height: (outH + 15) / 16, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.endEncoding()
            if !loggedWarpPost {
                loggedWarpPost = true
                print("RyuMetal graph warp+post fused active \(outW)x\(outH) flow=\(useFlow) (no warpTexture)")
                fflush(stdout)
            }
            return true
        }
        func encodeRootScaler(cmd: MTLCommandBuffer) -> Bool {
            guard !scalerBypass, staticFrame == nil, smoothMode != .off,
                  outputInterpPipeline != nil,
                  let c = curFrame, let n = nextFrameData,
                  !c.isHDR, !n.isHDR, c.width == n.width, c.height == n.height,
                  c.width <= 2560,
                  (effectiveScalerMode == .spatial && scaler != nil)
                   || (effectiveScalerMode == .vtsr && scaler != nil)
                   || ((effectiveScalerMode == .temporal
                        || effectiveScalerMode == .vtsr) && temporalScaler != nil
                       && depthTexture != nil && motionTexture != nil)
            else { return false }
            let interval = n.pts - c.pts
            guard interval > 0.001 && interval < 0.25 else { return false }
            // Base BGRA textures for both real frames.
            var curBase: MTLTexture? = nil
            var nextBase: MTLTexture? = nil
            if c.planarSDR, n.planarSDR,
               let yTexture, let uvTexture, let nextYTexture, let nextUVTexture,
               sdrPlanarPipeline != nil {
                ensureBGRAtexture(&hdrOutTexture, width: srcTex.width, height: srcTex.height)
                ensureBGRAtexture(&hdrNextTexture, width: srcTex.width, height: srcTex.height)
                if let hdrOutTexture, let hdrNextTexture {
                    if sdrConvertedCurPTS != c.pts {
                        sdrConvertedCurPTS = c.pts
                        encodeSDRPlanar(cmd, y: yTexture, uv: uvTexture,
                                        out: hdrOutTexture, frame: c)
                    }
                    if sdrConvertedNextPTS != n.pts {
                        sdrConvertedNextPTS = n.pts
                        encodeSDRPlanar(cmd, y: nextYTexture, uv: nextUVTexture,
                                        out: hdrNextTexture, frame: n)
                    }
                    curBase = hdrOutTexture; nextBase = hdrNextTexture
                }
            } else if !c.planarSDR, !n.planarSDR,
                      srcTex.pixelFormat == .bgra8Unorm,
                      let nextTexture, nextTexture.pixelFormat == .bgra8Unorm {
                curBase = srcTex; nextBase = nextTexture
            }
            guard let curBase, let nextBase else { return false }
            // Cache identity: any change invalidates both slots.
            let key = "\(seekGeneration)|\(srcTex.width)x\(srcTex.height)"
                + "|\(outW)x\(outH)|\(effectiveScalerMode)"
                + "|\(postProfile.params.chroma)"
            if key != upscaledCacheKey {
                upscaledCacheKey = key
                upscaledCurPTS = -1; upscaledNextPTS = -1
                chromaCurPTS = -1; chromaNextPTS = -1
                if effectiveScalerMode == .temporal { needsTemporalReset = true }
            }
            // VT-SR feeds on original NV12 (ML chroma), so
            // the Anime chroma pre-pass would be wasted work.
            let amt: Float = effectiveScalerMode == .vtsr
                ? 0 : postProfile.params.chroma
            // Cur before next: Temporal accumulation in PTS order.
            guard let curIn = chromaCached(cmd: cmd, frame: c, base: curBase,
                                        amt: amt, next: false),
               let nextIn = chromaCached(cmd: cmd, frame: n, base: nextBase,
                                         amt: amt, next: true),
               let upCur = upscaledCached(cmd: cmd, frame: c, input: curIn,
                                          outW: outW, outH: outH, next: false),
               let upNext = upscaledCached(cmd: cmd, frame: n, input: nextIn,
                                           outW: outW, outH: outH, next: true) else { return false }
            // Alpha on the vsync grid, monotonic within pair
            // (same rule as the old interp path).
            let steps = max(1, Int((interval / refreshInterval).rounded()))
            let k = Int(((clock - c.pts) / refreshInterval).rounded())
            var alphaD = Double(min(steps, max(0, k))) / Double(steps)
            if let lp = lastAlphaPair, lp == (c.pts, n.pts),
               !(player?.isPaused ?? true),
               alphaD <= lastAlpha, lastAlpha < 1 {
                alphaD = min(1, lastAlpha + 1.0 / Double(steps))
            }
            lastAlphaPair = (c.pts, n.pts); lastAlpha = alphaD
            var alpha = Float(alphaD)
            if pairCut { alpha = alpha < 0.5 ? 0 : 1 }
            rootPair = (c, n)
            rootUpCur = upCur; rootUpNext = upNext
            rootAlpha = alpha; rootAmt = amt
            return true
        }
        func encodeRootWarp(cmd: MTLCommandBuffer, usePool: Bool,
                            graphFused: Bool = false) -> Bool {
            guard let (c, n) = rootPair,
                  let upCur = rootUpCur, let upNext = rootUpNext
            else { return false }
            let alpha = rootAlpha
            let amt = rootAmt
            // Generated modes (VT/RIFE): present the
            // nearest generated phase; alpha edges use the
            // cached upscaled real frames. Cache miss /
            // unavailable / error falls through to the warp
            // below: Blend normally, Flow only if the
            // generated path hard-failed (maybeComputeFlow
            // gate) -- Vision flow no longer runs behind a
            // working VT/RIFE.
            if isGeneratedMode, !pairCut, alpha > 0.001, alpha < 0.999 {
                var generatedInput: MTLTexture? = nil
                if alpha < 0.125 {
                    generatedInput = upCur
                } else if alpha > 0.875 {
                    generatedInput = upNext
                } else {
                    let genKey = genKey(c, n)
                    genLock.lock()
                    let buffers = genCache[genKey]
                    genLock.unlock()
                    if let buffers, buffers.count == 3 {
                        // Nearest phase: .2->.25 .4/.6->.5 .8->.75
                        let phaseIdx = alpha < 0.375 ? 0 : alpha < 0.625 ? 1 : 2
                        // Buffer dims: VT may generate at
                        // <=1920 wide from a wider source.
                        let genW = CVPixelBufferGetWidth(buffers[phaseIdx])
                        let genH = CVPixelBufferGetHeight(buffers[phaseIdx])
                        let upKey = "\(genKey)|\(genW)x\(genH)|\(outW)x\(outH)|\(amt)"
                        if upKey != genUpscaledKey {
                            genUpscaledKey = upKey
                            genUpscaledTextures = [nil, nil, nil]
                        }
                        if let cached = genUpscaledTextures[phaseIdx],
                           cached.width == outW, cached.height == outH {
                            generatedInput = cached
                        } else if let genTex = generatedSDRTexture(
                            cmd: cmd, c: c, n: n, alpha: alpha) {
                            // Chroma (Anime) then Spatial
                            // upscale once per phase per pair;
                            // Spatial avoids polluting the
                            // Temporal history with generated
                            // frames. CVTexture ref is kept
                            // alive by the command buffer's
                            // retained pixel buffers below via
                            // genCache (buffers stay cached).
                            var scalerIn = genTex
                            var chromaOK = true
                            if amt > 0 {
                                if genChromaTexture == nil
                                    || genChromaTexture!.width != genW
                                    || genChromaTexture!.height != genH {
                                    genChromaTexture = makeBGRAtexture(
                                        width: genW, height: genH)
                                }
                                if let genChromaTexture, let chromaPipeline,
                                   let enc = cmd.makeComputeCommandEncoder() {
                                    var a = amt
                                    enc.setComputePipelineState(chromaPipeline)
                                    enc.setTexture(genTex, index: 0)
                                    enc.setTexture(genChromaTexture, index: 1)
                                    enc.setBytes(&a, length: MemoryLayout<Float>.size, index: 0)
                                    enc.dispatchThreads(
                                        MTLSize(width: genW, height: genH, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                                    enc.endEncoding()
                                    scalerIn = genChromaTexture
                                } else { chromaOK = false }
                            }
                            if chromaOK,
                               let slot = encodeVTSpatial(
                                cmd: cmd, input: scalerIn,
                                outW: outW, outH: outH,
                                existing: nil) {
                                    genUpscaledTextures[phaseIdx] = slot
                                    generatedInput = slot
                                    // Keep CVMetalTexture + pixel
                                    // buffers alive until GPU done
                                    let retainedBuffers = buffers
                                    cmd.addCompletedHandler { _ in
                                        _ = retainedBuffers
                                    }
                            }
                        }
                    } else {
                        maybeComputeGenerated()
                    }
                }
                if let generatedInput {
                    rootPostInput = generatedInput
                    rootDone = true
                    rootPathActive = true
                }
            }
            if !rootDone, graphFused, warpPostPipeline != nil {
                // Defer warp into the warp+post node: it samples
                // upCur/upNext/flow directly, no warpTexture pass.
                // Generated-phase hits above already set rootDone
                // with a real post input and keep plain post.
                rootWarpFusedPending = true
                rootDone = true
                rootPathActive = true
            }
            if !rootDone {
                if usePool {
                    // Graph path: warp texture from the pool, released
                    // back after the post node has been committed.
                    graphPooledWarp = frameGraph.acquireTexture(
                        device: device, width: outW, height: outH,
                        format: .bgra8Unorm)
                    warpTexture = graphPooledWarp
                        ?? makeBGRAtexture(width: outW, height: outH)
                } else if warpTexture == nil || warpTexture!.width != outW
                            || warpTexture!.height != outH {
                    warpTexture = makeBGRAtexture(width: outW, height: outH)
                }
            }
            if !rootDone, let warpTexture, let outputInterpPipeline,
               let enc = cmd.makeComputeCommandEncoder() {
                struct OutInterpUniforms { var alpha: Float; var useFlow: Int32
                                           var flowScale: Float; var flowSign: Float
                                           var scaleX: Float; var scaleY: Float
                                           var pad0: Float; var pad1: Float }
                let useFlow = (isFlowMode || isGeneratedMode) && flowTexture != nil
                    && flowReadyPair != nil
                    && flowReadyPair! == (c.pts, n.pts) && !pairCut
                var u = OutInterpUniforms(
                    alpha: alpha, useFlow: useFlow ? 1 : 0,
                    flowScale: 4.0, flowSign: -1.0,
                    scaleX: Float(outW) / Float(srcTex.width),
                    scaleY: Float(outH) / Float(srcTex.height),
                    pad0: 0, pad1: 0)
                enc.setComputePipelineState(outputInterpPipeline)
                enc.setTexture(upCur, index: 0)
                enc.setTexture(upNext, index: 1)
                enc.setTexture(flowTexture ?? upNext, index: 2)
                enc.setTexture(warpTexture, index: 3)
                enc.setBytes(&u, length: MemoryLayout<OutInterpUniforms>.size, index: 0)
                enc.dispatchThreads(MTLSize(width: outW, height: outH, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                enc.endEncoding()
                rootPostInput = warpTexture
                rootDone = true
                rootPathActive = true
                if !loggedRootPath {
                    loggedRootPath = true
                    print("RyuMetal root path: cached upscale \(srcTex.width)x\(srcTex.height)->\(outW)x\(outH) + output warp flow=\(useFlow)")
                    fflush(stdout)
                }
            }
            return rootDone
        }
        // Frame graph candidate mirrors encodeRootScaler's guard
        // (keep in sync; a drift only costs a failed node + fallback).
        // HDR / bypass / static / Smooth Off never enter: old path.
        let graphCandidate: Bool = {
            guard graphEnabled, !scalerBypass, staticFrame == nil,
                  smoothMode != .off, outputInterpPipeline != nil,
                  let c = curFrame, let n = nextFrameData,
                  !c.isHDR, !n.isHDR, c.width == n.width,
                  c.height == n.height, c.width <= 2560
            else { return false }
            return (effectiveScalerMode == .spatial && scaler != nil)
                || (effectiveScalerMode == .vtsr && scaler != nil)
                || ((effectiveScalerMode == .temporal
                     || effectiveScalerMode == .vtsr)
                    && temporalScaler != nil
                    && depthTexture != nil && motionTexture != nil)
        }()
        if graphCandidate, let fresh = queue.makeCommandBuffer() {
            // One plan for the whole SDR chain. scaler+warp execute
            // now; warp+post+blur execute at the post point below, after
            // the existing middle segment (frameIndex, postInput
            // selection) which is a no-op when rootDone. blurMix is
            // fused into post (mix already in the post kernel): the
            // executor skips it; blurAccum still runs as its own node.
            var graphNodes: [GraphNode] = [
                GraphNode(name: "scaler", inputs: ["srcCur", "srcNext"],
                          outputs: ["upCur", "upNext"],
                          fusableWithNext: false, fusedInto: nil,
                          cost: 0.45, quality: 1,
                          execute: { nodeCmd in
                              encodeRootScaler(cmd: nodeCmd) }),
                // Warp prepare: generated-phase selection, or defer
                // to the fused warp+post kernel (no warpTexture).
                // Its own buffer only carries generated-phase work;
                // the warp math itself is inside warp+post.
                GraphNode(name: "warp", inputs: ["upCur", "upNext", "flow"],
                          outputs: ["warpOut"],
                          fusableWithNext: true, fusedInto: nil,
                          cost: 0.20, quality: 0.95,
                          execute: { nodeCmd in
                              encodeRootWarp(cmd: nodeCmd, usePool: true,
                                             graphFused: true) }),
                GraphNode(name: "warp+post",
                          inputs: ["warpOut", "upCur", "upNext", "flow", "blurPrev"],
                          outputs: ["drawable"],
                          fusableWithNext: blurState != nil, fusedInto: nil,
                          cost: 0.42, quality: 1,
                          execute: { nodeCmd in
                              if rootWarpFusedPending {
                                  graphPostEncoded = encodeWarpPost(cmd: nodeCmd)
                                  if graphPostEncoded { return true }
                                  // Fused encode failed: plain post on
                                  // upCur is wrong picture; report miss
                                  // so blurAccum reseeds, next draw retries.
                                  return false
                              }
                              guard let postInput = rootPostInput
                              else { return false }
                              graphPostEncoded = encodePost(
                                  cmd: nodeCmd, postInput: postInput)
                              return graphPostEncoded }),
            ]
            if let blurState {
                graphNodes.append(GraphNode(
                    name: "blurMix", inputs: ["warpOut", "blurPrev"],
                    outputs: ["drawableBlurred"],
                    fusableWithNext: false, fusedInto: "warp+post",
                    cost: 0, quality: 1,
                    execute: { _ in true })) // never runs: fused into post
                graphNodes.append(GraphNode(
                    name: "blurAccum", inputs: ["drawableBlurred"],
                    outputs: ["accumNext"],
                    fusableWithNext: false, fusedInto: nil,
                    cost: 0.05, quality: 1,
                    execute: { nodeCmd in
                        if graphPostEncoded {
                            self.encodeAccumUpdate(
                                cmd: nodeCmd, drawable: drawable.texture,
                                offX: offX, offY: offY,
                                outW: outW, outH: outH, state: blurState)
                            return true
                        }
                        self.accumValid = false // reseed next draw
                        return false
                    }))
            }
            let graphPlan = frameGraph.plan(graphNodes)
            // Commit prep (letterbox clear etc.) before node buffers:
            // same queue, so commit order is GPU order and the clear
            // cannot land after post. Tail work encodes into fresh.
            graphAccounting = true
            if stageTiming {
                commitStage(final: false) // currentStage == "prep"
            } else {
                let prep = cmd
                prep.addCompletedHandler { [weak self] b in
                    let ms = (b.gpuEndTime - b.gpuStartTime) * 1000
                    guard let self, ms >= 0, ms < 1000 else { return }
                    self.gpuStatsLock.lock()
                    stageBox.totalMs += ms
                    self.gpuStatsLock.unlock()
                }
                prep.commit()
            }
            cmd = fresh
            graphActiveThisDraw = true
            frameGraph.execute(
                graphPlan.filter { $0.name == "scaler" || $0.name == "warp" },
                queue: queue, onNodeMs: graphNodeMs)
            graphActiveThisDraw = false
            frameGraph.noteActive(rootDone)
            if rootDone {
                graphRemaining = graphPlan.filter {
                    $0.name != "scaler" && $0.name != "warp" }
                currentStage = "post"
            } else {
                // Node miss (interval/base/cache): old multi-pass
                // path continues below in cmd, exactly as before.
                if let graphPooledWarp {
                    frameGraph.releaseTexture(graphPooledWarp)
                    warpTexture = nil
                }
                currentStage = "warp"
            }
        } else {
            if graphEnabled { frameGraph.noteActive(false) }
            rotateStage("scaler") // root cached convert/chroma/upscale
            if encodeRootScaler(cmd: cmd) {
                rotateStage("warp") // root warp / generated phase
                _ = encodeRootWarp(cmd: cmd, usePool: false)
            }
        }

        // Fused HDR tone-map + post: one kernel straight to drawable.
        // Eligible: HDR (planar P010 or RGBA16) + scaler bypass + Smooth
        // Off, or Blend with a planar next frame (blend in encoded domain,
        // tone-map once). Scaler-on (1080p upscale) and Flow keep the
        // existing multi-pass path. Chroma pass never runs at this size
        // (>2560 guard) or profile, so nothing is skipped by fusing.
        var fusedDone = false
        let chromaWouldRun = postProfile.params.chroma > 0 && srcTex.width <= 2560
        if scalerBypass, !chromaWouldRun, let c = curFrame,
           c.planarHDR || srcTex.pixelFormat == .rgba16Unorm {
            // alpha on the same vsync grid as the interp path below
            var fusedAlpha: Float = 0
            var blendNext: VideoFrame? = nil
            if smoothMode == .blend, let n = nextFrameData, n.planarHDR, c.planarHDR,
               nextYTexture != nil, nextUVTexture != nil {
                let interval = n.pts - c.pts
                if interval > 0.001 && interval < 0.25 {
                    let steps = max(1, Int((interval / refreshInterval).rounded()))
                    let k = Int(((clock - c.pts) / refreshInterval).rounded())
                    var alphaD = Double(min(steps, max(0, k))) / Double(steps)
                    if let lp = lastAlphaPair, lp == (c.pts, n.pts), !(player?.isPaused ?? true),
                       alphaD <= lastAlpha, lastAlpha < 1 {
                        alphaD = min(1, lastAlpha + 1.0 / Double(steps))
                    }
                    lastAlphaPair = (c.pts, n.pts); lastAlpha = alphaD
                    fusedAlpha = Float(alphaD)
                    if pairCut { fusedAlpha = fusedAlpha < 0.5 ? 0 : 1 }
                    blendNext = n
                }
            }
            if smoothMode == .off || blendNext != nil {
                struct FusedUniforms { var offset: SIMD2<Int32>; var outSize: SIMD2<Int32>
                                       var sharpenAmt: Float; var debandAmt: Float
                                       var sigmoidAmt: Float; var grainAmt: Float
                                       var ditherAmt: Float; var seed: Float
                                       var alpha: Float; var pad0: Float
                                       var pad1: Float; var pad2: Float }
                // layout: int2+int2+10*float = 56 bytes, mirrors Metal struct
                let pp = effectivePostParams
                var fu = FusedUniforms(offset: SIMD2<Int32>(Int32(offX), Int32(offY)),
                                       outSize: SIMD2<Int32>(Int32(outW), Int32(outH)),
                                       sharpenAmt: pp.sharpen, debandAmt: pp.deband,
                                       sigmoidAmt: pp.sigmoid, grainAmt: pp.grain,
                                       ditherAmt: pp.dither,
                                       seed: Float((frameIndex + 1) % 1024) * 17.0,
                                       alpha: fusedAlpha,
                                       pad0: edrActive ? 1 : 0, // applyPost EDR linear flag
                                       pad1: blurState?.alpha ?? 0, pad2: 0) // pad1 = blur alpha
                let hdrData = hdrUniformData(frame: fusedAlpha >= 0.999 ? (blendNext ?? c) : c, updateSmoothing: true)
                rotateStage("post") // fused tone-map + post + blur
                if let enc = cmd.makeComputeCommandEncoder() {
                    var encoded = false
                    if c.planarHDR, let yTexture, let uvTexture {
                        if let blendNext, fusedAlpha > 0.001, fusedAlpha < 0.999,
                           let hdrPlanarBlendPostPipeline,
                           let nextYTexture, let nextUVTexture {
                            enc.setComputePipelineState(hdrPlanarBlendPostPipeline)
                            enc.setTexture(yTexture, index: 0); enc.setTexture(uvTexture, index: 1)
                            enc.setTexture(nextYTexture, index: 2); enc.setTexture(nextUVTexture, index: 3)
                            enc.setTexture(drawable.texture, index: 4)
                            encoded = true
                            _ = blendNext
                        } else if let hdrPlanarPostPipeline {
                            // alpha 0/1 (or Smooth Off): single frame; at
                            // alpha 1 the next frame is the picture
                            let useNext = fusedAlpha >= 0.999 && nextYTexture != nil && nextUVTexture != nil
                            enc.setComputePipelineState(hdrPlanarPostPipeline)
                            enc.setTexture(useNext ? nextYTexture! : yTexture, index: 0)
                            enc.setTexture(useNext ? nextUVTexture! : uvTexture, index: 1)
                            enc.setTexture(drawable.texture, index: 2)
                            encoded = true
                        }
                    } else if srcTex.pixelFormat == .rgba16Unorm, let hdrPostPipeline {
                        enc.setComputePipelineState(hdrPostPipeline)
                        enc.setTexture(srcTex, index: 0)
                        enc.setTexture(drawable.texture, index: 1)
                        encoded = true
                    }
                    if encoded {
                        enc.setTexture(blurState?.prev ?? drawable.texture, index: 5)
                        hdrData.withUnsafeBytes { raw in
                            enc.setBytes(raw.baseAddress!, length: hdrData.count, index: 0)
                        }
                        enc.setBytes(&fu, length: MemoryLayout<FusedUniforms>.size, index: 1)
                        enc.dispatchThreads(MTLSize(width: outW, height: outH, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                        fusedDone = true
                    }
                    enc.endEncoding()
                }
            }
        }
        // frame interpolation (Smooth): generate intermediate frame at clock
        var baseTex = srcTex
        var interpAlpha: Float = 0
        var vtGeneratedDone = false // VT phase in baseTex (may be downscaled)
        // Fused interp+chroma eligibility: SDR source below output
        // (scaler on, any resolution), Anime chroma, scaler-input
        // texture ready. HDR and no-chroma profiles keep separate
        // passes; alpha 0|1 (incl. scene-cut snap) has no interp to
        // fuse, so chroma runs alone as before.
        var fusedInterpChromaDone = false
        let fusedChromaAmt: Float? = (!rootDone && !fusedDone && !scalerBypass && staticFrame == nil
            && postProfile.params.chroma > 0 && srcTex.width <= 2560
            && curFrame?.isHDR != true && nextFrameData?.isHDR != true
            && fusedInterpChromaPipeline != nil
            && chromaTexture != nil
            && chromaTexture!.width == srcTex.width
            && chromaTexture!.height == srcTex.height)
            ? postProfile.params.chroma : nil
        if !rootDone, !fusedDone { rotateStage("warp") } // interp / VT phase
        if !rootDone, !fusedDone, smoothMode != .off, let c = curFrame, let n = nextFrameData,
           c.planarSDR || !n.planarSDR, c.planarHDR || !n.planarHDR,
           let nextTexture, interpPipeline != nil {
            let interval = n.pts - c.pts
            if interval > 0.001 && interval < 0.25 {
                // Quantize to the vsync grid: 24fps at 120Hz = exactly
                // 5 steps (alpha 0,.2,.4,.6,.8,1). k counts refresh ticks
                // since cur frame PTS; alpha 0 snaps at exact frame PTS.
                let steps = max(1, Int((interval / refreshInterval).rounded()))
                let k = Int(((clock - c.pts) / refreshInterval).rounded())
                var alphaD = Double(min(steps, max(0, k))) / Double(steps)
                // Monotonic within a pair: never repeat/go backwards
                // (duplicate draw or clock step) unless paused.
                if let lp = lastAlphaPair, lp == (c.pts, n.pts), !(player?.isPaused ?? true),
                   alphaD <= lastAlpha, lastAlpha < 1 {
                    alphaD = min(1, lastAlpha + 1.0 / Double(steps))
                }
                lastAlphaPair = (c.pts, n.pts); lastAlpha = alphaD
                if alphaLogCount < 24 {
                    alphaLogCount += 1
                    print(String(format: "RyuMetal alpha pres=%.4f pair=%.4f-%.4f k=%d/%d alpha=%.3f refresh=%.2fms%@",
                                 clock, c.pts, n.pts, k, steps, alphaD,
                                 refreshInterval * 1000, pairCut ? " cut" : ""))
                    fflush(stdout)
                }
                var alpha = Float(alphaD)
                if pairCut { alpha = alpha < 0.5 ? 0 : 1 } // scene cut: snap, no blend
                interpAlpha = alpha
                // Planar HDR/SDR blends after conversion (below), not on Y plane.
                if c.planarHDR || c.planarSDR {
                    // handled in HDR/SDR planar branch
                } else if alpha > 0.001 && alpha < 0.999 {
                    var genDone = false
                    if smoothMode == .vt, !c.isHDR,
                       let genTex = generatedSDRTexture(cmd: cmd, c: c, n: n, alpha: alpha) {
                        baseTex = genTex // VT generated -> scaler/post below
                        genDone = true; vtGeneratedDone = true
                    } else if interpTexture == nil || interpTexture!.width != srcTex.width
                        || interpTexture!.height != srcTex.height
                        || interpTexture!.pixelFormat != srcTex.pixelFormat {
                        let iDesc = MTLTextureDescriptor.texture2DDescriptor(
                            pixelFormat: srcTex.pixelFormat, width: srcTex.width, height: srcTex.height, mipmapped: false)
                        iDesc.usage = [.shaderRead, .shaderWrite]
                        iDesc.storageMode = .private
                        interpTexture = device.makeTexture(descriptor: iDesc)
                    }
                    let useFlow = (isFlowMode || isGeneratedMode) && flowTexture != nil
                        && flowReadyPair != nil && flowReadyPair! == (c.pts, n.pts) && !pairCut
                    if genDone {
                        // VT frame already in baseTex; skip Blend/Flow
                    } else if let fusedChromaAmt, let chromaTexture,
                       encodeInterp(cmd: cmd, prev: srcTex, next: nextTexture,
                                    flow: flowTexture ?? nextTexture, alpha: alpha,
                                    useFlow: useFlow, fusedChromaAmt: fusedChromaAmt,
                                    out: chromaTexture) {
                        baseTex = chromaTexture // scaler input, chroma already applied
                        fusedInterpChromaDone = true
                    } else if let interpTexture,
                              encodeInterp(cmd: cmd, prev: srcTex, next: nextTexture,
                                           flow: flowTexture ?? nextTexture, alpha: alpha,
                                           useFlow: useFlow, fusedChromaAmt: nil,
                                           out: interpTexture) {
                        baseTex = interpTexture
                    }
                } else if alpha >= 0.999 {
                    baseTex = nextTexture
                }
            }
        }
        // HDR planar (P010): YUV->RGB2020 + RPU tone map in one pass.
        // Smooth VT: generated P010 -> same tone-map. Else Blend:
        // tone-map cur+next, blend BGRA (Flow capped at 4K).
        if !rootDone, !fusedDone { rotateStage("post") } // planar convert / tone-map / chroma
        var vtHDRDone = false
        if !rootDone, !fusedDone, smoothMode == .vt,
           interpAlpha > 0.001, interpAlpha < 0.999, !pairCut,
           let c = curFrame, c.isHDR, let n = nextFrameData, n.isHDR {
            if let cached = cachedGenUpscaled(
                c: c, n: n, alpha: interpAlpha, outW: outW, outH: outH,
                format: hdrIntermediateFormat) {
                baseTex = cached; vtHDRDone = true
            } else {
                vtHDRDone = generatedHDRTexture(cmd: cmd, c: c, n: n,
                                                alpha: interpAlpha, out: &interpTexture)
                if vtHDRDone, let interpTexture { baseTex = interpTexture }
            }
        }
        if !rootDone, !fusedDone, !vtHDRDone, curFrame?.planarHDR == true, let yTexture, let uvTexture, hdrPlanarPipeline != nil {
            // EDR: rgba16Float linear intermediate; SDR: bgra8 gamma.
            func ensureBGRA(_ tex: inout MTLTexture?) {
                self.ensureTexture(&tex, format: self.hdrIntermediateFormat,
                                   width: srcTex.width, height: srcTex.height)
            }
            // Carry: previous pair's next was tone-mapped into
            // hdrNextTexture (Blend-miss draws); when it becomes cur,
            // swap slots instead of re-encoding a full-4K tone-map.
            if tonemappedCurPTS != curFrame!.pts,
               tonemappedNextPTS == curFrame!.pts,
               hdrNextTexture != nil,
               hdrNextTexture!.width == srcTex.width,
               hdrNextTexture!.height == srcTex.height,
               hdrNextTexture!.pixelFormat == hdrIntermediateFormat {
                swap(&hdrOutTexture, &hdrNextTexture)
                tonemappedCurPTS = curFrame!.pts
                tonemappedNextPTS = -1
            }
            ensureBGRA(&hdrOutTexture)
            if let hdrOutTexture {
                if tonemappedCurPTS != curFrame!.pts {
                    tonemappedCurPTS = curFrame!.pts
                    encodeHDRPlanar(cmd, y: yTexture, uv: uvTexture, out: hdrOutTexture,
                                    frame: curFrame, updateSmoothing: true)
                }
                baseTex = hdrOutTexture
                if smoothMode != .off, interpAlpha > 0.001,
                   let n = nextFrameData, n.planarHDR,
                   let nextYTexture, let nextUVTexture {
                    ensureBGRA(&hdrNextTexture)
                    if let hdrNextTexture {
                        if tonemappedNextPTS != n.pts {
                            tonemappedNextPTS = n.pts
                            encodeHDRPlanar(cmd, y: nextYTexture, uv: nextUVTexture,
                                            out: hdrNextTexture, frame: n, updateSmoothing: false)
                        }
                        if interpAlpha >= 0.999 {
                            baseTex = hdrNextTexture
                        } else if let interpPipeline {
                            ensureBGRA(&interpTexture)
                            if let interpTexture, let enc = cmd.makeComputeCommandEncoder() {
                                struct InterpUniforms { var alpha: Float; var useFlow: Int32; var flowScale: Float; var flowSign: Float }
                                var uniforms = InterpUniforms(alpha: interpAlpha, useFlow: 0, flowScale: 4.0, flowSign: -1.0)
                                enc.setComputePipelineState(interpPipeline)
                                enc.setTexture(hdrOutTexture, index: 0)
                                enc.setTexture(hdrNextTexture, index: 1)
                                enc.setTexture(hdrNextTexture, index: 2)
                                enc.setTexture(interpTexture, index: 3)
                                enc.setBytes(&uniforms, length: MemoryLayout<InterpUniforms>.size, index: 0)
                                enc.dispatchThreads(MTLSize(width: srcTex.width, height: srcTex.height, depth: 1),
                                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                                enc.endEncoding()
                                baseTex = interpTexture
                            }
                        }
                    }
                }
            }
        }
        // Zero-copy SDR planar (NV12/P010): YUV->BGRA in Metal, cached
        // per PTS; Smooth Blend/Flow then operate on BGRA as before.
        // VT generated BGRA replaces the pair at mid alphas (4K too).
        var vtSDRDone = false
        if !rootDone, !fusedDone, smoothMode == .vt,
           interpAlpha > 0.001, interpAlpha < 0.999, !pairCut,
           let c = curFrame, c.planarSDR, let n = nextFrameData, n.planarSDR {
            if let cached = cachedGenUpscaled(
                c: c, n: n, alpha: interpAlpha, outW: outW, outH: outH,
                format: .bgra8Unorm) {
                baseTex = cached; vtSDRDone = true
            } else if let genTex = generatedSDRTexture(
                cmd: cmd, c: c, n: n, alpha: interpAlpha) {
                baseTex = genTex
                vtSDRDone = true
            }
        }
        if !rootDone, !fusedDone, !vtSDRDone, let c = curFrame, c.planarSDR,
           let yTexture, let uvTexture, sdrPlanarPipeline != nil {
            func ensureBGRA(_ tex: inout MTLTexture?) {
                if tex == nil || tex!.width != srcTex.width || tex!.height != srcTex.height
                    || tex!.pixelFormat != .bgra8Unorm {
                    let d = MTLTextureDescriptor.texture2DDescriptor(
                        pixelFormat: .bgra8Unorm, width: srcTex.width, height: srcTex.height, mipmapped: false)
                    d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
                    tex = self.device.makeTexture(descriptor: d)
                }
            }
            ensureBGRA(&hdrOutTexture)
            if let hdrOutTexture {
                if sdrConvertedCurPTS != c.pts {
                    sdrConvertedCurPTS = c.pts
                    encodeSDRPlanar(cmd, y: yTexture, uv: uvTexture,
                                    out: hdrOutTexture, frame: c)
                }
                baseTex = hdrOutTexture
                if smoothMode != .off, interpAlpha > 0.001,
                   let n = nextFrameData, n.planarSDR,
                   let nextYTexture, let nextUVTexture {
                    ensureBGRA(&hdrNextTexture)
                    if let hdrNextTexture {
                        if sdrConvertedNextPTS != n.pts {
                            sdrConvertedNextPTS = n.pts
                            encodeSDRPlanar(cmd, y: nextYTexture, uv: nextUVTexture,
                                            out: hdrNextTexture, frame: n)
                        }
                        if interpAlpha >= 0.999 {
                            baseTex = hdrNextTexture
                        } else {
                            let useFlow = (isFlowMode || isGeneratedMode) && flowTexture != nil
                                && flowReadyPair != nil && flowReadyPair! == (c.pts, n.pts) && !pairCut
                            if let fusedChromaAmt, let chromaTexture,
                               encodeInterp(cmd: cmd, prev: hdrOutTexture, next: hdrNextTexture,
                                            flow: flowTexture ?? hdrNextTexture, alpha: interpAlpha,
                                            useFlow: useFlow, fusedChromaAmt: fusedChromaAmt,
                                            out: chromaTexture) {
                                baseTex = chromaTexture
                                fusedInterpChromaDone = true
                            } else {
                                ensureBGRA(&interpTexture)
                                if let interpTexture,
                                   encodeInterp(cmd: cmd, prev: hdrOutTexture, next: hdrNextTexture,
                                                flow: flowTexture ?? hdrNextTexture, alpha: interpAlpha,
                                                useFlow: useFlow, fusedChromaAmt: nil,
                                                out: interpTexture) {
                                    baseTex = interpTexture
                                }
                            }
                        }
                    }
                }
            }
        }
        // HDR tone mapping: RGBA16 PQ/HLG -> bgra8 SDR gamma, or
        // rgba16Float EDR linear when the EDR surface is active.
        if !rootDone, !fusedDone, baseTex.pixelFormat == .rgba16Unorm, let hdrPipeline {
            ensureTexture(&hdrOutTexture, format: hdrIntermediateFormat,
                          width: srcTex.width, height: srcTex.height)
            if let hdrOutTexture, let enc = cmd.makeComputeCommandEncoder() {
                enc.setComputePipelineState(hdrPipeline)
                enc.setTexture(baseTex, index: 0)
                enc.setTexture(hdrOutTexture, index: 1)
                let uniformData = hdrUniformData(frame: curFrame, updateSmoothing: true)
                uniformData.withUnsafeBytes { raw in
                    enc.setBytes(raw.baseAddress!, length: uniformData.count, index: 0)
                }
                enc.dispatchThreads(MTLSize(width: srcTex.width, height: srcTex.height, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                enc.endEncoding()
                baseTex = hdrOutTexture
            }
        }
        // chroma reconstruction pre-pass (Anime profile only)
        var scalerInput = baseTex
        if !rootDone, !fusedDone, !fusedInterpChromaDone,
           !(effectiveScalerMode == .vtsr && smoothMode == .off),
           postProfile.params.chroma > 0, srcTex.width <= 2560, baseTex.width == srcTex.width, baseTex.height == srcTex.height, baseTex.pixelFormat == .bgra8Unorm, let chromaPipeline, let chromaTexture,
           let enc = cmd.makeComputeCommandEncoder() {
            var chromaAmt = postProfile.params.chroma
            enc.setComputePipelineState(chromaPipeline)
            enc.setTexture(baseTex, index: 0)
            enc.setTexture(chromaTexture, index: 1)
            enc.setBytes(&chromaAmt, length: MemoryLayout<Float>.size, index: 0)
            enc.dispatchThreads(MTLSize(width: srcTex.width, height: srcTex.height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.endEncoding()
            scalerInput = chromaTexture
        }
        frameIndex += 1
        if !rootDone, !fusedDone { rotateStage("scaler") }
        var postInput = rootPostInput ?? scalerInput // bypass: post samples native input directly
        // Smooth Off + VT-SR: cached NE upscale of the real frame.
        // Miss/rejection leaves nil and the Temporal branch below runs.
        var vtSRPostInput: MTLTexture? = nil
        if !rootDone, !fusedDone, !scalerBypass, smoothMode == .off,
           effectiveScalerMode == .vtsr, staticFrame == nil,
           let c = curFrame, !c.isHDR {
            vtSRPostInput = upscaledCached(cmd: cmd, frame: c,
                                           input: scalerInput,
                                           outW: outW, outH: outH,
                                           next: false)
        }
        if rootDone {
            // warp result already output-sized; post below only
        } else if let vtSRPostInput {
            postInput = vtSRPostInput
        } else if smoothMode == .vt,
                  vtGeneratedDone || vtHDRDone || vtSDRDone,
                  scalerInput.width < srcTex.width
                    || scalerInput.height < srcTex.height,
                  scalerInput.width < outW || scalerInput.height < outH,
                  let c = curFrame, let n = nextFrameData {
            // Downscaled VT phase (<=1920 wide from 4K): Spatial
            // upscale to output once per phase per pair, then post.
            // Main scaler is bypassed at native 4K, hence dedicated.
            let phaseIdx = Self.phaseIndex(interpAlpha)
            let genKey = "vt:\(flowKey((c.pts, n.pts)))"
            let upKey = "\(genKey)|vt|\(scalerInput.width)x\(scalerInput.height)|\(outW)x\(outH)"
            if upKey != genUpscaledKey {
                genUpscaledKey = upKey
                genUpscaledTextures = [nil, nil, nil]
            }
            if let cached = genUpscaledTextures[phaseIdx],
               cached.width == outW, cached.height == outH,
               cached.pixelFormat == scalerInput.pixelFormat {
                postInput = cached
            } else if let slot = encodeVTSpatial(cmd: cmd, input: scalerInput,
                                                 outW: outW, outH: outH,
                                                 existing: nil) {
                genUpscaledTextures[phaseIdx] = slot
                vtUpscaledTexture = slot
                postInput = slot
            }
            // Helper failure: postInput stays the smaller generated
            // frame; post bilinear-samples it at output size.
        } else if scalerBypass {
            // no MetalFX pass at all
        } else if staticFrame == nil,
           effectiveScalerMode == .temporal || effectiveScalerMode == .vtsr,
           let temporalScaler,
           let depthTexture, let motionTexture, let mid = midTexture {
            // Halton(2,3) jitter cycle, centred on 0
            let halton: [(Float, Float)] = [(0.5,0.333),(0.25,0.667),(0.75,0.111),(0.125,0.444),
                                            (0.625,0.778),(0.375,0.222),(0.875,0.556),(0.0625,0.889)]
            let j = halton[frameIndex % halton.count]
            temporalScaler.colorTexture = scalerInput
            temporalScaler.depthTexture = depthTexture
            temporalScaler.motionTexture = motionTexture
            temporalScaler.outputTexture = mid
            temporalScaler.jitterOffsetX = j.0 - 0.5
            temporalScaler.jitterOffsetY = j.1 - 0.5
            temporalScaler.reset = needsTemporalReset
            needsTemporalReset = false
            temporalScaler.encode(commandBuffer: cmd)
            postInput = mid
        } else if let scaler, let mid = midTexture {
            scaler.colorTexture = scalerInput
            scaler.outputTexture = mid
            scaler.encode(commandBuffer: cmd)
            postInput = mid
        } else {
            finishDraw(); return
        }
        var postEncoded = fusedDone
        if let graphRemaining {
            // Graph suffix: warp+post (+ fused blurMix, skipped) and
            // blurAccum as nodes, each with its own command buffer.
            graphActiveThisDraw = true
            frameGraph.execute(graphRemaining, queue: queue,
                               onNodeMs: graphNodeMs)
            graphActiveThisDraw = false
            postEncoded = graphPostEncoded
            if let graphPooledWarp {
                // Post node committed: pooled warp texture can be
                // reused next frame (commit order = GPU order).
                frameGraph.releaseTexture(graphPooledWarp)
                warpTexture = nil
            }
        } else {
            if !fusedDone { rotateStage("post") }
            if !fusedDone {
                postEncoded = encodePost(
                    cmd: cmd, postInput: postInput)
            }
            if let blurState {
                if postEncoded {
                    rotateStage("blur") // accum update only; mix in post
                    encodeAccumUpdate(cmd: cmd, drawable: drawable.texture,
                                      offX: offX, offY: offY,
                                      outW: outW, outH: outH,
                                      state: blurState)
                } else {
                    accumValid = false // no post: reseed next
                }
            }
        }
        if let frameCacheKey {
            // Populate final-frame cache for subsequent identical draws.
            if cachedFrameTexture == nil
                || cachedFrameTexture!.width != drawable.texture.width
                || cachedFrameTexture!.height != drawable.texture.height
                || cachedFrameTexture!.pixelFormat != drawable.texture.pixelFormat {
                let cDesc = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: drawable.texture.pixelFormat,
                    width: drawable.texture.width,
                    height: drawable.texture.height, mipmapped: false)
                cDesc.usage = [.shaderRead, .shaderWrite]
                cDesc.storageMode = .private
                cachedFrameTexture = device.makeTexture(descriptor: cDesc)
            }
            if let cachedFrameTexture, let blit = cmd.makeBlitCommandEncoder() {
                blit.copy(from: drawable.texture, to: cachedFrameTexture)
                blit.endEncoding()
                cachedFrameKey = frameCacheKey
            }
        }
        if screenshotRequested {
            screenshotRequested = false
            let sDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: drawable.texture.pixelFormat,
                width: drawable.texture.width,
                height: drawable.texture.height, mipmapped: false)
            sDesc.usage = [.shaderRead]
            sDesc.storageMode = .shared
            if let shot = device.makeTexture(descriptor: sDesc),
               let blit = cmd.makeBlitCommandEncoder() {
                blit.copy(from: drawable.texture, to: shot)
                blit.endEncoding()
                cmd.addCompletedHandler { [weak self] _ in
                    self?.writeScreenshot(texture: shot)
                }
            }
        }
        hasPresentedGoodFrame = true
        forcePresentAfterSeek = false
        // Keep zero-copy CVMetalTextures + pixel buffers alive until the
        // GPU finishes: slots swap on the next frame advance, which can
        // happen before this command buffer executes.
        let retainedCV = curCVTextures + nextCVTextures
        let retainedPB = [curFrame?.pixelBuffer, nextFrameData?.pixelBuffer]
        if !retainedCV.isEmpty {
            cmd.addCompletedHandler { _ in _ = retainedCV; _ = retainedPB }
        }
        finishDraw()
    }
    func writeScreenshot(texture: MTLTexture) {
        let w = texture.width, h = texture.height
        var data = Data(count: w * h * 4)
        if texture.pixelFormat == .rgba16Float {
            // EDR drawable: linear half floats -> SDR gamma PNG
            // (highlights clamp at SDR white in the still).
            var raw16 = Data(count: w * h * 8)
            raw16.withUnsafeMutableBytes { raw in
                texture.getBytes(raw.baseAddress!, bytesPerRow: w * 8,
                                 from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
            }
            raw16.withUnsafeBytes { src in
                data.withUnsafeMutableBytes { dst in
                    let sp = src.baseAddress!.assumingMemoryBound(to: Float16.self)
                    let dp = dst.baseAddress!.assumingMemoryBound(to: UInt8.self)
                    for i in 0..<(w * h) {
                        for ch in 0..<3 {
                            let lin = max(0, Float(sp[i * 4 + ch]))
                            let gamma = pow(min(lin, 1), 1.0 / 2.2)
                            dp[i * 4 + ch] = UInt8(min(255, gamma * 255))
                        }
                        dp[i * 4 + 3] = 255
                    }
                }
            }
            // data is now RGBA; skip the BGRA swap below via flag
            writeScreenshotPNG(data: data, width: w, height: h, swapRB: false)
            return
        }
        data.withUnsafeMutableBytes { raw in
            texture.getBytes(raw.baseAddress!, bytesPerRow: w * 4,
                             from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        }
        writeScreenshotPNG(data: data, width: w, height: h, swapRB: true)
    }
    func writeScreenshotPNG(data: Data, width w: Int, height h: Int, swapRB: Bool) {
        var data = data
        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bitmapFormat: [],
            bytesPerRow: w * 4, bitsPerPixel: 32) else { return }
        data.withUnsafeMutableBytes { raw in
            let p = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            if swapRB { // BGRA -> RGBA byte order
                for i in stride(from: 0, to: w * h * 4, by: 4) { swap(&p[i], &p[i + 2]) }
            }
            memcpy(rep.bitmapData!, p, w * h * 4)
        }
        guard let png = rep.representation(using: .png, properties: [:]) else { return }
        let fmt = DateFormatter(); fmt.dateFormat = "yyyyMMdd-HHmmss"
        let name = "RyuMetal-\(fmt.string(from: Date())).png"
        let url = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Desktop").appendingPathComponent(name)
        try? png.write(to: url)
        DispatchQueue.main.async { [weak self] in self?.onOSD?("Screenshot: \(name)") }
        print("RyuMetal screenshot \(url.path)"); fflush(stdout)
    }
}

// MARK: - Controls UI (mpv OSC style, mouse-only)
final class SeekBarView: NSView {
    var maxValue: Double = 1 { didSet { if maxValue != oldValue { needsDisplay = true } } }
    var value: Double = 0 {
        didSet {
            // Tick sets this 4Hz even when paused/unchanged; redraw
            // only when the knob would actually move (~0.5px).
            let px = bounds.width > 0 && maxValue > 0
                ? abs(value - oldValue) / maxValue * Double(bounds.width) : 1
            if px > 0.5 || isDragging { needsDisplay = true }
        }
    }
    var isDragging = false
    var chapterStarts: [Double] = [] { didSet { if chapterStarts != oldValue { needsDisplay = true } } }
    var onSeek: ((Double) -> Void)?
    var onHover: ((Double?, CGFloat) -> Void)? // time, x in bar coords
    var onActivity: (() -> Void)?
    private var hovering = false
    override var intrinsicContentSize: NSSize { NSSize(width: NSView.noIntrinsicMetric, height: 16) }
    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        for area in trackingAreas { removeTrackingArea(area) }
        addTrackingArea(NSTrackingArea(rect: bounds,
            options: [.mouseEnteredAndExited, .mouseMoved, .activeInKeyWindow, .inVisibleRect],
            owner: self, userInfo: nil))
    }
    private func time(at event: NSEvent) -> Double {
        let p = convert(event.locationInWindow, from: nil)
        let f = bounds.width > 0 ? min(1, max(0, p.x / bounds.width)) : 0
        return f * maxValue
    }
    override func mouseEntered(with event: NSEvent) { hovering = true; needsDisplay = true; onActivity?() }
    override func mouseExited(with event: NSEvent) { hovering = false; needsDisplay = true; onHover?(nil, 0) }
    override func mouseMoved(with event: NSEvent) {
        onActivity?()
        let p = convert(event.locationInWindow, from: nil)
        onHover?(time(at: event), p.x)
    }
    override func mouseDown(with event: NSEvent) {
        isDragging = true; onActivity?()
        value = time(at: event)
    }
    override func mouseDragged(with event: NSEvent) {
        value = time(at: event)
        let p = convert(event.locationInWindow, from: nil)
        onHover?(value, p.x)
    }
    override func mouseUp(with event: NSEvent) {
        isDragging = false
        value = time(at: event)
        onSeek?(value)
    }
    override func draw(_ dirtyRect: NSRect) {
        let trackH: CGFloat = hovering || isDragging ? 5 : 3
        let y = (bounds.height - trackH) / 2
        let track = NSRect(x: 0, y: y, width: bounds.width, height: trackH)
        NSColor.white.withAlphaComponent(0.25).setFill()
        NSBezierPath(roundedRect: track, xRadius: trackH / 2, yRadius: trackH / 2).fill()
        let f = maxValue > 0 ? min(1, max(0, value / maxValue)) : 0
        let prog = NSRect(x: 0, y: y, width: bounds.width * CGFloat(f), height: trackH)
        NSColor.white.withAlphaComponent(0.95).setFill()
        NSBezierPath(roundedRect: prog, xRadius: trackH / 2, yRadius: trackH / 2).fill()
        // Chapter ticks on top of track/progress
        if maxValue > 0 {
            NSColor.white.withAlphaComponent(0.9).setFill()
            for start in chapterStarts where start > 0.5 && start < maxValue {
                let x = bounds.width * CGFloat(start / maxValue)
                NSRect(x: x - 1, y: bounds.height / 2 - 5, width: 2, height: 10).fill()
            }
        }
        if hovering || isDragging {
            let r: CGFloat = 6
            let knob = NSRect(x: bounds.width * CGFloat(f) - r, y: bounds.height / 2 - r,
                              width: r * 2, height: r * 2)
            NSColor.white.setFill()
            NSBezierPath(ovalIn: knob).fill()
        }
    }
}

final class ControlsBar: NSView {
    var onMouseActivity: (() -> Void)?
    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor.black.withAlphaComponent(0.55).cgColor
        appearance = NSAppearance(named: .darkAqua)
    }
    required init?(coder: NSCoder) { fatalError("no coder") }
    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        for area in trackingAreas { removeTrackingArea(area) }
        addTrackingArea(NSTrackingArea(rect: bounds,
                                       options: [.mouseEnteredAndExited, .mouseMoved, .activeInKeyWindow, .inVisibleRect],
                                       owner: self, userInfo: nil))
    }
    override func mouseMoved(with event: NSEvent) { onMouseActivity?() }
    override func mouseEntered(with event: NSEvent) { onMouseActivity?() }
    override func mouseDown(with event: NSEvent) { onMouseActivity?() }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

// Smooth button: left-click cycles Off->Blend->Flow->VT->RIFE->Off,
// right-click jumps straight to Off in one click from any state.
final class SmoothButton: NSButton {
    var onRightClick: (() -> Void)?
    override func rightMouseDown(with event: NSEvent) { onRightClick?() }
}

final class UIController: NSObject {
    let renderer: Renderer
    let bar = ControlsBar(frame: .zero)
    let playButton = NSButton(title: "", target: nil, action: nil)
    let timeLabel = NSTextField(labelWithString: "0:00 / 0:00")
    let seekBar = SeekBarView(frame: .zero)
    let hoverLabel = NSTextField(labelWithString: "")
    let volumeIcon = NSTextField(labelWithString: "🔊")
    let volumeSlider = NSSlider(value: 1, minValue: 0, maxValue: 1, target: nil, action: nil)
    let outputButton = NSButton(title: "Out", target: nil, action: nil)
    let audioButton = NSButton(title: "Audio", target: nil, action: nil)
    let subtitleButton = NSButton(title: "Subs", target: nil, action: nil)
    let speedButton = NSButton(title: "1×", target: nil, action: nil)
    // Quality group collapse: scaler..governor hidden by default.
    // Toggle anchored at the group's right end (just before Stats)
    // so it never moves; the group expands to its left.
    let qualityButton = NSButton(title: "Quality ◂", target: nil, action: nil)
    var qualityExpanded = false // default collapsed, not persisted
    let scalerButton = NSButton(title: "Temp", target: nil, action: nil)
    let smoothButton = SmoothButton(title: "Sm:Off", target: nil, action: nil)
    let postButton = NSButton(title: "Anime", target: nil, action: nil)
    let hdrButton = NSButton(title: "HDR", target: nil, action: nil)
    let blurButton = NSButton(title: "Blur", target: nil, action: nil)
    let templateButton = NSButton(title: "Tpl:Auto", target: nil, action: nil)
    let graphButton = NSButton(title: "Graph", target: nil, action: nil)
    let governorButton = NSButton(title: "Gov", target: nil, action: nil)
    let thumbView = NSImageView(frame: .zero)
    let statsButton = NSButton(title: "Stats", target: nil, action: nil)
    let chaptersButton = NSButton(title: "Chap", target: nil, action: nil)
    let historyButton = NSButton(title: "Hist", target: nil, action: nil)
    let prevChapterButton = NSButton(title: "", target: nil, action: nil)
    let nextChapterButton = NSButton(title: "", target: nil, action: nil)
    let openButton = NSButton(title: "Open", target: nil, action: nil)
    let hintLabel = NSTextField(labelWithString: "Drop a video or image here\nor click Open")
    var openPanelShowing = false
    let statsPanel = NSView(frame: .zero)
    let statsLabel = NSTextField(labelWithString: "")
    var tickCount = 0
    var lastChapterIndex: Int? = nil
    var lastChapterClock: Double = 0
    var lastChapterFile: String? = nil
    var cachedChapters: [ChapterInfo] = []
    var cachedChapterFile: String? = nil
    var lastPlaySymbol: String? = nil
    var lastHideSchedule: Double = 0 // monotonic; mouse-move coalescing
    var lastHoverSecond: Int = -1
    var lastHoverLabel: String? = nil
    let fullscreenButton = NSButton(title: "", target: nil, action: nil)
    let nextButton = NSButton(title: "", target: nil, action: nil)
    let screenshotButton = NSButton(title: "", target: nil, action: nil)
    let osdLabel = NSTextField(labelWithString: "")
    weak var container: NSView?
    weak var window: NSWindow?
    var subBottomConstraint: NSLayoutConstraint?
    var hideWork: DispatchWorkItem?
    var osdWork: DispatchWorkItem?
    var timer: Timer?

    init(renderer: Renderer) {
        self.renderer = renderer
        super.init()
        buildBar()
    }

    func iconButton(_ b: NSButton, symbol: String, fallback: String, width: CGFloat) {
        b.isBordered = false
        b.bezelStyle = .regularSquare
        b.contentTintColor = .white
        if let img = NSImage(systemSymbolName: symbol, accessibilityDescription: fallback) {
            b.image = img.withSymbolConfiguration(.init(pointSize: 16, weight: .medium))
            b.imagePosition = .imageOnly
        } else { b.title = fallback; b.font = NSFont.systemFont(ofSize: 14) }
        b.translatesAutoresizingMaskIntoConstraints = false
        b.widthAnchor.constraint(equalToConstant: width).isActive = true
        b.heightAnchor.constraint(equalToConstant: 28).isActive = true
    }
    func textButton(_ b: NSButton) {
        b.isBordered = false
        b.bezelStyle = .regularSquare
        b.contentTintColor = NSColor.white.withAlphaComponent(0.9)
        b.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        b.lineBreakMode = .byTruncatingTail
        // Bar must fit windowed widths: text buttons compress/truncate
        // instead of pushing trailing buttons (HDR/Stats) off-screen.
        b.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        b.setContentHuggingPriority(.defaultLow, for: .horizontal)
        b.translatesAutoresizingMaskIntoConstraints = false
        b.heightAnchor.constraint(equalToConstant: 28).isActive = true
    }

    func buildBar() {
        iconButton(playButton, symbol: "pause.fill", fallback: "❚❚", width: 30)
        iconButton(fullscreenButton, symbol: "arrow.up.left.and.arrow.down.right",
                   fallback: "⛶", width: 30)
        iconButton(prevChapterButton, symbol: "backward.end", fallback: "⏮", width: 32)
        iconButton(nextChapterButton, symbol: "forward.end", fallback: "⏭", width: 32)
        iconButton(nextButton, symbol: "forward.end.fill", fallback: "⏭", width: 30)
        prevChapterButton.toolTip = "Previous chapter"
        nextChapterButton.toolTip = "Next chapter"
        nextButton.toolTip = "Next episode"
        prevChapterButton.isHidden = true
        nextChapterButton.isHidden = true
        iconButton(screenshotButton, symbol: "camera.fill", fallback: "📷", width: 30)
        prevChapterButton.target = self; prevChapterButton.action = #selector(prevChapter)
        nextChapterButton.target = self; nextChapterButton.action = #selector(nextChapter)
        nextButton.target = self; nextButton.action = #selector(nextEpisode)
        screenshotButton.target = self; screenshotButton.action = #selector(screenshot)
        textButton(openButton); textButton(outputButton); textButton(audioButton); textButton(subtitleButton); textButton(speedButton); textButton(qualityButton); textButton(scalerButton); textButton(smoothButton); textButton(postButton); textButton(hdrButton); textButton(blurButton); textButton(templateButton); textButton(graphButton); textButton(governorButton); textButton(statsButton); textButton(chaptersButton); textButton(historyButton)
        playButton.target = self; playButton.action = #selector(togglePlay)
        outputButton.target = self; outputButton.action = #selector(showOutputMenu(_:))
        outputButton.toolTip = "Audio output device (this player only)"
        audioButton.target = self; audioButton.action = #selector(showAudioMenu(_:))
        subtitleButton.target = self; subtitleButton.action = #selector(showSubtitleMenu(_:))
        speedButton.target = self; speedButton.action = #selector(showSpeedMenu(_:))
        fullscreenButton.target = self; fullscreenButton.action = #selector(toggleFullscreen)
        qualityButton.target = self; qualityButton.action = #selector(toggleQuality)
        qualityButton.setContentCompressionResistancePriority(.required, for: .horizontal)
        qualityButton.toolTip = "Quality buttons (scaler, smooth, post, HDR, blur, template, graph, governor): click to show/hide"
        scalerButton.target = self; scalerButton.action = #selector(toggleScaler)
        scalerButton.toolTip = "Scaler: Temporal / Spatial / VT-SR"
        smoothButton.target = self; smoothButton.action = #selector(toggleSmooth)
        smoothButton.toolTip = "Smooth: click cycles Off / Blend / Flow / VT / RIFE, right-click = Off"
        smoothButton.onRightClick = { [weak self] in
            guard let self else { return }
            self.showOSD(self.renderer.setSmoothOff())
            self.showBar(); self.tick()
        }
        postButton.target = self; postButton.action = #selector(cyclePost)
        postButton.toolTip = "Post profile: Anime / Film / Clean / Off"
        hdrButton.target = self; hdrButton.action = #selector(toggleHDR)
        hdrButton.setContentCompressionResistancePriority(.required, for: .horizontal)
        hdrButton.widthAnchor.constraint(greaterThanOrEqualToConstant: 34).isActive = true
        hdrButton.toolTip = "HDR output: EDR / SDR tone-map. Right-click: SDR->HDR expansion Off/Mild/Strong (SDR source only)"
        let hdrRightClick = NSClickGestureRecognizer(
            target: self, action: #selector(cycleSDRExpansion))
        hdrRightClick.buttonMask = 0x2 // right button
        hdrButton.addGestureRecognizer(hdrRightClick)
        blurButton.target = self; blurButton.action = #selector(cycleMotionBlur)
        blurButton.toolTip = "Motion blur: Off / Low / Medium / High (temporal accumulation)"
        templateButton.target = self; templateButton.action = #selector(showTemplateMenu(_:))
        templateButton.toolTip = "Settings template: Auto (by content) / Anime / 4K HDR / Custom. Manual toggles switch to Custom; per-file settings win"
        graphButton.target = self; graphButton.action = #selector(toggleGraph)
        graphButton.toolTip = "Frame graph: SDR root chain (scaler/warp/post/blur) as topo-sorted nodes with per-node timing; HDR/bypass/static keep the old path"
        governorButton.target = self; governorButton.action = #selector(toggleGovernor)
        governorButton.toolTip = "Quality governor: GPU budget 7.5ms at 120Hz; sustained over-budget degrades blur -> post sharpen/deband -> Temporal-to-Spatial, restores on headroom"
        statsButton.target = self; statsButton.action = #selector(toggleStats)
        chaptersButton.target = self; chaptersButton.action = #selector(showChaptersMenu(_:))
        chaptersButton.toolTip = "Chapters"
        historyButton.target = self; historyButton.action = #selector(showHistoryMenu(_:))
        historyButton.toolTip = "Recently played"
        openButton.target = self; openButton.action = #selector(openFileClicked)
        renderer.onSmoothNotice = { [weak self] msg in self?.showOSD(msg); self?.tick() }

        timeLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .regular)
        timeLabel.textColor = NSColor.white.withAlphaComponent(0.9)
        timeLabel.translatesAutoresizingMaskIntoConstraints = false

        volumeIcon.font = NSFont.systemFont(ofSize: 12)
        volumeIcon.translatesAutoresizingMaskIntoConstraints = false
        volumeSlider.target = self; volumeSlider.action = #selector(volumeChanged)
        volumeSlider.isContinuous = true
        volumeSlider.controlSize = .small
        volumeSlider.translatesAutoresizingMaskIntoConstraints = false
        volumeSlider.widthAnchor.constraint(equalToConstant: 48).isActive = true

        seekBar.translatesAutoresizingMaskIntoConstraints = false
        seekBar.onActivity = { [weak self] in self?.showBar() }
        seekBar.onSeek = { [weak self] t in
            guard let self else { return }
            self.renderer.player?.seek(to: t)
            self.showOSD(self.fmtTime(t) + " / " + self.fmtTime(self.renderer.player?.duration ?? 0))
            self.showBar()
        }
        seekBar.onHover = { [weak self] t, x in
            guard let self else { return }
            if let t {
                // Coalesce: label only changes per second/chapter, so
                // skip string building + sizeToFit on most mouse moves.
                let sec = Int(t)
                if sec != self.lastHoverSecond || self.hoverLabel.isHidden {
                    self.lastHoverSecond = sec
                    var label = self.fmtTime(t)
                    if let ch = self.cachedChapters.last(where: { $0.start <= t + 0.001 }) {
                        label += " · " + ch.title
                    }
                    if label != self.lastHoverLabel {
                        self.lastHoverLabel = label
                        self.hoverLabel.stringValue = label
                        self.hoverLabel.sizeToFit()
                    }
                }
                self.hoverLabel.isHidden = false
                let w = self.hoverLabel.frame.width
                self.hoverLabel.frame.origin = NSPoint(
                    x: min(max(2, x + 8 - w / 2), max(2, self.bar.bounds.width - w - 2)),
                    y: self.bar.bounds.height + 4)
                if let img = self.renderer.thumbnail(at: t) {
                    if self.thumbView.image !== img { self.thumbView.image = img }
                    let tw: CGFloat = 192
                    let th = tw * img.size.height / max(1, img.size.width)
                    self.thumbView.frame = NSRect(
                        x: min(max(2, x + 8 - tw / 2),
                               max(2, self.bar.bounds.width - tw - 2)),
                        y: self.bar.bounds.height + 28, width: tw, height: th)
                    self.thumbView.isHidden = false
                } else { self.thumbView.isHidden = true }
            } else {
                self.hoverLabel.isHidden = true; self.lastHoverSecond = -1
                self.thumbView.isHidden = true
            }
        }
        hoverLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .medium)
        hoverLabel.textColor = .white
        hoverLabel.drawsBackground = true
        hoverLabel.backgroundColor = NSColor.black.withAlphaComponent(0.7)
        hoverLabel.isHidden = true

        let spacer = NSView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        spacer.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        timeLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        timeLabel.lineBreakMode = .byTruncatingTail
        let row = NSStackView(views: [playButton, prevChapterButton, nextChapterButton, nextButton, openButton, timeLabel, spacer, volumeIcon, volumeSlider, outputButton,
                                      audioButton, subtitleButton, chaptersButton, historyButton, speedButton, scalerButton, smoothButton, postButton, hdrButton, blurButton, templateButton, graphButton, governorButton, qualityButton, statsButton, screenshotButton, fullscreenButton])
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 6
        row.translatesAutoresizingMaskIntoConstraints = false
        bar.addSubview(seekBar)
        bar.addSubview(row)
        bar.addSubview(hoverLabel)
        thumbView.imageScaling = .scaleProportionallyUpOrDown
        thumbView.wantsLayer = true
        thumbView.layer?.cornerRadius = 6
        thumbView.layer?.masksToBounds = true
        thumbView.layer?.borderWidth = 1
        thumbView.layer?.borderColor = NSColor.white.withAlphaComponent(0.35).cgColor
        thumbView.isHidden = true
        bar.addSubview(thumbView)
        NSLayoutConstraint.activate([
            seekBar.leadingAnchor.constraint(equalTo: bar.leadingAnchor, constant: 8),
            seekBar.trailingAnchor.constraint(equalTo: bar.trailingAnchor, constant: -8),
            seekBar.topAnchor.constraint(equalTo: bar.topAnchor, constant: 2),
            seekBar.heightAnchor.constraint(equalToConstant: 16),
            row.leadingAnchor.constraint(equalTo: bar.leadingAnchor, constant: 8),
            row.trailingAnchor.constraint(equalTo: bar.trailingAnchor, constant: -8),
            row.topAnchor.constraint(equalTo: seekBar.bottomAnchor),
            row.bottomAnchor.constraint(equalTo: bar.bottomAnchor, constant: -4),
        ])
        bar.onMouseActivity = { [weak self] in self?.showBar() }
        applyQualityVisibility() // launch collapsed: Quality ◂

        // OSD, top-left like mpv
        osdLabel.font = NSFont.systemFont(ofSize: 18, weight: .semibold)
        osdLabel.textColor = .white
        osdLabel.drawsBackground = false
        osdLabel.backgroundColor = .clear
        osdLabel.shadow = NSShadow()
        osdLabel.shadow?.shadowColor = .black
        osdLabel.shadow?.shadowBlurRadius = 3
        osdLabel.shadow?.shadowOffset = NSSize(width: 0, height: -1)
        osdLabel.alphaValue = 0
        osdLabel.translatesAutoresizingMaskIntoConstraints = false

        // Playback statistics panel, top-right (Stats button toggles)
        statsLabel.font = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
        statsLabel.textColor = .white
        statsLabel.drawsBackground = false
        statsLabel.maximumNumberOfLines = 0
        statsLabel.lineBreakMode = .byWordWrapping
        statsLabel.cell?.wraps = true
        statsLabel.translatesAutoresizingMaskIntoConstraints = false
        statsPanel.wantsLayer = true
        statsPanel.layer?.backgroundColor = NSColor.black.withAlphaComponent(0.65).cgColor
        statsPanel.layer?.cornerRadius = 8
        statsPanel.layer?.masksToBounds = true
        statsPanel.isHidden = true
        statsPanel.translatesAutoresizingMaskIntoConstraints = false
        statsPanel.addSubview(statsLabel)
        hintLabel.font = NSFont.systemFont(ofSize: 20, weight: .semibold)
        hintLabel.textColor = NSColor.white.withAlphaComponent(0.55)
        hintLabel.alignment = .center
        hintLabel.maximumNumberOfLines = 2
        hintLabel.drawsBackground = false
        hintLabel.backgroundColor = .clear
        hintLabel.translatesAutoresizingMaskIntoConstraints = false

        NSLayoutConstraint.activate([
            statsLabel.leadingAnchor.constraint(equalTo: statsPanel.leadingAnchor, constant: 10),
            statsLabel.trailingAnchor.constraint(equalTo: statsPanel.trailingAnchor, constant: -10),
            statsLabel.topAnchor.constraint(equalTo: statsPanel.topAnchor, constant: 8),
            statsLabel.bottomAnchor.constraint(equalTo: statsPanel.bottomAnchor, constant: -8),
        ])
    }

    func showOSD(_ text: String) {
        osdLabel.stringValue = text
        osdWork?.cancel()
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.1
            osdLabel.animator().alphaValue = 1
        }
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.4
                self.osdLabel.animator().alphaValue = 0
            }
        }
        osdWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.6, execute: work)
    }

    func attach(to container: NSView, window: NSWindow, subBottom: NSLayoutConstraint) {
        self.container = container
        self.window = window
        subBottomConstraint = subBottom
        bar.translatesAutoresizingMaskIntoConstraints = false
        bar.alphaValue = 0
        bar.isHidden = true
        hintLabel.isHidden = renderer.currentURL != nil
        container.addSubview(hintLabel)
        container.addSubview(bar)
        container.addSubview(osdLabel)
        container.addSubview(statsPanel)
        NSLayoutConstraint.activate([
            bar.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            bar.trailingAnchor.constraint(equalTo: container.trailingAnchor),
            bar.bottomAnchor.constraint(equalTo: container.bottomAnchor),
            bar.heightAnchor.constraint(equalToConstant: 52),
            hintLabel.centerXAnchor.constraint(equalTo: container.centerXAnchor),
            hintLabel.centerYAnchor.constraint(equalTo: container.centerYAnchor),
            osdLabel.leadingAnchor.constraint(equalTo: container.leadingAnchor, constant: 16),
            osdLabel.topAnchor.constraint(equalTo: container.topAnchor, constant: 12),
            statsPanel.topAnchor.constraint(equalTo: container.topAnchor, constant: 12),
            statsPanel.trailingAnchor.constraint(equalTo: container.trailingAnchor, constant: -12),
            statsPanel.leadingAnchor.constraint(greaterThanOrEqualTo: container.leadingAnchor, constant: 12),
            statsPanel.widthAnchor.constraint(lessThanOrEqualToConstant: 720),
            statsPanel.widthAnchor.constraint(lessThanOrEqualTo: container.widthAnchor, multiplier: 0.6),
        ])
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            self?.tick()
        }
        timer?.tolerance = 0.05 // let the run loop coalesce wakeups
        showBar()
    }

    func showBar() {
        // mouseMoved fires up to 120Hz; recreating the hide work item
        // per event is waste. Coalesce to 4Hz: hide lands 2.75-3s
        // after the last move instead of exactly 3s.
        let now = ProcessInfo.processInfo.systemUptime
        if !bar.isHidden, now - lastHideSchedule < 0.25 { return }
        lastHideSchedule = now
        if bar.isHidden {
            bar.isHidden = false
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.15
                bar.animator().alphaValue = 1
            }
            subBottomConstraint?.constant = -64
        }
        scheduleHide()
    }
    func scheduleHide() {
        hideWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            if let window = self.window, let container = self.container {
                let p = container.convert(window.mouseLocationOutsideOfEventStream, from: nil)
                if self.bar.frame.contains(p) { self.scheduleHide(); return }
            }
            self.hoverLabel.isHidden = true
            self.thumbView.isHidden = true
            NSAnimationContext.runAnimationGroup({ ctx in
                ctx.duration = 0.25
                self.bar.animator().alphaValue = 0
            }, completionHandler: { [weak self] in
                guard let self, self.bar.alphaValue == 0 else { return }
                self.bar.isHidden = true
                self.subBottomConstraint?.constant = -36
            })
            NSCursor.setHiddenUntilMouseMoves(true)
        }
        hideWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 3, execute: work)
    }

    func fmtTime(_ t: Double) -> String {
        guard t.isFinite, t >= 0 else { return "0:00" }
        let total = Int(t)
        let h = total / 3600, m = (total % 3600) / 60, s = total % 60
        if h > 0 { return String(format: "%d:%02d:%02d", h, m, s) }
        return String(format: "%d:%02d", m, s)
    }

    // Change-guarded setters: tick runs 4Hz, most values rarely
    // change; assigning anyway triggers layout/redraw work.
    func setTitle(_ b: NSButton, _ t: String) { if b.title != t { b.title = t } }
    func setHidden(_ v: NSView, _ h: Bool) { if v.isHidden != h { v.isHidden = h } }
    func setEnabled(_ b: NSButton, _ e: Bool) {
        if b.isEnabled != e { b.isEnabled = e }
        let a: CGFloat = e ? 1 : 0.35
        if b.alphaValue != a { b.alphaValue = a }
    }
    func setLabel(_ l: NSTextField, _ t: String) { if l.stringValue != t { l.stringValue = t } }

    func tick() {
        tickCount += 1
        renderer.applyPendingTemplateIfReady()
        renderer.updateDisplaySleepAssertion()
        if tickCount % 4 == 0 { renderer.applyEDRSurface() } // 1Hz: pick up HDR-mode/headroom changes
        // Bar hidden (the common case while watching): skip all bar
        // widget updates; they refresh within 0.25s of the bar
        // reappearing. EOF advance, chapter OSD, periodic save,
        // display-sleep and stats still run.
        let barVisible = !bar.isHidden
        setHidden(hintLabel, renderer.currentURL != nil)
        if barVisible {
            setTitle(postButton, renderer.postProfile.label)
            setTitle(hdrButton, renderer.edrButtonTitle)
            setTitle(blurButton, renderer.motionBlur.buttonTitle)
            setTitle(templateButton, renderer.templateButtonTitle)
            setTitle(graphButton, renderer.graphButtonTitle)
            setTitle(governorButton, renderer.governorButtonTitle)
            setTitle(statsButton, renderer.statsEnabled ? "Stats✓" : "Stats")
        }
        setHidden(statsPanel, !renderer.statsEnabled)
        if renderer.statsEnabled, tickCount % 4 == 0 { // 1Hz, was 2Hz
            setLabel(statsLabel, renderer.statsText())
        }
        guard let p = renderer.player else {
            // static image: no clock/transport, bar still offers Post/Scaler/etc.
            renderer.periodicSave()
            if barVisible {
                setEnabled(nextButton, renderer.nextURL != nil)
                setLabel(timeLabel, renderer.currentURL == nil ? "No file" : "Image")
                seekBar.maxValue = 1; seekBar.value = 0; seekBar.chapterStarts = []
                setHidden(chaptersButton, true)
                setHidden(prevChapterButton, true)
                setHidden(nextChapterButton, true)
                setTitle(scalerButton, renderer.scalerButtonTitle)
                setTitle(smoothButton, renderer.smoothButtonTitle)
            }
            lastChapterIndex = nil; lastChapterFile = nil
            return
        }
        renderer.periodicSave()
        if cachedChapterFile != renderer.currentURL?.path || cachedChapters.isEmpty {
            cachedChapters = p.chapterList()
            cachedChapterFile = renderer.currentURL?.path
            seekBar.chapterStarts = cachedChapters.map { $0.start }
        }
        let chapterList = cachedChapters
        // Subtle OSD on natural chapter change (not on seek/resume/file change)
        let nowClock = p.clock()
        let fileKey = renderer.currentURL?.path
        // Chapter index from the cached list (no lock + array copy).
        var curIdx: Int? = nil
        for (i, c) in chapterList.enumerated() where c.start <= nowClock + 0.001 { curIdx = i }
        if fileKey != lastChapterFile || abs(nowClock - lastChapterClock) > 2.0 || p.isPaused {
            lastChapterIndex = curIdx
        } else if let curIdx, let last = lastChapterIndex, curIdx != last {
            showOSD(chapterList[curIdx].title)
            lastChapterIndex = curIdx
        } else if lastChapterIndex == nil { lastChapterIndex = curIdx }
        lastChapterClock = nowClock; lastChapterFile = fileKey
        // EOF (drained queue + clock near end): auto-advance only
        // when a next file actually exists; otherwise stop at
        // duration and pause instead of letting the clock run past
        // the end (2:17 / 1:50 bug). Next-file advance keeps the
        // 1s-early threshold; the no-next stop waits for the real
        // end so the audio tail is not cut.
        if !openPanelShowing, p.isFinishedDrained, !p.isEnded {
            // Unknown container duration: EOF is when scheduled audio
            // also runs out (or immediately for silent files).
            let unknownDurEOF = p.duration <= 0
                && (p.scheduledAudioEnd.map { nowClock >= $0 - 0.05 } ?? true)
            if renderer.nextURL != nil {
                if unknownDurEOF || (p.duration > 0 && nowClock >= p.duration - 1.0),
                   renderer.openNext() {
                    window?.title = "RyuMetal — \(renderer.currentURL?.lastPathComponent ?? "")"
                    showBar()
                    return
                }
            } else if unknownDurEOF || (p.duration > 0 && nowClock >= p.duration - 0.05) {
                if p.pauseAtEnd() {
                    showOSD("Finished")
                    showBar()
                }
            }
        }
        guard barVisible else { return }
        setEnabled(nextButton, renderer.nextURL != nil)
        setHidden(chaptersButton, chapterList.isEmpty)
        if chaptersButton.isEnabled == chapterList.isEmpty {
            chaptersButton.isEnabled = !chapterList.isEmpty
        }
        setHidden(prevChapterButton, chapterList.isEmpty)
        setHidden(nextChapterButton, chapterList.isEmpty)
        setEnabled(prevChapterButton, curIdx != nil)
        setEnabled(nextChapterButton, chapterList.contains { $0.start > nowClock + 0.5 })
        let symbol = p.isPaused ? "play.fill" : "pause.fill"
        if symbol != lastPlaySymbol {
            lastPlaySymbol = symbol
            if let img = NSImage(systemSymbolName: symbol, accessibilityDescription: nil) {
                playButton.image = img.withSymbolConfiguration(.init(pointSize: 16, weight: .medium))
            } else { playButton.title = p.isPaused ? "▶" : "❚❚" }
        }
        let dur = p.duration
        if dur > 0 { seekBar.maxValue = dur }
        if !seekBar.isDragging {
            seekBar.value = min(max(0, nowClock), max(1, dur))
            if NSEvent.pressedMouseButtons == 0,
               abs(volumeSlider.doubleValue - Double(p.volume)) > 0.001 {
                volumeSlider.doubleValue = Double(p.volume)
            }
        }
        let shownRaw = seekBar.isDragging ? seekBar.value : nowClock
        let shown = dur > 0 ? min(max(0, shownRaw), dur) : max(0, shownRaw)
        setLabel(timeLabel, fmtTime(shown) + " / " + fmtTime(dur))
        setLabel(volumeIcon, p.volume <= 0.01 ? "🔇" : (p.volume < 0.5 ? "🔉" : "🔊"))
        let sp = p.currentSpeed
        setTitle(speedButton, sp == 1 ? "1×" : String(format: "%g×", Double(sp)))
        setTitle(scalerButton, renderer.scalerButtonTitle)
        setTitle(smoothButton, renderer.smoothButtonTitle)
    }

    @objc func openFileClicked() { showOpenPanel() }

    /// Single-file picker for video/image; used by the Open button and by
    /// bare launch (double-clicking the .app with no file). Cancel with
    /// nothing loaded leaves the drag-drop hint visible.
    func showOpenPanel() {
        guard !openPanelShowing else { return }
        openPanelShowing = true
        showBar()
        let panel = NSOpenPanel()
        panel.title = "Open File"
        panel.message = "Choose a video or image"
        panel.prompt = "Open"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.resolvesAliases = true
        var types: [UTType] = [.movie, .video, .image]
        for ext in ["mkv", "mp4", "mov", "m4v", "avi", "webm", "ts", "m2ts",
                    "wmv", "flv", "jpg", "jpeg", "png", "webp"] {
            if let t = UTType(filenameExtension: ext), !types.contains(t) { types.append(t) }
        }
        panel.allowedContentTypes = types
        if let cur = renderer.currentURL {
            panel.directoryURL = cur.deletingLastPathComponent()
        }
        let finish: (NSApplication.ModalResponse) -> Void = { [weak self] response in
            guard let self else { return }
            self.openPanelShowing = false
            if response == .OK, let url = panel.url {
                self.renderer.open(url: url)
                self.window?.title = "RyuMetal — \(url.lastPathComponent)"
            }
            // Cancel: keep whatever was playing; if nothing loaded the
            // hint stays up and drag-drop / Open still work.
            self.hintLabel.isHidden = self.renderer.currentURL != nil
            self.showBar()
            self.tick()
        }
        if let window {
            panel.beginSheetModal(for: window, completionHandler: finish)
        } else {
            finish(panel.runModal())
        }
    }

    @objc func nextEpisode() {
        if renderer.openNext() {
            window?.title = "RyuMetal — \(renderer.currentURL?.lastPathComponent ?? "")"
        } else { showOSD("No next episode") }
        showBar(); tick()
    }
    @objc func screenshot() {
        renderer.screenshotRequested = true
        showOSD("Screenshot…")
        showBar()
    }
    @objc func togglePlay() {
        renderer.player?.togglePause()
        renderer.saveState()
        showOSD((renderer.player?.isPaused ?? false) ? "Paused" : "Playing")
        showBar()
        tick()
    }
    // NSStackView collapses hidden arranged views' space, so the
    // spacer absorbs it; tick title updates on hidden buttons are
    // harmless and keep labels current for when expanded.
    func applyQualityVisibility() {
        let group = [scalerButton, smoothButton, postButton, hdrButton,
                     blurButton, templateButton, graphButton, governorButton]
        for b in group { b.isHidden = !qualityExpanded }
        qualityButton.title = qualityExpanded ? "Quality ▾" : "Quality ◂"
    }
    @objc func toggleQuality() {
        qualityExpanded.toggle()
        applyQualityVisibility()
        showBar()
    }
    @objc func toggleScaler() {
        showOSD(renderer.toggleScaler())
        showBar()
        tick()
    }
    @objc func toggleSmooth() {
        showOSD(renderer.toggleSmooth())
        showBar()
        tick()
    }
    @objc func cyclePost() {
        showOSD(renderer.cyclePostProfile())
        showBar()
        tick()
    }
    @objc func toggleHDR() {
        showOSD(renderer.toggleEDR())
        showBar()
        tick()
    }
    @objc func cycleSDRExpansion() {
        showOSD(renderer.cycleSDRExpansion())
        showBar()
        tick()
    }
    @objc func cycleMotionBlur() {
        showOSD(renderer.cycleMotionBlur()); showBar(); tick()
    }
    @objc func toggleGraph() {
        showOSD(renderer.toggleGraph()); showBar(); tick()
    }
    @objc func toggleGovernor() {
        showOSD(renderer.toggleGovernor()); showBar(); tick()
    }
    @objc func toggleStats() {
        renderer.statsEnabled.toggle()
        renderer.saveState()
        if renderer.statsEnabled { statsLabel.stringValue = renderer.statsText() }
        showOSD(renderer.statsEnabled ? "Stats: On" : "Stats: Off")
        showBar()
        tick()
    }
    @objc func toggleFullscreen() {
        window?.toggleFullScreen(nil)
        showBar()
    }
    @objc func volumeChanged() {
        showBar()
        renderer.player?.setVolume(Float(volumeSlider.doubleValue))
        showOSD("Volume: \(Int(volumeSlider.doubleValue * 100))%")
    }

    func popUp(_ menu: NSMenu, from sender: NSButton) {
        showBar()
        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: sender.bounds.height + 6), in: sender)
        scheduleHide()
    }

    // MARK: - Audio output device switcher (per-player only)
    // Sets the device on RyuMetal's own AVAudioEngine output unit;
    // the system default output is never changed, so other apps
    // keep playing where they were. Choice persists by device UID
    // in state.json "__global__"; "System Default" clears it.
    struct AudioOutputDevice { let id: AudioObjectID; let name: String; let uid: String? }

    func audioOutputDevices() -> [AudioOutputDevice] {
        let system = AudioObjectID(kAudioObjectSystemObject)
        func address(_ selector: AudioObjectPropertySelector,
                     scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal)
            -> AudioObjectPropertyAddress {
            AudioObjectPropertyAddress(mSelector: selector, mScope: scope,
                                       mElement: kAudioObjectPropertyElementMain)
        }
        var devAddr = address(kAudioHardwarePropertyDevices)
        var devSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(system, &devAddr, 0, nil, &devSize) == noErr,
              devSize > 0 else { return [] }
        var ids = [AudioObjectID](repeating: 0,
            count: Int(devSize) / MemoryLayout<AudioObjectID>.size)
        guard AudioObjectGetPropertyData(system, &devAddr, 0, nil, &devSize, &ids) == noErr
        else { return [] }
        var devices: [AudioOutputDevice] = []
        for id in ids {
            var streamAddr = address(kAudioDevicePropertyStreams,
                                     scope: kAudioObjectPropertyScopeOutput)
            var streamSize: UInt32 = 0
            guard AudioObjectGetPropertyDataSize(id, &streamAddr, 0, nil,
                                                 &streamSize) == noErr,
                  streamSize > 0 else { continue }
            var nameAddr = address(kAudioObjectPropertyName)
            var cfName: Unmanaged<CFString>? = nil
            var nameSize = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
            let name: String
            if AudioObjectGetPropertyData(id, &nameAddr, 0, nil,
                                          &nameSize, &cfName) == noErr,
               let cfName {
                name = cfName.takeRetainedValue() as String
            } else { name = "Output device \(id)" }
            devices.append(AudioOutputDevice(id: id, name: name,
                                             uid: Player.deviceUID(id)))
        }
        return devices
    }

    @objc func showOutputMenu(_ sender: NSButton) {
        let menu = NSMenu()
        // Checkmark = this player's current choice, not the system
        // default. No override -> "System Default" is checked.
        let chosenUID = renderer.audioOutputDeviceUID
        let sysItem = NSMenuItem(title: "System Default",
                                 action: #selector(pickSystemDefaultOutput(_:)),
                                 keyEquivalent: "")
        sysItem.target = self
        sysItem.state = chosenUID == nil ? .on : .off
        menu.addItem(sysItem)
        menu.addItem(.separator())
        let devices = audioOutputDevices()
        if devices.isEmpty {
            let item = NSMenuItem(title: "No output devices", action: nil, keyEquivalent: "")
            item.isEnabled = false
            menu.addItem(item)
        }
        for d in devices {
            let item = NSMenuItem(title: d.name, action: #selector(pickOutput(_:)),
                                  keyEquivalent: "")
            item.target = self
            item.representedObject = d.uid as NSString?
            item.state = (d.uid != nil && d.uid == chosenUID) ? .on : .off
            menu.addItem(item)
        }
        popUp(menu, from: sender)
    }
    /// Persist the per-player choice immediately (also covers picking
    /// before any file is open; next Player applies it on start).
    func persistOutputChoice(uid: String?) {
        renderer.audioOutputDeviceUID = uid
        var dict = StateStore.load()
        var g = dict["__global__"] ?? FileState()
        g.audioOutputDeviceUID = uid
        dict["__global__"] = g
        StateStore.save(dict)
    }
    @objc func pickSystemDefaultOutput(_ item: NSMenuItem) {
        let previous = renderer.audioOutputDeviceUID
        if previous == nil {
            showOSD("Audio output: System Default (player only)")
            showBar()
            return
        }
        if let player = renderer.player,
           !player.switchOutputDevice(uid: nil, id: nil) {
            showOSD("Audio output switch failed: System Default")
            showBar()
            return
        }
        persistOutputChoice(uid: nil)
        showOSD("Audio output: System Default (player only)")
        showBar()
    }
    @objc func pickOutput(_ item: NSMenuItem) {
        guard let uid = item.representedObject as? String,
              let device = audioOutputDevices().first(where: { $0.uid == uid })
        else {
            print("RyuMetal: audio output device \(item.title) has no UID / vanished")
            showOSD("Audio output switch failed: \(item.title)")
            showBar()
            return
        }
        if uid == renderer.audioOutputDeviceUID {
            showOSD("Audio output: \(item.title) (player only)")
            showBar()
            return
        }
        if let player = renderer.player,
           !player.switchOutputDevice(uid: uid, id: device.id) {
            showOSD("Audio output switch failed: \(item.title)")
            showBar()
            return
        }
        persistOutputChoice(uid: uid)
        showOSD("Audio output: \(item.title) (player only)")
        showBar()
    }
    @objc func showAudioMenu(_ sender: NSButton) {
        let menu = NSMenu()
        guard let p = renderer.player else { return }
        let lists = p.trackLists()
        if lists.audio.isEmpty {
            let item = NSMenuItem(title: "No audio tracks", action: nil, keyEquivalent: "")
            item.isEnabled = false
            menu.addItem(item)
        }
        for t in lists.audio {
            let item = NSMenuItem(title: t.label, action: #selector(pickAudio(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = NSNumber(value: t.index)
            item.state = t.index == lists.aIdx ? .on : .off
            menu.addItem(item)
        }
        popUp(menu, from: sender)
    }
    @objc func pickAudio(_ item: NSMenuItem) {
        guard let n = item.representedObject as? NSNumber else { return }
        renderer.player?.requestAudioTrack(n.intValue)
        showOSD("Audio: \(item.title)")
        showBar()
    }
    @objc func showSubtitleMenu(_ sender: NSButton) {
        let menu = NSMenu()
        guard let p = renderer.player else { return }
        let lists = p.trackLists()
        let off = NSMenuItem(title: "Off", action: #selector(pickSubtitle(_:)), keyEquivalent: "")
        off.target = self
        off.representedObject = NSNumber(value: -1)
        off.state = lists.sIdx < 0 ? .on : .off
        menu.addItem(off)
        if lists.subs.isEmpty {
            let item = NSMenuItem(title: "No subtitle tracks", action: nil, keyEquivalent: "")
            item.isEnabled = false
            menu.addItem(item)
        }
        for t in lists.subs {
            let item = NSMenuItem(title: t.label, action: #selector(pickSubtitle(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = NSNumber(value: t.index)
            item.state = t.index == lists.sIdx ? .on : .off
            menu.addItem(item)
        }
        menu.addItem(.separator())
        let delay = p.currentSubtitleDelay
        let header = NSMenuItem(
            title: String(format: "Subtitle Delay: %+.2fs", delay),
            action: nil, keyEquivalent: "")
        header.isEnabled = false
        menu.addItem(header)
        for delta in [-0.5, -0.1, 0.1, 0.5] {
            let item = NSMenuItem(
                title: String(format: "%+.1fs", delta),
                action: #selector(adjustSubtitleDelay(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = NSNumber(value: delta)
            menu.addItem(item)
        }
        let reset = NSMenuItem(title: "Reset Delay (0.00s)",
                               action: #selector(resetSubtitleDelay), keyEquivalent: "")
        reset.target = self
        reset.isEnabled = delay != 0
        menu.addItem(reset)
        popUp(menu, from: sender)
    }
    @objc func adjustSubtitleDelay(_ item: NSMenuItem) {
        guard let n = item.representedObject as? NSNumber,
              let p = renderer.player else { return }
        let d = p.adjustSubtitleDelay(n.doubleValue)
        showOSD(String(format: "Subtitle Delay: %+.2fs", d))
        renderer.saveState() // persist per file immediately
        showBar()
    }
    @objc func resetSubtitleDelay() {
        guard let p = renderer.player else { return }
        p.setSubtitleDelay(0)
        showOSD("Subtitle Delay: +0.00s")
        renderer.saveState()
        showBar()
    }
    @objc func pickSubtitle(_ item: NSMenuItem) {
        guard let n = item.representedObject as? NSNumber else { return }
        renderer.player?.requestSubtitleTrack(n.intValue)
        showOSD("Subtitles: \(item.title)")
        showBar()
    }
    @objc func showChaptersMenu(_ sender: NSButton) {
        guard let p = renderer.player else { return }
        let list = p.chapterList()
        guard !list.isEmpty else { return }
        let menu = NSMenu()
        let cur = p.chapterIndex(at: p.clock())
        let prev = NSMenuItem(title: "Previous Chapter", action: #selector(prevChapter), keyEquivalent: "")
        prev.target = self; menu.addItem(prev)
        let next = NSMenuItem(title: "Next Chapter", action: #selector(nextChapter), keyEquivalent: "")
        next.target = self
        next.isEnabled = list.contains { $0.start > p.clock() + 0.5 }
        menu.addItem(next)
        menu.addItem(.separator())
        for (i, c) in list.enumerated() {
            let item = NSMenuItem(title: "\(fmtTime(c.start))  \(c.title)",
                                  action: #selector(pickChapter(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = NSNumber(value: i)
            item.state = i == cur ? .on : .off
            menu.addItem(item)
        }
        popUp(menu, from: sender)
    }
    func seekChapter(_ idx: Int) {
        guard let p = renderer.player else { return }
        let list = p.chapterList()
        guard list.indices.contains(idx) else { return }
        p.seek(to: list[idx].start)
        lastChapterIndex = idx; lastChapterClock = list[idx].start
        showOSD(list[idx].title)
        showBar(); tick()
    }
    @objc func pickChapter(_ item: NSMenuItem) {
        guard let n = item.representedObject as? NSNumber else { return }
        seekChapter(n.intValue)
    }
    @objc func prevChapter() {
        guard let p = renderer.player, let cur = p.chapterIndex(at: p.clock()) else { return }
        // >3s into chapter: restart it; otherwise go to previous
        seekChapter(p.clock() - p.chapterList()[cur].start > 3 ? cur : max(0, cur - 1))
    }
    @objc func nextChapter() {
        guard let p = renderer.player else { return }
        if let idx = p.chapterList().firstIndex(where: { $0.start > p.clock() + 0.5 }) {
            seekChapter(idx)
        }
    }
    @objc func showHistoryMenu(_ sender: NSButton) {
        let menu = NSMenu()
        let entries = renderer.historyEntries()
        if entries.isEmpty {
            let item = NSMenuItem(title: "No history", action: nil, keyEquivalent: "")
            item.isEnabled = false
            menu.addItem(item)
        }
        let df = DateFormatter()
        df.dateStyle = .medium; df.timeStyle = .short
        for e in entries {
            let name = (e.path as NSString).lastPathComponent
            var title = name
            if e.state.duration > 0 {
                let pct = Int((e.state.position / e.state.duration * 100).rounded())
                title += "  —  \(fmtTime(e.state.position)) / \(fmtTime(e.state.duration)) (\(pct)%)"
            }
            if e.date != .distantPast { title += "  ·  \(df.string(from: e.date))" }
            if !e.exists { title += "  (missing)" }
            let item = NSMenuItem(title: title, action: #selector(pickHistory(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = e.path as NSString
            item.isEnabled = e.exists // missing files greyed out
            item.state = e.path == renderer.currentURL?.path ? .on : .off
            item.toolTip = e.path
            menu.addItem(item)
        }
        if !entries.isEmpty {
            menu.addItem(.separator())
            let clear = NSMenuItem(title: "Clear History", action: #selector(clearHistoryClicked), keyEquivalent: "")
            clear.target = self
            menu.addItem(clear)
        }
        popUp(menu, from: sender)
    }
    @objc func showTemplateMenu(_ sender: NSButton) {
        let menu = NSMenu()
        let modes: [(Renderer.TemplateMode, String)] = [
            (.auto, "Auto (by content)"),
            (.anime, "Anime"),
            (.hdr4k, "4K HDR"),
            (.custom, "Custom"),
        ]
        for (mode, title) in modes {
            let item = NSMenuItem(title: title,
                                  action: #selector(pickTemplate(_:)),
                                  keyEquivalent: "")
            item.target = self
            item.representedObject = mode.rawValue
            item.state = renderer.templateMode == mode ? .on : .off
            menu.addItem(item)
        }
        menu.addItem(.separator())
        let saves: [(Renderer.TemplateMode, String)] = [
            (.custom, "Save Current as Custom"),
            (.anime, "Save Current as Anime"),
            (.hdr4k, "Save Current as 4K HDR"),
        ]
        for (mode, title) in saves {
            let item = NSMenuItem(title: title,
                                  action: #selector(saveTemplate(_:)),
                                  keyEquivalent: "")
            item.target = self
            item.representedObject = mode.rawValue
            menu.addItem(item)
        }
        popUp(menu, from: sender)
    }
    @objc func pickTemplate(_ item: NSMenuItem) {
        guard let raw = item.representedObject as? String,
              let mode = Renderer.TemplateMode(rawValue: raw) else { return }
        showOSD(renderer.selectTemplate(mode))
        showBar(); tick()
    }
    @objc func saveTemplate(_ item: NSMenuItem) {
        guard let raw = item.representedObject as? String,
              let mode = Renderer.TemplateMode(rawValue: raw) else { return }
        showOSD(renderer.saveCurrentAsTemplate(mode))
        showBar(); tick()
    }
    @objc func pickHistory(_ item: NSMenuItem) {
        guard let path = item.representedObject as? NSString else { return }
        let url = URL(fileURLWithPath: path as String)
        renderer.open(url: url) // resume state applies in open()
        window?.title = "RyuMetal — \(url.lastPathComponent)"
        hintLabel.isHidden = true
        showBar(); tick()
    }
    @objc func clearHistoryClicked() {
        renderer.clearHistory()
        showOSD("History cleared")
        showBar(); tick()
    }
    @objc func showSpeedMenu(_ sender: NSButton) {
        let menu = NSMenu()
        let current = renderer.player?.currentSpeed ?? 1
        for r in [Float(0.5), 0.75, 1, 1.25, 1.5, 2] {
            let item = NSMenuItem(title: String(format: "%g×", Double(r)),
                                  action: #selector(pickSpeed(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = NSNumber(value: Double(r))
            item.state = abs(r - current) < 0.01 ? .on : .off
            menu.addItem(item)
        }
        popUp(menu, from: sender)
    }
    @objc func pickSpeed(_ item: NSMenuItem) {
        guard let n = item.representedObject as? NSNumber else { return }
        renderer.player?.setSpeed(Float(n.doubleValue))
        showOSD("Speed: \(item.title)")
        showBar()
        tick()
    }
}

// MARK: - View / app
final class PlayerView: MTKView {
    var rendererRef: Renderer?
    var onMouseMove: (() -> Void)?
    var onOSD: ((String) -> Void)?
    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        for area in trackingAreas { removeTrackingArea(area) }
        addTrackingArea(NSTrackingArea(rect: bounds,
                                       options: [.mouseMoved, .activeInKeyWindow, .inVisibleRect],
                                       owner: self, userInfo: nil))
    }
    override func mouseMoved(with event: NSEvent) { onMouseMove?() }
    override init(frame: NSRect, device: MTLDevice?) {
        super.init(frame: frame, device: device)
        registerForDraggedTypes([.fileURL])
    }
    required init(coder: NSCoder) { fatalError("no coder") }
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let urls = sender.draggingPasteboard.readObjects(
            forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL],
              let url = urls.first else { return false }
        rendererRef?.open(url: url)
        window?.title = "RyuMetal — \(url.lastPathComponent)"
        return true
    }
    override func mouseDown(with event: NSEvent) {
        onMouseMove?()
        if event.clickCount == 2 { window?.toggleFullScreen(nil); return }
        guard rendererRef?.player != nil else { return } // static image: click does nothing
        rendererRef?.player?.togglePause()
        rendererRef?.saveState()
        onOSD?((rendererRef?.player?.isPaused ?? false) ? "Paused" : "Playing")
    }
    override func rightMouseDown(with event: NSEvent) { window?.toggleFullScreen(nil) }
    override func otherMouseDown(with event: NSEvent) {
        // middle-click: cycle post profile Anime -> Film -> Clean -> Off
        guard event.buttonNumber == 2, let r = rendererRef else { return }
        onOSD?(r.cyclePostProfile())
        onMouseMove?()
    }
    override func scrollWheel(with event: NSEvent) {
        guard let p = rendererRef?.player else { return }
        if event.modifierFlags.contains(.shift) {
            let target = p.clock() + Double(event.scrollingDeltaY) * 0.5
            p.seek(to: target)
            onOSD?(String(format: "Seek: %d:%02d", Int(max(0, target)) / 60, Int(max(0, target)) % 60))
        } else {
            p.setVolume(p.volume + Float(event.scrollingDeltaY) * 0.01)
            onOSD?("Volume: \(Int(p.volume * 100))%")
        }
        onMouseMove?()
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let device = MTLCreateSystemDefaultDevice()!
let container = NSView(frame: NSRect(x: 0, y: 0, width: 1280, height: 720))
let view = PlayerView(frame: container.bounds, device: device)
view.autoresizingMask = [.width, .height]
view.colorPixelFormat = .bgra8Unorm
view.preferredFramesPerSecond = 120
view.isPaused = false
view.enableSetNeedsDisplay = false
view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
view.framebufferOnly = false // screenshot blit reads drawable
container.addSubview(view)

let subLabel = NSTextField(labelWithString: "")
subLabel.font = NSFont.systemFont(ofSize: 28, weight: .semibold)
subLabel.textColor = .white
subLabel.alignment = .center
subLabel.maximumNumberOfLines = 3
subLabel.shadow = NSShadow()
subLabel.shadow?.shadowColor = .black
subLabel.shadow?.shadowBlurRadius = 4
subLabel.shadow?.shadowOffset = NSSize(width: 0, height: -1)
subLabel.isHidden = true
subLabel.cell?.wraps = true
subLabel.cell?.isScrollable = false
subLabel.lineBreakMode = .byWordWrapping
subLabel.drawsBackground = false
subLabel.backgroundColor = .clear
subLabel.isBordered = false
subLabel.translatesAutoresizingMaskIntoConstraints = false
container.addSubview(subLabel)
let subBottomConstraint = subLabel.bottomAnchor.constraint(equalTo: container.bottomAnchor, constant: -36)
NSLayoutConstraint.activate([
    subLabel.leadingAnchor.constraint(equalTo: container.leadingAnchor, constant: 40),
    subLabel.trailingAnchor.constraint(equalTo: container.trailingAnchor, constant: -40),
    subBottomConstraint,
])

let renderer = Renderer(device: device)
renderer.subtitleLabel = subLabel
renderer.metalView = view
view.delegate = renderer
view.rendererRef = renderer
let window = NSWindow(contentRect: container.frame,
                      styleMask: [.titled, .closable, .resizable],
                      backing: .buffered, defer: false)
window.title = "RyuMetal"
window.contentView = container
// Standard Mac behavior (Ryu, 2026-12-27): red button hides the
// window, app stays in the Dock, Dock click brings it back; quit
// is Cmd-Q / Dock Quit only. The window is never actually closed
// (windowShouldClose orders it out instead) because reviving a
// truly closed MTKView window left the picture frozen on the
// remembered frame (two failed attempts same day). Hide/show is
// the un-minimize path, which the display link survives.
window.makeKeyAndOrderFront(nil)
let ui = UIController(renderer: renderer)
ui.attach(to: container, window: window, subBottom: subBottomConstraint)
view.onMouseMove = { ui.showBar() }
view.onOSD = { ui.showOSD($0) }
renderer.onOSD = { ui.showOSD($0) }
NotificationCenter.default.addObserver(forName: NSApplication.willTerminateNotification,
                                       object: nil, queue: .main) { _ in
    renderer.releaseDisplaySleepAssertion(reason: "quit")
    renderer.saveState()
}
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    // Standard Mac behavior: red button hides the window, app
    // stays in the Dock, Dock click brings it back. Quit is
    // Cmd-Q / Dock Quit only. The window never truly closes —
    // windowShouldClose orders it out — because a closed MTKView
    // window came back with the picture frozen on the remembered
    // frame (2026-12-27); hide/show revives like un-minimize.
    var wasPlayingBeforeHide = false
    // Top-level lets in main.swift are not in scope inside a type
    // declared there (compile error 2026-12-27: cannot find
    // 'window' in scope), so the delegate holds weak refs set at
    // the creation site below.
    weak var window: NSWindow?
    weak var view: PlayerView?
    weak var renderer: Renderer?
    weak var ui: UIController?


    // Standard menu bar actions (2026-12-27). Custom ones live
    // here; standard selectors (hide:, terminate:, performClose:,
    // performMiniaturize:, toggleFullScreen:...) go through the
    // responder chain with no target.
    @objc func showAboutPanel(_ sender: Any?) {
        var options: [NSApplication.AboutPanelOptionKey: Any] = [
            .applicationName: "RyuMetal"
        ]
        if let v = Bundle.main.object(
            forInfoDictionaryKey: "CFBundleShortVersionString") as? String {
            options[.applicationVersion] = v
        }
        if let b = Bundle.main.object(
            forInfoDictionaryKey: "CFBundleVersion") as? String {
            options[.version] = b
        }
        NSApp.orderFrontStandardAboutPanel(options: options)
        NSApp.activate()
    }

    @objc func openDocumentMenu(_ sender: Any?) {
        // File > Open: un-hide first so the sheet has a window.
        restoreWindow(NSApp)
        ui?.showOpenPanel()
    }

    @objc func togglePlayPauseMenu(_ sender: Any?) {
        // No keyboard shortcut on this item: Space already toggles
        // via the view key handler, a menu equivalent would
        // double-toggle.
        renderer?.player?.togglePause()
    }

    func applicationShouldTerminateAfterLastWindowClosed(
        _ sender: NSApplication) -> Bool { false }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        hideWindow()
        return false // hide, never close
    }

    var pendingHideAfterFullScreenExit = false

    func hideWindow() {
        guard let window, let renderer else { return }
        if let p = renderer.player, !p.isPaused, !p.isEnded {
            wasPlayingBeforeHide = true
            p.togglePause() // audio stops while hidden
        } else {
            wasPlayingBeforeHide = false
        }
        renderer.saveState()
        if window.styleMask.contains(.fullScreen) {
            // One-step hide from fullscreen (2026-12-27): picture
            // vanishes instantly via alpha, fullscreen exits while
            // invisible, orderOut lands in windowDidExitFullScreen.
            // No visible windowed flash; Dock restore is windowed.
            pendingHideAfterFullScreenExit = true
            window.alphaValue = 0
            window.toggleFullScreen(nil)
            // Fallback if the exit notification never arrives.
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
                guard let self, self.pendingHideAfterFullScreenExit,
                      let window = self.window else { return }
                self.pendingHideAfterFullScreenExit = false
                window.orderOut(nil)
                window.alphaValue = 1
            }
            return
        }
        window.orderOut(nil)
    }

    func windowDidExitFullScreen(_ notification: Notification) {
        guard pendingHideAfterFullScreenExit, let window else { return }
        pendingHideAfterFullScreenExit = false
        window.orderOut(nil)
        window.alphaValue = 1
    }

    func restoreWindow(_ sender: NSApplication) {
        guard let window else { return }
        if window.isMiniaturized { window.deminiaturize(nil) }
        window.alphaValue = 1
        window.makeKeyAndOrderFront(nil)
        sender.activate()
        // Belt: restart the MTKView display link after orderOut.
        view?.isPaused = true
        view?.isPaused = false
        DispatchQueue.main.async { [weak self] in self?.view?.draw() }
        if wasPlayingBeforeHide, let p = renderer?.player, p.isPaused, !p.isEnded {
            p.togglePause() // resume from the same spot
        }
        wasPlayingBeforeHide = false
    }

    // Dock icon click: bring the hidden window back.
    func applicationShouldHandleReopen(_ sender: NSApplication,
                                       hasVisibleWindows flag: Bool) -> Bool {
        if !flag || (window?.isMiniaturized ?? false) { restoreWindow(sender) }
        return true
    }

    func application(_ sender: NSApplication, openFile filename: String) -> Bool {
        let url = URL(fileURLWithPath: filename)
        window?.title = "RyuMetal — \(url.lastPathComponent)"
        wasPlayingBeforeHide = false // new file decides its own state
        renderer?.open(url: url)
        restoreWindow(sender) // also un-hides if red-button hidden
        return true
    }
    func application(_ sender: NSApplication, openFiles filenames: [String]) {
        if let first = filenames.first { _ = application(sender, openFile: first) }
        sender.reply(toOpenOrPrint: .success)
    }
}
let appDelegate = AppDelegate()
appDelegate.window = window
appDelegate.view = view
appDelegate.renderer = renderer
appDelegate.ui = ui
app.delegate = appDelegate
window.delegate = appDelegate
if CommandLine.arguments.count > 1 {
    let url = URL(fileURLWithPath: CommandLine.arguments[1])
    window.title = "RyuMetal — \(url.lastPathComponent)"
    renderer.open(url: url)
} else {
    // Bare launch (double-clicked .app): give an openFile event a moment
    // to arrive; if none did, offer the file picker.
    DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
        if renderer.currentURL == nil { ui.showOpenPanel() }
    }
}

// Standard macOS menu bar (2026-12-27, Ryu: "like other app").
// Built in code before app.run(). No dead items: every entry
// either uses a standard responder-chain selector or a real
// AppDelegate action above. Play/Pause has no shortcut on
// purpose (Space is handled by the view; a menu equivalent
// would double-toggle).
func installMainMenu(app: NSApplication, delegate: AppDelegate) {
    func item(_ title: String, _ action: Selector?,
              _ key: String = "",
              mods: NSEvent.ModifierFlags = .command,
              target: AnyObject? = nil) -> NSMenuItem {
        let it = NSMenuItem(title: title, action: action,
                            keyEquivalent: key)
        it.keyEquivalentModifierMask = key.isEmpty ? [] : mods
        it.target = target
        return it
    }
    func submenu(_ title: String, _ items: [NSMenuItem]) -> NSMenuItem {
        let menu = NSMenu(title: title)
        items.forEach { menu.addItem($0) }
        let holder = NSMenuItem(title: title, action: nil,
                                keyEquivalent: "")
        holder.submenu = menu
        return holder
    }

    let appMenu = submenu("RyuMetal", [
        item("About RyuMetal",
             #selector(AppDelegate.showAboutPanel(_:)),
             target: delegate),
        .separator(),
        item("Hide RyuMetal", #selector(NSApplication.hide(_:)), "h"),
        item("Hide Others",
             #selector(NSApplication.hideOtherApplications(_:)),
             "h", mods: [.command, .option]),
        item("Show All",
             #selector(NSApplication.unhideAllApplications(_:))),
        .separator(),
        item("Quit RyuMetal",
             #selector(NSApplication.terminate(_:)), "q"),
    ])

    let fileMenu = submenu("File", [
        item("Open\u{2026}",
             #selector(AppDelegate.openDocumentMenu(_:)), "o",
             target: delegate),
        .separator(),
        // performClose: routes through windowShouldClose, so
        // Cmd-W hides exactly like the red button.
        item("Close Window", #selector(NSWindow.performClose(_:)), "w"),
    ])

    let playbackMenu = submenu("Playback", [
        item("Play/Pause",
             #selector(AppDelegate.togglePlayPauseMenu(_:)),
             target: delegate),
        item("Full Screen", #selector(NSWindow.toggleFullScreen(_:)),
             "f", mods: [.command, .control]),
    ])

    let windowMenu = submenu("Window", [
        item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
        item("Zoom", #selector(NSWindow.performZoom(_:))),
        .separator(),
        item("Bring All to Front",
             #selector(NSApplication.arrangeInFront(_:))),
    ])

    let mainMenu = NSMenu()
    [appMenu, fileMenu, playbackMenu, windowMenu]
        .forEach { mainMenu.addItem($0) }
    app.mainMenu = mainMenu
    app.windowsMenu = windowMenu.submenu
    // Services submenu inside the app menu, standard placement.
    let services = NSMenu(title: "Services")
    let servicesItem = NSMenuItem(title: "Services", action: nil,
                                  keyEquivalent: "")
    servicesItem.submenu = services
    appMenu.submenu?.insertItem(servicesItem, at: 2)
    appMenu.submenu?.insertItem(.separator(), at: 3)
    app.servicesMenu = services
}
installMainMenu(app: app, delegate: appDelegate)
app.run()
