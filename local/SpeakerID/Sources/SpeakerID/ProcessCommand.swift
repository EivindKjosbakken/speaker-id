import ArgumentParser
import Foundation

struct ProcessCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "process",
        abstract: "Diarize an audio/video file, match speakers against the people DB, transcribe.")

    @Argument(help: "Audio or video file (anything ffmpeg can decode).")
    var input: String

    @Option(name: .long, help: "Transcription language: en (Parakeet) or no (mlx-whisper).")
    var language: String = "en"

    @Option(name: .long, help: "People database directory (people.json + config.json).")
    var db: String = "\(NSHomeDirectory())/.speakerid"

    @Option(name: .long, help: "Output directory. Default: <input dir>/<input name>.speakerid")
    var out: String?

    @Option(
        name: .long, parsing: .upToNextOption,
        help: "Enrol a cluster under a name, e.g. --label SPEAKER_00=Alice. Repeatable.")
    var label: [String] = []

    @Option(name: .long, help: "Force the number of speakers instead of auto-detecting.")
    var speakers: Int?

    @Option(name: .long, help: "Override the diarizer AHC distance threshold (default 0.70).")
    var clusteringThreshold: Double?

    @Option(name: .long, help: "Override the auto-match threshold from config.json.")
    var autoThreshold: Double?

    @Option(name: .long, help: "Override the suggest threshold from config.json.")
    var suggestThreshold: Double?

    @Flag(name: .long, help: "Diarize and match only; skip transcription.")
    var noTranscribe: Bool = false

    @Option(name: .long, help: "uv project directory holding transcribe.py for mlx-whisper.")
    var whisperProject: String?

    @Option(name: .long, help: "mlx-whisper model id.")
    var whisperModel: String = "mlx-community/whisper-large-v3-turbo"

    @Option(name: .long, help: "Only process the first N seconds (for quick trials).")
    var maxSeconds: Double?

    @Option(name: .long, help: "Start N seconds into the file.")
    var startSeconds: Double?

    @Option(name: .long, help: "Write raw per-cluster embeddings to this JSON file (calibration).")
    var dumpEmbeddings: String?

    func run() async throws {
        let t0 = Date()
        var timings = StageTimings()

        let inputURL = URL(fileURLWithPath: input).standardizedFileURL
        guard FileManager.default.fileExists(atPath: inputURL.path) else {
            throw ValidationError("No such file: \(inputURL.path)")
        }
        let outDir =
            out.map { URL(fileURLWithPath: $0) }
            ?? inputURL.deletingPathExtension().appendingPathExtension("speakerid")
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let dbDir = URL(fileURLWithPath: db)
        try PeopleDB.writeDefaultConfigIfMissing(in: dbDir)
        var config = PeopleDB.loadConfig(from: dbDir)
        if let autoThreshold { config.autoThreshold = autoThreshold }
        if let suggestThreshold { config.suggestThreshold = suggestThreshold }
        var peopleDB = try PeopleDB.load(from: dbDir)
        // Mirror the read-only FluidAudio cache under our own state directory so
        // the folder names match what FluidAudio 0.15 expects, without touching
        // anything inside ~/Library.
        Diarization.modelsDirectoryOverride = try Diarization.modelsDirectory(
            linkRoot: dbDir.appendingPathComponent("model-links"))

        // --- 1. audio -------------------------------------------------------
        var t = Date()
        let wav = outDir.appendingPathComponent("audio-16k.wav")
        try AudioTools.toMono16k(
            input: inputURL, output: wav, startSeconds: startSeconds, durationSeconds: maxSeconds)
        let samples = try AudioTools.readSamples(wav)
        let durationSeconds = Double(samples.count) / 16000.0
        timings.audioConversionSeconds = Date().timeIntervalSince(t)
        log("audio      \(fmt(timings.audioConversionSeconds)) — \(Report.hms(durationSeconds)) @ 16 kHz mono")

        // --- 2. diarization -------------------------------------------------
        t = Date()
        let (clusters, _) = try await Diarization.run(
            samples: samples, numSpeakers: speakers, clusteringThreshold: clusteringThreshold)
        timings.diarizationSeconds = Date().timeIntervalSince(t)
        log(
            "diarize    \(fmt(timings.diarizationSeconds)) — \(clusters.count) clusters, "
                + "\(clusters.reduce(0) { $0 + $1.turns.count }) turns "
                + "(\(fmt(durationSeconds / max(timings.diarizationSeconds, 0.001)))x realtime)")

        if let dumpEmbeddings {
            struct Dump: Encodable {
                var source: String
                var clusters: [Item]
                struct Item: Encodable {
                    var displayId: String
                    var clusterId: String
                    var seconds: Double
                    var embedding: [Float]
                    var rho: [Float]
                }
            }
            let dump = Dump(
                source: inputURL.lastPathComponent,
                clusters: clusters.map {
                    .init(
                        displayId: $0.displayId, clusterId: $0.clusterId, seconds: $0.totalSeconds,
                        embedding: $0.embedding, rho: $0.rho)
                })
            let e = JSONEncoder()
            e.outputFormatting = [.sortedKeys]
            try e.encode(dump).write(to: URL(fileURLWithPath: dumpEmbeddings))
        }

        // --- 3. explicit labels (enrolment) ---------------------------------
        t = Date()
        var labeled: [String: String] = [:]  // displayId -> name
        for l in label {
            let parts = l.split(separator: "=", maxSplits: 1).map(String.init)
            guard parts.count == 2, !parts[1].isEmpty else { throw SpeakerIDError.badLabel(l) }
            let did = parts[0].uppercased()
            guard let c = clusters.first(where: { $0.displayId == did }) else {
                throw SpeakerIDError.clusterNotFound(did)
            }
            peopleDB.enroll(
                name: parts[1], embedding: c.embedding, source: inputURL.lastPathComponent,
                clusterId: c.clusterId, duration: c.totalSeconds)
            labeled[did] = parts[1]
            log("enrolled   \(did) → \(parts[1]) (\(fmt(c.totalSeconds))s of speech)")
        }
        if !label.isEmpty { try peopleDB.save(to: dbDir) }

        // --- 4. matching (runs against the DB *after* enrolment) ------------
        var matches: [SpeakerMatch] = []
        for c in clusters {
            let ranked = Matcher.rank(c.embedding, db: peopleDB, config: config)
            if let name = labeled[c.displayId] {
                matches.append(
                    SpeakerMatch(
                        speakerId: c.displayId, clusterId: c.clusterId, decision: .labeled,
                        personName: name, score: ranked.first(where: { $0.name == name })?.combined,
                        allScores: ranked, totalSpeechSeconds: c.totalSeconds,
                        turnCount: c.turns.count, clipPath: nil))
                continue
            }
            let (decision, best) = Matcher.decide(ranked, config: config)
            matches.append(
                SpeakerMatch(
                    speakerId: c.displayId, clusterId: c.clusterId, decision: decision,
                    personName: decision == .unknown ? nil : best?.name, score: best?.combined,
                    allScores: ranked, totalSpeechSeconds: c.totalSeconds,
                    turnCount: c.turns.count, clipPath: nil))
        }
        timings.embeddingMatchSeconds = Date().timeIntervalSince(t)

        // --- 5. clips for clusters we could not place -----------------------
        t = Date()
        let clipDir = outDir.appendingPathComponent("clips")
        for i in matches.indices where matches[i].decision != .auto && matches[i].decision != .labeled {
            guard let c = clusters.first(where: { $0.displayId == matches[i].speakerId }) else { continue }
            guard let clip = Diarization.bestClip(for: c, among: clusters, samples: samples) else { continue }
            try FileManager.default.createDirectory(at: clipDir, withIntermediateDirectories: true)
            let path = clipDir.appendingPathComponent("\(c.displayId).wav")
            try AudioTools.toMono16k(
                input: wav, output: path, startSeconds: clip.start, durationSeconds: clip.duration)
            matches[i].clipPath = path.path
        }
        timings.clipExtractionSeconds = Date().timeIntervalSince(t)

        // --- 6. transcription ----------------------------------------------
        let allTurns = clusters.flatMap { $0.turns }.sorted { $0.start < $1.start }
        var nameMap: [String: String] = [:]
        for m in matches {
            nameMap[m.speakerId] =
                (m.decision == .auto || m.decision == .labeled) ? (m.personName ?? m.speakerId) : m.speakerId
        }
        var turns: [TranscriptTurn] = []
        var engine = "none (--no-transcribe)"
        if !noTranscribe {
            t = Date()
            let words: [Word]
            switch language.lowercased() {
            case "en":
                engine = TranscriptionEngine.parakeetV2.rawValue
                words = try await Transcription.parakeet(samples: samples)
            case "no", "nb", "nn":
                engine = TranscriptionEngine.mlxWhisper.rawValue
                let proj = try resolveWhisperProject()
                words = try Transcription.whisper(
                    wav: wav, language: "no", projectDir: proj, model: whisperModel)
            default:
                throw ValidationError(
                    "--language must be en or no. Parakeet v3 covers 25 European languages but not "
                        + "Norwegian, so Norwegian goes through mlx-whisper.")
            }
            timings.transcriptionSeconds = Date().timeIntervalSince(t)
            turns = Transcription.align(words: words, turns: allTurns) { nameMap[$0] ?? $0 }
            log(
                "transcribe \(fmt(timings.transcriptionSeconds)) — \(words.count) words, "
                    + "\(turns.count) speaker turns (\(fmt(durationSeconds / max(timings.transcriptionSeconds, 0.001)))x realtime)"
            )
        }

        // --- 7. outputs -----------------------------------------------------
        timings.totalSeconds = Date().timeIntervalSince(t0)
        let matrix = buildMatrix(clusters: clusters, db: peopleDB)
        let result = RunResult(
            input: inputURL.path, audioDurationSeconds: durationSeconds, language: language,
            asrEngine: engine,
            diarizationModel: "pyannote community-1 (FluidAudio OfflineDiarizer, CoreML)",
            embeddingModel: "WeSpeaker ResNet34 256-d (FluidAudio Embedding.mlmodelc)",
            autoThreshold: config.autoThreshold, suggestThreshold: config.suggestThreshold,
            speakers: matches, turns: turns, timings: timings, similarityMatrix: matrix)

        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(result).write(to: outDir.appendingPathComponent("result.json"))
        try Report.transcriptMarkdown(result).write(
            to: outDir.appendingPathComponent("transcript.md"), atomically: true, encoding: .utf8)

        print("")
        print(Report.similarityTable(matrix))
        print("Speakers:")
        for m in matches.sorted(by: { $0.totalSpeechSeconds > $1.totalSpeechSeconds }) {
            let dur = String(format: "%.0fs", m.totalSpeechSeconds)
            switch m.decision {
            case .labeled:
                print("  \(m.speakerId) — enrolled as \(m.personName!) (\(dur))")
            case .auto:
                print(
                    "  \(m.speakerId) — \(m.personName!) "
                        + String(format: "(score %.3f, %@)", m.score ?? 0, dur))
            case .suggested:
                print(
                    "  \(m.speakerId) — MAYBE \(m.personName ?? "?") "
                        + String(format: "(score %.3f, below auto %.2f, %@)", m.score ?? 0, config.autoThreshold, dur))
                if let clip = m.clipPath {
                    print(
                        "      UNKNOWN \(m.speakerId) — listen: \(clip) — label with --label \(m.speakerId)=Name")
                }
            case .unknown:
                let hint = m.score.map { String(format: " best %.3f", $0) } ?? ""
                print("  \(m.speakerId) — unknown (\(dur)\(hint))")
                if let clip = m.clipPath {
                    print(
                        "      UNKNOWN \(m.speakerId) — listen: \(clip) — label with --label \(m.speakerId)=Name")
                }
            }
        }
        print("")
        print("timings: audio \(fmt(timings.audioConversionSeconds)) | diarize \(fmt(timings.diarizationSeconds)) | match \(fmt(timings.embeddingMatchSeconds)) | clips \(fmt(timings.clipExtractionSeconds)) | asr \(fmt(timings.transcriptionSeconds)) | total \(fmt(timings.totalSeconds))")
        print("wrote \(outDir.path)/transcript.md and result.json")
    }

    private func buildMatrix(clusters: [Cluster], db: PeopleDB) -> SimilarityMatrix {
        let ids = clusters.map { $0.displayId }
        let cc = clusters.map { a in clusters.map { b in Vec.cosine(a.embedding, b.embedding) } }
        let names = db.people.map { $0.name }
        let centroids = db.people.map { $0.centroid }
        let cp = clusters.map { a in centroids.map { Vec.cosine(a.embedding, $0) } }
        return SimilarityMatrix(
            clusterIds: ids, clusterToCluster: cc, personNames: names, clusterToPerson: cp)
    }

    private func resolveWhisperProject() throws -> URL {
        if let whisperProject { return URL(fileURLWithPath: whisperProject) }
        if let env = ProcessInfo.processInfo.environment["SPEAKERID_WHISPER_PROJECT"] {
            return URL(fileURLWithPath: env)
        }
        // Walk up from the executable and from the cwd looking for local/asr-whisper.
        var roots = [URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()]
        roots.append(URL(fileURLWithPath: FileManager.default.currentDirectoryPath))
        for var dir in roots {
            for _ in 0..<8 {
                for candidate in ["asr-whisper", "local/asr-whisper"] {
                    let p = dir.appendingPathComponent(candidate)
                    if FileManager.default.fileExists(atPath: p.appendingPathComponent("transcribe.py").path) {
                        return p
                    }
                }
                dir = dir.deletingLastPathComponent()
            }
        }
        throw SpeakerIDError.whisperProjectMissing("local/asr-whisper (searched upward from binary and cwd)")
    }

    private func fmt(_ v: Double) -> String { String(format: "%.1f", v) }
    private func log(_ s: String) { FileHandle.standardError.write(Data(("[speakerid] " + s + "\n").utf8)) }
}
