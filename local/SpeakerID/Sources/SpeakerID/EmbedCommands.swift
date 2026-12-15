import ArgumentParser
import Foundation

/// Shared helper: decode a file and produce one speaker embedding for it.
///
/// The input is expected to hold a single voice (a solo clip, or the
/// concatenation of one speaker's turns). The diarizer is run with
/// `numSpeakers: 1` so the embedding is produced by exactly the same code path
/// as `process` uses per cluster — duration-weighted mean of the WeSpeaker
/// ResNet34 chunk embeddings, L2-normalised — and is therefore directly
/// comparable with everything already in the people database.
enum SingleVoice {
    static func embedding(of input: URL, dbDir: URL) async throws -> (
        embedding: [Float], seconds: Double
    ) {
        Diarization.modelsDirectoryOverride = try Diarization.modelsDirectory(
            linkRoot: dbDir.appendingPathComponent("model-links"))
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("speakerid-embed-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try AudioTools.toMono16k(input: input, output: tmp)
        let samples = try AudioTools.readSamples(tmp)
        let seconds = Double(samples.count) / 16000.0
        let (clusters, _) = try await Diarization.run(
            samples: samples, numSpeakers: 1, clusteringThreshold: nil)
        guard let c = clusters.first else { throw SpeakerIDError.noSpeech }
        return (c.embedding, seconds)
    }
}

struct EmbedCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "embed",
        abstract: "Print the 256-d L2-normalised speaker embedding of a single-voice audio file as JSON.")

    @Argument(help: "Audio file holding one voice (anything ffmpeg can decode).")
    var input: String

    @Option(name: .long, help: "People database directory (used only for the model link root).")
    var db: String = "\(NSHomeDirectory())/.speakerid"

    func run() async throws {
        let url = URL(fileURLWithPath: input).standardizedFileURL
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ValidationError("No such file: \(url.path)")
        }
        let (emb, seconds) = try await SingleVoice.embedding(
            of: url, dbDir: URL(fileURLWithPath: db))
        struct Out: Encodable {
            var source: String
            var seconds: Double
            var dim: Int
            var model: String
            var embedding: [Float]
        }
        let out = Out(
            source: url.path, seconds: seconds, dim: emb.count,
            model: "WeSpeaker ResNet34 256-d (FluidAudio Embedding.mlmodelc)", embedding: emb)
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        FileHandle.standardOutput.write(try enc.encode(out))
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}

struct MatchCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "match",
        abstract: "Score a single-voice audio file against every person in the database (JSON).")

    @Argument(help: "Audio file holding one voice.")
    var input: String

    @Option(name: .long, help: "People database directory.")
    var db: String = "\(NSHomeDirectory())/.speakerid"

    @Option(name: .long, help: "Override the auto-match threshold from config.json.")
    var autoThreshold: Double?

    @Option(name: .long, help: "Override the suggest threshold from config.json.")
    var suggestThreshold: Double?

    func run() async throws {
        let url = URL(fileURLWithPath: input).standardizedFileURL
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ValidationError("No such file: \(url.path)")
        }
        let dbDir = URL(fileURLWithPath: db)
        try PeopleDB.writeDefaultConfigIfMissing(in: dbDir)
        var config = PeopleDB.loadConfig(from: dbDir)
        if let autoThreshold { config.autoThreshold = autoThreshold }
        if let suggestThreshold { config.suggestThreshold = suggestThreshold }
        let peopleDB = try PeopleDB.load(from: dbDir)

        let (emb, seconds) = try await SingleVoice.embedding(of: url, dbDir: dbDir)
        let ranked = Matcher.rank(emb, db: peopleDB, config: config)
        let (decision, best) = Matcher.decide(ranked, config: config)

        struct Out: Encodable {
            var source: String
            var seconds: Double
            var decision: String
            var personName: String?
            var score: Double?
            var autoThreshold: Double
            var suggestThreshold: Double
            var allScores: [PersonScore]
            var embedding: [Float]
        }
        let out = Out(
            source: url.path, seconds: seconds, decision: decision.rawValue,
            personName: decision == .unknown ? nil : best?.name, score: best?.combined,
            autoThreshold: config.autoThreshold, suggestThreshold: config.suggestThreshold,
            allScores: ranked, embedding: emb)
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        FileHandle.standardOutput.write(try enc.encode(out))
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}

struct EnrollCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "enroll",
        abstract: "Enrol a single-voice audio file into the people database under a name.")

    @Argument(help: "Audio file holding one voice.")
    var input: String

    @Option(name: .long, help: "Person name to enrol the sample under.")
    var name: String

    @Option(name: .long, help: "People database directory.")
    var db: String = "\(NSHomeDirectory())/.speakerid"

    @Option(name: .long, help: "Source label recorded with the sample (default: the file name).")
    var source: String?

    @Option(name: .long, help: "Cluster id recorded with the sample.")
    var clusterId: String = "external"

    func run() async throws {
        let url = URL(fileURLWithPath: input).standardizedFileURL
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ValidationError("No such file: \(url.path)")
        }
        let dbDir = URL(fileURLWithPath: db)
        try PeopleDB.writeDefaultConfigIfMissing(in: dbDir)
        var peopleDB = try PeopleDB.load(from: dbDir)
        let (emb, seconds) = try await SingleVoice.embedding(of: url, dbDir: dbDir)
        peopleDB.enroll(
            name: name, embedding: emb, source: source ?? url.lastPathComponent,
            clusterId: clusterId, duration: seconds)
        try peopleDB.save(to: dbDir)
        print(String(format: "enrolled %@ from %@ (%.1fs)", name, url.lastPathComponent, seconds))
    }
}
