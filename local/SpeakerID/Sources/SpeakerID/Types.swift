import Foundation

/// A contiguous stretch of speech attributed to one diarization cluster.
struct Turn: Codable, Sendable {
    var speakerId: String  // display id, e.g. SPEAKER_00
    var clusterId: String  // raw diarizer cluster id, e.g. S1
    var start: Double
    var end: Double
    var duration: Double { end - start }
}

/// One transcribed word with its time span, engine-agnostic.
struct Word: Codable, Sendable {
    var text: String
    var start: Double
    var end: Double
}

/// A turn plus the words that fall inside it.
struct TranscriptTurn: Codable, Sendable {
    var speakerId: String
    var displayName: String
    var start: Double
    var end: Double
    var text: String
}

/// How a cluster was resolved against the people database.
enum MatchDecision: String, Codable, Sendable {
    case auto  // score >= autoThreshold, assigned automatically
    case suggested  // score >= suggestThreshold, needs confirmation
    case unknown  // below suggestThreshold
    case labeled  // assigned by an explicit --label on this run
}

struct SpeakerMatch: Codable, Sendable {
    var speakerId: String
    var clusterId: String
    var decision: MatchDecision
    var personName: String?
    var score: Double?
    /// Every person in the DB with their score, best first.
    var allScores: [PersonScore]
    var totalSpeechSeconds: Double
    var turnCount: Int
    var clipPath: String?
}

struct PersonScore: Codable, Sendable {
    var name: String
    var combined: Double
    var centroid: Double
    var maxSample: Double
}

struct StageTimings: Codable, Sendable {
    var audioConversionSeconds: Double = 0
    var modelLoadSeconds: Double = 0
    var diarizationSeconds: Double = 0
    var embeddingMatchSeconds: Double = 0
    var transcriptionSeconds: Double = 0
    var clipExtractionSeconds: Double = 0
    var totalSeconds: Double = 0
}

struct RunResult: Codable, Sendable {
    var input: String
    var audioDurationSeconds: Double
    var language: String
    var asrEngine: String
    var diarizationModel: String
    var embeddingModel: String
    var autoThreshold: Double
    var suggestThreshold: Double
    var speakers: [SpeakerMatch]
    var turns: [TranscriptTurn]
    var timings: StageTimings
    var similarityMatrix: SimilarityMatrix
}

/// cluster x cluster and cluster x person cosine similarities, for calibration.
struct SimilarityMatrix: Codable, Sendable {
    var clusterIds: [String]
    var clusterToCluster: [[Double]]
    var personNames: [String]
    var clusterToPerson: [[Double]]
}

enum SpeakerIDError: Error, LocalizedError {
    case ffmpegMissing
    case ffmpegFailed(String)
    case noSpeech
    case badLabel(String)
    case whisperFailed(String)
    case whisperProjectMissing(String)
    case personNotFound(String)
    case clusterNotFound(String)
    case noEmbeddings(String)

    var errorDescription: String? {
        switch self {
        case .ffmpegMissing:
            return "ffmpeg not found on PATH. Install it (brew install ffmpeg)."
        case .ffmpegFailed(let m): return "ffmpeg failed: \(m)"
        case .noSpeech: return "Diarization produced no speech segments."
        case .badLabel(let l): return "Bad --label value '\(l)'. Expected SPEAKER_XX=Name."
        case .whisperFailed(let m): return "mlx-whisper failed: \(m)"
        case .whisperProjectMissing(let p):
            return
                "mlx-whisper uv project not found at \(p). Pass --whisper-project or set SPEAKERID_WHISPER_PROJECT."
        case .personNotFound(let n): return "No person named '\(n)' in the database."
        case .clusterNotFound(let c): return "No cluster '\(c)' in this run."
        case .noEmbeddings(let c): return "Cluster \(c) produced no usable embeddings."
        }
    }
}
