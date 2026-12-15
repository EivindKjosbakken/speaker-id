import Foundation

enum Report {

    static func hms(_ t: Double) -> String {
        let total = Int(t.rounded(.down))
        return String(format: "%02d:%02d:%02d", total / 3600, (total % 3600) / 60, total % 60)
    }

    static func transcriptMarkdown(_ r: RunResult) -> String {
        var s = "# Transcript\n\n"
        s += "- Source: `\(r.input)`\n"
        s += "- Duration: \(hms(r.audioDurationSeconds))\n"
        s += "- Language: `\(r.language)` — ASR: \(r.asrEngine)\n"
        s += "- Diarization: \(r.diarizationModel); embeddings: \(r.embeddingModel)\n\n"
        s += "## Speakers\n\n"
        for sp in r.speakers.sorted(by: { $0.totalSpeechSeconds > $1.totalSpeechSeconds }) {
            let name = sp.personName ?? "unknown"
            let score = sp.score.map { String(format: "%.3f", $0) } ?? "-"
            s += "- **\(sp.speakerId)** → \(name) (\(sp.decision.rawValue), score \(score), "
            s += String(format: "%.1f s over %d turns)\n", sp.totalSpeechSeconds, sp.turnCount)
        }
        s += "\n## Turns\n\n"
        for t in r.turns {
            s += "**[\(hms(t.start))] \(t.displayName):** \(t.text)\n\n"
        }
        return s
    }

    static func similarityTable(_ m: SimilarityMatrix) -> String {
        var out = ""
        if !m.clusterIds.isEmpty {
            out += "cluster x cluster cosine\n"
            out += "".padding(toLength: 12, withPad: " ", startingAt: 0)
            for c in m.clusterIds { out += c.padding(toLength: 12, withPad: " ", startingAt: 0) }
            out += "\n"
            for (i, c) in m.clusterIds.enumerated() {
                out += c.padding(toLength: 12, withPad: " ", startingAt: 0)
                for v in m.clusterToCluster[i] {
                    out += String(format: "%-12.3f", v)
                }
                out += "\n"
            }
        }
        if !m.personNames.isEmpty {
            out += "\ncluster x person cosine (raw centroid cosine, not the combined score)\n"
            out += "".padding(toLength: 12, withPad: " ", startingAt: 0)
            for p in m.personNames { out += p.padding(toLength: 14, withPad: " ", startingAt: 0) }
            out += "\n"
            for (i, c) in m.clusterIds.enumerated() {
                out += c.padding(toLength: 12, withPad: " ", startingAt: 0)
                for v in m.clusterToPerson[i] { out += String(format: "%-14.3f", v) }
                out += "\n"
            }
        }
        return out
    }
}
