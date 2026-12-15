import FluidAudio
import Foundation

enum TranscriptionEngine: String {
    case parakeetV2 = "parakeet-tdt-0.6b-v2 (CoreML, FluidAudio)"
    case mlxWhisper = "mlx-community/whisper-large-v3-turbo (mlx-whisper)"
}

enum Transcription {

    /// English: Parakeet TDT 0.6B v2, the English-only CoreML model already in the
    /// FluidAudio cache. (v3 is multilingual but does NOT cover Norwegian, and the
    /// cache lacks the JointDecisionv3/int8-encoder files current FluidAudio wants.)
    static func parakeet(samples: [Float]) async throws -> [Word] {
        ModelHub.offlineMode = true
        let dir = Diarization.modelsDirectory().appendingPathComponent("parakeet-tdt-0.6b-v2-coreml")
        let models = try await AsrModels.load(from: dir, version: .v2)
        let manager = AsrManager(config: .default)
        try await manager.loadModels(models)
        var state = try TdtDecoderState(decoderLayers: models.version.decoderLayers)
        let result = try await manager.transcribe(samples, decoderState: &state)
        guard let timings = result.tokenTimings, !timings.isEmpty else {
            // No timings: hand back the whole text as one span.
            return [Word(text: result.text, start: 0, end: result.duration)]
        }
        return buildWordTimings(from: timings).map {
            Word(text: $0.word.trimmingCharacters(in: .whitespaces), start: $0.startTime, end: $0.endTime)
        }
        .filter { !$0.text.isEmpty }
    }

    /// Norwegian (and any other language Parakeet does not cover): mlx-whisper
    /// large-v3-turbo, run as a subprocess out of local/asr-whisper.
    static func whisper(wav: URL, language: String, projectDir: URL, model: String) throws -> [Word] {
        let script = projectDir.appendingPathComponent("transcribe.py")
        guard FileManager.default.fileExists(atPath: script.path) else {
            throw SpeakerIDError.whisperProjectMissing(projectDir.path)
        }
        guard let uv = AudioTools.which("uv") ?? AudioTools.which("uvx") else {
            throw SpeakerIDError.whisperFailed("uv not found on PATH")
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: uv)
        p.arguments = [
            "run", "--project", projectDir.path, "python", script.path,
            "--audio", wav.path, "--language", language, "--model", model,
        ]
        let out = Pipe()
        let err = Pipe()
        p.standardOutput = out
        p.standardError = err
        // Let uv's own progress reach the terminal via stderr capture, printed on failure.
        try p.run()
        let outData = out.fileHandleForReading.readDataToEndOfFile()
        let errData = err.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else {
            throw SpeakerIDError.whisperFailed(
                String(data: errData, encoding: .utf8)?.suffix(3000).description ?? "exit \(p.terminationStatus)")
        }
        struct WhisperOut: Decodable {
            struct W: Decodable {
                let word: String
                let start: Double
                let end: Double
            }
            let words: [W]
        }
        let decoded = try JSONDecoder().decode(WhisperOut.self, from: outData)
        return decoded.words
            .map { Word(text: $0.word.trimmingCharacters(in: .whitespaces), start: $0.start, end: $0.end) }
            .filter { !$0.text.isEmpty }
    }

    /// Assign each word to the diarization turn it overlaps most, then merge
    /// consecutive words that landed on the same turn.
    static func align(words: [Word], turns: [Turn], nameFor: (String) -> String) -> [TranscriptTurn] {
        guard !turns.isEmpty else { return [] }
        let sortedTurns = turns.sorted { $0.start < $1.start }
        var bucket = [Int: [Word]]()
        for w in words {
            var bestIdx = -1
            var bestOverlap = 0.0
            for (i, t) in sortedTurns.enumerated() {
                if t.start > w.end { break }
                let ov = min(w.end, t.end) - max(w.start, t.start)
                if ov > bestOverlap { bestOverlap = ov; bestIdx = i }
            }
            if bestIdx < 0 {
                // No overlap at all (word sits in a diarization gap): snap to
                // the nearest turn by centre distance.
                let c = (w.start + w.end) / 2
                bestIdx =
                    sortedTurns.indices.min {
                        abs(((sortedTurns[$0].start + sortedTurns[$0].end) / 2) - c)
                            < abs(((sortedTurns[$1].start + sortedTurns[$1].end) / 2) - c)
                    } ?? 0
            }
            bucket[bestIdx, default: []].append(w)
        }

        var out: [TranscriptTurn] = []
        for i in sortedTurns.indices {
            guard let ws = bucket[i], !ws.isEmpty else { continue }
            let t = sortedTurns[i]
            let text = ws.map(\.text).joined(separator: " ")
            let entry = TranscriptTurn(
                speakerId: t.speakerId, displayName: nameFor(t.speakerId),
                start: ws.first!.start, end: ws.last!.end, text: text)
            if var last = out.last, last.speakerId == entry.speakerId, entry.start - last.end < 2.0 {
                last.end = entry.end
                last.text += " " + entry.text
                out[out.count - 1] = last
            } else {
                out.append(entry)
            }
        }
        return out
    }
}
