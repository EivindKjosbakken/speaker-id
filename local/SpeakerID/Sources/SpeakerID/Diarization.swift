import CoreML
import FluidAudio
import Foundation

/// Everything the pipeline learns about one diarization cluster.
struct Cluster {
    var clusterId: String  // raw diarizer id, e.g. "S1"
    var displayId: String  // stable id we show, e.g. "SPEAKER_00"
    var turns: [Turn]
    var embedding: [Float]  // duration-weighted, L2-normalised
    /// PLDA-whitened representation (128-d), duration-weighted mean. Kept for
    /// calibration work; matching uses `embedding`.
    var rho: [Float]
    var totalSeconds: Double { turns.reduce(0) { $0 + $1.duration } }
}

enum Diarization {

    /// Model cache used by FluidVoice / the FluidAudio Swift package.
    /// Read-only: `ModelHub.offlineMode` is switched on so nothing is ever
    /// downloaded into or purged from this directory.
    static func realModelsDirectory() -> URL {
        if let override = ProcessInfo.processInfo.environment["FLUIDAUDIO_MODELS_DIR"] {
            return URL(fileURLWithPath: override)
        }
        return FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("FluidAudio", isDirectory: true)
            .appendingPathComponent("Models", isDirectory: true)
    }

    /// FluidAudio 0.15 looks for repo folders with the `-coreml` suffix stripped
    /// (`speaker-diarization`), while the cache FluidVoice populated uses the
    /// older full repo name (`speaker-diarization-coreml`). Rather than renaming
    /// anything inside `~/Library`, mirror the cache as a directory of symlinks
    /// under our own state directory and point FluidAudio at that.
    static func modelsDirectory(linkRoot: URL) throws -> URL {
        let real = realModelsDirectory()
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: real.path) else { return real }
        // If the cache already uses the new names, use it directly.
        if entries.contains("speaker-diarization") { return real }
        try fm.createDirectory(at: linkRoot, withIntermediateDirectories: true)
        for entry in entries where !entry.hasPrefix(".") {
            var isDir: ObjCBool = false
            let src = real.appendingPathComponent(entry)
            guard fm.fileExists(atPath: src.path, isDirectory: &isDir), isDir.boolValue else { continue }
            for name in Set([entry, entry.replacingOccurrences(of: "-coreml", with: "")]) {
                let link = linkRoot.appendingPathComponent(name)
                if (try? fm.destinationOfSymbolicLink(atPath: link.path)) == src.path { continue }
                try? fm.removeItem(at: link)
                try fm.createSymbolicLink(at: link, withDestinationURL: src)
            }
        }
        return linkRoot
    }

    /// Set by the running command so the model loaders can find the link root.
    nonisolated(unsafe) static var modelsDirectoryOverride: URL?

    static func modelsDirectory() -> URL { modelsDirectoryOverride ?? realModelsDirectory() }

    static func loadModels() async throws -> OfflineDiarizerModels {
        ModelHub.offlineMode = true
        let config = MLModelConfiguration()
        config.computeUnits = .all
        return try await OfflineDiarizerModels.load(from: modelsDirectory(), configuration: config)
    }

    /// Run the pyannote community-1 offline pipeline and fold its output into clusters.
    static func run(samples: [Float], numSpeakers: Int?, clusteringThreshold: Double?) async throws
        -> (clusters: [Cluster], rawSegments: [TimedSpeakerSegment])
    {
        var cfg = OfflineDiarizerConfig()
        cfg.exposeChunkEmbeddings = true
        if let numSpeakers { cfg.clustering.numSpeakers = numSpeakers }
        if let clusteringThreshold { cfg.clustering.threshold = clusteringThreshold }

        let manager = OfflineDiarizerManager(config: cfg)
        manager.initialize(models: try await loadModels())
        let result = try await manager.process(audio: samples)

        guard !result.segments.isEmpty else { throw SpeakerIDError.noSpeech }

        // Stable display ids ordered by first appearance.
        var order: [String] = []
        for s in result.segments.sorted(by: { $0.startTimeSeconds < $1.startTimeSeconds })
        where !order.contains(s.speakerId) {
            order.append(s.speakerId)
        }
        var displayId: [String: String] = [:]
        for (i, cid) in order.enumerated() {
            displayId[cid] = String(format: "SPEAKER_%02d", i)
        }

        // Per-cluster embedding: duration-weighted mean of the per-chunk
        // embeddings the pipeline assigned to that cluster, then L2-normalised.
        var vecs: [String: [[Float]]] = [:]
        var weights: [String: [Double]] = [:]
        var rhos: [String: [[Float]]] = [:]
        for ce in result.chunkEmbeddings ?? [] {
            guard !ce.embedding256.isEmpty else { continue }
            let w = max(0.001, ce.endTimeSeconds - ce.startTimeSeconds)
            vecs[ce.speakerId, default: []].append(ce.embedding256)
            weights[ce.speakerId, default: []].append(w)
            if !ce.rho128.isEmpty { rhos[ce.speakerId, default: []].append(ce.rho128.map { Float($0) }) }
        }
        // Fallback for builds that do not populate chunkEmbeddings.
        if vecs.isEmpty {
            for s in result.segments where !s.embedding.isEmpty {
                vecs[s.speakerId, default: []].append(s.embedding)
                weights[s.speakerId, default: []].append(Double(s.durationSeconds))
            }
        }

        var clusters: [Cluster] = []
        for cid in order {
            let did = displayId[cid]!
            let turns =
                result.segments
                .filter { $0.speakerId == cid }
                .map {
                    Turn(
                        speakerId: did, clusterId: cid, start: Double($0.startTimeSeconds),
                        end: Double($0.endTimeSeconds))
                }
                .sorted { $0.start < $1.start }
            guard let vs = vecs[cid], !vs.isEmpty else { throw SpeakerIDError.noEmbeddings(did) }
            let emb = Vec.normalize(Vec.weightedMean(vs, weights: weights[cid] ?? []))
            let rho = rhos[cid].map { Vec.weightedMean($0, weights: weights[cid] ?? []) } ?? []
            clusters.append(
                Cluster(clusterId: cid, displayId: did, turns: turns, embedding: emb, rho: rho))
        }
        return (clusters, result.segments)
    }

    /// Find the cleanest 3-10 s single-speaker window for a cluster:
    /// no overlap with any other cluster's turns, highest RMS.
    static func bestClip(
        for cluster: Cluster, among all: [Cluster], samples: [Float], sampleRate: Double = 16000
    ) -> (start: Double, duration: Double)? {
        let others = all.filter { $0.clusterId != cluster.clusterId }.flatMap { $0.turns }
        var best: (start: Double, duration: Double, score: Double)?
        for turn in cluster.turns {
            // Trim the turn against every overlapping foreign turn.
            var free: [(Double, Double)] = [(turn.start, turn.end)]
            for o in others where o.end > turn.start && o.start < turn.end {
                var next: [(Double, Double)] = []
                for (s, e) in free {
                    if o.start > s { next.append((s, min(e, o.start))) }
                    if o.end < e { next.append((max(s, o.end), e)) }
                }
                free = next.filter { $0.1 - $0.0 > 0.05 }
            }
            for (s, e) in free {
                let dur = min(10.0, e - s)
                guard dur >= 3.0 else { continue }
                // Centre the window in the free span.
                let start = s + max(0, ((e - s) - dur) / 2)
                let lo = Int(start * sampleRate), hi = min(samples.count, Int((start + dur) * sampleRate))
                guard lo < hi else { continue }
                let energy = AudioTools.rms(samples[lo..<hi])
                let score = energy * dur
                if best == nil || score > best!.score { best = (start, dur, score) }
            }
        }
        guard let b = best else { return nil }
        return (b.start, b.duration)
    }
}
