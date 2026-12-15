import Foundation

enum Vec {
    static func dot(_ a: [Float], _ b: [Float]) -> Double {
        let n = min(a.count, b.count)
        var acc = 0.0
        for i in 0..<n { acc += Double(a[i]) * Double(b[i]) }
        return acc
    }

    static func norm(_ a: [Float]) -> Double { dot(a, a).squareRoot() }

    static func normalize(_ a: [Float]) -> [Float] {
        let n = norm(a)
        guard n > 1e-9 else { return a }
        return a.map { Float(Double($0) / n) }
    }

    static func cosine(_ a: [Float], _ b: [Float]) -> Double {
        let na = norm(a), nb = norm(b)
        guard na > 1e-9, nb > 1e-9 else { return 0 }
        return dot(a, b) / (na * nb)
    }

    static func mean(_ vs: [[Float]]) -> [Float] {
        guard let first = vs.first else { return [] }
        var acc = [Double](repeating: 0, count: first.count)
        var used = 0
        for v in vs where v.count == first.count {
            for i in 0..<v.count { acc[i] += Double(v[i]) }
            used += 1
        }
        guard used > 0 else { return [] }
        return acc.map { Float($0 / Double(used)) }
    }

    /// Weighted mean; weights are typically segment durations.
    static func weightedMean(_ vs: [[Float]], weights: [Double]) -> [Float] {
        guard let first = vs.first, vs.count == weights.count else { return mean(vs) }
        var acc = [Double](repeating: 0, count: first.count)
        var wsum = 0.0
        for (v, w) in zip(vs, weights) where v.count == first.count && w > 0 {
            for i in 0..<v.count { acc[i] += Double(v[i]) * w }
            wsum += w
        }
        guard wsum > 0 else { return mean(vs) }
        return acc.map { Float($0 / wsum) }
    }
}

enum Matcher {
    /// Score a query embedding against one person.
    /// combined = w*cos(centroid) + (1-w)*max_i cos(sample_i)
    static func score(_ query: [Float], person: Person, centroidWeight: Double) -> PersonScore {
        let c = Vec.cosine(query, person.centroid)
        let m = person.samples.map { Vec.cosine(query, $0.embedding) }.max() ?? 0
        return PersonScore(
            name: person.name,
            combined: centroidWeight * c + (1 - centroidWeight) * m,
            centroid: c, maxSample: m)
    }

    static func rank(_ query: [Float], db: PeopleDB, config: DBConfig) -> [PersonScore] {
        db.people
            .map { score(query, person: $0, centroidWeight: config.centroidWeight) }
            .sorted { $0.combined > $1.combined }
    }

    static func decide(_ ranked: [PersonScore], config: DBConfig) -> (MatchDecision, PersonScore?) {
        guard let best = ranked.first else { return (.unknown, nil) }
        if best.combined >= config.autoThreshold { return (.auto, best) }
        if best.combined >= config.suggestThreshold { return (.suggested, best) }
        return (.unknown, best)
    }
}
