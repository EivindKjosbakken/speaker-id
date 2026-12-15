import Foundation

struct EnrollmentSample: Codable, Sendable {
    var id: String
    var source: String
    var clusterId: String
    var durationSeconds: Double
    var addedAt: Date
    var embedding: [Float]
}

struct Person: Codable, Sendable {
    var id: String
    var name: String
    var samples: [EnrollmentSample]

    /// L2-normalised mean of every enrolled sample.
    var centroid: [Float] {
        Vec.normalize(Vec.mean(samples.map { $0.embedding }))
    }
}

struct DBConfig: Codable, Sendable {
    /// Calibrated on real recordings with this exact embedding (WeSpeaker ResNet34
    /// 256-d out of pyannote community-1): same speaker across files scored
    /// 0.768-0.811 (0.912 within one session), different speakers never exceeded
    /// 0.616. 0.70 sits in the gap; 0.65 is the lowest value that does not start
    /// suggesting known-different speakers.
    var autoThreshold: Double = 0.70
    var suggestThreshold: Double = 0.65
    /// Weight of the centroid term; the max-sample term gets (1 - this).
    var centroidWeight: Double = 0.5
}

struct PeopleDB: Codable, Sendable {
    var version: Int = 1
    var embeddingDim: Int = 0
    var people: [Person] = []

    private static func peopleURL(_ dir: URL) -> URL { dir.appendingPathComponent("people.json") }
    private static func configURL(_ dir: URL) -> URL { dir.appendingPathComponent("config.json") }

    static func load(from dir: URL) throws -> PeopleDB {
        let url = peopleURL(dir)
        guard FileManager.default.fileExists(atPath: url.path) else { return PeopleDB() }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        return try dec.decode(PeopleDB.self, from: Data(contentsOf: url))
    }

    func save(to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let url = Self.peopleURL(dir)
        let tmp = url.appendingPathExtension("tmp")
        try enc.encode(self).write(to: tmp)
        _ = try FileManager.default.replaceItemAt(url, withItemAt: tmp)
    }

    static func loadConfig(from dir: URL) -> DBConfig {
        let url = configURL(dir)
        guard let data = try? Data(contentsOf: url),
            let cfg = try? JSONDecoder().decode(DBConfig.self, from: data)
        else { return DBConfig() }
        return cfg
    }

    static func writeDefaultConfigIfMissing(in dir: URL) throws {
        let url = configURL(dir)
        guard !FileManager.default.fileExists(atPath: url.path) else { return }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(DBConfig()).write(to: url)
    }

    mutating func enroll(
        name: String, embedding: [Float], source: String, clusterId: String, duration: Double
    ) {
        let sample = EnrollmentSample(
            id: UUID().uuidString, source: source, clusterId: clusterId,
            durationSeconds: duration, addedAt: Date(), embedding: Vec.normalize(embedding))
        embeddingDim = embedding.count
        if let idx = people.firstIndex(where: { $0.name.lowercased() == name.lowercased() }) {
            people[idx].samples.append(sample)
        } else {
            people.append(Person(id: UUID().uuidString, name: name, samples: [sample]))
        }
    }

    func person(named name: String) -> Person? {
        people.first { $0.name.lowercased() == name.lowercased() }
    }
}
