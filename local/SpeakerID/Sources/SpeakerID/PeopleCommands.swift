import ArgumentParser
import Foundation

struct PeopleCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "people",
        abstract: "Manage the enrolled-voice database.",
        subcommands: [ListPeople.self, RenamePerson.self, MergePeople.self, DeletePerson.self],
        defaultSubcommand: ListPeople.self)
}

struct DBOption: ParsableArguments {
    @Option(name: .long, help: "People database directory.")
    var db: String = "\(NSHomeDirectory())/.speakerid"

    var url: URL { URL(fileURLWithPath: db) }
}

struct ListPeople: ParsableCommand {
    static let configuration = CommandConfiguration(commandName: "list", abstract: "List enrolled people.")
    @OptionGroup var opts: DBOption

    func run() throws {
        let db = try PeopleDB.load(from: opts.url)
        let cfg = PeopleDB.loadConfig(from: opts.url)
        guard !db.people.isEmpty else {
            print("No people enrolled in \(opts.db)")
            return
        }
        print(
            "thresholds: auto \(cfg.autoThreshold), suggest \(cfg.suggestThreshold), centroid weight \(cfg.centroidWeight)"
        )
        for p in db.people.sorted(by: { $0.name < $1.name }) {
            let secs = p.samples.reduce(0) { $0 + $1.durationSeconds }
            print(
                p.name.padding(toLength: 20, withPad: " ", startingAt: 0)
                    + String(format: "%d samples, %.0fs enrolled", p.samples.count, secs))
            for s in p.samples {
                let src = s.source.count > 34 ? String(s.source.prefix(33)) + "…" : s.source
                print(
                    "    " + src.padding(toLength: 36, withPad: " ", startingAt: 0)
                        + s.clusterId.padding(toLength: 6, withPad: " ", startingAt: 0)
                        + String(format: "%7.1fs  ", s.durationSeconds)
                        + ISO8601DateFormatter().string(from: s.addedAt))
            }
        }
        // Cross-person similarity is the honest read on whether the DB can separate them.
        if db.people.count > 1 {
            print("\nperson x person cosine (centroids)")
            let names = db.people.map { $0.name }
            print("".padding(toLength: 16, withPad: " ", startingAt: 0)
                + names.map { $0.padding(toLength: 14, withPad: " ", startingAt: 0) }.joined())
            for a in db.people {
                var row = a.name.padding(toLength: 16, withPad: " ", startingAt: 0)
                for b in db.people { row += String(format: "%-14.3f", Vec.cosine(a.centroid, b.centroid)) }
                print(row)
            }
        }
    }
}

struct RenamePerson: ParsableCommand {
    static let configuration = CommandConfiguration(commandName: "rename", abstract: "Rename a person.")
    @OptionGroup var opts: DBOption
    @Argument var from: String
    @Argument var to: String

    func run() throws {
        var db = try PeopleDB.load(from: opts.url)
        guard let idx = db.people.firstIndex(where: { $0.name.lowercased() == from.lowercased() }) else {
            throw SpeakerIDError.personNotFound(from)
        }
        // Renaming onto a name someone already has would leave two people called
        // the same thing, and every lookup here resolves a name by first match —
        // so the other one's samples silently stop being reachable. Merge instead.
        if let taken = db.people.firstIndex(where: { $0.name.lowercased() == to.lowercased() }), taken != idx {
            throw ValidationError(
                "'\(db.people[taken].name)' already exists - use `people merge \(from) \(to)` instead")
        }
        db.people[idx].name = to
        try db.save(to: opts.url)
        print("renamed \(from) → \(to)")
    }
}

struct MergePeople: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "merge", abstract: "Merge <source> into <target>, keeping every enrolled sample.")
    @OptionGroup var opts: DBOption
    @Argument var source: String
    @Argument var target: String

    func run() throws {
        var db = try PeopleDB.load(from: opts.url)
        guard let si = db.people.firstIndex(where: { $0.name.lowercased() == source.lowercased() }) else {
            throw SpeakerIDError.personNotFound(source)
        }
        guard let ti = db.people.firstIndex(where: { $0.name.lowercased() == target.lowercased() }) else {
            throw SpeakerIDError.personNotFound(target)
        }
        guard si != ti else { throw ValidationError("source and target are the same person") }
        let moved = db.people[si].samples
        db.people[ti].samples.append(contentsOf: moved)
        db.people.remove(at: si)
        try db.save(to: opts.url)
        print("merged \(source) into \(target) (\(moved.count) samples moved)")
    }
}

struct DeletePerson: ParsableCommand {
    static let configuration = CommandConfiguration(commandName: "delete", abstract: "Delete a person.")
    @OptionGroup var opts: DBOption
    @Argument var name: String
    @Flag(name: .long, help: "Required: confirms the deletion is intended.")
    var yes: Bool = false

    func run() throws {
        var db = try PeopleDB.load(from: opts.url)
        guard let idx = db.people.firstIndex(where: { $0.name.lowercased() == name.lowercased() }) else {
            throw SpeakerIDError.personNotFound(name)
        }
        guard yes else {
            print("would delete \(db.people[idx].name) (\(db.people[idx].samples.count) samples). Re-run with --yes.")
            return
        }
        db.people.remove(at: idx)
        try db.save(to: opts.url)
        print("deleted \(name)")
    }
}
