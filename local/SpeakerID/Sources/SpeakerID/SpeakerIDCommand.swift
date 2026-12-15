import ArgumentParser

@main
struct SpeakerIDCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "speakerid",
        abstract: "Local speaker identification: diarize, recognise known voices, transcribe.",
        subcommands: [
            ProcessCommand.self, PeopleCommand.self, EmbedCommand.self, MatchCommand.self,
            EnrollCommand.self,
        ],
        defaultSubcommand: ProcessCommand.self
    )
}
