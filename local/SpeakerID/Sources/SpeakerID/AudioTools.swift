import AVFoundation
import Foundation

enum AudioTools {

    static func which(_ tool: String) -> String? {
        let candidates = [
            "/opt/homebrew/bin/\(tool)", "/usr/local/bin/\(tool)", "/usr/bin/\(tool)",
        ]
        for c in candidates where FileManager.default.isExecutableFile(atPath: c) { return c }
        // Fall back to PATH lookup.
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        p.arguments = ["which", tool]
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        try? p.run()
        p.waitUntilExit()
        let out = String(
            data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if let out, !out.isEmpty, FileManager.default.isExecutableFile(atPath: out) { return out }
        return nil
    }

    @discardableResult
    static func run(_ exe: String, _ args: [String]) throws -> String {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: exe)
        p.arguments = args
        let out = Pipe()
        let err = Pipe()
        p.standardOutput = out
        p.standardError = err
        try p.run()
        // Drain concurrently so a large stdout cannot deadlock the pipe.
        let outData = out.fileHandleForReading.readDataToEndOfFile()
        let errData = err.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else {
            throw SpeakerIDError.ffmpegFailed(
                String(data: errData, encoding: .utf8)?.suffix(2000).description ?? "exit \(p.terminationStatus)")
        }
        return String(data: outData, encoding: .utf8) ?? ""
    }

    /// Decode any audio/video container into 16 kHz mono 16-bit PCM WAV.
    static func toMono16k(input: URL, output: URL, startSeconds: Double? = nil, durationSeconds: Double? = nil)
        throws
    {
        guard let ffmpeg = which("ffmpeg") else { throw SpeakerIDError.ffmpegMissing }
        var args = ["-nostdin", "-v", "error", "-y"]
        if let s = startSeconds { args += ["-ss", String(format: "%.3f", s)] }
        args += ["-i", input.path]
        if let d = durationSeconds { args += ["-t", String(format: "%.3f", d)] }
        args += ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", output.path]
        try run(ffmpeg, args)
    }

    /// Read a 16 kHz mono WAV into float samples.
    static func readSamples(_ url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
        let converter = AVAudioConverter(from: file.processingFormat, to: format)!
        var samples: [Float] = []
        samples.reserveCapacity(Int(file.length))
        let chunk: AVAudioFrameCount = 16000 * 30
        var finished = false
        while !finished {
            guard let outBuf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: chunk) else { break }
            var error: NSError?
            let status = converter.convert(to: outBuf, error: &error) { _, inStatus in
                guard
                    let inBuf = AVAudioPCMBuffer(
                        pcmFormat: file.processingFormat, frameCapacity: chunk)
                else {
                    inStatus.pointee = .endOfStream
                    return nil
                }
                do { try file.read(into: inBuf) } catch {
                    inStatus.pointee = .endOfStream
                    return nil
                }
                if inBuf.frameLength == 0 {
                    inStatus.pointee = .endOfStream
                    return nil
                }
                inStatus.pointee = .haveData
                return inBuf
            }
            if let error { throw error }
            if outBuf.frameLength == 0 { finished = true; break }
            if let ptr = outBuf.floatChannelData?[0] {
                samples.append(contentsOf: UnsafeBufferPointer(start: ptr, count: Int(outBuf.frameLength)))
            }
            if status == .endOfStream { finished = true }
        }
        return samples
    }

    static func rms(_ samples: ArraySlice<Float>) -> Double {
        guard !samples.isEmpty else { return 0 }
        var acc = 0.0
        for s in samples { acc += Double(s) * Double(s) }
        return (acc / Double(samples.count)).squareRoot()
    }
}
