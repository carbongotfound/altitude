import CSherpa
import Foundation

public protocol VoiceTranscriber: Sendable {
    func transcribe(_ samples: [Float], draft: Bool) -> String
}

extension Whisper: VoiceTranscriber {}

/// An opt-in local RU/EN transducer for the existing 16 kHz listener.
public final class GigaAM: VoiceTranscriber, @unchecked Sendable {
    public static let directory = ProcessInfo.processInfo.environment["ALTITUDE_GIGAAM_DIR"]
        .flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0) }
    private let recognizer: OpaquePointer
    private let lock = NSLock()

    public init(directory: URL) throws {
        guard dlsym(UnsafeMutableRawPointer(bitPattern: -2), "SherpaOnnxCreateOfflineRecognizer") != nil else {
            throw ProviderError(message: "GigaAM requires the sherpa-onnx runtime")
        }
        let paths = ["encoder.int8.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"]
            .map { directory.appendingPathComponent($0).path }
        for path in paths where !FileManager.default.isReadableFile(atPath: path) {
            throw ProviderError(message: "Missing GigaAM file: \(path)")
        }
        guard let model = AltitudeCreateGigaAM(paths[0], paths[1], paths[2], paths[3]) else {
            throw ProviderError(message: "Could not load GigaAM v4 from \(directory.path)")
        }
        recognizer = model
    }

    deinit { SherpaOnnxDestroyOfflineRecognizer(recognizer) }

    public func transcribe(_ samples: [Float], draft: Bool) -> String {
        guard !samples.isEmpty, let count = Int32(exactly: samples.count) else { return "" }
        lock.lock()
        defer { lock.unlock() }
        guard let stream = SherpaOnnxCreateOfflineStream(recognizer) else { return "" }
        defer { SherpaOnnxDestroyOfflineStream(stream) }
        samples.withUnsafeBufferPointer {
            SherpaOnnxAcceptWaveformOffline(stream, 16000, $0.baseAddress, count)
        }
        SherpaOnnxDecodeOfflineStream(recognizer, stream)
        guard let result = SherpaOnnxGetOfflineStreamResult(stream) else { return "" }
        defer { SherpaOnnxDestroyOfflineRecognizerResult(result) }
        guard let text = result.pointee.text else { return "" }
        return String(cString: text).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
