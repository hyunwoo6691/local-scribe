// AudioCapture.swift
// Capture system audio via ScreenCaptureKit and stream raw PCM to stdout.
//
// Output format: 16kHz, mono, int16 little-endian (raw, no header)
// Logs go to stderr only; stdout carries binary PCM exclusively.
//
// Exit: SIGINT (Ctrl+C) stops the stream and exits cleanly.
//
// Required macOS permission: Screen Recording
//   (System Settings -> Privacy & Security -> Screen Recording -> enable Terminal)
// Required macOS version: 13.0 Ventura or later
//
// Build:
//   swiftc AudioCapture.swift -o audio_capture \
//     -framework ScreenCaptureKit -framework CoreMedia -framework AVFoundation
//
// Run:
//   ./audio_capture          stream raw PCM to stdout until SIGINT
//   ./audio_capture --test   capture ~3s, print "RMS: 0.XXXX" to stdout, exit

import Foundation
import ScreenCaptureKit
import CoreMedia
import AVFoundation

let SAMPLE_RATE = 16000
let CHANNELS = 1

func logErr(_ message: String) {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
}

final class SystemAudioCapturer: NSObject, SCStreamOutput, SCStreamDelegate {
    private let testMode: Bool
    private var stream: SCStream?
    private let audioQueue = DispatchQueue(label: "localscribe.audio")

    // --test accumulators
    private var sumSquares: Double = 0
    private var sampleCount: Int = 0
    private let testLock = NSLock()

    init(testMode: Bool) {
        self.testMode = testMode
    }

    func start() {
        SCShareableContent.getWithCompletionHandler { [weak self] content, error in
            guard let self = self else { return }
            if let error = error {
                logErr("ERROR: Screen Recording permission denied or unavailable.")
                logErr("  \(error.localizedDescription)")
                logErr("  Grant access: System Settings -> Privacy & Security -> Screen Recording")
                exit(1)
            }
            guard let display = content?.displays.first else {
                logErr("ERROR: No display available for capture.")
                exit(1)
            }
            self.beginCapture(display: display)
        }
    }

    private func beginCapture(display: SCDisplay) {
        let filter = SCContentFilter(display: display, excludingApplications: [], exceptingWindows: [])

        let config = SCStreamConfiguration()
        config.capturesAudio = true
        config.excludesCurrentProcessAudio = true
        config.sampleRate = SAMPLE_RATE
        config.channelCount = CHANNELS
        // Minimal video footprint; we only consume the audio output.
        config.width = 2
        config.height = 2
        config.minimumFrameInterval = CMTime(value: 1, timescale: 1)

        let stream = SCStream(filter: filter, configuration: config, delegate: self)
        do {
            try stream.addStreamOutput(self, type: .audio, sampleHandlerQueue: audioQueue)
        } catch {
            logErr("ERROR: Failed to add audio output: \(error.localizedDescription)")
            exit(1)
        }
        self.stream = stream

        stream.startCapture { error in
            if let error = error {
                logErr("ERROR: Failed to start capture: \(error.localizedDescription)")
                exit(1)
            }
            logErr("audio_capture: streaming system audio (\(SAMPLE_RATE)Hz mono int16)")
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        logErr("ERROR: Stream stopped: \(error.localizedDescription)")
        exit(1)
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio else { return }
        guard CMSampleBufferGetNumSamples(sampleBuffer) > 0 else { return }

        var blockBuffer: CMBlockBuffer?
        var abl = AudioBufferList()
        let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: &abl,
            bufferListSize: MemoryLayout<AudioBufferList>.size,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: 0,
            blockBufferOut: &blockBuffer
        )
        guard status == noErr else { return }

        let buffers = UnsafeMutableAudioBufferListPointer(&abl)
        guard let first = buffers.first, let mData = first.mData else { return }

        let floatCount = Int(first.mDataByteSize) / MemoryLayout<Float32>.size
        guard floatCount > 0 else { return }
        let floatPtr = mData.bindMemory(to: Float32.self, capacity: floatCount)

        var pcm = [Int16](repeating: 0, count: floatCount)
        for i in 0..<floatCount {
            let clamped = max(-1.0, min(1.0, floatPtr[i]))
            pcm[i] = Int16((clamped * 32767.0).rounded())
        }

        if testMode {
            testLock.lock()
            for v in pcm {
                let f = Double(v) / 32768.0
                sumSquares += f * f
            }
            sampleCount += floatCount
            testLock.unlock()
        } else {
            pcm.withUnsafeBytes { raw in
                // Int16 is host-endian (little-endian on arm64/x86_64).
                FileHandle.standardOutput.write(Data(raw))
            }
        }
    }

    func finishTestAndExit() {
        testLock.lock()
        let rms = sampleCount > 0 ? (sumSquares / Double(sampleCount)).squareRoot() : 0
        let count = sampleCount
        testLock.unlock()
        stream?.stopCapture { _ in
            // stdout is reserved for machine-readable output in test mode too.
            print(String(format: "RMS: %.4f", rms))
            logErr("audio_capture: captured \(count) samples")
            exit(0)
        }
    }

    func stop() {
        stream?.stopCapture { _ in exit(0) }
    }
}

// MARK: - Entry point

let testMode = CommandLine.arguments.contains("--test")
let capturer = SystemAudioCapturer(testMode: testMode)

// Graceful SIGINT handling via a dispatch source (avoids C-handler capture limits).
signal(SIGINT, SIG_IGN)
let sigintSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
sigintSource.setEventHandler {
    logErr("audio_capture: SIGINT received, stopping")
    capturer.stop()
}
sigintSource.resume()

capturer.start()

if testMode {
    DispatchQueue.main.asyncAfter(deadline: .now() + 3.0) {
        capturer.finishTestAndExit()
    }
    // Safety timeout in case no audio callbacks arrive (e.g. permission issue).
    DispatchQueue.main.asyncAfter(deadline: .now() + 8.0) {
        logErr("ERROR: timed out waiting for audio (check Screen Recording permission)")
        exit(1)
    }
}

dispatchMain()
