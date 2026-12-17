// macOS System Audio Capture helper for Just Notes (ScreenCaptureKit).
// Captures online call audio (Zoom, Google Meet, Teams, etc.) at 16 kHz mono.
// Status and handshake JSON are written to stderr; raw PCM float32 audio is streamed to stdout.

import Foundation
@preconcurrency import ScreenCaptureKit
import CoreMedia
import AVFoundation

func logJSON(_ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj) else { return }
    var d = data
    d.append(Data("\n".utf8))
    FileHandle.standardError.write(d)
}

final class SystemAudioOutput: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of outputType: SCStreamOutputType) {
        guard outputType == .audio else { return }
        var blockBuffer: CMBlockBuffer?
        var audioBufferList = AudioBufferList()
        let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: &audioBufferList,
            bufferListSize: MemoryLayout<AudioBufferList>.size,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: 0,
            blockBufferOut: &blockBuffer
        )
        if status == noErr, let mData = audioBufferList.mBuffers.mData {
            let byteCount = Int(audioBufferList.mBuffers.mDataByteSize)
            if byteCount > 0 {
                let data = Data(bytes: mData, count: byteCount)
                FileHandle.standardOutput.write(data)
            }
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        logJSON(["error": error.localizedDescription])
        exit(1)
    }
}

Task {
    do {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        guard let display = content.displays.first else {
            logJSON(["error": "No display found"])
            exit(1)
        }
        let filter = SCContentFilter(display: display, excludingWindows: [])
        let config = SCStreamConfiguration()
        config.capturesAudio = true
        config.excludesCurrentProcessAudio = true
        config.sampleRate = 16000
        config.channelCount = 1
        config.width = 2
        config.height = 2
        config.minimumFrameInterval = CMTime(value: 1, timescale: 1)

        let output = SystemAudioOutput()
        let stream = SCStream(filter: filter, configuration: config, delegate: output)
        try stream.addStreamOutput(output, type: .audio, sampleHandlerQueue: DispatchQueue.global(qos: .userInteractive))
        try await stream.startCapture()

        logJSON(["ready": true, "sample_rate": 16000])

        // Wait for stdin to close (parent process finished or stopped)
        DispatchQueue.global().async {
            while let _ = readLine(strippingNewline: true) {
                // Keep running until stdin closes
            }
            Task { @MainActor in
                try? await stream.stopCapture()
                exit(0)
            }
        }
    } catch {
        logJSON(["error": error.localizedDescription])
        exit(1)
    }
}

dispatchMain()
