import Foundation

// Add #include "gsv.h" to the app's bridging header. Call this actor off the UI thread.
actor GSV {
    enum Failure: Error { case engine(String), emptyResult }
    private let handle: OpaquePointer

    init(models: URL) throws {
        guard let ptr = models.path.withCString({ gsv_create($0) }) else {
            throw Failure.engine(String(cString: gsv_error()))
        }
        handle = ptr
    }

    deinit { gsv_destroy(handle) }

    func synthesize(options: String, recordings: [Data]) throws -> Data {
        let storage = recordings.map { $0 as NSData }
        return try withExtendedLifetime(storage) {
            let clips = storage.map { gsv_bytes(data: $0.bytes, size: $0.length) }
            var output = gsv_result()
            let status = clips.withUnsafeBufferPointer { buffer in
                options.withCString { gsv_synthesize(handle, $0, buffer.baseAddress, buffer.count, &output) }
            }
            guard status == 0 else { throw Failure.engine(String(cString: gsv_error())) }
            defer { gsv_release(&output) }
            guard let bytes = output.wav.data else { throw Failure.emptyResult }
            return Data(bytes: bytes, count: output.wav.size)
        }
    }
}
