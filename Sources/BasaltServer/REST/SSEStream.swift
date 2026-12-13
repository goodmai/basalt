import Foundation
import Hummingbird
import HTTPTypes
import NIOCore
import Synchronization

enum SSEStream {
    static let heartbeatFrame = ": keep-alive\n\n"

    static func response(
        headers: HTTPFields = [.contentType: "text/event-stream", .cacheControl: "no-cache"],
        bufferingPolicy: AsyncStream<ByteBuffer>.Continuation.BufferingPolicy = .unbounded,
        onDisconnect: (@Sendable () -> Void)? = nil,
        _ work: @Sendable @escaping (AsyncStream<ByteBuffer>.Continuation) async -> Void
    ) -> Response {
        let disconnected = Mutex(false)
        let triggerDisconnect: @Sendable () -> Void = {
            let first = disconnected.withLock { flag -> Bool in
                guard !flag else { return false }
                flag = true
                return true
            }
            if first { onDisconnect?() }
        }
        let body = ResponseBody { writer in
            let (stream, continuation) = AsyncStream<ByteBuffer>.makeStream(bufferingPolicy: bufferingPolicy)
            let producer = Task {
                await work(continuation)
                continuation.finish()
            }
            continuation.onTermination = { termination in
                if case .cancelled = termination {
                    producer.cancel()
                    triggerDisconnect()
                }
            }
            var completed = false
            defer {
                producer.cancel()
                continuation.finish()
                if !completed { triggerDisconnect() }
            }
            for await chunk in stream {
                try Task.checkCancellation()
                try await writer.write(chunk)
            }
            completed = true
            try await writer.finish(nil)
        }
        return Response(status: .ok, headers: headers, body: body)
    }

    static func throwingResponse(
        headers: HTTPFields,
        _ work: @Sendable @escaping (AsyncThrowingStream<ByteBuffer, any Error>.Continuation) async throws -> Void
    ) -> Response {
        let body = AsyncThrowingStream<ByteBuffer, any Error> { continuation in
            let task = Task {
                do {
                    try await work(continuation)
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
        return Response(status: .ok, headers: headers, body: ResponseBody(asyncSequence: body))
    }

    @discardableResult
    static func yield(_ buffer: ByteBuffer, to continuation: AsyncStream<ByteBuffer>.Continuation) -> Bool {
        guard !Task.isCancelled else { return false }
        if case .terminated = continuation.yield(buffer) {
            return false
        }
        return true
    }

    @discardableResult
    static func yield(_ buffer: ByteBuffer, to continuation: AsyncThrowingStream<ByteBuffer, any Error>.Continuation) -> Bool {
        guard !Task.isCancelled else { return false }
        if case .terminated = continuation.yield(buffer) {
            return false
        }
        return true
    }

    @discardableResult
    static func yieldEvent(
        _ name: String? = nil,
        data: String,
        to continuation: AsyncStream<ByteBuffer>.Continuation
    ) -> Bool {
        let frame = name.map { "event: \($0)\ndata: \(data)\n\n" } ?? "data: \(data)\n\n"
        return yield(ByteBuffer(string: frame), to: continuation)
    }

    @discardableResult
    static func yieldHeartbeat(to continuation: AsyncStream<ByteBuffer>.Continuation) -> Bool {
        yield(ByteBuffer(string: heartbeatFrame), to: continuation)
    }

    static func isCancellation(_ error: any Error) -> Bool {
        error is CancellationError || Task.isCancelled
    }
}
