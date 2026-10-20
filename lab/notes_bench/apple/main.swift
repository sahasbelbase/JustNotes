// Apple's on-device model (FoundationModels, macOS 26+) for the notes test. One JSON request per line on stdin:
// {"system", "user", "max_tokens", "shaped"}. "shaped": held to the notes shape by guided generation (like the
// llama.cpp grammar fallback in summarize.py). One JSON answer per line on stdout: {"text", "sec", "prompt_tokens", "output_tokens"}
// or {"error"}.
// Each request gets a fresh session, so nothing carries over between calls. Greedy, like the llama.cpp runs.
//
//     swiftc -O -o lab/notes_bench/apple/apple_fm lab/notes_bench/apple/main.swift

import Foundation
import FoundationModels

struct Request: Decodable { let system: String; let user: String; let max_tokens: Int; let shaped: Bool? }

// NOTES_SCHEMA in summarize.py
func notesSchema() throws -> GenerationSchema {
    func text(_ name: String) -> DynamicGenerationSchema.Property { .init(name: name, schema: .init(type: String.self)) }
    func list(_ name: String, of item: String, max: Int) -> DynamicGenerationSchema.Property {
        .init(name: name, schema: .init(arrayOf: .init(referenceTo: item), maximumElements: max))
    }
    let item = DynamicGenerationSchema(name: "Item", properties: [text("text"), text("at")])
    let action = DynamicGenerationSchema(name: "Action", properties: [text("who"), text("what"), text("when"), text("at")])
    let notes = DynamicGenerationSchema(name: "Notes", properties: [
        text("summary"), list("key_points", of: "Item", max: 12), list("decisions", of: "Item", max: 12),
        list("action_items", of: "Action", max: 15),
    ])
    return try GenerationSchema(root: notes, dependencies: [item, action])
}
let schema = try notesSchema()

func reply(_ object: [String: Any]) {
    let data = try! JSONSerialization.data(withJSONObject: object)
    FileHandle.standardOutput.write(data + Data("\n".utf8))
}

let model = SystemLanguageModel.default
guard case .available = model.availability else {
    reply(["error": "not available: \(model.availability)"])
    exit(1)
}
reply(["ready": true, "context_size": model.contextSize])

while let line = readLine(strippingNewline: true) {
    guard let request = try? JSONDecoder().decode(Request.self, from: Data(line.utf8)) else {
        reply(["error": "bad request"])
        continue
    }
    let started = Date()
    do {
        let session = LanguageModelSession(instructions: request.system)
        let tokens = try await model.tokenCount(for: session.transcript) + model.tokenCount(for: request.user)
        let options = GenerationOptions(samplingMode: .greedy, maximumResponseTokens: request.max_tokens)
        let text: String
        if request.shaped == true {
            text = try await session.respond(to: request.user, schema: schema, includeSchemaInPrompt: false, options: options).content.jsonString
        } else {
            text = try await session.respond(to: request.user, options: options).content
        }
        let sec = Date().timeIntervalSince(started)
        reply(["text": text, "sec": sec, "prompt_tokens": tokens, "output_tokens": try await model.tokenCount(for: text)])
    } catch {
        reply(["error": String(describing: error), "sec": Date().timeIntervalSince(started)])
    }
}
