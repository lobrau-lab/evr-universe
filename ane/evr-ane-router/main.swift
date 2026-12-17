import CoreML
import Foundation

// Persistent JSON-lines CoreML / ANE route classifier worker for EVRRouteClassifier.
// Input line:  {"indices":[...int32...],"length":N}
// Output line: {"probs":[p_chat, p_code]}

struct RouterRequest: Decodable {
    let indices: [Int32]
    let length: Int?
}

struct RouterResponse: Encodable {
    let probs: [Float]?
    let error: String?
}

func extractFloats(from array: MLMultiArray) -> [Float] {
    let count = array.count
    var out = [Float](repeating: 0, count: count)
    switch array.dataType {
    case .float32:
        let ptr = array.dataPointer.bindMemory(to: Float.self, capacity: count)
        for i in 0..<count { out[i] = ptr[i] }
    case .float16:
        let ptr = array.dataPointer.bindMemory(to: Float16.self, capacity: count)
        for i in 0..<count { out[i] = Float(ptr[i]) }
    default:
        for i in 0..<count { out[i] = array[i].floatValue }
    }
    return out
}

func writeJSONLine<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    if let data = try? encoder.encode(value), let str = String(data: data, encoding: .utf8) {
        print(str)
        fflush(stdout)
    }
}

func parseArgs() -> (modelPath: String, maxLen: Int, persistent: Bool) {
    var modelPath = "/Users/tk/projects/models/ane/router.mlmodelc"
    var maxLen = 128
    var persistent = false
    let args = CommandLine.arguments
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--model":
            if i + 1 < args.count { modelPath = args[i + 1]; i += 1 }
        case "--max-len":
            if i + 1 < args.count, let v = Int(args[i + 1]) { maxLen = v; i += 1 }
        case "--persistent":
            persistent = true
        default:
            break
        }
        i += 1
    }
    return (modelPath, maxLen, persistent)
}

func run() {
    let (modelPath, maxLen, persistent) = parseArgs()
    let modelURL = URL(fileURLWithPath: modelPath)
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine
    guard let model = try? MLModel(contentsOf: modelURL, configuration: config) else {
        fputs("evr-ane-router: failed to load CoreML model at \(modelPath)\n", stderr)
        exit(1)
    }

    func predict(_ indices: [Int32], validLen: Int) throws -> [Float] {
        let clampedLen = max(1, min(validLen, maxLen))
        let idxArr = try MLMultiArray(shape: [1, NSNumber(value: maxLen)], dataType: .int32)
        let maskArr = try MLMultiArray(shape: [1, NSNumber(value: maxLen)], dataType: .float32)
        let idxPtr = idxArr.dataPointer.bindMemory(to: Int32.self, capacity: maxLen)
        let maskPtr = maskArr.dataPointer.bindMemory(to: Float.self, capacity: maxLen)
        let invLen = Float(1.0) / Float(clampedLen)
        for j in 0..<maxLen {
            if j < clampedLen && j < indices.count {
                idxPtr[j] = indices[j]
                maskPtr[j] = invLen
            } else {
                idxPtr[j] = 0
                maskPtr[j] = 0.0
            }
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "indices": MLFeatureValue(multiArray: idxArr),
            "mask": MLFeatureValue(multiArray: maskArr),
        ])
        let out = try model.prediction(from: provider)
        guard let firstName = out.featureNames.sorted().first,
              let arr = out.featureValue(for: firstName)?.multiArrayValue else {
            throw NSError(domain: "evr-ane-router", code: 2, userInfo: [NSLocalizedDescriptionKey: "missing probs output"])
        }
        return extractFloats(from: arr)
    }

    func handleLine(_ line: String) {
        guard let data = line.data(using: .utf8),
              let req = try? JSONDecoder().decode(RouterRequest.self, from: data) else {
            writeJSONLine(RouterResponse(probs: nil, error: "invalid JSON request"))
            return
        }
        let validLen = req.length ?? req.indices.count
        do {
            let probs = try predict(req.indices, validLen: validLen)
            writeJSONLine(RouterResponse(probs: probs, error: nil))
        } catch {
            writeJSONLine(RouterResponse(probs: nil, error: error.localizedDescription))
        }
    }

    if persistent {
        print("{\"ready\":true}")
        fflush(stdout)
        while let line = readLine(strippingNewline: true) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            handleLine(trimmed)
        }
    } else {
        let all = String(data: FileHandle.standardInput.readDataToEndOfFile(), encoding: .utf8) ?? ""
        let trimmed = all.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            handleLine(trimmed)
        }
    }
}

run()
