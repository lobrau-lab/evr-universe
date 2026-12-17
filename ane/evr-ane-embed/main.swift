import CoreML
import Foundation

// Persistent JSON-lines CoreML / ANE embedding worker for evrd CommandBackend.
// Startup greeting (--persistent): {"ready":true}
// Request line:  {"operation":"embeddings","inputs":["..."]}
// Response line: {"data":[[...float32...]]}

struct VocabConfig: Decodable {
    let vocab: [String: Int32]
    let cls_id: Int32
    let sep_id: Int32
    let unk_id: Int32
    let pad_id: Int32
    let seq_len: Int
    let do_lower_case: Bool?
}

struct EmbedRequest: Decodable {
    let operation: String?
    let inputs: [String]?
}

struct EmbedResponse: Encodable {
    let data: [[Float]]?
    let error: String?
}

final class WordPieceTokenizer {
    let vocab: [String: Int32]
    let clsId: Int32
    let sepId: Int32
    let unkId: Int32
    let padId: Int32
    let seqLen: Int
    let doLower: Bool

    init(config: VocabConfig) {
        self.vocab = config.vocab
        self.clsId = config.cls_id
        self.sepId = config.sep_id
        self.unkId = config.unk_id
        self.padId = config.pad_id
        self.seqLen = config.seq_len
        self.doLower = config.do_lower_case ?? true
    }

    private func basicTokenize(_ text: String) -> [String] {
        let s = doLower ? text.lowercased() : text
        var tokens: [String] = []
        var current = ""
        for scalar in s.unicodeScalars {
            if CharacterSet.whitespacesAndNewlines.contains(scalar) {
                if !current.isEmpty {
                    tokens.append(current)
                    current = ""
                }
            } else if CharacterSet.punctuationCharacters.contains(scalar) || CharacterSet.symbols.contains(scalar) {
                if !current.isEmpty {
                    tokens.append(current)
                    current = ""
                }
                tokens.append(String(scalar))
            } else {
                current.unicodeScalars.append(scalar)
            }
        }
        if !current.isEmpty {
            tokens.append(current)
        }
        return tokens
    }

    func encode(_ text: String) -> ([Int32], [Int32]) {
        var ids: [Int32] = [clsId]
        let maxContent = max(0, seqLen - 2)
        outer: for word in basicTokenize(text) {
            if ids.count - 1 >= maxContent { break }
            let chars = Array(word)
            var start = 0
            var subIds: [Int32] = []
            var isBad = false
            while start < chars.count {
                var end = chars.count
                var found: Int32? = nil
                while start < end {
                    var substr = String(chars[start..<end])
                    if start > 0 { substr = "##" + substr }
                    if let tid = vocab[substr] {
                        found = tid
                        break
                    }
                    end -= 1
                }
                if let tid = found {
                    subIds.append(tid)
                    start = end
                } else {
                    isBad = true
                    break
                }
            }
            if isBad {
                ids.append(unkId)
            } else {
                for tid in subIds {
                    if ids.count - 1 >= maxContent { break outer }
                    ids.append(tid)
                }
            }
        }
        ids.append(sepId)
        var mask = Array(repeating: Int32(1), count: ids.count)
        while ids.count < seqLen {
            ids.append(padId)
            mask.append(0)
        }
        return (ids, mask)
    }
}

func l2Normalize(_ vec: [Float]) -> [Float] {
    var sumSq: Double = 0.0
    for v in vec { sumSq += Double(v) * Double(v) }
    let norm = sqrt(sumSq)
    if norm <= 1e-12 { return vec }
    let inv = Float(1.0 / norm)
    return vec.map { $0 * inv }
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

func parseArgs() -> (modelPath: String, vocabPath: String, persistent: Bool) {
    var modelPath = "/Users/tk/projects/models/ane/embed.mlmodelc"
    var vocabPath = ""
    var persistent = false
    let args = CommandLine.arguments
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--model":
            if i + 1 < args.count { modelPath = args[i + 1]; i += 1 }
        case "--vocab":
            if i + 1 < args.count { vocabPath = args[i + 1]; i += 1 }
        case "--persistent":
            persistent = true
        default:
            break
        }
        i += 1
    }
    if vocabPath.isEmpty {
        let dir = (modelPath as NSString).deletingLastPathComponent
        vocabPath = (dir as NSString).appendingPathComponent("embed.vocab.json")
    }
    return (modelPath, vocabPath, persistent)
}

func run() {
    let (modelPath, vocabPath, persistent) = parseArgs()
    let modelURL = URL(fileURLWithPath: modelPath)
    let vocabURL = URL(fileURLWithPath: vocabPath)

    guard let vocabData = try? Data(contentsOf: vocabURL),
          let vocabCfg = try? JSONDecoder().decode(VocabConfig.self, from: vocabData) else {
        fputs("evr-ane-embed: failed to load vocab at \(vocabPath)\n", stderr)
        exit(1)
    }
    let tokenizer = WordPieceTokenizer(config: vocabCfg)

    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine
    guard let model = try? MLModel(contentsOf: modelURL, configuration: config) else {
        fputs("evr-ane-embed: failed to load CoreML model at \(modelPath)\n", stderr)
        exit(1)
    }

    let seqLen = tokenizer.seqLen

    func embedSingle(_ text: String) throws -> [Float] {
        let (ids, mask) = tokenizer.encode(text)
        let idsArr = try MLMultiArray(shape: [1, NSNumber(value: seqLen)], dataType: .int32)
        let maskArr = try MLMultiArray(shape: [1, NSNumber(value: seqLen)], dataType: .int32)
        let idsPtr = idsArr.dataPointer.bindMemory(to: Int32.self, capacity: seqLen)
        let maskPtr = maskArr.dataPointer.bindMemory(to: Int32.self, capacity: seqLen)
        for j in 0..<seqLen {
            idsPtr[j] = ids[j]
            maskPtr[j] = mask[j]
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLFeatureValue(multiArray: idsArr),
            "attention_mask": MLFeatureValue(multiArray: maskArr),
        ])
        let out = try model.prediction(from: provider)
        guard let firstName = out.featureNames.sorted().first,
              let arr = out.featureValue(for: firstName)?.multiArrayValue else {
            throw NSError(domain: "evr-ane-embed", code: 2, userInfo: [NSLocalizedDescriptionKey: "missing multiarray output"])
        }
        return l2Normalize(extractFloats(from: arr))
    }

    func handleLine(_ line: String) {
        guard let data = line.data(using: .utf8),
              let req = try? JSONDecoder().decode(EmbedRequest.self, from: data) else {
            writeJSONLine(EmbedResponse(data: nil, error: "invalid JSON request"))
            return
        }
        let inputs = req.inputs ?? []
        var vectors: [[Float]] = []
        vectors.reserveCapacity(inputs.count)
        do {
            for text in inputs {
                vectors.append(try embedSingle(text))
            }
            writeJSONLine(EmbedResponse(data: vectors, error: nil))
        } catch {
            writeJSONLine(EmbedResponse(data: nil, error: error.localizedDescription))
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
