import Foundation

// Checks CaptureBinding.swift against the shared golden vectors.
// Usage: swiftc CaptureBinding.swift main.swift -o vector-check && ./vector-check ../../tests/binding_vectors.json

struct VectorFile: Decodable {
    struct Vector: Decodable {
        let name: String
        let media_hex: String
        let lat: Double
        let lon: Double
        let captured_at_unix_ms: Int64
        let heading: Double
        let canonical: String
        let sha256: String
    }
    let vectors: [Vector]
}

func data(fromHex hex: String) -> Data {
    var bytes = [UInt8]()
    var index = hex.startIndex
    while index < hex.endIndex {
        let next = hex.index(index, offsetBy: 2)
        bytes.append(UInt8(hex[index..<next], radix: 16)!)
        index = next
    }
    return Data(bytes)
}

let path = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "../../tests/binding_vectors.json"
let file = try JSONDecoder().decode(VectorFile.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
var failures = 0
for v in file.vectors {
    let date = Date(timeIntervalSince1970: Double(v.captured_at_unix_ms) / 1000.0)
    let canonical = CaptureBinding.canonicalString(latitude: v.lat, longitude: v.lon, capturedAt: date, heading: v.heading)
    let hash = CaptureBinding.hash(media: data(fromHex: v.media_hex), latitude: v.lat, longitude: v.lon, capturedAt: date, heading: v.heading)
    let ok = canonical == v.canonical && hash == v.sha256
    if !ok { failures += 1 }
    print("\(ok ? "PASS" : "FAIL")  \(v.name)  \(canonical)")
}
print("\(file.vectors.count - failures)/\(file.vectors.count) vectors match")
exit(failures == 0 ? 0 : 1)
