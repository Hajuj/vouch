import CryptoKit
import Foundation

/// Reference implementation of the v1 capture binding for iOS / macOS clients.
///
///     canonical = "\(lat %.6f):\(lon %.6f):\(UTC yyyy-MM-dd'T'HH:mm:ss'Z'):\(heading %.2f)"
///     hash      = SHA-256(mediaBytes + ":" + canonical), lowercase hex
///
/// Compute it at the shutter over the exact bytes you will upload. The server
/// recomputes it (see `vouch_provenance.binding`) and rejects mismatches.
/// Altitude, pitch, roll and yaw are uploaded alongside but are not part of the hash.
public enum CaptureBinding {
    static let utcFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(identifier: "UTC")
        formatter.dateFormat = "yyyy-MM-dd'T'HH:mm:ss'Z'"
        return formatter
    }()

    public static func canonicalString(
        latitude: Double, longitude: Double, capturedAt: Date, heading: Double
    ) -> String {
        String(
            format: "%.6f:%.6f:%@:%.2f",
            latitude, longitude, utcFormatter.string(from: capturedAt), heading
        )
    }

    public static func hash(
        media: Data, latitude: Double, longitude: Double, capturedAt: Date, heading: Double
    ) -> String {
        var payload = media
        payload.append(Data(":".utf8))
        payload.append(Data(canonicalString(
            latitude: latitude, longitude: longitude, capturedAt: capturedAt, heading: heading
        ).utf8))
        return SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
    }
}
