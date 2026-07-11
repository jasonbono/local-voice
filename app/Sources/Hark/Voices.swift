import Foundation

struct Voice {
    let id: String
    let name: String
    let flag: String
    let gender: String
    let blurb: String
}

/// Voice catalog. Mirrors the daemon's curated list and refreshes from
/// GET /voices when the daemon is up, so the two never drift for long.
enum Voices {
    private(set) static var all: [Voice] = builtin

    static let builtin: [Voice] = [
        Voice(id: "af_heart",    name: "Heart",    flag: "🇺🇸", gender: "F", blurb: "Warm, natural — the flagship"),
        Voice(id: "af_bella",    name: "Bella",    flag: "🇺🇸", gender: "F", blurb: "Bright and expressive"),
        Voice(id: "af_nicole",   name: "Nicole",   flag: "🇺🇸", gender: "F", blurb: "Soft-spoken, ASMR-adjacent"),
        Voice(id: "af_sky",      name: "Sky",      flag: "🇺🇸", gender: "F", blurb: "Clear and even"),
        Voice(id: "am_michael",  name: "Michael",  flag: "🇺🇸", gender: "M", blurb: "Grounded, friendly"),
        Voice(id: "am_fenrir",   name: "Fenrir",   flag: "🇺🇸", gender: "M", blurb: "Deep and resonant"),
        Voice(id: "am_puck",     name: "Puck",     flag: "🇺🇸", gender: "M", blurb: "Light, quick"),
        Voice(id: "bf_emma",     name: "Emma",     flag: "🇬🇧", gender: "F", blurb: "British, composed"),
        Voice(id: "bf_isabella", name: "Isabella", flag: "🇬🇧", gender: "F", blurb: "British, warm"),
        Voice(id: "bm_george",   name: "George",   flag: "🇬🇧", gender: "M", blurb: "British, classic narrator"),
        Voice(id: "bm_fable",    name: "Fable",    flag: "🇬🇧", gender: "M", blurb: "British, storyteller"),
    ]

    static func displayName(for id: String) -> String {
        guard let v = all.first(where: { $0.id == id }) else { return id }
        return "\(v.name) \(v.flag)"
    }

    static func previewLine(for id: String) -> String {
        let name = all.first(where: { $0.id == id })?.name ?? "this voice"
        return "Hi, I'm \(name). I'll be reading for you — anything you select, right when you ask."
    }

    static func refresh(from baseURL: URL) {
        let url = baseURL.appendingPathComponent("voices")
        URLSession.shared.dataTask(with: url) { data, _, _ in
            guard let data,
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let list = obj["voices"] as? [[String: Any]] else { return }
            let voices = list.compactMap { v -> Voice? in
                guard let id = v["id"] as? String, let name = v["name"] as? String else { return nil }
                return Voice(
                    id: id, name: name,
                    flag: v["flag"] as? String ?? "",
                    gender: v["gender"] as? String ?? "",
                    blurb: v["blurb"] as? String ?? "")
            }
            if !voices.isEmpty {
                DispatchQueue.main.async { all = voices }
            }
        }.resume()
    }
}
