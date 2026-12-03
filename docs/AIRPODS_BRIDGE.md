# AirPods bridge: subvox -> Lippy

AirPods integration is an optional extra and **off by default**. Turn it on with `LIPPY_AIRPODS=1`
(in the shell, or in `~/.config/lippy/env` for the app bundle) or `python -m lippy.app --airpods`.
Only then does Lippy open the UDP listener, add the 5 phrases below to its known phrases, and
mention the AirPods hint in the Claude prompt.

Lippy listens for one UDP datagram per recognised segment on `127.0.0.1:7777`:

```json
{"label": "run_tests", "distance": 0.41, "margin": 0.22, "t": 1732150000.1}
```

- `label`: the template label with the best DTW distance (`prediction.best.label`).
- `distance`: its DTW distance (`prediction.best.distance`).
- `margin`: `prediction.confidence` (0..1, `1 - best/second`).
- `t`: `Date().timeIntervalSince1970`.

Rejected segments (`prediction.accepted == false`) are **skipped**: send nothing. (If you do send them, use `"label": ""`; Python ignores it.) Python applies its own thresholds on top.

## Swift change (about 30 lines)

Hook point: `AppModel.handleSegment` in `Subvox/App/AppModel.swift`, the `.decode` case.

1. Add a new file `Subvox/App/UDPBridge.swift`:

```swift
import Foundation
import Network

/// Fire-and-forget UDP sender to the Lippy Python app.
final class UDPBridge: @unchecked Sendable {
    static let shared = UDPBridge()
    private let connection = NWConnection(host: "127.0.0.1", port: 7777, using: .udp)

    private init() {
        connection.start(queue: .global(qos: .userInitiated))
    }

    func send(label: String, distance: Double, margin: Double) {
        let payload: [String: Any] = [
            "label": label,
            "distance": distance,
            "margin": margin,
            "t": Date().timeIntervalSince1970,
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: payload) else { return }
        connection.send(content: data, completion: .contentProcessed { _ in })
    }
}
```

2. In `handleSegment`, right after `decoded.append(DecodedWord(prediction: prediction))`:

```swift
if prediction.accepted, let best = prediction.best {
    UDPBridge.shared.send(label: best.label, distance: best.distance, margin: prediction.confidence)
}
```

Sandbox: if the app is sandboxed, enable "Outgoing Connections (Client)" under Signing & Capabilities.

## Phrases: label names must match exactly

In subvox's **Train** screen the "word" names must be exactly these IDs (the text is only for reference):

| Word / label (type exactly) | Sentence |
|---|---|
| `run_tests` | Run the tests. |
| `open_pr` | Open a pull request. |
| `explain_file` | Explain what this file does. |
| `fix_failing` | Fix the failing test and show me the diff. |
| `summarize_changes` | Write a summary of today's changes for the team. |

## Training tips

- Record about 10 takes per phrase, same posture and same speed each time.
- Run **Evaluate**. Aim for accuracy above 80% and p < 0.05. If two phrases are confused, swap one for a more different sentence (different length or rhythm); tell the Python side so `config.AIRPODS_PHRASES` changes too.
- Do not re-seat the AirPods after training; the head-motion baseline shifts.
- In subvox, `maxDistance` / `minConfidence` control "accepted". Python additionally needs distance <= 1.0 and margin >= 0.15 (`lippy/config.py`); tune from the numbers you see in `--listen`.

## Testing

1. Without subvox: `python tools/fake_airpods.py run_tests` (while Lippy runs with `--airpods`).
2. With subvox: stop Lippy (the port can only be read by one process in practice, though `SO_REUSEADDR` is set), then
   `python tools/fake_airpods.py --listen`, go to the Decode screen, hold space and mouth a phrase. You should see a line per accepted segment with label, distance and margin. Note typical distance/margin values and tell us if thresholds need changing.
