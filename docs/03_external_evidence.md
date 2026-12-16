# External evidence and alternatives (desk research, 2026-12-13)

All sources were scanned with `tools/scan_hidden_text.py`. VideoFDB's white text is box titles on coloured header bars (visually verified, page 25); nothing hidden or addressed to AI.

## VideoFDB (NVIDIA, arXiv 2605.30256, May 2026): an independent full-duplex vision+speech benchmark

This is the most relevant third-party evaluation for LiveX: it scores whether conversational agents respond to a user's *visible* and audible conversational behavior with appropriate timing and content (pause handling, backchanneling, nonverbal interruption, emotion, gaze). It's LLM-judged on a 0–5 scale; "Timing" is TOR (take-over-response) alignment and median latency.

| Model (audio+video input) | Fluency | Conv. flow | Visual grounding | **Overall** | Timing |
|---|---|---|---|---|---|
| Human reference | 4.16 | 4.20 | 4.24 | **4.20** | 90% / 1400 ms |
| **MiniCPM-o 4.5** | 3.03 | **3.54** | **3.63** | **3.40** | **73% / 720 ms** |
| Gemini 2.5 Flash Native | 3.33 | 2.81 | 3.37 | 3.17 | 72% / 3160 ms |
| Gemini 3.1 Flash Live | 3.15 | 2.20 | 3.16 | 2.84 | 66% / 1720 ms |
| OpenAI gpt-realtime | 2.72 | 2.50 | 3.02 | 2.75 | 72% / 5400 ms |
| OpenAI gpt-realtime-mini | 2.91 | 2.37 | 2.90 | 2.73 | 66% / 5320 ms |
| VITA-1.5 (open) | 1.19 | 1.57 | 2.53 | 1.76 | 58% / 400 ms |
| MiniOmni2 (open) | 0.65 | 1.37 | 1.54 | 1.19 | 64% / 3080 ms |

Takeaways for LiveX:
1. **MiniCPM-o 4.5 ranked first overall**, ahead of the closed realtime APIs, in both the audio+video (3.40) and audio-only (3.44) settings, and had the best visual grounding (3.63). It's still well below the human reference (4.20), with the largest gaps on fast social coordination (pause handling, nonverbal backchanneling).
2. **Its latency advantage is partly a deployment effect.** MiniCPM-o was run locally, while the closed models ran over the network, so its 720 ms median isn't directly comparable to API latencies. Locality is itself a real advantage for an on-prem avatar stack.
3. **Vision helps grounding, but not timing.** For every model, adding video slightly *reduced* perception-rubric scores versus audio-only. "No system successfully leverages the visual channel for both timing and content."
4. **Frame-rate sweet spot is about 2 fps** for MiniCPM-o 4.5. At 8–10 fps, scores fall (3.04 → 2.81) and **speech becomes incoherent**, which suggests a vision–speech fusion bottleneck. Don't feed it 5–10 fps despite the docs suggesting it.
5. **Cascaded speech model + avatar renderer** (Gemini 2.5 + Anam/Keyframe) keeps turn-taking but scores 1.1–1.7 on nonverbal-cue appropriateness, with 2.8–3.5 s latency. This is directly relevant to LiveX's architecture: an audio-driven avatar layer can't produce listening behavior during the user's turn by itself.

## Hosted realtime APIs (pricing, unverified third-party summaries; confirm before budgeting)

- **OpenAI Realtime** (gpt-realtime 2.x): billed by token. Third-party tables list audio at about $32/M input and $64/M output tokens (mini: $10/$20). Audio in is 1 token per 100 ms and audio out 1 token per 50 ms, so roughly **$0.02/min in + $0.08/min out** for the flagship. Video input is listed for the flagship and not for mini.
- **Gemini Live** (3.x Live): third-party summaries put it at about $0.005/min audio in and $0.018/min out. Model names and preview retirements are changing fast (2.5 and 3.1 previews were retired around Nov–Dec 2026).

Sources: OpenAI pricing and realtime-cost docs (developers.openai.com/api/docs/pricing, /guides/realtime-costs); Cekura, Forasoft, Developers Digest summaries; Google ai.google.dev/gemini-api/docs/pricing.

## Other open models to watch

- **DuplexOmni** (arXiv 2606.09186, Jun 2026): listen, see, think and speak with asynchronous interaction and thinking layers. Weights status unverified.
- **AVTR-1** (Avaturn, 2026): an open-weights real-time *avatar* model (face generation, listens while the user speaks). It complements rather than replaces MiniCPM-o, and its claims are vendor-reported.
