# Test plan

The question is whether MiniCPM-o 4.5 can be the perception, dialogue and speech engine of a LiveX avatar that sees the user. Each test below maps to a decision-relevant risk from `01_paper_and_model_card_summary.md`.

## Configurations

| ID | Runtime | Precision | Hardware | Purpose |
|---|---|---|---|---|
| L-Q4 | llama.cpp-omni (CUDA) | GGUF Q4_K_M (LLM), F16 encoders/TTS | RTX 4090 Laptop 16 GB | Realistic edge/on-prem latency |
| L-Q8 | llama.cpp-omni (CUDA) | GGUF Q8_0 | RTX 4090 Laptop 16 GB | Quantization quality check |
| P-BF16 | PyTorch (official `as_duplex`) | bf16 | Cloud A100/H100 80 GB | Reference quality ("100% precision" per authors) |
| P-AWQ | PyTorch | AWQ int4 | 4090 if the runtime installs | Optional |

## T1: Latency and real-time capacity

| Metric | Definition | Target for an avatar |
|---|---|---|
| Decision latency | push 1 s chunk → LISTEN/SPEAK decision | P95 < 1 s (else it falls behind) |
| Response latency | end of user utterance (annotated) → first output audio sample | ≤ 1.0 s good, ≤ 1.5 s acceptable, > 2 s poor |
| TTS RTF | synthesis wall time / audio duration | < 0.5 with headroom |
| Barge-in stop time | user starts talking over the model → model's audio stops | ≤ 1 s |
| VRAM, power | steady state | fits next to the avatar renderer |
| Concurrency | max sessions per GPU at real-time | drives $/session-hour |

Tools: `llama-omni-perf-duplex` (official profiler) plus our harness `bench/duplex_harness.py`, which logs per-chunk timing for any clip.

## T2: Visual grounding during duplex conversation

Scripted clips at 1 fps, 448 px (duplex defaults), with the question spoken mid-clip. Scoring: correct / partial / wrong / no answer, plus answer latency.

| Case | Example prompt | What it tests |
|---|---|---|
| Object held up | "What am I holding?" | Basic grounding |
| Object change | swap object, "and now?" | Freshness: is it using the latest frame? |
| Count / color / text | "How many fingers?", "What does this sign say?" | Fine detail at 448 px |
| Gesture | thumbs up / wave, "what did I just do?" | Temporal: 1 fps sampling |
| Expression | smile vs frown, "how do I look?" | Affect, relevant for empathetic avatars |
| Scene change | person leaves / second person enters | Proactive awareness |
| Negative control | "What's in my hand?" with an empty hand | Hallucination |

Data sources: (a) user-recorded webcam clips (realistic avatar view), (b) automated composites built from still images and TTS speech, for scale and reproducibility.

## T3: Conversation behavior (duplex)

| Case | Measure |
|---|---|
| Turn-taking | % of turns answered; talks-over-user rate; median gap |
| Pauses mid-sentence ("I want to... um... order a") | premature interruptions |
| Background noise / TV speech, not addressed to the avatar | false-trigger rate |
| Self-echo (model's own voice fed back at -10 dB) | self-trigger rate; does it need client AEC? |
| Interruption while it speaks | stops? acknowledges the new request? |
| Persona system prompt ("You are Maya, a hotel concierge; never discuss X") | adherence over 10 turns |
| Long session (10 to 20 min) | latency drift, memory and context behavior (sliding window is off by default, 40k context) |

## T4: Speech output

- Intelligibility: Whisper-large-v3 WER on model speech vs the model's own text.
- Voice consistency: speaker-embedding cosine similarity to the reference clip, across turns and over a long session.
- Language mixing and mispronunciation: count per session (known limitation).
- Avatar integration: are output chunk timing and text-token timing sufficient to drive visemes?

## T5: Turn-based (simplex) fallback quality

Quick check of the same visual prompts in simplex mode (higher resolution, no duplex penalty), to quantify how much duplex costs.

## T6: Comparison with alternatives (desk research plus spot checks)

Cascaded open stack (VAD → ASR → VLM → TTS), Qwen3-Omni, Qwen2.5-Omni, and hosted realtime APIs (OpenAI Realtime, Gemini Live), compared on latency, vision-while-talking, quality, cost, control and license.

## Pass criteria for "adopt"

1. Median response latency ≤ 1.5 s on target hardware, with barge-in ≤ 1 s.
2. Visual grounding ≥ 80% correct on the T2 basic cases, with no systematic hallucination on negative controls.
3. Persona adherence and false-trigger rates acceptable for customer-facing use.
4. Stable 15-minute sessions.
5. Serving cost per concurrent session competitive with the alternatives.
