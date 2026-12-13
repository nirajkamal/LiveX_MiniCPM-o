# MiniCPM-o 4.5: paper and model card summary (avatar lens)

Sources: arXiv 2604.27393 (LaTeX source read directly), Hugging Face card `openbmb/MiniCPM-o-4_5` (raw README, read 2026-12-13).
Hidden-text and AI-targeted-instruction scan: clean (see `results/source_scan.txt`).

## What it is

- **9B end-to-end omni model.** SigLIP2 ViT (0.4B) + Whisper-medium encoder (0.3B) feed a Qwen3-8B backbone. A ~0.3B Llama speech-token decoder and a CosyVoice2-style streaming flow-matching vocoder produce the speech. Everything is connected through hidden states, not text.
- **Three modes in one checkpoint:** (1) turn-based ("simplex") chat over image, video, audio and text, with instruct and thinking variants; (2) half-duplex streaming speech conversation; (3) **full-duplex omni streaming**, where the model sees, listens and speaks at the same time. Switch with `model.as_duplex()` / `as_simplex()`.
- **License: Apache-2.0 for weights and code.** Commercial use is fine, with no registration gate.
- Speech in **English and Chinese only.** The text and vision side covers 30+ languages.

## How full duplex works (Omni-Flow)

- Time is cut into **1-second chunks**. In each chunk the model takes [video frame tokens; audio tokens], then emits either a `[listen]` token or text, interleaved with speech tokens. The "speak or not" decision runs at **1 Hz**, with no external VAD.
- **Time-Aligned Interleaving (TAIL):** the amount of text per chunk adapts so the spoken audio never runs far ahead of what the model has most recently perceived. This is what makes interruption and adjustment possible.
- Vision in duplex mode is capped at **448×448 and about 1 frame per chunk**. An optional "high refresh" mode stacks 5 frames. Offline mode goes up to 2240×2240 (1.8 MP) and 10 fps video.
- Token budget: 64 tokens per image slice (16× compression), 10 audio tokens/s → roughly 75–140 tokens per second of interaction.

## Headline claims

| Area | Claim |
|---|---|
| Vision-language | OpenCompass 77.6. Approaches Gemini 2.5 Flash, beats Qwen3-VL-8B and Qwen3-Omni-30B-A3B. Very strong OCR/doc parsing; low hallucination (MMHal hall-rate 24.3) |
| Omni (A+V) understanding | Best on 5 of 7 benchmarks vs Qwen3-Omni and Gemini 2.5 Flash (Daily-Omni 80.2, Video-Holmes 64.3) |
| Speech | ASR close to SOTA (LibriSpeech clean 1.4 WER). TTS: SeedTTS-EN WER 2.38, speaker sim 64.9; strong emotion and style control; voice cloning from a reference clip |
| Full duplex | One benchmark only: LiveSports-3K-CC (vision-only commentary), win rate 54.4 vs LiveCC 41.5 / StreamingVLM 45.6 |
| Efficiency (RTX 4090) | vLLM: bf16 19 GB, int4 11 GB, TTFT about 0.6 s (64 frames), 212 tok/s int4. llama.cpp-omni: RTF 0.21 (int4, 11 GB). PyTorch int4: RTF 1.26 |

## What matters for a real-time avatar, and what the paper leaves open

**Points in its favor**
1. It's one of very few open models that *see while talking*. Vision is in the same loop as speech, not a side channel, which is exactly the capability LiveX is after.
2. Apache-2.0, 9B, fits a single consumer or edge GPU in int4. That makes on-prem deployment and per-session cost plausible.
3. Voice cloning from a reference clip gives a consistent avatar voice, and the 24 kHz audio output can drive lip-sync.
4. Streaming generation is real-time capable on a 4090 *with llama.cpp-omni* (RTF 0.21).

**Risks and gaps (these drive the test plan)**
1. **1-second chunking sets a latency floor.** Turn-taking and barge-in decisions happen at most once per second, and the authors' own ablation shows 0.2 s and 0.1 s chunks collapse quality. Expect about 1–2 s from end of user speech to first audio. That needs measuring, because the paper never reports end-to-end duplex response latency.
2. **Duplex mode appears much weaker than turn-based mode.** In the duplex ablation (Table "design choices"), the chosen config scores **MMLU 0.65 and IFEval 0.29**, against 77.0 and 84.7 for the turn-based model. The ablation was probably a smaller-scale run, but persona and instruction adherence in duplex mode is a top avatar risk.
3. **Duplex vision is coarse:** 448 px at about 1 fps. Fine-grained cues (facial expression, small held objects, fast gestures) may be missed.
4. **The full-duplex evaluation is thin.** There's no audio duplex benchmark (no turn-taking, backchannel, interruption or false-trigger metrics) and no long-session stability test. The authors list long-session robustness, occasional mispronunciation and EN/ZH code-mixing as limitations.
5. **TAIL trades away speech accuracy.** EN WER rises from 2.38 to 3.93 in duplex-style generation.
6. **Serving maturity.** Full-precision PyTorch duplex needs ≥28 GB VRAM and pins `transformers==4.51.0` / `torch<=2.8`. The PyTorch int4 path is *not* real-time (RTF 1.26). vLLM/SGLang numbers are text-only, and duplex streaming relies on the custom llama.cpp-omni fork. Multi-session concurrency per GPU is undocumented.
7. **No echo handling described.** An avatar plays its own voice into the user's mic, so we need to test robustness to self-echo (or require client-side AEC).
8. **Voice-cloning governance.** The repo ships clones of real public figures as demo assets. Production use needs consent and licensing controls on reference voices.
9. `trust_remote_code=True` is required: the custom modeling code has to be reviewed and pinned before production.

## Planned evaluation (summary)

- **Latency** (local 4090: llama.cpp-omni GGUF Q4_K_M/Q8_0 and PyTorch AWQ; cloud: bf16 PyTorch): time to first audio after end of user speech, barge-in stop time, RTF, VRAM, long-session drift.
- **Visual grounding in duplex:** scripted clips (gestures, held objects, expressions, scene changes, "what am I holding?"), scored for correctness and timeliness.
- **Conversation behavior:** turn-taking errors (talks over the user, misses a turn), false triggers on noise or self-echo, proactive comments, persona adherence.
- **Speech:** WER via ASR on outputs, voice consistency over a session.
- **Deployment economics:** sessions per GPU and $/session-hour.
- **Alternatives:** cascaded ASR → VLM → TTS, Qwen3-Omni, and hosted realtime APIs (OpenAI Realtime, Gemini Live).
