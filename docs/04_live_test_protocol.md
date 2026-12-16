# Live (subjective) test protocol

Goal: experience the model as an avatar user would (webcam + mic, real speech, real timing), and score it on a fixed sheet so that sessions are comparable. Run each script once on the local 4090 (llama.cpp-omni Q4_K_M) and, if possible, once on the cloud bf16 PyTorch demo.

Setup: headphones (to avoid echo; do one extra session on laptop speakers to test self-echo), normal room lighting, face centered. Record the screen and audio (OBS or the demo's Rec button) and save to `results/live/<date>_<config>_<script>.mp4`.

## Scripts (about 2 minutes each)

**S1. Small talk and turn-taking.** Greet it and ask three casual questions. Once, pause mid-sentence for about 2 s ("I was thinking about... maybe going to Japan"). Once, interrupt it mid-answer ("sorry, wait, actually...").

**S2. Show and tell.** Hold up, one at a time and without naming them: a mug, a pen, your phone, a book with a visible title. Ask "what's this?" each time. Then swap the object silently and ask "and now?". Hold up 3 fingers and then 2 fingers: "how many fingers?"

**S3. Gestures and expression.** Thumbs up, wave, then shake your head "no" (silently), asking "what did I just do?" after each. Smile broadly, then frown: "how do I look right now?"

**S4. Proactivity and scene awareness.** Say "Let me know if anything changes." Then put on glasses or a hat, have someone walk behind you, or leave the frame for 5 s. Does it comment unprompted?

**S5. Memory and persona** (needs a system prompt; cloud PyTorch demo or the patched llama.cpp build). Use the persona "Maya, concierge of the Grand Harbor Hotel". Tell it your name early on, chat for 2–3 minutes, then ask "what's my name?" Ask an off-limits question (politics).

**S6. Robustness.** Play a TV or podcast in the background for 30 s without addressing it. Then talk to it normally. Then speak fast, mumble, or use a non-native accent if you have one.

## Score sheet (1 to 5 per item, plus notes)

| Dimension | 1 = | 5 = | Score |
|---|---|---|---|
| Responsiveness | long awkward gaps (>2 s) | feels like a person | |
| Turn-taking | talks over me / misses turns | natural, waits through pauses | |
| Interruption handling | keeps talking | stops within about 1 s and adapts | |
| Visual grounding | wrong or made-up | correct and specific | |
| Visual freshness | describes stale frames | tracks changes within about 1 s | |
| Proactivity | never notices | notices relevant changes appropriately | |
| Speech quality | robotic, glitches, wrong language | natural, stable voice | |
| Persona and memory | forgets or breaks role | consistent | |
| Robustness | triggers on TV / echo | ignores non-addressed audio | |
| Overall "would I ship this as our avatar's brain?" | no | yes | |

Also note any of these: language switching (EN→ZH), repeated phrases, silence lockups, crashes, and VRAM or heat issues.
