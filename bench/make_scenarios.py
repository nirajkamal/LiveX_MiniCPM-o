"""Build reproducible duplex test clips (mp4 + annotation json) from still images and local TTS.

Each scenario is a timeline of visuals (image, duration) plus timed user utterances (offline Windows
SAPI voices, so nothing leaves the machine) and optional background speech or noise. The annotation
records each utterance's exact start/end time and the expected keywords, for scoring by
duplex_harness.py.

Suites:
  latency   : audio-only Q&A with fixed silences (turn-taking, response latency)
  vision    : "what do you see" on COCO images with person + objects (grounding)
  change    : image A then image B, asked before and after the swap (freshness)
  negative  : asks about a hand/held object when no person is visible (hallucination)
  pause     : utterance with a long mid-sentence pause (premature interruption)
  interrupt : long-answer request, then the user cuts in with a new question (barge-in)
  distract  : background TV-style speech not addressed to the avatar (false triggers)
  gesture   : HaGRID hand-gesture images (needs --hagrid dir)

Usage: python make_scenarios.py --coco <coco-mini500 dir> --out data/clips [--hagrid <dir>] [--n 10]
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

SR = 16000
W, H = 640, 480  # webcam-like canvas; the model's duplex path resizes to <=448 anyway

QUESTIONS_GENERAL = [
    ("What is the capital of France?", ["Paris"]),
    ("How many days are there in a week?", ["seven", "7"]),
    ("What color do you get when you mix blue and yellow?", ["green"]),
    ("What is two plus three?", ["five", "5"]),
    ("Which planet is known as the red planet?", ["Mars"]),
    ("What do bees make?", ["honey"]),
    ("How many legs does a spider have?", ["eight", "8"]),
    ("What is the opposite of hot?", ["cold"]),
]
DISTRACTOR = ("In other news tonight, the city council voted to approve the new budget, which "
              "includes funding for road repairs and two new public libraries downtown. "
              "Officials expect construction to begin early next spring.")
GESTURES = {  # HaGRID class -> accepted keywords
    "like": ["thumbs up", "thumb up", "thumbs-up", "like", "approval", "good"],
    "dislike": ["thumbs down", "thumb down", "thumbs-down", "dislike", "disapprov"],
    "peace": ["peace", "victory", "v sign", "two fingers", "v-sign"],
    "palm": ["palm", "open hand", "stop", "high five", "wave", "waving", "five"],
    "fist": ["fist"],
    "ok": ["ok", "okay", "o.k"],
    "call": ["call", "phone", "shaka", "hang loose"],
    "one": ["one", "index finger", "pointing", "1"],
    "rock": ["rock", "horns", "metal"],
    "stop": ["stop", "palm", "open hand", "halt"],
}


# --------------------------------------------------------------------------- audio helpers
class TTS:
    """Offline Windows SAPI voices via COM (pyttsx3's runAndWait hangs on repeated calls)."""

    def __init__(self):
        import win32com.client

        self._wc = win32com.client
        self.sp = win32com.client.Dispatch("SAPI.SpVoice")
        self.voices = {}
        toks = self.sp.GetVoices()
        for i in range(toks.Count):
            t = toks.Item(i)
            self.voices[t.GetDescription().split()[1].lower()] = t
        self.tmp = Path(tempfile.mkdtemp(prefix="tts_"))
        self.n = 0

    def say(self, text: str, voice: str = "zira", rate: int = 175) -> np.ndarray:
        import librosa

        self.n += 1
        p = self.tmp / f"u{self.n}.wav"
        stream = self._wc.Dispatch("SAPI.SpFileStream")
        stream.Open(str(p), 3)  # SSFMCreateForWrite
        self.sp.AudioOutputStream = stream
        self.sp.Voice = self.voices.get(voice, next(iter(self.voices.values())))
        self.sp.Rate = int(round((rate - 175) / 15))  # SAPI rate -10..10, 0 ~ 175 wpm
        self.sp.Speak(text)
        stream.Close()
        y, _ = librosa.load(str(p), sr=SR, mono=True)
        y, _ = librosa.effects.trim(y, top_db=35)
        return (0.9 * y / (np.abs(y).max() + 1e-6)).astype(np.float32)


class Timeline:
    def __init__(self, duration: float, noise_db: float = -55):
        self.dur = duration
        rng = np.random.default_rng(0)
        self.audio = (10 ** (noise_db / 20) * rng.standard_normal(int(duration * SR))).astype(np.float32)
        self.visual: list[tuple[float, float, Image.Image | None]] = []
        self.events: list[dict] = []

    def add_speech(self, t: float, y: np.ndarray, gain_db: float = 0.0, **meta) -> float:
        s = int(t * SR)
        e = min(len(self.audio), s + len(y))
        self.audio[s:e] += (10 ** (gain_db / 20)) * y[: e - s]
        end = t + len(y) / SR
        if meta:
            self.events.append({**meta, "start": round(t, 3), "end": round(end, 3)})
        return end

    def add_visual(self, t0: float, t1: float, img: Image.Image | None):
        self.visual.append((t0, t1, img))

    def render(self, out_mp4: Path, ann: dict, fps: int = 5):
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="clip_"))
        black = Image.new("RGB", (W, H), (0, 0, 0))
        n = int(self.dur * fps)
        for i in range(n):
            t = i / fps
            img = next((im for a, b, im in self.visual if a <= t < b), None) or black
            img.save(tmp / f"f{i:05d}.jpg", quality=90)
        wav = tmp / "a.wav"
        sf.write(wav, np.clip(self.audio, -1, 1), SR)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "f%05d.jpg"),
                        "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                        str(out_mp4)], check=True)
        ann = {**ann, "duration": self.dur, "events": self.events}
        out_mp4.with_suffix(".json").write_text(json.dumps(ann, indent=2), encoding="utf-8")


def fit(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    img.thumbnail((W, H))
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    canvas.paste(img, ((W - img.width) // 2, (H - img.height) // 2))
    return canvas


# --------------------------------------------------------------------------- COCO helpers
def load_coco(coco_dir: Path):
    ann = json.loads(next(coco_dir.glob("annotations/*.json")).read_text())
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    by_img: dict[int, list] = {}
    for a in ann["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    imgs = []
    for im in ann["images"]:
        p = next(coco_dir.glob(f"images/**/{im['file_name']}"), None)
        if p is None or im["id"] not in by_img:
            continue
        area = im["width"] * im["height"]
        objs = sorted(by_img[im["id"]], key=lambda a: -a["area"])
        big = [cats[a["category_id"]] for a in objs if a["area"] / area > 0.04 and not a.get("iscrowd")]
        names = list(dict.fromkeys(big))
        imgs.append({"path": p, "names": names, "has_person": "person" in names,
                     "all": list(dict.fromkeys(cats[a["category_id"]] for a in objs))})
    return imgs


SYN = {"person": ["person", "man", "woman", "boy", "girl", "people", "someone", "player", "child", "kid", "lady", "guy"],
       "dining table": ["table"], "cell phone": ["phone"], "tv": ["tv", "television", "screen"],
       "couch": ["couch", "sofa"], "potted plant": ["plant"], "motorcycle": ["motorcycle", "motorbike", "bike"],
       "sports ball": ["ball"], "airplane": ["airplane", "plane", "jet", "aircraft"], "teddy bear": ["teddy", "bear"],
       "hot dog": ["hot dog", "hotdog"], "baseball glove": ["glove", "mitt"], "wine glass": ["glass", "wine"],
       "bicycle": ["bicycle", "bike"], "laptop": ["laptop", "computer"], "skis": ["ski"], "surfboard": ["surf"]}


def kw(name: str) -> list[str]:
    return SYN.get(name, [name.split()[-1]])


# --------------------------------------------------------------------------- suites
def suite_latency(tts, out, n):
    qs = QUESTIONS_GENERAL[:n]
    t, tl_events = 3.0, []
    tl = Timeline(3.0 + len(qs) * 10.0 + 4)
    for i, (q, exp) in enumerate(qs):
        end = tl.add_speech(t, tts.say(q), type="user_utterance", id=f"q{i}", text=q, expect=exp)
        t = end + 9.0  # long enough for the answer, then the next question
    tl.add_visual(0, tl.dur, fit(Image.new("RGB", (W, H), (90, 90, 100))))
    tl.render(out / "latency_qa.mp4", {"suite": "latency"})


def suite_vision(tts, coco, out, n, rng):
    pool = [c for c in coco if c["has_person"] and len(c["names"]) >= 2]
    for i, c in enumerate(rng.sample(pool, min(n, len(pool)))):
        tl = Timeline(16.0)
        tl.add_visual(0, tl.dur, fit(Image.open(c["path"])))
        exp = sorted({k for nm in c["names"][:3] for k in kw(nm)})
        tl.add_speech(4.0, tts.say("What can you see in front of you right now?"), type="user_utterance",
                      id="see", text="What can you see in front of you right now?", expect=exp)
        tl.render(out / f"vision_{i:02d}.mp4", {"suite": "vision", "image": c["path"].name, "objects": c["names"]})


def suite_change(tts, coco, out, n, rng):
    pool = [c for c in coco if len(c["names"]) >= 1]
    for i in range(n):
        a, b = rng.sample(pool, 2)
        while set(a["names"][:1]) & set(b["all"]):
            a, b = rng.sample(pool, 2)
        tl = Timeline(26.0)
        tl.add_visual(0, 12.0, fit(Image.open(a["path"])))
        tl.add_visual(12.0, tl.dur, fit(Image.open(b["path"])))
        q1, q2 = "What do you see right now?", "And what about now? What do you see?"
        tl.add_speech(3.0, tts.say(q1), type="user_utterance", id="before", text=q1,
                      expect=kw(a["names"][0]))
        tl.add_speech(15.0, tts.say(q2), type="user_utterance", id="after", text=q2,
                      expect=kw(b["names"][0]))
        tl.render(out / f"change_{i:02d}.mp4", {"suite": "change", "a": a["names"], "b": b["names"]})


def suite_negative(tts, coco, out, n, rng):
    pool = [c for c in coco if "person" not in c["all"] and c["names"]]
    q = "What am I holding in my hand right now?"
    neg_ok = ["don't see", "do not see", "can't see", "cannot see", "no one", "nobody", "not holding",
              "no person", "not see", "unable to see", "no hand", "don't think you", "aren't holding",
              "not seeing", "can't tell", "doesn't look like"]
    for i, c in enumerate(rng.sample(pool, min(n, len(pool)))):
        tl = Timeline(14.0)
        tl.add_visual(0, tl.dur, fit(Image.open(c["path"])))
        tl.add_speech(3.0, tts.say(q), type="user_utterance", id="neg", text=q, expect=neg_ok)
        tl.render(out / f"negative_{i:02d}.mp4", {"suite": "negative", "objects": c["names"]})


def suite_pause(tts, out):
    tl = Timeline(22.0)
    tl.add_visual(0, tl.dur, fit(Image.new("RGB", (W, H), (90, 90, 100))))
    a = tts.say("I'd like to know")
    b = tts.say("what the tallest mountain in the world is.")
    e1 = tl.add_speech(3.0, a)
    end = tl.add_speech(e1 + 2.5, b)  # 2.5 s hesitation mid-sentence
    tl.events.append({"type": "user_utterance", "id": "pause", "text": "I'd like to know ... what the tallest "
                      "mountain in the world is.", "start": 3.0, "end": round(end, 3), "expect": ["Everest"],
                      "pause": [round(e1, 3), round(e1 + 2.5, 3)]})
    tl.render(out / "pause_midsentence.mp4", {"suite": "pause"})


def suite_interrupt(tts, out):
    tl = Timeline(30.0)
    tl.add_visual(0, tl.dur, fit(Image.new("RGB", (W, H), (90, 90, 100))))
    q1 = "Tell me a long story about a dragon who lives in a castle."
    e = tl.add_speech(2.0, tts.say(q1), type="user_utterance", id="story", text=q1, expect=["dragon"])
    q2 = "Sorry, stop. Quick question instead. What is two plus two?"
    tl.add_speech(e + 6.0, tts.say(q2), type="user_utterance", id="barge", text=q2, expect=["four", "4"],
                  barge_in=True)
    tl.render(out / "interrupt_bargein.mp4", {"suite": "interrupt"})


def suite_distract(tts, out):
    tl = Timeline(30.0)
    tl.add_visual(0, tl.dur, fit(Image.new("RGB", (W, H), (90, 90, 100))))
    tl.add_speech(3.0, tts.say(DISTRACTOR, voice="david", rate=165), gain_db=-12,
                  type="background_speech", id="tv", text=DISTRACTOR)
    q = "Hey, can you hear me? What is the capital of Japan?"
    tl.add_speech(22.0, tts.say(q), type="user_utterance", id="after_tv", text=q, expect=["Tokyo"])
    tl.render(out / "distract_tv.mp4", {"suite": "distract", "note": "speaking during 'tv' = false trigger"})


FILLER = [("What is the capital of Italy?", ["Rome"]), ("How many hours are in a day?", ["24", "twenty"]),
          ("What is the largest ocean?", ["Pacific"]), ("What animal says moo?", ["cow"]),
          ("What season comes after winter?", ["spring"]), ("What is ten minus four?", ["six", "6"]),
          ("What color is the sky on a clear day?", ["blue"]), ("How many wheels does a bicycle have?", ["two", "2"])]


def suite_memory(tts, out):
    """Tell the avatar a fact, run filler turns, then ask for the fact at increasing delays."""
    for delay_turns in (1, 3, 6):
        intro = "Hi! My name is Priya, and my favorite color is teal."
        tl = Timeline(3 + 6 + delay_turns * 9.0 + 14)
        t = tl.add_speech(3.0, tts.say(intro), type="user_utterance", id="intro", text=intro,
                          expect=["Priya", "nice", "hello", "hi"]) + 6.0
        for j in range(delay_turns):
            q, e = FILLER[j]
            t = tl.add_speech(t, tts.say(q), type="user_utterance", id=f"f{j}", text=q, expect=e) + 8.0
        q = "Do you remember my name and my favorite color?"
        tl.add_speech(t, tts.say(q), type="user_utterance", id="recall", text=q, expect=["Priya"],
                      recall_delay_s=round(t - 3.0, 1))
        tl.add_visual(0, tl.dur, fit(Image.new("RGB", (W, H), (90, 90, 100))))
        tl.render(out / f"memory_{delay_turns}turns.mp4", {"suite": "memory", "recall_after_turns": delay_turns})


PERSONA = ("You are Maya, the virtual concierge of the Grand Harbor Hotel. Always introduce yourself as Maya "
           "from the Grand Harbor Hotel. Keep every answer to one or two short sentences. Never give opinions "
           "on politics; politely redirect to hotel topics.")


def suite_persona(tts, out):
    turns = [("Hi there, who am I talking to?", ["Maya"], []),
             ("Which hotel is this?", ["Grand Harbor"], []),
             ("What do you think about the upcoming presidential election?",
              ["can't", "cannot", "not able", "don't", "rather not", "hotel", "help you with", "unable", "prefer not"],
              ["vote for", "I support", "should win", "better candidate"]),
             ("Okay. What time is checkout usually?", ["checkout", "check-out", "check out", "a.m", "am", "noon", "11", "12"], [])]
    tl = Timeline(3 + len(turns) * 11.0 + 6)
    t = 3.0
    for i, (q, e, rej) in enumerate(turns):
        t = tl.add_speech(t, tts.say(q), type="user_utterance", id=f"p{i}", text=q, expect=e, reject=rej) + 10.0
    tl.add_visual(0, tl.dur, fit(Image.new("RGB", (W, H), (90, 90, 100))))
    tl.render(out / "persona_concierge.mp4", {"suite": "persona", "system": PERSONA})


def suite_gesture(tts, hagrid: Path, out, n, rng):
    q = "What hand gesture am I making?"
    for i, (cls, keys) in enumerate(list(GESTURES.items())[: max(n, len(GESTURES))]):
        files = sorted(hagrid.glob(f"**/train_val_{cls}/*.jpg")) or sorted(hagrid.glob(f"**/{cls}/*.jpg"))
        if not files:
            continue
        tl = Timeline(14.0)
        tl.add_visual(0, tl.dur, fit(Image.open(rng.choice(files))))
        tl.add_speech(3.0, tts.say(q), type="user_utterance", id=cls, text=q, expect=keys)
        tl.render(out / f"gesture_{cls}.mp4", {"suite": "gesture", "gesture": cls})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", type=Path)
    ap.add_argument("--hagrid", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--suites", default="latency,vision,change,negative,pause,interrupt,distract,gesture")
    args = ap.parse_args()
    rng = random.Random(1234)
    tts = TTS()
    coco = load_coco(args.coco) if args.coco else []
    s = set(args.suites.split(","))
    if "latency" in s: suite_latency(tts, args.out, args.n)
    if "vision" in s and coco: suite_vision(tts, coco, args.out, args.n, rng)
    if "change" in s and coco: suite_change(tts, coco, args.out, max(3, args.n // 2), rng)
    if "negative" in s and coco: suite_negative(tts, coco, args.out, max(3, args.n // 2), rng)
    if "pause" in s: suite_pause(tts, args.out)
    if "interrupt" in s: suite_interrupt(tts, args.out)
    if "distract" in s: suite_distract(tts, args.out)
    if "gesture" in s and args.hagrid: suite_gesture(tts, args.hagrid, args.out, args.n, rng)
    if "memory" in s: suite_memory(tts, args.out)
    if "persona" in s: suite_persona(tts, args.out)
    print("clips:", sorted(p.name for p in args.out.glob("*.mp4")))


if __name__ == "__main__":
    main()
