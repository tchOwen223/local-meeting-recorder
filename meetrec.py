#!/usr/bin/env python3
"""meetrec: a local meeting recorder for Apple Silicon Macs.

Records two sources (your mic, and the call audio routed to BlackHole), writes a
live transcript with speaker names, and every few minutes writes a short summary.
Everything runs on the Mac: audio, speech-to-text (Parakeet / Whisper on MLX),
speaker matching (SpeechBrain ECAPA) and summaries (a local Qwen3-4B on MLX, optional).

Commands:
  meetrec.py start [--profile team] [--title "..."]          start a session (opens http://127.0.0.1:8765)
  meetrec.py enroll [--clips enroll/clips]                   build voice prints from labelled clips
  meetrec.py sim --sim-others a.wav [--sim-mic b.wav]        run a session from files (testing)
  meetrec.py devices                                         list audio devices
Stop a session: press Stop on the page, Ctrl-C in the terminal, or create the file STOP in the session folder.
"""
import argparse
import datetime as dt
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
SR = 16000
STOP = threading.Event()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mem_free_pct():
    """macOS 'memory_pressure' free percentage (higher is better). None if unknown."""
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"free percentage:\s*(\d+)%", out)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def disk_free_gb(path):
    st = os.statvfs(str(path))
    return st.f_bavail * st.f_frsize / 1e9


def fmt_t(sec):
    sec = max(0, int(sec))
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:02d}:{sec % 60:02d}"


# ---------------------------------------------------------------- models

class Embedder:
    """SpeechBrain ECAPA speaker embeddings (192-d, unit length)."""

    def __init__(self):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        torch.set_num_threads(2)
        self.torch = torch
        self.m = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(ROOT / "models" / "ecapa"),
            run_opts={"device": "cpu"},
        )

    def __call__(self, wav):
        t = self.torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0)
        with self.torch.no_grad():
            e = self.m.encode_batch(t).squeeze().cpu().numpy().astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-9)


WHISPER_JUNK = re.compile(r"^(thank you\.?|thanks for watching\.?|you\.?|bye\.?|\.+)$", re.I)


class ASR:
    """Speech to text. parakeet = English, fastest; whisper = any language (Cantonese, Mandarin...)."""

    def __init__(self, kind="parakeet", lang=None):
        self.kind, self.lang = kind, lang
        try:   # keep MLX's buffer cache small so a long call does not slowly eat memory
            import mlx.core as _mx
            (getattr(_mx, "set_cache_limit", None) or _mx.metal.set_cache_limit)(256 * 1024 * 1024)
            (getattr(_mx, "set_memory_limit", None) or _mx.metal.set_memory_limit)(2560 * 1024 * 1024)
        except Exception:
            pass
        if kind == "parakeet":
            import mlx.core as mx
            from parakeet_mlx import DecodingConfig, SentenceConfig, from_pretrained
            from parakeet_mlx.audio import get_logmel
            self.mx, self.get_logmel = mx, get_logmel
            self.model = from_pretrained("mlx-community/parakeet-tdt-0.6b-v2")
            self.dc = DecodingConfig(sentence=SentenceConfig(max_words=40, silence_gap=0.6, max_duration=15))
        else:
            import mlx_whisper
            self.w = mlx_whisper
            self.repo = "mlx-community/whisper-large-v3-turbo"

    def __call__(self, wav):
        """Return [(start, end, text)] relative to the clip."""
        if self.kind == "parakeet":
            x = self.mx.array(wav.astype(np.float32))  # float32: get_logmel views the complex STFT with this dtype
            mel = self.get_logmel(x, self.model.preprocessor_config)
            res = self.model.generate(mel, decoding_config=self.dc)[0]
            return [(s.start, s.end, s.text.strip()) for s in res.sentences if s.text.strip()]
        r = self.w.transcribe(wav.astype(np.float32), path_or_hf_repo=self.repo, language=self.lang,
                              condition_on_previous_text=False, verbose=None)
        out = []
        for s in r.get("segments", []):
            txt = s["text"].strip()
            if not txt or WHISPER_JUNK.match(txt):
                continue
            if s.get("no_speech_prob", 0) > 0.6 and s.get("avg_logprob", 0) < -1.0:
                continue
            out.append((s["start"], s["end"], txt))
        return out


class LocalLLM:
    """Local summariser through an OpenAI-style mlx_lm server on this Mac. Uses a server that is
    already running (--llm-url, default port 8091) or, with --own-llm, starts its own on port 8092
    with Qwen3-4B-Instruct-2507 4-bit. A separate process keeps MLX work off the transcription thread.
    Nothing leaves the Mac."""

    def __init__(self, repo, url=None, own_port=8092, allow_own=False):
        self.repo, self.proc, self.url, self.allow_own = repo, None, None, allow_own
        for u in [x for x in (url, f"http://127.0.0.1:{own_port}") if x]:
            m = self._models(u)
            if m is not None:
                self.url, self.server_model = u.rstrip("/"), next((i for i in m if "qwen" in i.lower()), m[0] if m else repo)
                log(f"summaries via model server {self.url} ({self.server_model})")
                return
        self.start_own(own_port)

    @staticmethod
    def _models(u):
        import urllib.request
        try:
            with urllib.request.urlopen(u.rstrip("/") + "/v1/models", timeout=3) as r:
                return [m.get("id", "") for m in json.loads(r.read()).get("data", [])]
        except Exception:
            return None

    def start_own(self, port):
        free = mem_free_pct()
        if not self.allow_own or (free is not None and free < 35):
            raise RuntimeError(f"no shared summary model running, and loading a second one is off "
                               f"(memory free {free}%). Notes will be written after the call.")
        exe = Path(sys.executable).parent / "mlx_lm.server"
        cmd = [str(exe), "--model", self.repo, "--port", str(port), "--host", "127.0.0.1"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        u = f"http://127.0.0.1:{port}"
        for _ in range(120):
            time.sleep(1)
            if self._models(u) is not None:
                self.url, self.server_model = u, self.repo
                log(f"summaries via own model server {u}")
                return
        raise RuntimeError("summary model server did not start")

    def stop(self):
        if self.proc:
            self.proc.terminate()

    def __call__(self, system, user, max_tokens=700):
        import urllib.request
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        body = json.dumps({"model": self.server_model, "messages": msgs, "max_tokens": max_tokens,
                           "temperature": 0.2}).encode()
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                out = json.loads(r.read())["choices"][0]["message"]["content"]
        except Exception as ex:
            if self.proc is not None:
                raise
            log("shared model server failed, starting own:", ex)   # e.g. the other app was closed
            self.start_own(8092)
            return self(system, user, max_tokens)
        return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()


# ---------------------------------------------------------------- speakers

class Speakers:
    """Online speaker matching.

    Each label has an optional prior voice print (from earlier recordings, other mic and room)
    and a live profile built during this call (same channel, more reliable). Unknown voices
    become "Speaker 1", "Speaker 2"... until someone renames them or says "I'm <name>".
    """

    def __init__(self, prints, people, aliases, t_prior=0.30, t_live=0.45, margin=0.05):
        self.prior = dict(prints)
        self.people = list(people)
        self.aliases = {k.lower(): v for k, v in aliases.items()}
        self.live = {}      # label -> [sum_vec, count]
        self.rename = {}    # label -> label
        self.n_unknown = 0
        self.t_prior, self.t_live, self.margin = t_prior, t_live, margin
        self.lock = threading.RLock()

    def resolve(self, label):
        seen = set()
        while label in self.rename and label not in seen:
            seen.add(label)
            label = self.rename[label]
        return label

    def canon(self, name):
        n = name.strip()
        if n.lower() in self.aliases:
            return self.aliases[n.lower()]
        for p in self.people:
            if p.lower() == n.lower():
                return p
        return None

    def add_live(self, label, e, w=1.0):
        with self.lock:
            label = self.resolve(label)
            if label not in self.live:
                self.live[label] = [np.zeros_like(e), 0.0]
            self.live[label][0] += e * w
            self.live[label][1] += w

    def _scores(self, e, exclude=()):
        sc = {}
        for name, v in self.prior.items():
            name = self.resolve(name)
            if name in exclude:
                continue
            s = float(e @ v)
            sc[name] = max(sc.get(name, (-1, "")), (s, "prior"), key=lambda x: x[0])
        for lab, (vs, c) in self.live.items():
            lab = self.resolve(lab)
            if lab in exclude or c <= 0:
                continue
            v = vs / (np.linalg.norm(vs) + 1e-9)
            s = float(e @ v)
            # live profiles are same-channel, so they are trusted more once they have a few samples
            if s >= self.t_live or (c >= 3 and s >= self.t_prior):
                cur = sc.get(lab, (-1, ""))
                if s > cur[0] or cur[1] == "prior":
                    sc[lab] = (max(s, cur[0]), "live")
            else:
                sc.setdefault(lab, (s, "live-weak"))
        return sc

    def assign(self, e, exclude=(), allow_new=True):
        """Return (label, confidence 0..1, how)."""
        with self.lock:
            sc = self._scores(e, exclude)
            ranked = sorted(sc.items(), key=lambda kv: -kv[1][0])
            if ranked:
                best, (s, how) = ranked[0]
                second = ranked[1][1][0] if len(ranked) > 1 else -1.0
                ok = (how == "live" and s >= self.t_live) or (how == "prior" and s >= self.t_prior) \
                    or (how == "live" and s >= self.t_prior)
                if ok and s - second >= self.margin:
                    return best, float(s), how
                if ok and how == "live" and s >= self.t_live + 0.1:
                    return best, float(s), how
                if not allow_new:
                    return best, float(min(s, 0.3)), "guess"
            if not allow_new:
                return "Speaker ?", 0.0, "short"
            self.n_unknown += 1
            lab = f"Speaker {self.n_unknown}"
            self.live[lab] = [e.copy(), 1.0]
            return lab, 0.0, "new"

    def reconcile(self):
        """Fold an unknown voice into a known person once its profile clearly matches."""
        merged = []
        with self.lock:
            for lab, (vs, c) in list(self.live.items()):
                if not lab.startswith("Speaker ") or c < 3 or self.resolve(lab) != lab:
                    continue
                v = vs / (np.linalg.norm(vs) + 1e-9)
                sc = {}
                for name, pv in self.prior.items():
                    sc[name] = max(sc.get(name, -1), float(v @ pv) - 0.04)
                for other, (ovs, oc) in self.live.items():
                    if other == lab or oc < 3 or self.resolve(other) != other:
                        continue
                    sc[other] = max(sc.get(other, -1), float(v @ (ovs / (np.linalg.norm(ovs) + 1e-9))))
                if not sc:
                    continue
                r = sorted(sc.items(), key=lambda kv: -kv[1])
                best, bs = r[0]
                second = r[1][1] if len(r) > 1 else -1
                if bs >= self.t_live + 0.05 and bs - second >= 0.08:
                    merged.append((lab, best))
            for lab, best in merged:
                self.merge(lab, best)
        return merged

    def merge(self, src, dst):
        with self.lock:
            src, dst = self.resolve(src), self.resolve(dst)
            if src == dst:
                return
            if src in self.live:
                vs, c = self.live.pop(src)
                if dst in self.live:
                    self.live[dst][0] += vs
                    self.live[dst][1] += c
                else:
                    self.live[dst] = [vs, c]
            self.rename[src] = dst

    def table(self):
        with self.lock:
            rows = []
            for lab, (vs, c) in self.live.items():
                rows.append({"label": lab, "samples": int(c), "known": lab in self.prior or lab in self.people})
            for p in self.people:
                if p not in self.live:
                    rows.append({"label": p, "samples": 0, "known": True})
            return rows

    def live_prints(self, min_count=4):
        with self.lock:
            out = {}
            for lab, (vs, c) in self.live.items():
                if c >= min_count and not lab.startswith("Speaker "):
                    out[lab] = vs / (np.linalg.norm(vs) + 1e-9)
            return out


INTRO = re.compile(r"\b(?i:i'?m|i am|this is|it'?s|my name is|name'?s)\s+([A-Z][a-zA-Z]+)\b|\b([A-Z][a-zA-Z]+)\s+here\b")


# ---------------------------------------------------------------- capture

class Source:
    """One input: live device (sounddevice) or a file played in real time (sim)."""

    def __init__(self, name, sess, device=None, sim_file=None, speed=1.0, t0=None):
        self.name, self.sess = name, sess
        self.device, self.sim_file, self.speed = device, sim_file, speed
        self.q = queue.Queue()
        self.level = 0.0
        self.samples = 0                 # samples received
        self.offset = 0.0                # seconds after session start when sample 0 arrived
        self.active_spans = []           # (t0, t1) speech spans, seconds
        self.in_speech_since = None
        self.writer = sf.SoundFile(str(sess.dir / f"{name}.wav"), "w", SR, 1, "PCM_16")
        self.t0 = t0
        self.resample = None

    # --- device / file feed
    def start(self):
        if self.sim_file:
            threading.Thread(target=self._sim_feed, daemon=True).start()
        else:
            self._open_device()
        threading.Thread(target=self._loop, daemon=True, name=f"src-{self.name}").start()

    def _open_device(self):
        import sounddevice as sd
        devs = sd.query_devices()
        idx = None
        for i, d in enumerate(devs):
            if d["max_input_channels"] > 0 and self.device.lower() in d["name"].lower():
                idx = i
                break
        if idx is None:
            raise RuntimeError(f"input device not found: {self.device}")
        ch = min(2, devs[idx]["max_input_channels"])

        def cb(indata, frames, t, status):
            x = indata.mean(axis=1) if indata.shape[1] > 1 else indata[:, 0]
            self.q.put(x.astype(np.float32).copy())

        try:
            self.stream = sd.InputStream(device=idx, channels=ch, samplerate=SR, blocksize=1600,
                                         dtype="float32", callback=cb)
        except Exception:
            rate = int(devs[idx]["default_samplerate"])
            from scipy.signal import resample_poly
            g = np.gcd(SR, rate)
            up, down = SR // g, rate // g

            def cb2(indata, frames, t, status):
                x = indata.mean(axis=1) if indata.shape[1] > 1 else indata[:, 0]
                self.q.put(resample_poly(x, up, down).astype(np.float32))
            self.stream = sd.InputStream(device=idx, channels=ch, samplerate=rate, blocksize=rate // 10,
                                         dtype="float32", callback=cb2)
        self.offset = time.monotonic() - self.t0
        self.stream.start()
        log(f"[{self.name}] recording from '{devs[idx]['name']}'")

    def _sim_feed(self):
        wav, sr = sf.read(self.sim_file, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != SR:
            from scipy.signal import resample_poly
            g = np.gcd(SR, sr)
            wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
        self.offset = time.monotonic() - self.t0
        step = 1600
        for i in range(0, len(wav), step):
            if STOP.is_set():
                break
            self.q.put(wav[i:i + step])
            time.sleep(step / SR / self.speed)
        self.sim_done = True
        log(f"[{self.name}] sim file finished")

    # --- VAD + segmentation
    def _loop(self):
        from silero_vad import VADIterator, load_silero_vad
        import torch
        vad = VADIterator(load_silero_vad(), threshold=0.5, sampling_rate=SR,
                          min_silence_duration_ms=550, speech_pad_ms=200)
        buf = np.zeros(0, np.float32)
        buf_start = 0            # absolute sample index of buf[0]
        pending = np.zeros(0, np.float32)
        seg_start = None
        max_len = 20 * SR
        last_flush = time.monotonic()
        while True:
            try:
                x = self.q.get(timeout=0.5)
            except queue.Empty:
                if STOP.is_set():
                    break
                continue
            if self.name == "mic" and self.sess.me_paused:
                # You paused your track (e.g. muted on the call, talking to someone in the room): keep
                # the timeline with silence, drop any half-finished sentence, transcribe nothing.
                x = np.zeros_like(x)
                pending = np.zeros(0, np.float32)
                if seg_start is not None:
                    seg_start = None
                    self.in_speech_since = None
                vad.reset_states()
            self.writer.write(x)
            if time.monotonic() - last_flush > 10:
                self.writer.flush()
                last_flush = time.monotonic()
            self.level = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
            buf = np.concatenate([buf, x])
            pending = np.concatenate([pending, x])
            self.samples += len(x)
            while len(pending) >= 512:
                frame, pending = pending[:512], pending[512:]
                ev = vad(torch.from_numpy(frame.copy()), return_seconds=False)
                if ev and "start" in ev:
                    seg_start = ev["start"]
                    self.in_speech_since = self.offset + seg_start / SR
                if ev and "end" in ev and seg_start is not None:
                    self._emit(buf, buf_start, seg_start, ev["end"])
                    seg_start = None
                    self.in_speech_since = None
            if seg_start is not None and (buf_start + len(buf)) - seg_start > max_len:
                cut = buf_start + len(buf)
                self._emit(buf, buf_start, seg_start, cut)
                seg_start = cut
                self.in_speech_since = self.offset + cut / SR
            keep_from = (seg_start - SR) if seg_start is not None else (buf_start + len(buf) - 2 * SR)
            if keep_from > buf_start:
                buf = buf[keep_from - buf_start:]
                buf_start = keep_from
        if seg_start is not None:
            self._emit(buf, buf_start, seg_start, buf_start + len(buf))
        self.writer.close()
        self.closed = True

    def _emit(self, buf, buf_start, s, e):
        a, b = max(0, s - buf_start), max(0, e - buf_start)
        wav = buf[a:b].copy()
        if len(wav) < int(0.35 * SR):
            return
        t0, t1 = self.offset + s / SR, self.offset + e / SR
        self.active_spans.append((t0, t1))
        self.active_spans = self.active_spans[-400:]
        self.sess.proc_q.put((self.name, t0, t1, wav))

    def speech_overlap(self, t0, t1):
        tot = 0.0
        spans = list(self.active_spans)
        if self.in_speech_since is not None:
            spans.append((self.in_speech_since, time.monotonic() - self.t0))
        for a, b in spans:
            tot += max(0.0, min(b, t1) - max(a, t0))
        return tot / max(1e-3, t1 - t0)


# ---------------------------------------------------------------- session

SUMMARY_SYSTEM = """You take notes for a live meeting. You get the transcript of the last few minutes and the notes so far.
Speaker names come from voice matching and can be wrong; "Speaker 3" means an unknown voice. The transcript is machine made, so fix obvious mishearings using the glossary.
Write in plain, short {lang} sentences. No preamble. Use exactly this layout:

WHAT HAPPENED
- 2 to 5 short points, each naming who said it when it matters
DECIDED
- each decision, or "- Nothing decided"
TO DO
- Name: task (by when, if said), or "- None"
OPEN QUESTIONS
- question, or "- None"
SO FAR
3 to 5 sentences that sum up the whole meeting so far, for someone who just joined."""

FINAL_SYSTEM = """You write the final notes of a meeting from its full transcript. Speaker names come from voice matching and can be wrong; "Speaker N" is an unknown voice. Fix obvious mishearings using the glossary.
Write in plain, short {lang} sentences. No preamble. Use exactly this layout:

SUMMARY
4 to 6 sentences.
DECIDED
- each decision
TO DO
- Name: task (by when, if said)
OPEN QUESTIONS
- each question
WHO SAID WHAT
- Name: their main points in one or two sentences"""


class Session:
    def __init__(self, args, profile):
        self.args, self.profile = args, profile
        stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
        slug = re.sub(r"[^A-Za-z0-9]+", "-", args.title or profile.get("title", "meeting")).strip("-").lower()[:40]
        self.dir = Path(args.out or (ROOT / "sessions")) / f"{stamp}_{slug}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.title = args.title or profile.get("title", "Meeting")
        self.started = dt.datetime.now()
        self.t0 = time.monotonic()
        self.proc_q = queue.Queue()
        self.lines = []
        self.summaries = []
        self.so_far = ""
        self.marks = []
        self.errors = []
        self.lock = threading.RLock()
        self.last_sum_t = 0.0
        self.sum_now = threading.Event()
        self.final_text = ""
        self.me = profile.get("me", "Me")
        self.headset = args.headset
        self.replace = [(re.compile(rf"\b{re.escape(k)}\b", re.I), v) for k, v in profile.get("replacements", {}).items()]
        self.status = "starting"
        self.me_paused = False
        self.notes_hint = ""
        self.sources = {}
        self.spk = Speakers({}, [], {})
        (self.dir / "transcript.jsonl").touch()
        json.dump({"title": self.title, "started": self.started.isoformat(timespec="seconds"),
                   "profile": args.profile, "headset": self.headset}, open(self.dir / "session.json", "w"), indent=1)

    def now_t(self):
        return time.monotonic() - self.t0

    def wall(self, t):
        return (self.started + dt.timedelta(seconds=t)).strftime("%H:%M:%S")

    def name_of(self, label):
        return self.spk.resolve(label)

    # --- processing
    def load_models(self):
        """Speaker model and voice prints. MLX models are loaded inside the thread that uses them
        (MLX streams are per thread)."""
        log("loading speaker model...")
        self.emb = Embedder()
        prints = {}
        pp = Path(self.profile.get("prints", "")) if self.profile.get("prints") else None
        if pp and not pp.is_absolute():
            pp = ROOT / pp
        if pp and pp.exists():
            z = np.load(pp)
            prints = {k: z[k] for k in z.files}
            if self.profile.get("people"):   # only voices of people expected in this meeting
                prints = {k: v for k, v in prints.items() if k in self.profile["people"]}
            log(f"voice prints: {', '.join(prints)}")
        self.spk = Speakers(prints, self.profile.get("people", []), self.profile.get("aliases", {}),
                            t_prior=self.profile.get("t_prior", 0.38), t_live=self.profile.get("t_live", 0.45),
                            margin=self.profile.get("margin", 0.06))
        self.asr_ready = threading.Event()
        self.sum_done = threading.Event()
        self.proc_done = threading.Event()

    def fix_text(self, txt):
        for rx, v in self.replace:
            txt = rx.sub(v, txt)
        return txt

    def process_loop(self):
        log("loading speech model...")
        self.asr = ASR(self.args.asr, self.args.lang)
        self.asr(np.zeros(SR, np.float32))  # warm up
        self.asr_ready.set()
        while True:
            try:
                item = self.proc_q.get(timeout=0.5)
            except queue.Empty:
                if STOP.is_set() and all(getattr(s, "closed", False) for s in self.sources.values()):
                    break
                continue
            try:
                self.process(*item)
            except Exception as ex:
                self.errors.append(f"{time.strftime('%H:%M:%S')} process: {ex}")
                traceback.print_exc()
        self.proc_done.set()
        log("processing finished")

    def process(self, src, t0, t1, wav):
        sents = self.asr(wav)
        if not sents:
            return
        mine = src == "mic" and self.headset
        # embeddings for each sentence long enough; short ones borrow from neighbours
        embs = []
        for (s, e, txt) in sents:
            a, b = int(max(0, s - 0.1) * SR), int(min(len(wav) / SR, e + 0.1) * SR)
            embs.append(self.emb(wav[a:b]) if (b - a) >= int(1.2 * SR) else None)
        whole = None
        if any(x is None for x in embs):
            whole = self.emb(wav) if len(wav) >= int(0.8 * SR) else None
        out = []
        for i, (s, e, txt) in enumerate(sents):
            txt = self.fix_text(txt)
            e_i = embs[i]
            if e_i is None:
                near = [embs[j] for j in sorted(range(len(sents)), key=lambda j: abs(j - i)) if embs[j] is not None]
                e_i = near[0] if near else whole
            abs0, abs1 = t0 + s, t0 + e
            if mine:
                label, conf, how = self.me, 1.0, "mic"
                if "others" in self.sources and e_i is not None:
                    ov = self.sources["others"].speech_overlap(abs0, abs1)
                    me_score = max([float(e_i @ v) for v in ([self.spk.prior[self.me]] if self.me in self.spk.prior else [])] +
                                   [float(e_i @ (self.spk.live[self.me][0] / (np.linalg.norm(self.spk.live[self.me][0]) + 1e-9)))
                                    if self.me in self.spk.live and self.spk.live[self.me][1] >= 3 else -1])
                    if ov > 0.7 and me_score < 0.25:
                        continue  # echo of the call through the speakers, not you
                if e_i is not None and (e - s) >= 1.5:
                    self.spk.add_live(self.me, e_i)
            elif e_i is None:
                label, conf, how = (out[-1]["label"] if out else "Speaker ?"), 0.0, "short"
            else:
                exclude = (self.me,) if (self.headset and src == "others") else ()
                long_enough = embs[i] is not None and (e - s) >= 2.0
                label, conf, how = self.spk.assign(e_i, exclude=exclude, allow_new=long_enough)
                m = INTRO.search(txt)
                if m and len(txt.split()) <= 20:
                    nm = self.spk.canon(m.group(1) or m.group(2))
                    if nm and nm != self.me:
                        if label.startswith("Speaker "):
                            self.spk.merge(label, nm)
                        label, conf, how = nm, 0.9, "intro"
                if (e - s) >= 1.5 and (how in ("intro", "new") or conf >= 0.5):
                    self.spk.add_live(label, e_i)
            line = {"id": None, "t0": round(abs0, 2), "t1": round(abs1, 2), "src": src, "label": label,
                    "conf": round(conf, 2), "how": how, "text": txt}
            out.append(line)
        # very short bits with no clear voice take the voice of their neighbour
        for i, line in enumerate(out):
            if line["label"] == "Speaker ?":
                near = [o for o in sorted(out, key=lambda o: abs(o["t0"] - line["t0"])) if o["label"] != "Speaker ?"]
                if near:
                    line["label"], line["how"] = near[0]["label"], "guess"
                else:
                    with self.lock:
                        prev = next((l for l in reversed(self.lines) if l["src"] == src), None)
                    if prev and line["t0"] - prev["t1"] < 3:
                        line["label"], line["how"] = prev["label"], "guess"
        # one line per speaker turn: join neighbouring sentences with the same voice
        merged = []
        for line in out:
            prev = merged[-1] if merged else None
            if prev and prev["label"] == line["label"] and line["t0"] - prev["t1"] < 1.5 and len(prev["text"]) < 400:
                prev["text"] = (prev["text"] + " " + line["text"]).strip()
                prev["t1"] = line["t1"]
                prev["conf"] = max(prev["conf"], line["conf"])
                if line["how"] in ("intro", "mic"):
                    prev["how"] = line["how"]
            else:
                merged.append(line)
        out = merged
        for lab, best in self.spk.reconcile():
            log(f"voice {lab} matched to {best}")
        with self.lock:
            for line in out:
                line["id"] = len(self.lines)
                self.lines.append(line)
            with open(self.dir / "transcript.jsonl", "a") as f:
                for line in out:
                    f.write(json.dumps(line) + "\n")
        for line in out:
            log(f"{fmt_t(line['t0'])} {self.name_of(line['label'])}: {line['text']}")

    # --- summaries
    def render(self, lines):
        return "\n".join(f"[{fmt_t(l['t0'])}] {self.name_of(l['label'])}: {l['text']}" for l in lines)

    def glossary(self):
        g = self.profile.get("glossary", [])
        p = self.profile.get("people", [])
        return f"People: {', '.join(p) or 'unknown'}. Terms: {', '.join(g) or 'none'}."

    def summary_loop(self):
        self.llm = None
        if not self.args.no_summary:
            log("loading summary model...")
            try:
                self.llm = LocalLLM(self.args.llm, self.args.llm_url,
                                    allow_own=self.args.own_llm or self.profile.get("own_llm", False))
            except Exception as ex:
                self.notes_hint = ("No summary model loaded (kept light on purpose). Start with --own-llm, "
                                   "or summarise transcript.md after the call.")
                log("summaries on this Mac: off.", ex)
        every = self.args.every * 60
        while not STOP.is_set():
            fired = self.sum_now.wait(timeout=5)
            due = self.now_t() - self.last_sum_t >= every
            if not (fired or due) or STOP.is_set():
                continue
            self.sum_now.clear()
            if self.llm is None and not self.args.no_summary:
                try:   # a shared model server may have started since
                    self.llm = LocalLLM(self.args.llm, self.args.llm_url, allow_own=False)
                except Exception:
                    pass
            free = mem_free_pct()
            if free is not None and free < 10:
                self.errors.append(f"{time.strftime('%H:%M')} memory low ({free}% free): notes paused, recording continues")
                continue
            self.summarize_block(force=fired)
        self.proc_done.wait(timeout=180)
        time.sleep(1)
        self.summarize_block(force=True)
        self.final_summary()
        self.write_files()
        if self.llm:
            self.llm.stop()
        self.sum_done.set()

    def summarize_block(self, force=False):
        with self.lock:
            new = [l for l in self.lines if l["t0"] >= self.last_sum_t]
        words = sum(len(l["text"].split()) for l in new)
        if words < (5 if force else 25):
            return
        cut = self.now_t()
        block = {"from": self.wall(self.last_sum_t), "to": self.wall(cut), "t_from": self.last_sum_t, "t_to": cut}
        user = (f"{self.glossary()}\n\nNOTES SO FAR:\n{self.so_far or '(start of meeting)'}\n\n"
                f"TRANSCRIPT {block['from']} to {block['to']}:\n{self.render(new)}")
        self.last_sum_t = cut
        if not self.llm:
            self.last_sum_t = self.last_sum_t if not force else self.last_sum_t
            return
        try:
            t = time.monotonic()
            out = self.llm(SUMMARY_SYSTEM.format(lang=self.args.summary_lang), user)
            log(f"summary {block['from']}-{block['to']} in {time.monotonic() - t:.1f}s")
        except Exception as ex:
            self.errors.append(f"summary failed: {ex}")
            return
        body, so_far = out, ""
        m = re.search(r"^\s*SO FAR\s*:?\s*$", out, re.M)
        if m:
            body, so_far = out[:m.start()].strip(), out[m.end():].strip()
        block["text"] = body
        with self.lock:
            self.summaries.append(block)
            if so_far:
                self.so_far = so_far
        self.write_files()

    def final_summary(self):
        if not self.llm or not self.lines:
            return
        text = self.render(self.lines)
        words = text.split()
        if len(words) > 9000:   # keep the local model inside its comfort zone
            notes = "\n\n".join(f"{b['from']}-{b['to']}\n{b['text']}" for b in self.summaries)
            user = f"{self.glossary()}\n\nThe meeting was long, so here are the block notes instead of the transcript:\n{notes}"
        else:
            user = f"{self.glossary()}\n\nTRANSCRIPT:\n{text}"
        try:
            self.final_text = self.llm(FINAL_SYSTEM.format(lang=self.args.summary_lang), user, max_tokens=1200)
        except Exception as ex:
            self.errors.append(f"final summary failed: {ex}")

    def write_files(self):
        with self.lock:
            lines = list(self.lines)
            sums = list(self.summaries)
        tr = [f"# {self.title}", f"Started {self.started:%Y-%m-%d %H:%M}. Machine transcript; names from voice matching can be wrong.", ""]
        for l in lines:
            tr.append(f"**[{self.wall(l['t0'])}] {self.name_of(l['label'])}{'' if l['conf'] >= 0.4 or l['how'] in ('mic', 'intro') else ' (?)'}:** {l['text']}  ")
        (self.dir / "transcript.md").write_text("\n".join(tr) + "\n")
        sm = [f"# {self.title}: notes", f"Started {self.started:%Y-%m-%d %H:%M}.", ""]
        if self.final_text:
            sm += ["## Final notes", self.final_text, ""]
        if self.so_far:
            sm += ["## So far", self.so_far, ""]
        for b in sums:
            sm += [f"## {b['from']} to {b['to']}", b["text"], ""]
        if self.marks:
            sm += ["## Marked moments"] + [f"- {self.wall(m['t'])} {m['note']}" for m in self.marks] + [""]
        (self.dir / "summaries.md").write_text("\n".join(sm) + "\n")
        json.dump({lab: self.name_of(lab) for lab in {l["label"] for l in lines}},
                  open(self.dir / "speakers.json", "w"), indent=1)

    def state(self, since):
        with self.lock:
            lines = [dict(l, name=self.name_of(l["label"]), wall=self.wall(l["t0"])) for l in self.lines[since:]]
            return {
                "title": self.title, "status": self.status, "elapsed": fmt_t(self.now_t()),
                "started": self.started.strftime("%H:%M"), "dir": str(self.dir),
                "levels": {k: round(20 * np.log10(s.level + 1e-9), 1) for k, s in self.sources.items()},
                "queue": self.proc_q.qsize(), "n": len(self.lines), "lines": lines,
                "names": {l["label"]: self.name_of(l["label"]) for l in self.lines},
                "summaries": self.summaries[-30:], "so_far": self.so_far, "final": self.final_text,
                "notes_hint": self.notes_hint, "me_paused": self.me_paused,
                "speakers": [dict(r, name=self.name_of(r["label"])) for r in self.spk.table()],
                "people": self.spk.people, "errors": self.errors[-5:],
                "next_summary_in": max(0, int(self.args.every * 60 - (self.now_t() - self.last_sum_t))),
            }

    # --- run
    def run(self):
        free, disk = mem_free_pct(), disk_free_gb(self.dir)
        log(f"preflight: memory free {free}%, disk free {disk:.0f} GB")
        if disk < 2:
            raise SystemExit("Less than 2 GB disk free: not recording. Free some space first.")
        if free is not None and free < 15:
            self.errors.append(f"memory is tight ({free}% free): close Chrome tabs or other apps if the Mac slows down")
        self.load_models()
        self.sources = {}
        if self.args.sim_others or self.args.sim_mic:
            if self.args.sim_mic:
                self.sources["mic"] = Source("mic", self, sim_file=self.args.sim_mic, speed=self.args.speed, t0=self.t0)
            if self.args.sim_others:
                self.sources["others"] = Source("others", self, sim_file=self.args.sim_others, speed=self.args.speed, t0=self.t0)
        else:
            if self.args.mic:
                self.sources["mic"] = Source("mic", self, device=self.args.mic, t0=self.t0)
            if self.args.call:
                try:
                    import sounddevice as sd
                    if any(self.args.call.lower() in d["name"].lower() and d["max_input_channels"] > 0 for d in sd.query_devices()):
                        self.sources["others"] = Source("others", self, device=self.args.call, t0=self.t0)
                    else:
                        log(f"call device '{self.args.call}' not found: recording the mic only (room mode)")
                        self.headset = False
                except Exception as ex:
                    log("call device error:", ex)
        if "others" not in self.sources:
            self.headset = False
        threading.Thread(target=self.process_loop, daemon=True, name="proc").start()
        threading.Thread(target=self.summary_loop, daemon=True, name="sum").start()
        self.asr_ready.wait(timeout=300)
        for s in self.sources.values():
            s.start()
        self.status = "recording"
        log(f"recording. Session folder: {self.dir}")
        last_write = 0
        try:
            while not STOP.is_set():
                time.sleep(0.5)
                if (self.dir / "STOP").exists():
                    STOP.set()
                if self.args.sim_others or self.args.sim_mic:
                    if all(getattr(s, "sim_done", False) for s in self.sources.values()):
                        time.sleep(2)
                        STOP.set()
                if time.monotonic() - last_write > 15:
                    self.write_files()
                    last_write = time.monotonic()
                mic = self.sources.get("mic")
                if mic and not mic.sim_file and self.now_t() > 20 and mic.level < 1e-7 and not getattr(self, "_mic_warned", False):
                    self._mic_warned = True
                    self.errors.append("Your mic gives pure silence: macOS has not allowed the microphone. Open System Settings > "
                                       "Privacy & Security > Microphone, switch on Terminal, then stop and start again.")
                    log("WARNING: mic is silent (permission?)")
        except KeyboardInterrupt:
            STOP.set()
        self.status = "finishing"
        log("stopping: finishing the transcript and notes...")
        for s in self.sources.values():
            if getattr(s, "stream", None):
                s.stream.stop()
                s.stream.close()
        self.sum_done.wait(timeout=400)
        lp = self.spk.live_prints()
        if lp:
            np.savez(self.dir / "live_prints.npz", **lp)
        self.write_files()
        self.status = "done"
        log(f"done. Notes: {self.dir / 'summaries.md'}")


# ---------------------------------------------------------------- web page

def serve(sess, port):
    page = (ROOT / "ui.html").read_text()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/state"):
                m = re.search(r"since=(\d+)", self.path)
                return self._json(sess.state(int(m.group(1)) if m else 0))
            b = page.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/rename":
                src, dst = body.get("label", ""), body.get("name", "").strip()
                if src and dst:
                    sess.spk.merge(src, sess.spk.canon(dst) or dst)
                    sess.write_files()
                return self._json({"ok": True})
            if self.path == "/pause":
                sess.me_paused = bool(body.get("on", not sess.me_paused))
                sess.marks.append({"t": sess.now_t(), "note": "you paused your mic" if sess.me_paused else "you resumed your mic"})
                log("your track paused" if sess.me_paused else "your track recording again")
                return self._json({"ok": True, "me_paused": sess.me_paused})
            if self.path == "/summarize":
                sess.sum_now.set()
                return self._json({"ok": True})
            if self.path == "/mark":
                sess.marks.append({"t": sess.now_t(), "note": body.get("note", "marked")})
                return self._json({"ok": True})
            if self.path == "/stop":
                STOP.set()
                return self._json({"ok": True})
            self._json({"error": "unknown"}, 404)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"live page: http://127.0.0.1:{port}")
    return srv


# ---------------------------------------------------------------- enroll

def enroll(args):
    clips = Path(args.clips)
    man = json.load(open(clips / "manifest.json"))
    emb = Embedder()
    by = {}
    for m in man:
        wav, sr = sf.read(clips / m["clip"], dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != SR:
            from scipy.signal import resample_poly
            g = np.gcd(SR, sr)
            wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
        by.setdefault(m["spk"], []).append(emb(wav))
    cents = {}
    for name, es in by.items():
        E = np.stack(es)
        c = E.mean(0)
        c /= np.linalg.norm(c)
        keep = E[(E @ c) >= 0.3]
        if len(keep) >= 3:
            c = keep.mean(0)
            c /= np.linalg.norm(c)
        cents[name] = c
    # leave-one-out check
    same, diff, hit, tot = [], [], 0, 0
    for name, es in by.items():
        for i, e in enumerate(es):
            others = [x for j, x in enumerate(es) if j != i]
            if not others:
                continue
            c_self = np.mean(others, 0)
            c_self /= np.linalg.norm(c_self)
            sc = {n: float(e @ (c_self if n == name else cents[n])) for n in cents}
            same.append(sc[name])
            diff += [v for n, v in sc.items() if n != name]
            hit += max(sc, key=sc.get) == name
            tot += 1
    rep = {"speakers": {n: len(v) for n, v in by.items()}, "loo_accuracy": round(hit / max(1, tot), 3),
           "same_p10": round(float(np.percentile(same, 10)), 3), "same_median": round(float(np.median(same)), 3),
           "diff_p90": round(float(np.percentile(diff, 90)), 3), "diff_median": round(float(np.median(diff)), 3)}
    out = Path(args.out)
    np.savez(out, **cents)
    json.dump(rep, open(out.with_suffix(".json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("start", "sim"):
        p = sub.add_parser(name)
        p.add_argument("--profile", default="default")
        p.add_argument("--title")
        p.add_argument("--out")
        p.add_argument("--mic", default="MacBook Pro Microphone", help="mic device name ('' to skip)")
        p.add_argument("--call", default="BlackHole 2ch", help="device that carries the call audio ('' for room mode)")
        p.add_argument("--room", action="store_true", help="in-person meeting: mic only, tell every voice apart")
        p.add_argument("--hybrid", action="store_true", help="some people in the room with you, others on the call: name every voice on both")
        p.add_argument("--asr", choices=["parakeet", "whisper"], default=None)
        p.add_argument("--lang", default=None, help="whisper language, e.g. en, yue, zh")
        p.add_argument("--every", type=float, default=None, help="minutes between summaries")
        p.add_argument("--summary-lang", default=None)
        p.add_argument("--llm", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
        p.add_argument("--llm-url", default="http://127.0.0.1:8091", help="shared mlx_lm.server to use if it is running ('' to always load own copy)")
        p.add_argument("--own-llm", action="store_true", help="allow loading our own summary model (about 2.5 GB) if no shared one runs and memory is at least 35%% free")
        p.add_argument("--no-summary", action="store_true")
        p.add_argument("--port", type=int, default=8765)
        p.add_argument("--no-browser", action="store_true")
        p.add_argument("--sim-others")
        p.add_argument("--sim-mic")
        p.add_argument("--speed", type=float, default=1.0)
    e = sub.add_parser("enroll")
    e.add_argument("--clips", default=str(ROOT / "enroll" / "clips"))
    e.add_argument("--out", default=str(ROOT / "enroll" / "prints.npz"))
    sub.add_parser("devices")
    args = ap.parse_args()

    if args.cmd == "devices":
        import sounddevice as sd
        print(sd.query_devices())
        return
    if args.cmd == "enroll":
        return enroll(args)

    pf = ROOT / "profiles" / f"{args.profile}.json"
    profile = json.load(open(pf)) if pf.exists() else {}
    args.asr = args.asr or profile.get("asr", "parakeet")
    args.lang = args.lang or profile.get("lang")
    if args.lang and args.lang not in ("en", None) and args.asr == "parakeet":
        args.asr = "whisper"
    args.every = args.every or profile.get("summary_every_min", 5)
    args.summary_lang = args.summary_lang or profile.get("summary_lang", "English")
    if args.room:
        args.call = ""
    args.headset = bool(args.call) and not args.room and not args.hybrid
    sess = Session(args, profile)
    signal.signal(signal.SIGTERM, lambda *a: STOP.set())
    srv = serve(sess, args.port)
    if not args.no_browser and args.cmd == "start":
        subprocess.Popen(["open", f"http://127.0.0.1:{args.port}"])
    sess.run()
    time.sleep(3)
    srv.shutdown()


if __name__ == "__main__":
    main()
