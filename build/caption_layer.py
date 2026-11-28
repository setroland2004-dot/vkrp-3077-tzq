"""In-engine captions for the series template — Kaz V2 textfx, Whisper-synced.

Replaces the proof film's external ASS burn. The caption track is built from
faster-whisper words.json files ({"duration": s, "words": [{"w","s","e"}]}),
one per narration part, each with a timeline offset (e.g. the proof's 5 s
disclaimer offset). Words are grouped into short chunks (<= chunk_words,
breaking early at sentence punctuation or a pause). At render time the chunk
on screen is drawn with textfx and the word currently being spoken is wrapped
in textfx's *accent* span — a true word-by-word highlight synced to the
Whisper timings, not textfx's fixed-interval typewriter reveal.

Config (episode.json -> "captions"):
  {"words": [{"file": "voice/part1_v01_words.json", "offset": 5.0}, ...],
   "style": "sans",            # any textfx style
   "accent": "red",            # series accent for the spoken word
   "base": 54,                 # textfx base size
   "chunk_words": 3,
   "y": 0.93}                  # caption centre, fraction of frame height
"""
import bisect
import json
import os

import textfx


class CaptionTrack:
    def __init__(self, cfg, base_dir):
        self.style = cfg.get("style", "sans")
        self.accent = cfg.get("accent", "red")
        self.base = int(cfg.get("base", 54))
        self.y_frac = float(cfg.get("y", 0.93))
        max_words = int(cfg.get("chunk_words", 3))
        words = []
        for spec in cfg["words"]:
            path = os.path.join(base_dir, spec["file"])
            data = json.load(open(path))
            off = float(spec.get("offset", 0.0))
            for w in data["words"]:
                words.append((w["w"], float(w["s"]) + off, float(w["e"]) + off))
        words.sort(key=lambda x: x[1])
        self.chunks = []  # (start, end, [(word, s, e), ...])
        cur = []
        for i, wd in enumerate(words):
            cur.append(wd)
            nxt = words[i + 1] if i + 1 < len(words) else None
            end_here = (
                len(cur) >= max_words
                or wd[0].rstrip().endswith((".", "!", "?"))
                or (len(cur) >= 2 and wd[0].rstrip().endswith((",", ";", ":")))
                or (nxt is not None and nxt[1] - wd[2] > 0.6)
                or (cur[-1][2] - cur[0][1] > 2.2)
                or nxt is None
            )
            if end_here:
                start = cur[0][1] - 0.05
                end = cur[-1][2] + 0.35
                if self.chunks:
                    end = min(end, self.chunks[-1][1] + 10**9)  # no-op guard
                self.chunks.append((start, end, list(cur)))
                cur = []
        # never overlap the next chunk
        fixed = []
        for i, (s, e, ws) in enumerate(self.chunks):
            if i + 1 < len(self.chunks):
                e = min(e, self.chunks[i + 1][0] + 0.35)
            fixed.append((s, e, ws))
        self.chunks = fixed
        self.starts = [c[0] for c in self.chunks]
        self._cache = {}

    def _render_chunk(self, idx, cur_word):
        key = (idx, cur_word)
        if key in self._cache:
            return self._cache[key]
        _, _, ws = self.chunks[idx]
        parts = []
        for j, (w, _, _) in enumerate(ws):
            parts.append(f"*{w}*" if j == cur_word else w)
        cap = {"text": " ".join(parts), "style": self.style,
               "accent": self.accent, "anim": "pop"}
        im, _ = textfx.render(cap, 1.0, False, self.base)
        self._cache[key] = im
        return im

    def draw(self, frame_rgba, t):
        """Composite the current caption onto a PIL RGBA frame (1920x1080)."""
        i = bisect.bisect_right(self.starts, t) - 1
        if i < 0:
            return frame_rgba
        start, end, ws = self.chunks[i]
        if t > end:
            return frame_rgba
        cur = 0
        for j, (_, s, _) in enumerate(ws):
            if s <= t:
                cur = j
        im = self._render_chunk(i, cur)
        if im is None:
            return frame_rgba
        # gentle fade-in over the chunk's first 0.12 s
        a = min(1.0, max(0.0, (t - start) / 0.12))
        if a < 1.0:
            alpha = im.split()[3].point(lambda v: int(v * a))
            im = im.copy()
            im.putalpha(alpha)
        x = (frame_rgba.width - im.width) // 2
        y = int(frame_rgba.height * self.y_frac - im.height / 2)
        frame_rgba.alpha_composite(im, (x, y))
        return frame_rgba
