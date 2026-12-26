"""How much faster a voice is played than Drama 3 spoke it.

The model reads slowly (a median of about 145 words a minute, some accents under
100) and has no speed setting. So every clip has a speed, set in the gallery, that
time-stretches it at the same pitch. Until it is set, a line has its voice's speed,
and a voice has the one measured from the English clip it was chosen by. Measuring
each line by itself would push every one-word line to the cap and undo a line
directed as slow.

Clips stay on disk as the model spoke them: the gallery plays them at their speed, and
the export stretches the takes it hands over. A speed can so be changed at any time
without recording again, and a line is never cloned from a stretched voice.
"""

from __future__ import annotations

import io
import subprocess
import wave
from pathlib import Path

TARGET_WPM = 190
# The most a speed is raised without being asked: past it the stretch can be heard.
MAX_TEMPO = 1.5
# What the gallery may set.
TEMPO_RANGE = (0.8, 2.0)


def tempo(wav: Path | io.BytesIO, text: str) -> float:
    """The factor that brings `wav`, speaking the English `text`, to TARGET_WPM: never slower, never past MAX_TEMPO."""
    with wave.open(str(wav) if isinstance(wav, Path) else wav) as handle:
        minutes = handle.getnframes() / handle.getframerate() / 60
    words = len(text.split())
    if not words or not minutes:
        return 1.0
    return round(max(1.0, min(MAX_TEMPO, TARGET_WPM * minutes / words)), 2)


def stretch(wav_bytes: bytes, factor: float) -> bytes:
    """`wav_bytes` (16-bit PCM) played `factor` times faster at the same pitch."""
    if factor == 1.0:
        return wav_bytes
    with wave.open(io.BytesIO(wav_bytes)) as handle:
        params, pcm = handle.getparams(), handle.readframes(handle.getnframes())
    if params.sampwidth != 2:
        raise ValueError(f"expected 16-bit PCM, got {params.sampwidth * 8}-bit")
    # Raw samples both ways: a WAV written to a pipe has no length in its header.
    layout = ["-f", "s16le", "-ar", str(params.framerate), "-ac", str(params.nchannels)]
    result = subprocess.run(["ffmpeg", "-v", "error", *layout, "-i", "pipe:0", "-af", f"atempo={factor}", *layout, "pipe:1"],
                            input=pcm, capture_output=True, check=True)
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setparams(params)
        handle.writeframes(result.stdout)
    return out.getvalue()
