"""Two picture backends with one interface: `render(prompt, negative, seed) -> png bytes`.

**Local** — FLUX.2 [klein] 4B, the Cloudflare backend's model, on a stable-diffusion.cpp
server kept loaded for a whole batch.

Loading the weights once and posting each image to its A1111-compatible
`/sdapi/v1/txt2img` endpoint avoids re-reading several GB per icon. Decoding goes
through TAEF2, the tiny autoencoder: the full VAE decode was 100+ s of every
image on this CPU, and the detail it adds is lost at icon size anyway.

Runs at nice 19 — the machine is shared with other builds.

**Cloudflare** — FLUX.2 [klein] 4B on Workers AI, for both painting and editing an
existing picture from an instruction (`edit`): seconds per image instead of half an
hour, within a free daily allowance. Needs CLOUDFLARE_ACCOUNT_ID and
CLOUDFLARE_API_TOKEN in the environment.
"""
from __future__ import annotations

import base64
import io
import json
import os
import socket
import uuid
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from paths import OUTPUT

ROOT = Path(__file__).resolve().parents[2]
SD_SERVER = ROOT / "tools" / "sd" / "sd-server"
WEIGHTS = ROOT / "model_weights"


@dataclass(frozen=True)
class Model:
    """The server's weight arguments and the sampler settings the model was distilled for."""

    files: tuple[str, ...]
    steps: int
    sampler: str
    # None means one thread per physical core.
    threads: int | None = None


MODELS = {
    # FLUX.2 [klein] 4B, the model the Cloudflare backend runs, so both backends paint
    # the same pictures in the same style. Distilled to 4 steps, without CFG.
    "klein": Model(
        files=(
            "--diffusion-model", str(WEIGHTS / "flux2" / "flux-2-klein-4b-Q4_0.gguf"),
            "--llm", str(WEIGHTS / "flux2" / "Qwen3-4B-Q4_K_M.gguf"),
            "--vae", str(WEIGHTS / "flux2" / "flux2-vae.safetensors"),
            "--taesd", str(WEIGHTS / "flux2" / "taef2.safetensors"),
        ),
        steps=4,
        sampler="euler",
        # Runs for hours in the background beside other work; one thread keeps it out of the way.
        threads=1,
    ),
}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Renderer:
    """`with Renderer("klein") as r: png_bytes = r.render(prompt, negative, seed)`."""

    def __init__(self, model: str, size: int = 512, port: int | None = None, log: Path | None = None):
        self.model = MODELS[model]
        self.size = size
        # A free port of its own: a fixed one meant a new build could end up talking to a
        # stale server from an earlier run still holding it, and lose the request.
        self.port = port or free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.log = log or OUTPUT / "sd-server.log"
        self.process: subprocess.Popen | None = None

    def __enter__(self) -> "Renderer":
        if not SD_SERVER.exists():
            raise SystemExit("sd-server not found — run `pixi run icons-setup` first")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        # One thread per physical core: hyperthreads add little to dense matrix work.
        threads = self.model.threads or max(1, (os.cpu_count() or 2) // 2)
        self.process = subprocess.Popen(
            ["nice", "-n", "19", str(SD_SERVER), *self.model.files, "-t", str(threads), "--listen-port", str(self.port)],
            stdout=self.log.open("w"), stderr=subprocess.STDOUT,
            env={**os.environ, "LD_LIBRARY_PATH": str(SD_SERVER.parent)},
        )
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise SystemExit(f"sd-server exited while loading; see {self.log}")
            try:
                urllib.request.urlopen(f"{self.url}/sdapi/v1/samplers", timeout=2)
                return self
            except OSError:
                time.sleep(2)
        raise SystemExit(f"sd-server did not come up in 15 minutes; see {self.log}")

    def __exit__(self, *_: object) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # At nice 19 on a loaded machine it may not get scheduled to handle
                # SIGTERM promptly; it holds several GB, so do not leave it behind.
                self.process.kill()
                self.process.wait()

    def render(self, prompt: str, negative: str, seed: int) -> bytes:
        body = json.dumps({
            "prompt": prompt, "negative_prompt": negative,
            "width": self.size, "height": self.size,
            "steps": self.model.steps, "cfg_scale": 1.0,
            "seed": seed, "sampler_name": self.model.sampler,
        }).encode()
        request = urllib.request.Request(
            f"{self.url}/sdapi/v1/txt2img", data=body, headers={"Content-Type": "application/json"},
        )
        # No timeout: under load a FLUX render has taken over an hour, and abandoning it
        # throws the work away. A dead server is caught by the connection dropping.
        with urllib.request.urlopen(request) as response:
            return base64.b64decode(json.load(response)["images"][0])


class QuotaExhausted(Exception):
    """The backend's allowance is spent for now; the batch stops cleanly and resumes later."""


class PromptRefused(Exception):
    """The backend's content filter declined this prompt. Only this icon is skipped; the
    filter misfires on horror vocabulary, so the fix is rewording its concept."""


class CloudflareRenderer:
    """FLUX.2 [klein] 4B on Workers AI.

    The 4B klein, not the 9B or FLUX.2 [dev]: it is the one of the three under Apache
    2.0, so its pictures are safe to ship. It follows a prompt closely (hands and
    anatomy above all), honours a seed, and costs few neurons per picture. It takes no
    negative prompt, which is ignored.
    """

    MODEL = "@cf/black-forest-labs/flux-2-klein-4b"
    # Neurons are charged per 512 px output tile, so a 1024 px render costs four times a
    # 512 one, and nothing beyond 512 survives the downscale to a 128 or 256 px icon.
    SIZE = 512
    # The endpoint rejects a reference image of 512 px or more on a side.
    EDIT_INPUT = 496

    def __init__(self) -> None:
        try:
            account = os.environ["CLOUDFLARE_ACCOUNT_ID"]
            self.token = os.environ["CLOUDFLARE_API_TOKEN"]
        except KeyError as missing:
            raise SystemExit(f"{missing.args[0]} is not set — see the icon_gen section of the README")
        self.url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{self.MODEL}"

    def __enter__(self) -> "CloudflareRenderer":
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def render(self, prompt: str, negative: str, seed: int) -> bytes:
        boundary = uuid.uuid4().hex
        body = multipart(boundary, {"prompt": prompt[:2048], "width": str(self.SIZE),
                                    "height": str(self.SIZE), "seed": str(seed)}, {})
        return self.run(self.url, body, f"multipart/form-data; boundary={boundary}")

    def edit(self, picture: bytes, instruction: str, seed: int, size: int) -> bytes:
        """`picture` changed as `instruction` says, the rest of it kept.

        The model repaints the whole canvas either way; telling it what to keep is what
        makes the result an edit of image 0 rather than a fresh picture on a theme.
        """
        with Image.open(io.BytesIO(picture)) as image:
            reference = image.convert("RGB").resize((self.EDIT_INPUT, self.EDIT_INPUT), Image.Resampling.LANCZOS)
        encoded = io.BytesIO()
        reference.save(encoded, format="PNG")
        prompt = (f"{instruction.rstrip('. ')}. Keep everything else in image 0 as it is: the same subject, "
                  "composition, linework, style and colours, on the same plain black background.")
        boundary = uuid.uuid4().hex
        body = multipart(boundary, {"prompt": prompt[:2048], "width": str(size), "height": str(size), "seed": str(seed)},
                         {"input_image_0": encoded.getvalue()})
        return self.run(self.url, body, f"multipart/form-data; boundary={boundary}")

    def run(self, url: str, body: bytes, content_type: str) -> bytes:
        refusals = 0
        for attempt in range(8):
            request = urllib.request.Request(url, data=body, headers={
                "Authorization": f"Bearer {self.token}", "Content-Type": content_type,
            })
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = json.load(response)
                break
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")
                # The free allowance resets once a day, though not at 00:00 UTC; anything else that is
                # 429 is a short-lived rate limit worth waiting out.
                if error.code == 429 and ("neuron" in detail.lower() or "allocation" in detail.lower()):
                    raise QuotaExhausted(detail[:300]) from error
                # 8007 refuses the prompt, 3030 the picture it painted. Either is one
                # picture's problem, never the run's: an unhandled 3030 ended the whole
                # pass, and with a fixed seed the same picture is flagged every day, so
                # every record after it in the list was never reached.
                compact = detail.replace(" ", "")
                if error.code == 400 and ('"code":8007' in compact or '"code":3030' in compact):
                    # The filter is not deterministic: the same prompt it refuses once
                    # usually passes on a retry, so only a repeated refusal skips it.
                    refusals += 1
                    if refusals < 3:
                        continue
                    raise PromptRefused(detail[:300]) from error
                # 409 is the model's own worker failing ("Cog prediction failed"), not
                # a refusal: it passes on a retry like the other transient codes.
                if error.code in (409, 429, 500, 502, 503, 504) and attempt < 7:
                    time.sleep(2 ** attempt * 5)
                    continue
                raise SystemExit(f"Workers AI refused the request (HTTP {error.code}): {detail[:400]}")
            except urllib.error.URLError:
                if attempt < 7:
                    time.sleep(2 ** attempt * 5)
                    continue
                raise
        if not data.get("success"):
            raise SystemExit(f"Workers AI returned an error: {data.get('errors')}")
        # A JPEG; the composer reads any format Pillow does.
        return base64.b64decode(data["result"]["image"])


def multipart(boundary: str, fields: dict[str, str], files: dict[str, bytes]) -> bytes:
    """A multipart/form-data body: the FLUX.2 endpoints take nothing else, even text-only."""
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
             for name, value in fields.items()]
    parts += [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{name}.png"\r\n'
              f'Content-Type: image/png\r\n\r\n'.encode() + data + b"\r\n" for name, data in files.items()]
    return b"".join(parts) + f"--{boundary}--\r\n".encode()
