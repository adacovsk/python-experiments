# Python Experiments

Collection of Python experiments, benchmarks, and ML tools.

## 📂 Projects

### 🎬 [video_ml/](src/video_ml/)
AI-powered video and image enhancement toolkit with flexible pipeline support:

**Core Modules** (`core/`):
- `enhancer.py` - RealESRGAN for 4x super-resolution (images & videos)
- `pipeline.py` - VideoPipeline for video processing
- `video_utils.py` - Audio extraction/merging utilities

**Examples** (`examples/`):
- `main.py` - Single entry point for all image and video processing
- `config.toml` - Configuration file for customizing processing

**Key Features**:
- 4x super-resolution enhancement for images and videos
- Automatic audio preservation for videos
- Configuration-driven workflow
- GPU/CPU auto-detection with configurable device selection
- ffmpeg-based video encoding for maximum compatibility

**Model**: Pre-trained PyTorch model (64 MB)
- RealESRGAN_x4plus.pth - 4x super-resolution enhancement

### 🎨 [icon_gen/](src/icon_gen/)
Icons and portraits for a [bevy-rpg](https://github.com/adacovsk/bevy-rpg) checkout, painted by FLUX.2 [klein] 4B, locally on the CPU with [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) or on Cloudflare Workers AI's free daily allowance, in an antique-engraving style, from written concepts:
- **Icons** — abilities (`concepts.json`), conditions, buff/debuff effects and items: the picture is gradient-mapped onto a palette (`palette.toml`: damage type, harm/heal/help, tradition, type) and framed by type with action-cost and area badges, at 128px
- **Items** — weapons, armor, consumables, worn items, gear, scrolls and wands. Every grade of an item (lesser, greater...) is one picture painted from the family's own description, with its rung on the one grade ladder (minor → lesser → moderate → greater → major → true/supreme) drawn as that many stars, with its action cost in diamonds, on a transparent background. Every scroll shares one picture and every wand one per tradition, each recoloured by the spell it carries
- **Portraits** — players (ancestry × class × sex) and NPCs (role × ancestry), subjects assembled from per-part concepts (`concepts_portraits.json`), and monsters (`concepts_monsters.json`) and deities (`concepts_deities.json`), one line each, in their own colours, at 256px
- **Series** — icons that are steps of one image (observed → hidden → undetected) are listed together in `concepts_series.json` and painted from one seed, so they come out as the same composition; re-rolling one re-rolls them all
- **Uniqueness** — look-alike icons are listed (and optionally re-rolled)
- **Coverage** — records without an image or a concept, and images whose key no longer exists

```bash
pixi run icons-setup                     # pinned sd binaries + klein weights (~5 GB, gitignored)
pixi run icons --sample 20               # a spread across ability types, for review
pixi run icons --only fireball,heal      # specific keys
pixi run icons --all                     # everything; resumable, pictures are cached
pixi run icons --report                  # coverage and collisions only
pixi run icons --records players --all   # conditions | effects | items | players | npcs | monsters | deities
pixi run icons-gallery                   # live review page: click to regenerate, ✓ to approve, ✎ to edit the prompt, 🖌 to edit the picture by hand
pixi run icons-cloud                     # Cloudflare worker that rides the daily allowance
pixi run icons-sync push                 # back up the working set to Google Drive (pull restores it)
```
A `--watch` build serves the gallery's flags for every set, whichever set it is filling. A portrait painted on paper or inside a drawn frame instead of the black backdrop is painted again, up to twice. Options: `--backend local|cloudflare`, `--reverse`, `--watch`, `--icon-size`, `--export <dir>` (approved pictures only), `--export-size`. `systemd/` has user units for the local worker, the cloud worker, the gallery and a nightly `icons-sync push` timer. Cloudflare needs `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in the environment.

Renders and review marks live in `$ICON_GEN_OUT` (pixi.toml; `~/.local/share/icon_gen`), outside both repos; records are read from `$BEVY_RPG`. Approved pictures reach the game only through `--export`. A monster's card shows the lore of its reference record, read from `$RULES_REFERENCE` for review only; 🖌 opens a picture in `$ICON_GEN_EDITOR`, and saving there replaces it. **Backup, once:** `pixi run rclone config create gdrive drive scope=drive.file` opens a browser to authorise Google Drive; rclone then sees only the `icon_gen` folder it creates.

**Models**: FLUX.2 [klein] 4B (Apache 2.0): Q4_0 locally with Qwen3 4B (Apache 2.0) as its text encoder and the TAEF2 decoder, and on Workers AI

### 🎙️ [voice_gen/](src/voice_gen/)
Spoken dialogue for a [bevy-rpg](https://github.com/adacovsk/bevy-rpg) checkout, performed by [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) in a private Hugging Face Space on ZeroGPU, reviewed in a live local gallery like the icons':
- **Plan** — the game decides what is recorded: its `pixi run voice-takes plan` lists one clip per (voice, line), asked for afresh on every run
- **Casting** — a voice is a role profile in one ancestry's accent and one sex (`soldier.dwarf.female`); each is cast once: design mode invents candidates from the profile's description, one is chosen in the gallery, and every line in that voice is cloned from it, so a character keeps one voice. An ancestry with a foreign accent is cast speaking its own language, and its English lines are cloned with an accent direction ("speaking with a thick Persian accent"), because design mode will not put on a foreign accent from a description. Each such candidate is followed at once by its casting line in English, cloned from it with that accent, so the gallery plays the accent beside the candidate; it gets one try, and a failure is shown on the candidate with its reason; the English leads the candidate in the gallery, and every `voices` run that uses the GPU makes missing English first; a candidate left without one when the GPU allowance ran out gets it before anything new is cast
- **Takes** — lines cloned from the chosen voice, with an optional acting direction per line; a take cut off at its frame budget is marked; every take and candidate is levelled to about -20 dBFS as it is saved, because a clone keeps its reference's loudness
- **Review** — listen, ✓ approve, or write a direction in the line's box and ↻ redo it: the gallery records the redo itself; a redone take comes back up for review on its own

```bash
pixi run voices --report                 # cast / recorded / approved / in the game, per voice
pixi run voices --cast 'soldier.dwarf.*' # one candidate for each matching voice
pixi run voices --voice '*.dwarf.*' --all  # every line still to record in matching voices, generic lines first (resumable)
pixi run voices --all --scope generic    # only the lines any world plays, not campaign-specific ones
pixi run voices-gallery                  # live review page on http://127.0.0.1:8766/; records the redos asked for there
pixi run voices-gallery --auto           # also, unattended: one candidate for every voice, and every line of each voice you choose (systemd/ runs it this way)
pixi run voices --export                 # approved takes -> the game's `voice-takes ingest`
```
Takes and review marks live in `$VOICE_GEN_OUT` (pixi.toml; `~/.local/share/voice_gen`), outside both repos. Approved takes reach the game only through `--export`, which hands them to the game's own ingest; the game keeps their provenance. The Space runs the game's `scripts/voice_studio_app.py` on Fish Audio's Drama 3 Space and must stay private (licence §III(c)); `VOICE_GEN_SPACE` (`owner/name`) comes from the environment and the token from `hf auth login` (or `HF_TOKEN`), and GPU time comes out of that account's daily ZeroGPU allowance. When it runs out the batch stops and the same command resumes later. Setup and licence terms: the game's `docs/VOICE_PIPELINE.md`.

**Model**: Fish Audio Drama 3 under the Fish Audio Community License v1.0. Built with Fish Audio.

### 📊 [benchmarks/](src/benchmarks/)
Performance benchmarks and comparisons:
- Pandas vs Polars on 10M rows
- Vectorized vs non-vectorized operations

### 🔧 [utils/](src/utils/)
Utility scripts:
- **examples/** - HEIC conversion, batch renaming tools

### 🧪 [simulation/](src/simulation/)
Statistical simulations:
- **examples/** - Ensemble smoothing experiments

## 🚀 Quick Start

```bash
# Install system dependencies
# Ubuntu/Debian:
sudo apt-get install ffmpeg

# macOS:
brew install ffmpeg

# Install package with dependencies
pip install -e .

# Download model (optional - only needed for enhancement)
bash src/video_ml/download_models.sh

# Run processing (configure in config.toml)
python -m video_ml.examples.main

# Or import core classes directly
python -c "from video_ml.core import ImageEnhancer, VideoPipeline; print('Loaded successfully')"
```

## ⚙️ Configuration

Edit `src/video_ml/examples/config.toml` to customize processing:

```toml
# Device configuration
[device]
device = "auto"  # Options: "cuda", "cpu", or "auto" (auto-detect GPU)

# Video enhancement configuration
[video_processing]
input_video = "src/video_ml/examples/test_inputs/test_video.mp4"
output_video = "src/video_ml/examples/test_outputs/enhanced_video.mp4"
weights_path = "model_weights/RealESRGAN_x4plus.pth"
preserve_audio = true

# Image enhancement configuration
[image_enhancer]
input_dir = "src/video_ml/examples/test_inputs"
output_dir = "src/video_ml/examples/test_outputs"
weights_path = "model_weights/RealESRGAN_x4plus.pth"
batch_size = 1
```

## 📦 Dependencies

Core packages:
- **PyTorch** - Deep learning framework
- **OpenCV** - Computer vision
- **Pandas/Polars** - Data analysis
- **Pillow** - Image processing (including HEIF support)
- **ffmpeg** - Video encoding (system dependency)

See `pyproject.toml` for complete list.

### Development dependencies
```bash
pip install -e .[dev]  # Includes pytest, black, ruff, mypy
```

## 🎯 GPU Support

For NVIDIA GPU acceleration, install CUDA-enabled PyTorch:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```
