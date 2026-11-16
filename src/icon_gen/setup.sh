#!/bin/bash
# Fetch the stable-diffusion.cpp CPU binary and the model weights icon_gen uses.
# Everything lands in gitignored paths: tools/sd/ and model_weights/flux2/.
# Re-running skips files that already exist.
set -euo pipefail
cd "$(dirname "$0")/../.."

# Pinned to a release a couple of weeks old rather than whatever is latest.
SD_RELEASE="master-920-2f88688"
if [ ! -x tools/sd/sd-cli ]; then
    mkdir -p tools/sd
    gh release download "$SD_RELEASE" -R leejet/stable-diffusion.cpp \
        -p '*Linux-Ubuntu-24.04-x86_64.zip' -D tools/sd --clobber
    (cd tools/sd && unzip -o -q ./*.zip && rm ./*.zip)
fi

fetch() {  # fetch <dest> <url>
    [ -s "$1" ] && return 0
    mkdir -p "$(dirname "$1")"
    echo "Downloading $1"
    curl -fL --retry 3 -o "$1.part" "$2" && mv "$1.part" "$1"
}

HF=https://huggingface.co
# FLUX.2 [klein] 4B — Apache 2.0, the model the Cloudflare backend runs. The distilled
# 4-step model, not "klein base". Its text encoder is Qwen3 4B (Apache 2.0); its VAE is
# FLUX.2's own, here from ComfyUI's ungated repackage. Pinned by hash: none of these
# hosts versions a file under its name.
fetch model_weights/flux2/flux-2-klein-4b-Q4_0.gguf "$HF/leejet/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_0.gguf"
fetch model_weights/flux2/Qwen3-4B-Q4_K_M.gguf "$HF/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
fetch model_weights/flux2/flux2-vae.safetensors "$HF/Comfy-Org/Flux-2-Klein-4B/resolve/main/split_files/vae/flux2-vae.safetensors"
fetch model_weights/flux2/taef2.safetensors "$HF/madebyollin/taef2/resolve/main/taef2.safetensors"
sha256sum -c - <<'SUMS'
d1023499ef3f2f82ff7c50e6778495195c1b6cc34835741778868428111f9ff4  model_weights/flux2/flux-2-klein-4b-Q4_0.gguf
f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a  model_weights/flux2/Qwen3-4B-Q4_K_M.gguf
868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3  model_weights/flux2/flux2-vae.safetensors
701d31c0ecbef3b609fe236e2e3a65ffb17f3a94237acdd771e8ea3194df557a  model_weights/flux2/taef2.safetensors
SUMS
echo "icon_gen setup complete"
