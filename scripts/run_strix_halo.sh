#!/usr/bin/env bash
# MovieRoll distilled INT8 text-to-video on Strix Halo (gfx1151). See docs/AMD_STRIX_HALO.md.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."

if [[ $# -lt 1 ]]; then
    echo "Usage: [FRAMES=129] $0 'prompt' | prompts.json [generate_movieroll.py options]" >&2
    exit 2
fi
prompt=(--prompt "$1")
if [[ $1 == *.json ]]; then
    # A JSON list of prompts, one per event, in order. The video is split evenly between them.
    mapfile -d '' -t events < <(python3 -c 'import json, sys
for p in json.load(open(sys.argv[1])): sys.stdout.write(p + "\0")' "$1")
    ((${#events[@]})) || { echo "No prompts in $1" >&2; exit 2; }
    if ((${#events[@]} > 1)); then prompt=(--prompt-list "${events[@]}"); else prompt=(--prompt "${events[0]}"); fi
fi
shift

# Strix Halo's built-in GPU has no unique ID, so pick it by its position among the ROCm GPUs.
index=0 device=
for node in $(ls -d /sys/class/kfd/kfd/topology/nodes/* | sort -V); do
    read -r simds < <(awk '$1 == "simd_count" {print $2}' "$node/properties")
    ((simds)) || continue
    if grep -qx 'gfx_target_version 110501' "$node/properties"; then device=$index; break; fi
    index=$((index + 1))
done
[[ -n $device ]] || { echo "No Strix Halo GPU (gfx1151) found." >&2; exit 1; }
export ROCR_VISIBLE_DEVICES=$device
python=${PYTHON:-.venv-rocm/bin/python}
"$python" -c 'import sys, torch
p = torch.cuda.get_device_properties(0)
print(f"{p.name} {p.gcnArchName}")
sys.exit(p.gcnArchName.split(":")[0] != "gfx1151")' || { echo "ROCm did not select the Strix Halo GPU." >&2; exit 1; }

mkdir -p outputs
exec 9>"outputs/.lock-strix"
flock -n 9 || { echo "Another MovieRoll render is using this GPU." >&2; exit 1; }

# expandable_segments gave NaN latents and black video on gfx1201. This must be set before torch starts.
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_HIP_ALLOC_CONF
export PYTORCH_ALLOC_CONF=expandable_segments:False
export MOVIEROLL_ROCM_ATTENTION=${MOVIEROLL_ROCM_ATTENTION:-int8}
export MOVIEROLL_ROCM_LINEAR=${MOVIEROLL_ROCM_LINEAR:-merged}
export MOVIEROLL_SPARSE_TAU=${MOVIEROLL_SPARSE_TAU:-0.5}
export MOVIEROLL_SPARSE_MIN_TOKENS=${MOVIEROLL_SPARSE_MIN_TOKENS:-16000}

# The tiny decoder is a separate download. See docs/AMD_R9700.md. TINY=0 keeps the full decoder.
tiny=()
tiny_file=ckpts/tiny-decoder/taehv1_5_super.safetensors
if [[ ${TINY:-1} == 1 ]]; then
    if [[ -f $tiny_file ]]; then tiny=(--tiny-decoder "$tiny_file"); else echo "No $tiny_file, using the full decoder." >&2; fi
fi

output=outputs/$(date +%Y%m%d-%H%M%S)
echo "Output: $output"
exec "$python" generate_movieroll.py \
    --model "${MODEL:-ckpts/movieroll/distilled/t2v-int8}" --sp-size 1 --attention-backend sdpa \
    --vram-mode "${VRAM_MODE:-24gb}" --vae-precision fp16 --vae-conv-mode "${VAE_CONV:-fp16}" --trim-tail "${TRIM_TAIL:-true}" "${tiny[@]}" \
    --video-length "${FRAMES:-129}" --output-dir "$output" "${prompt[@]}" "$@"
