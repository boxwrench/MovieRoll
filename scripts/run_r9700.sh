#!/usr/bin/env bash
# MovieRoll distilled INT8 text-to-video on a Radeon AI PRO R9700. See docs/AMD_R9700.md.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."

if [[ $# -lt 1 ]]; then
    echo "Usage: [FRAMES=129] [GPU=0000:06:00.0] $0 'prompt' | prompts.json [generate_movieroll.py options]" >&2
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

# Pick an R9700 (PCI ID 1002:7551), preferring one without a monitor. GPU=<PCI address> overrides this.
has_display() { grep -qsx connected "$1"/drm/card*/card*-*/status; }
device=
if [[ -n ${GPU:-} ]]; then
    device=/sys/bus/pci/devices/$GPU
else
    for d in /sys/bus/pci/drivers/amdgpu/0000:*; do
        [[ $(cat "$d/device" 2>/dev/null) == 0x7551 ]] || continue
        [[ -z $device ]] && device=$d
        has_display "$d" || { device=$d; break; }
    done
fi
if [[ -z $device || ! -s $device/unique_id ]]; then
    echo "No Radeon AI PRO R9700 found. Set GPU to its PCI address, for example GPU=0000:03:00.0." >&2
    exit 1
fi
if has_display "$device"; then
    echo "Warning: this card also drives a monitor. The desktop may stutter or run out of VRAM." >&2
fi
ROCR_VISIBLE_DEVICES=GPU-$(cat "$device/unique_id")
export ROCR_VISIBLE_DEVICES

mkdir -p outputs
exec 9>"outputs/.lock-$(basename "$device")"
flock -n 9 || { echo "Another MovieRoll render is using this card." >&2; exit 1; }

# expandable_segments gave NaN latents and black video on gfx1201. This must be set before torch starts.
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_HIP_ALLOC_CONF
export PYTORCH_ALLOC_CONF=expandable_segments:False
export MOVIEROLL_ROCM_ATTENTION=${MOVIEROLL_ROCM_ATTENTION:-int8}
export MOVIEROLL_ROCM_LINEAR=${MOVIEROLL_ROCM_LINEAR:-merged}
export MOVIEROLL_SPARSE_TAU=${MOVIEROLL_SPARSE_TAU:-0.5}

# The tiny decoder is a separate download. See docs/AMD_R9700.md. TINY=0 keeps the full decoder.
tiny=()
tiny_file=ckpts/tiny-decoder/taehv1_5_super.safetensors
if [[ ${TINY:-1} == 1 ]]; then
    if [[ -f $tiny_file ]]; then tiny=(--tiny-decoder "$tiny_file"); else echo "No $tiny_file, using the full decoder." >&2; fi
fi

output=outputs/$(date +%Y%m%d-%H%M%S)
echo "Card: $(basename "$device")  Output: $output"
exec "${PYTHON:-.venv-rocm/bin/python}" generate_movieroll.py \
    --model "${MODEL:-ckpts/movieroll/distilled/t2v-int8}" --sp-size 1 --attention-backend sdpa \
    --vram-mode 24gb --vae-precision fp16 --vae-conv-mode "${VAE_CONV:-fp16}" --trim-tail "${TRIM_TAIL:-true}" "${tiny[@]}" \
    --video-length "${FRAMES:-129}" --output-dir "$output" "${prompt[@]}" "$@"
