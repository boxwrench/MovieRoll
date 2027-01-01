#!/usr/bin/env bash
# MovieRoll distilled INT8 text-to-video on Strix Halo (gfx1151). See docs/AMD_STRIX_HALO.md.
# PRESET=quality, balanced or fast picks the steps and the attention.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."

if [[ $# -lt 1 ]]; then
    echo "Usage: [FRAMES=129] $0 'prompt' | events.json | prompts.csv [generate_movieroll.py options]" >&2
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
# A CSV with the columns index, seed and prompt renders every row in one process, which loads the models once.
if [[ $1 == *.csv ]]; then prompt=(--prompt-csv "$1"); fi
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
export MOVIEROLL_REQUIRE_GFX=gfx1151  # MovieRoll stops at startup on any other GPU.

mkdir -p outputs
exec 9>"outputs/.lock-strix"
flock -n 9 || { echo "Another MovieRoll render is using this GPU." >&2; exit 1; }

# expandable_segments gave NaN latents and black video on gfx1201. This must be set before torch starts.
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_HIP_ALLOC_CONF
export PYTORCH_ALLOC_CONF=expandable_segments:False

# PRESET=quality: 5 steps, full attention, full decoder. balanced: 3 steps, half of the attention exact. fast: 3 steps, 30%.
# Variables that are already set win over the preset.
model=${MODEL:-ckpts/movieroll/distilled/t2v-int8}
case ${PRESET:-} in
    "") ;;
    quality) keep=0 steps= tiny_default=0 ;;
    balanced) keep=0.5 steps="1000 600 200" tiny_default=1 ;;
    fast) keep=0.3 steps="1000 600 200" tiny_default=1 ;;
    *) echo "PRESET must be quality, balanced or fast, not '$PRESET'." >&2; exit 2 ;;
esac
if [[ -n ${PRESET:-} ]]; then
    kernels=$(realpath -m "${STRIX_ATTENTION:-../strix-attention}")
    if [[ -f $kernels/strix_attention/sparse.co && -f $kernels/strix_attention/attention.co ]]; then
        export PYTHONPATH=$kernels${PYTHONPATH:+:$PYTHONPATH}
        export MOVIEROLL_ROCM_ATTENTION=${MOVIEROLL_ROCM_ATTENTION:-external}
        export MOVIEROLL_ATTENTION_MODULE=${MOVIEROLL_ATTENTION_MODULE:-strix_attention}
    elif [[ $keep != 0 ]]; then
        echo "PRESET=$PRESET needs the strix-attention kernels, built, in $kernels. Set STRIX_ATTENTION to their folder. See docs/AMD_STRIX_HALO.md." >&2
        exit 1
    fi
    export MOVIEROLL_SPARSE_TAU=${MOVIEROLL_SPARSE_TAU:-0} MOVIEROLL_ATTENTION_KEEP=${MOVIEROLL_ATTENTION_KEEP:-$keep}
    TINY=${TINY:-$tiny_default}
    if [[ -n $steps && -z ${MODEL:-} ]]; then
        # The step count is part of the checkpoint's config, so link the weights next to an edited copy.
        mkdir -p outputs/.model-3step
        ln -sfn "$(realpath "$model/model.safetensors")" outputs/.model-3step/model.safetensors
        python3 -c 'import json, sys
c = json.load(open(sys.argv[1]))
c["denoising_step_list"] = [int(s) for s in sys.argv[3].split()]
c["window_size"] = len(c["denoising_step_list"])
json.dump(c, open(sys.argv[2], "w"), indent=2)' "$model/config.json" outputs/.model-3step/config.json "$steps"
        model=outputs/.model-3step
    fi
fi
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
    --model "$model" --sp-size 1 --attention-backend sdpa \
    --vram-mode "${VRAM_MODE:-24gb}" --vae-precision fp16 --vae-conv-mode "${VAE_CONV:-fp16}" --trim-tail "${TRIM_TAIL:-true}" "${tiny[@]}" \
    --video-length "${FRAMES:-129}" --output-dir "$output" "${prompt[@]}" "$@"
