# Licensed under the TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE
#
# Unless and only to the extent required by applicable law, the Tencent Hunyuan works and any
# output and results therefrom are provided "AS IS" without any express or implied warranties of
# any kind including any warranties of title, merchantability, noninfringement, course of dealing,
# usage of trade, or fitness for a particular purpose. You are solely responsible for determining the
# appropriateness of using, reproducing, modifying, performing, displaying or distributing any of
# the Tencent Hunyuan works or outputs and assume any and all risks associated with your or a
# third party's use or distribution of any of the Tencent Hunyuan works or outputs and your exercise
# of rights and permissions under this agreement.
# See the License for the specific language governing permissions and limitations under the License.
#
# Modified in December 2026 by boxwrench to add AMD ROCm support. Not an official Tencent release.

"""Single-sample distilled inference with pre-RoPE history and a packed text prefix."""

import os
from functools import cache

import torch
from torch import nn

from movieroll.commons.constants import DISTILLED_54_SPEC, DISTILLED_TOKENS_PER_FRAME
from movieroll.commons.kernels import supports_inference_kernels
from movieroll.commons.parallel_states import get_sequence_parallel_state

from . import attention_backends as _backends
from .attention_backends import _quantized_attention, _uses_hnd_layout


@cache
def _rocm_int8_attention():
    """Return comfy-kitchen's INT8 attention for int8, MOVIEROLL_ATTENTION_MODULE's for external, or None for SDPA."""
    name = os.getenv("MOVIEROLL_ROCM_ATTENTION", "sdpa")
    if name not in ("int8", "sdpa", "external"):
        raise ValueError(f"MOVIEROLL_ROCM_ATTENTION must be int8, sdpa or external, got {name!r}")
    if name == "sdpa" or not torch.version.hip:
        return None
    if name == "external":
        # A separately installed module with attention(query, key, value) on (batch, heads, tokens, width) tensors.
        # It may also take keep, the share of keys to compute exactly, exact_tail, the text keys at the end that must
        # stay exact, and phase, a label for its log.
        import importlib
        return importlib.import_module(os.environ["MOVIEROLL_ATTENTION_MODULE"]).attention
    import comfy_kitchen

    if not comfy_kitchen.int8_attention_is_available():
        raise RuntimeError("comfy-kitchen INT8 attention is unavailable; use MOVIEROLL_ROCM_ATTENTION=sdpa")
    return comfy_kitchen.int8_attention


@cache
def _rocm_int8_linear():
    """Return comfy-kitchen's INT8 linear when MOVIEROLL_ROCM_LINEAR is kitchen or merged, or None for Triton's."""
    name = os.getenv("MOVIEROLL_ROCM_LINEAR", "triton")
    if name not in ("merged", "kitchen", "triton"):
        raise ValueError(f"MOVIEROLL_ROCM_LINEAR must be merged, kitchen or triton, got {name!r}")
    if name == "triton" or not torch.version.hip:
        return None
    import comfy_kitchen

    if "int8_linear" not in comfy_kitchen.list_backends()["hip"]["capabilities"]:
        raise RuntimeError("comfy-kitchen INT8 linear is unavailable; use MOVIEROLL_ROCM_LINEAR=triton")
    return comfy_kitchen.int8_linear


@cache
def _merged_inputs():
    """The kernels that merge a projection's input steps with its quantization, for MOVIEROLL_ROCM_LINEAR=merged."""
    if os.getenv("MOVIEROLL_ROCM_LINEAR") != "merged" or _rocm_int8_linear() is None:
        return None
    from .triton_kernels import rocm_fused

    if not rocm_fused.available():
        raise RuntimeError("The merged INT8 kernels do not fit this comfy-kitchen; use MOVIEROLL_ROCM_LINEAR=kitchen")
    return rocm_fused


def _kitchen_linear(layer, x, act=None):
    merged = _merged_inputs()
    if merged is not None and act in (None, "gelu_tanh") and x.dtype == torch.bfloat16 and merged.supports(
            x.size(1), layer):
        return merged.linear(layer, *merged.quantize(x, layer, gelu=act is not None))
    if merged is not None:
        merged.strix_linear.unpack(layer)
    with torch.autocast("cuda", enabled=False):
        return _rocm_int8_linear()(x, layer.weight, layer.weight_scale[:, None], layer.bias, torch.bfloat16,
                                   input_act=act)


def _gate_add_(update, gate, skip):
    """skip + update * gate, reusing update. Temporary copies made this step about 18x slower inside a rollout."""
    with torch.autocast("cuda", enabled=False):
        update.view(1, gate.size(1), -1, update.size(-1)).mul_(gate.unsqueeze(2))
        return update.add_(skip)


def _gated_linear(layer, x, gate, skip, act=None):
    """skip + layer(x) * gate."""
    merged = _merged_inputs()
    if (merged is not None and os.getenv("MOVIEROLL_MERGED_GATE", "1") != "0" and x.dtype == skip.dtype == torch.bfloat16
            and x.size(0) == 1 and skip.size(1) % gate.size(1) == 0 and merged.strix_linear.supports(x.size(1), layer)):
        return merged.strix_linear.linear(layer, *merged.quantize(x, layer, gelu=act is not None), gate=gate, skip=skip)
    return _gate_add_(_kitchen_linear(layer, x, act), gate, skip)


@cache
def _rocm_sparse_tau():
    """Routing threshold of the optional sparse attention. 0 disables it. Higher is faster and less accurate."""
    tau = float(os.getenv("MOVIEROLL_SPARSE_TAU", "0"))
    if tau < 0:
        raise ValueError("MOVIEROLL_SPARSE_TAU must be 0 or greater")
    return tau if torch.version.hip else 0.0


@cache
def _rocm_sparse_min_tokens():
    """Image queries shorter than this stay dense. The routing costs more than it saves on them."""
    return int(os.getenv("MOVIEROLL_SPARSE_MIN_TOKENS", "8000"))


@cache
def _rocm_sparse_topk():
    """Share of key blocks each query block keeps, instead of the threshold. 0 uses MOVIEROLL_SPARSE_TAU."""
    ratio = float(os.getenv("MOVIEROLL_SPARSE_TOPK", "0"))
    if not 0 <= ratio <= 1:
        raise ValueError("MOVIEROLL_SPARSE_TOPK must be between 0 and 1")
    return ratio


# Percent of the keys to compute exactly in each layer, from errors measured in two clips. Mean 27.5.
_KEEP_PERCENT = (
    50, 35, 25, 25, 20, 30, 15, 20, 20, 15, 20, 20, 15, 20, 20, 20, 20, 20,
    20, 20, 20, 25, 30, 30, 30, 30, 40, 40, 40, 40, 40, 40, 40, 35, 35, 40,
    45, 40, 35, 35, 35, 35, 30, 20, 20, 20, 30, 25, 20, 20, 20, 15, 20, 15,
)


@cache
def _keep(layer, history=False):
    """Share of keys an external attention module computes exactly, 0 for dense.

    MOVIEROLL_ATTENTION_KEEP covers noisy image queries, as one share or "auto" for a share per layer.
    MOVIEROLL_HISTORY_KEEP covers clean chunks when they enter the history. Rebuilds stay dense."""
    if os.getenv("MOVIEROLL_ROCM_ATTENTION") != "external":
        return 0
    name = "MOVIEROLL_HISTORY_KEEP" if history else "MOVIEROLL_ATTENTION_KEEP"
    if os.getenv(name) == "auto":
        return _KEEP_PERCENT[layer] / 100 if layer is not None and layer < len(_KEEP_PERCENT) else 0.5
    keep = float(os.getenv(name, "0"))
    if not 0 <= keep <= 1:
        raise ValueError(f"{name} must be auto or between 0 and 1")
    return keep if keep < 1 else 0


def _sparse_attention(query, key, value, text_valid, tau):
    """Sol-Attn over 64-token blocks. Text keys are always attended exactly."""
    import comfy_kitchen

    tokens, keys = query.size(1), key.size(1)
    if text_valid and keys > tokens:
        # The exact blocks must be one range, so move the text in front of the history and the window.
        key, value = (torch.cat((x[:, -text_valid:], x[:, :-text_valid]), 1) for x in (key, value))
        sink = [0, -(-text_valid // 64)]
    else:
        sink = [(tokens - text_valid) // 64, -(-keys // 64)]
    with torch.autocast("cuda", enabled=False):
        return comfy_kitchen.sol_attn(query.contiguous(), key.contiguous(), value.contiguous(), tau=tau,
                                      topk_ratio=_rocm_sparse_topk(),
                                      sink_blocks=sink, q_offset=keys - tokens)


@cache
def _external_takes(name):
    import inspect
    return os.getenv("MOVIEROLL_ROCM_ATTENTION") == "external" and name in inspect.signature(_rocm_int8_attention()).parameters


def _attention(query, key, value, sparse_text=None, keep=0, phase="text", **kwargs):
    """Use INT8 attention for long image queries on ROCm. Short text queries stay dense."""
    if query.size(1) >= 512 and _backends._attention_backend == "sdpa":
        tau = _rocm_sparse_tau()
        # Clean history is written with dense attention, which leaves sparse_text unset. Short windows gain nothing.
        if tau and sparse_text and query.size(1) >= _rocm_sparse_min_tokens():
            return _sparse_attention(query, key, value, sparse_text, tau)
        int8_attention = _rocm_int8_attention()
        if int8_attention is not None:
            options = {"phase": phase} if _external_takes("phase") else {}
            if keep:
                options |= {"keep": keep, "exact_tail": sparse_text or 0}
            with torch.autocast("cuda", enabled=False):
                return int8_attention(*(x.transpose(1, 2) for x in (query, key, value)), **options).transpose(1, 2)
    return _backends._attention(query, key, value, **kwargs)


def _causal_attention(query, key, value, chunks):
    """Each chunk attends to the history up to its own end."""
    parts, start = [], 0
    for size in chunks:
        end = start + size
        parts.append(_attention(query[:, start:end], key[:, :end], value[:, :end], phase="rebuild"))
        start = end
    return parts[0] if len(parts) == 1 else torch.cat(parts, 1)


def supports_packed_inference(device):
    if torch.version.hip:
        from .triton_kernels.fused_int8 import supports_rdna4_int8
        return supports_rdna4_int8(device)
    return supports_inference_kernels(device)


@cache
def _packed_kernels():
    # Training and CPU inference never import the optional projection kernels.
    from .triton_kernels import fused_int8, fused_streaming

    return fused_int8, fused_streaming


def prepare_packed_context(model, img, vec, txt, vec_txt, mask):
    """Prepare the modulation inputs and synchronize the text length once per window."""
    if model.training or torch.is_grad_enabled() or get_sequence_parallel_state():
        return None
    if not img.is_cuda or img.size(0) != 1 or img.dtype != torch.bfloat16:
        return None
    if (model.hidden_size, model.heads_num) != DISTILLED_54_SPEC[:2]:
        return None
    if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return None
    if img.size(1) != vec.size(1) * DISTILLED_TOKENS_PER_FRAME or not supports_packed_inference(img.device):
        return None

    valid = 0
    if txt is not None:
        if vec_txt is None or vec_txt.size(1) != 1 or mask is None:
            return None
        valid = mask.sum(dtype=torch.int32).item()
        if not 0 < valid <= txt.size(1):
            return None
    if model.adaln_basis is None:
        vec = nn.functional.silu(vec)
        vec_txt = nn.functional.silu(vec_txt) if txt is not None else None
    for index, block in enumerate(model.double_blocks):
        block._layer_index = index
    return vec, vec_txt, valid


def _project_linear(layer, norm, x, shift, scale):
    int8, kernels = _packed_kernels()
    if isinstance(layer, int8.INT8Linear):
        if x.size(1) >= 512 and _rocm_int8_linear() is not None:
            merged = _merged_inputs()
            if merged is not None and merged.supports(x.size(1), layer):
                codes = merged.norm_affine_quantize(norm, x, shift, scale, layer)
                if codes is not None:
                    return merged.linear(layer, *codes)
            return _kitchen_linear(layer, kernels.affine(norm, x, shift, scale))
        return layer.forward_quantized(*kernels.affine_quantize(norm, x, shift, scale), x.shape[:-1])
    return layer(kernels.affine(norm, x, shift, scale))


def _finish_stream(x, output, params, proj, norm, mlp):
    int8, kernels = _packed_kernels()
    output = output.flatten(2).contiguous()
    kitchen = x.size(1) >= 512 and _rocm_int8_linear() is not None
    if isinstance(proj, int8.INT8Linear) and kitchen:
        skip = _gated_linear(proj, output, params[2], x)
    elif isinstance(proj, int8.INT8Linear):
        skip = proj.forward_quantized(*int8.quantize_rowwise(output.flatten(0, 1)), x.shape[:-1],
                                      gated_residual=(params[2], x))
    else:
        skip = kernels.add(proj(output), params[2], x)
    if (isinstance(mlp.fc1, int8.INT8Linear) and isinstance(mlp.fc2, int8.INT8Linear)
            and isinstance(mlp.act, nn.GELU) and mlp.act.approximate == "tanh"):
        hidden = _project_linear(mlp.fc1, norm, skip, params[3], params[4])
        if kitchen:
            return _gated_linear(mlp.fc2, hidden, params[5], skip, "gelu_tanh")
        return mlp.fc2.forward_quantized(*int8.gelu_quantize(hidden), skip.shape[:-1],
                                         gated_residual=(params[5], skip))
    update = mlp(kernels.affine(norm, skip, params[3], params[4]))
    return kernels.add(update, params[5], skip)


def forward_packed_block(block, img, txt, context, freqs_q, freqs_k, cache, cache_only, last, sparge=None,
                         rebuild_chunks=None):
    """Single-sample path. Keep pre-RoPE history and pack only valid text into attention.

    rebuild_chunks holds the token count of each chunk in a history rebuild, where a chunk sees itself and earlier ones."""
    _, kernels = _packed_kernels()
    vec, vec_txt, valid = context
    layer = getattr(block, "_layer_index", None)
    if txt is not None and torch.version.hip and txt.size(1) > max(512, valid):
        # Padded rows never reach attention. 512 rows keep the same kernels, so the output is unchanged.
        txt = txt[:, :max(512, valid)].contiguous()
    image = block.img_mod.linear(vec).chunk(6, dim=-1)
    pixels = _project_linear(block.img_attn_qkv, block.img_norm1, img, *image[:2])
    # Sparse attention is for image queries only, so text then gets its own dense call.
    merge_text = not _quantized_attention() and (cache_only or not _keep(layer))
    q, k, v, saved = kernels.qkpack(
        pixels, block.img_attn_q_norm, block.img_attn_k_norm, freqs_q, freqs_k, cache, cache_only, valid,
        merge_extra=merge_text, hnd=sparge is not None and _uses_hnd_layout(),
    )
    del pixels
    if cache_only:
        # No subsequent block or prediction consumes the final hidden state.
        if not last or any(
            not getattr(hook, "_movieroll_offload_hook", False) for hook in block._forward_hooks.values()
        ):
            output = _causal_attention(q, k, v, rebuild_chunks) if rebuild_chunks else (
                _attention(q, k, v, keep=_keep(layer, history=True), phase="history"))
            img = _finish_stream(img, output, image, block.img_attn_proj, block.img_norm2, block.img_mlp)
        return img, None, saved

    text = block.txt_mod.linear(vec_txt).chunk(6, dim=-1)
    tokens = _project_linear(block.txt_attn_qkv, block.txt_norm1, txt, *text[:2])
    tq, tk, tv = tokens.unflatten(-1, (3, block.heads_num, -1)).unbind(2)
    tq = block.txt_attn_q_norm(tq)[:, :valid]
    k[:, -valid:].copy_(block.txt_attn_k_norm(tk)[:, :valid])
    v[:, -valid:].copy_(tv[:, :valid])
    past = k.size(1) - img.size(1) - valid
    # Text sees only the current window, and always runs dense under quantized backends.
    if past or not merge_text:
        output = _attention(q[:, :img.size(1)], k, v, sparse_text=valid, keep=_keep(layer), phase="denoise",
                            text_valid=valid, sparge=sparge)
        txt_out = _attention(tq, k[:, past:], v[:, past:], text_query=True)
    else:
        q[:, img.size(1):].copy_(tq)
        output = _attention(q, k, v, sparse_text=valid, phase="denoise")
        txt_out = output[:, img.size(1):]
    txt_out = nn.functional.pad(txt_out, (0, 0, 0, 0, 0, txt.size(1) - valid))
    del q, k, v
    img = _finish_stream(img, output[:, :img.size(1)], image, block.img_attn_proj, block.img_norm2, block.img_mlp)
    txt = _finish_stream(txt, txt_out, text, block.txt_attn_proj, block.txt_norm2, block.txt_mlp)
    return img, txt
