"""Parameter-efficient continued-pretraining (PE-CoPT) adapters on a frozen upstream.

A PE-CoPT checkpoint from Model-Training-Pipeline holds the base encoder's weights unchanged
(they load with plain from_pretrained) plus small adapter branches next to them:

    <ckpt>/model.safetensors, config.json, ...   the backbone, bit-identical to the base
    <ckpt>/gc_lora.safetensors                    the adapters
    <ckpt>/pecopt.json                            what they are (method, rank, ..., sha256)

Loading only the backbone would benchmark the base model, so the loader calls
attach_adapters() after from_pretrained: it rebuilds the branches from pecopt.json, checks
it knows the format, the patch and the transformers version they were trained with, checks
the file's sha256 and that exactly the expected tensors are there, then loads them.

GC-LoRA (gated convolutional LoRA, arXiv 2606.10464) is vendored from the pipeline's
src/pipeline/pecopt/gc_lora.py and must compute exactly what it computes: a parallel branch
on the input z (B, T, D) of each attention output projection,

    out = W_o z + b + (alpha / r) * B (h + Dropout(PW2(SiLU(Norm(DW_k(GLU(PW1(h))))))))
    h = A z,

with padded frames zeroed before the convolutions, the norm's statistics over valid frames
only (fp32), and the output zeroed at padded frames. A record with "conv": false (the
LoRA-Output control) has no convolution: out = W_o z + b + (alpha / r) * B A z.

A record with "stem": true also has plain LoRA on every conv of the CNN feature encoder
(the official recipes' conv-stem LoRA): each conv runs with W + (alpha / r) * (B A).view(W.shape).
Records without "stem" have none.

The branch attaches per encoder class, as the pipeline attaches it. WavLM (patch
WAVLM_PATCH_ID): a copy of WavLMAttention's self-attention with the out-projection taken out
of F.multi_head_attention_forward. wav2vec 2.0 / XLS-R (encoder_class "Wav2Vec2Model", patch
WAV2VEC2_PATCH_ID; vendored from src/pipeline/pecopt/gc_lora_wav2vec2.py): Wav2Vec2Attention
calls out_proj as a module, so a forward hook on out_proj adds the branch, and a pre-hook on
the encoder keeps the 2-D frame mask the branch needs.

Residual adapters ("method": "residual_adapter", residual_adapter.safetensors; vendored from
the pipeline's pecopt/residual_adapter.py) add h' = h + W_up(GELU(W_down(LN(h)))) to every
layer's output, attention output or feed-forward output (the record's "placement"); with
"cnn": true there is one more on the CNN feature encoder's output. On a wav2vec 2.0 / XLS-R
encoder (patch WAV2VEC2_RESIDUAL_ADAPTER_PATCH_ID) they are after_layer only, without a CNN one.

LoRA ("method": "lora", lora.safetensors; vendored from the pipeline's pecopt/lora.py) adds
(alpha / r) * B A to the weight of each recorded attention projection ("target_modules").
On a wav2vec 2.0 / XLS-R encoder (patch WAV2VEC2_LORA_PATCH_ID) Wav2Vec2Attention calls its
projections as modules, so each recorded projection's own forward is replaced by
F.linear(x, W + (alpha / r) * B A, b); no attention patch is needed.
"""

import functools
import hashlib
import json
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PECOPT_FILE = "pecopt.json"
ADAPTER_ATTR = "gc_lora"
# The formats and patches this loader knows. Anything else is refused, not guessed at.
KNOWN_FORMATS = {1}
WAVLM_PATCH_ID = "wavlm-mha-identity-out-proj-v1"
WAVLM_STEM_PATCH_ID = "wavlm-cnn-conv-weight-lora-v1"
WAV2VEC2_PATCH_ID = "wav2vec2-out-proj-forward-hook-v1"
WAV2VEC2_STEM_PATCH_ID = "wav2vec2-cnn-conv-weight-lora-v1"
RESIDUAL_ADAPTER_PATCH_ID = "wavlm-residual-adapter-forward-v1"
WAV2VEC2_RESIDUAL_ADAPTER_PATCH_ID = "wav2vec2-residual-adapter-forward-v1"
LORA_PATCH_ID = "wavlm-mha-lora-proj-weights-v1"
WAV2VEC2_LORA_PATCH_ID = "wav2vec2-attention-lora-linear-v1"
# method -> the patch it was trained with (WavLMModel)
KNOWN_PATCHES = {
    "gc_lora": WAVLM_PATCH_ID,
    "residual_adapter": RESIDUAL_ADAPTER_PATCH_ID,
    "lora": LORA_PATCH_ID,
}
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj")


def is_pecopt_checkpoint(path) -> bool:
    return (Path(path) / PECOPT_FILE).is_file()


def read_record(path) -> dict:
    return json.loads((Path(path) / PECOPT_FILE).read_text())


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GCLoRAModule(nn.Module):
    """The GC-LoRA branch for one D -> D projection (same layer names and forward as the
    pipeline's, so its saved tensors load by name). forward(z, mask) -> (B, T, D)."""

    def __init__(self, in_dim, rank, alpha, kernel_size, dropout, norm, conv=True):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        if norm not in ("masked_gn", "ln"):
            raise ValueError(f"unknown GC-LoRA norm {norm!r}")
        self.rank, self.norm_kind, self.conv = rank, norm, conv
        self.scaling = alpha / rank
        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, in_dim, bias=False)
        nn.init.zeros_(self.lora_B.weight)  # every weight is overwritten by the checkpoint
        if not conv:
            return
        self.pointwise_conv1 = nn.Conv1d(rank, 2 * rank, kernel_size=1, bias=False)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(
            rank, rank, kernel_size, stride=1, padding=kernel_size // 2, groups=rank, bias=False
        )
        self.norm = nn.GroupNorm(1, rank) if norm == "masked_gn" else nn.LayerNorm(rank)
        self.act = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(rank, rank, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _masked_group_norm(self, h, valid):
        x = h.float()
        if valid is None:
            mean = x.mean(dim=(1, 2), keepdim=True)
            var = x.var(dim=(1, 2), unbiased=False, keepdim=True)
        else:
            m = valid[:, None, :].to(x.dtype)
            n = (m.sum(dim=(1, 2), keepdim=True) * x.shape[1]).clamp_min(1.0)
            mean = (x * m).sum(dim=(1, 2), keepdim=True) / n
            var = (((x - mean) * m) ** 2).sum(dim=(1, 2), keepdim=True) / n
        x = (x - mean) * torch.rsqrt(var + self.norm.eps)
        x = x * self.norm.weight.float()[None, :, None] + self.norm.bias.float()[None, :, None]
        return x.to(h.dtype)

    def forward(self, z, mask=None):
        valid = None if mask is None else mask.to(torch.bool)
        h = self.lora_A(z)
        if valid is not None:
            h = h * valid[..., None].to(h.dtype)
        if not self.conv:
            out = self.lora_B(h) * self.scaling
            return out if valid is None else out * valid[..., None].to(out.dtype)
        h = h.transpose(1, 2)
        residual = h
        c = self.depthwise_conv(self.glu(self.pointwise_conv1(h)))
        if self.norm_kind == "masked_gn":
            c = self._masked_group_norm(c, valid)
        else:
            c = self.norm(c.transpose(1, 2)).transpose(1, 2)
        c = self.dropout(self.pointwise_conv2(self.act(c)))
        out = self.lora_B((residual + c).transpose(1, 2)) * self.scaling
        if valid is not None:
            out = out * valid[..., None].to(out.dtype)
        return out


@functools.cache
def _identity(dim, device, dtype):
    return torch.eye(dim, device=device, dtype=dtype), torch.zeros(dim, device=device, dtype=dtype)


def _wavlm_self_attention_with_gc_lora(self, hidden_states, attention_mask, gated_position_bias):
    """WavLMAttention.torch_multi_head_self_attention (transformers 5.17.0) with the
    out-projection taken out of F.multi_head_attention_forward (it gets an identity), so
    the per-frame context z exists: returns out_proj(z) + gc_lora(z, frame mask)."""
    query = key = value = hidden_states.transpose(0, 1)
    key_padding_mask = attention_mask.ne(1) if attention_mask is not None else None
    eye, zero = _identity(self.embed_dim, self.out_proj.weight.device, self.out_proj.weight.dtype)
    context, attn_weights = F.multi_head_attention_forward(
        query,
        key,
        value,
        self.embed_dim,
        self.num_heads,
        torch.empty([0]),
        torch.cat((self.q_proj.bias, self.k_proj.bias, self.v_proj.bias)),
        None,
        None,
        False,
        self.dropout,
        eye,
        zero,
        self.training,
        key_padding_mask,
        need_weights=True,
        attn_mask=gated_position_bias,
        use_separate_proj_weight=True,
        q_proj_weight=self.q_proj.weight,
        k_proj_weight=self.k_proj.weight,
        v_proj_weight=self.v_proj.weight,
    )
    context = context.transpose(0, 1)
    valid = None if key_padding_mask is None else ~key_padding_mask
    attn_output = self.out_proj(context) + getattr(self, ADAPTER_ATTR)(context, valid)
    if attn_weights is not None:
        attn_weights = attn_weights[:, None].broadcast_to(
            attn_weights.shape[:1] + (self.num_heads,) + attn_weights.shape[1:]
        )
    return attn_output, attn_weights


class StemLoRAConv(nn.Module):
    """Plain LoRA on a frozen Conv1d's weight (the pipeline's StemLoRAConv, same names):
    the conv runs with W + scaling * (B A).view(W.shape)."""

    def __init__(self, conv, rank, alpha):
        super().__init__()
        out_dim, in_per_group, kernel = conv.weight.shape
        self.weight_shape = tuple(conv.weight.shape)
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(conv.weight.new_zeros(rank, in_per_group * kernel))
        self.lora_B = nn.Parameter(conv.weight.new_zeros(out_dim, rank))  # overwritten on load

    def delta(self):
        return (self.lora_B @ self.lora_A).view(self.weight_shape) * self.scaling


def _conv_with_stem_lora(self, hidden_states):
    return self._conv_forward(hidden_states, self.weight + getattr(self, ADAPTER_ATTR).delta(), self.bias)


class ResidualAdapter(nn.Module):
    """Same layer names and forward as the pipeline's, so its saved tensors load by name."""

    def __init__(self, hidden_size, bottleneck_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.down = nn.Linear(hidden_size, bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, hidden_size)

    def forward(self, h):
        return h + self.up(F.gelu(self.down(self.norm(h))))


# Overrides of a module's forward, not forward hooks: output_hidden_states is recorded by hooks
# on the layer modules, and the probes read those states, so they must include the adapter.
def _layer_forward(self, *args, **kwargs):
    hidden_states, position_bias = type(self).forward(self, *args, **kwargs)
    return self.residual_adapter(hidden_states), position_bias


def _attention_forward(self, *args, **kwargs):
    hidden_states, weights, position_bias = type(self).forward(self, *args, **kwargs)
    return self.residual_adapter(hidden_states), weights, position_bias


# wav2vec 2.0's layers (both layer norm styles) return a tensor, not a tuple
def _wav2vec2_layer_forward(self, *args, **kwargs):
    return self.residual_adapter(type(self).forward(self, *args, **kwargs))


def _ffn_forward(self, *args, **kwargs):
    return self.residual_adapter(type(self).forward(self, *args, **kwargs))


def _cnn_forward(self, *args, **kwargs):
    features = type(self).forward(self, *args, **kwargs)  # (B, channels, T)
    return self.residual_adapter(features.transpose(1, 2)).transpose(1, 2)


# placement -> (the module inside a layer that is overridden, the override)
PLACEMENTS = {
    "after_layer": (None, _layer_forward),
    "after_attention": ("attention", _attention_forward),
    "after_ffn": ("feed_forward", _ffn_forward),
}


def _attach_residual_adapters(model, ckpt_dir: Path, record: dict, layer_override=None) -> dict:
    """attach_adapters for "method": "residual_adapter" (record already checked).
    layer_override replaces the placement's forward override (wav2vec 2.0's layers)."""
    from safetensors.torch import load_file

    placement = record.get("placement")
    if placement not in PLACEMENTS or record.get("activation") != "gelu":
        raise ValueError(
            f"{PECOPT_FILE} records an unknown residual adapter: placement {placement!r}, "
            f"activation {record.get('activation')!r}"
        )
    path = ckpt_dir / record["adapter_file"]
    sha = file_sha256(path)
    if sha != record["sha256"]:
        raise ValueError(f"{path} is not the adapter file {PECOPT_FILE} records (sha256)")

    layers = len(model.encoder.layers)
    if layers != record.get("layers"):
        raise ValueError(f"{PECOPT_FILE} records {record.get('layers')} adapted layers, the backbone has {layers}")
    child, override = PLACEMENTS[placement]
    override = layer_override or override
    weight = next(model.parameters())
    for layer in model.encoder.layers:
        module = layer if child is None else getattr(layer, child)
        adapter = ResidualAdapter(model.config.hidden_size, record["bottleneck_dim"])
        module.residual_adapter = adapter.to(device=weight.device, dtype=weight.dtype)
        module.forward = types.MethodType(override, module)
    if record.get("cnn", False):
        cnn = model.feature_extractor
        adapter = ResidualAdapter(model.config.conv_dim[-1], record["bottleneck_dim"])
        cnn.residual_adapter = adapter.to(device=weight.device, dtype=weight.dtype)
        cnn.forward = types.MethodType(_cnn_forward, cnn)

    tensors = load_file(path)
    expected = {k for k in model.state_dict() if ".residual_adapter." in k}
    if tensors.keys() != expected:
        raise ValueError(
            f"{path} holds other adapters than this backbone: missing {sorted(expected - tensors.keys())[:3]}, "
            f"unexpected {sorted(tensors.keys() - expected)[:3]}"
        )
    model.load_state_dict(tensors, strict=False)
    # "lora_b_abs_max" is the record's name for the up-projections' largest weight
    up_max = max(p.abs().max().item() for n, p in model.named_parameters() if ".residual_adapter.up." in n)
    if up_max != record["lora_b_abs_max"]:  # tripwire: what is in the model is what was saved
        raise RuntimeError(f"adapters after loading {path} differ from the saved ones")
    return {
        **record,
        "upstream_loader": f"pecopt:{record['method']}:v{record['format_version']}",
        "adapter_sha256": sha,
    }


def _lora_weight(projection):
    if not hasattr(projection, "lora_A"):
        return projection.weight
    return projection.weight + (projection.lora_B @ projection.lora_A) * projection.lora_scaling


def _lora_linear_forward(self, x):
    """A projection's forward on a wav2vec 2.0 attention: the weight is W + (alpha / r) * B A."""
    return F.linear(x, _lora_weight(self), self.bias)


def _wavlm_self_attention_with_lora(self, hidden_states, attention_mask, gated_position_bias):
    """WavLMAttention.torch_multi_head_self_attention (transformers 5.17.0) with each adapted
    projection's weight replaced by W + (alpha / r) * B A."""
    query = key = value = hidden_states.transpose(0, 1)
    key_padding_mask = attention_mask.ne(1) if attention_mask is not None else None
    attn_output, attn_weights = F.multi_head_attention_forward(
        query,
        key,
        value,
        self.embed_dim,
        self.num_heads,
        torch.empty([0]),
        torch.cat((self.q_proj.bias, self.k_proj.bias, self.v_proj.bias)),
        None,
        None,
        False,
        self.dropout,
        _lora_weight(self.out_proj),
        self.out_proj.bias,
        self.training,
        key_padding_mask,
        need_weights=True,
        attn_mask=gated_position_bias,
        use_separate_proj_weight=True,
        q_proj_weight=_lora_weight(self.q_proj),
        k_proj_weight=_lora_weight(self.k_proj),
        v_proj_weight=_lora_weight(self.v_proj),
    )
    attn_output = attn_output.transpose(0, 1)
    if attn_weights is not None:
        attn_weights = attn_weights[:, None].broadcast_to(
            attn_weights.shape[:1] + (self.num_heads,) + attn_weights.shape[1:]
        )
    return attn_output, attn_weights


def _attach_lora(model, ckpt_dir: Path, record: dict, wav2vec2: bool = False) -> dict:
    """attach_adapters for "method": "lora" (record already checked); wav2vec2: a
    Wav2Vec2Model, whose attention needs no patch (its projections run as modules)."""
    from safetensors.torch import load_file
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Attention
    from transformers.models.wavlm.modeling_wavlm import WavLMAttention

    attention_class = Wav2Vec2Attention if wav2vec2 else WavLMAttention

    targets = record.get("target_modules") or []
    if not targets or any(name not in LORA_TARGETS for name in targets):
        raise ValueError(f"{PECOPT_FILE} records unknown LoRA target_modules {targets}")
    path = ckpt_dir / record["adapter_file"]
    sha = file_sha256(path)
    if sha != record["sha256"]:
        raise ValueError(f"{path} is not the adapter file {PECOPT_FILE} records (sha256)")

    layers = 0
    for attention in model.modules():
        if isinstance(attention, attention_class):
            for name in targets:
                projection = getattr(attention, name)
                weight = projection.weight
                projection.lora_A = nn.Parameter(weight.new_zeros(record["rank"], weight.shape[1]))
                projection.lora_B = nn.Parameter(weight.new_zeros(weight.shape[0], record["rank"]))
                projection.lora_scaling = record["alpha"] / record["rank"]
                if wav2vec2:
                    projection.forward = types.MethodType(_lora_linear_forward, projection)
            if not wav2vec2:
                attention.torch_multi_head_self_attention = types.MethodType(
                    _wavlm_self_attention_with_lora, attention
                )
            layers += 1
    if layers != record.get("layers"):
        raise ValueError(f"{PECOPT_FILE} records {record.get('layers')} adapted layers, the backbone has {layers}")

    tensors = load_file(path)
    expected = {k for k in model.state_dict() if k.endswith((".lora_A", ".lora_B"))}
    if tensors.keys() != expected:
        raise ValueError(
            f"{path} holds other adapters than this backbone: missing {sorted(expected - tensors.keys())[:3]}, "
            f"unexpected {sorted(tensors.keys() - expected)[:3]}"
        )
    model.load_state_dict(tensors, strict=False)
    b_max = max(p.abs().max().item() for n, p in model.named_parameters() if n.endswith(".lora_B"))
    if b_max != record["lora_b_abs_max"]:  # tripwire: what is in the model is what was saved
        raise RuntimeError(f"adapters after loading {path} differ from the saved ones")
    return {
        **record,
        "upstream_loader": f"pecopt:{record['method']}:v{record['format_version']}",
        "adapter_sha256": sha,
    }


def _major_minor(version: str) -> str:
    return ".".join(str(version).split(".")[:2])


def check_record(record: dict, model) -> None:
    """Refuse a pecopt.json this loader cannot reproduce exactly."""
    import transformers

    problems = []
    if record.get("format_version") not in KNOWN_FORMATS:
        problems.append(f"format_version {record.get('format_version')!r} (known: {sorted(KNOWN_FORMATS)})")
    method = record.get("method")
    if method not in KNOWN_PATCHES:
        problems.append(f"method {method!r} (known: {', '.join(map(repr, KNOWN_PATCHES))})")
    if record.get("encoder_class") != type(model).__name__:
        problems.append(f"encoder_class {record.get('encoder_class')!r}, but the backbone is {type(model).__name__}")
    if method in KNOWN_PATCHES and record.get("patch") != KNOWN_PATCHES[method]:
        problems.append(f"patch {record.get('patch')!r} (known: {KNOWN_PATCHES[method]!r})")
    if record.get("stem", False) and record.get("stem_patch") != WAVLM_STEM_PATCH_ID:
        problems.append(f"stem_patch {record.get('stem_patch')!r} (known: {WAVLM_STEM_PATCH_ID!r})")
    if _major_minor(record.get("transformers", "")) != _major_minor(transformers.__version__):
        problems.append(
            f"trained with transformers {record.get('transformers')}, running {transformers.__version__} "
            "(the attention patch copies one version's code)"
        )
    if problems:
        raise ValueError("cannot load the PE-CoPT adapters: " + "; ".join(problems))


def attach_adapters(model, ckpt_dir) -> dict:
    """Rebuild a PE-CoPT checkpoint's adapters inside `model` (the backbone loaded from
    ckpt_dir with from_pretrained) and load their weights. Returns the record, with
    `upstream_loader` ("pecopt:<method>:v<format>") and `adapter_sha256` added."""
    from safetensors.torch import load_file
    from transformers.models.wavlm.modeling_wavlm import WavLMAttention, WavLMModel

    ckpt_dir = Path(ckpt_dir)
    record = read_record(ckpt_dir)
    if record.get("encoder_class") == "Wav2Vec2Model":  # XLS-R / wav2vec2: forward hooks
        return _attach_wav2vec2(model, ckpt_dir, record)
    check_record(record, model)
    if not isinstance(model, WavLMModel):  # encoder_class matched, so this is a renamed class
        raise TypeError(f"PE-CoPT adapters load into WavLMModel only, not {type(model).__name__}")
    if record["method"] == "residual_adapter":
        return _attach_residual_adapters(model, ckpt_dir, record)
    if record["method"] == "lora":
        return _attach_lora(model, ckpt_dir, record)

    path = ckpt_dir / record["adapter_file"]
    sha = file_sha256(path)
    if sha != record["sha256"]:
        raise ValueError(f"{path} is not the adapter file {PECOPT_FILE} records (sha256)")

    weight = next(model.parameters())
    layers = 0
    for attention in model.modules():
        if isinstance(attention, WavLMAttention):
            branch = GCLoRAModule(
                attention.embed_dim,
                rank=record["rank"],
                alpha=record["alpha"],
                kernel_size=record["kernel_size"],
                dropout=record["dropout"],
                norm=record["norm"],
                conv=record.get("conv", True),  # records before the switch have a convolution
            ).to(device=weight.device, dtype=weight.dtype)
            setattr(attention, ADAPTER_ATTR, branch)
            attention.torch_multi_head_self_attention = types.MethodType(
                _wavlm_self_attention_with_gc_lora, attention
            )
            layers += 1
    if layers != record.get("layers", layers):
        raise ValueError(f"{PECOPT_FILE} records {record['layers']} adapted layers, the backbone has {layers}")
    if record.get("stem", False):  # records before the stem switch have none
        for conv_layer in model.feature_extractor.conv_layers:
            conv = conv_layer.conv
            stem = StemLoRAConv(conv, rank=record["rank"], alpha=record["alpha"])
            setattr(conv, ADAPTER_ATTR, stem.to(device=conv.weight.device, dtype=conv.weight.dtype))
            conv.forward = types.MethodType(_conv_with_stem_lora, conv)
        stems = len(model.feature_extractor.conv_layers)
        if stems != record.get("stem_layers", stems):
            raise ValueError(f"{PECOPT_FILE} records {record['stem_layers']} stem convs, the backbone has {stems}")

    tensors = load_file(path)
    expected = {k for k in model.state_dict() if f".{ADAPTER_ATTR}." in k}
    if tensors.keys() != expected:
        raise ValueError(
            f"{path} holds other adapters than this backbone: missing {sorted(expected - tensors.keys())[:3]}, "
            f"unexpected {sorted(tensors.keys() - expected)[:3]}"
        )
    model.load_state_dict(tensors, strict=False)
    b_max = max(
        p.abs().max().item() for n, p in model.named_parameters() if n.endswith(("lora_B.weight", "lora_B"))
    )
    if b_max != record["lora_b_abs_max"]:  # tripwire: what is in the model is what was saved
        raise RuntimeError(f"adapters after loading {path} differ from the saved ones")
    return {
        **record,
        "upstream_loader": f"pecopt:{record['method']}:v{record['format_version']}",
        "adapter_sha256": sha,
    }


# ─── wav2vec 2.0 / XLS-R ────────────────────────────────────────────────


def check_wav2vec2_record(record: dict, model) -> None:
    """check_record for a wav2vec 2.0 encoder's adapters (its own patch ids)."""
    import transformers

    problems = []
    if record.get("format_version") not in KNOWN_FORMATS:
        problems.append(f"format_version {record.get('format_version')!r} (known: {sorted(KNOWN_FORMATS)})")
    method = record.get("method")
    patches = {
        "gc_lora": WAV2VEC2_PATCH_ID,
        "residual_adapter": WAV2VEC2_RESIDUAL_ADAPTER_PATCH_ID,
        "lora": WAV2VEC2_LORA_PATCH_ID,
    }
    if method not in patches:
        problems.append(f"method {method!r} (known: {', '.join(map(repr, patches))})")
    if record.get("encoder_class") != type(model).__name__:
        problems.append(f"encoder_class {record.get('encoder_class')!r}, but the backbone is {type(model).__name__}")
    if method in patches and record.get("patch") != patches[method]:
        problems.append(f"patch {record.get('patch')!r} (known: {patches[method]!r})")
    if record.get("stem", False) and record.get("stem_patch") != WAV2VEC2_STEM_PATCH_ID:
        problems.append(f"stem_patch {record.get('stem_patch')!r} (known: {WAV2VEC2_STEM_PATCH_ID!r})")
    if _major_minor(record.get("transformers", "")) != _major_minor(transformers.__version__):
        problems.append(
            f"trained with transformers {record.get('transformers')}, running {transformers.__version__} "
            "(the hooks rely on one version's Wav2Vec2Attention and encoder)"
        )
    if problems:
        raise ValueError("cannot load the PE-CoPT adapters: " + "; ".join(problems))


class _FrameMask:
    """The frame mask (B, T) of the encoder forward in progress (None: no padding)."""

    def __init__(self):
        self.active = False
        self.mask = None


def _keep_frame_mask(holder):
    def hook(encoder, args, kwargs):
        mask = kwargs.get("attention_mask")
        if mask is None and len(args) > 1:
            mask = args[1]
        if mask is not None and mask.dim() != 2:
            raise RuntimeError(f"GC-LoRA expects the encoder's frame mask as (batch, frames), got {tuple(mask.shape)}")
        holder.mask = None if mask is None else mask.to(torch.bool)
        holder.active = True

    return hook


def _drop_frame_mask(holder):
    def hook(encoder, args, kwargs, output):
        holder.active, holder.mask = False, None

    return hook


def _add_branch(attention, holder):
    """Forward hook on attention.out_proj: W_o z + b becomes W_o z + b + gc_lora(z, mask)."""

    def hook(out_proj, args, output):
        if not holder.active:
            raise RuntimeError("GC-LoRA: out_proj ran outside the encoder's forward, so its frame mask is unknown")
        z = args[0]
        valid = holder.mask
        if valid is not None and tuple(valid.shape) != tuple(z.shape[:2]):
            raise RuntimeError(f"GC-LoRA: frame mask {tuple(valid.shape)} does not match {tuple(z.shape)}")
        return output + getattr(attention, ADAPTER_ATTR)(z, valid)

    return hook


def _attach_wav2vec2(model, ckpt_dir: Path, record: dict) -> dict:
    """attach_adapters for a Wav2Vec2Model: the same branches and checks, attached with the
    pipeline's forward hooks (gc_lora_wav2vec2.py); residual adapters with its forward override."""
    from safetensors.torch import load_file
    from transformers.models.wav2vec2.modeling_wav2vec2 import (
        Wav2Vec2Attention,
        Wav2Vec2Encoder,
        Wav2Vec2EncoderStableLayerNorm,
        Wav2Vec2Model,
    )

    check_wav2vec2_record(record, model)
    if not isinstance(model, Wav2Vec2Model):  # encoder_class matched, so this is a renamed class
        raise TypeError(f"these GC-LoRA adapters load into Wav2Vec2Model only, not {type(model).__name__}")
    if not isinstance(model.encoder, (Wav2Vec2Encoder, Wav2Vec2EncoderStableLayerNorm)):
        raise TypeError(f"unknown wav2vec2 encoder {type(model.encoder).__name__}")

    if record["method"] == "residual_adapter":
        if record.get("placement") != "after_layer" or record.get("cnn", False):
            raise ValueError(
                f"{PECOPT_FILE}: wav2vec 2.0 residual adapters are after_layer without a CNN one, not "
                f"placement {record.get('placement')!r}, cnn {record.get('cnn')!r}"
            )
        return _attach_residual_adapters(model, ckpt_dir, record, _wav2vec2_layer_forward)
    if record["method"] == "lora":
        return _attach_lora(model, ckpt_dir, record, wav2vec2=True)

    path = ckpt_dir / record["adapter_file"]
    sha = file_sha256(path)
    if sha != record["sha256"]:
        raise ValueError(f"{path} is not the adapter file {PECOPT_FILE} records (sha256)")

    weight = next(model.parameters())
    holder = _FrameMask()
    model.encoder.register_forward_pre_hook(_keep_frame_mask(holder), with_kwargs=True)
    model.encoder.register_forward_hook(_drop_frame_mask(holder), with_kwargs=True, always_call=True)
    layers = 0
    for layer in model.encoder.layers:
        attention = layer.attention
        if not isinstance(attention, Wav2Vec2Attention):
            raise TypeError(f"unknown wav2vec2 attention {type(attention).__name__}")
        branch = GCLoRAModule(
            attention.embed_dim,
            rank=record["rank"],
            alpha=record["alpha"],
            kernel_size=record["kernel_size"],
            dropout=record["dropout"],
            norm=record["norm"],
            conv=record.get("conv", True),
        ).to(device=weight.device, dtype=weight.dtype)
        setattr(attention, ADAPTER_ATTR, branch)
        attention.out_proj.register_forward_hook(_add_branch(attention, holder))
        layers += 1
    if layers != record.get("layers", layers):
        raise ValueError(f"{PECOPT_FILE} records {record['layers']} adapted layers, the backbone has {layers}")
    if record.get("stem", False):
        for conv_layer in model.feature_extractor.conv_layers:
            conv = conv_layer.conv
            stem = StemLoRAConv(conv, rank=record["rank"], alpha=record["alpha"])
            setattr(conv, ADAPTER_ATTR, stem.to(device=conv.weight.device, dtype=conv.weight.dtype))
            conv.forward = types.MethodType(_conv_with_stem_lora, conv)
        stems = len(model.feature_extractor.conv_layers)
        if stems != record.get("stem_layers", stems):
            raise ValueError(f"{PECOPT_FILE} records {record['stem_layers']} stem convs, the backbone has {stems}")

    tensors = load_file(path)
    expected = {k for k in model.state_dict() if f".{ADAPTER_ATTR}." in k}
    if tensors.keys() != expected:
        raise ValueError(
            f"{path} holds other adapters than this backbone: missing {sorted(expected - tensors.keys())[:3]}, "
            f"unexpected {sorted(tensors.keys() - expected)[:3]}"
        )
    model.load_state_dict(tensors, strict=False)
    b_max = max(
        p.abs().max().item() for n, p in model.named_parameters() if n.endswith(("lora_B.weight", "lora_B"))
    )
    if b_max != record["lora_b_abs_max"]:  # tripwire: what is in the model is what was saved
        raise RuntimeError(f"adapters after loading {path} differ from the saved ones")
    return {
        **record,
        "upstream_loader": f"pecopt:{record['method']}:v{record['format_version']}",
        "adapter_sha256": sha,
    }
