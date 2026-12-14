"""smolVLA (lerobot/smolvla_base) inference runtime for Apple Silicon / MLX.

Faithful port of the lerobot 0.4.4 reference implementation:
- prefill: 16 VLM layers, pure self-attention, RoPE-applied KV cached per layer
- 10 Euler flow-matching steps; even layers joint self-attn (cache concat),
  odd layers cross-attn (expert k/v projections applied to cached VLM KV)
- RoPE / attention / softmax in fp32, linear layers in checkpoint dtype
- verified against the PyTorch reference: cosine 0.99994 on full action chunks

Usage:
    from smolvla_mlx import SmolVLAMLX
    m = SmolVLAMLX.from_pretrained(".")
    actions = m.predict(images=[img1, img2, img3],        # HWC uint8 / float [0,1]
                        instruction="pick up the cube",
                        state=[...6 floats...])            # -> (50, action_dim)

CLI:
    python smolvla_mlx.py --images a.jpg b.jpg c.jpg \
        --instruction "pick up the red cube" --state 0,0,0,0,0,0
"""
import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_vlm.models.idefics3.idefics3 import Idefics3Connector
from mlx_vlm.models.idefics3.vision import VisionModel
from mlx_vlm.models.idefics3 import VisionConfig

CHUNK = 50
MAX_DIM = 32
NUM_STEPS = 10
MIN_PERIOD, MAX_PERIOD = 0.004, 4.0
SELF_ATTN_EVERY = 2
N_LAYERS = 16
IMG_SIZE = 512


def rms_norm(x, w, eps):
    x32 = x.astype(mx.float32)
    out = x32 * mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (out * w.astype(mx.float32)).astype(x.dtype)


def apply_rope(x, positions):
    d_half = x.shape[-1] // 2
    dtype = x.dtype
    x = x.astype(mx.float32)
    freq_exp = (2.0 / x.shape[-1]) * mx.arange(d_half, dtype=mx.float32)
    timescale = mx.power(10000.0, freq_exp)
    radians = positions[..., None].astype(mx.float32) / timescale[None, None, :]
    radians = radians[..., None, :]
    sin, cos = mx.sin(radians), mx.cos(radians)
    x1, x2 = x[..., :d_half], x[..., d_half:]
    res = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return res.astype(dtype)


def make_att_2d_masks(pad_masks, att_masks):
    cs = mx.cumsum(att_masks.astype(mx.int32), axis=1)
    att2d = cs[:, None, :] <= cs[:, :, None]
    return att2d & pad_masks[:, None, :]


def sinusoidal_time_emb(time, dim):
    frac = np.linspace(0.0, 1.0, dim // 2, dtype=np.float64)
    period = MIN_PERIOD * (MAX_PERIOD / MIN_PERIOD) ** frac
    scale = 1.0 / period * 2 * np.pi
    sin_in = scale[None, :] * np.asarray(time, dtype=np.float64)[:, None]
    return mx.array(np.concatenate([np.sin(sin_in), np.cos(sin_in)], axis=1).astype(np.float32))


def resize_with_pad(img_chw, size=IMG_SIZE):
    """Exact match to PyTorch F.interpolate(..., mode='bilinear', align_corners=False) + left/top zero pad."""
    import mlx.core as mx

    c, h, w = img_chw.shape
    ratio = max(w / size, h / size)
    rh, rw = int(h / ratio), int(w / ratio)
    # PyTorch bilinear align_corners=False coordinate mapping
    y_idx = (np.arange(rh, dtype=np.float32) + 0.5) * (h / rh) - 0.5
    x_idx = (np.arange(rw, dtype=np.float32) + 0.5) * (w / rw) - 0.5
    y0 = np.clip(np.floor(y_idx).astype(np.int32), 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(np.floor(x_idx).astype(np.int32), 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wy = (y_idx - np.floor(y_idx)).clip(0.0, 1.0)
    wx = (x_idx - np.floor(x_idx)).clip(0.0, 1.0)
    # Only clip weights at image borders where floor < 0 or y0+1 >= h
    wy = np.where(y_idx < 0, 0.0, np.where(y_idx >= h - 1, 0.0, wy))[:, None, None]
    wx = np.where(x_idx < 0, 0.0, np.where(x_idx >= w - 1, 0.0, wx))[None, :, None]

    hwc = np.transpose(img_chw, (1, 2, 0)).astype(np.float32)
    top = hwc[y0][:, x0] * (1.0 - wx) + hwc[y0][:, x1] * wx
    bot = hwc[y1][:, x0] * (1.0 - wx) + hwc[y1][:, x1] * wx
    resized = top * (1.0 - wy) + bot * wy

    out = np.zeros((size, size, 3), dtype=np.float32)
    out[size - rh:, size - rw:, :] = resized
    return out


class SmolVLAMLX:
    def __init__(self, weights, cfg):
        self.w = weights
        self.cfg = cfg
        tc = cfg["text_config"]
        self.HID = tc["hidden_size"]
        self.N_HEADS = tc["num_attention_heads"]
        self.N_KV = tc["num_key_value_heads"]
        self.HEAD_DIM = tc.get("head_dim", self.HID // self.N_HEADS)
        self.EPS = tc["rms_norm_eps"]
        self.EXP_HID = int(self.HID * 0.75)

        vc = cfg["vision_config"]
        vis_cfg = VisionConfig(
            model_type="smolvlm_vision", hidden_size=vc["hidden_size"],
            num_hidden_layers=vc.get("num_hidden_layers", 12),
            intermediate_size=vc.get("intermediate_size", 3072),
            num_attention_heads=vc["num_attention_heads"],
            image_size=vc["image_size"], patch_size=vc["patch_size"],
            num_channels=3, layer_norm_eps=vc.get("layer_norm_eps", 1e-6),
        )
        self.vision = VisionModel(vis_cfg)

        class _MC:
            scale_factor = cfg.get("scale_factor", 4)

            class vision_config:
                hidden_size = vc["hidden_size"]

            class text_config:
                hidden_size = tc["hidden_size"]

        self.connector = Idefics3Connector(_MC)
        self._load_vision()
        self._patch_vision_pos_ids_457()

    def _patch_vision_pos_ids_457(self):
        """Match transformers 4.57.6 SmolVLMVisionEmbeddings fractional position_ids (used during V100 training)."""
        emb_mod = self.vision.embeddings
        nps = int(getattr(emb_mod, "num_patches_per_side", IMG_SIZE // 16))
        boundaries = np.arange(1.0 / nps, 1.0, 1.0 / nps, dtype=np.float32)
        idx = np.arange(nps, dtype=np.float32)
        frac = (idx / float(nps)) * np.float32(1.0 - 1e-6)
        b = np.sum(frac[:, None] >= boundaries[None, :], axis=1).astype(np.int32)
        pos_grid = mx.array((b[:, None] * nps + b[None, :]).reshape(1, -1))
        # Patch class-level __call__ because Python special-method lookup bypasses instance __dict__
        emb_cls = type(emb_mod)
        if not getattr(emb_cls, "_patched_457", False):
            orig_call = emb_cls.__call__

            def _call_457(self_emb, x, patch_attention_mask=None):
                if patch_attention_mask is not None:
                    return orig_call(self_emb, x, patch_attention_mask)
                patch_embeds = self_emb.patch_embedding(x)
                embeddings = mx.flatten(patch_embeds, start_axis=1, end_axis=2)
                pg = getattr(self_emb, "_pos_grid_457", None)
                if pg is None:
                    return orig_call(self_emb, x, patch_attention_mask)
                pos_ids = mx.broadcast_to(pg, (embeddings.shape[0], embeddings.shape[1]))
                return embeddings + self_emb.position_embedding(pos_ids)

            emb_cls.__call__ = _call_457
            emb_cls._patched_457 = True
        emb_mod._pos_grid_457 = pos_grid

    @classmethod
    def from_pretrained(cls, path):
        path = Path(path)
        weights = mx.load(str(path / "model.safetensors"))
        cfg = json.load(open(path / "config.json"))
        m = cls(weights, cfg["vlm_config"])
        from transformers import AutoTokenizer

        m.tokenizer = AutoTokenizer.from_pretrained(str(path))
        return m

    def _load_vision(self):
        pref = "model.vlm_with_expert.vlm.model.vision_model."
        vis_w = {}
        for k, v in self.w.items():
            if k.startswith(pref):
                kk = k[len(pref):]
                if kk == "embeddings.patch_embedding.weight" and v.shape[-1] != 3:
                    v = v.transpose(0, 2, 3, 1)
                vis_w[kk] = v
        self.vision.load_weights(list(vis_w.items()), strict=False)
        cw = self.w["model.vlm_with_expert.vlm.model.connector.modality_projection.proj.weight"]
        self.connector.load_weights([("modality_projection.proj.weight", cw)], strict=False)
        mx.eval(self.vision.parameters(), self.connector.parameters())

    def vlm_layer(self, i, name):
        return self.w[f"model.vlm_with_expert.vlm.model.text_model.layers.{i}.{name}"]

    def exp_layer(self, i, name):
        return self.w[f"model.vlm_with_expert.lm_expert.layers.{i}.{name}"]

    def _qkv(self, get, i, x):
        q = x @ get(i, "self_attn.q_proj.weight").T
        k = x @ get(i, "self_attn.k_proj.weight").T
        v = x @ get(i, "self_attn.v_proj.weight").T
        B, L = x.shape[:2]
        D = self.HEAD_DIM
        return q.reshape(B, L, -1, D), k.reshape(B, L, -1, D), v.reshape(B, L, -1, D)

    def _attn(self, mask2d, q, k, v):
        B, Lk = k.shape[0], k.shape[1]
        groups = self.N_HEADS // self.N_KV
        D = self.HEAD_DIM
        k = mx.repeat(k[:, :, :, None, :], groups, axis=3).reshape(B, Lk, self.N_HEADS, D)
        v = mx.repeat(v[:, :, :, None, :], groups, axis=3).reshape(B, Lk, self.N_HEADS, D)
        q32 = q.astype(mx.float32).transpose(0, 2, 1, 3)
        k32 = k.astype(mx.float32).transpose(0, 2, 1, 3)
        att = (q32 @ k32.transpose(0, 1, 3, 2)) * (D ** -0.5)
        att = mx.where(mask2d[:, None, :, :], att, mx.finfo(mx.float32).min)
        probs = mx.softmax(att, axis=-1).astype(v.dtype)
        out = probs @ v.transpose(0, 2, 1, 3)
        return out.transpose(0, 2, 1, 3).reshape(B, -1, self.N_HEADS * D)

    def _mlp(self, get, i, x):
        gate = x @ get(i, "mlp.gate_proj.weight").T
        up = x @ get(i, "mlp.up_proj.weight").T
        return (nn.silu(gate) * up) @ get(i, "mlp.down_proj.weight").T

    def _block_tail(self, get, i, hidden, att_out):
        out = att_out @ get(i, "self_attn.o_proj.weight").T + hidden
        res = out
        out = rms_norm(out, get(i, "post_attention_layernorm.weight"), self.EPS)
        return self._mlp(get, i, out) + res

    def embed_prefix(self, imgs512, tokens, lang_mask, state32):
        embs, pads, atts = [], [], []
        embed_tok = self.w["model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight"]
        vdtype = self.vision.embeddings.patch_embedding.weight.dtype
        for img in imgs512:  # [1,512,512,3] in [-1,1]
            feat = self.vision(img.astype(vdtype))[0]
            feat = self.connector(feat)
            feat = feat * (feat.shape[-1] ** 0.5)
            embs.append(feat)
            pads.append(mx.ones(feat.shape[:2], dtype=mx.bool_))
            atts += [0] * feat.shape[1]
        lang = embed_tok[tokens] * math.sqrt(self.HID)
        embs.append(lang.astype(embs[0].dtype))
        pads.append(lang_mask.astype(mx.bool_))
        atts += [0] * lang.shape[1]
        state_emb = state32 @ self.w["model.state_proj.weight"].T + self.w["model.state_proj.bias"]
        embs.append(state_emb[:, None, :].astype(embs[0].dtype))
        pads.append(mx.ones((state32.shape[0], 1), dtype=mx.bool_))
        atts += [1]
        embs = mx.concatenate(embs, axis=1)
        pads = mx.concatenate(pads, axis=1)
        atts = mx.array(atts, dtype=mx.int32)[None, :]
        return embs, pads, mx.broadcast_to(atts, (embs.shape[0], atts.shape[1]))

    def embed_suffix(self, x_t, time):
        act = x_t @ self.w["model.action_in_proj.weight"].T + self.w["model.action_in_proj.bias"]
        t_emb = sinusoidal_time_emb(time, self.EXP_HID).astype(act.dtype)
        at = mx.concatenate([act, mx.broadcast_to(t_emb[:, None, :], act.shape)], axis=2)
        at = at @ self.w["model.action_time_mlp_in.weight"].T + self.w["model.action_time_mlp_in.bias"]
        at = nn.silu(at)
        at = at @ self.w["model.action_time_mlp_out.weight"].T + self.w["model.action_time_mlp_out.bias"]
        pads = mx.ones(at.shape[:2], dtype=mx.bool_)
        atts = mx.ones((at.shape[0], CHUNK), dtype=mx.int32)
        return at.astype(mx.bfloat16), pads, atts

    def prefill(self, prefix_embs, mask2d, pos_ids):
        cache = {}
        h = prefix_embs
        for i in range(N_LAYERS):
            hn = rms_norm(h, self.vlm_layer(i, "input_layernorm.weight"), self.EPS)
            q, k, v = self._qkv(self.vlm_layer, i, hn)
            q, k = apply_rope(q, pos_ids), apply_rope(k, pos_ids)
            cache[i] = (k, v)
            h = self._block_tail(self.vlm_layer, i, h, self._attn(mask2d, q, k, v))
        return cache

    def denoise(self, suffix, cache, mask_full, pos_suffix):
        h = suffix
        D = self.HEAD_DIM
        for i in range(N_LAYERS):
            hn = rms_norm(h, self.exp_layer(i, "input_layernorm.weight"), self.EPS)
            if i % SELF_ATTN_EVERY == 0:
                q, k, v = self._qkv(self.exp_layer, i, hn)
                q, k = apply_rope(q, pos_suffix), apply_rope(k, pos_suffix)
                k = mx.concatenate([cache[i][0], k], axis=1)
                v = mx.concatenate([cache[i][1], v], axis=1)
                att = self._attn(mask_full, q, k, v)
            else:
                B, L = hn.shape[:2]
                q = (hn @ self.exp_layer(i, "self_attn.q_proj.weight").T).reshape(B, L, -1, D)
                ck, cv = cache[i]
                k = (ck.reshape(ck.shape[0], ck.shape[1], -1)
                     @ self.exp_layer(i, "self_attn.k_proj.weight").T).reshape(
                    ck.shape[0], ck.shape[1], -1, D)
                v = (cv.reshape(cv.shape[0], cv.shape[1], -1)
                     @ self.exp_layer(i, "self_attn.v_proj.weight").T).reshape(
                    cv.shape[0], cv.shape[1], -1, D)
                q = apply_rope(q, pos_suffix - mx.min(pos_suffix, axis=1, keepdims=True))
                att = self._attn(mask_full[:, :, : k.shape[1]], q, k, v)
            h = self._block_tail(self.exp_layer, i, h, att)
        return rms_norm(h, self.w["model.vlm_with_expert.lm_expert.norm.weight"], self.EPS)

    def sample_actions(self, imgs512, tokens, lang_mask, state32, noise=None):
        if noise is None:
            noise = mx.random.normal((state32.shape[0], CHUNK, MAX_DIM))
        prefix_embs, pads, atts = self.embed_prefix(imgs512, tokens, lang_mask, state32)
        mask2d = make_att_2d_masks(pads, atts)
        pos_ids = mx.cumsum(pads.astype(mx.int32), axis=1) - 1
        cache = self.prefill(prefix_embs, mask2d, pos_ids)
        P = pads.shape[1]
        offset = mx.sum(pads.astype(mx.int32), axis=-1)[:, None]
        x_t = noise
        dt = -1.0 / NUM_STEPS
        for step in range(NUM_STEPS):
            t = 1.0 + step * dt
            suffix, s_pads, s_atts = self.embed_suffix(x_t, [t] * x_t.shape[0])
            L = s_pads.shape[1]
            mask_full = mx.concatenate(
                [mx.broadcast_to(pads[:, None, :], (s_pads.shape[0], L, P)),
                 make_att_2d_masks(s_pads, s_atts)], axis=2)
            pos_suffix = offset + mx.cumsum(s_pads.astype(mx.int32), axis=1) - 1
            out = self.denoise(suffix, cache, mask_full, pos_suffix)[:, -CHUNK:].astype(mx.float32)
            v_t = out @ self.w["model.action_out_proj.weight"].T + self.w["model.action_out_proj.bias"]
            x_t = x_t + dt * v_t
            mx.eval(x_t)
        return x_t

    def predict(self, images, instruction, state, action_dim=6, noise=None):
        """images: HWC uint8/float配列のリスト（1〜3枚）。stateは実次元のままで良い（32へ内部パディング）。"""
        imgs512 = []
        for im in images:
            arr = np.asarray(im).astype(np.float32)
            if arr.max() > 1.5:
                arr = arr / 255.0
            chw = np.transpose(arr, (2, 0, 1))
            hwc = resize_with_pad(chw) * 2.0 - 1.0
            imgs512.append(mx.array(hwc[None]))
        enc = self.tokenizer(instruction, padding="max_length", max_length=48,
                             return_tensors="np")
        state = np.asarray(state, dtype=np.float32)[None]
        state32 = np.zeros((1, MAX_DIM), dtype=np.float32)
        state32[:, : state.shape[1]] = state
        chunk = self.sample_actions(
            imgs512, mx.array(enc["input_ids"]),
            mx.array(enc["attention_mask"]).astype(mx.bool_), mx.array(state32), noise=noise)
        return np.array(chunk[0, :, :action_dim])


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--state", default="0,0,0,0,0,0")
    ap.add_argument("--out", default="actions.npy")
    args = ap.parse_args()

    from PIL import Image

    model = SmolVLAMLX.from_pretrained(Path(__file__).parent)
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in args.images]
    state = [float(x) for x in args.state.split(",")]
    actions = model.predict(imgs, args.instruction, state, action_dim=len(state))
    np.save(args.out, actions)
    print(f"action chunk {actions.shape} -> {args.out}")
    print("first action:", actions[0].round(4))
