# SPDX-License-Identifier: Apache-2.0
"""Tests for opt-in F_NOCACHE and cross-layer lookahead MoE expert prefetching."""

import json
import sys

import numpy as np
import pytest

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.switch_layers import SwitchGLU

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

pytestmark = pytest.mark.skipif(not HAS_MLX, reason="MLX not available")

if HAS_MLX:
    from omlx.patches import moe_expert_offload as meo
    from omlx.patches.moe_lookahead import (
        PrecisionCircuitBreaker,
        select_candidates_from_logits,
    )

E, D, INTER, K, GROUP, HC = 32, 64, 32, 2, 32, 4


class _HC(nn.Module):
    def __call__(self, h):
        return h[:, :, :D], h, mx.ones((*h.shape[:2], HC), dtype=mx.float16)


class _Layer(nn.Module):
    def __init__(self, glu, w):
        super().__init__()
        self.mlp_hyper_connection = _HC()
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(D, E, bias=False)
        self.mlp.gate.weight, self.mlp.switch_mlp = w, glu

    def __call__(self, h, bypass_gate=False):
        x, _, _ = self.mlp_hyper_connection(h)
        logits = (x @ self.mlp.gate.weight.T) if bypass_gate else self.mlp.gate(x)
        idx = mx.argpartition(-logits, kth=K - 1, axis=-1)[..., :K].astype(mx.int32)
        y = self.mlp.switch_mlp(x, idx).sum(axis=-2)
        return h + mx.concatenate([y] * HC, axis=-1)


class _MoEModel(nn.Module):
    def __init__(self, glus, rws):
        super().__init__()
        self.layers = [_Layer(g, w) for g, w in zip(glus, rws)]

    def __call__(self, h, bypass_gate=False):
        for layer in self.layers:
            h = layer(h, bypass_gate)
        return h


def _build_fixture(tmp_path, n_layers=3, seed=0, probe_bias=None, rank=8):
    rng = np.random.default_rng(seed)
    ckpt, la = tmp_path / "model", tmp_path / "lookahead"
    ckpt.mkdir()
    la.mkdir()

    def make_glus():
        out = []
        for i in range(n_layers):
            mx.random.seed(seed + i)
            g = SwitchGLU(D, INTER, E)
            nn.quantize(g, group_size=GROUP, bits=4)
            out.append(g)
        return out

    ga, gb = make_glus(), make_glus()
    rws = [mx.array(rng.normal(0, 0.2, (E, D)), mx.float16) for _ in range(n_layers)]
    tensors = {
        f"layers.{i}.mlp.switch_mlp.{p}.{f}": getattr(g, p)[f]
        for i, g in enumerate(ga)
        for p in ("gate_proj", "up_proj", "down_proj")
        for f in ("weight", "scales", "biases")
        if getattr(g, p).get(f) is not None
    }
    mx.save_safetensors(str(ckpt / "model.safetensors"), tensors)
    la_t = {}
    for lid in range(1, n_layers):
        b = probe_bias if probe_bias is not None else rng.normal(0, 0.5, (E,))
        p = f"layer_{lid:02d}."
        u = rng.normal(0, 0.05, (rank, HC * D + E))
        v = rng.normal(0, 0.05, (E, rank))
        la_t[f"{p}u_proj.weight"] = mx.array(u, mx.float16)
        la_t[f"{p}v_proj.weight"] = mx.array(v, mx.float16)
        la_t[f"{p}v_proj.bias"] = mx.array(b, mx.float16)
        la_t[f"{p}x_scale"] = mx.array([1.0], mx.float16)
        la_t[f"{p}cal_scale"] = mx.array([2.0], mx.float16)
        la_t[f"{p}cal_bias"] = mx.array([0.1], mx.float16)
    mx.save_safetensors(str(la / "lookahead_routers.safetensors"), la_t)
    cfg = json.dumps({"lead": 1, "n_layers": n_layers})
    (la / "lookahead_config.json").write_text(cfg)
    return _MoEModel(ga, rws), _MoEModel(gb, rws), ckpt, la


def test_f_nocache_opt_in_and_default_off_invariance(tmp_path, monkeypatch):
    stock, opt_in, ckpt, _ = _build_fixture(tmp_path, n_layers=1, seed=1)
    real_fcntl, calls = meo.fcntl.fcntl, []

    def spy(fd, cmd, arg=0):
        calls.append((fd, cmd, arg))
        return real_fcntl(fd, cmd, arg)

    monkeypatch.setattr(meo.fcntl, "fcntl", spy)
    s_def = meo.CheckpointExpertStore(ckpt)
    s_opt = meo.CheckpointExpertStore(ckpt, f_nocache=True)
    assert not s_def.f_nocache and s_opt.f_nocache
    if sys.platform == "darwin":
        assert calls == [(fd, meo._DARWIN_F_NOCACHE, 1) for fd in s_opt._fds.values()]
    k = "layers.0.mlp.switch_mlp.gate_proj.weight"
    a, b = s_def.fetch_expert(k, 3), s_opt.fetch_expert(k, 3)
    mx.eval(a, b)
    assert bool(mx.array_equal(a, b))

    calls.clear()
    assert meo.apply_moe_expert_offload(stock, ckpt, 0.25) == 1 and calls == []
    assert not stock.layers[0].mlp.switch_mlp.cache.disk._store.f_nocache
    assert meo.apply_moe_expert_offload(opt_in, ckpt, 0.25, f_nocache=True) == 1
    assert opt_in.layers[0].mlp.switch_mlp.cache.disk._store.f_nocache
    if sys.platform == "darwin":
        assert len(calls) == 1 and calls[0][1:] == (meo._DARWIN_F_NOCACHE, 1)
    h = mx.random.normal((1, 1, HC * D)).astype(mx.float16)
    y0, y1 = stock(h), opt_in(h)
    mx.eval(y0, y1)
    assert bool(mx.array_equal(y0, y1))


def test_lookahead_zero_bit_parity_t1_and_mtp_t2_and_clean_linear(tmp_path):
    stock, la, ckpt, la_dir = _build_fixture(tmp_path, n_layers=3, seed=7)
    assert meo.apply_moe_expert_offload(stock, ckpt, 0.25) == 3
    kw = {"lookahead_weights_path": la_dir, "lookahead_tau": 0.20}
    assert meo.apply_moe_expert_offload(la, ckpt, 0.25, **kw) == 3
    ctrl, rng = la._moe_lookahead, np.random.default_rng(11)

    for t, bypass in [(1, False)] * 4 + [(2, False), (2, True)]:
        h = mx.array(rng.normal(0, 1.0, (1, t, HC * D)), mx.float16)
        y_ref, y_got = stock(h, bypass), la(h, bypass)
        mx.eval(y_ref, y_got)
        assert bool(mx.array_equal(y_ref, y_got))
        if t == 1:
            issued_t1 = ctrl.prefetches_issued
    assert 0 < issued_t1 < ctrl.prefetches_issued

    for ls, ll in zip(stock.layers, la.layers):
        cs, cl = ls.mlp.switch_mlp.cache, ll.mlp.switch_mlp.cache
        assert cs.slot_of == cl.slot_of
        assert (cs.hits, cs.misses) == (cl.hits, cl.misses)
        assert bool(mx.array_equal(cs.map, cl.map))

    gate = la.layers[0].mlp.gate
    assert type(nn.Linear(D, E, bias=False)) is nn.Linear
    assert isinstance(gate, nn.Linear) and list(gate.keys()) == ["weight"]
    assert [k for k, _ in tree_flatten(gate.parameters())] == ["weight"]

    p, logits = ctrl.probes[1], rng.normal(0, 1.0, (2, E)).astype(np.float32)
    for tau in (0.35, 0.70, 0.85):
        thr = ctrl.margin_threshold(1, tau)
        got = set(select_candidates_from_logits(logits, thr, K))
        exp = set()
        for row in logits:
            top = np.sort(row)[-(K + 1) :]
            m = row - 0.5 * (top[0] + top[1])
            probs = 1.0 / (1.0 + np.exp(-(m * p.cal_scale + p.cal_bias)))
            exp.update(int(e) for e in np.argsort(-row)[:K] if probs[e] >= tau)
        assert got == exp


def test_staging_isolation_and_drain_on_prefill_and_exception(tmp_path, monkeypatch):
    bias = np.full((E,), -10.0, dtype=np.float16)
    bias[31] = 20.0
    _, la, ckpt, la_dir = _build_fixture(tmp_path, n_layers=2, seed=21, probe_bias=bias)
    la.layers[1].mlp.gate.weight = mx.zeros((E, D), dtype=mx.float16)
    la.layers[1].mlp.gate.weight[0, 0], la.layers[1].mlp.gate.weight[1, 0] = 10.0, 9.0
    kw = {"lookahead_weights_path": la_dir, "lookahead_tau": 0.20}
    assert meo.apply_moe_expert_offload(la, ckpt, 0.25, **kw) == 2

    ctrl, c1 = la._moe_lookahead, la.layers[1].mlp.switch_mlp.cache
    c1.ensure(mx.arange(c1.capacity))
    before, h = dict(c1.slot_of), mx.ones((1, 1, HC * D), dtype=mx.float16)
    mx.eval(la(h))
    assert ctrl.prefetches_wasted >= 1 and 31 not in c1.slot_of
    assert c1.slot_of == before

    la.layers[0](h)
    futs = [f for grp in ctrl.pending_ahead[1].values() for _, _, _, f in grp]
    la.layers[0].mlp_hyper_connection(mx.ones((1, 16, HC * D), dtype=mx.float16))
    assert all(p is None for p in ctrl.pending_ahead) and ctrl.bg_discard == []
    assert all(f.done() for f in futs)

    la.layers[0](h)
    fail_plan = c1.disk.plan("gate_proj", "weight", 25)
    real_read = meo.CheckpointExpertStore.read

    def fail_read(plan):
        if plan == fail_plan:
            raise OSError("boom")
        return real_read(plan)

    monkeypatch.setattr(meo.CheckpointExpertStore, "read", staticmethod(fail_read))
    with pytest.raises(OSError, match="boom"):
        la.layers[1].mlp.switch_mlp(h[:, :, :D], mx.array([[[25, 0]]], dtype=mx.int32))
    assert all(p is None for p in ctrl.pending_ahead) and ctrl.bg_discard == []


def test_precision_circuit_breaker_lifecycle():
    cb = PrecisionCircuitBreaker(
        0.80, min_steps=8, min_prefetches=128, cooldown_steps=8
    )

    def feed(n, h, w):
        return [cb.on_decode_step() for _ in range(n) if not cb.record_outcomes(h, w)]

    for step in range(20):
        cb.record_outcomes(21 if step == 10 else 30, 14 if step == 10 else 5)
        assert not cb.on_decode_step()
    assert cb.allow_prefetch() and cb.escalations == 0 and cb.bypass_trips == 0

    cb.reset()
    assert feed(8, 20, 15)[-1]
    assert cb.escalations == 1 and abs(cb.active_tau - 0.88) < 1e-6
    feed(8, 20, 15)
    assert not cb.allow_prefetch() and cb.bypass_trips == 1
    assert not any(cb.on_decode_step() or cb.allow_prefetch() for _ in range(7))
    cb.on_decode_step()
    assert cb.allow_prefetch() and abs(cb.active_tau - 0.88) < 1e-6
    feed(8, 30, 5)
    assert abs(cb.active_tau - 0.80) < 1e-6 and cb.recoveries == 1

    cb.reset()
    feed(8, 10, 25)
    assert not cb.allow_prefetch() and cb.escalations == 0 and cb.bypass_trips == 1
