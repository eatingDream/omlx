# SPDX-License-Identifier: Apache-2.0
"""Opt-in cross-layer MoE expert lookahead prefetching for offloaded SwitchGLU layers."""

from __future__ import annotations

import functools
import json
import math
import re
from collections import deque, namedtuple
from concurrent.futures import wait as futures_wait
from pathlib import Path

import mlx.core as mx
import numpy as np

_LAYER_U_RE = re.compile(r"^layer_(\d+)\.u_proj\.weight$")
_HOOK_SUBCLASSES: dict[type, type] = {}
_Probe = namedtuple("_Probe", "u_t wv_kn bias cal_scale cal_bias")
_MAX_LOOKAHEAD_T, _MAX_UNION = 7, 16


@mx.compile
def _compiled_lookahead_logits(x, h4, z, u_t, wv_kn, b):
    t = x.shape[1]
    h_n = mx.fast.rms_norm(h4, None, 1e-6).reshape(1, t, -1)
    z_n = mx.fast.layer_norm(z, None, None, 1e-5)
    u_out = mx.concatenate([h_n, z_n], axis=-1) @ u_t
    out = mx.concatenate([x, u_out], axis=-1) @ wv_kn + b
    return out.reshape(out.shape[-1]) if t == 1 else out.reshape(t, out.shape[-1])


def select_candidates_from_logits(
    logits: np.ndarray, margin_thresh: float, top_k: int = 8, max_union: int = 16
) -> list[int]:
    """Select Top-k experts passing the calibrated margin threshold without sigmoid."""
    f = np.asarray(logits, dtype=np.float32)
    rows = f.reshape(1, -1) if f.ndim == 1 else f
    k = min(top_k, rows.shape[-1] - 1)
    if k <= 0:
        return []
    best: dict[int, float] = {}
    for fr in rows:
        idx = np.argpartition(fr, -(k + 1))[-(k + 1) :]
        vals = fr[idx]
        p2 = np.partition(vals, 1)
        thresh = 0.5 * (float(p2[0]) + float(p2[1])) + margin_thresh
        for pos in np.argsort(-vals)[:k]:
            excess = float(vals[pos]) - thresh
            if excess < 0.0:
                break
            e = int(idx[pos])
            if excess > best.get(e, -math.inf):
                best[e] = excess
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    return [e for e, _ in ranked[: (k if f.ndim == 1 else max_union)]]


class PrecisionCircuitBreaker:
    """Rolling decode-step OOD precision circuit breaker for speculative prefetches."""

    _HARD_BYPASS, _RECOVER, _TAU_STEP, _MAX_TAU = 0.50, 0.75, 0.08, 0.95

    def __init__(
        self,
        base_tau: float = 0.80,
        window_steps: int = 64,
        min_steps: int = 8,
        min_prefetches: int = 128,
        min_precision: float = 0.65,
        cooldown_steps: int = 64,
    ):
        self.base_tau = float(base_tau)
        self.min_steps, self.min_prefetches = min_steps, min_prefetches
        self.min_precision, self.cooldown_steps = min_precision, cooldown_steps
        self._window: deque[tuple[int, int]] = deque(maxlen=window_steps)
        self.reset()

    def reset(self) -> None:
        """Reset rolling precision state and counters."""
        self.active_tau, self.bypassed, self._escalated = self.base_tau, False, False
        self._cooldown_left = self._cur_hits = self._cur_wasted = 0
        self.escalations = self.bypass_trips = self.recoveries = 0
        self._window.clear()

    def allow_prefetch(self) -> bool:
        """Return True while speculative prefetching is permitted."""
        return not self.bypassed

    def record_outcomes(self, n_hits: int, n_wasted: int) -> None:
        """Accumulate per-layer prefetch hit and waste counts for the current step."""
        self._cur_hits += max(0, int(n_hits))
        self._cur_wasted += max(0, int(n_wasted))

    def _enter_bypass(self) -> bool:
        self.bypassed, self._cooldown_left = True, self.cooldown_steps
        self.bypass_trips += 1
        self._window.clear()
        return False

    def on_decode_step(self) -> bool:
        """Commit the finished decode step and return True if active_tau changed."""
        if self.bypassed:
            self._cur_hits = self._cur_wasted = 0
            self._cooldown_left -= 1
            if self._cooldown_left > 0:
                return False
            self.bypassed = False
            self._window.clear()
            new_tau = min(self.base_tau + self._TAU_STEP, self._MAX_TAU)
            changed = abs(new_tau - self.active_tau) > 1e-6
            self.active_tau, self._escalated = new_tau, True
            return changed
        if self._cur_hits or self._cur_wasted:
            self._window.append((self._cur_hits, self._cur_wasted))
            self._cur_hits = self._cur_wasted = 0
        tot_h = sum(h for h, _ in self._window)
        tot = tot_h + sum(w for _, w in self._window)
        if len(self._window) < self.min_steps or tot < self.min_prefetches:
            return False
        prec, old = tot_h / tot, self.active_tau
        if prec < self._HARD_BYPASS:
            return self._enter_bypass()
        if prec < self.min_precision:
            if self._escalated or self.active_tau >= self._MAX_TAU - 1e-6:
                return self._enter_bypass()
            self.active_tau = min(self.active_tau + self._TAU_STEP, self._MAX_TAU)
            self._escalated = True
            self.escalations += 1
            self._window.clear()
            return abs(self.active_tau - old) > 1e-6
        if self._escalated and prec >= self._RECOVER:
            self.active_tau = max(self.base_tau, self.active_tau - self._TAU_STEP)
            if abs(self.active_tau - self.base_tau) <= 1e-6:
                self._escalated = False
                self.recoveries += 1
            return abs(self.active_tau - old) > 1e-6
        return False


def _drain_pending(pending: dict | None) -> None:
    if not pending:
        return
    futs = [f for grp in pending.values() for _, _, _, f in grp]
    pending.clear()
    for f in futs:
        f.cancel()
    if futs:
        futures_wait(futs)


def _hook_instance(mod: object, handler) -> None:
    # Keep hook state in __dict__ and subclass per-instance so nn.Module dict
    # keys and sibling nn.Linear instances remain untouched.
    object.__setattr__(mod, "_moe_la_handler", handler)
    cls = type(mod)
    if getattr(cls, "_moe_la_hooked", False):
        return
    sub = _HOOK_SUBCLASSES.get(cls)
    if sub is None:

        def _call(self, *args, **kwargs):
            out = super(sub, self).__call__(*args, **kwargs)
            self._moe_la_handler(out)
            return out

        ns = {"__call__": _call, "_moe_la_hooked": True}
        sub = type(f"_MoeLookahead{cls.__name__}", (cls,), ns)
        _HOOK_SUBCLASSES[cls] = sub
    mod.__class__ = sub


class LookaheadController:
    """Staging-only cross-layer lookahead state, telemetry, and drain handle."""

    def __init__(
        self, weights_path: str | Path, layers: list, tau: float, sort_min: int
    ):
        p = Path(weights_path)
        path = (p / "lookahead_routers.safetensors") if p.is_dir() else p
        cfg_p = path.with_name("lookahead_config.json")
        if not path.is_file():
            raise FileNotFoundError(f"Lookahead weights not found: {path}")
        cfg = json.loads(cfg_p.read_text()) if cfg_p.is_file() else {}
        raw = mx.load(str(path))
        lids = sorted(
            int(m.group(1))
            for k in (raw if isinstance(raw, dict) else ())
            if (m := _LAYER_U_RE.match(k)) is not None
        )
        if not lids:
            raise ValueError(f"No layer probe weights found in {path}")
        self.lead = int(cfg.get("lead", min(lids)))
        n_layers = int(cfg.get("n_layers", max(lids) + 1))
        if len(layers) != n_layers:
            raise ValueError(f"Weights expect {n_layers} layers, got {len(layers)}")

        k0 = f"layer_{lids[0]:02d}."
        self.n_experts = int(raw[f"{k0}v_proj.bias"].shape[0])
        hc_dim = int(raw[f"{k0}u_proj.weight"].shape[1]) - self.n_experts
        if hc_dim <= 0:
            raise ValueError(f"Invalid probe input width in {path}")

        self.probes: dict[int, _Probe] = {}
        self.router_wt: dict[int, mx.array] = {}
        for lid, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            if not (hasattr(layer, "mlp_hyper_connection") and mlp is not None):
                raise ValueError(f"Layer {lid} lacks mlp_hyper_connection or mlp")
            if not (hasattr(mlp, "gate") and hasattr(mlp, "switch_mlp")):
                raise ValueError(f"Layer {lid}.mlp lacks gate or switch_mlp")
            g = mlp.gate
            if hasattr(g, "scales"):
                b = getattr(g, "biases", None)
                rw = mx.dequantize(g.weight, g.scales, b, g.group_size, g.bits, g.mode)
            else:
                rw = g.weight
            rw = rw.astype(mx.float16)
            if rw.ndim != 2 or int(rw.shape[0]) != self.n_experts:
                raise ValueError(f"Invalid router weight for layer {lid}")
            d = int(rw.shape[1])
            if hc_dim % d != 0:
                raise ValueError(f"Probe HC width {hc_dim} not divisible by {d}")
            self.hidden_dim, self.hc_count = d, hc_dim // d
            rw_t = mx.contiguous(rw.T)
            self.router_wt[lid] = rw_t
            kp = f"layer_{lid:02d}."
            if f"{kp}u_proj.weight" not in raw:
                continue
            u_t = mx.contiguous(raw[f"{kp}u_proj.weight"].astype(mx.float16).T)
            v_t = mx.contiguous(raw[f"{kp}v_proj.weight"].astype(mx.float16).T)
            bias = mx.contiguous(raw[f"{kp}v_proj.bias"].astype(mx.float16))
            xs = float(raw[f"{kp}x_scale"].item())
            sc = rw_t * mx.array(xs, mx.float16) if abs(xs - 1.0) > 1e-6 else rw_t
            wv_kn = mx.contiguous(mx.concatenate([sc, v_t], axis=0))
            cs, cb = raw[f"{kp}cal_scale"].item(), raw[f"{kp}cal_bias"].item()
            self.probes[lid] = _Probe(u_t, wv_kn, bias, float(cs), float(cb))

        arrs = [a for pr in self.probes.values() for a in pr[:3]]
        mx.eval(*arrs, *self.router_wt.values())
        self.circuit_breaker = PrecisionCircuitBreaker(base_tau=tau)
        self.thresholds = {lid: self.margin_threshold(lid, tau) for lid in self.probes}
        self._cap: list[list | None] = [None] * n_layers
        self.pending_ahead: list[dict | None] = [None] * n_layers
        self.bg_discard: list = []
        self.step_clock_layer: int | None = None
        self.sort_min_routes = sort_min
        self.decode_steps = self.true_misses = 0
        self.prefetches_issued = self.prefetches_hit_miss = self.prefetches_wasted = 0

    def margin_threshold(self, layer_id: int, tau: float) -> float:
        """Return the logit-margin cutoff equivalent to calibrated probability >= tau."""
        pr = self.probes[layer_id]
        t = min(max(float(tau), 1e-6), 1.0 - 1e-6)
        return (math.log(t / (1.0 - t)) - pr.cal_bias) / max(pr.cal_scale, 1e-6)

    def drain_pending(self) -> None:
        """Cancel and wait on all pending staging and discarded futures."""
        futs = list(self.bg_discard)
        self.bg_discard.clear()
        for i, ahead in enumerate(self.pending_ahead):
            if ahead is not None:
                futs.extend(f for grp in ahead.values() for _, _, _, f in grp)
                ahead.clear()
                self.pending_ahead[i] = None
        for f in futs:
            f.cancel()
        if futs:
            futures_wait(futs)

    def _on_hc(self, idx: int, out) -> None:
        if not (isinstance(out, tuple) and len(out) >= 2):
            return
        m, h = out[0], out[1]
        if m.ndim == 3 and m.shape[0] == 1 and 1 <= m.shape[1] <= _MAX_LOOKAHEAD_T:
            self._cap[idx] = [h, int(m.shape[1]), None]
        else:
            self._cap[idx] = None
            self.drain_pending()

    def _on_gate(self, idx: int, logits) -> None:
        cap = self._cap[idx]
        if cap is not None and isinstance(logits, mx.array):
            cap[2] = logits if logits.size == cap[1] * self.n_experts else None

    def _guarded_expert_major(self, idx: int, orig_em, *args, **kwargs):
        self._cap[idx] = None
        self.drain_pending()
        return orig_em(*args, **kwargs)

    def _dispatch_probe(self, idx: int, n_idx: int, nc, x, cap: list, k: int) -> None:
        d, t = self.hidden_dim, int(x.size // self.hidden_dim)
        x3 = x.astype(mx.float16)
        x3 = x3 if x3.shape == (1, t, d) else x3.reshape(1, t, d)
        z_in = cap[2] if cap[2] is not None else (x3 @ self.router_wt[idx])
        h4 = cap[0].astype(mx.float16).reshape(1, t, self.hc_count, d)
        z3 = z_in.astype(mx.float16).reshape(1, t, self.n_experts)
        pr = self.probes[n_idx]
        logits = _compiled_lookahead_logits(x3, h4, z3, pr.u_t, pr.wv_kn, pr.bias)
        mx.eval(logits)
        lim, thr = min(_MAX_UNION, nc.capacity), self.thresholds[n_idx]
        cands = select_candidates_from_logits(np.array(logits, copy=False), thr, k, lim)
        to_fetch = [e for e in cands if e not in nc.slot_of]
        if to_fetch:
            _drain_pending(self.pending_ahead[n_idx])
            self.pending_ahead[n_idx] = nc._read_ahead(to_fetch, len(to_fetch)) or None

    def _forward(self, idx: int, sw, fallback, n_idx: int, nc, x, indices) -> mx.array:
        c = sw.cache
        pend, self.pending_ahead[idx] = self.pending_ahead[idx], None
        cap, self._cap[idx] = self._cap[idx], None
        if c.warm or indices.size >= self.sort_min_routes:
            _drain_pending(pend)
            if indices.size >= self.sort_min_routes:
                self.drain_pending()
            return fallback(x, indices)

        cb = self.circuit_breaker
        try:
            k = int(indices.shape[-1])
            t_tok = int(indices.size // k) if k > 0 else 0
            if idx == self.step_clock_layer:
                self.decode_steps += 1
                if cb.on_decode_step():
                    for lid in self.probes:
                        self.thresholds[lid] = self.margin_threshold(lid, cb.active_tau)

            flat = indices.reshape(-1).tolist()
            miss_set = {int(e) for e in flat if int(e) not in c.slot_of}
            self.true_misses += len(miss_set)

            if self.bg_discard:
                self.bg_discard = [f for f in self.bg_discard if not f.done()]

            hit_pending: dict[int, list] = {}
            if pend:
                hits = wasted = 0
                for e, grp in pend.items():
                    self.prefetches_issued += 1
                    if e in miss_set:
                        hit_pending[e], hits = grp, hits + 1
                    else:
                        wasted += 1
                        for _, _, _, fut in grp:
                            fut.cancel()
                            self.bg_discard.append(fut)
                pend = None
                self.prefetches_hit_miss += hits
                self.prefetches_wasted += wasted
                cb.record_outcomes(hits, wasted)

            want = (
                nc is not None
                and cb.allow_prefetch()
                and not nc.warm
                and cap is not None
                and 1 <= t_tok == cap[1] <= _MAX_LOOKAHEAD_T
                and t_tok * k <= min(c.capacity, nc.capacity)
            )
            ran = [False]

            def _run() -> None:
                ran[0] = True
                self._dispatch_probe(idx, n_idx, nc, x, cap, k)

            on_sub = _run if want else None
            c._ensure_ids(flat, pending=hit_pending, on_submitted=on_sub)
            if want and not ran[0]:
                _run()
            out = sw._glu(mx.expand_dims(x, (-2, -3)), mx.take(c.map, indices))
            return out.squeeze(-2)
        except BaseException:
            _drain_pending(pend)
            self.drain_pending()
            raise


def attach_moe_lookahead(
    model, weights_path: str | Path, *, tau: float = 0.80, sort_min_routes: int = 64
) -> LookaheadController:
    """Attach staging-only cross-layer lookahead prefetching to an offloaded MoE model."""
    if not (0.0 < tau < 1.0):
        raise ValueError(f"lookahead_tau must be in (0, 1), got {tau}")
    lm = getattr(model, "language_model", model)
    layers = list(getattr(getattr(lm, "model", lm), "layers", ()))
    ctrl = LookaheadController(weights_path, layers, tau, sort_min_routes)
    for idx, layer in enumerate(layers):
        _hook_instance(layer.mlp_hyper_connection, functools.partial(ctrl._on_hc, idx))
        _hook_instance(layer.mlp.gate, functools.partial(ctrl._on_gate, idx))
        sw = layer.mlp.switch_mlp
        if not hasattr(sw, "cache"):
            continue
        if ctrl.step_clock_layer is None:
            ctrl.step_clock_layer = idx
        sw._overlap = False
        if hasattr(sw, "_forward_expert_major"):
            em = sw._forward_expert_major
            sw._forward_expert_major = functools.partial(
                ctrl._guarded_expert_major, idx, em
            )
        n_idx = idx + ctrl.lead
        nxt = layers[n_idx].mlp.switch_mlp if n_idx in ctrl.probes else None
        nc = getattr(nxt, "cache", None)
        sw._forward = functools.partial(ctrl._forward, idx, sw, sw._forward, n_idx, nc)
    object.__setattr__(model, "_moe_lookahead", ctrl)
    return ctrl


__all__ = [
    "LookaheadController",
    "PrecisionCircuitBreaker",
    "attach_moe_lookahead",
    "select_candidates_from_logits",
]
