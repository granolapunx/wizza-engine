"""One-time binding on the Host CUDA owner thread. No Python callbacks per token."""
import ctypes as c
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
STAGES = ("prefill", "draft", "verify", "commit", "decode")
QWEN = dict(prefill="q4_prefill", step="q4_step", verify="q4_step_verify",
            lookup="q4_step_verify_lookup", commit="q4_verify_commit", draft="q4_draft_propose",
            adaptive="q4_draft_propose_adaptive", greedy="q4_greedy_run")
PLUGINS = {
    1: dict(run="nc_run", nemo_batch="nc_batch", commit="nc_commit",
            nemo_propose="nc_propose", nemo_predict="nc_predict"),
    2: dict(run="ms_run", muse_batch="ms_batch", commit="ms_commit", muse_propose="ms_propose",
            muse_propose_walk="ms_propose_walk"),
    3: QWEN, 4: QWEN,
}


class Measurement(c.Structure):
    _fields_ = [(k, c.c_uint64) for k in ("calls", "rows", "ns", "max_ns")]


class Report(c.Structure):
    _fields_ = [(k, c.c_uint64) for k in ("sequence", "committed", "discarded", "abandoned",
                                         "violations", "failures")] + [("stages", Measurement * len(STAGES))]

    def summary(self):
        info = {k: getattr(self, k) for k, _ in self._fields_[:-1]}
        for name, m in zip(STAGES, self.stages):
            info[name] = dict(calls=m.calls, rows=m.rows, ms=round(m.ns/1e6, 3),
                              mean_ms=round(m.ns/1e6/m.calls, 4) if m.calls else 0,
                              max_ms=round(m.max_ns/1e6, 4))
        return info


def check(rc):
    if rc:
        raise RuntimeError(f"Wizza execution lifecycle failed ({rc})")


class Execution:
    def __init__(self, decoder, family, root=ROOT):
        self.decoder = decoder
        self.original = decoder.exec_lib, decoder.exec_ctx
        lib = self.core = c.CDLL(str(root / "bin/wizza-runtime-v2" /
                                   ("wizza_runtime.dll" if os.name == "nt" else "wizza_runtime.so")))
        lib.wz_bind_plugin.argtypes = [c.c_uint32, c.c_void_p, c.c_void_p]
        lib.wz_bind_plugin.restype = c.c_void_p
        lib.wz_begin.argtypes = lib.wz_detach.argtypes = [c.c_void_p]
        lib.wz_end.argtypes = [c.c_void_p, c.POINTER(Report), c.c_uint32]
        bound = SimpleNamespace()
        if hasattr(lib, "wz_cancel"):
            lib.wz_cancel.argtypes = [c.c_void_p]
            lib.wz_cancel.restype = None
        if family in (3, 4) and hasattr(lib, "wz_sequence"):
            ip = c.POINTER(c.c_int)
            lib.wz_sequence_reset.argtypes = [c.c_void_p]
            lib.wz_sequence.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_int, ip,
                                        c.c_int, c.c_int, c.c_int, ip, c.POINTER(c.c_double), ip]
            bound.sequence = lib.wz_sequence
            bound.reset_history = lib.wz_sequence_reset
        if family in (3, 4) and hasattr(lib, "wz_reject_v2") and hasattr(lib, "wz_propose_v2"):
            ip, fp, dp = c.POINTER(c.c_int), c.POINTER(c.c_float), c.POINTER(c.c_double)
            prefix = [c.c_uint64, c.c_uint64, c.c_int, c.c_int]
            lib.wz_propose_v2.argtypes = prefix + [c.c_double, ip, fp, ip, dp]
            lib.wz_reject_v2.argtypes = prefix + [ip, ip, fp, c.c_int, ip, dp, ip]
            bound.propose_v2, bound.reject_v2 = lib.wz_propose_v2, lib.wz_reject_v2
        for key, name in PLUGINS[family].items():
            op = getattr(decoder.lib, name, None)
            if op is None:
                continue
            if not op.argtypes or op.argtypes[0] is not c.c_void_p or op.restype is not c.c_int:
                raise TypeError(f"Invalid plugin signature for {name}")
            if key == "muse_propose_walk" and not hasattr(lib, "wz_muse_propose_walk"):
                continue  # Previous Host builds use ms_propose plus the Python lattice walk.
            wrapper = getattr(lib, "wz_" + ("batch" if key.endswith("_batch") else key))
            wrapper.argtypes, wrapper.restype = op.argtypes, op.restype
            setattr(bound, name, wrapper)
        # q4_profile_read and its extensions cast the handle to Qwen4Engine*.
        # q4_hc_open returns an opaque HyperCore handle, including on DLLs
        # exporting both APIs. Reading the legacy counters can fault before prefill.
        legacy_qwen = family in (3, 4) and not getattr(decoder, "_hc_active", False)
        self.profile = getattr(decoder.lib, "q4_profile_read", None) if legacy_qwen else None
        self.head = getattr(decoder.lib, "q4_lm_head_v1", None) if self.profile else None
        if self.head:
            self.head.argtypes = [c.c_void_p, c.POINTER(c.c_uint64), c.c_int]
            self.head.restype = c.c_int
        self.details = getattr(decoder.lib, "q4_route_details_v1", None) if self.profile else None
        if self.details:
            self.details.argtypes = [c.c_void_p, c.POINTER(c.c_uint64), c.c_int]
            self.details.restype = c.c_int
        self.cold = getattr(decoder.lib,"q4_cold_details_v1",None) if self.profile else None
        if self.cold:
            self.cold.argtypes = [c.c_void_p, c.POINTER(c.c_uint64), c.c_int]
            self.cold.restype = c.c_int
        if self.profile:
            self.profile.argtypes = [c.c_void_p, c.POINTER(c.c_uint32), c.c_int, c.POINTER(c.c_uint64)]
            self.profile.restype = c.c_int
        self.ctx = lib.wz_bind_plugin(family, decoder.lib._handle, decoder.exec_ctx)
        if not self.ctx:
            raise RuntimeError("Wizza runtime refused the plugin dispatch table")
        decoder.exec_lib, decoder.exec_ctx = bound, self.ctx

    def counters(self):
        # No CUDA synchronization here. Read cumulative counters on the
        # same model thread, strictly outside the token loop.
        if self.profile is None:
            return None
        raw = (c.c_uint64 * 7)()
        if self.profile(self.original[1], None, 0, raw) < 0:
            return None
        if self.details:
            extended = (c.c_uint64 * 8)()
            if self.details(self.original[1], extended, 8) == 8:
                if self.head:
                    head = (c.c_uint64 * 3)()
                    if self.head(self.original[1], head, 3) == 3:
                        return tuple(raw) + tuple(extended) + tuple(head)
                return tuple(raw) + tuple(extended)
        return tuple(raw)

    def cold_counters(self):
        if self.cold:
            samples = (c.c_uint64 * 9)()
            if self.cold(self.original[1], samples, 9) == 9:
                return tuple(samples)
        return None

    def begin(self):
        self.baseline = self.counters()
        self.cold_baseline = self.cold_counters()
        check(self.core.wz_begin(self.ctx))

    def end(self):
        result = Report()
        check(self.core.wz_end(self.ctx, c.byref(result), c.sizeof(result)))
        info = result.summary()
        cold = self.cold_counters()
        if cold is not None and self.cold_baseline is not None:
            values = [b-a for a,b in zip(self.cold_baseline,cold)]
            if min(values)>=0:
                labels = ("gate_barrier_ms","down_barrier_ms","route_wait_ms","split_submit_ms",
                          "merge_submit_ms","split_batches","split_pending","overlap_calls","cpu_tasks")
                info["cold_verify"] = dict(zip(labels,[round(v/1e6,4) for v in values[:5]]+values[5:]))
        final = self.counters()
        if final is not None and self.baseline is not None:
            delta = [b - a for a, b in zip(self.baseline, final)]
            if min(delta) >= 0:
                cpu, wait, copies, size, hits, misses, graphs = delta[:7]
                info["routing"] = dict(hits=hits, misses=misses, promotions=copies,
                                       bytes_uploaded=size, graph_replays=graphs)
                if len(delta) == 18:
                    calls, rows, ns = delta[15:]
                    info["target_lm_head"] = dict(calls=calls, rows=rows, ms=round(ns/1e6,4),
                                                   mean_ms=round(ns/1e6/calls,4) if calls else None)
                if len(delta) >= 15:
                    split, jobs, launches, direct, joined, total, resident, peer = delta[7:15]
                    info["routing"].update(bytes_promoted=size, bytes_split=split,
                        bytes_uploaded=size+split, split_experts=jobs,
                        trunk_replays=graphs, prefix_launches=launches, prefix_fallbacks=direct,
                        joined_batches=joined, verify_routes=total,
                        verify_resident_routes=resident, verify_peer_routes=peer)
                if "WIZZA_Q4_TIMING" in os.environ:
                    info["routing"].update(cpu_expert_ms=round(cpu/1e6, 3),
                                           host_wait_ms=round(wait/1e6, 3))
        return info

    def cancel(self):
        if self.ctx and hasattr(self.core, "wz_cancel"):
            self.core.wz_cancel(self.ctx)

    def close(self):
        if self.ctx:
            check(self.core.wz_detach(self.ctx))
            self.decoder.exec_lib, self.decoder.exec_ctx = self.original
            self.ctx = None
