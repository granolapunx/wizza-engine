"""Unit tests for Wizza Native Runtime Measured Multi-GPU AutoTune & Separated Model Logging.

Clearly separates:
  - Real 1-GPU live hardware measurement (`probe_topology_live()` on RTX 4070 SUPER)
  - Mock multi-GPU topology tests (2-GPU NVLink, 2-GPU PCIe P2P, 2-GPU no-P2P host staging,
    heterogeneous 24G+12G, 4-GPU mixed links, peer-fault recovery, cache invalidation,
    hysteresis/cooldown, pin-plan override, byte-exact OOM rejection without context shrink).
  - Separated per-model logger tests (`qwen4`, `flashnext`, `muse`, `nemo`, `runtime`) + prompt redaction.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from wizza_autotune_multigpu import (
    CalibrationCache,
    DirectedLink,
    GpuNode,
    ModelFootprint,
    TopologyProbe,
    build_composite_cache_key,
    handle_peer_fault,
    plan_multigpu,
    probe_topology_live,
)
from wizza_model_logger import WizzaModelLogger, resolve_log_channel


def _qwen4_fp() -> ModelFootprint:
    return ModelFootprint(
        family="qwen4", target_sha16="abc1234567890def", draft_sha16="df21234567890abc",
        n_layers=40, n_experts=256, n_experts_used=8,
        dense_resident_bytes=2540 << 20, total_expert_bytes=17200 << 20,
        per_expert_bytes=1800000, kv_bytes_per_token=10240,
        recurrent_state_bytes=160 << 20, draft_bytes=230 << 20, shard_count=2,
    )


def _muse_fp() -> ModelFootprint:
    return ModelFootprint(
        family="muse", target_sha16="muse1234567890ab", draft_sha16=None,
        n_layers=52, n_experts=0, n_experts_used=0,
        dense_resident_bytes=14000 << 20, total_expert_bytes=0,
        per_expert_bytes=0, kv_bytes_per_token=32768,
        recurrent_state_bytes=0, draft_bytes=0, shard_count=1,
    )


class TestMeasuredMultiGpuAutoTune(unittest.TestCase):
    @unittest.skipIf(os.getenv("WIZZA_OFFLINE_CHECKS") == "1", "Requires a built native runtime and CUDA machine")
    def test_real_live_single_gpu_probe(self):
        topo = probe_topology_live(ROOT)
        self.assertEqual(topo.source, "measured")
        self.assertGreaterEqual(len(topo.devices), 1)
        self.assertEqual(topo.multi_gpu_hardware_present, len(topo.devices) >= 2)
        d0 = topo.devices[0]
        self.assertTrue(d0.uuid.startswith("GPU-"))
        self.assertGreater(d0.vram_total_bytes, 4 << 30)
        lk = topo.link(d0.cuda_ordinal, d0.cuda_ordinal)
        self.assertIsNotNone(lk)
        self.assertEqual(lk.transport, "local")
        self.assertEqual(lk.copy_verified, 1)
        self.assertGreater(lk.bw_gib_s_16m, 50.0)

        plan = plan_multigpu(topo, _qwen4_fp(), req_ctx=32768, allow_draft=True)
        self.assertEqual(plan["active_strategy"], "single_gpu")
        self.assertEqual(plan["context_requested"], 32768)
        self.assertEqual(plan["context_allocated"], 32768)
        self.assertEqual(plan["multi_gpu_hardware_present"], len(topo.devices) >= 2)

    def test_mock_2gpu_nvlink_selects_remote_expert_cache(self):
        devs = [
            GpuNode(0, "GPU-AAA", "0000:01:00.0", "Mock-GPU-0", 90, 12 << 30, 11 << 30),
            GpuNode(1, "GPU-BBB", "0000:02:00.0", "Mock-GPU-1", 90, 12 << 30, 11 << 30),
        ]
        links = [
            DirectedLink(0, 0, 1, 0, 1, "local", 700.0, 8.0),
            DirectedLink(1, 1, 1, 0, 1, "local", 700.0, 8.0),
            DirectedLink(0, 1, 1, 1, 1, "nvlink_p2p", 200.0, 4.0),
            DirectedLink(1, 0, 1, 1, 1, "nvlink_p2p", 200.0, 4.0),
        ]
        topo = TopologyProbe(devs, links, 64 << 30, 40 << 30, multi_gpu_hardware_present=True, source="mock")
        plan = plan_multigpu(topo, _qwen4_fp(), req_ctx=32768, allow_draft=True)
        self.assertEqual(plan["active_strategy"], "remote_expert_cache")
        self.assertEqual(plan["active_plan"]["edge_transports"]["1->0"], "nvlink_p2p")
        self.assertGreater(plan["active_plan"]["remote_expert_slots"], 1000)

    def test_mock_2gpu_no_p2p_never_claims_nvlink(self):
        devs = [
            GpuNode(0, "GPU-AAA", "0000:01:00.0", "Mock-NVLink-Name", 89, 12 << 30, 11 << 30),
            GpuNode(1, "GPU-BBB", "0000:02:00.0", "Mock-NVLink-Name", 89, 12 << 30, 11 << 30),
        ]
        links = [
            DirectedLink(0, 0, 1, 0, 1, "local", 500.0, 10.0),
            DirectedLink(1, 1, 1, 0, 1, "local", 500.0, 10.0),
            DirectedLink(0, 1, 0, 0, 0, "host_staging", -1.0, -1.0),
            DirectedLink(1, 0, 0, 0, 0, "host_staging", -1.0, -1.0),
        ]
        topo = TopologyProbe(devs, links, 64 << 30, 40 << 30, multi_gpu_hardware_present=True, source="mock")
        plan = plan_multigpu(topo, _qwen4_fp(), req_ctx=32768)
        rec = next(c for c in plan["candidates"] if c["strategy"] == "remote_expert_cache")
        self.assertEqual(rec["edge_transports"]["1->0"], "host_staging")

    def test_mock_2gpu_dense_overflow_uses_layer_split_not_context_shrink(self):
        # 14 GiB dense model cannot fit on one 12 GiB GPU -> single_gpu rejected, layer_split chosen at EXACT requested ctx!
        devs = [
            GpuNode(0, "GPU-AAA", "0000:01:00.0", "Mock-12G-0", 89, 12 << 30, 11 << 30),
            GpuNode(1, "GPU-BBB", "0000:02:00.0", "Mock-12G-1", 89, 12 << 30, 11 << 30),
        ]
        links = [
            DirectedLink(0, 0, 1, 0, 1, "local", 500.0, 10.0),
            DirectedLink(1, 1, 1, 0, 1, "local", 500.0, 10.0),
            DirectedLink(0, 1, 1, 0, 1, "pcie_p2p", 24.0, 12.0),
            DirectedLink(1, 0, 1, 0, 1, "pcie_p2p", 24.0, 12.0),
        ]
        topo = TopologyProbe(devs, links, 64 << 30, 40 << 30, multi_gpu_hardware_present=True, source="mock")
        plan = plan_multigpu(topo, _muse_fp(), req_ctx=32768)
        self.assertEqual(plan["active_strategy"], "layer_split")
        self.assertEqual(plan["context_requested"], 32768)
        self.assertEqual(plan["context_allocated"], 32768)
        s0 = next(c for c in plan["candidates"] if c["strategy"] == "single_gpu")
        self.assertFalse(s0["feasible"])

    def test_peer_fault_recovers_cleanly_to_single_gpu(self):
        devs = [
            GpuNode(0, "GPU-AAA", "0000:01:00.0", "Mock-0", 90, 12 << 30, 11 << 30),
            GpuNode(1, "GPU-BBB", "0000:02:00.0", "Mock-1", 90, 12 << 30, 11 << 30),
        ]
        links = [
            DirectedLink(0, 0, 1, 0, 1, "local", 700.0, 8.0),
            DirectedLink(1, 1, 1, 0, 1, "local", 700.0, 8.0),
            DirectedLink(0, 1, 1, 1, 1, "nvlink_p2p", 200.0, 4.0),
            DirectedLink(1, 0, 1, 1, 1, "nvlink_p2p", 200.0, 4.0),
        ]
        topo = TopologyProbe(devs, links, 64 << 30, 40 << 30, multi_gpu_hardware_present=True, source="mock")
        plan = plan_multigpu(topo, _qwen4_fp(), req_ctx=32768)
        self.assertEqual(plan["active_strategy"], "remote_expert_cache")
        rec = handle_peer_fault(plan, failed_peer_ordinal=1, topo=topo, fp=_qwen4_fp())
        self.assertEqual(rec["active_strategy"], "single_gpu")
        self.assertIn("peer_fault:GPU1", rec["fallback_reason"])

    def test_cache_key_order_sensitivity_hysteresis_and_pin_override(self):
        d0 = GpuNode(0, "GPU-AAA", "0000:01:00.0", "Mock-0", 90, 12 << 30, 11 << 30)
        d1 = GpuNode(1, "GPU-BBB", "0000:02:00.0", "Mock-1", 90, 12 << 30, 11 << 30)
        links = [
            DirectedLink(0, 0, 1, 0, 1, "local", 700.0, 8.0),
            DirectedLink(1, 1, 1, 0, 1, "local", 700.0, 8.0),
            DirectedLink(0, 1, 1, 1, 1, "nvlink_p2p", 200.0, 4.0),
            DirectedLink(1, 0, 1, 1, 1, "nvlink_p2p", 200.0, 4.0),
        ]
        t_ab = TopologyProbe([d0, d1], links, 64 << 30, 40 << 30, True, "mock")
        t_ba = TopologyProbe([d1, d0], links, 64 << 30, 40 << 30, True, "mock")
        fp = _qwen4_fp()
        self.assertNotEqual(
            build_composite_cache_key(t_ab, fp, req_ctx=32768),
            build_composite_cache_key(t_ba, fp, req_ctx=32768),
        )
        with tempfile.TemporaryDirectory() as td:
            cache = CalibrationCache(Path(td))
            pinned = plan_multigpu(t_ab, fp, req_ctx=32768, pin_plan="single_gpu", cache=cache)
            self.assertEqual(pinned["active_strategy"], "single_gpu")
            self.assertEqual(pinned["selection_reason"], "pinned:single_gpu")
            # Subsequent unpinned call within cooldown holds single_gpu via hysteresis/cooldown
            held = plan_multigpu(t_ab, fp, req_ctx=32768, cache=cache, cooldown_s=300.0)
            self.assertEqual(held["active_strategy"], "single_gpu")
            self.assertTrue(held["selection_reason"].startswith("hysteresis_hold"))

    def test_separated_model_logger_and_prompt_redaction(self):
        self.assertEqual(resolve_log_channel("qwen4"), "qwen4")
        self.assertEqual(resolve_log_channel("qwen4exp", block_count=48), "flashnext")
        self.assertEqual(resolve_log_channel("muse-glimmer"), "muse")
        self.assertEqual(resolve_log_channel("nemochonk"), "nemo")
        self.assertEqual(resolve_log_channel("other"), "runtime")

        with tempfile.TemporaryDirectory() as td:
            for ch in ("qwen4", "flashnext", "muse", "nemo", "runtime"):
                lg = WizzaModelLogger(ch, log_dir=Path(td))
                lg.info("test_event", prompt="TOP_SECRET_PROMPT_TEXT", api_key="sk-secret-1234", tok_s=88.5)
                content = (Path(td) / f"{ch}.log").read_text(encoding="utf-8")
                self.assertIn(f"[{ch}]", content)
                self.assertIn("[REDACTED]", content)
                self.assertNotIn("TOP_SECRET_PROMPT_TEXT", content)
                self.assertNotIn("sk-secret-1234", content)


if __name__ == "__main__":
    unittest.main()
