"""Comprehensive unit, topology, fault-injection & zero-llama.cpp tests for Wizza Native Runtime
(Covers P1, P2, G01, G02, G06-G14 from WIZZA-NATIVE-RUNTIME-HANDOFF.md & lab-cases.json).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

import wizza_hardware_probe as hp
import wizza_native_runtime as wrt


def _dev(ord_: int, nvml: int, uid: str, pci: str, name: str, sm: int, tot_gb: int, free_gb: int, disp: bool = False):
    return hp.DeviceSnapshot(
        cuda_ordinal=ord_, nvml_index=nvml, uuid=uid, uuid_hash=uid[-16:],
        pci_bus_id=pci, name=name, sm=sm,
        vram_total_bytes=tot_gb << 30, vram_free_bytes=free_gb << 30,
        driver_version="621.47", pcie_gen=4, pcie_width=16, display_attached=disp,
    )


class TestWizzaNativeRuntimeAndTopology(unittest.TestCase):
    # --- G08: Empty, invalid, duplicate, or ambiguous CUDA_VISIBLE_DEVICES must NEVER widen ---
    def test_g08_mask_validation_no_widening(self):
        for bad in ("", "   ", "-1", "NoDevFiles", "0,0", "0,", ",1", "abc", "GPU-1,GPU-1"):
            ok, toks, err = hp.validate_visible_mask(bad)
            self.assertFalse(ok, f"Mask {bad!r} should have been rejected")
            self.assertEqual(toks, [])
            self.assertTrue(err)
        for good in (None, "0", "1,0", "GPU-c75d106d-6e52-763c-6928-fdd1e0b44ac2"):
            ok, _, err = hp.validate_visible_mask(good)
            self.assertTrue(ok, f"Mask {good!r} should be valid, got {err}")

    def test_g08_isolated_child_empty_mask_zero_devices(self):
        topo = hp.probe_topology(env={"CUDA_VISIBLE_DEVICES": ""})
        self.assertFalse(topo.mask_valid)
        self.assertEqual(topo.devices, [])
        plan = hp.select_transport_plan(topo)
        self.assertFalse(plan["feasible"])
        self.assertEqual(plan["strategy"], "error")

    def test_g08_isolated_child_invalid_mask_zero_devices(self):
        topo = hp.probe_topology(env={"CUDA_VISIBLE_DEVICES": "INVALID_GPU_TOKEN"})
        self.assertFalse(topo.mask_valid)
        self.assertEqual(topo.devices, [])

    # --- G01: Single GPU plan produces zero peer links ---
    def test_g01_single_gpu_no_peer(self):
        d0 = _dev(0, 0, "GPU-aaaa111122223333", "0000:01:00.0", "RTX 4070 SUPER", 89, 12, 10, disp=True)
        topo = hp.HardwareTopology("t", "win32", False, None, True, "", 64 << 30, 48 << 30, [d0], [])
        plan = hp.select_transport_plan(topo)
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["strategy"], "single_gpu")
        self.assertEqual(plan["peer_ordinals"], [])
        self.assertEqual(plan["edges"], [])

    # --- G02 & G11: Per-GPU byte budget rejects infeasible allocations cleanly before OOM ---
    def test_g02_g11_per_gpu_budget_rejects_oversized_plan(self):
        d0 = _dev(0, 0, "GPU-bbbb111122223333", "0000:01:00.0", "RTX 3070 8GB", 86, 8, 6, disp=True)
        b_ok = hp.compute_per_gpu_budget(d0, weights_bytes=4 << 30, kv_reserve_bytes=512 << 20, workspace_bytes=256 << 20)
        self.assertTrue(b_ok.feasible)
        self.assertGreater(b_ok.cache_room_bytes, 0)

        b_oom = hp.compute_per_gpu_budget(d0, weights_bytes=5 << 30, kv_reserve_bytes=1 << 30, workspace_bytes=512 << 20)
        self.assertFalse(b_oom.feasible)
        self.assertLess(b_oom.cache_room_bytes, 0)
        self.assertIn("short by", b_oom.reason)

    # --- G03/G04 mock: NVLink badge requires BOTH bidirectional NVLink AND verified copy ---
    def test_g03_g04_nvlink_requires_verified_copy(self):
        d0 = _dev(0, 0, "GPU-3090aaaa00000001", "0000:01:00.0", "RTX 3090", 86, 24, 22)
        d1 = _dev(1, 1, "GPU-3090aaaa00000002", "0000:02:00.0", "RTX 3090", 86, 24, 22)
        # Case A: Both directions NVLink + copy_verified -> nvlink_p2p
        l01 = hp.PeerLinkReport(0, 1, d0.uuid_hash, d1.uuid_hash, True, True, True, "nvlink_p2p", {"16MiB": 42.0}, 6.1)
        l10 = hp.PeerLinkReport(1, 0, d1.uuid_hash, d0.uuid_hash, True, True, True, "nvlink_p2p", {"16MiB": 41.8}, 6.2)
        topo_nvl = hp.HardwareTopology("t", "linux", False, None, True, "", 64 << 30, 50 << 30, [d0, d1], [l01, l10])
        p_nvl = hp.select_transport_plan(topo_nvl)
        self.assertEqual(p_nvl["edges"][0]["transport"], "nvlink_p2p")
        self.assertTrue(p_nvl["edges"][0]["nvlink_confirmed"])

        # Case B (G04): No NVLink bridge, PCIe P2P copy verified -> pcie_p2p (NO nvlink badge!)
        p01 = hp.PeerLinkReport(0, 1, d0.uuid_hash, d1.uuid_hash, True, False, True, "pcie_p2p", {"16MiB": 11.5}, 12.0)
        p10 = hp.PeerLinkReport(1, 0, d1.uuid_hash, d0.uuid_hash, True, False, True, "pcie_p2p", {"16MiB": 11.2}, 12.1)
        topo_pcie = hp.HardwareTopology("t", "linux", False, None, True, "", 64 << 30, 50 << 30, [d0, d1], [p01, p10])
        p_pcie = hp.select_transport_plan(topo_pcie)
        self.assertEqual(p_pcie["edges"][0]["transport"], "pcie_p2p")
        self.assertFalse(p_pcie["edges"][0]["nvlink_confirmed"])

    # --- G06: Asymmetric one-way peer access must downgrade safely to host_staging ---
    def test_g06_one_way_peer_downgrades_to_host_staging(self):
        d0 = _dev(0, 0, "GPU-asym000000000001", "0000:01:00.0", "RTX 4090", 89, 24, 22)
        d1 = _dev(1, 1, "GPU-asym000000000002", "0000:02:00.0", "RTX 4090", 89, 24, 22)
        l01 = hp.PeerLinkReport(0, 1, d0.uuid_hash, d1.uuid_hash, True, False, True, "pcie_p2p")
        l10 = hp.PeerLinkReport(1, 0, d1.uuid_hash, d0.uuid_hash, False, False, False, "host_staging")
        topo = hp.HardwareTopology("t", "linux", False, None, True, "", 64 << 30, 50 << 30, [d0, d1], [l01, l10])
        plan = hp.select_transport_plan(topo)
        self.assertEqual(plan["edges"][0]["transport"], "host_staging")
        self.assertFalse(plan["edges"][0]["copy_verified"])
        self.assertIn("Asymmetric", plan["edges"][0]["reason"])

    # --- G09: Probe says can_access=True, but data copy fails -> NO promotion! ---
    def test_g09_probe_yes_copy_fail_no_promotion(self):
        d0 = _dev(0, 0, "GPU-flt0000000000001", "0000:01:00.0", "RTX 3090", 86, 24, 22)
        d1 = _dev(1, 1, "GPU-flt0000000000002", "0000:02:00.0", "RTX 3090", 86, 24, 22)
        l01 = hp.PeerLinkReport(0, 1, d0.uuid_hash, d1.uuid_hash, True, True, False, "host_staging", reason="Peer copy checksum mismatch")
        l10 = hp.PeerLinkReport(1, 0, d1.uuid_hash, d0.uuid_hash, True, True, False, "host_staging", reason="Peer copy checksum mismatch")
        topo = hp.HardwareTopology("t", "win32", False, None, True, "", 64 << 30, 50 << 30, [d0, d1], [l01, l10])
        plan = hp.select_transport_plan(topo)
        self.assertEqual(plan["edges"][0]["transport"], "host_staging")
        self.assertFalse(plan["edges"][0]["nvlink_confirmed"])

    # --- G10: 4 GPUs with mixed topology and 1 disconnected peer ---
    def test_g10_four_gpu_mixed_topology_with_isolated_peer(self):
        devs = [
            _dev(0, 0, "GPU-quad000000000000", "0000:01:00.0", "RTX 3090", 86, 24, 22),
            _dev(1, 1, "GPU-quad000000000001", "0000:02:00.0", "RTX 3090", 86, 24, 22),
            _dev(2, 2, "GPU-quad000000000002", "0000:81:00.0", "RTX 4090", 89, 24, 20),
            _dev(3, 3, "GPU-quad000000000003", "0000:82:00.0", "RTX 4070", 89, 12, 10),
        ]
        links = [
            hp.PeerLinkReport(0, 1, devs[0].uuid_hash, devs[1].uuid_hash, True, True, True, "nvlink_p2p", {"16MiB": 40.0}, 6.0),
            hp.PeerLinkReport(1, 0, devs[1].uuid_hash, devs[0].uuid_hash, True, True, True, "nvlink_p2p", {"16MiB": 40.0}, 6.0),
            hp.PeerLinkReport(0, 2, devs[0].uuid_hash, devs[2].uuid_hash, True, False, True, "pcie_p2p", {"16MiB": 11.0}, 13.0),
            hp.PeerLinkReport(2, 0, devs[2].uuid_hash, devs[0].uuid_hash, True, False, True, "pcie_p2p", {"16MiB": 11.0}, 13.0),
            # Peer 3 disconnected from peer access
            hp.PeerLinkReport(0, 3, devs[0].uuid_hash, devs[3].uuid_hash, False, False, False, "host_staging"),
            hp.PeerLinkReport(3, 0, devs[3].uuid_hash, devs[0].uuid_hash, False, False, False, "host_staging"),
        ]
        topo = hp.HardwareTopology("t", "linux", False, None, True, "", 128 << 30, 100 << 30, devs, links)
        plan = hp.select_transport_plan(topo, primary_ordinal=0)
        by_dst = {e["dst"]: e["transport"] for e in plan["edges"]}
        self.assertEqual(by_dst, {1: "nvlink_p2p", 2: "pcie_p2p", 3: "host_staging"})

    # --- PCI normalization ---
    def test_pci_bus_id_normalization(self):
        self.assertEqual(hp.normalize_pci_bus_id("00000000:01:00.0"), "0000:01:00.0")
        self.assertEqual(hp.normalize_pci_bus_id("0000:01:00.0"), "0000:01:00.0")

    # --- Zero llama.cpp enforcement across ALL 4 core models ---
    def test_zero_llamacpp_guard_all_four_models(self):
        for fam in ("nemochonk", "muse-glimmer", "qwen4exp", "flash-next"):
            with self.assertRaises(ValueError):
                wrt.assert_no_llamacpp_plan({"family": fam, "engine_kind": "llamacpp", "exe": "bin/wizza-gguf.exe"})
            with self.assertRaises(ValueError):
                wrt.assert_no_llamacpp_plan({"family": fam, "engine_kind": "muse_native", "exe": "bin/muse-auto-v2-sm89/llama-server.exe"})
        # Legacy Strata exes must ALSO be rejected!
        with self.assertRaises(ValueError):
            wrt.assert_no_llamacpp_plan({"family": "qwen4exp", "engine_kind": "wizza", "exe": "bin/wizza-engine.exe"})
        with self.assertRaises(ValueError):
            wrt.assert_no_llamacpp_plan({"family": "flash-next", "engine_kind": "wizza", "exe": "bin/wizza-flashnext.exe"})
        # Clean 100% Wizza Native configs pass
        self.assertEqual(wrt.assert_no_llamacpp_plan({"family": "nemochonk", "engine_kind": "nemo_native", "exe": "bin/nemo-native-v2/nemo.dll"}), [])
        self.assertEqual(wrt.assert_no_llamacpp_plan({"family": "muse-glimmer", "engine_kind": "muse_native", "exe": "bin/muse-native-v2/muse.dll"}), [])
        self.assertEqual(wrt.assert_no_llamacpp_plan({"family": "qwen4exp", "engine_kind": "qwen4_native", "exe": "bin/qwen4-native-v2/qwen4.dll"}), [])
        self.assertEqual(wrt.assert_no_llamacpp_plan({"family": "flash-next", "engine_kind": "qwen4_native", "exe": "bin/qwen4-native-v2/qwen4.dll"}), [])

    # --- Direct imports of the host, plugins and both HyperCore libraries ---
    @unittest.skipIf(os.getenv("WIZZA_OFFLINE_CHECKS") == "1", "Requires a built native runtime and CUDA machine")
    def test_four_model_binaries_zero_llamacpp_imports(self):
        rep = wrt.audit_four_model_binaries(ROOT)
        for name in ("runtime_core", "runtime_host", "nemochonk", "muse-glimmer", "qwen4exp",
                     "flash-next", "qwen4_pipeline", "qwen4_hc", "flash_next_hc"):
            self.assertTrue(rep[name]["present"], f"Missing Wizza Native binary for {name}: {rep[name]}")
            self.assertTrue(rep[name]["llamacpp_free"], f"Forbidden import in {name}: {rep[name]['forbidden_imports']}")
            deps = set(rep[name]["imports"])
            if os.name == "nt":
                self.assertEqual(deps, {"KERNEL32.dll"}, name)
            else:
                system = {"libstdc++.so.6", "libgcc_s.so.1", "libc.so.6", "libm.so.6",
                          "ld-linux-x86-64.so.2", "libpthread.so.0", "libdl.so.2", "librt.so.1"}
                self.assertIn("libc.so.6", deps, name)
                self.assertFalse(deps - system, f"Unexpected imports in {name}: {deps - system}")

    # --- Section 9 Observer telemetry separates requested / planned / active & keeps None as unavailable ---
    def test_observer_telemetry_schema(self):
        tel = wrt.format_observer_telemetry(
            backend="wizza-muse-1", abi_version=1, target_sha16="abcd1234abcd1234", draft_sha16=None,
            requested_context=65536, allocated_context=65536, used_context=128,
            draft_requested=False, draft_active=False, verify_rows=0, prefix_reused=64,
            gpu_uuids=["fcbbaf7e35c1f094"], transport="local", nvlink_confirmed=None,
        )
        self.assertFalse(tel["uses_llamacpp"])
        self.assertIsNone(tel["planned"]["nvlink_confirmed"])
        self.assertEqual(tel["requested"]["context"], 65536)
        self.assertEqual(tel["active"]["prefix_reused_tokens"], 64)


if __name__ == "__main__":
    unittest.main()
