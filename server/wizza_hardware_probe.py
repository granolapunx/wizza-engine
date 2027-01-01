"""Wizza Native Runtime — Hardware Visibility, PCI-Joined Topology, Directed Peer Probe,
and Per-GPU Byte-Exact Memory Budget Planner (Sections 4 & 5 of Wizza Native Runtime Spec).

Strict invariants:
  1. Never widen `CUDA_VISIBLE_DEVICES`. Empty/invalid/duplicate masks return 0 devices + clear error.
  2. Always join CUDA-visible ordinals to NVML physical devices via normalized PCI bus ID / UUID,
     NEVER by row index.
  3. Never claim NVLink or P2P from GPU name or throughput alone; require verified bidirectional
     capability AND checksum-validated data copy before promoting a peer link.
  4. Never sum VRAM across GPUs into a single flat pool; track every GPU's byte budget separately.
  5. Keep `unknown` as `None` (never fake `0%` or `False` when unmeasured).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
import ctypes as ct
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid as _uuid_mod
from typing import Any


def normalize_pci_bus_id(pci: str) -> str:
    """Normalize '00000000:01:00.0' and '0000:01:00.0' to canonical '0000:01:00.0'."""
    s = (pci or "").strip().lower()
    if not s:
        return ""
    parts = s.replace(".", ":").split(":")
    if len(parts) != 4:
        return s
    try:
        dom, bus, dev, fn = [int(p, 16) for p in parts]
        return f"{dom:04x}:{bus:02x}:{dev:02x}.{fn:x}"
    except ValueError:
        return s


def validate_visible_mask(mask: str | None) -> tuple[bool, list[str], str]:
    """Validate CUDA_VISIBLE_DEVICES without widening. Returns (valid, tokens, reason)."""
    if mask is None:
        return True, [], ""
    raw = mask.strip()
    if raw == "":
        return False, [], "CUDA_VISIBLE_DEVICES is empty (CUDA disabled by caller mask)"
    tokens = [t.strip() for t in raw.split(",")]
    if any(not t for t in tokens):
        return False, [], f"Invalid empty token in CUDA_VISIBLE_DEVICES={mask!r}"
    if len(set(tokens)) != len(tokens):
        return False, [], f"Duplicate device token in CUDA_VISIBLE_DEVICES={mask!r}"
    for tok in tokens:
        if tok in ("-1", "NoDevFiles"):
            return False, [], f"CUDA_VISIBLE_DEVICES={mask!r} explicitly disables CUDA devices"
        if not (tok.isdecimal() or tok.startswith(("GPU-", "MIG-GPU-"))):
            return False, [], f"Unrecognized device selector {tok!r} in CUDA_VISIBLE_DEVICES"
    return True, tokens, ""


@dataclass
class DeviceSnapshot:
    cuda_ordinal: int
    nvml_index: int | None
    uuid: str
    uuid_hash: str
    pci_bus_id: str
    name: str
    sm: int
    vram_total_bytes: int
    vram_free_bytes: int
    driver_version: str = ""
    pcie_gen: int | None = None
    pcie_width: int | None = None
    numa_node: int | None = None
    display_attached: bool | None = None


@dataclass
class PeerLinkReport:
    src_ordinal: int
    dst_ordinal: int
    src_uuid_hash: str
    dst_uuid_hash: str
    can_access_peer: bool | None = None
    nvlink_confirmed: bool | None = None
    copy_verified: bool = False
    transport: str = "unknown"          # local | nvlink_p2p | pcie_p2p | host_staging | unavailable
    bw_gib_s_by_size: dict[str, float] = field(default_factory=dict)
    latency_us_4k: float | None = None
    reason: str = ""


@dataclass
class HardwareTopology:
    timestamp: str
    platform: str
    mask_present: bool
    mask_value: str | None
    mask_valid: bool
    mask_error: str
    host_ram_total_bytes: int
    host_ram_avail_bytes: int
    devices: list[DeviceSnapshot] = field(default_factory=list)
    directed_links: list[PeerLinkReport] = field(default_factory=list)
    evidence_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def link(self, src_ord: int, dst_ord: int) -> PeerLinkReport | None:
        for lk in self.directed_links:
            if lk.src_ordinal == src_ord and lk.dst_ordinal == dst_ord:
                return lk
        return None


def _host_ram_bytes() -> tuple[int, int]:
    if os.name == "nt":
        status = (ct.c_ulonglong * 8)()
        status[0] = ct.sizeof(status)
        if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(status)):
            return int(status[1]), int(status[2])
    else:
        total = avail = 0
        try:
            for line in open("/proc/meminfo", encoding="utf-8"):
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
            if total:
                return total, avail
        except OSError:
            pass
    return 0, 0


def _probe_nvml_by_pci() -> dict[str, dict[str, Any]]:
    """Query physical NVML metadata keyed by normalized PCI bus ID (never joined by index!)."""
    out: dict[str, dict[str, Any]] = {}
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,pci.bus_id,uuid,name,driver_version,memory.total,memory.free,"
                "pcie.link.gen.current,pcie.link.width.current,display_active",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, errors="replace", timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0:
            return out
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                continue
            pci = normalize_pci_bus_id(parts[1])
            if not pci:
                continue
            def _opt_int(s: str) -> int | None:
                return int(s) if s.isdigit() else None
            disp_raw = parts[9].lower() if len(parts) > 9 else ""
            disp = True if disp_raw == "enabled" else (False if disp_raw == "disabled" else None)
            out[pci] = dict(
                nvml_index=int(parts[0]) if parts[0].isdigit() else None,
                uuid=parts[2],
                name=parts[3],
                driver_version=parts[4],
                vram_total_bytes=int(float(parts[5]) * (1 << 20)),
                vram_free_bytes=int(float(parts[6]) * (1 << 20)),
                pcie_gen=_opt_int(parts[7]) if len(parts) > 7 else None,
                pcie_width=_opt_int(parts[8]) if len(parts) > 8 else None,
                display_attached=disp,
            )
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return out


def _check_nvml_nvlink(uuid_a: str, uuid_b: str) -> bool | None:
    """Confirm active NVLink + bidirectional READ/WRITE/NVLINK P2P caps via NVML."""
    if not uuid_a or not uuid_b:
        return None
    try:
        lib = ct.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        if lib.nvmlInit_v2() != 0:
            return None
        try:
            handles = [ct.c_void_p(), ct.c_void_p()]
            for u, h in zip((uuid_a, uuid_b), handles):
                if lib.nvmlDeviceGetHandleByUUID(u.encode(), ct.byref(h)) != 0:
                    return None
                state = ct.c_uint()
                active = any(
                    lib.nvmlDeviceGetNvLinkState(h, i, ct.byref(state)) == 0 and state.value == 1
                    for i in range(18)
                )
                if not active:
                    return False
            for src, dst in (handles, handles[::-1]):
                for cap in (0, 1, 2):  # READ, WRITE, NVLINK
                    st = ct.c_int(-1)
                    if lib.nvmlDeviceGetP2PStatus(src, dst, cap, ct.byref(st)) != 0 or st.value != 0:
                        return False
            return True
        finally:
            lib.nvmlShutdown()
    except (AttributeError, OSError):
        return None


def _probe_cuda_in_process(run_p2p_copy: bool = False) -> dict[str, Any]:
    """Run inside a disposable child process inheriting exact CUDA_VISIBLE_DEVICES."""
    mask_present = "CUDA_VISIBLE_DEVICES" in os.environ
    mask_val = os.environ.get("CUDA_VISIBLE_DEVICES")
    ok_mask, tokens, mask_err = validate_visible_mask(mask_val)
    ram_tot, ram_avail = _host_ram_bytes()
    ts = datetime.now().astimezone().isoformat()
    if not ok_mask:
        return HardwareTopology(
            timestamp=ts, platform=sys.platform, mask_present=mask_present,
            mask_value=mask_val, mask_valid=False, mask_error=mask_err,
            host_ram_total_bytes=ram_tot, host_ram_avail_bytes=ram_avail,
            evidence_note="Mask rejected without widening; zero CUDA devices exposed.",
        ).to_dict()

    nvml_map = _probe_nvml_by_pci()
    try:
        cu = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
    except OSError as exc:
        return HardwareTopology(
            timestamp=ts, platform=sys.platform, mask_present=mask_present,
            mask_value=mask_val, mask_valid=True, mask_error=f"CUDA driver unavailable: {exc}",
            host_ram_total_bytes=ram_tot, host_ram_avail_bytes=ram_avail,
            evidence_note="No CUDA driver present.",
        ).to_dict()

    if cu.cuInit(0) != 0:
        return HardwareTopology(
            timestamp=ts, platform=sys.platform, mask_present=mask_present,
            mask_value=mask_val, mask_valid=True, mask_error="cuInit failed",
            host_ram_total_bytes=ram_tot, host_ram_avail_bytes=ram_avail,
            evidence_note="CUDA driver failed to initialize.",
        ).to_dict()

    cnt = ct.c_int(0)
    if cu.cuDeviceGetCount(ct.byref(cnt)) != 0:
        return HardwareTopology(
            timestamp=ts, platform=sys.platform, mask_present=mask_present,
            mask_value=mask_val, mask_valid=True, mask_error="cuDeviceGetCount failed",
            host_ram_total_bytes=ram_tot, host_ram_avail_bytes=ram_avail,
            evidence_note="Failed querying CUDA device count.",
        ).to_dict()

    # Enforce strict no-widening when a mask was explicitly provided
    if mask_present and cnt.value != len(tokens):
        return HardwareTopology(
            timestamp=ts, platform=sys.platform, mask_present=True,
            mask_value=mask_val, mask_valid=False,
            mask_error=f"CUDA resolved {cnt.value} device(s) for {len(tokens)}-entry mask; refusing to widen or guess",
            host_ram_total_bytes=ram_tot, host_ram_avail_bytes=ram_avail,
            evidence_note="Ambiguous or unresolved CUDA_VISIBLE_DEVICES rejected.",
        ).to_dict()

    cu_devs: list[int] = []
    devices: list[DeviceSnapshot] = []
    seen_uuids: set[str] = set()
    for i in range(cnt.value):
        dev = ct.c_int()
        if cu.cuDeviceGet(ct.byref(dev), i) != 0:
            continue
        raw_uuid = ct.create_string_buffer(16)
        pci_buf = ct.create_string_buffer(32)
        name_buf = ct.create_string_buffer(256)
        maj, mn = ct.c_int(0), ct.c_int(0)
        tot_mem = ct.c_size_t(0)
        cu.cuDeviceGetUuid(ct.byref(raw_uuid), dev)
        cu.cuDeviceGetPCIBusId(pci_buf, len(pci_buf), dev)
        cu.cuDeviceGetName(name_buf, len(name_buf), dev)
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76
        cu.cuDeviceGetAttribute(ct.byref(maj), 75, dev)
        cu.cuDeviceGetAttribute(ct.byref(mn), 76, dev)
        if hasattr(cu, "cuDeviceTotalMem_v2"):
            cu.cuDeviceTotalMem_v2(ct.byref(tot_mem), dev)

        uid_str = "GPU-" + str(_uuid_mod.UUID(bytes=raw_uuid.raw))
        uid_hash = hashlib.sha256(raw_uuid.raw).hexdigest()[:16]
        if uid_str in seen_uuids:
            return HardwareTopology(
                timestamp=ts, platform=sys.platform, mask_present=mask_present,
                mask_value=mask_val, mask_valid=False,
                mask_error=f"Duplicate CUDA UUID {uid_str} resolved",
                host_ram_total_bytes=ram_tot, host_ram_avail_bytes=ram_avail,
            ).to_dict()
        seen_uuids.add(uid_str)

        pci = normalize_pci_bus_id(pci_buf.value.decode("ascii", "replace"))
        nv = nvml_map.get(pci, {})
        devices.append(DeviceSnapshot(
            cuda_ordinal=i,
            nvml_index=nv.get("nvml_index"),
            uuid=uid_str,
            uuid_hash=uid_hash,
            pci_bus_id=pci,
            name=name_buf.value.decode("utf-8", "replace"),
            sm=maj.value * 10 + mn.value,
            vram_total_bytes=int(nv.get("vram_total_bytes") or tot_mem.value),
            vram_free_bytes=int(nv.get("vram_free_bytes") or 0),
            driver_version=str(nv.get("driver_version") or ""),
            pcie_gen=nv.get("pcie_gen"),
            pcie_width=nv.get("pcie_width"),
            numa_node=None,
            display_attached=nv.get("display_attached"),
        ))
        cu_devs.append(dev.value)

    links: list[PeerLinkReport] = []
    for a_idx, src in enumerate(devices):
        for b_idx, dst in enumerate(devices):
            if a_idx == b_idx:
                continue
            can = ct.c_int(0)
            st = cu.cuDeviceCanAccessPeer(ct.byref(can), cu_devs[a_idx], cu_devs[b_idx])
            can_bool = bool(can.value) if st == 0 else None
            nvl = _check_nvml_nvlink(src.uuid, dst.uuid)
            transport = "unavailable"
            reason = "Capability probe only (no data copy executed)" if not run_p2p_copy else ""
            copy_ok = False
            bw_map: dict[str, float] = {}
            lat_4k: float | None = None

            if can_bool is True and run_p2p_copy:
                # Real bidirectional checksum-verified P2P copy probe on allowed pairs only
                copy_ok, bw_map, lat_4k, reason = _run_verified_p2p_copy(cu, cu_devs[a_idx], cu_devs[b_idx])
                if copy_ok:
                    transport = "nvlink_p2p" if nvl is True else "pcie_p2p"
                else:
                    transport = "host_staging"
            elif can_bool is False:
                transport = "host_staging"
                reason = "CUDA driver reports peer access unsupported; host staging required"
            elif can_bool is True:
                transport = "nvlink_p2p_unverified" if nvl is True else "pcie_p2p_unverified"

            links.append(PeerLinkReport(
                src_ordinal=src.cuda_ordinal, dst_ordinal=dst.cuda_ordinal,
                src_uuid_hash=src.uuid_hash, dst_uuid_hash=dst.uuid_hash,
                can_access_peer=can_bool, nvlink_confirmed=nvl,
                copy_verified=copy_ok, transport=transport,
                bw_gib_s_by_size=bw_map, latency_us_4k=lat_4k, reason=reason,
            ))

    note = (
        "Single visible GPU — no peer links exist; multi-GPU hardware paths unvalidated on this host."
        if len(devices) <= 1 else
        ("Verified bidirectional P2P copy completed on allowed pairs." if run_p2p_copy
         else "Capability only. No peer copy, bandwidth, or NVLink data transfer verified.")
    )
    return HardwareTopology(
        timestamp=ts, platform=sys.platform, mask_present=mask_present,
        mask_value=mask_val, mask_valid=True, mask_error="",
        host_ram_total_bytes=ram_tot, host_ram_avail_bytes=ram_avail,
        devices=devices, directed_links=links, evidence_note=note,
    ).to_dict()


def _run_verified_p2p_copy(cu, dev_src: int, dev_dst: int) -> tuple[bool, dict[str, float], float | None, str]:
    """Allocate small test buffers on src & dst, enable peer access cleanly, verify checksum & timing."""
    ctx_s, ctx_d = ct.c_void_p(), ct.c_void_p()
    p_src, p_dst = ct.c_uint64(0), ct.c_uint64(0)
    peer_enabled = False
    sizes = (("4KiB", 4096), ("64KiB", 65536), ("1MiB", 1 << 20), ("16MiB", 16 << 20))
    bw_map: dict[str, float] = {}
    lat_4k: float | None = None
    try:
        if cu.cuCtxCreate_v2(ct.byref(ctx_s), 0, dev_src) != 0:
            return False, {}, None, "cuCtxCreate failed on src"
        if cu.cuCtxCreate_v2(ct.byref(ctx_d), 0, dev_dst) != 0:
            return False, {}, None, "cuCtxCreate failed on dst"
        cu.cuCtxSetCurrent(ctx_s)
        st = cu.cuCtxEnablePeerAccess(ctx_d, 0)
        # 704 = CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
        if st not in (0, 704):
            return False, {}, None, f"cuCtxEnablePeerAccess returned {st}"
        peer_enabled = (st == 0)

        max_sz = sizes[-1][1]
        if cu.cuMemAlloc_v2(ct.byref(p_src), max_sz) != 0:
            return False, {}, None, "cuMemAlloc failed on src"
        cu.cuCtxSetCurrent(ctx_d)
        if cu.cuMemAlloc_v2(ct.byref(p_dst), max_sz) != 0:
            return False, {}, None, "cuMemAlloc failed on dst"

        # Pattern integrity check on 64 KiB
        pattern = bytes((i * 131 + 17) & 0xFF for i in range(65536))
        verify_buf = ct.create_string_buffer(65536)
        cu.cuCtxSetCurrent(ctx_s)
        if cu.cuMemcpyHtoD_v2(p_src, pattern, 65536) != 0:
            return False, {}, None, "HtoD pattern upload failed"
        if cu.cuMemcpyPeer(p_dst, ctx_d, p_src, ctx_s, 65536) != 0:
            return False, {}, None, "cuMemcpyPeer failed"
        cu.cuCtxSetCurrent(ctx_d)
        if cu.cuMemcpyDtoH_v2(verify_buf, p_dst, 65536) != 0:
            return False, {}, None, "DtoH verify download failed"
        if verify_buf.raw != pattern:
            return False, {}, None, "Peer copy checksum mismatch"

        # Bandwidth & latency probe across 4KiB..16MiB
        cu.cuCtxSetCurrent(ctx_s)
        for label, sz in sizes:
            # Warmup
            cu.cuMemcpyPeer(p_dst, ctx_d, p_src, ctx_s, sz)
            cu.cuCtxSynchronize()
            iters = 16 if sz <= 65536 else 6
            t0 = time.perf_counter()
            for _ in range(iters):
                if cu.cuMemcpyPeer(p_dst, ctx_d, p_src, ctx_s, sz) != 0:
                    return False, bw_map, lat_4k, f"cuMemcpyPeer failed at {label}"
            cu.cuCtxSynchronize()
            dt = (time.perf_counter() - t0) / iters
            bw_map[label] = round((sz / (1 << 30)) / max(dt, 1e-9), 3)
            if label == "4KiB":
                lat_4k = round(dt * 1e6, 2)
        return True, bw_map, lat_4k, "Verified peer copy + checksum + bandwidth"
    except Exception as exc:
        return False, bw_map, lat_4k, f"Peer probe exception: {exc}"
    finally:
        if p_dst.value and ctx_d.value:
            cu.cuCtxSetCurrent(ctx_d)
            cu.cuMemFree_v2(p_dst)
        if p_src.value and ctx_s.value:
            cu.cuCtxSetCurrent(ctx_s)
            cu.cuMemFree_v2(p_src)
        if peer_enabled and ctx_s.value and ctx_d.value:
            cu.cuCtxSetCurrent(ctx_s)
            cu.cuCtxDisablePeerAccess(ctx_d)
        if ctx_d.value:
            cu.cuCtxDestroy_v2(ctx_d)
        if ctx_s.value:
            cu.cuCtxDestroy_v2(ctx_s)


def probe_topology(env: dict[str, str] | None = None, *, verify_p2p_copy: bool = False, timeout: int = 20) -> HardwareTopology:
    """Spawn a short isolated child process to probe CUDA visibility & peer topology cleanly."""
    run_env = dict(os.environ)
    if env is not None:
        run_env.update(env)
    cmd = [sys.executable, "-B", __file__]
    if verify_p2p_copy:
        cmd.append("--verify-p2p")
    res = subprocess.run(
        cmd, env=run_env, capture_output=True, text=True, errors="replace", timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"Hardware probe child failed (rc={res.returncode}): {res.stderr.strip()}")
    raw = json.loads(res.stdout)
    return HardwareTopology(
        timestamp=raw["timestamp"],
        platform=raw["platform"],
        mask_present=raw["mask_present"],
        mask_value=raw["mask_value"],
        mask_valid=raw["mask_valid"],
        mask_error=raw["mask_error"],
        host_ram_total_bytes=raw["host_ram_total_bytes"],
        host_ram_avail_bytes=raw["host_ram_avail_bytes"],
        devices=[DeviceSnapshot(**d) for d in raw.get("devices", [])],
        directed_links=[PeerLinkReport(**l) for l in raw.get("directed_links", [])],
        evidence_note=raw.get("evidence_note", ""),
    )


@dataclass
class PerGpuBudget:
    cuda_ordinal: int
    uuid_hash: str
    free_bytes: int
    safety_margin_bytes: int
    usable_bytes: int
    weights_bytes: int
    kv_reserve_bytes: int
    state_bytes: int
    draft_bytes: int
    workspace_bytes: int
    cache_room_bytes: int
    feasible: bool
    reason: str = ""


def compute_per_gpu_budget(
    dev: DeviceSnapshot,
    *,
    weights_bytes: int,
    kv_reserve_bytes: int,
    state_bytes: int = 0,
    draft_bytes: int = 0,
    workspace_bytes: int = 256 << 20,
    safety_margin_bytes: int | None = None,
) -> PerGpuBudget:
    """Section 5 byte-exact per-GPU memory budget (never sums GPUs into one flat pool!)."""
    if safety_margin_bytes is None:
        # Windows WDDM + display needs larger reserve than headless Linux
        if sys.platform == "win32" or dev.display_attached:
            safety_margin_bytes = 512 << 20 if dev.vram_total_bytes >= (10 << 30) else (320 << 20)
        else:
            safety_margin_bytes = 256 << 20
    usable = max(0, dev.vram_free_bytes - safety_margin_bytes)
    cache_room = usable - weights_bytes - kv_reserve_bytes - state_bytes - draft_bytes - workspace_bytes
    feasible = cache_room >= 0
    reason = "" if feasible else f"GPU ordinal {dev.cuda_ordinal} short by {(-cache_room)/(1<<20):.1f} MiB"
    return PerGpuBudget(
        cuda_ordinal=dev.cuda_ordinal, uuid_hash=dev.uuid_hash,
        free_bytes=dev.vram_free_bytes, safety_margin_bytes=safety_margin_bytes,
        usable_bytes=usable, weights_bytes=weights_bytes, kv_reserve_bytes=kv_reserve_bytes,
        state_bytes=state_bytes, draft_bytes=draft_bytes, workspace_bytes=workspace_bytes,
        cache_room_bytes=cache_room, feasible=feasible, reason=reason,
    )


def select_transport_plan(
    topo: HardwareTopology,
    *,
    primary_ordinal: int = 0,
    allow_remote_cache: bool = True,
) -> dict[str, Any]:
    """Select verified per-edge transport plan for 1..4 GPUs without faking NVLink or widening masks."""
    if not topo.mask_valid:
        return dict(strategy="error", feasible=False, reason=topo.mask_error, edges=[])
    if not topo.devices:
        return dict(strategy="error", feasible=False, reason="No visible CUDA GPUs", edges=[])
    by_ord = {d.cuda_ordinal: d for d in topo.devices}
    if primary_ordinal not in by_ord:
        return dict(strategy="error", feasible=False, reason=f"Primary ordinal {primary_ordinal} not visible", edges=[])
    if len(topo.devices) == 1 or not allow_remote_cache:
        return dict(
            strategy="single_gpu",
            feasible=True,
            primary_ordinal=primary_ordinal,
            primary_uuid_hash=by_ord[primary_ordinal].uuid_hash,
            peer_ordinals=[],
            edges=[],
            reason="Single visible CUDA GPU" if len(topo.devices) == 1 else "Remote cache disabled",
        )

    edges = []
    usable_peers = []
    for dev in topo.devices:
        if dev.cuda_ordinal == primary_ordinal:
            continue
        fwd = topo.link(primary_ordinal, dev.cuda_ordinal)
        rev = topo.link(dev.cuda_ordinal, primary_ordinal)
        # Require BOTH directions verified for direct P2P / NVLink (G06!)
        bidir_copy = bool(fwd and rev and fwd.copy_verified and rev.copy_verified)
        bidir_nvl = bool(fwd and rev and fwd.nvlink_confirmed is True and rev.nvlink_confirmed is True)
        if bidir_copy and bidir_nvl:
            tr = "nvlink_p2p"
            reason = "Bidirectional NVLink + verified copy"
        elif bidir_copy:
            tr = "pcie_p2p"
            reason = "Bidirectional verified PCIe P2P (no confirmed NVLink)"
        else:
            tr = "host_staging"
            if fwd and rev and (fwd.can_access_peer != rev.can_access_peer):
                reason = "Asymmetric one-way peer access; downgraded to host staging"
            elif fwd and not fwd.copy_verified:
                reason = fwd.reason or "P2P copy not verified; using host staging"
            else:
                reason = "No bidirectional P2P; using pinned host staging"
        edges.append(dict(
            src=primary_ordinal, dst=dev.cuda_ordinal, dst_uuid_hash=dev.uuid_hash,
            transport=tr, nvlink_confirmed=(bidir_nvl and bidir_copy), copy_verified=bidir_copy,
            bw_gib_s=(fwd.bw_gib_s_by_size.get("16MiB") if fwd else None),
            latency_us_4k=(fwd.latency_us_4k if fwd else None),
            reason=reason,
        ))
        usable_peers.append(dev.cuda_ordinal)

    return dict(
        strategy="remote_expert_cache",
        feasible=True,
        primary_ordinal=primary_ordinal,
        primary_uuid_hash=by_ord[primary_ordinal].uuid_hash,
        peer_ordinals=usable_peers,
        edges=edges,
        reason=f"Primary GPU {primary_ordinal} + {len(usable_peers)} peer GPU(s) via measured per-edge transport",
    )


if __name__ == "__main__":
    verify = "--verify-p2p" in sys.argv
    print(json.dumps(_probe_cuda_in_process(run_p2p_copy=verify), indent=2, ensure_ascii=True))
