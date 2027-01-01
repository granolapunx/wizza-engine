"""Check that alternate Muse filenames and CUDA profiles use the same v2 route."""
from pathlib import Path
import tempfile
import json
import os
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_autotune as tune
import wizza_dense_cache as dense
import wizza_router as router


def main():
    raw = json.loads((ROOT / "config/wizza-muse-glimmer-30b.json").read_bytes())
    assert raw["model_selector"] == "muse-glimmer"
    assert not {"args", "exe", "draft_max_by_gpu", "arch"}.intersection(raw)
    hw = tune.HardwareProfile(gpus=[tune.GpuDeviceInfo(0,"test",9,0,24576,22000)])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        target = root / "chosen.gguf"
        target.touch()
        fake = dict(engine_kind="muse_native", family="muse-glimmer", args=["-m", str(target)], muse_target=str(target))
        spec = tune.GgufModelSpec(target, arch="muse-glimmer", total_gib=8, context_length=1048576)
        with patch.dict(os.environ, WIZZA_MUSE_DFLASH2="off"), patch.object(
                router, "build_auto_config", return_value=(fake, None, "")) as resolve, patch.object(
                tune, "_has_native_muse", return_value=True):
            cfg, report = tune.auto_tune_config(raw, root, hw=hw, model_spec=spec)
            resolve.assert_called_once()
            assert cfg["engine_kind"] == "muse_native" and cfg["native_muse"]
            assert Path(cfg["muse_target"]) == target
            assert cfg["muse_draft"] is None and "-md" not in cfg["args"]
            assert cfg["max_context"] == 65536
        with patch.dict(os.environ, WIZZA_MUSE_MODE="stock"):
            assert dense.native_worker(dict(exe="bin/wizza-gguf.exe"), root, report, spec) is None
    print("Muse native selector, direct mode and stock controls passed.")


if __name__ == "__main__":
    main()
