"""Portable Windows launcher for the frozen Glimmer V17b RDNA4 research profile."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "rdna4"
from shutil import which
sys.path.insert(0, str(ROOT / "terminal"))
from strata_control.glimmer_family import GSQ_FILES, GSQ_REPO, GSQ_REVISION

def verify(path, expected, digest=False):
    size, sha = expected
    if not path.is_file() or path.stat().st_size != size:
        raise SystemExit(f"Missing or incomplete file: {path}\nExpected {size:,} bytes. Use --download to fetch.")
    if digest:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != sha:
            raise SystemExit(f"SHA-256 mismatch: {path}")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quant", choices=["IQ2_S", "IQ3_XXS", "IQ3_S"], default="IQ3_XXS")
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--engine", type=Path, default=ROOT / "build-rdna4" / "strata-glimmer.exe")
    p.add_argument("--rocm", type=Path, required=True, help="ROCm 10.2 SDK root (contains bin/amdhip64_7.dll)")
    p.add_argument("--ctx", type=int, default=262144, choices=[32768,65536,131072,262144,524288,1048576])
    p.add_argument("--cache-mib", type=int, default=8192, choices=[0,2048,4096,8192])
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--download", action="store_true", help="Download missing GGUFs from the SHA-pinned model catalog")
    p.add_argument("--verify", action="store_true", help="Verify model SHA-256 before start")
    p.add_argument("--check-only", action="store_true", help="Validate config and files; do not start inference")
    a = p.parse_args()
    if not 1 <= a.port <= 65535: p.error("invalid port")
    data = json.loads((HERE / "profiles" / (a.quant + ".json")).read_text(encoding="utf-8"))
    models = a.models.resolve()
    target, draft = (models / data[k] for k in ("model_filename", "drafter_filename"))
    for path in (target, draft):
        if a.download and (not path.is_file() or path.stat().st_size != GSQ_FILES[path.name][0]):
            models.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".gguf.part")
            subprocess.run(["curl.exe", "--fail", "--location", "--retry", "3", "--continue-at", "-", "--output", str(part), f"https://huggingface.co/{GSQ_REPO}/resolve/{GSQ_REVISION}/{path.name}"], check=True)
            verify(part, GSQ_FILES[path.name], True)
            if path.exists():
                raise SystemExit(f"Existing incomplete model must be moved aside first: {path}")
            part.replace(path)
        verify(path, GSQ_FILES[path.name], a.verify)
    engine = a.engine.resolve()
    sdk = a.rocm.resolve()
    if not engine.is_file(): raise SystemExit(f"Engine missing: {engine}; build or extract the release asset first.")
    if not (sdk / "bin" / "amdhip64_7.dll").is_file(): raise SystemExit("ROCm SDK runtime not found.")
    args = [str(target) if x == "<MODEL_GGUF>" else str(draft) if x == "<DFLASH_GGUF>" else x for x in data["args"]]
    args[args.index("--ctx")+1] = str(a.ctx)
    env = dict(data["env"])
    env["GLIMMER_LAB_RAM_CACHE_MIB"] = str(a.cache_mib)
    state = ROOT / "rdna4-local"
    config = dict(exe=str(engine), args=args, cwd=str(ROOT/"terminal"), tokenizer=str(state/"tokenizer"), model_name=f"Muse-{a.quant}", arch="muse-glimmer", family="glimmer", backend="hip", log=str(state/"engine.log"), lib_dirs=[str(sdk/"bin")], port=a.port, drafting="off", glimmer_draft=str(draft), reasoning_effort=data["reasoning_effort"], sampling=data["sampling"], ui_vision_enabled=False, open_browser=False, env=env)
    if a.check_only:
        print(f"Configuration OK: {a.quant}, context {a.ctx}, port {a.port}; no inference started.")
        return
    state.mkdir(exist_ok=True)
    cfg = state/"profile.json"
    cfg.write_text(json.dumps(config, indent=2), encoding="utf-8")
    # Binding explicitly to loopback; keep official v0.2.42 control code local.
    cmd = [sys.executable, "-m", "serve.server", "--engine", "strata", "--config", str(cfg), "--host", "127.0.0.1", "--port", str(a.port), "--parallel", "1", "--offline"]
    print(f"Starting local OpenAI-compatible API: http://127.0.0.1:{a.port}/v1")
    subprocess.run(cmd, cwd=ROOT/"terminal", check=True)

if __name__ == "__main__":
    main()

