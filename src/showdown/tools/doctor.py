"""Check that this machine is ready to run the study (written for the Windows run PC).

    uv run python -m showdown.tools.doctor

Prints one PASS / WARN / FAIL line per check and exits 1 if anything FAILs. It never
prints a key or any fresh-set text: keys are reported as set / not set, and private
data files by size and SHA-256 only (compare the SHA-256 with the Mac's copy).

Checks: line endings of the frozen files; ``.env`` keys; torch, CUDA and the GPU
(Blackwell needs ``sm_120`` in torch's arch list) with a small computation on it;
the NVIDIA driver; Ollama, the pinned Qwen digest, and that the model loads 100%
into VRAM (one tiny synthetic prompt); the LM dictionary; the private fresh-set file.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from showdown.common import ENV_PATH, ROOT, load_env, load_yaml, utf8_stdio
from showdown.fresh import sha256_file

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
REQUIRED_KEYS = ["ANTHROPIC_API_KEY", "GEMINI_API_KEY"]
FROZEN_TEXT = ["docs/PREREGISTRATION.md", "prompts/v1/system.txt", "prompts/v1/user.txt"]


def check_line_endings(root: Path = ROOT) -> list[tuple]:
    bad = [f for f in FROZEN_TEXT if (root / f).exists() and b"\r" in (root / f).read_bytes()]
    if bad:
        return [(FAIL, "line endings", f"CRLF in {', '.join(bad)}: re-clone after `git config --global core.autocrlf false`")]
    return [(PASS, "line endings", "frozen files are LF")]


def check_env(path: Path = ENV_PATH) -> list[tuple]:
    if not path.exists():
        return [(FAIL, ".env", f"missing: copy .env.example to .env and type the keys in")]
    env = load_env(path)
    out = []
    for k in REQUIRED_KEYS:
        out.append((PASS, k, "set") if env.get(k) else (FAIL, k, "not set"))
    host = env.get("OLLAMA_HOST")
    out.append((PASS, "OLLAMA_HOST", "not set: using http://localhost:11434" if not host else
                ("localhost" if "localhost" in host or "127.0.0.1" in host else "set to a remote host")))
    return out


def check_torch() -> list[tuple]:
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return [(FAIL, "torch", f"import failed: {e}")]
    out = [(PASS, "torch", f"{torch.__version__} (CUDA build: {torch.version.cuda or 'none'})")]
    if not torch.cuda.is_available():
        out.append((FAIL, "CUDA", "torch cannot see a CUDA GPU (CPU-only torch, or driver problem)"))
        return out
    cap = torch.cuda.get_device_capability(0)
    arch = torch.cuda.get_arch_list()
    out.append((PASS, "GPU", f"{torch.cuda.get_device_name(0)}, compute capability {cap[0]}.{cap[1]}"))
    need = f"sm_{cap[0]}{cap[1]}"
    out.append((PASS, "arch list", f"{need} supported") if need in arch else
               (FAIL, "arch list", f"{need} missing from torch build ({' '.join(arch)})"))
    try:
        x = torch.randn(256, 256, device="cuda")
        y = (x @ x.T).sum().item()
        torch.cuda.synchronize()
        out.append((PASS, "CUDA compute", "matmul on GPU OK") if y == y else (FAIL, "CUDA compute", "NaN result"))
    except Exception as e:  # noqa: BLE001
        out.append((FAIL, "CUDA compute", f"{type(e).__name__}: {e}"))
    from showdown.runinfo import nvidia_smi

    smi = nvidia_smi()
    out.append((PASS, "NVIDIA driver", f"{smi['driver_version']} ({smi['memory_total']})") if smi["available"]
               else (WARN, "NVIDIA driver", "nvidia-smi not found on PATH"))
    return out


def check_ollama(env: dict, load: bool = True) -> list[tuple]:
    import httpx

    from showdown.contestants.qwen import DEFAULT_HOST, _parse_host

    cfg = load_yaml("config/contestants.yaml")["contestants"]["qwen35_9b"]
    host = env.get("OLLAMA_HOST") or DEFAULT_HOST
    try:
        version = httpx.get(_parse_host(host) + "/api/version", timeout=10).json().get("version")
    except Exception as e:  # noqa: BLE001
        return [(FAIL, "Ollama", f"not reachable ({type(e).__name__}); start the Ollama app")]
    import ollama

    out = [(PASS, "Ollama", f"server {version}")]
    client = ollama.Client(host=host, timeout=300)
    tag, prefix = cfg["model"], cfg["expected_digest_prefix"]
    models = {m.model: m for m in client.list().models}
    if tag not in models:
        return out + [(FAIL, "Qwen model", f"{tag} not installed: ollama pull {tag}")]
    digest = models[tag].digest or ""
    out.append((PASS, "Qwen digest", f"{digest[:12]} matches") if digest.startswith(prefix)
               else (FAIL, "Qwen digest", f"{digest[:12]} != pinned {prefix}"))
    if load:
        client.generate(model=tag, prompt="Reply with OK.", think=False, options={"num_predict": 4},
                        keep_alive="5m")
        m = {p.model: p for p in client.ps().models}.get(tag)
        share = (m.size_vram / m.size) if m is not None and m.size else 0.0
        out.append((PASS, "Qwen on GPU", "100% in VRAM") if share >= 0.999
                   else (FAIL, "Qwen on GPU", f"{share:.0%} in VRAM (close other GPU programs)"))
    return out


def check_lm_dict() -> list[tuple]:
    cfg = load_yaml("config/contestants.yaml")["contestants"]["lm_dict"]
    p = ROOT / cfg["local_path"]
    if not p.exists():
        return [(WARN, "LM dictionary", "not downloaded: uv run python -m showdown.tools.fetch lm_dict")]
    sha, pinned = sha256_file(p), cfg.get("sha256")
    if not pinned:
        return [(WARN, "LM dictionary", f"present, SHA-256 {sha}, not pinned yet (smoke only)")]
    return [(PASS, "LM dictionary", "SHA-256 matches the pin") if sha == pinned
            else (FAIL, "LM dictionary", f"SHA-256 {sha} != pinned {pinned}")]


def check_private_data() -> list[tuple]:
    rel_path = load_yaml("config/datasets.yaml")["fresh"]["labels_private"]
    p = ROOT / rel_path
    if not p.exists():
        return [(WARN, "private labels", f"{rel_path} not here yet (needed for the freeze and main run)")]
    return [(PASS, "private labels", f"{rel_path}: {p.stat().st_size:,} bytes, SHA-256 {sha256_file(p)}")]


def check_disk() -> list[tuple]:
    free = shutil.disk_usage(ROOT).free / 1e9
    return [(PASS if free > 20 else WARN, "disk", f"{free:.0f} GB free on the repo drive")]


def main(argv: list[str] | None = None) -> int:
    utf8_stdio()
    ap = argparse.ArgumentParser(prog="python -m showdown.tools.doctor")
    ap.add_argument("--no-ollama-load", action="store_true", help="skip loading Qwen into VRAM")
    a = ap.parse_args(argv)
    import platform

    print(f"{platform.system()} {platform.release()}, Python {sys.version.split()[0]}")
    results = check_line_endings() + check_env()
    for fn in (check_torch, lambda: check_ollama(load_env(), load=not a.no_ollama_load),
               check_lm_dict, check_private_data, check_disk):
        try:
            results += fn()
        except Exception as e:  # noqa: BLE001
            results.append((FAIL, getattr(fn, "__name__", "check"), f"{type(e).__name__}: {e}"))
    for status, label, detail in results:
        print(f"[{status}] {label}: {detail}")
    fails = sum(s == FAIL for s, _, _ in results)
    print("All required checks passed." if not fails else f"{fails} check(s) FAILED.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
