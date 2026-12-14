"""Safe dependency bootstrapper for Colab VMs (preserves Colab's CUDA PyTorch)."""

from __future__ import annotations

import importlib
import subprocess
import sys
from typing import Iterable, Sequence


def ensure_colab_deps(
    extra_packages: Sequence[str] = (),
    install_optional_fused: bool = False,
) -> dict:
    """Install missing packages on remote Colab VM without touching `torch`."""
    needed = []

    try:
        import transformers

        major = int(transformers.__version__.split(".")[0])
        if major < 5:
            needed.append("transformers>=5.0.0")
    except Exception:
        needed.append("transformers>=5.0.0")

    base_pkgs = ("peft", "accelerate", "datasets", "safetensors", "scipy", "huggingface_hub")
    for pkg in (*base_pkgs, *extra_packages):
        mod_name = pkg.split("[")[0].split(">=")[0].split("==")[0].replace("-", "_")
        try:
            importlib.import_module(mod_name)
        except Exception:
            needed.append(pkg)

    import torch

    constraint_path = "/tmp/flash_tr_torch_constraint.txt"
    with open(constraint_path, "w", encoding="utf-8") as f:
        f.write(f"torch=={torch.__version__}\n")

    if needed:
        print(f"[FLASH-DEPS] Installing (preserving torch=={torch.__version__}): {needed}")
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade-strategy",
            "only-if-needed",
            "-c",
            constraint_path,
            *needed,
        ]
        subprocess.run(cmd, check=True)
        importlib.invalidate_caches()
        if any(p.startswith("transformers") for p in needed):
            for mod_name in list(sys.modules):
                if mod_name == "transformers" or mod_name.startswith("transformers."):
                    del sys.modules[mod_name]

    optional_status = {}
    if install_optional_fused:
        for pkg, mod_name in (("liger-kernel", "liger_kernel"),):
            try:
                importlib.import_module(mod_name)
                optional_status[pkg] = "already_installed"
            except Exception:
                try:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "pip",
                            "install",
                            "-q",
                            "--no-deps",
                            pkg,
                        ],
                        check=True,
                        timeout=120,
                    )
                    importlib.invalidate_caches()
                    importlib.import_module(mod_name)
                    optional_status[pkg] = "installed"
                except Exception as exc:
                    optional_status[pkg] = f"unavailable: {exc}"

    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "installed": needed,
        "optional": optional_status,
    }
