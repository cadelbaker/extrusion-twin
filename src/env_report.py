"""Write outputs/env_report.txt: device, Python, library versions, git state."""
import ctypes
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

KEY = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lightgbm",
       "ngboost", "joblib", "matplotlib", "pyyaml", "pytest", "boto3"]


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return f"unavailable ({e})"


def ram_gb():
    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong)] + \
                   [(f"f{i}", ctypes.c_ulonglong) for i in range(7)]
    try:
        s = MS()
        s.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return round(s.f0 / 1024 ** 3, 1)
    except Exception:
        return "unknown"


def main():
    L = ["DEVICE",
         f"  OS: {platform.platform()}",
         f"  Processor: {platform.processor()}",
         f"  Logical cores: {os.cpu_count()}",
         f"  RAM (GB): {ram_gb()}",
         f"  GPU: {run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader']) or 'none found'}",
         "", "PYTHON",
         f"  Version: {sys.version}",
         f"  Executable: {sys.executable}",
         "", "KEY LIBRARIES"]
    for p in KEY:
        try:
            L.append(f"  {p}: {metadata.version(p)}")
        except metadata.PackageNotFoundError:
            L.append(f"  {p}: not installed")
    L += ["", "GIT",
          f"  Commit: {run(['git', 'rev-parse', 'HEAD'])}",
          f"  Tag: {run(['git', 'describe', '--tags', '--abbrev=0'])}",
          f"  Uncommitted changes: {'yes' if run(['git', 'status', '--porcelain']) else 'no'}",
          "", "ALL INSTALLED PACKAGES"]
    L += sorted(f"  {d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    (out / "env_report.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:L.index("ALL INSTALLED PACKAGES")]))
    print("\nFull list written to outputs\\env_report.txt")


if __name__ == "__main__":
    main()