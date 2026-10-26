"""Write freeze_manifest.json: SHA-256 of every file the test run depends on.

Run once at the freeze, before the test evaluation:
.venv\\Scripts\\python.exe src\\freeze_manifest.py
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from baselines import _dirs
from ingest import load_config

cfg = load_config("config.yaml")
dt, art = _dirs(cfg)
files = sorted(p for p in (art / "models").rglob("*") if p.is_file())
files += [art / "ngb_best.json", art / "preprocess.joblib",
          Path("config.yaml")]
files += sorted(Path("src").glob("*.py"))
man = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
       "seed": cfg["seed"], "files": {}}
for p in files:
    if p.exists():
        man["files"][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
Path("freeze_manifest.json").write_text(json.dumps(man, indent=2))
print(f"hashed {len(man['files'])} files; seed {cfg['seed']}")