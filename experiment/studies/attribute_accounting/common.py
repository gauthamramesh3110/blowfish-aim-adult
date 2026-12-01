"""Pure-stdlib study definitions and provenance, usable without JAX."""
import hashlib
import json
from pathlib import Path
import subprocess

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
BASE = "48f304e3efcf0f77eb4266b1e43e0957420ede1b"


def config():
    return json.loads((STUDY / "config.json").read_text(encoding="utf-8"))


def source_hashes():
    paths = list((ROOT / "experiment/mechanism").glob("*.py"))
    paths += list((ROOT / "experiment/evaluation").glob("*.py"))
    paths += list(STUDY.glob("*.py"))
    paths += list((ROOT / "experiment/checks").glob("*accounting*checks.py"))
    paths += [STUDY / "config.json", STUDY / "PROTOCOL.md", ROOT / "requirements.txt"]
    for dataset in config()["confirmation"]["datasets"]:
        owner = ROOT / "experiment/studies/policy_comparison" / dataset
        paths += [owner / "encoding.py", owner / "policy_spec.py"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(paths))}


def fingerprint():
    return hashlib.sha256(json.dumps(source_hashes(),sort_keys=True).encode()).hexdigest()


def output_dir(phase):
    return STUDY / "results" / phase / fingerprint()[:12]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def assert_baseline_unchanged():
    head = subprocess.check_output(["git", "rev-parse", "main"],cwd=ROOT,text=True).strip()
    if head != BASE:
        raise RuntimeError("main no longer matches the frozen baseline")
    tracked_core = ["experiment/mechanism/aim.py", "experiment/mechanism/pgm.py",
                    "experiment/mechanism/policy.py", "experiment/mechanism/data.py",
                    "experiment/evaluation/metrics.py"]
    for rel in tracked_core:
        original = subprocess.check_output(["git", "show", BASE+":"+rel],cwd=ROOT)
        # Git may normalize LF/CRLF in the baseline checkout.
        if original.replace(b"\r\n",b"\n") != (ROOT/rel).read_bytes().replace(b"\r\n",b"\n"):
            raise RuntimeError("baseline source changed: "+rel)
