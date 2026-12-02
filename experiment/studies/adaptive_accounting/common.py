"""Study identity and atomic JSON output, independent of JAX."""
import hashlib
import json
from pathlib import Path
from experiment.studies.attribute_accounting.common import assert_baseline_unchanged, BASE
STUDY=Path(__file__).resolve().parent
ROOT=STUDY.parents[2]


def config(): return json.loads((STUDY/"config.json").read_text())

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_hashes():
    paths=list((ROOT/"experiment/mechanism").glob("*.py"))
    paths+=list((ROOT/"experiment/mechanism/adaptive_accounting").rglob("*.py"))
    paths+=list((ROOT/"experiment/evaluation").glob("*.py"))
    paths+=list(STUDY.glob("*.py"))
    paths += [STUDY/"config.json",STUDY/"PROTOCOL.md",STUDY/"reference_sources.json",
              ROOT/"requirements.txt",ROOT/"experiment/studies/sweep.py",
              ROOT/"experiment/studies/attribute_accounting/common.py"]
    for dataset in config()["confirmation"]["datasets"]:
        owner=ROOT/"experiment/studies/policy_comparison"/dataset
        paths += [owner/"encoding.py",owner/"policy_spec.py"]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths))}

def fingerprint(): return hashlib.sha256(json.dumps(source_hashes(),sort_keys=True).encode()).hexdigest()

def output_dir(phase): return STUDY/"results"/phase/fingerprint()[:12]

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)
