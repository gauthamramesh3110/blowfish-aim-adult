"""Small shared helpers for loading a study and checkpointing readable JSON."""
import importlib
import json
import time
from pathlib import Path

from experiment.mechanism import pgm, policy
from experiment.mechanism.data import encode


def load_dataset(dataset, study="policy_comparison"):
    """Load one dataset declaration from an explicit owning study."""
    root = f"experiment.studies.{study}.{dataset}"
    encoding = importlib.import_module(f"{root}.encoding")
    policy_spec = importlib.import_module(f"{root}.policy_spec")
    records, domain = encode(encoding)
    thresholds = dict(policy_spec.THRESHOLDS)
    policy.validate(domain, thresholds)
    return pgm.dataset(records, domain), domain, thresholds


def run_cases(cases, result, out, key, execute, describe):
    """Run, checkpoint, and report every unfinished explicit study case."""
    cases = list(cases)
    complete = {key(row) for row in result["runs"]}
    started = time.time()
    for case in cases:
        if key(case) in complete:
            continue
        row = execute(case)
        result["runs"].append(row)
        save(out, result)
        print(f"[{len(result['runs']):>3}/{len(cases)} "
              f"{time.time()-started:6.0f}s] {describe(case, row)}", flush=True)
    return time.time() - started


def metadata(domain, thresholds):
    return {
        "dataset": domain.name,
        "domain": dict(zip(domain.names, domain.sizes)),
        "encoding": {
            name: {"lower": bins[0], "upper": bins[1], "width": bins[2]}
            for name, bins in zip(domain.names, domain.bins) if bins is not None
        },
        "thresholds": dict(thresholds),
    }


def save(path, result):
    """Atomically write a small, pretty-printed sweep document."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def start(path, template, resume):
    """Start a document or resume only an exactly matching sweep definition."""
    path = Path(path)
    if not resume:
        save(path, template)
        return template
    if not path.exists():
        raise FileNotFoundError(f"cannot resume missing checkpoint: {path}")
    saved = json.loads(path.read_text(encoding="utf-8"))
    expected = {key: value for key, value in template.items() if key != "runs"}
    actual = {key: value for key, value in saved.items() if key != "runs"}
    if actual != expected:
        raise ValueError("cannot resume: sweep definition differs from checkpoint")
    return saved
