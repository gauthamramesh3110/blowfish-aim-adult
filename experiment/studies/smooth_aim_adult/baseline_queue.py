"""Share the slower vanilla-Haney cases across idle CPU slots, without changing fits."""
import hashlib
import json
import os
from pathlib import Path
import time

from .run import ROOT, case_path, fit_cases, grid


def main():
    baseline = [case for case in grid() if case[2] == 'haney']
    locks = ROOT / 'results/locks'
    locks.mkdir(parents=True, exist_ok=True)
    slot = os.environ.get('SMOOTH_AIM_SLOT', '0')
    manifest = dict(slot=slot, pid=os.getpid(), affinity=sorted(os.sched_getaffinity(0)),
                    cache=os.environ.get('BLOWFISH_JAX_CACHE'),
                    orchestration_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    note='Execution scheduling only; frozen fit sources and cases unchanged.')
    (locks / f'slot-{slot}.json').write_text(json.dumps(manifest, indent=2) + '\n')
    while True:
        unfinished = [c for c in baseline if not case_path(*c).exists()]
        if not unfinished:
            print('All vanilla-Haney cases complete.', flush=True)
            return
        acquired = False
        for case in unfinished:
            lock = locks / case_path(*case).with_suffix('.lock').name
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.close(fd)
            acquired = True
            try:
                fit_cases([case])
            finally:
                lock.unlink()
            break
        if not acquired:
            time.sleep(5)


if __name__ == '__main__':
    main()
