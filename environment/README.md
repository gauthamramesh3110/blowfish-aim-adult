# Rebuild the runtime

The observed research environment is Linux/WSL Ubuntu x86_64, Python3.14.4,
JAX/JAXlib0.11.2 on CPU, mbi1.1.0, NumPy2.5.4, SciPy1.18.1 and Pandas3.0.6.
`requirements-linux-cpu.lock.txt` is its observed `pip freeze --all` on Dec6;
it is not a wheel archive, a hash-locked distribution, or a cross-platform lock.

Use Linux or WSL Ubuntu. Native Windows JAX failed on the original machine.
With Python3.14 available:

```bash
python3.14 -m venv .venv-linux
. .venv-linux/bin/activate
python -m pip install -r environment/requirements-linux-cpu.lock.txt
python -B -m experiment.diagnostics.handoff_check
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
 BLOWFISH_JAX_CACHE=/tmp/aim-migration-check \
 python -B -m experiment.diagnostics.handoff_check --integration
```

Package installation needs network access; no offline wheels are included.
Exact Python3.14.4 best matches the pilot. Other platforms/package versions
need their own compatibility checks. Matching package numbers alone does not
guarantee bitwise-identical numerical fits on another CPU/OS.
The old pilot ran on CPUs0-3; choose available cores on the new machine and
record them rather than assuming four cores exist. Each concurrent process
needs a distinct cache. Do not copy an old venv or JAX cache.

The CLI wrapper only reads saved evidence and returns checks to stdout. In
contrast, running the frozen study's checks module directly with --integration
writes its validation.json; avoid overwriting that historical artifact.

For optional PDF regeneration, install `requirements-report.txt` in the same
environment (or a separate environment with the research prerequisites).
The builder supports `--font portable --output /tmp/report.pdf` and bundles
no Windows-only font requirement. Existing outputs are never overwritten.
Plot generation uses Matplotlib/Pillow from the main environment. PDF page
rendering needs system Poppler (`pdftoppm`, `pdfinfo`); existing PDFs and figures
can be read without rebuilding. The report's original builder is archived.
