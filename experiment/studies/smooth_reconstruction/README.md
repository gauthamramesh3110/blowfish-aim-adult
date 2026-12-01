# Smooth reconstruction pilot

Compare biased 1-D smooth measurements with equally regularized Haney
measurements before any AIM integration.

- [Result](RESULT.md)
- [Protocol](PROTOCOL.md)
- [Runner](run.py)
- [Saved-result analyzer and audit](analyze.py)
- [All numerical results and fixtures](results/full.json)

From the repository root:

```
.venv/Scripts/python.exe -B -m experiment.studies.smooth_reconstruction.run --check
.venv/Scripts/python.exe -B -m experiment.studies.smooth_reconstruction.run
.venv/Scripts/python.exe -B -m experiment.studies.smooth_reconstruction.analyze
```

This study uses NumPy/SciPy only. It does not run AIM or change mechanism files.
