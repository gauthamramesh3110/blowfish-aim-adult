"""Load byte-pinned archived code without installing root-module replacements."""
import importlib
import sys
from experiment import mechanism


def load():
    key = __package__ + ".reference.adaptive_aim"
    if key in sys.modules:
        return sys.modules[key]
    saved = {}
    absent = object()
    try:
        for name in ("projection", "model_guard", "range_workload"):
            module = importlib.import_module(__package__ + ".reference." + name)
            full = "experiment.mechanism." + name
            saved[name] = (getattr(mechanism,name,absent),sys.modules.get(full,absent))
            setattr(mechanism,name,module)
            sys.modules[full] = module
        return importlib.import_module(key)
    finally:
        for name,(attr,entry) in saved.items():
            full = "experiment.mechanism."+name
            if attr is absent: delattr(mechanism,name)
            else: setattr(mechanism,name,attr)
            if entry is absent: sys.modules.pop(full,None)
            else: sys.modules[full]=entry
