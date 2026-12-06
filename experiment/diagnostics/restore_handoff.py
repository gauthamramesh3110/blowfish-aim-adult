"""Verify a transfer package and restore it without replacing existing work.

Standalone copy in the package: python restore.py --verify-only
python restore.py --target /new/path/blowfish-aim-adult
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()


def run(*args,cwd=None):
    return subprocess.run(list(args),cwd=cwd,check=True,text=True,capture_output=True)


def verify(package):
    if sys.version_info<(3,11): raise RuntimeError("Python 3.11+ is required")
    if not shutil.which("git"): raise RuntimeError("Git must be installed and on PATH")
    manifest=json.loads((package/"TRANSFER_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest.get("schema")!=1: raise RuntimeError("unsupported transfer schema")
    for rel,expected in manifest["payload_sha256"].items():
        path=(package/rel).resolve()
        if not path.is_relative_to(package) or not path.is_file():
            raise RuntimeError("missing or invalid package path: "+rel)
        if sha(path)!=expected: raise RuntimeError("payload checksum mismatch: "+rel)
    bundle=(package/manifest["bundle"]).resolve()
    if not bundle.is_relative_to(package): raise RuntimeError("invalid bundle path")
    # git bundle verify needs a repository, even for a standalone full bundle.
    with tempfile.TemporaryDirectory(prefix="aim-bundle-check-") as td:
        run("git","init","--bare",td)
        run("git","-C",td,"bundle","verify",str(bundle))
    heads=run("git","bundle","list-heads",str(bundle)).stdout
    for branch,commit in manifest["branches"].items():
        if f"{commit} refs/heads/{branch}" not in heads:
            raise RuntimeError("bundle branch missing or wrong: "+branch)
    return manifest,bundle


def main(package,target=None,verify_only=False):
    package=Path(package).resolve()
    if target is not None:
        supplied=Path(target).absolute()
        # Check before resolve, so an existing dangling symlink is also rejected.
        if os.path.lexists(supplied): raise FileExistsError("target already exists; nothing replaced: "+str(supplied))
        target=supplied.resolve()
        if target==package or target.is_relative_to(package):
            raise ValueError("restore outside the transfer package")
    manifest,bundle=verify(package)
    if verify_only:
        print(json.dumps(dict(verified=True,payload_files=len(manifest["payload_sha256"]),
                             branches=manifest["branches"]),indent=2));return
    if target is None: raise ValueError("--target is required unless --verify-only is used")
    target.parent.mkdir(parents=True,exist_ok=True)
    # Explicit LF-default checkout exercises the attributes on both Windows and Linux.
    run("git","clone","--config","core.autocrlf=false","--branch",manifest["active_branch"],str(bundle),str(target))
    for branch,commit in manifest["branches"].items():
        current=run("git","branch","--list",branch,cwd=target).stdout.strip()
        if not current: run("git","branch",branch,"origin/"+branch,cwd=target)
        actual=run("git","rev-parse","refs/heads/"+branch,cwd=target).stdout.strip()
        if actual!=commit: raise RuntimeError("restored branch mismatch: "+branch)
    run("git","fsck","--full",cwd=target)
    result=run(sys.executable,"-B","-m","experiment.diagnostics.handoff_check",cwd=target)
    print(result.stdout,end="")
    print("RESTORED "+str(target))
    print("Origin points to the local bundle. No GitHub changes or pushes were made.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",type=Path,default=Path(__file__).resolve().parent)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--target",type=Path);group.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    try: main(args.package,args.target,args.verify_only)
    except Exception as exc:
        print("RESTORE FAILED: "+str(exc),file=sys.stderr)
        if isinstance(exc,subprocess.CalledProcessError): print(exc.stderr,file=sys.stderr)
        raise SystemExit(1)
