"""Tracked source and installed environment identity for candidate runs."""
import importlib.metadata as md
import platform
import subprocess
import json

def identity(source,dataset):
    def git(*args):
        return subprocess.check_output(["git",*args],text=True).strip()
    if git("status","--porcelain","--untracked-files=no"):
        raise ValueError("Tracked repository changes")
    packages=sorted((d.metadata["Name"],d.version) for d in md.distributions())
    return json.loads(json.dumps({"dataset":dataset,"source":source,"commit":git("rev-parse","HEAD"),"python":platform.python_version(),"platform":platform.platform(),"packages":packages},allow_nan=False))
