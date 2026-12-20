"""Run the complete frozen Q-FORT training reproduction in one invocation.

This script is separate from both frozen training commits. It builds a clean
sibling workspace, verifies original archive and source fingerprints, creates
a fresh CPU environment, runs all three full matrices, audits their outputs,
and compares them to the original sealed archives. It never pushes raw data
or edits the original repository. A different operator/machine is preferred.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import zipfile

REPO = "https://github.com/WeyoriJoshua/QFORT.git"
CORE = {"python":"3.11.9", "numpy":"1.26.4", "pandas":"2.2.3",
        "sklearn":"1.5.2", "torch":"2.5.1+cpu", "pennylane":"0.40.0"}
COMMITS = {"v05":"5504349ae794cb09cc22cbc8d21a1f4ff31efa7c",
           "v06":"160dbdf133bc22e835bcfd491d6be6b20d980141"}
# Local CSV fingerprints and uploaded original ZIP hashes are from the
# sealed audit release. They are not publisher-authenticated checksums.
SOURCES = {
    "nf_cic_v2": {
        "version":"v05","csv":"NF-CSE-CIC-IDS2018-v2.csv",
        "record":"https://rdm.uq.edu.au/files/ce5161d0-ef9c-11ed-827d-e762de186848",
        "csv_hash":"16a545a3e139b2e85d08b1b7d9d40328c3689a49d0deaafce6dcf8d7b63e1257",
        "archive":"QFORT_v05_nf_cic_v2_20261218_140641_322.zip",
        "archive_hash":"733d6924d5057594eeb9fadfa16d37da28b3dd2b058d1035f9e5aec2aca7f87c","runs":500},
    "nf_ton_v2": {
        "version":"v05","csv":"NF-ToN-IoT-v2.csv",
        "record":"https://rdm.uq.edu.au/files/a4ad7080-ef9c-11ed-a964-b70596e96ad5",
        "csv_hash":"7751fb955ca50a2c113ec455eddd39ca23fcfa99eb1ab488c4526c43c2a20081",
        "archive":"QFORT_v05_nf_ton_v2_20261218_140641_322.zip",
        "archive_hash":"cc7c40cb35c0827ba4fa9393798ed8d24ed63f8337497c402435434c9a5b4642","runs":500},
    "nf_bot_v2": {
        "version":"v06","csv":"NF-BoT-IoT-v2.csv",
        "record":"https://rdm.uq.edu.au/files/b97fa3c0-ef9c-11ed-8007-832d3bc76ba8",
        "csv_hash":"a94465c84ee393609db43464bc48bf84d01d1a68d1fe5b858071bf935d2e7a1b",
        "archive":"QFORT_v06_nf_bot_v2_20261219_162241_182.zip",
        "archive_hash":"3091a63d64477e6a2569c4b61c2754ffd8a5e51d1063a525fd97e96fbcaaa670","runs":900},
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".part")
    temp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)


def locate(candidates, digest, label):
    unique=set()
    for p in candidates:
        p=Path(p).resolve()
        if p in unique or not p.is_file():
            continue
        unique.add(p)
        print(f"Hashing {label}: {p}",flush=True)
        if sha256(p)==digest:
            return p
    raise FileNotFoundError(f"No exact observed-hash match for {label}. Checked {len(unique)} candidate files.")


def find_inputs(original, args, datasets):
    out={}
    data=original/"data"
    archives=args.archive_dir.resolve() if args.archive_dir else original/"artifacts"
    for name in datasets:
        spec=SOURCES[name]
        explicit=getattr(args,{"nf_cic_v2":"cic_csv","nf_ton_v2":"ton_csv","nf_bot_v2":"bot_csv"}[name])
        csv_candidates=[explicit] if explicit else [data/"raw"/name/spec["csv"], *data.rglob(spec["csv"])]
        try:
            source=locate(csv_candidates,spec["csv_hash"],name+" source CSV")
        except FileNotFoundError as e:
            raise FileNotFoundError(f"{e} Official download: {spec['record']}. Extract exact CSV; use --{ {'nf_cic_v2':'cic','nf_ton_v2':'ton','nf_bot_v2':'bot'}[name]}-csv.") from e
        archive=locate([archives/spec["archive"],*archives.rglob("*"+spec["archive"])],
                       spec["archive_hash"],name+" original archive")
        out[name]=(source,archive)
    return out


def safe_extract(archive, dest):
    dest=Path(dest)
    if dest.exists():
        folders=list(dest.glob("*/manifest.json"))
        if len(folders)==1 and (folders[0].parent/"sha256.json").is_file():
            return folders[0].parent
        raise ValueError(f"Existing incomplete baseline extraction {dest}; remove only that extraction directory.")
    dest.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive) as z:
            seen=set()
            for info in z.infolist():
                p=PurePosixPath(info.filename.replace("\\","/"))
                if p.is_absolute() or ".." in p.parts or not p.parts or any(":" in x for x in p.parts):
                    raise ValueError("Unsafe archive member")
                if p in seen or (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Duplicate or symlink archive member")
                seen.add(p)
                # Compress-Archive on Windows can store backslashes; normalize
                # explicitly rather than relying on platform-specific extractall.
                target=dest.joinpath(*p.parts)
                if info.is_dir() or info.filename.endswith(("/", "\\")):
                    target.mkdir(parents=True,exist_ok=True)
                else:
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(info) as src, target.open("xb") as dst:
                        shutil.copyfileobj(src,dst)
        folders=list(dest.glob("*/manifest.json"))
        if len(folders)!=1 or not (folders[0].parent/"sha256.json").is_file():
            raise ValueError("Unexpected original archive layout")
        return folders[0].parent
    except Exception:
        shutil.rmtree(dest,ignore_errors=True)
        raise


def invoke(cmd, cwd, *, log=None, allowed=(0,), capture=False):
    cmd=[str(x) for x in cmd]
    environment=os.environ.copy()
    for k in ("PYTHONPATH","PYTHONHOME","PYTHONSTARTUP","PYTHONUSERBASE"):
        environment.pop(k,None)
    environment["PYTHONNOUSERSITE"]="1"
    environment["PYTHONUNBUFFERED"]="1"
    print("Executing:",subprocess.list2cmdline(cmd),flush=True)
    if capture:
        result=subprocess.run(cmd,cwd=cwd,env=environment,check=True,text=True,stdout=subprocess.PIPE)
        return result.stdout.strip()
    if log:
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open("a",encoding="utf-8") as f:
            f.write("\n$ "+subprocess.list2cmdline(cmd)+"\n");f.flush()
            proc=subprocess.Popen(cmd,cwd=cwd,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,encoding="utf-8",errors="replace")
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line,end="",flush=True);f.write(line);f.flush()
            code=proc.wait()
    else:
        code=subprocess.run(cmd,cwd=cwd,env=environment).returncode
    if code not in allowed:
        raise RuntimeError(f"Failed ({code}): {subprocess.list2cmdline(cmd)}")
    return code


def check_versions(python, root):
    probe=("import json,platform,numpy,pandas,torch,importlib.metadata as m;"
           "print(json.dumps(dict(python=platform.python_version(),numpy=numpy.__version__,"
           "pandas=pandas.__version__,torch=torch.__version__,sklearn=m.version('scikit-learn'),"
           "pennylane=m.version('pennylane'))))")
    found=json.loads(invoke([python,"-c",probe],root,capture=True).splitlines()[-1])
    if found!=CORE:
        raise RuntimeError(f"Core version mismatch: expected {CORE}, found {found}")
    return found


GIB = 1024**3
STORAGE_RESERVE = 12 * GIB


def storage_floor(source_sizes, storage_efficient=False):
    """Conservative planning floor; only one source copy lives in compact mode."""
    sizes = list(source_sizes)
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError("Expected nonempty source CSVs")
    return 2 * (max(sizes) if storage_efficient else sum(sizes)) + STORAGE_RESERVE


def require_space(location, required, label):
    free = shutil.disk_usage(location).free
    print(f"{label}: {free/GIB:.2f} GiB free; minimum allowance {required/GIB:.2f} GiB", flush=True)
    if free < required:
        raise RuntimeError(f"{label}: insufficient free space; need {required/GIB:.2f} GiB, "
                           f"have {free/GIB:.2f} GiB. No scientific settings changed.")


def active_storage_floor(source, copied):
    # Existing verified staged bytes are already reflected in available space.
    size = source.stat().st_size
    return 2 * size + STORAGE_RESERVE - (size if copied.is_file() else 0)


def completed_record(candidate, raw, spec, report):
    """Mark a dataset only after its sealed run, audit and comparison succeeded."""
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    run_manifest = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["observed_sha256"] != spec["csv_hash"] or
            run_manifest["source"]["observed_sha256"] != spec["csv_hash"] or
            report["cells"] != spec["runs"] or report["rounds"] != spec["runs"] * 25 or
            report["numeric_status"] not in ("PASS", "DISCREPANCY")):
        raise ValueError("Cannot mark completed run: source or comparison scope mismatch")
    return {"source_sha256": spec["csv_hash"],
            "import_manifest_sha256": sha256(raw / "manifest.json"),
            "candidate_inventory_sha256": sha256(candidate / "sha256.json"),
            "cells": report["cells"], "rounds": report["rounds"]}


def check_completion(marker, candidate, raw, spec):
    """Do not treat a marker alone as training evidence; the audit and comparison rerun."""
    record = json.loads(marker.read_text(encoding="utf-8"))
    expected = {"source_sha256": spec["csv_hash"],
                "import_manifest_sha256": sha256(raw / "manifest.json"),
                "candidate_inventory_sha256": sha256(candidate / "sha256.json"),
                "cells": spec["runs"], "rounds": spec["runs"] * 25}
    if record != expected:
        raise ValueError("Completed dataset marker mismatch; preserve the workspace for review")


def release_staged_csv(work, raw, source, spec):
    """Remove ONLY a verified, redundant CSV copy in the clean worktree.

    The original source, all caches, import manifests, audits and run outputs stay.
    Never unlink a symlink, junction-resolved path, hardlink or unexpected file.
    """
    target = raw / spec["csv"]
    if not target.exists():
        if target.is_symlink():
            raise ValueError("Unexpected broken link at staged CSV")
        return
    if (not target.is_file() or target.is_symlink() or target.resolve() != target.absolute()
            or work.resolve() not in target.resolve().parents
            or target.samefile(source) or target.stat().st_nlink != 1):
        raise ValueError("Refusing to remove an unsafe or non-independent staged CSV")
    if sha256(target) != spec["csv_hash"] or sha256(source) != spec["csv_hash"]:
        raise ValueError("Refusing to release copy: source/copy fingerprint mismatch")
    released = target.stat().st_size
    target.unlink()
    print(f"Released verified redundant CSV copy ({released/GIB:.2f} GiB); original preserved: {source}",
          flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,help="Fresh sibling folder; use --resume to resume same path.")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--storage-efficient",action="store_true",
                   help="Stage one dataset at a time; release only the verified redundant CSV copy after audit/comparison. Retains all runs and caches.")
    p.add_argument("--archive-dir",type=Path)
    p.add_argument("--cic-csv",type=Path)
    p.add_argument("--ton-csv",type=Path)
    p.add_argument("--bot-csv",type=Path)
    p.add_argument("--mode",choices=["all","bot"],default="all",
                   help="all=1,900 cells; bot=900 locked-source cells only, explicitly partial.")
    args=p.parse_args()
    if platform.python_version()!=CORE["python"]:
        p.error("Use the original Python 3.11.9 interpreter (.venv_qfort or py -3.11); no silent version substitution.")
    original=Path(__file__).resolve().parents[1]
    if not (original/".git").exists():
        p.error("Run this tool from the Q-FORT Git checkout.")
    datasets=list(SOURCES) if args.mode=="all" else ["nf_bot_v2"]
    inputs=find_inputs(original,args,datasets)
    now=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    work=(args.workspace or original.parent/f"QFORT_independent_{now}").resolve()
    if work==original or original in work.parents:
        p.error("Reproduction workspace must be outside the original repository.")
    if args.resume and not args.workspace:
        p.error("--resume requires the exact prior --workspace path.")
    sizes = [source.stat().st_size for source, _ in inputs.values()]
    # Full mode reserves all simultaneous copies; storage-efficient mode reserves
    # the peak single-source copy plus the identical conservative margin.
    disk_root=work if work.exists() else work.parent
    if not args.resume:
        try:
            require_space(disk_root, storage_floor(sizes, args.storage_efficient),
                          "Storage-efficient preflight" if args.storage_efficient else "Full-storage preflight")
        except RuntimeError as exc:
            p.error(str(exc))
    print("Independent workspace:",work,flush=True)
    if not args.resume:
        work.mkdir(parents=True,exist_ok=False)
    elif not work.is_dir():
        p.error("Resume workspace missing.")
    logs=work/"logs"; evidence=work/"aggregate_evidence";evidence.mkdir(exist_ok=True)
    # Preserve the exact comparator/launcher used; no reading training inputs from original caches.
    comparator=Path(__file__).with_name("compare_independent_runs.py")
    provenance={"mode":args.mode,"planned_datasets":datasets,"expected_cells":sum(SOURCES[d]["runs"] for d in datasets),
                "commits":COMMITS,"input_fingerprints":{d:{"csv_sha256":SOURCES[d]["csv_hash"],"original_archive_sha256":SOURCES[d]["archive_hash"]} for d in datasets},
                "launcher_sha256":sha256(__file__),"comparator_sha256":sha256(comparator),
                "host_system":platform.system(),"host_release":platform.release(),"machine":platform.machine(),
                "processor":platform.processor(),"operator_note":"Clean environment on executing machine; independent operator and hardware not verified.",
                "publication_eligible":False}
    if args.storage_efficient:
        provenance["storage_strategy"] = "sequential_verified_copy_release"
    plan=work/"plan.json"
    if args.resume:
        if json.loads(plan.read_text(encoding="utf-8"))!=provenance:
            raise ValueError("Resume plan changed; use a new workspace.")
    else:
        write_json(plan,provenance)
    def run(cmd,cwd,log,allowed=(0,)):
        return invoke(cmd,cwd,log=logs/log,allowed=allowed)
    checkout=work/"source"
    if not checkout.exists():
        run(["git","clone","--no-checkout",REPO,checkout],work,"clone.log")
    env=work/".venv_independent"
    py=env/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    environment_ready=work/"environment_ready.json"
    if not environment_ready.exists():
        if env.exists() and not args.resume:
            raise FileExistsError(env)
        run([sys.executable,"-m","venv",env],work,"environment.log")
        run([py,"-m","pip","install","--index-url","https://download.pytorch.org/whl/cpu","torch==2.5.1"],
            work,"environment.log")
        # Install requirements using a detached worktree below, then freeze.
    versions=sorted({SOURCES[d]["version"] for d in datasets})
    roots={}
    for version in versions:
        root=work/version;roots[version]=root
        if not root.exists():
            run(["git","-C",checkout,"worktree","add","--detach",root,COMMITS[version]],work,"clone.log")
        head=invoke(["git","rev-parse","HEAD"],root,capture=True)
        dirty=invoke(["git","status","--porcelain","--untracked-files=no"],root,capture=True)
        if head!=COMMITS[version] or dirty:
            raise RuntimeError("Frozen worktree mismatch or tracked modifications.")
    if not environment_ready.exists():
        for version in versions:
            run([py,"-m","pip","install","-r","requirements-quantum.txt"],roots[version],"environment.log")
        found=check_versions(py,work)
        freeze=invoke([py,"-m","pip","freeze"],work,capture=True)
        (evidence/"pip_freeze.txt").write_text(freeze+"\n",encoding="utf-8")
        write_json(environment_ready,{"core":found,"freeze_sha256":sha256(evidence/"pip_freeze.txt")})
    else:
        check_versions(py,work)
        current=invoke([py,"-m","pip","freeze"],work,capture=True)
        if current.strip()!=(evidence/"pip_freeze.txt").read_text(encoding="utf-8").strip():
            raise ValueError("Resume environment has changed.")
    for version in versions:
        root=roots[version]
        marker=work/f"preflight_{version}.json"
        if not marker.exists():
            run([py,"-m","pytest","-q"],root,f"preflight_{version}.log")
            smoke=work/f"smoke_{version}"
            cmd=[py,"-m",f"qfort.{version}.runner","--synthetic","--out",smoke]
            if smoke.exists():cmd.append("--resume")
            run(cmd,root,f"preflight_{version}.log")
            cmd=[py,"-m",f"qfort.{version}.audit","--run",smoke]
            if version=="v06":cmd+=["--out",work/f"smoke_{version}_audit"]
            run(cmd,root,f"preflight_{version}.log")
            write_json(marker,{"tests_and_smoke":"PASS","scientific_evidence":False})
    results=[]
    for name in datasets:
        source,archive=inputs[name]
        spec=SOURCES[name];version=spec["version"];root=roots[version]
        raw=root/"data"/"raw"/name
        candidate=work/"runs"/name
        completion=work/"storage_completed"/f"{name}.json"
        finished=args.storage_efficient and completion.is_file()
        if finished:
            check_completion(completion,candidate,raw,spec)
            print(f"{name}: previously completed sealed training; repeating audit/comparison only.",flush=True)
        else:
            if args.storage_efficient:
                require_space(work,active_storage_floor(source,raw/spec["csv"]),f"{name} staging preflight")
            if not (raw/"manifest.json").exists():
                # Supplied hash is the prior experiment's observed digest, not publisher authentication.
                run([py,"-m","qfort.data","import","--dataset",name,"--file",source,"--sha256",spec["csv_hash"]],
                    root,f"{name}_training.log")
            run([py,"-m","qfort.data","verify","--dataset",name],root,f"{name}_training.log")
            if sha256(raw/spec["csv"])!=spec["csv_hash"]:
                raise ValueError("Imported source fingerprint mismatch.")
            candidate.parent.mkdir(exist_ok=True)
            cmd=[py,"-m",f"qfort.{version}.runner","--dataset",name,"--out",candidate]
            if candidate.exists():cmd.append("--resume")
            run(cmd,root,f"{name}_training.log")
        cmd=[py,"-m",f"qfort.{version}.audit","--run",candidate]
        if version=="v06":cmd+=["--out",work/"score_audits"/name]
        run(cmd,root,f"{name}_audit.log")
        baseline=safe_extract(archive,work/"baseline"/name)
        # Candidate and baseline full private files remain outside the public package.
        dest=evidence/name
        if dest.exists():
            # Recompute on resume; preserve previous comparison instead of overwriting it.
            dest.rename(work/f"prior_comparison_{name}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}")
        run([py,comparator,"--baseline",baseline,"--candidate",candidate,"--out",dest],
            work,f"{name}_comparison.log",allowed=(0,2))
        report=json.loads((dest/"comparison.json").read_text(encoding="utf-8"))
        results.append(report)
        if args.storage_efficient:
            if report["dataset"] != name:
                raise ValueError("Unexpected dataset in comparison")
            record = completed_record(candidate,raw,spec,report)
            if finished and json.loads(completion.read_text(encoding="utf-8")) != record:
                raise ValueError("Completed dataset record changed after comparison")
            # Commit the completion marker before release; interrupted release can
            # be retried without rerunning training. Full audits always run on resume.
            write_json(completion,record)
            release_staged_csv(work,raw,source,spec)
        # Keep original training replay states for further independent verification.
    verdict={"protocol":provenance,"retrained_cells":sum(r["cells"] for r in results),
             "retrained_rounds":sum(r["rounds"] for r in results),
             "datasets":[{"dataset":r["dataset"],"numeric_status":r["numeric_status"],
                          "cells":r["cells"],"failures":r["failures"]} for r in results],
             "full_scope":args.mode=="all",
             "status":"PASS_NUMERICAL_REPRODUCTION" if all(r["numeric_status"]=="PASS" for r in results) else "DISCREPANCIES_REQUIRE_REVIEW",
             "publication_eligible":False}
    write_json(evidence/"reproduction_verdict.json",verdict)
    # Public package excludes private paths, raw CSVs, archives, arrays and logs.
    for version in versions:
        shutil.copyfile(work/f"preflight_{version}.json", evidence/f"preflight_{version}.json")
    package=work/"QFORT_independent_aggregate_evidence.zip"
    with zipfile.ZipFile(package,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for file in sorted(evidence.rglob("*")):
            if file.is_file():
                z.write(file,file.relative_to(evidence).as_posix())
    print(json.dumps(verdict,indent=2),flush=True)
    print("Upload ONLY aggregate evidence for review:",package,flush=True)
    print("Aggregate ZIP SHA-256:",sha256(package),flush=True)
    return 0 if verdict["status"]=="PASS_NUMERICAL_REPRODUCTION" else 2


if __name__=="__main__":
    raise SystemExit(main())
