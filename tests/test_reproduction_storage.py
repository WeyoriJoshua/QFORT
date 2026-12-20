"""Storage-control tests. These simulate execution; no model training is asserted."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "tools/run_independent_reproduction.py"
spec = importlib.util.spec_from_file_location("reproduction_launcher", SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class TestStorage(unittest.TestCase):
    def test_floor(self):
        self.assertEqual(m.storage_floor([3*m.GIB, 2*m.GIB, 6*m.GIB]),34*m.GIB)
        self.assertEqual(m.storage_floor([3*m.GIB, 2*m.GIB, 6*m.GIB],True),24*m.GIB)
        with self.assertRaises(ValueError):
            m.storage_floor([])

    def test_exact_copy_release_and_wrong_hash_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            original=root/"original.csv"; original.write_bytes(b"original data")
            work=root/"workspace"; raw=work/"v05/data/raw/corpus"; raw.mkdir(parents=True)
            target=raw/"copy.csv"
            s={"csv":target.name,"csv_hash":m.sha256(original)}
            shutil.copyfile(original,target)
            m.release_staged_csv(work,raw,original,s)
            self.assertFalse(target.exists())
            self.assertEqual(original.read_bytes(),b"original data")
            target.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                m.release_staged_csv(work,raw,original,s)
            self.assertTrue(target.exists())

    def test_reject_original_and_hardlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); work=root/"workspace"; raw=work/"raw"; raw.mkdir(parents=True)
            original=root/"copy.csv"; original.write_bytes(b"original")
            target=raw/"copy.csv"
            s={"csv":target.name,"csv_hash":m.sha256(original)}
            os.link(original,target)
            with self.assertRaises(ValueError):
                m.release_staged_csv(work,raw,original,s)
            self.assertTrue(target.exists() and original.exists())
            with self.assertRaises(ValueError):
                m.release_staged_csv(work,root,original,s)
            self.assertTrue(original.exists())

    def test_marker_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); candidate=root/"run"; raw=root/"raw"
            candidate.mkdir();raw.mkdir()
            s={"csv_hash":"abc","runs":500}
            m.write_json(raw/"manifest.json",{"observed_sha256":"abc"})
            m.write_json(candidate/"manifest.json",{"source":{"observed_sha256":"abc"}})
            m.write_json(candidate/"sha256.json",{"metrics.csv":"dummy"})
            r={"cells":500,"rounds":12500,"numeric_status":"PASS"}
            marker=root/"done.json"
            m.write_json(marker,m.completed_record(candidate,raw,s,r))
            m.check_completion(marker,candidate,raw,s)
            with self.assertRaises(ValueError):
                m.completed_record(candidate,raw,s,{**r,"cells":499})
            m.write_json(candidate/"sha256.json",{"metrics.csv":"changed"})
            with self.assertRaises(ValueError):
                m.check_completion(marker,candidate,raw,s)

    def test_mocked_full_scope_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            original=root/"repo"; tools=original/"tools"; tools.mkdir(parents=True)
            (original/".git").mkdir()
            script=tools/SCRIPT.name; shutil.copyfile(SCRIPT,script)
            (tools/"compare_independent_runs.py").write_text("fake comparison fixture")
            work=root/"fresh"
            sources={}; inputs={}
            # Test doubles only: keep exact real matrix counts in the orchestration.
            for name, frozen in m.SOURCES.items():
                csv=original/f"{name}.csv";csv.write_text(name)
                archive=original/f"{name}.zip";archive.write_text("fake")
                sources[name]={**frozen,"csv":csv.name,"csv_hash":m.sha256(csv)}
                inputs[name]=(csv,archive)
            calls=[]; fail={"nf_ton_v2":True}

            def invoke(cmd,cwd,**kwargs):
                cmd=list(map(str,cmd)); cwd=Path(cwd)
                if kwargs.get("capture"):
                    if cmd[:2]==["git","rev-parse"]: return m.COMMITS[cwd.name]
                    if cmd[:2]==["git","status"]: return ""
                    if "freeze" in cmd: return "fixture==1"
                    raise AssertionError(cmd)
                if cmd[0]=="git":
                    if cmd[1]=="clone": Path(cmd[-1]).mkdir()
                    elif "worktree" in cmd: Path(cmd[-2]).mkdir()
                    else: raise AssertionError(cmd)
                    return 0
                if "-m" in cmd:
                    module=cmd[cmd.index("-m")+1]
                    if module=="venv": Path(cmd[-1]).mkdir()
                    elif module=="qfort.data":
                        name=cmd[cmd.index("--dataset")+1]; raw=cwd/"data/raw"/name
                        target=raw/sources[name]["csv"]
                        if "import" in cmd:
                            calls.append(("import",name)); raw.mkdir(parents=True)
                            shutil.copyfile(inputs[name][0],target)
                            m.write_json(raw/"manifest.json",{"observed_sha256":sources[name]["csv_hash"]})
                        else: assert m.sha256(target)==sources[name]["csv_hash"]
                    elif module.endswith(".runner"):
                        if "--synthetic" in cmd: return 0
                        name=cmd[cmd.index("--dataset")+1]; calls.append(("training",name))
                        candidate=Path(cmd[cmd.index("--out")+1]);candidate.mkdir(exist_ok=True)
                        m.write_json(candidate/"manifest.json",{"source":{"observed_sha256":sources[name]["csv_hash"]}})
                        m.write_json(candidate/"sha256.json",{"fixture":"sealed"})
                    elif module.endswith(".audit"):
                        if "--run" in cmd:
                            candidate=Path(cmd[cmd.index("--run")+1])
                            if candidate.name in sources: calls.append(("audit",candidate.name))
                    return 0
                if cmd[1].endswith("compare_independent_runs.py"):
                    name=Path(cmd[cmd.index("--candidate")+1]).name
                    calls.append(("compare",name))
                    # An interrupted comparison must NOT release its copied input.
                    if fail.get(name): fail[name]=False;raise RuntimeError("mock interruption")
                    out=Path(cmd[cmd.index("--out")+1])
                    m.write_json(out/"comparison.json",{"dataset":name,"cells":sources[name]["runs"],
                        "rounds":25*sources[name]["runs"],"numeric_status":"PASS","failures":{}})
                    return 0
                raise AssertionError(cmd)

            with patch.object(m,"__file__",str(script)), patch.object(m,"SOURCES",sources), \
                 patch.object(m.platform,"python_version",return_value=m.CORE["python"]), \
                 patch.object(m,"find_inputs",return_value=inputs), \
                 patch.object(m,"require_space"), patch.object(m,"check_versions",return_value=m.CORE), \
                 patch.object(m,"safe_extract",side_effect=lambda archive,dest:dest), \
                 patch.object(m,"invoke",side_effect=invoke):
                argv=[str(script),"--workspace",str(work),"--storage-efficient"]
                with patch.object(sys,"argv",argv):
                    with self.assertRaisesRegex(RuntimeError,"mock interruption"):m.main()
                cic=work/"v05/data/raw/nf_cic_v2"/sources["nf_cic_v2"]["csv"]
                ton=work/"v05/data/raw/nf_ton_v2"/sources["nf_ton_v2"]["csv"]
                self.assertFalse(cic.exists());self.assertTrue(ton.exists())
                with patch.object(sys,"argv",argv+["--resume"]):
                    self.assertEqual(m.main(),0)
                self.assertEqual(calls.count(("training","nf_cic_v2")),1)
                self.assertEqual(calls.count(("audit","nf_cic_v2")),2)
                self.assertEqual(calls.count(("import","nf_cic_v2")),1)
                self.assertTrue(all(path[0].is_file() for path in inputs.values()))
                for name,s in sources.items():
                    self.assertFalse((work/s["version"]/"data/raw"/name/s["csv"]).exists())
                    self.assertTrue((work/"runs"/name/"sha256.json").exists())
                verdict=json.loads((work/"aggregate_evidence/reproduction_verdict.json").read_text())
                self.assertEqual(verdict["retrained_cells"],1900)
                self.assertEqual(verdict["retrained_rounds"],47500)
                self.assertTrue(verdict["full_scope"])
                self.assertTrue((work/"QFORT_independent_aggregate_evidence.zip").exists())


if __name__=="__main__":
    unittest.main()
