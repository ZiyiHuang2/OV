"""Launcher tests with mocked subprocesses; no claim of GPU execution."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest
from unittest.mock import patch
from dataclasses import asdict

from configs import resolve
from data import evaluation_identity
from encoder import sha256_file
import run_suite

class TestSuite(unittest.TestCase):
    def test_gated_resume_and_stale_target(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/"classes.json").write_text('["a","b"]')
            for i in range(3):
                (root/f"{i}.png").write_bytes(f"image{i}".encode())
                (root/f"{i}_mask.png").write_bytes(f"mask{i}".encode())
            manifest=root/"manifest.json"
            manifest.write_text(json.dumps({"test_classes":"classes.json","ignore_label":255,
                "val":[{"sample_id":str(i),"file_name":f"{i}.png","sem_seg_file_name":f"{i}_mask.png"} for i in range(3)]}))
            spec=root/"spec.json"; source={"test":True}; code={"fake":"test"}
            hashes={name:"a"*64 for name in ("backbone","head","bpe")}
            spec.write_text(json.dumps({"source_manifest":str(manifest),"source_audit":"dummy",
                "dinov3_repo":"dummy","backbone":"dummy","head":"dummy","bpe":"dummy","weights":hashes,
                "device":"cuda:0","workers":0,"batch_size":2,"epochs":15,"targets":[]}))
            output=root/"out"
            calls=[]
            def mock_run(argv,check):
                command=argv[2]
                def val(flag,default=None):
                    return argv[argv.index(flag)+1] if flag in argv else default
                out=Path(val("--output"));out.mkdir(parents=True)
                calls.append((command,str(out)))
                if command=="train":
                    name=val("--variant")
                    (out/"final.pt").write_bytes(name.encode())
                    lim=val("--limit")
                    r={"variant":asdict(resolve(name)),"source":source,"weights":hashes,"code":code,
                       "size":384,"rank":64,"seed":42,"batch_size":2,"epochs":int(val("--epochs")),
                       "limit":int(lim) if lim else None,"prompts":["a photo of a {}."],"lr":.001,
                       "qv_lr":.00001,"weight_decay":.01,"warmup":300,"device_type":"cuda","complete":True,
                       "step":3,"gradient_audit":{"1":{"head.adapter":{"missing":0,"max_norm":1.}}},
                       "final_sha256":sha256_file(out/"final.pt")}
                    (out/"train_report.json").write_text(json.dumps(r))
                else:
                    lim=val("--limit")
                    r={**evaluation_identity(Path(val("--manifest")),int(lim) if lim else None),
                       "dataset":val("--dataset-name"),"source":source,"weights":hashes,
                       "code":code,"checkpoint_sha256":sha256_file(Path(val("--checkpoint"))),
                       "size":384,"prompts":["a photo of a {}."],"mode":"whole","window":512,"stride":256,
                       "rotations":[0],"semantic_groups":None,"miou_percent":1.}
                    (out/"report.json").write_text(json.dumps(r))
            def run(phase):
                with patch.object(sys,"argv",["run_suite.py",phase,"--spec",str(spec),"--root",str(output),"--arms","A00","A03"]), \
                     patch.object(run_suite,"source_identity",return_value=source), \
                     patch.object(run_suite,"code_identity",return_value=code), \
                     patch.object(run_suite.subprocess,"run",side_effect=mock_run):
                    run_suite.main()
            with self.assertRaises(FileNotFoundError):run("main")
            run("preflight");self.assertEqual(len(calls),4)
            run("main");self.assertEqual(len(calls),8)
            run("main");self.assertEqual(len(calls),8)
            (root/"0.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):run("main")

class TestSummary(unittest.TestCase):
    def test_summary_refuses_changed_protocol(self):
        from summarize import compare,EVAL_KEYS,TRAIN_KEYS
        with TemporaryDirectory() as d:
            root=Path(d)
            source={"train_images":18076}
            for arm in ("A00","A03"):
                training={k:"same" for k in TRAIN_KEYS}
                training.update({"variant":{"name":arm},"limit":None,"source":source,"epochs":15,"batch_size":24})
                for ds,score in (("iSAID",81.),("DLRSD",20.)):
                    out=root/arm/"eval"/ds;out.mkdir(parents=True)
                    report={k:"same" for k in EVAL_KEYS}
                    report.update({"dataset":ds,"miou_percent":score,"limit":None,"readout":"adapted",
                                   "checkpoint_training":training,"checkpoint_sha256":arm,
                                   "checkpoint_completed_epochs":15,"checkpoint_seen_images":18076*15,"checkpoint_step":11310})
                    (out/"report.json").write_text(json.dumps(report))
            result=compare(root,["A00","A03"],["iSAID","DLRSD"])
            self.assertEqual(result["rows"][0]["external_macro_dataset_miou"],20.)
            p=root/"A03"/"eval"/"DLRSD"/"report.json"
            row=json.loads(p.read_text());row["target_data_sha256"]="changed";p.write_text(json.dumps(row))
            with self.assertRaises(ValueError):compare(root,["A00","A03"],["iSAID","DLRSD"])

if __name__=="__main__":unittest.main()
