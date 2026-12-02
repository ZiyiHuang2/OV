"""Read the existing split-manifest schema without importing legacy encoders."""
from pathlib import Path
from io import BytesIO
import json
import hashlib

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

# core sets sibling clip_dinov3 path for the audited source gate.
import core  # noqa: F401
from isaid_protocol import audit_isaid, check_external_source

class ManifestData(Dataset):
    def __init__(self,path,split,limit=None,hash_rows=False):
        self.path=Path(path).resolve()
        self.root=self.path.parent
        manifest=json.loads(self.path.read_text())
        class_file=self.root/manifest["train_classes" if split=="train" else "test_classes"]
        self.classes=json.loads(class_file.read_text())
        self.ignore=int(manifest["ignore_label"])
        if (not isinstance(self.classes,list) or not self.classes or
            not all(isinstance(c,str) and c.strip() for c in self.classes) or
            len(set(self.classes))!=len(self.classes) or 0<=self.ignore<len(self.classes)):
            raise ValueError("Invalid class vocabulary or ignore ID")
        self.rows=manifest[split][:limit]
        self.hash_rows=hash_rows
        ids=[r["sample_id"] for r in self.rows]
        if not ids or len(set(ids))!=len(ids) or any(not isinstance(i,str) or "\n" in i for i in ids):
            raise ValueError("Manifest requires unique, nonempty sample IDs")
        self.manifest_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.vocab_sha256=hashlib.sha256(class_file.read_bytes()).hexdigest()

    def __len__(self): return len(self.rows)

    def __getitem__(self,index):
        r=self.rows[index]
        image_bytes=(self.root/r["file_name"]).read_bytes()
        mask_bytes=(self.root/r["sem_seg_file_name"]).read_bytes()
        with Image.open(BytesIO(image_bytes)) as im:
            image=np.array(im.convert("RGB"))
        with Image.open(BytesIO(mask_bytes)) as im:
            mask=np.array(im,dtype=np.int64)
        if mask.shape!=image.shape[:2] or np.any((mask!=self.ignore)&((mask<0)|(mask>=len(self.classes)))):
            raise ValueError(f"Invalid image/mask pair {r['sample_id']}")
        digest=""
        if self.hash_rows:
            digest=hashlib.sha256(hashlib.sha256(image_bytes).digest()+hashlib.sha256(mask_bytes).digest()).hexdigest()
        return torch.from_numpy(image).permute(2,0,1),torch.from_numpy(mask),r["sample_id"],digest


def source_identity(manifest,cache):
    cache=Path(cache)
    cache.parent.mkdir(parents=True,exist_ok=True)
    report=audit_isaid(Path(manifest),cache)
    return {"manifest_sha256":report["source_manifest_sha256"],"data_sha256":report["data_sha256"],
            "classes":report["classes_by_id"],"train_images":report["train"]["images"],
            "val_images":report["val"]["images"]}


def evaluation_identity(path,limit=None):
    """Content-level identity for safely resuming a completed evaluation."""
    data=ManifestData(path,"val",limit)
    samples=hashlib.sha256(); content=hashlib.sha256()
    for row in data.rows:
        samples.update((row["sample_id"]+"\n").encode())
        image=(data.root/row["file_name"]).read_bytes()
        mask=(data.root/row["sem_seg_file_name"]).read_bytes()
        content.update(hashlib.sha256(hashlib.sha256(image).digest()+hashlib.sha256(mask).digest()).digest())
    return {"manifest_sha256":data.manifest_sha256,"vocab_sha256":data.vocab_sha256,
            "target_data_sha256":content.hexdigest(),"ordered_ids_sha256":samples.hexdigest(),
            "eval_classes":data.classes,"ignore_id":data.ignore,"images":len(data),"limit":limit}
