"""Audited DINO.txt dense readout; local, hash-verified weights only.

Official dense notebook selects the third get_class_and_patch_tokens return
(raw backbone patches) and the second half of the text vector. The two
additional vision head blocks are therefore not on the dense scoring path.
"""
from pathlib import Path
from contextlib import nullcontext
import hashlib
import subprocess
import sys

import torch
from torch import nn
from torch.nn import functional as F

UPSTREAM_SHA = "6876159a11b4df116f30f667f8c9888617df0751"
LAYERS = (5,11,17,23)  # ViT-L/16, zero-indexed; same-grid, not FPN scales.
PROMPTS = ("a photo of a {}.",)


def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20),b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_file(path, expected):
    actual=sha256_file(path)
    if actual!=expected.lower():
        raise ValueError(f"SHA256 mismatch: {path}: {actual}")
    return actual


class QVDelta(nn.Module):
    """Full-rank weight deltas for Q and V only; original K and bias stay frozen.

    Calls the original linear (including DINO's K bias mask) unchanged, then
    adds deltas. Unlike gradient masking, AdamW cannot decay the frozen K.
    """
    def __init__(self, base):
        super().__init__()
        if not isinstance(base,nn.Linear) or base.out_features!=3*base.in_features:
            raise ValueError("Expected the pinned fused QKV linear")
        self.base=base.requires_grad_(False)
        self.in_features=base.in_features
        self.out_features=base.out_features
        self.delta=nn.Parameter(base.weight.new_zeros(2*self.in_features,self.in_features))

    def forward(self,x):
        q,v=F.linear(x,self.delta).chunk(2,-1)
        return self.base(x)+torch.cat((q,torch.zeros_like(q),v),-1)


class DenseEncoder(nn.Module):
    def __init__(self, backbone, text_model, tokenizer, scale, *, tune_qv=False, layers=LAYERS):
        super().__init__()
        self.backbone=backbone
        self.text_model=text_model
        self.tokenizer=tokenizer
        self.layers=tuple(layers)
        self.dim=int(backbone.embed_dim)
        self.patch=int(backbone.patch_size)
        if self.patch!=16 or len(self.layers)!=4 or self.layers[-1]!=len(backbone.blocks)-1:
            raise ValueError("Unexpected dense backbone contract")
        self.register_buffer("scale",scale.detach().float().reshape(()).exp().clamp(1.,100.))
        self.register_buffer("mean",torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer("std",torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.requires_grad_(False)
        self.qv_names=[]
        if tune_qv:
            for index in range(len(backbone.blocks)-2,len(backbone.blocks)):
                block=backbone.blocks[index]
                block.attn.qkv=QVDelta(block.attn.qkv)
                self.qv_names.append(f"backbone.blocks.{index}.attn.qkv.delta")
        self.eval()

    def train(self,mode=True):
        # Pin encoder inference behavior, including frozen dropout/stochastic depth.
        super().train(False)
        return self

    def preprocess(self,images,size):
        if images.ndim!=4 or images.shape[1]!=3 or size<=0 or size%self.patch:
            raise ValueError("Expected BCHW RGB and a positive patch-aligned size")
        rgb=F.interpolate(images.float()/255.,(size,size),mode="bilinear",align_corners=False,antialias=True)
        return (rgb-self.mean)/self.std

    def forward(self,images,size):
        # Gradient tracking only if real Q/V deltas can receive gradients.
        ctx=nullcontext() if self.qv_names and torch.is_grad_enabled() else torch.no_grad()
        with ctx:
            features=self.backbone.get_intermediate_layers(self.preprocess(images,size),
                                                          n=list(self.layers),norm=True)
        features=tuple(x.float() for x in features)
        grid=(size//self.patch,)*2
        if len(features)!=4 or any(x.shape!=(len(images),grid[0]*grid[1],self.dim) for x in features):
            raise ValueError("Unexpected DINO intermediate tensor contract")
        return features[-1],features,grid

    @torch.no_grad()
    def text_features(self,classes,prompts=PROMPTS):
        if not classes or not prompts or len(set(classes))!=len(classes):
            raise ValueError("Expected nonempty unique text vocabulary")
        # Chunk the text encoder, particularly for prompt ensembles.
        strings=[p.format(c) for c in classes for p in prompts]
        chunks=[]
        for i in range(0,len(strings),32):
            tokens=self.tokenizer.tokenize(strings[i:i+32]).to(self.mean.device)
            x=self.text_model(tokens).float()
            if x.ndim!=2 or x.shape[1]!=2*self.dim:
                raise ValueError("DINO.txt dense text must have two equal halves")
            chunks.append(F.normalize(x[:,self.dim:],dim=-1,eps=1e-6))
        return F.normalize(torch.cat(chunks).reshape(len(classes),len(prompts),self.dim).mean(1),dim=-1,eps=1e-6)


def load_encoder(repo,backbone_path,head_path,bpe_path,hashes,tune_qv=False):
    repo=Path(repo).resolve()
    sha=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if sha!=UPSTREAM_SHA or subprocess.check_output(["git","-C",str(repo),"status","--porcelain","--untracked-files=no"],text=True).strip():
        raise ValueError(f"Use an unmodified DINOv3 checkout at {UPSTREAM_SHA}")
    for label,path in (("backbone",backbone_path),("head",head_path),("bpe",bpe_path)):
        check_file(path,hashes[label])
    sys.path.insert(0,str(repo))
    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
    import dinov3
    if not Path(dinov3.__file__).resolve().is_relative_to(repo):
        raise RuntimeError("Imported DINOv3 from another installation")
    model,tokenizer=dinov3_vitl16_dinotxt_tet1280d20h24l(pretrained=False,bpe_path_or_url=str(Path(bpe_path).resolve()))
    backbone=model.visual_model.backbone
    backbone.load_state_dict(torch.load(backbone_path,map_location="cpu",weights_only=True),strict=True)
    state=torch.load(head_path,map_location="cpu",weights_only=True)
    # Unlike upstream strict=False, validate every non-backbone tensor and disallow
    # hidden replacement of SHA-verified backbone weights.
    backbone_prefix="visual_model.backbone."
    original=model.state_dict()
    expected={k for k in original if not k.startswith(backbone_prefix)}
    actual={k for k in state if not k.startswith(backbone_prefix)}
    if expected!=actual:
        raise ValueError(f"DINO.txt head checkpoint mismatch: missing={sorted(expected-actual)} extra={sorted(actual-expected)}")
    for key,value in state.items():
        if key.startswith(backbone_prefix) and (key not in original or not torch.equal(value,original[key])):
            raise ValueError(f"Head checkpoint tries to replace verified backbone: {key}")
    model.load_state_dict({k:v for k,v in state.items() if k in expected},strict=False)
    del state,original
    if backbone.embed_dim!=1024 or len(backbone.blocks)!=24 or model.visual_model.patch_token_layer!=1:
        raise ValueError("Expected official ViT-L/16 DINO.txt final raw-patch path")
    return DenseEncoder(backbone,model.text_model,tokenizer,model.logit_scale,tune_qv=tune_qv)
