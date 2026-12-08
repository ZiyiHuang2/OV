"""Four configurations, one frozen DINO.txt tower and exact A04 components."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ov_transfer"))
from configs import resolve
from core import TransferHead, cosine, map_grid, seeded
from cross_scale_match import CrossScaleMatch
from multiview import pull_global

ARMS={"N00":(False,False),"N01":(True,False),"N02":(False,True),"N03":(True,True)}


class NModel(nn.Module):
    def __init__(self, encoder, arm, size=384, rank=64):
        super().__init__()
        if arm not in ARMS or size%16 or size<=0 or rank<=0:
            raise ValueError("Invalid arm or patch-aligned geometry")
        if any(p.requires_grad for p in encoder.parameters()):
            raise ValueError("First-round N models require frozen visual/text encoder")
        self.encoder,self.arm,self.size=encoder,arm,size
        self.use_cross,self.use_alignment=ARMS[arm]
        self.head=TransferHead(resolve("A04"),encoder.dim,rank=rank)
        self.cross=seeded(lambda:CrossScaleMatch(encoder.dim,rank),701) if self.use_cross else None

    def encode(self, image, text):
        raw,layers,grid=self.encoder(image,self.size)
        # Match A04-P10's audited fp32 head exactly under BF16 backbone autocast.
        with torch.autocast(device_type=raw.device.type,enabled=False):
            raw=raw.float();layers=tuple(x.float() for x in layers);text=text.float()
            native=cosine(raw,text)
            base,_=self.head.adapter(raw,layers,False)
            score,_=self.head.interaction(base,text,grid)
            score=torch.lerp(score,native,self.head.anchor(score,native,grid))
        return {"base":base,"native":native,"score":score,"layers":layers,"grid":grid}

    def local_score(self, local, global_, text, box):
        if self.cross is None:
            return local["score"]
        with torch.autocast(device_type=text.device.type,enabled=False):
            return local["score"]+self.cross(local["base"],global_["base"],text.float(),
                         local["grid"],global_["grid"],box.float())

    def decode(self, state, text, output_size, score=None):
        with torch.autocast(device_type=text.device.type,enabled=False):
            scale=self.encoder.scale
            coarse=scale*(state["score"] if score is None else score)
            native=scale*state["native"]
            layers=state["layers"];grid=state["grid"]
            delta=self.head.decoder(coarse,native,text.float(),
                                    ((None,layers[-2]),(None,layers[-3])),grid)
            resize=lambda t:F.interpolate(t,output_size,mode="bilinear",align_corners=False)
            return resize(map_grid(coarse,grid))+resize(delta)

    def forward(self, global_image, local_image, text, box):
        g=self.encode(global_image,text)
        l=self.encode(local_image,text)
        gl=self.decode(g,text,global_image.shape[-2:])
        ll=self.decode(l,text,local_image.shape[-2:],self.local_score(l,g,text,box))
        # Identical fixed fusion for all four arms; only cross residual differs.
        fused=.5*(ll+pull_global(gl,box,ll.shape[-2:]))
        return {"global_logits":gl,"local_logits":ll,"fused_logits":fused,
                "global_visual":g["base"],"local_visual":l["base"]}

    def export(self):
        return {"head":self.head.state_dict(),
                "cross":self.cross.state_dict() if self.cross is not None else None}

    def restore(self,state):
        self.head.load_state_dict(state["head"],strict=True)
        if (state["cross"] is None)!=(self.cross is None):
            raise ValueError("Cross-match checkpoint mismatch")
        if self.cross is not None:
            self.cross.load_state_dict(state["cross"],strict=True)
