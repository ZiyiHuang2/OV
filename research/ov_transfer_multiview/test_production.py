"""Real task head tensor contract, synthetic encoder only (not pretrained CUDA)."""
import unittest
import torch
from test_nseries import FakeEncoder
from nmodel import NModel, ARMS
from multiview import normalized_box
from alignment import alignment_loss

class ProductionShape(unittest.TestCase):
    def test_all_arms(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                torch.manual_seed(42)
                enc=FakeEncoder(1024)
                torch.manual_seed(42)
                model=NModel(enc,arm,384,64)
                g=torch.rand(1,3,384,384)*255;l=torch.rand_like(g)*255
                t=torch.nn.functional.normalize(torch.randn(42,1024),dim=-1)
                box=normalized_box(50,80,256,256,512,640)[None]
                out=model(g,l,t,box)
                self.assertEqual(out["fused_logits"].shape,(1,42,384,384))
                loss=out["global_logits"].square().mean()+out["fused_logits"].square().mean()
                if model.use_alignment:
                    mass=torch.zeros(1,576,42);mass[:,:288,0]=1;mass[:,288:,1]=1
                    aux,_=alignment_loss(out["global_visual"],out["local_visual"],mass,mass,t,model.encoder.scale)
                    loss=loss+.1*aux
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters() if p.requires_grad))
                print(arm,"params",sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
if __name__=="__main__":
    unittest.main(verbosity=2)
