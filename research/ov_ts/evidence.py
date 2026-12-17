"""E and X families. All operations before the final decision are class-independent."""
import torch
from torch import nn
import torch.nn.functional as F

from core import LayerAdapter, map_grid, cosine, zero_linear
from spatial_ops import DetailResidual, SpatialReadout
from variants import E_CONFIGS, EvidenceConfig
from multiview import pull_global


def resize(x, size):
    return F.interpolate(x, size, mode="bilinear", align_corners=False)


def neighborhood(x):
    b, c, h, w = x.shape
    return F.unfold(x, 3, padding=1).reshape(b, c, 9, h, w)


def geometric_weights(phase, valid):
    """align_corners=False bilinear offsets on the 4x subgrid, plus 5% exploration.

    Missing edge neighbors are folded into border pixels. All legal offsets
    retain positive mass so evidence can override the geometric preference.
    """
    h, w = valid.shape[-2:]
    y, x = phase.repeat(1, h//4, w//4)*0.5
    oy = (torch.arange(h, device=y.device)//4)[:, None]
    ox = (torch.arange(w, device=x.device)//4)[None, :]
    y = (oy+y).clamp(0, h//4-1)-oy
    x = (ox+x).clamp(0, w//4-1)-ox
    offsets = torch.arange(-1, 2, device=y.device)[:, None, None]
    wy = (1-(y-offsets).abs()).clamp_min(0)
    wx = (1-(x-offsets).abs()).clamp_min(0)
    kernel = (wy[:, None]*wx[None, :]).reshape(1, 9, h, w)
    return 0.95*kernel + 0.05*valid/valid.sum(1, keepdim=True)


class Affiliation(nn.Module):
    """Predict 16 subcell kernels per anchor. Nine offsets, no dense [P,N]."""
    def __init__(self, dim, geometric_prior=False, operator="legacy"):
        super().__init__()
        self.geometric_prior = geometric_prior
        # Each anchor emits 4x4 distinct 8-D descriptors. PixelShuffle only
        # rearranges channels. RGB and phase supply local edge/offset evidence.
        self.structure = nn.Sequential(nn.Conv2d(dim*2, 64, 1), nn.GELU(),
                                       nn.Conv2d(64, 16*8, 1), nn.PixelShuffle(4))
        self.operator = operator
        if operator == "legacy":
            self.mix = nn.Sequential(nn.Conv2d(13, 32, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(32, 9, 3, padding=1))
        else:
            self.mix = SpatialReadout(operator)
        phase = (torch.arange(4)+.5)/2-1
        self.register_buffer("phase", torch.stack(torch.meshgrid(phase, phase, indexing="ij")))

    def forward(self, rgb, layers, grid):
        b = len(rgb)
        h, w = grid
        local = self.structure(map_grid(torch.cat(layers[1:3], dim=-1), grid))
        fine = F.interpolate(rgb.float()/255., (4*h, 4*w), mode="bilinear",
                             align_corners=False, antialias=True)
        pos = self.phase[None].repeat(b, 1, h, w)
        inputs = torch.cat((local, fine, pos), dim=1)
        valid = neighborhood(inputs.new_ones(1, 1, h, w))[:, 0]
        valid = F.interpolate(valid, scale_factor=4, mode="nearest")
        if self.operator != "legacy":
            return self.mix(inputs, self.phase, valid, geometric_weights(self.phase, valid))
        logits = self.mix(inputs)
        if self.geometric_prior:
            prior = geometric_weights(self.phase, valid)
            logits = logits + prior.clamp_min(1e-12).log()
        return logits.masked_fill(valid == 0, -torch.inf).softmax(1)


def propagate(x, weights, chunk=16):
    b, _, h, w = x.shape
    if weights is None:
        return resize(x, (4*h, 4*w))
    # Reorder as [B,H,W,subpixel,offset] and [B,H,W,offset,class].
    a = weights.reshape(b, 9, h, 4, w, 4).permute(0, 2, 4, 3, 5, 1).reshape(b, h, w, 16, 9)
    parts = []
    for block in x.split(chunk, dim=1):
        v = neighborhood(block).permute(0, 3, 4, 2, 1)
        y = (a @ v).reshape(b, h, w, 4, 4, -1)
        parts.append(y.permute(0, 5, 1, 3, 2, 4).reshape(b, -1, 4*h, 4*w))
    return torch.cat(parts, dim=1)


def match_loss(weights, mass, label, grid, ignore, purity, stats=None, view=None):
    """Negative log mass on compatible neighbors. Mixed/absent targets abstain."""
    b = len(label)
    h, w = grid
    frac, ids = mass.max(-1)
    anchor = ids.masked_fill(frac < purity, -1).reshape(b, 1, h, w)
    # Offset by one so that zero padding never matches a valid class.
    valid_ids = neighborhood((anchor+1).float())[:, 0].long()-1
    y = F.interpolate(label[:, None].float(), (4*h, 4*w), mode="nearest-exact").long()
    y = y.reshape(b, 1, h, 4, w, 4)
    ok = (valid_ids[:, :, :, None, :, None] == y) & (y != ignore) & (y >= 0)
    ok = ok.reshape_as(weights)
    usable = ok.any(1)
    if stats is not None:
        from monitor import record_coverage
        # If all geometrically legal offsets are correct, sum(w)=1 identically.
        legal = neighborhood(weights.new_ones(1, 1, h, w))[:, 0].sum(1, keepdim=True)
        legal = F.interpolate(legal, scale_factor=4, mode="nearest")[:, 0]
        informative = usable & (ok.sum(1) < legal)
        record_coverage(stats, view, label, ignore, y, usable, informative)
    prob = (weights * ok).sum(1)
    cost = -prob.clamp_min(1e-12).log() * usable
    # Mean per image including zero for images without supervision.
    return (cost.flatten(1).sum(1)/usable.flatten(1).sum(1).clamp_min(1)).mean(), usable.float().mean()


class Evidence(nn.Module):
    def __init__(self, encoder, arm, size, rank):
        super().__init__()
        if any(p.requires_grad for p in encoder.parameters()):
            raise ValueError("E requires a frozen encoder")
        self.encoder, self.size = encoder, size
        self.config = cfg = E_CONFIGS[arm] if isinstance(arm, str) else arm
        if not isinstance(cfg, EvidenceConfig):
            raise TypeError("Expected EvidenceConfig")
        self.head = nn.ModuleDict({"semantic": LayerAdapter(encoder.dim, 4, 2*rank)})
        if cfg.narrow:
            # Preserve the same layer projections, residual depth and zero start.
            hidden = 2*rank
            if hidden >= encoder.dim:
                raise ValueError("Narrow adapter needs 2*rank < encoder.dim")
            self.head["semantic"].up = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                                      zero_linear(hidden, encoder.dim))
        if cfg.learned:
            self.head["space"] = Affiliation(encoder.dim, cfg.geometric_prior, cfg.operator)
        if cfg.detail:
            self.head["detail"] = DetailResidual(encoder.dim, magnitude=cfg.magnitude)
        self.bias = nn.Parameter(torch.zeros(()))
        self.supervise = cfg.supervise

    def encode(self, image, text):
        raw, layers, grid = self.encoder(image, self.size)
        with torch.autocast(device_type=image.device.type, enabled=False):
            layers = tuple(x.float() for x in layers)
            v, _ = self.head["semantic"](raw.float(), layers, False)
            logits = self.encoder.scale*cosine(v, text.float()) + self.bias
            weights = self.head["space"](image, layers, grid) if "space" in self.head else None
            state = {"score": logits, "weights": weights, "grid": grid}
            if self.config.detail:
                state["detail"] = self.head["detail"](image, text, grid)
            if self.config.anchor_kd and self.training:
                state.update(base=v, layers=layers)
            return state

    def local_score(self, local, global_, text, box):
        return local["score"]

    def decode(self, state, text, output_size, score=None):
        with torch.autocast(device_type=text.device.type, enabled=False):
            z = map_grid(state["score"] if score is None else score, state["grid"])
            w = state["weights"]
            if self.config.detach:
                w = w.detach()
            if not self.config.probability_mix:
                fine = propagate(z, w)
                if self.config.detail:
                    fine = fine + state["detail"]
                return resize(fine, output_size)
            # Invert the independent Bernoulli mixture, not softmax over classes.
            # Propagating both tails avoids 1-sigmoid(z) cancellation.
            def tail(sign):
                a = propagate(torch.sigmoid(sign*z), w)
                if self.config.probability_resize:
                    a = resize(a, output_size)
                return a.clamp_min(1e-30).log()
            mixed = tail(1)-tail(-1)
            return mixed if self.config.probability_resize else resize(mixed, output_size)

    def paired(self, batch, text):
        states = [self.encode(batch[v+"_image"], text) for v in ("global", "local")]
        gl, ll = (self.decode(s, text, (self.size, self.size)) for s in states)
        states[1]["local_logits"] = ll
        return gl, .5*(ll+pull_global(gl, batch["box"], ll.shape[-2:])), states

    def export(self):
        return {"head": self.head.state_dict(), "bias": self.bias.detach()}

    def restore(self, state):
        self.head.load_state_dict(state["head"], strict=True)
        with torch.no_grad():
            self.bias.copy_(state["bias"])


def independent_sum(z, y, ignore):
    """Per valid pixel: BCE averaged over exhaustive mutually exclusive classes."""
    valid = y != ignore
    correct = z.gather(1, y.masked_fill(~valid, 0)[:, None]).squeeze(1)
    return ((F.softplus(z).sum(1)-correct)*valid).sum()/z.shape[1]
