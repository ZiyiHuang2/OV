"""Native-pixel paired observations and one normalized coordinate convention.

Boxes: [y0/H, x0/W, y1/H, x1/W], half-open on the transformed original.
Patch locations use pixel centers; all resampling uses align_corners=False.
"""
import hashlib
import math

import torch
from torch.nn import functional as F

from inference import starts


def window_geometry(h, w, fraction=.5, max_window=512, max_stride=256):
    if not 0 < fraction <= 1 or min(h, w, max_window, max_stride) <= 0:
        raise ValueError("Invalid view geometry")
    side = max(1, min(max_window, math.floor(min(h, w) * fraction)))
    return side, min(max_stride, max(1, side // 2))


def normalized_box(y, x, h, w, H, W):
    if not (0 <= y < y+h <= H and 0 <= x < x+w <= W):
        raise ValueError("Crop outside original image")
    return torch.tensor([y/H, x/W, (y+h)/H, (x+w)/W], dtype=torch.float32)


def view_grid(box, grid):
    """Centers of a local grid expressed in global normalized (x,y) coordinates."""
    gh, gw = grid
    ys = (torch.arange(gh, device=box.device, dtype=torch.float32)+.5)/gh
    xs = (torch.arange(gw, device=box.device, dtype=torch.float32)+.5)/gw
    y = box[:, 0, None] + ys[None]*(box[:, 2]-box[:, 0])[:, None]
    x = box[:, 1, None] + xs[None]*(box[:, 3]-box[:, 1])[:, None]
    return torch.stack((x[:, None, :].expand(-1, gh, -1),
                        y[:, :, None].expand(-1, -1, gw)), dim=-1)


def pull_global(logits, box, size):
    return F.grid_sample(logits, 2*view_grid(box, size)-1,
                         mode="bilinear", padding_mode="border", align_corners=False)


def resize_rgb(rgb, size):
    return F.interpolate(rgb[None].float(), (size, size), mode="bilinear",
                         antialias=True, align_corners=False)[0]


def resize_label(label, size):
    # Pixel-center nearest, consistent with image geometry on noninteger resize.
    return F.interpolate(label[None, None].float(), (size, size),
                         mode="nearest-exact")[0, 0].long()


def patch_fractions(label, grid, classes, ignore):
    """Native pixel counts, including unknown pixels in the coverage denominator."""
    h, w = label.shape
    gh, gw = grid
    iy = ((2*torch.arange(h)+1)*gh//(2*h)).clamp_max(gh-1)
    ix = ((2*torch.arange(w)+1)*gw//(2*w)).clamp_max(gw-1)
    cell = (iy[:, None]*gw+ix[None]).expand(h,w)
    valid = (label != ignore)
    totals = torch.bincount(cell.reshape(-1), minlength=gh*gw)
    counts = torch.bincount((cell[valid]*classes+label[valid]),
                            minlength=gh*gw*classes).reshape(gh*gw, classes)
    return counts.float()/totals[:, None].clamp_min(1)


def train_collate(batch, *, size, classes, ignore, seed, epoch, fraction=.5,
                  max_window=512, max_stride=256, augment="d4", alignment=False):
    """Deterministic per-image/per-epoch crop and D4, independent of loader workers."""
    images_g, images_l, labels_g, labels_l, boxes, mass_g, mass_l, ids = ([] for _ in range(8))
    for im, label, sample_id, _ in batch:
        digest = hashlib.sha256(f"{seed}:{epoch}:{sample_id}".encode()).digest()
        rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63))
        if augment == "d4":
            turns = int(torch.randint(4, (), generator=rng))
            im, label = torch.rot90(im, turns, (-2,-1)), torch.rot90(label, turns, (-2,-1))
            if int(torch.randint(2, (), generator=rng)):
                im, label = im.flip(-1), label.flip(-1)
        elif augment != "none":
            raise ValueError(augment)
        H, W = label.shape
        side, _ = window_geometry(H,W,fraction,max_window,max_stride)
        y = int(torch.randint(H-side+1, (), generator=rng))
        x = int(torch.randint(W-side+1, (), generator=rng))
        il, yl = im[:, y:y+side, x:x+side], label[y:y+side, x:x+side]
        boxes.append(normalized_box(y,x,side,side,H,W))
        images_g.append(resize_rgb(im,size)); images_l.append(resize_rgb(il,size))
        labels_g.append(resize_label(label,size)); labels_l.append(resize_label(yl,size))
        if alignment:
            mass_g.append(patch_fractions(label,(size//16,)*2,classes,ignore))
            mass_l.append(patch_fractions(yl,(size//16,)*2,classes,ignore))
        ids.append(sample_id)
    return {"global_image":torch.stack(images_g), "local_image":torch.stack(images_l),
            "global_label":torch.stack(labels_g), "local_label":torch.stack(labels_l),
            "box":torch.stack(boxes), "global_mass":torch.stack(mass_g) if alignment else None,
            "local_mass":torch.stack(mass_l) if alignment else None, "ids":ids}


@torch.no_grad()
def infer_multiview(model, image, text, *, mode="whole_plus_slide", fraction=.5,
                    max_window=512, max_stride=256, rotations=(0,)):
    if image.shape[0] != 1 or mode not in ("whole","slide","whole_plus_slide"):
        raise ValueError("Native resolution inference requires batch=1 and a valid mode")
    if not rotations or len(set(rotations)) != len(rotations) or any(a not in (0,90,180,270) for a in rotations):
        raise ValueError("Invalid rotations")
    result = None
    for a in rotations:
        k = a//90
        im = torch.rot90(image,k,(-2,-1))
        H,W = im.shape[-2:]
        # Exactly one global encoder call per rotation, reused for every tile.
        global_state = model.encode(im,text)
        global_logits = model.decode(global_state,text,(H,W)) if mode!="slide" else None
        if mode=="whole":
            pred = global_logits
        else:
            side,stride=window_geometry(H,W,fraction,max_window,max_stride)
            total=im.new_zeros((1,len(text),H,W),dtype=torch.float32)
            count=im.new_zeros((H,W),dtype=torch.float32)
            for y in starts(H,side,stride):
                for x in starts(W,side,stride):
                    box=normalized_box(y,x,side,side,H,W)[None].to(im.device)
                    local_state=model.encode(im[:,:,y:y+side,x:x+side],text)
                    score=model.local_score(local_state,global_state,text,box)
                    logits=model.decode(local_state,text,(side,side),score)
                    total[:,:,y:y+side,x:x+side]+=logits.float()
                    count[y:y+side,x:x+side]+=1
            if not bool((count>0).all()):
                raise RuntimeError("Uncovered pixels in tile assembly")
            pred=total/count
            if mode=="whole_plus_slide":
                pred=.5*(global_logits.float()+pred)
        pred=torch.rot90(pred,-k,(-2,-1))
        result=pred if result is None else result+pred
    return result/len(rotations)
