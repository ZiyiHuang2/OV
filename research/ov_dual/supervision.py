"""Paired source training. Only the remote-sensing gradient route varies."""
import hashlib
from functools import partial
from statistics import median
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import run_mseries as ms
from source_structure import backward_remote, structure_loss

HELD = {"H1": ("storage tank", "tennis court", "bridge"),
        "H2": ("plane", "basketball court", "roundabout")}
ARMS = ("S0", "S1", "S1a", "S2")


def filter_vocab(classes, split):
    excluded = set(HELD[split])
    if "plane" in excluded:
        excluded.add("airplane")
    lut = torch.full((256,), 255, dtype=torch.long)
    names = []
    for i, name in enumerate(classes):
        if name.casefold() not in excluded:
            lut[i] = len(names)
            names.append(name)
    return names, lut


class Filtered(torch.utils.data.Dataset):
    def __init__(self, path, split, limit):
        self.original = ms.ManifestData(path, "train", limit)
        self.root, self.ignore = self.original.root, self.original.ignore
        if self.ignore != 255:
            raise ValueError("Expected ignore=255")
        self.classes, self.lut = filter_vocab(self.original.classes, split)
        valid = self.lut.numpy() != 255
        def usable(row):
            with Image.open(self.root/row["sem_seg_file_name"]) as mask:
                return valid[np.asarray(mask)].any()
        self.rows = [row for row in self.original.rows if usable(row)]
        self.original.rows = self.rows
        if not self.rows:
            raise ValueError("No supervised samples after holdout filtering")
        self.pool_hash = hashlib.sha256("".join(r["sample_id"]+"\n" for r in self.rows).encode()).hexdigest()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        # ManifestData validates against the original class count.
        image, y, sid, digest = self.original[i]
        return image, self.lut[y], sid, digest


def batches(data, a, start):
    steps = (len(data)+a.batch_size-1)//a.batch_size
    epoch, offset = divmod(start, steps)
    while True:
        rng = torch.Generator().manual_seed(a.seed+epoch)
        order = torch.randperm(len(data), generator=rng).tolist()[offset*a.batch_size:]
        yield from DataLoader(data, sampler=order, batch_size=a.batch_size, num_workers=a.workers,
                              generator=rng, collate_fn=partial(ms.collate_train, size=a.size))
        epoch, offset = epoch+1, 0


def objective(model, batch, bank, device, bf16, structure=False):
    x, y, _ = batch
    y = y.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        out = model(x.to(device), bank)
    if structure:
        z = out["alignment_visual"].float().transpose(1, 2)
        h = x.shape[-1] // 16
        return structure_loss(z.reshape(len(x), -1, h, h), y, len(bank[0]), return_counts=True)
    if not (y != 255).any():
        raise ValueError("Empty label batch after resize")
    return F.cross_entropy(out["logits"].float(), y, ignore_index=255), {}


def train(a, model, meta, device):
    model.train()
    adapter = model.head.legacy.adapter
    datasets = [Filtered(path, a.split, a.limit) for path in (a.source_manifest, a.rs_manifest)]
    meta["pools"] = [(d.pool_hash, len(d), d.classes) for d in datasets]
    banks = [ms.build_text_bank(model.encoder, d.classes, a.prompts) for d in datasets]
    opt = torch.optim.AdamW(model.head.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    phase = [{"start": 0, "end": a.steps, "lr_scale": 1.}]
    path = a.output/"state.pt"
    step, weight = 0, 0.
    stats = dict(same=0, different=0, active_different=0, no_diff_batches=0, no_active_batches=0)

    def streams(at):
        return [batches(d, a, at) for d in datasets]

    def loss(seq, i):
        return objective(model, next(seq[i]), banks[i], device, a.precision == "bf16",
                         structure=(i == 1 and a.variant == "S2"))

    if a.resume:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["kind"] != "resume" or ck["meta"] != meta:
            raise ValueError("Paired training identity changed")
        model.restore(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, weight, stats = ck["step"], ck["remote_weight"], ck["stats"]
        torch.set_rng_state(ck["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        del ck
    elif a.variant != "S0":
        seq = streams(0)
        norms = [[], []]
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            for _ in range(16):
                for i in (0, 1):
                    value, _ = loss(seq, i)
                    grad, = torch.autograd.grad(value, adapter.up[-1].weight)
                    norms[i].append(grad.float().norm().item())
        del seq
        left, right = map(median, norms)
        if not np.isfinite([left, right]).all() or min(left, right) <= 0:
            raise ValueError("Invalid median adapter gradients")
        weight = .5 * left / right

    stop = min(a.steps, a.max_steps or a.steps)
    if step >= stop:
        raise ValueError("Requested step already completed")
    seq = streams(step)
    while step < stop:
        opt.param_groups[0]["lr"] = a.lr * ms.schedule(step, a.steps, a.warmup)
        opt.zero_grad(set_to_none=True)
        main, _ = loss(seq, 0)
        main.backward()
        remote = main.new_zeros(())
        if a.variant != "S0":
            remote, counts = loss(seq, 1)
            backward_remote(weight * remote, adapter, adapter_only=a.variant != "S1")
            if counts:
                for k, v in counts.items():
                    stats[k] += v
                stats["no_diff_batches"] += int(not counts["different"])
                stats["no_active_batches"] += int(not counts["active_different"])
        if not torch.isfinite(main + weight * remote):
            raise RuntimeError("Nonfinite paired loss")
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        step += 1
        if step <= 3 or step % 100 == 0:
            print(step, main.item(), remote.item(), weight, flush=True)
        snapshot = step == stop or step % a.eval_every == 0
        if snapshot or step % a.save_every == 0:
            common = dict(meta=meta, step=step, phases=phase, stats=stats, remote_weight=weight)
            ms.report(a.output/"train_report.json", common)
            common["model"] = model.export()
            ms.atomic_save(path, dict(common, kind="resume", optimizer=opt.state_dict(),
                           cpu_rng=torch.get_rng_state(), cuda_rng=ms.device_rng(device)))
            if snapshot:
                folder = a.output/"checkpoints"
                folder.mkdir(exist_ok=True)
                ms.atomic_save(folder/f"step-{step:07d}.pt", dict(common, kind="eval"))
                if step == a.steps:
                    ms.atomic_save(a.output/"final.pt", dict(common, kind="eval"))
