"""Paired V/T/S entry point. Reuse the frozen A04 training and evaluation protocol."""
import argparse
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH), str(RESEARCH/"ov_transfer_next"), str(RESEARCH/"ov_transfer")]
import run_mseries as ms
import supervision as sup
import cross_eval
from dual_model import DualModel
from encoder_identity import CLIP_SHA256


def parse(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--variant", choices=("V0", "Vcap", "V1", "V2", "V3", "R0", "R1", *sup.ARMS), required=True)
    parser.add_argument("--clip-weights", type=Path)
    parser.add_argument("--split", choices=sup.HELD)
    parser.add_argument("--rs-manifest", type=Path)
    parser.add_argument("--text-mode", choices=cross_eval.MODES, default="T0")
    parser.add_argument("--text-side", choices=("clip", "dino"), default="dino")
    parser.add_argument("--phrases", type=Path)
    v, rest = parser.parse_known_args(argv)
    if (v.variant in ("V1","V2","V3","R1")) != bool(v.clip_weights):
        parser.error("--clip-weights is required only for V1/V2/V3/R1")
    a = ms.parse(rest)
    if v.variant in ("R0","R1") and (a.command != "eval" or a.checkpoint != a.head
                                     or v.text_mode != "T0"):
        parser.error("Region models use eval with the pretrained DINO.txt head and T0")
    if (a.arm not in (None, "A04-P10") or a.tune != "frozen" or a.upsampler != "guided"
            or a.decode_resolution != "grid4" or a.descriptions):
        parser.error("Dual experiments require frozen A04-P10, guided grid4, no descriptions")
    if v.variant in sup.ARMS:
        if not v.split or not v.rs_manifest or a.augment != "none" or a.extend:
            parser.error("S arms require split, rs-manifest, no augmentation or extension")
    elif v.split or v.rs_manifest:
        parser.error("Only S arms accept holdout arguments")
    if (v.text_mode not in ("T0", "repeat")) != bool(v.phrases):
        parser.error("T1-T5 require a phrase file; T0 and repeat use no file")
    if v.text_side == "clip" and v.variant != "V2":
        parser.error("Only V2 has a CLIP text path")
    if a.command == "train" and (v.text_mode != "T0" or v.text_side != "dino"):
        parser.error("Text interventions are evaluation only")
    vars(a).update(vars(v))
    a.arm = "A04-P10"
    return a


def metadata(a):
    meta = ms.training_meta(a)
    if a.variant == "V0":
        return meta
    files = [HERE/"run_dual.py", HERE/"cross_eval.py"]
    if not a.split:
        files.extend([HERE/"dual_model.py", RESEARCH/"clip_dinov3/model.py"])
    if a.variant in ("V3", "R0", "R1"):
        files.append(HERE/"region_model.py")
    if a.variant in sup.ARMS:
        rs = ms.ManifestData(a.rs_manifest, "train")
        if len(rs.classes) != 15 or not set(sup.HELD[a.split]).issubset(rs.classes):
            raise ValueError("Expected iSAID source")
        files.extend([HERE/"supervision.py", HERE/"source_structure.py"])
        meta.update(split=a.split, remote=dict(manifest=rs.manifest_sha256, vocab=rs.vocab_sha256))
    meta.update(schema="dual-a04-v1", variant=a.variant,
                clip_sha256=CLIP_SHA256 if a.clip_weights else None,
                dual_code={p.name: ms.sha256_file(p) for p in files})
    return meta


def main(argv):
    a = parse(argv)
    device = torch.device(a.device)
    if a.precision == "bf16":
        if device.type != "cuda":
            raise ValueError("bf16 requires CUDA")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("bf16 unsupported")
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(a.output)
    ms.seed_everything(a.seed)
    meta = metadata(a)
    training = a.command == "train"
    region = a.variant in ("R0", "R1")
    if region:
        meta = {k: meta[k] for k in ("variant","weights","clip_sha256","code","dual_code")}
        state = dict(meta=meta, step=0, phases=[])
    elif not training:
        ms.check_disjoint(a.source_manifest, a.manifest)
        if a.split:
            ms.check_disjoint(a.rs_manifest, a.manifest)
        state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        saved = state["meta"]
        keys = ["schema","arm","tune","source","code","weights","prompts","size","rank",
                "upsampler","decode_resolution","descriptions_sha256"]
        if a.variant != "V0":
            keys += ["variant","clip_sha256","dual_code"]
        if a.split:
            keys += ["split","remote"]
        for key in keys:
            if saved[key] != meta[key]:
                raise ValueError(f"Checkpoint mismatch: {key}")
        if state["kind"] != "eval" or (saved["limit"] is not None and a.limit is None):
            raise ValueError("Expected an eligible evaluation checkpoint")
    encoder = ms.load_encoder(a.dinov3_repo, a.backbone, a.head, a.bpe, a.hashes)
    torch.manual_seed(a.seed)
    if region:
        from region_model import RegionModel
        model = RegionModel(encoder, a.clip_weights, a.size, a.variant).to(device)
    elif a.split or a.variant == "V0":
        model = ms.NextModel(encoder, a.arm, a.rank, a.size).to(device)
    else:
        model = DualModel(encoder, a.clip_weights, a.variant, a.rank, a.size).to(device)
    if not training and not region:
        model.restore(state["model"])
    if training and a.split:
        a.output.mkdir(parents=True, exist_ok=True)
        sup.train(a, model, meta, device)
        return
    data = ms.ManifestData(a.source_manifest if training else a.manifest,
                           "train" if training else "val", a.limit, hash_rows=not training)
    a.output.mkdir(parents=True, exist_ok=True)
    if training:
        bank = next(cross_eval.banks(a, model, data.classes))
        ms.train(a, model, data, bank, meta, device)
    else:
        cross_eval.evaluate(a, model, data, state, device)


if __name__ == "__main__":
    main(sys.argv[1:])
