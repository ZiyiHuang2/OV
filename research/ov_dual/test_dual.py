"""CPU check in the existing myserver challenge directory. Includes three synthetic updates."""
import json
import torch



def check():
    from run_dual import DualModel, parse, metadata, cross_eval
    from intervene import load, root, PROMPTS
    config = json.loads((root/"q/weights.json").read_text())
    args = ["--source-name", "coco41", "--source-manifest", str(root/"data/coco41/manifest.json"),
            "--dinov3-repo", str(root/"dinov3"), "--output", "unused", "--device", "cpu",
            "--clip-weights", str(root/"weights/cseries/ViT-B-16.pt")]
    for role in ("backbone", "head", "bpe"):
        args.extend(["--"+role, str(root/"weights"/config[role+"_file"]),
                     "--"+role+"-sha256", config[role+"_sha256"]])
    train = parse(["train", "--arm", "A04-P10", "--variant", "V1", *args])
    val = parse(["eval", "--variant", "V2", "--dataset-name", "test",
                 "--manifest", "unused", "--checkpoint", "unused", *args])
    assert metadata(train)["variant"] == "V1" and metadata(val)["variant"] == "V2"
    torch.set_num_threads(6)
    torch.manual_seed(42)
    encoder, models, _ = load()
    baseline = models[1]
    model = DualModel(encoder, root/"weights/cseries/ViT-B-16.pt", "V1", size=384)
    model.head.legacy.load_state_dict(baseline.head.legacy.state_dict())
    classes = ["building", "road", "water"]
    images = torch.randint(256, (1, 3, 384, 384), dtype=torch.uint8)
    bank = model.make_bank(classes, PROMPTS)
    with torch.no_grad():
        ref = baseline(images, (bank[0], None, None))
    cap = DualModel(encoder, None, "Vcap", size=384)
    cap.head.legacy.load_state_dict(baseline.head.legacy.state_dict())
    assert not hasattr(cap, "clip_tower")
    assert sum(p.numel() for p in cap.head.dino_projection.parameters()) == model.head.clip_projection.weight.numel()
    result = cap(images, cap.make_bank(classes, PROMPTS))
    assert torch.equal(result["logits"], ref["logits"])
    torch.nn.functional.cross_entropy(result["logits"], images[:, 0].long() % len(classes)).backward()
    assert cap.head.dino_projection[-1].weight.grad.norm() > 0
    cap.restore(cap.export())
    print("Vcap passed", flush=True)
    for variant in ("V1", "V2", "V3"):
        model.variant = variant
        model.train()
        assert not model.clip_tower.clip.training and not model.encoder.training
        model.zero_grad(set_to_none=True)
        projection = model.head.clip_projection.weight
        with torch.no_grad():
            projection.zero_()
        bank = model.make_bank(classes, PROMPTS)
        out = model(images, bank)
        torch.testing.assert_close(out["logits"], ref["logits"], rtol=0, atol=0)
        torch.nn.functional.cross_entropy(out["logits"], images[:, 0].long() % len(classes)).backward()
        assert all(p.grad is not None for p in model.head.parameters() if p.requires_grad)
        assert torch.isfinite(projection.grad).all() and projection.grad.norm() > 0
        assert all(p.grad is None for t in (encoder, model.clip_tower) for p in t.parameters())
        with torch.no_grad():
            projection.diagonal().fill_(0.1)
            result = model(images, bank)
            assert torch.equal(result["native_logits"], ref["native_logits"])
            assert not torch.equal(result["logits"], ref["logits"])
            state = model.export()
            state["head"] = {key: value.clone() for key, value in state["head"].items()}
            projection.zero_()
            model.restore(state)
            assert torch.equal(model(images, bank)["logits"], result["logits"])
            if variant == "V1":
                v1 = result["logits"]
            elif variant == "V2":
                assert not torch.equal(result["logits"], v1)
                val.text_mode = "T2"
                val.phrases = root/"data/descriptions/m06_bank_grouped42.json"
                dino = next(cross_eval.banks(val, model, classes))
                val.text_side = "clip"
                clip = next(cross_eval.banks(val, model, classes))
                assert torch.equal(dino[1], bank[1]) and torch.equal(clip[0], bank[0])
                assert not torch.equal(dino[0], bank[0]) and not torch.equal(clip[1], bank[1])
        print(variant, "passed, projection grad norm", projection.grad.norm().item(), flush=True)

    from test_region import check as check_region
    clip_path = root/"weights/cseries/ViT-B-16.pt"
    fresh = DualModel(encoder, clip_path, "V3", size=384)
    opt = torch.optim.AdamW(fresh.head.parameters(), lr=2e-4)
    for _ in range(3):
        opt.zero_grad()
        scores = fresh(images, (bank[0], None))["logits"]
        torch.nn.functional.cross_entropy(scores, images[:, 0].long() % len(classes)).backward()
        opt.step()
    weight = fresh.head.clip_projection.weight
    assert weight.norm() > 0 and weight.grad.norm() > 0 and torch.isfinite(weight).all()
    print("V3 fresh update", weight.norm().item(), flush=True)
    check_region(encoder, clip_path, images, classes, PROMPTS)


if __name__ == "__main__":
    check()
