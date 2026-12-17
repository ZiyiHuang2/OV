"""Single-factor inference interventions. Effects measure reliance, not retraining gains."""
from contextlib import contextmanager

import torch

from base import K_ARMS, legacy
from variants import E_CONFIGS
from core import cosine, unit

CHANNELS = {"flat-structure": slice(0, 8), "flat-rgb": slice(8, 11), "no-phase": slice(11, 13)}
OPTIONS = ("no-adapter", "no-global", "no-local", "uniform-class", "prior-only", "no-detail", *CHANNELS)


@contextmanager
def intervene(model, arm, name):
    if not name:
        yield
        return
    if model.training or torch.is_grad_enabled():
        raise ValueError("Use eval() under no_grad() for interventions")
    is_k = arm in K_ARMS or arm in legacy.ARMS
    head = model.head
    handles = []
    try:
        if name == "no-adapter":
            layer = head.adapter if is_k else head["semantic"]
            handles.append(layer.register_forward_hook(lambda m, x, out: (unit(x[0]), ())))
        elif is_k and name == "no-global":
            # Retain the original text, broadcast to the same batch.
            handles.append(head.interaction.to_text.register_forward_hook(
                lambda m, x, out: x[1].expand_as(out)))
        elif is_k and name == "no-local":
            handles.append(head.interaction.to_visual.register_forward_hook(
                lambda m, x, out: cosine(x[0], x[1])))
        elif is_k and name == "uniform-class":
            # Constant ELU(q/k)+1 leaves a uniform mean of values. Preserve FFN.
            for stage in head.decoder.stages:
                handles.append(stage.mix.qk.register_forward_hook(
                    lambda m, x, out: torch.zeros_like(out)))
        elif not is_k and name == "no-detail" and "detail" in head:
            handles.append(head["detail"].register_forward_hook(lambda m, x, out: torch.zeros_like(out)))
        elif not is_k and name == "prior-only" and model.config.operator != "legacy":
            handles.append(head["space"].mix.register_forward_hook(
                lambda m, x, out: x[3].expand_as(out)))
        elif arm in E_CONFIGS and name in CHANNELS and "space" in head:
            def flatten(module, inputs):
                x = inputs[0]
                if x.shape[1] != 13:
                    raise ValueError("Unexpected spatial channel layout")
                y = x.clone()
                channels = CHANNELS[name]
                y[:, channels] = x[:, channels].mean((-2, -1), keepdim=True)
                return (y, *inputs[1:])
            handles.append(head["space"].mix.register_forward_pre_hook(flatten))
        else:
            raise ValueError(f"{name} is not defined for {arm}")
        yield
    finally:
        for handle in handles:
            handle.remove()
