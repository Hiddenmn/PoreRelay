"""Compute global conditioning before any tiles are extracted."""
from __future__ import annotations
import torch
from .d8data import infer


@torch.inference_mode()
def conditioned_prediction(model,x,options):
    if hasattr(model,'prepare_full'):
        x=model.prepare_full(x)
    return infer(model,x,**options)
