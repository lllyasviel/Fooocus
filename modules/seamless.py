"""Pictures that repeat without visible edges.

Every convolution looks at the pixels around it. Normally there is nothing beyond the border. Here the border continues
on the opposite side, so the picture is made as if it already repeats.
"""
from contextlib import contextmanager

import torch


def _parts(model):
    """The network inside Fooocus' model wrapper (.model) or VAE wrapper (.first_stage_model)."""
    inner = [model, getattr(model, 'model', None), getattr(model, 'first_stage_model', None)]
    return [x for x in inner if isinstance(x, torch.nn.Module)][:1]


@contextmanager
def seamless(enabled: bool, *models):
    """Switches the given models to wrap-around borders, and always back again."""
    layers = {layer for model in models if model is not None for part in _parts(model)
              for layer in part.modules() if isinstance(layer, torch.nn.Conv2d) and layer.padding_mode == 'zeros'} if enabled else set()
    try:
        for layer in layers:
            layer.padding_mode = 'circular'
        yield len(layers)
    finally:
        for layer in layers:
            layer.padding_mode = 'zeros'
