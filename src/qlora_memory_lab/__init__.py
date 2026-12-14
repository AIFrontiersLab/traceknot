"""QLoRA Memory Lab: governed reference service.

Implement Quantized Low-Rank Adaptation (QLoRA). This architecture combines 4-bit NormalFloat (NF4) quantization of the base model weights with Low-Rank Adaptation (LoRA) for training. This allows fine-tuning of 65B+ parameter models on a single 48GB GPU, or even 24GB GPUs with gradient checkpointing.

Public entry points:

* ``build_container`` - wire the full object graph from settings.
* ``run`` - execute a single request and return the outcome as a dict.
"""

from qlora_memory_lab.application.pipeline import run
from qlora_memory_lab.container import build_container
from qlora_memory_lab.version import __version__

__all__ = ["__version__", "build_container", "run"]
