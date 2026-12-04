"""Programmatic CUDA caching-allocator configuration.

Setting ``expandable_segments:True`` programmatically before the first CUDA allocation reclaims ~20-24 GiB of
allocator fragmentation at 49k tokens on 8x H200 while remaining compatible with DeepEP (both ElasticBuffer and
LegacyBuffer) and respecting any explicit ``PYTORCH_CUDA_ALLOC_CONF`` / ``PYTORCH_ALLOC_CONF`` user override.
"""

from __future__ import annotations

import logging
import os

import torch

from halo.env import env_flag

logger = logging.getLogger(__name__)

_CONFIGURED = False


def configure_cuda_allocator() -> bool:
    """Enable ``expandable_segments:True`` on PyTorch's CUDA caching allocator if not already configured.

    Idempotent and non-fatal: returns ``True`` once configured (including on subsequent calls), or ``False`` when
    disabled via ``HALO_CUDA_EXPANDABLE_SEGMENTS=0``, overridden by ``PYTORCH_CUDA_ALLOC_CONF`` /
    ``PYTORCH_ALLOC_CONF``, CUDA is unavailable, or the allocator has already been initialized.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return True
    if not env_flag("HALO_CUDA_EXPANDABLE_SEGMENTS", True):
        return False
    if os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").strip() or os.environ.get("PYTORCH_ALLOC_CONF", "").strip():
        return False
    if not torch.cuda.is_available():
        return False

    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if setter is None:
        cuda_memory = getattr(torch.cuda, "memory", None)
        setter = getattr(cuda_memory, "_set_allocator_settings", None)
    if setter is None:
        logger.debug("No programmatic CUDA allocator settings API available; skipping expandable_segments:True.")
        return False

    try:
        setter("expandable_segments:True")
    except (RuntimeError, AttributeError) as exc:
        logger.debug("Skipping programmatic CUDA allocator expandable_segments:True (%s)", exc)
        return False

    _CONFIGURED = True
    logger.info("Configured CUDA caching allocator with expandable_segments:True")
    return True
