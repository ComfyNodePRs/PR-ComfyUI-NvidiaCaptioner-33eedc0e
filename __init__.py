"""
NVIDIA Vision Batch Creator for ComfyUI
"""

from .NvidiaCaptioner import NvidiaCaptionerNode

__all__ = [
    'NvidiaCaptionerNode',
    'NODE_CLASS_MAPPINGS',
    'NODE_DISPLAY_NAME_MAPPINGS'
]

NODE_CLASS_MAPPINGS = {
    "NvidiaCaptionerNode": NvidiaCaptionerNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NvidiaCaptionerNode": "🟨 NVIDIA Captioner"
}
