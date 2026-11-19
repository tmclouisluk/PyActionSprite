"""ComfyUI prompt graph workflow builder for SD 1.5 + ControlNet OpenPose + IP-Adapter."""

import copy
import random
from typing import Any, Dict, Optional

from py_action_sprite.domain.models import ComfyUIConfig


class ComfyUIWorkflowBuilder:
    """Constructs serialized API prompt node graphs for ComfyUI execution."""

    def __init__(self, config: Optional[ComfyUIConfig] = None) -> None:
        """Initialize workflow builder with configuration.

        Args:
            config: ComfyUIConfig domain model. Defaults to standard SD 1.5 parameters.
        """
        self.config = config if config is not None else ComfyUIConfig()

    def build(
        self,
        ref_image_name: str,
        pose_strip_name: str,
        width: int = 1536,
        height: int = 256,
        action_name: str = "run",
        seed: Optional[int] = None,
        prompt_suffix: str = "",
    ) -> Dict[str, Any]:
        """Build standard SD 1.5 + ControlNet OpenPose + IP-Adapter workflow dictionary.

        Args:
            ref_image_name: Filename of reference character in ComfyUI input directory.
            pose_strip_name: Filename of OpenPose strip image in ComfyUI input directory.
            width: Total canvas width in pixels (e.g. N * frame_width).
            height: Frame height in pixels.
            action_name: Action name for prompt injection (e.g. 'run', 'jump').
            seed: Optional integer seed for reproducible generation.
            prompt_suffix: Optional additional positive prompt keywords.

        Returns:
            Dictionary mapping node IDs to ComfyUI node specifications.
        """
        chosen_seed = seed if seed is not None else random.randint(1, 1000000000)

        positive_text = f"{self.config.positive_prompt_prefix}, character performing {action_name}"
        if prompt_suffix:
            positive_text += f", {prompt_suffix}"

        return {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {
                    "ckpt_name": self.config.checkpoint_name
                }
            },
            "2": {
                "class_type": "LoadImage",
                "inputs": {
                    "image": ref_image_name
                }
            },
            "3": {
                "class_type": "IPAdapterModelLoader",
                "inputs": {
                    "ipadapter_file": self.config.ip_adapter_file
                }
            },
            "4": {
                "class_type": "CLIPVisionLoader",
                "inputs": {
                    "clip_name": self.config.clip_vision_file
                }
            },
            "5": {
                "class_type": "IPAdapterApply",
                "inputs": {
                    "model": ["1", 0],
                    "ipadapter": ["3", 0],
                    "image": ["2", 0],
                    "clip_vision": ["4", 0],
                    "weight": float(self.config.ip_adapter_weight),
                    "start_at": 0.0,
                    "end_at": 1.0
                }
            },
            "6": {
                "class_type": "ControlNetLoader",
                "inputs": {
                    "control_net_name": self.config.controlnet_name
                }
            },
            "7": {
                "class_type": "LoadImage",
                "inputs": {
                    "image": pose_strip_name
                }
            },
            "8": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": positive_text,
                    "clip": ["1", 1]
                }
            },
            "9": {
                "class_type": "ControlNetApply",
                "inputs": {
                    "conditioning": ["8", 0],
                    "control_net": ["6", 0],
                    "image": ["7", 0],
                    "strength": float(self.config.controlnet_strength)
                }
            },
            "10": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": self.config.negative_prompt,
                    "clip": ["1", 1]
                }
            },
            "11": {
                "class_type": "EmptyLatentImage",
                "inputs": {
                    "width": int(width),
                    "height": int(height),
                    "batch_size": 1
                }
            },
            "12": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["5", 0],
                    "positive": ["9", 0],
                    "negative": ["10", 0],
                    "latent_image": ["11", 0],
                    "seed": int(chosen_seed),
                    "steps": int(self.config.steps),
                    "cfg": float(self.config.cfg_scale),
                    "sampler_name": self.config.sampler_name,
                    "scheduler": self.config.scheduler,
                    "denoise": float(self.config.denoise)
                }
            },
            "13": {
                "class_type": "VAEDecode",
                "inputs": {
                    "samples": ["12", 0],
                    "vae": ["1", 2]
                }
            },
            "14": {
                "class_type": "SaveImage",
                "inputs": {
                    "filename_prefix": f"pyactionsprite_{action_name}",
                    "images": ["13", 0]
                }
            }
        }

    def from_template(
        self,
        template: Dict[str, Any],
        replacements: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Deep copy template dictionary and apply string or value substitutions.

        Args:
            template: ComfyUI node dictionary template.
            replacements: Mapping of placeholder keys to target values.

        Returns:
            New dictionary with replacements applied.
        """
        def _replace_val(val: Any) -> Any:
            if isinstance(val, str):
                for k, v in replacements.items():
                    if val == k:
                        return v
                    elif k in val:
                        val = val.replace(k, str(v))
                return val
            elif isinstance(val, dict):
                return {k: _replace_val(v) for k, v in val.items()}
            elif isinstance(val, list):
                return [_replace_val(item) for item in val]
            return val

        copied = copy.deepcopy(template)
        return _replace_val(copied)
