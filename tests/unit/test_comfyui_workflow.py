"""Unit tests for ComfyUI workflow builder (Phase 2)."""

import pytest

from py_action_sprite.core.engines.comfyui.workflow import ComfyUIWorkflowBuilder
from py_action_sprite.domain.models import ComfyUIConfig


def test_workflow_builder_default_structure():
    """Verify default workflow generates all required nodes for SD 1.5 + ControlNet + IP-Adapter."""
    builder = ComfyUIWorkflowBuilder()
    workflow = builder.build(
        ref_image_name="fox_ref.png",
        pose_strip_name="pose_strip.png",
        width=1536,
        height=256,
        action_name="run",
    )

    assert isinstance(workflow, dict)
    class_types = [node["class_type"] for node in workflow.values()]

    assert "CheckpointLoaderSimple" in class_types
    assert "LoadImage" in class_types
    assert "ControlNetLoader" in class_types
    assert "ControlNetApply" in class_types
    assert "CLIPTextEncode" in class_types
    assert "EmptyLatentImage" in class_types
    assert "KSampler" in class_types
    assert "VAEDecode" in class_types
    assert "SaveImage" in class_types
    assert "IPAdapterUnifiedLoader" in class_types
    assert "IPAdapter" in class_types


def test_workflow_builder_custom_config():
    """Verify workflow builder honors ComfyUIConfig parameters."""
    config = ComfyUIConfig(
        checkpoint_name="custom_toonyou.safetensors",
        controlnet_name="custom_openpose.safetensors",
        steps=28,
        cfg_scale=8.5,
        sampler_name="dpmpp_2m",
        scheduler="karras",
        ip_adapter_weight=0.85,
        controlnet_strength=0.95,
    )
    builder = ComfyUIWorkflowBuilder(config=config)
    workflow = builder.build(
        ref_image_name="char.png",
        pose_strip_name="pose.png",
        width=1024,
        height=256,
        seed=12345,
    )

    # Check CheckpointLoaderSimple
    ckpt_nodes = [n for n in workflow.values() if n["class_type"] == "CheckpointLoaderSimple"]
    assert len(ckpt_nodes) == 1
    assert ckpt_nodes[0]["inputs"]["ckpt_name"] == "custom_toonyou.safetensors"

    # Check ControlNetLoader
    cnet_nodes = [n for n in workflow.values() if n["class_type"] == "ControlNetLoader"]
    assert len(cnet_nodes) == 1
    assert cnet_nodes[0]["inputs"]["control_net_name"] == "custom_openpose.safetensors"

    # Check EmptyLatentImage dimensions
    latent_nodes = [n for n in workflow.values() if n["class_type"] == "EmptyLatentImage"]
    assert len(latent_nodes) == 1
    assert latent_nodes[0]["inputs"]["width"] == 1024
    assert latent_nodes[0]["inputs"]["height"] == 256

    # Check KSampler params
    ksampler_nodes = [n for n in workflow.values() if n["class_type"] == "KSampler"]
    assert len(ksampler_nodes) == 1
    k_inputs = ksampler_nodes[0]["inputs"]
    assert k_inputs["steps"] == 28
    assert k_inputs["cfg"] == 8.5
    assert k_inputs["sampler_name"] == "dpmpp_2m"
    assert k_inputs["scheduler"] == "karras"
    assert k_inputs["seed"] == 12345


def test_workflow_builder_image_inputs():
    """Verify reference character and pose strip image filenames are assigned."""
    builder = ComfyUIWorkflowBuilder()
    workflow = builder.build(
        ref_image_name="my_character.png",
        pose_strip_name="my_strip.png",
        width=512,
        height=512,
    )

    load_img_nodes = [n for n in workflow.values() if n["class_type"] == "LoadImage"]
    assert len(load_img_nodes) >= 2
    filenames = [n["inputs"]["image"] for n in load_img_nodes]
    assert "my_character.png" in filenames
    assert "my_strip.png" in filenames


def test_workflow_from_custom_template():
    """Verify loading and variable substitution in custom workflow template."""
    builder = ComfyUIWorkflowBuilder()
    template = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "{{CHECKPOINT}}"}},
        "2": {"class_type": "LoadImage", "inputs": {"image": "{{IMAGE}}"}},
    }
    rendered = builder.from_template(template, {"{{CHECKPOINT}}": "model.safetensors", "{{IMAGE}}": "test.png"})

    assert rendered["1"]["inputs"]["ckpt_name"] == "model.safetensors"
    assert rendered["2"]["inputs"]["image"] == "test.png"
