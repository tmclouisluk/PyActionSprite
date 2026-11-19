"""Interactive Web Studio for PyActionSprite (Phase 10 / Feature 6.5).

Standalone Gradio web application featuring:
- Drag-and-drop character image upload with transparent preview.
- Action kinematics selection and parameter controls (frames, fps, physics).
- Live interactive player with frame scrubber.
- 3-tier onion-skinning overlay preview (Red=Prev, Cyan=Next).
- Side-by-side packed sprite sheet atlas and animated preview GIF.
- Download buttons for Sprite Sheet PNG, Frames ZIP archive, and Manifest JSON.
"""

from dataclasses import dataclass
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import zipfile

import click
import gradio as gr
import numpy as np
from PIL import Image

from py_action_sprite.core.engines.comfyui.process import ComfyUIManager
from py_action_sprite.core.postprocess.onion_skin import OnionSkinRenderer
from py_action_sprite.domain.enums import ActionType, AtlasLayout, ManifestFormat
from py_action_sprite.domain.exceptions import ConfigurationError, PyActionSpriteError
from py_action_sprite.domain.models import Frame, PipelineResult
from py_action_sprite.services.pipeline import ActionSpritePipeline


# ============================================================================
# Data Models & Utilities
# ============================================================================

@dataclass
class WebStudioGenerationResult:
    """Encapsulates output assets from a studio generation run."""

    atlas_image: Optional[Image.Image]
    gif_path: Optional[str]
    manifest_path: Optional[str]
    zip_path: Optional[str]
    current_frame_image: Optional[Image.Image]
    onion_skin_image: Optional[Image.Image]
    total_frames: int
    status_message: str


@dataclass
class WebStudioScrubResult:
    """Encapsulates state from an interactive frame scrubbing event."""

    preview_image: Optional[Image.Image]
    onion_skin_image: Optional[Image.Image]
    frame_index: int


def create_frames_zip(
    frames: Union[List[Frame], List[Image.Image]],
    output_path: Union[str, Path],
) -> Path:
    """Package a list of frames into a downloadable ZIP archive.

    Args:
        frames: Sequence of Frame dataclasses or PIL Images.
        output_path: Destination path for the .zip file.

    Returns:
        Path to the generated ZIP archive.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, item in enumerate(frames):
            img = item.image if isinstance(item, Frame) else item
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            zf.writestr(f"frame_{i:03d}.png", buffer.getvalue())

    return out_path


# ============================================================================
# Web Studio Service
# ============================================================================

class WebStudioService:
    """Application service managing Web Studio state, generation, and scrubbing."""

    def __init__(
        self,
        pipeline: Optional[ActionSpritePipeline] = None,
        working_dir: Optional[Union[str, Path]] = None,
        onion_skin_renderer: Optional[OnionSkinRenderer] = None,
    ) -> None:
        """Initialize WebStudioService with pipeline and cache directory.

        Args:
            pipeline: Pipeline orchestrator instance.
            working_dir: Base directory for storing session outputs and downloads.
            onion_skin_renderer: Onion-skinning compositor engine.
        """
        self.pipeline = pipeline if pipeline is not None else ActionSpritePipeline()
        self.working_dir = Path(working_dir) if working_dir is not None else Path("output/web_studio")
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.onion_skin_renderer = (
            onion_skin_renderer if onion_skin_renderer is not None else OnionSkinRenderer()
        )

        # Session cache
        self.frames: List[Image.Image] = []
        self.onion_skin_frames: List[Image.Image] = []
        self.atlas_image: Optional[Image.Image] = None
        self.gif_path: Optional[str] = None
        self.manifest_path: Optional[str] = None
        self.zip_path: Optional[str] = None
        self.total_frames: int = 0

    def generate_animation(
        self,
        image: Union[Image.Image, np.ndarray, str, Path],
        action: str = "run",
        number_of_frames: int = 8,
        fps: int = 12,
        layout: str = "horizontal_strip",
        manifest_format: str = "generic",
        squash_stretch: bool = True,
        ground_alignment: bool = True,
        refine_edges: bool = True,
        engine: str = "animated_drawings",
        comfyui_server: str = "127.0.0.1:8188",
    ) -> WebStudioGenerationResult:
        """Execute the end-to-end generation pipeline and cache results for UI interaction.

        Args:
            image: Source character input image.
            action: Target action name string ('run', 'jump', etc.).
            number_of_frames: Frame count N.
            fps: Playback frame rate.
            layout: Sprite sheet layout mode.
            manifest_format: Engine manifest schema.
            squash_stretch: Whether secondary squash/stretch physics is active.
            ground_alignment: Whether ground-contact baseline anchoring is active.
            refine_edges: Whether PyReBack anti-edge despill is active.

        Returns:
            WebStudioGenerationResult containing output files and preview images.
        """
        if image is None:
            raise ConfigurationError("Please upload or provide a character image.")

        # Ensure working session directory
        session_out = self.working_dir / f"{action}_{number_of_frames}f"
        session_out.mkdir(parents=True, exist_ok=True)
        atlas_out_path = session_out / "atlas.png"

        # Resolve domain enum values
        action_enum = ActionType(action.lower()) if isinstance(action, str) else action
        layout_enum = AtlasLayout(layout.lower()) if isinstance(layout, str) else layout
        manifest_arg = manifest_format  # PipelineConfig handles string/enum normalization

        # Run ActionSpritePipeline
        pipe_result = self.pipeline.generate(
            input_image=image,
            action=action_enum,
            number_of_frames=int(number_of_frames),
            fps=int(fps),
            layout=layout_enum,
            manifest_format=manifest_arg,
            squash_stretch=bool(squash_stretch),
            ground_alignment=bool(ground_alignment),
            refine_edges=bool(refine_edges),
            engine=engine,
            comfyui_server=comfyui_server,
            output_path=atlas_out_path,
            export_gif=True,
            export_json=True,
            export_frames=False,
        )

        # Cache extracted frames
        self.frames = [f.image.convert("RGBA") for f in pipe_result.frames]
        self.total_frames = len(self.frames)

        # Generate 3-tier onion skin frames sequence (Feature 6.5)
        self.onion_skin_frames = self.onion_skin_renderer.render_sequence(
            self.frames, loop=True
        )

        # Cache atlas & exported asset paths
        if pipe_result.atlas and pipe_result.atlas.image is not None:
            if isinstance(pipe_result.atlas.image, Image.Image):
                self.atlas_image = pipe_result.atlas.image.convert("RGBA")
            elif isinstance(pipe_result.atlas.image, np.ndarray):
                self.atlas_image = Image.fromarray(pipe_result.atlas.image, mode="RGBA")
        elif pipe_result.atlas_path and Path(pipe_result.atlas_path).exists():
            with Image.open(pipe_result.atlas_path) as img:
                self.atlas_image = img.convert("RGBA")
        else:
            self.atlas_image = None
        self.gif_path = str(pipe_result.gif_path) if pipe_result.gif_path else None
        self.manifest_path = str(pipe_result.manifest_path) if pipe_result.manifest_path else None

        # Package individual frames ZIP
        zip_file = session_out / f"frames_{action}_{number_of_frames}f.zip"
        self.zip_path = str(create_frames_zip(self.frames, output_path=zip_file))

        # Initial frame previews (frame 0)
        curr_frame = self.frames[0] if self.frames else None
        onion_frame = self.onion_skin_frames[0] if self.onion_skin_frames else None

        msg = (
            f"✅ Generated {self.total_frames} frames for action '{action.upper()}' "
            f"at {fps} FPS. Onion-skinning ready."
        )

        return WebStudioGenerationResult(
            atlas_image=self.atlas_image,
            gif_path=self.gif_path,
            manifest_path=self.manifest_path,
            zip_path=self.zip_path,
            current_frame_image=curr_frame,
            onion_skin_image=onion_frame,
            total_frames=self.total_frames,
            status_message=msg,
        )

    def scrub_frame(
        self,
        frame_index: int,
        show_onion_skin: bool = False,
    ) -> WebStudioScrubResult:
        """Retrieve preview image and onion-skin composite for scrubbed index.

        Args:
            frame_index: Target frame index to scrub to.
            show_onion_skin: Whether onion-skin overlay is currently toggled.

        Returns:
            WebStudioScrubResult with the rendered images.
        """
        if not self.frames:
            return WebStudioScrubResult(
                preview_image=None, onion_skin_image=None, frame_index=0
            )

        idx = max(0, min(int(frame_index), len(self.frames) - 1))
        normal_frame = self.frames[idx]
        onion_frame = (
            self.onion_skin_frames[idx]
            if idx < len(self.onion_skin_frames)
            else self.onion_skin_renderer.render_composite(self.frames, current_index=idx)
        )

        active_img = onion_frame if show_onion_skin else normal_frame
        return WebStudioScrubResult(
            preview_image=active_img,
            onion_skin_image=onion_frame,
            frame_index=idx,
        )

    def get_display_image(
        self,
        frame_index: int,
        show_onion_skin: bool = False,
    ) -> Optional[Image.Image]:
        """Convenience method returning the image to display in the main player."""
        scrub = self.scrub_frame(frame_index=frame_index, show_onion_skin=show_onion_skin)
        return scrub.preview_image


# ============================================================================
# Gradio UI Construction
# ============================================================================

def build_web_studio(
    service: Optional[WebStudioService] = None,
) -> gr.Blocks:
    """Construct the Gradio Web Studio user interface Blocks.

    Args:
        service: Optional pre-configured WebStudioService instance.

    Returns:
        gradio.Blocks instance ready for launch.
    """
    studio = service if service is not None else WebStudioService()

    with gr.Blocks(
        title="PyActionSprite Studio — 2D Character Animation Playground",
    ) as demo:
        gr.Markdown(
            """
            # 🎮 PyActionSprite Studio
            ### Local AI-Powered 2D Character Action Sprite Generation & Animation Playground
            Transform any static 2D character PNG into an engine-ready animated sprite sheet sequence.
            """
        )

        with gr.Row():
            # ---------------------------------------------------------------
            # Left Column: Inputs & Controls
            # ---------------------------------------------------------------
            with gr.Column(scale=4):
                input_image = gr.Image(
                    label="Character Image (PNG with transparency or solid BG)",
                    type="pil",
                    image_mode="RGBA",
                    sources=["upload", "clipboard"],
                )

                with gr.Row():
                    action_dropdown = gr.Dropdown(
                        label="Action Kinematics",
                        choices=[a.value for a in ActionType],
                        value="run",
                        info="Target procedural motion trajectory",
                    )
                    frames_slider = gr.Slider(
                        label="Number of Frames (N)",
                        minimum=2,
                        maximum=24,
                        step=1,
                        value=8,
                        info="Frames per cycle",
                    )

                with gr.Row():
                    fps_slider = gr.Slider(
                        label="Playback FPS",
                        minimum=4,
                        maximum=30,
                        step=1,
                        value=12,
                        info="Frame rate",
                    )
                    layout_dropdown = gr.Dropdown(
                        label="Atlas Layout",
                        choices=[l.value for l in AtlasLayout],
                        value="horizontal_strip",
                        info="Sprite sheet organization",
                    )

                with gr.Accordion("⚙️ Advanced Pipeline Settings", open=False):
                    manifest_choices = [
                        "generic",
                        "godot",
                        "unity",
                        "phaser",
                        "godot_4",
                        "unity_atlas",
                        "phaser_array",
                        "phaser_hash",
                        "generic_json",
                    ]
                    manifest_dropdown = gr.Dropdown(
                        label="Game Engine Manifest Schema",
                        choices=manifest_choices,
                        value="generic",
                    )
                    engine_choices = ["animated_drawings", "neural_tps", "procedural", "comfyui"]
                    engine_dropdown = gr.Dropdown(
                        label="Animation Generation Engine",
                        choices=engine_choices,
                        value="animated_drawings",
                        info="animated_drawings: Meta 2.5D Puppet | comfyui: SD 1.5 + OpenPose + IP-Adapter | neural_tps: ONNX Flow | procedural: Mesh",
                    )
                    with gr.Row():
                        comfyui_server_input = gr.Textbox(
                            label="ComfyUI Server Address",
                            value="127.0.0.1:8188",
                            placeholder="127.0.0.1:8188",
                            info="Host:port for ComfyUI API backend (used when engine is 'comfyui')",
                            scale=3,
                        )
                        launch_comfy_btn = gr.Button("🚀 Start ComfyUI", size="sm", scale=1)
                        refresh_comfy_btn = gr.Button("🔄 Status", size="sm", scale=1)
                    comfy_status_box = gr.Markdown(
                        value="🟢 ComfyUI Server is Online"
                        if ComfyUIManager().is_server_running()
                        else "🔴 ComfyUI Server is Offline (click 'Start ComfyUI' to launch)"
                    )
                    with gr.Row():
                        squash_checkbox = gr.Checkbox(
                            label="Squash & Stretch (Feature 6.2)",
                            value=True,
                            info="Volume-preserving secondary dynamics",
                        )
                        anchor_checkbox = gr.Checkbox(
                            label="Ground Baseline Anchoring (Feature 6.1)",
                            value=True,
                            info="Eliminate vertical foot flutter",
                        )
                        refine_checkbox = gr.Checkbox(
                            label="PyReBack Anti-Edge Refinement",
                            value=True,
                            info="Guided filter smoothing & despill",
                        )

                generate_btn = gr.Button(
                    "⚡ Generate Sprite Animation",
                    variant="primary",
                    size="lg",
                )
                status_box = gr.Markdown("Ready. Upload an image and click Generate.")

            # ---------------------------------------------------------------
            # Right Column: Animation Player & Previews
            # ---------------------------------------------------------------
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.TabItem("🎬 Interactive Frame Player"):
                        player_display = gr.Image(
                            label="Frame / Onion-Skin View",
                            type="pil",
                            interactive=False,
                        )
                        with gr.Row():
                            scrubber_slider = gr.Slider(
                                label="Frame Scrubber",
                                minimum=0,
                                maximum=7,
                                step=1,
                                value=0,
                                interactive=True,
                            )
                        onion_skin_checkbox = gr.Checkbox(
                            label="🧅 Enable 3-Tier Onion-Skinning (Feature 6.5) [Red = Prev, Cyan = Next]",
                            value=False,
                        )

                    with gr.TabItem("🎞️ Animated Preview"):
                        gif_display = gr.Image(
                            label="Animated Preview GIF",
                            interactive=False,
                        )

                    with gr.TabItem("🗺️ Packed Sprite Sheet Atlas"):
                        atlas_display = gr.Image(
                            label="Packed Atlas PNG (Feature 6.3)",
                            type="pil",
                            interactive=False,
                        )

        # -------------------------------------------------------------------
        # Bottom Row: Asset Downloads
        # -------------------------------------------------------------------
        with gr.Accordion("📦 Exported Asset Downloads (Godot, Unity, Web)", open=True):
            with gr.Row():
                download_atlas = gr.File(label="Sprite Sheet PNG")
                download_zip = gr.File(label="Individual Frames (.ZIP)")
                download_manifest = gr.File(label="Engine Manifest (.JSON)")
                download_gif = gr.File(label="Animated Preview (.GIF)")

        # -------------------------------------------------------------------
        # Event Callbacks
        # -------------------------------------------------------------------

        def on_generate_click(
            img: Optional[Image.Image],
            act: str,
            n_frames: int,
            fps_val: int,
            lay: str,
            man_fmt: str,
            squash: bool,
            anchor: bool,
            refine: bool,
            eng: str,
            comfy_srv: str,
            onion_active: bool,
        ):
            if img is None:
                return (
                    None,  # player_display
                    None,  # gif_display
                    None,  # atlas_display
                    gr.Slider(maximum=0, value=0),  # scrubber
                    None,  # download_atlas
                    None,  # download_zip
                    None,  # download_manifest
                    None,  # download_gif
                    "⚠️ Please upload a character image first.",
                )

            try:
                res = studio.generate_animation(
                    image=img,
                    action=act,
                    number_of_frames=int(n_frames),
                    fps=int(fps_val),
                    layout=lay,
                    manifest_format=man_fmt,
                    squash_stretch=squash,
                    ground_alignment=anchor,
                    refine_edges=refine,
                    engine=eng,
                    comfyui_server=comfy_srv,
                )
            except Exception as err:
                return (
                    None,
                    None,
                    None,
                    gr.Slider(minimum=0, maximum=1, value=0),
                    None,
                    None,
                    None,
                    None,
                    f"❌ Generation Error: {err}",
                )

            display_img = (
                res.onion_skin_image if onion_active else res.current_frame_image
            )
            max_idx = max(1, res.total_frames - 1)

            # Find atlas path
            atlas_path = None
            if studio.pipeline:
                # Resolve output atlas path if present
                for p in studio.working_dir.glob(f"{act}_{n_frames}f/atlas.png"):
                    atlas_path = str(p)
                    break

            return (
                display_img,
                res.gif_path,
                res.atlas_image,
                gr.Slider(minimum=0, maximum=max_idx, value=0),
                atlas_path or res.gif_path,
                res.zip_path,
                res.manifest_path,
                res.gif_path,
                res.status_message,
            )

        generate_btn.click(
            fn=on_generate_click,
            inputs=[
                input_image,
                action_dropdown,
                frames_slider,
                fps_slider,
                layout_dropdown,
                manifest_dropdown,
                squash_checkbox,
                anchor_checkbox,
                refine_checkbox,
                engine_dropdown,
                comfyui_server_input,
                onion_skin_checkbox,
            ],
            outputs=[
                player_display,
                gif_display,
                atlas_display,
                scrubber_slider,
                download_atlas,
                download_zip,
                download_manifest,
                download_gif,
                status_box,
            ],
        )

        def on_scrub_change(frame_idx: int, onion_active: bool):
            img = studio.get_display_image(
                frame_index=int(frame_idx), show_onion_skin=bool(onion_active)
            )
            return img

        scrubber_slider.change(
            fn=on_scrub_change,
            inputs=[scrubber_slider, onion_skin_checkbox],
            outputs=[player_display],
        )

        def on_onion_toggle(onion_active: bool, frame_idx: int):
            img = studio.get_display_image(
                frame_index=int(frame_idx), show_onion_skin=bool(onion_active)
            )
            return img

        onion_skin_checkbox.change(
            fn=on_onion_toggle,
            inputs=[onion_skin_checkbox, scrubber_slider],
            outputs=[player_display],
        )

        def on_refresh_comfy_status(srv_addr: str) -> str:
            target_url = f"http://{srv_addr}" if not srv_addr.startswith("http") else srv_addr
            mgr = ComfyUIManager(base_url=target_url)
            if mgr.is_server_running():
                return f"🟢 ComfyUI Server ({srv_addr}) is Online"
            return f"🔴 ComfyUI Server ({srv_addr}) is Offline"

        def on_launch_comfy_server(srv_addr: str) -> str:
            target_url = f"http://{srv_addr}" if not srv_addr.startswith("http") else srv_addr
            mgr = ComfyUIManager(base_url=target_url)
            if mgr.is_server_running():
                return f"🟢 ComfyUI Server ({srv_addr}) is already Online"
            try:
                mgr.start_server(lowvram=True, wait_ready=True, timeout=25.0)
                return f"🟢 ComfyUI Server ({srv_addr}) started successfully!"
            except Exception as e:
                return f"❌ Failed to start ComfyUI: {e}"

        refresh_comfy_btn.click(
            fn=on_refresh_comfy_status,
            inputs=[comfyui_server_input],
            outputs=[comfy_status_box],
        )
        launch_comfy_btn.click(
            fn=on_launch_comfy_server,
            inputs=[comfyui_server_input],
            outputs=[comfy_status_box],
        )

    return demo


# ============================================================================
# CLI Entry Point
# ============================================================================

@click.command(
    name="pyactionsprite-web",
    context_settings=dict(help_option_names=["-h", "--help"]),
    help="Launch the PyActionSprite Interactive Web Studio (Phase 10).",
)
@click.option(
    "--host",
    default="127.0.0.1",
    show_default=True,
    help="Host address to bind the web server.",
)
@click.option(
    "--port",
    "-p",
    default=7860,
    show_default=True,
    type=int,
    help="Port to run the Gradio studio on.",
)
@click.option(
    "--share/--no-share",
    default=False,
    show_default=True,
    help="Create a public shareable Gradio link.",
)
@click.option(
    "--inbrowser/--no-inbrowser",
    default=True,
    show_default=True,
    help="Automatically open browser window on launch.",
)
@click.option(
    "--with-comfyui/--no-comfyui",
    default=False,
    show_default=True,
    help="Automatically launch local ComfyUI server in the background.",
)
def cli_main(host: str, port: int, share: bool, inbrowser: bool, with_comfyui: bool) -> None:
    """Launch the Gradio web application."""
    if with_comfyui:
        mgr = ComfyUIManager()
        mgr.start_server(lowvram=True, wait_ready=True)

    demo = build_web_studio()
    demo.launch(
        server_name=host,
        server_port=port,
        share=share,
        inbrowser=inbrowser,
    )


def main() -> None:
    """Console script entry point."""
    cli_main()


if __name__ == "__main__":
    main()
