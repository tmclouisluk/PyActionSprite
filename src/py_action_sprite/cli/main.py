"""Command-line interface (CLI) for PyActionSprite (Phase 9).

Production-grade command-line tool with Rich progress indicators,
batch processing capabilities, and multi-engine manifest exports.
"""

import glob
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple, Union

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from py_action_sprite import __version__
from py_action_sprite.domain.enums import ActionType, AtlasLayout, ManifestFormat
from py_action_sprite.domain.exceptions import (
    ConfigurationError,
    KinematicError,
    PyActionSpriteError,
)
from py_action_sprite.domain.models import PipelineResult
from py_action_sprite.services.pipeline import ActionSpritePipeline


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def _resolve_batch_inputs(input_pattern: str) -> List[Path]:
    """Resolve file paths matching a directory or wildcard glob pattern.

    Args:
        input_pattern: File path, directory path, or glob pattern string.

    Returns:
        Sorted list of matching Path objects.
    """
    path_obj = Path(input_pattern)
    if path_obj.is_dir():
        # Directory input: search for all supported image extensions
        files: List[Path] = []
        for ext in SUPPORTED_EXTENSIONS:
            files.extend(path_obj.glob(f"*{ext}"))
            files.extend(path_obj.glob(f"*{ext.upper()}"))
        return sorted(list(set(files)))

    # Wildcard glob pattern (e.g. "path/*.png")
    matched_strs = glob.glob(input_pattern)
    matched_paths = [Path(p) for p in matched_strs if Path(p).is_file()]
    filtered = [p for p in matched_paths if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    return sorted(filtered)


@click.command(
    name="pyactionsprite",
    context_settings=dict(help_option_names=["-h", "--help"]),
    help="Local AI-powered 2D character action sprite generation pipeline.",
)
@click.option(
    "--input",
    "-i",
    "input_path",
    required=True,
    type=click.Path(exists=False),
    help="Path to character image, image directory, or wildcard glob pattern.",
)
@click.option(
    "--action",
    "-a",
    default=ActionType.RUN.value,
    show_default=True,
    type=click.Choice([a.value for a in ActionType], case_sensitive=False),
    help="Target action animation to generate.",
)
@click.option(
    "--frames",
    "-n",
    default=8,
    show_default=True,
    type=click.IntRange(min=2, max=64),
    help="Number of animation frames to generate (2-64).",
)
@click.option(
    "--layout",
    "-l",
    default=AtlasLayout.HORIZONTAL_STRIP.value,
    show_default=True,
    type=click.Choice([l.value for l in AtlasLayout], case_sensitive=False),
    help="Atlas layout in the output sprite sheet PNG.",
)
@click.option(
    "--manifest",
    "--manifest-format",
    "-m",
    "manifest_format",
    default="generic",
    show_default=True,
    type=click.Choice(
        [
            "generic",
            "godot",
            "unity",
            "phaser",
            "godot_4",
            "unity_atlas",
            "phaser_array",
            "phaser_hash",
        ],
        case_sensitive=False,
    ),
    help="Target game engine metadata JSON manifest format.",
)
@click.option(
    "--squash/--no-squash",
    default=True,
    show_default=True,
    help="Toggle volume-preserving squash & stretch secondary physics.",
)
@click.option(
    "--anchor/--no-anchor",
    default=True,
    show_default=True,
    help="Toggle ground-contact baseline stabilization.",
)
@click.option(
    "--fps",
    default=12,
    show_default=True,
    type=click.IntRange(min=1, max=60),
    help="Target playback frame rate (1-60).",
)
@click.option(
    "--output",
    "-o",
    "output_path",
    default=None,
    help="Destination path for output atlas PNG (or destination folder in batch mode).",
)
@click.option(
    "--export-frames/--no-export-frames",
    default=False,
    show_default=True,
    help="Export individual frame PNGs alongside the atlas.",
)
@click.option(
    "--export-gif/--no-export-gif",
    default=True,
    show_default=True,
    help="Export an animated preview GIF.",
)
@click.option(
    "--export-json/--no-export-json",
    default=True,
    show_default=True,
    help="Export engine metadata JSON manifest.",
)
@click.option(
    "--clean-input/--no-clean-input",
    default=None,
    help="Force PyReBack background removal on input image (defaults to auto-detect).",
)
@click.option(
    "--refine-edges/--no-refine-edges",
    default=True,
    show_default=True,
    help="Apply 3-tier sub-pixel edge refinement and color despill.",
)
@click.option(
    "--engine",
    default="animated_drawings",
    show_default=True,
    type=click.Choice(["animated_drawings", "neural_tps", "procedural", "comfyui"], case_sensitive=False),
    help="Animation generation engine backend.",
)
@click.option(
    "--comfyui-server",
    default="127.0.0.1:8188",
    show_default=True,
    help="Server address for ComfyUI API backend (when --engine comfyui is used).",
)
@click.option(
    "--margin",
    default=10,
    show_default=True,
    type=click.IntRange(min=0),
    help="Ground baseline margin in pixels.",
)
@click.option(
    "--batch/--no-batch",
    default=False,
    show_default=True,
    help="Explicitly enable batch processing for directories or wildcard patterns.",
)
@click.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress banners, progress bars, and informational messages.",
)
@click.option(
    "--verbose",
    is_flag=True,
    default=False,
    help="Enable verbose error output with stack traces.",
)
@click.version_option(
    version=__version__,
    prog_name="pyactionsprite",
    message="%(prog)s version %(version)s",
)
def cli(
    input_path: str,
    action: str,
    frames: int,
    layout: str,
    manifest_format: str,
    squash: bool,
    anchor: bool,
    fps: int,
    output_path: Optional[str],
    export_frames: bool,
    export_gif: bool,
    export_json: bool,
    clean_input: Optional[bool],
    refine_edges: bool,
    margin: int,
    engine: str,
    comfyui_server: str,
    batch: bool,
    quiet: bool,
    verbose: bool,
) -> None:
    """Generate engine-ready 2D animated sprite sheets from a character image."""
    console = Console(quiet=quiet)

    # 1. Detect if batch mode is triggered
    is_glob = any(char in input_path for char in ["*", "?", "[", "]"])
    is_dir = Path(input_path).is_dir() if not is_glob else False
    is_batch_mode = batch or is_dir or is_glob

    # 2. Resolve input images
    if is_batch_mode:
        input_files = _resolve_batch_inputs(input_path)
        if not input_files:
            raise click.ClickException(
                f"No supported image files ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) "
                f"found for input path: '{input_path}'"
            )
    else:
        file_path = Path(input_path)
        if not file_path.exists():
            raise click.ClickException(f"Input file not found: '{input_path}'")
        if not file_path.is_file():
            raise click.ClickException(f"Input path is not a regular file: '{input_path}'")
        input_files = [file_path]

    # 3. Print Banner
    if not quiet:
        console.print(
            Panel.fit(
                f"[bold magenta]PyActionSprite[/bold magenta] [cyan]v{__version__}[/cyan] — "
                f"2D Character Action Sprite Generator\n"
                f"Action: [bold yellow]{action.upper()}[/bold yellow] | "
                f"Frames: [bold yellow]{frames}[/bold yellow] | "
                f"Layout: [bold yellow]{layout}[/bold yellow] | "
                f"FPS: [bold yellow]{fps}[/bold yellow]",
                border_style="magenta",
            )
        )

    pipeline = ActionSpritePipeline()

    # 4. Prepare batch output directory if applicable
    batch_out_dir: Optional[Path] = None
    if is_batch_mode and output_path is not None:
        batch_out_dir = Path(output_path)
        batch_out_dir.mkdir(parents=True, exist_ok=True)

    # 5. Process character inputs
    results: List[Tuple[Path, PipelineResult, float]] = []

    try:
        if is_batch_mode and not quiet:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                batch_task = progress.add_task(
                    f"Processing {len(input_files)} characters...", total=len(input_files)
                )

                for item in input_files:
                    target_out = (
                        batch_out_dir / f"{item.stem}_{action}_atlas.png"
                        if batch_out_dir is not None
                        else item.parent / f"{item.stem}_{action}_atlas.png"
                    )
                    t0 = time.perf_counter()
                    res = pipeline.generate(
                        input_image=item,
                        action=action,
                        number_of_frames=frames,
                        output_path=target_out,
                        layout=layout,
                        manifest_format=manifest_format,
                        fps=fps,
                        ground_alignment=anchor,
                        squash_stretch=squash,
                        margin=margin,
                        export_frames=export_frames,
                        export_gif=export_gif,
                        export_json=export_json,
                        clean_input=clean_input,
                        refine_edges=refine_edges,
                        engine=engine.lower(),
                        comfyui_server=comfyui_server,
                    )
                    duration = time.perf_counter() - t0
                    results.append((item, res, duration))
                    progress.advance(batch_task)

        else:
            # Single file or quiet batch execution
            for item in input_files:
                if is_batch_mode:
                    target_out = (
                        batch_out_dir / f"{item.stem}_{action}_atlas.png"
                        if batch_out_dir is not None
                        else item.parent / f"{item.stem}_{action}_atlas.png"
                    )
                else:
                    if output_path is not None:
                        out_p = Path(output_path)
                        if out_p.is_dir() or str(output_path).endswith(("/", "\\")):
                            target_out = out_p / f"{item.stem}_{action}_atlas.png"
                        else:
                            target_out = out_p
                    else:
                        target_out = item.parent / f"{item.stem}_{action}_atlas.png"

                t0 = time.perf_counter()

                if not quiet:
                    with Progress(
                        SpinnerColumn(),
                        TextColumn("[progress.description]{task.description}"),
                        TimeElapsedColumn(),
                        console=console,
                        transient=True,
                    ) as progress:
                        task_id = progress.add_task(
                            f"Generating [bold yellow]{action}[/bold yellow] animation for [bold green]{item.name}[/bold green]...",
                            total=None,
                        )
                        res = pipeline.generate(
                            input_image=item,
                            action=action,
                            number_of_frames=frames,
                            output_path=target_out,
                            layout=layout,
                            manifest_format=manifest_format,
                            fps=fps,
                            ground_alignment=anchor,
                            squash_stretch=squash,
                            margin=margin,
                            export_frames=export_frames,
                            export_gif=export_gif,
                            export_json=export_json,
                            clean_input=clean_input,
                            refine_edges=refine_edges,
                            engine=engine.lower(),
                        )
                else:
                    res = pipeline.generate(
                        input_image=item,
                        action=action,
                        number_of_frames=frames,
                        output_path=target_out,
                        layout=layout,
                        manifest_format=manifest_format,
                        fps=fps,
                        ground_alignment=anchor,
                        squash_stretch=squash,
                        margin=margin,
                        export_frames=export_frames,
                        export_gif=export_gif,
                        export_json=export_json,
                        clean_input=clean_input,
                        refine_edges=refine_edges,
                        engine=engine.lower(),
                        comfyui_server=comfyui_server,
                    )

                duration = time.perf_counter() - t0
                results.append((item, res, duration))

    except (PyActionSpriteError, ConfigurationError, KinematicError, FileNotFoundError) as err:
        if verbose:
            raise
        raise click.ClickException(f"Pipeline generation failed: {err}") from err
    except Exception as err:
        if verbose:
            raise
        raise click.ClickException(f"Unexpected error: {err}") from err

    # 6. Summary Table Output
    if not quiet:
        table = Table(
            title="Generated Sprite Assets",
            header_style="bold cyan",
            border_style="dim",
        )
        table.add_column("Character", style="bold green")
        table.add_column("Action", style="yellow")
        table.add_column("Frames", justify="right")
        table.add_column("Atlas PNG", style="cyan")
        table.add_column("Manifest JSON", style="blue")
        table.add_column("Preview GIF", style="magenta")
        table.add_column("Elapsed", justify="right", style="green")

        for src_path, res, dur in results:
            table.add_row(
                src_path.name,
                action,
                str(len(res.frames)),
                res.atlas_path.name if res.atlas_path else "—",
                res.manifest_path.name if res.manifest_path else "—",
                res.gif_path.name if res.gif_path else "—",
                f"{dur:.2f}s",
            )

        console.print()
        console.print(table)
        console.print(
            f"[bold green]✔ Done![/bold green] Successfully generated {len(results)} sprite animation set(s)."
        )


def main() -> None:
    """CLI execution entrypoint."""
    cli()


if __name__ == "__main__":
    main()
