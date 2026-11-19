"""BioVision Hierarchy (BVH) motion capture file parser and animation representation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


class BVHParseError(Exception):
    """Raised when parsing BVH motion capture data fails due to syntax or semantic errors."""
    pass


@dataclass
class BVHJoint:
    """Node in a BVH skeletal hierarchy tree."""

    name: str
    offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    channels: List[str] = field(default_factory=list)
    channel_indices: List[int] = field(default_factory=list)
    children: List["BVHJoint"] = field(default_factory=list)
    parent: Optional["BVHJoint"] = None
    is_end_site: bool = False

    def add_child(self, child: "BVHJoint") -> None:
        """Add child joint to hierarchy."""
        child.parent = self
        self.children.append(child)


@dataclass
class BVHAnimation:
    """Parsed BVH animation sequence with skeletal hierarchy and channel motion data."""

    root: BVHJoint
    frame_count: int
    frame_time: float
    motion_data: np.ndarray  # Shape: (frame_count, total_channels)
    joints_by_name: Dict[str, BVHJoint] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.joints_by_name:
            self._index_joints(self.root)

    def _index_joints(self, joint: BVHJoint) -> None:
        """Recursively index all joints by name."""
        if not joint.is_end_site:
            self.joints_by_name[joint.name] = joint
        for child in joint.children:
            self._index_joints(child)

    def get_joint_names(self) -> List[str]:
        """Return ordered list of non-end-site joint names in the skeleton."""
        names: List[str] = []

        def traverse(j: BVHJoint) -> None:
            if not j.is_end_site:
                names.append(j.name)
            for c in j.children:
                traverse(c)

        traverse(self.root)
        return names

    def get_joint(self, name: str) -> Optional[BVHJoint]:
        """Retrieve a joint by name."""
        return self.joints_by_name.get(name)

    def get_root_translation(self, frame_index: int) -> Tuple[float, float, float]:
        """Get 3D root translation (X, Y, Z) at the given frame index."""
        if frame_index < 0 or frame_index >= self.frame_count:
            raise IndexError(f"Frame index {frame_index} out of range [0, {self.frame_count})")

        root = self.root
        tx, ty, tz = 0.0, 0.0, 0.0
        for ch, idx in zip(root.channels, root.channel_indices):
            ch_lower = ch.lower()
            if "xpos" in ch_lower:
                tx = float(self.motion_data[frame_index, idx])
            elif "ypos" in ch_lower:
                ty = float(self.motion_data[frame_index, idx])
            elif "zpos" in ch_lower:
                tz = float(self.motion_data[frame_index, idx])
        return (tx, ty, tz)

    def get_joint_rotation(self, name: str, frame_index: int) -> Tuple[float, float, float]:
        """Get 3D rotation Euler angles in degrees for joint at frame index.

        Returns:
            Tuple of 3 rotation angles in the channel order defined for that joint.
        """
        if frame_index < 0 or frame_index >= self.frame_count:
            raise IndexError(f"Frame index {frame_index} out of range [0, {self.frame_count})")

        joint = self.get_joint(name)
        if joint is None:
            raise KeyError(f"Joint '{name}' not found in BVH animation")

        rot_values: List[float] = []
        for ch, idx in zip(joint.channels, joint.channel_indices):
            if "rot" in ch.lower():
                rot_values.append(float(self.motion_data[frame_index, idx]))

        while len(rot_values) < 3:
            rot_values.append(0.0)

        return (rot_values[0], rot_values[1], rot_values[2])


class BVHParser:
    """Parser for BioVision Hierarchy (BVH) motion capture files and string streams."""

    def parse_file(self, file_path: Union[str, Path]) -> BVHAnimation:
        """Parse BVH from a file path."""
        p = Path(file_path)
        if not p.exists():
            raise BVHParseError(f"BVH file does not exist: {p}")
        text = p.read_text(encoding="utf-8")
        return self.parse_string(text)

    def parse_string(self, text: str) -> BVHAnimation:
        """Parse BVH from raw text string."""
        tokens = text.split()
        if not tokens:
            raise BVHParseError("Empty BVH input")

        token_idx = 0
        num_tokens = len(tokens)

        def next_token() -> str:
            nonlocal token_idx
            if token_idx >= num_tokens:
                raise BVHParseError("Unexpected end of BVH tokens")
            tok = tokens[token_idx]
            token_idx += 1
            return tok

        def peek_token() -> Optional[str]:
            if token_idx < num_tokens:
                return tokens[token_idx]
            return None

        first_tok = next_token()
        if first_tok != "HIERARCHY":
            raise BVHParseError(f"Expected 'HIERARCHY' as first token, got '{first_tok}'")

        root_kw = next_token()
        if root_kw != "ROOT":
            raise BVHParseError(f"Expected 'ROOT' keyword, got '{root_kw}'")

        root_name = next_token()
        root_joint = BVHJoint(name=root_name)

        open_brace = next_token()
        if open_brace != "{":
            raise BVHParseError(f"Expected '{{' after ROOT '{root_name}', got '{open_brace}'")

        current_channel_offset = 0

        def parse_joint(joint: BVHJoint) -> None:
            nonlocal current_channel_offset
            while True:
                tok = next_token()
                if tok == "}":
                    break
                elif tok == "OFFSET":
                    ox = float(next_token())
                    oy = float(next_token())
                    oz = float(next_token())
                    joint.offset = (ox, oy, oz)
                elif tok == "CHANNELS":
                    num_channels = int(next_token())
                    joint.channels = []
                    joint.channel_indices = []
                    for _ in range(num_channels):
                        ch_name = next_token()
                        joint.channels.append(ch_name)
                        joint.channel_indices.append(current_channel_offset)
                        current_channel_offset += 1
                elif tok == "JOINT":
                    child_name = next_token()
                    child_brace = next_token()
                    if child_brace != "{":
                        raise BVHParseError(f"Expected '{{' after JOINT '{child_name}', got '{child_brace}'")
                    child_joint = BVHJoint(name=child_name)
                    joint.add_child(child_joint)
                    parse_joint(child_joint)
                elif tok == "End":
                    site_tok = next_token()
                    if site_tok != "Site":
                        raise BVHParseError(f"Expected 'Site' after 'End', got '{site_tok}'")
                    end_brace = next_token()
                    if end_brace != "{":
                        raise BVHParseError(f"Expected '{{' after 'End Site', got '{end_brace}'")
                    end_joint = BVHJoint(name=f"{joint.name}_end", is_end_site=True)
                    joint.add_child(end_joint)
                    parse_joint(end_joint)
                else:
                    raise BVHParseError(f"Unexpected token in HIERARCHY: '{tok}'")

        parse_joint(root_joint)

        # Parse MOTION section
        motion_tok = next_token()
        if motion_tok != "MOTION":
            raise BVHParseError(f"Expected 'MOTION' section, got '{motion_tok}'")

        frames_kw = next_token()
        if frames_kw != "Frames:":
            raise BVHParseError(f"Expected 'Frames:' keyword, got '{frames_kw}'")
        frame_count = int(next_token())

        frame_time_kw1 = next_token()
        frame_time_kw2 = next_token()
        if f"{frame_time_kw1} {frame_time_kw2}" != "Frame Time:":
            raise BVHParseError(f"Expected 'Frame Time:' keyword, got '{frame_time_kw1} {frame_time_kw2}'")
        frame_time = float(next_token())

        total_channels = current_channel_offset
        expected_values = frame_count * total_channels
        remaining_tokens = tokens[token_idx:]

        if len(remaining_tokens) < expected_values:
            raise BVHParseError(
                f"Expected {expected_values} motion values for {frame_count} frames x {total_channels} channels, "
                f"got {len(remaining_tokens)}"
            )

        motion_values = np.array(
            [float(v) for v in remaining_tokens[:expected_values]],
            dtype=np.float32,
        )
        motion_data = motion_values.reshape((frame_count, total_channels))

        return BVHAnimation(
            root=root_joint,
            frame_count=frame_count,
            frame_time=frame_time,
            motion_data=motion_data,
        )
