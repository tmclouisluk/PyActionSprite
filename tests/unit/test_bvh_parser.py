"""Unit tests for BVH (BioVision Hierarchy) motion capture parser (Phase 1)."""

import pytest
import numpy as np

from py_action_sprite.core.motion.bvh_parser import (
    BVHAnimation,
    BVHJoint,
    BVHParser,
    BVHParseError,
)

SAMPLE_BVH_TEXT = """HIERARCHY
ROOT Hips
{
	OFFSET 0.00 0.00 0.00
	CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
	JOINT Chest
	{
		OFFSET 0.00 5.00 0.00
		CHANNELS 3 Zrotation Xrotation Yrotation
		End Site
		{
			OFFSET 0.00 4.00 0.00
		}
	}
	JOINT LeftLeg
	{
		OFFSET -2.00 -4.00 0.00
		CHANNELS 3 Zrotation Xrotation Yrotation
		End Site
		{
			OFFSET 0.00 -6.00 0.00
		}
	}
}
MOTION
Frames: 3
Frame Time: 0.0333333
0.0 0.0 0.0 0.0 0.0 0.0 10.0 0.0 0.0 -15.0 0.0 0.0
0.0 1.0 0.0 5.0 0.0 0.0 12.0 0.0 0.0 -20.0 0.0 0.0
0.0 0.5 0.0 2.5 0.0 0.0 11.0 0.0 0.0 -18.0 0.0 0.0
"""


class TestBVHParser:
    """Test suite for BVHParser parsing capabilities and data representations."""

    def test_parse_from_string(self):
        """Verify parsing a valid BVH string into a BVHAnimation object."""
        parser = BVHParser()
        anim = parser.parse_string(SAMPLE_BVH_TEXT)

        assert isinstance(anim, BVHAnimation)
        assert anim.frame_count == 3
        assert pytest.approx(anim.frame_time, 1e-4) == 0.0333333
        assert anim.root.name == "Hips"
        assert len(anim.root.children) == 2

    def test_joint_hierarchy_and_offsets(self):
        """Verify joint names, tree structure, offsets, and channels."""
        parser = BVHParser()
        anim = parser.parse_string(SAMPLE_BVH_TEXT)

        root = anim.root
        assert root.offset == (0.0, 0.0, 0.0)
        assert root.channels == [
            "Xposition",
            "Yposition",
            "Zposition",
            "Zrotation",
            "Xrotation",
            "Yrotation",
        ]

        child_names = [c.name for c in root.children]
        assert "Chest" in child_names
        assert "LeftLeg" in child_names

        chest = next(c for c in root.children if c.name == "Chest")
        assert chest.offset == (0.0, 5.0, 0.0)
        assert chest.channels == ["Zrotation", "Xrotation", "Yrotation"]

    def test_motion_matrix_values(self):
        """Verify the parsed motion data matrix shape and channel values."""
        parser = BVHParser()
        anim = parser.parse_string(SAMPLE_BVH_TEXT)

        # 6 channels for Hips + 3 for Chest + 3 for LeftLeg = 12 channels total
        assert anim.motion_data.shape == (3, 12)

        # Frame 0 values
        np.testing.assert_allclose(
            anim.motion_data[0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, -15.0, 0.0, 0.0],
        )

        # Frame 1 root translation
        assert anim.get_root_translation(1) == (0.0, 1.0, 0.0)

        # Frame 1 joint rotations (Euler degrees)
        assert anim.get_joint_rotation("Chest", 1) == (12.0, 0.0, 0.0)
        assert anim.get_joint_rotation("LeftLeg", 1) == (-20.0, 0.0, 0.0)

    def test_get_joint_names_list(self):
        """Verify retrieving the complete flat list of joint names."""
        parser = BVHParser()
        anim = parser.parse_string(SAMPLE_BVH_TEXT)

        names = anim.get_joint_names()
        assert names == ["Hips", "Chest", "LeftLeg"]

    def test_parse_invalid_syntax_raises_error(self):
        """Verify syntax errors raise BVHParseError."""
        parser = BVHParser()

        with pytest.raises(BVHParseError):
            parser.parse_string("NOT_A_BVH_FILE")

        with pytest.raises(BVHParseError):
            # Missing MOTION section
            parser.parse_string("HIERARCHY\nROOT Hips\n{\n}\n")

    def test_parse_from_file(self, tmp_path):
        """Verify parsing directly from a filesystem file path."""
        bvh_file = tmp_path / "test.bvh"
        bvh_file.write_text(SAMPLE_BVH_TEXT, encoding="utf-8")

        parser = BVHParser()
        anim = parser.parse_file(bvh_file)

        assert anim.frame_count == 3
        assert anim.root.name == "Hips"
