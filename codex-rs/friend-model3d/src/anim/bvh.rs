//! Reader for BVH motion-capture files.
//!
//! A BVH file is a joint hierarchy (each joint has an offset from its parent
//! and a list of channels) followed by one row of channel values per frame.
//! In the rest pose every rotation is zero, so a joint's world rotation in a
//! frame is also how far it has turned from rest.

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;

use crate::math::Quat;
use crate::math::Vec3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    PositionX,
    PositionY,
    PositionZ,
    RotationX,
    RotationY,
    RotationZ,
}

impl Channel {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "Xposition" => Self::PositionX,
            "Yposition" => Self::PositionY,
            "Zposition" => Self::PositionZ,
            "Xrotation" => Self::RotationX,
            "Yrotation" => Self::RotationY,
            "Zrotation" => Self::RotationZ,
            other => bail!("unknown BVH channel {other:?}"),
        })
    }
}

#[derive(Clone, Debug)]
pub struct BvhJoint {
    pub name: String,
    pub parent: Option<usize>,
    /// Position relative to the parent joint in the rest pose.
    pub offset: Vec3,
    pub channels: Vec<Channel>,
    /// Index of this joint's first value within a frame row.
    channel_start: usize,
}

#[derive(Clone, Debug)]
pub struct Bvh {
    pub joints: Vec<BvhJoint>,
    /// Seconds between frames.
    pub frame_time: f32,
    frame_count: usize,
    channel_count: usize,
    values: Vec<f32>,
    /// Each joint's rotation relative to its parent in the rest pose. BVH
    /// files rest with every joint unrotated; other skeletons may not.
    rest_local: Vec<Quat>,
}

impl Bvh {
    pub fn parse(text: &str) -> Result<Self> {
        let mut tokens = text.split_whitespace();
        let mut next = |what: &str| {
            tokens
                .next()
                .with_context(|| format!("BVH file ended while reading {what}"))
        };
        if next("header")? != "HIERARCHY" {
            bail!("not a BVH file (missing HIERARCHY)");
        }

        let mut joints: Vec<BvhJoint> = Vec::new();
        let mut stack: Vec<Option<usize>> = Vec::new();
        let mut channel_count = 0usize;
        // Whether the block being read is an end site, which has no joint.
        let mut in_end_site = false;
        loop {
            match next("hierarchy")? {
                "ROOT" | "JOINT" => {
                    let name = next("joint name")?.to_string();
                    if next("joint block")? != "{" {
                        bail!("expected an opening brace after joint {name}");
                    }
                    let parent = stack.last().copied().flatten();
                    joints.push(BvhJoint {
                        name,
                        parent,
                        offset: Vec3::ZERO,
                        channels: Vec::new(),
                        channel_start: channel_count,
                    });
                    stack.push(Some(joints.len() - 1));
                }
                "End" => {
                    next("end site")?;
                    if next("end site block")? != "{" {
                        bail!("expected an opening brace after End Site");
                    }
                    in_end_site = true;
                    stack.push(None);
                }
                "OFFSET" => {
                    let mut offset = [0.0f32; 3];
                    for value in &mut offset {
                        *value = parse_number(next("offset")?)?;
                    }
                    if !in_end_site {
                        let joint = joints
                            .last_mut()
                            .context("OFFSET appears before any joint")?;
                        joint.offset = Vec3::from_array(offset);
                    }
                }
                "CHANNELS" => {
                    let count: usize = next("channel count")?
                        .parse()
                        .ok()
                        .context("channel count is not a number")?;
                    let joint = joints
                        .last_mut()
                        .context("CHANNELS appears before any joint")?;
                    for _ in 0..count {
                        joint.channels.push(Channel::parse(next("channel name")?)?);
                    }
                    joint.channel_start = channel_count;
                    channel_count += count;
                }
                "}" => {
                    if stack.pop().context("unbalanced closing brace")?.is_none() {
                        in_end_site = false;
                    }
                }
                "MOTION" => break,
                other => bail!("unexpected token {other:?} in BVH hierarchy"),
            }
        }
        if joints.is_empty() {
            bail!("BVH file defines no joints");
        }

        if next("frame count")? != "Frames:" {
            bail!("expected Frames: after MOTION");
        }
        let frame_count: usize = next("frame count")?
            .parse()
            .ok()
            .context("frame count is not a number")?;
        if next("frame time")? != "Frame" || next("frame time")? != "Time:" {
            bail!("expected Frame Time: after the frame count");
        }
        let frame_time = parse_number(next("frame time")?)?;
        if frame_time.is_nan() || frame_time <= 0.0 {
            bail!("frame time must be positive");
        }

        let mut values = Vec::with_capacity(frame_count * channel_count);
        for token in tokens {
            values.push(parse_number(token)?);
        }
        let rest_local = vec![Quat::IDENTITY; joints.len()];
        if values.len() != frame_count * channel_count {
            bail!(
                "BVH motion has {} values, expected {} ({frame_count} frames of {channel_count} channels)",
                values.len(),
                frame_count * channel_count
            );
        }
        Ok(Self {
            joints,
            frame_time,
            frame_count,
            channel_count,
            values,
            rest_local,
        })
    }

    /// Build a recording from joints and frame rows directly. Each joint is
    /// `(name, parent, offset, channels)`, parents before children; `values`
    /// holds one row per frame with every joint's channel values in order.
    pub fn from_parts(
        joints: Vec<(String, Option<usize>, Vec3, Vec<Channel>)>,
        frame_time: f32,
        values: Vec<f32>,
    ) -> Result<Self> {
        let mut channel_count = 0;
        let mut built = Vec::with_capacity(joints.len());
        for (index, (name, parent, offset, channels)) in joints.into_iter().enumerate() {
            if parent.is_some_and(|parent| parent >= index) {
                bail!("joint {name} is listed before its parent");
            }
            let channel_start = channel_count;
            channel_count += channels.len();
            built.push(BvhJoint {
                name,
                parent,
                offset,
                channels,
                channel_start,
            });
        }
        if channel_count == 0 || !values.len().is_multiple_of(channel_count) {
            bail!(
                "recording has {} values, not a whole number of {channel_count}-channel frames",
                values.len()
            );
        }
        if frame_time.is_nan() || frame_time <= 0.0 {
            bail!("frame time must be positive");
        }
        let rest_local = vec![Quat::IDENTITY; built.len()];
        Ok(Self {
            joints: built,
            frame_time,
            frame_count: values.len() / channel_count,
            channel_count,
            values,
            rest_local,
        })
    }

    pub fn frame_count(&self) -> usize {
        self.frame_count
    }

    /// Time of the last frame, in seconds.
    pub fn duration(&self) -> f32 {
        self.frame_count.saturating_sub(1) as f32 * self.frame_time
    }

    pub fn joint(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|joint| joint.name == name)
    }

    /// Take the rest pose from one frame of another recording of the same
    /// skeleton, matching joints by name. Skeletons whose joints are turned
    /// in their rest pose (Mixamo's are, each along its bone) need this; a
    /// recording of the performer standing in a T-pose supplies it.
    pub fn set_rest_from(&mut self, reference: &Bvh, frame: usize) {
        let frame = frame.min(reference.frame_count.saturating_sub(1));
        for (index, joint) in self.joints.iter().enumerate() {
            if let Some(other) = reference.joint(&joint.name) {
                self.rest_local[index] = reference.local(other, frame).0;
            }
        }
    }

    /// World rotation and position of every joint in the rest pose, with the
    /// root at the origin.
    pub fn rest_pose(&self) -> (Vec<Quat>, Vec<Vec3>) {
        let mut rotations = vec![Quat::IDENTITY; self.joints.len()];
        let mut positions = vec![Vec3::ZERO; self.joints.len()];
        for (index, joint) in self.joints.iter().enumerate() {
            match joint.parent {
                Some(parent) => {
                    rotations[index] = (rotations[parent] * self.rest_local[index]).normalized();
                    positions[index] = positions[parent] + rotations[parent].rotate(joint.offset);
                }
                None => {
                    rotations[index] = self.rest_local[index];
                    positions[index] = joint.offset;
                }
            }
        }
        (rotations, positions)
    }

    /// World position of every joint in the rest pose.
    pub fn rest_positions(&self) -> Vec<Vec3> {
        self.rest_pose().1
    }

    /// A joint's rotation and translation relative to its parent in one frame.
    fn local(&self, joint_index: usize, frame: usize) -> (Quat, Vec3) {
        let joint = &self.joints[joint_index];
        let row = &self.values[frame * self.channel_count..(frame + 1) * self.channel_count];
        let mut translation = joint.offset;
        let mut rotation = Quat::IDENTITY;
        // Channels apply in the order listed, the first being outermost.
        for (slot, channel) in joint.channels.iter().enumerate() {
            let value = row[joint.channel_start + slot];
            let turn = |axis: Vec3| Quat::from_axis_angle(axis, value.to_radians());
            match channel {
                Channel::PositionX => translation.x = joint.offset.x + value,
                Channel::PositionY => translation.y = joint.offset.y + value,
                Channel::PositionZ => translation.z = joint.offset.z + value,
                Channel::RotationX => rotation = rotation * turn(Vec3::new(1.0, 0.0, 0.0)),
                Channel::RotationY => rotation = rotation * turn(Vec3::new(0.0, 1.0, 0.0)),
                Channel::RotationZ => rotation = rotation * turn(Vec3::new(0.0, 0.0, 1.0)),
            }
        }
        (rotation, translation)
    }

    /// World rotation and position of every joint in one frame.
    pub fn pose(&self, frame: usize, rotations: &mut Vec<Quat>, positions: &mut Vec<Vec3>) {
        rotations.clear();
        rotations.resize(self.joints.len(), Quat::IDENTITY);
        positions.clear();
        positions.resize(self.joints.len(), Vec3::ZERO);
        let frame = frame.min(self.frame_count.saturating_sub(1));
        for (index, joint) in self.joints.iter().enumerate() {
            let (rotation, translation) = self.local(index, frame);
            match joint.parent {
                Some(parent) => {
                    rotations[index] = (rotations[parent] * rotation).normalized();
                    positions[index] = positions[parent] + rotations[parent].rotate(translation);
                }
                None => {
                    rotations[index] = rotation.normalized();
                    positions[index] = translation;
                }
            }
        }
    }
}

fn parse_number(token: &str) -> Result<f32> {
    token
        .parse()
        .ok()
        .with_context(|| format!("expected a number in BVH data, got {token:?}"))
}

#[cfg(test)]
pub(crate) mod test_support {
    /// A two-joint recording: `Hips` with a `Head` one unit above it.
    /// `frames` rows are `[hips x, y, z, hips rz, ry, rx, head rz, ry, rx]`.
    pub(crate) fn two_joint_bvh(frames: &[[f32; 9]]) -> String {
        let mut text = String::from(
            "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n  JOINT Head\n  {\n    OFFSET 0 1 0\n    CHANNELS 3 Zrotation Yrotation Xrotation\n    End Site\n    {\n      OFFSET 0 0.5 0\n    }\n  }\n}\nMOTION\n",
        );
        text.push_str(&format!("Frames: {}\nFrame Time: 0.1\n", frames.len()));
        for row in frames {
            let line: Vec<String> = row.iter().map(std::string::ToString::to_string).collect();
            text.push_str(&line.join(" "));
            text.push('\n');
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::test_support::two_joint_bvh;
    use super::*;

    fn assert_vec3_near(actual: Vec3, expected: Vec3) {
        let delta = (actual - expected).length();
        assert!(delta < 1e-4, "{actual:?} != {expected:?}");
    }

    #[test]
    fn parses_hierarchy_and_motion() {
        let bvh = Bvh::parse(&two_joint_bvh(&[[0.0; 9], [0.0; 9], [0.0; 9]])).unwrap();

        assert_eq!(bvh.joints.len(), 2);
        assert_eq!(bvh.joints[0].name, "Hips");
        assert_eq!(bvh.joints[1].parent, Some(0));
        assert_eq!(bvh.joints[1].offset, Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(bvh.joints[0].channels.len(), 6);
        assert_eq!(bvh.frame_count(), 3);
        assert!((bvh.duration() - 0.2).abs() < 1e-6);
        assert_eq!(bvh.joint("Head"), Some(1));
        assert_eq!(bvh.rest_positions()[1], Vec3::new(0.0, 1.0, 0.0));
    }

    #[test]
    fn rest_frame_has_identity_rotations() {
        let bvh = Bvh::parse(&two_joint_bvh(&[[0.0; 9]])).unwrap();
        let (mut rotations, mut positions) = (Vec::new(), Vec::new());

        bvh.pose(0, &mut rotations, &mut positions);

        assert_eq!(rotations, vec![Quat::IDENTITY, Quat::IDENTITY]);
        assert_vec3_near(positions[1], Vec3::new(0.0, 1.0, 0.0));
    }

    #[test]
    fn child_follows_parent_translation_and_rotation() {
        // Hips moved to (1, 2, 3) and turned a quarter turn about Z: +Y becomes -X.
        let bvh = Bvh::parse(&two_joint_bvh(&[[
            1.0, 2.0, 3.0, 90.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]]))
        .unwrap();
        let (mut rotations, mut positions) = (Vec::new(), Vec::new());

        bvh.pose(0, &mut rotations, &mut positions);

        assert_vec3_near(positions[0], Vec3::new(1.0, 2.0, 3.0));
        assert_vec3_near(positions[1], Vec3::new(0.0, 2.0, 3.0));
        assert_vec3_near(
            rotations[1].rotate(Vec3::new(0.0, 1.0, 0.0)),
            Vec3::new(-1.0, 0.0, 0.0),
        );
    }

    #[test]
    fn channels_apply_first_listed_outermost() {
        // Head: Z 90 then (inside it) X 90. X tips +Y to +Z; Z leaves +Z alone.
        let bvh = Bvh::parse(&two_joint_bvh(&[[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 90.0, 0.0, 90.0,
        ]]))
        .unwrap();
        let (mut rotations, mut positions) = (Vec::new(), Vec::new());

        bvh.pose(0, &mut rotations, &mut positions);

        assert_vec3_near(
            rotations[1].rotate(Vec3::new(0.0, 1.0, 0.0)),
            Vec3::new(0.0, 0.0, 1.0),
        );
        // +X is carried to +Y by the outer Z turn.
        assert_vec3_near(
            rotations[1].rotate(Vec3::new(1.0, 0.0, 0.0)),
            Vec3::new(0.0, 1.0, 0.0),
        );
    }

    #[test]
    fn rest_pose_can_be_taken_from_a_reference_frame() {
        // In the reference, the head is turned a quarter turn about Z at rest.
        let reference = Bvh::parse(&two_joint_bvh(&[[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 90.0, 0.0, 0.0,
        ]]))
        .unwrap();
        let mut recording = Bvh::parse(&two_joint_bvh(&[[0.0; 9]])).unwrap();
        assert_eq!(recording.rest_pose().0[1], Quat::IDENTITY);

        recording.set_rest_from(&reference, 0);

        let (rotations, positions) = recording.rest_pose();
        assert_vec3_near(
            rotations[1].rotate(Vec3::new(1.0, 0.0, 0.0)),
            Vec3::new(0.0, 1.0, 0.0),
        );
        // Offsets are unchanged: the head still sits one unit above the hips.
        assert_vec3_near(positions[1], Vec3::new(0.0, 1.0, 0.0));
    }

    #[test]
    fn malformed_files_are_rejected_with_the_reason() {
        assert_eq!(
            Bvh::parse("ROOT Hips").unwrap_err().to_string(),
            "not a BVH file (missing HIERARCHY)"
        );
        let short = two_joint_bvh(&[[0.0; 9]]).replace("Frames: 1", "Frames: 2");
        assert_eq!(
            Bvh::parse(&short).unwrap_err().to_string(),
            "BVH motion has 9 values, expected 18 (2 frames of 9 channels)"
        );
        let bad_channel = two_joint_bvh(&[[0.0; 9]]).replace("Xposition", "Wposition");
        assert_eq!(
            Bvh::parse(&bad_channel).unwrap_err().to_string(),
            "unknown BVH channel \"Wposition\""
        );
    }
}
