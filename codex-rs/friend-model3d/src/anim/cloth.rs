//! Cloth for skirts, solved with position-based dynamics.
//!
//! A skirt is rigged as several chains of bones hanging from the waist. Loose
//! spring bones are wrong for it: each chain swings alone, nothing stops it
//! passing through a leg, and nothing makes it hold a skirt's shape. Here the
//! chains' joints, plus a point at the hem below each chain, form a grid of
//! particles joined like fabric:
//!
//! - along each chain, so panels keep their length;
//! - around the body between neighbouring chains, so the skirt cannot split
//!   open (it resists stretching strongly and folding only weakly, as cloth
//!   does), with diagonals against shearing;
//! - toward the garment's tailored shape, which sets how stiff the fabric is;
//! - and out of capsules placed on the legs.
//!
//! Each step moves the particles by their momentum and then enforces those
//! rules a few times over, with collisions last so that a leg always wins.
//! This is the method of Müller et al., "Position Based Dynamics" (2006),
//! which real-time cloth systems such as Unity Cloth and Magica Cloth use.
//! Finally each bone is turned to point at the next particle down its chain.

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use serde::Deserialize;

use crate::glb::Model;
use crate::math::Quat;
use crate::math::Vec3;
use crate::skeleton::Pose;
use crate::skeleton::forward_kinematics;

/// Simulation rate. Frames are split into steps of at most this length.
const STEP: f32 = 1.0 / 60.0;
const MAX_STEPS: usize = 4;
/// Steps run when the simulation starts, to drape the fabric over the body.
const SETTLE_STEPS: usize = 45;
const SOLVER_PASSES: usize = 4;

/// Strength of each kind of link per solver pass, from 0 to 1.
const ALONG_CHAIN: f32 = 1.0;
const AROUND_STRETCH: f32 = 0.6;
const AROUND_FOLD: f32 = 0.08;
const SHEAR: f32 = 0.25;

/// A garment as written in a friend file.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ClothDef {
    /// Chains of joint names from waist to hem, in order around the body.
    pub chains: Vec<Vec<String>>,
    /// Whether the last chain is joined to the first, as in a skirt, rather
    /// than left open, as in a cape.
    #[serde(default = "default_true")]
    pub closed: bool,
    /// Length of fabric below the last joint of each chain, in model units.
    pub hem_length: f32,
    /// How firmly the fabric returns to its tailored shape, from 0 (limp) to
    /// 1 (rigid). Rows nearer the waist are held more firmly than the hem.
    pub shape: f32,
    /// Share of motion lost each step, from 0 to 1.
    pub damping: f32,
    /// Downward pull, in model units per second squared.
    pub gravity: f32,
    /// Share of the body's movement the fabric lags behind, from 0 (moves
    /// rigidly with the body) to 1 (stays where it was until pulled).
    pub inertia: f32,
    /// Gap kept between the fabric and a collider, in model units.
    pub thickness: f32,
    #[serde(default)]
    pub colliders: Vec<CapsuleDef>,
}

fn default_true() -> bool {
    true
}

/// A capsule between two joints that fabric cannot enter.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapsuleDef {
    pub from: String,
    pub to: String,
    pub radius: f32,
}

#[derive(Clone, Copy, Debug)]
struct Particle {
    position: Vec3,
    previous: Vec3,
    /// Where the animated pose alone would put this point.
    target: Vec3,
    previous_target: Vec3,
    pinned: bool,
    /// Pull toward `target` per solver pass.
    hold: f32,
}

#[derive(Clone, Copy, Debug)]
struct Link {
    a: usize,
    b: usize,
    length: f32,
    /// Strength when longer than `length`, and when shorter.
    stretch: f32,
    compress: f32,
}

#[derive(Clone, Copy, Debug)]
struct Capsule {
    from: usize,
    to: usize,
    radius: f32,
}

#[derive(Clone, Debug)]
struct Garment {
    /// Node index of each joint: `joints[chain][row]`.
    joints: Vec<Vec<usize>>,
    /// Direction and distance from each chain's last joint to its hem point,
    /// in that joint's own frame.
    hem_offsets: Vec<Vec3>,
    /// `particles[chain * rows + row]`; one more row than joints, for the hem.
    particles: Vec<Particle>,
    rows: usize,
    links: Vec<Link>,
    capsules: Vec<Capsule>,
    damping: f32,
    gravity: f32,
    inertia: f32,
    thickness: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Cloth {
    garments: Vec<Garment>,
    rotations: Vec<Quat>,
    positions: Vec<Vec3>,
    initialised: bool,
}

impl Cloth {
    /// Build the garments. `rest` is the pose in which the fabric has its
    /// tailored shape.
    pub fn new(model: &Model, rest: &Pose, defs: &[ClothDef]) -> Result<Self> {
        let (mut rotations, mut positions) = (Vec::new(), Vec::new());
        forward_kinematics(model, rest, &mut rotations, &mut positions);
        let node = |name: &str| {
            model
                .node_index(name)
                .with_context(|| format!("cloth names missing joint {name:?}"))
        };

        let mut garments = Vec::with_capacity(defs.len());
        for def in defs {
            let chain_count = def.chains.len();
            let joint_rows = def.chains.first().map_or(0, Vec::len);
            if chain_count < 2 || joint_rows == 0 {
                bail!("a cloth needs at least two chains with at least one joint each");
            }
            if def.chains.iter().any(|chain| chain.len() != joint_rows) {
                bail!("every chain of a cloth must have the same number of joints");
            }
            let rows = joint_rows + 1;
            let shape = def.shape.clamp(0.0, 1.0);

            let mut joints = Vec::with_capacity(chain_count);
            let mut hem_offsets = Vec::with_capacity(chain_count);
            let mut particles = Vec::with_capacity(chain_count * rows);
            for chain in &def.chains {
                let nodes = chain
                    .iter()
                    .map(|name| node(name))
                    .collect::<Result<Vec<_>>>()?;
                // The hem continues in the direction the last joint was reached from.
                let last = nodes[joint_rows - 1];
                let reached_from = model.nodes[last].rest.translation.normalized();
                let hem_offset =
                    rest.locals[last].rotation.conjugate().rotate(reached_from) * def.hem_length;
                for row in 0..rows {
                    let position = if row < joint_rows {
                        positions[nodes[row]]
                    } else {
                        positions[last] + rotations[last].rotate(hem_offset)
                    };
                    // Held more firmly toward the waist: the top row is
                    // pinned, the hem gets the garment's `shape`.
                    let depth = row as f32 / (rows - 1) as f32;
                    let hold = shape + (1.0 - shape) * (1.0 - depth) * (1.0 - depth);
                    particles.push(Particle {
                        position,
                        previous: position,
                        target: position,
                        previous_target: position,
                        pinned: row == 0,
                        hold,
                    });
                }
                joints.push(nodes);
                hem_offsets.push(hem_offset);
            }

            let mut links = Vec::new();
            let mut link = |a: usize, b: usize, stretch: f32, compress: f32| {
                let length = (particles[a].position - particles[b].position).length();
                links.push(Link {
                    a,
                    b,
                    length,
                    stretch,
                    compress,
                });
            };
            let pairs = if def.closed {
                chain_count
            } else {
                chain_count - 1
            };
            for chain in 0..chain_count {
                for row in 0..rows - 1 {
                    link(
                        chain * rows + row,
                        chain * rows + row + 1,
                        ALONG_CHAIN,
                        ALONG_CHAIN,
                    );
                }
            }
            for chain in 0..pairs {
                let next = (chain + 1) % chain_count;
                for row in 1..rows {
                    link(
                        chain * rows + row,
                        next * rows + row,
                        AROUND_STRETCH,
                        AROUND_FOLD,
                    );
                    link(chain * rows + row - 1, next * rows + row, SHEAR, 0.0);
                    link(next * rows + row - 1, chain * rows + row, SHEAR, 0.0);
                }
            }

            let capsules = def
                .colliders
                .iter()
                .map(|capsule| {
                    Ok(Capsule {
                        from: node(&capsule.from)?,
                        to: node(&capsule.to)?,
                        radius: capsule.radius.max(0.0),
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            garments.push(Garment {
                joints,
                hem_offsets,
                particles,
                rows,
                links,
                capsules,
                damping: def.damping.clamp(0.0, 1.0),
                gravity: def.gravity,
                inertia: def.inertia.clamp(0.0, 1.0),
                thickness: def.thickness.max(0.0),
            });
        }
        Ok(Self {
            garments,
            rotations,
            positions,
            initialised: false,
        })
    }

    /// Advance the simulation by `dt` seconds and turn the garment's bones to match.
    pub fn update(&mut self, model: &Model, pose: &mut Pose, dt: f32) {
        if self.garments.is_empty() {
            return;
        }
        forward_kinematics(model, pose, &mut self.rotations, &mut self.positions);
        let settle = !self.initialised;
        self.initialised = true;
        let steps = ((dt / STEP).ceil() as usize).clamp(1, MAX_STEPS);
        let step = (dt / steps as f32).max(0.0);

        for garment in &mut self.garments {
            garment.read_targets(&self.rotations, &self.positions);
            if settle {
                for particle in &mut garment.particles {
                    particle.position = particle.target;
                    particle.previous = particle.target;
                    particle.previous_target = particle.target;
                }
                // Let the fabric come to rest on the body as it now stands,
                // so the first frame shown already drapes over the legs
                // instead of hanging in its tailored shape through them.
                for _ in 0..SETTLE_STEPS {
                    garment.step(&self.positions, STEP, 1);
                }
            }
            if dt > 0.0 {
                for _ in 0..steps {
                    garment.step(&self.positions, step, steps);
                }
            }
            for particle in &mut garment.particles {
                particle.previous_target = particle.target;
            }
            garment.write_bones(model, pose, &self.rotations);
        }
    }
}

impl Garment {
    /// Where the animated pose alone puts each particle.
    fn read_targets(&mut self, rotations: &[Quat], positions: &[Vec3]) {
        let joint_rows = self.rows - 1;
        for (chain, nodes) in self.joints.iter().enumerate() {
            for row in 0..self.rows {
                let target = if row < joint_rows {
                    positions[nodes[row]]
                } else {
                    let last = nodes[joint_rows - 1];
                    positions[last] + rotations[last].rotate(self.hem_offsets[chain])
                };
                self.particles[chain * self.rows + row].target = target;
            }
        }
    }

    fn step(&mut self, positions: &[Vec3], dt: f32, steps: usize) {
        let carried = (1.0 - self.inertia) / steps as f32;
        let fall = Vec3::new(0.0, -self.gravity * dt * dt, 0.0);
        for particle in &mut self.particles {
            if particle.pinned {
                particle.position = particle.target;
                particle.previous = particle.target;
                continue;
            }
            // Most of the body's movement carries the fabric along rigidly;
            // only the rest is left to drag behind as momentum.
            let moved = (particle.target - particle.previous_target) * carried;
            particle.position = particle.position + moved;
            particle.previous = particle.previous + moved;
            let velocity = (particle.position - particle.previous) * (1.0 - self.damping);
            particle.previous = particle.position;
            particle.position = particle.position + velocity + fall;
        }

        for _ in 0..SOLVER_PASSES {
            for particle in &mut self.particles {
                if !particle.pinned {
                    particle.position = particle.position
                        + (particle.target - particle.position) * particle.hold * 0.25;
                }
            }
            for link in &self.links {
                let (a, b) = (self.particles[link.a], self.particles[link.b]);
                let between = b.position - a.position;
                let distance = between.length();
                if distance < 1e-6 {
                    continue;
                }
                let strength = if distance > link.length {
                    link.stretch
                } else {
                    link.compress
                };
                if strength <= 0.0 {
                    continue;
                }
                let correction = between * ((distance - link.length) / distance * strength);
                // Pinned particles do not move; the free end takes the whole correction.
                match (a.pinned, b.pinned) {
                    (true, true) => {}
                    (true, false) => {
                        self.particles[link.b].position = b.position - correction;
                    }
                    (false, true) => {
                        self.particles[link.a].position = a.position + correction;
                    }
                    (false, false) => {
                        self.particles[link.a].position = a.position + correction * 0.5;
                        self.particles[link.b].position = b.position - correction * 0.5;
                    }
                }
            }
            for capsule in &self.capsules {
                let (from, to) = (positions[capsule.from], positions[capsule.to]);
                let reach = capsule.radius + self.thickness;
                for particle in &mut self.particles {
                    if particle.pinned {
                        continue;
                    }
                    let nearest = closest_point_on_segment(particle.position, from, to);
                    let away = particle.position - nearest;
                    let distance = away.length();
                    if distance < reach && distance > 1e-6 {
                        particle.position = nearest + away * (reach / distance);
                    }
                }
            }
        }
    }

    /// Turn each bone to point at the particle below it.
    fn write_bones(&self, model: &Model, pose: &mut Pose, rotations: &[Quat]) {
        let joint_rows = self.rows - 1;
        for (chain, nodes) in self.joints.iter().enumerate() {
            let first = nodes[0];
            let mut parent_rotation = match model.nodes[first].parent {
                Some(parent) => rotations[parent],
                None => Quat::IDENTITY,
            };
            for row in 0..joint_rows {
                let node = nodes[row];
                let animated = (parent_rotation * pose.locals[node].rotation).normalized();
                // Direction the bone points in its own frame: toward the next
                // joint of the chain, or toward the hem.
                let axis = if row + 1 < joint_rows {
                    pose.locals[nodes[row + 1]].translation.normalized()
                } else {
                    self.hem_offsets[chain].normalized()
                };
                let here = self.particles[chain * self.rows + row].position;
                let below = self.particles[chain * self.rows + row + 1].position;
                let wanted = (below - here).normalized();
                let turned = if wanted.length() > 0.5 {
                    (Quat::from_to(animated.rotate(axis), wanted) * animated).normalized()
                } else {
                    animated
                };
                pose.locals[node].rotation = (parent_rotation.conjugate() * turned).normalized();
                parent_rotation = turned;
            }
        }
    }
}

fn closest_point_on_segment(point: Vec3, from: Vec3, to: Vec3) -> Vec3 {
    let along = to - from;
    let length_squared = along.dot(along);
    if length_squared < 1e-12 {
        return from;
    }
    let t = ((point - from).dot(along) / length_squared).clamp(0.0, 1.0);
    from + along * t
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::glb::Node;
    use crate::glb::Transform;

    /// A waist with two skirt chains (front at +Z, back at -Z), each of two
    /// joints hanging straight down, and a two-joint "leg" for colliding.
    ///
    /// Nodes: 0 waist, 1 front_a, 2 front_b, 3 back_a, 4 back_b, 5 hip, 6 knee.
    fn skirt_model() -> Model {
        let node = |name: &str, parent: Option<usize>, translation: Vec3| Node {
            name: name.to_string(),
            parent,
            children: Vec::new(),
            rest: Transform {
                translation,
                ..Transform::IDENTITY
            },
        };
        let mut nodes = vec![
            node("waist", None, Vec3::new(0.0, 1.0, 0.0)),
            node("front_a", Some(0), Vec3::new(0.0, 0.0, 0.1)),
            node("front_b", Some(1), Vec3::new(0.0, -0.1, 0.0)),
            node("back_a", Some(0), Vec3::new(0.0, 0.0, -0.1)),
            node("back_b", Some(3), Vec3::new(0.0, -0.1, 0.0)),
            node("hip", Some(0), Vec3::ZERO),
            node("knee", Some(5), Vec3::new(0.0, -0.5, 0.0)),
        ];
        for index in 1..nodes.len() {
            let parent = nodes[index].parent.unwrap();
            nodes[parent].children.push(index);
        }
        Model {
            node_order: (0..nodes.len()).collect(),
            nodes,
            ..Model::default()
        }
    }

    fn skirt_def(colliders: Vec<CapsuleDef>) -> ClothDef {
        ClothDef {
            chains: vec![
                vec!["front_a".to_string(), "front_b".to_string()],
                vec!["back_a".to_string(), "back_b".to_string()],
            ],
            closed: false,
            hem_length: 0.1,
            shape: 0.3,
            damping: 0.2,
            gravity: 0.0,
            inertia: 0.5,
            thickness: 0.01,
            colliders,
        }
    }

    /// World position of a chain's hem point under a pose.
    fn hem(model: &Model, pose: &Pose, last_joint: usize) -> Vec3 {
        let (mut rotations, mut positions) = (Vec::new(), Vec::new());
        forward_kinematics(model, pose, &mut rotations, &mut positions);
        positions[last_joint] + rotations[last_joint].rotate(Vec3::new(0.0, -0.1, 0.0))
    }

    fn assert_vec3_near(actual: Vec3, expected: Vec3, tolerance: f32) {
        let delta = (actual - expected).length();
        assert!(delta < tolerance, "{actual:?} != {expected:?}");
    }

    #[test]
    fn fabric_at_rest_stays_in_its_tailored_shape() {
        let model = skirt_model();
        let rest = Pose::bind(&model);
        let mut cloth = Cloth::new(&model, &rest, &[skirt_def(Vec::new())]).unwrap();

        let mut pose = rest.clone();
        for _ in 0..60 {
            pose = rest.clone();
            cloth.update(&model, &mut pose, 1.0 / 30.0);
        }

        assert_vec3_near(hem(&model, &pose, 2), Vec3::new(0.0, 0.8, 0.1), 1e-3);
        assert_vec3_near(hem(&model, &pose, 4), Vec3::new(0.0, 0.8, -0.1), 1e-3);
    }

    #[test]
    fn fabric_lags_a_sudden_move_then_settles_without_stretching() {
        let model = skirt_model();
        let rest = Pose::bind(&model);
        let mut cloth = Cloth::new(&model, &rest, &[skirt_def(Vec::new())]).unwrap();
        let mut pose = rest.clone();
        cloth.update(&model, &mut pose, 1.0 / 60.0);

        // The waist jumps sideways; one step later the hem is still behind it.
        let mut moved = rest;
        moved.locals[0].translation = Vec3::new(0.1, 1.0, 0.0);
        let mut pose = moved.clone();
        cloth.update(&model, &mut pose, 1.0 / 60.0);
        let trailing = hem(&model, &pose, 2);
        assert!(
            trailing.x < 0.095 && trailing.x > 0.0,
            "hem should trail: {trailing:?}"
        );
        // Bones turn; they do not stretch. The hem is still two segments from the waist.
        let waist_edge = Vec3::new(0.1, 1.0, 0.1);
        assert!(((trailing - waist_edge).length() - 0.2).abs() < 0.02);

        for _ in 0..240 {
            pose = moved.clone();
            cloth.update(&model, &mut pose, 1.0 / 60.0);
        }
        assert_vec3_near(hem(&model, &pose, 2), Vec3::new(0.1, 0.8, 0.1), 2e-3);
    }

    #[test]
    fn a_leg_pushes_the_fabric_out_of_its_way() {
        let model = skirt_model();
        let rest = Pose::bind(&model);
        let leg = CapsuleDef {
            from: "hip".to_string(),
            to: "knee".to_string(),
            radius: 0.06,
        };
        let mut cloth = Cloth::new(&model, &rest, &[skirt_def(vec![leg])]).unwrap();
        let mut pose = rest.clone();
        cloth.update(&model, &mut pose, 1.0 / 60.0);

        // Raise the leg forward by sixty degrees over half a second, then hold
        // it. It swings up through where the front panel hangs.
        let lifted_by = |degrees: f32| {
            let mut lifted = rest.clone();
            lifted.rotate_in_model_space(
                &model,
                /*node*/ 5,
                Vec3::new(1.0, 0.0, 0.0),
                -degrees.to_radians(),
            );
            lifted
        };
        for frame in 0..90 {
            pose = lifted_by((frame as f32 * 2.0).min(60.0));
            cloth.update(&model, &mut pose, 1.0 / 60.0);
        }

        // The front panel has been carried forward and up on the leg, and no
        // part of it is inside the leg. The back panel, joined to it, is drawn
        // along but stays well behind.
        let front = hem(&model, &pose, 2);
        assert!(
            front.z > 0.16 && front.y > 0.82,
            "front hem should ride on the leg: {front:?}"
        );
        let (mut rotations, mut positions) = (Vec::new(), Vec::new());
        forward_kinematics(&model, &pose, &mut rotations, &mut positions);
        for point in [positions[2], front] {
            let clearance =
                (point - closest_point_on_segment(point, positions[5], positions[6])).length();
            assert!(
                clearance > 0.06,
                "fabric inside the leg: {clearance} at {point:?}"
            );
        }
        let back = hem(&model, &pose, 4);
        assert!(
            back.z < front.z - 0.1,
            "back {back:?} should trail front {front:?}"
        );
    }

    #[test]
    fn bad_definitions_are_rejected() {
        let model = skirt_model();
        let rest = Pose::bind(&model);
        let message = |def: ClothDef| Cloth::new(&model, &rest, &[def]).unwrap_err().to_string();

        let mut uneven = skirt_def(Vec::new());
        uneven.chains[1].pop();
        assert_eq!(
            message(uneven),
            "every chain of a cloth must have the same number of joints"
        );
        let mut single = skirt_def(Vec::new());
        single.chains.pop();
        assert_eq!(
            message(single),
            "a cloth needs at least two chains with at least one joint each"
        );
        let mut missing = skirt_def(Vec::new());
        missing.chains[0][1] = "frill".to_string();
        assert_eq!(message(missing), "cloth names missing joint \"frill\"");
    }
}
