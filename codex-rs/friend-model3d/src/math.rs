//! Small fixed-size linear algebra used by the renderer.
//!
//! Conventions: right-handed coordinates, column vectors, matrices stored
//! column-major (`m[column * 4 + row]`), quaternions as `(x, y, z, w)`.

use std::ops::Add;
use std::ops::Mul;
use std::ops::Neg;
use std::ops::Sub;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const ONE: Self = Self::new(1.0, 1.0, 1.0);

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub const fn from_array(v: [f32; 3]) -> Self {
        Self::new(v[0], v[1], v[2])
    }

    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    pub fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    /// Unit-length copy, or the input unchanged when it is (near) zero.
    pub fn normalized(self) -> Self {
        let length = self.length();
        if length > 1e-12 {
            self * (1.0 / length)
        } else {
            self
        }
    }

    pub fn lerp(self, other: Self, t: f32) -> Self {
        self + (other - self) * t
    }
}

impl Add for Vec3 {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }
}

impl Sub for Vec3 {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;

    fn mul(self, scale: f32) -> Self {
        Self::new(self.x * scale, self.y * scale, self.z * scale)
    }
}

impl Neg for Vec3 {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Quat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    pub const fn from_array(v: [f32; 4]) -> Self {
        Self {
            x: v[0],
            y: v[1],
            z: v[2],
            w: v[3],
        }
    }

    pub fn from_axis_angle(axis: Vec3, radians: f32) -> Self {
        let axis = axis.normalized();
        let (sin, cos) = (radians * 0.5).sin_cos();
        Self {
            x: axis.x * sin,
            y: axis.y * sin,
            z: axis.z * sin,
            w: cos,
        }
    }

    /// Rotation from a rotation vector in degrees: its direction is the axis
    /// and its length the angle.
    pub fn from_rotation_vector_degrees(vector: Vec3) -> Self {
        let degrees = vector.length();
        if degrees < 1e-6 {
            return Self::IDENTITY;
        }
        Self::from_axis_angle(vector, degrees.to_radians())
    }

    /// Shortest rotation that turns unit vector `from` onto unit vector `to`.
    pub fn from_to(from: Vec3, to: Vec3) -> Self {
        let cos = from.dot(to);
        if cos > 0.999_999 {
            return Self::IDENTITY;
        }
        if cos < -0.999_999 {
            // Opposite directions: turn half a circle about any perpendicular axis.
            let helper = if from.x.abs() < 0.9 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            return Self::from_axis_angle(from.cross(helper), std::f32::consts::PI);
        }
        let axis = from.cross(to);
        Self {
            x: axis.x,
            y: axis.y,
            z: axis.z,
            w: 1.0 + cos,
        }
        .normalized()
    }

    /// The rotation as a vector along its axis whose length is the angle in
    /// degrees, taking the short way round.
    pub fn to_rotation_vector_degrees(self) -> Vec3 {
        let sign = if self.w < 0.0 { -1.0 } else { 1.0 };
        let axis = Vec3::new(self.x, self.y, self.z) * sign;
        let sin_half = axis.length();
        if sin_half < 1e-7 {
            return Vec3::ZERO;
        }
        let angle = 2.0 * sin_half.atan2(self.w * sign);
        axis * (angle.to_degrees() / sin_half)
    }

    /// The same rotation with its angle multiplied by `factor`.
    pub fn scaled(self, factor: f32) -> Self {
        Self::from_rotation_vector_degrees(self.to_rotation_vector_degrees() * factor)
    }

    /// Split into `swing * twist`, where `twist` turns about the unit `axis`
    /// and `swing` turns about an axis at right angles to it. The twist is
    /// the part applied first.
    pub fn swing_twist(self, axis: Vec3) -> (Self, Self) {
        let along = axis * Vec3::new(self.x, self.y, self.z).dot(axis);
        let twist = Self {
            x: along.x,
            y: along.y,
            z: along.z,
            w: self.w,
        };
        let length = (along.dot(along) + self.w * self.w).sqrt();
        if length < 1e-6 {
            // A half turn about an axis at right angles: all swing.
            return (self, Self::IDENTITY);
        }
        let twist = twist.normalized();
        ((self * twist.conjugate()).normalized(), twist)
    }

    /// Split into `twist * swing`: as [`Self::swing_twist`], but with the
    /// twist as the part applied last.
    pub fn twist_swing(self, axis: Vec3) -> (Self, Self) {
        let (swing, twist) = self.conjugate().swing_twist(axis);
        (twist.conjugate(), swing.conjugate())
    }

    pub fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    pub fn normalized(self) -> Self {
        let length = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if length > 1e-12 {
            let inv = 1.0 / length;
            Self {
                x: self.x * inv,
                y: self.y * inv,
                z: self.z * inv,
                w: self.w * inv,
            }
        } else {
            Self::IDENTITY
        }
    }

    pub fn rotate(self, v: Vec3) -> Vec3 {
        let q = Vec3::new(self.x, self.y, self.z);
        let t = q.cross(v) * 2.0;
        v + t * self.w + q.cross(t)
    }
}

/// Hamilton product: `(a * b).rotate(v) == a.rotate(b.rotate(v))`.
impl Mul for Quat {
    type Output = Self;

    fn mul(self, o: Self) -> Self {
        Self {
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    pub m: [f32; 16],
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    };

    pub const fn from_cols_array(m: [f32; 16]) -> Self {
        Self { m }
    }

    pub fn from_trs(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        let x = rotation.rotate(Vec3::new(1.0, 0.0, 0.0)) * scale.x;
        let y = rotation.rotate(Vec3::new(0.0, 1.0, 0.0)) * scale.y;
        let z = rotation.rotate(Vec3::new(0.0, 0.0, 1.0)) * scale.z;
        Self {
            m: [
                x.x,
                x.y,
                x.z,
                0.0,
                y.x,
                y.y,
                y.z,
                0.0,
                z.x,
                z.y,
                z.z,
                0.0,
                translation.x,
                translation.y,
                translation.z,
                1.0,
            ],
        }
    }

    /// View matrix for a camera at `eye` looking at `target`; the camera looks down -Z.
    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let forward = (target - eye).normalized();
        let right = forward.cross(up).normalized();
        let true_up = right.cross(forward);
        Self {
            m: [
                right.x,
                true_up.x,
                -forward.x,
                0.0,
                right.y,
                true_up.y,
                -forward.y,
                0.0,
                right.z,
                true_up.z,
                -forward.z,
                0.0,
                -right.dot(eye),
                -true_up.dot(eye),
                forward.dot(eye),
                1.0,
            ],
        }
    }

    /// Transform a point, assuming an affine matrix (last row `0 0 0 1`).
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let m = &self.m;
        Vec3::new(
            m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
        )
    }

    /// Transform a direction: the translation column is ignored.
    pub fn transform_vector(&self, v: Vec3) -> Vec3 {
        let m = &self.m;
        Vec3::new(
            m[0] * v.x + m[4] * v.y + m[8] * v.z,
            m[1] * v.x + m[5] * v.y + m[9] * v.z,
            m[2] * v.x + m[6] * v.y + m[10] * v.z,
        )
    }

    pub fn translation(&self) -> Vec3 {
        Vec3::new(self.m[12], self.m[13], self.m[14])
    }
}

impl Mul for Mat4 {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let mut m = [0.0f32; 16];
        for column in 0..4 {
            for row in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += self.m[k * 4 + row] * other.m[column * 4 + k];
                }
                m[column * 4 + row] = sum;
            }
        }
        Self { m }
    }
}

pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge0 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Decode an sRGB-encoded channel (0..=1) to linear light.
pub fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// Encode a linear-light channel (0..=1) with the sRGB curve.
pub fn linear_to_srgb(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

pub fn srgb_color_to_linear(color: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear(color[0]),
        srgb_to_linear(color[1]),
        srgb_to_linear(color[2]),
    ]
}

/// MToon's `linearstep`: 0 below `a`, 1 above `b`, a straight ramp between.
pub fn linearstep(a: f32, b: f32, t: f32) -> f32 {
    if b <= a {
        return if t >= a { 1.0 } else { 0.0 };
    }
    ((t - a) / (b - a)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_vec3_near(actual: Vec3, expected: Vec3) {
        let delta = (actual - expected).length();
        assert!(delta < 1e-5, "{actual:?} != {expected:?}");
    }

    #[test]
    fn quaternion_rotates_about_axis() {
        let quarter_turn =
            Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_2);

        assert_vec3_near(
            quarter_turn.rotate(Vec3::new(1.0, 0.0, 0.0)),
            Vec3::new(0.0, 1.0, 0.0),
        );
    }

    #[test]
    fn quaternion_product_composes_right_to_left() {
        let about_z = Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_2);
        let about_x = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), std::f32::consts::FRAC_PI_2);
        let v = Vec3::new(1.0, 0.0, 0.0);

        assert_vec3_near(
            (about_x * about_z).rotate(v),
            about_x.rotate(about_z.rotate(v)),
        );
        assert_vec3_near((about_x * about_z).rotate(v), Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn rotation_vector_gives_axis_and_angle() {
        let quarter_turn = Quat::from_rotation_vector_degrees(Vec3::new(0.0, 90.0, 0.0));

        // +Y turns the forward axis (+Z) toward +X.
        assert_vec3_near(
            quarter_turn.rotate(Vec3::new(0.0, 0.0, 1.0)),
            Vec3::new(1.0, 0.0, 0.0),
        );
        assert_eq!(
            Quat::from_rotation_vector_degrees(Vec3::ZERO),
            Quat::IDENTITY
        );
    }

    #[test]
    fn from_to_turns_one_direction_onto_another() {
        let from = Vec3::new(0.0, -1.0, 0.0);
        let to = Vec3::new(0.6, -0.8, 0.0);

        assert_vec3_near(Quat::from_to(from, to).rotate(from), to);
        assert_vec3_near(Quat::from_to(from, from).rotate(to), to);
        assert_vec3_near(Quat::from_to(from, -from).rotate(from), -from);
    }

    #[test]
    fn rotation_vector_round_trips() {
        for vector in [
            Vec3::new(30.0, 0.0, 0.0),
            Vec3::new(-10.0, 45.0, 20.0),
            Vec3::new(0.0, 0.0, 170.0),
        ] {
            let back = Quat::from_rotation_vector_degrees(vector).to_rotation_vector_degrees();
            assert!((back - vector).length() < 1e-3, "{back:?} != {vector:?}");
        }
        let half = Quat::from_rotation_vector_degrees(Vec3::new(0.0, 80.0, 0.0)).scaled(0.5);
        assert!((half.to_rotation_vector_degrees() - Vec3::new(0.0, 40.0, 0.0)).length() < 1e-3);
    }

    #[test]
    fn swing_twist_separates_spin_about_an_axis_from_tilt() {
        let axis = Vec3::new(0.0, -1.0, 0.0);
        let spin = Quat::from_rotation_vector_degrees(Vec3::new(0.0, 40.0, 0.0));
        let tilt = Quat::from_rotation_vector_degrees(Vec3::new(25.0, 0.0, 0.0));
        let probe = Vec3::new(0.3, 0.5, -0.2);

        // Spin first, then tilt.
        let (swing, twist) = (tilt * spin).swing_twist(axis);
        assert_vec3_near(twist.rotate(probe), spin.rotate(probe));
        assert_vec3_near(swing.rotate(probe), tilt.rotate(probe));

        // Tilt first, then spin.
        let (twist, swing) = (spin * tilt).twist_swing(axis);
        assert_vec3_near(twist.rotate(probe), spin.rotate(probe));
        assert_vec3_near(swing.rotate(probe), tilt.rotate(probe));

        // The twist leaves the axis where it is.
        assert_vec3_near(twist.rotate(axis), axis);
    }

    #[test]
    fn conjugate_undoes_rotation() {
        let q = Quat::from_axis_angle(Vec3::new(0.3, -0.5, 0.8), 1.1);
        let v = Vec3::new(0.2, 0.7, -0.4);

        assert_vec3_near(q.conjugate().rotate(q.rotate(v)), v);
    }

    #[test]
    fn trs_matrix_scales_rotates_then_translates() {
        let matrix = Mat4::from_trs(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_2),
            Vec3::new(2.0, 2.0, 2.0),
        );

        assert_vec3_near(
            matrix.transform_point(Vec3::new(1.0, 0.0, 0.0)),
            Vec3::new(1.0, 4.0, 3.0),
        );
        assert_vec3_near(
            matrix.transform_vector(Vec3::new(1.0, 0.0, 0.0)),
            Vec3::new(0.0, 2.0, 0.0),
        );
    }

    #[test]
    fn matrix_product_applies_right_operand_first() {
        let translate = Mat4::from_trs(Vec3::new(5.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE);
        let scale = Mat4::from_trs(Vec3::ZERO, Quat::IDENTITY, Vec3::new(2.0, 2.0, 2.0));

        assert_vec3_near(
            (translate * scale).transform_point(Vec3::new(1.0, 0.0, 0.0)),
            Vec3::new(7.0, 0.0, 0.0),
        );
    }

    #[test]
    fn look_at_puts_target_on_negative_z() {
        let view = Mat4::look_at(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::ZERO,
            Vec3::new(0.0, 1.0, 0.0),
        );

        assert_vec3_near(view.transform_point(Vec3::ZERO), Vec3::new(0.0, 0.0, -5.0));
        assert_vec3_near(
            view.transform_point(Vec3::new(1.0, 1.0, 0.0)),
            Vec3::new(1.0, 1.0, -5.0),
        );
    }

    #[test]
    fn smoothstep_clamps_and_eases() {
        assert_eq!(smoothstep(0.0, 1.0, -1.0), 0.0);
        assert_eq!(smoothstep(0.0, 1.0, 0.5), 0.5);
        assert_eq!(smoothstep(0.0, 1.0, 2.0), 1.0);
        assert_eq!(smoothstep(0.5, 0.5, 0.5), 1.0);
    }

    #[test]
    fn srgb_round_trips_and_darkens_midtones() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-6);
        assert!((srgb_to_linear(0.5) - 0.2140).abs() < 1e-3);
        for value in [0.0, 0.02, 0.2, 0.5, 0.9, 1.0] {
            assert!((linear_to_srgb(srgb_to_linear(value)) - value).abs() < 1e-5);
        }
    }

    #[test]
    fn linearstep_ramps_between_bounds() {
        assert_eq!(linearstep(-0.1, 0.1, -0.5), 0.0);
        assert_eq!(linearstep(-0.1, 0.1, 0.0), 0.5);
        assert_eq!(linearstep(-0.1, 0.1, 0.5), 1.0);
        assert_eq!(linearstep(0.0, 0.0, 0.0), 1.0);
        assert_eq!(linearstep(0.0, 0.0, -0.01), 0.0);
    }
}
