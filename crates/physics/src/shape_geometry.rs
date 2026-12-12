//! Per-shape geometry operations from Box3D shape.c and geometry.c (Erin Catto, MIT).
use crate::math::{compute_quat_between_unit_vectors, Mat3, Vec3, FLT_MIN};

#[derive(Clone, Copy)]
pub(crate) struct MassData {
    pub mass: f32,
    pub center: Vec3,
    pub inertia: Mat3,
}
impl MassData {
    const ZERO: Self = Self {
        mass: 0.0,
        center: Vec3::ZERO,
        inertia: Mat3::ZERO,
    };
}
pub(crate) fn hull_mass(volume: f32, center: Vec3, inertia: Mat3, density: f32) -> MassData {
    MassData {
        mass: density * volume,
        center,
        inertia: Mat3 {
            cx: inertia.cx.scale(density),
            cy: inertia.cy.scale(density),
            cz: inertia.cz.scale(density),
        },
    }
}
fn sphere_mass(center: Vec3, r: f32, density: f32) -> MassData {
    let volume = (((4.0f32 / 3.0) * core::f32::consts::PI * r) * r) * r;
    let mass = volume * density;
    let i = ((0.4f32 * mass) * r) * r;
    MassData {
        mass,
        center,
        inertia: Mat3 {
            cx: Vec3::new(i, 0.0, 0.0),
            cy: Vec3::new(0.0, i, 0.0),
            cz: Vec3::new(0.0, 0.0, i),
        },
    }
}
pub(crate) fn capsule_mass(a: Vec3, b: Vec3, r: f32, density: f32) -> MassData {
    let h = a.distance(b);
    let cm = (((core::f32::consts::PI * r) * r) * h) * density;
    let sm = sphere_mass(Vec3::ZERO, r, density);
    let x = cm * ((3.0 * r) * r + h * h) / 12.0 + sm.inertia.cx.x;
    let y = ((0.5 * cm) * r) * r + sm.inertia.cy.y;
    let shift = ((0.125 * sm.mass) * (3.0 * r + 2.0 * h)) * h;
    let inertia = Mat3 {
        cx: Vec3::new(x + shift, 0.0, 0.0),
        cy: Vec3::new(0.0, y, 0.0),
        cz: Vec3::new(0.0, 0.0, x + shift),
    };
    let rotation = if h * h > 1000.0 * FLT_MIN {
        let direction = b.sub(a);
        Mat3::from_quat(compute_quat_between_unit_vectors(
            Vec3::new(0.0, 1.0, 0.0),
            direction.scale(1.0 / direction.length()),
        ))
    } else {
        Mat3::from_quat(crate::math::Quat::IDENTITY)
    };
    MassData {
        mass: sm.mass + cm,
        center: a.add(b).scale(0.5),
        inertia: rotation.mul(inertia.mul(rotation.transpose())),
    }
}

#[cfg(any(target_arch = "wasm32", test))]
mod resident {
    use super::*;
    use crate::finalize::{TY_CAPSULE, TY_COMPOUND, TY_HEIGHT_FIELD, TY_HULL, TY_MESH, TY_SPHERE};
    use crate::{
        geo,
        math::{maxf, minf, Quat, Transform},
        regions, shapes,
    };
    unsafe fn vector(world_index: usize, id: usize, lane: usize) -> Vec3 {
        let f = shapes::col_f(world_index);
        let o = id * shapes::SHAPE_STRIDE + lane;
        Vec3::new(f.get(o), f.get(o + 1), f.get(o + 2))
    }
    fn kind(world_index: usize, id: usize) -> u32 {
        shapes::col(world_index).get(id * shapes::SHAPE_STRIDE + shapes::S_TYPE)
    }
    fn reference(world_index: usize, id: usize) -> usize {
        shapes::col(world_index).get(id * shapes::SHAPE_STRIDE + shapes::S_GEO_REFERENCE) as usize
    }
    pub(crate) unsafe fn mass(world_index: usize, id: usize) -> MassData {
        let f = shapes::col_f(world_index);
        let o = id * shapes::SHAPE_STRIDE;
        let density = f.get(o + shapes::S_DENSITY);
        match kind(world_index, id) {
            TY_CAPSULE => capsule_mass(
                vector(world_index, id, shapes::S_GEOM),
                vector(world_index, id, shapes::S_GEOM + 3),
                f.get(o + shapes::S_GEOM + 6),
                density,
            ),
            TY_SPHERE => sphere_mass(
                vector(world_index, id, shapes::S_GEOM),
                f.get(o + shapes::S_GEOM + 3),
                density,
            ),
            TY_HULL => {
                let h = geo::hull_record(reference(world_index, id));
                hull_mass(h.volume, h.center, h.central_inertia, density)
            }
            _ => MassData::ZERO,
        }
    }
    pub(crate) unsafe fn bounds(world_index: usize, id: usize, pose: Transform) -> [f32; 6] {
        if kind(world_index, id) == 3 {
            let h = geo::hull_record(reference(world_index, id));
            crate::geometry_read::transform_bounds(h.bounds[0], h.bounds[1], pose)
        } else {
            crate::continuous::bounds(world_index, id, pose)
        }
    }
    pub(crate) unsafe fn centroid(world_index: usize, id: usize) -> Vec3 {
        match kind(world_index, id) {
            TY_CAPSULE => vector(world_index, id, shapes::S_GEOM)
                .lerp(vector(world_index, id, shapes::S_GEOM + 3), 0.5),
            TY_SPHERE => vector(world_index, id, shapes::S_GEOM),
            TY_HULL => geo::hull_record(reference(world_index, id)).center,
            _ => {
                let b = bounds(world_index, id, Transform::IDENTITY);
                Vec3::new(b[0] + b[3], b[1] + b[4], b[2] + b[5]).scale(0.5)
            }
        }
    }
    pub(crate) unsafe fn extent(world_index: usize, id: usize, center: Vec3) -> (f32, Vec3) {
        let o = id * shapes::SHAPE_STRIDE;
        let f = shapes::col_f(world_index);
        match kind(world_index, id) {
            TY_CAPSULE => {
                let r = f.get(o + shapes::S_GEOM + 6);
                let a = vector(world_index, id, shapes::S_GEOM).sub(center).abs();
                let b = vector(world_index, id, shapes::S_GEOM + 3)
                    .sub(center)
                    .abs();
                (
                    r,
                    Vec3::new(maxf(a.x, b.x) + r, maxf(a.y, b.y) + r, maxf(a.z, b.z) + r),
                )
            }
            TY_SPHERE => {
                let r = f.get(o + shapes::S_GEOM + 3);
                let h = vector(world_index, id, shapes::S_GEOM).sub(center).abs();
                (r, h.add(Vec3::new(r, r, r)))
            }
            TY_HULL => {
                let h = geo::hull_record(reference(world_index, id));
                let view = geo::hull_view(reference(world_index, id));
                let mut maximum = Vec3::ZERO;
                for p in view.points {
                    let d = p.sub(center).abs();
                    maximum = Vec3::new(
                        maxf(maximum.x, d.x),
                        maxf(maximum.y, d.y),
                        maxf(maximum.z, d.z),
                    );
                }
                (h.inner_radius, maximum)
            }
            TY_COMPOUND | TY_MESH => {
                let b = bounds(world_index, id, Transform::IDENTITY);
                let lo = Vec3::new(b[0], b[1], b[2]);
                let hi = Vec3::new(b[3], b[4], b[5]);
                let p = Vec3::new(
                    if center.x - lo.x > hi.x - center.x {
                        lo.x
                    } else {
                        hi.x
                    },
                    if center.y - lo.y > hi.y - center.y {
                        lo.y
                    } else {
                        hi.y
                    },
                    if center.z - lo.z > hi.z - center.z {
                        lo.z
                    } else {
                        hi.z
                    },
                );
                (
                    minf(lo.sub(center).length(), hi.sub(center).length()),
                    p.sub(center).abs(),
                )
            }
            _ => (0.0, Vec3::ZERO),
        }
    }
    unsafe fn margin(world_index: usize, id: usize) -> f32 {
        let o = id * shapes::SHAPE_STRIDE;
        let f = shapes::col_f(world_index);
        let radius = match kind(world_index, id) {
            TY_CAPSULE => {
                0.5 * vector(world_index, id, shapes::S_GEOM + 3).distance(vector(
                    world_index,
                    id,
                    shapes::S_GEOM,
                )) + f.get(o + shapes::S_GEOM + 6)
            }
            TY_SPHERE => f.get(o + shapes::S_GEOM + 3),
            TY_HULL => {
                let h = geo::hull_view(reference(world_index, id));
                let mut r = 0.0;
                for p in h.points {
                    r = maxf(r, p.sub(h.center).length_sq());
                }
                r.sqrt()
            }
            _ => return 0.05,
        };
        minf(0.05, 0.125 * radius)
    }
    static mut OUTPUT: [f32; 13] = [0.0; 13];
    #[export_name = "shapeGeometryOutputPtr"]
    pub extern "C" fn output_ptr() -> *mut f32 {
        (&raw mut OUTPUT) as *mut f32
    }
    unsafe fn put_vector(lane: usize, p: Vec3) {
        OUTPUT[lane] = p.x;
        OUTPUT[lane + 1] = p.y;
        OUTPUT[lane + 2] = p.z;
    }
    #[export_name = "shapeComputeMass"]
    pub unsafe extern "C" fn compute_mass(world: usize, id: usize) {
        crate::regions::select(world as u32);
        unsafe { compute_mass_in_world(world, id) }
    }

    pub unsafe extern "C" fn compute_mass_in_world(world: usize, id: usize) {
        let m = mass(world, id);
        OUTPUT[0] = m.mass;
        put_vector(1, m.center);
        put_vector(4, m.inertia.cx);
        put_vector(7, m.inertia.cy);
        put_vector(10, m.inertia.cz);
    }
    #[export_name = "shapeComputeExtent"]
    pub unsafe extern "C" fn compute_extent(world: usize, id: usize, x: f32, y: f32, z: f32) {
        crate::regions::select(world as u32);
        unsafe { compute_extent_in_world(world, id, x, y, z) }
    }

    pub unsafe extern "C" fn compute_extent_in_world(
        world: usize,
        id: usize,
        x: f32,
        y: f32,
        z: f32,
    ) {
        let (minimum, maximum) = extent(world, id, Vec3::new(x, y, z));
        OUTPUT[0] = minimum;
        put_vector(1, maximum);
    }
    #[export_name = "shapeComputeAABB"]
    pub unsafe extern "C" fn compute_aabb(
        world: usize,
        id: usize,
        x: f32,
        y: f32,
        z: f32,
        qx: f32,
        qy: f32,
        qz: f32,
        qs: f32,
        extra: f32,
    ) {
        crate::regions::select(world as u32);
        unsafe { compute_aabb_in_world(world, id, x, y, z, qx, qy, qz, qs, extra) }
    }

    pub unsafe extern "C" fn compute_aabb_in_world(
        world: usize,
        id: usize,
        x: f32,
        y: f32,
        z: f32,
        qx: f32,
        qy: f32,
        qz: f32,
        qs: f32,
        extra: f32,
    ) {
        let b = bounds(
            world,
            id,
            Transform {
                p: Vec3::new(x, y, z),
                q: Quat {
                    v: Vec3::new(qx, qy, qz),
                    s: qs,
                },
            },
        );
        for i in 0..3 {
            OUTPUT[i] = b[i] - extra;
            OUTPUT[i + 3] = b[i + 3] + extra;
        }
    }
    #[export_name = "shapeFindHullSupportVertex"]
    pub unsafe extern "C" fn find_hull_support_vertex(
        world: usize,
        id: usize,
        x: f32,
        y: f32,
        z: f32,
    ) -> usize {
        crate::regions::select(world as u32);
        unsafe { find_hull_support_vertex_in_world(world, id, x, y, z) }
    }

    pub unsafe extern "C" fn find_hull_support_vertex_in_world(
        world: usize,
        id: usize,
        x: f32,
        y: f32,
        z: f32,
    ) -> usize {
        geo::hull_view(reference(world, id)).support_vertex(Vec3::new(x, y, z))
    }
    #[export_name = "shapeFindHullSupportFace"]
    pub unsafe extern "C" fn find_hull_support_face(
        world: usize,
        id: usize,
        x: f32,
        y: f32,
        z: f32,
    ) -> usize {
        crate::regions::select(world as u32);
        unsafe { find_hull_support_face_in_world(world, id, x, y, z) }
    }

    pub unsafe extern "C" fn find_hull_support_face_in_world(
        world: usize,
        id: usize,
        x: f32,
        y: f32,
        z: f32,
    ) -> usize {
        geo::hull_view(reference(world, id)).support_face(Vec3::new(x, y, z))
    }
    #[export_name = "shapeGetCentroid"]
    pub unsafe extern "C" fn get_centroid(world: usize, id: usize) {
        crate::regions::select(world as u32);
        unsafe { get_centroid_in_world(world, id) }
    }

    pub unsafe extern "C" fn get_centroid_in_world(world: usize, id: usize) {
        put_vector(0, centroid(world, id));
    }
    #[export_name = "shapeFinishGeometry"]
    pub unsafe extern "C" fn finish_geometry(world: usize, id: usize) {
        crate::regions::select(world as u32);
        unsafe { finish_geometry_in_world(world, id) }
    }

    pub unsafe extern "C" fn finish_geometry_in_world(world: usize, id: usize) {
        let c = centroid(world, id);
        let f = shapes::col_f(world);
        let o = id * shapes::SHAPE_STRIDE;
        f.set(o + shapes::S_CENTROID, c.x);
        f.set(o + shapes::S_CENTROID + 1, c.y);
        f.set(o + shapes::S_CENTROID + 2, c.z);
        f.set(o + shapes::S_MARGIN, margin(world, id));
    }
    #[export_name = "shapeCanCreate"]
    pub unsafe extern "C" fn can_create(world: usize, body: usize, kind: u32) -> bool {
        regions::select(world as u32);
        crate::bodies::record(world, body).body_type == crate::body::body_type::STATIC
            || (kind != TY_COMPOUND && kind != TY_HEIGHT_FIELD)
    }
    #[export_name = "shapeSetGeometry"]
    pub unsafe extern "C" fn set_geometry(
        world: usize,
        id: usize,
        a: f32,
        b: f32,
        c: f32,
        d: f32,
        e: f32,
        f: f32,
        g: f32,
    ) -> u32 {
        crate::regions::select(world as u32);
        unsafe { set_geometry_in_world(world, id, a, b, c, d, e, f, g) }
    }

    pub unsafe extern "C" fn set_geometry_in_world(
        world: usize,
        id: usize,
        a: f32,
        b: f32,
        c: f32,
        d: f32,
        e: f32,
        f: f32,
        g: f32,
    ) -> u32 {
        let o = id * shapes::SHAPE_STRIDE;
        let floats = shapes::col_f(world);
        let mut t = kind(world, id);
        if t == TY_CAPSULE && Vec3::new(d - a, e - b, f - c).length_sq() <= 0.005f32 * 0.005f32 {
            t = TY_SPHERE;
            shapes::col(world).set(o + shapes::S_TYPE, t);
            let center = Vec3::new(a, b, c).lerp(Vec3::new(d, e, f), 0.5);
            for (lane, value) in [center.x, center.y, center.z, g].into_iter().enumerate() {
                floats.set(o + shapes::S_GEOM + lane, value);
            }
        } else if t == TY_MESH {
            let scale = Vec3::new(a, b, c).safe_scale();
            for (lane, value) in [scale.x, scale.y, scale.z].into_iter().enumerate() {
                floats.set(o + shapes::S_GEOM + 1 + lane, value);
            }
        } else {
            for (lane, value) in [a, b, c, d, e, f, g].into_iter().enumerate() {
                floats.set(o + shapes::S_GEOM + lane, value);
            }
        }
        t
    }
}
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) use resident::{bounds, centroid, extent, finish_geometry_in_world, mass};

#[cfg(test)]
#[path = "shape_geometry_tests.rs"]
mod tests;
