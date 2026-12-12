//! Native transcript producer for `character-transition.node.ts`.
use super::*;
use crate::{
    body::body_type, body_record, broad, finalize::TY_MESH, math::Quat, mesh_build, regions,
    shape_lifecycle, shapes,
};
use serde_json::Value;

fn scalar(value: &Value) -> f32 {
    value.as_f64().unwrap() as f32
}

fn vector(value: &Value) -> Vec3 {
    Vec3::new(scalar(&value[0]), scalar(&value[1]), scalar(&value[2]))
}

#[test]
#[ignore = "transcript producer invoked by character-transition.node.ts"]
fn resident_character_transition_transcript() {
    let cases: Vec<Value> = serde_json::from_str(
        &std::env::var("SHALLOT_CHARACTER_TRANSITIONS").expect("transition fixture input"),
    )
    .unwrap();
    let mut transcript = Vec::new();
    for (world, case) in cases.iter().enumerate() {
        let vertices: Vec<_> = case["vertices"]
            .as_array()
            .unwrap()
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| Vec3::new(scalar(&v[0]), scalar(&v[1]), scalar(&v[2])))
            .collect();
        let indices: Vec<u32> = serde_json::from_value(case["indices"].clone()).unwrap();
        let mesh = mesh_build::create_mesh(&mesh_build::Definition {
            vertices: &vertices,
            indices: &indices,
            materials: &[],
            weld_tolerance: 0.0,
            weld: false,
            median: false,
            edges: false,
            clockwise: false,
        })
        .unwrap();
        regions::reset(world as u32);
        let mut input = Input {
            position: vector(&case["position"]),
            velocity: vector(&case["velocity"]),
            up: Vec3::new(0.0, 1.0, 0.0),
            center1: vector(&case["center1"]),
            center2: vector(&case["center2"]),
            radius: scalar(&case["radius"]),
            dt: scalar(&case["dt"]),
            pogo: 0.0,
            rest: scalar(&case["rest"]),
            steep: 0,
            max_slope: case["slope"].as_f64().unwrap(),
            rotation: Quat::IDENTITY,
            max_speed: 400.0,
        };
        unsafe {
            for _ in 0..crate::solver_set::FIRST_SLEEPING_SET {
                crate::solver_set::create_in_world(world);
            }
            let floor = body_record::runtime::create_sim(
                world as u32,
                body_type::STATIC,
                0,
                true,
                true,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            );
            let shape = shapes::shape_create(world as u32, floor, TY_MESH, 1.0, 0.0, 0);
            let lane = shape as usize * shapes::SHAPE_STRIDE + shapes::S_GEOM;
            let address = mesh.0.as_ptr() as usize;
            shapes::col(world).set(lane, address as u32);
            #[cfg(target_pointer_width = "64")]
            shapes::col(world).set(
                lane + crate::query_abi::TEST_MESH_ADDRESS_HI,
                (address >> 32) as u32,
            );
            for axis in 1..4 {
                shapes::col_f(world).set(lane + axis, 1.0);
            }
            shape_lifecycle::filter_write64(world, shape as usize, 1, u64::MAX, 0);
            // The mesh is the only shape. Give its native broad-phase proxy enclosing bounds.
            broad::create_proxy_in_world(world, 0, -4.1, -4.1, -2.1, 4.1, 4.1, 2.1, 0, 1, shape, 0);
            let mut frames = Vec::new();
            for _ in 0..case["ticks"].as_u64().unwrap() {
                // No body proxy for the pose-driven capsule; the solve takes its geometry as input.
                input_ptr().write(input);
                run(world, floor + 1);
                let out = &*output_ptr();
                frames.push([
                    out.position.x.to_bits(),
                    out.position.y.to_bits(),
                    out.position.z.to_bits(),
                    out.velocity.x.to_bits(),
                    out.velocity.y.to_bits(),
                    out.velocity.z.to_bits(),
                    out.ground_state,
                ]);
                input = input_ptr().read();
                input.position = out.position;
                input.pogo = out.pogo;
            }
            transcript.push(frames);
            shapes::shape_reset_world(world as u32);
            crate::bodies::body_reset_world(world as u32);
        }
        regions::reset(world as u32);
    }
    println!(
        "character-transitions: {}",
        serde_json::to_string(&transcript).unwrap()
    );
}
