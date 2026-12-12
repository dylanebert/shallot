//! Box3D world and compute kernel, compiled to wasm-simd128. TypeScript binds the public API,
//! bridges ECS authoring and placement, drives the worker pool, and runs user callbacks at the
//! kernel's serial points.
//!
//! Native `cargo test` exercises the same logic through the scalar `FloatW` fallback (see `simd`),
//! which is bit-identical to the wasm-simd128 path.

// Native builds compile only the modules native tests reach, so items whose callers are wasm-only
// read as dead there.
#![cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
#![cfg_attr(
    all(target_arch = "wasm32", target_feature = "atomics"),
    feature(stdarch_wasm_atomic_wait)
)]
// Preserve phase signatures, exact constants and arithmetic order when lint rewrites
// would obscure comparison with Box3D or change intermediate rounding.
#![allow(clippy::approx_constant)]
#![allow(clippy::doc_lazy_continuation)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::manual_memcpy)]
#![allow(clippy::needless_borrow)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::should_implement_trait)]
#![allow(clippy::too_many_arguments)]

mod aabb;
#[cfg(any(target_arch = "wasm32", test))]
mod bitset;
pub mod body;
pub mod col;
#[cfg(any(target_arch = "wasm32", test))]
mod constraint_graph;
pub mod contact;
pub mod contact_spans;
pub mod contact_wide;
#[cfg(any(target_arch = "wasm32", test))]
pub mod continuous;
pub mod continuous_shape;
pub mod distance;
pub mod dynamic_tree;
pub mod finalize;
#[cfg(any(target_arch = "wasm32", test))]
mod geometry_database;
pub mod height_build;
pub mod height_query;
pub mod hull;
pub mod hull2d;
mod hull_abi;
pub mod hull_build;
pub mod integrate;
#[cfg(any(target_arch = "wasm32", test))]
mod island;
pub mod joint;
pub mod joint_abi;
mod joint_layout;
pub mod joint_sim;
#[cfg(any(target_arch = "wasm32", test))]
mod joints;
pub mod manifold;
pub mod manifold_abi;
pub mod math;
mod math_abi;
pub mod mesh_build;
pub mod mesh_contact;
pub mod mesh_query;
pub mod narrowphase;
mod nonconvex_abi;
pub mod nonconvex_build;
pub mod parfor;
#[cfg(any(target_arch = "wasm32", test))]
mod physics_world;
pub mod query;
pub mod recycle;
mod scheduler;
mod simd;
#[cfg(any(target_arch = "wasm32", test))]
mod solver_set;
pub mod stages;
pub mod table;
mod task_memory;
mod toi;
pub mod triangle_manifold;
pub mod wide;

/// In a checked build (`build-kernel.ts --checked`), a panic hands its message to the host before the
/// abort traps, so a failed bounds or precondition check names its file and line instead of only
/// "unreachable".
#[cfg(all(target_arch = "wasm32", debug_assertions))]
mod checked {
    #[link(wasm_import_module = "env")]
    extern "C" {
        fn kernelPanic(message: *const u8, len: usize);
    }
    #[export_name = "installPanicHook"]
    pub extern "C" fn install_panic_hook() {
        std::panic::set_hook(Box::new(|info| {
            let message = info.to_string();
            // SAFETY: the host reads `len` bytes at `message` before returning, while it is alive.
            unsafe { kernelPanic(message.as_ptr(), message.len()) }
        }));
    }
}

#[cfg(any(target_arch = "wasm32", test))]
mod allocation;
#[cfg(any(target_arch = "wasm32", test))]
mod arena;

#[cfg(any(target_arch = "wasm32", test))]
mod bodies;
#[cfg(any(target_arch = "wasm32", test))]
mod body_mutation;
#[cfg(any(target_arch = "wasm32", test))]
mod body_query;
mod body_record;
#[cfg(all(target_arch = "wasm32", feature = "box3d-oracle"))]
mod box3d_oracle;
#[cfg(any(target_arch = "wasm32", test))]
mod broad;
mod callback_work;
#[cfg(any(target_arch = "wasm32", test))]
mod callbacks;
pub mod character;
#[cfg(any(target_arch = "wasm32", test))]
mod character_abi;
mod collision_abi;
#[cfg(any(target_arch = "wasm32", test))]
mod compound_query;
#[cfg(any(target_arch = "wasm32", test))]
mod contact_layout;
#[cfg(any(target_arch = "wasm32", test))]
mod contact_lifecycle;
#[cfg(any(target_arch = "wasm32", test))]
mod contact_list;
#[cfg(any(target_arch = "wasm32", test))]
mod draw;
#[cfg(any(target_arch = "wasm32", test))]
mod events;
#[cfg(any(target_arch = "wasm32", test))]
mod explosion;
#[cfg(any(target_arch = "wasm32", test))]
mod geo;
pub mod geometry_read;
#[cfg(any(target_arch = "wasm32", test))]
mod hull_database;
#[cfg(any(target_arch = "wasm32", test))]
mod joint_creation;
mod joint_draw;
#[cfg(any(target_arch = "wasm32", test))]
mod joint_lifecycle;
pub mod joint_read;
mod joint_record;
#[cfg(any(target_arch = "wasm32", test))]
mod manifolds;
mod mover;
#[cfg(any(target_arch = "wasm32", test))]
mod pairwork;
#[cfg(any(target_arch = "wasm32", test))]
mod query_abi;
#[cfg(any(target_arch = "wasm32", test))]
mod regions;
#[cfg(any(target_arch = "wasm32", test))]
mod sensor;
mod shape_geometry;
#[cfg(any(target_arch = "wasm32", test))]
mod shape_lifecycle;
#[cfg(any(target_arch = "wasm32", test))]
mod shapes;
#[cfg(any(target_arch = "wasm32", test))]
mod solve;
#[cfg(target_arch = "wasm32")]
mod standalone_manifold;
#[cfg(target_arch = "wasm32")]
mod standalone_tree;
#[cfg(any(target_arch = "wasm32", test))]
mod treework;
#[cfg(any(target_arch = "wasm32", test))]
mod wind;
#[cfg(any(target_arch = "wasm32", test))]
mod world_counters;
#[cfg(any(target_arch = "wasm32", test))]
mod world_query;
