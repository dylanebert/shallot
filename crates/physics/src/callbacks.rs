//! User collision callbacks run only on the orchestrator, after callback-dependent task work joins.
use crate::regions::MAX_WORLDS;

static mut FILTER: [bool; MAX_WORLDS] = [false; MAX_WORLDS];
static mut PRE_SOLVE: [bool; MAX_WORLDS] = [false; MAX_WORLDS];

#[export_name = "worldSetPreSolveCallback"]
pub unsafe extern "C" fn set_pre_solve(world: usize, enabled: bool) {
    PRE_SOLVE[world] = enabled;
}

pub unsafe fn pre_solve_enabled(world: usize) -> bool {
    PRE_SOLVE[world]
}

pub unsafe fn pre_solve(
    world: usize,
    a: usize,
    b: usize,
    point: crate::math::Vec3,
    normal: crate::math::Vec3,
) -> bool {
    if !PRE_SOLVE[world] {
        return true;
    }
    let data = [point.x, point.y, point.z, normal.x, normal.y, normal.z];
    collisionCallback(1, a, b, data.as_ptr())
}

#[export_name = "worldSetCustomFilterCallback"]
pub unsafe extern "C" fn set_filter(world: usize, enabled: bool) {
    FILTER[world] = enabled;
}

pub unsafe fn filter_enabled(world: usize) -> bool {
    FILTER[world]
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    fn collisionCallback(kind: u32, a: usize, b: usize, data: *const f32) -> bool;
}
// Without a host, every pair is kept.
#[cfg(not(target_arch = "wasm32"))]
#[allow(non_snake_case)]
unsafe fn collisionCallback(_kind: u32, _a: usize, _b: usize, _data: *const f32) -> bool {
    true
}

pub unsafe fn filter_needed(world: usize, a: usize, b: usize) -> bool {
    let shapes = crate::shapes::col_slice(world);
    FILTER[world]
        && (shapes[a * crate::shapes::SHAPE_STRIDE + crate::shapes::S_FLAGS]
            | shapes[b * crate::shapes::SHAPE_STRIDE + crate::shapes::S_FLAGS])
            & crate::shapes::CUSTOM_FILTERING_FLAG
            != 0
}
pub unsafe fn filter(world: usize, a: usize, b: usize) -> bool {
    !filter_needed(world, a, b) || collisionCallback(0, a, b, core::ptr::null())
}
