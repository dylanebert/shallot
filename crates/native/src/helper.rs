#[cfg(target_os = "macos")]
mod gpu_policy;

// Only macOS uses separate helper .app bundles; Windows and Linux re-exec the main binary.
#[cfg(target_os = "macos")]
fn main() {
    use cef::args::Args;
    use cef::library_loader::LibraryLoader;
    use cef::{api_hash, execute_process, sys};

    let args = Args::new();

    let loader = LibraryLoader::new(&std::env::current_exe().expect("no exe path"), true);
    assert!(loader.load(), "failed to load CEF framework in helper");

    let _ = api_hash(sys::CEF_API_VERSION_LAST, 0);

    execute_process(
        Some(args.as_main_args()),
        Some(&mut gpu_policy::cef_context::PolicyApp::new()),
        std::ptr::null_mut(),
    );
}

#[cfg(not(target_os = "macos"))]
fn main() {}
