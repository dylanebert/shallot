use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    if let Ok(cef_dir) = std::env::var("DEP_CEF_DLL_WRAPPER_CEF_DIR") {
        println!("cargo:rustc-env=SHALLOT_CEF_DIR={cef_dir}");
    }
    gen_assets();

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        return;
    }

    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let out = std::env::var("OUT_DIR").unwrap();
    println!("cargo:rerun-if-env-changed=SHALLOT_ICON_ICO");
    let icon = std::env::var("SHALLOT_ICON_ICO")
        .ok()
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&manifest).join("icon.ico"));
    assert!(
        icon.is_absolute(),
        "SHALLOT_ICON_ICO must be an absolute invocation-owned path"
    );
    let bytes = std::fs::read(&icon).expect("cannot read Windows ICO resource");
    assert!(
        bytes.len() >= 22 && bytes[..4] == [0, 0, 1, 0] && bytes[4..6] != [0, 0],
        "invalid Windows ICO resource: {}",
        icon.display()
    );
    println!("cargo:rerun-if-changed={}", icon.display());
    let rc = format!("{out}/icon.rc");
    std::fs::write(
        &rc,
        format!("1 ICON \"{}\"\n", escape(&icon.to_string_lossy())),
    )
    .unwrap();

    let res = format!("{out}/icon.res");
    let compile = |compiler: &Path| {
        Command::new(compiler)
            .args(["/nologo", "/I", &manifest, "/fo", &res, &rc])
            .status()
    };
    // Each next compiler stands in for a missing one, not for one that refused the icon. A cross build
    // has only mingw's windres, whose object lld-link takes.
    let mut linked = &res;
    let obj = format!("{out}/icon.o");
    let status = compile("rc.exe".as_ref())
        .or_else(|missing| sdk_rc().map_or(Err(missing), |path| compile(&path)))
        .or_else(|_| {
            linked = &obj;
            Command::new("x86_64-w64-mingw32-windres")
                .args([&rc, &obj])
                .status()
        });
    assert!(
        status.is_ok_and(|status| status.success()),
        "cannot compile Windows ICO resource {}: the resource compiler failed or is unavailable; install the Windows SDK, or mingw-w64's windres to cross-compile",
        icon.display()
    );
    println!("cargo:rustc-link-arg={linked}");
}

/// The newest Windows SDK's rc.exe. Only a Developer shell puts it on PATH.
fn sdk_rc() -> Option<PathBuf> {
    let kits = PathBuf::from(std::env::var_os("ProgramFiles(x86)")?).join("Windows Kits/10/bin");
    std::fs::read_dir(kits)
        .ok()?
        .flatten()
        .map(|entry| entry.path().join("x64/rc.exe"))
        .filter(|path| path.is_file())
        .max()
}

// Embed the project's built web assets (set via SHALLOT_DIST) directly into the binary so the
// release exe carries no appended overlay and never extracts itself at runtime — both are dropper
// signatures that trip Windows Defender on unsigned builds. Empty when SHALLOT_DIST is unset;
// debug and explicitly disk-mode releases serve from the sibling dist/ instead.
fn gen_assets() {
    println!("cargo:rerun-if-env-changed=SHALLOT_DIST");
    println!("cargo:rerun-if-env-changed=SHALLOT_ASSETS");
    let disk_mode = std::env::var("SHALLOT_ASSETS").as_deref() == Ok("disk");

    let mut files = Vec::new();
    if let Ok(dist) = std::env::var("SHALLOT_DIST") {
        let dist = PathBuf::from(&dist);
        if dist.is_dir() {
            collect(&dist, &dist, &mut files);
            println!("cargo:rerun-if-changed={}", dist.display());
        }
    }
    files.sort();

    if disk_mode && !files.is_empty() {
        eprintln!("SHALLOT_ASSETS=disk cannot be used when SHALLOT_DIST contains assets");
        std::process::exit(1);
    }

    if files.is_empty() && std::env::var("PROFILE").as_deref() == Ok("release") && !disk_mode {
        println!(
            "cargo:warning=SHALLOT_DIST unset or empty — release binary embeds no web assets; it will serve the sibling dist/ on disk (Contents/Resources/dist on mac) instead"
        );
    }

    let mut src = String::from("pub static ASSETS: &[(&str, &[u8])] = &[\n");
    for (rel, abs) in &files {
        println!("cargo:rerun-if-changed={}", abs.display());
        let abs = escape(&abs.to_string_lossy());
        let rel = escape(rel);
        writeln!(src, "    (\"{rel}\", include_bytes!(\"{abs}\")),").unwrap();
    }
    src.push_str("];\n");

    let dest = Path::new(&std::env::var("OUT_DIR").unwrap()).join("assets.rs");
    std::fs::write(&dest, src).unwrap();
}

fn collect(dir: &Path, base: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, base, out);
        } else if let Ok(rel) = path.strip_prefix(base) {
            out.push((rel.to_string_lossy().replace('\\', "/"), path));
        }
    }
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}
