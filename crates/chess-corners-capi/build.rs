//! Gives the shared library its own name. Without one, the linker writes the
//! absolute path of the library into the programs that use it, and they stop
//! working when it moves.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let name = match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => "-soname,libchess_corners_capi.so",
        Ok("macos") => "-install_name,@rpath/libchess_corners_capi.dylib",
        _ => return,
    };
    println!("cargo:rustc-cdylib-link-arg=-Wl,{name}");
}
