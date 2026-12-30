# vcpkg overlay port

`chess-corners/` packages the C and C++ bindings for [vcpkg](https://vcpkg.io). Building it
needs `cargo` on `PATH` and network access.

```sh
vcpkg install chess-corners --overlay-ports=/absolute/path/to/ports
```

Status, updating and testing: [docs/releasing.md](../docs/releasing.md#vcpkg-port).
How to use the library: [chess-corners-capi](../crates/chess-corners-capi/README.md).
