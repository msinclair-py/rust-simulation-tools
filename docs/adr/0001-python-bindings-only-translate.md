# Python bindings only translate

`crates/bindings` converts between Python/numpy values and Rust types, calls a single Rust entry point, and converts the result or error back. It holds no domain logic: file-format dispatch, frame iteration, session state, mode switches and multi-step pipelines live in the crate that owns the concept. This keeps that logic reachable by `cargo test` and reusable by Rust callers. Previously it lived in the PyO3 glue, where only pytest could reach it, and some of it duplicated tleap.
