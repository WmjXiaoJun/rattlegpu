//! Raw WebAssembly ABI for the WGSL Compiler Lab.
//!
//! No wasm-bindgen, no JS glue: the page talks to this module through a handful
//! of `extern "C"` exports and a shared linear memory.
//!
//! # JS protocol
//!
//! ```text
//! const inPtr  = alloc(bytes.length);
//! new Uint8Array(memory.buffer, inPtr, bytes.length).set(bytes);
//! const outPtr = compile(inPtr, bytes.length);
//! dealloc(inPtr, bytes.length);
//! const outLen = result_len();
//! const json   = new TextDecoder().decode(new Uint8Array(memory.buffer, outPtr, outLen));
//! free_result(outPtr, outLen);
//! ```
//!
//! `compile` returns a pointer to a UTF-8 JSON report whose length is reported
//! by `result_len()` (the buffer is owned by the wasm module until
//! `free_result`). Re-read `memory.buffer` after `compile`: the call may grow
//! memory, which detaches earlier `ArrayBuffer` views.
//!
//! The native `rattle-report` binary in `src/bin/` calls the same
//! [`report::run_report`] function, so the JSON can be inspected and tested
//! without a browser.

#![allow(clippy::missing_safety_doc)]

pub mod ast;
pub mod json;
pub mod report;

use std::alloc::{alloc as std_alloc, dealloc as std_dealloc, Layout};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Length of the buffer returned by the most recent [`compile`] call.
static LAST_RESULT_LEN: AtomicUsize = AtomicUsize::new(0);

/// Allocate `len` bytes of wasm linear memory for the caller to fill with the
/// WGSL source. `len == 0` still returns a valid non-null pointer.
#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let size = if len == 0 { 1 } else { len };
    let layout = match Layout::from_size_align(size, 1) {
        Ok(layout) => layout,
        Err(_) => return std::ptr::null_mut(),
    };
    unsafe { std_alloc(layout) }
}

/// Release a buffer previously returned by [`alloc`] (pass the same `len`).
#[unsafe(no_mangle)]
pub extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let size = if len == 0 { 1 } else { len };
    if let Ok(layout) = Layout::from_size_align(size, 1) {
        unsafe { std_dealloc(ptr, layout) };
    }
}

/// Run the real `wgpu-rattle` WGSL pipeline on the UTF-8 source at
/// `src_ptr..src_ptr + src_len` and return a pointer to the UTF-8 JSON report.
///
/// The length of the returned buffer is available from [`result_len`]; release
/// it with [`free_result`]. This export never traps on bad WGSL: parse,
/// semantic, lowering, validation and emission errors are serialized as data.
#[unsafe(no_mangle)]
pub extern "C" fn compile(src_ptr: *const u8, src_len: usize) -> *mut u8 {
    let bytes: &[u8] = if src_ptr.is_null() || src_len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(src_ptr, src_len) }
    };
    let source = String::from_utf8_lossy(bytes);
    let json = report::run_report(&source);
    let boxed: Box<[u8]> = json.into_bytes().into_boxed_slice();
    LAST_RESULT_LEN.store(boxed.len(), Ordering::Relaxed);
    Box::into_raw(boxed) as *mut u8
}

/// Byte length of the JSON report returned by the most recent [`compile`] call.
#[unsafe(no_mangle)]
pub extern "C" fn result_len() -> usize {
    LAST_RESULT_LEN.load(Ordering::Relaxed)
}

/// Release a report buffer returned by [`compile`].
#[unsafe(no_mangle)]
pub extern "C" fn free_result(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let raw = std::ptr::slice_from_raw_parts_mut(ptr, len);
    unsafe { drop(Box::from_raw(raw)) };
}

/// Pointer to the UTF-8 `wgpu-rattle` version string embedded in this wasm.
/// The bytes are static; do not free.
#[unsafe(no_mangle)]
pub extern "C" fn version_ptr() -> *const u8 {
    report::rattle_version().as_ptr()
}

/// Byte length of the version string returned by [`version_ptr`].
#[unsafe(no_mangle)]
pub extern "C" fn version_len() -> usize {
    report::rattle_version().len()
}
