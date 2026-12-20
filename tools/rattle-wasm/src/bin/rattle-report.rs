//! Native CLI over the same report builder the WebAssembly export uses.
//!
//! ```text
//! rattle-report <file.wgsl>            # compact human summary
//! rattle-report <file.wgsl> --raw      # the exact JSON the Lab receives
//! rattle-report - <file.wgsl> --raw    # read WGSL from stdin
//! ```
//!
//! Exit status: 0 when the source compiles (round-trip may still be unstable),
//! 1 when a pipeline stage fails, 2 on usage / I/O errors.

use std::io::Read;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut path: Option<String> = None;
    let mut raw = false;
    let mut summary = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--raw" => raw = true,
            "--summary" => summary = true,
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other => {
                if path.is_some() {
                    eprintln!("rattle-report: unexpected argument `{}`", other);
                    print_usage();
                    return ExitCode::from(2);
                }
                path = Some(other.to_string());
            }
        }
    }
    let _ = summary;
    let path = match path {
        Some(path) => path,
        None => {
            print_usage();
            return ExitCode::from(2);
        }
    };
    let source = if path == "-" {
        let mut buffer = String::new();
        match std::io::stdin().read_to_string(&mut buffer) {
            Ok(_) => buffer,
            Err(error) => {
                eprintln!("rattle-report: cannot read stdin: {}", error);
                return ExitCode::from(2);
            }
        }
    } else {
        match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => {
                eprintln!("rattle-report: cannot read `{}`: {}", path, error);
                return ExitCode::from(2);
            }
        }
    };

    if raw {
        let report = rattle_wasm::report::run_report(&source);
        println!("{}", report);
        let ok = report.contains("\"ok\":true");
        if ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        }
    } else {
        let summary = rattle_wasm::report::run_summary(&source);
        print!("{}", summary);
        if summary.contains("status: COMPILED") {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        }
    }
}

fn print_usage() {
    eprintln!("usage: rattle-report <file.wgsl | -> [--raw]");
    eprintln!();
    eprintln!("  Runs the wgpu-rattle WGSL pipeline through the same code path as the");
    eprintln!("  wasm `compile` export and prints either a summary or the raw JSON.");
}
