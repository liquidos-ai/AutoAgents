//! Compile-time integration tests for proc-macro output across dependency layouts.
//!
//! Keep these as isolated crates because `autoagents-derive` uses
//! `proc_macro_crate` to inspect the consuming crate's direct dependencies.

use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy)]
enum CargoCommand {
    Check,
    Test,
}

impl CargoCommand {
    fn as_str(self) -> &'static str {
        match self {
            Self::Check => "check",
            Self::Test => "test",
        }
    }
}

struct CompileFixture {
    name: &'static str,
    command: CargoCommand,
    expected_success: bool,
    expected_output: &'static [&'static str],
}

fn fixture_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(name)
}

fn shared_target_dir() -> PathBuf {
    std::env::var_os("CARGO_TARGET_TMPDIR")
        .map_or_else(
            || Path::new(env!("CARGO_MANIFEST_DIR")).join("target"),
            PathBuf::from,
        )
        .join("compile-fixtures")
}

fn workspace_lockfile() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("Cargo.lock")
}

fn seed_fixture_lockfile(fixture_dir: &Path) {
    let workspace_lock = workspace_lockfile();
    if !workspace_lock.is_file() {
        return;
    }

    let fixture_lock = fixture_dir.join("Cargo.lock");
    let workspace_mtime = std::fs::metadata(&workspace_lock)
        .and_then(|meta| meta.modified())
        .ok();
    let fixture_mtime = std::fs::metadata(&fixture_lock)
        .and_then(|meta| meta.modified())
        .ok();

    let needs_seed = match (workspace_mtime, fixture_mtime) {
        (Some(ws), Some(fx)) => fx < ws,
        (_, None) => true,
        _ => false,
    };

    if needs_seed {
        std::fs::copy(&workspace_lock, &fixture_lock).unwrap_or_else(|err| {
            panic!(
                "failed to seed `{}` from `{}`: {err}",
                fixture_lock.display(),
                workspace_lock.display()
            )
        });
    }
}

fn cargo_fixture(fixture: &CompileFixture) -> (bool, String) {
    let fixture_dir = fixture_dir(fixture.name);
    seed_fixture_lockfile(&fixture_dir);
    let manifest = fixture_dir.join("Cargo.toml");
    let output = Command::new(env!("CARGO"))
        .current_dir(&fixture_dir)
        .arg(fixture.command.as_str())
        .arg("--manifest-path")
        .arg(&manifest)
        .arg("--target-dir")
        .arg(shared_target_dir())
        .output()
        .unwrap_or_else(|err| {
            panic!(
                "failed to run cargo {} for fixture `{}`: {err}",
                fixture.command.as_str(),
                fixture.name
            )
        });
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let combined = format!("{stdout}{stderr}");
    (output.status.success(), combined)
}

#[test]
fn dependency_layout_fixtures() {
    let fixtures = [
        CompileFixture {
            name: "compile-pass-facade",
            command: CargoCommand::Test,
            expected_success: true,
            expected_output: &[],
        },
        CompileFixture {
            name: "compile-pass-direct-core",
            command: CargoCommand::Test,
            expected_success: true,
            expected_output: &[],
        },
        CompileFixture {
            name: "compile-fail-missing-core",
            command: CargoCommand::Check,
            expected_success: false,
            expected_output: &[
                "autoagents-derive requires either `autoagents` or `autoagents-core`",
            ],
        },
        CompileFixture {
            name: "compile-fail-missing-serde-json",
            command: CargoCommand::Check,
            expected_success: false,
            expected_output: &["serde_json"],
        },
        CompileFixture {
            name: "compile-fail-missing-async-trait",
            command: CargoCommand::Check,
            expected_success: false,
            expected_output: &["async-trait"],
        },
        CompileFixture {
            name: "compile-fail-missing-tool-input-schema",
            command: CargoCommand::Check,
            expected_success: false,
            expected_output: &["ManualArgs", "ToolInputSchema"],
        },
    ];

    for fixture in fixtures {
        let (success, output) = cargo_fixture(&fixture);
        assert_eq!(
            success,
            fixture.expected_success,
            "unexpected cargo {} status for fixture `{}`; output: {output}",
            fixture.command.as_str(),
            fixture.name
        );

        for expected_output in fixture.expected_output {
            assert!(
                output.contains(expected_output),
                "fixture `{}` did not emit expected output `{expected_output}`; output: {output}",
                fixture.name
            );
        }
    }
}
