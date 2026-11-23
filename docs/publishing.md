# Tychonic crates.io releases

Version **0.9.7** was published to crates.io on **2026-11-11** from clean commit
`ce3d7bcb6dab25bc0321f3397be881a719441346`. Its release tag is `v0.9.7`.
The published archive's SHA-256 is
`0f5b6a4c16ee6bfcf09cfb7bc2d50934e44392e1c0d17e8fd8f00facad4bbbdf`.

The `tychonic` crate includes the constrained fitter. Its native IPOPT comparison
runs in the development tools crate. See the [qualification commands](constrained_range_rate.md).

The canonical source checkout is `/home/michaeljohansen/tychonic`. Prepare and
verify future releases in this repository. Before the next publication, update
the package version, the root, Python, and tools Cargo lockfiles, the installation
example, and the changelog.

Tychonic distributes portable Rust source as `tychonic-0.9.7.crate`. The manifest
allowlist uses repository-root paths and includes library source, tests,
benchmark support, concise examples, documentation, the citation index, and both
licenses. Research tooling, generated results, local
reference PDFs, credentials, compiled outputs, and release archives are excluded.

From the repository root, with Satkit data provisioned:

```sh
cargo fmt --all -- --check
SATKIT_OFFLINE=1 cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo build --locked --release --lib
cargo doc --locked --no-deps --lib
cargo check --manifest-path tools/Cargo.toml --locked --all-targets --all-features
cargo package --locked --list
cargo package --locked --offline
```

Package a clean release commit. Verification builds the extracted source.
The archive is `target/package/tychonic-0.9.7.crate` and generated API
documentation is `target/doc/tychonic/index.html`. A compiled `.rlib` is tied
to its compiler, platform and dependencies; distribute the source archive.

Prepare the archive and release notes under ignored `dist/`, with SHA-256
checksums. Validate a downstream project against the extracted crate before
publication. Test and benchmark fixtures must depend only on packaged files.
Simulation reproduction instructions are in the repository's
[tools guide](https://github.com/Tycho887/tychonic/blob/main/tools/README.md).

Version 0.9.7 is already published and cannot be published again. For a future
version, review the release commit and tag it with that version. Authenticate
with Cargo's credential flow, then verify and publish to crates.io:

```sh
cargo publish --locked --dry-run
cargo publish --locked
```

Each version can be published only once.

## GitHub release publishing

Pushing a release tag publishes the validated artifacts to the corresponding index.

| Tag | Destination | Required validation |
| --- | --- | --- |
| Python development release, e.g. `python-v0.2.4.dev1` | TestPyPI | Python 3.11–3.14 wheels, source archive, tests, lint, and archive checks |
| Other Python release, e.g. `python-v0.2.4` or `python-v0.2.4rc1` | PyPI | Same Python checks |
| `v<RUST_VERSION>` | crates.io | Rust contracts, long release regressions, native comparisons, and crate verification |

The Python release tag supplies the distribution version. Tag the intended
commit with `python-v` followed by a Python package version. These commands
release the second candidate for 0.2.6 from the current commit.

```sh
git tag python-v0.2.6rc2
git push origin refs/tags/python-v0.2.6rc2
```

CI sets the Python distribution and private binding crate versions and their
lockfile entries in each build checkout. The wheel and source archive carry
the release version, including when a user later builds from the source
archive outside Git. The publish job checks each archive's filename and
embedded metadata against the tag. Both Python APIs report the installed
distribution version.

Untagged branch and pull-request builds use the version recorded in
`pyproject.toml`. A manual dispatch of `python.yml` defaults to validation
and accepts a `publish_to=testpypi` or `publish_to=pypi` override from a
Python release tag.

Rust tags must match the package version in the root `Cargo.toml`. The Rust
job publishes `tychonic`.

Configure each trusted publisher before the first upload to its index.

- On TestPyPI, register GitHub owner `Tycho887`, repository `tychonic`, workflow
  `python.yml`, and environment `testpypi` for project `tychonic`. Use the same
  fields with environment `pypi` on production PyPI.
- On crates.io, register GitHub owner `Tycho887`, repository `tychonic`, workflow
  `rust.yml`, and environment `cratesio` for the `tychonic` crate. The workflow uses
  `rust-lang/crates-io-auth-action@v1` to obtain a temporary upload token. For a
  crate's first publication or when Trusted Publishing is unavailable, provide
  an API token authorized for `tychonic` as the GitHub Actions secret
  `CARGO_REGISTRY_TOKEN`; this takes precedence over Trusted Publishing.
- Create the matching GitHub environments `testpypi`, `pypi`, and
  `cratesio`. Any configured environment approval rules still apply.

GitHub runs the workflow from the tagged commit. Rerunning an older failed
run uses that commit's release procedure.

Consumers install from crates.io:

```toml
[dependencies]
tychonic = "0.9.7"
```
