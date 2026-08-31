# DJL-Based PyTorch Native Loader — Design Document

## Context

The earlier design (`aot-java-bridge-design.md`) proposed a standalone JNA/JNI
bridge to run AOTInductor (`.pt2`) models, built independently of DJL. This
document supersedes that approach for the *loading* problem: instead of
writing our own engine and JNI bridge, this project depends on DJL's own
PyTorch engine (`ai.djl:api` + `ai.djl.pytorch:pytorch-engine`) and replaces
only the piece that pins us to DJL's release cadence — the native binaries
normally supplied by the `ai.djl.pytorch:pytorch-jni` and
`ai.djl.pytorch:pytorch-native-cpu` artifacts.

AOTInductor/`.pt2` support is explicitly **out of scope** for this milestone.
It will be layered on later, once this loader is working, reusing the same
resident libtorch build (see "Forward compatibility" below).

### Why not just depend on `pytorch-jni`?

`ai.djl.pytorch:pytorch-jni` pins a specific libtorch version to a specific
DJL release. Waiting for DJL to publish support for a newer libtorch (e.g.
2.10/2.12) blocks on DJL's schedule. This project wants to track libtorch
versions independently.

### Key fact this design relies on

`PtEngine`, `JniUtils`, `LibUtils`, and the `PyTorchLibrary` native-method
declarations all live inside the `pytorch-engine` module itself
(`ai.djl.pytorch.jni` package), **not** in `pytorch-jni`. `pytorch-engine`
has no compile-time dependency on `pytorch-jni` — it only needs a
binary-compatible `libdjl_torch.so` (DJL's own JNI glue library, distinct
from libtorch itself) at runtime.

Stock `LibUtils.findJniLibrary()` looks for that `.so` in this order:

1. A version-keyed cache directory: `~/.djl.ai/pytorch/{version}-{flavor}-{classifier}/`
2. Classpath resources: `jnilib/{classifier}/{flavor}/libdjl_torch.so`
3. Falls back to downloading from `https://publish.djl.ai/pytorch/...`

Because step 1/2 are checked before the network fallback, we can satisfy
`LibUtils` entirely by placing our own build of `libdjl_torch.so` (and the
libtorch runtime libraries it depends on) where it already looks — **no DJL
Java code needs to be forked or reimplemented.**

---

## Scope

- Platform: Linux x86_64 only.
- Engine: DJL's TorchScript-based `PtEngine`, unmodified.
- AOTInductor/`.pt2`: out of scope, addressed in a later design.
- Dependencies: `ai.djl:api`, `ai.djl.pytorch:pytorch-engine`. Never
  `ai.djl.pytorch:pytorch-jni` or `ai.djl.pytorch:pytorch-native-cpu`.

---

## Module Structure

Replaces the placeholder `api`/`runtime` modules from the original
`gradle init` scaffold (both unused boilerplate, gutted).

```
torch-native/          — native build orchestration (not a JVM library)
torch-provisioner/     — Java module, installs native-build output into
                          DJL's cache layout
```

### `torch-native`

- Vendors DJL's `engines/pytorch/pytorch-engine` native C++ source
  (`djl_torch`), pinned to the `0.36.0` git ref (git submodule) — matching
  the `ai.djl.pytorch:pytorch-engine:0.36.0` API this project depends on.
- Target libtorch version is a build parameter (e.g. a Gradle property
  `-PlibtorchVersion=2.12.0`), not hardcoded — see "Multi-Version Support"
  below.
- Gradle task locates or downloads the target CPU libtorch distribution:
  - `PYTORCH_LIBRARY_PATH` env var, if set, points at a local libtorch
    install (skip download).
  - Otherwise downloads from PyTorch's official release URL:
    `https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-{version}%2Bcpu.zip`
- CMake-builds `libdjl_torch.so` against that libtorch, matching its
  CXX11 ABI setting (must match — mismatches are a common source of
  hard-to-diagnose link/runtime failures).
- Output: `build/native-dist/{djlVersion}-{flavor}-{classifier}/`
  containing `libdjl_torch.so`, `libc10.so`, `libgomp.so` (if bundled),
  `libtorch_cpu.so`, `libtorch.so`.
- Also emits `torch-native-metadata.properties`: `libtorchVersion`,
  `djlEngineGitRef`, `cxx11Abi`, `classifier`. This is the forward-compat
  anchor described below — not consumed by anything in this milestone,
  but the contract a future AOTInductor wrapper build will rely on.
- Published to Maven Central as `org.measly:torch-native`, using DJL's own
  `pytorch-jni` versioning scheme: `{libtorchVersion}-{djlVersion}` (e.g.
  `2.12.0-0.36.0`), with a platform classifier per DJL's own convention.
  `org.measly` is already an established group for this project's other
  DJL-engine builds. `torch-provisioner` — and CI — resolve this as a
  normal dependency rather than requiring a local native build on every
  machine. A local build remains available for development and for
  producing new versions to publish.

---

## Multi-Version Support

Bumping libtorch is expected to be a routine, recurring chore — more
frequent than any other change to this project — so `torch-native` must
support multiple published libtorch versions without requiring a design
change each time:

- Libtorch version is a `torch-native` build parameter, not a hardcoded
  constant. Each build produces one version; there is no requirement to
  build or publish multiple versions in the same CI/publish run.
- Because the Maven coordinate already encodes the libtorch version
  (`org.measly:torch-native:{libtorchVersion}-{djlVersion}`), multiple
  libtorch versions coexist naturally as separate published artifacts —
  no registry or manifest of "supported versions" needs to live in this
  repo.
- A consuming application selects its libtorch version the same way it
  selects any other dependency version: by pinning the `torch-native`
  coordinate it depends on. `torch-provisioner` has no version-selection
  logic of its own — it installs whatever `torch-native` artifact is on
  its classpath.
- The DJL git ref (`djlVersion`, currently `0.36.0`) and the libtorch
  version bump independently of each other. A libtorch bump alone does
  not require re-vendoring the DJL C++ source, only rebuilding
  `libdjl_torch.so` against the new libtorch and republishing under the
  new coordinate.

### `torch-provisioner` (Java)

- Depends only on `ai.djl:api` and `ai.djl.pytorch:pytorch-engine`.
- `TorchProvisioner.ensureInstalled()`:
  - Resolves the published `torch-native` artifact (or a local build
    output directory, for development) and copies its contents into DJL's
    real cache path (`~/.djl.ai/pytorch/{version}-{flavor}-{classifier}/`),
    matching the exact layout stock `LibUtils` scans for.
  - Idempotent: if the target cache dir already contains a matching
    version, does nothing.
  - Must be called explicitly by the application before the first
    `Engine.getEngine("PyTorch")` call. This is a deliberate on-disk
    contract with DJL rather than a hook into DJL internals — it keeps
    `torch-provisioner` decoupled from DJL's class-loading order.
- Exposes the resolved metadata (version, classifier, install dir) via a
  small accessor, for the future AOT loader to consume.

---

## Data Flow

1. **Build time**: `torch-native` compiles `libdjl_torch.so` for the pinned
   libtorch version/classifier; writes output + metadata to its build dir,
   and is published to Maven Central as its own versioned, classified
   artifact.
2. **App/test startup**: `torch-provisioner` resolves the published
   `torch-native` artifact (or a local build during development) and
   populates DJL's cache dir if not already present for this version.
3. **Runtime**: application calls `Engine.getEngine("PyTorch")`. Stock
   `LibUtils` scans the cache dir, finds everything, loads native libraries
   in DJL's built-in order, never touches the network.
4. **(Future, out of scope)**: an AOTInductor wrapper reads
   `torch-native-metadata.properties` to confirm the libtorch already
   resident in the process matches what it was compiled against, before
   calling its own `model_init`.

---

## Forward Compatibility with AOTInductor

Only one libtorch build can be loaded per process. When the AOT bridge
(from the original design doc) is built later, its C wrapper must link
against the *same* libtorch version/ABI that `torch-native` already loaded
into the process — not a second copy. `torch-native-metadata.properties`
exists so that build can assert this rather than silently risking a
version mismatch. No AOT code is written in this milestone; this is a
placeholder in the artifact contract only.

When DJL ships official support for the target libtorch version (through
its own `pytorch-jni`/`pytorch-native-cpu` releases, anticipated around
libtorch 2.10–2.12), `torch-native` and `torch-provisioner` can be dropped
in favor of the stock DJL dependency, with no changes needed elsewhere —
the application only ever talks to DJL's own `PtEngine`/`Criteria`/
`Predictor` API.

---

## Error Handling

- If DJL's cache directory already contains a *different* version than
  what `torch-native` produced, `TorchProvisioner.ensureInstalled()` fails
  fast with a clear error rather than silently leaving a stale or mixed
  install in place.
- If `PYTORCH_LIBRARY_PATH` is already set in the environment,
  `torch-provisioner` does not overwrite or fight DJL's own precedence for
  it — installing into the cache dir becomes a no-op fallback in that case.

---

## Testing

- `torch-native`: a smoke test that loads the built `libdjl_torch.so` via
  `PtEngine.newInstance()` (from `pytorch-engine`) to confirm ABI
  compatibility with the compiled glue library.
- `torch-provisioner`: unit tests pinning the exact expected cache-path
  convention read from DJL's source as of a specific `pytorch-engine`
  version. This is the highest-drift-risk assumption in the whole design,
  since it relies on DJL's private on-disk layout rather than a published
  contract — bumping the `pytorch-engine` dependency version requires
  re-verifying this convention against DJL's current `LibUtils` source
  before upgrading.
- Integration test: run `TorchProvisioner.ensureInstalled()`, then load a
  trivial TorchScript model through DJL's `Criteria`/`Predictor` API in an
  environment with outbound network disabled, and confirm inference
  succeeds without any network call being attempted.

---

## Resolved Decisions

- `torch-native`'s vendored C++ source is pinned to the DJL `0.36.0` git
  ref, matching the `ai.djl.pytorch:pytorch-engine:0.36.0` API this
  project depends on.
- Initial target libtorch version: `2.12.0`. First published coordinate
  is `org.measly:torch-native:2.12.0-0.36.0`.
- Release process is CI-driven: a `torch-native` build/publish is
  triggered through CI, not run and pushed manually. Per "Multi-Version
  Support" above, each libtorch version is its own build/publish — CI
  does not need to produce every supported version in one run.

## Follow-ups (not blocking this milestone)

- Concrete CI pipeline/trigger design for `torch-native` releases (what
  starts a build — a tag, a manual dispatch, a version-bump PR merge —
  and how classifier-specific jars get assembled and pushed to Maven
  Central) is deferred to the implementation plan.
