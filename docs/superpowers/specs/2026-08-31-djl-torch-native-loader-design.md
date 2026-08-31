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

### Key facts this design relies on

Verified directly against the DJL source at git tag `v0.36.0` (local
checkout), not from documentation summaries:

- `PtEngine`, `JniUtils`, `LibUtils`, and the `PyTorchLibrary` native-method
  declarations all live inside the `pytorch-engine` module itself
  (`ai.djl.pytorch.jni` package), **not** in `pytorch-jni`. `pytorch-engine`
  has no compile-time dependency on `pytorch-jni` — it only needs a
  binary-compatible `libdjl_torch.so` (DJL's own JNI glue library, compiled
  from C++ source that actually lives in a separate module,
  `engines/pytorch/pytorch-native`) at runtime.
- `LibUtils.loadLibrary()` calls `Platform.detectPlatform("pytorch")` first.
  That method scans the **entire classpath** for any `native/lib/pytorch.properties`
  resource — the same manifest format DJL's own `pytorch-native-cpu-*` jars
  carry. If one is found that matches the running OS/arch, `Platform`
  returns it (non-placeholder), and `LibUtils.copyNativeLibraryFromClasspath()`
  extracts every file the manifest's `libraries=` list names — read as
  classpath resources at `pytorch/{flavor}/{classifier}/{file}` — into the
  DJL cache directory (`~/.djl.ai/pytorch/{version}-{flavor}-{classifier}/`).
  This happens automatically on first engine load, is idempotent (skipped if
  the cache dir is already populated), and requires no custom Java code.
- `LibUtils.findJniLibrary()` looks for the JNI glue library at
  `{cacheDir}/{djlVersion}-libdjl_torch.so` **first**, before any classpath
  or network fallback. If our JNI file is named `{djlVersion}-libdjl_torch.so`
  and included in the same manifest `libraries=` list as the libtorch
  runtime files, it lands in that same extracted directory and this first
  check succeeds — no separate JNI-specific packaging or download step is
  ever reached.
- If no matching `native/lib/pytorch.properties` is found on the classpath,
  `Platform.detectPlatform` falls back to a placeholder derived from
  `pytorch-engine`'s own bundled `pytorch-engine.properties` (declaring
  whichever pytorch version DJL 0.36.0 defaults to — not necessarily ours),
  and `LibUtils` heads straight for `downloadPyTorch()` against
  `publish.djl.ai`. **This is why `torch-native` must package a real,
  matching manifest rather than relying on a pre-populated cache directory
  alone** — without the manifest, the version DJL computes to look up in
  the cache won't be the one we built, and a `PYTORCH_VERSION` override
  would be needed on every consuming application to force the match.

**Conclusion:** packaging `torch-native`'s jar exactly like DJL's own native
jars is sufficient. No custom Java loader or installer module is needed —
100% stock, unmodified DJL code (`Platform`, `LibUtils`, `PtEngine`) handles
discovery, extraction, and loading.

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
`gradle init` scaffold (both unused boilerplate, gutted). A single new
module — no separate runtime/provisioner module is needed, since loading is
handled entirely by packaging (see "Key facts" above):

```
torch-native/          — native build + jar packaging (published artifact)
```

### `torch-native`

- Vendors DJL's `engines/pytorch/pytorch-native` module (the actual C++ JNI
  glue source, `djl_torch`) via a git submodule of the DJL repo pinned to
  the `v0.36.0` tag — matching the `ai.djl.pytorch:pytorch-engine:0.36.0`
  API this project depends on. That module's build also reads
  `PyTorchLibrary.java` from the sibling `pytorch-engine` module (for JNI
  header generation), so the submodule checkout needs both directories
  present, as they are in DJL's own repo layout.
- Target libtorch version is a build parameter (e.g. a Gradle property
  `-PlibtorchVersion=2.12.0`), not hardcoded — see "Multi-Version Support"
  below.
- Build step shells out to DJL's own, already-working
  `engines/pytorch/pytorch-native/build.sh {libtorchVersion} cpu cxx11 x86_64`
  script (vendored via the submodule) rather than reimplementing the
  CMake orchestration ourselves. That script generates JNI headers from
  `PyTorchLibrary.java` and CMake-builds `libdjl_torch.so` against
  whatever is already extracted at `libtorch/` in its working directory,
  skipping its own download step if that directory already exists.
- Because `build.sh` streams its download straight into extraction
  (`curl ... | jar xv`, no intermediate file), and this build is expected
  to run frequently during local development, `torch-native` fronts it
  with its own two-layer cache rather than relying on `build.sh`'s
  directory-reuse alone (which only helps within a single, un-cleaned
  checkout): a persistent zip cache under Gradle's user home
  (`$GRADLE_USER_HOME/caches/torch-native/libtorch-zips/`, survives
  `clean` and fresh checkouts) is fetched once from PyTorch's official
  release URL
  (`https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-{version}%2Bcpu.zip`)
  or copied from a `-PlibtorchZipPath=` override for a zip already on
  disk, then extracted into `build.sh`'s expected `libtorch/` location —
  at which point `build.sh` sees that directory already populated and
  skips its own download entirely.
- Packaging step assembles a jar laid out exactly like DJL's own
  `pytorch-native-cpu-*` jars:
  - `native/lib/pytorch.properties` — manifest with `version`, `flavor`,
    `classifier`, and `libraries=` (comma-separated filenames).
  - `pytorch/cpu/linux-x86_64/` — containing `libc10.so`, `libgomp.so` (if
    bundled by the libtorch distribution), `libtorch_cpu.so`, `libtorch.so`,
    and our JNI glue renamed to `{djlVersion}-libdjl_torch.so` (e.g.
    `0.36.0-libdjl_torch.so`) — all listed in the manifest's `libraries=`.
- Also emits `torch-native-metadata.properties` (a separate resource, not
  part of DJL's own manifest format): `libtorchVersion`, `djlEngineGitRef`,
  `cxx11Abi`, `classifier`, `glibcFloor`. This is the forward-compat anchor
  described below — not consumed by anything in this milestone, but the
  contract a future AOTInductor wrapper build will rely on.
- Published to Maven Central as `org.measly:torch-native`, using DJL's own
  `pytorch-jni` versioning scheme as a base: `{libtorchVersion}-{djlVersion}`
  (e.g. `2.12.0-0.36.0`), extended with a release-attempt suffix (see
  "Resolved Decisions" below). No platform classifier is used yet — the
  jar is unclassified, since only `linux-x86_64` is supported; adding a
  second platform later will need a classifier to avoid that build
  overwriting this one's coordinate, noted here as a real gap rather than
  something already handled. `org.measly` is already an established group
  for this project's other DJL-engine builds. Consuming applications add
  it as a
  normal runtime dependency alongside `ai.djl:api` and
  `ai.djl.pytorch:pytorch-engine` — no other wiring required. A local build
  remains available for development and testing, but **only the CI build
  (see "glibc Compatibility" below) is ever published** — a locally-built
  jar inherits whatever glibc the developer's own machine happens to have,
  which is not a floor this project controls or wants to publish.

---

## glibc Compatibility

`libdjl_torch.so` links dynamically against glibc symbols at the versions
available on whatever machine compiles it. Building on a recent distribution
(e.g. GitHub's `ubuntu-latest` runner, currently Ubuntu 24.04 / glibc 2.39)
would silently make that newer glibc a hard runtime requirement for every
consumer of the published artifact — well above what libtorch itself
actually needs. Libtorch's own official CPU builds for 2.7 and later target
a glibc floor of `2.28`.

To avoid raising that floor, the CI build (Task 8 in the implementation
plan) compiles `libdjl_torch.so` inside a container based on
`quay.io/pypa/manylinux_2_28_x86_64` (AlmaLinux 8, glibc 2.28) — not
directly on the GitHub-hosted runner's own OS. This is the same technique
PyPI wheel builders use for `manylinux`-tagged wheels, applied here for the
same reason: match the floor to what the linked native code actually
requires, not to whatever the build host happens to ship. The resulting
glibc floor is recorded in `torch-native-metadata.properties` as
`glibcFloor=2.28`, alongside the other build-provenance fields.

`manylinux_2_28` itself has no JDK, so CI actually runs against a derived
image, `torch-native-builder` (base `manylinux_2_28` + a JDK for `build.sh`'s
own `javac -h` header-generation step, any recent LTS + confirmation that
`cmake`/`gcc-c++`/`curl`/`unzip`/`git` are present), provisioned separately
in `https://github.com/measly-java-learning/base-docker-images`. Building
that image is out of scope for this project's plan — see Task 8's
prerequisite note for the exact contents it needs.

Following the pattern already established by the sibling org repo
`djl-iree-engine` (its `engine-build` image, pinned via a checked-in
`.engine-build-image` digest file), the container is invoked via a plain
`docker run` against that pinned digest for just the native-compile step —
not a GitHub Actions job-level `container:` key. Gradle itself runs
separately, on the plain runner with JDK 17 via `actions/setup-java`, and
never runs inside the container — the container's JDK exists solely for
`javac -h`, matching how `djl-iree-engine`'s own container gets by with an
old Corretto 8.

Local development builds (Task 3, run directly on a developer's own
workstation) are exempt from this — they're for running this project's own
tests, never published. Only the CI container's output is ever published to
Maven Central.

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
  (`org.measly:torch-native:{libtorchVersion}-{djlVersion}-{releaseAttempt}`),
  multiple libtorch versions coexist naturally as separate published
  artifacts — no registry or manifest of "supported versions" needs to
  live in this
  repo.
- A consuming application selects its libtorch version the same way it
  selects any other dependency version: by pinning the `torch-native`
  coordinate it depends on. There is no separate version-selection
  component — DJL's own classpath scan picks up whatever `torch-native`
  jar is present.
- The DJL git ref (`djlVersion`, currently `0.36.0`) and the libtorch
  version bump independently of each other. A libtorch bump alone does
  not require re-vendoring the DJL C++ source, only rebuilding
  `libdjl_torch.so` against the new libtorch and republishing under the
  new coordinate.

---

## Data Flow

1. **Build time**: `torch-native` compiles `libdjl_torch.so` for the pinned
   libtorch version/classifier (via DJL's own `build.sh`), assembles the
   `native/lib/pytorch.properties` + `pytorch/cpu/linux-x86_64/` jar layout,
   writes `torch-native-metadata.properties`, and is published to Maven
   Central as its own versioned, classified artifact.
2. **App startup, first `Engine.getEngine("PyTorch")` call**: stock
   `Platform.detectPlatform("pytorch")` finds `torch-native`'s bundled
   manifest on the classpath and returns it as a non-placeholder match.
   Stock `LibUtils.copyNativeLibraryFromClasspath()` extracts every file the
   manifest lists into `~/.djl.ai/pytorch/{version}-cpu-linux-x86_64/`.
3. **Runtime**: `LibUtils.findJniLibrary()`'s first check
   (`{cacheDir}/{djlVersion}-libdjl_torch.so`) succeeds immediately since
   that file was extracted alongside the libtorch runtime libs in step 2.
   Native libraries load in DJL's built-in order. No network call is made
   on any run after the first (and none at all if the cache dir is
   pre-warmed).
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
libtorch 2.10–2.12), `torch-native` can be dropped in favor of the stock
DJL dependency, with no changes needed elsewhere — the application only
ever talks to DJL's own `PtEngine`/`Criteria`/`Predictor` API and never
imports anything from this project's packages.

---

## Error Handling

- If `torch-native`'s manifest (`native/lib/pytorch.properties`) doesn't
  match the running OS/arch, `Platform.detectPlatform` simply won't select
  it (stock DJL behavior — logged as "Ignore mismatching platform from:
  ..."), and DJL falls back to its own download path. Since this project
  targets Linux x86_64 only, this is a build-time concern (get the
  classifier right), not a runtime one.
- If two versions of `torch-native` end up on the same classpath (e.g. a
  transitive dependency conflict), `Platform.detectPlatform` picks one
  deterministically (stock DJL tie-breaking logic, preferring non-placeholder
  matches); avoid this by keeping `torch-native` a direct, explicitly
  version-pinned dependency rather than letting it resolve transitively.

---

## Testing

- `torch-native`: a smoke test that loads the built `libdjl_torch.so` via
  `PtEngine.newInstance()` (from `pytorch-engine`, added as a test-scoped
  dependency) after packaging, to confirm ABI compatibility with the
  compiled glue library and that the manifest/layout is actually
  discovered and extracted by stock DJL code — not just that the files
  exist on disk.
- Integration test: load a trivial TorchScript model through DJL's
  `Criteria`/`Predictor` API in an environment with outbound network
  disabled, with only `ai.djl:api`, `ai.djl.pytorch:pytorch-engine`, and
  the locally-built `torch-native` jar on the classpath, and confirm
  inference succeeds without any network call being attempted. This is the
  primary end-to-end proof that the classpath-manifest mechanism works
  without any custom runtime code.

---

## Resolved Decisions

- `torch-native`'s vendored C++ source is pinned to the DJL `v0.36.0` git
  tag, matching the `ai.djl.pytorch:pytorch-engine:0.36.0` API this
  project depends on.
- Initial target libtorch version: `2.12.0`. First published coordinate
  is `org.measly:torch-native:2.12.0-0.36.0-1`.
- Published version carries a release-attempt suffix:
  `{libtorchVersion}-{djlVersion}-{releaseAttempt}` (default
  `releaseAttempt=1`), matching the org's pkgrev convention already used
  by `iree-runtime-dist`/`executorch-runtime-dist` (tags like `v3.11.0-1`,
  `v3.11.0-2`, ...). Central is immutable, so a retry after a failed
  release — whether a plain CI/build failure or a genuine fix needed
  after an already-published version turns out broken — needs a new
  coordinate either way; `releaseAttempt` is the only version lever this
  project has that isn't tied to an upstream fact (`libtorchVersion`,
  `djlVersion`), so it covers both cases rather than adding a second,
  redundant field.
- Release process is CI-driven and **tag-only** — no `workflow_dispatch`
  path can reach the publish step, matching every other tag-triggered
  release workflow in the org (`djl-iree-engine`, `iree-runtime-dist`,
  `executorch-runtime-dist`). The release tag format is
  `torch-native-v{libtorchVersion}-{djlVersion}-{releaseAttempt}` (e.g.
  `torch-native-v2.12.0-0.36.0-1`); a retry pushes a new tag with the
  next `releaseAttempt`, never reuses or force-pushes a prior one. A
  separate, non-publishing CI workflow runs on every push to `main`,
  every pull request, and manual dispatch (see Task 8's `torch-native-ci`
  workflow) — this is also what gates PRs, since there is no other build
  or test step running against a proposed change otherwise. Per
  "Multi-Version Support" above, each libtorch version is its own
  build/publish — CI does not need to produce every supported version in
  one run.
- No active runtime installer/provisioner module: packaging `torch-native`'s
  jar to match DJL's own native-jar resource layout is sufficient for
  stock DJL code to discover, extract, and load everything automatically.
- Maven Central publishing uses the `com.vanniktech.maven.publish` Gradle
  plugin, the same mechanism every other `measly-java-learning` artifact
  uses (verified against the sibling repo `djl-iree-engine`), not a
  hand-rolled `maven-publish`/`signing` setup. Credentials are already
  provisioned as **org-level** GitHub Actions secrets
  (`ORG_GRADLE_PROJECT_MAVENCENTRALUSERNAME`,
  `ORG_GRADLE_PROJECT_MAVENCENTRALPASSWORD`,
  `ORG_GRADLE_PROJECT_SIGNINGINMEMORYKEY`,
  `ORG_GRADLE_PROJECT_SIGNINGINMEMORYKEYPASSWORD`) — nothing new to
  provision for this part.

## Follow-ups (not blocking this milestone)

- Concrete CI pipeline/trigger design for `torch-native` releases (what
  starts a build — a tag, a manual dispatch, a version-bump PR merge —
  and how classifier-specific jars get assembled and pushed to Maven
  Central) is deferred to the implementation plan.
