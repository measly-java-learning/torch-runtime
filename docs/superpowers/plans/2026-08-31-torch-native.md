# torch-native Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish `org.measly:torch-native`, a Maven Central jar that packages a self-built `libdjl_torch.so` + CPU libtorch runtime so DJL's own `PtEngine`/`LibUtils` load PyTorch without depending on `ai.djl.pytorch:pytorch-jni` or `ai.djl.pytorch:pytorch-native-cpu`.

**Architecture:** A single new Gradle module, `torch-native`, vendors DJL's `engines/pytorch/pytorch-native` C++ source (git submodule, pinned to `v0.36.0`) and shells out to DJL's own `build.sh` to compile `libdjl_torch.so` against a chosen libtorch version. The module then packages the result into a jar laid out exactly like DJL's own native jars (`native/lib/pytorch.properties` manifest + `pytorch/cpu/linux-x86_64/*.so`), so `Platform.detectPlatform()`/`LibUtils.copyNativeLibraryFromClasspath()` — 100% stock, unmodified DJL code — discover and extract it automatically. No custom Java loader is written.

**Tech Stack:** Gradle (Kotlin DSL), Java 17, JUnit 5, `ai.djl:api` + `ai.djl.pytorch:pytorch-engine` (test-scoped), CMake/g++ (via DJL's vendored build script), GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-08-31-djl-torch-native-loader-design.md`

## Global Constraints

- Platform: Linux x86_64 only (`classifier = linux-x86_64`).
- Never depend on `ai.djl.pytorch:pytorch-jni` or `ai.djl.pytorch:pytorch-native-cpu`, at compile or test scope.
- DJL git ref: `v0.36.0`, matching `ai.djl.pytorch:pytorch-engine:0.36.0`.
- Initial libtorch version: `2.12.0`. Libtorch version must remain a build parameter (`-PlibtorchVersion=...`), never hardcoded in a way that blocks a future version bump.
- Published coordinate: `org.measly:torch-native:{libtorchVersion}-{djlVersion}-{releaseAttempt}` (e.g. `2.12.0-0.36.0-1`), group `org.measly`. `releaseAttempt` defaults to `1`; a retry after a failed release bumps it, matching the org's pkgrev convention (`iree-runtime-dist`/`executorch-runtime-dist`) — Central is immutable, so a retry (whether a CI flake or a genuine post-release fix) needs a new coordinate either way.
- Release process is CI-driven (GitHub Actions), not manual `gradle publish` from a developer machine.
- AOTInductor/`.pt2` support is out of scope for this plan.
- `JAVA_HOME` must be explicitly set (not left to whatever `java` happens to resolve first on `PATH`) for every `./gradlew`/`javac` invocation in this plan, both locally and in CI — this workstation has multiple JVMs installed (`/usr/lib/jvm/zulu-17-amd64`, `/usr/lib/jvm/java-21-amazon-corretto`, `/usr/lib/jvm/zulu-25-amd64`), and DJL's `build.sh` (Task 3) invokes `javac` directly, not through Gradle's toolchain resolution, so an unset or mismatched `JAVA_HOME` is a real source of a JDK-17-vs-something-else mismatch. Task 1 Step 1 sets it locally; Task 8 verifies it in CI.

---

### Task 1: Repo scaffolding — remove placeholders, add `torch-native` skeleton

**Files:**
- Modify: `settings.gradle.kts`
- Modify: `gradle/libs.versions.toml`
- Delete: `api/`, `runtime/` (unused `gradle init` placeholder modules)
- Create: `torch-native/build.gradle.kts`
- Create: `torch-native/src/test/java/org/measly/torchnative/PlaceholderTest.java`

**Interfaces:**
- Produces: a `torch-native` Gradle module that builds and runs its (empty) test suite, with `libs.djl.api` and `libs.djl.pytorchEngine` version-catalog aliases available for later tasks.

- [ ] **Step 1: Set `JAVA_HOME` to a JDK 17 install**

This workstation has multiple JVMs; pin to the JDK 17 install so every `./gradlew` command in this plan (and DJL's `build.sh` in Task 3, which invokes `javac` directly) resolves the same, correct JDK.

Run: `export JAVA_HOME=/usr/lib/jvm/zulu-17-amd64 && export PATH="$JAVA_HOME/bin:$PATH" && java -version`
Expected: version output shows `17.0.19` (Zulu build). If this workstation's JDK 17 install lives elsewhere, substitute its actual path — confirm with `ls /usr/lib/jvm` first.

Persist this for the rest of the session (all later steps in this plan assume `JAVA_HOME` is set this way): add the same two `export` lines to your shell profile (`~/.bashrc` or `~/.zshrc`) or re-run them in every new shell before invoking `./gradlew`.

- [ ] **Step 2: Remove the placeholder modules**

`api/` and `runtime/` are currently untracked (never committed — check with `git status` if unsure), so this is a plain filesystem removal, not `git rm`:

```bash
rm -rf api runtime
```

- [ ] **Step 3: Add DJL version catalog entries**

Edit `gradle/libs.versions.toml`, adding to `[versions]` and `[libraries]`:

```toml
[versions]
commons-math3 = "3.6.1"
guava = "33.5.0-jre"
djl = "0.36.0"

[libraries]
commons-math3 = { module = "org.apache.commons:commons-math3", version.ref = "commons-math3" }
guava = { module = "com.google.guava:guava", version.ref = "guava" }
djl-api = { module = "ai.djl:api", version.ref = "djl" }
djl-pytorchEngine = { module = "ai.djl.pytorch:pytorch-engine", version.ref = "djl" }
```

(`commons-math3`/`guava` entries are leftover from the old placeholder modules; leave them for now — removing unused catalog entries is out of scope for this plan.)

- [ ] **Step 4: Update `settings.gradle.kts`**

```kotlin
plugins {
    // Apply the foojay-resolver plugin to allow automatic download of JDKs
    id("org.gradle.toolchains.foojay-resolver-convention") version "1.0.0"
}

rootProject.name = "torch-runtime"
include("torch-native")
```

- [ ] **Step 5: Create `torch-native/build.gradle.kts`**

```kotlin
plugins {
    `java-library`
}

group = "org.measly"

repositories {
    mavenCentral()
}

dependencies {
    testImplementation(libs.djl.api)
    testImplementation(libs.djl.pytorchEngine)
}

testing {
    suites {
        val test = named<JvmTestSuite>("test") {
            useJUnitJupiter("6.0.1")
        }
    }
}

java {
    toolchain {
        languageVersion = JavaLanguageVersion.of(17)
    }
}
```

- [ ] **Step 6: Add a placeholder test to confirm the module wires up**

`torch-native/src/test/java/org/measly/torchnative/PlaceholderTest.java`:

```java
package org.measly.torchnative;

import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class PlaceholderTest {

    @Test
    void moduleCompilesAndRuns() {
        assertTrue(true);
    }
}
```

- [ ] **Step 7: Run the build to confirm it's wired up**

Run: `./gradlew :torch-native:test`
Expected: `BUILD SUCCESSFUL`, one test passing.

- [ ] **Step 8: Commit**

```bash
git add settings.gradle.kts gradle/libs.versions.toml torch-native
git commit -m "Replace placeholder api/runtime modules with torch-native skeleton"
```

---

### Task 2: Vendor DJL's native source as a pinned git submodule

**Files:**
- Create: `.gitmodules`
- Create: `torch-native/djl-src/` (git submodule content, not directly edited)

**Interfaces:**
- Produces: `torch-native/djl-src/engines/pytorch/pytorch-native/build.sh` and `torch-native/djl-src/engines/pytorch/pytorch-engine/src/main/java/ai/djl/pytorch/jni/PyTorchLibrary.java`, both consumed by Task 3's native build.

- [ ] **Step 1: Add the submodule, pinned to the `v0.36.0` tag**

```bash
git submodule add https://github.com/deepjavalibrary/djl.git torch-native/djl-src
cd torch-native/djl-src
git checkout v0.36.0
cd ../..
git add torch-native/djl-src
```

- [ ] **Step 2: Verify the pinned files are present**

Run: `ls torch-native/djl-src/engines/pytorch/pytorch-native/build.sh torch-native/djl-src/engines/pytorch/pytorch-engine/src/main/java/ai/djl/pytorch/jni/PyTorchLibrary.java`
Expected: both paths print with no "No such file" error.

- [ ] **Step 3: Verify the submodule is pinned to the tag commit, not a branch**

Run: `cd torch-native/djl-src && git describe --tags --exact-match`
Expected: prints `v0.36.0`.

- [ ] **Step 4: Commit**

```bash
git add .gitmodules torch-native/djl-src
git commit -m "Vendor DJL v0.36.0 as a submodule for the native build"
```

---

### Task 3: Native build task — compile `libdjl_torch.so` against libtorch

**Files:**
- Modify: `torch-native/build.gradle.kts`

**Interfaces:**
- Consumes: `torch-native/djl-src/engines/pytorch/pytorch-native/build.sh` (Task 2).
- Produces: Gradle tasks `fetchLibtorchZip`, `extractLibtorchZip`, `buildNativeLib`, and on disk (after running `buildNativeLib`):
  - `torch-native/djl-src/engines/pytorch/pytorch-native/build/libdjl_torch.so`
  - `torch-native/djl-src/engines/pytorch/pytorch-native/libtorch/lib/{libc10.so,libgomp*,libtorch_cpu.so,libtorch.so}`
  These paths are consumed by Task 4's `collectNativeLibs`.

**Why not just let `build.sh` download libtorch itself?** It does — but by streaming `curl ... | jar xv` straight into `libtorch/` with no intermediate file, so nothing is cached once that directory is removed (a fresh submodule checkout, a `git clean`, a fresh CI container). Given how often this build will run locally while iterating, this task adds its own persistent, two-layer cache in front of `build.sh`: a zip cache under Gradle's user home (survives across checkouts) and an extracted-directory reuse matching `build.sh`'s own `if [[ ! -d "libtorch" ]]` check (so once one task run has extracted it, `build.sh` itself skips downloading on every later run in the same checkout too).

- [ ] **Step 1: Add the download-cache, extraction, and native-build tasks**

Add to `torch-native/build.gradle.kts` (above the `java` block):

```kotlin
val libtorchVersion: String = (project.findProperty("libtorchVersion") as String?) ?: "2.12.0"
val djlVersion = "0.36.0"
val nativeClassifier = "linux-x86_64"

val djlSrcDir = layout.projectDirectory.dir("djl-src")
val pytorchNativeDir = djlSrcDir.dir("engines/pytorch/pytorch-native")

// Persistent cache, outside build/ so it survives `./gradlew clean` and fresh checkouts.
val libtorchZipCacheDir = File(gradle.gradleUserHomeDir, "caches/torch-native/libtorch-zips")
val libtorchZipFileName = "libtorch-cxx11-abi-shared-with-deps-$libtorchVersion-cpu.zip"

val fetchLibtorchZip by tasks.registering {
    val cachedZip = File(libtorchZipCacheDir, libtorchZipFileName)
    val overridePath = project.findProperty("libtorchZipPath") as String?
    outputs.file(cachedZip)
    doLast {
        if (cachedZip.exists()) {
            logger.lifecycle("Using cached libtorch zip: $cachedZip")
            return@doLast
        }
        cachedZip.parentFile.mkdirs()
        if (overridePath != null) {
            logger.lifecycle("Using locally sourced libtorch zip: $overridePath")
            File(overridePath).copyTo(cachedZip)
        } else {
            val url =
                "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-" +
                    "$libtorchVersion%2Bcpu.zip"
            logger.lifecycle("Downloading $url to $cachedZip")
            java.net.URI(url).toURL().openStream().use { input ->
                cachedZip.outputStream().use { output -> input.copyTo(output) }
            }
        }
    }
}

val extractLibtorchZip by tasks.registering {
    dependsOn(fetchLibtorchZip)
    val libtorchDir = pytorchNativeDir.dir("libtorch").asFile
    outputs.dir(libtorchDir)
    doLast {
        if (libtorchDir.exists()) {
            logger.lifecycle("libtorch already extracted at $libtorchDir, skipping")
            return@doLast
        }
        copy {
            from(zipTree(File(libtorchZipCacheDir, libtorchZipFileName)))
            into(pytorchNativeDir)
        }
    }
}

val buildNativeLib by tasks.registering(Exec::class) {
    dependsOn(extractLibtorchZip)
    workingDir = pytorchNativeDir.asFile
    commandLine("bash", "build.sh", libtorchVersion, "cpu", "cxx11", "x86_64")
    outputs.dir(pytorchNativeDir.dir("build"))
    outputs.dir(pytorchNativeDir.dir("libtorch"))
}
```

To reuse a libtorch zip you already have on disk instead of downloading (e.g. one fetched by a previous, since-cleaned build, or shared from a teammate) pass `-PlibtorchZipPath=/path/to/your.zip` — `fetchLibtorchZip` copies it into the cache in place of downloading, and every later run (with or without the flag) reuses that cached copy.

- [ ] **Step 2: Verify native build prerequisites are already installed**

This plan does not install system packages (no `sudo`). Check the tools DJL's `build.sh` requires are already on the machine:

Run: `command -v cmake && command -v curl && command -v unzip && command -v g++ && command -v javac`
Expected: all five print a path, exit code 0.

If any is missing, stop here and ask the user to install it (matches DJL's documented prerequisites in `torch-native/djl-src/engines/pytorch/pytorch-native/README.md`: `cmake curl unzip g++`, plus a JDK for `javac`) — do not attempt to install packages yourself.

Also confirm `JAVA_HOME` (set in Task 1 Step 1) is still exported in this shell and that `javac` resolves from inside it, since `build.sh` calls `javac` directly rather than through Gradle's toolchain:

Run: `echo "$JAVA_HOME" && [ "$(command -v javac)" = "$JAVA_HOME/bin/javac" ] && echo "javac matches JAVA_HOME"`
Expected: prints the `JAVA_HOME` path, then `javac matches JAVA_HOME`. If they don't match, re-run Task 1 Step 1's `export` lines in this shell before continuing.

- [ ] **Step 3: Run the native build**

Run: `./gradlew :torch-native:buildNativeLib -PlibtorchVersion=2.12.0`
Expected: `BUILD SUCCESSFUL`. On this first run, `fetchLibtorchZip` downloads libtorch 2.12.0 CPU (~200MB) into the Gradle user home cache; expect several minutes total.

- [ ] **Step 4: Verify the expected output files exist**

Run: `ls torch-native/djl-src/engines/pytorch/pytorch-native/build/libdjl_torch.so torch-native/djl-src/engines/pytorch/pytorch-native/libtorch/lib/libtorch_cpu.so`
Expected: both print with no error.

- [ ] **Step 5: Verify the zip cache is actually reused on a clean re-run**

Run: `rm -rf torch-native/djl-src/engines/pytorch/pytorch-native/build torch-native/djl-src/engines/pytorch/pytorch-native/libtorch && ./gradlew :torch-native:buildNativeLib -PlibtorchVersion=2.12.0`
Expected: `BUILD SUCCESSFUL`, and the `fetchLibtorchZip` log line reads `Using cached libtorch zip: ...` rather than `Downloading ...` — this run should take well under a minute to reach the CMake build step, since no ~200MB download happens.

- [ ] **Step 6: Commit**

```bash
git add torch-native/build.gradle.kts
git commit -m "Add cached libtorch fetch + buildNativeLib task via DJL's build.sh"
```

(Do not commit the native build outputs themselves — `djl-src/engines/pytorch/pytorch-native/build/` and `libtorch/` are build artifacts. Confirm `.gitignore` excludes them; if not, add `torch-native/djl-src/engines/pytorch/pytorch-native/build/` and `torch-native/djl-src/engines/pytorch/pytorch-native/libtorch/` to the root `.gitignore` and commit that.)

---

### Task 4: Package the jar to match DJL's native-jar layout

**Files:**
- Modify: `torch-native/build.gradle.kts`

**Interfaces:**
- Consumes: `buildNativeLib` outputs (Task 3): `.../pytorch-native/build/libdjl_torch.so`, `.../pytorch-native/libtorch/lib/*`.
- Produces: `build/native-dist/native/lib/pytorch.properties`, `build/native-dist/pytorch/cpu/linux-x86_64/*`, `build/native-dist/torch-native-metadata.properties` — all wired into the `main` source set's resources, so they end up in the jar Task 6/7's tests load.

- [ ] **Step 1: Add the collection, manifest, and metadata tasks**

Add to `torch-native/build.gradle.kts`, right after the `buildNativeLib` task:

```kotlin
val nativeDistDir = layout.buildDirectory.dir("native-dist")
val nativeLibTargetPath = "pytorch/cpu/$nativeClassifier"

val collectNativeLibs by tasks.registering(Copy::class) {
    dependsOn(buildNativeLib)
    from(pytorchNativeDir.dir("libtorch/lib")) {
        include("libc10.*", "libgomp*", "libtorch_cpu.*", "libtorch.*")
        into(nativeLibTargetPath)
    }
    from(pytorchNativeDir.dir("build")) {
        include("libdjl_torch.so")
        rename("libdjl_torch.so", "$djlVersion-libdjl_torch.so")
        into(nativeLibTargetPath)
    }
    into(nativeDistDir)
}

val generatePytorchProperties by tasks.registering {
    dependsOn(collectNativeLibs)
    val outputFile = nativeDistDir.map { it.file("native/lib/pytorch.properties") }
    outputs.file(outputFile)
    doLast {
        val libDir = nativeDistDir.get().dir(nativeLibTargetPath).asFile
        val libraries = libDir.listFiles()!!.map { it.name }.sorted().joinToString(",")
        val file = outputFile.get().asFile
        file.parentFile.mkdirs()
        file.writeText(
            "version=$libtorchVersion\nflavor=cpu\nclassifier=$nativeClassifier\nlibraries=$libraries\n"
        )
    }
}

val generateTorchNativeMetadata by tasks.registering {
    dependsOn(collectNativeLibs)
    val outputFile = nativeDistDir.map { it.file("torch-native-metadata.properties") }
    outputs.file(outputFile)
    doLast {
        // Record the actual glibc of the machine that ran buildNativeLib, not an assumed
        // value — this is 2.28 for the CI container (Task 8) but will reflect whatever a
        // local dev build's own workstation has, since local builds are never published.
        val lddOutput = java.io.ByteArrayOutputStream()
        exec {
            commandLine("ldd", "--version")
            standardOutput = lddOutput
        }
        val glibcFloor =
            Regex("""(\d+\.\d+)""").find(lddOutput.toString().lines().first())?.value
                ?: throw GradleException("Could not parse glibc version from: ${lddOutput}")

        val file = outputFile.get().asFile
        file.parentFile.mkdirs()
        file.writeText(
            "libtorchVersion=$libtorchVersion\n" +
                "djlEngineGitRef=v$djlVersion\n" +
                "cxx11Abi=true\n" +
                "classifier=$nativeClassifier\n" +
                "glibcFloor=$glibcFloor\n"
        )
    }
}

sourceSets {
    main {
        resources.srcDir(nativeDistDir)
    }
}

tasks.named("processResources") {
    dependsOn(generatePytorchProperties, generateTorchNativeMetadata)
}
```

- [ ] **Step 2: Build the jar and inspect its contents**

Run: `./gradlew :torch-native:jar && unzip -l torch-native/build/libs/torch-native.jar | grep -E 'pytorch\.properties|libdjl_torch|libtorch_cpu|torch-native-metadata'`
Expected output includes lines for `native/lib/pytorch.properties`, `pytorch/cpu/linux-x86_64/0.36.0-libdjl_torch.so`, `pytorch/cpu/linux-x86_64/libtorch_cpu.so`, and `torch-native-metadata.properties`.

- [ ] **Step 3: Verify the manifest content is correct**

Run: `unzip -p torch-native/build/libs/torch-native.jar native/lib/pytorch.properties`
Expected: a `version=2.12.0`, `flavor=cpu`, `classifier=linux-x86_64` line each, and a `libraries=` line listing every file present in `pytorch/cpu/linux-x86_64/` (comma-separated, including `0.36.0-libdjl_torch.so`).

- [ ] **Step 4: Commit**

```bash
git add torch-native/build.gradle.kts
git commit -m "Package torch-native jar to mimic DJL's native-jar resource layout"
```

---

### Task 5: Maven Central publishing configuration

This project publishes the same way every other `measly-java-learning` artifact does — verified directly against `djl-iree-engine`'s `build.gradle.kts` and `.github/workflows/publish.yml` (a sibling org repo, local checkout available) — not a hand-rolled `maven-publish`/`signing` setup. The org standard is the `com.vanniktech.maven.publish` Gradle plugin, publishing through the Sonatype Central Portal, with credentials already provisioned as **org-level** GitHub Actions secrets (`ORG_GRADLE_PROJECT_MAVENCENTRALUSERNAME`, `ORG_GRADLE_PROJECT_MAVENCENTRALPASSWORD`, `ORG_GRADLE_PROJECT_SIGNINGINMEMORYKEY`, `ORG_GRADLE_PROJECT_SIGNINGINMEMORYKEYPASSWORD`) — nothing new needs provisioning for this part.

**Files:**
- Modify: `torch-native/build.gradle.kts`
- Modify: `gradle/libs.versions.toml`

**Interfaces:**
- Produces: a `com.vanniktech.maven.publish`-configured publication, coordinate `org.measly:torch-native:{libtorchVersion}-{djlVersion}-{releaseAttempt}`. Consumed by Task 8 (CI workflow), via the `publishAndReleaseToMavenCentral` task the plugin provides and the org-level secrets above.

- [ ] **Step 1: Add the plugin to the version catalog**

Add a `[plugins]` table to `gradle/libs.versions.toml` (it doesn't have one yet):

```toml
[plugins]
maven-publish = { id = "com.vanniktech.maven.publish", version = "0.37.0" }
```

- [ ] **Step 2: Apply the plugin and set the version**

At the top of `torch-native/build.gradle.kts`, change:

```kotlin
plugins {
    `java-library`
}

group = "org.measly"
```

to:

```kotlin
plugins {
    `java-library`
    alias(libs.plugins.maven.publish)
}

group = "org.measly"
val libtorchVersion: String = (project.findProperty("libtorchVersion") as String?) ?: "2.12.0"
val djlVersion = "0.36.0"
val nativeClassifier = "linux-x86_64"
// Release-attempt suffix, matching the org's pkgrev convention (see e.g.
// measly-java-learning/iree-runtime-dist's v<version>-<pkgrev> tags): a retry after a failed
// release gets a genuinely new Maven coordinate, since Central can reject a re-publish attempt
// under a coordinate it already has a (possibly failed/partial) deployment record for — and the
// same field covers the "already-published version turned out broken, need a fix" case too,
// since it's the only version lever this project has that isn't tied to an upstream fact.
val releaseAttempt: String = (project.findProperty("releaseAttempt") as String?) ?: "1"
version = "$libtorchVersion-$djlVersion-$releaseAttempt"
```

Task 3 originally declared `libtorchVersion`, `djlVersion`, and `nativeClassifier` further down the file (right before the `buildNativeLib` task). Delete that later `val libtorchVersion = ...` / `val djlVersion = "0.36.0"` / `val nativeClassifier = "linux-x86_64"` block now that they're declared here instead — a Kotlin script can't declare the same `val` name twice at the same scope. Everything below (`djlSrcDir`, `pytorchNativeDir`, `buildNativeLib`, `collectNativeLibs`, etc.) keeps working unchanged, since these three values are still in top-level script scope, just declared earlier.

- [ ] **Step 3: Configure the publication**

Append to `torch-native/build.gradle.kts` (this fully replaces the need for a `publishing {}`/`signing {}` block — the plugin owns both):

```kotlin
mavenPublishing {
    publishToMavenCentral()
    signAllPublications()

    coordinates(group.toString(), "torch-native", version.toString())

    pom {
        name.set("Torch Native")
        description.set(
            "Self-built libdjl_torch JNI glue + CPU libtorch runtime, packaged for " +
                "DJL's stock native-library discovery, decoupled from DJL's own " +
                "pytorch-jni release cadence."
        )
        inceptionYear.set("2026")
        url.set("https://github.com/measly-java-learning/torch-runtime")
        licenses {
            license {
                name.set("The Apache License, Version 2.0")
                url.set("http://www.apache.org/licenses/LICENSE-2.0.txt")
            }
        }
        developers {
            developer {
                id.set("corey-cole")
                name.set("Corey Cole")
                url.set("https://github.com/corey-cole")
            }
        }
        scm {
            url.set("https://github.com/measly-java-learning/torch-runtime")
            connection.set("scm:git:git://github.com/measly-java-learning/torch-runtime.git")
            developerConnection.set("scm:git:ssh://git@github.com/measly-java-learning/torch-runtime.git")
        }
    }
}
```

- [ ] **Step 4: Verify the publication resolves locally, without real credentials**

Run: `./gradlew :torch-native:publishToMavenLocal`
Expected: `BUILD SUCCESSFUL`. The plugin only requires signing/Central credentials for the actual `publishAndReleaseToMavenCentral`/`publish` tasks that talk to Sonatype — `publishToMavenLocal` publishes unsigned to `~/.m2/repository` without them.

- [ ] **Step 5: Verify the published coordinate and POM**

Run: `find ~/.m2/repository/org/measly/torch-native -type f`
Expected: files under `~/.m2/repository/org/measly/torch-native/2.12.0-0.36.0-1/`, including `torch-native-2.12.0-0.36.0-1.jar`, `torch-native-2.12.0-0.36.0-1.pom`, `torch-native-2.12.0-0.36.0-1-javadoc.jar`, `torch-native-2.12.0-0.36.0-1-sources.jar`.

- [ ] **Step 6: Commit**

```bash
git add torch-native/build.gradle.kts gradle/libs.versions.toml
git commit -m "Configure Maven Central publishing for torch-native via com.vanniktech.maven.publish"
```

---

### Task 6: Smoke test — stock DJL discovers and loads the packaged library

**Files:**
- Create: `torch-native/src/test/java/org/measly/torchnative/TorchNativeLoadTest.java`
- Delete: `torch-native/src/test/java/org/measly/torchnative/PlaceholderTest.java` (superseded)

**Interfaces:**
- Consumes: `ai.djl.pytorch.jni.PtEngine` (from `ai.djl.pytorch:pytorch-engine`, already a test dependency from Task 1), and the packaged jar's own resources (via the `main` sourceSet's resources, automatically on the test classpath).

- [ ] **Step 1: Remove the placeholder test**

```bash
git rm torch-native/src/test/java/org/measly/torchnative/PlaceholderTest.java
```

- [ ] **Step 2: Write the smoke test**

`torch-native/src/test/java/org/measly/torchnative/TorchNativeLoadTest.java`:

```java
package org.measly.torchnative;

import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.djl.engine.Engine;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

class TorchNativeLoadTest {

    @Test
    void engineLoadsFromPackagedTorchNativeJar() {
        // Public SPI entry point — PtEngine.newInstance() itself is package-private.
        // pytorch-engine registers PtEngineProvider via META-INF/services, so this
        // resolves to PtEngine without any direct dependency on its internal package.
        Engine engine = Engine.getEngine("PyTorch");

        assertTrue(engine.getVersion().startsWith("2.12.0"));

        Path cacheDir = Path.of(System.getProperty("user.home"), ".djl.ai", "pytorch");
        Path installedDir = cacheDir.resolve("2.12.0-cpu-linux-x86_64");
        assertTrue(
                Files.exists(installedDir.resolve("libtorch.so")),
                "expected libtorch.so extracted into " + installedDir);
        assertTrue(
                Files.exists(installedDir.resolve("0.36.0-libdjl_torch.so")),
                "expected 0.36.0-libdjl_torch.so extracted into " + installedDir);
    }
}
```

- [ ] **Step 3: Run the test**

Run: `./gradlew :torch-native:test --tests org.measly.torchnative.TorchNativeLoadTest`
Expected: `BUILD SUCCESSFUL`, one test passing. If it fails with `UnsatisfiedLinkError`, re-check the CXX11 ABI flag used in Task 3's `buildNativeLib` invocation matches the libtorch distribution downloaded (`cxx11-abi` variant) — an ABI mismatch is the most common failure here.

- [ ] **Step 4: Commit**

```bash
git add torch-native/src/test/java/org/measly/torchnative/TorchNativeLoadTest.java torch-native/src/test/java/org/measly/torchnative/PlaceholderTest.java
git commit -m "Add smoke test verifying stock DJL loads the packaged torch-native jar"
```

---

### Task 7: Integration test — real inference, no network dependency

**Files:**
- Create: `torch-native/src/test/resources/models/add_one/add_one.pt`
- Create: `torch-native/src/test/java/org/measly/torchnative/AddOneModelIntegrationTest.java`

**Interfaces:**
- Consumes: `ai.djl.Model`, `ai.djl.inference.Predictor`, `ai.djl.translate.Translator`, `ai.djl.ndarray.NDList`, `ai.djl.ndarray.NDManager` (all from `ai.djl:api`, already a test dependency).

- [ ] **Step 1a: Confirm Python 3 is available**

Run: `python3 --version`
Expected: prints a `Python 3.x.y` version. If this command isn't found, stop here and ask the user to install Python 3 — do not attempt to install it yourself.

- [ ] **Step 1b: Create an isolated virtual environment**

This model is generated once, by a throwaway Python environment scoped to this repo — it is not a project dependency, so it gets its own venv rather than touching any system or user-wide Python install.

Run: `python3 -m venv torch-native/.venv-model-gen`
Expected: no output; the command exits 0 and creates `torch-native/.venv-model-gen/`.

Verify it was created correctly: `ls torch-native/.venv-model-gen/bin/activate`
Expected: prints that path with no "No such file" error.

- [ ] **Step 1c: Activate the virtual environment**

Run: `source torch-native/.venv-model-gen/bin/activate`
Expected: your shell prompt gains a `(.venv-model-gen)` prefix. Verify with: `which python3`
Expected: prints a path inside `torch-native/.venv-model-gen/bin/`, not a system path like `/usr/bin/python3`. If it still points outside the venv, the `source` step above didn't take effect in this shell — re-run it before continuing.

Every command in Steps 1d–1f below assumes this venv is still active in the current shell. If you open a new shell, re-run Step 1c before continuing.

- [ ] **Step 1d: Upgrade pip inside the venv**

Run: `pip install --upgrade pip`
Expected: `BUILD SUCCESSFUL` is not applicable here (this is pip, not Gradle) — expect a line like `Successfully installed pip-...` with no errors.

- [ ] **Step 1e: Install a CPU-only torch wheel**

Use PyTorch's CPU-only package index — the default index would otherwise pull a much larger CUDA-enabled wheel that this throwaway environment doesn't need:

Run: `pip install --index-url https://download.pytorch.org/whl/cpu torch`
Expected: ends with `Successfully installed torch-...`. This is a real, sizeable download (100s of MB); expect a few minutes depending on connection speed.

Verify the install: `python3 -c "import torch; print(torch.__version__)"`
Expected: prints a version string starting with `2.` (any recent 2.x is fine — this model is a trivial scripted `x + 1`, not sensitive to the exact torch version, so it doesn't need to match the `2.12.0` libtorch version `torch-native` itself builds against).

- [ ] **Step 1f: Generate the model file**

Run:

```bash
mkdir -p torch-native/src/test/resources/models/add_one
python3 - <<'EOF'
import torch

class AddOne(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

scripted = torch.jit.script(AddOne())
scripted.save("torch-native/src/test/resources/models/add_one/add_one.pt")
EOF
```

Expected: `torch-native/src/test/resources/models/add_one/add_one.pt` exists. Verify with: `ls -la torch-native/src/test/resources/models/add_one/add_one.pt`

- [ ] **Step 1g: Deactivate and clean up the venv**

The venv was only a means to produce the `.pt` file above; it isn't needed after this step, and its ~2GB of installed packages shouldn't be committed.

Run: `deactivate && rm -rf torch-native/.venv-model-gen`
Expected: your shell prompt loses the `(.venv-model-gen)` prefix; the directory is gone (`ls torch-native/.venv-model-gen` reports "No such file or directory").

Add `.venv-model-gen/` to `.gitignore` (belt-and-suspenders, in case a future run of this step isn't cleaned up before a commit) — append this line to the root `.gitignore`:

```
.venv-model-gen/
```

- [ ] **Step 2: Write the integration test**

`torch-native/src/test/java/org/measly/torchnative/AddOneModelIntegrationTest.java`:

```java
package org.measly.torchnative;

import static org.junit.jupiter.api.Assertions.assertEquals;

import ai.djl.Model;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.translate.Batchifier;
import ai.djl.translate.NoopTranslator;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

class AddOneModelIntegrationTest {

    @Test
    void predictsWithoutAnyNetworkCall() throws Exception {
        Path modelDir = Path.of("src/test/resources/models/add_one");
        try (Model model = Model.newInstance("add_one");
                NDManager manager = model.getNDManager()) {
            model.load(modelDir);

            try (Predictor<NDList, NDList> predictor =
                    model.newPredictor(new NoopTranslator(Batchifier.STACK))) {
                NDArray input = manager.create(new float[] {1.0f, 2.0f, 3.0f});
                NDList output = predictor.predict(new NDList(input));

                float[] result = output.singletonOrThrow().toFloatArray();
                assertEquals(2.0f, result[0], 1e-6);
                assertEquals(3.0f, result[1], 1e-6);
                assertEquals(4.0f, result[2], 1e-6);
            }
        }
    }
}
```

- [ ] **Step 3: Run the test with a black-holed network proxy, to prove no download happens**

Run: `./gradlew :torch-native:test --tests org.measly.torchnative.AddOneModelIntegrationTest -Dhttps.proxyHost=127.0.0.1 -Dhttps.proxyPort=1 -Dhttp.proxyHost=127.0.0.1 -Dhttp.proxyPort=1`
Expected: `BUILD SUCCESSFUL`. Any accidental fallback to `publish.djl.ai` or `download.pytorch.org` would fail fast with a connection-refused error through the black-holed proxy (port 1 has nothing listening), so a pass here proves the DJL cache dir populated by Task 6 (or freshly extracted from the classpath manifest) satisfied everything without a real network call.

- [ ] **Step 4: Commit**

```bash
git add torch-native/src/test/resources/models/add_one/add_one.pt torch-native/src/test/java/org/measly/torchnative/AddOneModelIntegrationTest.java .gitignore
git commit -m "Add network-free integration test running real inference through torch-native"
```

---

### Task 8: CI release + PR-gating CI workflows

This mirrors `djl-iree-engine`'s actual, working `.github/workflows/publish.yml` and `native-build-job.yml` (a sibling org repo, verified from a local checkout), not an independently-designed workflow — same Maven Central publish mechanics (Task 5's `com.vanniktech.maven.publish`, already-provisioned org-level secrets), same `actions/setup-java` version/distribution, and the same pattern for running a native compile step inside a pinned container image: a plain `docker run` against an image referenced from a checked-in pin file, not a job-level `container:` key. `djl-iree-engine`'s own pinned image (`.engine-build-image`, resolving to `ghcr.io/measly-java-learning/engine-build@sha256:...`) is IREE-specific and not reused here — torch-native gets its own image, pinned the same way.

**Prerequisite — outside this plan:** both workflows below run `build.sh` inside a purpose-built container image, `torch-native-builder`, that does not yet exist. Provisioning it is out of scope for this plan (it belongs in `https://github.com/measly-java-learning/base-docker-images`, mirroring wherever `engine-build` itself is built), but here is exactly what it needs to contain — checked directly against `build.sh`'s and `CMakeLists.txt`'s actual requirements, not assumed:

- **Base:** `quay.io/pypa/manylinux_2_28_x86_64` (AlmaLinux 8, glibc 2.28 — see the design doc's "glibc Compatibility" section for why).
- **`cmake`, `gcc-c++`, `make`** — `CMakeLists.txt` sets `CXX_STANDARD 17` and, based on the local build's output, uses CMake's default "Unix Makefiles" generator (`[NN%] Building CXX object ...`-style output), not Ninja — `make` needs to be explicit in the image, not assumed to come bundled with `gcc-c++`/`cmake`.
- **`curl`, `git`** — `unzip` is *not* actually needed: `build.sh`'s own internal libtorch download pipes straight into `jar xv` (`curl -s "..." | jar xv`), never calls `unzip`. (Our own Gradle-side zip cache — see below — makes this path largely moot anyway, but the image should still have `curl`/`git` for `build.sh`'s own fallback and for `git apply` if the patch step ever needs to run inside the container.)
- **A JDK** — any recent LTS is fine; it's only used inside `build.sh` to run `javac -h` for JNI header generation, and by CMake's `find_package(JNI REQUIRED)` to locate `jni.h`/`jni_md.h`. **`JAVA_HOME` must be discoverable inside the container** — `FindJNI` needs it, and this was exactly what made the local build work (an explicitly exported `JAVA_HOME`). The workflows below derive it dynamically from whatever `javac` is on the container's `PATH`, so the image doesn't need to fix `JAVA_HOME` at a specific path itself, but it does need `javac` on `PATH`.
- `djl/utils.h`, required by `CMakeLists.txt` (`find_path(UTILS_INCLUDE_DIR ...)`), is **not** an image requirement — it comes from the full DJL submodule checkout (`api/src/main/native`), already present since `git submodule add` clones the whole repo, not a sparse subset.
- Once published, pin it by **digest** (not a floating tag) in a checked-in `.torch-native-builder-image` file at the repo root — same convention as `djl-iree-engine`'s `.engine-build-image` — so Step 1 below has something concrete to resolve. Until that file exists with a real digest, these workflows can be written and committed, but will fail at the `docker run` step when they actually run.

**Two workflows, not one — and neither runs the whole build inside the container.** The rest of the org's tag-triggered release workflows (`djl-iree-engine`, `iree-runtime-dist`, `executorch-runtime-dist`) never accept a `workflow_dispatch` on the publish path at all — a real release is always a deliberate tag push, nothing else. Match that for `torch-native-release.yml`. Separately, `torch-native-ci.yml` runs on every push to `main`, every pull request, and manual dispatch — mirroring `djl-iree-engine`'s `native-build.yml` — so a PR actually gets a real build+test result instead of relying on "if it compiles it works." It never has a publish step at all, not even a disabled one.

Within *both* workflows, only the actual native compile happens inside the pinned container. `fetchLibtorchZip`, `extractLibtorchZip`, and `patchDjlBuildScript` (Task 3's `git apply`-based fix for DJL's `build.sh` version-regex bug) only need JDK/Gradle, not the container's C++ toolchain, so they run on the plain host runner *before* the `docker run` step — otherwise the container would run `build.sh` raw and unpatched, hitting the exact PT_VERSION regex bug Task 3 fixed, and never touching the host-side zip cache.

**Tag format carries a release-attempt marker**, matching the org's pkgrev convention (`iree-runtime-dist` tags like `v3.11.0-1`, `v3.11.0-2`, ...; `executorch-runtime-dist` the same) rather than a bare `torch-native-v{libtorchVersion}-{djlVersion}`: `torch-native-v{libtorchVersion}-{djlVersion}-{releaseAttempt}`, e.g. `torch-native-v2.12.0-0.36.0-1`. A retry after a failed release (Central never saw the first attempt, or it did and the result needs fixing) pushes `torch-native-v2.12.0-0.36.0-2` — never reuses or force-pushes the first tag. This is deliberately unoptimized (some tags will represent attempts that never actually reached Central) in favor of matching the rest of the org exactly.

**Files:**
- Create: `.github/workflows/torch-native-release.yml`
- Create: `.github/workflows/torch-native-ci.yml`
- Create: `.torch-native-builder-image` (placeholder content until the image above is published — see Step 1)

**Interfaces:**
- Consumes: the `torch-native-builder` image described above (via `.torch-native-builder-image`), Task 5's `mavenPublishing`/`publishAndReleaseToMavenCentral` wiring, and — for the release workflow only — the org-level secrets `ORG_GRADLE_PROJECT_MAVENCENTRALUSERNAME`, `ORG_GRADLE_PROJECT_MAVENCENTRALPASSWORD`, `ORG_GRADLE_PROJECT_SIGNINGINMEMORYKEY`, `ORG_GRADLE_PROJECT_SIGNINGINMEMORYKEYPASSWORD` (already provisioned at the org level — confirmed present on `djl-iree-engine`'s workflow, nothing new to add here).

- [ ] **Step 1: Add the pinned-image reference file**

`.torch-native-builder-image` (repo root):

```
ghcr.io/measly-java-learning/torch-native-builder@sha256:0000000000000000000000000000000000000000000000000000000000000000
```

This is a placeholder digest — replace it with the real one once `base-docker-images` publishes the image (`docker inspect --format='{{index .RepoDigests 0}}' <image>` after pulling it gives the exact string to use). Both workflows below read this file rather than hardcoding a tag, matching `djl-iree-engine`'s `.engine-build-image` convention.

- [ ] **Step 2: Write the release workflow (tag-only, no manual trigger)**

`.github/workflows/torch-native-release.yml`:

```yaml
name: torch-native release

on:
  push:
    tags:
      - "torch-native-v*"

jobs:
  build-and-publish:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout
        uses: actions/checkout@v7
        with:
          submodules: recursive

      # Fails fast (exit 1) on anything that doesn't match, rather than letting a malformed
      # tag silently flow through as a garbage -PlibtorchVersion= value.
      - name: Parse and validate the release tag
        id: version
        run: |
          TAG="${GITHUB_REF_NAME}"
          if [[ "$TAG" =~ ^torch-native-v([0-9]+\.[0-9]+\.[0-9]+)-([0-9]+\.[0-9]+\.[0-9]+)-([0-9]+)$ ]]; then
            LIBTORCH_VERSION="${BASH_REMATCH[1]}"
            TAG_DJL_VERSION="${BASH_REMATCH[2]}"
            RELEASE_ATTEMPT="${BASH_REMATCH[3]}"
          else
            echo "Tag '$TAG' does not match torch-native-v<libtorchVersion>-<djlVersion>-<releaseAttempt>, e.g. torch-native-v2.12.0-0.36.0-1" >&2
            exit 1
          fi
          # djlVersion is a constant in torch-native/build.gradle.kts, not a build input — this
          # only catches a mistyped tag before spending a build on it, doesn't select anything.
          EXPECTED_DJL_VERSION="0.36.0"
          if [ "$TAG_DJL_VERSION" != "$EXPECTED_DJL_VERSION" ]; then
            echo "Tag djlVersion '$TAG_DJL_VERSION' does not match build.gradle.kts's djlVersion '$EXPECTED_DJL_VERSION'" >&2
            exit 1
          fi
          echo "libtorchVersion=$LIBTORCH_VERSION" >> "$GITHUB_OUTPUT"
          echo "releaseAttempt=$RELEASE_ATTEMPT" >> "$GITHUB_OUTPUT"

      - name: Set up JDK 17
        uses: actions/setup-java@v5.6.0
        with:
          java-version: "17"
          distribution: "zulu"

      - name: Setup Gradle
        uses: gradle/actions/setup-gradle@v6

      # Fetch/extract/patch only need JDK+Gradle, not the container's C++ toolchain — run them
      # on the host so the container step below (which DOES need the toolchain) finds
      # build.sh already patched and libtorch/ already populated, matching local dev.
      - name: Fetch, extract, and patch (host-side prep for the native build)
        run: >-
          ./gradlew :torch-native:extractLibtorchZip :torch-native:patchDjlBuildScript
          -PlibtorchVersion=${{ steps.version.outputs.libtorchVersion }}

      - name: Resolve the pinned builder image
        run: echo "TORCH_NATIVE_BUILDER_IMAGE=$(cat .torch-native-builder-image)" >> "$GITHUB_ENV"

      # Native compile only — no Gradle/JVM orchestration in this container. Matches
      # djl-iree-engine's native-build-job.yml pattern: docker run against a pinned image, not
      # a job-level `container:` key. --user matches the host UID/GID so files the container
      # writes stay writable by the later host-side Gradle steps — root-owned output from a
      # docker-run native build is a known trap (see djl-iree-engine's CONTRIBUTING.md on the
      # same issue with its own native scripts). JAVA_HOME is derived from whatever JDK the
      # image actually has on PATH, since the image spec only requires "a JDK", not a fixed
      # path.
      - name: Build libdjl_torch.so inside the pinned builder image
        run: |
          docker run --rm \
            --user "$(id -u):$(id -g)" \
            -v ${{ github.workspace }}:/workspace \
            -w /workspace/torch-native/djl-src/engines/pytorch/pytorch-native \
            "${TORCH_NATIVE_BUILDER_IMAGE}" \
            /bin/bash -c '
              export JAVA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")"
              bash build.sh ${{ steps.version.outputs.libtorchVersion }} cpu cxx11 x86_64
            '

      # buildNativeLib/extractLibtorchZip/fetchLibtorchZip/patchDjlBuildScript all already ran
      # above (host-side prep + the container compile); exclude them here so Gradle packages
      # what's already on disk instead of trying to redo any of it.
      - name: Build, test, and package
        run: >-
          ./gradlew :torch-native:build
          -x :torch-native:buildNativeLib -x :torch-native:extractLibtorchZip
          -x :torch-native:fetchLibtorchZip -x :torch-native:patchDjlBuildScript
          -PlibtorchVersion=${{ steps.version.outputs.libtorchVersion }}
          -PreleaseAttempt=${{ steps.version.outputs.releaseAttempt }}

      - name: Publish and release to Maven Central
        run: >-
          ./gradlew :torch-native:publishAndReleaseToMavenCentral
          -x :torch-native:buildNativeLib -x :torch-native:extractLibtorchZip
          -x :torch-native:fetchLibtorchZip -x :torch-native:patchDjlBuildScript
          -PlibtorchVersion=${{ steps.version.outputs.libtorchVersion }}
          -PreleaseAttempt=${{ steps.version.outputs.releaseAttempt }}
        env:
          ORG_GRADLE_PROJECT_mavenCentralUsername: ${{ secrets.ORG_GRADLE_PROJECT_MAVENCENTRALUSERNAME }}
          ORG_GRADLE_PROJECT_mavenCentralPassword: ${{ secrets.ORG_GRADLE_PROJECT_MAVENCENTRALPASSWORD }}
          ORG_GRADLE_PROJECT_signingInMemoryKey: ${{ secrets.ORG_GRADLE_PROJECT_SIGNINGINMEMORYKEY }}
          ORG_GRADLE_PROJECT_signingInMemoryKeyPassword: ${{ secrets.ORG_GRADLE_PROJECT_SIGNINGINMEMORYKEYPASSWORD }}
```

- [ ] **Step 3: Write the CI workflow (push/PR/manual — build and test, never publishes)**

`.github/workflows/torch-native-ci.yml`:

```yaml
name: torch-native CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  workflow_dispatch:
    inputs:
      libtorchVersion:
        description: "libtorch CPU version to build against"
        required: true
        default: "2.12.0"

jobs:
  build-and-test:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout
        uses: actions/checkout@v7
        with:
          submodules: recursive

      # inputs.libtorchVersion is only populated on a workflow_dispatch trigger; push/PR fall
      # through to the same default build.gradle.kts itself uses.
      - name: Resolve libtorch version
        id: version
        run: |
          if [ -n "${{ inputs.libtorchVersion }}" ]; then
            echo "libtorchVersion=${{ inputs.libtorchVersion }}" >> "$GITHUB_OUTPUT"
          else
            echo "libtorchVersion=2.12.0" >> "$GITHUB_OUTPUT"
          fi

      - name: Set up JDK 17
        uses: actions/setup-java@v5.6.0
        with:
          java-version: "17"
          distribution: "zulu"

      - name: Setup Gradle
        uses: gradle/actions/setup-gradle@v6

      - name: Fetch, extract, and patch (host-side prep for the native build)
        run: >-
          ./gradlew :torch-native:extractLibtorchZip :torch-native:patchDjlBuildScript
          -PlibtorchVersion=${{ steps.version.outputs.libtorchVersion }}

      - name: Resolve the pinned builder image
        run: echo "TORCH_NATIVE_BUILDER_IMAGE=$(cat .torch-native-builder-image)" >> "$GITHUB_ENV"

      - name: Build libdjl_torch.so inside the pinned builder image
        run: |
          docker run --rm \
            --user "$(id -u):$(id -g)" \
            -v ${{ github.workspace }}:/workspace \
            -w /workspace/torch-native/djl-src/engines/pytorch/pytorch-native \
            "${TORCH_NATIVE_BUILDER_IMAGE}" \
            /bin/bash -c '
              export JAVA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")"
              bash build.sh ${{ steps.version.outputs.libtorchVersion }} cpu cxx11 x86_64
            '

      # No publish step at all, not even a disabled one — there is no path from any trigger
      # of this workflow (push, PR, or manual dispatch) to Central.
      - name: Build, test, and package
        run: >-
          ./gradlew :torch-native:build
          -x :torch-native:buildNativeLib -x :torch-native:extractLibtorchZip
          -x :torch-native:fetchLibtorchZip -x :torch-native:patchDjlBuildScript
          -PlibtorchVersion=${{ steps.version.outputs.libtorchVersion }}
```

- [ ] **Step 4: Verify both workflow YAML files are well-formed**

Run: `python3 -c "import yaml; yaml.safe_load(open('.github/workflows/torch-native-release.yml')); yaml.safe_load(open('.github/workflows/torch-native-ci.yml'))"`
Expected: no output, exit code 0 (a YAML parse error would raise and print a traceback).

- [ ] **Step 5: Commit**

```bash
git add .github/workflows/torch-native-release.yml .github/workflows/torch-native-ci.yml .torch-native-builder-image
git commit -m "Add tag-only release workflow and a push/PR/manual CI workflow for torch-native"
```

- [ ] **Step 6: Flag the outstanding image dependency**

No file changes — tell the user that `.torch-native-builder-image` currently holds a placeholder digest and both workflows will fail at the `docker run` step until `torch-native-builder` is actually published in `base-docker-images` and the real digest is filled in. The org-level Maven Central secrets already exist (confirmed via `djl-iree-engine`), so nothing else is outstanding for that part.

- [ ] **Step 7: Flag the outstanding branch-protection setup**

No file changes — this is a GitHub repo-settings action, not something committable, so it's a manual step for the user: add `torch-native-ci`'s `build-and-test` job as a required status check on `main` (Settings → Branches → branch protection rule), so a PR without a green CI run can't be merged. Without this, `torch-native-ci.yml` running on every PR is only informative, not actually gating — the concern that motivated adding it in the first place.
