import java.net.URI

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
// under a coordinate it already has a (possibly failed/partial) deployment record for.
val releaseAttempt: String = (project.findProperty("releaseAttempt") as String?) ?: "1"
version = "$libtorchVersion-$djlVersion-$releaseAttempt"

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

// Expected-version assertions in tests read these instead of hardcoding "2.12.0"/"0.36.0" —
// a -PlibtorchVersion= bump then flows through automatically instead of also requiring a
// separate edit to the test source.
tasks.test {
    systemProperty("torchNative.libtorchVersion", libtorchVersion)
    systemProperty("torchNative.djlVersion", djlVersion)
}

val djlSrcDir = layout.projectDirectory.dir("djl-src")
val pytorchNativeDir = djlSrcDir.dir("engines/pytorch/pytorch-native")

// Persistent cache, outside build/ so it survives `./gradlew clean` and fresh checkouts.
val libtorchZipCacheDir = File(gradle.gradleUserHomeDir, "caches/torch-native/libtorch-zips")
val libtorchZipFileName = "libtorch-cxx11-abi-shared-with-deps-$libtorchVersion-cpu.zip"

val fetchLibtorchZip by tasks.registering {
    // Local copies: task actions must not capture script-scope references
    // (unsupported by the configuration cache).
    val cachedZip = File(libtorchZipCacheDir, libtorchZipFileName)
    val overridePath = project.findProperty("libtorchZipPath") as String?
    val version = libtorchVersion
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
                "https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-" +
                    "$version%2Bcpu.zip"
            logger.lifecycle("Downloading $url to $cachedZip")
            URI(url).toURL().openStream().use { input ->
                cachedZip.outputStream().use { output -> input.copyTo(output) }
            }
        }
    }
}

val extractLibtorchZip by tasks.registering(Copy::class) {
    dependsOn(fetchLibtorchZip)
    val libtorchDir = pytorchNativeDir.dir("libtorch").asFile
    val versionMarker = File(libtorchDir, ".torch-native-version")
    val version = libtorchVersion
    from(zipTree(File(libtorchZipCacheDir, libtorchZipFileName)))
    into(pytorchNativeDir)
    outputs.dir(libtorchDir)
    onlyIf {
        !libtorchDir.exists() || !versionMarker.exists() || versionMarker.readText() != version
    }
    doFirst {
        // version mismatch (or dir missing): wipe so no stale libs survive the re-extract
        if (libtorchDir.exists()) {
            libtorchDir.deleteRecursively()
        }
    }
    doLast {
        versionMarker.parentFile.mkdirs()
        versionMarker.writeText(version)
    }
}

val patchDjlBuildScript by tasks.registering(Exec::class) {
    // Applied via `git apply` against a checked-in patch file (torch-native/patches/), not a
    // hand-rolled string replace: this fails loudly if DJL's build.sh changes in a way that
    // no longer matches the patch context, instead of silently doing nothing. Idempotent —
    // `--reverse --check` detects an already-patched tree and skips re-applying.
    // Working dir must be the submodule root: the patch's paths (engines/pytorch/...) are
    // relative to djl-src/, not pytorchNativeDir (which already IS engines/pytorch/pytorch-native).
    workingDir = djlSrcDir.asFile
    val patchFile = layout.projectDirectory.file("patches/0001-fix-pt-version-regex-for-2.1x-prefix-match.patch")
    commandLine(
        "bash", "-c",
        """
        set -euo pipefail
        if git apply --reverse --check "$1"; then
            echo "build.sh PT_VERSION regex already patched"
        elif git apply --check "$1"; then
            git apply "$1"
            echo "Patched build.sh PT_VERSION regex for libtorch 2.1x prefix-match bug"
        else
            echo "ERROR: $1 does not apply to build.sh — DJL's build.sh may have changed upstream" >&2
            exit 1
        fi
        """.trimIndent(),
        "--",
        patchFile.asFile.absolutePath,
    )
}

val buildNativeLib by tasks.registering(Exec::class) {
    dependsOn(extractLibtorchZip)
    dependsOn(patchDjlBuildScript)
    workingDir = pytorchNativeDir.asFile
    commandLine("bash", "build.sh", libtorchVersion, "cpu", "cxx11", "x86_64")
    // libtorch/ is extractLibtorchZip's output, read (not written) here — build.sh only
    // populates it itself when absent, which never happens in this flow since
    // extractLibtorchZip already guarantees it exists. Declaring it as an output here too
    // (rather than an input) previously created overlapping-output ownership between the
    // two tasks, which disables Gradle's up-to-date/cache correctness for both.
    inputs.dir(pytorchNativeDir.dir("libtorch"))
    outputs.dir(pytorchNativeDir.dir("build"))
}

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
    val outputFile = nativeDistDir.get().file("native/lib/pytorch.properties").asFile
    val libDir = nativeDistDir.get().dir(nativeLibTargetPath).asFile
    val version = libtorchVersion
    val classifier = nativeClassifier
    outputs.file(outputFile)
    inputs.property("libtorchVersion", version)
    inputs.dir(libDir)
    doLast {
        val libFiles = libDir.listFiles()
        if (libFiles == null || libFiles.isEmpty()) {
            throw GradleException(
                "No native libraries found in $libDir — collectNativeLibs' include() globs " +
                    "(libc10.*, libgomp*, libtorch_cpu.*, libtorch.*) matched nothing. Check " +
                    "whether this libtorch version renamed its shared libraries."
            )
        }
        val libraries = libFiles.map { it.name }.sorted().joinToString(",")
        outputFile.parentFile.mkdirs()
        outputFile.writeText(
            "version=$version\nflavor=cpu\nclassifier=$classifier\nlibraries=$libraries\n"
        )
    }
}

val generateTorchNativeMetadata by tasks.registering {
    dependsOn(collectNativeLibs)
    val outputFile = nativeDistDir.get().file("torch-native-metadata.properties").asFile
    val version = libtorchVersion
    val djlRef = djlVersion
    val classifier = nativeClassifier
    // Declared via providers.exec (not computed inside doLast) so the host's glibc version is
    // a real, tracked task @Input — this is what the recorded value actually depends on, not
    // libtorchVersion alone. Without this, a shared/remote Gradle build cache could replay a
    // glibcFloor computed on one host's glibc onto a build that ran on a different one, since
    // the cache key wouldn't have known the value could differ.
    val glibcVersionOutput = providers.exec {
        commandLine("ldd", "--version")
    }.standardOutput.asText
    outputs.file(outputFile)
    inputs.property("libtorchVersion", version)
    inputs.property("hostGlibcVersion", glibcVersionOutput)
    doLast {
        val glibcFloor =
            Regex("""(\d+\.\d+)""").find(glibcVersionOutput.get().lines().first())?.value
                ?: throw GradleException("Could not parse glibc version from: ${glibcVersionOutput.get()}")

        outputFile.parentFile.mkdirs()
        outputFile.writeText(
            "libtorchVersion=$version\n" +
                "djlEngineGitRef=v$djlRef\n" +
                "cxx11Abi=true\n" +
                "classifier=$classifier\n" +
                "glibcFloor=$glibcFloor\n"
        )
    }
}

java {
    toolchain {
        languageVersion = JavaLanguageVersion.of(17)
    }
}


tasks.named<ProcessResources>("processResources") {
    dependsOn(generatePytorchProperties, generateTorchNativeMetadata)
    from(nativeDistDir)
}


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
