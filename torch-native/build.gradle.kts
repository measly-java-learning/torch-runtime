import java.net.URI
import java.io.ByteArrayOutputStream

plugins {
    `java-library`
    alias(libs.plugins.maven.publish)
}

group = "org.measly"
val libtorchVersion: String = (project.findProperty("libtorchVersion") as String?) ?: "2.12.0"
val djlVersion = "0.36.0"
val nativeClassifier = "linux-x86_64"
version = "$libtorchVersion-$djlVersion"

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
    outputs.dir(pytorchNativeDir.dir("build"))
    outputs.dir(pytorchNativeDir.dir("libtorch"))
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
        val libraries = libDir.listFiles()!!.map { it.name }.sorted().joinToString(",")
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
    outputs.file(outputFile)
    inputs.property("libtorchVersion", version)
    doLast {
        // Record the actual glibc of the machine that ran buildNativeLib, not an assumed
        // value — this is 2.28 for the CI container (Task 8) but will reflect whatever a
        // local dev build's own workstation has, since local builds are never published.
        val lddOutput = ByteArrayOutputStream()
        val lddProc = ProcessBuilder("ldd", "--version").start()
        lddProc.inputStream.use { it.copyTo(lddOutput) }
        lddProc.waitFor()
        val glibcFloor =
            Regex("""(\d+\.\d+)""").find(lddOutput.toString().lines().first())?.value
                ?: throw GradleException("Could not parse glibc version from: $lddOutput")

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
