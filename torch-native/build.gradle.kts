import java.net.URI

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

val libtorchVersion: String = (project.findProperty("libtorchVersion") as String?) ?: "2.12.0"
val djlVersion = "0.36.0"
val nativeClassifier = "linux-x86_64"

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

val patchDjlBuildScript by tasks.registering {
    val buildScript = pytorchNativeDir.dir("build.sh").asFile
    doLast {
        val original = buildScript.readText()
        val patched = original.replace("""=~ ^(2.1.*)$""", """=~ ^2\.1\.""")
        if (patched != original) {
            buildScript.writeText(patched)
            logger.lifecycle("Patched build.sh PT_VERSION regex for libtorch 2.1x prefix-match bug")
        } else {
            logger.lifecycle("build.sh PT_VERSION regex already patched")
        }
    }
}

val buildNativeLib by tasks.registering(Exec::class) {
    dependsOn(extractLibtorchZip)
    dependsOn(patchDjlBuildScript)
    workingDir = pytorchNativeDir.asFile
    commandLine("bash", "build.sh", libtorchVersion, "cpu", "cxx11", "x86_64")
    outputs.dir(pytorchNativeDir.dir("build"))
    outputs.dir(pytorchNativeDir.dir("libtorch"))
}

java {
    toolchain {
        languageVersion = JavaLanguageVersion.of(17)
    }
}
