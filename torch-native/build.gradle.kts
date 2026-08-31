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
