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
