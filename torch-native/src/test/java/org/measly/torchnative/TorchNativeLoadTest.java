package org.measly.torchnative;

import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.djl.engine.Engine;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

class TorchNativeLoadTest {

    @Test
    void engineLoadsFromPackagedTorchNativeJar() {
        // Read from build.gradle.kts (systemProperty on the test task), not hardcoded — a
        // -PlibtorchVersion= bump would otherwise silently desync from this test's
        // expectations until someone remembered to edit it too.
        String libtorchVersion = System.getProperty("torchNative.libtorchVersion");
        String djlVersion = System.getProperty("torchNative.djlVersion");

        // Public SPI entry point — PtEngine.newInstance() itself is package-private.
        // pytorch-engine registers PtEngineProvider via META-INF/services, so this
        // resolves to PtEngine without any direct dependency on its internal package.
        Engine engine = Engine.getEngine("PyTorch");

        assertTrue(engine.getVersion().startsWith(libtorchVersion));

        Path cacheDir = Path.of(System.getProperty("user.home"), ".djl.ai", "pytorch");
        Path installedDir = cacheDir.resolve(libtorchVersion + "-cpu-linux-x86_64");
        assertTrue(
                Files.exists(installedDir.resolve("libtorch.so")),
                "expected libtorch.so extracted into " + installedDir);
        assertTrue(
                Files.exists(installedDir.resolve(djlVersion + "-libdjl_torch.so")),
                "expected " + djlVersion + "-libdjl_torch.so extracted into " + installedDir);
    }
}
