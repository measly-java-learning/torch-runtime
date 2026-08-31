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
