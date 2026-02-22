package org.zzssg.ai;

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import ai.onnxruntime.*;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import jakarta.annotation.PostConstruct;
import java.nio.LongBuffer;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.*;

@Service
public class EmbeddingService {

    private static final int MAX_LENGTH = 256;
    private static final int OVERLAP = 64;

    private HuggingFaceTokenizer tokenizer;
    private OrtEnvironment env;
    private OrtSession session;
    private Set<String> modelInputs;

    private final String MODEL_NAME =
            System.getenv().getOrDefault("EMB_MODEL_NAME", "qwen3-embedding-0.6b");

    private final String MODELS_DIR = "models";

    private static final Logger log =
            LoggerFactory.getLogger(EmbeddingService.class);

    @PostConstruct
    public void init() throws Exception {

        // -----------------------------
        // Load tokenizer
        // -----------------------------
        Path path = Paths.get(MODELS_DIR,"tokenizer_" + MODEL_NAME + ".json");
        tokenizer = HuggingFaceTokenizer.newInstance(path);
        log.info("Tokenizer created using path: {}", path);

        // -----------------------------
        // Load ONNX model
        // -----------------------------
        env = OrtEnvironment.getEnvironment();

        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        opts.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.PARALLEL);

        final Path modelPath = Paths.get(MODELS_DIR, MODEL_NAME + ".onnx");
        session = env.createSession(
                modelPath.toString(),
                opts
        );
        log.info("Embedding model initialized by path: {}", modelPath);

        modelInputs = session.getInputNames();
        log.info("Model inputs: {}", modelInputs);
    }

    // -----------------------------
    // Tokenization with chunking
    // -----------------------------
    public List<Map<String, long[]>> tokenizeLongText(String text) {

        long[] ids = tokenizer.encode(text).getIds();

        List<Map<String, long[]>> chunks = new ArrayList<>();

        if (ids.length <= MAX_LENGTH - 2) {
            chunks.add(createChunk(ids, 0, ids.length));
            return chunks;
        }

        for (int start = 0; start < ids.length; start += (MAX_LENGTH - OVERLAP)) {
            int end = Math.min(start + MAX_LENGTH - 2, ids.length);
            chunks.add(createChunk(ids, start, end));
        }

        return chunks;
    }

    private Map<String, long[]> createChunk(long[] ids, int start, int end) {
        long[] inputIds = Arrays.copyOfRange(ids, start, end);
        long[] mask = new long[inputIds.length];
        Arrays.fill(mask, 1);

        Map<String, long[]> map = new HashMap<>();
        map.put("input_ids", inputIds);
        map.put("attention_mask", mask);
        return map;
    }

    // -----------------------------
    // Embedding
    // -----------------------------
    public float[] embedChunk(long[] inputIds, long[] attentionMask) throws Exception {

        int seqLength = inputIds.length;

        OnnxTensor inputTensor = OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(inputIds),
                new long[]{1, seqLength}
        );

        OnnxTensor maskTensor = OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(attentionMask),
                new long[]{1, seqLength}
        );

        Map<String, OnnxTensor> inputs = new HashMap<>();
        inputs.put("input_ids", inputTensor);
        inputs.put("attention_mask", maskTensor);

        if (modelInputs.contains("position_ids")) {
            long[] pos = new long[seqLength];
            for (int i = 0; i < seqLength; i++) pos[i] = i;

            inputs.put("position_ids",
                    OnnxTensor.createTensor(env, LongBuffer.wrap(pos),
                            new long[]{1, seqLength}));
        }

        if (modelInputs.contains("token_type_ids")) {
            long[] typeIds = new long[seqLength];
            inputs.put("token_type_ids",
                    OnnxTensor.createTensor(env, LongBuffer.wrap(typeIds),
                            new long[]{1, seqLength}));
        }

        try (OrtSession.Result result = session.run(inputs)) {

            Optional<OnnxValue> optionalHidden = result.get("last_hidden_state");

            if (optionalHidden.isEmpty()) {
                throw new RuntimeException("Model output 'last_hidden_state' not found");
            }

            OnnxTensor hiddenTensor = (OnnxTensor) optionalHidden.get();
            float[][][] hidden = (float[][][]) hiddenTensor.getValue();

            float[] pooled = meanPool(hidden[0], attentionMask);
            return l2Normalize(pooled);
        }
    }

    // -----------------------------
    // Mean Pool
    // -----------------------------
    private float[] meanPool(float[][] hidden, long[] mask) {

        int seqLen = hidden.length;
        int hiddenSize = hidden[0].length;

        float[] pooled = new float[hiddenSize];
        int valid = 0;

        for (int i = 0; i < seqLen; i++) {
            if (mask[i] == 0) continue;
            valid++;

            for (int j = 0; j < hiddenSize; j++) {
                pooled[j] += hidden[i][j];
            }
        }

        if (valid > 0) {
            for (int j = 0; j < hiddenSize; j++) {
                pooled[j] /= valid;
            }
        }

        return pooled;
    }

    // -----------------------------
    // L2 Normalize
    // -----------------------------
    private float[] l2Normalize(float[] vec) {

        double sum = 0;
        for (float v : vec) sum += v * v;

        double norm = Math.sqrt(sum);
        if (norm == 0) norm = 1;

        for (int i = 0; i < vec.length; i++) {
            vec[i] /= norm;
        }
        return vec;
    }
}