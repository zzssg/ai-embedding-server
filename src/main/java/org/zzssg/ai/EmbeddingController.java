package org.zzssg.ai;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.web.bind.annotation.*;

import java.util.*;


@RestController
@RequestMapping("/v1")
public class EmbeddingController {

    private static final Logger log =
            LoggerFactory.getLogger(EmbeddingController.class);
    private final EmbeddingService service;

    public EmbeddingController(EmbeddingService service) {
        this.service = service;
    }

    @PostMapping("/embeddings")
    public Map<String, Object> embed(@RequestBody Map<String, Object> body) throws Exception {

        String input = (String) body.get("input");
        if (input == null || input.isEmpty()) {
            throw new RuntimeException("Missing input");
        }

        List<Map<String, long[]>> chunks =
                service.tokenizeLongText(input);

        List<Map<String, Object>> data = new ArrayList<>();
        int index = 0;

        final long startTimestamp = System.currentTimeMillis();
        for (Map<String, long[]> chunk : chunks) {

            float[] embedding =
                    service.embedChunk(
                            chunk.get("input_ids"),
                            chunk.get("attention_mask")
                    );

            Map<String, Object> item = new HashMap<>();
            item.put("object", "embedding");
            item.put("embedding", embedding);
            item.put("index", index++);

            data.add(item);
        }

        final long latency = System.currentTimeMillis() - startTimestamp;
        log.info("Embedding latency {}ms. Input size {}, Chunks {}", latency, input.length(), chunks.size());

        Map<String, Object> response = new HashMap<>();
        response.put("object", "list");
        response.put("data", data);
        response.put("model", System.getenv()
                .getOrDefault("EMB_MODEL_NAME", "qwen3-embedding-0.6b"));

        Map<String, Object> usage = new HashMap<>();
        usage.put("prompt_tokens", input.length());
        usage.put("total_tokens", 0);

        response.put("usage", usage);

        return response;
    }
}