# ai-embedding-server-java

Small Spring Boot server that exposes a simple embedding API using a local ONNX embedding model.

Endpoint
- POST /v1/embeddings
- Request JSON: `{ "input": "Your text to embed" }`

Quick curl example

```bash
curl -s -X POST "http://localhost:3000/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{"input":"The quick brown fox jumps over the lazy dog"}' | jq .
```

Sample response (abridged)

```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "embedding": [0.0123, -0.0045, ...],
      "index": 0
    }
  ],
  "model": "qwen3-embedding-0.6b",
  "usage": { "prompt_tokens": 43, "total_tokens": 0 }
}
```

Notes
- The service expects a single `input` string and returns one or more chunk embeddings.

Environment variables
- `EMB_MODEL_NAME`: Optional. Model base name used to locate model files in the `models/` directory. Defaults to `qwen3-embedding-0.6b`. The application will load `models/tokenizer_<EMB_MODEL_NAME>.json` and `models/<EMB_MODEL_NAME>.onnx`.
- `SERVER_PORT` (optional): Spring Boot will pick up `server.port` from `src/main/resources/application.yml` (default in this project: `3000`). You can also override the port via the environment variable `SERVER_PORT` or standard Spring Boot configuration mechanisms.
