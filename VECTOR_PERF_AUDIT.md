# Vector Engine Performance Audit

## 1. Objective

Evaluate vector search latency, tail latency, memory footprint and scalability.

Benchmark date: 2026-12-09T19:08:54

## 2. Hardware and Software

- **CPU:** Apple M4
- **Logical CPU cores:** 10
- **RAM:** 16.00 GiB
- **Architecture:** arm64
- **Operating system:** macOS-27.2.1-arm64-arm-64bit-Mach-O
- **Python:** 3.14.7
- **NumPy:** 2.5.5

## 3. Benchmark Configuration

- Vector dimensions: 384
- Queries per dataset: 500
- Warm-up queries: 20
- Top-K: 5
- Random seed: 42
- Similarity metric: Cosine similarity
- Backend: NumPy InMemoryVectorStore
- Timing: time.perf_counter()
- Threshold filtering: Disabled to exercise top-K ranking
- Execution: Sequential, warmed-up searches

## 4. Latency Results

| Metric | 5,000 vectors | 10,000 vectors |
|---|---:|---:|
| Ingestion time (ms) | 52.0303 | 158.0272 |
| Cold search (ms) | 8.7420 | 17.8875 |
| Mean (ms) | 0.4559 | 1.5568 |
| P50 (ms) | 0.3564 | 1.3641 |
| P95 (ms) | 0.8742 | 2.5100 |
| P99 (ms) | 1.0436 | 5.2499 |
| Minimum (ms) | 0.2186 | 0.9463 |
| Maximum (ms) | 1.9884 | 8.3808 |
| Standard deviation (ms) | 0.2134 | 0.7910 |
| Search throughput (QPS) | 2193.5269 | 642.3346 |
| Cached matrix (MiB) | 14.6484 | 29.2969 |
| Vector buffers (MiB) | 29.2969 | 58.5938 |
| Process peak RSS (MiB) | 71.0938 | 119.9844 |

## 5. Acceptance Criteria

| Dataset | Mean < 30 ms | All measured warm queries < 50 ms |
|---|---|---|
| 5,000 | PASS | PASS |
| 10,000 | PASS | PASS |

## 6. Scalability Analysis

- Mean latency ratio (10K / 5K): 3.41x
- Exact cosine search scans the stored vector matrix.
- Vector storage grows linearly with dataset size.
- Cached matrices reduce repeated preparation costs.
- Partial top-K selection avoids a full ranking sort.

## 7. Limitations

- Synthetic embeddings are not a semantic quality test.
- Embedding generation and network latency are excluded.
- Concurrent requests and ChromaDB are not benchmarked.
- Vector buffers exclude metadata and Python object overhead.
- Peak RSS includes the whole process and is cumulative.
- Results are specific to the tested hardware.

## 8. Reproduction

```bash
python scripts/benchmark_vectors.py
```

## 9. Conclusion

The average latency acceptance criteria passed.
All measured warm queries at 10,000 vectors completed within 50 ms.
