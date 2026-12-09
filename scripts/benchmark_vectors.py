
"""Day 15: Vector search latency and memory benchmark."""

import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.services.vector_store import InMemoryVectorStore


DATASET_SIZES = (5000, 10000)
VECTOR_DIM = 384
NUM_QUERIES = 500
WARMUP_QUERIES = 20
TOP_K = 5
RANDOM_SEED = 42

AVG_LATENCY_LIMIT_MS = 30.0
SCALE_LATENCY_TARGET_MS = 50.0

MIB = 1024 ** 2


def get_hardware_info():
    """Collect hardware and software specifications."""

    cpu = platform.processor() or platform.machine()

    if platform.system() == "Darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
        ).strip()

        ram_bytes = int(
            subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True,
            ).strip()
        )
    else:
        ram_bytes = (
            os.sysconf("SC_PAGE_SIZE")
            * os.sysconf("SC_PHYS_PAGES")
        )

    return {
        "CPU": cpu,
        "Logical CPU cores": os.cpu_count(),
        "RAM": f"{ram_bytes / (1024 ** 3):.2f} GiB",
        "Architecture": platform.machine(),
        "Operating system": platform.platform(),
        "Python": platform.python_version(),
        "NumPy": np.__version__,
    }


def peak_rss_mib():
    """Return process lifetime peak resident memory in MiB."""

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    if platform.system() == "Darwin":
        return rss / MIB

    return rss / 1024


def benchmark(num_vectors):
    """Benchmark the existing in-memory vector engine."""

    rng = np.random.default_rng(RANDOM_SEED)

    store = InMemoryVectorStore(dim=VECTOR_DIM)

    print(f"\nBenchmarking {num_vectors:,} vectors...")

    # Generate and insert synthetic document embeddings.
    start = time.perf_counter()

    for index in range(num_vectors):
        embedding = rng.standard_normal(VECTOR_DIM)

        store.add_document(
            doc_id=f"doc_{index}",
            text=f"Synthetic document {index}",
            embedding=embedding,
            metadata={"source": "benchmark"},
        )

    ingestion_ms = (time.perf_counter() - start) * 1000

    assert len(store) == num_vectors

    # Generate queries before timing search.
    queries = rng.standard_normal(
        (NUM_QUERIES, VECTOR_DIM)
    )

    warmup_queries = rng.standard_normal(
        (WARMUP_QUERIES, VECTOR_DIM)
    )

    # Measure cold search, including lazy matrix creation.
    start = time.perf_counter()

    store.similarity_search(
        warmup_queries[0],
        top_k=TOP_K,
        min_score=None,
    )

    cold_latency_ms = (time.perf_counter() - start) * 1000

    # Warm-up searches are excluded from latency statistics.
    for query in warmup_queries[1:]:
        store.similarity_search(
            query,
            top_k=TOP_K,
            min_score=None,
        )

    latencies = []

    # Measure individual search requests.
    for query in queries:
        start = time.perf_counter()

        results = store.similarity_search(
            query,
            top_k=TOP_K,
            min_score=None,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000

        latencies.append(elapsed_ms)

        # Validate retrieval outside the timed region.
        assert len(results) == TOP_K

        assert all(
            results[i].score >= results[i + 1].score
            for i in range(len(results) - 1)
        )

    values = np.asarray(latencies)

    # The current implementation retains both normalized
    # row arrays and a cached contiguous matrix.
    row_bytes = sum(row.nbytes for row in store._rows)
    matrix_bytes = store.matrix.nbytes

    metrics = {
        "vectors": num_vectors,
        "queries": NUM_QUERIES,
        "ingestion_ms": ingestion_ms,
        "cold_ms": cold_latency_ms,
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "std_ms": float(np.std(values)),
        "qps": NUM_QUERIES / (values.sum() / 1000),
        "matrix_mib": matrix_bytes / MIB,
        "vector_buffers_mib": (
            row_bytes + matrix_bytes
        ) / MIB,
        "peak_rss_mib": peak_rss_mib(),
    }

    metrics["passed"] = (
        metrics["mean_ms"] < AVG_LATENCY_LIMIT_MS
    )

    metrics["scale_target_met"] = (
        metrics["max_ms"] < SCALE_LATENCY_TARGET_MS
    )

    print_results(metrics)

    return metrics


def print_results(metrics):
    """Display benchmark results in the terminal."""

    print("-" * 48)

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name:24}: {value:.4f}")
        else:
            print(f"{name:24}: {value}")

    status = "PASS" if metrics["passed"] else "FAIL"

    print(f"Average latency validation: {status}")
    print("-" * 48)


def write_audit_report(hardware, results):
    """Generate the performance audit from measured results."""

    lines = [
        "# Vector Engine Performance Audit",
        "",
        "## 1. Objective",
        "",
        "Evaluate vector search latency, tail latency, "
        "memory footprint and scalability.",
        "",
        f"Benchmark date: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## 2. Hardware and Software",
        "",
    ]

    for key, value in hardware.items():
        lines.append(f"- **{key}:** {value}")

    lines.extend([
        "",
        "## 3. Benchmark Configuration",
        "",
        f"- Vector dimensions: {VECTOR_DIM}",
        f"- Queries per dataset: {NUM_QUERIES}",
        f"- Warm-up queries: {WARMUP_QUERIES}",
        f"- Top-K: {TOP_K}",
        f"- Random seed: {RANDOM_SEED}",
        "- Similarity metric: Cosine similarity",
        "- Backend: NumPy InMemoryVectorStore",
        "- Timing: time.perf_counter()",
        "- Threshold filtering: Disabled to exercise top-K ranking",
        "- Execution: Sequential, warmed-up searches",
        "",
        "## 4. Latency Results",
        "",
        "| Metric | 5,000 vectors | 10,000 vectors |",
        "|---|---:|---:|",
    ])

    metric_names = {
        "ingestion_ms": "Ingestion time (ms)",
        "cold_ms": "Cold search (ms)",
        "mean_ms": "Mean (ms)",
        "p50_ms": "P50 (ms)",
        "p95_ms": "P95 (ms)",
        "p99_ms": "P99 (ms)",
        "min_ms": "Minimum (ms)",
        "max_ms": "Maximum (ms)",
        "std_ms": "Standard deviation (ms)",
        "qps": "Search throughput (QPS)",
        "matrix_mib": "Cached matrix (MiB)",
        "vector_buffers_mib": "Vector buffers (MiB)",
        "peak_rss_mib": "Process peak RSS (MiB)",
    }

    for key, label in metric_names.items():
        lines.append(
            f"| {label} | {results[0][key]:.4f} "
            f"| {results[1][key]:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Acceptance Criteria",
        "",
        "| Dataset | Mean < 30 ms | All measured warm queries < 50 ms |",
        "|---|---|---|",
    ])

    for result in results:
        status = "PASS" if result["passed"] else "FAIL"
        scale = (
            "PASS" if result["scale_target_met"] else "FAIL"
        )

        lines.append(
            f"| {result['vectors']:,} | {status} | {scale} |"
        )

    latency_ratio = (
        results[1]["mean_ms"] / results[0]["mean_ms"]
    )

    lines.extend([
        "",
        "## 6. Scalability Analysis",
        "",
        f"- Mean latency ratio (10K / 5K): {latency_ratio:.2f}x",
        "- Exact cosine search scans the stored vector matrix.",
        "- Vector storage grows linearly with dataset size.",
        "- Cached matrices reduce repeated preparation costs.",
        "- Partial top-K selection avoids a full ranking sort.",
        "",
        "## 7. Limitations",
        "",
        "- Synthetic embeddings are not a semantic quality test.",
        "- Embedding generation and network latency are excluded.",
        "- Concurrent requests and ChromaDB are not benchmarked.",
        "- Vector buffers exclude metadata and Python object overhead.",
        "- Peak RSS includes the whole process and is cumulative.",
        "- Results are specific to the tested hardware.",
        "",
        "## 8. Reproduction",
        "",
        "```bash",
        "python scripts/benchmark_vectors.py",
        "```",
        "",
        "## 9. Conclusion",
        "",
    ])

    passed = all(result["passed"] for result in results)

    lines.append(
        "The average latency acceptance criteria passed."
        if passed
        else "The average latency acceptance criteria failed."
    )

    lines.append(
        "All measured warm queries at 10,000 vectors "
        "completed within 50 ms."
        if results[1]["scale_target_met"]
        else "At least one measured warm query at 10,000 "
        "vectors exceeded or reached 50 ms."
    )

    report_path = ROOT_DIR / "VECTOR_PERF_AUDIT.md"

    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(f"\nAudit report generated: {report_path}")


def main():
    print("=" * 48)
    print("DAY 15 - VECTOR ENGINE BENCHMARK")
    print("=" * 48)

    hardware = get_hardware_info()

    for key, value in hardware.items():
        print(f"{key}: {value}")

    results = [
        benchmark(size)
        for size in DATASET_SIZES
    ]

    write_audit_report(hardware, results)

    for result in results:
        assert result["passed"], (
            f"Average latency exceeded the required limit "
            f"for {result['vectors']} vectors: "
            f"{result['mean_ms']:.4f} ms"
        )

    print("\nAll required latency benchmarks PASSED.")

    if not results[1]["scale_target_met"]:
        print("WARNING: 10K scalability target was not met.")


if __name__ == "__main__":
    main()
