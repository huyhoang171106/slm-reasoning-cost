"""Performance metrics for a complete multi-chunk test run."""
from statistics import median


def performance(records, chunk_walls):
    """Median item latency and aggregate generated-token throughput.

    Chunk walls are the maximum wall time across shards in each chunk.
    Probe tokens count toward generated-token throughput.
    """
    if not records or not chunk_walls or any(w <= 0 for w in chunk_walls):
        raise ValueError("records and positive chunk wall times are required")
    tokens = sum(r["gen_tokens"] + r["probe_tokens"] for r in records)
    return median(r["latency_s"] for r in records), tokens / sum(chunk_walls)
