
import threading
import time
from pathlib import Path

import psutil

from geneweaver.dashboard.processor import process_fasta_alignment


FASTA_PATH = Path("data/memory_test_100mb.fasta")
GUIDE = "ACGTACGTACGTACGTACGT"
CHUNK_SIZE = 250_000


def main():
    if not FASTA_PATH.exists():
        raise FileNotFoundError(FASTA_PATH)

    process = psutil.Process()
    peak_ram_mb = process.memory_info().rss / (1024 * 1024)
    stop_monitoring = threading.Event()

    def monitor_memory():
        nonlocal peak_ram_mb

        while not stop_monitoring.is_set():
            current_ram = process.memory_info().rss / (1024 * 1024)
            peak_ram_mb = max(peak_ram_mb, current_ram)
            time.sleep(0.05)

    monitor = threading.Thread(target=monitor_memory, daemon=True)
    monitor.start()

    try:
        print("GPU MEMORY MONITORING TEST")
        print("=" * 40)

        baseline_ram = process.memory_info().rss / (1024 * 1024)

        result = process_fasta_alignment(
            FASTA_PATH,
            GUIDE,
            engine="gpu",
            max_mismatches=3,
            pam_pattern="NGG",
            chunk_size=CHUNK_SIZE,
        )

    finally:
        stop_monitoring.set()
        monitor.join()

    final_ram = process.memory_info().rss / (1024 * 1024)

    print("\nRESULTS")
    print("=" * 40)
    print(f"Dataset: {FASTA_PATH.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"Bases processed: {result['bases_processed']:,}")
    print(f"Chunks processed: {result['chunks_processed']}")
    print(f"GPU alignment time: {result['elapsed_seconds']:.2f} seconds")
    print(f"Baseline RAM: {baseline_ram:.2f} MB")
    print(f"Peak RAM: {peak_ram_mb:.2f} MB")
    print(f"Final RAM: {final_ram:.2f} MB")
    print(f"Peak RAM increase: {peak_ram_mb - baseline_ram:.2f} MB")
    print(f"Off-target hits: {result['total_hits']}")
    print("Status: SUCCESS")


if __name__ == "__main__":
    main()
