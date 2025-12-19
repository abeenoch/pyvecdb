import numpy as np
import time
import sys
import os
from typing import List, Tuple, Dict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indices.flat import FlatIndex
from indices.hnsw import HNSWIndex


def calculate_recall(
    true_results: List[Tuple[str, float]],
    test_results: List[Tuple[str, float]],
    k: int
) -> float:
    """Calculate recall@k between true and test results."""
    true_ids = set([id for id, _ in true_results[:k]])
    test_ids = set([id for id, _ in test_results[:k]])
    
    overlap = len(true_ids & test_ids)
    recall = overlap / k if k > 0 else 0.0
    
    return recall


class Benchmark:
    """Run comprehensive benchmarks on vector indices."""
    
    def __init__(self, dimension: int = 128, metric: str = "cosine"):
        self.dimension = dimension
        self.metric = metric
        self.results = {}
    
    def generate_data(self, n_vectors: int, n_queries: int) -> Tuple[np.ndarray, np.ndarray]:
        """Generate random test data with consistent normalization."""
        print(f"Generating {n_vectors} database vectors and {n_queries} queries...")
        
        np.random.seed(42)
        database = np.random.randn(n_vectors, self.dimension).astype(np.float32)
        queries = np.random.randn(n_queries, self.dimension).astype(np.float32)
        
        # CRITICAL: Normalize for cosine similarity to ensure proper comparison
        if self.metric == "cosine":
            # Normalize database vectors
            db_norms = np.linalg.norm(database, axis=1, keepdims=True)
            database = database / np.where(db_norms > 0, db_norms, 1)
            
            # Normalize query vectors
            q_norms = np.linalg.norm(queries, axis=1, keepdims=True)
            queries = queries / np.where(q_norms > 0, q_norms, 1)
        
        return database, queries
    
    def build_flat_index(self, vectors: np.ndarray) -> FlatIndex:
        """Build a flat index with given vectors."""
        print("\nBuilding Flat Index...")
        start = time.time()
        
        index = FlatIndex(dimension=self.dimension, metric=self.metric)
        for i, vec in enumerate(vectors):
            index.insert(id=f"vec_{i}", vector=vec)
        
        build_time = time.time() - start
        print(f"  Built in {build_time:.2f} seconds")
        print(f"  {index}")
        
        return index
    
    def build_hnsw_index(
        self,
        vectors: np.ndarray,
        M: int = 16,
        ef_construction: int = 200
    ) -> HNSWIndex:
        """Build an HNSW index with given vectors."""
        print(f"\nBuilding HNSW Index (M={M}, ef_construction={ef_construction})...")
        start = time.time()
        
        index = HNSWIndex(
            dimension=self.dimension,
            metric=self.metric,
            M=M,
            ef_construction=ef_construction,
            ef_search=50  # Default ef_search
        )
        
        for i, vec in enumerate(vectors):
            index.insert(id=f"vec_{i}", vector=vec)
            
            if (i + 1) % 1000 == 0:
                elapsed = time.time() - start
                rate = (i + 1) / elapsed
                print(f"  Inserted {i + 1}/{len(vectors)} - {rate:.1f} inserts/sec")
        
        build_time = time.time() - start
        print(f"  Built in {build_time:.2f} seconds")
        print(f"  Build rate: {len(vectors)/build_time:.1f} inserts/sec")
        print(f"  {index}")
        
        return index
    
    def benchmark_search(
        self,
        index,
        queries: np.ndarray,
        k: int = 10,
        ef_search: int = None
    ) -> Tuple[List[List[Tuple]], float, float]:
        """Benchmark search performance."""
        print(f"\nBenchmarking search with {len(queries)} queries...")
        
        all_results = []
        start = time.time()
        
        for query in queries:
            if hasattr(index, 'search') and ef_search is not None:
                # HNSW with custom ef
                results = index.search(query, k=k, ef=ef_search)
            else:
                results = index.search(query, k=k)
            all_results.append(results)
        
        elapsed = time.time() - start
        qps = len(queries) / elapsed
        avg_latency_ms = (elapsed / len(queries)) * 1000
        
        print(f"  QPS: {qps:.2f}")
        print(f"  Avg Latency: {avg_latency_ms:.2f} ms")
        
        return all_results, qps, avg_latency_ms
    
    def calculate_recall_stats(
        self,
        true_results: List[List[Tuple]],
        test_results: List[List[Tuple]],
        k_values: List[int] = [1, 5, 10, 50, 100]
    ) -> Dict[int, float]:
        """Calculate recall@k for multiple k values."""
        print("\nCalculating recall statistics...")
        
        recall_stats = {}
        
        for k in k_values:
            recalls = []
            for true, test in zip(true_results, test_results):
                recall = calculate_recall(true, test, k)
                recalls.append(recall)
            
            avg_recall = np.mean(recalls)
            recall_stats[k] = avg_recall
            print(f"  Recall@{k}: {avg_recall:.4f} ({avg_recall*100:.2f}%)")
        
        return recall_stats
    
    def run_comparison(
        self,
        n_vectors: int = 10000,
        n_queries: int = 100,
        M: int = 16,
        ef_construction: int = 200,
        ef_search_values: List[int] = [50, 100, 200, 300]
    ):
        """Run full comparison between Flat and HNSW."""
        print("FLAT INDEX vs HNSW COMPARISON")
        
        # Generate data (with proper normalization)
        database, queries = self.generate_data(n_vectors, n_queries)
        
        # Build indices
        flat_index = self.build_flat_index(database)
        hnsw_index = self.build_hnsw_index(database, M, ef_construction)
        
        # Benchmark Flat Index 
        print("FLAT INDEX (GROUND TRUTH)")
        flat_results, flat_qps, flat_latency = self.benchmark_search(
            flat_index, queries, k=100
        )
        
        # Store flat results
        self.results['flat'] = {
            'qps': flat_qps,
            'latency_ms': flat_latency,
            'results': flat_results
        }
        
        # Benchmark HNSW with different ef_search values
        print("HNSW INDEX")
        
        
        for ef_search in ef_search_values:
            print(f"\n--- Testing with ef_search={ef_search} ---")
            
            hnsw_results, hnsw_qps, hnsw_latency = self.benchmark_search(
                hnsw_index, queries, k=100, ef_search=ef_search
            )
            
            # Calculate recall
            recall_stats = self.calculate_recall_stats(
                flat_results,
                hnsw_results,
                k_values=[1, 5, 10, 50, 100]
            )
            
            # Calculate speedup
            speedup = hnsw_qps / flat_qps
            
            print(f"\n  Speedup: {speedup:.2f}x")
            
            # Store results
            self.results[f'hnsw_ef{ef_search}'] = {
                'qps': hnsw_qps,
                'latency_ms': hnsw_latency,
                'recall': recall_stats,
                'speedup': speedup,
                'ef_search': ef_search
            }
        
        # Print summary
        self.print_summary()
    
    def print_summary(self):
        """Print a summary table of all results."""
        print("SUMMARY")
        
        
        print("\n{:<20} {:>10} {:>12} {:>12} {:>10}".format(
            "Configuration", "QPS", "Latency(ms)", "Recall@10", "Speedup"
        ))
        
        
        # Flat index
        flat = self.results['flat']
        print("{:<20} {:>10.2f} {:>12.2f} {:>12} {:>10}".format(
            "Flat (Ground Truth)",
            flat['qps'],
            flat['latency_ms'],
            "100.00%",
            "1.00x"
        ))
        
        # HNSW configurations
        for key in sorted(self.results.keys()):
            if key.startswith('hnsw'):
                hnsw = self.results[key]
                print("{:<20} {:>10.2f} {:>12.2f} {:>11.2f}% {:>9.2f}x".format(
                    f"HNSW (ef={hnsw['ef_search']})",
                    hnsw['qps'],
                    hnsw['latency_ms'],
                    hnsw['recall'][10] * 100,
                    hnsw['speedup']
                ))
        
        
        print("RECOMMENDATIONS")
    
        
        # Find best configuration
        best_balanced = None
        best_speed = None
        
        for key in self.results.keys():
            if key.startswith('hnsw'):
                hnsw = self.results[key]
                recall_10 = hnsw['recall'][10]
                
                
                if recall_10 >= 0.90:
                    if best_balanced is None or hnsw['speedup'] > best_balanced['speedup']:
                        best_balanced = hnsw
                
                # Best speed
                if best_speed is None or hnsw['speedup'] > best_speed['speedup']:
                    best_speed = hnsw
        
        if best_balanced:
            print(f"\n✓ Best Balanced (>90% recall):")
            print(f"  ef_search = {best_balanced['ef_search']}")
            print(f"  Recall@10 = {best_balanced['recall'][10]*100:.2f}%")
            print(f"  Speedup = {best_balanced['speedup']:.2f}x")
        else:
            print(f"\n⚠ No configuration achieved >90% recall")
            print(f"  Consider increasing ef_search further (e.g., 400, 500)")
        
        if best_speed:
            print(f"\n✓ Maximum Speed:")
            print(f"  ef_search = {best_speed['ef_search']}")
            print(f"  Recall@10 = {best_speed['recall'][10]*100:.2f}%")
            print(f"  Speedup = {best_speed['speedup']:.2f}x")


if __name__ == "__main__":
    # Run benchmark with optimized parameters for better recall
    benchmark = Benchmark(dimension=384, metric="cosine")
    
    # Test with 30k vectors 
    benchmark.run_comparison(
        n_vectors=30000,
        n_queries=100,
        M=16,
        ef_construction=400,  # Increased from 200 for better graph quality
        ef_search_values=[100, 200, 300, 400, 500]  # Test up to 500
    )