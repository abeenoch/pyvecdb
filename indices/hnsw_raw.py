from __future__ import annotations
import math
import heapq
import numpy as np
from typing import Any, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.vector import VectorOps, DistanceMetric
from core.storage import VectorStorage


def _to_distance(raw: float, metric: str) -> float:
    """
    Convert raw metric output into a distance:
    - Cosine: raw similarity -> distance = 1 - similarity.
    - Dot product: higher is better => distance = -dot_product.
    - Euclidean: already distance.
    """
    if metric == "cosine":
        return 1.0 - raw
    if metric == "dot_product":
        return -raw
    return raw


@dataclass
class HNSWNode:
    id: Any
    level: int
    connections: Dict[int, Set[Any]] = field(default_factory=dict)

    def add_connection(self, layer: int, nid: Any) -> None:
        if layer not in self.connections:
            self.connections[layer] = set()
        self.connections[layer].add(nid)

    def remove_connection(self, layer: int, nid: Any) -> None:
        if layer in self.connections:
            self.connections[layer].discard(nid)

    def get_connections(self, layer: int) -> Set[Any]:
        return self.connections.get(layer, set())


class HNSWIndex:
    """
    HNSW index adapted for multiple metrics (cosine via distance conversion).
    """

    def __init__(
        self,
        dimension: int,
        metric: DistanceMetric = "cosine",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        m_L: Optional[float] = None,
    ):
        self.dimension = dimension
        self.metric = metric
        self.M = M
        self.M_max = M
        self.M_max_0 = M * 2
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.m_L = m_L if m_L is not None else 1.0 / math.log(max(M, 2))

        self.storage = VectorStorage(dimension=dimension)
        self.nodes: Dict[Any, HNSWNode] = {}
        self._vectors: List[np.ndarray] = []
        self._id_to_idx: Dict[Any, int] = {}

        self.entry_point: Optional[Any] = None
        self.max_level: int = -1

    def _get_vector(self, id: Any) -> np.ndarray:
        return self._vectors[self._id_to_idx[id]]

    def _get_vectors_batch(self, ids: List[Any]) -> np.ndarray:
        if not ids:
            return np.zeros((0, self.dimension), dtype=float)
        idxs = [self._id_to_idx[i] for i in ids]
        return np.vstack([self._vectors[i] for i in idxs])

    def _assign_level(self) -> int:
        r = np.random.random()
        return int(math.floor(-math.log(r) * self.m_L))

    def _search_layer(
        self,
        query_vec: np.ndarray,
        entry_points: List[Any],
        ef: int,
        layer: int,
    ) -> List[Tuple[float, Any]]:
        if not entry_points:
            return []

        visited: Set[Any] = set()
        C: List[Tuple[float, Any]] = []
        W: List[Tuple[float, Any]] = []

        ep_vecs = self._get_vectors_batch(entry_points)
        ep_raw = VectorOps.compute_distance(query_vec, ep_vecs, self.metric)
        ep_dist = [_to_distance(r, self.metric) for r in ep_raw]

        for eid, dist in zip(entry_points, ep_dist):
            visited.add(eid)
            heapq.heappush(C, (dist, eid))
            heapq.heappush(W, (-dist, eid))

        while C:
            cur_dist, cur_id = heapq.heappop(C)
            worst_dist = -W[0][0]
            if cur_dist > worst_dist:
                break

            neighbors = list(self.nodes[cur_id].get_connections(layer))
            unvisited = [n for n in neighbors if n not in visited]
            visited.update(unvisited)
            if not unvisited:
                continue

            nb_vecs = self._get_vectors_batch(unvisited)
            nb_raw = VectorOps.compute_distance(query_vec, nb_vecs, self.metric)
            nb_dist = [_to_distance(r, self.metric) for r in nb_raw]

            for nid, dist in zip(unvisited, nb_dist):
                        heapq.heappush(C, (dist, nid))
                        heapq.heappush(W, (-dist, nid))
                        if len(W) > ef:
                            heapq.heappop(W)

        results: List[Tuple[float, Any]] = []
        for neg_dist, nid in W:
            results.append((-neg_dist, nid))
        results.sort(key=lambda x: x[0])
        return results

    def _select_neighbors_heuristic(self, query_vec: np.ndarray, candidates: List[Tuple[float, Any]], M: int) -> List[Any]:
        if not candidates:
            return []
        candidates_sorted = sorted(candidates, key=lambda x: x[0])
        result: List[Any] = []
        result_vecs: List[np.ndarray] = []
        for dist, cid in candidates_sorted:
            cvec = self._get_vector(cid)
            good = True
            for rvec in result_vecs:
                if np.linalg.norm(cvec - rvec) < np.linalg.norm(cvec - query_vec):
                    good = False
                    break
            if good:
                result.append(cid)
                result_vecs.append(cvec)
            if len(result) >= M:
                break
        return result

    def insert(self, id: Any, vector: np.ndarray, metadata: Optional[Dict] = None) -> None:
        vec = np.array(vector, dtype=float)
        if vec.shape != (self.dimension,):
            raise ValueError(f"Vector dimension mismatch")
        if self.metric == "cosine":
            vec = VectorOps.normalize(vec)

        self.storage.insert(id=id, vector=vec, metadata=metadata)
        if id in self.nodes:
            idx = self._id_to_idx[id]
            self._vectors[idx] = vec
            return

        level = self._assign_level()
        node = HNSWNode(id=id, level=level)
        self.nodes[id] = node

        idx = len(self._vectors)
        self._id_to_idx[id] = idx
        self._vectors.append(vec.copy())

        if self.entry_point is None:
            self.entry_point = id
            self.max_level = level
            return

        cur_nearest = [self.entry_point]
        for lc in range(self.max_level, level, -1):
            cur_nearest = [nid for _, nid in self._search_layer(vec, cur_nearest, 1, lc)]

        for lc in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(vec, cur_nearest, self.ef_construction, lc)
            candidate_pairs = list(candidates)
            cid_set = {nid for _, nid in candidate_pairs}
            for nid in cur_nearest:
                if nid not in cid_set:
                    candidate_pairs.append((_to_distance(VectorOps.compute_distance(vec, self._get_vectors_batch([nid]), self.metric)[0], self.metric), nid))
            selected = self._select_neighbors_heuristic(vec, candidate_pairs, self.M_max_0 if lc == 0 else self.M_max)
            for nid in selected:
                node.add_connection(lc, nid)
                self.nodes[nid].add_connection(lc, id)
            cur_nearest = selected or cur_nearest

        if level > self.max_level:
            self.max_level = level
            self.entry_point = id

    def search(self, query: np.ndarray, k: int = 10, ef: Optional[int] = None) -> List[Tuple[Any, float]]:
        q = np.array(query, dtype=float)
        if self.metric == "cosine":
            q = VectorOps.normalize(q)
        ef_use = max(ef or self.ef_search, k)

        cur_nearest = [self.entry_point]
        for lc in range(self.max_level, 0, -1):
            cur_nearest = [nid for _, nid in self._search_layer(q, cur_nearest, 1, lc)]
        bottom = self._search_layer(q, cur_nearest, ef_use, 0)
        return [(nid, dist) for dist, nid in bottom[:k]]
