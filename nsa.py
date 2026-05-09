from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np


@dataclass
class NSAConfig:
    detector_radius: float = 0.16
    self_radius: float = 0.07
    novelty_bonus: float = 0.25
    max_self_size: int = 400
    max_detectors: int = 250
    mature_candidates: int = 24
    update_interval: int = 5
    novelty_to_self_visits: int = 3
    epsilon_novelty_boost: float = 0.08


class NSANoveltyDetector:
  
    def __init__(self, config: NSAConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng
        self.self_memory: list[np.ndarray] = []
        self.detectors: list[np.ndarray] = []
        self.hits: dict[int, int] = {}
        self.total_calls = 0
        self.total_fires = 0
        self.total_time = 0.0

    @staticmethod
    def normalize_state(state: np.ndarray) -> np.ndarray:
        position = (state[0] + 1.2) / 1.8
        velocity = (state[1] + 0.07) / 0.14
        return np.clip(np.array([position, velocity], dtype=np.float32), 0.0, 1.0)

    def score_and_update(self, state: np.ndarray) -> tuple[float, dict[str, float]]:
        start = time.perf_counter()
        x = self.normalize_state(state)
        self.total_calls += 1

        if len(self.self_memory) == 0:
            self._add_self(x)
            self._mature_detectors()

        fired = self._fired_detectors(x)
        novelty = 1.0 if fired else 0.0

        if fired:
            self.total_fires += 1
            for idx in fired:
                self.hits[idx] = self.hits.get(idx, 0) + 1
            if max(self.hits[idx] for idx in fired) >= self.config.novelty_to_self_visits:
                self._add_self(x)
                self._prune_detectors_near_self(x)
        elif self._distance_to_self(x) > self.config.self_radius:
            self._add_self(x)

        if self.total_calls % self.config.update_interval == 0:
            self._mature_detectors()

        self.total_time += time.perf_counter() - start
        metrics = {
            "nsa_novelty": novelty,
            "nsa_detectors": float(len(self.detectors)),
            "nsa_self_size": float(len(self.self_memory)),
            "nsa_fire_rate": self.total_fires / max(1, self.total_calls),
            "nsa_mean_energy": self.mean_detector_distance(x),
            "nsa_time": self.total_time,
        }
        return self.config.novelty_bonus * novelty, metrics

    def preview_novelty(self, state: np.ndarray) -> float:
        x = self.normalize_state(state)
        fired = self._fired_detectors(x)
        return 1.0 if fired else 0.0

    def epsilon_boost(self, novelty: float) -> float:
        return self.config.epsilon_novelty_boost * novelty

    def mean_detector_distance(self, x: np.ndarray) -> float:
        if not self.detectors:
            return 0.0
        distances = np.linalg.norm(np.asarray(self.detectors) - x, axis=1)
        return float(np.mean(distances))

    def _distance_to_self(self, x: np.ndarray) -> float:
        if not self.self_memory:
            return float("inf")
        distances = np.linalg.norm(np.asarray(self.self_memory) - x, axis=1)
        return float(np.min(distances))

    def _fired_detectors(self, x: np.ndarray) -> list[int]:
        if not self.detectors:
            return []
        distances = np.linalg.norm(np.asarray(self.detectors) - x, axis=1)
        return list(np.flatnonzero(distances <= self.config.detector_radius))

    def _add_self(self, x: np.ndarray) -> None:
        if self._distance_to_self(x) <= self.config.self_radius:
            return
        self.self_memory.append(x.copy())
        if len(self.self_memory) > self.config.max_self_size:
            drop = self.rng.integers(0, len(self.self_memory))
            self.self_memory.pop(int(drop))

    def _mature_detectors(self) -> None:
        attempts = 0
        while len(self.detectors) < self.config.max_detectors and attempts < self.config.mature_candidates:
            candidate = self.rng.uniform(0.0, 1.0, size=2).astype(np.float32)
            if self._distance_to_self(candidate) > self.config.detector_radius:
                self.detectors.append(candidate)
            attempts += 1

    def _prune_detectors_near_self(self, x: np.ndarray) -> None:
        kept = []
        new_hits = {}
        for old_idx, detector in enumerate(self.detectors):
            if np.linalg.norm(detector - x) > self.config.self_radius:
                new_hits[len(kept)] = self.hits.get(old_idx, 0)
                kept.append(detector)
        self.detectors = kept
        self.hits = new_hits
