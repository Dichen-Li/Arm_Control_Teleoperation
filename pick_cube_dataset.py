"""Dataset utilities for pick-cube teleoperation demonstrations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


SCHEMA_VERSION = 1


@dataclass
class EpisodeSummary:
    """Summary of an episode write attempt."""

    saved: bool
    reason: str
    episode_index: int | None
    steps: int
    success: bool
    path: Path | None


@dataclass
class EpisodeData:
    """Loaded episode arrays."""

    path: Path
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    success: np.ndarray

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])

    @property
    def final_success(self) -> bool:
        return bool(self.success[-1]) if len(self.success) > 0 else False


class EpisodeBuffer:
    """In-memory episode accumulator."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.observations: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.rewards: list[np.ndarray] = []
        self.terminated: list[np.ndarray] = []
        self.truncated: list[np.ndarray] = []
        self.success: list[np.ndarray] = []

    @property
    def steps(self) -> int:
        return len(self.actions)

    @property
    def final_success(self) -> bool:
        return bool(self.success[-1][0]) if self.success else False

    def add_step(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        success: np.ndarray,
    ) -> None:
        self.observations.append(observation.astype(np.float32, copy=True))
        self.actions.append(action.astype(np.float32, copy=True))
        self.rewards.append(reward.astype(np.float32, copy=True))
        self.terminated.append(terminated.astype(np.bool_, copy=True))
        self.truncated.append(truncated.astype(np.bool_, copy=True))
        self.success.append(success.astype(np.bool_, copy=True))

    def to_numpy(self) -> dict[str, np.ndarray]:
        return {
            "observations": np.stack(self.observations, axis=0).astype(np.float32),
            "actions": np.stack(self.actions, axis=0).astype(np.float32),
            "rewards": np.stack(self.rewards, axis=0).astype(np.float32).reshape(-1),
            "terminated": np.stack(self.terminated, axis=0).astype(np.bool_).reshape(-1),
            "truncated": np.stack(self.truncated, axis=0).astype(np.bool_).reshape(-1),
            "success": np.stack(self.success, axis=0).astype(np.bool_).reshape(-1),
        }


class PickCubeDatasetWriter:
    """Write per-episode teleoperation demonstrations to disk."""

    def __init__(
        self,
        dataset_dir: str | Path,
        observation_dim: int,
        action_dim: int,
        *,
        min_episode_steps: int = 8,
        success_only: bool = False,
        env_id: str,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.episodes_dir = self.dataset_dir / "episodes"
        self.index_path = self.dataset_dir / "episodes.jsonl"
        self.metadata_path = self.dataset_dir / "metadata.json"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)

        self.min_episode_steps = min_episode_steps
        self.success_only = success_only
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.next_episode_index = self._compute_next_episode_index()
        self.saved_episode_count = self.next_episode_index
        self._write_metadata(env_id=env_id)

    def write_episode(self, episode: EpisodeBuffer, reason: str) -> EpisodeSummary:
        steps = episode.steps
        success = episode.final_success
        if steps < self.min_episode_steps:
            return EpisodeSummary(False, f"{reason}:too_short", None, steps, success, None)
        if self.success_only and not success:
            return EpisodeSummary(False, f"{reason}:not_successful", None, steps, success, None)

        episode_index = self.next_episode_index
        episode_path = self.episodes_dir / f"episode_{episode_index:06d}.npz"
        np.savez_compressed(episode_path, **episode.to_numpy())
        self._append_index_record(
            {
                "episode_index": episode_index,
                "path": str(episode_path.relative_to(self.dataset_dir)),
                "steps": steps,
                "success": success,
                "reason": reason,
            }
        )

        self.next_episode_index += 1
        self.saved_episode_count += 1
        return EpisodeSummary(True, reason, episode_index, steps, success, episode_path)

    def _compute_next_episode_index(self) -> int:
        existing_files = sorted(self.episodes_dir.glob("episode_*.npz"))
        if not existing_files:
            return 0
        return max(int(path.stem.split("_")[-1]) for path in existing_files) + 1

    def _write_metadata(self, *, env_id: str) -> None:
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "env_id": env_id,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "success_only": self.success_only,
            "min_episode_steps": self.min_episode_steps,
        }
        if self.metadata_path.exists():
            existing = json.loads(self.metadata_path.read_text())
            for key in ("schema_version", "env_id", "observation_dim", "action_dim"):
                if existing.get(key) != metadata[key]:
                    raise ValueError(f"Dataset metadata mismatch for '{key}': {existing.get(key)!r} != {metadata[key]!r}")
            return
        self.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

    def _append_index_record(self, payload: dict) -> None:
        with self.index_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def load_episode(path: str | Path) -> EpisodeData:
    """Load a demonstration episode from disk."""
    path = Path(path)
    data = np.load(path)
    return EpisodeData(
        path=path,
        observations=data["observations"].astype(np.float32),
        actions=data["actions"].astype(np.float32),
        rewards=data["rewards"].astype(np.float32),
        terminated=data["terminated"].astype(np.bool_),
        truncated=data["truncated"].astype(np.bool_),
        success=data["success"].astype(np.bool_),
    )


def load_dataset(dataset_dir: str | Path) -> tuple[list[EpisodeData], dict]:
    """Load all saved episodes and dataset metadata."""
    dataset_dir = Path(dataset_dir)
    metadata = json.loads((dataset_dir / "metadata.json").read_text())
    episodes = [load_episode(path) for path in sorted((dataset_dir / "episodes").glob("episode_*.npz"))]
    if not episodes:
        raise FileNotFoundError(f"No episodes found under {dataset_dir / 'episodes'}")
    return episodes, metadata


def compute_normalization_stats(episodes: list[EpisodeData]) -> dict[str, np.ndarray]:
    """Compute per-dimension standardization statistics from training episodes."""
    observations = np.concatenate([episode.observations for episode in episodes], axis=0)
    actions = np.concatenate([episode.actions for episode in episodes], axis=0)
    stats = {
        "observation_mean": observations.mean(axis=0).astype(np.float32),
        "observation_std": np.clip(observations.std(axis=0), 1.0e-6, None).astype(np.float32),
        "action_mean": actions.mean(axis=0).astype(np.float32),
        "action_std": np.clip(actions.std(axis=0), 1.0e-6, None).astype(np.float32),
    }
    return stats


def split_episodes(
    episodes: list[EpisodeData],
    train_fraction: float,
    seed: int,
) -> tuple[list[EpisodeData], list[EpisodeData]]:
    """Split episodes into train and validation partitions."""
    if not 0.0 < train_fraction <= 1.0:
        raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}")

    indices = np.arange(len(episodes))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    if len(indices) == 1 or train_fraction == 1.0:
        return [episodes[int(indices[0])]], []

    train_count = int(np.floor(len(indices) * train_fraction))
    train_count = max(1, min(train_count, len(indices) - 1))
    train_indices = sorted(indices[:train_count].tolist())
    val_indices = sorted(indices[train_count:].tolist())
    return [episodes[index] for index in train_indices], [episodes[index] for index in val_indices]


class DemonstrationWindowDataset(Dataset):
    """Windowed dataset for state-conditioned action-chunk training."""

    def __init__(
        self,
        episodes: list[EpisodeData],
        stats: dict[str, np.ndarray],
        observation_horizon: int,
        action_horizon: int,
    ):
        if observation_horizon < 1 or action_horizon < 1:
            raise ValueError("Both horizons must be positive.")
        self.episodes = episodes
        self.stats = stats
        self.observation_horizon = observation_horizon
        self.action_horizon = action_horizon
        self.index: list[tuple[int, int]] = []
        for episode_index, episode in enumerate(self.episodes):
            for step_index in range(episode.length):
                self.index.append((episode_index, step_index))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        episode_index, step_index = self.index[item]
        episode = self.episodes[episode_index]

        observation_window = _slice_with_padding(
            episode.observations,
            start=step_index - self.observation_horizon + 1,
            length=self.observation_horizon,
        )
        action_window = _slice_with_padding(
            episode.actions,
            start=step_index,
            length=self.action_horizon,
        )

        normalized_obs = (observation_window - self.stats["observation_mean"]) / self.stats["observation_std"]
        normalized_actions = (action_window - self.stats["action_mean"]) / self.stats["action_std"]

        return {
            "obs": torch.from_numpy(normalized_obs.astype(np.float32)),
            "actions": torch.from_numpy(normalized_actions.astype(np.float32)),
        }


def _slice_with_padding(array: np.ndarray, start: int, length: int) -> np.ndarray:
    """Slice an episode array and clamp out-of-range indices to the boundary values."""
    indices = np.arange(start, start + length)
    indices = np.clip(indices, 0, len(array) - 1)
    return array[indices]
