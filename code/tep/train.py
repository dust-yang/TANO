"""Shared candidate-record, distribution and reward helpers for TEP TANO."""
from __future__ import annotations

import numpy as np
import torch

from dataset import compute_device
import unirl
from unirl import state, nodes, features

DEVICE = compute_device()
CANDIDATES = np.arange(26)


def raw_relation_features(record):
    count = record.count
    x = (record.x - record.x.mean()) / max(float(record.x.std()), 1e-6)
    y = (record.y - record.y.mean()) / max(float(record.y.std()), 1e-6)
    shifted_x = np.stack(
        [
            np.stack(
                [x[25 + 100 * k - delay : 125 + 100 * k - delay] for delay in CANDIDATES]
            )
            for k in range(count)
        ]
    )
    output_y = np.stack(
        [y[25 + 100 * k : 125 + 100 * k] for k in range(count)]
    )
    return np.concatenate(
        [
            shifted_x.reshape(count, 26, 10, 10).mean(-1),
            np.broadcast_to(
                output_y.reshape(count, 1, 10, 10).mean(-1),
                (count, 26, 10),
            ),
        ],
        axis=-1,
    ).astype("f")


def prepare_static_features(ul_records):
    raw = {record.rid: raw_relation_features(record) for record in ul_records}
    observation = {record.rid: features(record) for record in ul_records}
    all_features = np.concatenate(list(observation.values()))
    return {
        "raw": raw,
        "observation": observation,
        "mean": all_features.mean(0),
        "std": np.maximum(all_features.std(0), 1e-6),
    }


def build_relation_record(record, scores, embeddings, anchors, raw_features=None):
    count = record.count
    if raw_features is None:
        raw_features = raw_relation_features(record)
    normalized_embeddings = embeddings / np.maximum(
        np.linalg.norm(embeddings, axis=-1, keepdims=True), 1e-6
    )
    return {
        "id": record.rid,
        "raw": raw_features,
        "sc": scores.astype("f"),
        "em": normalized_embeddings.astype("f"),
        "anchors": np.asarray(
            [anchors.get((record.rid, index), -1) for index in range(count)]
        ),
    }


def update_distribution(records, temperature, static_features):
    mean, std = static_features["mean"], static_features["std"]
    for record in records:
        score = record["sc"]
        probability = np.exp((score - score.max(1, keepdims=True)) / temperature)
        probability /= probability.sum(1, keepdims=True)
        record["q"] = probability
        record["local"] = 0.35 * np.clip(
            (score - score.max(1, keepdims=True)) / 2.0, -3.0, 0.0
        )
        explore = np.exp((score - score.max(1, keepdims=True)) / 0.05)
        explore /= explore.sum(1, keepdims=True)
        record["explore"] = 0.9 * explore + 0.1 / 26.0

        observation_features = (static_features["observation"][record["id"]] - mean) / std
        observation_features /= np.maximum(
            np.linalg.norm(observation_features, axis=1, keepdims=True), 1e-8
        )
        record['history_features'] = np.concatenate((
            observation_features, np.einsum('ij,ijd->id', probability, record['em']), probability
        ), axis=1).astype('f')
        change = np.r_[0.0, np.linalg.norm(np.diff(observation_features, axis=0), axis=1)]
        confidence = probability.max(1)
        record["omega"] = np.exp(-1.5 * change)
        record["omega2"] = np.r_[1.0, np.minimum(record["omega"][1:], record["omega"][:-1])]
        record["beta1"] = np.r_[0.0, 1.0 - np.minimum(confidence[1:], confidence[:-1])]
        record["beta2"] = np.r_[
            0.0,
            0.0,
            1.0 - np.minimum(
                np.minimum(confidence[2:], confidence[1:-1]), confidence[:-2]
            ),
        ][: len(confidence)]


def check_reward_consistency(records, scalar_reward):
    actions = nodes.flatten()
    for record in records:
        indices = sorted(set([0, 1, 2] + np.flatnonzero(record["anchors"] >= 0).tolist()))
        contexts, reward_vectors, expected = [], [], []
        for index in indices:
            history = list(record["sc"][:index].argmax(1).astype(float))
            context, _ = state(record, index, history, rem=1)
            contexts.append(context)
            reward_vectors.append(unirl.base_rewards(record, index))
            expected.append(
                [scalar_reward(record, index, history, action) for action in actions]
            )
        vector = unirl.immediate(
            torch.as_tensor(np.asarray(contexts), device=DEVICE),
            torch.as_tensor(np.asarray(reward_vectors), device=DEVICE),
            torch.as_tensor(actions[None], dtype=torch.float32, device=DEVICE).expand(len(indices), -1),
        ).cpu().numpy()
        if not np.allclose(vector, np.asarray(expected), atol=1e-6):
            raise AssertionError("Reward implementation mismatch")
