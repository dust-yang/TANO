"""HyRSM++ few-shot training, feature extraction and anchor selection."""
from __future__ import annotations
import argparse
import csv
import json
import random
import sys
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from dataset import compute_device
DEVICE = compute_device()

from dataset import MAX_LAG, STEP_MINUTES, DATA, Record, load_observation, window, visible_records
from hyrsm import Data, candidate_pairs, build_model
N_CANDIDATES = MAX_LAG + 1

class HyRSMFeatures:
    def __init__(self, seed: int, checkpoint: Path):
        torch.set_num_threads(1)
        self.checkpoint_path = Path(checkpoint)
        checkpoint_data = torch.load(
            self.checkpoint_path, map_location=DEVICE, weights_only=True
        )
        if checkpoint_data["model"] != "HyRSM++":
            raise ValueError("Unexpected HyRSM++ model")
        if len(checkpoint_data["refs"]) < 2:
            raise ValueError("At least two reference samples are required")

        self.model = build_model(seed).to(DEVICE)
        self.model.load_state_dict(checkpoint_data["model_state_dict"], strict=True)
        self.model.eval()
        self.scaler = checkpoint_data["scaler"]

        support = []
        for reference in checkpoint_data["refs"]:
            sample = load_observation(
                DATA / "semi-synthetic" / "DL" / f"{reference['id']}.npz",
                "dl_train",
            )
            input_window, output_window = window(sample, 0)
            support.append(
                candidate_pairs(
                    input_window,
                    output_window,
                    [int(reference["tau_steps"])],
                    self.scaler,
                )[0]
            )
        with torch.no_grad():
            self.bank = self.model.encoder(torch.stack(support).to(DEVICE))

    @torch.inference_mode()
    def encode(
        self, record: Record, batch_windows: int = 2, return_embeddings: bool = True
    ) -> tuple[np.ndarray, np.ndarray | None]:
        scores, embeddings = [], []
        for start in range(0, record.count, batch_windows):
            stop = min(start + batch_windows, record.count)
            pairs = torch.cat(
                [
                    candidate_pairs(*window(record, index), range(N_CANDIDATES), self.scaler)
                    for index in range(start, stop)
                ],
                dim=0,
            ).to(DEVICE)
            relation = self.model.encoder(pairs)
            score = self.model.score_encoded(relation, self.bank)
            scores.append(score.reshape(stop - start, N_CANDIDATES).cpu().numpy())
            if return_embeddings:
                embedding = relation.mean(1).reshape(stop - start, N_CANDIDATES, 24)
                embeddings.append(embedding.cpu().numpy())
        score_array = np.concatenate(scores, axis=0)
        embedding_array = np.concatenate(embeddings, axis=0) if return_embeddings else None
        return score_array, embedding_array



def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def scaler_for(data: Data, references: list[dict]) -> dict:
    xs, ys = [], []
    for reference in references:
        x, y = data.window(reference["id"], 0)
        xs.append(x)
        ys.append(y)
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    return {
        "mean": [float(x.mean()), float(y.mean())],
        "std": [float(max(x.std(), 1e-5)), float(max(y.std(), 1e-5))],
    }


def train_hyrsm(
    data: Data,
    references: list[dict],
    seed: int,
    epochs: int,
):
    seed_all(seed)
    scaler = scaler_for(data, references)
    pairs = {
        item["id"]: candidate_pairs(
            *data.window(item["id"], 0), range(N_CANDIDATES), scaler
        )
        for item in references
    }
    labels = {item["id"]: int(item["tau_steps"]) for item in references}
    model = build_model(seed).to(DEVICE)
    pairs = {key: value.to(DEVICE) for key, value in pairs.items()}
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(os.environ.get("TANO_FEWSHOT_LR", "0.001")),
        weight_decay=float(os.environ.get("TANO_FEWSHOT_WEIGHT_DECAY", "0.0001")),
    )
    rng = np.random.default_rng(seed)
    history = []

    for epoch in range(epochs):
        model.train()
        epoch_losses, epoch_accuracy = [], []
        for index in rng.permutation(len(references)):
            index = int(index)
            reference = references[index]
            target = labels[reference["id"]]
            candidates = [j for j in range(len(references)) if j != index]
            if len(candidates) > 12:
                candidates = list(rng.choice(candidates, 12, replace=False))
            support = torch.stack(
                [pairs[references[j]["id"]][labels[references[j]["id"]]] for j in candidates]
            )
            scores, regularization = model(
                pairs[reference["id"]], support, return_reg=True
            )
            target_index = torch.tensor([target], device=DEVICE)
            classification = F.cross_entropy(scores[None, :], target_index)
            neighbours = [
                value for value in (target - 2, target - 1, target + 1, target + 2)
                if 0 <= value <= MAX_LAG
            ]
            if neighbours:
                margins = torch.tensor(
                    [0.06 * abs(target - value) for value in neighbours],
                    device=DEVICE,
                )
                ranking = F.softplus(margins + scores[neighbours] - scores[target]).mean()
            else:
                ranking = classification.new_zeros(())
            loss = classification + 0.15 * ranking + 0.02 * regularization

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(loss.detach().to(torch.float64))
            epoch_accuracy.append((scores.argmax() == target).to(torch.float64))

        history.append(
            {
                "epoch": epoch + 1,
                "loss": torch.stack(epoch_losses).mean().item(),
                "train_accuracy": torch.stack(epoch_accuracy).mean().item(),
            }
        )
        if (epoch+1)%10==0: print(f"seed {seed} epoch {epoch+1}: {history[-1]}",flush=True)
    return model, scaler, history


def run_fewshot(run_dir: Path, epochs: int = 100, primary_seed: int = 1) -> Path:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if not 0 <= primary_seed <= 2**32 - 3:
        raise ValueError("seed must be in [0, 2**32 - 3]")
    seeds = tuple(range(primary_seed, primary_seed + 3))

    output = Path(run_dir) / "fewshot"
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    def guard(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.fsdecode(args[0]).replace("\\", "/").lower()
            if "/evaluation/" in path or "/ul_test/" in path or "/ul_unused/" in path:
                raise PermissionError(path)
    sys.addaudithook(guard)
    data = Data(DATA)
    ul_records = visible_records("ul_train_seen")
    scores_by_seed: dict[int, dict[str, np.ndarray]] = {}

    for seed in seeds:
        checkpoint = checkpoints / f"hyrsm_seed{seed}.pt"
        score_file = output / f"train_scores_{seed}.npz"

        model, scaler, history = train_hyrsm(data, data.train_labels, seed, epochs)
        torch.save(
            {
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "scaler": scaler,
                "refs": data.train_labels,
                "model": "HyRSM++",
                "seed": seed,
                "epochs": epochs,
            },
            checkpoint,
        )
        

        feature_model = HyRSMFeatures(seed, checkpoint)
        scores = {}
        for record in ul_records:
            score, _ = feature_model.encode(record, return_embeddings=False)
            scores[record.rid] = score
        np.savez_compressed(score_file, **scores)
        scores_by_seed[seed] = scores
        print(f"HyRSM++ model {seed} complete", flush=True)

    margins = {
        record.rid: np.diff(
            np.sort(scores_by_seed[primary_seed][record.rid], axis=1)[:, -2:],
            axis=1,
        ).ravel()
        for record in ul_records
    }
    threshold = float(np.quantile(np.concatenate(list(margins.values())), 0.90))
    anchors = []
    for record in ul_records:
        predictions = np.stack(
            [scores_by_seed[seed][record.rid].argmax(1) for seed in seeds]
        )
        agreement = (predictions == predictions[0]).all(0)
        for index in np.flatnonzero(agreement & (margins[record.rid] >= threshold)):
            delay = int(predictions[0, index])
            anchors.append(
                {
                    "record_id": record.rid,
                    "window_idx": int(index),
                    "tau_steps": delay,
                    "tau_minutes": delay * STEP_MINUTES,
                    "primary_margin": float(margins[record.rid][index]),
                    "q90": threshold,
                }
            )

    anchor_path = output / "ul_train_anchors.csv"
    with anchor_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["record_id", "window_idx", "tau_steps", "tau_minutes", "primary_margin", "q90"],
        )
        writer.writeheader()
        writer.writerows(anchors)

    # Reserve four labeled references from automatic-labeling training for calibration.
    dl_ids = [item["id"] for item in data.train_labels]
    held_indices = np.random.default_rng(96).choice(len(dl_ids), max(1, len(dl_ids)//5), replace=False)
    held = {dl_ids[int(index)] for index in held_indices}
    

    metadata = {
        "model": "HyRSM++",
        "pooling": "equal_bin_mean",
        "primary_seed": primary_seed,
        "seed_group": list(seeds),
        "epochs": epochs,
        "records": len(ul_records),
        "windows": sum(record.count for record in ul_records),
        "anchors": len(anchors),
        "threshold_q90": threshold,
        "held_dl": sorted(held),
    }
    (output / "config.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Few-shot training complete: {len(anchors)} anchors", flush=True)
    return output




def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    run_fewshot(args.run_dir, args.epochs, args.seed)


if __name__ == "__main__":
    main()
