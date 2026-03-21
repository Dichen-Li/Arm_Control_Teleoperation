"""Train a low-dimensional diffusion policy on teleoperation demonstrations."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from diffusion_policy import ActionDiffusionTransformer, GaussianDiffusion1D
from pick_cube_dataset import DemonstrationWindowDataset, compute_normalization_stats, load_dataset, split_episodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a diffusion policy on pick-cube teleoperation demos.")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Dataset directory created by collect_pick_cube_demos.py.")
    parser.add_argument("--output_dir", type=str, default="runs/diffusion_policy_pick_cube", help="Directory for checkpoints and logs.")
    parser.add_argument("--observation_horizon", type=int, default=2, help="Number of past observations to condition on.")
    parser.add_argument("--action_horizon", type=int, default=16, help="Number of future actions to denoise per sample.")
    parser.add_argument("--diffusion_steps", type=int, default=100, help="Number of forward diffusion steps.")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Transformer hidden size.")
    parser.add_argument("--num_layers", type=int, default=4, help="Number of transformer encoder layers.")
    parser.add_argument("--num_heads", type=int, default=8, help="Number of attention heads.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Transformer dropout.")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--lr", type=float, default=1.0e-4, help="AdamW learning rate.")
    parser.add_argument("--weight_decay", type=float, default=1.0e-6, help="AdamW weight decay.")
    parser.add_argument("--grad_clip_norm", type=float, default=1.0, help="Gradient clipping norm.")
    parser.add_argument("--train_split", type=float, default=0.95, help="Fraction of episodes used for training.")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Training device.")
    parser.add_argument("--log_interval", type=int, default=50, help="How often to print batch loss updates.")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: ActionDiffusionTransformer,
    diffusion: GaussianDiffusion1D,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_items = 0
    with torch.inference_mode():
        for batch in dataloader:
            observations = batch["obs"].to(device)
            actions = batch["actions"].to(device)
            noise = torch.randn_like(actions)
            timesteps = diffusion.sample_timesteps(actions.shape[0])
            noisy_actions = diffusion.add_noise(actions, noise, timesteps)
            prediction = model(noisy_actions, timesteps, observations)
            loss = torch.nn.functional.mse_loss(prediction, noise, reduction="sum")
            total_loss += float(loss.item())
            total_items += int(actions.shape[0])
    return total_loss / max(total_items, 1)


def save_checkpoint(
    path: Path,
    *,
    model: ActionDiffusionTransformer,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    stats: dict[str, np.ndarray],
    dataset_metadata: dict,
    epoch: int,
    train_loss: float,
    val_loss: float | None,
) -> None:
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": vars(args),
        "stats": {key: torch.from_numpy(value) for key, value in stats.items()},
        "dataset_metadata": dataset_metadata,
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
    }
    torch.save(payload, path)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    episodes, dataset_metadata = load_dataset(args.dataset_dir)
    train_episodes, val_episodes = split_episodes(episodes, train_fraction=args.train_split, seed=args.seed)
    stats = compute_normalization_stats(train_episodes)

    train_dataset = DemonstrationWindowDataset(
        train_episodes,
        stats=stats,
        observation_horizon=args.observation_horizon,
        action_horizon=args.action_horizon,
    )
    val_dataset = (
        DemonstrationWindowDataset(
            val_episodes,
            stats=stats,
            observation_horizon=args.observation_horizon,
            action_horizon=args.action_horizon,
        )
        if val_episodes
        else None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        drop_last=False,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.device.startswith("cuda"),
            drop_last=False,
        )
        if val_dataset is not None
        else None
    )

    device = torch.device(args.device)
    observation_dim = int(dataset_metadata["observation_dim"])
    action_dim = int(dataset_metadata["action_dim"])
    model = ActionDiffusionTransformer(
        action_dim=action_dim,
        observation_horizon=args.observation_horizon,
        observation_dim=observation_dim,
        action_horizon=args.action_horizon,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)
    diffusion = GaussianDiffusion1D(num_steps=args.diffusion_steps, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    run_metadata = {
        "dataset_dir": str(Path(args.dataset_dir).resolve()),
        "output_dir": str(output_dir.resolve()),
        "num_train_episodes": len(train_episodes),
        "num_val_episodes": len(val_episodes),
        "num_train_windows": len(train_dataset),
        "num_val_windows": len(val_dataset) if val_dataset is not None else 0,
        "dataset_metadata": dataset_metadata,
        "train_args": vars(args),
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_metadata, indent=2, sort_keys=True) + "\n")

    best_val_loss = float("inf")
    metrics_path = output_dir / "metrics.jsonl"

    print(
        f"Loaded {len(episodes)} episodes from {args.dataset_dir}. "
        f"Training on {len(train_dataset)} windows, validating on {len(val_dataset) if val_dataset else 0}."
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        batch_count = 0

        for batch_index, batch in enumerate(train_loader, start=1):
            observations = batch["obs"].to(device)
            actions = batch["actions"].to(device)

            noise = torch.randn_like(actions)
            timesteps = diffusion.sample_timesteps(actions.shape[0])
            noisy_actions = diffusion.add_noise(actions, noise, timesteps)
            predicted_noise = model(noisy_actions, timesteps, observations)
            loss = torch.nn.functional.mse_loss(predicted_noise, noise)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
            optimizer.step()

            running_loss += float(loss.item())
            batch_count += 1

            if args.log_interval > 0 and batch_index % args.log_interval == 0:
                print(f"epoch={epoch} batch={batch_index}/{len(train_loader)} train_loss={loss.item():.6f}")

        train_loss = running_loss / max(batch_count, 1)
        val_loss = evaluate(model, diffusion, val_loader, device) if val_loader is not None else None

        metrics_record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics_record, sort_keys=True) + "\n")

        save_checkpoint(
            output_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            args=args,
            stats=stats,
            dataset_metadata=dataset_metadata,
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
        )

        score = train_loss if val_loss is None else val_loss
        if score < best_val_loss:
            best_val_loss = score
            save_checkpoint(
                output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                args=args,
                stats=stats,
                dataset_metadata=dataset_metadata,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
            )

        val_message = f" val_loss={val_loss:.6f}" if val_loss is not None else ""
        print(f"epoch={epoch} train_loss={train_loss:.6f}{val_message}")


if __name__ == "__main__":
    main()
