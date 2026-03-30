from datetime import datetime
import math
import os

from cs336_basics.loop import AdamW, cross_entropy, get_batch, save_checkpoint
from cs336_basics.llm import Transformer
import typer
import numpy as np
import torch
from tqdm import tqdm


def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def main(
    max_training_steps: int = typer.Option(...),
    max_validation_steps: int = typer.Option(...),
    batch_size: int = typer.Option(...),
    training_set_path: str = typer.Option(...),
    validation_set_path: str = typer.Option(...),
    vocab_size: int = typer.Option(...),
    context_length: int = typer.Option(...),
    num_layers: int = typer.Option(...),
    num_heads: int = typer.Option(...),
    d_model: int = typer.Option(...),
    d_ff: int = typer.Option(...),
    theta: float = typer.Option(...),
    lr: float = typer.Option(...),
    weight_decay: float = typer.Option(...),
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
):
    device = torch.device("mps")
    model = Transformer(vocab_size, context_length, num_layers, num_heads, d_model, d_ff, theta, device).to(device)
    optimizer = AdamW(model.parameters(), lr, weight_decay, betas, eps)

    training_dataset = np.memmap(training_set_path, dtype=np.int32, mode="r")
    validation_dataset = np.memmap(validation_set_path, dtype=np.int32, mode="r")

    os.makedirs("./checkpoints", exist_ok=True)

    train(
        model,
        optimizer,
        max_training_steps,
        max_validation_steps,
        batch_size,
        training_dataset,
        validation_dataset,
        context_length,
        device,
    )


def train(
    model: Transformer,
    optimizer: AdamW,
    max_training_steps: int,
    max_validation_steps: int,
    batch_size: int,
    training_dataset: np.ndarray,
    validation_dataset: np.ndarray,
    context_length: int,
    device: torch.device,
):
    best_validation_loss = math.inf
    for i in tqdm(range(max_training_steps)):
        inputs, targets = get_batch(training_dataset, batch_size, context_length, device)
        outputs = model(inputs)
        loss = cross_entropy(outputs, targets)
        loss.backward()
        log(f"Step {i}/{max_training_steps}: {loss}")
        optimizer.step()
        model.zero_grad()

        if i > 0 and i % 200 == 0:
            log(f"Validating {i}")
            model.eval()
            validation_loss = validate(
                model, max_validation_steps, batch_size, validation_dataset, context_length, device
            )
            model.train()
            log(f"Validation loss {i}: {validation_loss}")
            if validation_loss < best_validation_loss:
                print(f"Checkpointing | new best loss: {validation_loss}")
                save_checkpoint(model, optimizer, i, "./checkpoints/model.pt")


def validate(
    model,
    max_validation_steps: int,
    batch_size: int,
    validation_dataset: np.ndarray,
    context_length: int,
    device: torch.device,
):
    loss_avg = 0.0
    with torch.no_grad():
        for _ in tqdm(range(max_validation_steps)):
            inputs, targets = get_batch(validation_dataset, batch_size, context_length, device)
            outputs = model(inputs)
            loss = cross_entropy(outputs, targets)
            loss_avg += loss.item()

    return loss_avg / max_validation_steps


if __name__ == "__main__":
    typer.run(main)
