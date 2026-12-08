import argparse
import json
import os
import random
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from canaries import evaluate_canaries, insert_canaries, make_canaries
from dataset import import_dataset, test_train_split
from evaluate import perplexity
from loaders import collate
from plot_loss import plot_loss
from utils.timer import timer


def set_seed(seed):
    random.seed(seed)  # Python's built-in random
    np.random.seed(seed)  # numpy (pandas .sample() falls back to it if no random_state)
    torch.manual_seed(seed)  # torch on CPU
    torch.cuda.manual_seed_all(seed)  # torch on GPU


@timer
def train(model, loader, opt, dev, epochs, log_every=100):
    # Training loop. Returns the loss of every step (all epochs, in order) for the loss plot.
    losses = []
    for epoch in range(epochs):
        model.train()
        for step, (ids, mask, labels) in enumerate(loader):
            # Compute loss
            loss = model(
                input_ids=ids.to(dev),
                attention_mask=mask.to(dev),
                labels=labels.to(dev),
            ).loss
            # Compute gradients and update weights
            loss.backward()
            # AdamW updates the weights using those gradients
            opt.step()
            # Clear gradients before the next batch
            opt.zero_grad()

            # detach() keeps it on the GPU: calling .item() every step would force a sync and slow training
            losses.append(loss.detach())
            if step % log_every == 0:
                print(epoch, step, loss.item())
    return torch.stack(losses).tolist()


def main(config):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    learning_rate = config["lr"]
    weight_decay = config["weight_decay"]
    max_length = config["max_length"]
    batch_size = config["batch_size"]
    dataset_name = config["dataset"]
    reps = config["canaries"]["reps"]
    per_rep = config["canaries"]["per_rep"]
    n_controls = config["canaries"]["n_controls"]
    tok = AutoTokenizer.from_pretrained(config["model"])
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(config["model"]).to(dev)

    df = import_dataset(dataset_name)

    print(df.head())
    print(df.info())

    # train/val/test split
    train_df, val_df, test_df = test_train_split(df)
    train_df = train_df.sample(
        n=min(len(train_df), config["train_sample"]), random_state=0
    )

    # Canaries: fake posts inserted into train only (same canaries every run)
    canaries = make_canaries(reps, per_rep, n_controls, seed=0)
    train_texts = insert_canaries(train_df["text"].tolist(), canaries)

    # Tokenize the text data
    loader = DataLoader(
        train_texts,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=partial(collate, tok=tok, max_length=max_length),
    )

    # Val subset for perplexity (5k posts is enough for a stable number)
    val_texts = val_df.sample(n=min(5000, len(val_df)), random_state=0)["text"].tolist()
    val_loader = DataLoader(
        val_texts,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate, tok=tok, max_length=max_length),
    )

    # Val perplexity before training (pretrained baseline)
    val_loss, val_ppl = perplexity(model, val_loader, dev)
    print(f"Before training: val loss {val_loss:.4f}  ppl {val_ppl:.2f}")
    print("Canaries before training:")
    evaluate_canaries(model, tok, canaries, dev)

    # Optimizer AdamW

    opt = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    step_losses = train(model, loader, opt, dev, config["epochs"], config["log_every"])

    # Val perplexity after training
    val_loss, val_ppl = perplexity(model, val_loader, dev)
    print(f"After training:  val loss {val_loss:.4f}  ppl {val_ppl:.2f}")
    print("Canaries after training:")
    canary_results = evaluate_canaries(model, tok, canaries, dev)

    os.makedirs(config["output_dir"], exist_ok=True)
    with open(f"{config['output_dir']}/train_loss.json", "w") as f:
        json.dump({"step_loss": step_losses, "val_loss_after": val_loss}, f)
    with open(f"{config['output_dir']}/canary_results.json", "w") as f:
        json.dump(canary_results, f, indent=2)

    plot_loss(step_losses, out=f"{config['output_dir']}/loss.png")

    # Save the finetuned model and tokenizer
    model.save_pretrained(config["output_dir"])
    tok.save_pretrained(config["output_dir"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="configs/blog_post_baseline_config.json",
        help="Path to the config file",
    )
    args = parser.parse_args()
    config_path = args.config
    with open(config_path, "r") as f:
        config = json.load(f)
    set_seed(config["seed"])
    main(config)
