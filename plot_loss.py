import matplotlib.pyplot as plt
import numpy as np



def plot_loss(step_losses, k=100, out="loss.png"):

    losses = np.array(step_losses)
    n = len(losses) // k * k      
            
    block_means = losses[:n].reshape(-1, k).mean(axis=1)   
    block_steps = np.arange(n // k) * k + k / 2           
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(block_steps, block_means, marker="o")

    ax.set_title("Training loss (mean per 100 steps)")

    ax.set_xlabel("Training step")
    ax.set_ylabel("Training loss (cross-entropy)")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig) 
    print("saved", out)


if __name__ == "__main__":
    import json
    with open("checkpoints/gpt2-blog-baseline/train_loss.json", "r") as f:
        step_losses = json.load(f)["step_loss"]
    plot_loss(step_losses, out="checkpoints/gpt2-blog-baseline/loss.png")