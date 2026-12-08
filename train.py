import torch

from utils.timer import timer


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
