import torch
from torch.utils.data import TensorDataset, DataLoader


def corrupt_mnist(batch_size: int = 64):
    """Return train and test dataloaders for corrupt MNIST.

    This concatenates per-shard tensors, ensures a channel dimension,
    and returns DataLoader objects that yield batches of shape
    `(batch, 1, H, W)` and targets with `torch.long` dtype.
    """
    train_images = [torch.load(f"./corruptmnist_v1/train_images_{i}.pt") for i in range(6)]
    train_targets = [torch.load(f"./corruptmnist_v1/train_target_{i}.pt") for i in range(6)]
    train_images = torch.cat(train_images, dim=0)
    train_targets = torch.cat(train_targets, dim=0)

    # add channel dim and ensure types
    train_images = train_images.unsqueeze(1).float()
    train_targets = train_targets.long()

    test_images = torch.load("./corruptmnist_v1/test_images.pt")
    test_targets = torch.load("./corruptmnist_v1/test_target.pt")
    test_images = test_images.unsqueeze(1).float()
    test_targets = test_targets.long()

    train_ds = TensorDataset(train_images, train_targets)
    test_ds = TensorDataset(test_images, test_targets)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    return train_loader, test_loader