from model import BaseLineFMNISTModel 
from data import corrupt_mnist
import torch
import typer
import matplotlib.pyplot as plt 
app = typer.Typer()


@app.command()
def train(lr: float = 1e-3) -> torch.nn.Module:
    """Train a model on MNIST."""
    print("Training day and night")
    print(lr)
    model = BaseLineFMNISTModel()
    train_set, _ = corrupt_mnist()

    epochs = 10
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    losses = []
    for epoch in range(epochs):
        for images, targets in train_set:
            optimizer.zero_grad()
            outputs = model(images) 
            loss = loss_fn(outputs, targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    plt.plot(losses)
    plt.xlabel("Batch number")
    plt.ylabel("Loss")
    plt.title("Training Loss over Time")
    plt.show() 
    torch.save(model.state_dict(), "model.pth")
    return model



@app.command()
def evaluate(model_checkpoint: str) -> None:
    """Evaluate a trained model."""
    print("Evaluating like my life depends on it")
    print(model_checkpoint)
    model = BaseLineFMNISTModel()
    model.load_state_dict(torch.load(model_checkpoint))
    model.eval()
    _, test_set = corrupt_mnist()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, targets in test_set:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    accuracy = 100 * correct / total
    print(f"Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    app()