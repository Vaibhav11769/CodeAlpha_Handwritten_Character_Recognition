import argparse

import numpy as np
import torch
from sklearn.datasets import load_digits, fetch_openml
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def images(mnist):
    if mnist:
        x, y = fetch_openml(data_id=554, as_frame=False, return_X_y=True)
        x = x.reshape(-1, 1, 28, 28).astype("float32") / 255
        y = y.astype("int64")
        return x[:60000], x[60000:], y[:60000], y[60000:]

    x, y = load_digits(return_X_y=True)
    x = x.reshape(-1, 1, 8, 8).astype("float32") / 16
    return train_test_split(x, y.astype("int64"), stratify=y, random_state=42, test_size=0.2)


def train(mnist=False):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    x, test, y, truth = images(mnist)
    batches = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                         batch_size=64, shuffle=True)
    side = x.shape[-1] // 4
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * side ** 2, 64), nn.ReLU(), nn.Linear(64, 10)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(5 if mnist else 25):
        for batch, labels in batches:
            optimizer.zero_grad()
            loss = loss_fn(model(batch), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(b).argmax(1) for b in torch.from_numpy(test).split(128)]).numpy()
    print(classification_report(truth, pred, digits=4))
    errors = confusion_matrix(truth, pred)
    print(errors)
    np.fill_diagonal(errors, 0)
    a, b = np.unravel_index(errors.argmax(), errors.shape)
    print(f"Most common error: {a} read as {b} ({errors[a,b]} times)")
    torch.save(model.state_dict(), "mnist.pt" if mnist else "digits.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mnist", action="store_true")
    train(parser.parse_args().mnist)
