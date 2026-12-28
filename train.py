"""
Train a small neural network to read handwriting, using only NumPy.

Digits:   784 pixels -> 16 neurons -> 16 neurons -> 10 outputs (0-9)
Letters:  784 pixels -> 64 neurons -> 32 neurons -> 26 outputs (A-Z)

Run:      python train.py            trains digits,  writes web/model.js
          python train.py letters    trains letters, writes web/model-letters.js
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

from get_letters import download_letters

HERE = Path(__file__).parent
DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DATA_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"

# Settings you can play with
TASKS = {
    "digits": {
        "layers": [784, 16, 16, 10],
        "data": HERE / "data" / "mnist.npz",
        "model": HERE / "web" / "model.js",
        "js_name": "MODEL",
    },
    # 26 letters are harder to tell apart than 10 digits, so this network is bigger
    "letters": {
        "layers": [784, 64, 32, 26],
        "data": HERE / "data" / "emnist-letters.npz",
        "model": HERE / "web" / "model-letters.js",
        "js_name": "LETTERS_MODEL",
    },
}
EPOCHS = 30            # how many times we go through all the images
BATCH_SIZE = 32        # how many images we look at before each update
LEARNING_RATE = 0.5    # how big each update step is


# ---------- 1. Data ----------

def download_digits(path):
    print("Downloading MNIST (about 11 MB)...")
    path.parent.mkdir(exist_ok=True)
    content = urllib.request.urlopen(DATA_URL, timeout=60).read()
    if hashlib.sha256(content).hexdigest() != DATA_SHA256:
        raise SystemExit("The downloaded file is damaged. Please run again.")
    path.write_bytes(content)


def load_data(task):
    """Download the images once, then return them as numbers between 0 and 1."""
    path = TASKS[task]["data"]
    if not path.exists():
        download_letters(path) if task == "letters" else download_digits(path)

    with np.load(path) as data:
        # Each image is 28x28. We flatten it into one row of 784 numbers.
        x_train = data["x_train"].reshape(-1, 784) / 255.0
        x_test = data["x_test"].reshape(-1, 784) / 255.0
        return x_train, data["y_train"], x_test, data["y_test"]


# ---------- 2. Network ----------

def sigmoid(z):
    """Squash any number into the range 0 to 1."""
    return 1 / (1 + np.exp(-z))


def softmax(z):
    """Turn the scores into probabilities that add up to 1."""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def create_network(rng, layers):
    """Start with small random weights and zero biases."""
    weights, biases = [], []
    for n_in, n_out in zip(layers[:-1], layers[1:]):
        weights.append(rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_out)))
        biases.append(np.zeros(n_out))
    return weights, biases


def forward(x, weights, biases):
    """Pass images through the network. Returns the activations of every layer."""
    activations = [x]
    last = len(weights) - 1
    for i, (w, b) in enumerate(zip(weights, biases)):
        z = activations[-1] @ w + b
        activations.append(softmax(z) if i == last else sigmoid(z))
    return activations


# ---------- 3. Learning ----------

def train_step(x, y, weights, biases, learning_rate):
    """One round of backpropagation on a small batch of images."""
    activations = forward(x, weights, biases)

    # The correct answer as one number per output, e.g. 3 -> [0,0,0,1,0,0,0,0,0,0]
    target = np.eye(activations[-1].shape[1])[y]

    # Error at the output layer (softmax + cross-entropy gives this simple form)
    error = activations[-1] - target

    # Walk backwards through the layers
    for i in reversed(range(len(weights))):
        a = activations[i]
        weight_change = a.T @ error / len(x)
        bias_change = error.mean(axis=0)

        if i > 0:
            # Pass the error back. a * (1 - a) is the slope of sigmoid.
            # This must use the old weights, so it comes before the update.
            error = (error @ weights[i].T) * a * (1 - a)

        weights[i] -= learning_rate * weight_change
        biases[i] -= learning_rate * bias_change


def accuracy(x, y, weights, biases):
    guesses = forward(x, weights, biases)[-1].argmax(axis=1)
    return (guesses == y).mean()


# ---------- 4. Save for the web page ----------

def save_model(task, weights, biases, test_accuracy, x_test, y_test):
    # Example buttons: the first test image of each class that the network reads correctly
    guesses = forward(x_test, weights, biases)[-1].argmax(axis=1)
    samples = [x_test[np.argmax((y_test == c) & (guesses == c))] for c in range(len(biases[-1]))]
    model = {
        "accuracy": round(float(test_accuracy), 4),
        "weights": [w.round(4).tolist() for w in weights],
        "biases": [b.round(4).tolist() for b in biases],
        "samples": [s.round(2).tolist() for s in samples],
    }
    text = json.dumps(model, separators=(",", ":"))
    name = TASKS[task]["js_name"]
    TASKS[task]["model"].write_text(f"// Made by train.py. Do not edit.\nconst {name} = {text};\n")


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "digits"
    if task not in TASKS:
        raise SystemExit(f"Unknown task '{task}'. Choose: {', '.join(TASKS)}")

    rng = np.random.default_rng(42)
    x_train, y_train, x_test, y_test = load_data(task)
    weights, biases = create_network(rng, TASKS[task]["layers"])

    for epoch in range(1, EPOCHS + 1):
        # Take smaller steps as training goes on, so the network settles down
        learning_rate = LEARNING_RATE * (1 - (epoch - 1) / EPOCHS)

        order = rng.permutation(len(x_train))
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            train_step(x_train[batch], y_train[batch], weights, biases, learning_rate)

        print(f"Epoch {epoch:2}/{EPOCHS}  "
              f"train {accuracy(x_train, y_train, weights, biases):.2%}")

    # The test images were never used for learning, so this is the honest score
    test_accuracy = accuracy(x_test, y_test, weights, biases)
    print(f"\nTest accuracy: {test_accuracy:.2%}")
    save_model(task, weights, biases, test_accuracy, x_test, y_test)
    print(f"Saved {TASKS[task]['model']}")


if __name__ == "__main__":
    main()
