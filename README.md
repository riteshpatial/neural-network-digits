# Digit Network

**Live demo:** https://neural-network-digits.vercel.app

Draw a digit or a letter and watch a small neural network recognise it, live in the browser.
The network is written from scratch with NumPy. No TensorFlow or PyTorch.

| Mode | Network | Test accuracy | Tested on |
|---|---|---|---|
| Digits 0-9 | 784, 16, 16, 10 | **95.7%** | 10,000 MNIST images |
| Letters A-Z | 784, 64, 32, 26 | **88.4%** | 20,800 EMNIST images |

The networks never saw the test images during training.

## Run it

Open the live demo above, or open `web/index.html` in a browser. Both trained models are already included.

To train them again:

```
pip install -r requirements.txt
python train.py            # digits
python train.py letters    # letters
```

The first run downloads the images (11 MB for digits, 36 MB for letters).

## How it works

This is the digits network. The letters network works the same way, only bigger.

```
784 pixels  ->  16 neurons  ->  16 neurons  ->  10 outputs
(28 x 28)       (sigmoid)       (sigmoid)       (softmax)
```

1. **Input.** The drawing is shrunk to 28 x 28 pixels. Each pixel is a number from 0 (black) to 1 (white).
2. **Forward pass.** Each neuron multiplies its inputs by weights, adds a bias, and squashes the total to a value between 0 and 1.
3. **Output.** Softmax turns the last 10 scores into probabilities. The highest one is the answer.
4. **Training.** The network guesses, measures its error, and backpropagation adjusts every weight a little. This repeats over 60,000 images, 30 times.

In the picture, line thickness is `activation x weight`: how much one neuron really affects the next.
Only the strongest links per neuron are drawn, because all of them would hide everything.

## Files

| File | What it does |
|---|---|
| `train.py` | Loads data, trains the network, saves the weights |
| `get_letters.py` | Downloads the letter images from NIST |
| `web/network.js` | The same forward pass in JavaScript |
| `web/app.js` | Drawing pad and network animation |
| `web/model.js` | Learned weights for digits (made by `train.py`) |
| `web/model-letters.js` | Learned weights for letters (made by `train.py letters`) |

## Limits

- Each mode knows only its own symbols. Draw a face and it will still pick a digit or letter, sometimes with high confidence.
- Capital and small letters count as the same letter, so both "a" and "A" give **A**.
- The most common letter mistakes are I with L, and G with Q.

## Ideas to try

- Change the digits `layers` in `train.py` to `[784, 32, 16, 10]` and see if accuracy goes up.
- Plot the training loss after each epoch.
- Make a confusion matrix to see which digits get mixed up.
