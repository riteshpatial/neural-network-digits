// The neural network itself. Same maths as forward() in train.py.
// `model` is MODEL (digits) or LETTERS_MODEL (letters).

const sigmoid = (z) => 1 / (1 + Math.exp(-z));

function softmax(scores) {
  const biggest = Math.max(...scores);
  const e = scores.map((z) => Math.exp(z - biggest));
  const total = e.reduce((sum, v) => sum + v, 0);
  return e.map((v) => v / total);
}

// Takes 784 pixels and returns the activations of every layer:
// [pixels, hidden layer 1, hidden layer 2, outputs]
function forward(pixels, model) {
  const activations = [pixels];

  model.weights.forEach((w, layer) => {
    const input = activations[layer];

    // Each neuron: add up (input x weight), then add the bias
    const scores = model.biases[layer].map((bias, to) =>
      input.reduce((sum, value, from) => sum + value * w[from][to], bias));

    const isLast = layer === model.weights.length - 1;
    activations.push(isLast ? softmax(scores) : scores.map(sigmoid));
  });

  return activations;
}
