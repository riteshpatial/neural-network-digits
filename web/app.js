// Drawing pad + live picture of the network.

const BLUE = "25,195,230";
const RED = "255,75,43";

// links: how many of the strongest links to draw per neuron, for each pair of layers.
//        Drawing all of them would hide everything.
// box, centre: how the training images were made. The drawing must be prepared the same way.
const MODES = {
  digits: {
    model: MODEL, labels: [..."0123456789"], title: "Draw a digit", says: "This is a", first: 3,
    links: [8, 16, 16], box: 20, centre: "weight",
  },
  letters: {
    model: LETTERS_MODEL, labels: [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ"], title: "Draw a letter", says: "This is", first: 0,
    links: [3, 8, 10], box: 24, centre: "middle",
  },
};
let mode = MODES.digits;
let sizes = [784, 16, 16, 10];   // neurons per layer, set again by setMode()

const pad = document.getElementById("pad");
const padCtx = pad.getContext("2d", { willReadFrequently: true });
const net = document.getElementById("network");
const netCtx = net.getContext("2d");
const result = document.getElementById("result");
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const blank = () => sizes.map((n) => new Array(n).fill(0));
let target = blank();   // what the network calculated
let shown = blank();    // what is on screen, it moves smoothly towards target


// ---------- 1. Drawing pad ----------

let lastPoint = null;

function padPoint(event) {
  const box = pad.getBoundingClientRect();
  return {
    x: (event.clientX - box.left) * pad.width / box.width,
    y: (event.clientY - box.top) * pad.height / box.height,
  };
}

function drawLine(from, to) {
  padCtx.strokeStyle = "#fff";
  padCtx.lineWidth = 22;
  padCtx.lineCap = "round";
  padCtx.beginPath();
  padCtx.moveTo(from.x, from.y);
  padCtx.lineTo(to.x, to.y);
  padCtx.stroke();
}

pad.addEventListener("pointerdown", (event) => {
  pad.setPointerCapture(event.pointerId);
  lastPoint = padPoint(event);
  drawLine(lastPoint, lastPoint);
  predict(readPad());
});

pad.addEventListener("pointermove", (event) => {
  if (!lastPoint) return;
  const point = padPoint(event);
  drawLine(lastPoint, point);
  lastPoint = point;
  predict(readPad());
});

const stopDrawing = () => { lastPoint = null; };
pad.addEventListener("pointerup", stopDrawing);
pad.addEventListener("pointercancel", stopDrawing);

function clearPad() {
  padCtx.clearRect(0, 0, pad.width, pad.height);
}

document.getElementById("clear").addEventListener("click", () => {
  clearPad();
  predict(null);
});


// ---------- 2. Turn the drawing into 28x28 pixels ----------
// Digits (MNIST) fit in a 20x20 box and are centred by weight inside 28x28.
// Letters (EMNIST) fit in a 24x24 box and are centred by their edges.
// We do the same, otherwise the network sees something it never learned.

const small = document.createElement("canvas");
small.width = small.height = 28;
const smallCtx = small.getContext("2d", { willReadFrequently: true });

function readPad() {
  const size = pad.width;
  const data = padCtx.getImageData(0, 0, size, size).data;
  let left = size, right = -1, top = size, bottom = -1;
  let total = 0, sumX = 0, sumY = 0;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const ink = data[(y * size + x) * 4 + 3];
      if (ink < 20) continue;
      left = Math.min(left, x);  right = Math.max(right, x);
      top = Math.min(top, y);    bottom = Math.max(bottom, y);
      total += ink;  sumX += ink * x;  sumY += ink * y;
    }
  }
  if (total === 0) return null;

  const width = right - left + 1;
  const height = bottom - top + 1;
  const scale = mode.box / Math.max(width, height);
  const byWeight = mode.centre === "weight";
  const x = 14 - (byWeight ? sumX / total - left : width / 2) * scale;
  const y = 14 - (byWeight ? sumY / total - top : height / 2) * scale;

  smallCtx.clearRect(0, 0, 28, 28);
  smallCtx.imageSmoothingQuality = "high";
  smallCtx.drawImage(pad, left, top, width, height, x, y, width * scale, height * scale);

  const out = smallCtx.getImageData(0, 0, 28, 28).data;
  return Array.from({ length: 784 }, (_, i) => out[i * 4 + 3] / 255);
}


// ---------- 3. Ask the network ----------

function predict(pixels) {
  if (!pixels) {
    target = blank();
    result.textContent = "Use your mouse or finger.";
    return;
  }
  target = forward(pixels, mode.model);
  const outputs = target[3];
  const best = outputs.indexOf(Math.max(...outputs));
  result.innerHTML = `${mode.says} <strong>${mode.labels[best]}</strong><br>${percent(outputs[best])} sure`;
}

// Rounded down, so 99.9% never shows as a false "100%"
const percent = (value) => `${Math.floor(value * 100)}%`;

function showSample(index) {
  const pixels = mode.model.samples[index];
  const image = smallCtx.createImageData(28, 28);
  pixels.forEach((value, i) => image.data.set([255, 255, 255, value * 255], i * 4));
  smallCtx.putImageData(image, 0, 0);
  clearPad();
  padCtx.drawImage(small, 0, 0, pad.width, pad.height);
  predict(pixels);
}

// Switch between digits and letters: other network, other example buttons
function setMode(name) {
  mode = MODES[name];
  sizes = [784, ...mode.model.biases.map((layer) => layer.length)];
  target = blank();
  shown = blank();

  document.querySelectorAll("#modes button").forEach((button) => {
    button.setAttribute("aria-pressed", button.dataset.mode === name);
  });
  document.getElementById("title").textContent = mode.title;
  document.getElementById("about").textContent =
    `784 pixels, layers of ${sizes[1]} and ${sizes[2]} neurons, ${sizes[3]} outputs. ` +
    `It read ${(mode.model.accuracy * 100).toFixed(1)}% of ` +
    `${name === "letters" ? "20,800" : "10,000"} test images correctly.`;

  const samples = document.getElementById("samples");
  samples.classList.toggle("many", mode.labels.length > 10);
  samples.replaceChildren(...mode.labels.map((label, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", () => showSample(index));
    return button;
  }));
  showSample(mode.first);
}

document.querySelectorAll("#modes button").forEach((button) => {
  button.addEventListener("click", () => setMode(button.dataset.mode));
});


// ---------- 4. Draw the network ----------

let W = 0, H = 0;

function resize() {
  const ratio = window.devicePixelRatio || 1;
  W = net.clientWidth;
  H = net.clientHeight;
  net.width = W * ratio;
  net.height = H * ratio;
  netCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
  drawNetwork(performance.now());   // resizing wipes the canvas, so draw again
}

// Where a neuron sits on screen. Layer 0 is the slanted 28x28 image.
function position(layer, i) {
  if (layer === 0) {
    const row = Math.floor(i / 28);
    const col = i % 28;
    return {
      x: W * (0.02 + 0.15 * col / 28),
      y: H * (0.20 + 0.68 * row / 28 - 0.10 * col / 28),
    };
  }
  const x = [0, 0.42, 0.66, 0.86][layer] * W;
  return { x, y: H / 2 + spacing(layer) * (i + 0.5 - sizes[layer] / 2) };
}

// Distance between two neurons in the same layer
function spacing(layer) {
  const share = sizes[layer] > 10 ? 0.92 : 0.80;
  return share * H / sizes[layer];
}

// The links worth drawing between two layers, with strength from 0 to 1.
// strength = activation x weight, which is what the next neuron really receives.
function getLinks(layer) {
  const links = [];
  for (let to = 0; to < sizes[layer + 1]; to++) {
    let group = [];
    shown[layer].forEach((value, from) => {
      if (value < 0.02) return;
      const weight = mode.model.weights[layer][from][to];
      group.push({ from, to, layer, positive: weight > 0, strength: Math.abs(value * weight) });
    });
    const most = mode.links[layer];
    if (group.length > most) group = group.sort((a, b) => b.strength - a.strength).slice(0, most);
    links.push(...group);
  }
  const strongest = Math.max(0.001, ...links.map((link) => link.strength));
  links.forEach((link) => { link.strength /= strongest; });
  return links;
}

function drawLink(link, time) {
  const a = position(link.layer, link.from);
  const b = position(link.layer + 1, link.to);
  const color = link.positive ? BLUE : RED;

  // Fade links in and out together with the neuron they start from
  const fade = Math.min(1, shown[link.layer][link.from] * 2);
  netCtx.strokeStyle = `rgba(${color},${(0.06 + 0.8 * link.strength) * fade})`;
  netCtx.lineWidth = 0.5 + 3.5 * link.strength;
  netCtx.beginPath();
  netCtx.moveTo(a.x, a.y);
  netCtx.lineTo(b.x, b.y);
  netCtx.stroke();

  // A small light that travels along the strong links
  if (link.strength > 0.35 && !reduceMotion) {
    const t = (time / 1400 + link.from * 0.37 + link.to * 0.21) % 1;
    netCtx.fillStyle = `rgba(255,255,255,${0.9 * fade})`;
    netCtx.beginPath();
    netCtx.arc(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, 2, 0, Math.PI * 2);
    netCtx.fill();
  }
}

function drawInputImage() {
  const w = W * 0.15 / 28;
  const h = H * 0.68 / 28;
  const slant = H * 0.10 / 28;
  shown[0].forEach((value, i) => {
    const { x, y } = position(0, i);
    const grey = Math.round(22 + 233 * value);
    netCtx.fillStyle = `rgb(${grey},${grey},${grey})`;
    netCtx.beginPath();
    netCtx.moveTo(x, y);
    netCtx.lineTo(x + w * 0.85, y - slant * 0.85);
    netCtx.lineTo(x + w * 0.85, y - slant * 0.85 + h * 0.85);
    netCtx.lineTo(x, y + h * 0.85);
    netCtx.fill();
  });
}

function drawNeurons(layer) {
  const normal = Math.max(5, Math.min(W * 0.017, H * 0.021));
  const radius = Math.min(normal, spacing(layer) * 0.42);   // smaller when there are many
  const best = shown[layer].indexOf(Math.max(...shown[layer]));

  shown[layer].forEach((value, i) => {
    const { x, y } = position(layer, i);
    const grey = Math.round(20 + 235 * value);
    netCtx.fillStyle = `rgb(${grey},${grey},${grey})`;
    netCtx.strokeStyle = "#8a8a8a";
    netCtx.lineWidth = 1;
    netCtx.beginPath();
    netCtx.arc(x, y, radius, 0, Math.PI * 2);
    netCtx.fill();
    netCtx.stroke();

    if (layer === 3) {
      const isBest = i === best && value > 0.2;
      const size = Math.min(16, spacing(layer) * 0.85);
      netCtx.fillStyle = isBest ? "#fff" : "#a3a3a3";
      netCtx.font = `${isBest ? "700 24px" : `${size}px`} "Segoe UI", sans-serif`;
      netCtx.textBaseline = "middle";
      netCtx.fillText(mode.labels[i], x + radius + 8, y);
      if (isBest && W > 560) {
        netCtx.font = '15px "Segoe UI", sans-serif';
        netCtx.fillText(percent(value), x + radius + 30, y);
      }
    }
  });
}

function drawNetwork(time) {
  netCtx.clearRect(0, 0, W, H);
  drawInputImage();
  for (let layer = 0; layer < 3; layer++) {
    getLinks(layer)
      .sort((a, b) => a.strength - b.strength)   // strong links on top
      .forEach((link) => drawLink(link, time));
  }
  for (let layer = 1; layer < 4; layer++) drawNeurons(layer);
}

function frame(time) {
  const speed = reduceMotion ? 1 : 0.18;
  shown = shown.map((layer, l) =>
    layer.map((value, i) => value + (target[l][i] - value) * speed));
  drawNetwork(time);
  requestAnimationFrame(frame);
}

new ResizeObserver(resize).observe(net);
resize();
setMode("digits");
requestAnimationFrame(frame);
