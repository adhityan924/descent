# Descent

A reviewer can see how a neural network learns from 13 chemical measurements to classify three wine cultivars. Compare gradient descent and momentum with the same data, starting weights and learning rate. Does faster convergence generalize?

1. Document sources, UI and evaluation. Use the [UCI Wine data](https://archive.ics.uci.edu/dataset/109/wine) locally in data/wine.data. No remote runtime.
2. train.py computes forward propagation, backpropagation, a linear softmax baseline, held-out evaluation and a loss slice using Python's standard library. Save deterministic results in web/run.json. Validate gradients, split integrity, projection and outputs in test_train.py. Document assumptions in DATA.md.
3. web/index.html, style.css and app.js control a linked epoch slider, playback, optimizer selector, loss chart, test report and method. web/surface.mjs draws a rotatable slice in canvas. Test projection display via surface.test.mjs.
4. Check the real browser on desktop and phone. Confirm metric changes, class errors, camera, keyboard and playback. Save screenshots, verification and a local archive.

```mermaid
flowchart LR
  A[UCI Wine] --> B[Stratified split]
  B --> C[Scale from training set]
  C --> D[Two neural network runs]
  C --> L[Linear baseline]
  D --> E[Training and validation history]
  D --> F[Final test predictions]
  L --> F
  D --> G[Training loss on shared plane]
  E --> H[Static browser replay]
  F --> H
  G --> H
```

## Data contract

[run.json](web/run.json) contains the split counts, class labels, learning rate, momentum coefficient, linear baseline, two runs and a grid of losses.

| Field | Meaning |
| --- | --- |
| history | Epochs 0 through 100. Each row includes loss and accuracy for training and validation, plus normalized plane coordinates x and y. |
| test | Final accuracy, loss, confusion matrix and misclassifications. Matrix rows are true classes and columns are predictions. Error records carry the original one-based row number and zero-based class indices. |
| grid | 41 by 41 training loss samples on a common plane. The x coordinate selects a column and y selects a row. |

The replay displays actual metrics separately from the projected path. See [the experiment](DATA.md) for the projection, loss function and split.

## Local verification

Seven Python tests and five JavaScript tests passed. The numerical tests checked 181 derivatives across the two architectures. The viewer checks each confusion matrix against the held-out class counts and error list before displaying accuracy.

Previous browser checks covered rotation, reset, 2D, chart selection, keyboard controls, playback through epoch 100 and widths from 320 to 1,440 pixels. Switching optimizers retained the epoch. Both final reports identified the error on row 69. See [training](docs/training.jpg), [evaluation](docs/evaluation.jpg) and [mobile](docs/mobile.jpg). These captures predate the stricter validation checks.

## Studio pass

Use a mineral navy and copper palette on uncoated ivory. Flatten the competing gradients. Let the 3D mesh unfold into the overhead projection and back while the true measured chart, controls and labels stay fixed. The epoch must survive each change. Check the error matrix as well.
