# Descent

An interactive replay of two neural network training runs on the UCI Wine dataset. See [plan](PLAN.md) and [design](DESIGN.md).

![A projected training path next to measured learning curves](docs/training.jpg)

## What to try

1. Drag the surface or press the arrow keys while it has focus. Switch to 2D to see the path from above.
2. Move the epoch slider to 10. Select gradient descent, then momentum. Training loss at that point drops from 0.5704 to 0.1548 when you change runs. The weights at initialization and the training samples are identical.
3. Select Accuracy and advance to epoch 100. Then open [Evaluation](docs/evaluation.jpg). Both networks got 35 of 36 test samples right. Look at the confidence on row 69. The more confident error helps explain why momentum finished with the higher test loss. The linear baseline missed two samples but had the lowest average test loss.

## What was measured

Python implements a 13-input, eight-hidden-unit classifier with three outputs, backpropagation and a linear comparison model. The browser replays saved runs offline. Changing the view never retrains the model. The training and validation curves use all 139 parameters. The mesh samples a plane through those weights, with square root scaling for height and color. A plotted position can have a different loss from the full model. The path remains visible through the mesh as you rotate it.

The [experiment notes](DATA.md) explain the split, initialization, numerical checks and limits. See also the [mobile view](docs/mobile.jpg) and [Geist font license](web/geist.LICENSE.txt).

## Run

From this directory, run `python3 -m http.server 3037 --bind 127.0.0.1 --directory web` and open [Descent](http://127.0.0.1:3037/). Stop with Control-C.

## Reproduce and test

The original input is [wine.data](https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data). To retrieve it, use `curl -fsSL https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data -o data/wine.data`. Use `python3 train.py` to reproduce the experiment. Run `python3 -m unittest -v` and `node --test surface.test.mjs`. No package installation or build required.

Aeberhard, S. & Forina, M. (1992). [Wine](https://doi.org/10.24432/C5PC7J). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project standardizes the measurements and derives training metrics and visualizations.
