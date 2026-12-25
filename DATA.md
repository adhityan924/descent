# Reading the experiment

Both optimizers classified 35 of 36 held-out wines correctly after 100 updates. Momentum reached a lower training loss much sooner. Its one mistake was more confident. The test loss penalizes that mistake more heavily, so the faster optimizer finished with a **higher test loss** on this split.

| Model | Training loss at step 10 | Training loss at 100 | Validation loss at 100 | Test loss at 100 | Test correct |
|---|---:|---:|---:|---:|---:|
| Gradient descent | 0.5704 | 0.0879 | 0.0957 | 0.1542 | 35 / 36 |
| Momentum | 0.1548 | 0.0055 | 0.0146 | 0.1711 | 35 / 36 |
| Linear reference | | | | 0.1519 | 34 / 36 |

Look at source row 69, counting from one. It belongs to cultivar 2. Both networks chose cultivar 3. Gradient descent assigned 15.27% probability to the true class. Momentum assigned only 0.38%. The cross-entropy contribution of one example is the negative natural logarithm of the true class probability. Accuracy only checks which class had the largest probability.

These numbers describe one small dataset and one split. A single missed wine moves test accuracy by 2.78 percentage points. The experiment cannot establish that one method is best in general. A stronger comparison would repeat the protocol across splits and initializations, reserving fresh data for any follow-up model selection.

## Data and evaluation

Aeberhard, S. & Forina, M. (1992). [Wine](https://doi.org/10.24432/C5PC7J). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 178 source rows each contain a cultivar label and 13 chemical measurements. The original [data file](https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data) is preserved in data/wine.data. The derived results are in web/run.json.

1. Reject invalid dimensions, nonfinite measurements and unexpected class counts. Shuffle within each class with Python seed 42. Reserve one fifth per class, rounded to the nearest row, for test and the same counts for validation. This gives 106 training rows, 36 validation rows and 36 test rows. Each held-out group has 12, 14 and 10 wines from the three classes.
2. Fit the mean and population standard deviation of each column on the training rows alone. Use these values to center and scale all three groups.
3. Start both networks with the same random weights. In each layer draw uniformly from `[-b, b]` where `b = sqrt(6 / (inputs + outputs))`. Use seed 7 and zero biases. The 13 inputs feed eight tanh units and three softmax outputs. There are 139 learned parameters including biases.
4. Compute the gradient of mean cross-entropy over all training rows by backpropagation. Update velocity with `v = beta * v - 0.08 * gradient`, then add velocity to the parameters. Start velocity at zero. Beta is 0 for gradient descent and 0.9 for momentum. Both take the same first step. The linear comparison uses one softmax layer, zero initial parameters and gradient descent at the same rate.
5. Record initial and post-update metrics using actual parameters. Stop after 100 updates, independent of validation performance. Report the final models on the held-out test rows. The report stays fixed when replaying earlier steps. Matrix rows are actual classes and columns are predicted classes. Confidence is the predicted class probability.

## What the landscape represents

The origin is the shared starting vector. The first unit axis points toward the final momentum vector. The second is the largest remaining displacement from either trajectory after subtracting its projection onto the first axis, normalized to unit length. For a point on this plane the weights are `origin + a * axis1 + b * axis2`. The saved grid holds mean training loss evaluated at 41 by 41 points on this plane. The endpoints have surrounding space to show local slopes.

The two paths use orthogonal projections onto that same plane. An intermediate projected point can have a different loss from its actual 139-dimensional parameter vector. Read the curves and metrics for measured performance. The mesh only shows a slice.

## Reproduction

Follow [README.md](README.md). The tests check partition integrity, scaling, softmax stability, central differences for all 139 network and 42 linear parameters, projection endpoints, sampled grid cells, test reports and reproduction of the saved experiment to numerical tolerance.
