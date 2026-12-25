"""Reproduce the two Wine training runs and a shared slice of their loss."""

import json
import math
import random
from pathlib import Path
from statistics import fmean, pstdev


ROOT = Path(__file__).resolve().parent
FEATURES, HIDDEN, CLASSES = 13, 8, 3
STEPS, RATE, MOMENTUM = 100, 0.08, 0.9
LABELS = ["Cultivar 1", "Cultivar 2", "Cultivar 3"]


def split(path=ROOT / "data/wine.data"):
    groups = [[] for _ in LABELS]
    for row, line in enumerate(path.read_text().splitlines(), 1):
        label, *values = line.split(",")
        target = int(label) - 1
        x = list(map(float, values))
        if (not 0 <= target < CLASSES or len(x) != FEATURES
                or not all(map(math.isfinite, x))):
            raise ValueError(f"Invalid measurement on row {row}")
        groups[target].append((row, target, x))
    if list(map(len, groups)) != [59, 71, 48]:
        raise ValueError("Unexpected Wine sample counts")

    rng = random.Random(42)
    train, validation, test = [], [], []
    for group in groups:
        rng.shuffle(group)
        n = round(len(group) / 5)
        test.extend(group[:n])
        validation.extend(group[n:2*n])
        train.extend(group[2*n:])
    return train, validation, test


def scale(train, validation, test):
    columns = list(zip(*(x for _, _, x in train)))
    means, stds = list(map(fmean, columns)), list(map(pstdev, columns))
    if min(stds) == 0:
        raise ValueError("Constant training feature")

    def normalize(x):
        return [(v - m) / s for v, m, s in zip(x, means, stds)]

    return [[(row, target, normalize(x)) for row, target, x in group]
            for group in (train, validation, test)]


def initial_weights():
    rng = random.Random(7)
    weights = []
    for inputs, outputs in ((FEATURES, HIDDEN), (HIDDEN, CLASSES)):
        bound = math.sqrt(6 / (inputs + outputs))
        for _ in range(outputs):
            weights.extend(rng.uniform(-bound, bound) for _ in range(inputs))
            weights.append(0.0)
    return weights


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def evaluate(weights, samples, *, linear=False, gradient=None, report=False):
    offset = 0 if linear else (FEATURES + 1) * HIDDEN
    width = (FEATURES if linear else HIDDEN) + 1
    inputs = [weights[i:i+FEATURES+1] for i in range(0, offset, FEATURES+1)]
    outputs = [weights[i:i+width] for i in range(offset, len(weights), width)]
    loss, correct = 0.0, 0
    if report:
        matrix = [[0] * CLASSES for _ in LABELS]
        errors = []
    for row, target, x in samples:
        features = x + [1.0]
        hidden = features if linear else [math.tanh(dot(w, features)) for w in inputs] + [1.0]
        logits = [dot(w, hidden) for w in outputs]
        predicted = max(range(CLASSES), key=logits.__getitem__)
        peak = logits[predicted]
        exp = [math.exp(v - peak) for v in logits]
        total = sum(exp)
        loss += (peak - logits[target]) + math.log(total)
        correct += predicted == target
        if report:
            matrix[target][predicted] += 1
            if predicted != target:
                errors.append(dict(row=row, actual=target, predicted=predicted,
                                   confidence=1 / total))
        if gradient is not None:
            delta = [v / total - (k == target) for k, v in enumerate(exp)]
            for k, d in enumerate(delta):
                for j, h in enumerate(hidden):
                    gradient[offset + k*width + j] += d*h
            if not linear:
                for j in range(HIDDEN):
                    error = sum(d*w[j] for d, w in zip(delta, outputs))
                    dh = error * (1 - hidden[j]**2)
                    for i, v in enumerate(features):
                        gradient[j*(FEATURES+1) + i] += dh*v

    n = len(samples)
    if gradient is not None:
        gradient[:] = [g/n for g in gradient]
    metrics = dict(loss=loss/n, accuracy=correct/n)
    if report:
        metrics.update(matrix=matrix, errors=errors)
    return metrics


def fit(train, validation, momentum=0.0, *, linear=False):
    weights = [0.0] * ((FEATURES+1)*CLASSES) if linear else initial_weights()
    velocity = [0.0] * len(weights)
    path, history = [], []
    for step in range(STEPS+1):
        gradient = [0.0] * len(weights)
        metrics = evaluate(weights, train, gradient=gradient, linear=linear)
        val = evaluate(weights, validation, linear=linear)
        history.append(dict(metrics, valLoss=val["loss"], valAccuracy=val["accuracy"]))
        path.append(weights)
        if step < STEPS:
            velocity = [momentum*v - RATE*g for v, g in zip(velocity, gradient)]
            weights = [w + v for w, v in zip(weights, velocity)]
    return path, history


def difference(a, b):
    return [x-y for x, y in zip(a, b)]


def unit(v):
    length = math.sqrt(dot(v, v))
    if length < 1e-12:
        raise ValueError("The history does not span two directions")
    return [x/length for x in v]


def plane(paths):
    origin = paths[1][0]
    u = unit(difference(paths[1][-1], origin))
    offsets = [difference(w, origin) for path in paths for w in path]
    xs = [dot(d, u) for d in offsets]
    residuals = [difference(d, [x*a for a in u]) for x, d in zip(xs, offsets)]
    v = unit(max(residuals, key=lambda r: dot(r, r)))
    ys = [dot(d, v) for d in offsets]
    x_span = max(xs) - min(xs)
    x_start, width = min(xs) - 0.2*x_span, 1.4*x_span
    height = max(width, 1.5*(max(ys) - min(ys)))
    y_start = (max(ys) + min(ys) - height) / 2

    def project(weights):
        d = difference(weights, origin)
        return (dot(d, u) - x_start) / width, (dot(d, v) - y_start) / height

    def restore(x, y):
        a, b = x_start + x*width, y_start + y*height
        return [w + a*i + b*j for w, i, j in zip(origin, u, v)]

    return project, restore


def experiment():
    train, validation, test = scale(*split())
    baseline = fit(train, validation, linear=True)[0][-1]
    runs, paths = [], []
    for name, momentum in (("Gradient descent", 0.0), ("Momentum", MOMENTUM)):
        path, history = fit(train, validation, momentum)
        paths.append(path)
        runs.append(dict(name=name, history=history, test=evaluate(path[-1], test, report=True)))
    project, restore = plane(paths)
    for run, path in zip(runs, paths):
        for metrics, weights in zip(run["history"], path):
            metrics["x"], metrics["y"] = project(weights)
    grid = [[evaluate(restore(x/40, y/40), train)["loss"] for x in range(41)]
            for y in range(41)]
    counts = dict(train=len(train), validation=len(validation), test=len(test))
    return dict(counts=counts, labels=LABELS, rate=RATE, momentum=MOMENTUM,
                baseline=evaluate(baseline, test, linear=True), runs=runs, grid=grid)


if __name__ == "__main__":
    data = experiment()
    destination = ROOT / "web/run.json"
    destination.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    for run in data["runs"]:
        print(run["name"], run["test"])
    print("Linear baseline", data["baseline"])
