# Autoresearch Program — MNIST Digit Classifier

## Goal
Maximize validation accuracy of the MNIST digit classifier by tuning hyperparameters only.

## Rules
- You may ONLY edit `train.py`
- You may NOT change the model architecture (layers, sizes, activations)
- You may NOT change `prepare.py` or `visualize.py`
- The architecture is fixed: 784 → 16 → 16 → 10

## What you CAN tune in train.py
- `LEARNING_RATE` — try values between 0.0001 and 0.01
- `BATCH_SIZE`    — try 32, 64, 128
- `EPOCHS`        — try between 3 and 15
- `OPTIMIZER`     — "adam" or "sgd"
- `MOMENTUM`      — relevant only when OPTIMIZER = "sgd"
- `WEIGHT_DECAY`  — try small values like 0.0001, 0.001

## Metric
- The single metric to maximize is **validation accuracy** printed as `Final Val Accuracy`
- Higher is better

## Experiment Budget
- Each experiment should run for a maximum of 2 minutes
- Run up to 30 experiments total
- After each experiment: if accuracy improved → keep changes, else → revert

## Output
- After each run, save the best model weights to `model.pth`
- Log each experiment result with the hyperparameters used and the accuracy achieved
