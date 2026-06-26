# MNIST Live Neural Network Visualizer

An interactive MNIST digit classifier with a live neural network visualization.
Draw a digit on the left panel and watch the network activations update in real-time on the right.

---

## Project Structure

```
MNIST/
├── prepare.py       ← Fixed. Data loading + evaluation metric. Do NOT edit.
├── train.py         ← Autoresearch agent edits this. Hyperparameters only.
├── visualize.py     ← Fixed. Tkinter UI + live visualization. Do NOT edit.
├── program.md       ← Instructions for the autoresearch agent.
├── requirements.txt ← Python dependencies.
└── README.md        ← This file.
```

---

## Setup

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```

---

## Usage

### Step 1 — Train the model (manual)
```bash
python train.py
```
This downloads MNIST data, trains the network, and saves weights to `model.pth`.

---

### Step 2 — (Optional) Run autoresearch to improve accuracy
Use any coding agent (Claude Code, Cursor, etc.) with the following prompt:

> "Read program.md and improve the hyperparameters in train.py to maximize validation accuracy. Run experiments as described."

The agent will:
- Edit hyperparameters in `train.py`
- Run `python train.py` and read the accuracy
- Keep changes if accuracy improved, revert if not
- Repeat for up to 30 experiments

---

### Step 3 — Launch the visualizer
```bash
python visualize.py
```

---

## How to use the visualizer

| Action | What happens |
|--------|-------------|
| Draw on the left canvas | Network activations update live in real-time |
| Watch the right panel | See how each node lights up as you draw |
| Check the prediction | Bottom of right panel shows predicted digit + confidence % |
| Click **Clear** | Resets the canvas and network |

---

## Node Colors

| Color | Meaning |
|-------|---------|
| 🟢 Subtle Green | Positive activation (node is firing) |
| 🔴 Subtle Red | Negative activation |
| ⬜ White | Zero / inactive |

---

## Architecture (Fixed)

```
Input (784)  →  Hidden Layer 1 (16)  →  Hidden Layer 2 (16)  →  Output (10)
```

- Small and minimal — designed for clear visualization
- Output nodes are labelled 0–9 (the digits)
- Output values shown as probability percentages

---

## Notes
- MNIST data is downloaded automatically on first run into `./data/`
- The model runs on CPU by default (no GPU required)
- `model.pth` must exist before running `visualize.py`

---

## Sample Outputs

### Visualize 1
![Visualize 1](screenshots/vis_1.png)

### Visualize 5
![Visualize 2](screenshots/vis_5.png)

### Visualize 9
![Visualize 9](screenshots/vis_9.png)