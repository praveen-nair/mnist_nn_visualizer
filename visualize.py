"""
visualize.py - Fixed file. Do NOT modify.
Interactive drawing canvas + live neural network visualization using Tkinter.

Layout:
  Left panel  — 28x28 drawing canvas (scaled up)
  Right panel — live neural network activation visualization
"""

import tkinter as tk
from tkinter import font as tkfont
import torch
import torch.nn as nn
import numpy as np
from train import MNISTNet

# ── Constants ─────────────────────────────────────────────────────────────────
PIXEL_SIZE       = 14          # each MNIST pixel = 14x14 on screen → 392x392 canvas
CANVAS_SIZE      = 28 * PIXEL_SIZE

# Node visualization
NODE_RADIUS      = 18
LAYER_X          = [80, 220, 360, 520]   # x positions for each layer
HIDDEN_NODES     = 16
OUTPUT_NODES     = 10

# Colors
COLOR_BG         = "#1e1e2e"
COLOR_PANEL_BG   = "#2a2a3e"
COLOR_POSITIVE   = "#4CAF50"   # subtle green  — positive activation
COLOR_NEGATIVE   = "#E57373"   # subtle red    — negative activation
COLOR_NEUTRAL    = "#ffffff"   # white         — zero / empty
COLOR_LINE       = "#444466"
COLOR_TEXT       = "#cccccc"
COLOR_HIGHLIGHT  = "#f0f0f0"
COLOR_CLEAR_BTN  = "#5555aa"


# ── Helpers ───────────────────────────────────────────────────────────────────
def activation_color(value: float) -> str:
    """
    Map a neuron activation value to a fill color.
    Positive → subtle green blend, Negative → subtle red blend.
    Zero/white is the baseline.
    """
    value = max(-1.0, min(1.0, float(value)))
    if value >= 0:
        # blend white → subtle green
        t = value
        r = int(255 * (1 - t) + 76  * t)
        g = int(255 * (1 - t) + 175 * t)
        b = int(255 * (1 - t) + 80  * t)
    else:
        # blend white → subtle red
        t = -value
        r = int(255 * (1 - t) + 229 * t)
        g = int(255 * (1 - t) + 115 * t)
        b = int(255 * (1 - t) + 115 * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def node_y_positions(n_nodes: int, canvas_height: int) -> list:
    """Evenly space n_nodes vertically on the canvas."""
    spacing = canvas_height / (n_nodes + 1)
    return [int(spacing * (i + 1)) for i in range(n_nodes)]


# ── Main App ──────────────────────────────────────────────────────────────────
class MNISTVisualizer:
    def __init__(self, root: tk.Tk):
        self.root  = root
        self.root.title("MNIST — Live Neural Network Visualizer")
        self.root.configure(bg=COLOR_BG)
        self.root.resizable(True, True)

        # ── Load model ────────────────────────────────────────────────────────
        self.device = torch.device("cpu")
        self.model  = MNISTNet().to(self.device)
        try:
            self.model.load_state_dict(torch.load("model.pth", map_location=self.device))
            print("model.pth loaded successfully.")
        except FileNotFoundError:
            print("model.pth not found -- run train.py first.")
        self.model.eval()

        # ── Pixel grid (28x28) ────────────────────────────────────────────────
        self.pixels = np.zeros((28, 28), dtype=np.float32)

        # ── Build UI ──────────────────────────────────────────────────────────
        self._build_ui()

        # ── Initial render ────────────────────────────────────────────────────
        self._run_inference()

    # ── UI Construction ───────────────────────────────────────────────────────
    def _build_ui(self):
        outer = tk.Frame(self.root, bg=COLOR_BG, padx=10, pady=10)
        outer.pack()

        # Title
        title_font = tkfont.Font(family="Helvetica", size=14, weight="bold")
        tk.Label(outer, text="MNIST Live Neural Network Visualizer",
                 bg=COLOR_BG, fg=COLOR_HIGHLIGHT, font=title_font).pack(pady=(0, 8))

        panels = tk.Frame(outer, bg=COLOR_BG)
        panels.pack()

        # ── Left panel: drawing canvas ────────────────────────────────────────
        left = tk.Frame(panels, bg=COLOR_PANEL_BG, padx=8, pady=8, relief="ridge", bd=2)
        left.pack(side="left", padx=(0, 12), anchor="n")

        tk.Label(left, text="Draw a digit (0–9)", bg=COLOR_PANEL_BG,
                 fg=COLOR_TEXT, font=("Helvetica", 10)).pack(pady=(0, 4))

        self.draw_canvas = tk.Canvas(left, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                     bg="white", cursor="crosshair",
                                     highlightthickness=1, highlightbackground="#555577")
        self.draw_canvas.pack()

        self.draw_canvas.bind("<B1-Motion>",    self._on_draw)
        self.draw_canvas.bind("<ButtonPress-1>", self._on_draw)

        clear_btn = tk.Button(left, text="Clear", command=self._clear,
                              bg=COLOR_CLEAR_BTN, fg="white",
                              font=("Helvetica", 10, "bold"),
                              relief="flat", padx=12, pady=4, cursor="hand2")
        clear_btn.pack(pady=(8, 0))

        # ── Right panel: network visualization ───────────────────────────────
        right = tk.Frame(panels, bg=COLOR_PANEL_BG, padx=8, pady=8, relief="ridge", bd=2)
        right.pack(side="left", anchor="n")

        tk.Label(right, text="Live Network Activations", bg=COLOR_PANEL_BG,
                 fg=COLOR_TEXT, font=("Helvetica", 10)).pack(pady=(0, 4))

        net_height = 520
        net_width  = 600
        self.net_canvas = tk.Canvas(right, width=net_width, height=net_height,
                                    bg=COLOR_PANEL_BG, highlightthickness=0)
        self.net_canvas.pack()

        # Prediction label
        pred_frame = tk.Frame(right, bg=COLOR_PANEL_BG)
        pred_frame.pack(pady=(8, 0))

        tk.Label(pred_frame, text="Prediction: ", bg=COLOR_PANEL_BG,
                 fg=COLOR_TEXT, font=("Helvetica", 11)).pack(side="left")

        self.pred_label = tk.Label(pred_frame, text="—", bg=COLOR_PANEL_BG,
                                   fg=COLOR_HIGHLIGHT, font=("Helvetica", 14, "bold"))
        self.pred_label.pack(side="left")

        self.conf_label = tk.Label(right, text="", bg=COLOR_PANEL_BG,
                                   fg=COLOR_TEXT, font=("Helvetica", 10))
        self.conf_label.pack()

        self.net_width  = net_width
        self.net_height = net_height

    # ── Drawing ───────────────────────────────────────────────────────────────
    def _on_draw(self, event):
        col = event.x // PIXEL_SIZE
        row = event.y // PIXEL_SIZE
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                r, c = row + dr, col + dc
                if 0 <= r < 28 and 0 <= c < 28:
                    self.pixels[r, c] = min(1.0, self.pixels[r, c] + 0.6)
                    x0 = c * PIXEL_SIZE
                    y0 = r * PIXEL_SIZE
                    gray = int((1.0 - self.pixels[r, c]) * 255)
                    color = f"#{gray:02x}{gray:02x}{gray:02x}"
                    self.draw_canvas.create_rectangle(
                        x0, y0, x0 + PIXEL_SIZE, y0 + PIXEL_SIZE,
                        fill=color, outline=""
                    )
        self._run_inference()

    def _clear(self):
        self.pixels[:] = 0
        self.draw_canvas.delete("all")
        self._run_inference()

    # ── Inference ─────────────────────────────────────────────────────────────
    def _center_pixels(self) -> np.ndarray:
        """Crop the drawn digit to its bounding box, then paste it centered in a 20x20 region within 28x28 (MNIST convention)."""
        rows = np.any(self.pixels > 0.05, axis=1)
        cols = np.any(self.pixels > 0.05, axis=0)
        if not rows.any():
            return self.pixels.copy()
        r0, r1 = np.where(rows)[0][[0, -1]]
        c0, c1 = np.where(cols)[0][[0, -1]]
        crop = self.pixels[r0:r1+1, c0:c1+1]

        # Scale to fit within 20x20 keeping aspect ratio
        h, w = crop.shape
        scale = 20.0 / max(h, w)
        new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))

        # Resize using nearest-neighbour via index mapping
        row_idx = (np.arange(new_h) * h / new_h).astype(int)
        col_idx = (np.arange(new_w) * w / new_w).astype(int)
        resized = crop[np.ix_(row_idx, col_idx)]

        # Paste into 28x28 centered
        canvas = np.zeros((28, 28), dtype=np.float32)
        top  = (28 - new_h) // 2
        left = (28 - new_w) // 2
        canvas[top:top+new_h, left:left+new_w] = resized
        return canvas

    def _run_inference(self):
        # Center digit to match MNIST convention, then normalize
        pixels = self._center_pixels()
        tensor = torch.tensor(pixels).unsqueeze(0).unsqueeze(0)
        tensor = (tensor - 0.1307) / 0.3081

        activations = {}
        x = tensor.to(self.device)

        with torch.no_grad():
            # Input
            activations["input"] = pixels.flatten()

            # Hidden layer 1
            x = self.model.network[0](x)   # Flatten
            x = self.model.network[1](x)   # Linear 784->16
            x = self.model.network[2](x)   # ReLU
            activations["h1"] = x.squeeze().numpy()

            # Hidden layer 2
            x = self.model.network[3](x)   # Linear 16->16
            x = self.model.network[4](x)   # ReLU
            activations["h2"] = x.squeeze().numpy()

            # Output
            x = self.model.network[5](x)   # Linear 16->10
            logits = x.squeeze()
            probs  = torch.softmax(logits, dim=0).numpy()
            activations["output"] = probs

        predicted = int(np.argmax(probs))
        confidence = float(probs[predicted]) * 100

        self._draw_network(activations)
        self.pred_label.config(text=str(predicted))
        self.conf_label.config(text=f"Confidence: {confidence:.1f}%")

    # ── Network Drawing ───────────────────────────────────────────────────────
    def _draw_network(self, activations):
        self.net_canvas.delete("all")

        # Layer configs: (name, values, x_pos, labels)
        input_sample  = activations["input"][::49][:16]   # sample 16 from 784 for display
        h1_vals       = activations["h1"]
        h2_vals       = activations["h2"]
        output_vals   = activations["output"]

        layers = [
            ("Input\n(sample)", input_sample,  LAYER_X[0], [f"p{i}" for i in range(len(input_sample))]),
            ("Hidden 1",        h1_vals,        LAYER_X[1], [f"h{i}" for i in range(len(h1_vals))]),
            ("Hidden 2",        h2_vals,        LAYER_X[2], [f"h{i}" for i in range(len(h2_vals))]),
            ("Output",          output_vals,    LAYER_X[3], [str(i)  for i in range(10)]),
        ]

        # Pre-compute y positions
        y_positions = []
        for _, vals, _, _ in layers:
            y_positions.append(node_y_positions(len(vals), self.net_height - 40))

        # Draw connections (lines between adjacent layers)
        for li in range(len(layers) - 1):
            x_from = layers[li][2]
            x_to   = layers[li + 1][2]
            for y_from in y_positions[li]:
                for y_to in y_positions[li + 1]:
                    self.net_canvas.create_line(
                        x_from, y_from + 20, x_to, y_to + 20,
                        fill=COLOR_LINE, width=1
                    )

        # Draw nodes
        for li, (layer_name, vals, lx, labels) in enumerate(layers):
            # Layer label
            self.net_canvas.create_text(
                lx, 12, text=layer_name,
                fill=COLOR_TEXT, font=("Helvetica", 8, "bold"), justify="center"
            )

            for ni, (val, label) in enumerate(zip(vals, labels)):
                y = y_positions[li][ni] + 20
                color = activation_color(val)

                # Node circle
                self.net_canvas.create_oval(
                    lx - NODE_RADIUS, y - NODE_RADIUS,
                    lx + NODE_RADIUS, y + NODE_RADIUS,
                    fill=color, outline="#888899", width=1
                )

                # Node label
                self.net_canvas.create_text(
                    lx, y, text=label,
                    fill="#111111", font=("Helvetica", 7, "bold")
                )

                # Value text to the right of node (for output layer show probability)
                if li == len(layers) - 1:
                    self.net_canvas.create_text(
                        lx + NODE_RADIUS + 6, y,
                        text=f"{val*100:.0f}%",
                        fill=COLOR_TEXT, font=("Helvetica", 7), anchor="w"
                    )


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app  = MNISTVisualizer(root)
    root.mainloop()
