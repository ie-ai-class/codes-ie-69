import torch
from torch import nn

# NOTE: The loss is will be close to zero with this setup. Can you try to change the model architecture to make it more difficult for the model to learn the XOR function?

# ── 1. Data ────────────────────────────────────────────────────────────────
X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])

y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

# ── 2. Model ───────────────────────────────────────────────────────────────
model = nn.Sequential(
    nn.Linear(2, 2),  # hidden layer: 2 inputs → 2 neurons
    nn.ReLU(),  # ReLU avoids vanishing gradients
    nn.Linear(2, 1),  # output layer: 2 neurons → 1 prediction
    nn.Sigmoid(),  # squash output to (0, 1)
)

# ── 3. Train ───────────────────────────────────────────────────────────────
loss_fn = nn.BCELoss()  # binary cross-entropy
optimizer = torch.optim.Adam(model.parameters())  # gradient descent

for epoch in range(5000):
    y_pred = model(X)
    loss = loss_fn(y_pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# ── 4. Check ───────────────────────────────────────────────────────────────
with torch.no_grad():
    probs = model(X)
    preds = (probs >= 0.5).float()

print(f"Final loss: {loss.item():.4f}")
print(f"Predictions:\n{preds.squeeze().tolist()}")
