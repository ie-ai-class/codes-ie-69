import torch
from torch import nn

# ── 1. Data ────────────────────────────────────────────────────────────────
X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])

y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

# ── 2. Model ───────────────────────────────────────────────────────────────
model = nn.Sequential(
    nn.Linear(2, 2),  # hidden layer: 2 inputs → 2 neurons
    nn.ReLU(),  # ReLU avoids vanishing gradients
    nn.Linear(2, 1),  # output layer: 2 neurons → 1 prediction
)

# ── 3. Train ───────────────────────────────────────────────────────────────
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters())  # gradient descent

for epoch in range(5000):
    y_pred = model(X)
    loss = loss_fn(y_pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# ── 4. Check ───────────────────────────────────────────────────────────────
with torch.no_grad():
    y_pred = model(X)

print(f"Final loss: {loss.item():.4f}")
print(f"Predictions:\n{y_pred.squeeze().tolist()}")
