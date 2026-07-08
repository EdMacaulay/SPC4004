import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# -----------------------------
# 1. Load MNIST
# -----------------------------
transform = transforms.ToTensor()

dataset = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    transform=transform,
    download=True
)

loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

# -----------------------------
# 2. Define noise function
# -----------------------------
noise_level = 0.5

def add_noise(x):
    noise = noise_level * torch.randn_like(x)
    return x + noise

# -----------------------------
# 3. Simple denoising network
# -----------------------------
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 256),
    nn.ReLU(),
    nn.Linear(256, 28 * 28),
    nn.Sigmoid(),
    nn.Unflatten(1, (1, 28, 28))
)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# -----------------------------
# 4. Train the denoiser
# -----------------------------
epochs = 3

for epoch in range(epochs):
    for clean_images, _ in loader:
        noisy_images = add_noise(clean_images)

        output = model(noisy_images)
        loss = loss_fn(output, clean_images)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch + 1}/{epochs}, loss = {loss.item():.4f}")

# -----------------------------
# 5. Test on one image
# -----------------------------
test_image, _ = dataset[0]
test_image = test_image.unsqueeze(0)

noisy_image = add_noise(test_image)
denoised_image = model(noisy_image)

# -----------------------------
# 6. Save comparison PNG
# -----------------------------
fig, axes = plt.subplots(1, 3, figsize=(9, 3))

axes[0].imshow(test_image[0, 0], cmap="gray")
axes[0].set_title("Original")
axes[0].axis("off")

axes[1].imshow(noisy_image[0, 0].detach(), cmap="gray")
axes[1].set_title("Noisy")
axes[1].axis("off")

axes[2].imshow(denoised_image[0, 0].detach(), cmap="gray")
axes[2].set_title("Denoised")
axes[2].axis("off")

plt.tight_layout()
plt.savefig("mnist_denoising_example.png")
plt.close()
