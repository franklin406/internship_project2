import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
import matplotlib.pyplot as plt


# ----------------------------------
# Simple Text → Embedding Converter
# (Beginner version, no transformers)
# ----------------------------------
def text_to_embedding(text, dim=256):
    """
    Convert user text into a simple numeric embedding.
    This is NOT semantic — just for demo.
    """
    values = [ord(c) for c in text]  # convert chars to numbers
    tensor = torch.tensor(values, dtype=torch.float32)

    if len(tensor) < dim:
        padding = torch.zeros(dim - len(tensor))
        tensor = torch.cat([tensor, padding])
    else:
        tensor = tensor[:dim]

    return tensor.unsqueeze(0)  # shape (1, 256)


# ----------------------------------
# Self-Attention Block
# ----------------------------------
class SelfAttention(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.query = nn.Conv2d(in_dim, in_dim // 8, 1)
        self.key = nn.Conv2d(in_dim, in_dim // 8, 1)
        self.value = nn.Conv2d(in_dim, in_dim, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.size()

        query = self.query(x).view(B, -1, H * W).permute(0, 2, 1)
        key = self.key(x).view(B, -1, H * W)
        attention = torch.bmm(query, key)
        attention = F.softmax(attention, dim=-1)

        value = self.value(x).view(B, -1, H * W)
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(B, C, H, W)

        return self.gamma * out + x


# ----------------------------------
# Generator
# ----------------------------------
class Generator(nn.Module):
    def __init__(self, z_dim=100, text_dim=256):
        super().__init__()

        self.fc = nn.Linear(z_dim + text_dim, 512 * 4 * 4)

        self.net = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            SelfAttention(256),

            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, z, text_emb):
        x = torch.cat([z, text_emb], dim=1)
        x = self.fc(x).view(-1, 512, 4, 4)
        return self.net(x)


# ----------------------------------
# Main
# ----------------------------------
if __name__ == "__main__":

    # 1️⃣ Get user input
    user_text = input("Enter description: ")

    # 2️⃣ Convert text → embedding
    text_emb = text_to_embedding(user_text, dim=256)

    # 3️⃣ Create noise
    z = torch.randn(1, 100)

    # 4️⃣ Create generator
    G = Generator()

    # 5️⃣ Generate image
    fake_image = G(z, text_emb)

    print("Generated image shape:", fake_image.shape)

    # Convert from [-1,1] → [0,1]
    image = (fake_image + 1) / 2

    # Save image
    vutils.save_image(image, "generated.png")
    print("Image saved as generated.png")

    # Show image
    img = image.squeeze().permute(1, 2, 0).detach().numpy()
    plt.imshow(img)
    plt.axis("off")
    plt.show()