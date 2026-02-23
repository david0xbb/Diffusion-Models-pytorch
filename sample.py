import torch
from modules import UNet
from ddpm import Diffusion
from utils import save_images

device = "cuda"

model = UNet().to(device)
ckpt = torch.load("models/DDPM_1Hour_Challenge/ckpt.pt")
model.load_state_dict(ckpt)

model.eval()

diffusion = Diffusion(img_size=64, device=device)

with torch.no_grad():
    x = diffusion.sample(model, n=16)

save_images(x, "generated.jpg")