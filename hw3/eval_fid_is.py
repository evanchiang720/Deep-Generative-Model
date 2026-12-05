import glob
import torch
import PIL.Image as Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from ignite.engine import Engine
from ignite.metrics import FID, InceptionScore
from denoising_diffusion_pytorch import Unet, GaussianDiffusion

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = Unet(dim=64, dim_mults=(1, 2, 4, 8), flash_attn=False)
diffusion = GaussianDiffusion(
    model,
    image_size=64,
    timesteps=1000,
    sampling_timesteps=100
).to(device)

ckpt = torch.load('./results/model-5.pt', map_location=device)
diffusion.load_state_dict(ckpt['model'])
diffusion.eval()

def interpolate(batch):
    arr = []
    for img in batch:
        pil_img = transforms.ToPILImage()(img.cpu())
        resized_img = pil_img.resize((299, 299), Image.BILINEAR)
        arr.append(transforms.ToTensor()(resized_img))
    return torch.stack(arr).to(device)

class HistopathologyDataset(Dataset):
    def __init__(self, folder):
        self.paths = [
            p for p in glob.glob(f"{folder}/**/*.*", recursive=True)
            if p.lower().endswith(('.png', '.jpg', '.jpeg', '.tif'))
        ]
        print(f"Loaded {len(self.paths)} real Histopathology images.")
        self.transform = transforms.Compose([
            transforms.Resize((64, 64), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img)

real_dataset = HistopathologyDataset('data/Histopathology')
real_loader = DataLoader(real_dataset, batch_size=32, shuffle=True, num_workers=2)

fid_metric = FID(device=device)
is_metric = InceptionScore(device=device, output_transform=lambda x: x[0])

def evaluation_step(engine, real_batch):
    with torch.no_grad():
        fake_batch = diffusion.sample(batch_size=real_batch.size(0))
        fake = interpolate(fake_batch)
        real = interpolate(real_batch)
        return fake, real

evaluator = Engine(evaluation_step)
fid_metric.attach(evaluator, "fid")
is_metric.attach(evaluator, "is")

evaluator.run(real_loader, max_epochs=1, epoch_length=32)
metrics = evaluator.state.metrics
print(f"* FID : {metrics['fid']:.4f}")
print(f"* IS  : {metrics['is']:.4f}")