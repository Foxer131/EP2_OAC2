#Com pytorch
import torch

def gpu_torch(img, kernel):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    img_tensor = torch.tensor(img, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
    kernel_tensor = torch.tensor(kernel, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
    
    out_tensor = torch.nn.functional.conv2d(img_tensor, kernel_tensor, padding=1)
    
    return out_tensor.squeeze().cpu().numpy()