import torch
from torchvision import transforms as T
from PIL import Image

def load_and_preprocess(img_path, img_size=224):
    """
    خواندن تصویر کامل + پیش‌پردازش برای backboneها
    خروجی: tensor [1,3,H,W]
    """
    tf = T.Compose([
        T.Resize(int(img_size*1.15)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406],
                    std=[0.229,0.224,0.225])
    ])

    img = Image.open(img_path).convert("RGB")
    tensor = tf(img).unsqueeze(0)
    return tensor
