# extract_features_from_folder.py

import os
import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from feature_extractor import FeatureExtractor
import timm


# 设置路径
input_folder = 'snapshots'
output_folder = 'screenshotpt_tf'

os.makedirs(output_folder, exist_ok=True)

# 模型初始化
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = timm.create_model('tf_efficientnetv2_s', pretrained=False, features_only=True)
checkpoint = torch.load('/home/aquila/.cache/torch/hub/checkpoints/tf_efficientnetv2_s-cc24a480.pth', map_location='cpu')
state_dict = checkpoint.get('model', checkpoint)

model.load_state_dict(state_dict, strict=False)
model.to(device)
model.eval()

# EfficientNetV2-S 所需图像预处理
transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],  # ImageNet 预训练均值
        std=[0.229, 0.224, 0.225]    # ImageNet 预训练方差
    )
])

# 遍历图像并提取特征
for filename in tqdm(os.listdir(input_folder)):
    if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        continue

    image_path = os.path.join(input_folder, filename)
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        # 提取特征
        features = model(image_tensor)  # features 是一个 list，每个元素形状类似于 (1, C, H, W)

        # 对每个特征图进行全局平均池化，并展开成 (1, C)
        pooled_features = [
            torch.nn.functional.adaptive_avg_pool2d(f, 1).view(f.size(0), -1)
            for f in features
        ]

        # 拼接所有层的池化特征，得到最终特征向量，形状为 (1, 总通道数)
        concat_features = torch.cat(pooled_features, dim=1)  # shape: (1, C_total)

        # 保存特征（转回 CPU）


    # 保存为 .pt 文件
    feature_filename = os.path.splitext(filename)[0] + '.pt'
    torch.save(concat_features.cpu(), os.path.join(output_folder, feature_filename))