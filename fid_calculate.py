import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"]="0,1"
def manual_calculate_fid_stats(image_dir, output_path, batch_size=32):
    """
    手动计算FID统计信息

    参数:
    image_dir: 包含图像的目录路径
    output_path: 保存统计信息的NPZ文件路径
    batch_size: 批处理大小，默认为32
    """
    # 加载Inception v3模型
    inception = models.inception_v3(pretrained=True)
    inception.fc = nn.Identity()  # 移除最后的全连接层
    inception.eval()

    if torch.cuda.is_available():
        inception = inception.cuda()
        print("使用GPU进行加速")
    else:
        print("使用CPU进行计算")

    # 图像预处理
    transform = transforms.Compose([
        transforms.Resize(299),  # Inception v3需要299x299输入
        transforms.CenterCrop(299),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 收集所有图像路径
    image_paths = []
    for root, dirs, files in os.walk(image_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(root, file))

    print(f"找到 {len(image_paths)} 张图像")

    # 提取特征
    features = []

    with torch.no_grad():
        for i in tqdm(range(0, len(image_paths), batch_size), desc="提取特征"):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = []

            for path in batch_paths:
                try:
                    img = Image.open(path).convert('RGB')
                    img = transform(img)
                    batch_images.append(img)
                except Exception as e:
                    print(f"加载图像 {path} 时出错: {e}")
                    continue

            if batch_images:
                batch_tensor = torch.stack(batch_images)
                if torch.cuda.is_available():
                    batch_tensor = batch_tensor.cuda()

                # 提取特征
                batch_features = inception(batch_tensor)
                if isinstance(batch_features, tuple):
                    batch_features = batch_features[0]  # 处理Inception v3的输出格式

                features.append(batch_features.cpu().numpy())

    # 合并所有特征
    if not features:
        raise ValueError("未提取到任何特征，请检查图像路径和格式")

    all_features = np.concatenate(features, axis=0)
    print(f"提取的特征形状: {all_features.shape}")

    # 计算均值和协方差
    mu = np.mean(all_features, axis=0)
    sigma = np.cov(all_features, rowvar=False)

    # 保存统计信息
    np.savez(output_path, mu=mu, sigma=sigma)
    print(f"FID统计信息已保存到 {output_path}")

    return mu, sigma


# 使用示例
if __name__ == "__main__":
    # 设置真实图像文件夹路径
    real_images_path = '/home/sdbdata/Pengyinghao/MF_torch/data/cifar10_imagenet_format/train'

    # 设置输出文件路径
    fid_stats_path = './fid_stats/adm_in32_stats1.npz'

    # 创建输出目录（如果不存在）
    os.makedirs(os.path.dirname(fid_stats_path), exist_ok=True)

    # 计算FID统计信息
    mu, sigma = manual_calculate_fid_stats(real_images_path, fid_stats_path, batch_size=32)

    # 验证生成的统计文件
    print("\n验证统计文件:")
    stats = np.load(fid_stats_path)
    print("NPZ文件中的键:", list(stats.keys()))
    print("mu形状:", stats['mu'].shape)
    print("mu数据类型:", stats['mu'].dtype)
    print("sigma形状:", stats['sigma'].shape)
    print("sigma数据类型:", stats['sigma'].dtype)

    # 检查值范围
    print("mu值范围: [{:.4f}, {:.4f}]".format(stats['mu'].min(), stats['mu'].max()))
    print("sigma值范围: [{:.4f}, {:.4f}]".format(stats['sigma'].min(), stats['sigma'].max()))