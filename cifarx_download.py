import os
import pickle
import numpy as np
from PIL import Image
import urllib.request
import tarfile
import shutil
import sys


def download_and_extract_cifar10():
    """下载并解压CIFAR-10数据集"""
    url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    filename = "cifar-10-python.tar.gz"

    # 下载文件
    if not os.path.exists(filename):
        print("下载CIFAR-10数据集...")
        urllib.request.urlretrieve(url, filename)

    # 解压文件
    print("解压CIFAR-10数据集...")
    with tarfile.open(filename, 'r:gz') as tar:
        tar.extractall()

    return "cifar-10-batches-py"


def download_and_extract_cifar100():
    """下载并解压CIFAR-100数据集"""
    url = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
    filename = "cifar-100-python.tar.gz"

    # 下载文件
    if not os.path.exists(filename):
        print("下载CIFAR-100数据集...")
        urllib.request.urlretrieve(url, filename)

    # 解压文件
    print("解压CIFAR-100数据集...")
    with tarfile.open(filename, 'r:gz') as tar:
        tar.extractall()

    return "cifar-100-python"


def load_cifar_batch(file_path):
    """加载CIFAR批次数据"""
    with open(file_path, 'rb') as f:
        if sys.version_info[0] == 2:
            data = pickle.load(f)
        else:
            data = pickle.load(f, encoding='latin1')
    return data


def create_imagenet_structure_cifar10(cifar10_path):
    """创建ImageNet格式的CIFAR-10文件结构"""

    # CIFAR-10类别名称
    cifar10_classes = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]

    # 创建主目录
    main_dir = "cifar10_imagenet_format"
    train_dir = os.path.join(main_dir, "train")
    val_dir = os.path.join(main_dir, "val")

    # 创建训练和验证目录
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # 为每个类别创建子目录
    for class_name in cifar10_classes:
        os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)

    # 处理训练数据
    print("处理训练数据...")
    train_images = []
    train_labels = []

    # 加载所有训练批次
    for i in range(1, 6):
        batch_file = os.path.join(cifar10_path, f"data_batch_{i}")
        batch_data = load_cifar_batch(batch_file)
        train_images.append(batch_data['data'])
        train_labels.extend(batch_data['labels'])

    train_images = np.vstack(train_images).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

    # 保存训练图像
    for idx, (image, label) in enumerate(zip(train_images, train_labels)):
        class_name = cifar10_classes[label]
        img = Image.fromarray(image)
        img_path = os.path.join(train_dir, class_name, f"{idx:05d}.png")
        img.save(img_path)

    # 处理测试数据（作为验证集）
    print("处理验证数据...")
    test_file = os.path.join(cifar10_path, "test_batch")
    test_data = load_cifar_batch(test_file)
    test_images = test_data['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    test_labels = test_data['labels']

    # 保存验证图像
    for idx, (image, label) in enumerate(zip(test_images, test_labels)):
        class_name = cifar10_classes[label]
        img = Image.fromarray(image)
        img_path = os.path.join(val_dir, class_name, f"{idx:05d}.png")
        img.save(img_path)

    print(f"CIFAR-10 ImageNet格式创建完成！保存在: {main_dir}")
    return main_dir


def create_imagenet_structure_cifar100(cifar100_path):
    """创建ImageNet格式的CIFAR-100文件结构"""

    # 加载CIFAR-100元数据获取类别名称
    meta_file = os.path.join(cifar100_path, "meta")
    with open(meta_file, 'rb') as f:
        if sys.version_info[0] == 2:
            meta_data = pickle.load(f)
        else:
            meta_data = pickle.load(f, encoding='latin1')

    fine_classes = meta_data['fine_label_names']

    # 创建主目录
    main_dir = "cifar100_imagenet_format"
    train_dir = os.path.join(main_dir, "train")
    val_dir = os.path.join(main_dir, "val")

    # 创建训练和验证目录
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # 为每个类别创建子目录
    for class_name in fine_classes:
        class_name = class_name.replace(' ', '_')  # 替换空格为下划线
        os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)

    # 处理训练数据
    print("处理CIFAR-100训练数据...")
    train_file = os.path.join(cifar100_path, "train")
    train_data = load_cifar_batch(train_file)
    train_images = train_data['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    train_fine_labels = train_data['fine_labels']

    # 保存训练图像
    for idx, (image, label) in enumerate(zip(train_images, train_fine_labels)):
        class_name = fine_classes[label].replace(' ', '_')
        img = Image.fromarray(image)
        img_path = os.path.join(train_dir, class_name, f"{idx:05d}.png")
        img.save(img_path)

    # 处理测试数据（作为验证集）
    print("处理CIFAR-100验证数据...")
    test_file = os.path.join(cifar100_path, "test")
    test_data = load_cifar_batch(test_file)
    test_images = test_data['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    test_fine_labels = test_data['fine_labels']

    # 保存验证图像
    for idx, (image, label) in enumerate(zip(test_images, test_fine_labels)):
        class_name = fine_classes[label].replace(' ', '_')
        img = Image.fromarray(image)
        img_path = os.path.join(val_dir, class_name, f"{idx:05d}.png")
        img.save(img_path)

    print(f"CIFAR-100 ImageNet格式创建完成！保存在: {main_dir}")
    return main_dir


def verify_structure(dataset_dir):
    """验证创建的ImageNet格式结构"""
    print(f"\n验证 {dataset_dir} 结构:")

    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "val")

    # 检查训练集
    train_classes = os.listdir(train_dir)
    print(f"训练集类别数量: {len(train_classes)}")
    print(f"训练集类别示例: {train_classes[:5]}")

    # 统计每个类别的图像数量
    for class_name in train_classes[:3]:  # 只检查前3个类别作为示例
        class_dir = os.path.join(train_dir, class_name)
        images = os.listdir(class_dir)
        print(f"  {class_name}: {len(images)} 张图像")

    # 检查验证集
    val_classes = os.listdir(val_dir)
    print(f"验证集类别数量: {len(val_classes)}")

    print("结构验证完成！")


# 主执行函数
if __name__ == "__main__":
    # 下载并处理CIFAR-10
    # print("=== 处理CIFAR-10数据集 ===")
    # cifar10_path = download_and_extract_cifar10()
    # cifar10_imagenet_dir = create_imagenet_structure_cifar10(cifar10_path)
    # verify_structure(cifar10_imagenet_dir)

    # 下载并处理CIFAR-100
    print("\n=== 处理CIFAR-100数据集 ===")
    cifar100_path = download_and_extract_cifar100()
    cifar100_imagenet_dir = create_imagenet_structure_cifar100(cifar100_path)
    verify_structure(cifar100_imagenet_dir)

    print("\n=== 完成 ===")
    # print(f"CIFAR-10 ImageNet格式: {cifar10_imagenet_dir}")
    print(f"CIFAR-100 ImageNet格式: {cifar100_imagenet_dir}")