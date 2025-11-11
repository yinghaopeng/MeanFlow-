import os
import shutil
from tqdm import tqdm

def reorganize_tiny_imagenet(data_root):
    """
    将 Tiny ImageNet 的数据结构重新组织为每个类别下直接包含图片
    """
    # 获取所有类别文件夹
    class_folders = [d for d in os.listdir(data_root) 
                    if os.path.isdir(os.path.join(data_root, d))]
    
    for class_folder in tqdm(class_folders, desc="Reorganizing classes"):
        class_path = os.path.join(data_root, class_folder)
        
        # 查找类别文件夹下的子文件夹（通常是 'images'）
        subdirs = [d for d in os.listdir(class_path) 
                  if os.path.isdir(os.path.join(class_path, d))]
        
        if not subdirs:
            print(f"类别 {class_folder} 下没有子文件夹，跳过")
            continue
            
        # 假设只有一个子文件夹（通常是 'images'）
        subdir = subdirs[0]
        subdir_path = os.path.join(class_path, subdir)
        
        # 移动所有图片文件到类别文件夹
        for img_name in os.listdir(subdir_path):
            if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                src_path = os.path.join(subdir_path, img_name)
                dst_path = os.path.join(class_path, img_name)
                
                # 移动文件
                shutil.move(src_path, dst_path)
        
        # 删除空的子文件夹
        if len(os.listdir(subdir_path)) == 0:
            os.rmdir(subdir_path)
            print(f"已移动 {class_folder} 的图片并删除空子文件夹")
        else:
            print(f"警告: {subdir_path} 非空，未删除")

if __name__ == "__main__":
    # 修改为你的 Tiny ImageNet 训练集路径
    train_root = "/home/sdbdata/Pengyinghao/MF_torch/tinyImageNet/tiny-imagenet-200/train"
    
    # 备份原始数据（强烈建议先备份）
    # backup_root = "/path/to/tiny-imagenet-200/train_backup"
    # shutil.copytree(train_root, backup_root)
    
    reorganize_tiny_imagenet(train_root)
    print("数据结构重组完成！")