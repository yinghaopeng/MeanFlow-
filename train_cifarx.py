import argparse
import copy
from copy import deepcopy
import logging
import os
from pathlib import Path
from collections import OrderedDict
import json

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed

from sit import SiT_models
from loss import SILoss

from dataset import LMDBLatentsDataset
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from diffusers.models import AutoencoderKL
import math

logger = get_logger(__name__)


# 添加图像预处理转换
def get_image_transforms(resolution, dataset_name):
    """获取适合不同数据集的图像预处理转换"""
    if dataset_name.lower() in ['cifar10', 'cifar100']:
        # CIFAR 数据集的特有转换
        return transforms.Compose([
            transforms.Resize(resolution),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop(resolution, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    elif dataset_name.lower() == 'mnist':
        # MNIST 数据集的特有转换（单通道转三通道）
        return transforms.Compose([
            transforms.Resize(resolution),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # 单通道转三通道
            transforms.Normalize((0.5,), (0.5,))
        ])
    else:
        # 通用图像转换
        return transforms.Compose([
            transforms.Resize(resolution),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])


@torch.no_grad()
def encode_images_with_vae(vae, images, latents_scale, latents_bias):
    """使用VAE编码图像为潜在表示"""
    # 确保图像在正确的范围内 [0,1] -> [-1,1]
    if images.max() <= 1.0:
        images = images * 2 - 1

    # 使用VAE编码
    posterior = vae.encode(images)
    if hasattr(posterior, 'latent_dist'):
        # 新版本diffusers
        moments = posterior.latent_dist.parameters
    else:
        # 旧版本或其他格式
        moments = posterior.parameters

    # 采样并缩放
    x = posterior.sample()
    x = x * latents_scale + latents_bias

    return x, moments


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        name = name.replace("module.", "")
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


#################################################################################
#                                  Training Loop                                #
#################################################################################

# def main(args):
#     # Set accelerator
#     logging_dir = Path(args.output_dir, args.logging_dir)
#     accelerator_project_config = ProjectConfiguration(
#         project_dir=args.output_dir, logging_dir=logging_dir
#     )
#
#     accelerator = Accelerator(
#         gradient_accumulation_steps=args.gradient_accumulation_steps,
#         mixed_precision=args.mixed_precision,
#         project_config=accelerator_project_config,
#     )
#
#     if accelerator.is_main_process:
#         os.makedirs(args.output_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
#         save_dir = os.path.join(args.output_dir, args.exp_name)
#         os.makedirs(save_dir, exist_ok=True)
#         args_dict = vars(args)
#         # Save to a JSON file
#         json_dir = os.path.join(save_dir, "args.json")
#         with open(json_dir, 'w') as f:
#             json.dump(args_dict, f, indent=4)
#         checkpoint_dir = f"{save_dir}/checkpoints"  # Stores saved model checkpoints
#         os.makedirs(checkpoint_dir, exist_ok=True)
#         logger = create_logger(save_dir)
#         logger.info(f"Experiment directory created at {save_dir}")
#
#         # Log all args for reference
#         logger.info("Training arguments:")
#         for arg, value in sorted(args_dict.items()):
#             logger.info(f"  {arg}: {value}")
#
#     device = accelerator.device
#     if torch.backends.mps.is_available():
#         accelerator.native_amp = False
#     if args.seed is not None:
#         set_seed(args.seed + accelerator.process_index)
#
#     # Create model:
#     assert args.resolution % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
#     latent_size = args.resolution // 8
#
#     # Define block_kwargs from args
#     block_kwargs = {
#         "fused_attn": False,
#         "qk_norm": False,
#     }
#
#     model = SiT_models[args.model](
#         input_size=latent_size,
#         num_classes=args.num_classes,
#         use_cfg=(args.cfg_prob > 0),
#         **block_kwargs
#     )
#
#     model = model.to(device)
#     ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
#     requires_grad(ema, False)
#
#     # 加载VAE编码器（用于图像编码）
#     if args.dataset_type != "latent":
#         vae_path = "/home/sdbdata/Pengyinghao/MF_torch/preprocess_imagenet/sd-vae-ft-mse"  # 修改为您的VAE路径
#         vae = AutoencoderKL.from_pretrained(vae_path).to(device)
#         vae.eval()
#         requires_grad(vae, False)
#         logger.info("VAE encoder loaded for image encoding")
#     else:
#         vae = None
#
#     # Create loss function with all MeanFlow parameters
#     loss_fn = SILoss(
#         path_type=args.path_type,
#         time_sampler=args.time_sampler,
#         time_mu=args.time_mu,
#         time_sigma=args.time_sigma,
#         ratio_r_not_equal_t=args.ratio_r_not_equal_t,
#         adaptive_p=args.adaptive_p,
#         weighting=args.weighting,
#         label_dropout_prob=args.cfg_prob,
#         cfg_omega=args.cfg_omega,
#         cfg_kappa=args.cfg_kappa,
#         cfg_min_t=args.cfg_min_t,
#         cfg_max_t=args.cfg_max_t
#     )
#
#     if accelerator.is_main_process:
#         logger.info(f"SiT Parameters: {sum(p.numel() for p in model.parameters()):,}")
#
#     # Setup optimizer
#     if args.allow_tf32:
#         torch.backends.cuda.matmul.allow_tf32 = True
#         torch.backends.cudnn.allow_tf32 = True
#
#     optimizer = torch.optim.Adam(
#         model.parameters(),
#         lr=args.learning_rate,
#         betas=(args.adam_beta1, args.adam_beta2),
#         weight_decay=args.adam_weight_decay,
#         eps=args.adam_epsilon,
#     )
#
#     # Setup data based on dataset type
#     if args.dataset_type == "latent":
#         # 使用原有的LMDB潜在编码数据
#         train_dataset = LMDBLatentsDataset(args.data_dir, flip_prob=0.5)
#         if accelerator.is_main_process:
#             logger.info(f"Using latent dataset from {args.data_dir}")
#     else:
#         # 使用PyTorch自带图像数据集
#         transform = get_image_transforms(args.resolution, args.dataset_type)
#
#         if args.dataset_type.lower() == "cifar10":
#             train_dataset = datasets.CIFAR10(
#                 root=args.data_dir,
#                 train=True,
#                 download=True,
#                 transform=transform
#             )
#             args.num_classes = 10
#         elif args.dataset_type.lower() == "cifar100":
#             train_dataset = datasets.CIFAR100(
#                 root=args.data_dir,
#                 train=True,
#                 download=True,
#                 transform=transform
#             )
#             args.num_classes = 100
#         elif args.dataset_type.lower() == "mnist":
#             train_dataset = datasets.MNIST(
#                 root=args.data_dir,
#                 train=True,
#                 download=True,
#                 transform=transform
#             )
#             args.num_classes = 10
#         else:
#             raise ValueError(f"Unsupported dataset type: {args.dataset_type}")
#
#         if accelerator.is_main_process:
#             logger.info(f"Using {args.dataset_type} dataset with {len(train_dataset):,} images")
#
#     local_batch_size = int(args.batch_size // accelerator.num_processes)
#     train_dataloader = DataLoader(
#         train_dataset,
#         batch_size=local_batch_size,
#         shuffle=True,
#         num_workers=args.num_workers,
#         pin_memory=True,
#         drop_last=True
#     )
#
#     if accelerator.is_main_process:
#         logger.info(f"Dataset contains {len(train_dataset):,} images")
#
#     steps_per_epoch = len(train_dataloader) // accelerator.gradient_accumulation_steps
#     args.max_train_steps = args.epochs * steps_per_epoch // accelerator.num_processes
#
#     # Prepare models for training:
#     update_ema(ema, model, decay=0)  # Ensure EMA is initialized with synced weights
#     model.train()  # important! This enables embedding dropout for classifier-free guidance
#     ema.eval()  # EMA model should always be in eval mode
#
#     # resume:
#     global_step = 0
#     if args.resume_step > 0:
#         ckpt_name = str(args.resume_step).zfill(7) + '.pt'
#         ckpt = torch.load(
#             f'{os.path.join(args.output_dir, args.exp_name)}/checkpoints/{ckpt_name}',
#             map_location='cpu',
#         )
#         model.load_state_dict(ckpt['model'])
#         ema.load_state_dict(ckpt['ema'])
#         optimizer.load_state_dict(ckpt['opt'])
#         global_step = ckpt['steps']
#
#     model, optimizer, train_dataloader = accelerator.prepare(
#         model, optimizer, train_dataloader
#     )
#
#     progress_bar = tqdm(
#         range(0, args.max_train_steps),
#         initial=global_step,
#         desc="Steps",
#         # Only show the progress bar once on each machine.
#         disable=not accelerator.is_local_main_process,
#     )
#
#     # VAE latent scaling parameters
#     latents_scale = torch.tensor([0.18125, 0.18125, 0.18125, 0.18125]).view(1, 4, 1, 1).to(device)
#     latents_bias = torch.tensor([0., 0., 0., 0.]).view(1, 4, 1, 1).to(device)
#
#     for epoch in range(args.epochs):
#         model.train()
#         for batch in train_dataloader:
#             if args.dataset_type == "latent":
#                 # 潜在编码数据
#                 moments, labels = batch
#                 moments = moments.to(device, non_blocking=True)
#                 labels = labels.to(device, non_blocking=True)
#
#                 with torch.no_grad():
#                     posterior = DiagonalGaussianDistribution(moments)
#                     x = posterior.sample()
#                     x = x * latents_scale + latents_bias
#             else:
#                 # 图像数据
#                 images, labels = batch
#                 images = images.to(device, non_blocking=True)
#                 labels = labels.to(device, non_blocking=True)
#
#                 with torch.no_grad():
#                     # 使用VAE编码图像
#                     x, _ = encode_images_with_vae(vae, images, latents_scale, latents_bias)
#
#             with accelerator.accumulate(model):
#                 model_kwargs = dict(y=labels)
#                 loss, loss_ref = loss_fn(model, x, model_kwargs)
#                 loss_mean = loss.mean()
#                 loss_mean_ref = loss_ref.mean()
#                 loss = loss_mean
#
#                 ## optimization
#                 accelerator.backward(loss)
#                 grad_norm = 0.0
#                 if accelerator.sync_gradients:
#                     params_to_clip = model.parameters()
#                     grad_norm = accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
#                 optimizer.step()
#                 optimizer.zero_grad(set_to_none=True)
#
#                 if accelerator.sync_gradients:
#                     update_ema(ema, model)
#
#             if accelerator.sync_gradients:
#                 progress_bar.update(1)
#                 global_step += 1
#
#             if global_step == 7800 or global_step >= args.max_train_steps:
#                 if accelerator.is_main_process:
#                     checkpoint = {
#                         "model": model.module.state_dict(),
#                         "ema": ema.state_dict(),
#                         "opt": optimizer.state_dict(),
#                         "args": args,
#                         "steps": global_step,
#                     }
#                     checkpoint_path = f"{checkpoint_dir}/{global_step:07d}.pt"
#                     torch.save(checkpoint, checkpoint_path)
#                     logger.info(f"Saved checkpoint to {checkpoint_path}")
#
#             logs = {
#                 "loss": accelerator.gather(loss_mean).mean().detach().item(),
#                 "loss_ref": accelerator.gather(loss_mean_ref).mean().detach().item(),
#                 "grad_norm": accelerator.gather(grad_norm).mean().detach().item()
#             }
#             progress_bar.set_postfix(**logs)
#
#             # Log to file periodically
#             if accelerator.is_main_process and global_step % 100 == 0:
#                 logger.info(f"Step {global_step}: loss = {logs['loss']:.4f}, grad_norm = {logs['grad_norm']:.4f}")
#
#             if global_step >= args.max_train_steps:
#                 break
#
#         # Log epoch completion
#         if accelerator.is_main_process:
#             logger.info(f"Completed epoch {epoch + 1}/{args.epochs}")
#
#         if global_step >= args.max_train_steps:
#             break
#
#     accelerator.wait_for_everyone()
#     if accelerator.is_main_process:
#         logger.info("Training completed!")
#     accelerator.end_training()


def main(args):
    # Set accelerator
    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=logging_dir
    )

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        project_config=accelerator_project_config,
    )

    # 创建基础 logger 供所有进程使用
    base_logger = logging.getLogger(__name__)
    if not base_logger.handlers:
        base_logger.addHandler(logging.StreamHandler())
        base_logger.setLevel(logging.INFO)

    # 主进程的特殊设置
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        save_dir = os.path.join(args.output_dir, args.exp_name)
        os.makedirs(save_dir, exist_ok=True)
        args_dict = vars(args)
        json_dir = os.path.join(save_dir, "args.json")
        with open(json_dir, 'w') as f:
            json.dump(args_dict, f, indent=4)
        checkpoint_dir = f"{save_dir}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)

        # 主进程使用文件日志
        logger = create_logger(save_dir)
        logger.info(f"Experiment directory created at {save_dir}")
        logger.info("Training arguments:")
        for arg, value in sorted(args_dict.items()):
            logger.info(f"  {arg}: {value}")
    else:
        # 非主进程使用基础 logger
        logger = base_logger

    device = accelerator.device
    if torch.backends.mps.is_available():
        accelerator.native_amp = False
    if args.seed is not None:
        set_seed(args.seed + accelerator.process_index)

    # Create model:
    assert args.resolution % 32 == 0, f"Image size {args.resolution} must be divisible by 32 (for the VAE encoder)."
    latent_size = args.resolution // 32

    # Define block_kwargs from args
    block_kwargs = {
        "fused_attn": False,
        "qk_norm": False,
    }

    model = SiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        use_cfg=(args.cfg_prob > 0),
        **block_kwargs
    )

    model = model.to(device)
    ema = deepcopy(model).to(device)
    requires_grad(ema, False)

    # 加载VAE编码器（用于图像编码）
    if args.dataset_type != "latent":
        vae_path = "/home/sdbdata/Pengyinghao/MF_torch/preprocess_imagenet/sd-vae-ft-mse"
        accelerator.print("Loading VAE encoder...")
        vae = AutoencoderKL.from_pretrained(vae_path).to(device)
        vae.eval()
        requires_grad(vae, False)
        accelerator.print("VAE encoder loaded for image encoding")
    else:
        vae = None

    # Create loss function
    loss_fn = SILoss(
        path_type=args.path_type,
        time_sampler=args.time_sampler,
        time_mu=args.time_mu,
        time_sigma=args.time_sigma,
        ratio_r_not_equal_t=args.ratio_r_not_equal_t,
        adaptive_p=args.adaptive_p,
        weighting=args.weighting,
        label_dropout_prob=args.cfg_prob,
        cfg_omega=args.cfg_omega,
        cfg_kappa=args.cfg_kappa,
        cfg_min_t=args.cfg_min_t,
        cfg_max_t=args.cfg_max_t
    )

    if accelerator.is_main_process:
        logger.info(f"SiT Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup optimizer
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # Setup data based on dataset type
    if args.dataset_type == "latent":
        train_dataset = LMDBLatentsDataset(args.data_dir, flip_prob=0.5)
        if accelerator.is_main_process:
            logger.info(f"Using latent dataset from {args.data_dir}")
    else:
        transform = get_image_transforms(args.resolution, args.dataset_type)

        if args.dataset_type.lower() == "cifar10":
            train_dataset = datasets.CIFAR10(
                root=args.data_dir,
                train=True,
                download=True,
                transform=transform
            )
            args.num_classes = 10
        elif args.dataset_type.lower() == "cifar100":
            train_dataset = datasets.CIFAR100(
                root=args.data_dir,
                train=True,
                download=True,
                transform=transform
            )
            args.num_classes = 100
        elif args.dataset_type.lower() == "mnist":
            train_dataset = datasets.MNIST(
                root=args.data_dir,
                train=True,
                download=True,
                transform=transform
            )
            args.num_classes = 10
        else:
            raise ValueError(f"Unsupported dataset type: {args.dataset_type}")

        accelerator.print(f"Using {args.dataset_type} dataset with {len(train_dataset):,} images")

    local_batch_size = int(args.batch_size // accelerator.num_processes)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=local_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    if accelerator.is_main_process:
        logger.info(f"Dataset contains {len(train_dataset):,} images")

    steps_per_epoch = len(train_dataloader) // accelerator.gradient_accumulation_steps
    args.max_train_steps = args.epochs * steps_per_epoch // accelerator.num_processes

    # Prepare models for training:
    update_ema(ema, model, decay=0)
    model.train()
    ema.eval()

    # resume:
    global_step = 0
    if args.resume_step > 0:
        ckpt_name = str(args.resume_step).zfill(7) + '.pt'
        ckpt = torch.load(
            f'{os.path.join(args.output_dir, args.exp_name)}/checkpoints/{ckpt_name}',
            map_location='cpu',
        )
        model.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        optimizer.load_state_dict(ckpt['opt'])
        global_step = ckpt['steps']

    model, optimizer, train_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader
    )

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    # VAE latent scaling parameters
    latents_scale = torch.tensor([0.18125, 0.18125, 0.18125, 0.18125]).view(1, 4, 1, 1).to(device)
    latents_bias = torch.tensor([0., 0., 0., 0.]).view(1, 4, 1, 1).to(device)

    for epoch in range(args.epochs):
        model.train()
        for batch in train_dataloader:
            if args.dataset_type == "latent":
                moments, labels = batch
                moments = moments.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.no_grad():
                    posterior = DiagonalGaussianDistribution(moments)
                    x = posterior.sample()
                    x = x * latents_scale + latents_bias
            else:
                images, labels = batch
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.no_grad():
                    x, _ = encode_images_with_vae(vae, images, latents_scale, latents_bias)

            with accelerator.accumulate(model):
                model_kwargs = dict(y=labels)
                loss, loss_ref = loss_fn(model, x, model_kwargs)
                loss_mean = loss.mean()
                loss_mean_ref = loss_ref.mean()
                loss = loss_mean

                accelerator.backward(loss)
                grad_norm = 0.0
                if accelerator.sync_gradients:
                    params_to_clip = model.parameters()
                    grad_norm = accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if accelerator.sync_gradients:
                    update_ema(ema, model)

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

            if global_step == 7800 or global_step >= args.max_train_steps:
                if accelerator.is_main_process:
                    checkpoint = {
                        "model": accelerator.unwrap_model(model).state_dict(),
                        "ema": ema.state_dict(),
                        "opt": optimizer.state_dict(),
                        "args": args,
                        "steps": global_step,
                    }
                    checkpoint_path = f"{checkpoint_dir}/{global_step:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")

            logs = {
                "loss": accelerator.gather(loss_mean).mean().detach().item(),
                "loss_ref": accelerator.gather(loss_mean_ref).mean().detach().item(),
                "grad_norm": accelerator.gather(grad_norm).mean().detach().item()
            }
            progress_bar.set_postfix(**logs)

            if accelerator.is_main_process and global_step % 100 == 0:
                logger.info(f"Step {global_step}: loss = {logs['loss']:.4f}, grad_norm = {logs['grad_norm']:.4f}")

            if global_step >= args.max_train_steps:
                break

        if accelerator.is_main_process:
            logger.info(f"Completed epoch {epoch + 1}/{args.epochs}")

        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logger.info("Training completed!")
    accelerator.end_training()


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="MeanFlow Training")

    # logging:
    parser.add_argument("--output-dir", type=str, default="exps")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--logging-dir", type=str, default="logs")
    parser.add_argument("--resume-step", type=int, default=0)

    # model
    parser.add_argument("--model", type=str, default="SiT-XL/2")
    parser.add_argument("--num-classes", type=int, default=1000)

    # dataset - 新增数据集类型参数
    parser.add_argument("--dataset-type", type=str, default="latent",
                        choices=["latent", "cifar10", "cifar100", "mnist"],
                        help="Type of dataset to use")
    parser.add_argument("--data-dir", type=str, default="/data/train_sdvae_latents_lmdb")
    # parser.add_argument("--resolution", type=int, choices=[256, 512], default=256)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)

    # precision
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--mixed-precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])

    # optimization
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--checkpointing-steps", type=int, default=50000)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--adam-beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam-beta2", type=float, default=0.95, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam-weight-decay", type=float, default=0., help="Weight decay to use.")
    parser.add_argument("--adam-epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max-grad-norm", default=1.0, type=float, help="Max gradient norm.")

    # seed
    parser.add_argument("--seed", type=int, default=0)

    # cpu
    parser.add_argument("--num-workers", type=int, default=4)

    # basic loss
    parser.add_argument("--path-type", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--cfg-prob", type=float, default=0.1)
    parser.add_argument("--weighting", default="adaptive", type=str, choices=["uniform", "adaptive"],
                        help="Loss weighting type")

    # MeanFlow specific parameters
    parser.add_argument("--time-sampler", type=str, default="logit_normal", choices=["uniform", "logit_normal"],
                        help="Time sampling strategy")
    parser.add_argument("--time-mu", type=float, default=-0.4, help="Mean parameter for logit_normal distribution")
    parser.add_argument("--time-sigma", type=float, default=1.0, help="Std parameter for logit_normal distribution")
    parser.add_argument("--ratio-r-not-equal-t", type=float, default=0.75, help="Ratio of samples where r≠t")
    parser.add_argument("--adaptive-p", type=float, default=1.0, help="Power param for adaptive weighting")
    parser.add_argument("--cfg-omega", type=float, default=1.0, help="CFG omega param, default 1.0 means no CFG")
    parser.add_argument("--cfg-kappa", type=float, default=0.0, help="CFG kappa param for mixing")
    parser.add_argument("--cfg-min-t", type=float, default=0.0, help="Minum time for cfg trigger")
    parser.add_argument("--cfg-max-t", type=float, default=1.0, help="Maxium time for cfg trigger")

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)