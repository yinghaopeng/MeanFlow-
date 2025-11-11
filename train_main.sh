CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --multi_gpu --main_process_port 29509 \
    train.py \
    --exp-name "meanflow_b_4_imagenet_DiT" \
    --output-dir "work_dir_test" \
    --data-dir "/home/sdbdata/Pengyinghao/MF_torch/data/train_vae_latents_lmdb" \
    --model "DiT-B/4" \
    --resolution 256 \
    --batch-size 256 \
    --allow-tf32 \
    --mixed-precision "bf16" \
    --epochs 90\
    --path-type "linear" \
    --weighting "adaptive" \
    --time-sampler "logit_normal" \
    --time-mu -0.4 \
    --time-sigma 1.0 \
    --ratio-r-not-equal-t 0.25 \
    --adaptive-p 1.0 \
    --cfg-omega 3.0 \
    --cfg-kappa 0.\
    --cfg-min-t 0.0\
    --cfg-max-t 1.0 \
    --num-workers 0 \
    --gradient-accumulation-steps 4 \
    --checkpointing-steps 2000



