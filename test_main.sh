CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --nnodes=1 --master_port=29507 \
  evaluate.py \
    --ckpt "./work_dir_test/meanflow_b_4_cifar/checkpoints/0004300.pt" \
    --model "SiT-B/4" \
    --resolution 32 \
    --cfg-scale 1.0 \
    --per-proc-batch-size 128 \
    --num-fid-samples 50000 \
    --sample-dir "./fid_dir" \
    --compute-metrics \
    --num-steps 1\
    --fid-statistics-file "./fid_stats/adm_in32_stats1.npz"

