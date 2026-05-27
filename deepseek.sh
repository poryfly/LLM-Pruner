#!/bin/bash
#
#
#
export CUDA_VISIBLE_DEVICES=0,1,2,3
python -m examples.deepseek_multi_gpu \
    --base_model /data/.cache/models/deepseek-ai/DeepSeek-V4-Flash \
    --n_gpus 4 \
    --block_wise \
    --pruning_ratio 0.5 \
    --pruner_type l2 \
    --load_in_8bit  
