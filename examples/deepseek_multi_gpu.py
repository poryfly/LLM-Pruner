import os
import gc
import sys
import time
import json
import copy
import random
import argparse
from typing import Tuple

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.parallel import DataParallel as DP

import numpy as np
from transformers import GenerationConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4ForCausalLM

import LLMPruner.torch_pruning as tp 
from LLMPruner.pruner import hf_deepseek_pruner as deepseek_pruner
from LLMPruner.utils.logger import LoggerWithDepth
from LLMPruner.evaluator.ppl import PPLMetric
from LLMPruner.datasets.example_samples import get_examples
from LLMPruner.templates.prompts import prompts

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_distributed(rank, world_size):
    """设置分布式环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    # 初始化分布式进程组
    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        world_size=world_size,
        rank=rank
    )
    
    # 设置GPU
    torch.cuda.set_device(rank)
    print(f"Rank {rank} initialized on GPU {torch.cuda.current_device()}")

def cleanup_distributed():
    """清理分布式环境"""
    dist.destroy_process_group()

def load_model_with_model_parallel(model_name, device_map='auto', **kwargs):
    """使用模型并行加载大模型"""
    from accelerate import init_empty_weights, load_checkpoint_and_dispatch
    
    # 使用accelerate进行模型并行
    model = DeepseekV4ForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        **kwargs
    )
    return model

def main_worker(rank, world_size, args):
    """多卡剪枝主工作函数"""
    set_random_seed(args.seed + rank)
    
    if world_size > 1:
        setup_distributed(rank, world_size)
    
    # 只有主进程记录日志
    if rank == 0:
        logger = LoggerWithDepth(
            env_name="{}".format(args.save_ckpt_log_name), 
            config=args.__dict__,
            root_dir='prune_log',
            setup_sublogger=True
        )
    
    # 加载模型（使用模型并行）
    if rank == 0:
        print(f"Loading model: {args.base_model}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, use_fast=False, trust_remote_code=True
    )
    
    # 使用accelerate进行模型并行加载
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map='auto' if world_size > 1 else None,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        torch_dtype=torch.bfloat16 if args.use_bf16 else torch.float16
    )
    
    if not args.load_in_4bit and not args.load_in_8bit:
        model = model.half()
    
    if rank == 0:
        print(f"Model loaded successfully")
        print(f"Model device: {next(model.parameters()).device}")
    
    # 测试前生成（仅主进程）
    if rank == 0 and args.test_before_train:
        logger.log("\n==================Generation Results before Pruning================\n")
        model.eval()
        with torch.no_grad():
            for prompt in prompts[:2]:  # 只测试前两个prompt
                input_ids = tokenizer(prompt, return_tensors="pt")['input_ids'].to(model.device)
                generation_output = model.generate(
                    input_ids=input_ids,
                    do_sample=True,
                    top_k=50,
                    max_length=args.max_seq_len,
                    top_p=args.top_p,
                    temperature=args.temperature,
                )
                result = tokenizer.decode(generation_output[0])
                logger.log(result)    
        
        ppl = PPLMetric(model, tokenizer, ['wikitext2', 'ptb'], args.max_seq_len, device=model.device)
        logger.log("PPL before pruning: {}".format(ppl))
    
    pruner_type = args.pruner_type.lower()
    assert pruner_type in ['random', 'l2', 'l1', 'taylor']
    
    # 启用梯度
    for param in model.parameters():
        param.requires_grad_(True)
    
    before_pruning_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 构建前向提示
    forward_prompts = torch.tensor([
        [    1,   306,  4658,   278,  6593,   310,  2834,   338],
        [    1,  3439, 17632,  1925, 29892,   278,  6368,   310],
    ]).to(model.device)
    
    # 创建重要性评估器
    if pruner_type == 'random':
        imp = tp.importance.RandomImportance()
    elif pruner_type == 'l1':
        imp = deepseek_pruner.MagnitudeImportance(p=1)
    elif pruner_type == 'l2':
        imp = deepseek_pruner.MagnitudeImportance(p=2)
    elif pruner_type == 'taylor':
        imp = deepseek_pruner.TaylorImportance(group_reduction=args.grouping_strategy, taylor=args.taylor)
    else:
        raise NotImplementedError
    
    if rank == 0:
        logger.log("Use {} pruner...".format(pruner_type))
    
    if args.block_wise:
        def forward_fn(model, example_inputs):
            return model(example_inputs)
        
        # 获取RMSNorm类
        first_layer = model.model.layers[0]
        rmsnorm_class = first_layer.input_layernorm.__class__
        unweighted_rmsnorm_class = first_layer.attn_hc.input_norm.__class__
        
        kwargs = {
            "importance": imp,
            "global_pruning": args.global_pruning,
            "iterative_steps": args.iterative_steps,
            "ch_sparsity": args.pruning_ratio, 
            "forward_fn": forward_fn,
            "ignored_layers":[],
            "channel_groups": {},
            "consecutive_groups": {
                layer.self_attn.q_a_proj: layer.self_attn.head_dim 
                for layer in model.model.layers
            },
            "customized_pruners": {
                rmsnorm_class: deepseek_pruner.hf_rmsnorm_pruner,
                unweighted_rmsnorm_class: deepseek_pruner.hf_unweighted_rmsnorm_pruner,
            },
            "root_module_types": None, 
            "root_instances": [model.model.layers[i].self_attn.q_a_proj 
                              for i in range(args.block_attention_layer_start, args.block_attention_layer_end)] +
                              [model.model.layers[i].mlp.shared_experts.gate_proj 
                              for i in range(args.block_mlp_layer_start, args.block_mlp_layer_end)],
            "enable_index_mapping": True                          
        }
        
        if rank == 0:
            logger.log("Pruning Attention Layer = {}".format(list(range(args.block_attention_layer_start, args.block_attention_layer_end))))
            logger.log("Pruning MLP Layer = {}".format(list(range(args.block_mlp_layer_start, args.block_mlp_layer_end))))
        
        # 创建剪枝器
        pruner = tp.pruner.MetaPruner(
            model,
            forward_prompts,
            **kwargs
        )
        
        model.zero_grad()
        
        if rank == 0:
            logger.log("Start Pruning")
        
        for i in range(args.iterative_steps):
            if pruner_type in ['taylor']:
                # Taylor剪枝需要计算梯度
                example_prompts = get_examples('bookcorpus', tokenizer, args.num_examples, seq_len=64).to(model.device)
                
                if rank == 0:
                    logger.log("Start Backwarding in iterative steps = {}...".format(i))
                
                if args.taylor in ['param_mix', 'param_second']:
                    for j in range(args.num_examples):
                        batch_input = example_prompts[j].unsqueeze(0)
                        loss = model(batch_input, labels=batch_input).loss
                        
                        if rank == 0:
                            logger.log("Loss = {}".format(loss))
                        
                        loss.backward()
                        
                        for module_param in model.parameters():
                            module_param.grad = module_param.grad * module_param.grad / args.num_examples
                            if hasattr(module_param, 'acc_grad'):
                                module_param.acc_grad += module_param.grad
                            else:
                                module_param.acc_grad = copy.deepcopy(module_param.grad)
                        model.zero_grad()
                        del loss
                
                loss = model(example_prompts, labels=example_prompts).loss
                if rank == 0:
                    logger.log("Loss = {}".format(loss))
                loss.backward()
            
            pruner.step()
            
            after_pruning_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            if rank == 0:
                logger.log("After Iter {}/{}, #parameters: {}".format(i+1, args.iterative_steps, after_pruning_parameters))
            
            # 更新推理相关属性
            for layer in model.model.layers:
                layer.self_attn.num_heads = layer.self_attn.q_a_proj.weight.data.shape[0] // layer.self_attn.head_dim
        
        # 清理梯度
        model.zero_grad()
        for name, module in model.named_parameters():
            if 'weight' in name:
                module.grad = None
        
        del pruner
    
    elif args.layer_wise:
        model.model.layers = model.model.layers[:args.layer]
        after_pruning_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    else:
        raise NotImplementedError
    
    if rank == 0:
        logger.log("#Param before: {}, #Param after: {}, Ratio = {:.4f}%".format(
            before_pruning_parameters, after_pruning_parameters,  
            100.0 * after_pruning_parameters / before_pruning_parameters
        ))
    
    # 清理内存
    gc.collect()
    torch.cuda.empty_cache()
    
    # 保存模型（仅主进程）
    if rank == 0 and args.save_model:
        torch.save({
            'model': model, 
            'tokenizer': tokenizer,
        }, logger.best_checkpoint_path)
    
    # 测试后生成（仅主进程）
    if rank == 0 and args.test_after_train:
        logger.log("\n==================Generation Results After Pruning================\n")
        
        model.eval()
        with torch.no_grad():
            for prompt in prompts[:2]:
                input_ids = tokenizer(prompt, return_tensors="pt")['input_ids'].to(model.device)
                generation_output = model.generate(
                    input_ids=input_ids,
                    do_sample=True,
                    top_k=50,
                    max_length=args.max_seq_len,
                    top_p=args.top_p,
                    temperature=args.temperature,
                )
                result = tokenizer.decode(generation_output[0])
                logger.log(result)
        
        logger.log("\n==================Finish================\n")
        
        ppl = PPLMetric(model, tokenizer, ['wikitext2', 'ptb'], args.max_seq_len, device=model.device)
        logger.log("PPL after pruning: {}".format(ppl))
        logger.log("Memory Requirement: {} MiB\n".format(torch.cuda.memory_allocated() / 1024 / 1024))
    
    if world_size > 1:
        cleanup_distributed()

def main():
    parser = argparse.ArgumentParser(description='Pruning Deepseek-V4 with Multi-GPU Support')
    
    # 模型参数
    parser.add_argument('--base_model', type=str, default="deepseek-ai/deepseek-v4", help='base model name')
    parser.add_argument('--save_ckpt_log_name', type=str, default="deepseek_v4_multi_gpu_prune", help='log name')
    
    # 剪枝参数
    parser.add_argument('--pruning_ratio', type=float, default=0.5, help='pruning ratio')
    parser.add_argument('--pruner_type', type=str, default='l2', help='pruner type: random, l1, l2, taylor')
    parser.add_argument('--iterative_steps', type=int, default=1, help="iteration steps")
    parser.add_argument('--grouping_strategy', type=str, default='sum', help='reduce method')
    parser.add_argument('--global_pruning', action='store_true', help='global pruning')
    parser.add_argument('--taylor', type=str, default='param_first', help='taylor variant')
    parser.add_argument('--num_examples', type=int, default=10)
    
    # 剪枝方式
    parser.add_argument('--block_wise', action='store_true', help='block wise pruning')
    parser.add_argument('--layer_wise', action='store_true', help='layer wise pruning')
    parser.add_argument('--layer', type=int, default=12, help='layers to keep')
    
    # 层范围
    parser.add_argument('--block_attention_layer_start', type=int, default=0)
    parser.add_argument('--block_attention_layer_end', type=int, default=42)
    parser.add_argument('--block_mlp_layer_start', type=int, default=0)
    parser.add_argument('--block_mlp_layer_end', type=int, default=42)
    
    # 生成参数
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top_p', type=float, default=0.95)
    parser.add_argument('--max_seq_len', type=int, default=128)
    
    # 硬件参数
    parser.add_argument('--n_gpus', type=int, default=1, help='number of GPUs')
    parser.add_argument('--load_in_4bit', action='store_true', help='load model in 4-bit')
    parser.add_argument('--load_in_8bit', action='store_true', help='load model in 8-bit')
    parser.add_argument('--use_bf16', action='store_true', help='use bfloat16')
    
    # 测试参数
    parser.add_argument('--test_before_train', action='store_true')
    parser.add_argument('--test_after_train', action='store_true')
    parser.add_argument('--save_model', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    # 检查GPU数量
    if args.n_gpus > torch.cuda.device_count():
        print(f"Warning: Requested {args.n_gpus} GPUs but only {torch.cuda.device_count()} available")
        args.n_gpus = torch.cuda.device_count()
    
    print(f"Using {args.n_gpus} GPUs for pruning")
    
    # 根据GPU数量选择执行方式
    if args.n_gpus > 1:
        # 多卡模式 - 使用模型并行（由transformers自动处理）
        main_worker(0, args.n_gpus, args)
    else:
        # 单卡模式
        main_worker(0, 1, args)

if __name__ == "__main__":
    main()