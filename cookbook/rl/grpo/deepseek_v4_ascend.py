# Copyright (c) ModelScope Contributors. All rights reserved.
r"""Colocated full-parameter DeepSeek-V4 GRPO on a Ray Ascend cluster.

Start one Python driver. Every node needs the same immutable BF16 safetensors
snapshot at --model-dir. Each TP replica fits within one node. Size TP for a
complete rollout replica, FSDP for full training, and host RAM for offload.

Four-node smoke test (16 NPUs per node), from the Ray head:
    RAY_ADDRESS=auto python cookbook/rl/grpo/deepseek_v4_ascend.py \
        --model-dir /shared/model --dataset-path /shared/train.jsonl \
        --npus 64 --npus-per-node 16 --actor-ep 16 --tp 8 \
        --prompts-per-step 32 --group-size 2 --max-new-tokens 64 --steps 2
"""
import argparse
from contextlib import ExitStack
from pathlib import Path

import json
from safetensors import safe_open

import twinkle
from twinkle import DeviceGroup, DeviceMesh, get_logger
from twinkle.advantage import GRPOAdvantage
from twinkle.checkpoint_engine import CheckpointEngineManager
from twinkle.data_format import SamplingParams
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.preprocessor.llm import GSM8KProcessor
from twinkle.processor.trajectory import response_positions
from twinkle.reward import GSM8KAccuracyReward
from twinkle.sampler import vLLMSampler


def validate_snapshot(path, actor_ep=1):
    config = json.loads((path / 'config.json').read_text())
    if (config.get('model_type') != 'deepseek_v4' or config.get('quantization_config')
            or config.get('expert_dtype') not in (None, 'bf16', 'bfloat16')):
        raise ValueError('Expected an unquantized DeepSeek-V4 checkpoint.')
    experts = config.get('n_routed_experts', config.get('num_local_experts'))
    if experts is not None and experts % actor_ep:
        raise ValueError(f'The snapshot has {experts} routed experts, which cannot be split over {actor_ep} EP ranks.')
    # Inspect safetensors headers without materializing the model on the driver.
    index = path / 'model.safetensors.index.json'
    shards = set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {'model.safetensors'}
    found_bf16 = False
    for shard in sorted(shards):
        with safe_open(str(path / shard), framework='pt') as f:
            for key in f.keys():
                dtype = f.get_slice(key).get_dtype()
                if dtype == 'BF16':
                    found_bf16 = True
                elif dtype != 'F32' and not (key.endswith('.tid2eid') and dtype in ('I32', 'I64')):
                    raise ValueError(f'Unexpected {dtype} weight {key} in {shard}.')
    if not found_bf16:
        raise ValueError('The snapshot contains no BF16 weights.')


def training_rows(responses, group_size, step):
    rows = []
    for group_key, response in enumerate(responses):
        if len(response.sequences) != group_size:
            raise RuntimeError('Incomplete GRPO group from the sampler.')
        for sample, seq in enumerate(response.sequences):
            if seq.stop_reason == 'error' or not seq.tokens or len(seq.logprobs or []) != len(seq.tokens):
                raise RuntimeError('Rollout failed or returned incomplete token log probabilities.')
            rows.append(dict(seq.new_input_feature, episode_id=f'{step}-{group_key}-{sample}', group_key=group_key,
                             response_token_ids=seq.tokens,
                             response_positions=response_positions(seq.new_input_feature),
                             rollout_logps=[position[0][1] for position in seq.logprobs]))
    return rows


def build_actor(model_id, actor_mesh, template):
    actor = TransformersModel(model_id=model_id, model_cls='DeepseekV4ForCausalLM', device_mesh=actor_mesh,
                              remote_group='actor', mixed_precision='bf16', dtype='bfloat16',
                              strategy='native_fsdp', memory_efficient_init=True, attn_implementation='eager',
                              fsdp_config={'expert_parallel': {'ep_size': actor_mesh.ep_size}})
    actor.set_optimizer('AdamW', lr=1e-5, foreach=False)
    actor.set_loss('GRPOLoss', beta=0.0)
    actor.set_processor('InputProcessor', padding_free=False)
    actor.set_template(template, model_id=model_id, enable_thinking=False)
    return actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--dataset-path', type=Path,
                        help='Local GSM8K training data (e.g. train.jsonl or train.parquet) with question and answer '
                             'columns. Defaults to the ModelScope GSM8K train split.')
    parser.add_argument('--npus', type=int, required=True)
    parser.add_argument('--npus-per-node', type=int, required=True)
    parser.add_argument('--tp', type=int, required=True)
    parser.add_argument('--actor-ep', type=int, default=1,
                        help='Actor expert parallel size. Must divide the NPU count and routed expert count.')
    parser.add_argument('--rollout-memory-utilization', type=float, default=0.7)
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--prompts-per-step', type=int,
                        help='Number of GRPO prompts per update. Defaults to the NPU count. '
                             'Use npus / group-size for one training sequence per actor rank.')
    parser.add_argument('--max-new-tokens', type=int, default=1024,
                        help='Maximum generated tokens per response (use 64 for a short smoke test).')
    parser.add_argument('--output-dir', default='output/dsv4-grpo')
    args = parser.parse_args()
    if (min(args.npus, args.npus_per_node, args.tp, args.steps) < 1 or args.group_size < 2
            or args.npus % args.tp or args.npus_per_node % args.tp):
        parser.error('Use positive sizes, group-size >= 2, and TP dividing both NPU counts.')
    prompts_per_step = args.npus if args.prompts_per_step is None else args.prompts_per_step
    sequences_per_step = prompts_per_step * args.group_size
    if prompts_per_step < 1 or sequences_per_step % args.npus:
        parser.error('Use a positive prompts-per-step with prompts-per-step * group-size divisible by npus.')
    if not 0 < args.rollout_memory_utilization <= 1:
        parser.error('rollout-memory-utilization must be in (0, 1].')
    if args.actor_ep < 1 or args.npus % args.actor_ep:
        parser.error('actor-ep must be positive and divide npus.')
    if not 1 <= args.max_new_tokens < 2048:
        parser.error('max-new-tokens must be positive and leave room for the prompt in the 2048-token context.')
    if args.dataset_path is None:
        dataset_meta = DatasetMeta('ms://modelscope/gsm8k', subset_name='main', split='train')
    else:
        dataset_path = args.dataset_path.expanduser().resolve()
        if not dataset_path.exists():
            parser.error(f'Local dataset not found: {dataset_path}')
        dataset_meta = DatasetMeta(dataset_id=str(dataset_path))
    path = args.model_dir.resolve(strict=True)
    validate_snapshot(path, args.actor_ep)
    model_id = str(path)
    ranks = list(range(args.npus))
    groups = [DeviceGroup('actor', ranks, 'NPU'),
              DeviceGroup('rollout', ranks, 'NPU', shared=True, gpus_per_worker=args.tp)]
    twinkle.initialize(mode='ray', groups=groups, nproc_per_node=args.npus_per_node, lazy_collect=False)
    template = 'DeepseekV4Template'
    actor_mesh = DeviceMesh.from_sizes(fsdp_size=args.npus, ep_size=args.actor_ep, device_type='npu')
    replicas = args.npus // args.tp
    rollout_mesh = DeviceMesh.from_sizes(dp_size=replicas, device_type='npu')
    dataset = Dataset(dataset_meta)
    if not len(dataset):
        raise ValueError('The training dataset is empty.')
    dataset.map(GSM8KProcessor())
    reward = GSM8KAccuracyReward()
    advantage = GRPOAdvantage(num_generations=args.group_size, scale_rewards='group')
    sampling = SamplingParams(max_tokens=args.max_new_tokens, num_samples=args.group_size, logprobs=1)
    logger = get_logger()
    logger.info('stage=rollout_init fsdp=%d actor_ep=%d expert_fsdp=%d tp=%d replicas=%d '
                'prompts_per_step=%d sequences_per_rank=%d', args.npus, args.actor_ep, args.npus // args.actor_ep,
                args.tp, replicas, prompts_per_step, sequences_per_step // args.npus)
    with ExitStack() as resources:
        sampler = vLLMSampler(model_id=model_id, device_mesh=rollout_mesh, remote_group='rollout',
                              engine_args=dict(dtype='bfloat16', tensor_parallel_size=args.tp, enable_sleep_mode=True,
                                               gpu_memory_utilization=args.rollout_memory_utilization,
                                               enforce_eager=True, max_model_len=2048, block_size=128,
                                               enable_prefix_caching=False,
                                               additional_config={'rl_config': {'enabled': True}}))
        resources.callback(sampler.close)
        sampler.set_template(template, model_id=model_id, enable_thinking=False)
        actor = None
        for step in range(args.steps):
            prompts = [dataset[(step * prompts_per_step + i) % len(dataset)] for i in range(prompts_per_step)]
            logger.info('step=%d stage=rollout_sample', step + 1)
            responses = sampler.sample(prompts, sampling)
            if len(responses) != len(prompts):
                raise RuntimeError('Missing GRPO prompt responses.')
            rows = training_rows(responses, args.group_size, step)
            logger.info('step=%d stage=rollout_sleep', step + 1)
            sampler.sleep(level=1)
            if actor is None:
                logger.info('step=%d stage=actor_init', step + 1)
                actor = build_actor(model_id, actor_mesh, template)
                resources.callback(actor.close)
                manager = CheckpointEngineManager(model=actor, sampler=sampler, mode='colocate', sleep_level=1)
                resources.callback(manager.close)
            else:
                logger.info('step=%d stage=actor_reload', step + 1)
                actor.reload_to_gpu()
            rewards = reward(rows)
            for row, value in zip(rows, rewards, strict=True):
                row['rewards'] = {'orm': {'accuracy': value}}
            rows, _ = advantage(rows)
            logger.info('step=%d stage=forward_backward', step + 1)
            actor.forward_backward(inputs=rows, micro_batch_size=1)
            logger.info('step=%d stage=optimizer_step', step + 1)
            actor.clip_grad_and_step()
            if step + 1 == args.steps:
                logger.info('step=%d stage=save', step + 1)
                actor.save('final', output_dir=args.output_dir)
            # Stage each FSDP tensor for export while the rest of the actor and
            # its optimizer stay on CPU. The manager wakes weights, then KV.
            logger.info('step=%d stage=actor_offload', step + 1)
            actor.offload_to_cpu()
            logger.info('step=%d stage=sync_weights', step + 1)
            manager.sync_weights()
            logger.info('step=%s published_version=%s accuracy=%.4f', step + 1, manager.version(),
                        sum(rewards) / len(rewards))


if __name__ == '__main__':
    main()
