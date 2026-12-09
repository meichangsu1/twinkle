# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch


def _tiny_dsv4_config():
    from transformers import DeepseekV4Config
    return DeepseekV4Config(
        vocab_size=32, hidden_size=32, moe_intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=2, head_dim=16, q_lora_rank=16, n_routed_experts=4, num_experts_per_tok=1,
        o_groups=2, o_lora_rank=8, index_n_heads=2, index_head_dim=16, index_topk=2,
        partial_rotary_factor=0.5, max_position_embeddings=128, use_cache=False,
        compress_rates={'heavily_compressed_attention': 8, 'compressed_sparse_attention': 4},
        layer_types=['heavily_compressed_attention', 'compressed_sparse_attention'])


def _make_checkpoint(directory):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import DeepseekV4ForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(7)
    model = DeepseekV4ForCausalLM._from_config(_tiny_dsv4_config(), dtype=torch.bfloat16)
    # A persistent int64 routing buffer perturbed post-init: only the checkpoint holds these values.
    for layer in model.model.layers:
        table = layer.mlp.gate.tid2eid
        table.copy_(torch.arange(table.size(0)).remainder(2).view_as(table))
    model.save_pretrained(directory)
    tokenizer = Tokenizer(WordLevel({f'w{i}': i for i in range(32)}, unk_token='w0'))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='w0', pad_token='w0').save_pretrained(directory)


def _reference_state_dict(directory, dtype):
    from transformers import DeepseekV4ForCausalLM
    return DeepseekV4ForCausalLM.from_pretrained(directory, dtype=dtype).state_dict()


def _resolve_reference_key(name, reference):
    from twinkle.model.transformers.strategy.native_fsdp import _source_key_candidates
    for candidate in _source_key_candidates(name):
        if candidate in reference:
            return candidate
    raise KeyError(name)


def _parameter_bytes(model):
    """Capture exact local shard values on the tiny CPU model for freeze and restore checks."""
    result = {'base': {}, 'adapter': {}}
    for name, param in model.named_parameters():
        tensor = param.to_local() if hasattr(param, 'to_local') else param
        group = 'adapter' if param.requires_grad else 'base'
        result[group][name] = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return result


def _stream_load_worker(rank, directory, ep_size, world_size, with_adapter, adapter_full, force_fallback):
    import torch.distributed as dist
    from peft import LoraConfig

    from twinkle import DeviceGroup, DeviceMesh, Platform, initialize
    from twinkle.model.state_dict_utils import is_lora_state_key
    from twinkle.model.transformers import TransformersModel
    from twinkle.model.transformers.strategy.native_fsdp import _detect_ep_expert_names
    from twinkle.utils.framework import Torch

    os.environ.update(RANK=str(rank), LOCAL_RANK='0', WORLD_SIZE=str(world_size))
    os.environ.pop('LOCAL_WORLD_SIZE', None)
    dist.init_process_group('gloo', init_method=f'file://{directory}/pg', rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    try:
        mesh = DeviceMesh.from_sizes(world_size=world_size, fsdp_size=world_size, device_type='cpu',
                                     ep_size=ep_size, ep_fsdp_size=world_size // ep_size)
        # Keep device helpers on CPU even when the host has an accelerator.
        with patch.object(Platform, 'get_local_device', return_value='cpu'), \
                patch.object(Platform, 'device_backend', return_value='gloo'), \
                patch.object(Torch, '_device_module', return_value=None):
            initialize(mode='local', global_device_mesh=mesh,
                       groups=[DeviceGroup(name='default', ranks=list(range(world_size)), device_type='cpu')])
            # Ray actors each expose one device, so every actor has LOCAL_RANK=0.
            os.environ['TWINKLE_MODE'] = 'ray'
            wrapper = TransformersModel(
                model_id=directory, device_mesh=mesh, strategy='native_fsdp', memory_efficient_init=True,
                # bf16 policy tolerates the mixed fp32/bf16 parameter dtypes; the fp32 fallback
                # checkpoint is uniform, so 'no' works there.
                mixed_precision='no' if force_fallback else 'bf16', gradient_checkpointing=False,
                dtype=torch.float32 if force_fallback else torch.bfloat16,
                fsdp_config=({'expert_parallel': {'enabled': True, 'ep_size': ep_size}} if ep_size > 1 else {}))
            strategy = wrapper.strategy
            assert strategy.use_streaming_checkpoint_load() != force_fallback
            is_source_rank = strategy.is_pretrained_loading_source()
            if force_fallback:
                # The layout cannot reproduce a float32 cast, so the source rank rebuilt the
                # model with from_pretrained and every other rank stayed on meta.
                assert all(not p.is_meta for p in wrapper.model.parameters()) == is_source_rank
            else:
                # No rank ever holds the full model.
                assert all(p.is_meta for p in wrapper.model.parameters())
                if not with_adapter:
                    # FSDP2 requires a uniform dtype across trainable params; without an adapter
                    # every param is trainable, so freeze the fp32 islands (they still load).
                    for param in wrapper.model.parameters():
                        param.requires_grad_(param.dtype == torch.bfloat16)

            injected_adapter = {}
            if with_adapter:
                lora = LoraConfig(r=2, lora_alpha=4, target_modules=r'model\.layers\.\d+\.self_attn\.(q_a_proj|kv_proj)')
                if ep_size > 1:
                    lora.target_parameters = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']
                torch.manual_seed(31)
                wrapper.add_adapter_to_model('default', lora)
                wrapper.set_optimizer('AdamW', lr=1e-3, foreach=False)
                if adapter_full and is_source_rank:
                    for name, tensor in wrapper.model.state_dict().items():
                        if is_lora_state_key(name):
                            injected_adapter[name] = torch.full(
                                tuple(tensor.shape), (abs(hash(name)) % 97) / 16.0 + 0.0625,
                                dtype=tensor.dtype)
                    strategy.set_adapter_full_state_dict(injected_adapter)
            wrapper.materialize_model()
            assert wrapper._model_wrapped
            assert all(not p.is_meta for p in wrapper.model.parameters())
            if ep_size > 1:
                if force_fallback:
                    assert strategy._rank0_pre_ep_full_state_dict is not None
                else:
                    # The streaming load must not clone the full pre-EP state dict.
                    assert strategy._rank0_pre_ep_full_state_dict is None
                    assert strategy._pre_ep_state_captured

            dtype = torch.float32 if force_fallback else torch.bfloat16
            reference = _reference_state_dict(directory, dtype)
            ep_expert_names = _detect_ep_expert_names(wrapper.model) if ep_size > 1 else set()
            ep_rank = strategy.ep_fsdp_device_mesh['ep'].get_local_rank() if ep_size > 1 else 0
            for name, tensor in wrapper.model.state_dict().items():
                actual = tensor.full_tensor() if hasattr(tensor, 'full_tensor') else tensor
                actual = actual.cpu()
                if is_lora_state_key(name):
                    if adapter_full:
                        holder = [injected_adapter.get(name)] if is_source_rank else [None]
                        dist.broadcast_object_list(holder, src=0)
                        expected = holder[0]
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    elif 'lora_B' in name:
                        assert torch.all(actual == 0), name
                    else:
                        assert torch.isfinite(actual).all(), name
                    continue
                expected = reference[_resolve_reference_key(name, reference)]
                if name in ep_expert_names:
                    expected = expected.chunk(ep_size, dim=0)[ep_rank]
                assert actual.dtype == expected.dtype, name
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            if with_adapter and ep_size > 1:
                # Exercise the generator used by manager -> trainer -> IPC, on every FSDP/EP rank.
                fmt = dict(weight_format='vllm', device_type='NPU')
                base = dict(wrapper._get_weight_generator(**fmt))
                assert not any('lora_' in k for k in base)
                for expert_id, matrix in enumerate(reference['model.layers.0.mlp.experts.down_proj']):
                    key = next(k for k in base if k.endswith(f'layers.0.ffn.experts.{expert_id}.w2.weight'))
                    torch.testing.assert_close(base[key], matrix, atol=0, rtol=0)
                adapters = dict(wrapper._get_weight_generator(base_sync_done=True, **fmt))
                assert 'model.layers.0.self_attn.wq_a.lora_A.weight' in adapters
                assert adapters['model.layers.0.mlp.experts.lora_A.weight'].shape[0] == 2 * 4
                assert wrapper.get_peft_config_dict(**fmt)['twinkle_fused_expert_lora']
                from safetensors.torch import load_file

                audit = _parameter_bytes(wrapper.model)
                assert audit['adapter'] and all(is_lora_state_key(name) for name in audit['adapter'])
                optimizer = wrapper.optimizer_group['default'].optimizer
                trained = {p for group in optimizer.param_groups for p in group['params']}
                assert trained == {p for p in wrapper.model.parameters() if p.requires_grad}
                wrapper.set_loss('GRPOLoss', beta=0.0)
                wrapper.set_processor('InputProcessor', padding_free=False)
                row = dict(input_ids=[1, 2, 3, 4], labels=[-100, -100, 4, -100],
                           completion_mask=[0, 0, 1, 0], response_positions=[2], response_token_ids=[4],
                           old_logps=[-3.5], rollout_logps=[-3.5], advantages=[1.0])
                wrapper.forward_backward(inputs=[row], micro_batch_size=1)
                wrapper.clip_grad_and_step()
                trained_audit = _parameter_bytes(wrapper.model)
                assert trained_audit['base'] == audit['base']
                assert trained_audit['adapter'] != audit['adapter']
                # Different gradients on different EP ranks expose accidentally replicated Adam moments.
                for name, p in wrapper.model.named_parameters():
                    if p in trained:
                        p.grad = torch.full_like(p, 1 + ep_rank if name in ep_expert_names else 1)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updated = _parameter_bytes(wrapper.model)
                assert updated['base'] == audit['base']
                assert updated['adapter'] != audit['adapter']
                adapters = dict(wrapper._get_weight_generator(base_sync_done=True, **fmt))
                moments = {p: optimizer.state[p]['exp_avg'].to_local().clone() for p in trained}
                wrapper.optimizer_group['default'].cur_step = 1
                publisher = {'format': 'twinkle.checkpoint-engine-manager.v1', 'version': 1}
                with patch.object(wrapper, '_weight_converter', return_value=wrapper._weight_converter(**fmt)):
                    path = Path(wrapper.save('step-1', output_dir=str(Path(directory) / 'snapshots'),
                                             adapter_name='default', save_rollout_adapter=True, save_optimizer=True,
                                             consumed_train_samples=8, component_states={'publisher': publisher}))
                dist.barrier()
                saved = load_file(path / 'rollout_adapter' / 'adapter_model.safetensors')
                assert saved.keys() == adapters.keys()
                for key, value in adapters.items():
                    torch.testing.assert_close(saved[key], value, atol=0, rtol=0)
                assert json.loads((path / 'adapter_config.json').read_text())['base_model_name_or_path'] == directory
                assert json.loads((path / 'rollout_adapter/adapter_config.json').read_text())['twinkle_fused_expert_lora']
                with torch.no_grad():
                    for p in trained:
                        p.zero_()
                optimizer.state.clear()
                progress = wrapper.resume_from_checkpoint(str(path), adapter_name='default')
                assert progress['component_states']['publisher'] == publisher
                assert progress['cur_step'] == 1 and progress['consumed_train_samples'] == 8
                assert _parameter_bytes(wrapper.model) == updated
                for p in trained:
                    torch.testing.assert_close(optimizer.state[p]['exp_avg'].to_local(), moments[p], atol=0, rtol=0)

            if with_adapter and not adapter_full:
                # Generated LoRA init must agree on every rank (single generator + broadcast).
                for name, tensor in wrapper.model.state_dict().items():
                    if 'lora_A' not in name or name in ep_expert_names:
                        continue
                    actual = tensor.full_tensor() if hasattr(tensor, 'full_tensor') else tensor
                    holder = [actual.cpu() if rank == 0 else None]
                    dist.broadcast_object_list(holder, src=0)
                    torch.testing.assert_close(actual.cpu(), holder[0], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def _spawn(tmp_path, ep_size, world_size, with_adapter=False, adapter_full=False, force_fallback=False):
    checkpoint_dir = str(tmp_path / 'checkpoint')
    _make_checkpoint(checkpoint_dir)
    context = torch.multiprocessing.spawn(
        _stream_load_worker,
        args=(checkpoint_dir, ep_size, world_size, with_adapter, adapter_full, force_fallback),
        nprocs=world_size,
        join=False)
    try:
        deadline = time.monotonic() + 120
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail('Streaming shard load did not finish within 120 seconds')
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


@pytest.mark.parametrize('ep_size,world_size,with_adapter', [
    (1, 2, False),
    (1, 2, True),
    (2, 4, False),
    (2, 4, True),
], ids=['fsdp2', 'fsdp2-lora', 'fsdp4-ep2', 'fsdp4-ep2-lora'])
def test_streaming_shard_load_matches_from_pretrained(tmp_path, ep_size, world_size, with_adapter):
    pytest.importorskip('transformers.models.deepseek_v4')
    _spawn(tmp_path, ep_size, world_size, with_adapter=with_adapter)


def test_streaming_shard_load_with_loaded_adapter_checkpoint(tmp_path):
    pytest.importorskip('transformers.models.deepseek_v4')
    _spawn(tmp_path, 1, 2, with_adapter=True, adapter_full=True)


@pytest.mark.parametrize('ep_size,world_size', [(1, 2), (2, 4)], ids=['fsdp2', 'fsdp4-ep2'])
def test_dtype_mismatch_falls_back_to_broadcast(tmp_path, ep_size, world_size):
    pytest.importorskip('transformers.models.deepseek_v4')
    _spawn(tmp_path, ep_size, world_size, force_fallback=True)
