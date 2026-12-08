# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import json
import pytest
import torch

from twinkle.model.transformers.weight_converters import create_weight_converter


@pytest.mark.parametrize(('model_type', 'receiver', 'device', 'quantization'), [
    ('llama', 'vllm', 'npu', None),
    ('deepseek_v4', 'vllm', 'cuda', None),
    ('deepseek_v4', 'sglang', 'npu', None),
    ('deepseek_v4', 'vllm', 'npu', {'quant_method': 'fp8'}),
])
def test_unmatched_export_uses_default_layout(model_type, receiver, device, quantization):
    config = SimpleNamespace(model_type=model_type, quantization_config=quantization)
    assert create_weight_converter(config, None, receiver=receiver, device_type=device) is None


def test_actor_selects_converter_only_for_full_vllm_publication(monkeypatch):
    pytest.importorskip('transformers.models.deepseek_v4')
    from twinkle import Platform
    from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy
    from twinkle.model.transformers.transformers import TransformersModel

    actor = object.__new__(TransformersModel)
    torch.nn.Module.__init__(actor)
    actor.model = torch.nn.Module()
    actor.model.embed_tokens = torch.nn.Embedding(3, 2)
    actor.model_id = None
    actor._weight_converters = {}
    actor.hf_config = SimpleNamespace(model_type='deepseek_v4')
    actor.strategy = NativeFSDPStrategy(enable_ep=False)
    monkeypatch.setattr(Platform, 'device_prefix', lambda: 'npu')

    def export(**kwargs):
        return dict(actor._get_weight_generator(adapter_name='', **kwargs))

    assert set(export(merge_and_sync=True)) == {'embed_tokens.weight'}
    assert set(export(weight_format='vllm', merge_and_sync=False, model_keys=['embed_tokens.weight'])) == {
        'embed_tokens.weight'}
    assert not actor._weight_converters
    assert set(export(weight_format='vllm', merge_and_sync=True)) == {'embed.weight'}
    first_converter = actor._weight_converters['vllm']
    with torch.no_grad():
        actor.model.embed_tokens.weight.fill_(3.)
    weights = export(weight_format='vllm', merge_and_sync=True, base_sync_done=True)
    torch.testing.assert_close(weights['embed.weight'], torch.full((3, 2), 3.))
    assert actor._weight_converters['vllm'] is first_converter


def test_ascend_v4_checkpoint_layout():
    pytest.importorskip('transformers.models.deepseek_v4')
    layer = 'model.layers.3.'
    gate_up = torch.arange(48).view(2, 6, 4).bfloat16()
    down = torch.arange(24).view(2, 4, 3).bfloat16()
    other = torch.arange(3, dtype=torch.float32)
    names = {
        'model.hc_head.hc_fn': 'hc_head_fn',
        layer + 'attn_hc.scale': 'layers.3.hc_attn_scale',
        layer + 'self_attn.kv_norm.weight': 'layers.3.attn.kv_norm.weight',
        layer + 'self_attn.sinks': 'layers.3.attn.attn_sink',
        layer + 'self_attn.compressor.kv_norm.weight': 'layers.3.attn.compressor.norm.weight',
        layer + 'self_attn.compressor.indexer.kv_proj.weight': 'layers.3.attn.indexer.compressor.wkv.weight',
        layer + 'self_attn.compressor.indexer.gate_proj.weight': 'layers.3.attn.indexer.compressor.wgate.weight',
        layer + 'self_attn.compressor.indexer.kv_norm.weight': 'layers.3.attn.indexer.compressor.norm.weight',
        layer + 'self_attn.compressor.indexer.position_bias': 'layers.3.attn.indexer.compressor.ape',
        layer + 'self_attn.compressor.indexer.q_b_proj.weight': 'layers.3.attn.indexer.wq_b.weight',
        layer + 'self_attn.compressor.indexer.scorer.weights_proj.weight': 'layers.3.attn.indexer.weights_proj.weight',
    }
    weights = {key: other for key in names}
    weights.update({layer + 'mlp.experts.gate_up_proj': gate_up, layer + 'mlp.experts.down_proj': down})
    converter = create_weight_converter(SimpleNamespace(model_type='deepseek_v4'), None,
                                        receiver='vllm', device_type='npu')
    exported = dict(converter.convert(weights.items()))
    for key in names.values():
        torch.testing.assert_close(exported.pop(key), other)
    for expert in range(2):
        prefix = f'layers.3.ffn.experts.{expert}.'
        torch.testing.assert_close(exported.pop(prefix + 'w1.weight'), gate_up[expert, :3])
        torch.testing.assert_close(exported.pop(prefix + 'w3.weight'), gate_up[expert, 3:])
        torch.testing.assert_close(exported.pop(prefix + 'w2.weight'), down[expert])
    assert not exported


@pytest.mark.parametrize('sharded', [True, False])
def test_origin_names_and_expert_views(tmp_path, sharded):
    pytest.importorskip('transformers.models.deepseek_v4')
    from safetensors.torch import save_file

    gate_up = torch.arange(24).reshape(2, 4, 3).bfloat16()
    norm = torch.ones(3)
    original = {
        'model.layers.0.attn.kv_norm.weight': norm,
        'layers.0.attn.indexer.compressor.norm.weight': norm.clone(),
    }
    for expert in range(2):
        for projection, part in zip(('gate_proj', 'up_proj'), gate_up[expert].chunk(2), strict=True):
            original[f'model.layers.0.ffn.experts.{expert}.{projection}.weight'] = part.clone()
    if sharded:
        # The converter only needs the index; no shard payload is present here.
        index = {'weight_map': dict.fromkeys(original, 'model-00001-of-00001.safetensors')}
        (tmp_path / 'model.safetensors.index.json').write_text(json.dumps(index))
    else:
        save_file(original, str(tmp_path / 'model.safetensors'))
    runtime = {
        'model.layers.0.self_attn.kv_norm.weight': norm,
        'model.layers.0.self_attn.compressor.indexer.kv_norm.weight': norm,
        'model.layers.0.mlp.experts.gate_up_proj': gate_up,
    }
    converter = create_weight_converter(SimpleNamespace(model_type='deepseek_v4'), tmp_path,
                                        receiver='vllm', device_type='npu')
    result = dict(converter.convert(runtime.items()))
    assert result.keys() == original.keys()
    for key, tensor in result.items():
        torch.testing.assert_close(tensor, original[key])
        if '.experts.' in key:
            assert tensor.untyped_storage().data_ptr() == gate_up.untyped_storage().data_ptr()


def _train_tiny_actor(rank, rendezvous, checkpoint_dir=None, ep_size=1, world_size=2):
    import os
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist
    from accelerate import init_empty_weights
    from transformers import DeepseekV4Config, DeepseekV4ForCausalLM

    from twinkle import DeviceMesh, Platform
    from twinkle.model.transformers.moe import apply_expert_parallel
    from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy
    from twinkle.model.transformers.transformers import TransformersModel
    from twinkle.utils.framework import Torch
    from twinkle.utils.grad_clip import normalize_and_clip_grad_norm

    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    try:
        config = DeepseekV4Config(
            vocab_size=32, hidden_size=32, moe_intermediate_size=16, num_hidden_layers=2,
            num_attention_heads=2, head_dim=16, q_lora_rank=16, n_routed_experts=2, num_experts_per_tok=1,
            o_groups=2, o_lora_rank=8, index_n_heads=2, index_head_dim=16, index_topk=2,
            partial_rotary_factor=0.5, max_position_embeddings=128, use_cache=False,
            layer_types=['heavily_compressed_attention', 'compressed_sparse_attention'])
        torch.manual_seed(42)
        init_kwargs = dict(dtype=torch.bfloat16, attn_implementation='eager')
        if checkpoint_dir is None:
            model = DeepseekV4ForCausalLM._from_config(config, **init_kwargs)
            sink_dtype = model.model.layers[0].self_attn.sinks.dtype
        else:
            os.environ.update(LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(world_size))
            sink_dtype = torch.float32
            if rank == 0:
                source = DeepseekV4ForCausalLM._from_config(config, **init_kwargs)
                if ep_size > 1:
                    table = source.model.layers[0].mlp.gate.tid2eid
                    table.copy_(torch.arange(table.size(0)).remainder(2).view_as(table))
                source.save_pretrained(checkpoint_dir)
                model = DeepseekV4ForCausalLM.from_pretrained(checkpoint_dir, **init_kwargs)
                assert model.model.layers[0].input_layernorm.weight.dtype == torch.float32
            else:
                with init_empty_weights(include_buffers=False):
                    model = DeepseekV4ForCausalLM._from_config(config, **init_kwargs)
                # Reproduce the 5.14 meta constructor layout even on HF versions
                # that now explicitly construct this norm in FP32.
                model.model.layers[0].input_layernorm.bfloat16()
        mesh = DeviceMesh.from_sizes(fsdp_size=world_size, device_type='cpu', ep_size=ep_size)
        strategy = NativeFSDPStrategy(device_mesh=mesh, mixed_precision='bf16', enable_ep=ep_size > 1,
                                      memory_efficient_init=checkpoint_dir is not None)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        if ep_size > 1:
            expert_key = 'model.layers.0.mlp.experts.down_proj'
            initial = [model.state_dict()[expert_key].clone() if rank == 0 else None]
            dist.broadcast_object_list(initial, src=0)
            strategy.capture_pre_ep_state_if_needed(model, enable_ep=True)
            specs = apply_expert_parallel(model, mesh, ep_fsdp_device_mesh=strategy.ep_fsdp_device_mesh)
            assert len(specs) == config.num_hidden_layers
        model, optimizer = strategy.wrap_model(model, optimizer)
        if checkpoint_dir is not None:
            assert model.model.layers[0].input_layernorm.weight.dtype == torch.float32
        ids = torch.full((1, 8), rank % 2 + 2)
        logits = model(ids).logits.float()
        logits.square().mean().backward()
        if ep_size > 1:
            baseline = DeepseekV4ForCausalLM.from_pretrained(checkpoint_dir, **init_kwargs)
            baseline_strategy = NativeFSDPStrategy(device_mesh=mesh, mixed_precision='bf16', enable_ep=False)
            baseline, _ = baseline_strategy.wrap_model(baseline)
            expected_logits = baseline(ids).logits.float()
            torch.testing.assert_close(logits, expected_logits, atol=3e-3, rtol=0.03)
            expected_logits.square().mean().backward()
            full_grad = Torch.to_local_tensor(baseline.get_parameter(expert_key).grad)
            expert = model.get_parameter(expert_key)
            local_grad = Torch.to_local_tensor(expert.grad) if expert.grad is not None else torch.zeros_like(
                Torch.to_local_tensor(expert))
            local_slice = slice(specs[0].local_start, specs[0].local_end)
            expected_grad = full_grad[local_slice].float()
            torch.testing.assert_close(local_grad.float(), expected_grad,
                                       atol=max(1e-14, float(full_grad.abs().max()) * 0.02), rtol=0.05)
            with patch.object(Platform, 'get_local_device', return_value='cpu'):
                norm = normalize_and_clip_grad_norm(model.parameters(), num_tokens=world_size * ids.numel(),
                                                    max_grad_norm=1.0, norm_type=2, group=dist.group.WORLD,
                                                    **strategy.get_ep_clip_kwargs(model))
            assert 0 < norm < float('inf')
        optimizer.step()
        if ep_size > 1:
            with patch.object(Platform, 'get_local_device', return_value='cpu'):
                saved = strategy.get_full_state_dict(model, rank0_only=True)
            if rank == 0:
                assert saved[expert_key].shape == initial[0].shape
                assert not torch.equal(saved[expert_key], initial[0])
                trained_path = os.path.join(checkpoint_dir, 'trained')
                model.save_pretrained(trained_path, state_dict=saved)
                reloaded = DeepseekV4ForCausalLM.from_pretrained(trained_path, **init_kwargs)
                torch.testing.assert_close(reloaded.get_parameter(expert_key), saved[expert_key])
            else:
                assert not saved
            gate_key = 'model.layers.0.mlp.experts.gate_up_proj'
            reference = [saved.get(expert_key), saved.get(gate_key)]
            dist.broadcast_object_list(reference, src=0)
        strategy.offload_to_cpu(model, optimizer)
        weights = ((name, Torch.to_local_tensor(tensor)) for name, tensor in model.state_dict().items())
        converter = create_weight_converter(config, None, receiver='vllm', device_type='npu')
        if ep_size > 1:
            actor = object.__new__(TransformersModel)
            torch.nn.Module.__init__(actor)
            actor.model, actor.strategy = model, strategy
            actor._weight_converters = {'vllm': converter}
            actor._model_wrapped = True
            with patch.object(Platform, 'get_local_device', return_value='cpu'), \
                    patch.object(Torch, 'get_device', return_value='cpu'):
                entries = list(actor._get_weight_generator(adapter_name='', merge_and_sync=True, weight_format='vllm'))
            keys = dict(entries)
            assert len(keys) == len(entries)
            for expert, expected in enumerate(reference[0]):
                prefix = f'layers.0.ffn.experts.{expert}.'
                gate, up = reference[1][expert].chunk(2)
                torch.testing.assert_close(keys[prefix + 'w1.weight'], gate)
                torch.testing.assert_close(keys[prefix + 'w2.weight'], expected)
                torch.testing.assert_close(keys[prefix + 'w3.weight'], up)
        else:
            keys = dict(converter.convert(weights))
        assert keys['layers.0.ffn.experts.1.w2.weight'].dtype == torch.bfloat16
        assert keys['layers.0.attn.attn_sink'].dtype == sink_dtype
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('pretrained', [False, True])
def test_full_parameter_v4_fsdp_step_and_export(tmp_path, pretrained):
    pytest.importorskip('transformers.models.deepseek_v4')
    checkpoint_dir = str(tmp_path / 'checkpoint') if pretrained else None
    torch.multiprocessing.spawn(_train_tiny_actor, args=((tmp_path / 'pg').as_uri(), checkpoint_dir), nprocs=2)


@pytest.mark.parametrize('world_size', [2, 4])
def test_v4_actor_ep_step_save_and_publish(tmp_path, world_size):
    pytest.importorskip('transformers.models.deepseek_v4')
    torch.multiprocessing.spawn(_train_tiny_actor, args=((tmp_path / 'pg').as_uri(), str(tmp_path / 'checkpoint'),
                                                       2, world_size), nprocs=world_size)
