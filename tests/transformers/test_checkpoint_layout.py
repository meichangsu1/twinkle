# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch

from twinkle.model.transformers.checkpoint_layout import CheckpointLayout, ExpertSource, TensorSource


def _tiny_dsv4_config():
    from transformers import DeepseekV4Config
    return DeepseekV4Config(
        vocab_size=32, hidden_size=32, moe_intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=2, head_dim=16, q_lora_rank=16, n_routed_experts=4, num_experts_per_tok=1,
        o_groups=2, o_lora_rank=8, index_n_heads=2, index_head_dim=16, index_topk=2,
        partial_rotary_factor=0.5, max_position_embeddings=128, use_cache=False,
        compress_rates={'heavily_compressed_attention': 8, 'compressed_sparse_attention': 4},
        layer_types=['heavily_compressed_attention', 'compressed_sparse_attention'])


def _save_tiny_dsv4(directory):
    from transformers import DeepseekV4ForCausalLM

    torch.manual_seed(7)
    model = DeepseekV4ForCausalLM._from_config(_tiny_dsv4_config(), dtype=torch.bfloat16)
    # Route ids are a persistent int64 buffer; perturb them so a re-init could not reproduce them.
    table = model.model.layers[0].mlp.gate.tid2eid
    table.copy_(torch.arange(table.size(0)).remainder(2).view_as(table))
    model.save_pretrained(directory)


@pytest.fixture
def dsv4_checkpoint(tmp_path):
    pytest.importorskip('transformers.models.deepseek_v4')
    _save_tiny_dsv4(str(tmp_path))
    return str(tmp_path)


def _load_layout(checkpoint_dir):
    from transformers import DeepseekV4ForCausalLM

    reference = DeepseekV4ForCausalLM.from_pretrained(checkpoint_dir)
    reference_sd = reference.state_dict()
    layout = CheckpointLayout.from_model_dir(
        checkpoint_dir,
        model_type='deepseek_v4',
        runtime_keys=reference_sd.keys(),
        base_model_prefix=reference.base_model_prefix)
    assert layout is not None
    return layout, reference_sd


def test_layout_covers_every_runtime_key(dsv4_checkpoint):
    layout, reference_sd = _load_layout(dsv4_checkpoint)
    assert set(reference_sd) <= set(layout.sources)


def test_layout_read_matches_from_pretrained_bits_and_dtype(dsv4_checkpoint):
    layout, reference_sd = _load_layout(dsv4_checkpoint)
    for name, expected in reference_sd.items():
        actual = layout.read(name)
        assert actual.dtype == expected.dtype, name
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_forward_and_reverse_maps_are_mutually_inverse(dsv4_checkpoint):
    from transformers.core_model_loading import rename_source_key

    from twinkle.model.transformers.checkpoint_layout import _supported_conversions
    layout, reference_sd = _load_layout(dsv4_checkpoint)
    renamings, converters = _supported_conversions('deepseek_v4')
    single_origins, expert_origins = set(), set()
    for name in reference_sd:
        origin = layout.origin_name(name)
        if origin is not None:
            assert isinstance(layout.sources[name], TensorSource)
            assert layout.expert_origin_names(name) is None
            single_origins.add(origin)
            origins = (origin,)
        else:
            parts = layout.expert_origin_names(name)
            assert parts is not None, name
            origins = tuple(key for part in parts for key in part)
            expert_origins.update(origins)
        # Reversing through the layout and forward-renaming again must land on the
        # same runtime name (renames are not invertible by themselves, e.g. `.norm.`).
        for key in origins:
            renamed, source_pattern = rename_source_key(key, renamings, converters, 'model',
                                                        dict.fromkeys(reference_sd))
            if renamed not in reference_sd and key in reference_sd:
                renamed, source_pattern = rename_source_key(
                    key, [], [], base_model_prefix='model', meta_state_dict=dict.fromkeys(reference_sd))
            assert renamed == name, f'{key} -> {renamed} != {name}'
            if layout.sources[name].__class__ is ExpertSource:
                assert source_pattern is not None
    # The reverse map is injective: no checkpoint key backs two runtime names.
    assert len(single_origins) + len(expert_origins) == len(set(single_origins) | set(expert_origins))


def test_expert_source_layout(dsv4_checkpoint):
    layout, reference_sd = _load_layout(dsv4_checkpoint)
    gate_up = 'model.layers.0.mlp.experts.gate_up_proj'
    down = 'model.layers.0.mlp.experts.down_proj'
    assert isinstance(layout.sources[gate_up], ExpertSource)
    parts = layout.expert_origin_names(gate_up)
    assert len(parts) == 2 and all(len(part) == 4 for part in parts)
    assert all('.w1.' in key for key in parts[0]) and all('.w3.' in key for key in parts[1])
    assert all('.w2.' in key for key in layout.expert_origin_names(down)[0])
    assert layout.origin_name(gate_up) is None
    assert layout.origin_name('model.norm.weight') == 'model.norm.weight'
    assert layout.origin_name('lm_head.weight') == 'head.weight'


def test_read_rows_and_experts_slice_like_from_pretrained(dsv4_checkpoint):
    layout, reference_sd = _load_layout(dsv4_checkpoint)
    gate_up = 'model.layers.0.mlp.experts.gate_up_proj'
    down = 'model.layers.0.mlp.experts.down_proj'
    embed = 'model.embed_tokens.weight'
    cases = [
        (embed, dict(rows=slice(2, 5)), reference_sd[embed][2:5]),
        (embed, dict(rows=slice(0, 32)), reference_sd[embed]),
        (gate_up, dict(experts=range(1, 3)), reference_sd[gate_up][1:3]),
        (gate_up, dict(rows=slice(4, 12)), reference_sd[gate_up][:, 4:12]),
        (gate_up, dict(experts=range(1, 2), rows=slice(0, 8)), reference_sd[gate_up][1:2, 0:8]),
        (down, dict(experts=range(2, 4), rows=slice(3, 9)), reference_sd[down][2:4, 3:9]),
        (down, dict(experts=range(0, 4)), reference_sd[down]),
        (gate_up, dict(experts=range(0, 0)), reference_sd[gate_up][0:0]),
    ]
    for name, kwargs, expected in cases:
        actual = layout.read(name, **kwargs)
        assert actual.dtype == expected.dtype, (name, kwargs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError):
        layout.read(embed, experts=range(1))
    with pytest.raises(ValueError):
        layout.read(gate_up, experts=range(3, 9))
    with pytest.raises(ValueError):
        layout.read(embed, rows=slice(0, 99))
    with pytest.raises(ValueError):
        layout.read(embed, rows=slice(0, 8, 2))


def test_layout_without_runtime_keys_still_builds(dsv4_checkpoint):
    layout = CheckpointLayout.from_model_dir(dsv4_checkpoint, model_type='deepseek_v4')
    assert layout is not None
    # Without the runtime key set the `.norm.` fallback cannot fire, so the final norm
    # keeps its forward-renamed (wrong) name; the loading path always passes runtime keys.
    assert 'model.kv_norm.weight' in layout.sources


def test_plain_model_without_conversion_table(tmp_path):
    pytest.importorskip('transformers.models.qwen2')
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)
    torch.manual_seed(3)
    model = Qwen2ForCausalLM(config)
    model.save_pretrained(str(tmp_path))
    reference_sd = Qwen2ForCausalLM.from_pretrained(str(tmp_path)).state_dict()
    for model_type in (None, 'qwen2'):
        layout = CheckpointLayout.from_model_dir(
            str(tmp_path), model_type=model_type, runtime_keys=reference_sd.keys(),
            base_model_prefix='model')
        assert layout is not None
        assert set(reference_sd) <= set(layout.sources)
        assert all(isinstance(source, TensorSource) for source in layout.sources.values())
        for name, expected in reference_sd.items():
            assert layout.origin_name(name) == name
            torch.testing.assert_close(layout.read(name), expected, rtol=0, atol=0)


def test_sharded_checkpoint_layout(tmp_path):
    pytest.importorskip('transformers.models.deepseek_v4')
    from transformers import DeepseekV4ForCausalLM

    _save_tiny_dsv4(str(tmp_path))
    reference_sd = DeepseekV4ForCausalLM.from_pretrained(str(tmp_path)).state_dict()
    DeepseekV4ForCausalLM.from_pretrained(str(tmp_path)).save_pretrained(
        str(tmp_path / 'sharded'), max_shard_size='4KB')
    layout = CheckpointLayout.from_model_dir(
        str(tmp_path / 'sharded'), model_type='deepseek_v4', runtime_keys=reference_sd.keys(),
        base_model_prefix='model')
    assert layout is not None
    assert set(reference_sd) <= set(layout.sources)
    assert len({source.file for source in layout.sources.values() if isinstance(source, TensorSource)}) > 1
    for name, expected in reference_sd.items():
        torch.testing.assert_close(layout.read(name), expected, rtol=0, atol=0)


def test_unsupported_conversion_table_returns_none(tmp_path):
    pytest.importorskip('transformers.models.qwen2')
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.conversion_mapping import Chunk, WeightConverter, register_checkpoint_conversion_mapping

    config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)
    Qwen2ForCausalLM(config).save_pretrained(str(tmp_path))
    register_checkpoint_conversion_mapping(
        'twinkle_fake_chunked',
        [WeightConverter('mlp.gate_up_proj.weight', ['mlp.gate_proj.weight', 'mlp.up_proj.weight'],
                         operations=[Chunk(dim=0)])])
    assert CheckpointLayout.supports_model_dir(str(tmp_path), 'twinkle_fake_chunked') is False
    assert CheckpointLayout.from_model_dir(str(tmp_path), model_type='twinkle_fake_chunked') is None


def test_missing_or_invalid_directories():
    assert CheckpointLayout.from_model_dir('/nonexistent-dir') is None
    assert CheckpointLayout.supports_model_dir('/nonexistent-dir') is False
