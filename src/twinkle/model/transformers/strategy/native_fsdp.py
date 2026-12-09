# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import socket
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh as TorchDeviceMesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Mapping, Optional, Set

from twinkle.model.state_dict_utils import (
    MODULES_TO_SAVE_SEGMENT,
    collect_local_state,
    is_lora_state_key,
    key_belongs_to_adapter,
)
from twinkle.model.transformers.checkpoint_layout import ExpertSource, TensorSource
from twinkle.utils import DeviceMesh, Platform, get_logger, torch_util
from twinkle.utils.framework import Torch
from twinkle.utils.torch_utils import clone_state_dict_to_cpu
from .base import TransformerStrategyBase
from .base import fsdp_pretrained_load_context
from .mixed_precision import parse_mp_overrides

if TYPE_CHECKING:
    from torch.distributed.fsdp import MixedPrecisionPolicy

logger = get_logger()

PEFT_BASE_PREFIX = 'base_model.model.'
PEFT_BASE_LAYER_SEGMENT = 'base_layer'


def _shard_fp32_modules(model, *, mesh, reshard_after_forward):
    # FSDP parameter groups require one storage dtype; keep FP32 modules separate from the BF16 group.
    for module in model.modules():
        if (not getattr(module, 'keep_fp32', False) or isinstance(module, FSDPModule)
                or next(module.parameters(), None) is None):
            continue
        fully_shard(module, mesh=mesh, reshard_after_forward=reshard_after_forward, mp_policy=_build_mp_policy('no'))


class NativeFSDPStrategy(TransformerStrategyBase):

    def __init__(self,
                 device_mesh: Optional[DeviceMesh] = None,
                 mixed_precision: Literal['no', 'fp8', 'fp16', 'bf16'] = 'bf16',
                 fsdp_config: Dict[str, Any] = None,
                 memory_efficient_init: bool = False,
                 enable_ep: bool = True,
                 ep_size: Optional[int] = None):
        self.device_mesh = device_mesh
        self.mixed_precision = mixed_precision
        self.fsdp_config = fsdp_config or {}
        # Per-field precision overrides from fsdp_config['mixed_precision'], resolved (and
        # validated) once at construction; empty means the mixed_precision string alone rules.
        self._mp_overrides = parse_mp_overrides(self.fsdp_config.get('mixed_precision'))
        _check_mp_dtypes(mixed_precision, self._mp_overrides)
        self._memory_efficient_init = memory_efficient_init
        self.enable_ep = enable_ep
        self.ep_fsdp_device_mesh = self._build_ep_fsdp_device_mesh(ep_size) if enable_ep else None
        self._rank0_pre_ep_full_state_dict = None
        self._adapter_full_state_dict = None
        self._pre_ep_state_captured = False
        self._streaming_checkpoint_layout = None

    def pretrained_load_context(self):
        # Native FSDP loads pretrained weights via rank0 broadcast during wrap_model(); avoid
        # transformers' FSDP loading env, which can hang non-rank0 ranks in from_pretrained barriers.
        return fsdp_pretrained_load_context(False)

    def init_kwargs(self) -> Dict[str, Any]:
        # Sharding happens in wrap_model(), so model construction needs nothing extra.
        return {}

    def use_rank0_pretrained_broadcast(self) -> bool:
        return self._memory_efficient_init and self.device_mesh is not None

    def is_pretrained_loading_source(self) -> bool:
        rank, _, source_rank, _ = _get_local_rank_info()
        return rank == source_rank

    def set_streaming_checkpoint_layout(self, layout) -> None:
        self._streaming_checkpoint_layout = layout

    def use_streaming_checkpoint_load(self) -> bool:
        """Materialize shards by reading the safetensors checkpoint on every rank (no full model)."""
        return self._streaming_checkpoint_layout is not None and self.use_rank0_pretrained_broadcast()

    def capture_pre_ep_state_if_needed(self, model, *, enable_ep: bool) -> None:
        if self._pre_ep_state_captured:
            return
        if not (enable_ep and self.use_rank0_pretrained_broadcast()):
            return
        if self.use_streaming_checkpoint_load():
            # Expert rows are re-read from the checkpoint at materialization; cloning the
            # full pre-EP state dict would double host memory for nothing.
            self._pre_ep_state_captured = True
            return
        is_source_rank = self.is_pretrained_loading_source()
        self.set_rank0_pre_ep_full_state_dict(clone_state_dict_to_cpu(model.state_dict()) if is_source_rank else {})
        self._pre_ep_state_captured = True

    def set_rank0_pre_ep_full_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self._rank0_pre_ep_full_state_dict = state_dict

    def set_adapter_full_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self._adapter_full_state_dict = state_dict

    def load_peft_weights(self, model, adapter_weights: Mapping[str, torch.Tensor], adapter_name: str) -> None:
        from peft.utils import set_peft_model_state_dict

        fsdp_world_size = self.device_mesh.fsdp_world_size if self.device_mesh is not None else 1
        if fsdp_world_size > 1:
            _load_peft_weights_for_native_fsdp2(model, adapter_weights, adapter_name, self)
        else:
            set_peft_model_state_dict(model, adapter_weights, adapter_name=adapter_name)

    def _build_ep_fsdp_device_mesh(self, ep_size: Optional[int] = None) -> Optional[TorchDeviceMesh]:
        if self.device_mesh is None:
            return None
        ep_size = ep_size or self.device_mesh.ep_size or 1
        if ep_size <= 1:
            return None
        import numpy as np
        world_size = self.device_mesh.world_size
        ep_fsdp_size = self.device_mesh.ep_fsdp_size or (world_size // ep_size)
        ep_mesh = DeviceMesh(
            mesh=np.arange(world_size).reshape(ep_size, ep_fsdp_size),
            mesh_dim_names=('ep', 'ep_fsdp'),
            device_type=self.device_mesh.device_type,
        )
        return ep_mesh.to_torch_device_mesh()

    def wrap_model(self, model, optimizer=None, *additional_optimizers):
        optimizers = (optimizer, *additional_optimizers)
        if self.device_mesh is None:
            return (model, *optimizers)
        fsdp_mesh = _build_fsdp_mesh(self.device_mesh)
        if fsdp_mesh is None:
            # FSDP has nothing to shard with a single rank, but callers still expect the model
            # placed on the worker's local device before CUDA inputs reach it.
            model = model.to(torch.device(Platform.get_local_device()))
        if fsdp_mesh is not None:
            ep_enabled = (self.enable_ep and self.ep_fsdp_device_mesh is not None)

            # Drop optimizer references to pre-shard params before fully_shard to reduce peak memory.
            for optimizer in optimizers:
                if optimizer is not None:
                    _unbind_optimizer_params(optimizer)

            use_meta = self.use_rank0_pretrained_broadcast()
            streaming_checkpoint = use_meta and self.use_streaming_checkpoint_load()

            original_sd = None
            saved_buffers = None
            adapter_source_sd = {}
            adapter_full_sd = {}
            if use_meta:
                is_source_rank = self.is_pretrained_loading_source()
                adapter_full_sd = (
                    self._adapter_full_state_dict if is_source_rank and self._adapter_full_state_dict else {})
                if streaming_checkpoint:
                    # Every rank built the model on meta, so no full state dict exists anywhere;
                    # the checkpoint shard source reads each rank's rows from disk instead.
                    original_sd = {}
                    if dist.get_rank() == 0:
                        # PEFT's attach-time init ran on meta tensors and produced no values;
                        # regenerate them here for the adapter broadcast path to distribute.
                        _materialize_meta_adapter_parameters(model, adapter_full_sd=adapter_full_sd)
                    adapter_source_sd = _collect_adapter_source_state(model.state_dict())
                    saved_buffers = _get_non_persistent_buffers(model) if is_source_rank else {}
                else:
                    if ep_enabled and self._rank0_pre_ep_full_state_dict is not None:
                        original_sd = self._rank0_pre_ep_full_state_dict if is_source_rank else {}
                    else:
                        original_sd = model.state_dict() if is_source_rank else {}
                    adapter_source_sd = _collect_adapter_source_state(model.state_dict())
                    saved_buffers = _get_non_persistent_buffers(model) if is_source_rank else {}
                    if is_source_rank:
                        model = model.to(torch.device('meta'))
                        if hasattr(model, 'tie_weights'):
                            model.tie_weights()

            if ep_enabled:
                _ensure_moe_patched_if_needed(model, self.ep_fsdp_device_mesh)
                # Meta loading materializes shards in _broadcast_sharded_state_dict; allocating
                # every EP-local expert here could exceed device memory even when the shards fit.
                if not use_meta:
                    _place_ep_experts_on_local_device(model, self.ep_fsdp_device_mesh)
            mp_policy = _build_mp_policy(self.mixed_precision, self._mp_overrides)
            logger.info(
                "FSDP precision: parameter_storage_dtypes=%s, mixed_precision=%s, policy=%s",
                sorted({str(param.dtype) for param in model.parameters()}),
                self.mixed_precision, mp_policy)
            reshard_after_forward = self.fsdp_config.get('reshard_after_forward', True)

            if ep_enabled:
                _ensure_ep_fsdp_supported(model)

            experts_map = _collect_ep_experts_map(model) if ep_enabled else {}
            expert_params = _collect_expert_params(model) if self.enable_ep else None
            # Caller-declared frozen towers (swift passes the module paths) stay out of sharding, so a
            # text-only batch does not have to run them and no dummy media is injected for them.
            frozen_tower_params = set()
            for path in self.fsdp_config.get('ignored_modules') or ():
                frozen_tower_params.update(model.get_submodule(path).parameters())
            ignored = (expert_params or set()) | frozen_tower_params or None

            layers = _get_decoder_layers(model)
            layer_pairs = []
            if layers is not None:
                for layer_mod in layers:
                    experts_mod = _find_experts_in_layer(layer_mod, experts_map)
                    layer_pairs.append((layer_mod, experts_mod))

            world_size = self.device_mesh.world_size
            ep_fsdp_mesh_1d = self.ep_fsdp_device_mesh['ep_fsdp'] if ep_enabled else None

            _shard_fp32_modules(model, mesh=fsdp_mesh, reshard_after_forward=reshard_after_forward)

            for layer_mod, experts_mod in layer_pairs:
                layer_mod._fsdp_modules = []

                if experts_mod is not None and ep_fsdp_mesh_1d is not None and ep_fsdp_mesh_1d.size() > 1:
                    from torch.distributed.tensor import Shard

                    ep_mp_policy = _build_ep_mp_policy(mp_policy)
                    fully_shard(
                        experts_mod,
                        mesh=ep_fsdp_mesh_1d,
                        reshard_after_forward=reshard_after_forward,
                        mp_policy=ep_mp_policy,
                        shard_placement_fn=lambda param: Shard(1),
                    )
                    if hasattr(experts_mod, 'set_gradient_divide_factor'):
                        experts_mod.set_gradient_divide_factor(world_size)
                        if (dist.get_backend(ep_fsdp_mesh_1d.get_group()) in ('gloo', 'hccl')
                                and hasattr(experts_mod, 'set_force_sum_reduction_for_comms')):
                            # EP uses a divisor larger than the FSDP group. Preserve that divisor
                            # while avoiding the NCCL-specific PREMUL_SUM collective.
                            experts_mod.set_force_sum_reduction_for_comms(True)
                    layer_mod._fsdp_modules.append(experts_mod)

                fully_shard(
                    layer_mod,
                    mesh=fsdp_mesh,
                    reshard_after_forward=reshard_after_forward,
                    mp_policy=mp_policy,
                    ignored_params=ignored,
                )
                layer_mod._fsdp_modules.append(layer_mod)

            fully_shard(
                model,
                mesh=fsdp_mesh,
                reshard_after_forward=reshard_after_forward,
                mp_policy=mp_policy,
                ignored_params=ignored,
            )

            if use_meta:
                device_type = self.device_mesh.device_type or 'cuda'
                expert_shard_specs = _collect_ep_expert_shard_specs(model) if ep_enabled else {}
                rank_to_ep_rank = _build_rank_to_ep_rank(self.ep_fsdp_device_mesh) if ep_enabled else {}
                if streaming_checkpoint:
                    state_source = _CheckpointShardSource(self._streaming_checkpoint_layout)
                else:
                    state_source = _BroadcastStateSource(original_sd or {})
                _broadcast_sharded_state_dict(
                    model,
                    state_source,
                    device_type=device_type,
                    expert_shard_specs=expert_shard_specs,
                    rank_to_ep_rank=rank_to_ep_rank,
                    adapter_source_sd=adapter_source_sd,
                    adapter_full_sd=adapter_full_sd,
                )
                self._adapter_full_state_dict = None
                target_device = torch.device(device_type)
                _broadcast_non_persistent_buffers(model, saved_buffers or {}, device=target_device)
                if hasattr(model, 'tie_weights'):
                    model.tie_weights()

            if ep_enabled and layer_pairs and self.fsdp_config.get('manual_prefetch', False):
                _setup_manual_prefetch([lp[0] for lp in layer_pairs])

            # FSDP2 neither shards nor device-places ignored_params; place frozen towers on the local
            # device explicitly, restoring their weights from the captured source under meta broadcast.
            local_device = torch.device(Platform.get_local_device())
            for path in self.fsdp_config.get('ignored_modules') or ():
                tower = model.get_submodule(path)
                if use_meta and not streaming_checkpoint:
                    tower_sd = {
                        k[len(path) + 1:]: v
                        for k, v in (original_sd or {}).items() if k.startswith(path + '.')
                    }
                    if tower_sd:
                        tower.load_state_dict(tower_sd, strict=False, assign=True)
                tower.to(local_device)

            if ep_enabled:
                _rebuild_ep_param_groups(model)

            # Capture FSDP2 dtype bookkeeping while adapters are ENABLED (a disable_adapter() first
            # forward would capture _orig_dtype=None); pre-run _lazy_init on the outermost FSDP module.
            fsdp_root = model if isinstance(model, FSDPModule) else next(
                (m for m in model.modules() if isinstance(m, FSDPModule)), None)
            if fsdp_root is not None:
                fsdp_root._get_fsdp_state()._lazy_init()

        return (model, *(_rebind_optimizer(optimizer, model) if optimizer is not None else None
                         for optimizer in optimizers))

    def _prepare_optimizer_state_dict_options(self, *, for_load: bool):
        from torch.distributed.checkpoint.state_dict import StateDictOptions

        return StateDictOptions(
            full_state_dict=True,
            cpu_offload=not for_load,
            broadcast_from_rank0=for_load and dist.is_available() and dist.is_initialized(),
        )

    def needs_wrapped_optimizer_state(self) -> bool:
        return self.device_mesh is not None

    def save_optimizer_checkpoint(self, model, optimizer, output_path: str, *, param_name_mapping=None,
                                  param_state_transform=None):
        import torch

        from twinkle.model.state_dict_utils import remap_optimizer_state_names, transform_optimizer_state_tensors
        if not self.needs_wrapped_optimizer_state():
            if Platform.is_master():
                optim_state = optimizer.state_dict()
                remap_optimizer_state_names(optim_state, param_name_mapping or {})
                if param_state_transform is not None:
                    transform_optimizer_state_tensors(optim_state, param_state_transform)
                torch.save(optim_state, output_path)
            return

        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict

        # An EP-local expert parameter has an FSDP mesh but no DTensor placement for EP.
        # DCP's rank-zero full state alone therefore only contains the first EP rank's moments.
        ep_mesh = getattr(self, 'ep_fsdp_device_mesh', None)
        expert_adapter = ep_mesh is not None and any(
            is_lora_state_key(name) for name in _detect_ep_expert_names(self.unwrap_model(model)))
        options = StateDictOptions() if expert_adapter else self._prepare_optimizer_state_dict_options(for_load=False)
        optim_state = get_optimizer_state_dict(model, optimizer, options=options)
        writer = Platform.is_master()
        if expert_adapter:
            ep_rank = ep_mesh['ep'].get_local_rank()
            writer = ep_mesh['ep_fsdp'].get_local_rank() == 0
            for slots in optim_state['state'].values():
                for name, value in slots.items():
                    if isinstance(value, torch.Tensor):
                        value = torch_util.to_local_tensor(value)
                        slots[name] = value.cpu() if writer else None
            if writer:
                optim_state['twinkle_ep_rank'] = ep_rank
                optim_state['twinkle_ep_size'] = ep_mesh['ep'].size()
                if ep_rank:
                    output_path = f'{output_path}.ep{ep_rank}'
        if writer:
            # DCP requires an entry for every optimizer parameter; Adam leaves unused parameters uninitialized.
            for group in optim_state['param_groups']:
                for name in group['params']:
                    optim_state['state'].setdefault(name, {})
            remap_optimizer_state_names(optim_state, param_name_mapping or {})
            if param_state_transform is not None:
                transform_optimizer_state_tensors(optim_state, param_state_transform)
            torch.save(optim_state, output_path)

    def load_optimizer_checkpoint(self, model, optimizer, input_path: str, *, param_name_mapping=None,
                                  param_state_transform=None):
        import torch

        from twinkle.model.state_dict_utils import remap_optimizer_state_names, transform_optimizer_state_tensors
        if not self.needs_wrapped_optimizer_state():
            # weights_only=True: optimizer state is tensors + plain containers (verified), so a
            # hostile checkpoint's pickle payload never reaches an unrestricted unpickler.
            optim_state = torch.load(input_path, map_location='cpu', weights_only=True)
            remap_optimizer_state_names(optim_state, param_name_mapping or {})
            if param_state_transform is not None:
                transform_optimizer_state_tensors(optim_state, param_state_transform)
            optimizer.load_state_dict(optim_state)
            return

        from torch.distributed.checkpoint.state_dict import set_optimizer_state_dict

        options = self._prepare_optimizer_state_dict_options(for_load=True)
        master = Platform.is_master()
        optim_state = torch.load(input_path, map_location='cpu', weights_only=True) if master else {}
        if master:
            remap_optimizer_state_names(optim_state, param_name_mapping or {})
        metadata = [optim_state.get('twinkle_ep_size'),
                    {name for name, slots in optim_state.get('state', {}).items() if not slots}]
        if dist.is_initialized():
            dist.broadcast_object_list(metadata, src=0)
        saved_ep_size, empty_states = metadata
        if saved_ep_size is not None:
            ep_mesh = self.ep_fsdp_device_mesh
            if ep_mesh is None or ep_mesh['ep'].size() != saved_ep_size:
                raise ValueError(f'This optimizer checkpoint requires actor EP size {saved_ep_size}.')
            ep_rank = ep_mesh['ep'].get_local_rank()
            if not master:
                # Several FSDP ranks on the same node can share the mapped CPU pages.
                rank_path = f'{input_path}.ep{ep_rank}' if ep_rank else input_path
                optim_state = torch.load(rank_path, map_location='cpu', weights_only=True, mmap=True)
                remap_optimizer_state_names(optim_state, param_name_mapping or {})
            if optim_state.pop('twinkle_ep_size') != saved_ep_size or optim_state.pop('twinkle_ep_rank') != ep_rank:
                raise ValueError(f'Wrong expert optimizer shard for EP rank {ep_rank}.')
            empty_states = {name for name, slots in optim_state['state'].items() if not slots}
            options.broadcast_from_rank0 = False
        if optim_state and param_state_transform is not None:
            transform_optimizer_state_tensors(optim_state, param_state_transform)
        set_optimizer_state_dict(
            model,
            optimizer,
            optim_state,
            options=options,
        )
        # DCP initializes every Adam slot before loading; explicitly empty snapshots remain lazy.
        parameters = dict(model.named_parameters())
        for name in empty_states:
            optimizer.state.pop(parameters[name], None)

    def get_ep_clip_kwargs(self, model) -> Dict[str, Any]:
        """Return EP-aware kwargs for normalize_and_clip_grad_norm."""
        model = self.unwrap_model(model)
        ep_clip_kwargs = {}
        if hasattr(model, '_ep_param_groups'):
            ep_clip_kwargs['ep_param_groups'] = model._ep_param_groups
            if self.ep_fsdp_device_mesh is not None:
                ep_clip_kwargs['ep_group'] = self.ep_fsdp_device_mesh['ep'].get_group()
                ep_clip_kwargs['ep_fsdp_group'] = self.ep_fsdp_device_mesh['ep_fsdp'].get_group()
        return ep_clip_kwargs

    def adjust_optimizer_kwargs(self, optimizer_cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Disable default foreach updates for mixed FSDP DTensors and local EP tensors."""
        if not self.enable_ep or 'foreach' in kwargs:
            return kwargs
        from torch.optim import SGD, Adam, AdamW
        if (optimizer_cls in ('AdamW', 'Adam', 'SGD')
                or (isinstance(optimizer_cls, type) and issubclass(optimizer_cls, (AdamW, Adam, SGD)))):
            kwargs['foreach'] = False
        return kwargs

    def unwrap_model(self, model):
        return model

    def offload_to_cpu(self, model, optimizer=None, *, offload_model: bool = True) -> None:
        """Move this rank's FSDP shard and/or optimizer state to CPU.

        Sharded parameters stay DTensors; ``module.to('cpu')`` is the FSDP2 placement move.
        ``offload_model=False`` leaves the shard resident. :meth:`reload_to_gpu` restores only
        what this call moved. Passing neither piece still releases the caching allocator.
        """
        import torch
        from twinkle.model.offload import (
            move_grads, move_optimizer_state, offload_record, parameter_device, record_offload,
            release_caching_allocator)

        module = self.unwrap_model(model)
        if not offload_model and optimizer is None:
            release_caching_allocator()
            return
        moved_model, moved_optimizer = offload_record(self)
        # Lazy FSDP wrapping may place an initially CPU model on CUDA between rounds.
        # Refresh the target for each new round, but retain it for repeated offloads.
        if not moved_model and not moved_optimizer:
            self._offload_device = parameter_device(module)
        if offload_model and not moved_model:
            # Blocking copy: FSDP's ``_apply`` may read the CPU tensors before a queued
            # non_blocking transfer has finished.
            module.to('cpu', non_blocking=False)
            move_grads(module, torch.device('cpu'))
        if optimizer is not None and not moved_optimizer:
            move_optimizer_state(optimizer, torch.device('cpu'))
        record_offload(self, model=moved_model or offload_model, optimizer=moved_optimizer or optimizer is not None)
        # The next process to use the device is the colocated sampler. Moving live
        # tensors to CPU is not enough while our allocator keeps their freed blocks.
        release_caching_allocator()

    def reload_to_gpu(self, model, optimizer=None) -> None:
        """Bring back the shard and optimizer state :meth:`offload_to_cpu` moved."""
        import torch
        from twinkle.model.offload import clear_offload_record, move_grads, move_optimizer_state, offload_record

        moved_model, moved_optimizer = offload_record(self)
        if not moved_model and not moved_optimizer:
            return
        device = getattr(self, '_offload_device', None)
        if device is None:
            clear_offload_record(self)
            return
        module = self.unwrap_model(model)
        if moved_model:
            module.to(device, non_blocking=False)
            move_grads(module, device)
        if moved_optimizer and optimizer is not None:
            move_optimizer_state(optimizer, device)
        Torch.synchronize()
        clear_offload_record(self)

    def _ep_gather_context(self):
        """Return (ep_group, ep_world_size) for the EP submesh, or (None, 1) when EP is off."""
        ep_fsdp_mesh = self.ep_fsdp_device_mesh
        if ep_fsdp_mesh is None:
            return None, 1
        return ep_fsdp_mesh['ep'].get_group(), ep_fsdp_mesh['ep'].size()

    @staticmethod
    def _gather_ep_state_tensor(name, tensor, ep_group, ep_world_size, local_experts=None):
        """All-gather one EP-sharded expert tensor back to the full expert set.

        ``local_experts`` is given for a PEFT ``ParamWrapper`` ``lora_B`` (see
        :func:`_rank_major_lora_b_experts`): its columns are regrouped by expert before the
        ranks are concatenated, so the result is the layout PEFT uses without EP.
        """
        tensor = tensor.contiguous().to(Platform.get_local_device())
        if local_experts:
            tensor = tensor.reshape(tensor.size(0), -1, local_experts)
        gathered = [torch.empty_like(tensor) for _ in range(ep_world_size)]
        dist.all_gather(gathered, tensor, group=ep_group)
        if local_experts:
            return torch.cat(gathered, dim=2).flatten(1).cpu()
        return torch.cat(gathered, dim=_ep_expert_state_dict_gather_dim(name)).cpu()

    def iter_ep_expert_shards(self, tensor, dim=0):
        """Visit contiguous expert ranges in global order without gathering all experts on one device.

        Yields ``(first global expert, shard)``. Every rank of the EP group must iterate: each
        step is a broadcast from the rank that owns the range.
        """
        ep_group, size = self._ep_gather_context()
        if size == 1:
            yield 0, tensor
            return
        local = tensor.to(Platform.get_local_device()).contiguous()
        ep_rank = dist.get_rank(ep_group)
        for owner in range(size):
            shard = local if owner == ep_rank else torch.empty_like(local)
            dist.broadcast(shard, src=dist.get_global_rank(ep_group, owner), group=ep_group)
            yield owner * local.size(dim), shard

    def get_full_state_dict(self, model) -> dict:
        """Collect full state dict (with persistent buffers), EP-aware for expert parameters.

        Non-expert tensors reduce to to_local_tensor(tensor).cpu(); EP-sharded expert parameters
        are additionally all-gathered across the EP group to the full expert dim-0.
        """
        unwrapped = self.unwrap_model(model)
        state_dict = {}

        ep_group, ep_world_size = self._ep_gather_context()
        ep_expert_names = _detect_ep_expert_names(unwrapped) if ep_world_size > 1 else set()
        rank_major = _rank_major_lora_b_experts(unwrapped) if ep_expert_names else {}

        for name, tensor in collect_local_state(unwrapped, include_buffers=True).items():
            local_full = torch_util.to_local_tensor(tensor)
            if name in ep_expert_names and ep_group is not None:
                state_dict[name] = self._gather_ep_state_tensor(
                    name, local_full, ep_group, ep_world_size, rank_major.get(name))
            else:
                state_dict[name] = local_full.cpu()

        return state_dict

    def load_full_state_dict(self, model, state_dict) -> None:
        """Load a full (non-sharded) state dict into the (possibly sharded) model, via
        ``set_model_state_dict`` when distributed (FSDP2), else a plain in-place load."""
        if self.device_mesh is not None:
            from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

            from twinkle.model.host_embedding import HostEmbedding
            from twinkle.model.state_dict_utils import with_tied_weight_aliases

            unwrapped = self.unwrap_model(model)
            device_state = HostEmbedding.load_host_state(unwrapped, state_dict)
            aligned = with_tied_weight_aliases(unwrapped, device_state)
            self._probe_load_precision(model, state_dict, after=False)
            set_model_state_dict(
                model,
                aligned,
                options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
            )
            self._probe_load_precision(model, state_dict, after=True)
            return
        unwrapped = self.unwrap_model(model)
        unwrapped.load_state_dict(state_dict, strict=False)

    def get_adapter_state_dict(self, model, adapter_name: str) -> dict:
        """Collect LoRA parameters, trained modules_to_save copies and their buffers, EP-aware."""
        unwrapped = self.unwrap_model(model)
        state_dict = {}

        ep_group, ep_world_size = self._ep_gather_context()
        ep_expert_names = _detect_ep_expert_names(unwrapped) if ep_world_size > 1 else set()
        rank_major = _rank_major_lora_b_experts(unwrapped) if ep_expert_names else {}

        for name, tensor in collect_local_state(unwrapped, include_buffers=True).items():
            if not key_belongs_to_adapter(name, adapter_name):
                continue

            if hasattr(tensor, 'device_mesh') and tensor.device.type != tensor.device_mesh.device_type:
                tensor = tensor.to(Platform.get_local_device())
            local_full = torch_util.to_local_tensor(tensor)
            if name in ep_expert_names and ep_group is not None:
                state_dict[name] = self._gather_ep_state_tensor(
                    name, local_full, ep_group, ep_world_size, rank_major.get(name))
            else:
                state_dict[name] = local_full.cpu()

        return state_dict


def _detect_ep_expert_names(model: nn.Module) -> Set[str]:
    candidate_names = set()
    for fqn, module in model.named_modules():
        if not getattr(module, '_ep_patched', False):
            continue
        experts = getattr(module, 'experts', None)
        if experts is None:
            continue
        experts_prefix = fqn + '.experts.' if fqn else 'experts.'
        for pname, _ in experts.named_parameters():
            candidate_names.add(experts_prefix + pname)
    actual_param_names = {n for n, _ in model.named_parameters()}
    return candidate_names & actual_param_names


def _ep_expert_state_dict_gather_dim(name: str) -> int:
    # PEFT ParamWrapper flattens expert LoRA tensors (A: [r*num_experts, in], B: [out, r*num_experts]).
    # A keeps each expert's rows together, so EP owns a contiguous block on dim 0. B is handled by
    # _rank_major_lora_b_experts; dim 1 only remains for a lora_B that is not a ParamWrapper's.
    if '_twinkle_lora_' in name:
        return 0
    if 'lora_B' in name:
        return 1
    return 0


def _rank_major_lora_b_experts(model: nn.Module) -> Dict[str, int]:
    """{state key: EP-local expert count} for every PEFT ``ParamWrapper`` ``lora_B`` on EP experts.

    ``ParamWrapper`` reads ``lora_B`` as ``[out, r, E]``: column ``j * E + e`` holds rank ``j`` of
    expert ``e``. An EP rank's columns are therefore not a contiguous block of the full tensor;
    gathering and splitting go through the ``[out, r, E]`` view and act on the expert axis.
    """
    names = {}
    for fqn, module in model.named_modules():
        if not getattr(module, '_ep_patched', False):
            continue
        experts = getattr(module, 'experts', None)
        if experts is None:
            continue
        experts_prefix = f'{fqn}.experts.' if fqn else 'experts.'
        for wrapper_name, wrapper in experts.named_modules():
            # ParamWrapper is the only PEFT LoRA layer that names the parameter it adapts.
            if not hasattr(wrapper, 'parameter_name') or not hasattr(wrapper, 'lora_B'):
                continue
            wrapper_prefix = f'{wrapper_name}.lora_B.' if wrapper_name else 'lora_B.'
            for pname, _ in experts.named_parameters():
                if pname.startswith(wrapper_prefix):
                    names[experts_prefix + pname] = int(module._ep_experts_per_rank)
    return names


def _narrow_ep_expert_tensor(value: torch.Tensor, shard_dim: int, ep_rank: int, ep_world_size: int,
                             local_experts: Optional[int] = None) -> torch.Tensor:
    """One EP rank's part of a full expert tensor; ``local_experts`` marks a rank-major ``lora_B``."""
    if local_experts:
        columns = value.reshape(value.size(0), -1, local_experts * ep_world_size)
        return columns.narrow(2, ep_rank * local_experts, local_experts).flatten(1).contiguous()
    chunk = value.size(shard_dim) // ep_world_size
    return value.narrow(shard_dim, ep_rank * chunk, chunk).contiguous()


def _effective_mp_dtypes(mixed_precision: str,
                         overrides: Optional[Dict[str, torch.dtype]] = None) -> tuple:
    """Resolve the base string + overrides into the three effective field dtypes.

    ``mixed_precision`` sets the base dtype shared by all three fields ('no'/'fp8' leave the
    base as None, so FSDP follows each parameter's own dtype); ``overrides`` replaces only
    the fields the user configured.
    """
    base_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(mixed_precision)
    overrides = overrides or {}
    return (overrides.get('param_dtype', base_dtype),
            overrides.get('reduce_dtype', base_dtype),
            overrides.get('output_dtype', base_dtype))


def _check_mp_dtypes(mixed_precision: str, overrides: Optional[Dict[str, torch.dtype]]) -> None:
    """Reject configs whose effective ``output_dtype`` forms a dtype boundary against ``param_dtype``.

    ``output_dtype`` casts each unit's forward output while ``cast_forward_inputs`` re-casts the
    next unit's inputs to ``param_dtype``; a differing output_dtype breaks gradient-checkpointing
    recompute (mixed-dtype SDPA). An effective output_dtype of None performs no cast and is legal;
    ``reduce_dtype`` only affects gradient reduction and is not constrained.
    """
    param_dtype, _, output_dtype = _effective_mp_dtypes(mixed_precision, overrides)
    if output_dtype is not None and output_dtype != param_dtype:
        raise ValueError(
            f"fsdp_config['mixed_precision'] must not give output_dtype ({output_dtype}) a different "
            f"effective dtype than param_dtype ({param_dtype}) [mixed_precision={mixed_precision!r}]: "
            f'the unit-boundary dtype cast breaks gradient-checkpointing recompute. Set output_dtype '
            f'equal to param_dtype or leave both unconfigured; reduce_dtype is unconstrained.')


def _build_mp_policy(mixed_precision: str,
                     overrides: Optional[Dict[str, torch.dtype]] = None) -> 'MixedPrecisionPolicy':
    """Build the FSDP2 MixedPrecisionPolicy from the base string plus per-field overrides.

    ``overrides`` is the resolved ``fsdp_config['mixed_precision']`` (see :func:`parse_mp_overrides`);
    boundary combinations are rejected at construction (see :func:`_check_mp_dtypes`).
    ``cast_forward_inputs`` keeps its legacy value (inert when ``param_dtype`` is unset).
    """
    from torch.distributed.fsdp import MixedPrecisionPolicy
    param_dtype, reduce_dtype, output_dtype = _effective_mp_dtypes(mixed_precision, overrides)
    if param_dtype is None and reduce_dtype is None and output_dtype is None:
        return MixedPrecisionPolicy()
    return MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
        cast_forward_inputs=True,
    )


def _build_ep_mp_policy(base_policy: 'MixedPrecisionPolicy') -> 'MixedPrecisionPolicy':
    """Build a MixedPrecisionPolicy for EP experts with reduce_dtype=float32: NCCL's PreMulSum
    (set_gradient_divide_factor) only supports float16/float32/float64, so a bfloat16 reduce_dtype
    must be overridden for the expert FSDP group.
    """
    from torch.distributed.fsdp import MixedPrecisionPolicy
    reduce_dtype = base_policy.reduce_dtype
    if reduce_dtype == torch.bfloat16:
        reduce_dtype = torch.float32
    return MixedPrecisionPolicy(
        param_dtype=base_policy.param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=base_policy.output_dtype,
        cast_forward_inputs=base_policy.cast_forward_inputs,
    )


def _build_fsdp_mesh(device_mesh: DeviceMesh) -> Optional[TorchDeviceMesh]:
    if device_mesh is None or device_mesh.mesh_dim_names is None:
        return None
    flat_mesh = device_mesh.mesh.flatten()
    if flat_mesh.size <= 1:
        return None
    return TorchDeviceMesh(device_mesh.device_type, flat_mesh, mesh_dim_names=('fsdp', ))


def _get_decoder_layers(model: nn.Module) -> Optional[List[nn.Module]]:
    no_split_modules = _get_no_split_module_names(model)
    if no_split_modules:
        layers = [
            module for module in model.modules()
            if module is not model and module.__class__.__name__ in no_split_modules
        ]
        if layers:
            # _no_split_modules can name nested ancestors and descendants; fully_shard on overlapping
            # meshes raises, so keep only the innermost units (ancestors are sharded by the final wrap).
            layer_set = set(layers)
            layers = [
                m for m in layers
                if not ((set(m.modules()) - {m}) & layer_set)
            ]
            return layers or None

    inner_model = getattr(model, 'model', None)
    if inner_model is not None:
        inner_layers = getattr(inner_model, 'layers', None)
        if isinstance(inner_layers, nn.ModuleList):
            return list(inner_layers)

    return None


def _get_no_split_module_names(model: nn.Module) -> Set[str]:
    names = _normalize_no_split_modules(getattr(model, '_no_split_modules', None))
    if names:
        return names

    for module in model.modules():
        names.update(_normalize_no_split_modules(getattr(module, '_no_split_modules', None)))
    return names


def _normalize_no_split_modules(value) -> Set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    return set(value)


def _collect_expert_params(model: nn.Module) -> Optional[Set[nn.Parameter]]:
    ignored: Set[nn.Parameter] = set()
    ep_patched = False
    for module in model.modules():
        experts = getattr(module, 'experts', None)
        if experts is not None and getattr(module, '_ep_patched', False):
            ep_patched = True
            if isinstance(experts, nn.ModuleList):
                for expert in experts:
                    ignored.update(expert.parameters())
            else:
                ignored.update(experts.parameters())

        if getattr(module, '_ep_ignore_shared_experts', False) and getattr(module, '_ep_patched', False):
            ep_patched = True
            shared = getattr(module, 'shared_expert', None)
            if shared is None:
                shared = getattr(module, 'shared_experts', None)
            if shared is not None:
                ignored.update(shared.parameters())

    if not ep_patched:
        return None
    return ignored or None


def _rebuild_ep_param_groups(model: nn.Module) -> None:
    expert_params = _collect_expert_params(model)
    if not expert_params:
        if hasattr(model, '_ep_param_groups'):
            delattr(model, '_ep_param_groups')
        return

    all_params = set(model.parameters())
    model._ep_param_groups = {
        'ep': list(expert_params),
        'non_ep': [p for p in all_params if p not in expert_params],
    }


def _collect_ep_experts_map(model: nn.Module) -> Dict[str, nn.Module]:
    """Collect {fqn: experts_module} for all EP-patched MoE blocks."""
    experts_map = {}
    for fqn, module in model.named_modules():
        if not getattr(module, '_ep_patched', False):
            continue
        experts = getattr(module, 'experts', None)
        if experts is not None:
            experts_fqn = fqn + '.experts' if fqn else 'experts'
            experts_map[experts_fqn] = experts
    return experts_map


def _collect_ep_expert_shard_specs(model: nn.Module) -> Dict[str, Dict[str, int]]:
    """Collect state-dict names for expert tensors sharded by EP."""
    specs = {}
    for fqn, module in model.named_modules():
        if not getattr(module, '_ep_patched', False):
            continue
        experts = getattr(module, 'experts', None)
        if experts is None:
            continue
        experts_prefix = f'{fqn}.experts.' if fqn else 'experts.'
        for pname, _ in experts.named_parameters():
            specs[experts_prefix + pname] = {
                'num_experts': int(module._ep_num_experts),
                'experts_per_rank': int(module._ep_experts_per_rank),
            }
    return specs


def _build_rank_to_ep_rank(ep_fsdp_device_mesh: Optional[TorchDeviceMesh]) -> Dict[int, int]:
    if ep_fsdp_device_mesh is None:
        return {}
    mesh = ep_fsdp_device_mesh.mesh
    if hasattr(mesh, 'detach'):
        mesh = mesh.detach().cpu().numpy()
    rank_to_ep_rank = {}
    for ep_rank in range(mesh.shape[0]):
        for rank in mesh[ep_rank].flatten().tolist():
            rank_to_ep_rank[int(rank)] = int(ep_rank)
    return rank_to_ep_rank


def _get_local_rank_info() -> tuple[int, int, int, List[int]]:
    """Return local-rank topology for node-local state-dict fanout."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if os.environ.get('TWINKLE_MODE') == 'ray':
        # Ray isolates each actor's visible devices, so LOCAL_RANK=0 is a
        # device index in every actor, not its ordinal among ranks on this node.
        host = socket.gethostname()
        hosts = [None] * world_size
        dist.all_gather_object(hosts, host)
        node_ranks = [index for index, value in enumerate(hosts) if value == host]
        return rank, world_size, node_ranks[0], node_ranks
    local_rank = Platform.get_local_rank()
    if 'LOCAL_WORLD_SIZE' not in os.environ and 'LOCAL_SIZE' not in os.environ:
        raise RuntimeError('Native FSDP node-local state loading requires LOCAL_WORLD_SIZE or LOCAL_SIZE.')
    local_world_size = Platform.get_local_world_size()
    if local_rank < 0 or local_world_size <= 0 or world_size % local_world_size != 0:
        raise RuntimeError(f'Invalid local rank topology: rank={rank}, world_size={world_size}, '
                           f'local_rank={local_rank}, local_world_size={local_world_size}.')
    node_start = rank - local_rank
    node_ranks = list(range(node_start, min(node_start + local_world_size, world_size)))
    if rank not in node_ranks or len(node_ranks) != local_world_size:
        raise RuntimeError(f'Invalid local rank group: rank={rank}, local_rank={local_rank}, '
                           f'local_world_size={local_world_size}, node_ranks={node_ranks}.')
    return rank, world_size, node_start, node_ranks


def _find_experts_in_layer(layer_mod: nn.Module, experts_map: Dict[str, nn.Module]) -> Optional[nn.Module]:
    """Find the experts module inside a decoder layer, if any."""
    for module in layer_mod.modules():
        if module in experts_map.values():
            return module
    return None


def _setup_manual_prefetch(blocks: list) -> None:
    """Configure forward/backward prefetch for FSDP modules."""
    for i, block in enumerate(blocks):
        if i + 1 < len(blocks):
            next_fsdp_modules = getattr(blocks[i + 1], '_fsdp_modules', [])
            if next_fsdp_modules:
                block.set_modules_to_forward_prefetch(list(reversed(next_fsdp_modules)))
    for i in range(len(blocks) - 1, 0, -1):
        prev_fsdp_modules = getattr(blocks[i - 1], '_fsdp_modules', [])
        if prev_fsdp_modules:
            blocks[i].set_modules_to_backward_prefetch(list(reversed(prev_fsdp_modules)))


def _place_ep_experts_on_local_device(model: nn.Module, ep_fsdp_device_mesh: Optional[TorchDeviceMesh]) -> None:
    if ep_fsdp_device_mesh is None:
        return
    ep_world_size = ep_fsdp_device_mesh['ep'].size()
    if ep_world_size <= 1:
        return
    local_device = torch.device(Platform.get_local_device())
    for module in model.modules():
        if not getattr(module, '_ep_patched', False):
            continue
        experts = getattr(module, 'experts', None)
        if experts is not None:
            _move_ep_module_to_device(experts, local_device)
        if getattr(module, '_ep_ignore_shared_experts', False):
            shared = getattr(module, 'shared_expert', None)
            if shared is None:
                shared = getattr(module, 'shared_experts', None)
            if shared is not None:
                _move_ep_module_to_device(shared, local_device)


def _move_ep_module_to_device(module: nn.Module, device: torch.device) -> None:
    has_meta_tensor = any(param.is_meta for param in module.parameters(recurse=True))
    has_meta_tensor = has_meta_tensor or any(buffer.is_meta for buffer in module.buffers(recurse=True))
    if has_meta_tensor:
        module.to_empty(device=device)
    else:
        module.to(device)


def _ensure_moe_patched_if_needed(model: nn.Module, ep_fsdp_device_mesh: Optional[TorchDeviceMesh]) -> None:
    if ep_fsdp_device_mesh is None:
        return
    ep_world_size = ep_fsdp_device_mesh['ep'].size()
    if ep_world_size <= 1:
        return
    for module in model.modules():
        experts = getattr(module, 'experts', None)
        is_moe_experts = (
            isinstance(experts, nn.ModuleList) or (hasattr(experts, 'gate_up_proj') and hasattr(experts, 'down_proj')))
        if is_moe_experts and not getattr(module, '_ep_patched', False):
            raise RuntimeError('Found MoE experts but expert parallel is not applied. '
                               'Call apply_expert_parallel(model, device_mesh, config) before wrapping with FSDP2.')


def _ensure_ep_fsdp_supported(model: nn.Module) -> None:
    for module in model.modules():
        if not getattr(module, '_ep_patched', False):
            continue
        experts = getattr(module, 'experts', None)
        if isinstance(experts, nn.ModuleList):
            raise NotImplementedError('EP+EP_FSDP currently does not support MoE experts stored as nn.ModuleList. '
                                      'Only tensor experts (gate_up_proj/down_proj) are supported.')


def _rebind_optimizer(optimizer: torch.optim.Optimizer, model: nn.Module) -> torch.optim.Optimizer:
    if optimizer.state:
        raise RuntimeError('Optimizer already has state. Create the optimizer after FSDP wrapping, '
                           'or reinitialize it before training.')
    name_to_param = dict(model.named_parameters())
    ep_patched = any(getattr(module, '_ep_patched', False) for module in model.modules())
    if len(optimizer.param_groups) != 1 or 'param_names' in optimizer.param_groups[0]:
        for group in optimizer.param_groups:
            if 'param_names' not in group:
                raise RuntimeError('NativeFSDPStrategy cannot rebind optimizer param_groups without param_names. '
                                   'Create the optimizer after wrapping, or include param_names in each group.')
            new_params = []
            for name in group['param_names']:
                if name not in name_to_param:
                    if ep_patched and '.experts.' in name:
                        continue
                    raise RuntimeError(
                        f"NativeFSDPStrategy could not find parameter '{name}' when rebinding optimizer.")
                new_params.append(name_to_param[name])
            group['params'] = new_params
        return optimizer
    optimizer.param_groups[0]['params'] = list(model.parameters())
    return optimizer


def _strip_peft_base_prefix(name: str) -> str:
    while name.startswith(PEFT_BASE_PREFIX):
        name = name[len(PEFT_BASE_PREFIX):]
    return name


def _strip_base_layer_segments(name: str) -> str:
    return '.'.join(segment for segment in name.split('.') if segment != PEFT_BASE_LAYER_SEGMENT)


def _source_key_candidates(param_name: str) -> List[str]:
    stripped_prefix = _strip_peft_base_prefix(param_name)
    candidates = [
        param_name,
        stripped_prefix,
        _strip_base_layer_segments(param_name),
        _strip_base_layer_segments(stripped_prefix),
    ]
    deduped = []
    for candidate in candidates:
        if candidate not in deduped:
            deduped.append(candidate)
    return deduped


def _resolve_full_state_source_key(param_name: str, source_state: Mapping[str, Any]) -> str:
    if is_lora_state_key(param_name):
        raise KeyError(f"LoRA parameter '{param_name}' must be loaded from adapter source state.")

    # Parametrization renames MoE layer parameters. full_sd stores the original
    # weights, so we need to align the naming to match the expected keys.
    if 'parametrizations' in param_name:
        param_name = param_name.replace('.parametrizations', '').replace('.original', '')
    candidates = _source_key_candidates(param_name)
    for candidate in candidates:
        if candidate in source_state:
            return candidate
    raise KeyError(f"Missing source metadata for parameter '{param_name}'. "
                   f'Tried source keys: {", ".join(candidates)}.')


def _collect_adapter_source_state(state_dict: Mapping[str, Any]) -> Dict[str, Any]:
    adapter_state = {}
    for name, tensor in state_dict.items():
        if not is_lora_state_key(name) or not hasattr(tensor, 'detach'):
            continue
        if getattr(tensor, 'is_meta', False):
            continue
        adapter_state[name] = tensor.detach().cpu().clone()
    return adapter_state


def _collect_state_metadata(state_dict: Mapping[str, Any]) -> Dict[str, tuple[tuple[int, ...], Any]]:
    return {
        name: (tuple(tensor.shape), tensor.dtype)
        for name, tensor in state_dict.items() if hasattr(tensor, 'shape') and hasattr(tensor, 'dtype')
    }


def _get_named_child(module, name: str):
    if hasattr(module, name):
        return getattr(module, name)
    if name.isdigit() and hasattr(module, '__getitem__'):
        try:
            return module[int(name)]
        except (IndexError, TypeError, KeyError):
            return None
    return None


def _split_for_ep_pre_distribute(model, model_key: str, value: torch.Tensor, ep_world_size: int,
                                 ep_rank: int) -> torch.Tensor:
    """Slice saved PEFT ParamWrapper LoRA expert weights by EP rank before DTensor/FSDP placement."""
    if ep_world_size <= 1 or ('lora_A' not in model_key and 'lora_B' not in model_key):
        return value

    parent = model
    matched = False
    parts = model_key.split('.')
    for i, part in enumerate(parts[:-1]):
        parent = _get_named_child(parent, part)
        if parent is None:
            return value
        next_seg = parts[i + 1] if i + 1 < len(parts) else None
        if getattr(parent, '_ep_patched', False) and next_seg == 'experts':
            matched = True

    if not matched:
        return value
    return _narrow_ep_expert_tensor(value, _ep_expert_state_dict_gather_dim(model_key), ep_rank, ep_world_size,
                                    _rank_major_lora_b_experts(model).get(model_key))


def _has_param_wrapper_without_base_weight(model) -> bool:
    for module in model.modules():
        if not hasattr(module, 'parameter_name'):
            continue
        get_base_layer = getattr(module, 'get_base_layer', None)
        if get_base_layer is None:
            continue
        base_layer = get_base_layer()
        if not hasattr(base_layer, 'weight'):
            return True
    return False


def _load_peft_weights_for_native_fsdp2(model, adapter_weights: Mapping[str, torch.Tensor], adapter_name: str,
                                        strategy: NativeFSDPStrategy) -> None:
    """Load PEFT adapter weights into a native FSDP2 model, including EP expert adapters."""
    from peft.utils import set_peft_model_state_dict
    from torch.distributed.tensor import DTensor, distribute_tensor

    ep_fsdp_mesh = getattr(strategy, 'ep_fsdp_device_mesh', None)
    ep_world_size = ep_fsdp_mesh['ep'].size() if ep_fsdp_mesh is not None else 1
    ep_rank = ep_fsdp_mesh['ep'].get_local_rank() if ep_world_size > 1 else 0

    model_sd = model.state_dict()
    before_sharding = not any(isinstance(tensor, DTensor) for tensor in model_sd.values())
    converted_weights = {}
    direct_weights = {}
    full_adapter_source = {}
    for key, value in adapter_weights.items():
        model_key = key
        if f'.{adapter_name}.weight' not in model_key:
            model_key = model_key.replace('.weight', f'.{adapter_name}.weight')
        if model_key in model_sd:
            param = model_sd[model_key]
            if before_sharding:
                full_adapter_source[model_key] = value.detach().cpu().clone()
            value = _split_for_ep_pre_distribute(model, model_key, value, ep_world_size, ep_rank)
            if isinstance(param, DTensor) and not isinstance(value, DTensor):
                value = distribute_tensor(value.to(param.device), param.device_mesh, param.placements)
            direct_weights[model_key] = value
        converted_weights[key] = value

    set_adapter_full_state = getattr(strategy, 'set_adapter_full_state_dict', None)
    if set_adapter_full_state is not None and full_adapter_source:
        set_adapter_full_state(full_adapter_source)

    if _has_param_wrapper_without_base_weight(model):
        model.load_state_dict(direct_weights, strict=False)
    else:
        set_peft_model_state_dict(model, converted_weights, adapter_name=adapter_name)


class _BroadcastStateSource:
    """The node-local source rank holds every full tensor; shards are cut after broadcast."""

    streams_from_checkpoint = False

    def __init__(self, full_sd: Dict[str, torch.Tensor]):
        self._full_sd = full_sd

    def rank0_metadata(self, param_names):
        source_keys, source_metadata = {}, {}
        for param_name in param_names:
            source_key = _resolve_full_state_source_key(param_name, self._full_sd)
            source_tensor = self._full_sd[source_key]
            if hasattr(source_tensor, 'shape') and hasattr(source_tensor, 'dtype'):
                source_metadata[param_name] = (tuple(source_tensor.shape), source_tensor.dtype)
                source_keys[param_name] = source_key
        return source_keys, source_metadata

    def full_tensor(self, param_name, source_key, *, source_shape, source_dtype, device_type, keep_on_cpu):
        from torch.distributed.tensor import DTensor

        if source_key not in self._full_sd:
            raise KeyError(
                f"Parameter '{param_name}' found in sharded model state dict but missing from full state dict.")
        full_tensor = self._full_sd[source_key].detach()
        if isinstance(full_tensor, DTensor):
            full_tensor = full_tensor.to_local()
        # EP expert params: keep on CPU to avoid OOM; chunks move lazily in _scatter_ep_expert_tensor.
        if not keep_on_cpu:
            full_tensor = full_tensor.to(device_type)
        if tuple(full_tensor.shape) != tuple(source_shape) or full_tensor.dtype != source_dtype:
            raise RuntimeError(f"Source metadata mismatch for '{param_name}': "
                               f'actual shape={tuple(full_tensor.shape)} dtype={full_tensor.dtype}, '
                               f'expected shape={source_shape} dtype={source_dtype}.')
        return full_tensor


class _CheckpointShardSource:
    """Every rank reads only its own shard from the safetensors checkpoint.

    Precondition: every node has the checkpoint at the same path. dtype comes from the
    checkpoint header (FP32 parameters and integer routing tables stay as stored);
    nothing is cast.
    """

    streams_from_checkpoint = True

    def __init__(self, layout):
        self._layout = layout

    def rank0_metadata(self, param_names):
        source_keys, source_metadata = {}, {}
        for param_name in param_names:
            source_key = self._resolve_key(param_name)
            source = self._layout.sources[source_key]
            source_keys[param_name] = source_key
            source_metadata[param_name] = (tuple(source.shape), source.dtype)
        return source_keys, source_metadata

    def _resolve_key(self, param_name: str) -> str:
        try:
            return _resolve_full_state_source_key(param_name, self._layout.sources)
        except KeyError:
            stripped = _strip_modules_to_save_segment(param_name)
            if stripped != param_name:
                # modules_to_save params are full copies of the base module's weights.
                return _resolve_full_state_source_key(stripped, self._layout.sources)
            raise

    def read_local_shard(self, param_name, sharded_param, *, source_shape, source_dtype, device_type, expert_spec,
                         ep_rank):
        """Read this rank's FSDP rows / EP expert range from the checkpoint, nothing else."""
        from torch.distributed.tensor import DTensor, Shard
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        source_key = self._resolve_key(param_name)
        source = self._layout.sources[source_key]
        if isinstance(sharded_param, DTensor):
            mesh = sharded_param.device_mesh
            placements = sharded_param.placements
            shard_dims = [placement.dim for placement in placements if isinstance(placement, Shard)]
            if len(shard_dims) > 1:
                raise NotImplementedError(
                    f'Checkpoint shard loading does not support multiple Shard placements: {placements}.')
            global_shape = tuple(sharded_param.shape)
            local_shape, global_offset = compute_local_shape_and_global_offset(global_shape, mesh, placements)
        else:
            mesh = placements = None
            shard_dims = []
            global_shape = tuple(sharded_param.shape)
            local_shape, global_offset = global_shape, (0, ) * len(global_shape)

        if expert_spec is not None:
            if not isinstance(source, ExpertSource):
                raise RuntimeError(f"EP expert parameter '{param_name}' must come from an expert source, "
                                   f'got {type(source).__name__}.')
            experts_per_rank = expert_spec['experts_per_rank']
            experts = range(ep_rank * experts_per_rank, (ep_rank + 1) * experts_per_rank)
            rows = None
            if shard_dims:
                if shard_dims[0] != 1:
                    raise NotImplementedError('Checkpoint shard loading supports only Shard(1) on EP-local '
                                              f'expert tensors, got {shard_dims}.')
                rows = slice(global_offset[1], global_offset[1] + local_shape[1])
            local_tensor = self._layout.read(source_key, rows=rows, experts=experts)
        elif isinstance(source, ExpertSource):
            # No EP: the fused expert dim 0 is sharded by FSDP like any other row dim.
            experts = None
            if shard_dims:
                if shard_dims[0] != 0:
                    raise NotImplementedError('Checkpoint shard loading supports only Shard(0) on fused '
                                              f'expert tensors, got {shard_dims}.')
                experts = range(global_offset[0], global_offset[0] + local_shape[0])
            local_tensor = self._layout.read(source_key, experts=experts)
        else:
            if not isinstance(source, TensorSource):
                raise RuntimeError(f"Parameter '{param_name}' resolves to a fused expert source; only EP expert "
                                   'parameters can load from one.')
            if tuple(source.shape) == global_shape:
                rows = None
                if shard_dims:
                    if shard_dims[0] != 0:
                        raise NotImplementedError('Checkpoint shard loading supports only Shard(0) on FSDP '
                                                  f'tensors, got {shard_dims}.')
                    rows = slice(global_offset[0], global_offset[0] + local_shape[0])
                local_tensor = self._layout.read(source_key, rows=rows)
            else:
                local_tensor = self._read_resized_rows(source_key, source, global_shape, local_shape,
                                                       global_offset, shard_dims)

        if tuple(local_tensor.shape) != tuple(local_shape):
            raise RuntimeError(f"Checkpoint shard shape mismatch for '{param_name}': "
                               f'read {tuple(local_tensor.shape)}, expected local shard {tuple(local_shape)}.')
        local_tensor = local_tensor.contiguous().to(device_type)
        if mesh is None:
            return local_tensor
        return DTensor.from_local(
            local_tensor,
            device_mesh=mesh,
            placements=placements,
            run_check=False,
            shape=global_shape,
            stride=sharded_param.stride(),
        )

    def _read_resized_rows(self, source_key, source, global_shape, local_shape, global_offset, shard_dims):
        # A widened input embedding (vocab resize after construction) has more runtime rows
        # than the checkpoint; the extra rows take the mean of the checkpoint rows, matching
        # _ensure_input_embedding_vocab / resize_token_embeddings.
        if (len(source.shape) != len(global_shape) or tuple(source.shape[1:]) != global_shape[1:]
                or source.shape[0] >= global_shape[0]):
            raise RuntimeError(f"Checkpoint source shape {tuple(source.shape)} for '{source_key}' does not "
                               f'match the runtime shape {global_shape}.')
        full = self._layout.read(source_key)
        pad = global_shape[0] - source.shape[0]
        mean_rows = full.mean(dim=0, keepdim=True).expand(pad, *source.shape[1:])
        padded = torch.cat([full, mean_rows], dim=0)
        if not shard_dims:
            return padded
        if shard_dims[0] != 0:
            raise NotImplementedError(f'Checkpoint shard loading supports only Shard(0) on FSDP tensors, '
                                      f'got {shard_dims}.')
        return padded[global_offset[0]:global_offset[0] + local_shape[0]]


def _strip_modules_to_save_segment(name: str) -> str:
    """'...modules_to_save.<adapter>.rest' -> '...rest' (adapter copies resolve to base weights)."""
    if MODULES_TO_SAVE_SEGMENT not in name:
        return name
    prefix, _, rest = name.partition(MODULES_TO_SAVE_SEGMENT)
    _, _, tail = rest.partition('.')
    return f'{prefix}.{tail}' if tail else prefix


def _materialize_meta_adapter_parameters(model, *, adapter_full_sd=None) -> None:
    """Give meta LoRA parameters their PEFT initial values on this rank.

    With the checkpoint shard source every rank builds the model on meta, so PEFT's
    attach-time initialization ran on meta tensors and produced no values. Re-run it
    here so the adapter broadcast path has real tensors to distribute. Values are
    generated in FP32 (as at attach time) and cast back to the adapter's dtype.
    """
    peft_configs = getattr(model, 'peft_config', None) or {}
    adapter_full_sd = adapter_full_sd or {}
    for module in model.modules():
        lora_a = getattr(module, 'lora_A', None)
        if lora_a is None or not hasattr(lora_a, 'keys'):
            continue
        adapter_names = set(lora_a.keys()) | set(getattr(module, 'lora_embedding_A', {}).keys())
        for adapter_name in adapter_names:
            entries = []
            for container_name in ('lora_A', 'lora_B', 'lora_embedding_A', 'lora_embedding_B'):
                container = getattr(module, container_name, None)
                if container is None or adapter_name not in container:
                    continue
                entry = container[adapter_name]
                original_dtypes = {name: param.dtype for name, param in entry.named_parameters(recurse=True)
                                   if param.is_meta}
                if original_dtypes:
                    entries.append((entry, original_dtypes))
            if not entries:
                continue
            # set_data is rejected for meta tensors, so materialize via to_empty first.
            for entry, _ in entries:
                entry.to_empty(device='cpu')
                for _, param in entry.named_parameters(recurse=True):
                    param.data = param.data.to(torch.float32)
            init = getattr(peft_configs.get(adapter_name), 'init_lora_weights', True)
            if init is True or (isinstance(init, str) and init.lower() == 'gaussian'):
                module.reset_lora_parameters(adapter_name, init)
            elif not adapter_full_sd:
                raise RuntimeError(
                    f'LoRA init mode {init!r} needs materialized base weights, which the checkpoint '
                    'shard load never holds; use init_lora_weights=True or load a trained adapter.')
            for entry, original_dtypes in entries:
                for name, param in entry.named_parameters(recurse=True):
                    target_dtype = original_dtypes.get(name)
                    if target_dtype is not None and param.dtype != target_dtype:
                        param.data = param.data.to(target_dtype)

def _broadcast_sharded_state_dict(
    model: nn.Module,
    state_source,
    device_type: str = 'cuda',
    expert_shard_specs: Optional[Dict[str, Dict[str, int]]] = None,
    rank_to_ep_rank: Optional[Dict[int, int]] = None,
    adapter_source_sd: Optional[Dict[str, torch.Tensor]] = None,
    adapter_full_sd: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Materialize local FSDP2/EP shards from a state source (broadcast or checkpoint shards)."""
    from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

    meta_sharded_sd = model.state_dict()
    sharded_sd = {}
    rank, _, local_source_rank, local_ranks = _get_local_rank_info()
    is_rank0 = (rank == 0)
    if state_source.streams_from_checkpoint:
        # Only adapters use this fanout. Pick one initializer across nodes, including
        # when identically placed EP shards belong to different physical hosts.
        local_source_rank, local_ranks = 0, list(range(dist.get_world_size()))
    is_source_rank = rank == local_source_rank
    use_local_broadcast = Platform.device_backend() != 'hccl'
    local_group = (dist.new_group(ranks=local_ranks) if use_local_broadcast and not state_source.streams_from_checkpoint
                   else None)
    expert_shard_specs = expert_shard_specs or {}
    rank_to_ep_rank = rank_to_ep_rank or {}
    adapter_source_sd = adapter_source_sd or {}
    adapter_full_sd = adapter_full_sd or {}
    rank_major_lora_b = _rank_major_lora_b_experts(model) if expert_shard_specs else {}
    source_metadata = None
    source_keys = None
    adapter_metadata = None
    if is_rank0:
        source_keys, source_metadata = state_source.rank0_metadata(
            [name for name in meta_sharded_sd if not is_lora_state_key(name)])
        adapter_metadata = _collect_state_metadata({**adapter_source_sd, **adapter_full_sd})
    metadata_holder = [source_metadata, source_keys, adapter_metadata]
    dist.broadcast_object_list(metadata_holder, src=0)
    source_metadata = metadata_holder[0] or {}
    source_keys = metadata_holder[1] or {}
    adapter_metadata = metadata_holder[2] or {}

    def _broadcast_from_local_source(full_tensor):
        if is_source_rank:
            if full_tensor is None:
                raise RuntimeError(f'Local source rank {local_source_rank} does not have full state_dict tensor.')
        if use_local_broadcast:
            dist.broadcast(full_tensor, src=local_source_rank, group=local_group)
            return full_tensor

        if is_source_rank:
            for target_rank in local_ranks:
                if target_rank == rank:
                    continue
                dist.send(full_tensor, dst=target_rank)
        else:
            dist.recv(full_tensor, src=local_source_rank)
        return full_tensor

    def _dtensor_from_replicated_full_tensor(full_tensor, device_mesh, placements):
        local_tensor = full_tensor
        for mesh_dim, placement in enumerate(placements):
            if isinstance(placement, Shard):
                local_tensor = placement._shard_tensor(
                    local_tensor,
                    device_mesh,
                    mesh_dim,
                    src_data_rank=None,
                )
                # _shard_tensor may return a view into the replicated full tensor; clone it so the
                # DTensor shard does not keep the full parameter storage alive after loading.
                local_tensor = local_tensor.contiguous().clone()
            elif isinstance(placement, Replicate):
                continue
            elif isinstance(placement, Partial):
                raise NotImplementedError('Native FSDP2 full-state loading does not support Partial placements.')
            else:
                raise NotImplementedError(f'Unsupported DTensor placement: {placement}')
        return DTensor.from_local(
            local_tensor,
            device_mesh=device_mesh,
            placements=placements,
            run_check=False,
            shape=full_tensor.shape,
            stride=full_tensor.stride(),
        )

    def _broadcast_adapter_source_tensor(full_tensor, sharded_param):
        return _broadcast_from_local_source(full_tensor)

    def _scatter_ep_adapter_tensor(param_name, full_tensor, sharded_param):
        local_shape = tuple(sharded_param.size())
        _, source_dtype = adapter_metadata[param_name]
        local_tensor = torch.empty(local_shape, device=device_type, dtype=source_dtype)
        shard_dim = _ep_expert_state_dict_gather_dim(param_name)
        local_dim = local_shape[shard_dim]
        local_tensor = _scatter_ep_tensor_from_source(
            full_tensor,
            local_tensor,
            shard_dim=shard_dim,
            shard_size=local_dim,
            local_experts=rank_major_lora_b.get(param_name),
        )
        return local_tensor

    def _get_adapter_source(param_name):
        if param_name in adapter_full_sd:
            adapter_tensor = adapter_full_sd[param_name]
            return adapter_tensor, tuple(adapter_tensor.shape), adapter_tensor.dtype
        if param_name in adapter_source_sd:
            adapter_tensor = adapter_source_sd[param_name]
            return adapter_tensor, tuple(adapter_tensor.shape), adapter_tensor.dtype
        if param_name in adapter_metadata:
            source_shape, source_dtype = adapter_metadata[param_name]
            return None, source_shape, source_dtype
        raise KeyError(f"Missing adapter source state for parameter '{param_name}'.")

    def _scatter_ep_expert_tensor(param_name, full_tensor, sharded_param):
        spec = expert_shard_specs[param_name]
        experts_per_rank = spec['experts_per_rank']
        num_experts = spec['num_experts']
        local_shape = tuple(sharded_param.size())
        if param_name not in source_metadata:
            raise KeyError(f"Missing source metadata for EP expert parameter '{param_name}'.")
        _, source_dtype = source_metadata[param_name]
        local_tensor = torch.empty(local_shape, device=device_type, dtype=source_dtype)

        if is_source_rank:
            if full_tensor.size(0) != num_experts:
                raise RuntimeError(f"EP expert parameter '{param_name}' expects {num_experts} experts, "
                                   f'but source state has shape {tuple(full_tensor.shape)}. '
                                   'Rank0 must capture the full pre-EP state_dict before apply_expert_parallel().')
        local_tensor = _scatter_ep_tensor_from_source(
            full_tensor,
            local_tensor,
            shard_dim=0,
            shard_size=experts_per_rank,
        )
        return local_tensor

    def _scatter_ep_tensor_from_source(full_tensor, local_tensor, *, shard_dim: int, shard_size: int,
                                       local_experts: Optional[int] = None):
        if is_source_rank:
            if full_tensor is None:
                raise RuntimeError(f'Local source rank {local_source_rank} does not have full state_dict tensor.')
            ep_world_size = full_tensor.size(shard_dim) // shard_size
            for target_rank in local_ranks:
                if target_rank not in rank_to_ep_rank:
                    raise RuntimeError(f'Missing EP rank mapping for global rank {target_rank}.')
                ep_rank = rank_to_ep_rank[target_rank]
                chunk = _narrow_ep_expert_tensor(
                    full_tensor, shard_dim, ep_rank, ep_world_size, local_experts).to(device_type)
                if target_rank == rank:
                    local_tensor.copy_(chunk)
                else:
                    dist.send(chunk, dst=target_rank)
        else:
            dist.recv(local_tensor, src=local_source_rank)
        return local_tensor

    for param_name, sharded_param in meta_sharded_sd.items():
        shape = sharded_param.size()
        is_adapter_param = is_lora_state_key(param_name)
        is_ep_expert_param = param_name in expert_shard_specs and not is_adapter_param
        if is_adapter_param:
            adapter_tensor, source_shape, source_dtype = _get_adapter_source(param_name)
        else:
            if param_name not in source_metadata:
                raise KeyError(f"Missing source metadata for parameter '{param_name}'.")
            source_shape, source_dtype = source_metadata[param_name]
        is_ep_adapter_param = (
            is_adapter_param and param_name in expert_shard_specs and tuple(source_shape) != tuple(shape))

        if is_adapter_param:
            if adapter_tensor is not None:
                full_tensor = adapter_tensor.detach()
                if isinstance(full_tensor, DTensor):
                    full_tensor = full_tensor.to_local()
                if not is_ep_adapter_param:
                    full_tensor = full_tensor.to(device_type)
            else:
                full_tensor = None if is_ep_adapter_param else torch.empty(source_shape, device=device_type, dtype=source_dtype)
            if not is_ep_adapter_param:
                full_tensor = _broadcast_adapter_source_tensor(full_tensor, sharded_param)
        elif state_source.streams_from_checkpoint:
            sharded_sd[param_name] = state_source.read_local_shard(
                param_name,
                sharded_param,
                source_shape=source_shape,
                source_dtype=source_dtype,
                device_type=device_type,
                expert_spec=expert_shard_specs.get(param_name),
                ep_rank=rank_to_ep_rank.get(rank, 0),
            )
            continue
        elif is_source_rank:
            full_tensor = state_source.full_tensor(
                param_name,
                source_keys[param_name],
                source_shape=source_shape,
                source_dtype=source_dtype,
                device_type=device_type,
                keep_on_cpu=is_ep_expert_param,
            )
        else:
            full_tensor = None if is_ep_expert_param else torch.empty(
                source_shape, device=device_type, dtype=source_dtype)

        if is_ep_adapter_param:
            full_tensor = _scatter_ep_adapter_tensor(param_name, full_tensor, sharded_param)
        elif is_ep_expert_param:
            full_tensor = _scatter_ep_expert_tensor(param_name, full_tensor, sharded_param)
        else:
            if tuple(shape) != tuple(source_shape):
                raise RuntimeError(f"Parameter '{param_name}' shape mismatch before broadcast: "
                                   f'sharded logical shape={tuple(shape)}, source shape={source_shape}.')
            if not is_adapter_param:
                full_tensor = _broadcast_from_local_source(full_tensor)
        torch_util.synchronize()

        if isinstance(sharded_param, DTensor):
            sharded_tensor = _dtensor_from_replicated_full_tensor(
                full_tensor,
                sharded_param.device_mesh,
                sharded_param.placements,
            )
        else:
            sharded_tensor = full_tensor
        del full_tensor

        sharded_sd[param_name] = sharded_tensor

    model.load_state_dict(sharded_sd, assign=True)


def _get_non_persistent_buffers(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Return {fqn: tensor} for non-persistent buffers (lost on to('meta'))."""
    non_persistent_fqns: Set[str] = set()
    for fqn, module in model.named_modules():
        for buf_name in getattr(module, '_non_persistent_buffers_set', set()):
            full_fqn = f'{fqn}.{buf_name}' if fqn else buf_name
            non_persistent_fqns.add(full_fqn)

    return {k: v.clone() for k, v in model.named_buffers() if k in non_persistent_fqns}


def _unbind_optimizer_params(optimizer: torch.optim.Optimizer) -> None:
    """Drop optimizer refs to pre-shard params before fully_shard to lower peak memory."""
    for group in optimizer.param_groups:
        for i in range(len(group['params'])):
            param = group['params'][i]
            group['params'][i] = torch.empty(1, dtype=param.dtype, device=param.device)


def _broadcast_non_persistent_buffers(
    model: nn.Module,
    saved_buffers: Dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    """Broadcast rank0 non-persistent buffers and re-register them on all ranks."""
    is_rank0 = (dist.get_rank() == 0)
    metadata = None
    if is_rank0:
        metadata = [(name, tuple(tensor.shape), tensor.dtype) for name, tensor in saved_buffers.items()]
    metadata_holder = [metadata]
    dist.broadcast_object_list(metadata_holder, src=0)
    metadata = metadata_holder[0] or []

    for fqn, shape, dtype in metadata:
        if is_rank0:
            buf_tensor = saved_buffers[fqn].to(device)
        else:
            buf_tensor = torch.empty(shape, device=device, dtype=dtype)
        dist.broadcast(buf_tensor, src=0)
        if '.' in fqn:
            parent_fqn, local_name = fqn.rsplit('.', 1)
            parent = model.get_submodule(parent_fqn)
        else:
            local_name = fqn
            parent = model
        parent.register_buffer(local_name, buf_tensor, persistent=False)
