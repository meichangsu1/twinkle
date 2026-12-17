# Copyright (c) ModelScope Contributors. All rights reserved.
import json
from unittest.mock import Mock

import pytest
import ray

from twinkle.infra._ray.resource_manager import AUXILIARY_LABEL_SELECTOR_ENV
from twinkle_server.config import ServerConfig
from twinkle_server.config.env_propagation import CONTROL_LABEL_SELECTOR_ENV, build_worker_env_vars
from twinkle_server.launcher import ServerLauncher
from twinkle_server.resources.runtime import RayRuntime

CONTROL = {'twinkle.io/role': 'control'}


def test_control_and_compute_selectors_do_not_leak_between_deployments(monkeypatch):
    for key in (CONTROL_LABEL_SELECTOR_ENV, 'TWINKLE_PERSISTENCE_MODE', 'TWINKLE_TELEMETRY_ENABLED',
                'TWINKLE_MODEL_ID_ALIASES', 'TWINKLE_CHECKPOINT_STORAGE_LIMIT_BYTES',
                'TWINKLE_CHECKPOINT_SCRATCH_SAVE_RESERVE_GB'):
        monkeypatch.setenv(key, '')
    launcher = ServerLauncher(ServerConfig(control_label_selector=CONTROL))
    launcher._configure_environment()
    assert json.loads(build_worker_env_vars()[CONTROL_LABEL_SELECTOR_ENV]) == CONTROL
    runtime = RayRuntime('test', allocation_timeout=1, shutdown_timeout=1)
    shared = {'ray_actor_options': {'label_selector': {'zone': 'east'}}}
    router = launcher._deployment_options(shared)
    replica = runtime.deployment_options(shared, 'model', node_id='worker')
    for options, expected in ((router, CONTROL), (replica, {'ray.io/node-id': 'worker'})):
        actor = options['ray_actor_options']
        assert actor['label_selector'] == {**expected, 'zone': 'east'}
        env = actor['runtime_env']['env_vars']
        assert json.loads(env[AUXILIARY_LABEL_SELECTOR_ENV]) == actor['label_selector']
        assert json.loads(env[CONTROL_LABEL_SELECTOR_ENV]) == CONTROL
    assert shared == {'ray_actor_options': {'label_selector': {'zone': 'east'}}}

    default = ServerLauncher(ServerConfig())
    default._configure_environment()
    assert CONTROL_LABEL_SELECTOR_ENV not in build_worker_env_vars()
    for options in (default._deployment_options({}), runtime.deployment_options({}, 'model', node_id='worker')):
        actor = options['ray_actor_options']
        assert 'label_selector' not in actor
        assert AUXILIARY_LABEL_SELECTOR_ENV not in actor['runtime_env']['env_vars']


@pytest.mark.parametrize('options', [
    {'ray_actor_options': {'label_selector': {'twinkle.io/role': 'worker'}}},
    {'ray_actor_options': {'fallback_strategy': [{'label_selector': {'zone': 'west'}}]}},
    {'placement_group_bundles': [{'CPU': 1}]},
])
def test_control_placement_rejects_conflicting_deployment_settings(options):
    launcher = ServerLauncher(ServerConfig(control_label_selector=CONTROL))
    with pytest.raises(ValueError, match='[Cc]onflict'):
        launcher._deployment_options(options)


def test_missing_control_node_fails_before_serve_start(monkeypatch):
    launcher = ServerLauncher(ServerConfig(control_label_selector=CONTROL))
    monkeypatch.setattr(ray, 'nodes', lambda: [
        {'Alive': False, 'Labels': CONTROL},
        {'Alive': True, 'Labels': {'twinkle.io/role': 'worker'}},
    ])
    with pytest.raises(ValueError, match='control_label_selector'):
        launcher._init_ray()


def test_memory_state_created_by_a_compute_replica_stays_on_control(monkeypatch):
    from twinkle_server.state.backend import memory_backend

    monkeypatch.setenv(CONTROL_LABEL_SELECTOR_ENV, json.dumps(CONTROL))
    monkeypatch.setenv(AUXILIARY_LABEL_SELECTOR_ENV, '{"ray.io/node-id": "worker"}')
    actor = Mock()
    monkeypatch.setattr(memory_backend, '_StateActor', actor)
    monkeypatch.setattr(ray, 'get_actor', Mock(side_effect=ValueError('missing')))
    monkeypatch.setattr(ray, 'get', Mock(return_value=memory_backend._STATE_PROTOCOL_VERSION))
    memory_backend.RayActorBackend(namespace='test')
    assert actor.options.call_args.kwargs['label_selector'] == CONTROL


def test_controllers_and_routers_are_constrained_separately_from_pool_instances(monkeypatch):
    config = ServerConfig(control_label_selector=CONTROL, applications=[
        {'name': 'trainer', 'import_path': 'model', 'route_prefix': '/api/v1/model/mock',
         'args': {'model_id': 'mock', 'backend': 'mock', 'device_group': {'ranks': 1}, 'device_mesh': {'dp_size': 1}}},
        {'name': 'sampler', 'import_path': 'sampler', 'route_prefix': '/api/v1/sampler/mock',
         'args': {'model_id': 'mock', 'sampler_type': 'mock', 'device_group': {}, 'device_mesh': {}}},
    ])
    training, sampling = Mock(), Mock()
    train_router, sample_router = Mock(), Mock()
    monkeypatch.setattr('twinkle_server.model.pool.actor.TrainingControllerActor', training)
    monkeypatch.setattr('twinkle_server.sampler.pool.actor.create_controller_actor', lambda: sampling)
    monkeypatch.setattr('twinkle_server.model.pool.router.build_training_router', train_router)
    monkeypatch.setattr('twinkle_server.sampler.pool.router.build_sampler_router', sample_router)
    monkeypatch.setattr('ray.serve.run', Mock())
    monkeypatch.setattr(ray, 'get', Mock())
    launcher = ServerLauncher(config)
    launcher._deploy_training()
    launcher._deploy_samplers([config.applications[1]])
    for actor in (training, sampling):
        assert actor.options.call_args.kwargs['label_selector'] == CONTROL
    for options in (train_router.call_args.args[-1], sample_router.call_args.args[2]):
        assert options['ray_actor_options']['label_selector'] == CONTROL
    train_spec = training.options.return_value.remote.call_args.args[0]['models'][0]
    assert 'ray_actor_options' not in train_spec['deploy_options']
    sampler_options = sampling.options.return_value.remote.call_args.args[3]
    assert 'label_selector' not in sampler_options['ray_actor_options']
