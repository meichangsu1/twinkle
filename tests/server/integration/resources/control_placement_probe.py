# Copyright (c) ModelScope Contributors. All rights reserved.
"""Launch on a CPU head, then add a worker with a synthetic Ray GPU."""
import os
import socket
import time
import uuid
from pathlib import Path

import ray
import requests
from peft import LoraConfig
from ray.autoscaler.v2.sdk import get_cluster_status
from ray.cluster_utils import Cluster
from ray.util.placement_group import placement_group_table
from twinkle_client import init_twinkle_client
from twinkle_server.config import ServerConfig
from twinkle_server.launcher.server_launcher import ServerLauncher


def config():
    path = Path(__file__).resolve().parents[2] / 'fixtures/server_config_mock.yaml'
    raw = ServerConfig.from_yaml(path).to_yaml_dict()
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        raw['http_options']['port'] = listener.getsockname()[1]
    raw['ray_namespace'] = 'placement_' + uuid.uuid4().hex[:8]
    raw['control_label_selector'] = {'twinkle.io/role': 'control'}
    raw['proxy_location'] = 'HeadOnly'
    raw['resources'].update(allocation_timeout_s=30, startup_timeout_s=120, sweep_interval_s=1)
    for app in raw['applications']:
        if app['import_path'] in ('model', 'sampler'):
            args = app['args']
            args.update(min_replicas=0, idle_timeout_s=5, node_selector={'twinkle.io/pool': 'compute'})
            args['device_group']['device_type'] = 'cuda'
            args['device_mesh']['device_type'] = 'cuda'
    raw['applications'].append({
        'name': 'processor', 'route_prefix': '/api/v1/processor', 'import_path': 'processor',
        'args': {'ncpu_proc_per_node': 1, 'device_group': {'name': 'processor', 'ranks': 1, 'device_type': 'cpu'},
                 'device_mesh': {'device_type': 'cpu', 'dp_size': 1}},
    })
    return ServerConfig.model_validate(raw)


def check_health(url):
    response = requests.get(url + '/api/v1/twinkle/healthz/deep', timeout=15)
    assert response.status_code == 200 and response.json()['healthy'], response.text
    assert response.json()['models']['mock-model']['healthy']


def check_placement(launcher, name, worker_id):
    deployments = launcher._application_details()[name]['deployments']
    replicas = [r for deployment in deployments.values() for r in deployment['replicas']]
    assert [r['node_id'] for r in replicas] == [worker_id]
    registry = ray.get_actor(name + '-registry', namespace=launcher.ray_namespace)
    assert ray.get(registry.__ray_call__.remote(lambda _: ray.get_runtime_context().get_node_id())) == worker_id


def wait_for_idle(cluster, worker_id, name):
    # The autoscaler's IDLE check also covers running tasks and object references.
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        status = get_cluster_status(cluster.address)
        if any(node.node_id == worker_id for node in status.idle_nodes):
            break
        time.sleep(0.5)
    else:
        raise AssertionError(f'Worker did not reach Ray IDLE: {status}')
    assert not any(pg['name'] == name and pg['state'] != 'REMOVED' for pg in placement_group_table().values())


def run(cluster):
    cfg = config()
    url = f'http://127.0.0.1:{cfg.http_options.port}'
    cluster.add_node(num_cpus=8, num_gpus=0, labels=cfg.control_label_selector, include_dashboard=False, dashboard_port=0)
    launcher = ServerLauncher(cfg, ray_address=cluster.address)
    launcher.launch(blocking=False)
    try:
        assert not ray.cluster_resources().get('GPU')
        check_health(url)
        assert not ray.get(launcher._training_controller.diagnostics.remote())['instances']
        assert not ray.get(launcher._sampler_controllers[0].diagnostics.remote())['instances']
        worker = cluster.add_node(num_cpus=4, num_gpus=1, labels={'twinkle.io/pool': 'compute'})
        worker_id = next(n['NodeID'] for n in ray.nodes() if n['Resources'].get('GPU'))
        with init_twinkle_client(base_url=url, api_key='probe') as client:
            model = client.model('mock-model')
            model.add_adapter_to_model('probe', LoraConfig(r=4, target_modules='all-linear'))
            instance, = ray.get(launcher._training_controller.diagnostics.remote())['instances']
            assert instance['node_id'] == worker_id
            check_placement(launcher, instance['application_name'], worker_id)
            model.remove_adapter()
        wait_for_idle(cluster, worker_id, instance['application_name'])
        response = requests.post(
            url + '/api/v1/sampler/mock-model/twinkle/sample',
            headers={'Authorization': 'Bearer probe'},
            json={'inputs': [{'input_ids': [1, 2]}], 'sampling_params': {'max_tokens': 2}},
            timeout=150,
        )
        assert response.status_code == 200, response.text
        sampler, = ray.get(launcher._sampler_controllers[0].diagnostics.remote())['instances']
        check_placement(launcher, sampler['application'], worker_id)
        wait_for_idle(cluster, worker_id, sampler['application'])
        cluster.remove_node(worker)
        check_health(url)
    finally:
        launcher._shutdown()


if __name__ == '__main__':
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    cluster = Cluster()
    try:
        run(cluster)
    finally:
        ray.shutdown()
        cluster.shutdown()
