"""Check a native official Stair PPO update against its parent and sealed training batch."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import torch


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def verify(parent_path, child_path, training, rule):
    parent, child = [torch.load(path, map_location='cpu', weights_only=True) for path in (parent_path, child_path)]
    before, after = parent['progress'], child['progress']
    update = after['ppo_updates']
    assert update == before['ppo_updates'] + 1 and after['gait_rule_id'] == before['gait_rule_id'] == rule
    assert before['initialization_mode'] == after['initialization_mode'] == 'author-stair-onnx-finetune-v1'
    assert after['physical_envs'] == after['nominal_eval_envs'] == 75
    rows = [row for p in training.glob('progress*.jsonl') for line in p.read_text().splitlines()
            if (row := json.loads(line)).get('event') == 'ppo_update' and row['ppo_updates'] == update]
    assert len(rows) == 1
    event = rows[0]
    steps = event['optimizer_steps_this_update']
    assert after['optimizer_steps'] - before['optimizer_steps'] == steps > 0
    assert len(parent['optimizer']['state']) == len(child['optimizer']['state']) == 23
    for key, state in child['optimizer']['state'].items():
        assert int(state['step'].item() - parent['optimizer']['state'][key]['step'].item()) == steps
    groups = {}
    for group in ('actor', 'encoder', 'critic', 'log_std'):
        if group in ('actor', 'encoder'):
            pairs = [(p, child['mean_policy'][k]) for k,p in parent['mean_policy'].items() if k.startswith(group+'.')]
        elif group == 'critic':
            pairs = [(p,child['critic'][k]) for k,p in parent['critic'].items()]
        else:
            pairs = [(parent[group],child[group])]
        changes = [float((a-b).abs().max().item()) for a,b in pairs]
        groups[group] = {'changed': sum(v > 0 for v in changes), 'tensors': len(changes), 'max_abs_change': max(changes)}
    archive = event['episode_archive']
    receipt_path = training/'partial-traces'/archive['receipt_path']
    receipt = json.loads(receipt_path.read_bytes())
    assert sha(receipt_path) == archive['receipt_sha256']
    assert receipt['policy_mode'] == 'ppo_sample' and receipt['gait_rule_id'] == rule
    assert sha(parent_path) == receipt['checkpoint_sha256'] == archive['checkpoint_sha256']
    assert sha(receipt_path.parent/receipt['dataset']['path']) == receipt['dataset']['sha256'] == archive['dataset_sha256']
    slip_ids = {l['support']['slip_rule_id'] for l in receipt['lanes']}
    assert len(slip_ids) == 1 and len(receipt['lanes']) == 75
    return {'parent': str(parent_path), 'parent_sha256': sha(parent_path), 'child': str(child_path),
            'child_sha256': sha(child_path), 'bytes': child_path.stat().st_size,
            'ppo_updates': [before['ppo_updates'], update], 'adam_steps': [before['optimizer_steps'], after['optimizer_steps']],
            'new_transitions': after['transitions']-before['transitions'], 'trainable_parameters': groups,
            'gait_rule_id': rule, 'slip_rule_id': next(iter(slip_ids)), 'command_protocol': event['command_experiment']['mode'],
            'learning_rate': event['learning_rate'], 'exact_kl': event['post_update_exact_kl'], 'episodes': 75,
            'sampled_terminal_reasons': event['episode_outcomes'], 'episode_receipt': str(receipt_path),
            'receipt_sha256': archive['receipt_sha256'], 'dataset_sha256': archive['dataset_sha256']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'child', 'training', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('gait_rule')
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.write_text(json.dumps(verify(args.parent, args.child, args.training, args.gait_rule), indent=2) + '\n')
