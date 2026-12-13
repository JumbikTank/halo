# SPDX-License-Identifier: Apache-2.0
"""Descriptive checks on an offline GRPO comparison. Usage: python dynamics.py YOUR_RUN_DIRECTORY

Requires only Python 3.10+. Pass a directory with the result.json and the point subdirectories produced
by compare.py run, or the compact trace.json distributed with the experiment. Not a replacement for Halo's
checks. The compact trace permits recomputation of these statistics, not validation of its provenance.
"""

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import fmean, median

SIDES = ('base', 'head')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def trace(read):
    result = json.loads(read('result.json'))
    launcher = result['launcher']
    require(result['method'] == 'grpo-offline' and launcher in ('python', 'torchrun'), 'not offline GRPO')
    require(launcher != 'python' or result['world_size'] == 1, 'multi-rank run without torchrun')
    require(result['points_complete'] and result['verdict']['pass'], 'not a passing complete grid')
    output = {k: result[k] for k in ('head_commit', 'base_commit', 'row', 'repeats', 'steps', 'world_size')}
    output['points'] = {}
    for p in result['points']:
        key = p['key']
        left, _, right = key.partition('x')
        require(p['base_fits'] and p['head_fits'] and left.isdecimal() and right.isdecimal(), 'unsupported point')
        trials = {}
        for side in SIDES:
            trials[side] = []
            for i in range(result['repeats']):
                folder = f'{key}/{side}-{i + 1}/'
                raw = read(folder + 'recording.json')
                rec = json.loads(raw)
                launch = json.loads(read(folder + 'launch.json'))
                require(launch['outcome'] == 'fits', 'incomplete launch')
                require(rec['world_size'] == rec['data_parallel_size'] == result['world_size'], 'not pure DP or DP+EP')
                require(rec['gpu_name'] == result['gpu_name'] and rec['versions'] == result['versions'], 'environment drift')
                require(rec['num_steps'] == result['steps'] and rec['measured_from_step'] == 6, 'unexpected window')
                speed = rec['samples_per_second_per_gpu']
                require(math.isclose(speed, p[side + '_repeats'][i]), 'wrong launch')
                row = {k: rec[k] for k in ('losses', 'grad_norms', 'step_times_s', 'samples_per_step_list')}
                row['digests'] = {k: fingerprint(rec[k]) for k in ('batch_digests', 'layout_digests', 'parameter_steps',
                                                                   'tokens_per_step_list', 'stepped_parameters')}
                row.update(sha256=hashlib.sha256(raw).hexdigest(), rate=speed, wall_s=launch['seconds'])
                trials[side].append(row)
        output['points'][key] = trials
    return output


def comparison(trials, name):
    # Medians across runs at each step; then equal weight per step. Do not pool time steps as independent samples.
    cols = {k: list(zip(*(row[name] for row in trials[k]), strict=True)) for k in SIDES}
    centers = {k: list(map(median, groups)) for k, groups in cols.items()}
    delta = [h - b for h, b in zip(centers['head'], centers['base'], strict=True)]
    after = delta[1:]
    info = {k: {'first': med[0], 'median_2_end': median(med[1:]),
                'mean_2_end': fmean(fmean(row[name][1:]) for row in trials[k]),
                'max_repeat_spread_2_end': max(max(x) - min(x) for x in cols[k][1:])}
            for k, med in centers.items()}
    info['pointwise_2_end'] = {
        'median_delta': median(after), 'median_abs_delta': median(map(abs, after)),
        'max_abs_delta': max(map(abs, after)), 'positive': sum(d > 0 for d in after),
        'negative': sum(d < 0 for d in after), 'identical': sum(d == 0 for d in after),
    }
    return info


def summarize(doc):
    out = {}
    n = doc['steps']
    require(n >= 6 and doc['repeats'] >= 2 and doc['world_size'] > 0 and doc['points'], 'missing samples')
    for key, trials in doc['points'].items():
        batch = int(key.split('x')[1])
        for side in SIDES:
            require(len(trials[side]) == doc['repeats'], 'missing launch')
            for arm in trials[side]:
                for field in ('losses', 'grad_norms', 'step_times_s'):
                    values = arm[field]
                    require(len(values) == n and all(x is not None and math.isfinite(x) for x in values), field)
                require(arm['samples_per_step_list'] == [doc['world_size'] * batch] * n, 'workload')
                require(min(arm['step_times_s']) > 0 and min(arm['grad_norms']) >= 0, 'invalid signal')
                require(math.isfinite(arm['wall_s']) and arm['wall_s'] > 0, 'launch duration')
                rate = batch * (n - 5) / sum(arm['step_times_s'][5:])
                require(math.isclose(rate, arm['rate'], rel_tol=1e-10), 'throughput')
        first = trials['base'][0]
        require(set(first['digests']) == {'batch_digests', 'layout_digests', 'parameter_steps',
                                          'tokens_per_step_list', 'stepped_parameters'}, 'missing digest')
        same = {k: all(t['digests'][k] == ref for s in SIDES for t in trials[s])
                for k, ref in first['digests'].items()}
        require(same['batch_digests'] and same['tokens_per_step_list'], 'different inputs')
        rates = {s: [a['rate'] for a in trials[s]] for s in SIDES}
        obj = {'same': same, 'loss': comparison(trials, 'losses'), 'grad_norm': comparison(trials, 'grad_norms'),
               'rate_ratio_range': [min(rates['head']) / max(rates['base']), max(rates['head']) / min(rates['base'])],
               'wall_s': {s: median(t['wall_s'] for t in trials[s]) for s in SIDES},
               'timed_steps_s': {s: median(sum(t['step_times_s']) for t in trials[s]) for s in SIDES}}
        out[key] = obj
    return out


if __name__ == '__main__':
    path = Path(sys.argv[1])
    doc = trace(lambda name: (path / name).read_bytes()) if path.is_dir() else json.loads(path.read_bytes())
    sys.stdout.write(json.dumps(summarize(doc), indent=2, allow_nan=False) + '\n')
