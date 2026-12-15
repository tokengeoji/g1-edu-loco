# Author: Codex (IIC)
"""Write strict milestone summaries and verify the selected checkpoint at termination."""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from importlib import util
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
HEIGHTS = (.05, .065, .10, .15, .20)
DIRECTIONS = ('up', 'down', 'continuous')


def read(path):
    return json.loads(path.read_text())


def write_text(path, text):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def group(update, rows, direction, height):
    lanes = [r for r in rows if r['course'] == direction and (height is None or r['rise'] == height)]
    if not lanes:
        raise ValueError('Missing evaluation cell')
    return dict(update=update, direction=direction, height_cm=100*height if height else 'all', n=len(lanes),
                first_collisions=sum(r['first_tread'] or r['departure_lip'] for r in lanes),
                first_stable=sum(r['reached'] > 0 for r in lanes), stable_steps=sum(r['reached'] for r in lanes),
                mean_steps_40=mean(r['legacy_levels'] for r in lanes), mean_steps_150=mean(r['reached'] for r in lanes),
                safe=sum(r['safe'] for r in lanes), lateral_m=mean(r['lateral_mae_m'] for r in lanes),
                yaw_deg=mean(r['yaw_mae_deg'] for r in lanes))


def toe_group(update, rows, height):
    items = [r['first_edge'] for r in rows if r['course']=='up' and r['rise']==height]
    if len(items) != 5:
        raise ValueError('Expected five low-ascent toe observations')
    methods = Counter(r['method'] for r in items)
    measured = [r for r in items if r['method'] != 'censored']
    def measure(key):
        values = [r[key] for r in measured if r.get(key) is not None]
        return median(values) if values else None
    return dict(update=update, height_cm=height*100, n=len(items), measured=len(measured),
                interpolated=methods['crossing_interpolated'], contact_tick=methods['edge_contact_tick'],
                censored=methods['censored'], measured_apex=sum(r.get('peak_to_edge_m') is not None for r in measured),
                peak_to_edge_m=measure('peak_to_edge_m'), peak_to_edge_ms=measure('peak_to_edge_ms'),
                toe_z_at_edge_m=measure('toe_z_at_edge_m'), max_sole_z_m=measure('max_sole_z_m'))


def milestone(run, n):
    tag = f'{n:06}'
    ck_sha = sha(run/f'update-{tag}.pt')
    fixed, long, metrics = [read(run/f'{k}-{tag}.json') for k in ('fixed', 'long', 'update')]
    if any(p['checkpoint_sha256'] != ck_sha or p['update']!=n for p in (fixed, long)):
        raise ValueError(f'Panel checkpoint mismatch at {n}')
    if fixed['policy_inputs_sha256'] != sha(run/f'fixed-inputs-{tag}.npz'):
        raise ValueError(f'Fixed inputs changed at {n}')
    short, deep = fixed['lanes'], long['lanes']
    if (len(short), len(deep)) != (75,50):
        raise ValueError('Incomplete strict panel')
    fixed_rows = [group(n,short,d,h) for h in HEIGHTS for d in DIRECTIONS]
    long_rows = [group(n,deep,d,h) for h in HEIGHTS for d in DIRECTIONS[:2]]
    if any(row['n'] != 5 for row in fixed_rows + long_rows):
        raise ValueError('Unbalanced strict panel')
    source = short
    if n == 50:
        source_path = run/'parent-first-edge.json'
        parent = read(source_path if source_path.exists() else HERE/'parent-first-edge.json')
        if parent['checkpoint_sha256'] != ck_sha:
            raise ValueError('Parent toe metrics are from a different checkpoint')
        source = parent['lanes']
    toes = [toe_group(n,source,h) for h in HEIGHTS[:2]]
    summary = dict(update=n, added=n-50, coefficient=metrics['official_anchor_coef'], value_loss=metrics['value_loss'],
                   ev=metrics['value_explained_variance'], policy_loss=metrics['policy_loss'], anchor_loss=metrics['official_anchor_loss'],
                   exact_kl=metrics['post_update_exact_kl'], anchor_ratio=metrics['official_anchor_to_abs_policy_loss'],
                   anchor_ratio_median_10=metrics.get('anchor_ratio_median_10'),
                   fixed_safe=sum(r['safe'] for r in short), fixed_steps=sum(r['reached'] for r in short),
                   fixed_collisions=sum(r['first_tread'] or r['departure_lip'] for r in short),
                   long_safe=sum(r['safe'] for r in deep))
    for direction in DIRECTIONS:
        summary['fixed_'+direction+'_steps'] = group(n,short,direction,None)['mean_steps_150']
    for direction in DIRECTIONS[:2]:
        summary['long_'+direction+'_steps'] = group(n,deep,direction,None)['mean_steps_150']
    for h,key in zip(HEIGHTS[:2],('5cm','6_5cm'),strict=True):
        summary[key+'_up_first_stable'] = group(n,short,'up',h)['first_stable']
    return summary, fixed_rows, long_rows, toes


def export_best(run, output, numbers):
    spec = util.spec_from_file_location('verified_export', HERE.parent/'2026-12-13-stable-100/export_best.py')
    exporter = util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    candidates = [exporter.candidate(run,n) for n in numbers]
    best = max(candidates, key=lambda c: (c['safe'], c['steps_150'], -c['collisions'], -c['update']))
    folder = output/'best-onnx'
    if not folder.exists():
        exporter.export_checkpoint(run, folder, Path('/workspace/stair-model/params/env.yaml'), best, candidates)
    parity = read(folder/'parity.json')
    if parity['checkpoint_sha256'] != best['checkpoint_sha256'] or parity['candidates'] != candidates:
        raise ValueError('ONNX package does not match final selection')
    for name,digest in parity['files'].items():
        if sha(folder/name) != digest:
            raise ValueError(f'Changed ONNX package file {name}')
    package = output/'best-onnx.zip'
    if not package.exists():
        temp = package.with_suffix('.tmp')
        with ZipFile(temp,'w',ZIP_DEFLATED) as z:
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    z.write(path,path.relative_to(folder))
        temp.replace(package)
    return parity


def render(run, out, cache, final):
    numbers = sorted(cache)
    summaries = [cache[n][0] for n in numbers]
    toes = [r for n in numbers for r in cache[n][3]]
    table(out/'trend.csv', summaries)
    table(out/'height-direction.csv', [r for n in numbers for r in cache[n][1]])
    table(out/'long-height-direction.csv', [r for n in numbers for r in cache[n][2]])
    table(out/'first-edge.csv', toes)
    gates = []
    for path in sorted(run.glob('gate-*.json')):
        decision = read(path)
        for h in HEIGHTS[:decision['stage']+1]:
            panel = read(run/f"promotion-h{round(h*1000):03}-{decision['update']:06}.json")
            for d in DIRECTIONS:
                scores = panel['by_course'][d]
                gates.append(dict(update=decision['update'], height_cm=100*h, direction=d,
                                  trials=scores['trials'], first_stable_rate=scores['first_step_rate'],
                                  fraction_steps=scores['fraction_steps'], safe_rate=scores['safe_rate'],
                                  passed=decision['passes'], streak=decision['streak'], promoted=decision['promoted'],
                                  next_max_height_cm=100*HEIGHTS[decision['next_stage']]))
    table(out/'promotion.csv', gates)
    lines = ['# 혼합 계단 PPO 경과', '',
             '고정 75조건과 10단 50조건에서 엄격 종료를 적용했다. 단수는 150 ms 안정 지지 평균이다. PPO 50은 부모 정책이다.', '',
             '| PPO | EV | 앵커 비율¹ | 5 / 6.5 cm 상행 첫 지지 (각 5회) | 고정 완주 | 고정 첫 단 충돌 | 고정 상 / 하 / 연속 단수 | 10단 상 / 하 단수 | 10단 완주 |',
             '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        a = s['anchor_ratio_median_10']
        ratio = '부모' if a is None else f'{a:.1%}'
        lines.append(f"| {s['update']} | {s['ev']:.4f} | {ratio} | {s['5cm_up_first_stable']} / {s['6_5cm_up_first_stable']} | {s['fixed_safe']}/75 | {s['fixed_collisions']}/75 | {s['fixed_up_steps']:.2f} / {s['fixed_down_steps']:.2f} / {s['fixed_continuous_steps']:.2f} | {s['long_up_steps']:.2f} / {s['long_down_steps']:.2f} | {s['long_safe']}/50 |")
    lines.extend(['', '¹ 적용 계수를 포함한 공개 앵커 손실을 평균 정책 손실의 절댓값으로 나눈 뒤, 같은 계수의 최근 10회 중앙값을 구했다.',
                  '', '[높이·방향별 고정 결과](height-direction.csv) · [10단 결과](long-height-direction.csv) · [모서리 도달 발끝과 정점 거리](first-edge.csv) · [업데이트별 평가 추세](trend.csv)'])
    if gates:
        lines.extend(['', '[25업데이트 간격 승급 판정과 높이별 결과](promotion.csv)'])
    if final:
        result = read(run/'result.json')
        parity = export_best(run,out,numbers)
        reason = result['stop']['reason'] if result['stop'] else 'target_reached'
        lines.extend(['', f"마지막 체크포인트 PPO {result['last_update']}. 종료 판정 `{reason}`.",
                      '', f"최고 체크포인트 PPO {parity['update']}. 실제 입력 {parity['measured_observations']}개, 75레인·29축을 검산했다. 결합 ONNX의 PyTorch CPU 대비 최대 절대 오차는 {parity['max_abs']['joined_torch']:.4g}, 평가 GPU 대비 {parity['max_abs']['joined_recorded_gpu']:.4g}였다.",
                      '', '[검산 ONNX 패키지](best-onnx.zip) · [축별 오차와 선택 근거](best-onnx/parity.json)'])
    write_text(out/'README.md', '\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    run = args.run
    out = run/'report'
    out.mkdir(exist_ok=True)
    cache = {}
    while True:
        final = (run/'result.json').exists()
        numbers = {int(p.stem.split('-')[-1]) for p in run.glob('long-*.json')
                   if (run/p.name.replace('long-','fixed-')).exists()}
        if final and read(run/'result.json')['last_update'] not in numbers:
            raise ValueError('Missing final checkpoint panels')
        if numbers != set(cache) or final:
            for n in sorted(numbers-set(cache)):
                cache[n] = milestone(run,n)
            render(run,out,cache,final)
            print(f"Evaluated checkpoints {sorted(cache)}, terminal={final}", flush=True)
        if final or not args.watch:
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
