"""Keep original-training and fixed-checkpoint results distinct, including at run boundaries."""
import json
from pathlib import Path
import sys

from verify_ticks import require


def read(file):
    return json.loads(file.read_text())


def table(root,dest,gpu):
    prefix=f'gpu{gpu}_u'
    folders=sorted([p for group in ('prior/checkpoints','boundary') for p in (root/group).glob(prefix+'*')
                    if (p/'ready').is_file()],key=lambda p:int(p.name[len(prefix):]))
    results=[]
    text=[f'## GPU {gpu}','','| 경계 | 훈련 일반 % | 상행 | 하행 | 정책 표준편차 | Critic 입력 | Drive 원자료 |',
          '|---|---:|---:|---:|---:|---:|---|']
    for i,p in enumerate(folders,1):
        n=int(p.name[len(prefix):])
        ck=read(p/'checkpoint.json')
        train=read(p/'training.json')[-1]
        require(i*50==n==ck['update']==train['end'] and train['start']==n-49,'missing 50-update interval')
        require(sum(train['runs'].values())==50,'training data')
        panel=read(p/'summary.json')
        audit=read(p/'verified.json')
        require(audit['verified'] and audit['episodes']==200,'incomplete replay')
        if (p/'support_geometry.json').exists():
            geom=read(p/'support_geometry.json')['aggregate']
            source='direct'
        else:
            item=read(dest/'recheck.json')[p.name]
            require(item['exact'] and item['episodes']==200 and item['physics_ticks']==audit['physics_ticks'],'matched replay')
            geom=item['geometry']
            source='matched replay'
        stats={}
        parts=[]
        for direction in ('UP','DOWN'):
            total,finished,safe=panel[direction]['counts']
            confirmed=geom[direction].get('confirmed',0)
            require(confirmed<=safe<=finished<=total==100,'outcome set')
            require(geom[direction].get('tested',0)==safe,'geometry sample')
            stats[direction]=dict(n=total,general=finished,safe=safe,confirmed=confirmed)
            parts.append(f'{finished} / {safe} / {confirmed}')
        uploaded=(p/'sha_checked').exists()
        status='해시 확인' if uploaded else '검증 중'
        if not (dest/(p.name+'.md')).is_file():
            raise ValueError(f'missing report {p.name}')
        text.append(f"| [U{n}]({p.name}.md) | {train['completion_pct']:.2f} | {parts[0]} | {parts[1]} | "
                    f"{ck['std']:.5f} | {ck['critic_width']} | {status} |")
        results.append(dict(update=n,checkpoint=ck['sha256'],training_general_pct=train['completion_pct'],
                            mixed_run=len(train['runs'])>1,standard_deviation=ck['std'],critic_width=ck['critic_width'],
                            optimizer_step=ck['step'],geometry_source=source,physics_ticks=audit['physics_ticks'],
                            fixed=stats,raw_archive_sha_verified=uploaded))
    require(len(results)>0,'empty history')
    text+=['','각 경계에서 하나의 가중치가 양방향 모두 80건 이상을 기록했는지 연속 3개씩 확인했다.']
    for key,title in [('safe','기본 안전'),('confirmed','접촉면 추가 검산')]:
        endpoints=[r['update'] for i,r in enumerate(results) if i>=2 and
                   all(x['fixed'][di][key]>=80 for x in results[i-2:i+1] for di in ('UP','DOWN'))]
        best=max(results,key=lambda x:min(v[key] for v in x['fixed'].values()))
        floor=min(v[key] for v in best['fixed'].values())
        mark=('연속 통과한 마지막 경계는 '+', '.join('U'+str(x) for x in endpoints)+'이다.') if endpoints else '연속 세 경계를 통과한 구간이 없다.'
        text+=['',f"- {title}에서 두 방향 중 낮은 쪽의 최고치는 {floor}/100건이었다. {mark}"]
    return results,text


def run(root,dest):
    panels={}
    body=[]
    for gpu in (0,1):
        panels[gpu],lines=table(root,dest,gpu)
        body+=lines+['']
    rows=sum(panels.values(),[])
    ticks=sum(r['physics_ticks'] for r in rows)
    total=sum(r['raw_archive_sha_verified'] for r in rows)
    header=['# 원격 PPO의 50회 단위 고정 시험','',
            f"체크포인트 {len(rows)}개에서 방향별 100건씩 총 {len(rows)*200:,}건, {ticks:,}틱을 검산했다. 이 가운데 {total}개의 원자료는 Drive의 상위 폴더, 크기와 SHA-256을 대조했다. 같은 로봇과 계단에서 측정했지만 GPU 0은 500 Hz, GPU 1은 200 Hz 물리 설정을 사용했다.",'',
            '각 방향 칸은 **일반 완주 / 기본 안전 / 접촉면과 도착 보행 추가 검산** 순으로 100건 중 건수다. 초기 조건은 동일하다. 훈련 일반 비율은 각 50회에서 종료된 에피소드를 합산한 값이다. 훈련 중 원래 코스와 보상 설정은 시기에 따라 바뀌므로 경계별 문서에서 확인한다. 과거에 기록하지 않은 훈련 에피소드별 안전율은 계산하지 않았다.','',
            'GPU 0 U650과 GPU 1 U1000의 일부 미기록 필드는 [동일 궤적 재생](recheck.md)에서만 추가 검산했다. [10단과 도착면](last_tread.md)을 분리했다. 로컬 보정 계수, 다른 속도와 PhysX에서의 보조 시험은 이 표에 합산하지 않았다.','']
    (dest/'ppo_index.md').write_text('\n'.join(header+body))
    (dest/'ppo_index.json').write_text(json.dumps(panels,indent=2,allow_nan=False)+'\n')
    print(len(rows),ticks,total)


if __name__=='__main__':
    run(Path('.'),Path(sys.argv[1]))
