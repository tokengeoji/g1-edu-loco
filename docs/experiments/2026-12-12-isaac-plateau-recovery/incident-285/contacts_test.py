"""Regression checks on the observed terminal prefix and last-stage coordinate rounding."""
from pathlib import Path
import json
import runpy
import numpy as np


here = Path(__file__).resolve().parent
study = runpy.run_path(str(here/'contacts.py'))


def test_prefix_only_complete_and_censoring():
    outcome = study['prefix_outcome']
    assert outcome('loaded_foot_slip',None,161) == 'censored_at_legacy_slip'
    assert outcome('complete',None,3710) == 'complete'
    assert outcome('complete',161,3736) == 'loaded_foot_slip'
    assert outcome('foot_side_collision',160,161) == 'loaded_foot_slip'
    assert outcome('foot_side_collision',161,161) == 'foot_side_collision'


def test_f32_rounding_near_512():
    radius = study['half_ulp']
    assert float(radius(np.float32(512.07434))) == 2**-15
    assert float(radius(np.float32(511.9))) == 2**-16


def test_frozen_reference_and_duration_witness():
    score = json.loads((here/'contacts-285.json').read_bytes())
    index = json.loads((here/'contacts-index.json').read_bytes())
    assert study['witness']['sha'](here/'contacts-285.json') == index['panels'][-1]['raw_audit_sha256']
    assert [(p['update'],p['courses']['all']['material_prefix_outcomes']['complete']) for p in index['panels']]==[(232,4),(275,2),(280,3),(285,1)]
    rows=score['rows']; winners=[v for v in rows if v['outcome']=='complete']
    assert [(v['slot'],v['prefix_outcome']) for v in winners]==[(4,'complete'),(64,'loaded_foot_slip')]
    slip=winners[-1]['slip_material']; assert slip['exceeded']==['contiguous_duration'] and slip['contiguous_ticks']==11
    b=winners[-1]['motion']['float32_bounds']; assert b['ticks_whose_lower_bound_exceeds_floor']==[158,159,161]
    assert b['min_reversals_on_adjacent_ticks']==10 and b['conservative_net_xy_low_mm'][1]<0<b['conservative_net_xy_high_mm'][1]
    assert sum(r['prefix_outcome']=='censored_at_legacy_slip' for r in rows)==11
