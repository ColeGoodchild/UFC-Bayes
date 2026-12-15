import importlib.util
from pathlib import Path

def test_corner_swap_preserves_winner_identity_and_target_orientation():
    spec=importlib.util.spec_from_file_location('round_importer',Path(__file__).parents[1]/'scripts/import_detailed_rounds.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    existing=dict(fight_id='canonical',fighter_a_id='a',fighter_b_id='b',winner='A')
    direct=dict(fight_id='official',fighter_a_id='b',fighter_b_id='a',winner='B')
    aligned,disagrees=m.align_direct_fight(direct,existing)
    assert not disagrees and aligned['fighter_a_id']=='a' and aligned['winner']=='A'
    assert aligned['fight_id']=='canonical' and aligned['ufcstats_fight_id']=='official'
    direct['winner']='A';_,disagrees=m.align_direct_fight(direct,existing);assert disagrees
    assert direct['fighter_a_id']=='b'  # Source payload is not rewritten.
