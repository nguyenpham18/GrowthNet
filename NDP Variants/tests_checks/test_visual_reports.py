import json

from visualize_results import read_run


def test_visual_report_uses_recorded_fitness_and_output_margins(tmp_path):
    (tmp_path / 'summary.json').write_text(json.dumps({'results': [
        {'experiment': 'xor_neat_latent', 'fitness': 4, 'xor_margin_score': 3}]}))
    work = tmp_path / 'xor_neat_latent'
    model = work / 'saved_models' / '123'
    model.mkdir(parents=True)
    (model / 'logger.csv').write_text(',pop_best_eval,mean_eval\n0,-3,1\n1,-4,-2\n2,-2,-1\n')
    (work / 'ties.log').write_text(
        'x=(0, 0) want 0 | out0=+0.0 out1=+0.0 | diff=+0 | argmax=0 | honest WRONG\n'
        'x=(0, 1) want 1 | out0=+0.2 out1=+0.3 | diff=+0.1 | argmax=1 | honest OK\n'
        'x=(1, 0) want 1 | out0=+0.3 out1=+0.2 | diff=-0.1 | argmax=0 | honest WRONG\n')
    _, experiments = read_run(tmp_path)
    exp = experiments[0]
    assert exp['best'] == [3, 4, 4]
    assert exp['mean'] == [-1, 2, 1]
    assert [c['status'] for c in exp['cases']] == ['Tie / too close', 'Clear correct', 'Wrong']
    assert len(exp['cases']) == 3  # Do not invent a result for missing input (1, 1).
