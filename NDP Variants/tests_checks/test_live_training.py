import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from live_training import read_snapshot, draw_progress


def test_live_plot_reads_new_measurements_and_final_status(tmp_path):
    path = tmp_path / 'progress.json'
    summary = {'status': 'running', 'generations': 10,
               'progress_files': [{'variant': 'latent', 'seed': 7, 'path': str(path)}]}
    (tmp_path / 'summary.json').write_text(json.dumps(summary))
    fig, axes = plt.subplots(2, 2)
    try:
        assert draw_progress(fig, axes, tmp_path) == 'running'
        path.write_text('{unfinished')
        assert read_snapshot(path) is None
        rows = [{'generation': 1, 'best_fitness': 2., 'cases_passed': 3}]
        path.write_text(json.dumps({'updated_at': 1, 'history': rows}))
        draw_progress(fig, axes, tmp_path)
        assert list(axes[0, 0].lines[-1].get_ydata()) == [3]
        rows.append({'generation': 2, 'best_fitness': 4., 'cases_passed': 4})
        path.write_text(json.dumps({'updated_at': 2, 'history': rows}))
        draw_progress(fig, axes, tmp_path)
        assert list(axes[0, 0].lines[-1].get_ydata()) == [3, 4]
        assert list(axes[1, 0].lines[-1].get_ydata()) == [2., 4.]
        summary.update(status='completed', results=[{'variant': 'latent', 'solved': True}])
        (tmp_path / 'summary.json').write_text(json.dumps(summary))
        assert draw_progress(fig, axes, tmp_path) == 'completed'
        assert '1/1 runs verified solved' in fig._suptitle.get_text()
    finally:
        plt.close(fig)
