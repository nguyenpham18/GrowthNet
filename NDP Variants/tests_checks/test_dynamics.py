import networkx as nx
import numpy as np
import pytest
from evaluate_dynamics import distributions, window_stability, classify_tail, sample_case
from tests_checks.test_xor_corrected import configuration, known_solution


def test_ties_are_not_silently_class_zero():
    decision, _, labels = distributions(np.array([[0, 0], [.2, -.2], [-.1, .5]]))
    np.testing.assert_allclose(decision, [1/3]*3)
    assert labels.tolist() == [2, 0, 1]


def test_separate_windows_detect_drifting_distribution():
    outputs = np.vstack([np.tile([1., -1.], (300, 1)), np.tile([-1., 1.], (300, 1))])
    assert not window_stability(outputs, 100, .02)[0]
    periodic = np.tile([[1., -1.], [-1., 1.]], (300, 1))
    assert window_stability(periodic, 100, .02)[0]
    assert classify_tail(periodic) == ('approximately_periodic', 2)


def test_fixed_xor_witness_clamps_inputs_and_settles():
    config = configuration()
    graph = known_solution()
    # Feedback into protected nodes must not override clamped observations/bias.
    graph.add_edge(4, 0, weight=100)
    graph.add_edge(5, 2, weight=-100)
    for inp, target in [([0,0],0),([0,1],1),([1,0],1),([1,1],0)]:
        case, _ = sample_case(graph, config, inp, target, burn_in=100, min_samples=600,
                              max_samples=1000, window=100, patience=2)
        assert case['distribution_stable'] and case['stable_correct_choice']
        assert case['empirical_p_correct'] == 1
        assert case['tail_dynamics'] == 'approximately_fixed'
        assert case['samples'] == 700


def test_oscillating_network_has_stable_histogram_without_fixed_state():
    graph = nx.DiGraph()
    graph.add_nodes_from(range(6))
    graph.add_edge(2,4,weight=.3)
    graph.add_edge(4,4,weight=-2)
    case, trace = sample_case(graph, configuration(), [0,0], 0, burn_in=100,
                             min_samples=600, max_samples=1000, window=100, patience=2)
    assert case['distribution_stable']
    assert case['tail_dynamics'] == 'approximately_periodic'
    assert case['detected_period'] == 2
    assert case['empirical_p_correct'] == .5
    assert case['histogram_choice'] is None
    assert not case['stable_correct_choice']


def test_budget_exhaustion_and_invalid_sampling_settings():
    case, _ = sample_case(known_solution(), configuration(), [0,0], 0, burn_in=20,
                         min_samples=600, max_samples=600, window=100, patience=3)
    assert not case['distribution_stable']
    assert case['stop_reason'] == 'sample_budget_exhausted'
    with pytest.raises(ValueError):
        sample_case(known_solution(), configuration(), [0,0], 0, min_samples=1)


def test_probability_objective_rewards_temporal_correctness_not_fixed_point():
    from train_distributions import probability_fitness, distribution_fitness
    assert probability_fitness([{'empirical_p_correct': p} for p in [.8,.7,.9,1.]]) == pytest.approx(3.4)
    assert probability_fitness([{'empirical_p_correct': 0.}]*4) == 0
    assert probability_fitness([{'empirical_p_correct': 1.}]*4) == 4


def test_distribution_fitness_regrows_candidate_and_matches_samples(monkeypatch):
    import train_distributions as module
    config = configuration()
    config['temporal_training_sampling'] = dict(burn_in=30,min_samples=60,max_samples=60,
                                               window=10,patience=1)
    monkeypatch.setattr(module, 'grow', lambda individual, cfg: (known_solution(), None))
    assert module.distribution_fitness(config)(object()) == 4
