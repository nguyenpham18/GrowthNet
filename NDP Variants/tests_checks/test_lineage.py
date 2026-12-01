import random

import numpy as np
import pytest

import lineage_ndp as L
from lunar_lander import xor_score


def grown(seed, cycles=4, **overrides):
    random.seed(seed)
    cfg = dict(L.DEFAULTS, **overrides)
    ind = L.new_lineage_individual(L.make_trackers(), cfg, 8, 4)
    return ind, cfg, L.grow(ind, cfg, 8, 4, cycles)


def dividing_network(**overrides):
    for seed in range(50):
        ind, cfg, net = grown(seed, **overrides)
        if len(net.hidden) >= 4:
            return ind, cfg, net
    pytest.fail("no dividing genome found")


def test_lineage_ids_encode_ancestry_and_birth_time():
    _, _, net = dividing_network()
    ids = [c.id for c in net.cells]
    assert len(set(ids)) == len(ids)
    for cell in net.cells:
        if cell.parent is None:
            assert cell.birth == 0 and cell.depth == 0 and "." not in cell.id
            continue
        parent = net.cells[cell.parent]
        assert cell.id == f"{parent.id}.{cell.birth}"
        assert cell.birth > parent.birth and cell.depth == parent.depth + 1
        assert cell.role == parent.role == "hidden"
    assert [c.role for c in net.cells[:14]] == ["input"] * 8 + ["bias", "hidden"] + ["output"] * 4


def test_growth_is_deterministic_and_capped():
    ind, cfg, net = dividing_network(max_hidden=6)
    again = L.grow(ind, cfg, 8, 4, 4)
    assert len(net.hidden) <= 6
    assert [c.id for c in net.cells] == [c.id for c in again.cells]
    assert np.array_equal(net.W, again.W)


def test_parent_pull_decays_with_age():
    cfg = dict(L.DEFAULTS)
    pulls = [L.parent_pull(age, cfg) for age in range(5)]
    assert pulls[0] == cfg["parent_pull"]
    assert all(a > b > 0 for a, b in zip(pulls, pulls[1:]))


def test_parent_regularisation_keeps_daughters_closer_to_parents():
    ind, cfg, free = dividing_network(parent_pull=0.0)
    tied = L.grow(ind, dict(cfg, parent_pull=0.9, parent_pull_tau=100.0), 8, 4, 4)

    def spread(net):
        return np.mean([np.linalg.norm(net.tags[i] - net.tags[c.parent]) for i, c in enumerate(net.cells) if c.parent is not None])

    assert [c.id for c in free.cells[:16]] == [c.id for c in tied.cells[:16]]
    assert spread(tied) < spread(free)


def test_pruned_synapses_are_absent_and_complexity_counts_size():
    _, cfg, net = dividing_network(homeostatic_scaling=False)
    weights = net.W[net.W != 0]
    assert np.all(np.abs(weights) > cfg["prune_threshold"]) and np.all(np.abs(weights) <= cfg["weight_gain"])
    assert net.complexity(cfg) == cfg["node_cost"] * len(net.hidden) + cfg["edge_cost"] * net.n_edges
    assert not net.W[:, net.inputs].any()       # nothing drives the clamped sensory cells


def test_synaptic_scaling_shares_motor_drive_between_interneurons():
    ind, cfg, plain = dividing_network(homeostatic_scaling=False)
    scaled = L.grow(ind, dict(cfg, homeostatic_scaling=True), 8, 4, 4)
    block = np.ix_(plain.hidden, plain.outputs)
    assert np.allclose(scaled.W[block] * len(plain.hidden), plain.W[block])
    other = np.ones_like(plain.W, dtype=bool); other[block] = False
    assert np.array_equal(scaled.W[other], plain.W[other])


def test_newborn_is_closer_to_parent_with_stronger_pull_and_birth_time_matters():
    ind, cfg, loose = dividing_network(parent_pull=0.0)
    tight = L.grow(ind, dict(cfg, parent_pull=0.9), 8, 4, 1)
    loose = L.grow(ind, cfg, 8, 4, 1)
    gap = lambda net: np.linalg.norm(net.tags[-1] - net.tags[net.cells[-1].parent])
    assert net_has_daughter(loose) and gap(tight) < gap(loose)
    tag = np.zeros(cfg["tag_size"])
    assert not np.array_equal(L.division_input(tag, 1, 1, cfg), L.division_input(tag, 2, 1, cfg))


def net_has_daughter(net):
    return net.cells[-1].parent is not None


def test_size_niches_group_by_interneuron_count():
    class G:
        def __init__(self, hidden):
            self.hidden = hidden
    niches = L.size_niches([G(h) for h in (1, 1, 2, 3, 4, 5, 8, 9)])
    assert [(n.id, len(n.members)) for n in niches] == [(0, 2), (1, 1), (2, 2), (3, 2), (4, 1)]


def run_until_event(control, performance, size, limit=200):
    for g in range(limit):
        event = control.update(g, performance(g), size(g))
        if event:
            return event
    return None


def test_explore_is_free_and_plateau_switches_on_complexity_pressure():
    control = L.PlateauController(2, 6, window=4, ramp=4, min_delta=5, target=200)
    assert control.lam == 0
    assert all(control.update(g, 10.0 * g, 10) is None for g in range(20))      # still improving
    assert control.phase == "explore" and control.lam == 0
    event = run_until_event(control, lambda g: 190.0, lambda g: 10)
    assert event["kind"] == "consolidate" and control.growth_cycles == 2
    control.update(0, 190.0, 10)
    assert 0 < control.lam <= control.lam_max


def test_plateau_while_shrinking_waits_then_starts_next_iteration():
    control = L.PlateauController(2, 6, window=4, ramp=4, min_delta=5, target=200, patience=3)
    run_until_event(control, lambda g: 50.0, lambda g: 30)
    shrinking = [control.update(g, 50.0, 30 - g) for g in range(11)]            # free compression: keep going
    assert all(e is None for e in shrinking) and control.phase == "consolidate"
    event = run_until_event(control, lambda g: 50.0, lambda g: 19)              # shrinking has stopped
    assert event["kind"] == "next_iteration" and control.growth_cycles == 3
    assert control.phase == "explore" and control.lam == 0


def test_solved_plateau_only_compresses():
    control = L.PlateauController(2, 6, window=4, ramp=4, min_delta=5, target=200)
    assert run_until_event(control, lambda g: 250.0, lambda g: 10)["kind"] == "consolidate"
    event = run_until_event(control, lambda g: 250.0, lambda g: 10)
    assert event["kind"] == "compress" and control.growth_cycles == 2 and control.boost > 1


def test_complexity_enters_the_objective():
    assert L.fitness_from(100, 10, 0.5) == 95 and L.fitness_from(100, 10, 0) == 100


def test_policy_runs_and_xor_score_is_bounded():
    _, cfg, net = grown(0)
    policy = L.Policy(net, cfg)
    assert policy(np.zeros(8)).shape == (4,)
    random.seed(1)
    ind = L.new_lineage_individual(L.make_trackers(), cfg, 2, 2)
    assert -4 <= xor_score(L.Policy(L.grow(ind, cfg, 2, 2), cfg)) <= 4


def discrete_network(cycles=4):
    for seed in range(60):
        random.seed(seed)
        cfg = dict(L.DEFAULTS, state="discrete", tag_size=8)
        ind = L.new_lineage_individual(L.make_trackers(), cfg, 8, 4)
        net = L.grow(ind, cfg, 8, 4, cycles)
        if len(net.hidden) >= 4:
            return ind, cfg, net
    pytest.fail("no dividing discrete genome found")


def test_discrete_state_is_binary_and_genes_are_bits():
    ind, cfg, net = discrete_network()
    assert ind.discrete and set(ind.init_emb) <= {-1.0, 1.0}
    assert set(np.unique(net.tags)) <= {-1.0, 1.0}
    L.mutate_lineage(ind, L.make_trackers())
    assert set(ind.init_emb) <= {-1.0, 1.0}                      # mutation only flips bits
    assert L.rule_widths(cfg, 8)["weight"][0] == 3 * 8 + 2 * 8 + 1


def test_discrete_parent_regularisation_is_a_hamming_budget():
    _, cfg, net = discrete_network()
    budgets = [L.flip_budget(age, cfg) for age in range(8)]
    assert budgets[0] >= 1 and budgets == sorted(budgets) and budgets[-1] <= cfg["tag_size"] // 2
    final = max(c.birth for c in net.cells)
    for i, c in enumerate(net.cells):
        if c.parent is not None:
            differing = int(np.sum(net.tags[i] != net.tags[c.parent]))
            assert differing <= L.flip_budget(final - c.birth, cfg) + L.flip_budget(final, cfg)
    code = np.ones(8)
    child = L.daughter_code(code, np.array([3, 2, 1, .5, -1, -1, -1, -1.0]), 0, cfg)
    assert int(np.sum(child != code)) == L.flip_budget(0, cfg) and child[0] == -1


def test_reachability_bits_follow_structural_paths():
    cells = [L.Cell("I0", "input", None, 0, 0), L.Cell("I1", "input", None, 0, 0),
             L.Cell("H", "hidden", None, 0, 0), L.Cell("O0", "output", None, 0, 0)]
    reach = L.reachability(cells, {(0, 2), (2, 3)}, [0, 1])
    assert reach.tolist() == [[1, 0], [0, 1], [1, 0], [1, 0]]


def defined_network():
    for seed in range(60):
        random.seed(seed)
        cfg = dict(L.DEFAULTS, state="defined")
        ind = L.new_lineage_individual(L.make_trackers(), cfg, 8, 4)
        net = L.grow(ind, cfg, 8, 4, 4)
        if len(net.hidden) >= 4:
            return ind, cfg, net
    pytest.fail("no dividing genome found")


def test_defined_state_has_no_learned_per_cell_values():
    ind, cfg, net = defined_network()
    assert ind.init_emb == []                                   # nothing per cell is evolved
    assert set(np.unique(net.tags)) <= {0.0, 1.0}
    assert net.tags.shape[1] == L.defined_width(cfg, 8, 4)


def test_defined_lineage_bits_spell_the_lineage_id_and_differ_from_parent_by_one_bit():
    _, cfg, net = defined_network()
    lineage = net.tags[:, -cfg["max_growth_cycles"]:]
    for i, c in enumerate(net.cells):
        births = {int(part) for part in c.id.split(".")[1:]} if c.role == "hidden" else set()
        assert {t + 1 for t in np.flatnonzero(lineage[i])} == births
        if c.parent is not None:
            assert int(np.sum(lineage[i] != lineage[c.parent])) == 1
    codes = [tuple(lineage[i]) for i in net.hidden]
    assert len(set(codes)) == len(codes)


def test_defined_state_marks_roles_and_reachability():
    _, cfg, net = defined_network()
    reach, engine, flags = net.tags[:, :8], net.tags[:, 8:12], net.tags[:, 12:14]
    assert np.array_equal(reach[:8], np.eye(8))                 # each sensor reaches only itself
    assert np.array_equal(engine[net.outputs], np.eye(4))
    assert flags[net.bias, 0] == 1 and all(flags[i, 1] == 1 for i in net.hidden)
