"""Lineage NDP: a developmental network whose cells carry a lineage ID and a birth timestamp.

Biological picture (all gradient-free, evolved with the project's NEAT):

* Lineage ID.  Founder cells are named by role (I0.., B, H, O0..).  A daughter born from
  parent P in growth cycle t is named "P.t".  The ID is therefore the whole ancestry plus
  every division time, like the invariant cell lineage of C. elegans (AB -> ABa -> ABal).
* Molecular identity tag.  Every cell carries a small real vector (its "tag").  Founder
  tags are evolved (maternal determinants).  A daughter inherits the parent's tag and an
  evolved division rule adds an asymmetric change that depends on the birth timestamp.
* Parent regularisation.  In every later cycle a daughter matures (its tag keeps
  changing) but is pulled back toward its parent with strength
  rho0 * exp(-age / tau), where age = now - birth timestamp.  This is one proximal step
  on the penalty  0.5 * rho * |tag_daughter - tag_parent|^2 : young cells stay close to the
  parent, old cells are free to differentiate.  The same pull is applied to the
  daughter's synaptic weights against the weights it inherited from the parent.
* Chemoaffinity wiring.  A synapse weight is an evolved function of the two tags and
  their element-wise product (ligand/receptor matching), so wiring specificity comes
  from lineage identity instead of a per-synapse genome.
* Complexity-aware loss and plateau-driven iterations.  See PlateauController.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

import numpy as np

from neat_core import (RULES, Individual, InnovationTracker, RuleNet, crossover,
                       minimal_genome, mutate_add_connection, mutate_add_node)

DEFAULTS = dict(
    state="discrete",           # binary identity codes + input-reachability bits (the project default).
                                # "continuous" (real-valued tags) is kept only to reload early saved runs.
    tag_size=8,                 # identity code width in bits
    growth_cycles=2,            # developmental budget at the start; the controller raises it
    max_growth_cycles=6,
    max_hidden=24,              # hard cap on interneurons
    parent_pull=0.5,            # rho0: parent-regularisation strength at birth
    parent_pull_tau=2.0,        # tau: decay of the pull, in growth cycles
    weight_gain=2.0,            # synaptic weights live in [-gain, gain]
    prune_threshold=0.05,       # synapses weaker than this are removed
    think_steps=2,              # recurrent updates per task step
    reflex_arcs=True,           # embryo has direct sensory -> motor synapses
    lateral_synapses=False,     # interneuron <-> interneuron synapses (self, parent <-> daughter)
    homeostatic_scaling=True,   # interneuron -> motor synapses share a fixed total drive
    node_cost=1.0,              # complexity = node_cost * hidden cells + edge_cost * synapses
    edge_cost=0.05,
)


LEGACY = dict(lateral_synapses=True, homeostatic_scaling=False, state="continuous")


# ---------------------------------------------------------------- cells and lineage
@dataclass
class Cell:
    id: str                 # lineage ID, e.g. "H.1.3" = born in cycle 3 from the cell born in cycle 1 from H
    role: str               # 'input', 'bias', 'hidden', 'output'
    parent: int | None      # index of the parent cell (None for founders)
    birth: int              # timestamp: growth cycle of birth (0 for founders)
    depth: int              # number of divisions since the founder


@dataclass
class Network:
    cells: list
    tags: np.ndarray        # [cell, tag_size]
    W: np.ndarray           # W[a, b] = weight of synapse a -> b (0 = no synapse)
    inputs: list
    bias: int
    outputs: list
    history: list = field(default_factory=list)   # per-cycle (cycle, hidden, edges, pull)

    @property
    def hidden(self):
        return [i for i, c in enumerate(self.cells) if c.role == "hidden"]

    @property
    def n_edges(self):
        return int(np.count_nonzero(self.W))

    def complexity(self, cfg):
        return cfg["node_cost"] * len(self.hidden) + cfg["edge_cost"] * self.n_edges

    def lineage_table(self):
        return [(c.id, c.role, self.cells[c.parent].id if c.parent is not None else "-", c.birth, c.depth)
                for c in self.cells]


def parent_pull(age, cfg):
    """Parent-regularisation strength for a cell of this age (cycles since its birth timestamp)."""
    return cfg["parent_pull"] * float(np.exp(-age / cfg["parent_pull_tau"]))


# ---------------------------------------------------------------- genome
def defined_width(cfg, n_in, n_out):
    """Bits in the fully defined discrete state: reachability, engine identity, bias/hidden flags, lineage."""
    return n_in + n_out + 2 + cfg["max_growth_cycles"]


def rule_widths(cfg, n_in=0, n_out=0):
    if cfg.get("state") == "defined":
        f = defined_width(cfg, n_in, n_out)
        return {"growth": (f + 3 + 1, 1),        # defined bits, age, depth, crowding, bias
                "transform": (1 + 1, 1),         # unused in this mode (no learned code to change)
                "weight": (3 * f + 1, 1)}        # bits_a, bits_b, bits_a AND bits_b, bias
    k = cfg["tag_size"]
    reach = 2 * n_in if cfg.get("state") == "discrete" else 0     # reachability bits of both endpoints
    return {"growth": (k + 3 + 1, 1),          # tag, age, depth, crowding, bias
            "transform": (k + cfg["max_growth_cycles"] + 1 + 1, k),   # tag, one-hot birth timestamp, depth, bias -> tag change
            "weight": (3 * k + reach + 1, 1)}  # tag_a, tag_b, tag_a * tag_b, [reachability], bias


def new_lineage_individual(trackers, cfg, n_in, n_out):
    """Discrete state: every founder gene is one bit, stored as -1 (marker off) or +1 (marker on)."""
    widths = rule_widths(cfg, n_in, n_out)
    founders = n_in + 1 + 1 + n_out
    discrete = cfg.get("state") in ("discrete", "defined")
    genes = 0 if cfg.get("state") == "defined" else founders * cfg["tag_size"]   # defined state: nothing per cell is learned
    ind = Individual(*(minimal_genome(*widths[r], trackers[r]) for r in RULES),
                     init_emb=[random.choice((-1.0, 1.0)) if discrete else random.uniform(-1, 1)
                               for _ in range(genes)])
    ind.discrete = discrete
    return ind


def mutate_lineage(ind, trackers):
    """Gentler than neat_core.mutate_ind: a control task needs fine weight steps."""
    scale = random.choice((0.05, 0.2, 0.5))
    for r in RULES:
        g = getattr(ind, r)
        for c in g.connections.values():
            u = random.random()
            if u < 0.25:
                c.weight += random.gauss(0, scale)
            elif u < 0.27:
                c.weight = random.uniform(-2, 2)
        if random.random() < 0.03:
            mutate_add_node(g, trackers[r])
        if random.random() < 0.08:
            mutate_add_connection(g, trackers[r])
    if getattr(ind, "discrete", False):
        # A few bit flips at most: one flip can swing several synapse weights, so many flips at
        # once almost always wreck a genome that already flies.
        for position in random.sample(range(len(ind.init_emb)), min(len(ind.init_emb), random.choice((0, 0, 1, 1, 2, 4)))):
            ind.init_emb[position] = -ind.init_emb[position]
    else:
        ind.init_emb = [v + random.gauss(0, scale) if random.random() < 0.15 else v for v in ind.init_emb]


def mate_lineage(p1, p2):
    cut = [random.random() < 0.5 for _ in p1.init_emb]
    child = Individual(*(crossover(getattr(p1, r), getattr(p2, r)) for r in RULES),
                       init_emb=[a if c else b for a, b, c in zip(p1.init_emb, p2.init_emb, cut)])
    child.discrete = getattr(p1, "discrete", False)
    return child


class Niche:
    def __init__(self, key, members):
        self.id, self.members = key, members


def size_niches(population):
    """Group genomes by grown network size (1, 2, 3-4, 5-8, ... interneurons).

    A network that has just grown is rarely better straight away.  Competing only inside
    its own size class gives it time to use the new cells before it meets smaller,
    already-tuned networks (protecting innovation, as NEAT does for rule topology).
    """
    groups = {}
    for ind in population:
        groups.setdefault(int(np.ceil(np.log2(max(1, ind.hidden)))), []).append(ind)
    return [Niche(key, members) for key, members in sorted(groups.items())]


def reproduce(species, pop_size, trackers, survival=0.25, min_share=0.0):
    """NEAT reproduction with rank-based fitness sharing (rewards can be very negative)."""
    everyone = sorted((i for s in species for i in s.members), key=lambda i: i.fitness)
    for rank, ind in enumerate(everyone):
        ind.rank = rank + 1
    totals = [sum(i.rank for i in s.members) / len(s.members) for s in species]
    floor = int(min_share * pop_size)
    counts = [max(floor, int(pop_size * t / sum(totals))) for t in totals]
    counts[int(np.argmax(totals))] += pop_size - sum(counts)
    new = []
    for s, n in zip(species, counts):
        if n <= 0:
            continue
        ranked = sorted(s.members, key=lambda i: i.fitness, reverse=True)
        new.append(copy.deepcopy(ranked[0]))            # elitism
        parents = ranked[:max(1, int(len(ranked) * survival))]
        for _ in range(n - 1):
            if random.random() < 0.3 or len(parents) == 1:
                child = copy.deepcopy(random.choice(parents))
            else:
                child = mate_lineage(*random.sample(parents, 2))
            mutate_lineage(child, trackers)
            new.append(child)
    return new


# ---------------------------------------------------------------- development
def _affinity_weights(weight_rule, tags, pairs, cfg, reach=None):
    src, dst = [p[0] for p in pairs], [p[1] for p in pairs]
    a, b = tags[src], tags[dst]
    feats = [a, b, a * b]           # for +/-1 codes, a * b is +1 where the two cells' markers match
    if reach is not None:
        feats += [reach[src], reach[dst]]
    out = weight_rule(np.concatenate(feats, axis=1)).numpy().reshape(-1)
    return cfg["weight_gain"] * out


def flip_budget(age, cfg):
    """Discrete parent regularisation: how many bits a daughter may differ from its parent.

    The same pull rho0 * exp(-age / tau) as the continuous model, expressed as a Hamming
    budget: a newborn may differ in few bits, an older cell in up to half of them.
    """
    return max(1, int(round((1 - parent_pull(age, cfg)) * cfg["tag_size"] / 2)))


def daughter_code(parent_code, scores, age, cfg):
    """Parent's binary code with the bits the division rule votes for flipped, within the budget."""
    code = parent_code.copy()
    wanted = [d for d in np.argsort(-scores) if scores[d] > 0][:flip_budget(age, cfg)]
    code[wanted] *= -1
    return code


def reachability(cells, edges, inputs):
    """The project's discrete node state: bit j is 1 iff a structural path leads from input j to the cell."""
    import networkx as nx
    from node_states import input_reachability
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(cells)))
    graph.add_edges_from(edges)
    return input_reachability(graph, inputs).astype(float)


def defined_state(cells, edges, inputs, outputs, cfg):
    """Fully discrete node state in which every bit has a fixed meaning. Nothing here is learned.

    [reachability from each sensor] [which engine] [is bias] [is hidden] [lineage bits]
    Lineage bit t is 1 if the cell, or one of its ancestors, was born in growth cycle t, so
    the bits spell out the lineage ID: H.1.3 -> cycles {1, 3}. Every hidden cell gets a
    different pattern, and a daughter differs from its parent in exactly one bit.
    """
    reach = reachability(cells, edges, inputs)
    n, cycles = len(cells), cfg["max_growth_cycles"]
    engine = np.zeros((n, len(outputs)))
    for k, o in enumerate(outputs):
        engine[o, k] = 1.0
    flags = np.array([[c.role == "bias", c.role == "hidden"] for c in cells], dtype=float)
    lineage = np.zeros((n, cycles))
    for i, c in enumerate(cells):
        j = i
        while cells[j].parent is not None:
            lineage[i, cells[j].birth - 1] = 1.0
            j = cells[j].parent
    return np.concatenate([reach, engine, flags, lineage], axis=1)


def division_input(tag, birth, depth, cfg):
    """What the division rule sees: the tag, WHEN the cell was born (one-hot), and its depth.

    The one-hot timestamp lets each growth cycle impose its own identity change, like the
    temporal transcription-factor series of Drosophila neuroblasts, where daughters born
    at different times become different cell types.
    """
    when = np.zeros(cfg["max_growth_cycles"])
    when[birth - 1] = 1.0
    return np.concatenate([tag, when, [depth / cfg["max_growth_cycles"]]])


def grow(ind, cfg, n_in, n_out, growth_cycles=None):
    """Develop the embryo into a mature network. Deterministic for a given genome."""
    cfg = {**LEGACY, **cfg}      # champions saved before these options existed keep their old behaviour
    k = cfg["tag_size"]
    cycles = cfg["growth_cycles"] if growth_cycles is None else growth_cycles
    growth, transform, weight = (RuleNet(ind.growth, False), RuleNet(ind.transform, True), RuleNet(ind.weight, True))

    cells = ([Cell(f"I{i}", "input", None, 0, 0) for i in range(n_in)] + [Cell("B", "bias", None, 0, 0),
             Cell("H", "hidden", None, 0, 0)] + [Cell(f"O{o}", "output", None, 0, 0) for o in range(n_out)])
    inputs, bias, founder = list(range(n_in)), n_in, n_in + 1
    outputs = list(range(n_in + 2, n_in + 2 + n_out))
    defined = cfg["state"] == "defined"
    tags = (np.zeros((len(cells), 0)) if defined else
            np.asarray(ind.init_emb, dtype=float).reshape(len(cells), k).copy())
    discrete = cfg["state"] == "discrete"
    if discrete:
        tags = np.where(tags >= 0, 1.0, -1.0)       # every identity marker is on or off

    # Embryo wiring: direct sensory -> motor reflex arcs, plus sensory -> interneuron -> motor,
    # bias to interneuron and motor cells, and an interneuron self-synapse.
    edges = {(i, founder) for i in inputs} | {(bias, founder)}
    if cfg["lateral_synapses"]:
        edges.add((founder, founder))
    edges |= {(founder, o) for o in outputs} | {(bias, o) for o in outputs}
    if cfg["reflex_arcs"]:
        edges |= {(i, o) for i in inputs for o in outputs}
    inherited = {}      # daughter synapse -> (parent synapse it was copied from, daughter cell)
    W = np.zeros((len(cells), len(cells)))
    history = []

    def assign_weights(now):
        """Chemoaffinity weight for every synapse; inherited synapses are pulled toward the parent's."""
        nonlocal W
        pairs = sorted(edges, key=lambda e: (max(cells[e[0]].birth, cells[e[1]].birth), e))   # parents first
        if defined:
            fresh = dict(zip(pairs, _affinity_weights(weight, defined_state(cells, edges, inputs, outputs, cfg), pairs, cfg)))
        else:
            reach = reachability(cells, edges, inputs) if discrete else None
            fresh = dict(zip(pairs, _affinity_weights(weight, tags, pairs, cfg, reach)))
        W = np.zeros((len(cells), len(cells)))
        for edge in pairs:
            w = fresh[edge]
            if edge in inherited:
                source, daughter = inherited[edge]
                if source in edges:
                    rho = parent_pull(now - cells[daughter].birth, cfg)
                    w = w - rho * (w - W[source])       # proximal step toward the parent's synapse
            W[edge] = w

    assign_weights(0)
    for now in range(1, cycles + 1):
        hidden = [i for i, c in enumerate(cells) if c.role == "hidden"]
        # 1. Maturation with parent regularisation (uses each cell's birth timestamp).
        pull = 0.0
        if not defined and any(cells[i].parent is not None for i in hidden):
            old = tags.copy()
            for i in hidden:
                c = cells[i]
                if c.parent is None:
                    continue
                age = now - c.birth
                rho = parent_pull(age, cfg)
                pull = max(pull, rho)
                if discrete:
                    # Still the parent's code, but an older cell may differ in more bits.
                    votes = transform(division_input(old[c.parent], c.birth, c.depth, cfg)).numpy()
                    tags[i] = daughter_code(old[c.parent], votes, age, cfg)
                    continue
                change = transform(division_input(old[i], c.birth, c.depth, cfg)).numpy()
                matured = old[i] + 0.25 * change
                tags[i] = matured - rho * (matured - old[c.parent])
        # 2. Division decisions (interneurons only; sensory, bias and motor cells are fixed).
        state = defined_state(cells, edges, inputs, outputs, cfg) if defined else tags
        feats = np.array([np.concatenate([state[i], [(now - cells[i].birth) / cfg["max_growth_cycles"],
                                                    cells[i].depth / cfg["max_growth_cycles"],
                                                    len(hidden) / cfg["max_hidden"]]]) for i in hidden])
        divide = growth(feats).numpy().reshape(-1) > 0
        for i, yes in zip(hidden, divide):
            if not yes or sum(c.role == "hidden" for c in cells) >= cfg["max_hidden"]:
                continue
            parent = cells[i]
            d = len(cells)
            cells.append(Cell(f"{parent.id}.{now}", "hidden", i, now, parent.depth + 1))
            if defined:
                tags = np.zeros((len(cells), 0))     # its lineage bits are its parent's plus its own birth cycle
            else:
                # Asymmetric division: the daughter's tag is the parent's plus a timestamp-dependent change.
                change = transform(division_input(tags[i], now, parent.depth + 1, cfg)).numpy()
                # Parent regularisation at birth: a newborn is close to a copy of its parent.
                newborn = daughter_code(tags[i], change, 0, cfg) if discrete else tags[i] + (1 - parent_pull(0, cfg)) * change
                tags = np.vstack([tags, newborn])
            # The daughter inherits the parent's synapses (same directions) and links to the parent.
            for a, b in list(edges):
                if a == i and b == i:
                    edges.add((d, d)); inherited[(d, d)] = ((i, i), d)
                elif a == i:
                    edges.add((d, b)); inherited[(d, b)] = ((i, b), d)
                elif b == i:
                    edges.add((a, d)); inherited[(a, d)] = ((a, i), d)
            if cfg["lateral_synapses"]:
                edges |= {(i, d), (d, i)}
        # 3. Chemoaffinity weights (parent-regularised), then pruning of weak synapses.
        assign_weights(now)
        weak = [(a, b) for a, b in edges if abs(W[a, b]) <= cfg["prune_threshold"]]
        for e in weak:
            edges.discard(e)
            W[e] = 0.0
        history.append((now, sum(c.role == "hidden" for c in cells), len(edges), pull))
    if cfg["homeostatic_scaling"]:
        # Synaptic scaling: the motor cells receive the mean, not the sum, of interneuron drive.
        # Splitting a cell into two near-copies therefore leaves behaviour almost unchanged,
        # so a division is close to neutral until the daughter differentiates.
        hidden = [i for i, c in enumerate(cells) if c.role == "hidden"]
        W[np.ix_(hidden, outputs)] /= len(hidden)
    if defined:
        tags = defined_state(cells, edges, inputs, outputs, cfg)   # stored so reports can print each cell's bits
    return Network(cells, tags, W, inputs, bias, outputs, history)


# ---------------------------------------------------------------- mature network as a policy
class Policy:
    """Recurrent rollout of the grown network; activity persists between task steps."""
    def __init__(self, net, cfg):
        self.WT, self.net, self.steps = np.ascontiguousarray(net.W.T), net, cfg["think_steps"]
        self.reset()

    def reset(self):
        self.a = np.zeros(len(self.net.cells))

    def __call__(self, observation):
        a, net = self.a, self.net
        a[net.inputs], a[net.bias] = observation, 1.0
        for _ in range(self.steps):
            a = np.tanh(self.WT @ a)
            a[net.inputs], a[net.bias] = observation, 1.0
        self.a = a
        return a[net.outputs]


# ---------------------------------------------------------------- plateau-driven iterations
class PlateauController:
    """Schedules the developmental budget and the complexity pressure from the training curve.

    loss = -reward + lam * complexity          (fitness = reward - lam * complexity)

    Training runs in iterations, each with two phases.  The controller compares the last
    `window` generations with the `window` before them.

    explore      lam = 0.  Networks may grow freely (a daughter that still resembles its
                 parent is nearly neutral, so it must not be taxed yet).
                 Performance plateau -> switch to consolidate.
    consolidate  lam ramps up to lam_max, so every cell and synapse must pay for itself.
                 * performance still rising            -> stay.
                 * performance flat, networks shrinking -> stay (free compression), up to
                   `patience` windows.
                 * performance flat and networks have stopped shrinking (or performance
                   is being damaged) -> NEXT ITERATION: unlock one more growth cycle and
                   return to explore with lam = 0.
                 * target reached                      -> never grow again; raise lam.
    """
    def __init__(self, growth_cycles, max_growth_cycles, lam_max=1.0, ramp=15, window=12,
                 min_delta=5.0, size_delta=0.5, target=None, patience=4):
        self.growth_cycles, self.max_growth_cycles = growth_cycles, max_growth_cycles
        self.lam_max, self.ramp, self.window, self.patience = lam_max, ramp, window, patience
        self.min_delta, self.size_delta, self.target = min_delta, size_delta, target
        self.phase, self.iteration, self.since, self.boost = "explore", 0, 0, 1.0
        self.perf, self.size, self.events = [], [], []

    @property
    def lam(self):
        if self.phase == "explore":
            return 0.0
        return min(1.0, self.since / self.ramp) * self.lam_max * self.boost

    def _restart(self, phase):
        self.phase, self.since, self.perf, self.size = phase, 0, [], []

    def update(self, generation, performance, size):
        self.perf.append(float(performance)); self.size.append(float(size)); self.since += 1
        w = self.window
        if len(self.perf) < 2 * w or (self.phase == "consolidate" and self.since < self.ramp + w):
            return None
        gain = float(np.mean(self.perf[-w:]) - np.mean(self.perf[-2 * w:-w]))
        growth = float(np.mean(self.size[-w:]) - np.mean(self.size[-2 * w:-w]))
        solved = self.target is not None and np.mean(self.perf[-w:]) >= self.target
        kind = None
        if self.phase == "explore":
            if gain < self.min_delta:
                kind = "consolidate"
                self._restart("consolidate")
        elif solved:
            if gain > -self.min_delta and self.boost < 8:
                kind = "compress"
                self.boost *= 1.5
                self.perf, self.size = self.perf[-w:], self.size[-w:]
        elif gain < self.min_delta:
            shrinking = growth < -self.size_delta and gain > -self.min_delta
            if not shrinking or self.since >= self.ramp + self.patience * w:
                kind = "next_iteration"
                self.iteration += 1
                self.growth_cycles = min(self.max_growth_cycles, self.growth_cycles + 1)
                self.boost = 1.0
                self._restart("explore")
        if kind is None:
            return None
        event = dict(generation=generation, kind=kind, iteration=self.iteration, growth_cycles=self.growth_cycles,
                     gain=gain, size_change=growth, solved=bool(solved))
        self.events.append(event)
        return event


def fitness_from(reward, complexity, lam):
    """Complexity-aware objective (maximised)."""
    return reward - lam * complexity


def make_trackers():
    return {r: InnovationTracker() for r in RULES}
