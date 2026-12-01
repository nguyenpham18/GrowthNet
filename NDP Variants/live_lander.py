"""Live window: the current champion flying Lunar Lander next to the training graphs.

Run it in a second terminal while `lunar_lander.py train` (or growth_study.sh) is running,
or afterwards to replay a finished run:

    ../../.venv/bin/python live_lander.py          # starts on the best finished model
    ../../.venv/bin/python live_lander.py --live   # starts on the run that is training now

Two buttons in the window switch between the trained model that lands and live training.

The lander is the real Gymnasium LunarLander-v3 simulation, flown by the network grown
from the newest saved champion. A new champion is picked up at the next episode.
"""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import lineage_ndp as L
from lunar_lander import RUNS, SAVED

ACTIONS = ("coast", "left engine", "main engine", "right engine")
# One colour scheme for the whole window.
DARK, PANEL, LINE, INK = "#111827", "#16203a", "#334155", "#cbd5e1"
GREEN, PINK, AMBER, PURPLE, BLUE = "#7fe0c0", "#f08aa0", "#fbbf24", "#a78bfa", "#8fa3c8"
SENSORS = ("x", "y", "x speed", "y speed", "angle", "spin", "left leg", "right leg")


def draw_network(ax, net, cfg, stage, group=None, heading=None):
    """Draw the champion network as it exists after `stage` growth cycles.

    Inputs in a column on the left, interneurons in a row across the middle (in lineage
    order), motor outputs on the right. Green synapses are positive, pink are negative,
    thicker is stronger. Dashed lines join each daughter to its parent.

    `group` highlights one pathway and fades the rest: "direct" (sensor -> motor),
    "in" (sensor -> hidden), "out" (hidden -> motor) or "bias" (bias -> anything).
    """
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as Curve
    ink = INK
    ax.clear(); ax.set_facecolor(PANEL); ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(-0.06, 1.06); ax.set_ylim(-0.06, 1.16)
    cells = net.cells
    seen = [i for i, c in enumerate(cells) if c.birth <= stage]
    hidden = [i for i in seen if cells[i].role == "hidden"]
    children = {i: [j for j in hidden if cells[j].parent == i] for i in hidden}
    order = []

    def walk(i):
        order.append(i)
        for j in children[i]:
            walk(j)

    for root in (i for i in hidden if cells[i].parent is None):
        walk(root)
    pos = {}
    left = net.inputs + [net.bias]
    for n, i in enumerate(left):
        pos[i] = (0.1, 0.96 - 0.92 * n / (len(left) - 1))
    for n, i in enumerate(net.outputs):
        pos[i] = (0.95, 0.8 - 0.6 * n / max(1, len(net.outputs) - 1))
    rows = 1 if len(order) <= 8 else 2 if len(order) <= 16 else 3
    per_row = int(np.ceil(len(order) / rows))
    for n, i in enumerate(order):
        row, col = divmod(n, per_row)
        pos[i] = (0.22 + 0.56 * (col + 0.5) / per_row, 0.5 + 0.22 * ((rows - 1) / 2 - row))

    def curve(a, b, **style):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        bend = 0.45 * (x1 - x0) if abs(x1 - x0) > 0.02 else 0.08
        lift = 0.12 if abs(y1 - y0) < 0.01 else 0.0           # arc over cells that share a row
        path = Curve([(x0, y0), (x0 + bend, y0 + lift), (x1 - bend, y1 + lift), (x1, y1)],
                     [Curve.MOVETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4])
        ax.add_patch(PathPatch(path, fill=False, capstyle="round", **style))

    for a in seen:
        for b in seen:
            w = net.W[a, b]
            if w == 0 or a == b:
                continue
            direct = cells[a].role != "hidden" and cells[b].role != "hidden"
            kind = ("bias" if cells[a].role == "bias" else "direct" if direct else
                    "in" if cells[a].role == "input" else "out")
            if group is not None:
                if kind != group:
                    curve(a, b, edgecolor=LINE, lw=0.4, alpha=0.25, zorder=0)
                    continue
                direct = False                                  # draw the highlighted pathway at full strength
            shared = len(hidden) if cells[a].role == "hidden" and cells[b].role == "output" else 1
            strength = min(1.0, abs(w) * shared / cfg["weight_gain"])
            curve(a, b, edgecolor="#7fe0c0" if w > 0 else "#f08aa0", lw=0.3 + 1.7 * strength,
                  alpha=(0.18 if direct else 0.6) * (0.25 + 0.75 * strength ** 2), zorder=1)
    for i in hidden:
        if cells[i].parent is not None:
            curve(cells[i].parent, i, edgecolor="#fbbf24", lw=1.6, ls=(0, (3, 3)), alpha=0.9, zorder=2)

    ring = {"input": "#8fa3c8", "bias": "#8fa3c8", "hidden": "#7fe0c0", "output": "#a78bfa"}
    small = len(order) > 8
    for i in seen:
        c = cells[i]
        newborn = c.role == "hidden" and c.birth == stage and stage > 0
        ax.scatter(*pos[i], s=260 if small and c.role == "hidden" else 480, zorder=3, color=DARK,
                   edgecolors="#fbbf24" if newborn else ring[c.role], linewidths=3.2 if newborn else 2.2)
        inside = {"input": c.id[1:], "bias": "B", "output": c.id[1:]}.get(c.role, c.id)
        ax.text(*pos[i], inside, ha="center", va="center", color=ink, zorder=4,
                fontsize=9 if c.role != "hidden" else max(4.5, 8.5 - 0.9 * len(c.id) / 2) if not small else 4.5)
    for n, i in enumerate(net.inputs):
        ax.text(pos[i][0] - 0.04, pos[i][1], SENSORS[n] if len(net.inputs) == len(SENSORS) else "input",
                ha="right", va="center", color=ink, fontsize=7, zorder=4)
    ax.text(pos[net.bias][0] - 0.04, pos[net.bias][1], "bias", ha="right", va="center", color=ink, fontsize=7, zorder=4)
    for n, i in enumerate(net.outputs):
        ax.text(pos[i][0], pos[i][1] - 0.075, ACTIONS[n] if len(net.outputs) == len(ACTIONS) else "output",
                ha="center", va="top", color=ink, fontsize=7.5, zorder=4)
    if not small:
        for i in hidden:
            ax.text(pos[i][0], pos[i][1] - 0.075, "hidden", ha="center", va="top", color=ink, fontsize=7.5, zorder=4)
    total = max((c.birth for c in cells), default=0)
    ax.text(-0.04, 1.13, heading or "Champion network", color="white", fontsize=12, fontweight="bold", va="top")
    if heading is None:
        ax.text(0.4, 1.125, f"growth cycle {min(stage, total)} of {total}   {len(hidden)} hidden", color=ink, fontsize=9, va="top")
    ax.text(-0.04, 1.055, "Green: positive weight", color="#7fe0c0", fontsize=8.5, va="top")
    ax.text(0.27, 1.055, "Pink: negative weight", color="#f08aa0", fontsize=8.5, va="top")
    ax.text(0.53, 1.055, "Dashed: parent to daughter", color="#fbbf24", fontsize=8.5, va="top")


def is_discrete(run):
    try:
        return pickle.loads((run / "champion.pkl").read_bytes())["cfg"].get("state") in ("discrete", "defined")
    except (OSError, EOFError, pickle.UnpicklingError, KeyError):
        return False


def newest_run():
    runs = [p for p in RUNS.glob("lunar-*") if (p / "champion.pkl").exists()]
    runs = [p for p in sorted(runs, key=lambda p: (p / "champion.pkl").stat().st_mtime)[-3:] if is_discrete(p)]
    return max(runs, key=lambda p: (p / "champion.pkl").stat().st_mtime) if runs else None


def best_finished_run():
    """The finished DISCRETE run whose champion landed most often on its 100 unseen test episodes.

    Looks in the permanent `trained/` folder as well as `runs/lineage/`; ties go to the higher mean.
    """
    best, best_mean = None, (-np.inf, -np.inf)
    for path in list(SAVED.glob("*/summary.json")) + list(RUNS.glob("lunar-*/summary.json")):
        try:
            summary = json.loads(path.read_text())
            mean = (summary["test"]["landed_fraction"], summary["test"]["mean"])
        except (OSError, ValueError, KeyError):
            continue
        if summary.get("state") not in ("discrete", "defined"):
            continue
        if mean > best_mean and (path.parent / "champion.pkl").exists():
            best, best_mean = path.parent, mean
    return best


def largest_network(run):
    """File of the run's biggest saved network (most hidden nodes), else its main champion."""
    sizes = sorted((int(p.stem.replace("champion_size", "")), p.name) for p in run.glob("champion_size*.pkl"))
    return sizes[-1][1] if sizes else "champion.pkl"


def read_log(run):
    try:
        rows = list(csv.DictReader(open(run / "log.csv")))
        return rows if rows and "heldout_reward" in rows[0] else []
    except (OSError, csv.Error):
        return []


class Pilot:
    """Keeps the newest champion loaded and flies one simulation step per call."""
    def __init__(self, fixed_run=None, filename="champion.pkl"):
        self.filename = filename
        import gymnasium as gym
        self.env = gym.make("LunarLander-v3", render_mode="rgb_array")
        self.fixed_run, self.run, self.stamp, self.policy, self.shown_file = fixed_run, None, None, None, None
        self.episode, self.total, self.last, self.action = 0, 0.0, None, 0
        self.new_episode()

    def load(self):
        run = self.fixed_run or newest_run()
        if run is None:
            return
        try:
            stamp = (run / self.filename).stat().st_mtime
            if (run, stamp, self.filename) == (self.run, self.stamp, self.shown_file):
                return
            champion = pickle.loads((run / self.filename).read_bytes())
            self.shown_file = self.filename
        except (OSError, EOFError, pickle.UnpicklingError):
            return                                      # file is being rewritten; try again next episode
        net = L.grow(champion["individual"], champion["cfg"], 8, 4, champion["growth_cycles"])
        self.run, self.stamp, self.champion, self.net = run, stamp, champion, net
        self.policy = L.Policy(net, champion["cfg"])

    def switch(self, fixed_run, filename="champion.pkl"):
        """Follow the newest run (None) or stay on one run; takes effect immediately."""
        self.fixed_run, self.last, self.filename = fixed_run, None, filename
        self.new_episode()

    def new_episode(self):
        self.load()
        self.episode += 1
        self.observation, _ = self.env.reset(seed=40_000_000 + self.episode)
        if self.policy:
            self.policy.reset()
        self.total = 0.0

    def step(self):
        if self.policy is None:
            self.load()
            return None
        self.action = int(np.argmax(self.policy(self.observation)))
        self.observation, reward, terminated, truncated, _ = self.env.step(self.action)
        self.total += reward
        frame = self.env.render()
        if terminated or truncated:
            self.last = self.total
            self.new_episode()
        return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", help="run folder to start on (default: the best finished run)")
    parser.add_argument("--size", type=int, help="show the run's best network with this many hidden nodes instead of its champion")
    parser.add_argument("--live", action="store_true", help="start on the newest run instead")
    parser.add_argument("--speed", type=int, default=2, help="simulation steps per screen update")
    parser.add_argument("--snapshot", help="render a few hundred steps without a window and save a PNG here")
    args = parser.parse_args()

    import matplotlib
    if args.snapshot:
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.animation import FuncAnimation

    from matplotlib.widgets import Button
    # The "Trained model" button returns to this run and network: the one named on the command
    # line, otherwise the best finished discrete run. The largest saved network is shown by default.
    trained_run = Path(args.run) if args.run else best_finished_run()
    if trained_run is not None and not is_discrete(trained_run):
        raise SystemExit(f"{trained_run.name} is not a discrete run. This viewer shows discrete runs only.")
    trained_file = f"champion_size{args.size}.pkl" if args.size else "champion.pkl"
    pilot = Pilot(None if args.live else trained_run, "champion.pkl" if args.live else trained_file)
    fig = plt.figure(figsize=(14.5, 9), facecolor=DARK)
    game = fig.add_axes([0.025, 0.52, 0.50, 0.37])
    network_ax = fig.add_axes([0.025, 0.085, 0.50, 0.40])
    reward_ax = fig.add_axes([0.585, 0.545, 0.39, 0.36])
    size_ax = fig.add_axes([0.585, 0.105, 0.39, 0.36])
    game.set_facecolor("black")

    def style(ax, title):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=INK, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(LINE)
        ax.grid(color=LINE, lw=0.5, alpha=0.6)
        ax.set_title(title, color="white", fontsize=11, fontweight="bold", loc="left")

    def legend(ax, where):
        ax.legend(loc=where, fontsize=8, facecolor=DARK, edgecolor=LINE, labelcolor=INK)
    shown = {"key": None, "episode": None, "start": 0}
    game.axis("off")
    image = game.imshow(np.zeros((400, 600, 3), dtype=np.uint8))
    fig.text(0.025, 0.972, "Lunar Lander: the model is flying", color="white", fontsize=12, fontweight="bold", va="top")
    status = fig.text(0.025, 0.945, "waiting for a champion...", family="monospace", fontsize=8.5, color=INK, va="top")
    counter = {"frame": 0}

    # Two buttons under the game: the finished model that lands, or whatever is training right now.
    landed_button = Button(fig.add_axes([0.025, 0.02, 0.19, 0.042]), "Trained model (lands)")
    live_button = Button(fig.add_axes([0.23, 0.02, 0.19, 0.042]), "Live training")

    def highlight():
        live = pilot.fixed_run is None
        for button, active in ((landed_button, not live), (live_button, live)):
            button.color = GREEN if active else "#1f2937"
            button.hovercolor = GREEN if active else LINE
            button.ax.set_facecolor(button.color)
            button.label.set_color(DARK if active else INK)
            button.label.set_fontweight("bold" if active else "normal")
            for spine in button.ax.spines.values():
                spine.set_color(GREEN if active else LINE)
        fig.canvas.draw_idle()

    def choose(live):
        if not live and trained_run is None:
            return
        pilot.switch(None, "champion.pkl") if live else pilot.switch(trained_run, trained_file)
        counter["frame"] = 0            # redraw the graphs right away
        highlight()

    landed_button.on_clicked(lambda event: choose(False))
    live_button.on_clicked(lambda event: choose(True))

    def draw_graphs():
        rows = read_log(pilot.run) if pilot.run else []
        for ax in (reward_ax, size_ax):
            ax.clear()
        style(reward_ax, "Reward"); style(size_ax, "Network size and controller")
        if not rows:
            return
        g = [int(r["generation"]) for r in rows]
        col = lambda k: [float(r[k]) for r in rows]
        reward_ax.plot(g, col("heldout_reward"), color=PINK, lw=1, alpha=.8, label="top genomes (held-out)")
        reward_ax.plot(g, col("champion_validation"), color=GREEN, lw=2.2, label="champion")
        reward_ax.axhline(200, color=INK, ls=":", lw=1, label="solved (200)")
        legend(reward_ax, "lower right")
        reward_ax.set_title(f"generation {g[-1]}   {rows[-1]['phase']}   {pilot.run.name}", color=INK, fontsize=8, loc="right")
        size_ax.plot(g, col("top_hidden"), color=GREEN, lw=1.6, label="hidden nodes (top 10%)")
        size_ax.plot(g, col("growth_cycles"), color=AMBER, ls="--", lw=1.4, label="growth cycles unlocked")
        size_ax.plot(g, [10 * v for v in col("lam")], color=PURPLE, lw=1.2, label="complexity pressure x10")
        size_ax.set_xlabel("generation", color=INK, fontsize=9)
        legend(size_ax, "upper left")
        for a, b in zip(rows, rows[1:]):
            if a["phase"] != b["phase"]:
                for ax in (reward_ax, size_ax):
                    ax.axvline(int(b["generation"]), color=AMBER if b["phase"] == "explore" else BLUE, alpha=.45, lw=1, ls="--")

    def update(_):
        frame = None
        for _ in range(args.speed):
            frame = pilot.step()
        if frame is not None:
            image.set_data(frame)
            c = pilot.champion
            last = "-" if pilot.last is None else f"{pilot.last:.0f} ({'landed' if pilot.last >= 200 else 'not clean'})"
            status.set_text(f"episode {pilot.episode:<3} reward so far {pilot.total:7.1f}   action: {ACTIONS[pilot.action]:<12} last landing: {last}\n"
                            f"champion from generation {c['generation']}, held-out {c['validation']:.0f}, "
                            f"{len(pilot.net.hidden)} hidden nodes, {pilot.net.n_edges} synapses")
            # Replay development at the start of every episode: one growth cycle every few frames.
            if shown["episode"] != pilot.episode:
                shown["episode"], shown["start"] = pilot.episode, counter["frame"]
            born = max(cell.birth for cell in pilot.net.cells)
            stage = min(born, (counter["frame"] - shown["start"]) // 12)
            if shown["key"] != (pilot.stamp, pilot.run, stage):
                shown["key"] = (pilot.stamp, pilot.run, stage)
                draw_network(network_ax, pilot.net, c["cfg"], stage)
        if counter["frame"] % 40 == 0:
            draw_graphs()
        counter["frame"] += 1
        return image,

    highlight()
    if args.snapshot:
        for i in range(150):
            update(i)
        choose(pilot.fixed_run is not None)     # exercise the other button
        for i in range(100):
            update(i)
        fig.savefig(args.snapshot, dpi=110)
        print(f"saved {args.snapshot}")
        return
    animation = FuncAnimation(fig, update, interval=30, cache_frame_data=False)   # keep a reference
    plt.show()


if __name__ == "__main__":
    sys.exit(main())
