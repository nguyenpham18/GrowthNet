#!/usr/bin/env python3
"""Verify a corrected XOR checkpoint on all four inputs in all 24 orders."""
import argparse
import json
from pathlib import Path
import yaml
from evaluate_solution import load_solution
from xor_corrected import grow, verify_graph


def verify_checkpoint(directory):
    directory = Path(directory)
    with (directory / 'config.yml').open() as handle:
        config = yaml.load(handle, Loader=yaml.Loader)  # Trusted local training artifact.
    if config.get('xor_protocol') != 'corrected':
        raise ValueError('Use this verifier only for corrected XOR checkpoints')
    model = load_solution(directory / 'solution_best.npy', config['optimizer'])
    graph, _ = grow(model, config)
    result = verify_graph(graph, config)
    result.update(seed=config['seed'], node_state_mode=config['node_state_mode'],
                  nodes=len(graph), edges=graph.number_of_edges())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_directory', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = verify_checkpoint(args.model_directory)
    destination = args.output or args.model_directory / 'verification.json'
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(f"XOR solved: {result['solved']} | {result['clear_correct']}/4 pass margin {result['target_margin']}")
    print(f"Minimum margin: {result['min_margin']:.6f} | order independent: {result['order_independent']} (24 orders)")
    for case in result['cases']:
        print(f"{case['input']} → {case['target']} | outputs={case['outputs']} | margin={case['margin']:.6f} | pass={case['passes']}")
    print(destination)
