"""Compare final cached-step layer outputs and discrete expert choices on a shared prefix."""
import argparse
import json

import numpy as np


def save_trace(path, layers, history, source, ops):
    from torch.nn import functional as F
    from qwen4_slice import PREFIX

    outputs, routes, bf16_routes = [], [], []
    for i in range(len(layers)):
        residual, router_input, selected = layers[i]
        weight = source.tensor(f"{PREFIX}layers.{i}.mlp.gate.weight").to(router_input.device)
        # Hold this run's activations fixed while changing only the router matrix.
        _, alternate = ops.top8(F.linear(router_input, weight), False)
        outputs.append(residual.flatten().float().cpu().numpy())
        routes.append(selected.flatten().cpu().numpy())
        bf16_routes.append(alternate.flatten().cpu().numpy())
    np.savez(path, history=history, residual=outputs, selected=routes, bf16_selected=bf16_routes)


def compare(reference, candidate):
    if not np.array_equal(reference["history"], candidate["history"]):
        raise ValueError("layer comparisons require the same input history")
    ref, cur = reference["residual"], candidate["residual"]
    if ref.shape != cur.shape:
        raise ValueError("incompatible layer outputs")
    layers = []
    for i, (a, b) in enumerate(zip(ref, cur)):
        chosen = set(candidate["selected"][i])
        layers.append(dict(layer=i, relative_l2=float(np.linalg.norm(b-a)/np.linalg.norm(a)),
                           changed_experts=len(set(reference["selected"][i])-chosen),
                           changed_by_router_weight=len(set(candidate["bf16_selected"][i])-chosen)))
    return dict(history=reference["history"].tolist(), layers=layers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    args = parser.parse_args()
    with np.load(args.reference) as reference, np.load(args.candidate) as candidate:
        print(json.dumps(compare(reference, candidate), indent=2))
