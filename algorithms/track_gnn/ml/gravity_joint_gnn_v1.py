"""Shared-candidate GNN for the zero-speed 12 → 4 track generator."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

VERSION = "gravity-shared-action-graph-v1"
MULTIDROP_VERSION = "gravity-shared-action-graph-v2"
GRAPH_SCHEMAS = {VERSION: (42, 6), MULTIDROP_VERSION: (44, 8)}


def tensor_graph(graph, expected_version=None):
    version = graph["version"]
    if version not in GRAPH_SCHEMAS or (expected_version and version != expected_version):
        raise ValueError("wrong gravity graph version")
    features, relations = GRAPH_SCHEMAS[version]
    if any(len(row) != features for row in graph["nodes"]):
        raise ValueError("wrong gravity graph feature width")
    if any(not 0 <= relation < relations for _, _, relation in graph["edges"]):
        raise ValueError("unknown gravity graph relation")
    return (
        torch.tensor(graph["nodes"], dtype=torch.float32).reshape(-1, features),
        torch.tensor(graph["edges"], dtype=torch.long).reshape(-1, 3),
        torch.tensor(graph["choices"], dtype=torch.long),
        torch.tensor(graph["context"], dtype=torch.float32),
    )


def batch(graphs):
    nodes, edges, indices, contexts, owners = [], [], [], [], []
    sizes, offset = [], 0
    for i, (features, links, choices, context) in enumerate(graphs):
        nodes.append(features)
        edges.append(links + links.new_tensor([offset, offset, 0]))
        indices.append(choices + offset)
        contexts.append(context)
        owners.append(torch.full((len(choices),), i, dtype=torch.long))
        sizes.append(len(choices))
        offset += len(features)
    return (torch.cat(nodes), torch.cat(edges), torch.cat(indices), torch.stack(contexts),
            torch.cat(owners), sizes)


class GravityGNN(nn.Module):
    def __init__(self, hidden=40, rounds=3, version=VERSION):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(GRAPH_SCHEMAS[version][0], hidden), nn.SiLU())
        self.relation = nn.Embedding(GRAPH_SCHEMAS[version][1], 8)
        self.messages = nn.ModuleList(nn.Sequential(nn.Linear(hidden + 8, hidden), nn.SiLU(),
                                                    nn.Linear(hidden, hidden)) for _ in range(rounds))
        self.updates = nn.ModuleList(nn.Sequential(nn.Linear(2 * hidden, hidden),
                                                   nn.LayerNorm(hidden), nn.SiLU()) for _ in range(rounds))
        self.readout = nn.Sequential(nn.Linear(2 * hidden + 14, hidden), nn.SiLU(), nn.Linear(hidden, 3))

    def forward(self, value):
        nodes, edges, indices, context, owners, _ = value
        h = self.encoder(nodes)
        source, target, relation = edges.unbind(1)
        typed = self.relation(relation)
        divisor = torch.bincount(target, minlength=len(h)).clamp_min(1)[:, None]
        for message, update in zip(self.messages, self.updates):
            sent = message(torch.cat([h[source], typed], dim=1))
            received = torch.zeros_like(h).index_add(0, target, sent) / divisor
            h = h + update(torch.cat([h, received], dim=1))
        return self.readout(candidate_features(h, indices, context, owners))


def candidate_features(h, indices, context, owners):
    action = h[indices]
    total = h.new_zeros((len(context), h.shape[1])).index_add(0, owners, action)
    mean = total / torch.bincount(owners, minlength=len(context))[:, None]
    return torch.cat([action, mean[owners], context[owners]], dim=1)


def normalized_adjacency(edges, nodes):
    """Return the simple undirected adjacency with one self-loop per node."""
    loops = torch.arange(nodes, device=edges.device)[:, None].expand(-1, 2)
    pairs = edges[:, :2]
    pairs = torch.unique(torch.cat([pairs, pairs.flip(1), loops]), dim=0)
    src, dst = pairs.unbind(1)
    inverse_degree = torch.bincount(dst, minlength=nodes).float().rsqrt()
    return src, dst, inverse_degree[src] * inverse_degree[dst]


class GravityGCN(nn.Module):
    """Kipf–Welling graph convolution with the shared task-specific readout."""
    def __init__(self, hidden=67, rounds=3, version=VERSION):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(GRAPH_SCHEMAS[version][0], hidden), nn.SiLU())
        self.convolutions = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(rounds))
        self.readout = nn.Sequential(nn.Linear(2 * hidden + 14, hidden), nn.SiLU(), nn.Linear(hidden, 3))

    def forward(self, value):
        nodes, edges, indices, context, owners, _ = value
        h = self.encoder(nodes)
        src, dst, weights = normalized_adjacency(edges, len(h))
        for layer in self.convolutions:
            messages = h[src] * weights[:, None]
            aggregate = torch.zeros_like(h).index_add(0, dst, messages)
            h = F.silu(layer(aggregate))
        return self.readout(candidate_features(h, indices, context, owners))


MODELS = {"mpnn": GravityGNN, "gcn": GravityGCN}


def priority(output):
    return output[:, 0].sigmoid() * F.softplus(output[:, 2]) + .15 * output[:, 1].sigmoid()


def read_split(path, version=None):
    with path.open(encoding="utf-8") as f:
        saved = [json.loads(line) for line in f if line.strip()]
    return [(tensor_graph(row["graph"], version), row["labels"]) for row in saved]


def objective(output, labels, class_weight):
    observed = [i for i, y in enumerate(labels) if y is not None]
    value = output[observed]
    known = [labels[i] for i in observed]
    through = value.new_tensor([y["through"] for y in known])
    contact = F.binary_cross_entropy_with_logits(value[:, 1], through)
    capture = value.new_tensor(0.)
    terminal = [i for i, y in enumerate(known) if y["reached"] is not None]
    if terminal:
        reached = value.new_tensor([known[i]["reached"] for i in terminal])
        capture = F.binary_cross_entropy_with_logits(
            value[terminal, 0], reached, pos_weight=value.new_tensor(class_weight)
        )
    successful = [i for i in terminal if known[i]["reached"]]
    time_loss = value.new_tensor(0.)
    if successful:
        time = value.new_tensor([known[i]["time"] for i in successful])
        time_loss = F.smooth_l1_loss(F.softplus(value[successful, 2]), time, beta=.15)
    return capture + .5 * contact + .5 * time_loss


def duration_preference_pairs(labels, minimum_gap=.02):
    completed = [(i, label["time"]) for i, label in enumerate(labels)
                 if label is not None and label["reached"] == 1
                 and label["time"] is not None and math.isfinite(label["time"])]
    pairs = []
    for offset, (i, first) in enumerate(completed):
        for j, second in completed[offset + 1:]:
            if abs(first - second) >= minimum_gap:
                pairs.append((i, j) if first > second else (j, i))
    return pairs


def duration_ranking_loss(output, sizes, pairs_by_group):
    scores = priority(output).split(sizes)
    losses = []
    for group_scores, pairs in zip(scores, pairs_by_group):
        if pairs:
            preferred, other = zip(*pairs)
            loss = F.softplus((group_scores[list(other)] - group_scores[list(preferred)]) / .15)
            losses.append(loss.mean())
    return torch.stack(losses).mean() if losses else output.new_zeros(())


@torch.no_grad()
def assess(net, data, class_weight):
    net.eval()
    loss = 0.
    durations, binary, pairs = [], [], []
    count = 0
    for graph, labels in data:
        output = net(batch([graph]))
        loss += float(objective(output, labels, class_weight))
        count += 1
        prob = output[:, 0].sigmoid().tolist()
        expected = F.softplus(output[:, 2]).tolist()
        rank = priority(output).tolist()
        known = [(i, y) for i, y in enumerate(labels) if y is not None and y["reached"] is not None]
        for i, y in known:
            binary.append((y["reached"], prob[i] >= .5))
            if y["reached"]:
                durations.append(abs(y["time"] - expected[i]))
        for k, (i, a) in enumerate(known):
            for j, b in known[k + 1:]:
                ta, tb = a["time"] or 0, b["time"] or 0
                if abs(ta - tb) >= .02:
                    pairs.append(.5 if rank[i] == rank[j] else int((rank[i] > rank[j]) == (ta > tb)))
    tprs = [sum(v == y for x, v in binary if x == y) / sum(x == y for x, _ in binary)
            for y in (0, 1) if any(x == y for x, _ in binary)]
    return {
        "loss": loss / count,
        "balancedAccuracy": sum(tprs) / 2 if len(tprs) == 2 else None,
        "successTimeMAE_s": sum(durations) / len(durations) if durations else None,
        "observedPairAccuracy": sum(pairs) / len(pairs) if pairs else None,
        "observedPairs": len(pairs),
        "observedActions": len(binary),
    }


def train(directory, architecture="mpnn", seed=27, output=None, *, class_weight=None, ranking_weight=0.0):
    if not math.isfinite(ranking_weight) or ranking_weight < 0:
        raise ValueError("ranking_weight must be finite and nonnegative")
    output = output or directory
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    with (directory / "train.jsonl").open(encoding="utf-8") as source:
        version = json.loads(next(line for line in source if line.strip()))["graph"]["version"]
    data = {split: read_split(directory / (split + ".jsonl"), version)
            for split in ("train", "validation", "test")}
    labels = [y for _, group in data["train"] for y in group if y is not None and y["reached"] is not None]
    positives = sum(y["reached"] for y in labels)
    weight = class_weight if class_weight is not None else min(4, (len(labels) - positives) / positives)
    preferences = [duration_preference_pairs(group) for _, group in data["train"]] if ranking_weight else None
    net = MODELS[architecture](version=version)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.002)
    history, best = [], None
    for epoch in range(1, 51):
        order = list(range(len(data["train"])))
        rng.shuffle(order)
        net.train()
        for start in range(0, len(order), 8):
            indices = order[start:start + 8]
            rows = [data["train"][i] for i in indices]
            prediction = net(batch([row[0] for row in rows]))
            loss = objective(prediction, [y for _, ys in rows for y in ys], weight)
            if preferences is not None:
                loss = loss + ranking_weight * duration_ranking_loss(
                    prediction, [len(group) for _, group in rows], [preferences[i] for i in indices]
                )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
        validation = assess(net, data["validation"], weight)
        history.append({"epoch": epoch, **validation})
        if best is None or validation["loss"] < best["loss"]:
            best = {"epoch": epoch, **validation}
            torch.save({"version": version, "architecture": architecture, "trainingSeed": seed,
                        "model": net.state_dict()}, output / "model.pt")
    net.load_state_dict(torch.load(output / "model.pt", weights_only=True, map_location="cpu")["model"])
    result = {"bestEpoch": best["epoch"], "trainingSeed": seed, "architecture": architecture,
              "parameters": sum(p.numel() for p in net.parameters()), "history": history,
              "metrics": {name: assess(net, rows, weight) for name, rows in data.items()}}
    if preferences is not None:
        result["ranking"] = {"weight": ranking_weight, "groups": sum(bool(p) for p in preferences),
                             "pairs": sum(map(len, preferences))}
    (output / "training-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}), flush=True)


def serve(path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    version = saved["version"]
    if version not in GRAPH_SCHEMAS:
        raise ValueError("checkpoint feature version mismatch")
    net = MODELS[saved.get("architecture", "mpnn")](version=version)
    net.load_state_dict(saved["model"])
    net.eval()
    print(json.dumps({"version": version}), flush=True)
    with torch.no_grad():
        for line in sys.stdin:
            try:
                request = json.loads(line)
                graph = batch([tensor_graph(g, version) for g in request["graphs"]])
                values = priority(net(graph)).split(graph[-1])
                if not all(math.isfinite(x) for row in values for x in row.tolist()):
                    raise ValueError("invalid model score")
                result = {"scores": [row.tolist() for row in values]}
            except Exception as error:
                result = {"error": str(error)}
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "serve"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--architecture", choices=MODELS, default="mpnn")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--class-weight", type=float)
    parser.add_argument("--ranking-weight", type=float, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == "train":
        train(args.path, args.architecture, args.seed, args.output,
              class_weight=args.class_weight, ranking_weight=args.ranking_weight)
    else:
        serve(args.path)

