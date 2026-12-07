"""Offline Graph Transformer using the platform's gravity-ranking protocol."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "algorithms/track_gnn/ml"))

import gravity_joint_gnn_v1 as gravity


class GraphBatch(tuple):
    def __new__(cls, values, counts):
        batch = super().__new__(cls, values)
        batch.node_counts = counts
        return batch


platform_batch = gravity.batch


def batch_with_node_counts(graphs):
    return GraphBatch(platform_batch(graphs), [len(graph[0]) for graph in graphs])


class AttentionBlock(nn.Module):
    def __init__(self, hidden, heads, relations):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, hidden * 3)
        self.edge_bias = nn.Embedding(relations, heads)
        self.output = nn.Linear(hidden, hidden)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, 2 * hidden),
            nn.GELU(), nn.Linear(2 * hidden, hidden),
        )

    def forward(self, nodes, real, edge_positions, relation):
        graphs, width, hidden = nodes.shape
        qkv = self.qkv(self.attention_norm(nodes))
        query, key, value = qkv.reshape(
            graphs, width, 3, self.heads, hidden // self.heads,
        ).permute(2, 0, 3, 1, 4).unbind(0)
        bias = nodes.new_zeros((graphs * width * width, self.heads))
        bias = bias.index_add(0, edge_positions, self.edge_bias(relation))
        bias = bias.reshape(graphs, width, width, self.heads).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~real[:, None, None, :], float("-inf"))
        attention = F.scaled_dot_product_attention(query, key, value, attn_mask=bias)
        nodes = nodes + self.output(attention.transpose(1, 2).reshape(graphs, width, hidden))
        return nodes + self.feed_forward(nodes)


class GravityGraphTransformer(nn.Module):
    def __init__(self, hidden=36, heads=4, version=gravity.VERSION):
        super().__init__()
        features, relations = gravity.GRAPH_SCHEMAS[version]
        self.encoder = nn.Sequential(nn.Linear(features, hidden), nn.SiLU())
        self.blocks = nn.ModuleList(AttentionBlock(hidden, heads, relations) for _ in range(2))
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden + 14, hidden), nn.SiLU(), nn.Linear(hidden, 3),
        )

    def forward(self, batch):
        nodes, edges, indices, context, owners, _ = batch
        counts = torch.as_tensor(batch.node_counts, device=nodes.device)
        starts = counts.cumsum(0) - counts
        encoded = pad_sequence(self.encoder(nodes).split(batch.node_counts), batch_first=True)
        width = encoded.shape[1]
        real = torch.arange(width, device=nodes.device)[None, :] < counts[:, None]
        source, target, relation = edges.unbind(1)
        graph = torch.bucketize(target, starts[1:], right=True)
        local_target = target - starts[graph]
        local_source = source - starts[graph]
        edge_positions = (graph * width + local_target) * width + local_source
        for block in self.blocks:
            encoded = block(encoded, real, edge_positions, relation)
        return self.readout(gravity.candidate_features(encoded[real], indices, context, owners))


def register_transformer():
    gravity.MODELS["graph-transformer"] = GravityGraphTransformer
    gravity.batch = batch_with_node_counts


def train(args):
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    trainer_digest = hashlib.sha256(Path(gravity.__file__).read_bytes()).hexdigest()
    if trainer_digest != protocol["trainingCodeSha256"]:
        raise ValueError("platform trainer SHA-256 mismatch")
    for split, expected in protocol["dataSha256"].items():
        actual = hashlib.sha256((args.path / f"{split}.jsonl").read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{split} split SHA-256 mismatch")

    assess = gravity.assess
    epoch = 0

    def log_validation(net, data, class_weight):
        nonlocal epoch
        result = assess(net, data, class_weight)
        epoch += 1
        if epoch <= protocol["epochs"] and (epoch == 1 or epoch % 5 == 0):
            print(f"{args.architecture} epoch {epoch}: validation loss {result['loss']:.6f}", flush=True)
        return result

    gravity.assess = log_validation
    gravity.train(args.path, args.architecture, protocol["seed"], args.output,
                  class_weight=protocol["classWeight"], ranking_weight=protocol["rankingWeight"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("path", type=Path)
    trainer.add_argument("--protocol", required=True, type=Path)
    trainer.add_argument("--architecture", choices=["gcn", "graph-transformer"], required=True)
    trainer.add_argument("--output", required=True, type=Path)
    serving = commands.add_parser("serve")
    serving.add_argument("path", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == "train":
        if args.architecture == "graph-transformer":
            register_transformer()
        train(args)
    else:
        register_transformer()
        gravity.serve(args.path)


if __name__ == "__main__":
    main()
