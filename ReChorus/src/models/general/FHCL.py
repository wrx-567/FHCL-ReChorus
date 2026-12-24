from __future__ import annotations

import math
import json
import logging
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import GeneralModel


def normalized_bipartite_graph(user_count, item_count, user, item):
    row = np.concatenate((user, np.asarray(item) + user_count))
    col = np.concatenate((np.asarray(item) + user_count, user))
    size = user_count + item_count
    matrix = sp.coo_matrix((np.ones(len(row), np.float32), (row, col)), shape=(size, size)).tocsr()
    matrix.data[:] = 1.
    degree = np.asarray(matrix.sum(1)).ravel()
    inverse = np.zeros_like(degree)
    inverse[degree > 0] = degree[degree > 0] ** -.5
    matrix = (sp.diags(inverse) @ matrix @ sp.diags(inverse)).tocoo()
    return torch.sparse_coo_tensor(torch.from_numpy(np.stack((matrix.row, matrix.col)).astype(np.int64)),
                                  torch.from_numpy(matrix.data), matrix.shape, check_invariants=True).coalesce()


class FourierKAN(nn.Module):
    def __init__(self, dimension, grid_size=1):
        super().__init__()
        self.grid_size = grid_size
        self.weight_cos = nn.Parameter(torch.randn(dimension, dimension, grid_size) * (.01 / math.sqrt(dimension)))
        self.weight_sin = nn.Parameter(torch.randn(dimension, dimension, grid_size) * (.01 / math.sqrt(dimension)))

    def forward(self, x):
        result = torch.zeros_like(x)
        for frequency in range(self.grid_size):
            phase = x * (frequency + 1)
            result = result + F.linear(phase.cos(), self.weight_cos[:, :, frequency])
            result = result + F.linear(phase.sin(), self.weight_sin[:, :, frequency])
        return result


class FHCL(GeneralModel):
    reader, runner = 'BaseReader', 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'n_hyperedges', 'kan_grid', 'contrastive_weight', 'temperature']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=128)
        parser.add_argument('--n_layers', type=int, default=2)
        parser.add_argument('--n_hyperedges', type=int, default=128)
        parser.add_argument('--kan_grid', type=int, default=1)
        parser.add_argument('--contrastive_weight', type=float, default=.05)
        parser.add_argument('--temperature', type=float, default=.7)
        parser.add_argument('--denoise_threshold', type=float, default=.7)
        parser.add_argument('--vgae_weight', type=float, default=.01, help='Sampled reconstruction weight; independent from KL.')
        parser.add_argument('--kl_weight', type=float, default=.01, help='Weight on per-node, per-coordinate Gaussian KL.')
        parser.add_argument('--denoise_weight', type=float, default=.001)
        parser.add_argument('--denoise_eval_mode', choices=['continuous', 'hard'], default='continuous')
        parser.add_argument('--reg_weight', type=float, default=1e-5)
        parser.add_argument('--cl_batch_size', type=int, default=256)
        parser.add_argument('--edge_chunk_size', type=int, default=32768)
        parser.add_argument('--generated_edge_ratio', type=float, default=.1)
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size, self.n_layers = args.emb_size, args.n_layers
        self.temperature = args.temperature
        self.contrastive_weight = args.contrastive_weight
        self.denoise_threshold = args.denoise_threshold
        self.vgae_weight, self.denoise_weight = args.vgae_weight, args.denoise_weight
        self.kl_weight = getattr(args, 'kl_weight', .01)
        self.denoise_eval_mode = getattr(args, 'denoise_eval_mode', 'continuous')
        self._diagnostic_sums = {}
        self._diagnostic_batches = 0
        self._gate_diagnostics = []
        self.reg_weight = args.reg_weight
        self.cl_batch_size = args.cl_batch_size
        self.edge_chunk_size = args.edge_chunk_size
        self.generated_edge_ratio = args.generated_edge_ratio
        if min(self.vgae_weight, self.kl_weight, self.denoise_weight, self.reg_weight, self.contrastive_weight) < 0:
            raise ValueError('Loss weights must be nonnegative')
        if args.n_layers < 1 or args.kan_grid < 1 or args.temperature <= 0 or args.cl_batch_size < 1:
            raise ValueError('layers/grid/temperature/cl_batch_size must be positive')
        self.user_embedding = nn.Embedding(self.user_num, self.emb_size, padding_idx=0)
        self.item_embedding = nn.Embedding(self.item_num, self.emb_size, padding_idx=0)
        nn.init.normal_(self.user_embedding.weight, std=.02)
        nn.init.normal_(self.item_embedding.weight, std=.02)
        with torch.no_grad():
            self.user_embedding.weight[0].zero_()
            self.item_embedding.weight[0].zero_()
        self.fourier = nn.ModuleList([FourierKAN(self.emb_size, args.kan_grid) for _ in range(self.n_layers)])
        self.vgae_hidden = nn.Linear(self.emb_size, self.emb_size, bias=False)
        self.vgae_mean = nn.Linear(self.emb_size, self.emb_size, bias=False)
        self.vgae_logstd = nn.Linear(self.emb_size, self.emb_size)
        nn.init.constant_(self.vgae_logstd.bias, -2.)
        self.edge_networks = nn.ModuleList([
            nn.Sequential(nn.Linear(self.emb_size * 2, self.emb_size), nn.LeakyReLU(.2), nn.Linear(self.emb_size, 1))
            for _ in range(self.n_layers)])
        for network in self.edge_networks:
            nn.init.constant_(network[-1].bias, math.log(9.))
        self.hypergraphs = nn.ParameterDict()
        for view in ['g', 'd']:
            for node, count in [('u', self.user_num), ('i', self.item_num)]:
                incidence = torch.empty(count, args.n_hyperedges)
                nn.init.xavier_uniform_(incidence)
                incidence[0].zero_()
                self.hypergraphs[view + node] = nn.Parameter(incidence)
        pairs = corpus.data_df['train'][['user_id', 'item_id']].drop_duplicates().to_numpy(dtype=np.int64)
        self.register_buffer('edge_users', torch.from_numpy(pairs[:, 0]), persistent=False)
        self.register_buffer('edge_items', torch.from_numpy(pairs[:, 1]), persistent=False)
        self.register_buffer('edge_keys', torch.sort(self.edge_users * self.item_num + self.edge_items).values, persistent=False)
        self.register_buffer('norm_adj', normalized_bipartite_graph(self.user_num, self.item_num, pairs[:, 0], pairs[:, 1]), persistent=False)
        valid = torch.ones(self.user_num + self.item_num, 1)
        valid[0] = valid[self.user_num] = 0.
        self.register_buffer('valid_nodes', valid, persistent=False)
        self._cache = None

    def _adjacency(self, users, items, weights):
        targets = items + self.user_num
        row = torch.cat((users, targets))
        col = torch.cat((targets, users))
        values = torch.cat((weights, weights))
        size = self.user_num + self.item_num
        degree = values.new_zeros(size).index_add(0, row, values)
        inverse = degree.clamp_min(1e-8).rsqrt()
        values = values * inverse[row] * inverse[col]
        return torch.sparse_coo_tensor(torch.stack((row, col)), values, (size, size)).coalesce()

    def _fourier_encoding(self, initial):
        value, layers = initial, [initial]
        degree = initial.new_zeros(initial.shape[0])
        ones = initial.new_ones(len(self.edge_users))
        degree = degree.index_add(0, self.edge_users, ones).index_add(0, self.edge_items + self.user_num, ones)
        normalizer = (degree[self.edge_users] * degree[self.edge_items + self.user_num]).clamp_min(1.).rsqrt()
        for layer in self.fourier:
            nonlinear_message = torch.zeros_like(value)
            for start in range(0, len(self.edge_users), self.edge_chunk_size):
                u = self.edge_users[start:start + self.edge_chunk_size]
                i = self.edge_items[start:start + self.edge_chunk_size] + self.user_num
                interaction = value[u] * value[i]
                message = layer(interaction) * normalizer[start:start + len(u), None]
                nonlinear_message = nonlinear_message.index_add(0, u, message).index_add(0, i, message)
            value = F.leaky_relu(value + torch.sparse.mm(self.norm_adj, value) + nonlinear_message, .2)
            value = value * self.valid_nodes
            layers.append(value)
        return torch.stack(layers).sum(0)  

    def _sample_non_edges(self, count):
        users = torch.randint(1, self.user_num, (count,), device=self.edge_users.device)
        items = torch.randint(1, self.item_num, (count,), device=self.edge_users.device)
        keys = users * self.item_num + items
        index = torch.searchsorted(self.edge_keys, keys).clamp_max(len(self.edge_keys) - 1)
        keep = self.edge_keys[index] != keys
        return users[keep], items[keep]

    def _generative_view(self, encoded):
        hidden = F.relu(self.vgae_hidden(torch.sparse.mm(self.norm_adj, encoded)))
        aggregate = torch.sparse.mm(self.norm_adj, hidden)
        mean = self.vgae_mean(aggregate) * self.valid_nodes
        logstd = self.vgae_logstd(aggregate).clamp(-8., 2.)
        latent = (mean + torch.randn_like(mean) * logstd.exp()) * self.valid_nodes if self.training else mean
        kl = self._gaussian_kl(mean, logstd, self.valid_nodes)
        extra_count = int(len(self.edge_users) * self.generated_edge_ratio)
        if self.training and extra_count:
            added_u, added_i = self._sample_non_edges(extra_count)
        else:
            local_rng = torch.Generator(device=self.edge_users.device).manual_seed(2026)
            added_u = torch.randint(1, self.user_num, (extra_count,), generator=local_rng, device=self.edge_users.device)
            added_i = torch.randint(1, self.item_num, (extra_count,), generator=local_rng, device=self.edge_users.device)
            keys = added_u * self.item_num + added_i
            index = torch.searchsorted(self.edge_keys, keys).clamp_max(len(self.edge_keys) - 1)
            keep = self.edge_keys[index] != keys
            added_u, added_i = added_u[keep], added_i[keep]
        users = torch.cat((self.edge_users, added_u))
        items = torch.cat((self.edge_items, added_i))
        probabilities = torch.sigmoid((latent[users] * latent[items + self.user_num]).sum(-1))
        reconstructed = self._adjacency(users, items, probabilities)
        propagated, all_layers = encoded, [encoded]
        for _ in range(self.n_layers):
            propagated = torch.sparse.mm(reconstructed, propagated)
            all_layers.append(propagated)
        return torch.stack(all_layers).mean(0), latent, kl

    @staticmethod
    def _gaussian_kl(mean, logstd, valid):
        pointwise = .5 * (mean.square() + (2. * logstd).exp() - 1. - 2. * logstd)
        return (pointwise * valid).sum() / (valid.sum().clamp_min(1.) * mean.shape[-1])

    @staticmethod
    def _hard_concrete(logits, sample):
        temperature, lower, upper = 2. / 3., -.1, 1.1
        if sample:
            noise = torch.rand_like(logits).clamp(1e-6, 1. - 1e-6)
            relaxed = torch.sigmoid((logits + torch.logit(noise)) / temperature)
        else:
            relaxed = torch.sigmoid(logits / temperature)
        gates = (relaxed * (upper - lower) + lower).clamp(0., 1.)
        expected_active = torch.sigmoid(logits - temperature * math.log(-lower / upper))
        return gates, expected_active

    def _denoising_view(self, initial):
        value, all_layers, penalties = initial, [initial], []
        self._gate_diagnostics = []
        for network in self.edge_networks:
            logits = network(torch.cat((value[self.edge_users], value[self.user_num + self.edge_items]), -1)).squeeze(-1)
            gates, expected_active = self._hard_concrete(logits, sample=self.training)
            deterministic, _ = self._hard_concrete(logits, sample=False)
            if not self.training and self.denoise_eval_mode == 'hard':
                gates = (torch.sigmoid(logits) >= self.denoise_threshold).to(logits.dtype)
            penalties.append(expected_active.mean())
            with torch.no_grad():
                self._gate_diagnostics.append({
                    'probability_mean': logits.sigmoid().mean().item(),
                    'expected_active_mean': expected_active.mean().item(),
                    'sampled_or_eval_nonzero_fraction': (gates > 0).float().mean().item(),
                    'deterministic_nonzero_fraction': (deterministic > 0).float().mean().item()})
            graph = self._adjacency(self.edge_users, self.edge_items, gates)
            value = torch.sparse.mm(graph, value)
            all_layers.append(value)
        return torch.stack(all_layers).mean(0), torch.stack(penalties).mean()

    def _hypergraph_view(self, value, view):
        users, items = value[:self.user_num], value[self.user_num:]
        hu, hi = self.hypergraphs[view + 'u'], self.hypergraphs[view + 'i']
        users = users + F.leaky_relu(hu @ (hu.T @ users), .2)
        items = items + F.leaky_relu(hi @ (hi.T @ items), .2)
        return torch.cat((users, items)) * self.valid_nodes

    def _representations(self):
        initial = torch.cat((self.user_embedding.weight, self.item_embedding.weight)) * self.valid_nodes
        encoded = self._fourier_encoding(initial)
        generated, latent, kl = self._generative_view(encoded)
        denoised, l0 = self._denoising_view(initial)
        return self._hypergraph_view(generated, 'g'), self._hypergraph_view(denoised, 'd'), latent, kl, l0

    def _contrastive(self, generated, denoised, ids):
        ids = torch.unique(ids)
        ids = ids[ids > 0]
        if len(ids) > self.cl_batch_size:
            ids = ids[torch.randperm(len(ids), device=ids.device)[:self.cl_batch_size]]
        g, d = F.normalize(generated, dim=-1), F.normalize(denoised, dim=-1)
        labels = ids - 1  
        return .5 * (F.cross_entropy(g[ids] @ d[1:].T / self.temperature, labels) +
                     F.cross_entropy(d[ids] @ g[1:].T / self.temperature, labels))

    @staticmethod
    def _score(embedding, users, items, user_count):
        return (embedding[users, None, :] * embedding[user_count + items]).sum(-1)

    def forward(self, feed_dict):
        users, items = feed_dict['user_id'].long(), feed_dict['item_id'].long()
        if not self.training:
            if self._cache is None:
                with torch.no_grad():
                    generated, denoised, _, _, _ = self._representations()
                    self._cache = .5 * (generated + denoised)
                    logging.info('FHCL inference gate diagnostics: ' + json.dumps(self._gate_diagnostics))
            return {'prediction': self._score(self._cache, users, items, self.user_num)}
        generated, denoised, latent, kl, l0 = self._representations()
        fused = .5 * (generated + denoised)
        positive = feed_dict['positive_item'].long()
        negative = feed_dict['negative_item'].long()
        canonical_items = torch.cat((positive[:, None], negative), dim=1)
        gen_scores = self._score(generated, users, canonical_items, self.user_num)
        den_scores = self._score(denoised, users, canonical_items, self.user_num)
        z_users = latent[users]
        pos_logits = (z_users * latent[self.user_num + positive]).sum(-1)
        neg_logits = (z_users[:, None, :] * latent[self.user_num + negative]).sum(-1)
        reconstruction = F.softplus(-pos_logits).mean() + F.softplus(neg_logits).mean()
        ssl = fused.new_zeros(())
        ssl = self._contrastive(generated[:self.user_num], denoised[:self.user_num], users)
        ssl = ssl + self._contrastive(generated[self.user_num:], denoised[self.user_num:], canonical_items.flatten())
        regularization = sum(p.square().sum() for p in self.parameters())
        return {'prediction': self._score(fused, users, items, self.user_num),
                'gen_prediction': gen_scores, 'den_prediction': den_scores,
                'reconstruction': reconstruction,
                'kl': kl,
                'vgae': reconstruction + kl,
                'l0': l0, 'ssl': ssl, 'regularization': regularization}

    @staticmethod
    def _bpr(prediction):
        if prediction.ndim != 2 or prediction.shape[1] < 2:
            raise ValueError('BPR needs positive scores followed by at least one negative score')
        return F.softplus(prediction[:, 1:] - prediction[:, :1]).mean()

    def loss_components(self, out_dict):
        terms = {'recommendation_bpr': self._bpr(out_dict['prediction'])}
        if 'gen_prediction' not in out_dict:
            return terms
        terms.update(generated_bpr=self._bpr(out_dict['gen_prediction']),
                     denoised_bpr=self._bpr(out_dict['den_prediction']),
                     reconstruction=self.vgae_weight * out_dict['reconstruction'],
                     kl=self.kl_weight * out_dict['kl'],
                     expected_l0=self.denoise_weight * out_dict['l0'],
                     contrastive=self.contrastive_weight * out_dict['ssl'],
                     explicit_l2=2. * self.reg_weight * out_dict['regularization'])
        return terms

    def loss(self, out_dict):
        terms = self.loss_components(out_dict)
        if self.training:
            self._diagnostic_batches += 1
            for key, value in terms.items():
                self._diagnostic_sums[key] = self._diagnostic_sums.get(key, 0.) + value.detach().item()
        return sum(terms.values())

    def customize_parameters(self):
        groups = super().customize_parameters()
        for group in groups:
            group['weight_decay'] = 0.
        return groups

    def training_diagnostics(self):
        batches = max(1, self._diagnostic_batches)
        return {'weighted_losses_mean': {key: value / batches for key, value in self._diagnostic_sums.items()},
                'last_training_gates': self._gate_diagnostics,
                'kl_normalization': 'real_nodes_and_embedding_coordinates',
                'optimizer_weight_decay': 0., 'denoise_eval_mode': self.denoise_eval_mode}

    def train(self, mode=True):
        self._cache = None
        if mode:
            self._diagnostic_sums = {}
            self._diagnostic_batches = 0
        return super().train(mode)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        self._cache = None
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    class Dataset(GeneralModel.Dataset):
        def _get_feed_dict(self, index):
            feed = super()._get_feed_dict(index)
            if self.phase == 'train':
                feed['positive_item'] = np.int64(self.data['item_id'][index])
                feed['negative_item'] = np.asarray(self.data['neg_items'][index], dtype=np.int64)
            return feed
