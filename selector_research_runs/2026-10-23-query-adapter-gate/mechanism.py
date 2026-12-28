"""Order-aware frozen frontend and original-position hard visual compaction."""

import torch
from torch import nn
from torch.nn import functional as F

from contract import InverseMergerAdapter
from uniform import uniform_group_ids
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision


class QueryAdapter(nn.Module):
    def __init__(self, text_head, merger, visual_dim, rtol=.01):
        super().__init__()
        self.text_head = text_head.eval().requires_grad_(False)
        with torch.no_grad():
            lift = torch.linalg.pinv(text_head.text_proj.weight.detach().float(), rtol=rtol)
        self.register_buffer('lift', lift)
        self.inverse = InverseMergerAdapter(merger, visual_dim, rcond=rtol)

    def bridge(self, tokens, mask):
        with torch.no_grad():
            tokens = tokens.to(self.text_head.text_proj.weight.dtype)
            q, _ = self.text_head.encode_text(tokens, mask)
            mu = tokens[mask.reshape(-1)].mean(0, keepdim=True)
            proj_mu = self.text_head.text_proj(mu)
            lifted = mu + F.linear(q - proj_mu, self.lift)
        return lifted, {'question': q, 'raw_mean': mu,
                        'bridge_residual': self.text_head.text_proj(lifted) - q}

    def forward(self, tokens, mask):
        lifted, info = self.bridge(tokens, mask)
        query = self.inverse(lifted, torch.ones(1, device=lifted.device, dtype=torch.bool))
        return query, info


def visual_forward(visual, pixels, grid, adapter, tokens, mask, arm):
    if arm not in ('DENSE', 'UNIFORM', 'QUERY_UNIFORM', 'QUERY_SCORED'):
        raise ValueError('Unknown arm')
    if tuple(grid.shape) != (1, 3) or int(grid[0, 0]) != 1:
        raise ValueError('One still image only')
    dtype = visual.patch_embed.proj.weight.dtype
    hidden = visual.patch_embed(pixels.to(dtype))
    hidden = (hidden + visual.fast_pos_embed_interpolate(grid)).to(dtype)
    angles = visual.rot_pos_emb(grid).reshape(hidden.shape[0], -1)
    angles = torch.cat((angles, angles), -1)
    position = (angles.cos(), angles.sin())
    original_position = position
    groups = hidden.shape[0] // 4
    gh, gw = int(grid[0, 1]) // 2, int(grid[0, 2]) // 2
    budget = groups if arm == 'DENSE' else min(96, groups)
    ids = torch.tensor(uniform_group_ids(gh, gw, budget), device=hidden.device, dtype=torch.long)
    uniform = ids.clone()
    cu = torch.tensor([0, len(hidden)], device=hidden.device, dtype=torch.int32)
    active = arm.startswith('QUERY_') and groups > 96
    query, bridge = adapter(tokens, mask) if active else (None, None)
    taps, scores = [], None
    for index, block in enumerate(visual.blocks):
        if index == 5 and active:
            joint = torch.cat((query.to(dtype), hidden), 0)
            joint_pos = (torch.cat((torch.ones_like(position[0][:1]), position[0])),
                         torch.cat((torch.zeros_like(position[1][:1]), position[1])))
            captured = []
            hook = block.attn.qkv.register_forward_hook(lambda module, args, value: captured.append(value))
            try:
                hidden = block(joint, cu_seqlens=torch.tensor([0, len(joint)], device=joint.device, dtype=torch.int32),
                               position_embeddings=joint_pos)[1:]
            finally:
                hook.remove()
            with torch.no_grad():
                qkv = captured[0].detach().reshape(-1, 3, block.attn.num_heads, block.attn.head_dim)
                q, k = apply_rotary_pos_emb_vision(qkv[:, 0], qkv[:, 1], *joint_pos)
                attention = (torch.einsum('hd,nhd->hn', q[0], k) * block.attn.scaling)
                weights = attention.softmax(-1, dtype=torch.float32).to(attention.dtype)
                scores = weights[:, 1:].float().mean(0).reshape(groups, 4).mean(-1)
                if arm == 'QUERY_SCORED':
                    ids = torch.argsort(scores, descending=True, stable=True)[:budget].sort().values
        else:
            hidden = block(hidden, cu_seqlens=cu, position_embeddings=position)
        if index == 5:
            full_b6 = hidden
            first = visual.deepstack_merger_list[0](hidden)
            taps.append(first[ids])
            patch_ids = (ids[:, None] * 4 + torch.arange(4, device=ids.device)).flatten()
            hidden = hidden[patch_ids]
            assert torch.equal(hidden, full_b6.index_select(0, patch_ids))
            position = tuple(value[patch_ids] for value in position)
            cu = torch.tensor([0, len(hidden)], device=hidden.device, dtype=torch.int32)
        elif index in (11, 17):
            taps.append(visual.deepstack_merger_list[(11, 17).index(index) + 1](hidden))
    image = visual.merger(hidden)
    assert len(image) == budget and [len(value) for value in taps] == [budget] * 3
    assert all(torch.equal(value, original[patch_ids]) for value, original in zip(position, original_position))
    return {'G': groups, 'hard_ids': ids, 'patch_index': patch_ids, 'image_embeds': image,
            'deepstack_embeds': taps, 'group_scores': scores, 'uniform_ids': uniform,
            'hard_gather_exact': True, 'original_positions_exact': True, 'query': query,
            'bridge': bridge, 'query_emitted': False}
