"""Synthetic CPU contract, not a production selector or paper reproduction."""

import torch
from torch import nn
from torch.nn import functional as F


class InverseMergerAdapter(nn.Module):
    def __init__(self, merger, visual_dim, rcond=.01):
        super().__init__()
        self.visual_dim = visual_dim
        device = merger.linear_fc1.weight.device
        self.reverse_fc2 = nn.Linear(merger.linear_fc2.out_features, merger.linear_fc2.in_features,
                                     device=device, dtype=torch.float32)
        self.reverse_fc1 = nn.Linear(merger.linear_fc1.out_features, merger.linear_fc1.in_features,
                                     device=device, dtype=torch.float32)
        with torch.no_grad():
            for reverse, forward in ((self.reverse_fc2, merger.linear_fc2),
                                     (self.reverse_fc1, merger.linear_fc1)):
                inverse = torch.linalg.pinv(forward.weight.detach().float(), rtol=rcond)
                reverse.weight.copy_(inverse)
                reverse.bias.copy_(-inverse @ forward.bias.detach().float())
        self.register_buffer('normalization_scale', merger.norm.weight.detach().float().clone())
        self.register_buffer('normalization_bias', merger.norm.bias.detach().float().clone())
        if merger.use_postshuffle_norm:
            raise ValueError('This prototype supports the main pre-shuffle merger only')

    def forward(self, question, mask):
        if question.ndim != 2 or mask.shape != question.shape[:1] or not bool(mask.any()):
            raise ValueError('Expected a nonempty masked synthetic question')
        if bool((self.normalization_scale.abs() < 1e-6).any()):
            raise ValueError('Cannot invert a zero normalization scale')
        value = self.reverse_fc1(F.gelu(self.reverse_fc2(question.to(self.reverse_fc2.weight.dtype))))
        value = value.reshape(-1, 4, self.visual_dim)
        value = (value - self.normalization_bias) / self.normalization_scale
        value = value.mean(1)
        return value[mask].mean(0, keepdim=True)


def tiny_model(seed=20261023):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    torch.manual_seed(seed)
    config = Qwen3VLConfig(
        text_config={'hidden_size': 64, 'intermediate_size': 128, 'num_hidden_layers': 4,
                     'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 16,
                     'vocab_size': 256, 'max_position_embeddings': 4096,
                     'rope_scaling': {'mrope_interleaved': True, 'mrope_section': [4, 4, 4], 'rope_type': 'default'},
                     'rope_theta': 10000., 'eos_token_id': 2},
        vision_config={'depth': 24, 'hidden_size': 64, 'intermediate_size': 128, 'num_heads': 4,
                       'out_hidden_size': 64, 'patch_size': 16, 'spatial_merge_size': 2,
                       'temporal_patch_size': 2, 'num_position_embeddings': 2304,
                       'deepstack_visual_indexes': [5, 11, 17]},
        image_token_id=240, video_token_id=241, vision_start_token_id=242,
        vision_end_token_id=243, tie_word_embeddings=True)
    config._attn_implementation = 'eager'
    model = Qwen3VLForConditionalGeneration(config).eval()
    model.requires_grad_(False)
    return model


def synthetic_inputs(model):
    pixels = torch.randn(24 * 32, 1536, generator=torch.Generator().manual_seed(742))
    grid = torch.tensor([[1, 24, 32]])
    question = model.get_input_embeddings()(torch.tensor([11, 12, 13, 14, 15, 0])).detach()
    mask = torch.tensor([True] * 5 + [False])
    return pixels, grid, question, mask


def forward_vision(visual, pixels, grid, adapter, question, mask, *, mode, k=96):
    if mode not in ('disabled', 'score_only', 'joint_fixed', 'joint_scored'):
        raise ValueError('Unknown contract mode')
    if grid.shape != (1, 3) or int(grid[0, 0]) != 1:
        raise ValueError('Single still image only')
    if k < 1:
        raise ValueError('Budget must be positive')
    hidden = visual.patch_embed(pixels)
    hidden = hidden + visual.fast_pos_embed_interpolate(grid)
    rotary = visual.rot_pos_emb(grid).reshape(hidden.shape[0], -1)
    angle = torch.cat((rotary, rotary), -1)
    position = (angle.cos(), angle.sin())
    original_position = tuple(value.clone() for value in position)
    groups = hidden.shape[0] // 4
    bypass = groups <= k
    active = mode != 'disabled' and not bypass
    ids = torch.arange(min(k, groups)) * groups // min(k, groups)
    cu = torch.tensor([0, hidden.shape[0]], dtype=torch.int32)
    taps = []
    query = adapter(question, mask) if active else None
    group_scores = None
    for index, block in enumerate(visual.blocks):
        if active and mode in ('joint_fixed', 'joint_scored') and index == 5:
            # Temporary non-patch token: remove it before any 2x2 merger.
            hidden = torch.cat((query.to(hidden.dtype), hidden), 0)
            joint_position = (torch.cat((torch.ones_like(position[0][:1]), position[0])),
                              torch.cat((torch.zeros_like(position[1][:1]), position[1])))
            captured = []
            hook = block.attn.qkv.register_forward_hook(lambda module, args, value: captured.append(value))
            try:
                hidden = block(hidden, cu_seqlens=torch.tensor([0, hidden.shape[0]], dtype=torch.int32),
                               position_embeddings=joint_position)[1:]
            finally:
                hook.remove()
            with torch.no_grad():
                from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision
                packed = captured[0].detach().reshape(-1, 3, block.attn.num_heads, block.attn.head_dim)
                query_states, key_states = packed[:, 0], packed[:, 1]
                rotated_q, rotated_k = apply_rotary_pos_emb_vision(
                    query_states, key_states, joint_position[0], joint_position[1])
                row = torch.einsum('hd,nhd->hn', rotated_q[0], rotated_k) * block.attn.scaling
                weights = row.softmax(-1, dtype=torch.float32).to(row.dtype)
                group_scores = weights[:, 1:].float().mean(0).reshape(groups, 4).mean(-1)
                if mode == 'joint_scored':
                    # Stable ties keep original group order; deployment layout is not adopted here.
                    ids = torch.argsort(group_scores, descending=True, stable=True)[:min(k, groups)].sort().values
        else:
            hidden = block(hidden, cu_seqlens=cu, position_embeddings=position)
        if index == 5:
            if active and mode == 'score_only':
                score = hidden.reshape(groups, 4, -1).mean(1).float() @ query.squeeze(0).float()
                cells = torch.tensor_split(torch.arange(groups), min(k, groups))
                ids = torch.stack([cell[score[cell].detach().argmax()] for cell in cells]).sort().values
            full_tap = visual.deepstack_merger_list[0](hidden)
            taps.append(full_tap[ids])
            patch_ids = (ids[:, None] * 4 + torch.arange(4)[None, :]).flatten()
            hidden = hidden[patch_ids]
            position = tuple(value[patch_ids] for value in position)
            cu = torch.tensor([0, hidden.shape[0]], dtype=torch.int32)
        elif index in (11, 17):
            taps.append(visual.deepstack_merger_list[(11, 17).index(index) + 1](hidden))
    return {'image_embeds': visual.merger(hidden), 'deepstack': taps, 'ids': ids,
            'patch_ids': patch_ids, 'position': position, 'original_position': original_position,
            'bypass': bypass, 'query_active': active, 'group_scores': group_scores}


def output_logits(model, vision):
    visual = vision['image_embeds']
    text = model.get_input_embeddings()(torch.tensor([21, 22, 23, 24, 25]))
    embeds = torch.cat((visual, text), 0).unsqueeze(0)
    visual_mask = torch.zeros(1, embeds.shape[1], dtype=torch.bool)
    visual_mask[:, :len(visual)] = True
    result = model.model.language_model(inputs_embeds=embeds, use_cache=False,
        attention_mask=torch.ones(1, embeds.shape[1], dtype=torch.long),
        visual_pos_masks=visual_mask, deepstack_visual_embeds=vision['deepstack'])
    return model.lm_head(result.last_hidden_state[:, -2:, :])


def synthetic_loss(student_logits, teacher_logits):
    distill = F.kl_div(F.log_softmax(student_logits, -1), F.softmax(teacher_logits.detach(), -1),
                      reduction='sum') / student_logits.shape[-2]
    ce = F.cross_entropy(student_logits.reshape(-1, student_logits.shape[-1]), torch.tensor([31, 32]))
    return ce + distill
