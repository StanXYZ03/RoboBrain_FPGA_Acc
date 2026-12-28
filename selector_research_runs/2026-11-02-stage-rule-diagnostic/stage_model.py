"""Late deletion of a complete vision cache; no scoring or training."""
import torch
from torch.nn import functional as F
import stage_contract as C


def compact(cache, ids, device):
    g = cache['G']
    C.require(ids == sorted(set(ids)) and len(ids) in (96, g)
              and all(type(i) is int and 0 <= i < g for i in ids), 'Sorted original IDs')
    C.require(torch.equal(cache['hard_ids'], torch.arange(g))
              and torch.equal(cache['patch_index'], torch.arange(g * 4)), 'Unpruned complete vision cache')
    selected = torch.tensor(ids)
    patches = (selected[:, None] * 4 + torch.arange(4)).flatten()
    return dict(G=g, hard_ids=selected.to(device), patch_index=patches.to(device),
        image_embeds=cache['image_embeds'][selected].to(device),
        deepstack_embeds=[x[selected].to(device) for x in cache['deepstack']],
        patch_features=cache['patch_features'][patches].to(device),
        position_cos=cache['position_cos'][patches].to(device),
        position_sin=cache['position_sin'][patches].to(device))


def language_forward(model, batch, labels, output, *, pipeline, require_causal_mask, stage, timed):
    C.require(not torch.is_grad_enabled() and not model.training
              and not any(p.requires_grad for p in model.parameters()), 'Frozen no_grad model')
    prepared, target_labels, proof = pipeline.prepare_pruned(model, batch, output, labels)
    slots = torch.where(batch.input_ids[0] == model.config.image_token_id)[0]
    keep = torch.ones(batch.input_ids.shape[1], device=batch.input_ids.device, dtype=torch.bool)
    keep[slots] = False
    keep[slots[output['hard_ids']]] = True
    language = model.model.language_model
    with stage('language'), timed('language'), require_causal_mask(language):
        hidden = language(inputs_embeds=prepared.inputs_embeds, attention_mask=prepared.attention_mask,
            position_ids=prepared.position_ids, use_cache=False, visual_pos_masks=prepared.visual_pos_masks,
            deepstack_visual_embeds=prepared.deepstack_visual_embeds).last_hidden_state
    with timed('projection_ce'):
        positions = torch.where(target_labels[0, 1:] != -100)[0]
        targets = target_labels[0, 1:][positions]
        logits = model.lm_head(hidden[0, positions]).float()
        ce = F.cross_entropy(logits, targets, reduction='none')
    return dict(vision=output, prepared=prepared, selected=output['hard_ids'], hidden=hidden,
                language_keep=keep, targets=targets, logits=logits, ce=ce, proof=proof)
