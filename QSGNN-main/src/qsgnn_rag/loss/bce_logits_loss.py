import torch
import torch.nn as nn

class BCELogitsLoss(nn.Module):
    def __init__(self, temperature=0.5):
        super(BCELogitsLoss, self).__init__()
        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, query_embeds, candidate_mebeds, pos_candidate_idx):
        query_embeds = nn.functional.normalize(query_embeds, dim=-1)
        candidate_embeds = nn.functional.normalize(candidate_mebeds, dim=-1)
        
        scores = torch.mm(query_embeds, candidate_embeds.T)

        num_candidates = candidate_embeds.size(0)
        batch_size = query_embeds.size(0)

        labels_one_hot = torch.zeros(batch_size, num_candidates).to(scores.device)
        for i in range(batch_size):
            labels_one_hot[i, pos_candidate_idx[i]] = 1

        loss = self.loss_fn(scores, labels_one_hot)
        return loss