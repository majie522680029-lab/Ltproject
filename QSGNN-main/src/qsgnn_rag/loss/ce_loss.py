import torch
import torch.nn as nn
import torch.nn.functional as F

class CELoss(nn.Module):
    def __init__(self):
        super(CELoss, self).__init__()
        self.loss_fn = nn.CrossEntropy(reduction="mean")

    def forward(self, query_embeds, candidate_mebeds, pos_candidate_idx):
        query_embeds = nn.functional.normalize(query_embeds, dim=-1)
        candidate_embeds = nn.functional.normalize(candidate_mebeds, dim=-1)

        logits = torch.mm(query_embeds, candidate_embeds.T)
        loss = self.loss_fn(logits, pos_candidate_idx)
        return loss

class PretrainCrossEntropyLoss(nn.Module):
    def __init__(self, similarity='cosine', temperature=1.0):
        super(PretrainCrossEntropyLoss, self).__init__()
        if similarity not in ['cosine', 'dot']:
            raise ValueError("similarity must be either 'cosine' or 'dot'")
        self.similarity = similarity
        self.temperature = temperature

    def forward(self, query_embedding, candidates_embeddings, label):

        batch_size, num_candidates, embedding_dim = candidates_embeddings.size()
        
        if self.similarity == 'cosine':

            query_norm = query_embedding.norm(p=2, dim=1, keepdim=True)  # (batch_size, 1)
            candidates_norm = candidates_embeddings.norm(p=2, dim=2, keepdim=False)  # (batch_size, num_candidates)

            dot_product = torch.bmm(candidates_embeddings, query_embedding.unsqueeze(2)).squeeze(2)  # (batch_size, num_candidates)
            cosine_sim = dot_product / (candidates_norm * query_norm.squeeze(1) + 1e-8)  # (batch_size, num_candidates)
            logits = cosine_sim / self.temperature
        elif self.similarity == 'dot':
            logits = torch.bmm(candidates_embeddings, query_embedding.unsqueeze(2)).squeeze(2) / self.temperature  # (batch_size, num_candidates)
        
        loss = F.cross_entropy(logits, label)
        
        return loss