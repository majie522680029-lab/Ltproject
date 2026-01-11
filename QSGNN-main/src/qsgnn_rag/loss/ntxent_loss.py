import torch
import torch.nn as nn

class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.5):
        super(NTXentLoss, self).__init__()
        self.temperature = temperature

    def forward(self, embed, pos_embeds, neg_embeds, mask=None):

        embed = nn.functional.normalize(embed, dim=-1)  # [bs, emb_dim]
        pos_embeds = nn.functional.normalize(pos_embeds, dim=-1)  # [bs, pos_num, emb_dim]
        neg_embeds = nn.functional.normalize(neg_embeds, dim=-1)  # [bs, neg_num, emb_dim]

        s_pos = torch.einsum('bd,bpd->bp', embed, pos_embeds)
        s_neg = torch.einsum('bd,bnd->bn', embed, neg_embeds)

        s_pos /= self.temperature
        s_neg /= self.temperature

        pos_exp = torch.exp(s_pos)  # [bs, pos_num]
        neg_exp = torch.exp(s_neg)  # [bs, neg_num]

        if mask is None:
            pos_sum = pos_exp.sum(dim=1)
        else:
            pos_sum = pos_exp.masked_fill_(mask.bool(), 0.0)
            pos_sum.sum(dim=1)
            
        neg_sum = neg_exp.sum(dim=1)

        denominator = pos_sum + neg_sum  # [bs]
        loss = -torch.log(pos_sum / denominator).mean()
        return loss