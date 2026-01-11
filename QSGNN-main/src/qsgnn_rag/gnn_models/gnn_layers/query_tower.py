import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import os
import math

class QueryTower(nn.Module):
    def __init__(self, embed_dim, num_heads=8, init_manner="xavier", dropout=0.1):
        super(QueryTower, self).__init__()
        self.entity_q_p = nn.Linear(embed_dim, embed_dim)
        self.entity_k_p = nn.Linear(embed_dim, embed_dim)
        self.entity_v_p = nn.Linear(embed_dim, embed_dim)

        self.passage_q_p = nn.Linear(embed_dim, embed_dim)
        self.passage_k_p = nn.Linear(embed_dim, embed_dim)
        self.passage_v_p = nn.Linear(embed_dim, embed_dim)

        self.entity_to_query_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
        self.passage_to_query_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)

        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim,embed_dim),
        )

        self.init_manner = init_manner
        self.reset_parameters()
    
    def initialize_mlp(self, model, init_manner='xavier', activation='relu', bias_const=0.0):
        for idx, layer in enumerate(model):
            if isinstance(layer, nn.Linear):
                if init_manner == 'xavier':
                    nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain(activation))
                elif init_manner == 'kaiming':
                    nn.init.kaiming_uniform_(layer.weight, nonlinearity=activation)
                elif init_manner == 'random':
                    layer.weight.data = torch.randn_like(layer.weight)
                else:
                    pass
                
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, bias_const)
            
        return

    def reset_parameters(self):
        self.initialize_mlp(self.mlp, self.init_manner)

    def forward(self, query, entity, passage):
        query = F.normalize(query, dim=-1)
        entity = F.normalize(entity, dim=-1)
        passage = F.normalize(passage, dim=-1)

        if entity is not None:
            entity_q_embed, entity_k_embed, entity_v_embed = self.entity_q_p(query), self.entity_k_p(entity), self.entity_v_p(entity)
            entity_q_embed = F.normalize(entity_q_embed, dim=-1)
            entity_k_embed = F.normalize(entity_k_embed, dim=-1)
            entity_aggr, _ = self.entity_to_query_attn(query = entity_q_embed, key = entity_k_embed, value = entity_v_embed)
        
        if passage is not None:
            passage_q_embed, passage_k_embed, passage_v_embed = self.passage_q_p(query), self.passage_k_p(passage), self.passage_v_p(passage)
            passage_q_embed = F.normalize(passage_q_embed, dim=-1)
            passage_k_embed = F.normalize(passage_k_embed, dim=-1)
            passage_aggr, _ = self.passage_to_query_attn(query = passage_q_embed, key = passage_k_embed, value = passage_v_embed)

        query_embed = query

        if entity is not None:
            query_embed = query_embed + self.dropout1(entity_aggr)

        if passage is not None:
            query_embed = query_embed + self.dropout2(passage_aggr)

        if entity is not None or passage is not None:
            query_embed = self.mlp(query_embed)
            query_embed = self.dropout3(query_embed)

            # return query + query_embed
            return query_embed
        else:

            return query 

