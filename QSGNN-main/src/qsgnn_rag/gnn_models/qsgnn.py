import torch
import torch.nn as nn
import torch.nn.functional as F
from .gnn_layers.qsgnn_layer import QSGNNLayer

from copy import deepcopy

class QSGNN(torch.nn.Module):
    def __init__(self, in_channels, out_channels, hidden_dim=128, init_manner="xavier", num_heads=1, dropout=0.1):
        super(QSGNN, self).__init__()

        self.query_info_encoder = nn.Linear(in_channels, hidden_dim)
        self.entity_info_encoder = nn.Linear(in_channels, hidden_dim)
        self.sentence_info_encoder = nn.Linear(in_channels, hidden_dim)
        self.passage_info_encoder = nn.Linear(in_channels, hidden_dim)

        self.qsgnn_conv1 = QSGNNLayer(h_dim=hidden_dim, init_manner=init_manner)
        self.qsgnn_conv2 = QSGNNLayer(h_dim=hidden_dim, init_manner=init_manner)

        self.entity_info_decoder = nn.Linear(hidden_dim, out_channels)
        self.sentence_info_decoder = nn.Linear(hidden_dim, out_channels)
        self.passage_info_decoder = nn.Linear(hidden_dim, out_channels)
        self.query_info_decoder = nn.Linear(hidden_dim, out_channels)

        self.init_manner = init_manner
        self.reset_parameters()
    
    def reset_parameters(self):
        if self.init_manner == "xavier":
            nn.init.xavier_uniform_(self.query_info_encoder.weight)
            nn.init.constant_(self.query_info_encoder.bias, 0)

            nn.init.xavier_uniform_(self.entity_info_encoder.weight)
            nn.init.constant_(self.entity_info_encoder.bias, 0)

            nn.init.xavier_uniform_(self.sentence_info_encoder.weight)
            nn.init.constant_(self.sentence_info_encoder.bias, 0)
            
            nn.init.xavier_uniform_(self.passage_info_encoder.weight)
            nn.init.constant_(self.passage_info_encoder.bias, 0)

            nn.init.xavier_uniform_(self.entity_info_decoder.weight)
            nn.init.constant_(self.entity_info_decoder.bias, 0)

            nn.init.xavier_uniform_(self.sentence_info_decoder.weight)
            nn.init.constant_(self.sentence_info_decoder.bias, 0)

            nn.init.xavier_uniform_(self.passage_info_decoder.weight)
            nn.init.constant_(self.passage_info_decoder.bias, 0)

            nn.init.xavier_uniform_(self.query_info_decoder.weight)
            nn.init.constant_(self.query_info_decoder.bias, 0)

        elif self.init_manner == "kaiming":
            nn.init.kaiming_normal_(self.query_info_encoder.weight)
            nn.init.constant_(self.query_info_encoder.bias, 0)

            nn.init.kaiming_normal_(self.entity_info_encoder.weight)
            nn.init.constant_(self.entity_info_encoder.bias, 0)

            nn.init.kaiming_normal_(self.sentence_info_encoder.weight)
            nn.init.constant_(self.sentence_info_encoder.bias, 0)

            nn.init.kaiming_normal_(self.passage_info_encoder.weight)
            nn.init.constant_(self.passage_info_encoder.bias, 0)

            nn.init.kaiming_normal_(self.entity_info_decoder.weight)
            nn.init.constant_(self.entity_info_decoder.bias, 0)

            nn.init.kaiming_normal_(self.sentence_info_decoder.weight)
            nn.init.constant_(self.sentence_info_decoder.bias, 0)

            nn.init.kaiming_normal_(self.passage_info_decoder.weight)
            nn.init.constant_(self.passage_info_decoder.bias, 0)

            nn.init.kaiming_normal_(self.query_info_decoder.weight)
            nn.init.constant_(self.query_info_decoder.bias, 0)
        elif self.init_manner == "random":
            self.query_info_encoder.weight.data = torch.randn_like(self.query_info_encoder.weight)
            self.entity_info_encoder.weight.data = torch.randn_like(self.entity_info_encoder.weight)
            self.sentence_info_encoder.weight.data = torch.randn_like(self.sentence_info_encoder.weight)
            self.passage_info_encoder.weight.data = torch.randn_like(self.passage_info_encoder.weight)

            self.query_info_decoder.weight.data = torch.randn_like(self.query_info_decoder.weight)
            self.entity_info_decoder.weight.data = torch.randn_like(self.entity_info_decoder.weight)
            self.sentence_info_decoder.weight.data = torch.randn_like(self.sentence_info_decoder.weight)
            self.passage_info_decoder.weight.data = torch.randn_like(self.passage_info_decoder.weight)
        else:
            pass
    
    def forward(self, x_dict, edge_index_dict, query_embeddings=None, seed_entities=None, seed_passages=None):
        entity_embeddings = x_dict["entity"]
        sentence_embeddings = x_dict["sentence"]
        passage_embeddings = x_dict["passage"]
        
        query_embeddings_norm = F.normalize(query_embeddings, dim=-1)
        entity_embeddings_norm = F.normalize(entity_embeddings, dim=-1)
        sentence_embeddings_norm = F.normalize(sentence_embeddings, dim=-1)
        passage_embeddings_norm = F.normalize(passage_embeddings, dim=-1)

        e2e_edge_index = edge_index_dict[('entity', 're', 'entity')]
        c2c_edge_index = edge_index_dict[('sentence', 're', 'sentence')]

        e2c_edge_index = edge_index_dict[('entity', 'in', 'sentence')]
        c2p_edge_index = edge_index_dict[('sentence', 'in', 'passage')]
        e2p_edge_index = edge_index_dict[('entity', 'in', 'passage')]

        # useluess
        c2e_edge_index = edge_index_dict[('sentence', 'hv', 'entity')]
        p2e_edge_index = edge_index_dict[('passage', 'tf', 'entity')]
        p2c_edge_index = edge_index_dict[('passage', 'hv', 'sentence')]
        

        # query_embed = self.query_info_encoder(query_embeddings)
        # entity_embed = self.entity_info_encoder(entity_embeddings)
        # sentence_embed = self.sentence_info_encoder(sentence_embeddings)
        # passage_embed = self.passage_info_encoder(passage_embeddings)

        query_embed = self.query_info_encoder(query_embeddings_norm)
        entity_embed = self.entity_info_encoder(entity_embeddings_norm)
        sentence_embed = self.sentence_info_encoder(sentence_embeddings_norm)
        passage_embed = self.passage_info_encoder(passage_embeddings_norm)
    
        entity_embed, sentence_embed, passage_embed = self.qsgnn_conv1(entity_node_embeddings=entity_embed, sentence_node_embeddings=sentence_embed, passage_node_embeddings=passage_embed, 
                                                 e2e_edge_index=e2e_edge_index, c2c_edge_index=c2c_edge_index, p2e_edge_index=p2e_edge_index, c2e_edge_index=c2e_edge_index, e2c_edge_index=e2c_edge_index, p2c_edge_index=p2c_edge_index, e2p_edge_index=e2p_edge_index, c2p_edge_index=c2p_edge_index,
                                                 query_embeddings=query_embed)

        entity_embed, sentence_embed, passage_embed = self.qsgnn_conv2(entity_node_embeddings=entity_embed, sentence_node_embeddings=sentence_embed, passage_node_embeddings=passage_embed, 
                                                 e2e_edge_index=e2e_edge_index, c2c_edge_index=c2c_edge_index, p2e_edge_index=p2e_edge_index, c2e_edge_index=c2e_edge_index, e2c_edge_index=e2c_edge_index, p2c_edge_index=p2c_edge_index, e2p_edge_index=e2p_edge_index, c2p_edge_index=c2p_edge_index,
                                                 query_embeddings=query_embed)

        query_embed = self.query_info_decoder(query_embed)
        entity_embed = self.entity_info_decoder(entity_embed)
        sentence_embed = self.sentence_info_decoder(sentence_embed)
        passage_embed = self.passage_info_decoder(passage_embed)

        return entity_embed, sentence_embed, passage_embed