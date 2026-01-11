import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.utils import softmax

class InterLevelMessagePassing(nn.Module):
    def __init__(self, h_dim, init_manner="xavier"):
        super(InterLevelMessagePassing, self).__init__()
        self.h_dim = h_dim
        self.init_manner = init_manner

        self.gamma_q = nn.Linear(h_dim, h_dim)
        self.gamma_k = nn.Linear(2*h_dim, h_dim)
        self.gamma_v = nn.Linear(h_dim, h_dim)

        self.src_w = nn.Linear(h_dim, h_dim)
        self.tgt_w = nn.Linear(h_dim, h_dim)
    
        self.reset_parameters()

    def reset_parameters(self):
        if self.init_manner == "xavier":
            nn.init.xavier_uniform_(self.gamma_q.weight)
            nn.init.constant_(self.gamma_q.bias, 0)
            
            nn.init.xavier_uniform_(self.gamma_k.weight)
            nn.init.constant_(self.gamma_k.bias, 0)

            nn.init.xavier_uniform_(self.gamma_v.weight)
            nn.init.constant_(self.gamma_v.bias, 0)

            nn.init.xavier_uniform_(self.src_w.weight)
            nn.init.constant_(self.src_w.bias, 0)

            nn.init.xavier_uniform_(self.tgt_w.weight)
            nn.init.constant_(self.tgt_w.bias, 0)

        elif self.init_manner == "kaiming":
            nn.init.kaiming_normal_(self.gamma_q.weight)
            nn.init.constant_(self.gamma_q.bias, 0)
            
            nn.init.kaiming_normal_(self.gamma_k.weight)
            nn.init.constant_(self.gamma_k.bias, 0)

            nn.init.kaiming_normal_(self.gamma_v.weight)
            nn.init.constant_(self.gamma_v.bias, 0)

            nn.init.kaiming_normal_(self.src_w.weight)
            nn.init.constant_(self.src_w.bias, 0)

            nn.init.kaiming_normal_(self.tgt_w.weight)
            nn.init.constant_(self.tgt_w.bias, 0)

        elif self.init_manner == "random":
            self.gamma_q.weight.data = torch.randn_like(self.gamma_q.weight)
            self.gamma_k.weight.data = torch.randn_like(self.gamma_k.weight)
            self.gamma_v.weight.data = torch.randn_like(self.gamma_v.weight)
            self.src_w.weight.data = torch.randn_like(self.src_w.weight)
            self.tgt_w.weight.data = torch.randn_like(self.tgt_w.weight)

        else:
            pass

    def forward(self, src_embeddings, tgt_embeddings, edge_index, query_embeddings):
        src_ch = self.src_w(src_embeddings)
        tgt_ch = self.tgt_w(tgt_embeddings)
        query_ch = self.gamma_q(query_embeddings)

        src, tgt = edge_index

        edge_src_ch = torch.index_select(src_ch, 0, src)  # [num_edges, output_dim]
        edge_tgt_ch = torch.index_select(tgt_ch, 0, tgt)  # [num_edges, output_dim]

        key_ch = self.gamma_k(torch.cat([edge_src_ch, edge_tgt_ch], dim=1))


        key_ch_normalized = F.normalize(key_ch, dim=-1)
        query_ch_normalized = F.normalize(query_ch, dim=-1)
        edge_src_ch_normalized = F.normalize(edge_src_ch, dim=-1)
        edge_tgt_ch_normalized = F.normalize(edge_tgt_ch, dim=-1)

        edge_score_1 = (key_ch_normalized * query_ch_normalized).sum(dim=1)  # [num_edges]
        edge_score_2 = (edge_src_ch_normalized * query_ch_normalized).sum(dim=1)  # [num_edges]
        edge_score_3 = (edge_tgt_ch_normalized * query_ch_normalized).sum(dim=1)  # [num_edges]
        edge_score_4 = (edge_src_ch_normalized * edge_tgt_ch_normalized).sum(dim=1)  # [num_edges]
        
        # edge_score = edge_score_1 + edge_score_2 + edge_score_3 + edge_score_4
        edge_score = edge_score_1

        edge_score_softmax = softmax(edge_score, src, dim=0)  # [num_edges]

        edge_score_softmax_unsqz = torch.unsqueeze(edge_score_softmax, dim=1)
        attned_edge_src_ch = edge_score_softmax_unsqz * edge_src_ch

        tgt_unsqz = torch.unsqueeze(tgt, dim=1)
        expaned_tgt_unsqz = tgt_unsqz.expand(-1, self.h_dim)

        updated_tgt_ch = torch.zeros_like(tgt_ch)  # [num_nodes, output_dim]
        updated_tgt_ch.scatter_add_(0, expaned_tgt_unsqz, attned_edge_src_ch)  # [num_nodes, output_dim]

        updated_tgt_h = self.gamma_v(updated_tgt_ch)

        updated_tgt_embeddings = F.normalize(updated_tgt_h, dim=-1)

        # updated_tgt_embeddings = updated_tgt_h

        return updated_tgt_embeddings

class IntraLevelMessagePassing(nn.Module):
    def __init__(self, h_dim, init_manner="xavier"):
        super(IntraLevelMessagePassing, self).__init__()
        self.h_dim = h_dim
        self.init_manner = init_manner

        self.beta_q = nn.Linear(h_dim, h_dim)
        self.beta_k = nn.Linear(2 * h_dim, h_dim)
        self.beta_v = nn.Linear(h_dim, h_dim)
    
        self.reset_parameters()

    def reset_parameters(self):
        if self.init_manner == "xavier":
            nn.init.xavier_uniform_(self.beta_q.weight)
            nn.init.constant_(self.beta_q.bias, 0)
            
            nn.init.xavier_uniform_(self.beta_k.weight)
            nn.init.constant_(self.beta_k.bias, 0)

            nn.init.xavier_uniform_(self.beta_v.weight)
            nn.init.constant_(self.beta_v.bias, 0)

        elif self.init_manner == "kaiming":
            nn.init.kaiming_normal_(self.beta_q.weight)
            nn.init.constant_(self.beta_q.bias, 0)
            
            nn.init.kaiming_normal_(self.beta_k.weight)
            nn.init.constant_(self.beta_k.bias, 0)

            nn.init.kaiming_normal_(self.beta_v.weight)
            nn.init.constant_(self.beta_v.bias, 0)

        elif self.init_manner == "random":
            self.beta_q.weight.data = torch.randn_like(self.beta_q.weight)
            self.beta_k.weight.data = torch.randn_like(self.beta_k.weight)
            self.beta_v.weight.data = torch.randn_like(self.beta_v.weight)

        else:
            pass

    def forward(self, src_embeddings, tgt_embeddings, edge_index, query_embeddings):
        query_ch = self.beta_q(query_embeddings)

        src, tgt = edge_index
        edge_src_h = torch.index_select(src_embeddings, 0, src)
        edge_tgt_h = torch.index_select(tgt_embeddings, 0, tgt)

        key_ch = self.beta_k(torch.cat([edge_src_h, edge_tgt_h], dim=1))


        key_ch_normalized = F.normalize(key_ch, dim=-1)
        query_ch_normalized = F.normalize(query_ch, dim=-1)
        edge_src_h_normalized = F.normalize(edge_src_h, dim=-1)
        edge_tgt_h_normalized = F.normalize(edge_tgt_h, dim=-1)

        edge_score_1 = (key_ch_normalized * query_ch_normalized).sum(dim=1)  # [num_edges]
        edge_score_2 = (edge_src_h_normalized * query_ch_normalized).sum(dim=1)  # [num_edges]
        edge_score_3 = (edge_tgt_h_normalized * query_ch_normalized).sum(dim=1)  # [num_edges]
        edge_score_4 = (edge_src_h_normalized * edge_tgt_h_normalized).sum(dim=1)  # [num_edges]
        
        # edge_score = edge_score_1 + edge_score_2 + edge_score_3 + edge_score_4
        edge_score = edge_score_1 + edge_score_4

        edge_score_softmax = softmax(edge_score, src, dim=0)  # [num_edges]

        edge_score_softmax_unsqz = torch.unsqueeze(edge_score_softmax, dim=1)
        attned_edge_src_h = edge_score_softmax_unsqz * edge_src_h

        tgt_unsqz = torch.unsqueeze(tgt, dim=1)
        expaned_tgt_unsqz = tgt_unsqz.expand(-1, self.h_dim)

        updated_tgt_ch = torch.zeros_like(tgt_embeddings)  # [num_nodes, output_dim]
        updated_tgt_ch.scatter_add_(0, expaned_tgt_unsqz, attned_edge_src_h)  # [num_nodes, output_dim]

        # updated_tgt_h = self.common_to_tgt(updated_tgt_ch)
        updated_tgt_h = updated_tgt_ch


        updated_tgt_embeddings = F.normalize(updated_tgt_h, dim=-1)
        # updated_tgt_embeddings = updated_tgt_ch

        return updated_tgt_embeddings

class QSGNNLayer(nn.Module):
    def __init__(self, h_dim, init_manner="xavier"):
        super(QSGNNLayer, self).__init__()
        self.h_dim = h_dim

        self.e2e_conv = IntraLevelMessagePassing(h_dim=h_dim, init_manner=init_manner)
        self.c2c_conv = IntraLevelMessagePassing(h_dim=h_dim, init_manner=init_manner)

        self.e2c_conv = InterLevelMessagePassing(h_dim=h_dim, init_manner=init_manner)
        self.e2p_conv = InterLevelMessagePassing(h_dim=h_dim, init_manner=init_manner)
        self.c2p_conv = InterLevelMessagePassing(h_dim=h_dim, init_manner=init_manner)

        self.entity_mlp = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim)
        )

        self.sentence_mlp = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim)
        )

        self.passage_mlp = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim)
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
        self.initialize_mlp(self.entity_mlp, self.init_manner)
        self.initialize_mlp(self.sentence_mlp, self.init_manner)
        self.initialize_mlp(self.passage_mlp, self.init_manner)

    def forward(self, entity_node_embeddings, sentence_node_embeddings, passage_node_embeddings, e2e_edge_index, c2c_edge_index, p2e_edge_index, c2e_edge_index, e2c_edge_index, p2c_edge_index, e2p_edge_index, c2p_edge_index, query_embeddings=None):
        entity_embed = entity_node_embeddings
        sentence_embed = sentence_node_embeddings
        passage_embed = passage_node_embeddings
        query_embed = query_embeddings

        # intra-level message passing
        updated_e2e_embeddings = self.e2e_conv(entity_embed, entity_embed, e2e_edge_index, query_embed)
        updated_c2c_embeddings = self.c2c_conv(sentence_embed, sentence_embed, c2c_edge_index, query_embed)

        entity_embed = F.normalize(entity_embed + updated_e2e_embeddings, dim=-1)
        sentence_embed = F.normalize(sentence_embed + updated_c2c_embeddings, dim=-1)

        # inter-level message passing
        updated_e2c_embeddings = self.e2c_conv(entity_embed, sentence_embed, e2c_edge_index, query_embed)
        updated_e2p_embeddings = self.e2p_conv(entity_embed, passage_embed, e2p_edge_index, query_embed)
        updated_c2p_embeddings = self.c2p_conv(sentence_embed, passage_embed, c2p_edge_index, query_embed)

        updated_sentence_embeddings = F.normalize(sentence_embed + updated_e2c_embeddings, dim=-1)
        updated_passage_embeddings = F.normalize(passage_embed + updated_e2p_embeddings + updated_c2p_embeddings, dim=-1)

        return entity_embed, updated_sentence_embeddings, updated_passage_embeddings