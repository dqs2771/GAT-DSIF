import numpy as np
import pdb
import os

import torch
from torch import Tensor
import torch.nn as nn
from torch.nn import Parameter
import torch.nn.functional as F

from torch_sparse import SparseTensor, matmul

import torch_geometric
from torch_geometric.nn import GCN2Conv, GCNConv, GATConv, GATv2Conv, FAConv, TransformerConv
from torch_geometric.nn import aggr, inits
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import glorot, ones, zeros
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.typing import  OptTensor
from torch_scatter import scatter_add
from torch_geometric.utils import add_self_loops
from torch_geometric.nn import GENConv, DeepGCNLayer
from torch_geometric.nn.norm import LayerNorm

from layers import GATv2_Conv, FA_Conv, MixHopConv, AntiSymmetricConv, GATEdgeConv

from torch_geometric.utils import softmax


############### 12 different SOTA GNN Architectures for node-level prediction ##################


##### Attentive Deep Propagation GNN (AERO-GNN) #####
# class AERO_GNN_Model(MessagePassing):
#     def __init__(self, args, in_channels, hid_channels, out_channels):
#         super().__init__(node_dim=0)

#         self.args = args
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.heads = self.args.num_heads
#         self.hid_channels = hid_channels
#         self.hid_channels_ = self.heads * self.hid_channels
#         self.K = self.args.iterations

#         self.num_nodes = None  # Initialize to None

#         self.setup_layers()
#         self.reset_parameters()

#     def setup_layers(self):
#         self.dropout = nn.Dropout(self.args.dropout)
#         self.relu = nn.ReLU()
#         self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
#         self.elu = nn.ELU()
#         self.softplus = nn.Softplus()

#         self.dense_lins = nn.ModuleList()
#         self.atts = nn.ParameterList()
#         self.hop_atts = nn.ParameterList()
#         self.hop_biases = nn.ParameterList()
#         self.decay_weights = []

#          # Input linear layers using PyG's Linear with glorot initializer
#         self.dense_lins.append(Linear(self.in_channels, self.hid_channels_, bias=True, weight_initializer='glorot'))
#         for _ in range(self.args.num_layers - 1):
#             self.dense_lins.append(Linear(self.hid_channels_, self.hid_channels_, bias=True, weight_initializer='glorot'))
#         self.dense_lins.append(Linear(self.hid_channels_, self.out_channels, bias=True, weight_initializer='glorot'))
#         # Attention parameters
#         for k in range(self.K + 1):
#             self.atts.append(nn.Parameter(torch.Tensor(1, self.heads, self.hid_channels)))
#             self.hop_atts.append(nn.Parameter(torch.Tensor(1, self.heads, self.hid_channels * 2)))
#             self.hop_biases.append(nn.Parameter(torch.Tensor(1, self.heads)))
#             self.decay_weights.append(torch.log(torch.tensor((self.args.lambd / (k + 1)) + (1 + 1e-6))))
#         self.hop_atts[0] = nn.Parameter(torch.Tensor(1, self.heads, self.hid_channels))
#         self.atts = self.atts[1:]

#     def reset_parameters(self):
#         for lin in self.dense_lins:
#             lin.reset_parameters()  # Uses the weight_initializer specified during initialization
#         for att in self.atts:
#             glorot(att)
#         for att in self.hop_atts:
#             glorot(att)
#         for bias in self.hop_biases:
#             ones(bias)

#     def hid_feat_init(self, x):
#         x = self.dropout(x)
#         x = self.dense_lins[0](x)

#         for l in range(self.args.num_layers - 1):
#             x = self.elu(x)
#             #x = self.relu(x)
#             #x = self.leaky_relu(x)
#             x = self.dropout(x)
#             x = self.dense_lins[l + 1](x)

#         return x

#     def aero_propagate(self, h, edge_index, edge_attr):
#         self.k = 0
#         h = h.view(-1, self.heads, self.hid_channels)
#         g = self.hop_att_pred(h, z_scale=None)
#         z = h * g
#         z_scale = z * self.decay_weights[self.k]

#         #h_initial = h.clone()  # Save the initial h for residual connection

#         for k in range(self.K):
#             self.k = k + 1
#             h = self.propagate(edge_index, x=h, z_scale=z_scale, edge_attr=edge_attr)
#             g = self.hop_att_pred(h, z_scale)
#             z += h * g
#             z_scale = z * self.decay_weights[self.k]

#         # Add residual connection
#         #z += h_initial  # Residual connection    

#         return z

#     def node_classifier(self, z):
#         z = z.view(-1, self.heads * self.hid_channels)
#         z = self.elu(z)
#         if self.args.add_dropout:
#             z = self.dropout(z)
#         z = self.dense_lins[-1](z)
#         z = torch.sigmoid(z)
#         return z

#     def forward(self, x, edge_index, edge_attr):
#         self.num_nodes = x.size(0)

#         h0 = self.hid_feat_init(x)
#         z_k_max = self.aero_propagate(h0, edge_index, edge_attr)
#         z_star = self.node_classifier(z_k_max)

#         return z_star

#     def hop_att_pred(self, h, z_scale):
#         if z_scale is None:
#             x = h
#         else:
#             x = torch.cat((h, z_scale), dim=-1)

#         g = x.view(-1, self.heads, x.shape[-1])
#         g = self.elu(g)
#         #g = self.relu(g)
#         #g = self.leaky_relu(g)  
#         g = (self.hop_atts[self.k] * g).sum(dim=-1) + self.hop_biases[self.k]

#         return g.unsqueeze(-1)

#     def edge_att_pred(self, z_scale_i, z_scale_j, edge_attr, edge_index):
#         # Incorporate edge_attr into the attention mechanism
#         # Ensure edge_attr has the correct shape [num_edges, heads, edge_attr_dim]
#         edge_attr = edge_attr.unsqueeze(1)  # [num_edges, 1, edge_attr_dim]
#         edge_attr = edge_attr.repeat(1, self.heads, 1)  # Broadcast to match heads

#         # Combine node features and edge attributes
#         a_ij = z_scale_i + z_scale_j + edge_attr  # [num_edges, heads, hid_channels]
#         a_ij = self.elu(a_ij)
#         #a_ij = self.relu(a_ij)
#         #a_ij = self.leaky_relu(a_ij)    
#         a_ij = (self.atts[self.k - 1] * a_ij).sum(dim=-1)  # [num_edges, heads]
#         a_ij = self.softplus(a_ij) + 1e-6  # Ensure positivity

#         # Symmetric normalization
#         row, col = edge_index
#         deg = scatter_add(a_ij, col, dim=0, dim_size=self.num_nodes)
#         deg_inv_sqrt = deg.pow(-0.5)
#         deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
#         a_ij = deg_inv_sqrt[row] * a_ij * deg_inv_sqrt[col]

#         return a_ij

#     def message(self, x_j, z_scale_i, z_scale_j, edge_attr, edge_index):
#         a = self.edge_att_pred(z_scale_i, z_scale_j, edge_attr, edge_index)
#         return a.unsqueeze(-1) * x_j

#     def propagate(self, edge_index, x, z_scale, edge_attr):
#         row, col = edge_index
#         z_scale_i = z_scale[row]
#         z_scale_j = z_scale[col]
#         x_j = x[col]
#         out = self.message(x_j, z_scale_i, z_scale_j, edge_attr, edge_index)
#         out = scatter_add(out, row, dim=0, dim_size=self.num_nodes)
#         return out
    

class AERO_GNN_Model(MessagePassing):
    def __init__(self, args, in_channels, hid_channels, out_channels):
        super().__init__(node_dim=0) # nodes indexed along dimension 0

        self.args = args # the hyperparameters we use? 
        self.in_channels = in_channels # size of our input features (nodes/edges)
        self.out_channels = out_channels # output size
        self.heads = self.args.num_heads # number of attention heads similar to GAT
        self.hid_channels = hid_channels # total hidden dim = heads*hid_channels
        self.hid_channels_ = self.heads * self.hid_channels
        self.K = self.args.iterations # number of message-passing steps (propagation layers inside each block)

        self.edge_gate = nn.Parameter(torch.tensor(-1.0))

#         self.edge_proj = nn.Linear(self.args.edge_dim, c * self.hid_channels)

        self.num_nodes = None  # Initialize to None
    
        ####
        self.store_attention = False
        self.attention_data = []
        ####
        self.hop_attention_data = []
    
        self.edge_norm = nn.BatchNorm1d(self.args.edge_dim) # if args.normalize_edges else nn.Identity()
        # the above applies batch norm on edge features before projection
        
        self.edge_proj = nn.Sequential(
            nn.Linear(self.args.edge_dim,  self.heads * self.hid_channels),  # Direct projection
            nn.Dropout(self.args.dropout)  # Optional for regularization
            )
    
    
        self.force_head = nn.Sequential(
            nn.Linear(self.hid_channels*self.heads, self.hid_channels),
            nn.Tanh(),
            # nn.Sigmoid(),
            nn.Linear(self.hid_channels, 1)
            )
        
        self.deltaz_head = nn.Sequential(
            nn.Linear(self.hid_channels*self.heads, self.hid_channels),
            # nn.LeakyReLU(0.01),
            nn.Softsign(),
            nn.Linear(self.hid_channels, 1)
            )
        
        # our edges are being projected into the same space as our node features
        
        self.setup_layers()
        self.reset_parameters()

    def setup_layers(self):
        # here are setting up different non-linearities defined to be potentially used for the foward()
        self.dropout = nn.Dropout(self.args.dropout)
        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        self.elu = nn.ELU()
        self.tanh = nn.Tanh()
        self.softsign = nn.Softsign()
        self.sigmoid = nn.Sigmoid()
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax()

        self.dense_lins = nn.ModuleList() # projects input node features to hidden space...
        self.atts = nn.ParameterList() 
        self.hop_atts = nn.ParameterList()
        self.hop_biases = nn.ParameterList()
        self.decay_weights = []

        
        # Multi-Layer Perceptron (MLP) # Transforms node features layer by layer
        # ---------------------------------
         # Input linear layers using PyG's Linear with glorot initializer
        self.dense_lins.append(Linear(self.in_channels, self.hid_channels_, bias=True, weight_initializer='glorot')) # we encode our features to hidden channel size
        for _ in range(self.args.num_layers - 1):
            self.dense_lins.append(Linear(self.hid_channels_, self.hid_channels_, bias=True, weight_initializer='glorot')) # we keep the size the same here
        self.dense_lins.append(Linear(self.hid_channels_, self.out_channels, bias=True, weight_initializer='glorot')) # we encode our inputs in the same size as our outputs
        # ---------------------------------
        
        # AERO Unique section # multi-head attention params for each hop
        # ---------------------------------
        # Attention parameters
        for k in range(self.K + 1):
            self.atts.append(nn.Parameter(torch.Tensor(1, self.heads, self.hid_channels))) # attention weights for each head per iteration (k) i.e. hop
            self.hop_atts.append(nn.Parameter(torch.Tensor(1, self.heads, self.hid_channels * 2))) # extra attention parameters for "hop-aware" aggregation (combining neighbors across mulitple hops)
            self.hop_biases.append(nn.Parameter(torch.Tensor(1, self.heads))) # bias terms for each attention head
            self.decay_weights.append(torch.log(torch.tensor((self.args.lambd / (k + 1)) + (1 + 1e-6)))) #log-scaled weights that decay with hop distance (controlled by lambd)
            # basically farther hops = smaller influence (if we look to current node v, look to its neighbors (1 hop), if we look to the neightbors of the neighbors (2 hops)
            # this is how AERO balances local (nearby nodes) vs. global (distant nodes) info
            
        self.hop_atts[0] = nn.Parameter(torch.Tensor(1, self.heads, self.hid_channels))
        # before the self.hop_atts used the self.hid_channels*2, but this rewrites the oth index hop to be only self.hid_channels, the self node attention is handle seperately from hops > 0
        self.atts = self.atts[1:]
        # ---------------------------------
        
        
    # Resets all learnable parameters to good intial values 
    def reset_parameters(self):
        for lin in self.dense_lins:
            lin.reset_parameters()  # Uses the weight_initializer specified during initialization
        for att in self.atts:
            glorot(att)
        for att in self.hop_atts:
            glorot(att)
        for bias in self.hop_biases:
            ones(bias)

    # Converts raw node features 'x' -> hidden node embeddings
    def hid_feat_init(self, x):
        x = self.dropout(x)
        x = self.dense_lins[0](x)
        
        # converts raw node features x -> hidden node embeddings
        for l in range(self.args.num_layers - 1):
            x = self.elu(x) # original AERO uses elu
            #x = self.relu(x)
            #x = self.leaky_relu(x)
            x = self.dropout(x)
            x = self.dense_lins[l + 1](x)
        # this is the inital node representaion before message passing
        return x
    
    # Core message passing loop!
    def aero_propagate(self, h, edge_index, edge_attr):
        self.k = 0
        h = h.view(-1, self.heads, self.hid_channels)
        g = self.hop_att_pred(h, z_scale=None) # computes attention scores for curernt hop
        z = h * g # scaled contributions of farther hops
        z_scale = z * self.decay_weights[self.k] # accumulates the hop-wise updates (can optionally include residual connection to h_initial)

        h_initial = h.clone()  # Save the initial h for residual connection
        
        # K iterations, aggrgegates multi-hop neighbors
        for k in range(self.K):
            self.k = k + 1
            h = self.propagate(edge_index, x=h, z_scale=z_scale, edge_attr=edge_attr)
            g = self.hop_att_pred(h, z_scale)
            z += h * g
            z_scale = z * self.decay_weights[self.k]

        # Add residual connection
        z += h_initial  # Residual connection    

        return z
    
    # Converts final multi-head embeddings into node-level predictions
    def node_classifier(self, z):
        z = z.view(-1, self.heads * self.hid_channels) #reshape the array from (num_nodes, heads, hid_channels) to (num_nodes, heads*hid_channels)
        
#         z = self.tanh(z)
        
        if self.args.add_dropout:
            z = self.dropout(z)
#         z = self.dense_lins[-1](z) # dense_lins[-1] then maps to output dimension (1 node prediction).

        force_pred = self.force_head(z)  # linear layer for force
        deltaz_pred  = self.deltaz_head(z)
        
#         z = torch.sigmoid(z)
        force_pred = (force_pred)
        
        # The deltaz head already uses Softsign to preserve a signed, bounded output.
        deltaz_pred = (deltaz_pred)

    
        return force_pred, deltaz_pred
#         return z
    
    # Raw features -> hidden embeddings ->  multi-hop attention -> node predictions 
    # This is training and inference
    def forward(self, x, edge_index, edge_attr, return_attention=False):
        self.num_nodes = x.size(0)

        if self.store_attention:
            self.attention_data = []
            self.hop_attention_data = []

        h0 = self.hid_feat_init(x)
        z_k_max = self.aero_propagate(h0, edge_index, edge_attr)
        force_pred, deltaz_pred = self.node_classifier(z_k_max)

        if return_attention:
            return force_pred, deltaz_pred, self.attention_data, self.hop_attention_data
        return force_pred, deltaz_pred

    # z_scaled is not used!!
    # Hop-level attention mechanism (hop-wise filter that weighs neighborhoods differently)
    def hop_att_pred(self, h, z_scale):
        if z_scale is None:
            x = h
        else:
            x = torch.cat((h, z_scale), dim=-1)

        g = x.view(-1, self.heads, x.shape[-1]) # reshapes node features
        g = self.elu(g) # applies nonlinearity
        #g = self.relu(g)
        #g = self.leaky_relu(g)  
        g = (self.hop_atts[self.k] * g).sum(dim=-1) + self.hop_biases[self.k] # multiplies with learned attention weight and adds the bias accordingly
        
        # ---------------------------------------------------------
        # LOG NODE/HOP ATTENTION
        # ---------------------------------------------------------
        if self.store_attention:
            self.hop_attention_data.append({
                "hop": int(self.k),
                "g": g.detach().cpu()
            })
        return g.unsqueeze(-1) # returns per-head scalar scores for hops

    def edge_att_pred(self, z_scale_i, z_scale_j, edge_attr, edge_index):
        # Incorporate edge_attr into the attention mechanism
        # Ensure edge_attr has the correct shape [num_edges, heads, edge_attr_dim]
        edge_attr = self.edge_norm(edge_attr) # normalizes our edge features
#         print(edge_attr.shape)
        
        if self.heads == 1:
#             print("Number of heads", self.heads)
            edge_attr = self.edge_proj(edge_attr)  # Project to [num_edges, hid_channels]
            edge_attr = edge_attr.view(-1, self.heads, self.hid_channels)  # Align with multi-head
#             print(edge_attr.shape)
            
        if self.heads >= 2:
#             print("Number of heads", self.heads)
            edge_attr = self.edge_proj(edge_attr)           
            edge_attr = edge_attr.view(-1, self.heads, self.hid_channels)  # Align with multi-head
#             print(edge_attr.shape)
        
        
#         assert edge_attr.shape[1] == self.heads * self.hid_channels, "Projection output does not match expected shape"

        # Combines source node (i), target node (j), and edge attr = fused features
        #######
        edge_scale = torch.sigmoid(self.edge_gate)
        a_ij = z_scale_i + z_scale_j + edge_scale* edge_attr  # [num_edges, heads, hid_channels] fused features

        ########
        node_term = z_scale_i + z_scale_j
        edge_term = edge_attr*edge_scale
        
        if not hasattr(self, "_printed_stats"):
            self._printed_stats = True
        
            print("edge:", edge_term.abs().mean().item(), edge_term.std().item())
            print("node:", node_term.abs().mean().item(), node_term.std().item())
            print("ratio:", (edge_term.abs().mean() / node_term.abs().mean()).item())
        ########
        
#         a_ij = self.elu(a_ij) # non-linear activation
        #a_ij = self.relu(a_ij)
        # a_ij = self.leaky_relu(a_ij)    
        a_ij = (self.atts[self.k - 1] * a_ij).sum(dim=-1)  # [num_edges, heads] # projects with attention weights

        ##############
        node_score = (self.atts[self.k - 1] * node_term).sum(dim=-1)
        edge_score = (self.atts[self.k - 1] * edge_term).sum(dim=-1)

        # print("node_score:", node_score.abs().mean().item(), node_score.std().item())
        # print("edge_score:", edge_score.abs().mean().item(), edge_score.std().item())
        
        full_score = node_score + edge_score
        # print(
        #     "edge fraction:",
        #     edge_score.abs().mean().item() /
        #     full_score.abs().mean().item()
        # )
        
        # print(
        #     "node fraction:",
        #     node_score.abs().mean().item() /
        #     full_score.abs().mean().item()
        # )

        # print(
        #     "var ratio:",
        #     edge_score.var().item() /
        #     node_score.var().item()
        # )

        # print("edge_scale:", edge_scale.item())
        # print("edge_scale:", torch.sigmoid(self.edge_gate).item())
        # ##############

        
        a_ij = self.softplus(a_ij) + 1e-6 # OG
        # a_ij = self.leaky_relu(a_ij)

        # below same as GCN apparently
        row, col = edge_index
        deg = scatter_add(a_ij, col, dim=0, dim_size=self.num_nodes)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        a_ij = deg_inv_sqrt[row] * a_ij * deg_inv_sqrt[col]

        
        # a_ij = softmax(a_ij, row)

        if self.store_attention:
            self.attention_data.append({
                'hop': int(self.k),
                'edge_index': edge_index.detach().cpu(),
                'alpha': a_ij.detach().cpu()
            })

        return a_ij

    # Weighted message from neighbor j to node i
    def message(self, x_j, z_scale_i, z_scale_j, edge_attr, edge_index):
        a = self.edge_att_pred(z_scale_i, z_scale_j, edge_attr, edge_index)
        return a.unsqueeze(-1) * x_j # computes attention weight (a) and mulitplies it to weighted message from node j to node i 

    def propagate(self, edge_index, x, z_scale, edge_attr):
        row, col = edge_index
        z_scale_i = z_scale[row]
        z_scale_j = z_scale[col]
        x_j = x[col]
        out = self.message(x_j, z_scale_i, z_scale_j, edge_attr, edge_index) # gets messages
        out = scatter_add(out, row, dim=0, dim_size=self.num_nodes) # aggregates messages with scatter_add (sum over messages)
        return out
    
    def enable_attention_logging(self, enabled=True):
        self.store_attention = enabled
        if not enabled:
            self.attention_data = []

    def get_attention_data(self):
        return self.attention_data
    
    def aggregate_attention_to_nodes(self, attention_data=None, reduce_heads='mean', reduce_hops='mean', head_idx=0, hop_idx=0):
        if attention_data is None:
            attention_data = self.attention_data

        if len(attention_data) == 0:
            return None

        device = attention_data[0]['alpha'].device
        node_scores_per_hop = []

        for item in attention_data:
            edge_index = item['edge_index']
            alpha = item['alpha']  # [num_edges, heads]

            if reduce_heads == 'mean':
                alpha_edge = alpha.mean(dim=1)
            elif reduce_heads == 'max':
                alpha_edge = alpha.max(dim=1).values
            elif reduce_heads == 'head':
                alpha_edge = alpha[:, head_idx]
            else:
                raise ValueError("reduce_heads must be 'mean' or 'max'")

            row, col = edge_index

            node_scores = torch.full(
                (self.num_nodes,),
                -float("inf"),
                device=device
            )

            node_scores.scatter_reduce_(
                0,
                row,
                alpha_edge,
                reduce="amax",
                include_self=True
            )

            node_scores[
                torch.isinf(node_scores)
            ] = 0.0

            node_scores_per_hop.append(
                node_scores
            )

        node_scores_per_hop = torch.stack(node_scores_per_hop, dim=0)

        if reduce_hops == 'mean':
            node_scores = node_scores_per_hop.mean(dim=0)
        elif reduce_hops == 'sum':
            node_scores = node_scores_per_hop.sum(dim=0)
        elif reduce_hops == 'last':
            node_scores = node_scores_per_hop[-1]
        elif reduce_hops == 'hop':
            node_scores = node_scores_per_hop[hop_idx]
        else:
            raise ValueError("reduce_hops must be 'mean', 'sum', or 'last'")

        node_scores = node_scores / (node_scores.max() + 1e-12)
        return node_scores

    
#     How this differs from vanilla GAT

# Hop attention (hop_att_pred) → adds hierarchical hop-level weighting.

# Edge features in attention (edge_att_pred) → GAT ignores edge_attr.

# Softplus constraint → keeps attention positive (avoid instability).

# Symmetric normalization → makes it more GCN-like, avoids exploding weights.
    

##### Graph Attention version 2 #####

class GAT_v2_Model(nn.Module):
    def __init__(self, args, in_channels, hid_channels, out_channels):
        super(GAT_v2_Model, self).__init__()
        self.args = args

        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels

        self.num_heads = self.args.num_heads
        self.edge_dim = self.args.edge_dim  # Dimension of edge attributes

        self.setup_layers()
        self.reset_parameters()

    def setup_layers(self):
        self.convs = nn.ModuleList()

        # First layer
        self.convs.append(
            GATEdgeConv(
                in_channels=self.in_channels,
                out_channels=self.hid_channels * self.num_heads,
                heads=self.num_heads,
                concat=True,
                negative_slope=0.2,
                dropout=self.args.dropout,
                edge_dim=self.edge_dim,
                bias=True,
                add_self_loops=True,
            )
        )

        # Hidden layers
        for _ in range(1, self.args.num_layers - 1):
            self.convs.append(
                GATEdgeConv(
                    in_channels=self.hid_channels * self.num_heads,
                    out_channels=self.hid_channels * self.num_heads,
                    heads=self.num_heads,
                    concat=True,
                    negative_slope=0.2,
                    dropout=self.args.dropout,
                    edge_dim=self.edge_dim,
                    bias=True,
                    add_self_loops=True,
                )
            )

        # Output layer
        self.convs.append(
            GATEdgeConv(
                in_channels=self.hid_channels * self.num_heads,
                out_channels=self.out_channels,
                heads=1,
                concat=False,
                negative_slope=0.2,
                dropout=self.args.dropout,
                edge_dim=self.edge_dim,
                bias=True,
                add_self_loops=True,
            )
        )

        self.dropout = nn.Dropout(self.args.dropout)
        self.activation = nn.ELU()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, edge_index, edge_attr):
        x = self.dropout(x)
        for conv in self.convs[:-1]:
            x = conv(x, edge_index, edge_attr)
            x = self.activation(x)
            x = self.dropout(x)
        x = self.convs[-1](x, edge_index, edge_attr)
        x = torch.sigmoid(x)  # Add sigmoid activation
        return x
        


##### Graph Attention version 2 with residual connection #####
'''
In this model, the residual connection used the linearly transformed input from the first layer (x0).
'''

class GAT_v2_Res_Model(nn.Module):
    def __init__(self, args, in_channels, hid_channels, out_channels):
        super(GAT_v2_Res_Model, self).__init__()
        self.args = args

        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels

        self.num_heads = self.args.num_heads
        self.alpha = self.args.alpha  # Residual connection coefficient
        self.edge_dim = self.args.edge_dim  # Dimension of edge attributes

        self.setup_layers()
        self.reset_parameters()

    def setup_layers(self):
        self.convs = nn.ModuleList()

        # First layer
        self.convs.append(
            GATEdgeConv(
                in_channels=self.in_channels,
                out_channels=self.hid_channels,
                heads=self.num_heads,
                concat=True,
                negative_slope=0.2,
                dropout=0,
                edge_dim=self.edge_dim,
                bias=True,
                add_self_loops=True,
            )
        )

        # Hidden layers
        for _ in range(1, self.args.num_layers - 1):
            self.convs.append(
                GATEdgeConv(
                    in_channels=self.hid_channels * self.num_heads,
                    out_channels=self.hid_channels,
                    heads=self.num_heads,
                    concat=True,
                    negative_slope=0.2,
                    dropout=0,
                    edge_dim=self.edge_dim,
                    bias=True,
                    add_self_loops=True,
                )
            )

        # Output layer
        self.convs.append(
            GATEdgeConv(
                in_channels=self.hid_channels * self.num_heads,
                out_channels=self.out_channels,
                heads=1,
                concat=False,
                negative_slope=0.2,
                dropout=0,
                edge_dim=self.edge_dim,
                bias=True,
                add_self_loops=True,
            )
        )

        self.dropout = nn.Dropout(self.args.dropout)
        self.activation = nn.ELU()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, edge_index, edge_attr):
        x = self.dropout(x)
        for i, conv in enumerate(self.convs[:-1]):
            # Apply the convolution and get x_lin (linearly transformed input)
            x_out = conv(x, edge_index, edge_attr)
            x_lin = conv.lin(x).view(-1, self.hid_channels * self.num_heads)

            if i == 0:
                x0 = x_lin  # Save x0 for residual connections

            # Residual connection using x0
            x = x_out * (1 - self.alpha) + x0 * self.alpha
            x = self.activation(x)
            x = self.dropout(x)

        # Final layer without residual connection
        x = self.convs[-1](x, edge_index, edge_attr)
        x = torch.sigmoid(x)  # Add sigmoid activation
        return x



##### Graph Attention version 2 with alternative residual connection #####
'''
In this alternative model, the residual connection is between the input and output of each layer.

Flexibility:

This approach allows each layer to retain some of its input features, potentially improving the flow of information through the network.

Implementation Simplicity:

No need to keep track of x0 or linearly transformed inputs across layers.
Residual connections are localized within each layer, making the model easier to understand and modify.
'''

class GAT_v2_Res_Model_Alt(nn.Module):
    def __init__(self, args, in_channels, hid_channels, out_channels):
        super(GAT_v2_Re_Model_Alt, self).__init__()
        self.args = args

        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels

        self.num_heads = self.args.num_heads
        self.alpha = self.args.alpha  # Residual connection coefficient
        self.edge_dim = self.args.edge_dim  # Dimension of edge attributes

        self.setup_layers()
        self.reset_parameters()

    def setup_layers(self):
        self.convs = nn.ModuleList()

        # First layer
        self.convs.append(
            GATEdgeConv(
                in_channels=self.in_channels,
                out_channels=self.hid_channels * self.num_heads,
                heads=self.num_heads,
                concat=True,
                negative_slope=0.2,
                dropout=0,
                edge_dim=self.edge_dim,
                bias=True,
                add_self_loops=True,
            )
        )

        # Hidden layers
        for _ in range(1, self.args.num_layers - 1):
            self.convs.append(
                GATEdgeConv(
                    in_channels=self.hid_channels * self.num_heads,
                    out_channels=self.hid_channels * self.num_heads,
                    heads=self.num_heads,
                    concat=True,
                    negative_slope=0.2,
                    dropout=0,
                    edge_dim=self.edge_dim,
                    bias=True,
                    add_self_loops=True,
                )
            )

        # Output layer
        self.convs.append(
            GATEdgeConv(
                in_channels=self.hid_channels * self.num_heads,
                out_channels=self.out_channels,
                heads=1,
                concat=False,
                negative_slope=0.2,
                dropout=0,
                edge_dim=self.edge_dim,
                bias=True,
                add_self_loops=True,
            )
        )

        self.dropout = nn.Dropout(self.args.dropout)
        self.activation = nn.ELU()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, edge_index, edge_attr):
        x = self.dropout(x)
        for i, conv in enumerate(self.convs[:-1]):
            x_residual = x  # Save input before the convolution
            x = conv(x, edge_index, edge_attr)
            # Residual connection with x_residual
            x = x * (1 - self.alpha) + x_residual * self.alpha
            x = self.activation(x)
            x = self.dropout(x)
        x = self.convs[-1](x, edge_index, edge_attr)
        x = torch.sigmoid(x)  # Add sigmoid activation
        return x



##### Graph Attention Model #####

class GAT_Model(nn.Module):
    def __init__(self, args, in_channels, hid_channels, out_channels):
        super(GAT_Model, self).__init__()
        self.args = args

        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels

        self.num_heads = self.args.num_heads

        self.setup_layers()
        self.reset_parameters()

    def setup_layers(self):
        self.convs = nn.ModuleList()

        # First layer
        self.convs.append(
            GATEdgeConv(
                in_channels=self.in_channels,
                out_channels=self.hid_channels,
                heads=self.num_heads,
                concat=True,
                dropout=self.args.dropout,
                edge_dim=self.args.edge_dim,  # Set this to the dimension of edge_attr
                add_self_loops=True,
            )
        )

        # Hidden layers
        for _ in range(self.args.num_layers - 2):
            self.convs.append(
                GATEdgeConv(
                    in_channels=self.hid_channels * self.num_heads,
                    out_channels=self.hid_channels,
                    heads=self.num_heads,
                    concat=True,
                    dropout=self.args.dropout,
                    edge_dim=self.args.edge_dim,
                    add_self_loops=True,
                )
            )

        # Last layer
        self.convs.append(
            GATEdgeConv(
                in_channels=self.hid_channels * self.num_heads,
                out_channels=self.out_channels,
                heads=1,              # Set heads=1 for the last layer
                concat=False,  # Do not concatenate in the last layer
                dropout=self.args.dropout,
                edge_dim=self.args.edge_dim,
                add_self_loops=True,
            )
        )

        self.dropout = nn.Dropout(self.args.dropout)
        self.elu = nn.ELU()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, edge_index, edge_attr):
        x = self.dropout(x)

        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index, edge_attr)
            x = self.elu(x)
            x = self.dropout(x)

        # Last layer (no activation or dropout after)
        x = self.convs[-1](x, edge_index, edge_attr)
        x = torch.sigmoid(x)  # Add sigmoid activation

        return x



class ADGN_Model(nn.Module):
    def __init__(self, args, in_channels, hid_channels, out_channels):
        super(ADGN_Model, self).__init__()

        self.args = args
        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels

        self.setup_hyperparameters()
        self.setup_layers()

    def setup_hyperparameters(self):
        self.alpha = self.args.alpha  # Epsilon in the AntiSymmetricConv
        self.gamma = self.args.lambd  # Gamma in the AntiSymmetricConv
        self.K = self.args.iterations  # Number of iterations

    def setup_layers(self):
        self.dropout = nn.Dropout(self.args.dropout)
        self.lins = nn.ModuleList()
        # Input Linear Layer
        self.lins.append(Linear(self.in_channels, self.hid_channels))
        # Output Linear Layer
        self.lins.append(Linear(self.hid_channels, self.out_channels))

        # Initialize phi with GCNConv (cached=False)
        phi = GCNConv(
            in_channels=self.hid_channels,
            out_channels=self.hid_channels,
            bias=False,
            cached=False,  # Set cached=False since graphs vary in size
            normalize=True,
            add_self_loops=True
        )

        # Instantiate AntiSymmetricConv with the provided phi
        self.conv = AntiSymmetricConv(
            in_channels=self.hid_channels,
            phi=phi,
            num_iters=self.K,
            epsilon=self.alpha,
            gamma=self.gamma,
            act='tanh',
            bias=True,
        )

    def forward(self, x, edge_index, edge_attr):
        # Transform edge_attr (distances) to edge_weight (similarities)
        edge_weight = edge_attr.squeeze(-1)  # Shape: [num_edges]
        edge_weight = edge_weight.to(torch.float).to(x.device)

        x = self.dropout(x)
        x = self.lins[0](x)
        x = self.dropout(x)
        x = self.conv(x, edge_index, edge_weight=edge_weight)
        x = self.dropout(x)
        x = self.lins[1](x)
        x = torch.sigmoid(x)  # Add sigmoid activation for outputs between 0 and 1
        return x



class GCNII_Model(MessagePassing):
    def __init__(self, args, in_channels, hid_channels, out_channels):
        super().__init__()

        self.args = args

        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels

        self.setup_hyperparameters()
        self.setup_layers()

    def setup_hyperparameters(self):
        self.alpha = self.args.alpha  # Initial residual connection parameter
        self.theta = self.args.lambd  # Regulation parameter for identity mapping
        self.num_layers = self.args.num_layers  # Number of layers

    def setup_layers(self):
        self.dropout = nn.Dropout(self.args.dropout)
        self.relu = nn.ReLU()

        # Input and output linear transformations
        self.lins = nn.ModuleList()
        self.lins.append(Linear(self.in_channels, self.hid_channels))  # Input layer
        self.lins.append(Linear(self.hid_channels, self.out_channels))  # Output layer

        # GCNII convolutional layers
        self.convs = nn.ModuleList()
        for layer in range(self.num_layers):
            self.convs.append(
                GCN2Conv(
                    channels=self.hid_channels,
                    alpha=self.alpha,
                    theta=self.theta,
                    layer=layer + 1,
                    shared_weights=True,
                    normalize=False,  # We will handle normalization separately
                )
            )

    def forward(self, x, edge_index, edge_attr):
        num_nodes = x.size(0)

        # Transform edge_attr (distances) to edge_weight (similarities)
        edge_weight = edge_attr.squeeze(-1)
        edge_weight = edge_weight.to(x.dtype).to(x.device)

        # Add self-loops and adjust edge_weight
        fill_value = torch.tensor([1.0], dtype=x.dtype, device=x.device)  # Assign weight 1.0 to self-loops
        edge_index, edge_weight = add_self_loops(
            edge_index,
            edge_weight=edge_weight,
            fill_value=fill_value,
            num_nodes=num_nodes,
        )

        # Normalize edge_index and edge_weight
        edge_index, edge_weight = gcn_norm(
            edge_index,
            edge_weight=edge_weight,
            num_nodes=num_nodes,
            add_self_loops=False,  # Already added self-loops above
            dtype=x.dtype,
        )

        # Input transformation
        x = self.dropout(x)
        x = x_0 = self.lins[0](x).relu()

        # GCNII layers
        for conv in self.convs:
            x = self.dropout(x)
            x = conv(x, x_0, edge_index, edge_weight)
            x = self.relu(x)

        # Optional dropout before output layer
        if self.args.add_dropout:
            x = self.dropout(x)

        # Output transformation
        x = self.lins[1](x)
        x = torch.sigmoid(x)  # Add sigmoid activation to constrain outputs between 0 and 1

        return x


class GPR_GNN_Model(MessagePassing):
    def __init__(self, args, in_channels, hid_channels, out_channels):
        super(GPR_GNN_Model, self).__init__(aggr='add')

        self.args = args

        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels

        self.K = self.args.iterations  # Number of propagation steps
        self.alpha = self.args.alpha   # Teleport probability

        # Initialize the GPR weights (gamma)
        TEMP = self.alpha * (1 - self.alpha) ** np.arange(self.K + 1)
        TEMP[-1] = (1 - self.alpha) ** self.K
        self.temp = nn.Parameter(torch.tensor(TEMP, dtype=torch.float32), requires_grad=True)

        self.setup_layers()
        self.reset_parameters()

    def setup_layers(self):
        self.dropout = nn.Dropout(self.args.dropout)
        self.relu = nn.ReLU()
        
        self.linear_node_1 = Linear(self.in_channels, self.hid_channels, bias=True, weight_initializer='glorot')
        self.linear_node_2 = Linear(self.hid_channels, self.out_channels, bias=True, weight_initializer='glorot')

    def reset_parameters(self):
        self.linear_node_1.reset_parameters()
        self.linear_node_2.reset_parameters()

        # Re-initialize the GPR weights (gamma)
        nn.init.zeros_(self.temp)
        for k in range(self.K + 1):
            self.temp.data[k] = self.alpha * (1 - self.alpha) ** k
        self.temp.data[-1] = (1 - self.alpha) ** self.K

    def node_label_pred(self, x):
        x = self.dropout(x)
        h = self.linear_node_1(x)
        h = self.relu(h)
        h = self.dropout(h)
        h = self.linear_node_2(h)
        return h

    def gpr_propagate(self, edge_index, edge_weight, h, num_nodes):
        # Initialize z with the initial prediction scaled by gamma_0
        z = h * self.temp[0]

        for k in range(self.K):
            # Propagate messages
            h = self.propagate(edge_index, x=h, norm=edge_weight, size=(num_nodes, num_nodes))
            gamma = self.temp[k + 1]
            z = z + gamma * h

        return z
        
    def forward(self, x, edge_index, edge_attr):
        num_nodes = x.size(0)
        h = self.node_label_pred(x)

        # Process edge_attr to get edge_weight
        # Assuming edge_attr represents normalized distances between 0 and 1
#         edge_weight = edge_attr.squeeze(-1)
        # GCN only takes in one edge feature, for we combined both features together as a single scaler.
        edge_weight = 0.1 * edge_attr[:,0] + 0.9 * edge_attr[:,1]
#         print(torch.isnan(edge_weight).any(), edge_weight.min(), edge_weight.max())
        
        edge_weight = edge_weight - edge_weight.min()  # shift to >= 0
        edge_weight = edge_weight / (edge_weight.max() + 1e-6)  # scale to [0,1]
        
        edge_weight = edge_weight.to(x.dtype).to(x.device)

        # Include self-loops by setting add_self_loops=True in gcn_norm
        edge_index, edge_weight = gcn_norm(
            edge_index,
            edge_weight=edge_weight,
            num_nodes=num_nodes,
            add_self_loops=True,  # Add self-loops
            dtype=x.dtype
        )

        z = self.gpr_propagate(edge_index, edge_weight, h, num_nodes)
#         z = torch.tanh(z)
        z = torch.sigmoid(z)  # Apply sigmoid activation here
        
        return z

    def message(self, x_j, norm):
#         print(norm.shape, norm[:5])
#         print("x_j:", x_j.shape)
#         print("norm:", norm.shape)
        return x_j * norm.view(-1, 1)



class DAGNN_Model(MessagePassing): 
    def __init__(self, args, in_channels, hid_channels, out_channels):
        super(DAGNN_Model, self).__init__(aggr='add')

        self.args = args
        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels
        self.K = self.args.iterations  # Number of propagation steps
        
        self.setup_layers()
        self.reset_parameters()

    def setup_layers(self):
        self.lin1 = Linear(self.in_channels, self.hid_channels)
        self.lin2 = Linear(self.hid_channels, self.out_channels)
        self.proj = Linear(self.out_channels, 1)

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()
        self.proj.reset_parameters()

    def prop(self, x, edge_index, edge_attr, num_nodes):
        # Process edge_attr to get edge_weight
        # Assuming edge_attr represents normalized distances between 0 and 1
        # Convert to similarities: edge_weight = 1.0 - edge_attr.squeeze(-1)
        edge_weight = edge_attr.squeeze(-1)
        edge_weight = edge_weight.to(x.dtype).to(x.device)

        # Apply gcn_norm with edge_weight and add self-loops
        edge_index, norm = gcn_norm(
            edge_index,
            edge_weight=edge_weight,
            num_nodes=num_nodes,
            add_self_loops=True,  # Include self-loops
            dtype=x.dtype
        )

        preds = []
        preds.append(x)
        for _ in range(self.K):
            x = self.propagate(edge_index, x=x, norm=norm)
            preds.append(x)
       
        pps = torch.stack(preds, dim=1)  # Shape: [num_nodes, K+1, out_channels]
        retain_score = self.proj(pps)    # Shape: [num_nodes, K+1, 1]
        retain_score = retain_score.squeeze(-1)  # Shape: [num_nodes, K+1]
        # retain_score = torch.sigmoid(retain_score)  # Apply sigmoid activation
        # retain_score = retain_score.unsqueeze(1)    # Shape: [num_nodes, 1, K+1]
        # out = torch.matmul(retain_score, pps).squeeze()  # Shape: [num_nodes, out_channels]
        retain_score = torch.softmax(retain_score, dim=1)  # Normalize across K+1 steps
        retain_score = retain_score.unsqueeze(-1)  # Shape: [num_nodes, K+1, 1]
        out = torch.sum(retain_score * pps, dim=1)  # Sum over K+1 steps

        return out

    def forward(self, x, edge_index, edge_attr):
        num_nodes = x.size(0)
        x = F.dropout(x, p=self.args.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.args.dropout, training=self.training)
        x = self.lin2(x)
        x = self.prop(x, edge_index, edge_attr, num_nodes)
        x = torch.sigmoid(x)  # Apply sigmoid to constrain outputs between 0 and 1
        return x

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j

    def __repr__(self):
        return '{}(K={})'.format(self.__class__.__name__, self.K)


##### Graph Transformer Model #####
'''
Try beta = False which is no residual connection
Try beta = True for residual connections. Be careful as it may lead to overfitting
and you need to do some regularization, e.g., dropout, weight decay, ... 
'''

class GT_Model(nn.Module):
    def __init__(self, args, in_channels, hid_channels, out_channels):
        super(GT_Model, self).__init__()
        self.args = args

        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels

        self.num_heads = self.args.num_heads
        self.edge_dim = self.args.edge_dim  # Dimension of edge attributes

        self.setup_layers()
        self.reset_parameters()
        
    def setup_layers(self):
        self.convs = nn.ModuleList()

        # First layer
        self.convs.append(
            TransformerConv(
                in_channels=self.in_channels,
                out_channels=self.hid_channels,
                heads=self.num_heads,
                concat=True,
                dropout=self.args.dropout,
                edge_dim=self.edge_dim,  # Include edge attributes
                beta=False,  # We'll discuss beta shortly
            )
        )

        # Hidden layers
        for _ in range(1, self.args.num_layers - 1):
            self.convs.append(
                TransformerConv(
                    in_channels=self.hid_channels * self.num_heads,
                    out_channels=self.hid_channels,
                    heads=self.num_heads,
                    concat=True,
                    dropout=self.args.dropout,
                    edge_dim=self.edge_dim,
                    beta=False,
                )
            )

        # Output layer
        self.convs.append(
            TransformerConv(
                in_channels=self.hid_channels * self.num_heads,
                out_channels=self.out_channels,
                heads=1,
                concat=False,
                dropout=self.args.dropout,
                edge_dim=self.edge_dim,
                beta=False,
            )
        )

        self.dropout = nn.Dropout(self.args.dropout)
        self.elu = nn.ELU()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, edge_index, edge_attr):
        x = self.dropout(x)
        for conv in self.convs[:-1]:
            x = conv(x, edge_index, edge_attr)
            x = self.elu(x)
            x = self.dropout(x)
        x = self.convs[-1](x, edge_index, edge_attr)
        x = torch.sigmoid(x)  # Add sigmoid activation
        return x



class MixHop_Model(nn.Module):
    """ 
    Implementation of MixHop with edge attributes and self-loops.
    """

    def __init__(self, args, in_channels, hid_channels, out_channels):
        super(MixHop_Model, self).__init__()

        self.args = args
        
        num_layers = self.args.num_layers  # Number of layers
        hops = self.args.iterations  # Number of hops

        self.convs = nn.ModuleList()
        self.convs.append(MixHopConv(in_channels, hid_channels, hops=hops))

        for _ in range(num_layers - 2):
            self.convs.append(
                MixHopConv(hid_channels * (hops + 1), hid_channels, hops=hops))

        self.convs.append(
            MixHopConv(hid_channels * (hops + 1), out_channels, hops=hops))

        # Linear projection instead of attention output
        self.final_project = nn.Linear(out_channels * (hops + 1), out_channels)

        self.dropout = self.args.dropout
        self.activation = F.relu

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        self.final_project.reset_parameters()

    def forward(self, x, edge_index, edge_attr):
        n = x.size(0)

        # Process edge_attr to get edge_weight
        # Assuming edge_attr is preprocessed as edge_dis = 1.0 / (edge_dis ** 0.5 + 1e-8)
        edge_weight = edge_attr.squeeze(-1)  # Shape: [num_edges]

        # Ensure edge_weight is on the correct device and has the correct data type
        edge_weight = edge_weight.to(x.dtype).to(x.device)
        edge_index = edge_index.to(x.device)

        # Add self-loops and normalize
        edge_index, edge_weight = gcn_norm(
            edge_index,
            edge_weight=edge_weight,
            num_nodes=n,
            add_self_loops=True,
            dtype=x.dtype
        )

        # Construct adjacency matrix as a SparseTensor for efficient operations
        adj_t = SparseTensor(
            row=edge_index[0], col=edge_index[1], value=edge_weight,
            sparse_sizes=(n, n)
        )

        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, adj_t)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, adj_t)

        x = self.final_project(x)
        x = torch.sigmoid(x)  # Add sigmoid activation
        return x




class DeeperGCN(nn.Module):
    def __init__(self, args, in_channels, hid_channels, out_channels):
        super(DeeperGCN, self).__init__()

        self.args = args
        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels

        self.num_layers = self.args.num_layers  # Number of layers

        # Node and edge encoders
        self.node_encoder = nn.Linear(in_channels, hid_channels)
        self.edge_encoder = nn.Linear(1, hid_channels)  # Assuming edge_attr has dimension 1

        # GNN layers
        self.layers = nn.ModuleList()
        for _ in range(self.num_layers):
            conv = GENConv(
                hid_channels, hid_channels,
                aggr='softmax',
                t=1.0, learn_t=True,
                num_layers=2, norm='layer'
            )
            norm = LayerNorm(hid_channels, elementwise_affine=True)
            act = nn.LeakyReLU(inplace=True)
            layer = DeepGCNLayer(conv, norm, act, block='res+')
            self.layers.append(layer)
                
        # Final convolution layer
        self.conv2 = GENConv(
            hid_channels, out_channels,
            aggr='softmax',
            t=1.0, learn_t=True,
            num_layers=2, norm='layer'
        )

        # Dropout
        self.dropout = nn.Dropout(p=self.args.dropout)
        
        # Optional activation
        self.act_out = nn.Identity()  # Replace with nn.ReLU(), nn.Sigmoid(), etc., if needed

    def reset_parameters(self):
        self.node_encoder.reset_parameters()
        self.edge_encoder.reset_parameters()
        for layer in self.layers:
            layer.conv.reset_parameters()
            layer.norm.reset_parameters()
        self.conv2.reset_parameters()

    def forward(self, x, edge_index, edge_attr):
        # x: [num_nodes, in_channels]
        # edge_index: [2, num_edges]
        # edge_attr: [num_edges, 1] or appropriate dimension

        # Encode node and edge features
        x = self.node_encoder(x)  # [num_nodes, hid_channels]
        edge_attr = self.edge_encoder(edge_attr)  # [num_edges, hid_channels]

        # Initial convolution
        out = self.layers[0].conv(x, edge_index, edge_attr)
        out = self.dropout(out)

        # Remaining layers
        for layer in self.layers[1:]:
            out = layer(out, edge_index, edge_attr)
            out = self.dropout(out)

        # Final convolution and skip connection
        out = self.conv2(out, edge_index, edge_attr) + x[:, :self.out_channels]
        #out = self.act_out(out)  # Apply activation if needed
        #out = torch.sigmoid(out)  # Add sigmoid activation
        return out
