import os
# os.environ["CUDA_VISIBLE_DEVICES"]="1"
import os.path as osp
import json
import matplotlib.pyplot as plt
import joblib
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import DataLoader, Data
from torch_geometric.utils import subgraph
from dsif_gnn_dataobject import DsifGeometryPred  # Ensure correct import
from gnn_models import *
from sklearn.metrics import r2_score, mean_absolute_error 
import torch_geometric.transforms as T

from datetime import datetime


# save of the day and iteration
# running the code multiple times creates individual folders for the results
today = datetime.now()
month_day = today.strftime("%m-%d")
try:
    os.mkdir(f'figures 2026 {month_day}')
    os.mkdir(f'figures 2026 {month_day}/1')
    folder_num = 1
except:
    num_folder = len(os.listdir(f'figures 2026 {month_day}'))
    folder_num = num_folder + 1
    os.mkdir(f'figures 2026 {month_day}/{folder_num}')   


def inverse_transform_deltaz(self, deltaz_scaled):
    scaler = self.deltaz_scaler

    if scaler['mode'] == 'single':
        return deltaz_scaled * scaler['scale']

    elif scaler['mode'] == 'signed':
        out = np.zeros_like(deltaz_scaled)

        neg_mask = deltaz_scaled < 0
        pos_mask = deltaz_scaled >= 0

        out[neg_mask] = deltaz_scaled[neg_mask] * scaler['neg_scale']
        out[pos_mask] = deltaz_scaled[pos_mask] * scaler['pos_scale']

        return out
    
def parameter_parser():
    parser = argparse.ArgumentParser(description="GNN Training")

    # Dataset parameters
    parser.add_argument("--root", type=str, default="data/", help="Root directory of the dataset.")
    parser.add_argument("--mode", type=str, default="pretrain", choices=['pretrain', 'pretest', 'tl_train', 'tl_test'], help="Mode of dataset.")
    parser.add_argument("--label-type", type=str, default="both", choices=['fz', 'deltaz', 'both'], help="Type of labels to use.")
    parser.add_argument("--edge-norm-method", type=str, default="exp", choices=['default', 'custom', 'exp'], help="Edge normalization method.")
    parser.add_argument("--edge-dim", type=int, default=1, help="Dimension of the edge feature.")

    # Experiment parameters
    parser.add_argument("--model", type=str, default="MixHop", help="GNN model to use.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use for computation.")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate.")
    parser.add_argument("--dr", type=float, default=5e-4, help="Weight decay for feature transformation layers.")
    parser.add_argument("--dr-prop", type=float, default=5e-4, help="Weight decay for propagation layers.")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout rate.")
    parser.add_argument("--add-dropout", type=int, default=0, help="Apply dropout to the last layer if set to 1.")
    parser.add_argument("--hid-channels", type=int, default=64, help="Number of hidden units.")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of layers.")
    parser.add_argument("--iterations", type=int, default=2, help="Number of iterations/hops.")
    parser.add_argument("--num-heads", type=int, default=1, help="Number of attention heads (if applicable).")
    parser.add_argument("--lambd", type=float, default=1.0,) # Decay Weighting for GCNII and AERO-GNN
    parser.add_argument("--alpha", type=float, default=0.1, ) # for GCNII, GPRGNN, APPNP, ADGN
    parser.add_argument("--lambd-l2", type=float, default=0,) # L2 Reg
    parser.add_argument("--smooth-lambda", type=float, default=0.05, help="Weight for neighbor smoothness regularization on deltaz.")
    parser.add_argument("--contact-core-weight", type=float, default=2.0, help="Weight applied to nodes where forming_idx_smoothed is positive.")
    parser.add_argument("--contact-background-weight", type=float, default=1.0, help="Weight applied to nodes outside the contact band.")
    parser.add_argument("--contact-radius-hops", type=int, default=15, help="Number of graph hops used to decay from the contact band back to background weight.")

    # Training parameters
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training.")
    parser.add_argument("--use-cluster", type=bool, default=False, help="Use ClusterGCN for mini-batch training.")
    parser.add_argument("--use-subgraph-sampling", type=bool, default=False, help="Use subgraph sampling for mini-batch training.")
    parser.add_argument("--num-parts", type=int, default=10, help="Number of partitions for ClusterData.")
    parser.add_argument("--shuffle-batches", type=bool, default=False, help="Shuffle the order of mini-batches.")

    # Transfer learning parameters
    parser.add_argument("--save-model", type=bool, default=True, help="Save the trained model.")
    parser.add_argument("--load-model", type=str, default=None, help="Path to the pre-trained model to load.")

    return parser.parse_args()


def create_mini_batches(data, batch_size):
    n = data.x.size(0)
    perm = torch.randperm(n)
    num_batches = n // batch_size + int(n % batch_size > 0)
    mini_batches = []

    for i in range(num_batches):
        idx = perm[i * batch_size: (i + 1) * batch_size]
        edge_index_i, edge_attr_i = subgraph(idx, data.edge_index, data.edge_attr, relabel_nodes=True)
        x_i = data.x[idx]
        y_i = data.y[idx]
        mini_batch = Data(x=x_i, edge_index=edge_index_i, edge_attr=edge_attr_i, y=y_i)
        mini_batches.append(mini_batch)

    return mini_batches


def save_hyperparameters(args, save_dir):
    hyperparams = vars(args).copy()

    json_path = os.path.join(save_dir, "hyperparameters.json")
    txt_path = os.path.join(save_dir, "hyperparameters.txt")

    with open(json_path, "w") as f:
        json.dump(hyperparams, f, indent=2, sort_keys=True)

    with open(txt_path, "w") as f:
        for key in sorted(hyperparams):
            f.write(f"{key}: {hyperparams[key]}\n")


def save_run_metadata(args, save_dir, training_start=None, training_end=None):
    metadata = vars(args).copy()
    if training_start is not None:
        metadata["training_start"] = training_start.isoformat(timespec="seconds")
    if training_end is not None:
        metadata["training_end"] = training_end.isoformat(timespec="seconds")
    if training_start is not None and training_end is not None:
        metadata["training_duration_seconds"] = (training_end - training_start).total_seconds()

    json_path = os.path.join(save_dir, "run_metadata.json")
    txt_path = os.path.join(save_dir, "run_metadata.txt")

    with open(json_path, "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)

    with open(txt_path, "w") as f:
        for key in sorted(metadata):
            f.write(f"{key}: {metadata[key]}\n")



def init_optimizer(args, model):
    # Set weight_decay based on lambd_l2
    weight_decay_ft = args.dr if args.lambd_l2 == 0 else 0
    weight_decay_prop = args.dr_prop if args.lambd_l2 == 0 else 0

    if args.model == 'Aero-GNN':
        optimizer = torch.optim.Adam([
            {'params': model.dense_lins.parameters(), 'weight_decay': weight_decay_ft},
            {'params': model.atts.parameters(), 'weight_decay': weight_decay_prop},

            {'params': model.edge_norm.parameters(), 'weight_decay': 0.0},
            {'params': model.edge_proj.parameters(), 'weight_decay': weight_decay_prop},

            {'params': [model.edge_gate], 'weight_decay': 0.0},

            {'params': model.hop_atts.parameters(), 'weight_decay': weight_decay_prop},
            {'params': model.hop_biases.parameters(), 'weight_decay': 0.0},

            # Duo-head prediction layers
            {'params': model.force_head.parameters(), 'weight_decay': weight_decay_ft},
            {'params': model.deltaz_head.parameters(), 'weight_decay': weight_decay_ft},

        ], lr=args.lr)
        # All trainable model parameters
        trainable = {
            id(p): name
            for name, p in model.named_parameters()
            if p.requires_grad
        }

        # All parameters included in the optimizer
        optimized = {
            id(p)
            for group in optimizer.param_groups
            for p in group['params']
        }

        # Trainable parameters missing from optimizer
        missing = [
            name
            for pid, name in trainable.items()
            if pid not in optimized
        ]

        print("Missing trainable parameters:", missing)

        print(any(
            model.edge_gate is p
            for group in optimizer.param_groups
            for p in group["params"]
        ))
    elif args.model == 'GPR-GNN':
        optimizer = torch.optim.Adam([
            {'params': model.linear_node_1.parameters(), 'weight_decay': weight_decay_ft},
            {'params': model.linear_node_2.parameters(), 'weight_decay': weight_decay_ft},
            {'params': model.temp, 'weight_decay': 0.0}
        ], lr=args.lr)
    elif args.model == 'GCNII':
        optimizer = torch.optim.Adam([
            {'params': model.lins.parameters(), 'weight_decay': weight_decay_ft},
            {'params': model.convs.parameters(), 'weight_decay': weight_decay_prop},
        ], lr=args.lr)
    elif args.model == 'ADGN':
        optimizer = torch.optim.Adam([
            {'params': model.lins.parameters(), 'weight_decay': weight_decay_ft},
            {'params': model.conv.parameters(), 'weight_decay': weight_decay_prop},
        ], lr=args.lr)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=weight_decay_ft)

    return optimizer

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class Trainer:
    def __init__(self, args, model, train_loader, test_loader, device):
        self.args = args
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device

        self.criterion = nn.MSELoss(reduction='none')
        
        #self.criterion = nn.L1Loss()
        self.optimizer = init_optimizer(args, model)

        # Load scalers
        scaler_path = osp.join(args.root, 'processed')
        
        if self.args.label_type == 'deltaz':
            self.deltaz_scaler = joblib.load(osp.join(scaler_path, 'deltaz_scaler.pkl'))
        elif self.args.label_type == 'fz':
            self.fz_scaler = joblib.load(osp.join(scaler_path, 'fz_scaler.pkl'))
            
        else:
            self.deltaz_scaler = joblib.load(osp.join(scaler_path, 'deltaz_scaler.pkl'))
            self.fz_scaler = joblib.load(osp.join(scaler_path, 'fz_scaler.pkl'))

        # Lists to store losses
        self.train_losses = []
        self.test_losses = []
        
        self.train_force_losses = []
        self.train_defl_losses = []
        self.train_smooth_losses = []
        
        self.val_force_losses = []
        self.val_defl_losses = []
        self.val_smooth_losses = []

        self.train_pos_defl_mse = []
        self.train_neg_defl_mse = []
        self.val_pos_defl_mse = []
        self.val_neg_defl_mse = []

        # forming_idx_smoothed is stored as the last node feature in the active dataset.
        self.contact_feature_idx = -1
        self.contact_core_weight = self.args.contact_core_weight
        self.contact_background_weight = self.args.contact_background_weight
        self.contact_radius_hops = self.args.contact_radius_hops

        # Track task magnitudes so force and deltaz stay on similar scales.
        self.loss_eps = 1e-8
        self.balance_momentum = 0.9
        self.task_loss_ema = {"force": None, "defl": None}
        self.smooth_lambda = self.args.smooth_lambda

#     def _contact_weights(self, data):
#         # FormingIDX is already part of the node features; use it as a soft
#         # weighting signal instead of a hard binary mask. We then add a softer
#         # one-hop boost for non-contact nodes that touch the contact region so
#         # the model learns the transition zone instead of only the boundary.
#         forming_idx = data.x[:, self.contact_feature_idx].float().clamp(0.0, 1.0)
#         contact_weights = self.contact_base_weight + (1.0 - self.contact_base_weight) * forming_idx.pow(self.contact_gamma)

#         if getattr(data, "edge_index", None) is None or data.edge_index.numel() == 0:
#             return contact_weights

#         contact_flags = (forming_idx > self.contact_threshold).float()
#         row, col = data.edge_index
#         num_nodes = data.x.size(0)

#         # Count how many contact neighbors each node has.
#         contact_neighbor_count = torch.zeros(num_nodes, device=data.x.device)
#         contact_neighbor_count.index_add_(0, row, contact_flags[col])

#         # Soft boundary boost: nodes outside contact but adjacent to it get a
#         # larger weight, with diminishing returns as the number of contact
#         # neighbors increases.
#         boundary_mask = (contact_flags < 0.5) & (contact_neighbor_count > 0)
#         boundary_signal = 1.0 - torch.exp(-contact_neighbor_count)
#         boundary_weights = self.boundary_ring_weight * boundary_signal * boundary_mask.float()

#         weights = contact_weights + boundary_weights
#         return weights

    def _contact_weights(self, data):
        # The final node feature is the smoothed contact indicator.
        # Positive values define the core contact band, then we decay the
        # weight out to a fixed hop radius on the uniform grid.
        forming_idx_smoothed = data.x[:, self.contact_feature_idx].float()
        num_nodes = data.num_nodes
        device = data.x.device

        if num_nodes == 0:
            return torch.empty(0, device=device)

        core_mask = forming_idx_smoothed > 0.0
        if getattr(data, "edge_index", None) is None or data.edge_index.numel() == 0:
            weights = torch.full((num_nodes,), self.contact_background_weight, device=device)
            weights[core_mask] = self.contact_core_weight
            return weights

        row, col = data.edge_index

        # Multi-hop expansion from the positive smoothed contact band.
        distance = torch.full((num_nodes,), self.contact_radius_hops + 1, device=device, dtype=torch.long)
        frontier = core_mask.clone()
        distance[frontier] = 0

        for hop in range(1, self.contact_radius_hops + 1):
            if not frontier.any():
                break

            neighbor_hits = torch.zeros(num_nodes, device=device)
            neighbor_hits.index_add_(0, row, frontier[col].float())
            next_frontier = (neighbor_hits > 0) & (distance > hop)

            if not next_frontier.any():
                break

            distance[next_frontier] = hop
            frontier = next_frontier

        weights = torch.full((num_nodes,), self.contact_background_weight, device=device)
        within_radius = distance <= self.contact_radius_hops
        decay = torch.zeros(num_nodes, device=device)
        decay[within_radius] = (
            (self.contact_radius_hops - distance[within_radius].float()) / float(self.contact_radius_hops)
        )
        weights[within_radius] = self.contact_background_weight + (
            self.contact_core_weight - self.contact_background_weight
        ) * decay[within_radius]

        # Ensure the positive contact band always receives the full core weight.
        weights[core_mask] = self.contact_core_weight
        return weights



    def _update_loss_ema(self, task_name, loss_value):
        loss_value = loss_value.detach()
        if self.task_loss_ema[task_name] is None:
            self.task_loss_ema[task_name] = loss_value
        else:
            m = self.balance_momentum
            self.task_loss_ema[task_name] = m * self.task_loss_ema[task_name] + (1.0 - m) * loss_value

    def _balanced_masked_loss(self, force_pred, defl_pred, data, update_balance=True):
        weights = self._contact_weights(data)
        weight_sum = weights.sum().clamp_min(self.loss_eps)

        force_target = data.y[:, 0:1]
        defl_target = data.y[:, 1:2]

        force_se = self.criterion(force_pred, force_target)
        defl_se = self.criterion(defl_pred, defl_target)

        force_loss = (force_se.squeeze(-1) * weights).sum() / weight_sum
        defl_loss = (defl_se.squeeze(-1) * weights).sum() / weight_sum

        if update_balance:
            self._update_loss_ema("force", force_loss)
            self._update_loss_ema("defl", defl_loss)

        force_ref = self.task_loss_ema["force"]
        defl_ref = self.task_loss_ema["defl"]
        if force_ref is None or defl_ref is None:
            force_ref = force_loss.detach()
            defl_ref = defl_loss.detach()

        force_ref = force_ref.clamp_min(self.loss_eps)
        defl_ref = defl_ref.clamp_min(self.loss_eps)

        # Upweight the smaller task so the two objectives train on closer scales.
        w_force = (defl_ref / force_ref).detach().clamp(1.0, 25.0)
        w_defl = torch.tensor(1.0, device=data.x.device)

        total_loss = w_force * force_loss + w_defl * defl_loss
        return total_loss, force_loss, defl_loss, force_se, defl_se, force_target, defl_target, weights

    def _smoothness_loss(self, defl_pred, edge_index):
        if edge_index is None or edge_index.numel() == 0:
            return torch.tensor(0.0, device=defl_pred.device)

        row, col = edge_index
        if row.numel() == 0:
            return torch.tensor(0.0, device=defl_pred.device)

        edge_diff = defl_pred[row] - defl_pred[col]
        return (edge_diff.pow(2)).mean()
        
    def inverse_transform_deltaz(self, deltaz_scaled):
        scaler = self.deltaz_scaler

        if scaler['mode'] == 'single':
            return deltaz_scaled * scaler['scale']

        elif scaler['mode'] == 'signed':
            out = np.zeros_like(deltaz_scaled)

            neg_mask = deltaz_scaled < 0
            pos_mask = deltaz_scaled >= 0

            out[neg_mask] = deltaz_scaled[neg_mask] * scaler['neg_scale']
            out[pos_mask] = deltaz_scaled[pos_mask] * scaler['pos_scale']

            return out
        

    def train(self):
        save_path_train = os.path.join(f'figures 2026 {month_day}/{folder_num}', 'train_loss.txt')
        save_path_train_deltaz = os.path.join(f'figures 2026 {month_day}/{folder_num}', 'train_loss_deltaz.txt')
        save_path_train_force = os.path.join(f'figures 2026 {month_day}/{folder_num}', 'train_loss_force.txt')
        
        
        best_val_loss = float("inf")
        patience = 150
        patience_counter = 0
        min_delta = 1e-6
        
        
        for epoch in range(self.args.epochs):
            self.model.train()
            total_loss = 0
            
            total_force_loss = 0
            total_defl_loss = 0
            total_smooth_loss = 0
            num_samples = 0

            total_pos_se = 0.0
            total_neg_se = 0.0
            num_pos = 0
            num_neg = 0
            

            train_iter = self.train_loader if not isinstance(self.train_loader, list) else self.train_loader

            for data in train_iter:
                data = data.to(self.device)
                self.optimizer.zero_grad()

                # Forward pass (returns two outputs now)
                force_pred, defl_pred = self.forward_pass(data)

                loss, loss_force, loss_defl, force_se, defl_se, force_target, defl_target, weights = self._balanced_masked_loss(
                    force_pred, defl_pred, data, update_balance=True
                )

                smooth_loss = self._smoothness_loss(defl_pred, data.edge_index)
                loss = loss + self.smooth_lambda * smooth_loss

                supervised_nodes = weights.sum().item()
                num_samples += supervised_nodes

                pos_mask = (defl_target > 0).squeeze(-1)
                neg_mask = (defl_target <= 0).squeeze(-1)

                if pos_mask.any():
                    total_pos_se += (defl_se.squeeze(-1)[pos_mask] * weights[pos_mask]).sum().item()
                    num_pos += weights[pos_mask].sum().item()
                
                if neg_mask.any():
                    total_neg_se += (defl_se.squeeze(-1)[neg_mask] * weights[neg_mask]).sum().item()
                    num_neg += weights[neg_mask].sum().item()

                # L2 regularization if used
                if self.args.lambd_l2 > 0:
                    l2_reg = sum(param.pow(2).sum() for param in self.model.parameters())
                    if isinstance(self.train_loader, list):
                        loss = loss + self.args.lambd_l2 * l2_reg
                    else:
                        loss = loss + self.args.lambd_l2 * (l2_reg / max(supervised_nodes, 1))

#                 loss.backward()
#                 self.optimizer.step()

                # Backpropagation
                loss.backward()

                # --------------------------------------------------
                # DEBUG: Check whether duo-head weights are updating
                # --------------------------------------------------
                if epoch < 10:

                    # Gradient magnitude BEFORE optimizer.step()
                    force_grad = self.model.force_head[0].weight.grad
                    deltaz_grad = self.model.deltaz_head[0].weight.grad

                    print("\n--- DUO HEAD DEBUG ---")

                    if force_grad is not None:
                        print(
                            f"Force head grad:  "
                            f"{force_grad.abs().mean().item():.8e}"
                        )
                    else:
                        print("Force head grad:  None")

                    if deltaz_grad is not None:
                        print(
                            f"Deltaz head grad: "
                            f"{deltaz_grad.abs().mean().item():.8e}"
                        )
                    else:
                        print("Deltaz head grad: None")

                    # Save weights BEFORE optimizer step
                    force_before = self.model.force_head[0].weight.detach().clone()
                    deltaz_before = self.model.deltaz_head[0].weight.detach().clone()


                # Perform optimizer update
                self.optimizer.step()


                # Compare weights AFTER optimizer.step()
                if epoch < 10:

                    force_after = self.model.force_head[0].weight.detach()
                    deltaz_after = self.model.deltaz_head[0].weight.detach()

                    force_change = (force_after - force_before).abs().mean().item()
                    deltaz_change = (deltaz_after - deltaz_before).abs().mean().item()

                    print(
                        f"Force head update:  {force_change:.8e}"
                    )

                    print(
                        f"Deltaz head update: {deltaz_change:.8e}"
                    )

                    print("----------------------\n")

                total_force_loss += loss_force.item() * supervised_nodes
                total_defl_loss += loss_defl.item() * supervised_nodes
                total_smooth_loss += smooth_loss.item() * supervised_nodes
                total_loss += loss.item() * supervised_nodes


                

            avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
            avg_force_loss = total_force_loss / num_samples if num_samples > 0 else 0.0
            avg_defl_loss = total_defl_loss / num_samples if num_samples > 0 else 0.0
            avg_smooth_loss = total_smooth_loss / num_samples if num_samples > 0 else 0.0

            avg_pos_mse = total_pos_se / num_pos if num_pos > 0 else 0.0
            avg_neg_mse = total_neg_se / num_neg if num_neg > 0 else 0.0
            
            

            self.train_losses.append(avg_loss)
            self.train_force_losses.append(avg_force_loss)
            self.train_defl_losses.append(avg_defl_loss)
            self.train_smooth_losses.append(avg_smooth_loss)

            self.train_pos_defl_mse.append(avg_pos_mse)
            self.train_neg_defl_mse.append(avg_neg_mse)

            print(
                f'Epoch {epoch+1}/{self.args.epochs}, '
                f'Train Total: {avg_loss:.4f},    '
                f'Force: {avg_force_loss:.4f},    '
                f'Deltaz: {avg_defl_loss:.4f},    '
                f'Smooth: {avg_smooth_loss:.4f},    '
                f'Pos: {avg_pos_mse:.4f}, '
                f'Neg: {avg_neg_mse:.4f}', sep="   "
            
            )


            # Validate after each epoch
            self.validate(epoch)

            current_val_loss = self.test_losses[-1]

            # --------------------------------------------------
            # EARLY STOPPING
            # --------------------------------------------------

            if current_val_loss < best_val_loss - min_delta:

                best_val_loss = current_val_loss
                patience_counter = 0

                # Save best model
                torch.save(
                    self.model.state_dict(),
                    os.path.join(
                        f'figures 2026 {month_day}/{folder_num}',
                        'best_model.pth'
                    )
                )

                print(
                    f"New best validation loss: "
                    f"{best_val_loss:.8f}"
                )

            else:

                patience_counter += 1

                print(
                    f"Early stopping patience: "
                    f"{patience_counter}/{patience}"
                )


            if patience_counter >= patience:

                print(
                    f"\nEarly stopping at epoch {epoch + 1}"
                )

                print(
                    f"Best validation loss: "
                    f"{best_val_loss:.8f}"
                )

                break
            
        with open(save_path_train, 'w') as f:
            for epoch, loss in enumerate(self.train_losses, 1):
                f.write(f'{epoch},{loss}\n')
        
        with open(save_path_train_deltaz, 'w') as f:
            for epoch, loss in enumerate(self.train_defl_losses, 1):
                f.write(f'{epoch},{loss}\n')
                
        with open(save_path_train_force, 'w') as f:
            for epoch, loss in enumerate(self.train_force_losses, 1):
                f.write(f'{epoch},{loss}\n')

    def validate(self, epoch):
        self.model.eval()
        total_loss = 0
        total_force_loss = 0
        total_defl_loss = 0
        total_smooth_loss = 0
        num_samples = 0

        total_pos_se = 0.0
        total_neg_se = 0.0
        num_pos = 0
        num_neg = 0    
        
        save_path_val = os.path.join(f'figures 2026 {month_day}/{folder_num}', 'val_loss.txt')
        save_path_val_deltaz = os.path.join(f'figures 2026 {month_day}/{folder_num}', 'val_loss_deltaz.txt')
        save_path_val_force = os.path.join(f'figures 2026 {month_day}/{folder_num}', 'val_loss_force.txt')


        with torch.no_grad():
            test_iter = self.test_loader if not isinstance(self.test_loader, list) else self.test_loader

            for data in test_iter:
                data = data.to(self.device)

                # Forward pass
                force_pred, defl_pred = self.forward_pass(data)

                loss, loss_force, loss_defl, force_se, defl_se, force_target, defl_target, weights = self._balanced_masked_loss(
                    force_pred, defl_pred, data, update_balance=False
                )

                smooth_loss = self._smoothness_loss(defl_pred, data.edge_index)
                loss = loss + self.smooth_lambda * smooth_loss

                supervised_nodes = weights.sum().item()
                num_samples += supervised_nodes

                pos_mask = (defl_target > 0).squeeze(-1)
                neg_mask = (defl_target <= 0).squeeze(-1)

                if pos_mask.any():
                    total_pos_se += (defl_se.squeeze(-1)[pos_mask] * weights[pos_mask]).sum().item()
                    num_pos += weights[pos_mask].sum().item()
                
                if neg_mask.any():
                    total_neg_se += (defl_se.squeeze(-1)[neg_mask] * weights[neg_mask]).sum().item()
                    num_neg += weights[neg_mask].sum().item()

                total_force_loss += loss_force.item() * supervised_nodes
                total_defl_loss += loss_defl.item() * supervised_nodes
                total_smooth_loss += smooth_loss.item() * supervised_nodes
                total_loss += loss.item() * supervised_nodes

                                

        avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
        avg_force_loss = total_force_loss / num_samples if num_samples > 0 else 0.0
        avg_defl_loss = total_defl_loss / num_samples if num_samples > 0 else 0.0
        avg_smooth_loss = total_smooth_loss / num_samples if num_samples > 0 else 0.0

        avg_pos_mse = total_pos_se / num_pos if num_pos > 0 else 0.0
        avg_neg_mse = total_neg_se / num_neg if num_neg > 0 else 0.0

        self.test_losses.append(avg_loss)
        self.val_force_losses.append(avg_force_loss)
        self.val_defl_losses.append(avg_defl_loss)
        self.val_smooth_losses.append(avg_smooth_loss)


        self.val_pos_defl_mse.append(avg_pos_mse)
        self.val_neg_defl_mse.append(avg_neg_mse)
        
        print(
            f'Epoch {epoch+1}/{self.args.epochs}, '
            f'Validation Total: {avg_loss:.4f}, '
            f'Force: {avg_force_loss:.4f},    '
            f'Deltaz: {avg_defl_loss:.4f},    '
            f'Smooth: {avg_smooth_loss:.4f},    '
            f'Pos: {avg_pos_mse:.4f}, '
            f'Neg: {avg_neg_mse:.4f}', sep="   "
        
        )

        with open(save_path_val, 'w') as f:
            for epoch, loss in enumerate(self.test_losses, 1):
                f.write(f'{epoch},{loss}\n')
                
        with open(save_path_val_deltaz, 'w') as f:
            for epoch, loss in enumerate(self.val_defl_losses, 1):
                f.write(f'{epoch},{loss}\n')
                
        with open(save_path_val_force, 'w') as f:
            for epoch, loss in enumerate(self.val_force_losses, 1):
                f.write(f'{epoch},{loss}\n')

    def plot_losses(self):
        plt.figure()
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.test_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Training and Validation Loss over Epochs')
        plt.savefig(f'figures 2026 {month_day}/{folder_num}/loss_curve.png')
        plt.close()

    def test(self):
        self.model.eval()
        total_loss = 0
        num_samples = 0
        total_smooth_loss = 0
        all_outputs_force = []
        all_outputs_defl = []
        all_labels_force = []
        all_labels_defl = []

        with torch.no_grad():
            test_iter = self.test_loader if not isinstance(self.test_loader, list) else self.test_loader

            for data in test_iter:
                data = data.to(self.device)

                # Forward pass (multi-head)
                force_pred, defl_pred = self.forward_pass(data)

                loss, _, _, _, _, force_target, defl_target, weights = self._balanced_masked_loss(
                    force_pred, defl_pred, data, update_balance=False
                )
                smooth_loss = self._smoothness_loss(defl_pred, data.edge_index)
                loss = loss + self.smooth_lambda * smooth_loss
                supervised_nodes = weights.sum().item()
                num_samples += supervised_nodes
                total_smooth_loss += smooth_loss.item() * supervised_nodes
                total_loss += loss.item() * supervised_nodes

                # Store outputs for further analysis
                all_outputs_force.append(force_pred.cpu())
                all_outputs_defl.append(defl_pred.cpu())
                all_labels_force.append(force_target.cpu())
                all_labels_defl.append(defl_target.cpu())

        avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
        avg_smooth_loss = total_smooth_loss / num_samples if num_samples > 0 else 0.0
        print(f'Test Loss: {avg_loss:.4f} | Smooth: {avg_smooth_loss:.4f}')

        
        
        
        
        # Concatenate outputs and labels per head
        outputs_force = torch.cat(all_outputs_force, dim=0)
        outputs_defl  = torch.cat(all_outputs_defl, dim=0)
        labels_force  = torch.cat(all_labels_force, dim=0)
        labels_defl   = torch.cat(all_labels_defl, dim=0)

        # Convert to numpy arrays
        outputs_force_np = outputs_force.numpy()
        outputs_defl_np  = outputs_defl.numpy()
        labels_force_np  = labels_force.numpy()
        labels_defl_np   = labels_defl.numpy()

        # Reverse normalization
        if self.args.label_type == 'fz':
            outputs_inv = self.fz_scaler.inverse_transform(outputs_np)
            labels_inv = self.fz_scaler.inverse_transform(labels_np)
            label_name = 'fz'

            # Calculate R^2 score
            r2 = r2_score(labels_inv, outputs_inv)
            print(f'R^2 Score ({label_name}): {r2:.4f}')
            
            f = open(f'figures 2026 {month_day}/{folder_num}/R^2 Score ({label_name}): {r2:.4f}.txt', "w")
            f.write(f'R^2 Score ({label_name}): {r2:.4f}')
            f.close()

            # Calculate MAE
            mae = mean_absolute_error(labels_inv, outputs_inv)
            print(f'Mean Absolute Error ({label_name}): {mae:.4f}')

            # Plot predictions vs. ground truth
            plt.figure()
            plt.scatter(labels_inv, outputs_inv, alpha=0.5)
            plt.xlabel('Ground Truth')
            plt.ylabel('Predictions')
            plt.title(f'Predictions vs Ground Truth ({label_name})')
            # Add y = x line
            min_val = min(labels_inv.min(), outputs_inv.min())
            max_val = max(labels_inv.max(), outputs_inv.max())
            plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
            plt.savefig(f'figures 2026 {month_day}/{folder_num}/pred_vs_gt_{label_name}.png')
            plt.close()

            # Plot label and prediction distributions over indices
            plt.figure()
            plt.plot(labels_inv, label='Ground Truth')
            plt.plot(outputs_inv, label='Predictions')
            plt.xlabel('Sample Index')
            plt.ylabel(f'{label_name} Value')
            plt.title(f'Label and Prediction Distribution ({label_name})')
            plt.legend()
            plt.savefig(f'figures 2026 {month_day}/{folder_num}/label_pred_distribution_{label_name}.png')
            plt.close()

        elif self.args.label_type == 'deltaz':
            outputs_inv = self.deltaz_scaler.inverse_transform(outputs_np)
            labels_inv = self.deltaz_scaler.inverse_transform(labels_np)
            label_name = 'deltaz'

            # Calculate R^2 score
            r2 = r2_score(labels_inv, outputs_inv)
            print(f'R^2 Score ({label_name}): {r2:.4f}')
            
            f = open(f'figures 2026 {month_day}/{folder_num}/R^2 Score ({label_name}): {r2:.4f}.txt', "w")
            f.write(f'R^2 Score ({label_name}): {r2:.4f}')
            f.close()

            # Calculate MAE
            mae = mean_absolute_error(labels_inv, outputs_inv)
            print(f'Mean Absolute Error ({label_name}): {mae:.4f}')
            
            f = open(f'figures 2026 {month_day}/{folder_num}/Mean Absolute Error ({label_name}): {mae:.4f}.txt', "w")
            f.write(f'Mean Absolute Error ({label_name}): {mae:.4f}')
            f.close()

            # Plot predictions vs. ground truth
            plt.figure()
            plt.scatter(labels_inv, outputs_inv, alpha=0.5)
            plt.xlabel('Ground Truth')
            plt.ylabel('Predictions')
            plt.title(f'Predictions vs Ground Truth ({label_name})')
            # Add y = x line
            min_val = min(labels_inv.min(), outputs_inv.min())
            max_val = max(labels_inv.max(), outputs_inv.max())
            plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
            plt.savefig(f'figures 2026 {month_day}/{folder_num}/pred_vs_gt_{label_name}.png')
            plt.close()

            # Plot label and prediction distributions over indices
            plt.figure()
            plt.plot(labels_inv, label='Ground Truth')
            plt.plot(outputs_inv, label='Predictions')
            plt.xlabel('Sample Index')
            plt.ylabel(f'{label_name} Value')
            plt.title(f'Label and Prediction Distribution ({label_name})')
            plt.legend()
            plt.savefig(f'figures 2026 {month_day}/{folder_num}/label_pred_distribution_{label_name}.png')
            plt.close()
            
            print(f"Labels Inv Deltaz: min={labels_inv.min()}, max={labels_inv.max()}")
            print(f"Outputs Inv Deltaz: min={outputs_inv.min()}, max={outputs_inv.max()}")

        elif self.args.label_type == 'both':

            outputs_inv_fz = self.fz_scaler.inverse_transform(outputs_force_np)
            outputs_inv_deltaz = self.inverse_transform_deltaz(outputs_defl_np)

        
            labels_inv_fz = self.fz_scaler.inverse_transform(labels_force_np)
            labels_inv_deltaz = self.inverse_transform_deltaz(labels_defl_np)

            
            label_name = 'both'

            # Calculate R^2 scores
            r2_fz = r2_score(labels_inv_fz, outputs_inv_fz)
            r2_deltaz = r2_score(labels_inv_deltaz, outputs_inv_deltaz)
            print(f'R^2 Score (fz): {r2_fz:.4f}')
            
            f = open(f'figures 2026 {month_day}/{folder_num}/R^2 Score (fz): {r2_fz:.4f}.txt', "w")
            f.write(f'R^2 Score (fz): {r2_fz:.4f}')
            f.close()                   
            
            print(f'R^2 Score (deltaz): {r2_deltaz:.4f}')
            
            f = open(f'figures 2026 {month_day}/{folder_num}/R^2 Score (deltaz): {r2_deltaz:.4f}.txt', "w")
            f.write(f'R^2 Score (deltaz): {r2_deltaz:.4f}')
            f.close()

            # Calculate MAE
            mae_fz = mean_absolute_error(labels_inv_fz, outputs_inv_fz)
            mae_deltaz = mean_absolute_error(labels_inv_deltaz, outputs_inv_deltaz)
            print(f'Mean Absolute Error (fz): {mae_fz:.4f}')
            f = open(f'figures 2026 {month_day}/{folder_num}/Mean Absolute Error (fz): {mae_fz:.4f}.txt', "w")
            f.write(f'Mean Absolute Error (fz): {mae_fz:.4f}')
            f.close()
            
            print(f'Mean Absolute Error (deltaz): {mae_deltaz:.4f}')
            f = open(f'figures 2026 {month_day}/{folder_num}/Mean Absolute Error (deltaz): {mae_deltaz:.4f}.txt', "w")
            f.write(f'Mean Absolute Error (deltaz): {mae_deltaz:.4f}')
            f.close()

            # Plot predictions vs. ground truth for deltaz
            plt.figure()
            plt.scatter(labels_inv_deltaz, outputs_inv_deltaz, alpha=0.5)
            plt.xlabel('Ground Truth deltaz')
            plt.ylabel('Predictions deltaz')
            plt.title('Predictions vs Ground Truth (deltaz)')
            # Add y = x line
            min_val = min(labels_inv_deltaz.min(), outputs_inv_deltaz.min())
            max_val = max(labels_inv_deltaz.max(), outputs_inv_deltaz.max())
            plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
            plt.savefig(f'figures 2026 {month_day}/{folder_num}/pred_vs_gt_deltaz.png')
            plt.close()

            # Plot predictions vs. ground truth for fz
            plt.figure()
            plt.scatter(labels_inv_fz, outputs_inv_fz, alpha=0.5)
            plt.xlabel('Ground Truth fz')
            plt.ylabel('Predictions fz')
            plt.title('Predictions vs Ground Truth (fz)')
            # Add y = x line
            min_val = min(labels_inv_fz.min(), outputs_inv_fz.min())
            max_val = max(labels_inv_fz.max(), outputs_inv_fz.max())
            plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
            plt.savefig(f'figures 2026 {month_day}/{folder_num}/pred_vs_gt_fz.png')
            plt.close()

            # Plot label and prediction distributions over indices for deltaz
            plt.figure()
            plt.plot(labels_inv_deltaz, label='Ground Truth deltaz')
            plt.plot(outputs_inv_deltaz, label='Predictions deltaz')
            plt.xlabel('Sample Index')
            plt.ylabel('deltaz Value')
            plt.title('Label and Prediction Distribution (deltaz)')
            plt.legend()
            plt.savefig(f'figures 2026 {month_day}/{folder_num}/label_pred_distribution_deltaz.png')
            plt.close()

            # Plot label and prediction distributions over indices for fz
            plt.figure()
            plt.plot(labels_inv_fz, label='Ground Truth fz')
            plt.plot(outputs_inv_fz, label='Predictions fz')
            plt.xlabel('Sample Index')
            plt.ylabel('fz Value')
            plt.title('Label and Prediction Distribution (fz)')
            plt.legend()
            plt.savefig(f'figures 2026 {month_day}/{folder_num}/label_pred_distribution_fz.png')
            plt.close()
            
            print(f"Labels Inv Deltaz: min={labels_inv_deltaz.min()}, max={labels_inv_deltaz.max()}")
            print(f"Outputs Inv Deltaz: min={outputs_inv_deltaz.min()}, max={outputs_inv_deltaz.max()}")
            
            print(f"Labels Inv Forcez: min={labels_inv_fz.min()}, max={labels_inv_fz.max()}")
            print(f"Outputs Inv Forcez: min={outputs_inv_fz.min()}, max={outputs_inv_fz.max()}")
            
            
        else:
            raise ValueError(f"Unknown label type: {self.args.label_type}")
        
  
    
    def forward_pass(self, data, return_attention=False):
        if return_attention:
            out = self.model(
                data.x,
                data.edge_index,
                data.edge_attr,
                return_attention=True
            )
        else:
            out = self.model(
                data.x,
                data.edge_index,
                data.edge_attr
            )
        return out
    
    def infer_with_attention(self, data, reduce_heads='mean', reduce_hops='mean'):
        self.model.eval()
        data = data.to(self.device)

        self.model.enable_attention_logging(True)

        with torch.no_grad():
            force_pred, defl_pred, attention_data = self.forward_pass(
                data,
                return_attention=True
            )

        node_attention = self.model.aggregate_attention_to_nodes(
            attention_data=attention_data,
            reduce_heads=reduce_heads,
            reduce_hops=reduce_hops
        )

        self.model.enable_attention_logging(False)

        return {
            'force_pred': force_pred,
            'defl_pred': defl_pred,
            'attention_data': attention_data,
            'node_attention': node_attention
        }


def main():
    args = parameter_parser()


    set_seed(42)

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    

    # Load train dataset
    train_dataset = DsifGeometryPred(
        root=args.root,
        mode=args.mode,  # Use the mode specified in args
        label_type=args.label_type,
        edge_norm_method=args.edge_norm_method
    )

    # Load test dataset
    test_dataset = DsifGeometryPred(
        root=args.root,
        mode='pretest',  # Assuming 'pretest' is for testing
        label_type=args.label_type,
        edge_norm_method=args.edge_norm_method
    )

    # Prepare data loaders for training
    train_mini_batches = []

    # Process training dataset
    for data in train_dataset:
        data = data.to(device)
        if args.use_subgraph_sampling:
            # Use subgraph sampling for mini-batch training
            mini_batches = create_mini_batches(data, args.batch_size)
            train_mini_batches.extend(mini_batches)
        elif args.use_cluster:
            # Use ClusterData and ClusterLoader for mini-batch training
            from torch_geometric.data import ClusterData, ClusterLoader
            cluster_data = ClusterData(data, num_parts=args.num_parts, recursive=False)
            cluster_loader = ClusterLoader(cluster_data, batch_size=args.batch_size, shuffle=True)
            for batch in cluster_loader:
                batch = batch.to(device)
                train_mini_batches.append(batch)
        else:
            train_mini_batches.append(data)

    # Optionally shuffle the mini-batches
    if args.shuffle_batches:
        from random import shuffle
        shuffle(train_mini_batches)

    train_loader = train_mini_batches

    # Prepare test loader
    test_loader = []

    # Process test dataset
    for data in test_dataset:
        data = data.to(device)
        # Use full graph for testing
        test_loader.append(data)

    # Get input dimension, output dimension
    sample_data = train_dataset[0]
    in_channels = sample_data.x.size(1)
    out_channels = sample_data.y.size(1) if sample_data.y.dim() > 1 else 1

    # Initialize model
    if args.model == 'MixHop':
        model = MixHop_Model(args, in_channels, args.hid_channels, out_channels)
    elif args.model == 'DeeperGCN':
        model = DeeperGCN(args, in_channels, args.hid_channels, out_channels)
    elif args.model == 'GT':
        model = GT_Model(args, in_channels, args.hid_channels, out_channels)
    elif args.model == 'DAGNN':
        model = DAGNN_Model(args, in_channels, args.hid_channels, out_channels)
    elif args.model == 'Aero-GNN':
        model = AERO_GNN_Model(args, in_channels, args.hid_channels, out_channels)
    elif args.model == 'GAT-v2':
        model = GAT_v2_Model(args, in_channels, args.hid_channels, out_channels)
    elif args.model == 'GAT-v2-Res':
        model = GAT_v2_Res_Model(args, in_channels, args.hid_channels, out_channels)
    elif args.model == 'GAT-v2-Res-Alt':
        model = GAT_v2_Res_Model_Alt(args, in_channels, args.hid_channels, out_channels)
    elif args.model == 'GAT':
        model = GAT_Model(args, in_channels, args.hid_channels, out_channels)
    elif args.model == 'ADGN':
        model = ADGN_Model(args, in_channels, args.hid_channels, out_channels)
    elif args.model == 'GCNII':
        model = GCNII_Model(args, in_channels, args.hid_channels, out_channels)
    elif args.model == 'GPR-GNN':
        model = GPR_GNN_Model(args, in_channels, args.hid_channels, out_channels)
    else:
        raise ValueError(f"Model {args.model} not recognized.")

    model = model.to(device)

    # Load pre-trained model if specified
    if args.load_model is not None:
        model.load_state_dict(torch.load(args.load_model))
        print(f"Loaded model from {args.load_model}")

    # Initialize trainer
    trainer = Trainer(args, model, train_loader, test_loader, device)

    # Save the run configuration alongside the other experiment artifacts.
    run_dir = f'figures 2026 {month_day}/{folder_num}'
    training_start = datetime.now()
    save_hyperparameters(args, run_dir)
    save_run_metadata(args, run_dir, training_start=training_start)

    # Train and test the model
    trainer.train()
    trainer.test()
    training_end = datetime.now()
    save_run_metadata(args, run_dir, training_start=training_start, training_end=training_end)

    trainer.plot_losses()

    # Save the model if requested
    if args.save_model:
        torch.save(model.state_dict(), f'figures 2026 {month_day}/{folder_num}/pretrained_model.pth')
        print("Model saved as 'pretrained_model.pth' in proper directory")

if __name__ == "__main__":
    main()
    
