import os
import glob
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch_geometric.nn as geom_nn
from torch_geometric.data import Data, Dataset, DataLoader,DataListLoader
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import r2_score
import torch
from sklearn.model_selection import train_test_split
from torch.nn import BatchNorm1d,ReLU
from torch_geometric.nn import TopKPooling,SAGEConv,Linear,GCNConv,GATConv, GATv2Conv
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
import torch.nn.functional as F
import time
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import sys
import networkx as nx
from scipy.spatial import cKDTree
import os.path as osp
import joblib


import trimesh
import random
from torch_geometric.utils import to_networkx
from mpl_toolkits.mplot3d import Axes3D
from torch_geometric.utils import subgraph

import alphashape
from scipy.spatial import Delaunay
from shapely.geometry import Polygon, Point
from collections import defaultdict


dir_data = '/home/dqs2771/Graph_Modeling/Graph_DSIF_Modeling/Machina_Labs_Data/Sinas_Legacy/deltaz/NU_data/NU_DATA_061826_brett'
rotation_index = 0
no_deltaz = 0
        


def load_csv_by_id(dir_data, NU_DATA_ID, dsif_id):
    pattern = os.path.join(
        dir_data,
        f'NU_Dataset{NU_DATA_ID}/GNN_DATA/*{dsif_id}.csv'
    )
    files = glob.glob(pattern)
    
    if not files:
        raise FileNotFoundError(f"No file ending with {dsif_id}.csv found")
    return pd.read_csv(files[0])


def load_csv_mesh_by_id(dir_data, NU_DATA_ID, dsif_id):
    pattern = os.path.join(
        dir_data,
        f'NU_Dataset{NU_DATA_ID}/GNN_DATA/*{dsif_id}Triangles.csv'
    )
    files = glob.glob(pattern)
    
    if not files:
        raise FileNotFoundError(f"No file ending with {dsif_id}Triangles.csv found")
    return pd.read_csv(files[0])

    

def rotate_xy(points, angle):
    # Convert angle from degrees to radians
    angle_rad = np.deg2rad(angle)

    # Rotation matrix around the z-axis
    R_z = np.array([
        [np.cos(angle_rad), -np.sin(angle_rad), 0],
        [np.sin(angle_rad), np.cos(angle_rad), 0],
        [0, 0, 1]
    ])

    # Apply the rotation to each point
    rotated_points = points @ R_z.T

    return rotated_points

def normalize(df, NU_DATA_ID, dsif_id, rotation_index, no_deltaz):

    if no_deltaz == 0:
        forming_id = df['FormingIDX'].values.reshape(-1, 1)
        zero_indexes = np.where(forming_id == 0)[0]
        fz = df['fz'].values.reshape(-1, 1)
        fz[zero_indexes] = 0
        df['fz'] = fz
    return df

def load_dsifdat(dir_data, dsif_id):

    NU_DATA_ID = (dsif_id - 1) // 5 + 1
    local_dsif_id = (dsif_id - 1) % 5 + 1

    print(NU_DATA_ID)

    inp_feat = load_csv_by_id(dir_data, NU_DATA_ID, local_dsif_id)
    
    return inp_feat, NU_DATA_ID


def create_graph_with_nodes(coordinates):
    G = nx.DiGraph()
    for i, coord in enumerate(coordinates):
        G.add_node(i, pos=coord)
    return G

class DsifGeometryPred(Dataset):
    def __init__(self, root, mode='pretrain', label_type='both', edge_norm_method='default',
                 transform=None, pre_transform=None):
        self.root = root  # Assign self.root before calling super().__init__()
        
        self.deltaz_scaling_mode = 'single'   # options: 'single', 'signed'
        
        # When using the raw xyz positions to make the graph
        self.sequence_threshold = 12     # Distance threshold for sequence edges
        self.knn_threshold = 1           # Distance threshold for kNN edges
        self.k = 3                       # Number of nearest neighbors

        ## What the latest model was trained on
#         self.dsif_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 46]
        
        # Test geometry - ABOWL (5) - FUNNEL (6) - BIRD (7) - Triangle (8) - Machina (9) - Hexagon (11)
#         self.dsif_ids = [21,22,23,24,25, 26,27,28,29,30, 31, 36, 41,42, 51]

        # ALL Geometry Considered
        self.dsif_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,22,23,24,25, 36,37,38,39,40, 46, 51, 56, 57]


        self.mode = mode                 # Mode ('pretrain', 'pretest', 'tl_train', 'tl_test')
        
        self.label_type = label_type     # Label type ('fz', 'deltaz', 'both')
        self.edge_norm_method = edge_norm_method  # Edge normalization method
        
        # Correct assignment of self.label_types
        if self.label_type == 'both':
            self.label_types = ['fz', 'deltaz']
        elif self.label_type in ['fz', 'deltaz']:
            self.label_types = [self.label_type]
        else:
            raise ValueError("Invalid label_type. Must be 'fz', 'deltaz', or 'both'.")
        
        print(f"label_type: {self.label_type}, self.label_types: {self.label_types}")

        # Initialize scalers to None
        self.fz_scaler      = None
        self.deltaz_scaler  = None
        
        self.xyz1_path_scaler = None
        
        # Set split and valid_dsif_ids based on mode
        if self.mode == 'pretrain':
            self.split = 'train'
            self.valid_dsif_ids = [i for i in self.dsif_ids if i != self.dsif_ids[-1]]
        elif self.mode in ['pretest', 'tl_test']:
            self.split = 'test'
            self.valid_dsif_ids = [self.dsif_ids[-1]]
        elif self.mode == 'tl_train':
            self.split = 'train'
            self.valid_dsif_ids = [self.dsif_ids[-1]]
        else:
            self.split = 'train'
            self.valid_dsif_ids = []
            
        print(self.mode)
        print(self.valid_dsif_ids)
        #time.sleep(3)  # Wait for 3 seconds

        super(DsifGeometryPred, self).__init__(root, transform, pre_transform)
        
    @property
    def raw_file_names(self):
        return [f'updated_algn3_dataset{dsif_id}.csv' for dsif_id in self.dsif_ids] # is never used

    @property
    def processed_file_names(self):
        # Only include the processed files for the current mode
        return [f'dsif_graph_{dsif_id}_{self.split}.pt' for dsif_id in self.valid_dsif_ids]

    def download(self):
        pass
        
    def process(self):
        # Load or fit scalers before processing
        self.load_scalers()


        if not self.fz_scaler or not self.deltaz_scaler or not self.xyz1_path_scaler:
            print("Scalers not found. Fitting and saving scalers...")
            self.fit_and_save_scalers()

        for dsif_id in self.valid_dsif_ids:
            print(f"Processing simulation {dsif_id}!")
            
            # Load and normalize the data (it say normalize but actually you are rotating the data)
            dat, NU_DATA_ID = load_dsifdat(dir_data, dsif_id)
            
            # dat = normalize(dat, NU_DATA_ID, dsif_id, rotation_index, no_deltaz)

            # Normalize labels using the fitted scaler
            dat = self.normalize_lbl(dat, no_deltaz)

            # Get data subset based on mode
            dat_subset = self.get_dat_subset(dat)

            # Extract labels from normalized data
            if no_deltaz == 0:
                label = self.get_label(dat_subset)

            # Convert labels to tensors
            if no_deltaz == 0:
                label = torch.tensor(label, dtype=torch.float)

            # Print label statistics after normalization
            
            # Note that the '..._path_norm' features do not begin normalized, they are to be normalized.            
            if no_deltaz == 0:
                print(f"Data index {dsif_id} - Label stats after normalization:")
                if 'fz' in self.label_types:
                    print(f"  fz - min: {label[:, 0].min()}, max: {label[:, 0].max()}")
                if 'deltaz' in self.label_types:
                    deltaz_idx = 1 if 'fz' in self.label_types else 0
                    print(f"  deltaz - min: {label[:, deltaz_idx].min()}, max: {label[:, deltaz_idx].max()}")

            node_feat = dat_subset[['x1_path_norm','y1_path_norm','z1_path_norm', 'Nx1_path', 'Ny1_path', 'Nz1_path', 'x_cur', 'y_cur', 'mean_cur', 'FormingIDX']].values

            pos = dat_subset[['x1_path_norm', 'y1_path_norm', 'z1_path_norm']].values

            node_feat = torch.tensor(node_feat, dtype=torch.float)
            pos = torch.tensor(pos, dtype=torch.float)
            
            
            pos_raw = dat_subset[['x1_path_norm', 'y1_path_norm', 'z1_path_norm']].values
            pos_raw = torch.tensor(pos_raw, dtype=torch.float)
            
            coord_xyz = dat_subset[['x1_path_norm', 'y1_path_norm', 'z1_path_norm']].values
            
            coord_xyz = np.array([(row[0], row[1], row[2]) for row in coord_xyz])
            print(len(coord_xyz))

            
            # Create the graph and add nodes
            G = create_graph_with_nodes(coord_xyz)
            
            
            ################# MAIN LOADER BELOW #######################
            
            local_dsif_id = (dsif_id - 1) % 5 + 1
            df_mesh = load_csv_mesh_by_id(dir_data, NU_DATA_ID, local_dsif_id)
            
            # ---------------- NEW (BELOW) -----------------
            index_tri = df_mesh[['Triangle Vertex 1', 'Triangle Vertex 2', 'Triangle Vertex 3']].values
            index_tri = np.array([(row[0], row[1], row[2]) for row in index_tri])

            # Convert to 0-based indices
            index_tri = index_tri - 1  

            # Available nodes (flatten since .values gives Nx1)
            avail_nodes = set(dat_subset["node_index"].values.flatten())

            for tri in index_tri:
                a, b, c = tri

                # Only add if ALL nodes exist in avail_nodes
                if {a, b, c}.issubset(avail_nodes):
                    # Forward direction
                    G.add_edge(a, b)
                    G.add_edge(b, c)
                    G.add_edge(c, a)
                    
                    # Backword direction
                    G.add_edge(b, a)
                    G.add_edge(c, b)
                    G.add_edge(a, c)
                    
            edge_index_list = list(G.edges)

            node_index_global = dat_subset["node_index"].values
            global_to_local = {g: i for i, g in enumerate(node_index_global)}

            # Re-map edges
            edge_index_list_local = []
            for u, v in edge_index_list:
                if u in global_to_local and v in global_to_local:
                    edge_index_list_local.append((global_to_local[u], global_to_local[v]))

            # Convert to tensor
            edge_index = torch.tensor(edge_index_list_local, dtype=torch.long).t().contiguous()
    
    
            print("this is the shape of edge index", edge_index.shape)
            edge_pos = pos_raw[edge_index]  # [2, num_edges, 3]
            
            p0 = edge_pos[0]
            p1 = edge_pos[1]

            edge_vec = p0 - p1  # [num_edges, 3]

            dx = edge_vec[:, 0]
            dy = edge_vec[:, 1]
            dz = edge_vec[:, 2]

            # Full 3D edge distance
            edge_dis = torch.sqrt(dx**2 + dy**2 + dz**2 + 1e-8)

            # XY projected distance
            edge_xy_dis = torch.sqrt(dx**2 + dy**2 + 1e-8)

            # Signed angle relative to XY plane, in radians
            edge_angle = torch.atan2(dz, edge_xy_dis)
#             edge_angle = edge_angle * 180.0 / torch.pi
            edge_angle = ((edge_angle * 10) ** 2)


            # Optional scaling for edge distance, same as before
            edge_dis = ((edge_dis * 1000) ** 2)

            # Use angle instead of z-height difference
            # Shape: [num_edges, 2]
            edge_attr = torch.stack([
                edge_dis,
                edge_angle
            ], dim=1)
           
            # Create the PyTorch Geometric Data object
            if no_deltaz == 0:
                data = Data(
                    x=node_feat,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    pos=pos,
                    y=label
                )
            else:
                data = Data(
                    x=node_feat,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    pos=pos
                )

            self.save_graph_data(dsif_id, data)
            print(dsif_id)
        
    def fit_and_save_scalers(self):
        all_fz = []
        all_deltaz = []
        all_xyz = []
        all_curv = []

        for dsif_id in self.dsif_ids:
            print(f"Collecting labels from simulation {dsif_id} for scaler fitting!")
            dat, NU_DATA_ID = load_dsifdat(dir_data, dsif_id)
            
            if 'fz' in dat.columns:
                all_fz.append(dat['fz'].values)

            if 'deltaz' in dat.columns:
                all_deltaz.append(dat['deltaz'].values)
            
            #####################
            
            if all(col in dat.columns for col in ['x1_path_norm', 'y1_path_norm', 'z1_path_norm']):
                xyz = np.concatenate([
                    dat['x1_path_norm'].values.reshape(-1, 1),
                    dat['y1_path_norm'].values.reshape(-1, 1),
                    dat['z1_path_norm'].values.reshape(-1, 1)
                ], axis=0)
                all_xyz.append(xyz)
            
            #####################
            
            if all(col in dat.columns for col in ['x_cur', 'y_cur', 'mean_cur']):
                curv = np.concatenate([
                    dat['x_cur'].values.reshape(-1, 1),
                    dat['y_cur'].values.reshape(-1, 1),
                    dat['mean_cur'].values.reshape(-1, 1)
                ], axis=0)
                all_curv.append(curv)
            else:
                print("Please ensure column names for 'CURVATURE' are listed as: 'x_cur', 'y_cur', and 'mean_cur' respectively") 
                      
        ##############################
                
        if all_fz and 'fz' in self.label_types:
            all_fz = np.concatenate(all_fz).reshape(-1, 1)
            self.fz_scaler = MinMaxScaler()
            self.fz_scaler.fit(all_fz)
            print(f"Fitted fz_scaler with data_min_: {self.fz_scaler.data_min_}, data_max_: {self.fz_scaler.data_max_}")
            
        if all_deltaz and 'deltaz' in self.label_types:
            all_deltaz = np.concatenate(all_deltaz).reshape(-1, 1)

            if self.deltaz_scaling_mode == 'single':
                scale = np.max(np.abs(all_deltaz))
                scale = scale if scale > 0 else 1.0

                self.deltaz_scaler = {
                    'mode': 'single',
                    'scale': float(scale)
                }

                print(f"[Single] deltaz scale: {scale}")

            elif self.deltaz_scaling_mode == 'signed':
                neg_vals = all_deltaz[all_deltaz < 0]
                pos_vals = all_deltaz[all_deltaz > 0]

                neg_scale = np.abs(np.min(neg_vals)) if len(neg_vals) > 0 else 1.0
                pos_scale = np.max(pos_vals) if len(pos_vals) > 0 else 1.0

                neg_scale = neg_scale if neg_scale > 0 else 1.0
                pos_scale = pos_scale if pos_scale > 0 else 1.0

                self.deltaz_scaler = {
                    'mode': 'signed',
                    'neg_scale': float(neg_scale),
                    'pos_scale': float(pos_scale)
                }

                print(f"[Signed] neg_scale: {neg_scale}, pos_scale: {pos_scale}")
            
        ##############################
        if all_xyz:
            all_xyz = np.concatenate(all_xyz, axis=0).reshape(-1, 1)
            xyz_scale = np.max(np.abs(all_xyz))
            xyz_scale = xyz_scale if xyz_scale > 0 else 1.0

            self.xyz1_path_scaler = {
                'mode': 'single',
                'scale': float(xyz_scale)
            }

            print(f"Fitted xyz1_path_scaler with max_abs_scale: {xyz_scale}")
        
        #############################
        
        if all_curv:
            all_curv = np.concatenate(all_curv, axis=0).reshape(-1, 1)
            curv_scale = np.max(np.abs(all_curv))
            curv_scale = curv_scale if curv_scale > 0 else 1.0

            self.curv_scaler = {
                'mode': 'single',
                'scale': float(curv_scale)
            }

            print(f"Fitted curv_scaler with max_abs_scale: {curv_scale}")
        
        self.save_scalers()

    def get_dat_subset(self, dat):
        if self.mode == 'pretrain':
            return dat
        elif self.mode == 'pretest':
            range_node = round(0.5 * len(dat))
            return dat
        elif self.mode == 'tl_train':
            range_node = round(0.5 * len(dat))
            return dat.iloc[:range_node]
        elif self.mode == 'tl_test':
            range_node = round(0.5 * len(dat))
            return dat.iloc[range_node:]
        else:
            return dat

    def get_label(self, dat_subset):
        if self.label_type == 'fz':
            label = dat_subset[['fz']].values
        elif self.label_type == 'deltaz':
            label = dat_subset[['deltaz']].values
        elif self.label_type == 'both':
            label = dat_subset[['fz', 'deltaz']].values
        else:
            raise ValueError("Invalid label_type. Must be 'fz', 'deltaz', or 'both'.")
        return label
    
    
    
    def transform_deltaz(self, deltaz):
        scaler = self.deltaz_scaler

        if scaler['mode'] == 'single':
            return deltaz / scaler['scale']

        elif scaler['mode'] == 'signed':
            out = np.zeros_like(deltaz)

            neg_mask = deltaz < 0
            pos_mask = deltaz >= 0

            out[neg_mask] = deltaz[neg_mask] / scaler['neg_scale']
            out[pos_mask] = deltaz[pos_mask] / scaler['pos_scale']

            return out

    def transform_xyz(self, xyz):
        scaler = self.xyz1_path_scaler
        return xyz / scaler['scale']

    


    def normalize_lbl(self, df, no_deltaz):
        # applying the scaler to the df 


        if no_deltaz == 0:
            if 'fz' in self.label_types:
                if self.fz_scaler:
                    print(f"Before normalization - fz min: {df['fz'].min()}, max: {df['fz'].max()}")
                    df['fz'] = self.fz_scaler.transform(df[['fz']])
                    print(f"After normalization - fz min: {df['fz'].min()}, max: {df['fz'].max()}")
                else:
                    print("fz_scaler not found.")

            if 'deltaz' in self.label_types:
                if self.deltaz_scaler:
                    print(f"Before normalization - deltaz min: {df['deltaz'].min()}, max: {df['deltaz'].max()}")

                    deltaz = df['deltaz'].to_numpy().reshape(-1, 1)
                    df['deltaz'] = self.transform_deltaz(deltaz).flatten()

                    print(f"After normalization - deltaz min: {df['deltaz'].min()}, max: {df['deltaz'].max()}")


        
        ################################
        
        if self.xyz1_path_scaler:
            print(f"Before normalization - xyz min/max: "
                  f"x({df['x1_path_norm'].min()}, {df['x1_path_norm'].max()}), "
                  f"y({df['y1_path_norm'].min()}, {df['y1_path_norm'].max()}), "
                  f"z({df['z1_path_norm'].min()}, {df['z1_path_norm'].max()})")
            df['x1_path_norm'] = self.transform_xyz(df['x1_path_norm'].to_numpy().reshape(-1, 1)).flatten()
            df['y1_path_norm'] = self.transform_xyz(df['y1_path_norm'].to_numpy().reshape(-1, 1)).flatten()
            df['z1_path_norm'] = self.transform_xyz(df['z1_path_norm'].to_numpy().reshape(-1, 1)).flatten()
            print(f"After normalization - xyz min/max: "
                  f"x({df['x1_path_norm'].min()}, {df['x1_path_norm'].max()}), "
                  f"y({df['y1_path_norm'].min()}, {df['y1_path_norm'].max()}), "
                  f"z({df['z1_path_norm'].min()}, {df['z1_path_norm'].max()})")
        else:
            print("xyz1_path_scaler not found.")
        
        ################################
            
        if self.curv_scaler:
            print(f"Before normalization - curv min/max: "
                  f"x({df['x_cur'].min()}, {df['x_cur'].max()}), "
                  f"y({df['y_cur'].min()}, {df['y_cur'].max()}), "
                  f"mean({df['mean_cur'].min()}, {df['mean_cur'].max()})")
            df['x_cur'] = (df['x_cur'].to_numpy() / self.curv_scaler['scale']).flatten()
            df['y_cur'] = (df['y_cur'].to_numpy() / self.curv_scaler['scale']).flatten()
            df['mean_cur'] = (df['mean_cur'].to_numpy() / self.curv_scaler['scale']).flatten()
            print(f"After normalization - curv min/max: "
                  f"x({df['x_cur'].min()}, {df['x_cur'].max()}), "
                  f"y({df['y_cur'].min()}, {df['y_cur'].max()}), "
                  f"mean({df['mean_cur'].min()}, {df['mean_cur'].max()})")
        else:
            print("curv_scaler not found.")
            
        return df

    def save_scalers(self):
        scaler_path_fz = osp.join(self.processed_dir, 'fz_scaler.pkl')
        scaler_path_deltaz = osp.join(self.processed_dir, 'deltaz_scaler.pkl')
        
        scaler_path_xyz = osp.join(self.processed_dir, 'xyz1_path_scaler.pkl')
        scaler_path_curv = osp.join(self.processed_dir, 'curv_scaler.pkl')
        
        if self.fz_scaler:
            joblib.dump(self.fz_scaler, scaler_path_fz)
            print(f"Saved fz_scaler to {scaler_path_fz}")
        if self.deltaz_scaler:
            joblib.dump(self.deltaz_scaler, scaler_path_deltaz)
            print(f"Saved deltaz_scaler to {scaler_path_deltaz}")
        
        if self.xyz1_path_scaler:
            joblib.dump(self.xyz1_path_scaler, scaler_path_xyz)
            print(f"Saved xyz1_path_scaler to {scaler_path_xyz}")
                     
        if self.curv_scaler:
            joblib.dump(self.curv_scaler, scaler_path_curv)
            print(f"Saved curv_scaler to {scaler_path_curv}")
      
            
    def load_scalers(self):
        scaler_path_fz = osp.join(self.processed_dir, 'fz_scaler.pkl')
        scaler_path_deltaz = osp.join(self.processed_dir, 'deltaz_scaler.pkl')
        
        scaler_path_xyz = osp.join(self.processed_dir, 'xyz1_path_scaler.pkl')
        scaler_path_curv = osp.join(self.processed_dir, 'curv_scaler.pkl')

        if osp.exists(scaler_path_fz):
            self.fz_scaler = joblib.load(scaler_path_fz)
            print(f"Loaded fz_scaler from {scaler_path_fz}")
        else:
            self.fz_scaler = None
            
        if osp.exists(scaler_path_deltaz):
            self.deltaz_scaler = joblib.load(scaler_path_deltaz)
            print(f"Loaded deltaz_scaler from {scaler_path_deltaz}")
        else:
            self.deltaz_scaler = None
            
        if osp.exists(scaler_path_xyz):
            self.xyz1_path_scaler = joblib.load(scaler_path_xyz)
            print(f"Loaded xyz1_path_scaler from {scaler_path_xyz}")
        else:
            self.xyz1_path_scaler = None
                     
        if osp.exists(scaler_path_curv):
            self.curv_scaler = joblib.load(scaler_path_curv)
            print(f"Loaded curv_scaler from {scaler_path_curv}")
        else:
            self.curv_scaler = None


    def save_graph_data(self, dsif_id, data):
        data_file = osp.join(self.processed_dir, f'dsif_graph_{dsif_id}_{self.split}.pt')
        torch.save(data, data_file)
        print(f"Saved processed data to {data_file}")

    def len(self):
        return len(self.valid_dsif_ids)

    def get(self, idx):
        dsif_id = self.valid_dsif_ids[idx]
        data_file = osp.join(self.processed_dir, f'dsif_graph_{dsif_id}_{self.split}.pt')
        data = torch.load(data_file, weights_only=False)
        return data


def inverse_transform(preds, scaler):
    if scaler is not None:
        preds_np = preds.detach().cpu().numpy()
        preds_original = scaler.inverse_transform(preds_np)
        return torch.tensor(preds_original, dtype=preds.dtype, device=preds.device)
    else:
        return preds

pretraining_dataset = DsifGeometryPred(root='./', mode='pretrain', label_type='both', edge_norm_method='default')
pretest_dataset = DsifGeometryPred(root='./', mode='pretest', label_type='both', edge_norm_method='default')

# # Example usage
# print(f"Length of pretraining_dataset: {len(pretraining_dataset)}")
# print(f"Length of pretest_dataset: {len(pretest_dataset)}")

# # Accessing data samples
# print("Sample from pretraining_dataset:")
# print(pretraining_dataset[0])

# print("Sample from pretest_dataset:")
# print(pretest_dataset[0])
