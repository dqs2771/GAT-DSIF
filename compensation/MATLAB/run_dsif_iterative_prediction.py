#!/usr/bin/env python3
"""
Run iterative DSIF MATLAB + GNN prediction loop from the command line.

Example:
    python run_dsif_iterative_prediction.py --dsif-id 56 --nu-data-id 12 --num-iters 50
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

# Set this before torch initializes CUDA.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")

import joblib
import numpy as np
import pandas as pd
import torch

import matlab.engine

from dsif_gnn_dataobject_MATLAB import DsifGeometryPred
from gnn_models import AERO_GNN_Model


def infer_part_id(dsif_id: int, nu_data_id: int) -> int:
    """Map DSIF ID to dataset-local part ID."""
    if nu_data_id == 1:
        return dsif_id
    if nu_data_id == 2:
        return dsif_id - 5
    if nu_data_id == 3:
        return dsif_id - 10
    if nu_data_id == 4:
        return dsif_id - 15
    if nu_data_id == 5:
        return dsif_id - 20
    if nu_data_id == 6:
        return dsif_id - 25
    
    if nu_data_id == 7:
        return dsif_id - 30
    if nu_data_id == 8:
        return dsif_id - 35
    if nu_data_id == 9:
        return dsif_id - 40
    
    if nu_data_id == 11:
        return dsif_id - 50
    
    if nu_data_id == 12:
        return dsif_id - 55
    if nu_data_id == 13:
        return dsif_id - 60
    raise ValueError(f"Invalid NU_DATA_ID: {nu_data_id}")


def build_model_args() -> argparse.Namespace:
    """Build the model config expected by AERO_GNN_Model."""
    return argparse.Namespace(
        root="./",
        mode="pretest",
        label_type="both",
        edge_norm_method="default",
        edge_dim=2,
        model="Aero-GNN",
        device="cuda:1",
        epochs=3500,
        lr=0.000004,
        dr=0.001,
        dr_prop=0.001,
        dropout=0.0,
        add_dropout=0,
        hid_channels=128,
        num_layers=5,
        iterations=5,
        num_heads=2,
        lambd=1.0,
        alpha=0.1,
        lambd_l2=0,
        batch_size=4,
        use_cluster=False,
        use_subgraph_sampling=False,
        num_parts=10,
        shuffle_batches=False,
        save_model=True,
        load_model=None,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def delete_previous_graph(
    dsif_id: int,
    iteration: int,
    processed_dir: Path,
    backup_dir: Path,
) -> None:
    """Backup processed/dsif_graph_{dsif_id}_test.pt to backup_dir, then delete it."""
    file_path = processed_dir / f"dsif_graph_{dsif_id}_test.pt"

    if not file_path.exists():
        print(f"No previous file found: {file_path}")
        return

    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / f"{iteration}.pt"

    if backup_path.exists():
        n = 1
        while True:
            candidate = backup_dir / f"{iteration}_{n}.pt"
            if not candidate.exists():
                backup_path = candidate
                break
            n += 1

    shutil.copy2(file_path, backup_path)
    print(f"Backed up graph to: {backup_path}")

    file_path.unlink()
    print(f"Deleted previous file: {file_path}")


def copy_inputguess_to_temp(base_dir: Path, nu_data_id: int, part_id: int) -> None:
    """Copy initial InputGuess files into temp_loader."""
    input_dir = base_dir / f"NU_Dataset{nu_data_id}" / f"Part{part_id}" / "iterations" / "InputGuess"
    output_dir = base_dir / f"NU_Dataset{nu_data_id}" / f"Part{part_id}" / "iterations" / "temp_loader"
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename in ("Node_feat.csv", "Triangles.csv"):
        src = input_dir / filename
        dst = output_dir / filename
        if src.exists():
            shutil.copy2(src, dst)
            print(f"Copied {src} -> {dst}")
        else:
            print(f"File not found: {src}")


def copy_iteration_to_temp(base_dir: Path, nu_data_id: int, part_id: int, itr: int) -> None:
    """Copy Node_feat_{itr}.csv and Triangles_{itr}.csv into temp_loader."""
    input_dir = base_dir / f"NU_Dataset{nu_data_id}" / f"Part{part_id}" / "iterations"
    output_dir = input_dir / "temp_loader"
    output_dir.mkdir(parents=True, exist_ok=True)

    file_map = {
        f"Node_feat_{itr}.csv": "Node_feat.csv",
        f"Triangles_{itr}.csv": "Triangles.csv",
    }

    for src_name, dst_name in file_map.items():
        src = input_dir / src_name
        dst = output_dir / dst_name
        if src.exists():
            shutil.copy2(src, dst)
            print(f"Copied {src} -> {dst}")
        else:
            print(f"File not found: {src}")


def inverse_deltaz(deltaz_out: torch.Tensor, scaler_deltaz: Any) -> np.ndarray:
    """Inverse-transform deltaz for sklearn-style or custom dict scalers."""
    deltaz_np = deltaz_out.detach().cpu().numpy().reshape(-1, 1)

    if hasattr(scaler_deltaz, "inverse_transform"):
        return scaler_deltaz.inverse_transform(deltaz_np).flatten()

    if isinstance(scaler_deltaz, dict):
        mode = scaler_deltaz.get("mode")
        if mode == "single":
            return (deltaz_np * scaler_deltaz["scale"]).flatten()
        if mode == "signed":
            out_inv = np.zeros_like(deltaz_np)
            neg_mask = deltaz_np < 0
            pos_mask = ~neg_mask
            out_inv[neg_mask] = deltaz_np[neg_mask] * scaler_deltaz["neg_scale"]
            out_inv[pos_mask] = deltaz_np[pos_mask] * scaler_deltaz["pos_scale"]
            return out_inv.flatten()

    raise ValueError("Unknown deltaz_scaler type")


def gnn_model_predictor(
    model: torch.nn.Module,
    dsif_id: int,
    device: torch.device,
    processed_dir: Path,
    scaler_dir: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load the current processed graph and return deltaz and force-z predictions."""
    data_path = processed_dir / f"dsif_graph_{dsif_id}_test.pt"
    data = torch.load(data_path, weights_only=False).to(device)

    with torch.no_grad():
        out = model(data.x, data.edge_index, data.edge_attr)

    force_out, deltaz_out = out

    scaler_deltaz = joblib.load(scaler_dir / "deltaz_scaler.pkl")
    scaler_fz = joblib.load(scaler_dir / "fz_scaler.pkl")

    forcez_pred = scaler_fz.inverse_transform(
        force_out.detach().cpu().numpy().reshape(-1, 1)
    ).flatten()

    deltaz_pred = inverse_deltaz(deltaz_out, scaler_deltaz)
    return deltaz_pred, forcez_pred


def save_predictions(
    base_dir: Path,
    nu_data_id: int,
    part_id: int,
    dsif_id: int,
    itr: int,
    deltaz_pred: np.ndarray,
    forcez_pred: np.ndarray,
) -> None:
    """Save predictions to iterations/ and temp_loader_MATLAB/."""
    iteration_dir = base_dir / f"NU_Dataset{nu_data_id}" / f"Part{part_id}" / "iterations"
    temp_loader_dir = iteration_dir / "temp_loader_MATLAB"
    temp_loader_loop_dir = iteration_dir / "temp_loader_MATLAB_loop"

    iteration_dir.mkdir(parents=True, exist_ok=True)
    temp_loader_dir.mkdir(parents=True, exist_ok=True)
    temp_loader_loop_dir.mkdir(parents=True, exist_ok=True)

    delta_path = iteration_dir / f"deltaz_pred_{dsif_id}_{itr}.csv"
    forcez_path = iteration_dir / f"forcez_pred_{dsif_id}_{itr}.csv"

    pd.DataFrame(deltaz_pred).to_csv(delta_path, index=False, header=None)
    pd.DataFrame(forcez_pred).to_csv(forcez_path, index=False, header=None)

    temp_delta_path = temp_loader_dir / f"deltaz_pred_{dsif_id}.csv"
    pd.DataFrame(deltaz_pred).to_csv(temp_delta_path, index=False, header=None)

    print(f"Saved deltaz predictions to: {delta_path}")
    print(f"Saved forcez predictions to: {forcez_path}")
    print(f"Copied deltaz predictions to temp_loader_MATLAB: {temp_delta_path}")


def load_model(
    args: argparse.Namespace,
    device: torch.device,
    checkpoint_path: Path,
) -> torch.nn.Module:
    """Create dataset/model, load weights, and move model to device."""
    dataset = DsifGeometryPred(
        root=args.root,
        mode=args.mode,
        label_type=args.label_type,
        edge_norm_method=args.edge_norm_method,
    )
    sample_data = dataset[0]
    in_channels = sample_data.x.size(1)

    model = AERO_GNN_Model(args, in_channels, args.hid_channels, 2)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model.to(device)


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run iterative DSIF MATLAB + GNN prediction loop.")
    parser.add_argument("--dsif-id", type=int, default=56)
    parser.add_argument("--nu-data-id", type=int, default=12)
    parser.add_argument("--nu-dataset", type=str, default="NU_DATA_061826_brett")
    parser.add_argument("--script-dir", type=Path, default=Path("/home/dqs2771/Graph_Modeling/matlab_R2025b_Linux/code/brett_v3"))
    parser.add_argument("--base-root", type=Path, default=Path("NU_data"))
    parser.add_argument("--processed-dir", type=Path, default=Path("processed"))
    parser.add_argument("--scaler-dir", type=Path, default=Path("processed"))
    parser.add_argument("--graph-builder", type=str, default="dsif_gnn_dataobject_MATLAB.py")
    parser.add_argument("--fig-date", type=str, default="figures 2026 09-14")
    parser.add_argument("--sim-num", type=str, default="1")
    parser.add_argument("--num-iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--suppress-graph-builder-output", action="store_true", default=True)
    return parser.parse_args()


def main() -> int:
    cli = parse_cli()
    set_seed(cli.seed)

    dsif_id = cli.dsif_id
    nu_data_id = cli.nu_data_id
    part_id = infer_part_id(dsif_id, nu_data_id)
    base_dir = cli.base_root / cli.nu_dataset
    pt_dir = base_dir / f"NU_Dataset{nu_data_id}" / f"Part{part_id}" / "iterations" / "processed_graphs"

    device = torch.device(cli.device if torch.cuda.is_available() else "cpu")
    model_args = build_model_args()
    model_args.device = str(device)

    checkpoint_path = Path(cli.fig_date) / cli.sim_num / "pretrained_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    print(f"Using dsif_id={dsif_id}, NU_DATA_ID={nu_data_id}, part_id={part_id}")
    print(f"Using device: {device}")

    eng = matlab.engine.start_matlab()
    try:
        eng.addpath(str(cli.script_dir), nargout=0)
        eng.eval("Get_Input_CAD_debug", nargout=0)

        copy_inputguess_to_temp(base_dir, nu_data_id, part_id)
        delete_previous_graph(dsif_id, 0, cli.processed_dir, pt_dir)

        # This import/model load happens after MATLAB generates the initial graph inputs.
        model = load_model(model_args, device, checkpoint_path)

        # Initial prediction.
        deltaz_pred, forcez_pred = gnn_model_predictor(
            model, dsif_id, device, cli.processed_dir, cli.scaler_dir
        )
        save_predictions(base_dir, nu_data_id, part_id, dsif_id, 0, deltaz_pred, forcez_pred)

        for itr in range(1, cli.num_iters + 1):
            print(f"------------ Current Iteration {itr} ------------")

            if itr == 1:
                eng.eval("Get_Input_CAD_debug_3", nargout=0)
            else:
                eng.eval("Get_Input_CAD_debug_5", nargout=0)

            copy_iteration_to_temp(base_dir, nu_data_id, part_id, itr)
            delete_previous_graph(dsif_id, itr, cli.processed_dir, pt_dir)

            cmd = [sys.executable, cli.graph_builder]
            if cli.suppress_graph_builder_output:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                subprocess.run(cmd, check=True)

            deltaz_pred, forcez_pred = gnn_model_predictor(
                model, dsif_id, device, cli.processed_dir, cli.scaler_dir
            )
            save_predictions(base_dir, nu_data_id, part_id, dsif_id, itr, deltaz_pred, forcez_pred)

            eng.eval("Get_Input_CAD_debug_4", nargout=0)

    finally:
        try:
            eng.quit()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
