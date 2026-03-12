import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from rdkit import Chem
from Bio.PDB import PDBParser
from tqdm import tqdm
import warnings
import csv

# 导入配置
from configs import global_config as cfg

warnings.filterwarnings("ignore", category=UserWarning, module="Bio.PDB")

def identity_collate(batch):
    return batch[0]

class HybridDTIDataset(Dataset): 
    def __init__(self, dataframe: pd.DataFrame, path_config, csv_config):
        super().__init__()
        self.df = dataframe
        self.path_config = path_config
        self.csv_config = csv_config
        self.pdb_parser = PDBParser(QUIET=True)

    def __len__(self):
        return len(self.df)

    # --- 获取口袋残基 ---
    def _get_pocket_residues(self, csv_path):
        try:
            with open(csv_path, 'r') as f:
                lines = f.readlines()
            data_start = 0
            for i, line in enumerate(lines):
                if "rank" in line and "residue_ids" in line:
                    data_start = i
                    break
            if data_start >= len(lines): return None
            header = lines[data_start].strip().split(',')
            res_col_idx = -1
            for idx, col_name in enumerate(header):
                if "residue_ids" in col_name.strip():
                    res_col_idx = idx
                    break
            if res_col_idx == -1: return None
            if data_start + 1 >= len(lines): return None
            rank1_line = lines[data_start + 1].strip()
            parts = rank1_line.split(',')
            if len(parts) <= res_col_idx: return None
            res_str = parts[res_col_idx]
            pocket_res_ids = set()
            for item in res_str.strip().split():
                try:
                    rid = int(item.split('_')[0])
                    pocket_res_ids.add(rid)
                except:
                    pass
            if not pocket_res_ids: return None
            return pocket_res_ids
        except Exception:
            return None

    # --- 解析 PDB ---
    def _parse_pdb_filtered(self, pdb_path, pocket_res_ids=None):
        structure = self.pdb_parser.get_structure("prot", pdb_path)
        ca_pos_list = []
        valid_res_indices = [] 
        global_idx = 0 
        for residue in structure.get_residues():
            if residue.id[0] != ' ': continue 
            current_res_id = residue.id[1] 
            if pocket_res_ids is None or current_res_id in pocket_res_ids:
                if 'CA' in residue:
                    ca_pos_list.append(residue['CA'].get_coord())
                    valid_res_indices.append(global_idx)
            global_idx += 1 

        if not ca_pos_list:
            if pocket_res_ids is not None:
                return self._parse_pdb_filtered(pdb_path, pocket_res_ids=None)
            raise FileNotFoundError(f"No CA atoms in {pdb_path}")

        pos_tensor = torch.tensor(np.array(ca_pos_list), dtype=torch.float)
        z_tensor = torch.full((len(ca_pos_list),), 6, dtype=torch.long)
        return pos_tensor, z_tensor, valid_res_indices

    def _parse_sdf_drug(self, sdf_path: str):
        supplier = Chem.SDMolSupplier(sdf_path, removeHs=False)
        mol = next(supplier, None)
        if mol is None: raise FileNotFoundError(f"Bad SDF")
        conformer = mol.GetConformer(0)
        pos = torch.tensor(conformer.GetPositions(), dtype=torch.float)
        z = torch.tensor([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=torch.long)
        return pos, z

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        drug_id = str(row[self.csv_config.drug_id_col])
        protein_id = str(row[self.csv_config.protein_id_col])
        
        # 安全ID
        safe_prot_id = protein_id.replace("/", "_").replace(":", "_").replace("\\", "_")

        try:
            label = torch.tensor(float(row[self.csv_config.label_col]), dtype=torch.float).unsqueeze(0)
        except:
            label = torch.tensor(0.0, dtype=torch.float).unsqueeze(0)

        # === 1. PDB 智能搜索 ===
        pdb_name = f"{protein_id}.pdb"
        # 搜索根目录
        pdb_path_root = os.path.join(self.path_config.protein_pdb_dir, pdb_name)
        # 搜索子目录 (BindingDB 风格)
        pdb_path_sub = os.path.join(self.path_config.protein_pdb_dir, "visualizations", "data", pdb_name)
        
        if os.path.exists(pdb_path_root): pdb_path = pdb_path_root
        elif os.path.exists(pdb_path_sub): pdb_path = pdb_path_sub
        else: pdb_path = pdb_path_root # 报错用

        # === 2. CSV 智能搜索 ===
        csv_name = f"{protein_id}.pdb_predictions.csv"
        csv_path_root = os.path.join(self.path_config.protein_pdb_dir, csv_name)
        csv_path_sub = os.path.join(self.path_config.protein_pdb_dir, "visualizations", "data", csv_name)

        if os.path.exists(csv_path_root): csv_path = csv_path_root
        else: csv_path = csv_path_sub

        # === 3. ESM 智能搜索 (适配 Davis 的 .pocket.pt) ===
        # 优先找 .pocket.pt
        esm_path_pkt = os.path.join(self.path_config.protein_1d_esm_pocket_dir, f"{safe_prot_id}.pocket.pt")
        # 其次找 .pt
        esm_path_std = os.path.join(self.path_config.protein_1d_esm_pocket_dir, f"{safe_prot_id}.pt")
        
        if os.path.exists(esm_path_pkt): esm_path = esm_path_pkt
        else: esm_path = esm_path_std
        
        # === 4. Drug ===
        sdf_path = os.path.join(self.path_config.drug_sdf_dir, f"{drug_id}.sdf")
        chembed_path = os.path.join(self.path_config.drug_1d_chembed_dir, f"{drug_id}.pt")

        try:
            # Step A: CSV
            pocket_res_ids = self._get_pocket_residues(csv_path)
            
            # Step B: PDB
            if not os.path.exists(pdb_path): raise FileNotFoundError(f"PDB missing: {pdb_path}")
            prot_pos, prot_z, valid_indices = self._parse_pdb_filtered(pdb_path, pocket_res_ids)

            # Step C: ESM
            if not os.path.exists(esm_path): raise FileNotFoundError(f"ESM missing: {esm_path}")
            prot_1d_raw = torch.load(esm_path, weights_only=True)
            if prot_1d_raw.dim() == 1: prot_1d_raw = prot_1d_raw.unsqueeze(0)
            
            # Step D: Slicing
            if valid_indices:
                max_len = prot_1d_raw.shape[0]
                safe_indices = [i for i in valid_indices if i < max_len]
                if safe_indices:
                    indices_tensor = torch.tensor(safe_indices, dtype=torch.long)
                    final_prot_feat = prot_1d_raw[indices_tensor]
                    min_len = min(prot_pos.shape[0], final_prot_feat.shape[0])
                    prot_pos = prot_pos[:min_len]
                    prot_z = prot_z[:min_len]
                    final_prot_feat = final_prot_feat[:min_len]
                else:
                    final_prot_feat = prot_1d_raw
            else:
                final_prot_feat = prot_1d_raw

            # Step E: Drug
            drug_pos, drug_z = self._parse_sdf_drug(sdf_path)
            drug_1d_raw = torch.load(chembed_path, weights_only=True)
            if drug_1d_raw.dim() == 1: drug_1d_raw = drug_1d_raw.unsqueeze(0)

            # Step F: FP16
            final_prot_feat = final_prot_feat.half()
            drug_1d_raw = drug_1d_raw.half()

            data = Data(
                z_drug=drug_z, pos_drug=drug_pos, drug_1d_feat=drug_1d_raw,
                z_prot=prot_z, pos_prot=prot_pos, prot_1d_feat=final_prot_feat,
                y=label, uid=protein_id, cid=drug_id
            )
            return data

        except Exception as e:
            return None

def run_preprocess():
    cache_dir = os.path.join(os.path.dirname(cfg.paths.dataset_csv), "cache_v2")
    os.makedirs(cache_dir, exist_ok=True)
    
    print(f"🚀 [Universal Preprocess] 启动: 自动适配 Davis/BindingDB")
    print(f"📂 PDB搜索目录: {cfg.paths.protein_pdb_dir}")
    print(f"📂 ESM搜索目录: {cfg.paths.protein_1d_esm_pocket_dir}")
    
    df = pd.read_csv(cfg.paths.dataset_csv)
    dataset = HybridDTIDataset(df, cfg.paths, cfg.csv)
    
    # WSL 下 num_workers 可以开大，比如 16
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=16, collate_fn=identity_collate)

    success = 0
    for i, data in tqdm(enumerate(loader), total=len(loader), ncols=100):
        if data is not None:
            torch.save(data, os.path.join(cache_dir, f"{i}.pt"))
            success += 1
            
    print(f"✅ 完成: {success} / {len(df)}")

if __name__ == "__main__":
    run_preprocess()