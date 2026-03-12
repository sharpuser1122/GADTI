import torch
from dataclasses import dataclass, field
from typing import Optional, List


# --- 1. 设备与路径配置 (Device & Paths) ---
@dataclass
class PathConfig:
    # 你的 P2Rank PDB 口袋目录 (Windows路径)
    protein_pdb_dir: str =  r"F:\lt\Davis\structures\protein_pockets_pdb"

    # 你的 3D RDKit 药物构象目录
    drug_sdf_dir: str = r"F:\lt\Davis\drug_3d_conformers_sdf"

    # 你的 1D 特征目录
    drug_1d_chembed_dir: str = r"F:\lt\Davis\drug1D_mgbert_token_embeddings"
    protein_1d_esm_pocket_dir: str = r"F:\lt\Davis\features\esm2_pocket_embeddings"

    # 训练/验证/测试集的 CSV 文件 (已清洗并二值化的)
    dataset_csv: str = r"F:\lt\Davis\full_clean.csv"

    # 保存训练好的模型权重
    checkpoint_dir: str = r"F:\lt\Davis\checkpoints"


# --- 2. CSV 列名配置 ---
@dataclass
class CSVConfig:
    drug_id_col: str = "uid"
    protein_id_col: str = "cid"
    label_col: str = "label"
    split_col: Optional[str] = None


# --- 3. 训练配置 (Training) ---
@dataclass
class TrainConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # 显存允许的话可以开大一点，比如 64 或 128
    batch_size: int = 16


    num_workers: int = 8

    learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    num_epochs: int = 40
    save_every_n_epochs: int = 5
    pin_memory: bool = True

    # 数据划分策略: 'random', 'cold_protein', 'cold_drug'
    split_type: str = "random"

    # --- [新增] 实验名称 ---
    # 这决定了保存的模型文件叫什么名字 (例如: BindingDB_Pretrain_v1_best.pth)
    run_name: str = "Davis_v3"



# --- 4. 模型超参数配置 ---
@dataclass
class ModelConfig:
    # --- 3D PaiNN 塔配置 ---
    painn_hidden_dim: int = 256
    painn_n_layers: int = 4
    painn_cutoff: float = 6.0

    # --- 1D 特征塔配置 ---
    protein_1d_esm_dim: int = 1280
    drug_1d_chembed_dim: int = 384

    # --- 融合 MLP 配置 ---
    projection_dim: int = 512
    mlp_hidden_dims: List[int] = field(default_factory=lambda: [1024, 512])
    dropout: float = 0.2

    # 消融实验开关 (默认开启，即完整模型)
    use_3d_drug: bool = True
    use_3d_prot: bool = True


# --- 5. 统一的全局配置 ---
@dataclass
class GlobalConfig:
    paths: PathConfig = field(default_factory=PathConfig)
    csv: CSVConfig = field(default_factory=CSVConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


# 实例化
global_config = GlobalConfig()