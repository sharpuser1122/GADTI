import pandas as pd
import numpy as np
import os
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm
from collections import defaultdict

# ==========================================
# 1. 路径配置 (严格匹配 train.py)
# ==========================================
INPUT_CSV = "/mnt/f/lt/Davis/full_clean.csv"
OUTPUT_CSV = "/mnt/f/lt/Davis/scaffold_split.csv"

# ==========================================
# 2. 核心函数: 生成骨架
# ==========================================
def generate_scaffold(smiles, include_chirality=False):
    """
    计算 SMILES 的 Murcko 骨架。
    如果 SMILES 无效，返回 None。
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
        return scaffold
    except Exception:
        return None

# ==========================================
# 3. 划分逻辑
# ==========================================
def create_scaffold_split(df, frac_train=0.8, frac_test=0.2):
    # 检查是否有 SMILES 列
    # Davis 数据集通常列名是 'SMILES' 或 'smiles'
    if 'smiles' in df.columns:
        smiles_col = 'smiles'
    elif 'SMILES' in df.columns:
        smiles_col = 'SMILES'
    elif 'drug_encoding' in df.columns: # 有些版本叫 drug_encoding
        smiles_col = 'drug_encoding'
    else:
        raise ValueError(f"❌ CSV 中找不到 SMILES 列！现有列名: {df.columns.tolist()}")

    # 1. 计算每个药物的骨架
    scaffolds = defaultdict(list)
    print("🧪 正在提取药物骨架 (Murcko Scaffolds)...")
    
    invalid_count = 0
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        smi = row[smiles_col]
        scaffold = generate_scaffold(smi)
        if scaffold is not None:
            scaffolds[scaffold].append(idx)
        else:
            # 如果算不出骨架（极少见），把它作为一个单独的组
            scaffolds[f"invalid_{invalid_count}"].append(idx)
            invalid_count += 1

    print(f"✅ 提取完成。共发现 {len(scaffolds)} 种独特的骨架结构。")

    # 2. 按骨架簇的大小排序 (从大到小)
    # 这样可以确保大的簇尽量被完整放入 Train，避免 Test 占比过大
    scaffold_sets = sorted(scaffolds.values(), key=lambda x: len(x), reverse=True)

    # 3. 分配索引
    train_idx = []
    test_idx = []
    
    train_cutoff = frac_train * len(df)
    
    # 贪心算法分配
    for scaffold_set in scaffold_sets:
        if len(train_idx) + len(scaffold_set) <= train_cutoff:
            train_idx.extend(scaffold_set)
        else:
            test_idx.extend(scaffold_set)

    print(f"\n📊 划分统计:")
    print(f"   Train Set: {len(train_idx)} ({len(train_idx)/len(df):.2%})")
    print(f"   Test Set : {len(test_idx)} ({len(test_idx)/len(df):.2%})")
    
    # 4. 写入 DataFrame
    # 默认全部标记为 'train'
    df['split_group'] = 'train'
    # 将测试集标记为 'test'
    df.loc[test_idx, 'split_group'] = 'test'
    
    # *注：为了兼容 dataset 代码，这里我们不设 'valid'。
    # 冷启动实验通常直接看 Test 的泛化性能。
    
    return df

# ==========================================
# 4. 主程序
# ==========================================
if __name__ == "__main__":
    if not os.path.exists(INPUT_CSV):
        print(f"❌ 错误: 找不到输入文件 {INPUT_CSV}")
        exit(1)

    print(f"📂 读取数据: {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)
    
    try:
        new_df = create_scaffold_split(df)
        
        # 保存文件
        new_df.to_csv(OUTPUT_CSV, index=False)
        print(f"\n💾 文件已保存至: {OUTPUT_CSV}")
        print("🚀 现在你可以运行: python train.py --mode cold_drug")
        
    except ValueError as e:
        print(e)