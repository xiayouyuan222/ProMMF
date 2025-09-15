import pandas as pd

# 读取两个 CSV 文件
df_disordered = pd.read_csv('STAD.csv')
df_ordered = pd.read_csv('patids.csv')




# 确保两个 DataFrame 都有 'idx' 列
if 'idx' not in df_disordered.columns or 'idx' not in df_ordered.columns:
    raise ValueError("Both CSV files must have an 'idx' column")

# 打印两个 DataFrame 的 idx 列的唯一值
print("Unique idx values in disordered CSV:", df_disordered['idx'].unique())
print("Unique idx values in ordered CSV:", df_ordered['idx'].unique())

# 找出两个 DataFrame 中 idx 的交集
common_idx = set(df_disordered['idx']).intersection(set(df_ordered['idx']))
print(f"Number of common idx values: {len(common_idx)}")

# 只使用共同的 idx 进行排序
df_reordered = df_disordered[df_disordered['idx'].isin(common_idx)].set_index('idx')
df_reordered = df_reordered.reindex(df_ordered[df_ordered['idx'].isin(common_idx)]['idx'])

# 重置索引，保留 idx 列
df_reordered = df_reordered.reset_index()

# 检查结果
print(f"Shape of reordered DataFrame: {df_reordered.shape}")
print(f"Columns in reordered DataFrame: {df_reordered.columns}")
print(df_reordered.head())

# 保存重新排序后的 CSV
df_reordered.to_csv('reordered.csv', index=False)

print("CSV has been reordered and saved as 'reordered.csv'")