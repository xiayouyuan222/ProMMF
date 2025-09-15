from __future__ import print_function

import numpy as np
import shap
import shap.plots as shap_plots
import torch
from matplotlib import pyplot as plt
from torch import nn
def calshap(model, modality, model_name,dataset,loader,omic_fea_num,device,obj):
    model.eval()
    if modality == 'omic':
        all_shap_values = []
        background = []
        # 用于SHAP解释的背景数据
        for j, data in enumerate(loader):
            omic_fea, _ = data
            background.append(omic_fea.detach().cpu().numpy())
        background = np.vstack(background)
        background = torch.from_numpy(background).float()
        print(background.shape)
        # 创建DeepExplainer
        model = model.cpu()  # 将模型移动到CPU上
        explainer = shap.GradientExplainer(model, background)

        for j, data in enumerate(loader):
            omic_fea, label = data
            omic_fea = omic_fea.detach().cpu()
            shap_values = explainer.shap_values(omic_fea)
            shap_values = [shap_value for shap_value in shap_values]
            all_shap_values.extend(shap_values)
        all_shap_values = np.array(all_shap_values)
        print("SHAP Values Shape:", all_shap_values.shape)
        shap_values = all_shap_values[:, :, 1]
        print("SHAP Values Shape:", shap_values.shape)

        # 使用均值SHAP值绘制总结图

        feature_names = dataset.feature_names
        shap.summary_plot(shap_values, dataset.omic, feature_names=feature_names, max_display=20, show=False, alpha=0.8)
        plt.title(f"SHAP Summary Plot for DMLP Model on {obj} Data")
        plt.tight_layout()
        plt.savefig(f'{obj}_shap_DMLP_{model_name}_summary.png', bbox_inches='tight', dpi=300)
        # 计算每个特征的平均绝对SHAP值
        mean_abs_shap = np.abs(shap_values).mean(0)

        # 获取排序后的索引
        sorted_idx = mean_abs_shap.argsort()[::-1]

        # 获取排序后的特征名称
        sorted_features = [dataset.feature_names[i] for i in sorted_idx]

        # 选择前200个最重要的特征
        top_200_features = sorted_features[:200]

        # 将前200个特征保存到文本文件
        with open(f'{obj}_top_200_important_features_{model_name}.txt', 'w') as f:
            for i, feature in enumerate(top_200_features, 1):
                f.write(f"{feature}\n")

        print(f"Top 200 important features have been saved to {obj}_top_200_important_features_{model_name}.txt")

    elif modality == 'pathomic':
        all_shap_values = []
        background = []
        for data in loader:
            omic_fea, path_fea, _ = data
            combined_fea = torch.cat((omic_fea, path_fea), dim=1)
            background.append(combined_fea.cpu().numpy())

        background = np.vstack(background)
        background = torch.from_numpy(background).float().to(device)
        print(f"Background shape: {background.shape}")

        class OmicModelWrapper(nn.Module):
            def __init__(self, model, omic_fea_num):
                super(OmicModelWrapper, self).__init__()
                self.model = model
                self.omic_fea_num = omic_fea_num

            def forward(self, fea):
                omic_fea = fea[:, :self.omic_fea_num]
                path_fea = fea[:, self.omic_fea_num:]
                return self.model(omic_fea, path_fea)

        omic_model = OmicModelWrapper(model, omic_fea_num).to(device)
        explainer = shap.GradientExplainer(omic_model, background)

        for data in loader:
            omic_fea, path_fea, _ = data
            combined_fea = torch.cat((omic_fea, path_fea), dim=1).to(device)
            shap_values = explainer.shap_values(combined_fea)
            all_shap_values.extend(shap_values)
        all_shap_values = np.array(all_shap_values)
        print("SHAP Values Shape:", all_shap_values.shape)
        # 计算均值SHAP值
        shap_values = all_shap_values[:, :, 1]
        print("SHAP Values Shape:", shap_values.shape)

        # 使用均值SHAP值绘制总结图
        # 仅展示 omic 特征的 SHAP 值
        omic_shap_values = shap_values[:, :omic_fea_num]
        shap.summary_plot(omic_shap_values, dataset.omic,
                          feature_names=dataset.feature_names,
                          max_display=20, show=False, alpha=0.8)
        plt.xlim(-0.05,0.2)
        plt.title(f"SHAP Summary Plot for ProMMF_Kron Model on {obj} Data")
        plt.tight_layout()
        plt.savefig(obj+f'shap_{model_name}_omic_summary.png', bbox_inches='tight', dpi=300)
        plt.close()
        # 计算每个特征的平均绝对SHAP值
        mean_abs_shap = np.abs(omic_shap_values).mean(0)

        # 获取排序后的索引
        sorted_idx = mean_abs_shap.argsort()[::-1]

        # 获取排序后的特征名称
        sorted_features = [dataset.feature_names[i] for i in sorted_idx]

        # 选择前200个最重要的特征
        top_200_features = sorted_features[:200]

        # 将前200个特征保存到文本文件
        with open(f'{obj}_top_200_important_features_{model_name}.txt', 'w') as f:
            for i, feature in enumerate(top_200_features, 1):
                f.write(f"{feature}\n")

        print(f"Top 200 important features have been saved to {obj}_top_200_important_features_{model_name}.txt")
