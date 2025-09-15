from __future__ import print_function

import csv
import os

import numpy as np
import shap
import shap.plots as shap_plots
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_curve, auc, precision_recall_fscore_support
import matplotlib.pyplot as plt
from scipy.integrate import simps


def add_noise(data, noise_level):
    return data + torch.randn_like(data) * noise_level


def calculate_robustauc(model, data_loader, modality, noise_levels):
    perf_values = []
    for noise in noise_levels:
        y_true = []
        y_scores = []
        model.eval()
        with torch.no_grad():
            for data in data_loader:
                if modality == 'pathomic':
                    omic_fea, path_fea, label = data
                    omic_fea = add_noise(omic_fea, noise)
                    path_fea = add_noise(path_fea, noise)
                    predict = model(omic_fea, path_fea)
                else:
                    omic_fea, label = data
                    omic_fea = add_noise(omic_fea, noise)
                    predict = model(omic_fea)

                y_true.extend(label[:, 1].cpu().numpy())
                y_scores.extend(predict.cpu().numpy()[:, 1])

        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        perf_values.append(roc_auc)

    robustauc = simps(perf_values, noise_levels)
    return robustauc

def save_roc_data(fpr, tpr, model_name, roc_auc, obj, fusion):
    if model_name=='MMF' or model_name=='ProFusMMF':
        model_name=model_name+'_'+fusion
    filename = f'{obj}_{model_name}_roc_curve_data.csv'
    file_exists = os.path.isfile(filename)
    filename=os.path.join('result',filename)
    with open(filename, 'w', newline='') as csvfile:
        fieldnames = ['Model Name', 'Objective', 'Fusion', 'FPR', 'TPR', 'AUC']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        for i in range(len(fpr)):
            writer.writerow({
                'Model Name': model_name,
                'Objective': obj,
                'Fusion': fusion,
                'FPR': fpr[i],
                'TPR': tpr[i],
                'AUC': roc_auc
            })

    print(f"ROC curve data has been appended to {filename}")
def eval_model(model, modality, model_name, test_loader,obj,fusion):
    model.eval()
    y_true = []
    y_scores = []

    if modality == 'pathomic':
        for j, data in enumerate(test_loader):
            omic_fea, path_fea, label = data
            with torch.no_grad():
                predict = model(omic_fea, path_fea)  # [bs, 2]
                y_true.extend(label[:, 1].detach().cpu().numpy())
                y_scores.extend(predict.detach().cpu().numpy()[:, 1])
    else:
        for j, data in enumerate(test_loader):
            omic_fea, label = data
            with torch.no_grad():
                predict = model(omic_fea)  # [bs, 2]
                y_true.extend(label[:, 1].detach().cpu().numpy())
                y_scores.extend(predict.detach().cpu().numpy()[:, 1])

    threshold = 0.3
    if modality=='path':
        threshold = np.median(y_scores)
    if model_name=='late_fusion':
        threshold = 0.4
    if model_name == 'ProFusMMF':
        threshold = 0.97
    if model_name=='MMF':
        threshold = 0.99

    print(y_scores)
    print(y_true)
    y_pred = [1 if score >= threshold else 0 for score in y_scores]
    y_true_binary = [1 if label >= threshold else 0 for label in y_true]

    # Calculate ROC curve and AUC score
    fpr, tpr, _ = roc_curve(y_true_binary, y_scores)
    roc_auc = auc(fpr, tpr)
    save_roc_data(fpr, tpr, model_name, roc_auc, obj, fusion)
    # Plot ROC curve
    plt.figure()
    lw = 2
    plt.plot(fpr, tpr, color='darkorange', lw=lw, label='ROC Curve (AUC = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{obj}_{model_name}_Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig(f'{obj}_{model_name}_Receiver Operating Characteristic')
    plt.show()

    # Calculate Precision, Recall, and F1 Score
    precision, recall, f1_score, _ = precision_recall_fscore_support(y_true_binary, y_pred, average='binary')
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1_score:.4f}")
    # # Calculate ROBUSTAUC
    # noise_levels = np.linspace(0, 0.5, 10)
    # # Prepare data for CSV
    # data = {
    #     'Model Name': model_name,
    #     'Objective': obj,
    #     'AUC': roc_auc,
    #     'Precision': precision,
    #     'Recall': recall,
    #     'F1 Score': f1_score,
    # }
    #
    # # Create filename
    # if model_name=='MMF' or 'ProFusMMF':
    #     filename = f'evaluation_{model_name}_{fusion}_{obj}.csv'
    # else:
    #     filename = f'evaluation_{model_name}_{obj}.csv'
    #
    #
    # # Write to CSV
    # file_exists = os.path.isfile(filename)
    # with open(filename, 'a', newline='') as csvfile:
    #     fieldnames = ['Model Name', 'Objective', 'AUC', 'Precision', 'Recall', 'F1 Score']
    #     writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    #
    #     if not file_exists:
    #         writer.writeheader()
    #
    #     writer.writerow(data)
    #
    # print(f"Evaluation metrics have been written to {filename}")
    #
    # # Save true labels, predicted scores, and predicted labels to CSV
    # results_filename = f'results_{model_name}_{obj}.csv'
    # with open(results_filename, 'w', newline='') as csvfile:
    #     writer = csv.writer(csvfile)
    #     writer.writerow(['True Label', 'Predicted Score', 'Predicted Label'])
    #     for true, score, pred in zip(y_true, y_scores, y_pred):
    #         writer.writerow([true, score, pred])
    # print(f"True labels, predicted scores, and predicted labels have been written to {results_filename}")

    # Print metrics
    print(f'AUC: {roc_auc:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1 Score: {f1_score:.4f}')


