from __future__ import print_function
from matplotlib import pyplot as plt
from tqdm import tqdm
import torch.optim as optim
import function as fn
import pandas as pd
import basemodel
import torch
import time

train_losses = []
valid_losses = []


def train_unimodal(modality, model_name, train_loader, valid_loader, fea_num, nepoch, device, obj):
    n_class = 2
    model = ''
    # if modality == 'path':
    #     model = basemodel.APath(fea_num, 0.15, 2, 0.1, 'small').to(device)
    #     optimizer = torch.optim.Adam(model.parameters(), lr=1e-5,
    #                                  weight_decay=0.0001)
    if modality == 'path':
        model = basemodel.APath(fea_num, 0.15, 2, 0.1, 'small').to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-5,
                                     weight_decay=0.0001)
    elif model_name == 'snn':
        model = basemodel.SNN(fea_num, 'big', n_class).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss()

    valid_loss_in = 100

    # train model
    model.train()
    for epoch in tqdm(range(nepoch), desc='training'):
        train_loss = 0.0
        for j, data in enumerate(train_loader):
            model.train()
            fea, label = data
            optimizer.zero_grad()
            output = model(fea)
            loss = criterion(output, label)
            train_loss += loss.item()
            loss.backward()
            optimizer.step()

        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        # validation
        model.eval()
        valid_loss = 0.0
        for j, data in enumerate(valid_loader):
            model.eval()
            fea, label = data
            predict = model(fea)
            loss = criterion(predict, label)
            valid_loss += loss.item()
            if loss.item() < valid_loss_in:
                valid_loss_in = loss.item()
                torch.save(model, './checkpoints' + '/' + obj + modality + '_' + model_name + '.pt')
        valid_loss /= len(valid_loader)  # 计算当前epoch的平均验证集loss
        valid_losses.append(valid_loss)
    # plt.figure(figsize=(10, 6))
    # plt.plot(range(nepoch), train_losses, label='Train Loss')
    # plt.plot(range(nepoch), valid_losses, label='Valid Loss')
    # plt.title('Loss Curve')
    # plt.xlabel('Epoch')
    # plt.ylabel('Loss')
    # plt.legend()
    # plt.show()


def train_multimodal(modality, model_name, train_loader, valid_loader, omic_fea_num, path_fea, fusion, nepoch,
                     device, obj):
    n_class = 2
    if model_name == "late_fusion":
        omic_model = torch.load('./checkpoints' + '/' + obj + 'omic_snn.pt')
        path_model = torch.load('./checkpoints' + '/' + obj + 'path_Apath.pt')
        model = basemodel.LateFusionModel(omic_model, path_model, [8, 4], 0.2).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.0001)
    elif model_name == 'ProFusMMF':
        model = basemodel.ProFusMMF(omic_fea_num, path_fea, fusion, 0.2, n_class, dropinput=0.10, scale_dim1=8,
                                    scale_dim2=8, gate_path=0,
                                    gate_omic=0, skip=True, use_mlp=False, num_unroll_steps=2, size_arg='small').to(
            device)
        optimizer = inop(fusion, model, model_name, obj)
    elif model_name == 'MMF':
        model = basemodel.MMF(omic_fea_num, path_fea, fusion, 0.2, n_class, dropinput=0.10, scale_dim1=8,
                              scale_dim2=8, gate_path=0,
                              gate_omic=0, skip=True, use_mlp=False, size_arg='small').to(device)
        if fusion=='concat':
            optimizer = torch.optim.Adam(model.parameters(), lr=5e-5, weight_decay=0.005)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=0.005)
    elif model_name=='ProFusMMF2':
        model = basemodel.ProFusMMF2(omic_fea_num, path_fea, fusion, 0.2, n_class, dropinput=0.10, scale_dim1=8,
                                    scale_dim2=8, gate_path=1,
                                    gate_omic=1, skip=True, use_mlp=True, num_unroll_steps=5, size_arg='small').to(
            device)
        optimizer = inop(fusion, model, model_name, obj)
    criterion = torch.nn.BCELoss()
    # if fusion == 'bilinear':
    #     optimizer = torch.optim.Adam(model.parameters(), lr=5e-5,
    #                                  weight_decay=0.05)  # mlp:1e-4 0.03 0.97 #snn:1e-4 0.08
    # else:
    #     optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=0.01)
    valid_loss_in = 100
    # train model
    model.train()
    for epoch in tqdm(range(nepoch), desc='training'):
        train_loss = 0.0
        for j, data in enumerate(train_loader):
            model.train()
            path_fea, omic_fea, label = data
            optimizer.zero_grad()
            predict= model(path_fea, omic_fea)
            loss = criterion(predict, label)
            train_loss += loss.item()
            loss.backward()
            optimizer.step()
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        # validation
        model.eval()
        valid_loss = 0.0
        for j, data in enumerate(valid_loader):
            model.eval()
            path_fea, omic_fea, label = data
            predict= model(path_fea, omic_fea)
            loss = criterion(predict, label)
            valid_loss += loss.item()
            if loss.item() < valid_loss_in:
                valid_loss_in = loss.item()
                torch.save(model, './checkpoints' + '/' + obj + modality + '_' + model_name + fusion+"gate00" + '.pt')
                # torch.save(model, './checkpoints' + '/' + obj + modality + '_' + model_name + fusion+ '.pt')
        valid_loss /= len(valid_loader)  # 计算当前epoch的平均验证集loss
        valid_losses.append(valid_loss)
    # plt.figure(figsize=(10, 6))
    # plt.plot(range(nepoch), train_losses, label='Train Loss')
    # plt.plot(range(nepoch), valid_losses, label='Valid Loss')
    # plt.title('Loss Curve')
    # plt.xlabel('Epoch')
    # plt.ylabel('Loss')
    # plt.legend()
    # plt.savefig(model_name + fusion + 'loss_curve_pathomic.png')
    # plt.show()


def inop(fusion, model, model_name, obj):
    if model_name == 'ProFusMMF_shap':
        if fusion == 'bilinear':
            if obj == 'STAD':
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=0.005)
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.001)

    if model_name == 'ProFusMMF' or model_name=='ProFusMMF2':

        if fusion == 'bilinear':
            if obj == 'CRC':
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.005)
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.005)
        else:
            if obj == 'CRC':
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.005)
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.005)
    return optimizer


def train_modal(modality, model_name, train_loader, valid_loader, omic_fea_num, path_fea_num, fusion, nepoch,
                device, obj):
    n_class = 2
    if model_name == 'ProFusMMF_shap':
        model = basemodel.ProFusMMF_shap(omic_fea_num, path_fea_num, fusion, 0.25, n_class,
                                    scale_dim1=8, scale_dim2=8, gate_path=1,
                                    gate_omic=1, skip=True, use_mlp=True).to(device)
        optimizer = inop(fusion, model, model_name, obj)
    criterion = torch.nn.BCELoss()
    valid_loss_in = 100
    # train model
    model.train()
    for epoch in tqdm(range(nepoch), desc='training'):
        train_loss = 0.0
        for j, data in enumerate(train_loader):
            model.train()
            omic_feas, path_feas, label = data
            optimizer.zero_grad()
            if modality == 'omic':
                predict = model(omic_feas)
            else:
                predict = model(omic_feas, path_feas)
            loss = criterion(predict, label)
            train_loss += loss.item()
            loss.backward()
            optimizer.step()
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        # validation
        model.eval()
        valid_loss = 0.0
        for j, data in enumerate(valid_loader):
            model.eval()
            omic_feas, path_feas, label = data
            if modality == 'omic':
                predict = model(omic_feas)
            else:
                predict = model(omic_feas, path_feas)
            loss = criterion(predict, label)
            valid_loss += loss.item()
            if loss.item() < valid_loss_in:
                valid_loss_in = loss.item()
                torch.save(model, './checkpoints' + '/' + obj + modality + '_' + model_name + fusion + '.pt')
        valid_loss /= len(valid_loader)  # 计算当前epoch的平均验证集loss
        valid_losses.append(valid_loss)
    # plt.figure(figsize=(10, 6))
    # plt.plot(range(nepoch), train_losses, label='Train Loss')
    # plt.plot(range(nepoch), valid_losses, label='Valid Loss')
    # plt.title('Loss Curve')
    # plt.xlabel('Epoch')
    # plt.ylabel('Loss')
    # plt.legend()
    # plt.savefig(fusion + 'loss_curve_pathomic.png')
    # plt.show()


def train_kfold(modality, model_name, train_loader, omic_fea_num, path_fea_num, fusion, nepoch, device, obj):
    n_class = 2

    if modality == 'path':
        model = basemodel.APath(2048, 0.15, 2, 0.1, 'small').to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4,
                                     weight_decay=0.005)  # 1e-4 0.005 0.52 #1e-4 0.01 0.52 #1e-4 0.001 0.52 #5e-4 0.001 0.5 #
    elif model_name == 'snn':
        model = basemodel.SNN(omic_fea_num, 'big', n_class).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.00005, weight_decay=0.05)
    elif model_name == 'MMF_beita':
        model = basemodel.MMF_beita(omic_fea_num, path_fea_num, fusion, 0.25, n_class,
                                    scale_dim1=8, scale_dim2=8, gate_path=1,
                                    gate_omic=1, skip=True, use_mlp=True).to(device)
        optimizer = inop(fusion, model)

    elif model_name == 'ProFusMMF':
        model = basemodel.ProFusMMF(omic_fea_num, path_fea_num, fusion, 0.25,
                                    n_class, scale_dim1=8, scale_dim2=8,
                                    gate_path=1, gate_omic=1, skip=True,
                                    use_mlp=True, num_unroll_steps=2).to(device)
        optimizer = inop(fusion, model)
    criterion = torch.nn.CrossEntropyLoss()
    # train model
    model.train()
    for epoch in tqdm(range(nepoch), desc='training'):
        train_loss = 0.0
        for j, data in enumerate(train_loader):
            if modality == 'pathomic':
                fea_omic, fea_path, label = data
                optimizer.zero_grad()
                output = model(fea_omic, fea_path)
            else:
                fea, label = data
                optimizer.zero_grad()
                output = model(fea)
            loss = criterion(output, label)
            train_loss += loss.item()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        print(f'Epoch {epoch + 1}/{nepoch}, Train Loss: {avg_train_loss:.4f}')
    return model
