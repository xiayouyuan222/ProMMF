import torch
from torch.utils.data import DataLoader
import function as fn
import function2 as fn2
import train
import test_eval
import calshap
use_cuda = True
is_train =False
calshaps =False
device = torch.device("cuda:0" if use_cuda and torch.cuda.is_available() else "cpu")
fn.set_seed(seed=2024, flag=True)
epoch =100
modality = 'pathomic'
model_name ='ProFusMMF'
fusion = 'bilinear'
obj='STAD'
if obj=='STAD':
    data_dir = './h5data/STAD'
bs = 16 if modality == 'omic' else 1
if model_name == 'ProFusMMF_shap':
    bs = 16
    omic, path, label, idxs, omic_fea_num = fn2.read_dataset(model_name,obj)
    train_omic, train_path, train_label, train_idxs, valid_omic, valid_path, valid_label, valid_idxs, test_omic, test_path, test_label, test_idxs = fn2.division(
        model_name, omic, path, label, idxs, train_rate=0.6, valid_rate=0.2)
    train_dataset = fn2.CreateDataset(train_omic, train_path, train_label, train_idxs, modality, device,obj)
    valid_dataset = fn2.CreateDataset(valid_omic, valid_path, valid_label, valid_idxs, modality, device,obj)
    test_dataset = fn2.CreateDataset(test_omic, test_path, test_label, test_idxs, modality, device,obj)
    if calshaps:
        all_dataset = fn2.CreateDataset(omic, path, label, idxs, modality, device,obj)
else:
    omic, label, idxs, omic_fea_num = fn.read_dataset(obj)
    train_omic, train_label, train_idxs, valid_omic, valid_label, valid_idxs, test_omic, test_label, test_idxs = fn.division(
        omic, label, idxs, train_rate=0.6, valid_rate=0.2)
    train_dataset = fn.CreateDataset(train_omic, train_label, train_idxs, data_dir, modality, device,obj)
    valid_dataset = fn.CreateDataset(valid_omic, valid_label, valid_idxs, data_dir, modality, device,obj)
    test_dataset = fn.CreateDataset(test_omic, test_label, test_idxs, data_dir, modality, device,obj)
    if calshaps:
        all_dataset = fn.CreateDataset(omic, label, idxs, data_dir, modality, device,obj)


train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, drop_last=False)
valid_loader = DataLoader(valid_dataset, batch_size=bs, shuffle=True, drop_last=False)
test_loader = DataLoader(test_dataset, batch_size=bs, shuffle=True, drop_last=False)
if calshaps:
    all_dataloader = DataLoader(all_dataset, batch_size=1, shuffle=False)
if is_train:
    if modality == 'omic':
        train.train_unimodal(modality, model_name, train_loader, valid_loader, omic_fea_num,  nepoch=epoch,
                             device=device,obj=obj)
    elif modality == 'path':
        train.train_unimodal(modality, model_name, train_loader, valid_loader, fea_num=2048, nepoch=epoch,
                             device=device,obj=obj)
    elif modality == 'pathomic':
        if model_name=='late_fusion' or model_name=='ProFusMMF' or model_name=='MMF' or model_name=='ProFusMMF2':
            train.train_multimodal(modality, model_name, train_loader, test_loader, omic_fea_num, path_fea=2048,
                                   fusion=fusion, nepoch=epoch, device=device,obj=obj)

        else:
            train.train_modal(modality, model_name, train_loader, valid_loader, omic_fea_num, path_fea_num=512,
                              fusion=fusion, nepoch=epoch, device=device,obj=obj)
# +"gate00"
# Load the trained model
if modality == 'pathomic':
    model = torch.load('./checkpoints' + '/' +obj+ modality + '_' + model_name + fusion +"gate10" '.pt')
    # model = torch.load('./checkpoints' + '/' +obj+ modality + '_' + model_name + fusion + '.pt')
else:
    model = torch.load('./checkpoints' + '/' +obj+modality + '_' + model_name + '.pt')

total_params = sum(p.numel() for p in model.parameters())
print(f'model_name: {model_name}, total_params: {total_params}')

# 获取可训练参数量
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'model_name: {model_name}, trainable_params: {trainable_params}')
# test
test_eval.eval_model(model, modality, model_name, test_loader,obj,fusion)
if calshaps:
    calshap.calshap(model, modality, model_name, all_dataset, all_dataloader, omic_fea_num, device,obj)

'''# Prepare a list to store results
results = []
if modality == 'pathomic':
    model = torch.load('./checkpoints' + '/' + obj+modality + '_' + model_name + fusion + '.pt')
# Extract feature vectors
model.eval()
omic, label, idxs, omic_fea_num=fn2.read_dataset(model_name,obj)
all_dataset = fn.CreateDataset(omic, label,idxs, data_dir,modality, device,obj)
all_dataloader=DataLoader(all_dataset, batch_size=1, shuffle=False, drop_last=True)
for j, data in enumerate(all_dataloader):
    omic_fea, path_fea, label = data

    with torch.no_grad():
        _, hx = model(omic_fea, path_fea)

    # Convert hx to numpy array and flatten
    hx_np = hx.cpu().numpy().flatten()

    # Append the result
    results.append({
        'idx': all_dataset.idxs[j],
        **{f'feature_{i}': val for i, val in enumerate(hx_np)}
    })

# Create a DataFrame from the results
df = pd.DataFrame(results)

# Save the DataFrame to a CSV file
output_file = obj+'image_feature_vectors.csv'
df.to_csv(output_file, index=False)

print(f"Feature vectors have been saved to {output_file}")'''
