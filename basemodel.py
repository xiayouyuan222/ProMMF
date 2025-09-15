
from model_utils import *
import torch.nn.functional as F


##########################
#### Genomic FC Model ####
##########################
class SNN(nn.Module):
    def __init__(self, omic_input_dim: int, model_size_omic: str = 'small', n_classes: int = 2):
        super(SNN, self).__init__()
        self.n_classes = n_classes
        self.size_dict_omic = {'small': [256, 128, 64, 8], 'big': [1024, 512, 128, 16]}
        ### Constructing Genomic SNN
        hidden = self.size_dict_omic[model_size_omic]
        fc_omic = [SNN_Block(dim1=omic_input_dim, dim2=hidden[0])]
        for i, _ in enumerate(hidden[1:]):
            fc_omic.append(SNN_Block(dim1=hidden[i], dim2=hidden[i + 1], dropout=0.25))
        self.fc_omic = nn.Sequential(*fc_omic)
        self.classifier = nn.Linear(hidden[-1], n_classes)
        init_max_weights(self)

    def forward(self, x):
        # [bs,fea_num]
        h_omic = self.fc_omic(x)
        h = self.classifier(h_omic)
        h = nn.Sigmoid()(h)
        return h



class APath(nn.Module):
    def __init__(self,
                 path_input_dim=2048,
                 dropout=0.15,
                 n_classes=2,
                 dropinput=0.10,
                 size_arg="small"
                 ):
        super(APath, self).__init__()
        self.size_dict_path = {"small": [path_input_dim, 1024, 512, 256, 64],
                               "big": [path_input_dim, 2048, 1024, 384, 64]}
        self.n_classes = n_classes
        self.path_input_dim = path_input_dim
        size = self.size_dict_path[size_arg]
        if dropinput:
            fc = [nn.Dropout(dropinput), nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout),
                  nn.Linear(size[1], size[2]), nn.ReLU(), nn.Dropout(dropout)]
        else:
            fc = [nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout), nn.Linear(size[1], size[2]), nn.ReLU(),
                  nn.Dropout(dropout)]
        attention_net = Attn_Net_Gated(L=size[2], D=size[3], dropout=dropout, n_classes=1)
        fc.append(attention_net)
        self.attention_net = nn.Sequential(*fc)
        self.rho = nn.Sequential(*[nn.Linear(size[2], size[3]), nn.ReLU(), nn.Dropout(dropout)])

        classifier_h = [nn.Linear(size[3], size[4]), nn.ReLU(), nn.Linear(size[4], n_classes)]
        self.classifier_h = nn.Sequential(*classifier_h)

    def forward(self, x):
        # x[1,N,2048]
        A, h_path = self.attention_net(x)  # h_path[1,N,512]
        A = F.softmax(A, dim=1)  # [bs,N,1]
        A = A.squeeze(-1)  # [bs, N]
        hx = (h_path * A.unsqueeze(-1)).sum(dim=1)  # hx.shape = (bs, 512)
        h_path = self.rho(hx)
        h = self.classifier_h(h_path)
        h = nn.Sigmoid()(h)
        return h


class MMF(nn.Module):
    def __init__(self,
                 omic_input_dim,
                 path_input_dim=2048,
                 fusion='bilinear',
                 dropout=0.25,
                 n_classes=2,
                 scale_dim1=8,
                 scale_dim2=8,
                 gate_path=1,
                 gate_omic=1,
                 skip=True,
                 dropinput=0.10,
                 use_mlp=False,
                 size_arg="small",
                 ):
        super(MMF, self).__init__()
        self.fusion = fusion
        self.size_dict_path = {"small": [path_input_dim, 1024, 512, 256, 64],
                               "big": [path_input_dim, 2048, 1024, 384, 64]}
        self.size_dict_omic = {'small': [512, 256]}
        self.n_classes = n_classes

        ### Deep Sets Architecture Construction
        size = self.size_dict_path[size_arg]
        if dropinput:
            fc = [nn.Dropout(dropinput), nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout),
                  nn.Linear(size[1], size[2]), nn.ReLU(), nn.Dropout(dropout)]
        else:
            fc = [nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout), nn.Linear(size[1], size[2]), nn.ReLU(),
                  nn.Dropout(dropout)]
        attention_net = Attn_Net_Gated(L=size[2], D=size[3], dropout=dropout, n_classes=1)
        fc.append(attention_net)
        self.attention_net = nn.Sequential(*fc)
        self.rho = nn.Sequential(*[nn.Linear(size[2], size[3]), nn.ReLU(), nn.Dropout(dropout)])

        ### Constructing Genomic SNN
        if self.fusion is not None:
            if use_mlp:
                Block = MLP_Block
            else:
                Block = SNN_Block

            hidden = self.size_dict_omic['small']
            fc_omic = [Block(dim1=omic_input_dim, dim2=hidden[0])]
            for i, _ in enumerate(hidden[1:]):
                fc_omic.append(Block(dim1=hidden[i], dim2=hidden[i + 1], dropout=0.25))
            self.fc_omic = nn.Sequential(*fc_omic)

            if self.fusion == 'concat':
                self.mm = nn.Sequential(
                    *[nn.Linear(256 * 2, size[3]), nn.ReLU(), nn.Linear(size[3], size[3]), nn.ReLU()])
            elif self.fusion == 'bilinear':
                self.mm = BilinearFusion(dim1=256, dim2=256, scale_dim1=scale_dim1, gate1=gate_path,
                                         scale_dim2=scale_dim2, gate2=gate_omic, skip=skip, mmhid=256)
            else:
                self.mm = None

        classifier_mm = [nn.Linear(size[3], size[4]), nn.ReLU(), nn.Linear(size[4], n_classes)]
        self.classifier_mm = nn.Sequential(*classifier_mm)

    def forward(self, omic, path):
        x_path = path
        A, h_path = self.attention_net(x_path)  # A[bs,N,1]
        A = F.softmax(A, dim=1)  # [bs,N,1]
        A = A.squeeze(-1)  # [bs, N]
        hx = (h_path * A.unsqueeze(-1)).sum(dim=1)  # hx.shape = (bs, 512)
        h_path = self.rho(hx)

        x_omic = omic
        h_omic = self.fc_omic(x_omic)
        if self.fusion == 'bilinear':
            h_mms = self.mm(h_path, h_omic)
        elif self.fusion == 'concat':
            h_mms = self.mm(torch.cat((h_path, h_omic), 1))
        elif self.fusion == 'lrb':
            h_mms = self.mm(h_path, h_omic)
        h_mm = self.classifier_mm(h_mms)
        h_mm = nn.Sigmoid()(h_mm)
        return h_mm


class MMF_alpha(nn.Module):
    def __init__(self,
                 omic_input_dim,
                 path_input_dim=2048,
                 fusion='bilinear',
                 dropout=0.25,
                 n_classes=2,
                 scale_dim1=8,
                 scale_dim2=8,
                 gate_path=1,
                 gate_omic=1,
                 skip=True,
                 dropinput=0.10,
                 use_mlp=False,
                 size_arg="small",
                 ):
        super(MMF_alpha, self).__init__()
        self.fusion = fusion
        self.size_dict_path = {"small": [path_input_dim, 1024, 512, 256, 64],
                               "big": [path_input_dim, 2048, 1024, 384, 64]}
        self.size_dict_omic = {'small': [512, 256]}
        self.n_classes = n_classes

        ### Deep Sets Architecture Construction
        size = self.size_dict_path[size_arg]
        if dropinput:
            fc = [nn.Dropout(dropinput), nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout),
                  nn.Linear(size[1], size[2]), nn.ReLU(), nn.Dropout(dropout)]
        else:
            fc = [nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout), nn.Linear(size[1], size[2]), nn.ReLU(),
                  nn.Dropout(dropout)]
        attention_net = Attn_Net_Gated(L=size[2], D=size[3], dropout=dropout, n_classes=1)
        fc.append(attention_net)
        self.attention_net = nn.Sequential(*fc)
        self.rho = nn.Sequential(*[nn.Linear(size[2], size[3]), nn.ReLU(), nn.Dropout(dropout)])

        ### Constructing Genomic SNN
        if self.fusion is not None:
            if use_mlp:
                Block = MLP_Block
            else:
                Block = SNN_Block

            hidden = self.size_dict_omic['small']
            fc_omic = [Block(dim1=omic_input_dim, dim2=hidden[0])]
            for i, _ in enumerate(hidden[1:]):
                fc_omic.append(Block(dim1=hidden[i], dim2=hidden[i + 1], dropout=0.25))
            self.fc_omic = nn.Sequential(*fc_omic)

            if self.fusion == 'concat':
                self.mm = nn.Sequential(
                    *[nn.Linear(256 * 2, size[3]), nn.ReLU(), nn.Linear(size[3], size[3]), nn.ReLU()])
            elif self.fusion == 'bilinear':
                self.mm = BilinearFusion(dim1=256, dim2=256, scale_dim1=scale_dim1, gate1=gate_path,
                                         scale_dim2=scale_dim2, gate2=gate_omic, skip=skip, mmhid=256)

            else:
                self.mm = None

        classifier_mm = [nn.Linear(size[3], size[4]), nn.ReLU(), nn.Linear(size[4], n_classes)]
        self.classifier_mm = nn.Sequential(*classifier_mm)

    def forward(self, omic, path):
        x_path = path
        A, h_path = self.attention_net(x_path)  # A[bs,N,1]
        A = F.softmax(A, dim=1)  # [bs,N,1]
        A = A.squeeze(-1)  # [bs, N]
        hx = (h_path * A.unsqueeze(-1)).sum(dim=1)  # hx.shape = (bs, 512)
        h_path = self.rho(hx)

        x_omic = omic
        h_omic = self.fc_omic(x_omic)
        if self.fusion == 'bilinear':
            h_mms = self.mm(h_path, h_omic)
        elif self.fusion == 'concat':
            h_mms = self.mm(torch.cat((h_path, h_omic), 1))
        elif self.fusion == 'lrb':
            h_mms = self.mm(h_path, h_omic)
        h_mm = self.classifier_mm(h_mms)
        h_mm = nn.Sigmoid()(h_mm)
        return h_mm, hx


class MMF_beita(nn.Module):
    def __init__(self,
                 omic_input_dim,
                 path_input_dim=2048,
                 fusion='bilinear',
                 dropout=0.25,
                 n_classes=2,
                 scale_dim1=8,
                 scale_dim2=8,
                 gate_path=1,
                 gate_omic=1,
                 skip=True,
                 use_mlp=False,
                 ):
        super(MMF_beita, self).__init__()
        self.fusion = fusion
        self.n_classes = n_classes
        ### Deep Sets Architecture Construction
        self.rho = nn.Sequential(*[nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout)])
        ### Constructing Genomic SNN
        if self.fusion is not None:
            if use_mlp:
                Block = MLP_Block
            else:
                Block = SNN_Block

            hidden = [512, 256]
            fc_omic = [Block(dim1=omic_input_dim, dim2=hidden[0])]
            for i, _ in enumerate(hidden[1:]):
                fc_omic.append(Block(dim1=hidden[i], dim2=hidden[i + 1], dropout=0.25))
            self.fc_omic = nn.Sequential(*fc_omic)

            if self.fusion == 'concat':
                self.mm = nn.Sequential(
                    *[nn.Linear(256 * 2, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU()])
            elif self.fusion == 'bilinear':
                self.mm = BilinearFusion(dim1=256, dim2=256, scale_dim1=scale_dim1, gate1=gate_path,
                                         scale_dim2=scale_dim2, gate2=gate_omic, skip=skip, mmhid=256)

            else:
                self.mm = None

        classifier_mm = [nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, n_classes)]
        self.classifier_mm = nn.Sequential(*classifier_mm)

    def forward(self, omic, hx):
        # print(hx.shape)
        h_path = self.rho(hx)
        x_omic = omic
        h_omic = self.fc_omic(x_omic)
        if self.fusion == 'bilinear':
            h_mms = self.mm(h_path, h_omic)
        elif self.fusion == 'concat':
            h_mms = self.mm(torch.cat((h_path, h_omic), 1))
        elif self.fusion == 'lrb':
            h_mms = self.mm(h_path, h_omic)
        h_mm = self.classifier_mm(h_mms)
        h_mm = nn.Sigmoid()(h_mm)
        return h_mm




class LateFusionModel(nn.Module):
    def __init__(self, snn_model, apath_model, fusion_hidden_dims=[8, 4], dropout=0.2):
        super(LateFusionModel, self).__init__()
        self.snn_model = snn_model
        self.apath_model = apath_model

        # Freeze the weights of pre-trained models
        for param in self.snn_model.parameters():
            param.requires_grad = False
        for param in self.apath_model.parameters():
            param.requires_grad = False

        # Define the fusion MLP
        input_dim = 4
        fusion_layers = []
        prev_dim = input_dim
        for hidden_dim in fusion_hidden_dims:
            fusion_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        fusion_layers.append(nn.Linear(prev_dim, 2))
        self.fusion_mlp = nn.Sequential(*fusion_layers)

    def forward(self, omic_data, path_data):
        # Get predictions from individual models
        snn_output = self.snn_model(omic_data)#[bs,2]
        apath_output = self.apath_model(path_data)#[bs,2]

        # Concatenate the outputs
        combined_output = torch.cat((snn_output, apath_output), dim=1)

        # Pass through fusion MLP
        fusion_output = self.fusion_mlp(combined_output)

        final_output = nn.Sigmoid()(fusion_output)
        return final_output.squeeze(dim=-1)



class ProFusMMF_shap(nn.Module):
    def __init__(self, omic_input_dim, path_input_dim=512, fusion='bilinear',
                 dropout=0.2, n_classes=2,
                 scale_dim1=8, scale_dim2=8, gate_path=1,
                 gate_omic=1, skip=True, use_mlp=True,
                 num_unroll_steps=2):
        super(ProFusMMF_shap, self).__init__()

        self.num_unroll_steps = num_unroll_steps
        self.fusion = fusion
        # Path branch
        self.path_fc = nn.Sequential(
            nn.Linear(path_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Omic branch
        if self.fusion is not None:
            if use_mlp:
                Block = MLP_Block
            else:
                Block = SNN_Block
            self.omic_fc = nn.Sequential(
                Block(omic_input_dim, 512),
                Block(512, 256)
            )

        # Fusion layer
        if self.fusion == 'bilinear':
            self.fuse = BilinearFusion(dim1=256, dim2=256, scale_dim1=scale_dim1, gate1=gate_path,
                                       scale_dim2=scale_dim2, gate2=gate_omic, skip=skip, mmhid=256)
        elif self.fusion == 'concat':
            self.fuse = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU()
            )

        # Back-projecting layers
        self.back_project_path = nn.Linear(256, path_input_dim)
        self.back_project_omic = nn.Linear(256, omic_input_dim)

        # Output layer
        self.classifier = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
            nn.Sigmoid()
        )

    def forward(self, omic, path):
        batch_size = omic.shape[0]

        # Initial processing
        path_features = self.path_fc(path)

        omic_features = self.omic_fc(omic)

        # Initialize context
        context_path = torch.zeros_like(path)
        context_omic = torch.zeros_like(omic)

        for _ in range(self.num_unroll_steps):
            # Fuse features
            if self.fusion == 'bilinear':
                # print(path_features.shape)
                # print(omic_features.shape)
                fused = self.fuse(path_features, omic_features)

            elif self.fusion == 'concat':
                fused = self.fuse(torch.cat((path_features, omic_features), dim=1))
            # Back-project
            context_path = self.back_project_path(fused)
            context_omic = self.back_project_omic(fused)

            # Update features with context
            path_features = self.path_fc(path + context_path)
            omic_features = self.omic_fc(omic + context_omic)

        # Final classification
        output = self.classifier(fused)

        return output


class ProFusMMF(nn.Module):
    def __init__(self, omic_input_dim, path_input_dim=2048, fusion='bilinear',
                 dropout=0.2, n_classes=2,dropinput=0.10,
                 scale_dim1=8, scale_dim2=8, gate_path=1,
                 gate_omic=1, skip=True, use_mlp=False,
                 num_unroll_steps=3,size_arg="small"):
        super(ProFusMMF, self).__init__()
        self.fusion = fusion
        self.size_dict_path = {"small": [path_input_dim, 1024, 512, 256, 64],
                               "big": [path_input_dim, 2048, 1024, 384, 64]}
        self.size_dict_omic = {'small': [512, 256]}
        self.n_classes = n_classes

        ### Deep Sets Architecture Construction
        size = self.size_dict_path[size_arg]
        if dropinput:
            fc = [nn.Dropout(dropinput), nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout),
                  nn.Linear(size[1], size[2]), nn.ReLU(), nn.Dropout(dropout)]
        else:
            fc = [nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout), nn.Linear(size[1], size[2]), nn.ReLU(),
                  nn.Dropout(dropout)]
        attention_net = Attn_Net_Gated(L=size[2], D=size[3], dropout=dropout, n_classes=1)
        fc.append(attention_net)
        self.attention_net = nn.Sequential(*fc)
        self.rho = nn.Sequential(*[nn.Linear(size[2], size[3]), nn.ReLU(), nn.Dropout(dropout)])

        ### Constructing Genomic SNN
        if self.fusion is not None:
            if use_mlp:
                Block = MLP_Block
            else:
                Block = SNN_Block

            hidden = self.size_dict_omic['small']
            fc_omic = [Block(dim1=omic_input_dim, dim2=hidden[0])]
            for i, _ in enumerate(hidden[1:]):
                fc_omic.append(Block(dim1=hidden[i], dim2=hidden[i + 1], dropout=0.25))
            self.fc_omic = nn.Sequential(*fc_omic)

            if self.fusion == 'concat':
                self.mm = nn.Sequential(
                    *[nn.Linear(256 * 2, size[3]), nn.ReLU(), nn.Linear(size[3], size[3]), nn.ReLU()])
            elif self.fusion == 'bilinear':
                self.mm = BilinearFusion(dim1=256, dim2=256, scale_dim1=scale_dim1, gate1=gate_path,
                                         scale_dim2=scale_dim2, gate2=gate_omic, skip=skip, mmhid=256)

        classifier_mm = [nn.Linear(size[3], size[4]), nn.ReLU(), nn.Linear(size[4], n_classes)]
        self.classifier_mm = nn.Sequential(*classifier_mm)


        self.num_unroll_steps = num_unroll_steps
        # Back-projecting layers
        self.back_project_path = nn.Linear(256, 512)
        self.back_project_omic = nn.Linear(256, omic_input_dim)

        # Output layer
        self.classifier = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
            nn.Sigmoid()
        )

    def forward(self, omic, path):
        x_path = path
        A, h_path = self.attention_net(x_path)  # A[bs,N,1]
        A = F.softmax(A, dim=1)  # [bs,N,1]
        A = A.squeeze(-1)  # [bs, N]
        hx = (h_path * A.unsqueeze(-1)).sum(dim=1)  # hx.shape = (bs, 512)
        h_path = self.rho(hx)

        x_omic = omic
        h_omic = self.fc_omic(x_omic)

        # Initialize context
        context_path = torch.zeros_like(hx)
        context_omic = torch.zeros_like(omic)

        for _ in range(self.num_unroll_steps):
            # Fuse features
            if self.fusion == 'bilinear':
                # print(path_features.shape)
                # print(omic_features.shape)
                fused = self.mm(h_path, h_omic)

            elif self.fusion == 'concat':
                fused = self.mm(torch.cat((h_path, h_omic), dim=1))
            # Back-project
            context_path = self.back_project_path(fused)
            context_omic = self.back_project_omic(fused)

            # Update features with context
            h_path = self.rho(hx + context_path)
            h_omic = self.fc_omic(omic + context_omic)

        # Final classification
        output = self.classifier(fused)

        return output



class ProFusMMF2(nn.Module):
    def __init__(self, omic_input_dim, path_input_dim=2048, fusion='bilinear',
                 dropout=0.2, n_classes=2,dropinput=0.10,
                 scale_dim1=8, scale_dim2=8, gate_path=1,
                 gate_omic=1, skip=True, use_mlp=False,
                 num_unroll_steps=5,size_arg="small"):
        super(ProFusMMF2, self).__init__()
        self.fusion = fusion
        self.size_dict_path = {"small": [path_input_dim, 1024, 512, 256, 64],
                               "big": [path_input_dim, 2048, 1024, 384, 64]}
        self.size_dict_omic = {'small': [512, 256]}
        self.n_classes = n_classes

        ### Deep Sets Architecture Construction
        size = self.size_dict_path[size_arg]
        if dropinput:
            fc = [nn.Dropout(dropinput), nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout),
                  nn.Linear(size[1], size[2]), nn.ReLU(), nn.Dropout(dropout)]
        else:
            fc = [nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout), nn.Linear(size[1], size[2]), nn.ReLU(),
                  nn.Dropout(dropout)]
        attention_net = Attn_Net_Gated(L=size[2], D=size[3], dropout=dropout, n_classes=1)
        fc.append(attention_net)
        self.attention_net = nn.Sequential(*fc)
        self.rho = nn.Sequential(*[nn.Linear(size[2], size[3]), nn.ReLU(), nn.Dropout(dropout)])

        ### Constructing Genomic SNN
        if self.fusion is not None:
            if use_mlp:
                Block = MLP_Block
            else:
                Block = SNN_Block

            hidden = self.size_dict_omic['small']
            fc_omic = [Block(dim1=omic_input_dim, dim2=hidden[0])]
            for i, _ in enumerate(hidden[1:]):
                fc_omic.append(Block(dim1=hidden[i], dim2=hidden[i + 1], dropout=0.25))
            self.fc_omic = nn.Sequential(*fc_omic)

            if self.fusion == 'concat':
                self.mm = nn.Sequential(
                    *[nn.Linear(256 * 2, size[3]), nn.ReLU(), nn.Linear(size[3], size[3]), nn.ReLU()])
            elif self.fusion == 'bilinear':
                self.mm = BilinearFusion(dim1=256, dim2=256, scale_dim1=scale_dim1, gate1=gate_path,
                                         scale_dim2=scale_dim2, gate2=gate_omic, skip=skip, mmhid=256)

        classifier_mm = [nn.Linear(size[3], size[4]), nn.ReLU(), nn.Linear(size[4], n_classes)]
        self.classifier_mm = nn.Sequential(*classifier_mm)


        self.num_unroll_steps = num_unroll_steps
        # Back-projecting layers
        self.back_project_path = nn.Linear(256, 512)
        self.back_project_omic = nn.Linear(256, omic_input_dim)

        # Output layer
        self.classifier = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
            nn.Sigmoid()
        )

    def forward(self, omic, path):
        x_path = path
        A, h_path = self.attention_net(x_path)  # A[bs,N,1]
        A = F.softmax(A, dim=1)  # [bs,N,1]
        A = A.squeeze(-1)  # [bs, N]
        hx = (h_path * A.unsqueeze(-1)).sum(dim=1)  # hx.shape = (bs, 512)256
        h_path = self.rho(hx)

        x_omic = omic
        h_omic = self.fc_omic(x_omic)

        # Initialize context
        context_path = torch.zeros_like(hx)
        context_omic = torch.zeros_like(omic)

        for _ in range(self.num_unroll_steps):
            # Fuse features
            if self.fusion == 'bilinear':
                # print(path_features.shape)
                # print(omic_features.shape)
                fused = self.mm(h_path, h_omic)

            elif self.fusion == 'concat':
                fused = self.mm(torch.cat((h_path, h_omic), dim=1))
            # Back-project
            context_path = self.back_project_path(fused)
            context_omic = self.back_project_omic(fused)

            # Update features with context
            h_path = self.rho(hx + context_path)
            h_omic = self.fc_omic(omic + context_omic)

        # Final classification
        output = self.classifier(fused)

        return output,hx
