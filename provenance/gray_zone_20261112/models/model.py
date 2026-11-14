'''
7/8/2024:
Check the "None" issue. Why does 'none' work with dino and not with load_vitmae? You put a hotfix, but double-check this
'''

import os
import torchvision
import torch
import monai
from monai.transforms import Activations
import torch.nn as nn
import torchvision.models as models
from transformers import ViTFeatureExtractor, ViTMAEForPreTraining, ViTForImageClassification, Dinov2ForImageClassification, AutoImageProcessor, ViTModel, ViTImageProcessor
from gray_zone.models import dropout_resnet, resnest, vit, vgg
from gray_zone.models.coral import CoralLayer
from gray_zone.models.dino_vit import *
import collections
import json
import sys
from functools import reduce

'''
GHL Code
'''
from torchvision.models import efficientnet_b0, efficientnet_b1, efficientnet_b2, mobilenet_v3_small
from torchvision.models import EfficientNet_B0_Weights, EfficientNet_B1_Weights, EfficientNet_B2_Weights
from torchvision.models import resnet50, ResNet50_Weights, resnet34, ResNet34_Weights
from torchvision.models import vgg16_bn, VGG16_BN_Weights, vgg19_bn, VGG19_BN_Weights
from torchvision.models import efficientnet_v2_s, efficientnet_v2_m, EfficientNet_V2_S_Weights, EfficientNet_V2_M_Weights
from torchvision.models.efficientnet import FusedMBConv, MBConv, Conv2dNormActivation
# from mobileone import mobileone

# HuggingFace
from transformers import EfficientNetImageProcessor, EfficientNetForImageClassification
'''
GHL Code
'''

# Custom dropout modifier for the ViT(MAE)
# def set_dropout_rate(model, new_dropout_rate): # Chris added
#     for module in model.modules():
#         if isinstance(module, nn.Dropout):
#             module.p = new_dropout_rate

################
# Adding Dropout
################
def add_dropout2d_to_torchvision_densenet(model, dropout):

    # Assuming densenet is your DenseNet model
    all_denselayer_names = []

    # Specify the range for i and j based on the structure of your DenseNet
    num_dense_blocks = 100
    num_dense_layers = 100

    # Iterate through dense blocks and dense layers to find denselayer instances
    for i in range(1, num_dense_blocks + 1):
        for j in range(1, num_dense_layers + 1):
            feature_name = f'features.denseblock{i}.denselayer{j}'
            all_denselayer_names.append(feature_name)

    filtered_denselayer_names = []

    def get_attribute_by_string(model, attribute_string):
        return reduce(getattr, attribute_string.split('.'), model)

    for layer in all_denselayer_names:
        try: 
            really_exists = get_attribute_by_string(model, layer)
            filtered_denselayer_names.append(layer)
        except:
            continue

    for feature_name in filtered_denselayer_names:
        # Use getattr to dynamically access the layer based on the feature name
        denselayer = get_attribute_by_string(model, feature_name)

        # If the conv2_layer is not None, add dropout layer after it
        if denselayer is not None:
            denselayer.add_module("dropout", nn.Dropout2d(p=dropout))

def add_dropout_dino_resnet50(model, dropout_rate=0.5):
    # Add dropout after each block in layer3 and layer4
    for block in [model.layer1, model.layer2, model.layer3, model.layer4]:
        for i, bottleneck_block in enumerate(block):
            # Find the Sequential block at the end of each bottleneck
            sequential_block = None
            relu_block = None
            for module in bottleneck_block.children():
                if isinstance(module, nn.Sequential):
                    sequential_block = module
                elif isinstance(module, nn.ReLU):
                    relu_block = module

            if sequential_block is not None:
                # Add dropout layer after the Sequential block
                dropout_layer = nn.Dropout2d(p=dropout_rate)
                layer_name_with_dropout = f"dropout_{i}_seq"
                sequential_block.add_module(layer_name_with_dropout, dropout_layer)

            if relu_block is not None:
                if i == 0:
                    continue
                else:
                    # Add dropout layer after the ReLU block
                    dropout_layer = nn.Dropout2d(p=dropout_rate)
                    layer_name_with_dropout = f"dropout_{i}_relu"
                    bottleneck_block.add_module(layer_name_with_dropout, dropout_layer)

def add_dropout_to_effnet_v2_s_after_conv2d_recursive(module, dropout):
    """
    Recursively traverses the module to add Dropout2d layers after each Conv2d layer.
    """
    for name, layer in module.named_children():
        if isinstance(layer, nn.Conv2d):
            # Found Conv2d layer, add Dropout2d after it
            setattr(module, name, nn.Sequential(layer, nn.Dropout2d(p=dropout)))
        elif isinstance(layer, nn.Sequential) or isinstance(layer, nn.Module):
            # Recursively apply to sub-modules
            add_dropout_to_effnet_v2_s_after_conv2d_recursive(layer, dropout)

def add_dropout2d_to_efficientnet(model, dropout):
    add_dropout_to_effnet_v2_s_after_conv2d_recursive(model.features, dropout)
    return model

def add_dropout2d_to_efficientnet_second_attempt(model, dropout):

    for module in model.features:  # Accessing the second item in Sequential (index 1)
        if isinstance(module, nn.Sequential):  # Check if the module is FusedMBConv
            for sub_name, sub_module in module.named_children():
                if isinstance(sub_module, FusedMBConv):
                    try:
                        # Create a new Sequential with Dropout2d added
                        new_block = nn.Sequential(
                            sub_module.block[1][0],  # Conv2d
                            sub_module.block[1][1],  # BatchNorm2d
                            nn.Dropout(p=dropout))   # Dropout
                        
                        # Set the new block back to the original module
                        sub_module.block[1] = new_block

                    except:
                        continue

                elif isinstance(sub_module, MBConv):
                    new_block = nn.Sequential(
                            sub_module.block[3][0],  # Conv2d
                            sub_module.block[3][1],  # BatchNorm2d
                            nn.Dropout(p=dropout))   # Dropout
                        
                    # Set the new block back to the original module
                    sub_module.block[3] = new_block

    return model

def set_dropout_rate(model, dropout):
    """
    Sets the dropout rate for all Dropout layers
    """
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            print(f"Setting dropout rate for {m.__class__.__name__} to {dropout}")
            m.p = dropout

################
# Loading Models
################

def switch_weights_densenet121(weights_path, classes, dropout_rate):

    feature_extractor = AutoImageProcessor.from_pretrained('facebook/vit-mae-base') # Hardcoded here so we get ImageNet features

    # Load in torchvision model
    torchvision_densenet = getattr(torchvision.models, 'densenet121')
    torchvision_model = torchvision_densenet(pretrained=True)

    # Switch fine-tuned weights in torchvision model
    checkpoint = torch.load(weights_path, map_location='cpu')

    # Load the student's state_dict into the ResNet-50 model while matching keys
    student_state_dict = checkpoint['student']  # Assuming save_dict contains the student's state_dict

    # Initialize an empty OrderedDict to hold the backbone state_dict
    backbone_finetuned_state_dict = collections.OrderedDict()

    # Iterate through the items in student_state_dict and select keys starting with 'module.backbone'
    for key, value in student_state_dict.items():
        if key.startswith('module.backbone.'):
            # Remove the 'module.backbone.' prefix to get the corresponding key in the backbone
            new_key = key[len('module.backbone.'):]
            backbone_finetuned_state_dict[new_key] = value

    msg = torchvision_model.load_state_dict(backbone_finetuned_state_dict, strict=True)
    print(f'Message in DenseNet121 weight switching {msg}')

    # Load in MONAI model
    monai_densenet = getattr(monai.networks.nets, 'densenet121')
    monai_model = monai_densenet(spatial_dims=2,
                    in_channels=3,
                    out_channels=classes,
                    dropout_prob=float(dropout_rate),
                    pretrained=True)

    # Switch weights from fine-tuned torchvision to MONAI
    # Transfer weights
    state_dict_torchvision = torchvision_model.state_dict()
    state_dict_monai = monai_model.state_dict()

    # Manually map and copy weights
    for name_torchvision, param_torchvision in state_dict_torchvision.items():
        # Modify the name if necessary to match the MONAI model's structure
        if 'dense' in name_torchvision:
            name_torchvision_list = name_torchvision.split('.')
            name_torchvision_list.insert(3, 'layers')
            separator = '.'
            name_monai = separator.join(name_torchvision_list)
        else:
            name_monai = name_torchvision
        if name_monai in state_dict_monai:
            state_dict_monai[name_monai].copy_(param_torchvision)

    # Load the modified state dict into the MONAI model
    monai_model.load_state_dict(state_dict_monai)

    model = monai_model

    return feature_extractor, model

def load_vitmae_from_from_pretrained_w_weights(from_pretrained_model_path, weights_path, pretraining, classification, classes):

    feature_extractor = ViTFeatureExtractor.from_pretrained(from_pretrained_model_path)

    if weights_path == 'none' and pretraining:
        print('We are loading in a pretrained reconstruction model directly from the source (no weight switching).')
        model = ViTMAEForPreTraining.from_pretrained(from_pretrained_model_path)
    elif weights_path == 'none' and classification:
        print('We are loading in a pretrained classification model directly from the source (no weight switching).')
        model = ViTForImageClassification.from_pretrained(from_pretrained_model_path, num_labels=classes)

    if weights_path != 'none' and pretraining: # So, in this case, we are going to simply load in the fine-tuned weights to the pretraining
        print('We are loading in a pretrained reconstruction model architecture and then switching it out with fine-tuned weights.')
        model = ViTMAEForPreTraining.from_pretrained(from_pretrained_model_path)
        checkpoint = torch.load(weights_path, map_location='cpu')
        msg = model.load_state_dict(checkpoint, strict=False)
        print(f'Loading checkpoint weights for pretrained message: {msg}')
    elif weights_path != 'none' and classification: # So, in this case, we are going to replace the fine-tuned encoder of the pretrained (with weights loaded in)
        # to serve as the encoder to the classification
        print('We are loading in an ImageNet pretrained ViTMAE model, replacing the weights with a fine-tuned on custom data version, and then subsituting the encoder in a pretrained, but un-fine-tuned, classification model.')
        model_clf = ViTForImageClassification.from_pretrained('facebook/vit-mae-base', num_labels=classes)
        for name, param in model_clf.named_parameters():
            print(f'\nOriginal classification encoder')
            print(f"Parameter: {name}")
            print(param.data)
            break
        checkpoint = torch.load(weights_path, map_location='cpu')
        msg = model_clf.load_state_dict(checkpoint, strict=False)
        model = model_clf

    return feature_extractor, model

def load_dinov2_from_pretrained_w_weights_change_classification_head(from_pretrained_model_path, weights_path, classes):

    feature_extractor = AutoImageProcessor.from_pretrained(from_pretrained_model_path)

    if weights_path == 'None':
        print('We are loading in a pre-trained DINOv2 classification model and changing the classification head.')
        model = Dinov2ForImageClassification.from_pretrained(from_pretrained_model_path)
        # Access the feature dimension from the Dinov2Model
        in_features = model.classifier.in_features
        # Replace the 'classifier' layer with a new linear layer
        model.classifier = nn.Linear(in_features, classes)

    elif weights_path != 'None':
        print('We are loading in a pre-trained DINOv2 classification model and switching the classification head. We are then switching weights to something already trained.')
        checkpoint = torch.load(weights_path, map_location='cpu')
        msg = model.load_state_dict(checkpoint, strict=False)
        print(f'Loading checkpoint weights for pretrained message: {msg}')

    return feature_extractor, model

def load_dinov1_from_pretrained_w_weights_change_classification_head(from_pretrained_model_path, weights_path, classes):

    if 'no_fe' in from_pretrained_model_path:
        from_pretrained_model_path = from_pretrained_model_path.split('no_fe_')[-1]
        
    feature_extractor = AutoImageProcessor.from_pretrained('facebook/vit-mae-base') # Hardcoded here so we get ImageNet features

    if weights_path == 'None':
        print('We are loading in a pre-trained DINOv1 foundational model and adding the classification head.')
        model = torch.hub.load('facebookresearch/dino:main', from_pretrained_model_path)
        # Replacing the 'Identity()' head with a classifier head
        linear_classifier = nn.Sequential(
            nn.Linear(2048, classes)
            )

        model.fc = linear_classifier

    elif weights_path != 'None':
        print('We are loading in a pre-trained DINOv1 foundational model and adding the classification head. We are then switching foundational weights to something already trained.')
        model = torch.hub.load('facebookresearch/dino:main', from_pretrained_model_path)
        checkpoint = torch.load(weights_path, map_location='cpu')

        # Getting the student information from the checkpoint
        student_state_dict = checkpoint['student']  # The fine-tuning script saves several things, so we want only the student
        backbone_finetuned_state_dict = collections.OrderedDict() # We need to run through the 

        # Iterate through the items in student_state_dict and select keys starting with 'module.backbone'
        for key, value in student_state_dict.items():
            if key.startswith('module.backbone.'): # Getting only the module.backbone keys, as those will match with the un-fine-tuned model
                # Remove the 'module.backbone.' prefix to get the corresponding key in the backbone
                new_key = key[len('module.backbone.'):]
                backbone_finetuned_state_dict[new_key] = value

        msg = model.load_state_dict(backbone_finetuned_state_dict, strict=False)
        print(f'Loading checkpoint weights for pretrained message: {msg}')
        # Replacing the 'Identity()' head with a classifier head

        linear_classifier = nn.Sequential(
            nn.Linear(2048, classes)
            )

        model.fc = linear_classifier

    return feature_extractor, model

def load_dinov1_densenet121(weights_path, classes, dropout_rate):

    feature_extractor = AutoImageProcessor.from_pretrained('facebook/vit-mae-base') # Hardcoded here so we get ImageNet features
    if weights_path == 'None':
        print('We are loading in a DenseNet121 from MONAI and not switching the weights in the this function. Intended for later loading in best_model_epoch.pth for inference.')
        densenet = getattr(monai.networks.nets, 'densenet121')
        model = densenet(spatial_dims=2,
                            in_channels=3,
                            out_channels=classes,
                            dropout_prob=float(dropout_rate),
                            pretrained=True)
        model.class_layers.out = nn.Identity()
        linear_classifier = nn.Sequential(
            nn.Linear(1024, classes)
            )

        model.class_layers.out = linear_classifier

    elif weights_path != 'None':
        print('We are loading in a DenseNet121 from MONAI, switching out the weights to a fine-tuned version, and then adding a classification head. Intended for fine-tuning.')

        densenet = getattr(monai.networks.nets, 'densenet121')
        model = densenet(spatial_dims=2,
                            in_channels=3,
                            out_channels=classes,
                            dropout_prob=float(dropout_rate),
                            pretrained=True)
        model.class_layers.out = nn.Identity()
        checkpoint = torch.load(weights_path, map_location='cpu')

        # Load the student's state_dict into the model while matching keys
        student_state_dict = checkpoint['student']  # Assuming save_dict contains the student's state_dict

        # Initialize an empty OrderedDict to hold the backbone state_dict
        backbone_finetuned_state_dict = collections.OrderedDict()

        # Iterate through the items in student_state_dict and select keys starting with 'module.backbone'
        for key, value in student_state_dict.items():
            if key.startswith('module.backbone.'):
                # Remove the 'module.backbone.' prefix to get the corresponding key in the backbone
                new_key = key[len('module.backbone.'):]
                backbone_finetuned_state_dict[new_key] = value

        msg = model.load_state_dict(backbone_finetuned_state_dict, strict=False)
        print(f'Message in DenseNet121 weight switching {msg}')

        linear_classifier = nn.Sequential(
            nn.Linear(1024, classes)
            )

        model.class_layers.out = linear_classifier

    return feature_extractor, model

def load_dinov1_effhf_classifier(weights_path, num_labels):
    feature_extractor = AutoImageProcessor.from_pretrained('facebook/vit-mae-base')  # Hardcoded to get ImageNet features
    
    if weights_path == 'None':
        print('Loading EfficientNet from HuggingFace without changing weights. Intended for later loading of best_model_epoch.pth for inference.')
        model = EfficientNetForImageClassification.from_pretrained("google/efficientnet-b0")
        model.classifier = nn.Linear(1280, num_labels)  # Directly set the classifier without nn.Sequential

    elif weights_path != 'None':
        print('Loading EfficientNet from HuggingFace, switching out weights to a fine-tuned version, and adding a classification head. Intended for fine-tuning.')
        model = EfficientNetForImageClassification.from_pretrained("google/efficientnet-b0")
        model.classifier = nn.Identity()
        checkpoint = torch.load(weights_path, map_location='cpu')

        # Load the student's state_dict into the model while matching keys
        student_state_dict = checkpoint['student']  # Assuming save_dict contains the student's state_dict

        # Initialize an empty OrderedDict to hold the backbone state_dict
        backbone_finetuned_state_dict = collections.OrderedDict()

        # Iterate through the items in student_state_dict and select keys starting with 'module.backbone'
        for key, value in student_state_dict.items():
            if key.startswith('module.backbone.'):
                # Remove the 'module.backbone.' prefix to get the corresponding key in the backbone
                new_key = key[len('module.backbone.'):]
                backbone_finetuned_state_dict[new_key] = value

        msg = model.load_state_dict(backbone_finetuned_state_dict, strict=False)
        print(f'Message in EfficientNet weight switching: {msg}')

        # Directly set the classifier without nn.Sequential
        model.classifier = nn.Linear(1280, num_labels)

    return feature_extractor, model

def load_dinov1_effnetv2s_classifier(weights_path, num_labels):
    feature_extractor = AutoImageProcessor.from_pretrained('facebook/vit-mae-base')  # Hardcoded to get ImageNet features
    
    if weights_path == 'None':
        print('Loading EfficientNet without changing weights. Intended for later loading of best_model_epoch.pth for inference.')
        model = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_labels)  # Update the classifier layer

    elif weights_path != 'None':
        print('Loading EfficientNet, switching out weights to a fine-tuned version, and adding a classification head. Intended for fine-tuning.')
        model = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Identity()
        checkpoint = torch.load(weights_path, map_location='cpu')

        # Load the student's state_dict into the model while matching keys
        student_state_dict = checkpoint['student']  # Assuming save_dict contains the student's state_dict

        # Initialize an empty OrderedDict to hold the backbone state_dict
        backbone_finetuned_state_dict = collections.OrderedDict()

        # Iterate through the items in student_state_dict and select keys starting with 'module.backbone'
        for key, value in student_state_dict.items():
            if key.startswith('module.backbone.'):
                # Remove the 'module.backbone.' prefix to get the corresponding key in the backbone
                new_key = key[len('module.backbone.'):]
                backbone_finetuned_state_dict[new_key] = value

        msg = model.load_state_dict(backbone_finetuned_state_dict, strict=False)
        print(f'Message in EfficientNet weight switching: {msg}')

        # Update the classifier layer directly
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_labels)

    return feature_extractor, model

def load_dinov1_vit(weights_path, classes):

    feature_extractor = ViTImageProcessor.from_pretrained('facebook/vit-mae-base')
    if weights_path == 'None':
        print('We are loading in a dino_vit pretrained on ImageNet and adding an initialized classification head. Intended for downstream training.')
        model = DINO_ViT_SSL_Plus_Classifier(weights_path, num_labels=classes)
    elif weights_path !='None':
        print('We are loading a dino_vit, switching out the weight to another pretext-trained model, and adding an initialized classification head. Intended for downstream training.')
        model = DINO_ViT_SSL_Plus_Classifier(weights_path, num_labels=classes)

    return feature_extractor, model

def load_dinov1_effnet_v2_s_w_weights_change_classification_head(weights_path, classes):
    if weights_path == 'None':
        print('We are loading in a pretrained EfficientNetV2S and adding a classification head')
        model = efficientnet_v2_s(
            weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, classes)

    elif weights_path != 'None':
        print('We are loading in a DINOv1 pretext finetuned EfficientNetV2S and adding a classification head.')
        model = efficientnet_v2_s(
            weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        checkpoint = torch.load(weights_path, map_location='cpu')

        # Getting the student information from the checkpoint
        student_state_dict = checkpoint['student']  # The fine-tuning script saves several things, so we want only the student
        backbone_finetuned_state_dict = collections.OrderedDict() # We need to run through the 

        # Iterate through the items in student_state_dict and select keys starting with 'module.backbone'
        for key, value in student_state_dict.items():
            if key.startswith('module.backbone.'): # Getting only the module.backbone keys, as those will match with the un-fine-tuned model
                # Remove the 'module.backbone.' prefix to get the corresponding key in the backbone
                new_key = key[len('module.backbone.'):]
                backbone_finetuned_state_dict[new_key] = value

        msg = model.load_state_dict(backbone_finetuned_state_dict, strict=False)
        print(f'Loading checkpoint weights for pretrained message: {msg}')
        # Replacing the 'Identity()' head with a classifier head
       
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, classes)

        return model

def load_dinov1_effhf_w_weights_change_classification_head(weights_path, classes):
    feature_extractor = AutoImageProcessor.from_pretrained('facebook/vit-mae-base')  # Hardcoded to get ImageNet features
    
    if weights_path == 'None':
        print('We are loading in a pretrained HuggingFace EfficientNet_b0 and adding a classification head')

        model = EfficientNetForImageClassification.from_pretrained("google/efficientnet-b0")
        model.classifier = torch.nn.Linear(model.classifier.in_features, classes)
        print(model)

    elif weights_path != 'None':
        print('We are loading in a DINOv1 pretext finetuned HuggingFace EfficientNet_b0 and adding a classification head.')
        model = EfficientNetForImageClassification.from_pretrained("google/efficientnet-b0")
        checkpoint = torch.load(weights_path, map_location='cpu')

        # Getting the student information from the checkpoint
        student_state_dict = checkpoint['student']  # The fine-tuning script saves several things, so we want only the student
        backbone_finetuned_state_dict = collections.OrderedDict() # We need to run through the 

        # Iterate through the items in student_state_dict and select keys starting with 'module.backbone'
        for key, value in student_state_dict.items():
            if key.startswith('module.backbone.'): # Getting only the module.backbone keys, as those will match with the un-fine-tuned model
                # Remove the 'module.backbone.' prefix to get the corresponding key in the backbone
                new_key = key[len('module.backbone.'):]
                backbone_finetuned_state_dict[new_key] = value

        msg = model.load_state_dict(backbone_finetuned_state_dict, strict=False)
        print(f'Loading checkpoint weights for pretrained message: {msg}')
        
        # Replacing the 'Identity()' head with a classifier head
        model.classifier = torch.nn.Linear(model.classifier.in_features, classes)

        return model
    
def get_model(architecture: str,
              model_type: str,
              chkpt_path: str, # Chris added chkpt_path
              dropout_rate: float,
              n_class: int,
              device: str,
              transfer_learning: str,
              img_dim: list or tuple,
              output_path: str):
    """ Init model """
    feature_extractor = None
    output_channels, act = get_model_type_params(model_type, n_class)

    if 'dino_densenet121' in architecture:

        feature_extractor, model = load_dinov1_densenet121(chkpt_path, output_channels, dropout_rate)

    elif 'vit_b16_21k_ft1k' in architecture:
        model = timm.create_model(
            'vit_base_patch16_224.augreg_in21k_ft_in1k',
            pretrained=True,
            num_classes=output_channels,
            img_size=256,
            drop_rate=float(dropout_rate),
            attn_drop_rate=float(dropout_rate),
        )

    elif 'dino_resnet50' in architecture or 'no_fe_dino_' in architecture: # Chris added

        feature_extractor, model = load_dinov1_from_pretrained_w_weights_change_classification_head(architecture, chkpt_path, output_channels)

        add_dropout_dino_resnet50(model, dropout_rate)

        if "lin_probing" in model_type: # If we are doing Linear Probing, we are freezing everything but the final, classification layer
            print('We are applying Linear Probing. The following parameters will not be frozen:')
            for name, param in model.named_parameters():
                if 'classifier' not in name:  # Freeze all layers except the classifier (final, linear layer)
                    param.requires_grad = False
                else:
                    print(name, param)
                    
    elif 'resnet' in architecture:
        resnet = getattr(dropout_resnet, architecture) if float(dropout_rate) > 0 else getattr(torchvision.models,
                                                                                               architecture)
        model = resnet(pretrained=True)
        model.fc = torch.nn.Linear(model.fc.in_features, output_channels)

    elif 'resnest' in architecture:
        resnet = getattr(resnest, architecture)
        model = resnet(pretrained=True, final_drop=dropout_rate)
        model.fc = torch.nn.Linear(model.fc.in_features, output_channels)

    elif 'densenet' in architecture:
        densenet = getattr(monai.networks.nets, architecture)
        model = densenet(spatial_dims=2,
                         in_channels=3,
                         out_channels=output_channels,
                         dropout_prob=float(dropout_rate),
                         pretrained=True)
        # if chkpt_path != 'None':
        #         print(f'We are loading in a custom/fine-tuned DenseNet121 from {chkpt_path}')
        #         checkpoint = torch.load(chkpt_path, map_location='cpu')
        #         msg = model.load_state_dict(checkpoint, strict=False)
        #         print(f'Loading checkpoint weights for pretrained message: {msg}')


    elif 'vit-mae' in architecture: # Chris added

        feature_extractor, model = load_vitmae_from_from_pretrained_w_weights(architecture, chkpt_path, False, True, output_channels)

        set_dropout_rate(model, dropout_rate)

        if "lin_probing" in model_type: # If we are doing Linear Probing, we are freezing everything but the final, classification layer
            print('We are applying Linear Probing. The following parameters will not be frozen:')
            for name, param in model.named_parameters():
                if 'classifier' not in name:  # Freeze all layers except the classifier (final linear layer)
                    param.requires_grad = False
                else:
                    print(name, param)

    elif 'dinov2' in architecture: # Chris added

        feature_extractor, model = load_dinov2_from_pretrained_w_weights_change_classification_head(architecture, chkpt_path, output_channels)

        set_dropout_rate(model, dropout_rate)

        if "lin_probing" in model_type: # If we are doing Linear Probing, we are freezing everything but the final, classification layer
            print('We are applying Linear Probing. The following parameters will not be frozen:')
            for name, param in model.named_parameters():
                if 'classifier' not in name:  # Freeze all layers except the classifier (final linear layer)
                    param.requires_grad = False
                else:
                    print(name, param)

    elif  'dino_vitb16' in architecture:
        feature_extractor = ViTImageProcessor.from_pretrained('facebook/vit-mae-base')
        if chkpt_path == 'None':
            print('We are loading in a dino_vit pretrained on ImageNet and adding an initialized classification head. Intended for downstream training.')
            model = DINO_ViT_SSL_Plus_Classifier(chkpt_path, num_labels=output_channels)
        elif chkpt_path !='None':
            print('We are loading a dino_vit, switching out the weight to another pretext-trained model, and adding an initialized classification head. Intended for downstream training.')
            model = DINO_ViT_SSL_Plus_Classifier(chkpt_path, num_labels=output_channels)

        set_dropout_rate(model, dropout=dropout_rate)

    elif 'dino_vitb16_classifier' in architecture:
        print('We are creating a custom dino_vitb with a classification head and switching out the weights to backbone AND classififcation head. Intended for continued training or inference.')
        feature_extractor = ViTImageProcessor.from_pretrained('facebook/vit-mae-base')
        model = DINO_ViT_Classifier(weights_path = chkpt_path, num_labels=output_channels)

        set_dropout_rate(model, dropout=dropout_rate)

    elif 'dino_eff_hf_classifier' in architecture:
        print('We are creating a custom HuggingFace EfficientNet with a classification head and switching out the weights to backbone AND classififcation head. Intended for continued training or inference.')
        feature_extractor, model = load_dinov1_effhf_classifier(weights_path = chkpt_path, num_labels=output_channels)
    
    elif 'dino_eff_v2_s_classifier' in architecture:
        print('We are creating a custom EfficientNetV2S with a classification head and switching out the weights to backbone AND classififcation head. Intended for continued training or inference.')
        feature_extractor, model = load_dinov1_effnetv2s_classifier(weights_path = chkpt_path, num_labels=output_channels)

    elif 'google' in architecture: # Google vit
        feature_extractor, model = load_vitmae_from_from_pretrained_w_weights(architecture, chkpt_path, False, True, output_channels)
        
        set_dropout_rate(model, dropout_rate)

    ###### GHL ADDITIONS ######
    elif 'vgg' in architecture:
        vgg_model = getattr(vgg, architecture)
        model = vgg_model(num_classes=output_channels, dropout=dropout_rate)

    elif 'eff0' in architecture:
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, output_channels)
    elif 'eff1' in architecture:
        model = efficientnet_b1(weights=EfficientNet_B1_Weights.IMAGENET1K_V1)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, output_channels)
    elif 'eff2' in architecture:
        model = efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, output_channels)
    elif 'eff_v2_s_projector' in architecture:
        model = efficientnet_v2_s(
            weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        model.classifier[-1] = torch.nn.Sequential(
            torch.nn.Linear(model.classifier[-1].in_features, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(512, output_channels))
        
    elif 'dino_eff_v2_s' in architecture:

        model = load_dinov1_effnet_v2_s_w_weights_change_classification_head(chkpt_path, output_channels)

        # add_dropout2d_to_efficientnet(model, dropout=dropout_rate)
        add_dropout2d_to_efficientnet_second_attempt(model, dropout=dropout_rate)
        set_dropout_rate(model, dropout=dropout_rate)

    elif 'eff_v2_s' in architecture:
        model = efficientnet_v2_s(
            weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, output_channels)
        
        # add_dropout2d_to_efficientnet(model, dropout=dropout_rate)
        add_dropout2d_to_efficientnet_second_attempt(model, dropout=dropout_rate)
        set_dropout_rate(model, dropout=dropout_rate)

    elif 'dino_eff_hf' in architecture:

        model = load_dinov1_effhf_w_weights_change_classification_head(chkpt_path, output_channels)
        set_dropout_rate(model, dropout=dropout_rate)

    elif 'eff_hf' in architecture:
        model = EfficientNetForImageClassification.from_pretrained("google/efficientnet-b0")
        model.classifier = torch.nn.Linear(model.classifier.in_features, output_channels)
        set_dropout_rate(model, dropout=dropout_rate)


    elif 'eff_v2_m' in architecture:
        model = efficientnet_v2_m(
            weights=EfficientNet_V2_M_Weights.IMAGENET1K_V1)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, output_channels)
    elif 'mobilenet' in architecture:
        model = mobilenet_v3_small(pretrained=True)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, output_channels)
    elif 'mobileone' in architecture:
        checkpoint = torch.load(
            'models/mobile_one/mobileone_s4_unfused.pth.tar')
        model = mobileone(variant='s4')
        model.load_state_dict(checkpoint)
        model.linear = torch.nn.Sequential(
            torch.nn.Linear(
                model.classifier[-1].in_features, model.classifier[-1].in_features),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(model.classifier[-1].in_features, output_channels))
    ###### GHL ADDITIONS ######

    else:
        raise ValueError("Only ResNet or Densenet models are available.")
    
    # Saving model architecture
    with open(os.path.join(output_path, 'model_arch.txt'), 'w') as f:
        sys.stdout = f
        print(model)
        sys.stdout = sys.__stdout__  # Reset stdout to its original state

    # To device
    model = model.to(device)

    # Ordinal model requires a particular last layer to ensure coherent prediction (monotonic prediction)
    if model_type == 'ordinal':
        model = torch.nn.Sequential(
            model,
            CoralLayer(output_channels, n_class)
        )
        model = model.to(device)

    # Transfer weights if transfer learning
    if transfer_learning is not None:
        pretrained_dict = {k: v for k, v in torch.load(transfer_learning, map_location=device).items() if
                           k in model.state_dict()
                           and v.size() == model.state_dict()[k].size()}
        model.state_dict().update(pretrained_dict)
        model.load_state_dict(model.state_dict())


    return model, act, feature_extractor


def get_model_type_params(model_type: str,
                          n_class: int):
    if model_type == 'ordinal':
        # Intermediate number of nodes
        out_channels = 10
        act = Activations(sigmoid=True)
    elif model_type == 'regression':
        out_channels = 1
        act = Activations(other=lambda x: x)
    elif 'classification' in model_type: # Changed here from "elif model_type == 'classification'"" so we can add 'lin_probing', as well.
        # Multiclass model
        if n_class > 2:
            act = torch.nn.Softmax(dim=1)
            out_channels = n_class
        # Binary model
        else:
            act = Activations(sigmoid=True)
            out_channels = 1
    else:
        raise ValueError("Model type needs to be 'ordinal', 'regression' or 'classification'")

    return out_channels, act
