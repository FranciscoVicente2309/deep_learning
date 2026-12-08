#imports

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

#função para carregar dados, os dados estao na pasta "daods/brutos, lembra de botar no relatorio, lembra de testar mudança no tamanho do lote"
def carregar_dados (diretorio_dados= "dados/brutos", tamanho_lote = 128, semente = 42):

    torch.manual_seed(semente);
    
    transformacao = transforms.ToTensor();
    #carregamento de imagens, pergunte se ele deixa usar o cifar100
    dataset_treino_completo = datasets.CIFAR100(root = diretorio_dados, train= True, download= True, transform= transformacao);
    dataset_teste = datasets.CIFAR100(root = diretorio_dados, train= False, transform= transformacao, download= True);

    tamanho_treino = int(0.8* len(dataset_treino_completo));
    tamanho_valido = len(dataset_treino_completo) - tamanho_treino;

    dataset_treino, dataset_valido = random_split(dataset_treino_completo, [tamanho_treino, tamanho_valido]);

    lotes_treino = DataLoader(dataset_treino, batch_size= tamanho_lote, shuffle= True);
    #aqui n precisa de shuffle
    lotes_valido = DataLoader(dataset_valido, batch_size= tamanho_lote, shuffle= False);
    lotes_teste = DataLoader(dataset_teste, batch_size= tamanho_lote, shuffle= False);

    return lotes_teste, lotes_treino , lotes_valido;




