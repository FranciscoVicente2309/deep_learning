import torch;
from dados.dataset import carregar_dados;


def rodar_teste_dataset():
    treino, val, teste = carregar_dados();
    imagens, rotulos = next(iter(treino));

    print(f"CIFAR-100 carregado! Formato do lote: {imagens.shape}");
    print(f"Valor mínimo: {imagens.min():.2f} | Valor máximo: {imagens.max():.2f}");

    # Validações automáticas para garantir integridade dos tensores
    assert imagens.ndim == 4, f"Erro: esperado tensor 4D (lote, C, H, W), veio {imagens.ndim}D";
    assert imagens.shape[1:] == (3, 32, 32), f"Erro: formato de imagem inesperado {imagens.shape[1:]}";
    assert imagens.min() >= 0.0 and imagens.max() <= 1.0, "Erro: pixels fora do intervalo [0, 1]";

    print("Teste do dataset passou com sucesso!");


if __name__ == "__main__":
    rodar_teste_dataset();