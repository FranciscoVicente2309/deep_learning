import torch;
from modelos.autoencoder import AutoencoderEsteg;


def rodar_teste_autoencoder():
    modelo = AutoencoderEsteg();
    lote_falso = torch.rand(16, 3, 32, 32);

    saida = modelo(lote_falso);
    erros = modelo.calcular_erro_por_imagem(lote_falso);

    print(f"Entrada: {lote_falso.shape} | Saída: {saida.shape}");
    print(f"Erros por imagem (shape): {erros.shape} | Média MSE: {erros.mean().item():.6f}");

    assert saida.shape == lote_falso.shape, f"Erro: formato de saída {saida.shape} difere da entrada!";
    assert saida.min() >= 0.0 and saida.max() <= 1.0, "Erro: saída fora do intervalo [0, 1]!";
    assert erros.shape == (16,), f"Erro: esperado vetor de 16 erros, veio {erros.shape}";

    print("✅ Teste do Autoencoder passou com sucesso!");


if __name__ == "__main__":
    rodar_teste_autoencoder();