import os;
import torch;
import torch.nn as nn;
from dados.dataset import carregar_dados;
from modelos.autoencoder import AutoencoderEsteg;


def treinar_modelo(epocas: int = 30, taxa_aprendizado: float = 1e-3, caminho_saida: str = "resultados/autoencoder_esteg.pth"):
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu");
    print(f"Iniciando treinamento no dispositivo: {dispositivo}");

    treino, val, _ = carregar_dados();
    modelo = AutoencoderEsteg().to(dispositivo);

    criterio = nn.MSELoss();
    otimizador = torch.optim.Adam(modelo.parameters(), lr=taxa_aprendizado);

    historico_perda = [];

    for epoca in range(1, epocas + 1):
        modelo.train();
        perda_acumulada = 0.0;

        for imagens, _ in treino:
            imagens = imagens.to(dispositivo);

            reconstruidas = modelo(imagens);
            perda = criterio(reconstruidas, imagens);

            otimizador.zero_grad();
            perda.backward();
            otimizador.step();

            perda_acumulada += perda.item();

        media_perda = perda_acumulada / len(treino);
        historico_perda.append(media_perda);
        print(f"Época [{epoca:02d}/{epocas:02d}] - Perda MSE Treino: {media_perda:.6f}");

    # Calibração do limiar de anomalia usando o conjunto de validação (apenas imagens limpas)
    modelo.eval();
    erros_validacao = [];

    with torch.no_grad():
        for imagens, _ in val:
            imagens = imagens.to(dispositivo);
            erros_lote = modelo.calcular_erro_por_imagem(imagens);
            erros_validacao.append(erros_lote.cpu());

    todos_erros_val = torch.cat(erros_validacao);
    limiar_anomalia = torch.quantile(todos_erros_val, 0.95).item();

    print(f"\nCalibração concluída! Limiar de anomalia (Percentil 95%): {limiar_anomalia:.6f}");

    os.makedirs(os.path.dirname(caminho_saida), exist_ok=True);
    torch.save({
        "pesos_modelo": modelo.state_dict(),
        "limiar_anomalia": limiar_anomalia,
        "historico_perda": historico_perda,
    }, caminho_saida);

    print(f"Modelo e limiar salvos com sucesso em: {caminho_saida}");


if __name__ == "__main__":
    treinar_modelo(epocas=150);