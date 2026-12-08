import os;
import torch;
import matplotlib.pyplot as plt;
import numpy as np;
from modelos.autoencoder import AutoencoderEsteg;
from dados.dataset import carregar_dados;


def gerar_graficos():
    os.makedirs("graficos", exist_ok=True);
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu");
    checkpoint = torch.load("resultados/autoencoder_esteg.pth", map_location=dispositivo, weights_only=True);

    modelo = AutoencoderEsteg().to(dispositivo);
    modelo.load_state_dict(checkpoint["pesos_modelo"]);
    modelo.eval();
    limiar = checkpoint["limiar_anomalia"];

    _, _, teste = carregar_dados();

    # 1. Coletar erros MSE no conjunto de teste
    erros = [];
    with torch.no_grad():
        for imagens, _ in teste:
            imagens = imagens.to(dispositivo);
            erros_lote = modelo.calcular_erro_por_imagem(imagens);
            erros.extend(erros_lote.cpu().numpy());
    erros = np.array(erros);

    # 2. Pegar 5 imagens de teste para visualizar reconstrução
    amostras, _ = next(iter(teste));
    amostras_gpu = amostras[:5].to(dispositivo);
    with torch.no_grad():
        reconstruidas = modelo(amostras_gpu).cpu();

    # --- Gráfico 1: Histograma de Erros + Limiar ---
    plt.figure(figsize=(10, 4));
    plt.hist(erros, bins=50, color="steelblue", alpha=0.8, edgecolor="black");
    plt.axvline(limiar, color="red", linestyle="--", linewidth=2, label=f"Limiar 95% ({limiar:.6f})");
    plt.title("Distribuição do Erro MSE no Conjunto de Teste");
    plt.xlabel("Erro MSE por Imagem");
    plt.ylabel("Quantidade de Imagens");
    plt.legend();
    plt.grid(True, alpha=0.3);
    plt.tight_layout();
    plt.savefig("graficos/histograma_erros.png", dpi=150);
    plt.show();

    # --- Gráfico 2: Original vs Reconstruída vs Mapa de Diferença ---
    fig, eixos = plt.subplots(3, 5, figsize=(12, 7));
    for i in range(5):
        orig = amostras[i].permute(1, 2, 0).numpy();
        rec = reconstruidas[i].permute(1, 2, 0).clamp(0, 1).numpy();
        diff = np.abs(orig - rec).mean(axis=2);

        eixos[0, i].imshow(orig);
        eixos[0, i].set_title(f"Original #{i+1}");
        eixos[0, i].axis("off");

        eixos[1, i].imshow(rec);
        eixos[1, i].set_title("Reconstruída");
        eixos[1, i].axis("off");

        eixos[2, i].imshow(diff, cmap="hot", vmin=0, vmax=0.15);
        eixos[2, i].set_title(f"Erro: {erros[i]:.5f}");
        eixos[2, i].axis("off");

    plt.tight_layout();
    plt.savefig("graficos/reconstrucoes.png", dpi=150);
    plt.show();


if __name__ == "__main__":
    gerar_graficos();