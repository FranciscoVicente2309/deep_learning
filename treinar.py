import os;
import random;
import string;
import torch;
import torch.nn as nn;
from dados.dataset import carregar_dados;
from modelos.autoencoder import AutoencoderEsteg;
from esteganografia.atacante import AtacanteLSB;


def _gerar_payload_variavel(capacidade_max_chars: int = 350) -> tuple[str, float]:
    tamanho = random.randint(8, capacidade_max_chars);
    alfabeto = string.ascii_letters + string.digits + "_-./:=+ ";
    payload = "".join(random.choices(alfabeto, k=tamanho));
    # Nível real de ocupação/severidade normalizado entre 0.05 e 1.0
    nivel_real = min(1.0, max(0.05, tamanho / capacidade_max_chars));
    return payload, nivel_real;


def treinar_modelo(epocas: int = 150, taxa_aprendizado: float = 1e-3, caminho_saida: str = "resultados/autoencoder_esteg.pth"):
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu");
    print(f"Iniciando treinamento no dispositivo: {dispositivo}");

    treino, val, _ = carregar_dados();
    modelo = AutoencoderEsteg().to(dispositivo);
    atacante = AtacanteLSB();

    criterio_mse = nn.MSELoss();
    criterio_veredito = nn.BCEWithLogitsLoss();
    criterio_nivel = nn.MSELoss();
    otimizador = torch.optim.Adam(modelo.parameters(), lr=taxa_aprendizado);

    historico_perda = [];

    for epoca in range(1, epocas + 1):
        modelo.train();
        perda_acumulada = 0.0;
        acertos_treino = 0;
        total_treino = 0;

        for imagens, _ in treino:
            imagens_limpas = imagens.to(dispositivo);
            tamanho_lote = imagens_limpas.size(0);
            metade = tamanho_lote // 2;

            entrada_mista = imagens_limpas.clone();
            rotulos_veredito = torch.zeros((tamanho_lote, 1), device=dispositivo);
            rotulos_nivel = torch.zeros((tamanho_lote, 1), device=dispositivo);

            for i in range(metade, tamanho_lote):
                payload, nivel_real = _gerar_payload_variavel();
                entrada_mista[i] = atacante.esconder(entrada_mista[i].cpu(), payload).to(dispositivo);
                rotulos_veredito[i] = 1.0;
                rotulos_nivel[i] = nivel_real;

            # 1. Perda de reconstrução pura (sanitizador)
            reconstruidas_limpas, _, _ = modelo(imagens_limpas);
            perda_rec = criterio_mse(reconstruidas_limpas, imagens_limpas);

            # 2. Perdas do inspetor neural (veredito + nível de suspeita)
            _, logits_veredito, nivel_previsto = modelo(entrada_mista);
            perda_cls = criterio_veredito(logits_veredito, rotulos_veredito);
            perda_niv = criterio_nivel(nivel_previsto, rotulos_nivel);

            perda_total = perda_rec + 0.1 * perda_cls + 0.2 * perda_niv;

            otimizador.zero_grad();
            perda_total.backward();
            otimizador.step();

            perda_acumulada += perda_total.item();
            previsoes = (torch.sigmoid(logits_veredito) >= 0.50).float();
            acertos_treino += (previsoes == rotulos_veredito).sum().item();
            total_treino += tamanho_lote;

        media_perda = perda_acumulada / len(treino);
        acc_treino = (acertos_treino / total_treino) * 100.0;
        historico_perda.append(media_perda);
        print(f"Época [{epoca:03d}/{epocas:03d}] - Perda: {media_perda:.6f} | Acurácia Rede: {acc_treino:.2f}%");

    # Calibração do limiar de anomalia MSE usando apenas imagens limpas
    modelo.eval();
    erros_validacao = [];

    with torch.no_grad():
        for imagens, _ in val:
            imagens = imagens.to(dispositivo);
            erros_lote = modelo.calcular_erro_por_imagem(imagens);
            erros_validacao.append(erros_lote.cpu());

    todos_erros_val = torch.cat(erros_validacao);
    limiar_anomalia = torch.quantile(todos_erros_val, 0.95).item();

    print(f"\nCalibração concluída! Limiar MSE: {limiar_anomalia:.6f}");

    os.makedirs(os.path.dirname(caminho_saida), exist_ok=True);
    torch.save({
        "pesos_modelo": modelo.state_dict(),
        "limiar_anomalia": limiar_anomalia,
        "historico_perda": historico_perda,
    }, caminho_saida);

    print(f"Modelo salvo com sucesso em: {caminho_saida}");


if __name__ == "__main__":
    treinar_modelo(epocas=50);