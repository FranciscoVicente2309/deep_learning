import torch;
from modelos.autoencoder import AutoencoderEsteg;


def rodar_teste_autoencoder():
    modelo = AutoencoderEsteg();
    lote_falso = torch.rand(16, 3, 32, 32);

    reconstruida, logits_veredito, nivel_suspeita = modelo(lote_falso);
    erros = modelo.calcular_erro_por_imagem(lote_falso);

    print(f"Entrada: {lote_falso.shape} | Reconstruída: {reconstruida.shape}");
    print(f"Logits Veredito: {logits_veredito.shape} | Nível Suspeita: {nivel_suspeita.shape}");
    print(f"Erros por imagem (shape): {erros.shape} | Média MSE: {erros.mean().item():.6f}");

    assert reconstruida.shape == lote_falso.shape, f"Erro: formato de saída {reconstruida.shape} difere da entrada!";
    assert reconstruida.min() >= 0.0 and reconstruida.max() <= 1.0, "Erro: saída fora do intervalo [0, 1]!";
    assert logits_veredito.shape == (16, 1), f"Erro: esperado (16, 1) para veredito, veio {logits_veredito.shape}";
    assert nivel_suspeita.shape == (16, 1), f"Erro: esperado (16, 1) para nível, veio {nivel_suspeita.shape}";
    assert nivel_suspeita.min() >= 0.0 and nivel_suspeita.max() <= 1.0, "Erro: nível de suspeita fora de [0, 1]!";
    assert erros.shape == (16,), f"Erro: esperado vetor de 16 erros, veio {erros.shape}";

    # Testa o método completo inspecionar() em uma imagem individual (3x32x32)
    resultado_inspecao = modelo.inspecionar(lote_falso[0]);
    chaves_esperadas = {
        "veredito",
        "probabilidade_suspeita",
        "nivel_suspeita_pct",
        "grau_risco",
        "erro_mse",
        "imagem_sanitizada",
    };

    assert chaves_esperadas.issubset(resultado_inspecao.keys()), "Erro: chaves ausentes no retorno de inspecionar()!";
    assert resultado_inspecao["veredito"] in ("LIMPA", "SUSPEITA"), "Erro: veredito inválido!";
    assert resultado_inspecao["imagem_sanitizada"].shape == (3, 32, 32), "Erro: imagem sanitizada com shape errado!";

    print(
        f"Inspeção Neural (imagem unitária) -> Veredito: {resultado_inspecao['veredito']} | "
        f"Prob: {resultado_inspecao['probabilidade_suspeita']:.2f}% | "
        f"Nível: {resultado_inspecao['nivel_suspeita_pct']:.2f}% ({resultado_inspecao['grau_risco']})"
    );
    print("✅ Teste do Autoencoder + Inspetor Neural passou com sucesso!");


if __name__ == "__main__":
    rodar_teste_autoencoder();