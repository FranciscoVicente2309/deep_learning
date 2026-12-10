import torch;
from dados.dataset import carregar_dados;
from esteganografia.atacante import AtacanteLSB;
from analisador.inspetor import InspetorEsteganografia;


def rodar_teste_inspetor():
    _, _, teste = carregar_dados();
    inspetor = InspetorEsteganografia("resultados/autoencoder_esteg.pth");
    atacante = AtacanteLSB();

    print(f"Limiar MSE calibrado: {inspetor.limiar_mse:.6f}\n");
    print("-" * 85);

    imagens_teste, _ = next(iter(teste));

    cenarios = [
        ("Limpa (sem ataque)", None),
        ("Ataque Leve (15 chars)", "A" * 15),
        ("Ataque Médio (150 chars)", "SecretPayload_" * 10 + "1234567890"),
        ("Ataque Pesado (340 chars)", "MaliciousCode_" * 24 + "1234"),
    ];

    acertos = 0;
    total = 0;

    for idx in range(20):
        img_base = imagens_teste[idx];
        print(f"Imagem #{idx + 1}:");

        for nome_cenario, payload in cenarios:
            if payload is None:
                img_analise = img_base;
                esperado = "LIMPA";
            else:
                img_analise = atacante.esconder(img_base, payload);
                esperado = "SUSPEITA";

            res = inspetor.inspecionar(img_analise);
            total += 1;

            if res["veredito"] == esperado:
                acertos += 1;
                aviso = "";
            else:
                aviso = " <-- FALSO POSITIVO" if esperado == "LIMPA" else " <-- FALSO NEGATIVO";

            print(
                f"  [{nome_cenario:<26}] -> Veredito: {res['veredito']:<8} | "
                f"Prob: {res['probabilidade_suspeita']:6.2f}% | "
                f"Nível: {res['nivel_suspeita_pct']:6.2f}% ({res['grau_risco']:<14}) | "
                f"MSE: {res['erro_mse']:.6f}{aviso}"
            );

        print("-" * 85);

    print(f"✅ Teste finalizado! Acertos: {acertos}/{total} ({(acertos / total) * 100:.2f}%)");


if __name__ == "__main__":
    rodar_teste_inspetor();