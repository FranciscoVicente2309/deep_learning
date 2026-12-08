from dados.dataset import carregar_dados;
from esteganografia.atacante import AtacanteLSB;
from analisador.inspetor import InspetorEsteganografia;


def rodar_teste_inspetor():
    inspetor = InspetorEsteganografia("resultados/autoencoder_esteg.pth");
    _, _, teste = carregar_dados();

    imagens, _ = next(iter(teste));
    payload = "PAYLOAD_MALICIOSO_EXEC_SHELL_0x90909090" * 8;

    print(f"Limiar MSE calibrado: {inspetor.limiar_mse:.6f}\n");
    print("-" * 85);

    for i in range(5):
        img_limpa = imagens[i];
        atacante = AtacanteLSB()
        img_infectada = atacante.esconder(img_limpa, payload);

        res_limpa = inspetor.inspecionar(img_limpa);
        res_inf = inspetor.inspecionar(img_infectada);

        print(f"Imagem #{i+1}:");
        print(
            f"  [LIMPA]     MSE: {res_limpa['erro_mse']:.6f} | "
            f"Entropia LSB: {res_limpa['entropia_lsb']:.5f} | "
            f"Status: {res_limpa['veredito']}"
        );
        print(
            f"  [INFECTADA] MSE: {res_inf['erro_mse']:.6f} | "
            f"Entropia LSB: {res_inf['entropia_lsb']:.5f} | "
            f"Status: {res_inf['veredito']}"
        );
        print("-" * 85);


if __name__ == "__main__":
    rodar_teste_inspetor();