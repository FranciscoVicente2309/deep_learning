import torch;
from dados.dataset import carregar_dados;
from esteganografia.atacante import AtacanteLSB;


def rodar_teste_atacante():
    treino, _, _ = carregar_dados();
    imagens, _ = next(iter(treino));
    img_limpa = imagens[0];

    atacante = AtacanteLSB();
    segredo = "Mensagem secreta escondida no CIFAR-100!";

    img_suja = atacante.esconder(img_limpa, segredo);
    texto_recuperado = atacante.extrair(img_suja);

    diferenca = torch.abs(img_limpa - img_suja).max().item();

    print(f"Original:   {segredo}");
    print(f"Recuperado: {texto_recuperado}");
    print(f"Alteração máxima no pixel: {diferenca:.6f} (1/255 = {1/255:.6f})");

    assert texto_recuperado == segredo, "Falha: a mensagem recuperada difere da original!";
    print("Teste passou com sucesso!");


if __name__ == "__main__":
    rodar_teste_atacante();