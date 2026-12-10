import torch;
from modelos.autoencoder import AutoencoderEsteg;


class InspetorEsteganografia:
    def __init__(self, caminho_modelo: str = "resultados/autoencoder_esteg.pth"):
        self.dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu");
        checkpoint = torch.load(caminho_modelo, map_location=self.dispositivo);

        self.modelo = AutoencoderEsteg().to(self.dispositivo);
        self.modelo.load_state_dict(checkpoint["pesos_modelo"]);
        self.modelo.eval();

        self.limiar_mse = checkpoint["limiar_anomalia"];

    def analisar_imagem(self, imagem: torch.Tensor) -> dict:
        return self.modelo.inspecionar(imagem, limiar_mse=self.limiar_mse);

    def inspecionar(self, imagem: torch.Tensor) -> dict:
        return self.analisar_imagem(imagem);