import torch;
import numpy as np;
from modelos.autoencoder import AutoencoderEsteg;


class InspetorEsteganografia:
    def __init__(self, caminho_modelo="resultados/autoencoder_esteg.pth"):
        self.dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu");
        checkpoint = torch.load(caminho_modelo, map_location=self.dispositivo, weights_only=True);

        self.modelo = AutoencoderEsteg().to(self.dispositivo);
        self.modelo.load_state_dict(checkpoint["pesos_modelo"]);
        self.modelo.eval();
        self.limiar_mse = checkpoint["limiar_anomalia"];

    def calcular_entropia_lsb(self, tensor_imagem):
        img_uint8 = (tensor_imagem.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8);
        bits_lsb = img_uint8 & 1;

        total_bits = bits_lsb.size;
        uns = np.sum(bits_lsb);
        zeros = total_bits - uns;

        p0 = zeros / total_bits;
        p1 = uns / total_bits;

        entropia = 0.0;
        if p0 > 0:
            entropia -= p0 * np.log2(p0);
        if p1 > 0:
            entropia -= p1 * np.log2(p1);

        proporcao_uns = float(p1);
        return float(entropia), proporcao_uns;

    def inspecionar(self, tensor_imagem):
        if tensor_imagem.dim() == 3:
            lote = tensor_imagem.unsqueeze(0).to(self.dispositivo);
        else:
            lote = tensor_imagem.to(self.dispositivo);

        with torch.no_grad():
            erro_mse = float(self.modelo.calcular_erro_por_imagem(lote).item());

        entropia_lsb, proporcao_uns = self.calcular_entropia_lsb(lote[0]);

        anomalia_visual = erro_mse > self.limiar_mse;
        anomalia_estatistica = entropia_lsb > 0.995;

        if anomalia_visual and anomalia_estatistica:
            veredito = "ALTO RISCO (Anomalia Visual + Estatística LSB)";
            infectada = True;
        elif anomalia_visual:
            veredito = "SUSPEITA (Erro de Reconstrução acima do Limiar)";
            infectada = True;
        elif anomalia_estatistica:
            veredito = "SUSPEITA (Entropia LSB Próxima de 1.0)";
            infectada = True;
        else:
            veredito = "LIMPA";
            infectada = False;

        return {
            "infectada": infectada,
            "veredito": veredito,
            "erro_mse": erro_mse,
            "limiar_mse": self.limiar_mse,
            "entropia_lsb": entropia_lsb,
            "proporcao_uns_lsb": proporcao_uns
        };