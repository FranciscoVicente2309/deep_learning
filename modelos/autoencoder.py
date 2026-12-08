import torch;
import torch.nn as nn;


class AutoencoderEsteg(nn.Module):
    def __init__(self):
        super().__init__();

        # Codificador: 3x32x32 -> 16x16x16 -> 32x8x8
        self.codificador = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        );

        # Decodificador: 32x8x8 -> 16x16x16 -> 3x32x32
        self.decodificador = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),  # Garante saída no intervalo [0, 1] igual ao dataset
        );

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latente = self.codificador(x);
        reconstruida = self.decodificador(latente);
        return reconstruida;

        #retorna o mse calculado por ltoe
    def calcular_erro_por_imagem(self, x: torch.Tensor) -> torch.Tensor:
        reconstruida = self.forward(x);
        erro = torch.mean((x - reconstruida) ** 2, dim=(1, 2, 3));
        return erro;