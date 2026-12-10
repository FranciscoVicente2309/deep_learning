import torch;
import torch.nn as nn;


class AutoencoderEsteg(nn.Module):
    CLASSES = ["LIMPA", "TEXTO", "CODIGO"];

    def __init__(self):
        super().__init__();

        # Codificador Visual: 3x32x32 -> 16x16x16 -> 32x8x8
        self.codificador = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        );

        # Decodificador Visual (Sanitizador): 32x8x8 -> 16x16x16 -> 3x32x32
        self.decodificador = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        );

        # 3. Extrator de Características do Inspetor Neural (recebe plano LSB + resíduo = 6 canais)
        self.extrator_inspetor = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x8x8
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 64),
            nn.ReLU(),
        );

        # Saída A: Classificação Multiclasse (0: LIMPA | 1: TEXTO | 2: CODIGO)
        self.cabeca_veredito = nn.Linear(64, 3);

        # Saída B: Nível de Suspeita / Severidade (0.0 a 1.0 proporcional ao tamanho/força do ataque)
        self.cabeca_nivel = nn.Sequential(
            nn.Linear(64, 1),
            nn.Sigmoid(),
        );

    def _extrair_plano_lsb(self, x: torch.Tensor) -> torch.Tensor:
        bits = torch.round(x * 255.0).to(torch.uint8) & 1;
        return bits.float();

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latente = self.codificador(x);
        reconstruida = self.decodificador(latente);

        plano_lsb = self._extrair_plano_lsb(x);
        residuo = torch.abs(x - reconstruida);
        entrada_inspetor = torch.cat([plano_lsb, residuo], dim=1);

        caracteristicas = self.extrator_inspetor(entrada_inspetor);
        logits_veredito = self.cabeca_veredito(caracteristicas);
        nivel_suspeita = self.cabeca_nivel(caracteristicas);

        return reconstruida, logits_veredito, nivel_suspeita;

    def calcular_erro_por_imagem(self, x: torch.Tensor) -> torch.Tensor:
        reconstruida, _, _ = self.forward(x);
        return torch.mean((x - reconstruida) ** 2, dim=(1, 2, 3));

    @torch.no_grad()
    def inspecionar(self, imagem: torch.Tensor, limiar_mse: float = 0.0025) -> dict:
        """Executa a inspeção completa e identifica se há texto ou código oculto."""
        self.eval();
        dispositivo = next(self.parameters()).device;

        lote = imagem.unsqueeze(0).to(dispositivo) if imagem.dim() == 3 else imagem.to(dispositivo);
        reconstruida, logits_veredito, nivel_suspeita = self.forward(lote);

        probs = torch.softmax(logits_veredito, dim=1)[0];
        prob_limpa = probs[0].item() * 100.0;
        prob_texto = probs[1].item() * 100.0;
        prob_codigo = probs[2].item() * 100.0;
        prob_suspeita = prob_texto + prob_codigo;

        classe_idx = int(torch.argmax(probs).item());
        tipo_conteudo = self.CLASSES[classe_idx];
        eh_suspeita = classe_idx != 0;

        nivel_pct = nivel_suspeita[0].item() * 100.0;
        erro_mse = torch.mean((lote - reconstruida) ** 2).item();

        if not eh_suspeita:
            classificacao_nivel = "NENHUM (Limpa)";
        elif nivel_pct < 35.0:
            classificacao_nivel = "BAIXO";
        elif nivel_pct < 70.0:
            classificacao_nivel = "MÉDIO";
        else:
            classificacao_nivel = "ALTO";

        return {
            "veredito": "SUSPEITA" if eh_suspeita else "LIMPA",
            "tipo_conteudo": tipo_conteudo,
            "probabilidade_suspeita": prob_suspeita,
            "prob_limpa": prob_limpa,
            "prob_texto": prob_texto,
            "prob_codigo": prob_codigo,
            "nivel_suspeita_pct": nivel_pct,
            "grau_risco": classificacao_nivel,
            "erro_mse": erro_mse,
            "imagem_sanitizada": reconstruida.squeeze(0).cpu(),
        };