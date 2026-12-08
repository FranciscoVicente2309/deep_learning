import torch;


class AtacanteLSB:

    def __init__(self, delimitador: str = "####FIM####"):
        self.delimitador = delimitador;

    def _texto_para_bit(self, texto: str) -> list[int]:
        mensagem_completa = texto + self.delimitador;
        bits = [];

        for char in mensagem_completa:
            binario = format(ord(char), "08b");
            bits.extend([int(b) for b in binario]);

        return bits;

    def bit_para_texto(self, bits: list[int]) -> str:
        caracteres = [];

        for i in range(0, len(bits), 8):
            byte = bits[i : i + 8];

            if len(byte) < 8:
                break;

            valor_ascii = int("".join(map(str, byte)), 2);
            caracteres.append(chr(valor_ascii));

            texto = "".join(caracteres);
            if texto.endswith(self.delimitador):
                return texto[: -len(self.delimitador)];

        return "".join(caracteres);

    def esconder(self, imagem: torch.Tensor, mensagem: str) -> torch.Tensor:
        bits = self._texto_para_bit(mensagem);
        capacidade_maxima = imagem.numel();

        if len(bits) > capacidade_maxima:
            raise ValueError("mensagem grande, volte");

        imagem_uint8 = torch.round(imagem * 255).to(torch.uint8).clone();
        achatada = imagem_uint8.flatten();

        for i, bit in enumerate(bits):
            achatada[i] = (achatada[i] & 254) | bit;

        imagem_adulterada = (achatada.view_as(imagem).to(torch.float32)) / 255.0;
        return imagem_adulterada;

    def extrair(self, imagem_adulterada: torch.Tensor) -> str:
        imagem_uint8 = torch.round(imagem_adulterada * 255).to(torch.uint8);
        achatada = imagem_uint8.flatten();

        bits = (achatada & 1).tolist();
        return self.bit_para_texto(bits);
