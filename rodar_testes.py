from dados.testes_codigo_dados.teste_dataset import rodar_teste_dataset;
from esteganografia.testes_codigo_esteganografia.teste_atacante import rodar_teste_atacante;
from modelos.testes_codigo_modelo.teste_autoencoder import rodar_teste_autoencoder;
from analisador.testes_codigo_inspetor.teste_inspetor import rodar_teste_inspetor

if __name__ == "__main__":
    print("=== Testando dataset ===");
    rodar_teste_dataset();

    print("\n=== Testando esteganografia LSB ===");
    rodar_teste_atacante();

    print("\n=== Testando autoencoder ===");
    rodar_teste_autoencoder();

    print("\n=== Testando autoencoder ===");
    rodar_teste_inspetor();
    
    print("\n Todos os testes concluídos com sucesso!");