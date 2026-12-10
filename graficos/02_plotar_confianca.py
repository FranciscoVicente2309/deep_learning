import matplotlib.pyplot as plt
import numpy as np

# 1. Dados do teste de generalização (cenários inéditos)
cenarios = [
    'Imagem Limpa\n(Controle)',
    'Texto Curto / Médio\n(Linguagem Natural)',
    'Linguagem C\n(Código Compilado)',
    'Rust\n(Código Moderno)',
    'Shell Script\n(Automação/Bash)',
    'Query SQL\n(Banco de Dados)'
]

# Probabilidades médias previstas pelo modelo (%)
prob_limpa  = np.array([99.9,  0.0,  0.0,  0.0,  0.0,  0.0])
prob_texto  = np.array([ 0.1, 99.4,  0.3,  0.2,  0.5, 10.5])
prob_codigo = np.array([ 0.0,  0.6, 99.7, 99.8, 99.5, 89.5])

# 2. Configuração visual (Estilo moderno para slides)
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#555555'
plt.rcParams['axes.linewidth'] = 0.8

fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)

# Paleta de cores harmonizada com o tema roxo/escuro dos seus slides
cor_limpa  = '#2ECC71'  # Verde esmeralda (Seguro)
cor_texto  = '#3498DB'  # Azul claro (Texto)
cor_codigo = '#9B59B6'  # Roxo vibrante (Código / Alerta)

y_pos = np.arange(len(cenarios))
altura_barra = 0.58

# Barras empilhadas horizontais
p1 = ax.barh(y_pos, prob_limpa, height=altura_barra, color=cor_limpa, label='LIMPA')
p2 = ax.barh(y_pos, prob_texto, left=prob_limpa, height=altura_barra, color=cor_texto, label='TEXTO')
p3 = ax.barh(y_pos, prob_codigo, left=prob_limpa + prob_texto, height=altura_barra, color=cor_codigo, label='CODIGO')

# 3. Adicionar rótulos de porcentagem dentro das barras (apenas valores >= 5%)
for i in range(len(cenarios)):
    if prob_limpa[i] >= 5:
        ax.text(prob_limpa[i] / 2, y_pos[i], f'{prob_limpa[i]:.1f}%',
                va='center', ha='center', color='white', fontweight='bold', fontsize=10)
    if prob_texto[i] >= 5:
        ax.text(prob_limpa[i] + prob_texto[i] / 2, y_pos[i], f'{prob_texto[i]:.1f}%',
                va='center', ha='center', color='white', fontweight='bold', fontsize=10)
    if prob_codigo[i] >= 5:
        ax.text(prob_limpa[i] + prob_texto[i] + prob_codigo[i] / 2, y_pos[i], f'{prob_codigo[i]:.1f}%',
                va='center', ha='center', color='white', fontweight='bold', fontsize=10)

# 4. Eixos, títulos e legenda
ax.set_yticks(y_pos)
ax.set_yticklabels(cenarios, fontsize=10.5, fontweight='bold', color='#222222')
ax.invert_yaxis()  # De cima para baixo
ax.set_xlim(0, 100)
ax.set_xlabel('Confiança Média Prevista pelo Modelo (%)', fontsize=11, fontweight='bold', color='#222222', labelpad=10)
ax.set_title('Distribuição de Probabilidade por Tipo de Payload (Generalização)', fontsize=13.5, fontweight='bold', color='#111111', pad=18)

# Remove bordas desnecessárias
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', linestyle='--', alpha=0.4, color='#888888')
ax.set_axisbelow(True)

# Legenda no topo
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False, fontsize=10.5)

plt.tight_layout()
plt.savefig('resultados/grafico_confianca_payload.png', dpi=300, bbox_inches='tight')
print("Gráfico salvo com sucesso em: resultados/grafico_confianca_payload.png")
plt.show()