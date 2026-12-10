=== Testando dataset ===
CIFAR-100 carregado! Formato do lote: torch.Size([128, 3, 32, 32])
Valor mínimo: 0.00 | Valor máximo: 1.00
Teste do dataset passou com sucesso!

=== Testando esteganografia LSB ===
Original:   Mensagem secreta escondida no CIFAR-100!
Recuperado: Mensagem secreta escondida no CIFAR-100!
Alteração máxima no pixel: 0.003922 (1/255 = 0.003922)
Teste passou com sucesso!

=== Testando autoencoder ===
Entrada: torch.Size([16, 3, 32, 32]) | Reconstruída: torch.Size([16, 3, 32, 32])
Logits Veredito: torch.Size([16, 1]) | Nível Suspeita: torch.Size([16, 1])
Erros por imagem (shape): torch.Size([16]) | Média MSE: 0.084372
Inspeção Neural (imagem unitária) -> Veredito: SUSPEITA | Prob: 47.78% | Nível: 49.19% (MÉDIO)
✅ Teste do Autoencoder + Inspetor Neural passou com sucesso!

=== Testando autoencoder ===
Limiar MSE calibrado: 0.004147

-------------------------------------------------------------------------------------
Imagem #1:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.12% (NENHUM (Limpa)) | MSE: 0.001651
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   6.57% (BAIXO         ) | MSE: 0.001652
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  49.43% (MÉDIO         ) | MSE: 0.001650
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.25% (ALTO          ) | MSE: 0.001651
-------------------------------------------------------------------------------------
Imagem #2:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.16% (NENHUM (Limpa)) | MSE: 0.001740
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   8.66% (BAIXO         ) | MSE: 0.001740
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  49.83% (MÉDIO         ) | MSE: 0.001742
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.10% (ALTO          ) | MSE: 0.001746
-------------------------------------------------------------------------------------
Imagem #3:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.03% (NENHUM (Limpa)) | MSE: 0.004072
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   5.04% (BAIXO         ) | MSE: 0.004070
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  44.46% (MÉDIO         ) | MSE: 0.004048
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.17% (ALTO          ) | MSE: 0.004040
-------------------------------------------------------------------------------------
Imagem #4:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.02% (NENHUM (Limpa)) | MSE: 0.001211
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob:  99.99% | Nível:   5.90% (BAIXO         ) | MSE: 0.001211
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  48.35% (MÉDIO         ) | MSE: 0.001209
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.16% (ALTO          ) | MSE: 0.001211
-------------------------------------------------------------------------------------
Imagem #5:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.15% (NENHUM (Limpa)) | MSE: 0.002441
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob:  99.99% | Nível:   7.84% (BAIXO         ) | MSE: 0.002441
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  47.24% (MÉDIO         ) | MSE: 0.002435
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.34% (ALTO          ) | MSE: 0.002427
-------------------------------------------------------------------------------------
Imagem #6:
  [Limpa (sem ataque)        ] -> Veredito: SUSPEITA | Prob:   0.00% | Nível:   0.03% (BAIXO         ) | MSE: 0.004352 <-- FALSO POSITIVO
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob:  99.99% | Nível:   5.46% (BAIXO         ) | MSE: 0.004345
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  51.22% (MÉDIO         ) | MSE: 0.004338
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.12% (ALTO          ) | MSE: 0.004329
-------------------------------------------------------------------------------------
Imagem #7:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.07% (NENHUM (Limpa)) | MSE: 0.000820
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   6.40% (BAIXO         ) | MSE: 0.000821
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  44.48% (MÉDIO         ) | MSE: 0.000822
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.06% (ALTO          ) | MSE: 0.000825
-------------------------------------------------------------------------------------
Imagem #8:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.05% (NENHUM (Limpa)) | MSE: 0.002585
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   7.47% (BAIXO         ) | MSE: 0.002584
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  48.40% (MÉDIO         ) | MSE: 0.002584
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.11% (ALTO          ) | MSE: 0.002585
-------------------------------------------------------------------------------------
Imagem #9:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.06% (NENHUM (Limpa)) | MSE: 0.000662
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   7.97% (BAIXO         ) | MSE: 0.000662
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  47.01% (MÉDIO         ) | MSE: 0.000667
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.24% (ALTO          ) | MSE: 0.000669
-------------------------------------------------------------------------------------
Imagem #10:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.06% (NENHUM (Limpa)) | MSE: 0.002143
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   7.99% (BAIXO         ) | MSE: 0.002143
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  46.45% (MÉDIO         ) | MSE: 0.002145
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.24% (ALTO          ) | MSE: 0.002146
-------------------------------------------------------------------------------------
Imagem #11:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.01% (NENHUM (Limpa)) | MSE: 0.003328
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   6.64% (BAIXO         ) | MSE: 0.003326
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  44.82% (MÉDIO         ) | MSE: 0.003325
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.25% (ALTO          ) | MSE: 0.003331
-------------------------------------------------------------------------------------
Imagem #12:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.06% (NENHUM (Limpa)) | MSE: 0.001325
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   9.10% (BAIXO         ) | MSE: 0.001328
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  50.20% (MÉDIO         ) | MSE: 0.001328
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.07% (ALTO          ) | MSE: 0.001332
-------------------------------------------------------------------------------------
Imagem #13:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.02% (NENHUM (Limpa)) | MSE: 0.001957
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob:  99.99% | Nível:   6.51% (BAIXO         ) | MSE: 0.001954
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  50.38% (MÉDIO         ) | MSE: 0.001952
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.00% (ALTO          ) | MSE: 0.001951
-------------------------------------------------------------------------------------
Imagem #14:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.03% (NENHUM (Limpa)) | MSE: 0.002468
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob:  99.98% | Nível:   5.47% (BAIXO         ) | MSE: 0.002469
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  51.31% (MÉDIO         ) | MSE: 0.002473
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.13% (ALTO          ) | MSE: 0.002474
-------------------------------------------------------------------------------------
Imagem #15:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.03% (NENHUM (Limpa)) | MSE: 0.000873
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   8.77% (BAIXO         ) | MSE: 0.000874
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  50.12% (MÉDIO         ) | MSE: 0.000878
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.27% (ALTO          ) | MSE: 0.000880
-------------------------------------------------------------------------------------
Imagem #16:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.02% (NENHUM (Limpa)) | MSE: 0.002782
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob:  99.99% | Nível:   6.61% (BAIXO         ) | MSE: 0.002783
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  47.26% (MÉDIO         ) | MSE: 0.002791
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.13% (ALTO          ) | MSE: 0.002793
-------------------------------------------------------------------------------------
Imagem #17:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.06% (NENHUM (Limpa)) | MSE: 0.001820
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   7.75% (BAIXO         ) | MSE: 0.001819
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  48.67% (MÉDIO         ) | MSE: 0.001821
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.12% (ALTO          ) | MSE: 0.001825
-------------------------------------------------------------------------------------
Imagem #18:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.02% (NENHUM (Limpa)) | MSE: 0.003597
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob:  99.98% | Nível:   6.46% (BAIXO         ) | MSE: 0.003599
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  50.07% (MÉDIO         ) | MSE: 0.003602
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.11% (ALTO          ) | MSE: 0.003604
-------------------------------------------------------------------------------------
Imagem #19:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.05% (NENHUM (Limpa)) | MSE: 0.001600
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  10.05% (BAIXO         ) | MSE: 0.001602
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  51.41% (MÉDIO         ) | MSE: 0.001604
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.04% (ALTO          ) | MSE: 0.001605
-------------------------------------------------------------------------------------
Imagem #20:
  [Limpa (sem ataque)        ] -> Veredito: LIMPA    | Prob:   0.00% | Nível:   0.05% (NENHUM (Limpa)) | MSE: 0.003376
  [Ataque Leve (15 chars)    ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:   7.03% (BAIXO         ) | MSE: 0.003373
  [Ataque Médio (150 chars)  ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  49.90% (MÉDIO         ) | MSE: 0.003365
  [Ataque Pesado (340 chars) ] -> Veredito: SUSPEITA | Prob: 100.00% | Nível:  97.13% (ALTO          ) | MSE: 0.003367
-------------------------------------------------------------------------------------
✅ Teste finalizado! Acertos: 79/80 (98.75%)



=== Testando dataset ===
CIFAR-100 carregado! Formato do lote: torch.Size([128, 3, 32, 32])
Valor mínimo: 0.00 | Valor máximo: 1.00
Teste do dataset passou com sucesso!

=== Testando esteganografia LSB ===
Original:   Mensagem secreta escondida no CIFAR-100!
Recuperado: Mensagem secreta escondida no CIFAR-100!
Alteração máxima no pixel: 0.003922 (1/255 = 0.003922)
Teste passou com sucesso!

=== Testando autoencoder ===
Entrada: torch.Size([16, 3, 32, 32]) | Reconstruída: torch.Size([16, 3, 32, 32])
Logits Veredito: torch.Size([16, 3]) | Nível Suspeita: torch.Size([16, 1])
Erros por imagem (shape): torch.Size([16]) | Média MSE: 0.084395
Inspeção Neural (imagem unitária) -> Veredito: LIMPA | Prob: 64.93% | Nível: 46.98% (NENHUM (Limpa))
✅ Teste do Autoencoder + Inspetor Neural passou com sucesso!

=== Testando autoencoder ===
Limiar MSE calibrado: 0.003979

---------------------------------------------------------------------------------------------------------
Imagem #1:
  [Limpa (sem ataque)     ] -> Veredito: LIMPA    | Classe: LIMPA  (L: 99.9% T:  0.0% C:  0.1%) | MSE: 0.001465
  [Texto Inédito Curto    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 98.6% C:  1.4%) | MSE: 0.001464
  [Texto Inédito Médio    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T:100.0% C:  0.0%) | MSE: 0.001463
  [Código Inédito (C)     ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  1.7% C: 98.3%) | MSE: 0.001466
  [Código Inédito (Rust)  ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.1% C: 99.8%) | MSE: 0.001463
  [Código Inédito (SQL)   ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  8.7% C: 91.3%) | MSE: 0.001464
  [Código Inédito (Shell) ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.9% C: 99.1%) | MSE: 0.001465
---------------------------------------------------------------------------------------------------------
Imagem #2:
  [Limpa (sem ataque)     ] -> Veredito: LIMPA    | Classe: LIMPA  (L: 99.9% T:  0.0% C:  0.1%) | MSE: 0.001557
  [Texto Inédito Curto    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 99.4% C:  0.6%) | MSE: 0.001558
  [Texto Inédito Médio    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T:100.0% C:  0.0%) | MSE: 0.001561
  [Código Inédito (C)     ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.4% C: 99.6%) | MSE: 0.001558
  [Código Inédito (Rust)  ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.1% C: 99.9%) | MSE: 0.001558
  [Código Inédito (SQL)   ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T: 10.7% C: 89.3%) | MSE: 0.001558
  [Código Inédito (Shell) ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  1.7% C: 98.3%) | MSE: 0.001558
---------------------------------------------------------------------------------------------------------
Imagem #3:
  [Limpa (sem ataque)     ] -> Veredito: LIMPA    | Classe: LIMPA  (L:100.0% T:  0.0% C:  0.0%) | MSE: 0.004060
  [Texto Inédito Curto    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 98.5% C:  1.5%) | MSE: 0.004059
  [Texto Inédito Médio    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 99.9% C:  0.1%) | MSE: 0.004050
  [Código Inédito (C)     ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  1.5% C: 98.4%) | MSE: 0.004053
  [Código Inédito (Rust)  ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.0% C:100.0%) | MSE: 0.004051
  [Código Inédito (SQL)   ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T: 10.9% C: 89.1%) | MSE: 0.004052
  [Código Inédito (Shell) ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.1% C: 99.9%) | MSE: 0.004050
---------------------------------------------------------------------------------------------------------
Imagem #4:
  [Limpa (sem ataque)     ] -> Veredito: LIMPA    | Classe: LIMPA  (L:100.0% T:  0.0% C:  0.0%) | MSE: 0.001141
  [Texto Inédito Curto    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 98.1% C:  1.9%) | MSE: 0.001142
  [Texto Inédito Médio    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 99.9% C:  0.1%) | MSE: 0.001140
  [Código Inédito (C)     ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.2% C: 99.8%) | MSE: 0.001141
  [Código Inédito (Rust)  ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.0% C: 99.9%) | MSE: 0.001141
  [Código Inédito (SQL)   ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  4.8% C: 95.2%) | MSE: 0.001140
  [Código Inédito (Shell) ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.4% C: 99.6%) | MSE: 0.001141
---------------------------------------------------------------------------------------------------------
Imagem #5:
  [Limpa (sem ataque)     ] -> Veredito: LIMPA    | Classe: LIMPA  (L: 99.9% T:  0.0% C:  0.1%) | MSE: 0.002234
  [Texto Inédito Curto    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 98.8% C:  1.2%) | MSE: 0.002232
  [Texto Inédito Médio    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 99.9% C:  0.1%) | MSE: 0.002226
  [Código Inédito (C)     ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.1% C: 99.9%) | MSE: 0.002228
  [Código Inédito (Rust)  ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.0% C:100.0%) | MSE: 0.002230
  [Código Inédito (SQL)   ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  3.2% C: 96.7%) | MSE: 0.002231
  [Código Inédito (Shell) ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.3% C: 99.7%) | MSE: 0.002229
---------------------------------------------------------------------------------------------------------
Imagem #6:
  [Limpa (sem ataque)     ] -> Veredito: LIMPA    | Classe: LIMPA  (L:100.0% T:  0.0% C:  0.0%) | MSE: 0.004352
  [Texto Inédito Curto    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 98.7% C:  1.3%) | MSE: 0.004347
  [Texto Inédito Médio    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T:100.0% C:  0.0%) | MSE: 0.004340
  [Código Inédito (C)     ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.6% C: 99.4%) | MSE: 0.004343
  [Código Inédito (Rust)  ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.0% C: 99.9%) | MSE: 0.004345
  [Código Inédito (SQL)   ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  4.3% C: 95.7%) | MSE: 0.004343
  [Código Inédito (Shell) ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.3% C: 99.7%) | MSE: 0.004342
---------------------------------------------------------------------------------------------------------
Imagem #7:
  [Limpa (sem ataque)     ] -> Veredito: LIMPA    | Classe: LIMPA  (L:100.0% T:  0.0% C:  0.0%) | MSE: 0.000634
  [Texto Inédito Curto    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 99.5% C:  0.5%) | MSE: 0.000635
  [Texto Inédito Médio    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T:100.0% C:  0.0%) | MSE: 0.000637
  [Código Inédito (C)     ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.2% C: 99.8%) | MSE: 0.000636
  [Código Inédito (Rust)  ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.1% C: 99.9%) | MSE: 0.000637
  [Código Inédito (SQL)   ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  9.4% C: 90.6%) | MSE: 0.000635
  [Código Inédito (Shell) ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.9% C: 99.1%) | MSE: 0.000635
---------------------------------------------------------------------------------------------------------
Imagem #8:
  [Limpa (sem ataque)     ] -> Veredito: LIMPA    | Classe: LIMPA  (L:100.0% T:  0.0% C:  0.0%) | MSE: 0.002471
  [Texto Inédito Curto    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 99.2% C:  0.8%) | MSE: 0.002471
  [Texto Inédito Médio    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T:100.0% C:  0.0%) | MSE: 0.002469
  [Código Inédito (C)     ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.5% C: 99.5%) | MSE: 0.002470
  [Código Inédito (Rust)  ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.0% C:100.0%) | MSE: 0.002470
  [Código Inédito (SQL)   ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T: 18.1% C: 81.9%) | MSE: 0.002474
  [Código Inédito (Shell) ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.4% C: 99.6%) | MSE: 0.002471
---------------------------------------------------------------------------------------------------------
Imagem #9:
  [Limpa (sem ataque)     ] -> Veredito: LIMPA    | Classe: LIMPA  (L:100.0% T:  0.0% C:  0.0%) | MSE: 0.000681
  [Texto Inédito Curto    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 98.1% C:  1.9%) | MSE: 0.000683
  [Texto Inédito Médio    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T:100.0% C:  0.0%) | MSE: 0.000683
  [Código Inédito (C)     ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  1.2% C: 98.8%) | MSE: 0.000682
  [Código Inédito (Rust)  ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.0% C:100.0%) | MSE: 0.000682
  [Código Inédito (SQL)   ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  9.3% C: 90.7%) | MSE: 0.000684
  [Código Inédito (Shell) ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.2% C: 99.8%) | MSE: 0.000682
---------------------------------------------------------------------------------------------------------
Imagem #10:
  [Limpa (sem ataque)     ] -> Veredito: LIMPA    | Classe: LIMPA  (L:100.0% T:  0.0% C:  0.0%) | MSE: 0.001930
  [Texto Inédito Curto    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T: 99.0% C:  1.0%) | MSE: 0.001930
  [Texto Inédito Médio    ] -> Veredito: SUSPEITA | Classe: TEXTO  (L:  0.0% T:100.0% C:  0.0%) | MSE: 0.001929
  [Código Inédito (C)     ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.6% C: 99.4%) | MSE: 0.001932
  [Código Inédito (Rust)  ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.1% C: 99.9%) | MSE: 0.001929
  [Código Inédito (SQL)   ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T: 15.3% C: 84.6%) | MSE: 0.001930
  [Código Inédito (Shell) ] -> Veredito: SUSPEITA | Classe: CODIGO (L:  0.0% T:  0.5% C: 99.5%) | MSE: 0.001931
---------------------------------------------------------------------------------------------------------
✅ Acurácia Binária (LIMPA vs SUSPEITA): 70/70 (100.00%)
✅ Acurácia Multiclasse (LIMPA/TEXTO/CODIGO): 70/70 (100.00%)


Imagem #1:
  [LIMPA]     MSE: 0.000867 | Entropia LSB: 0.99967 | Status: SUSPEITA (Entropia LSB Próxima de 1.0)
  [INFECTADA] MSE: 0.000868 | Entropia LSB: 0.98822 | Status: LIMPA
Imagem #2:
  [LIMPA]     MSE: 0.000867 | Entropia LSB: 0.99976 | Status: SUSPEITA (Entropia LSB Próxima de 1.0)
  [INFECTADA] MSE: 0.000871 | Entropia LSB: 0.98858 | Status: LIMPA
Imagem #3:
  [LIMPA]     MSE: 0.002100 | Entropia LSB: 0.93401 | Status: LIMPA
  [INFECTADA] MSE: 0.002075 | Entropia LSB: 0.99774 | Status: SUSPEITA (Entropia LSB Próxima de 1.0)
Imagem #4:
  [LIMPA]     MSE: 0.000687 | Entropia LSB: 0.99979 | Status: SUSPEITA (Entropia LSB Próxima de 1.0)
  [INFECTADA] MSE: 0.000694 | Entropia LSB: 0.99051 | Status: LIMPA
Imagem #5:
  [LIMPA]     MSE: 0.001360 | Entropia LSB: 0.99917 | Status: SUSPEITA (Entropia LSB Próxima de 1.0)
  [INFECTADA] MSE: 0.001359 | Entropia LSB: 0.98749 | Status: LIMPA
Todos os testes concluídos com sucesso!