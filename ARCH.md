# L-TAE Culture Identification

Classificação de séries temporais de imagens de satélite (Sentinel-2) por cultura agrícola, usando a arquitetura **PSE + L-TAE**, com uma abordagem de **backbone compartilhado + heads especialistas por cultura** (soja, milho, etc.).

## Índice

- [Visão geral](#visão-geral)
- [Arquitetura](#arquitetura)
  - [PSE (Pixel-Set Encoder)](#pse-pixel-set-encoder)
  - [L-TAE (Lightweight Temporal Attention Encoder)](#l-tae-lightweight-temporal-attention-encoder)
  - [Por que não uma quadtree ou CNN tradicional](#por-que-não-uma-quadtree-ou-cnn-tradicional)
- [Estratégia: modelos especialistas por cultura](#estratégia-modelos-especialistas-por-cultura)
- [Estado atual do projeto](#estado-atual-do-projeto)
- [O que já vem pronto (não precisa implementar)](#o-que-já-vem-pronto-não-precisa-implementar)
- [O que precisa ser implementado](#o-que-precisa-ser-implementado)
- [Nível de complexidade por peça](#nível-de-complexidade-por-peça)
- [Plano de implementação](#plano-de-implementação)
- [Referências e repositórios base](#referências-e-repositórios-base)

## Visão geral

O pipeline recebe uma série temporal de imagens de satélite (múltiplas datas de aquisição) de uma parcela agrícola e classifica qual cultura está plantada ali. O fluxo é:

```
Série de aquisições (imagens Sentinel-2 em datas irregulares)
        ↓
PSE — codifica cada data independentemente (espacial)
        ↓
L-TAE — codificação posicional + master queries + atenção multi-cabeça (temporal)
        ↓
Embedding temporal fixo (independente do nº de datas)
        ↓
MLP / classificador — predição final
```

## Arquitetura

### PSE (Pixel-Set Encoder)

Transforma os pixels de uma parcela, numa única data, em um vetor de features fixo.

- **Entrada**: conjunto de N pixels dentro do polígono da parcela, cada um com seus valores espectrais (bandas do Sentinel-2).
- **MLP compartilhado por pixel**: mesmas camadas (Linear + ReLU + BatchNorm) aplicadas a cada pixel individualmente.
- **Pooling**: agregação dos embeddings de todos os pixels (tipicamente média + desvio padrão concatenados) em um único vetor.
- **Saída**: vetor de tamanho fixo, independente de quantos pixels a parcela tinha.

Trata a parcela como um **conjunto não-ordenado de pixels** (não como uma imagem em grade) — a posição espacial exata de cada pixel importa menos que a distribuição estatística dos valores. Mesma ideia central do PointNet (nuvens de pontos 3D), de onde os autores se inspiraram.

### L-TAE (Lightweight Temporal Attention Encoder)

Processa a sequência de vetores gerados pelo PSE (um por data) ao longo do tempo.

- **Codificação posicional**: usa a **data real de aquisição** (dia do ano) em vez de índice sequencial — importante porque a amostragem é irregular (nuvens, revisitas).
- **Master query**: em vez de cada elemento da sequência gerar sua própria query (como no Transformer clássico), o L-TAE usa **uma query única aprendida por cabeça de atenção**, compartilhada entre todos os timesteps. Isso reduz drasticamente parâmetros e custo computacional.
- **Atenção multi-cabeça**: cada cabeça (tipicamente 16) compara sua master query com as keys de cada timestep, produzindo uma combinação ponderada dos values.
- **Saída**: embedding de tamanho fixo, independente do número de observações na série.

**Treino**: fim a fim com PSE e o classificador, usando entropia cruzada, otimizador Adam, máscara de atenção para sequências de tamanho variável, e "temporal dropout" (remoção aleatória de observações durante o treino) como data augmentation.

### Por que não uma quadtree ou CNN tradicional

Quadtree preserva e explora estrutura espacial (posição relativa importa, subdivisão adaptativa). O PSE descarta deliberadamente a estrutura espacial — trata os pixels como conjunto, não como grade. Para classificação de cultura, o que importa geralmente é a distribuição estatística dos valores espectrais, não o padrão espacial exato. Isso também evita ter que normalizar parcelas de formas/tamanhos muito diferentes numa grade fixa.

## Estratégia: modelos especialistas por cultura

Em vez de um único modelo generalista para todas as culturas, a abordagem escolhida é **backbone compartilhado + heads especialistas**:

1. Treinar o PSE + L-TAE (a parte pesada, que aprende a "entender" séries temporais de vegetação) **uma única vez**.
2. Congelar esse backbone (`requires_grad = False`).
3. Treinar **heads de classificação leves** (MLPs pequenos, binários: "é soja?", "é milho?") em cima do mesmo embedding, uma por cultura.

Vantagens sobre outras abordagens (one-vs-rest desde o início, ou hierárquico):
- Reaproveita a parte cara do treino (encoder temporal) para todas as culturas.
- Fine-tuning de cada head novo é rápido e barato.
- Permite adicionar culturas de interesse incrementalmente (soja primeiro, depois milho) sem re-treinar o backbone do zero.

Trade-off: na inferência, todas as heads relevantes rodam sobre o mesmo embedding — precisa de lógica própria para orquestrar múltiplas heads (não existe pronto nos repositórios de referência).

## Estado atual do projeto

- Ainda sem dataset de imagens de satélite rotulado.
- Plano: começar com um dataset público (PASTIS) para validar o pipeline de ponta a ponta antes de migrar para dados/culturas específicas.

## O que já vem pronto (não precisa implementar)

- PSE — implementação completa
- L-TAE — implementação completa, incluindo master queries e codificação posicional
- Loop de treino padrão (forward, loss, backward, otimizador)
- Dataloader para PASTIS
- Métricas de avaliação básicas (acurácia, matriz de confusão)

## O que precisa ser implementado

1. **Separação backbone/head no código**
   - Salvar os pesos do PSE+L-TAE separadamente do classificador final
   - Script para carregar e congelar o backbone
   - Head nova (MLP pequeno) por cultura, com loss binária própria

2. **Pipeline de dados para culturas específicas**
   - Dataset com granularidade de cultura (soja, milho separados) — PASTIS pode não ter essa granularidade dependendo da versão

3. **Script de fine-tuning por head**
   - Treino rápido de cada head nova sobre o backbone congelado

4. **Lógica de inferência com múltiplas heads**
   - Rodar o backbone uma vez, passar o embedding por todas as heads treinadas

## Nível de complexidade por peça

| Peça | Complexidade | Observação |
|---|---|---|
| PSE do zero | Baixa/média | MLP + pooling; parte chata é padding/máscara para conjuntos de tamanho variável |
| L-TAE do zero | Média/alta | Risco de bugs sutis (codificação posicional, mistura de dimensões batch/cabeça/tempo, máscara de atenção incorreta) que não quebram o código mas prejudicam o aprendizado silenciosamente |
| Loop de treino / dataloader | Baixa (mas trabalhoso) | Maior parte do tempo real do projeto |
| Separação backbone/head | Específico do projeto | Não existe pronto em lugar nenhum |

**Recomendação**: reimplementar o PSE é um bom exercício de baixo risco. Reimplementar o L-TAE do zero não é recomendado como primeiro passo — melhor usar a implementação de referência (testada e validada publicamente) e focar o esforço próprio na camada de backbone/head/multi-head inference.

## Plano de implementação

1. Clonar os repositórios de referência e rodar o exemplo padrão com PASTIS (config default), só para validar que o pipeline roda sem erro e a loss cai.
2. Modificar o código para permitir salvar/carregar o backbone (PSE+L-TAE) separado do classificador.
3. Implementar o script de fine-tuning de head especialista (primeiro: soja).
4. Implementar a lógica de inferência com múltiplas heads sobre o mesmo backbone.
5. Repetir o fine-tuning de head para novas culturas conforme dados forem disponíveis.

## Referências e repositórios base

- L-TAE (encoder temporal): https://github.com/VSainteuf/lightweight-temporal-attention-pytorch
- PSE + TAE (pipeline completo): https://github.com/VSainteuf/pytorch-psetae
- Paper L-TAE: Garnot & Landrieu, "Lightweight Temporal Self-Attention for Classifying Satellite Image Time Series" (2020)
- Paper PSE+TAE: Garnot et al., "Satellite Image Time Series Classification with Pixel-Set Encoders and Temporal Self-Attention" (CVPR 2020)
- Dataset de partida sugerido: PASTIS (Panoptic Agricultural Satellite TIme Series)