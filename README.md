# AgroSeletivo

Projeto acadêmico da disciplina SIN 323 – Inteligência Artificial, do curso de Sistemas de Informação da UFV, Campus Rio Paranaíba.

O AgroSeletivo é uma aplicação web para segmentação semântica de fotografias de lavouras de beterraba. O modelo classifica cada pixel em solo, cultura agrícola ou planta daninha e apresenta a máscara de segmentação e sua sobreposição à fotografia original.

**Aplicação:** [agroseletivo.streamlit.app](https://agroseletivo.streamlit.app)

## Metodologia

Utilizamos o dataset PhenoBench, com 1.407 fotografias para treinamento, 50 para validação e 722 reservadas para avaliação final. As imagens de 1024 × 1024 pixels foram preparadas em recortes de 512 × 512 e normalizadas com as estatísticas do ImageNet. Os cinco rótulos originais foram agrupados em três classes.

O modelo é uma U-Net com encoder MobileNetV2 pré-treinado no ImageNet. O treinamento final foi realizado no Google Colab durante cinco épocas, com AdamW, taxa de aprendizado de 0,0001, lotes de dois recortes e Cross-Entropy ponderada (pesos 1,00; 2,72; 13,28). O checkpoint da terceira época foi selecionado pela IoU de plantas daninhas na validação.

## Resultados

| Métrica | Validação (50 imagens) | Avaliação final (722 imagens) |
|---|---:|---:|
| IoU solo | 99,12% | 99,09% |
| IoU cultura agrícola | 92,81% | 93,10% |
| IoU plantas daninhas | 56,12% | 55,32% |
| Precisão plantas daninhas | 63,84% | 63,09% |
| Recall plantas daninhas | 82,28% | 81,78% |

As métricas são calculadas por pixel, não por planta individual. Os dois conjuntos de avaliação são distintos por nome, mas pertencem ao PhenoBench. O projeto é uma prova de conceito e não está validado para orientar decisões agronômicas em campo.

## Organização

- `app.py`: aplicação Streamlit e inferência.
- `notebooks/AgroSeletivo_Treinamento.ipynb`: experimentos, treinamento e avaliação no Colab.
- `src/`: scripts de preparação, verificação e análise dos dados, configuração do modelo e testes iniciais.
- `requirements.txt`: bibliotecas necessárias.
- `dados/`, `modelos/`, `resultados/`: diretórios locais para dados, pesos e resultados.
- `docs/`: diretório reservado à documentação.

Os dados originais não estão incluídos no repositório. O checkpoint está disponível na [release v1.0.0](https://github.com/IzabelleImamura/AgroSeletivo/releases/tag/v1.0.0).

## Executar a aplicação

Com Python instalado, na raiz do repositório:

```bash
python -m venv .venv
```

Ative o ambiente virtual (`.venv\Scripts\activate` no Windows ou `source .venv/bin/activate` no Linux/macOS) e execute:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Na primeira análise, a aplicação baixa o checkpoint da release caso ele não esteja em `modelos/unet_completo_ponderado_melhor.pt`. É necessário acesso à internet para esse download. A aplicação executa a inferência na CPU, sem retreinar o modelo.

## Treinamento e avaliação

O notebook registra o experimento piloto, os experimentos com a função de perda ponderada, o treinamento final e a avaliação reservada. Para reproduzi-los, obtenha o PhenoBench e organize as fotografias e máscaras PNG correspondentes:

```text
dados/phenobench/
  train/imagens/
  train/mascaras/
  val/imagens/
  val/mascaras/
```

Os scripts `src/preparar_pacote_colab.py`, `src/preparar_treino_completo.py` e `src/preparar_avaliacao.py` geram os arquivos ZIP usados no notebook. Execute-os nessa ordem e coloque os pacotes em `AgroSeletivo/dados/` no Google Drive antes de executar as células no Colab. O notebook utiliza uma GPU NVIDIA; os caminhos podem precisar de ajuste conforme o ambiente.

As dependências do aplicativo não estão totalmente fixadas por versão; a reprodução exata dos experimentos também depende do ambiente e dos dados utilizados.

## Referências

- Weyler et al. PhenoBench: A Large Dataset and Benchmarks for Semantic Image Interpretation in the Agricultural Domain. IEEE TPAMI, 2024. [DOI](https://doi.org/10.1109/TPAMI.2024.3419548) · [Dataset](https://www.phenobench.org/dataset.html).
- Ronneberger, Fischer e Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI, 2015.
- Sandler et al. MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR, 2018.

A utilização e redistribuição dos dados devem respeitar a licença do PhenoBench.
