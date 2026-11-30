# PCA antes do clustering

Trabalho final de Aprendizado Não Supervisionado (IA/UFG), de Fred, Giordana, Davi, Daniel e Caio.

> Reduzir a dimensão com PCA antes do clustering melhora, piora ou não muda os grupos? E como escolher o número de componentes *d* sem olhar os rótulos?

- **Slides:** [`docs/apresentacao.pdf`](docs/apresentacao.pdf)
- **Decisões e tabelas completas:** [`docs/DECISOES.md`](docs/DECISOES.md)
- **Resultados (tabelas e figuras):** [`results/`](results)

## O que fizemos

Dados → split 70/30 → PCA ajustado no treino com *d* componentes → K-means ou GMM → ARI no teste (o `tumors`, com 174 amostras, usa todos os dados, sem split). O K é fixo, igual ao número de classes, e os rótulos só entram na nota. Testamos uma grade de *d* em cinco datasets, com dois algoritmos e 10 sementes, e comparamos o *d* de oito regras sem rótulos com o melhor *d* dessa grade. Depois repetimos tudo diminuindo o número de amostras.

## Hipóteses e respostas

| | Hipótese | Resposta |
|---|---|---|
| H1 | A regra acerta o melhor *d* | **Em parte.** No K-means em imagens, todas as regras perdem no máximo 0,038 de ARI. No GMM, d = K e d = K − 1 perdem no máximo 0,051; o Marchenko-Pastur com σ² estimado perde de 0,092 a 0,204 nos dados reais. |
| H2 | A regra quebra com p/n alto | **Em parte.** No sintético com K-means, Marchenko-Pastur, análise paralela, d = K e d = K − 1 quebram entre p/n 1 e 2. No MNIST as regras não passam a errar com p/n alto: no GMM, as de ruído erram com muitos dados. |
| H3 | O efeito depende do algoritmo | **Sim.** O PCA melhora o GMM nos quatro datasets reais e, no K-means, só o `tumors`. |

## Efeito do PCA

| Dataset | Algoritmo | ARI sem PCA | Maior ARI médio (d) | Efeito |
|---|---|---|---|---|
| sintético | K-means | 0,997 ± 0,005 | 0,998 (9) | indiferente (+0,001) |
| sintético | GMM | 0,898 ± 0,079 | 0,972 (46) | indiferente (−0,047) |
| digits | K-means | 0,653 ± 0,016 | 0,669 (48) | indiferente (+0,016) |
| digits | GMM | 0,465 ± 0,057 | 0,631 (15) | **melhora (+0,142)** |
| MNIST | K-means | 0,365 ± 0,015 | 0,368 (27) | indiferente (−0,005) |
| MNIST | GMM | 0,166 ± 0,027 | 0,327 (8) | **melhora (+0,152)** |
| Fashion-MNIST | K-means | 0,344 ± 0,015 | 0,366 (58) | indiferente (+0,005) |
| Fashion-MNIST | GMM | 0,317 ± 0,021 | 0,371 (8) | **melhora (+0,054)** |
| tumors | K-means | 0,340 ± 0,041 | 0,461 (17) | **melhora (+0,102)** |
| tumors | GMM | 0,317 ± 0,064 | 0,472 (19) | **melhora (+0,087)** |

O efeito é a diferença para o sem PCA, com o *d* de cada semente escolhido pelas outras nove. Por isso ele pode diferir da distância até o maior ARI médio.

![ARI por d no MNIST](results/mnist_n10000/curves.png)

## Ressalvas sobre os slides

Ao revisar o material depois da apresentação, encontramos pontos em que o slide simplifica ou passa do que os dados mostram:

- **Slide 19 (BIC):** o gráfico vai até K = 40. Com uma grade maior, o BIC do K-means no `digits` para em 50 a 60: superestima K, mas não segue o teto (verificação à parte, fora do repositório).
- **Slide 31:** K = 10 vale para quatro datasets; no `tumors`, K = 11. MNIST e Fashion-MNIST usam 10 000 imagens por semente no sweep.
- **Slide 41 (por que quebra):** a explicação vale para o Marchenko-Pastur. A análise paralela ainda escolhe 23 componentes em p/n 2, e d = K e d = K − 1 nem olham os autovalores. Por que essas três também erram ali não foi investigado.
- **Slide 42 (GMM no MNIST):** o gráfico e a tabela começam em 10 000 imagens (p/n 0,078). Com 70 000 e 35 000, as regras de ruído também erram, e d = K e d = K − 1 erram um ponto cada, por pouco. O melhor *d* salta para 93 em p/n 1,6. A partir de p/n 1,1 até o sem PCA "acerta", o que indica que parte dos acertos com poucos dados é falta de poder do teste.

## Organização

| Caminho | Conteúdo | Parte |
|---|---|---|
| `src/pcacluster/data.py`, `metrics.py` | datasets, split, pré-processamento e métricas | P1 (Fred) |
| `src/pcacluster/clustering.py` | K-means, GMM e estimativa de K | P2 (Giordana) |
| `src/pcacluster/rules.py` | regras para escolher *d* | P3 (Davi) |
| `src/pcacluster/sweep.py`, `scripts/run_sweep.py` | sweep de *d* e comparação das regras | P4 (Daniel) |
| `src/pcacluster/pn.py`, `scripts/run_pn.py` | p/n e ponto de quebra | P5 (Caio) |
| `src/pcacluster/plots.py` | figuras | P4 e P5 |
| `results/<dataset>/` | `best.csv` (melhor *d* e efeito), `compare.csv` (perda de cada regra), `effect.csv`, `rules.csv` e figuras | P4 |
| `results/pn_<nome>/` | `rules.csv` (acerto por p/n), `breaks.csv` (ponto de quebra), `gap.csv` e `gap_by_d.csv` (overfitting, fora da apresentação) e figura. Em `n*/`, as saídas de cada n | P5 |

Os dados (`data/`) e os `sweep.csv` da P4 não estão no git: são baixados ou gerados ao rodar. Os da P5 estão, em `results/pn_*/n*/`.

## Como rodar

Requer [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

Sweeps da P4 (MNIST e Fashion-MNIST levam dezenas de minutos):

```bash
uv run python scripts/run_sweep.py --dataset synthetic
uv run python scripts/run_sweep.py --dataset digits
uv run python scripts/run_sweep.py --dataset mnist --n 10000 --grid 1-30,35-100:5,120-600:40
uv run python scripts/run_sweep.py --dataset fashion_mnist --n 10000 --grid 1-30,35-100:5,120-600:40
uv run python scripts/run_sweep.py --dataset tumors --K 11 --test-size 0
```

Experimentos de p/n da P5:

```bash
uv run python scripts/run_pn.py --name synthetic_s5 --dataset synthetic \
    --synthetic 1000,1,5 --ns 4000,2000,1000,500,250,125 --no-split-max 4000
uv run python scripts/run_pn.py --name mnist --dataset mnist \
    --ns 70000,35000,10000,3500,1400,700,500,350,250,150,100 --no-split-max 3500
```

As saídas de cada n já estão no repositório e são puladas. Com `--analyze-only`, o mesmo comando só refaz a análise e as figuras. Para rodar tudo de novo, apague antes `results/pn_*/n*/` (as duas maiores do MNIST levam perto de 2 h num Mac M4). Use sempre a lista completa de `--ns`: as tabelas são reescritas só com os n passados. As outras opções estão em `--help`.

Cada repetição usa uma semente de 0 a 9 para tudo que é aleatório nela (dados, split e inicialização), então pode ser refeita sozinha.
