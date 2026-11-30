# Decisões e resultados

O que foi decidido em cada parte do trabalho, por quê, e os números que sustentam os slides ([`apresentacao.pdf`](apresentacao.pdf)).

**Numeração das hipóteses.** Vale a dos slides: H1 (a regra acerta o melhor *d*), H2 (a regra quebra com p/n alto) e H3 (o efeito depende do algoritmo). As issues, os PRs e alguns comentários do código usam a numeração antiga, com cinco hipóteses: a H2 e a H5 antigas viraram a H2, e a H4 (overfitting) ficou fora da apresentação.

## Protocolo (vale para todas as partes)

Uma repetição (semente `s`, um valor de *d*), feita pelo `run_sweep`:

1. Divide os dados em 70% de treino e 30% de teste, estratificado.
2. Ajusta o pré-processamento no treino: remove as colunas constantes e centraliza (no `tumors`, também padroniza).
3. Ajusta o PCA no treino e projeta treino e teste nas mesmas direções.
4. Ajusta o clustering no treino, com K = número de classes, e aplica `predict` no teste.
5. Calcula o ARI contra os rótulos, que só entram aqui.

- **Sementes:** `pcacluster.SEEDS`, de 0 a 9. A mesma semente vale para o sorteio dos dados, o split e a inicialização.
- **Sem split no `tumors`** (`test_size=0`): com 174 amostras, o split aumenta a variação do ARI entre sementes (K-means sem PCA: ±0,039 com todos os dados, ±0,080 no treino e ±0,065 no teste). Ajustar e avaliar nos mesmos dados é válido, porque nada antes da avaliação usa rótulos.
- **K fixo:** com K mudando junto com *d*, não dá para separar o efeito do PCA do efeito de trocar K.

## Dados e nota (P1, issue #2)

| Nome | Tamanho | Classes | Papel |
|---|---|---|---|
| `digits` | 1797 × 64 | 10 | desenvolvimento rápido (vem com o scikit-learn) |
| `mnist` | 70 000 × 784 | 10 | principal; permite variar p/n por subamostragem |
| `fashion_mnist` | 70 000 × 784 | 10 | mesmo formato, mais difícil |
| `tumors` (11_Tumors; Su et al., 2001) | 174 × 12 533 | 11 | p > n natural (p/n ≈ 72) |
| `synthetic` | escolhido | escolhido | sinal em exatamente K − 1 dimensões |

- **MNIST e Fashion-MNIST:** o sweep principal usa 10 000 imagens sorteadas por semente, não as 70 000.
- **Sintético:** K centros ortogonais de norma `separation` mais ruído N(0, `noise_std`²) em todas as p dimensões. Com centros gaussianos, só 7 dos 9 autovalores de sinal se destacavam.
- **Padronização:** só quando as variáveis estão em escalas diferentes (`tumors`). O critério não usa rótulos. No MNIST, padronizar baixou a acurácia do K-means de 0,545 para 0,489 (10 000 amostras, 3 sementes), porque dá o mesmo peso aos pixels periféricos. Nas imagens o PCA é o da covariância; no `tumors`, o da correlação.
- **`tumors` sem log:** com log2 o ARI do K-means foi de 0,356 ± 0,040 para 0,392 ± 0,054, dentro da variação entre sementes.
- **ARI:** é a única nota da apresentação. Conta pares de pontos, desconta o acaso (0 = acaso) e não depende do nome dos grupos. ACC, NMI e erro de reconstrução ficam nas tabelas como complemento.

## Clustering e estimativa de K (P2, issue #3)

- **K-means:** 5 inicializações. **GMM:** covariância diagonal e uma execução do EM por semente.
- **BIC do K-means:** o do X-means (Pelleg e Moore, 2000), com K gaussianas esféricas e uma variância compartilhada.
- **Silhueta:** com mais de 5000 linhas, usa uma subamostra.

**Validação no sintético** (n = 1000, p = 50, K = 10, K testado de 2 a 20). Em quantas das 5 sementes (0 a 4) o K estimado foi exatamente 10; tabela refeita em 30/11/2026 com o código atual:

| d | K-means, BIC | K-means, silhueta | GMM, BIC | GMM, silhueta |
|---|---|---|---|---|
| 1, 2, 3 | 0 | 0 | 0 | 0 |
| 5 | 1 | 0 | 0 | 0 |
| 7 | 5 | 0 | 1 | 0 |
| 8 | 5 | 2 | 4 | 2 |
| 9 (= K − 1) | 5 | 5 | 5 | 5 |
| 10 | 5 | 5 | 3 | 3 |
| 15 | 5 | 5 | 3 | 3 |
| 20 | 5 | 5 | 3 | 3 |
| 30 | 5 | 5 | 2 | 2 |
| 50 (= p) | 5 | 5 | 2 | 2 |

- Com d bem abaixo de K − 1, o K sai subestimado: faltam dimensões para separar os grupos (Ding e He, 2004).
- A partir de d = K − 1, o K-means acerta em todas as sementes. O GMM fica entre 8 e 12. Uma causa possível, não testada, é ele rodar uma vez só.

**Nos dados reais, o K estimado não serve.** No espaço completo, K do menor BIC e da maior silhueta, por semente, com a grade de K indo até 150. Verificação feita à parte: o script e os dados não estão no repositório, e a grade é esparsa (…, 50, 60, 80, 100, 125, 150; no `tumors`, até 80).

| Dataset (classes) | Sementes | BIC, K-means | BIC, GMM | Silhueta, K-means | Silhueta, GMM |
|---|---|---|---|---|---|
| sintético (10) | 10 | 10 | 8 a 12 | 10 | 8 a 12 |
| `digits` (10) | 10 | 50 a 60 | 80 a 100 | 10 a 15 | 8 a 25 |
| MNIST (10) | 3 | 125 | 150 (teto) | 2 | 2 a 3 |
| Fashion-MNIST (10) | 3 | 125 a 150 | 150 (teto) | 2 | 2 |
| `tumors` (11) | 10 | 4 a 5 | 80 (teto) | 2 | 2 |

- **O BIC superestima K nas imagens.** Com grades curtas ele para no teto: no `digits`, com d = 20, o K-means escolhe 20, 30 e 40 para tetos de 20, 30 e 40 (o GMM para em 28). Com a grade maior, o BIC do `digits` e o do K-means no MNIST têm mínimo antes do teto.
- **No `tumors`, o BIC do K-means subestima** (4 a 5).
- **A silhueta cai para 2 ou 3** no MNIST, no Fashion-MNIST e no `tumors`.
- **Por quê:** não testamos. Uma explicação possível para o BIC é que as classes reais não são gaussianas esféricas nem diagonais, e várias gaussianas descrevem melhor cada uma.

## Regras para escolher d (P3, issue #4)

Todas recebem o `X_train` pré-processado, não usam rótulos e devolvem um inteiro. Os autovalores saem da menor das duas matrizes de Gram, então p > n funciona.

| Regra | Definição |
|---|---|
| Marchenko-Pastur (MP) | número de autovalores acima de σ²(1 + √(p/n))² |
| MP, σ² estimado | σ² = mediana dos autovalores / mediana esperada em ruído N(0, 1) (30 simulações) |
| MP, σ² = 1 | só faz sentido com dados padronizados ou no sintético com ruído 1 |
| análise paralela | embaralha cada coluna, compara com o percentil 95 de cada posição e para no primeiro autovalor que não passa |
| d = K e d = K − 1 | K = número de classes; o K − 1 vem de Ding e He (2004) |
| 90% da variância | menor *d* com variância acumulada ≥ 0,90 |
| Kaiser | autovalores acima da média sobre as p dimensões |
| cotovelo | número de pontos antes do mais distante da reta entre o primeiro e o último autovalor |

- **Análise paralela para no primeiro fracasso** (Horn): em ruído puro (500 × 50, 40 sementes), contar todas as passagens dá 2,5 componentes em média; com a parada, 0 ou 1.
- **MP com σ² = 1 nas imagens** devolve dezenas (`digits`) ou centenas (MNIST e Fashion-MNIST) de componentes, porque os dados são só centralizados.
- **Gavish e Donoho (2014):** é uma nona regra, no código e nas tabelas de `results/`. Ficou fora da apresentação.

## Sweep e comparação (P4, issue #5)

| Dataset | n de treino | p depois do pré-processamento | p/n | Grade de d |
|---|---|---|---|---|
| sintético | 700 | 50 | 0,050 | 1 a 50 |
| `digits` | 1257 | 60 a 61 | 0,036 | 1 a 61 |
| MNIST | 7000 | 660 a 676 | 0,078 | 1 a 30, 35 a 100 de 5 em 5, 120 a 600 de 40 em 40, mais os *d* das regras |
| Fashion-MNIST | 7000 | 783 a 784 | 0,078 | a mesma do MNIST |
| `tumors` | 174 (sem split) | 12 533 | 72 | 1 a 173 |

- **PCA:** ajustado uma vez por semente, com o maior *d*; cada *d* usa as primeiras colunas.
- **Sem PCA** tem linha própria: o PCA com todos os componentes só gira os dados, o que não muda o K-means, mas muda o GMM diagonal (até 0,375 de ARI numa semente do `digits`).
- **Melhor *d*:** o de maior ARI médio entre as sementes. Para classificar o efeito do PCA usamos o `oracle_cv`: em cada semente, o *d* é escolhido pela curva média das outras nove, o que evita escolher e medir nas mesmas sementes.
- **Melhora (ou piora):** a diferença pareada contra o sem PCA passa da margem (1 desvio-padrão do ARI sem PCA entre as sementes) **e** o intervalo de 95% não inclui zero. O resto é indiferente. A margem é escolha nossa.
- **Perda de uma regra:** ARI no melhor *d* menos ARI no *d* da regra, pareado por semente.

### Efeito do PCA (H3)

| Dataset | Algoritmo | ARI sem PCA | Maior ARI médio (d) | Efeito no d do `oracle_cv` |
|---|---|---|---|---|
| sintético | K-means | 0,997 ± 0,005 | 0,998 (9) | indiferente (+0,001) |
| sintético | GMM | 0,898 ± 0,079 | 0,972 (46) | indiferente (−0,047) |
| digits | K-means | 0,653 ± 0,016 | 0,669 (48) | indiferente (+0,016) |
| digits | GMM | 0,465 ± 0,057 | 0,631 (15) | melhora (+0,142) |
| MNIST | K-means | 0,365 ± 0,015 | 0,368 (27) | indiferente (−0,005) |
| MNIST | GMM | 0,166 ± 0,027 | 0,327 (8) | melhora (+0,152) |
| Fashion | K-means | 0,344 ± 0,015 | 0,366 (58) | indiferente (+0,005) |
| Fashion | GMM | 0,317 ± 0,021 | 0,371 (8) | melhora (+0,054) |
| tumors | K-means | 0,340 ± 0,041 | 0,461 (17) | melhora (+0,102) |
| tumors | GMM | 0,317 ± 0,064 | 0,472 (19) | melhora (+0,087) |

### Perda de cada regra (H1)

Média nas 10 sementes; entre parênteses, a mediana do *d* escolhido.

K-means:

| Regra | sintético | digits | MNIST | Fashion | tumors |
|---|---|---|---|---|---|
| MP, σ² estimado | 0,000 (9) | 0,016 (26) | 0,008 (257) | 0,019 (277,5) | 0,134 (67) |
| MP, σ² = 1 | 0,000 (9) | 0,013 (44) | 0,003 (618) | 0,022 (771,5) | 0,055 (24) |
| análise paralela | 0,000 (9) | 0,022 (9) | 0,010 (43) | 0,017 (32) | 0,058 (28) |
| d = K | 0,000 (10) | 0,038 (10) | 0,020 (10) | 0,020 (10) | 0,074 (11) |
| d = K − 1 | 0,000 (9) | 0,022 (9) | 0,019 (9) | 0,012 (9) | 0,078 (10) |
| 90% da variância | 0,011 (40) | 0,014 (21) | 0,003 (86) | 0,012 (81) | 0,135 (110) |
| Kaiser | 0,000 (10) | 0,013 (14) | 0,006 (78) | 0,010 (59) | 0,121 (172) |
| cotovelo | 0,000 (9) | 0,020 (12) | 0,007 (43,5) | 0,020 (14) | 0,074 (11) |

GMM:

| Regra | sintético | digits | MNIST | Fashion | tumors |
|---|---|---|---|---|---|
| MP, σ² estimado | 0,002 (9) | 0,092 (26) | 0,177 (257) | 0,172 (277,5) | 0,204 (67) |
| MP, σ² = 1 | 0,002 (9) | 0,137 (44) | 0,214 (618) | 0,226 (771,5) | 0,016 (24) |
| análise paralela | 0,002 (9) | 0,027 (9) | 0,125 (43) | 0,036 (32) | 0,007 (28) |
| d = K | 0,018 (10) | 0,051 (10) | 0,011 (10) | 0,017 (10) | 0,043 (11) |
| d = K − 1 | 0,002 (9) | 0,027 (9) | 0,041 (9) | 0,007 (9) | 0,049 (10) |
| 90% da variância | 0,024 (40) | 0,019 (21) | 0,128 (86) | 0,070 (81) | 0,263 (110) |
| Kaiser | 0,005 (10) | 0,012 (14) | 0,136 (78) | 0,061 (59) | 0,257 (172) |
| cotovelo | −0,009 (9) | 0,030 (12) | 0,120 (43,5) | 0,022 (14) | 0,043 (11) |

- **K-means nas imagens:** todas as regras perdem no máximo 0,038, porque a curva é plana.
- **GMM:** d = K e d = K − 1 perdem no máximo 0,051 em todos os datasets. Nem sempre são as melhores: no `digits`, Kaiser (0,012) e 90% da variância (0,019) perdem menos.
- **As regras de ruído não se comportam todas igual no GMM.** O MP com σ² estimado perde de 0,092 a 0,204 nos quatro datasets reais, inclusive no `tumors`. A análise paralela perde 0,125 no MNIST, mas só 0,027 no `digits`, 0,036 no Fashion-MNIST e 0,007 no `tumors`.

## p/n e ponto de quebra (P5, issue #6)

| Dataset | n | p/n | Divisão |
|---|---|---|---|
| MNIST (p = 784) | 70 000, 35 000, 10 000, 3500, 1400, 700, 500, 350, 250, 150, 100 | 0,011 a 7,8 | com split em todos; também sem split para n ≤ 3500 |
| sintético (p = 1000, K = 10, ruído 1, separação 5) | 4000, 2000, 1000, 500, 250, 125 | 0,25 a 8 | com e sem split |

As rodadas do MNIST com 70 000 e 35 000 imagens (p/n 0,011 e 0,022) foram feitas em outra máquina, e os arquivos delas não estão no repositório. As tabelas abaixo e `results/pn_mnist/` começam em p/n 0,078 (10 000 imagens).

- **Acerta ou erra:** a mesma régua da P4, aplicada ao ARI no *d* da regra menos o ARI do `oracle_cv`. Erra quando a diferença é "piora".
- **Sem sinal (·):** o ARI no melhor *d* fica abaixo da metade do valor no menor p/n. Esses pontos não contam. O corte de 50% é escolha nossa.
- **Ponto de quebra:** o menor p/n a partir do qual a regra só erra.

### No sintético há ponto de quebra (K-means, com split)

| Regra \ p/n | 0,25 | 0,5 | 1 | 2 | 4 | 8 | d mediano em cada p/n |
|---|---|---|---|---|---|---|---|
| MP, σ² estimado | ✓ | ✓ | ✓ | ✗ | · | · | 9; 9; 9; 4,5; 1; 1 |
| MP, σ² = 1 | ✓ | ✓ | ✓ | ✗ | · | · | 9; 9; 9; 5; 2,5; 1,5 |
| análise paralela | ✓ | ✓ | ✓ | ✗ | · | · | 15,5; 21; 25,5; 23; 8,5; 1 |
| d = K | ✓ | ✓ | ✓ | ✗ | · | · | 10 em todos |
| d = K − 1 | ✓ | ✓ | ✓ | ✗ | · | · | 9 em todos |
| 90% da variância | ✓ | ✗ | ✗ | ✗ | · | · | 715; 589; 415; 251; 138; 72 |
| Kaiser | ✓ | ✓ | ✗ | ✗ | · | · | 428; 404; 364; 301,5; 174; 86 |
| cotovelo | ✓ | ✓ | ✗ | ✗ | · | · | 100; 190,5; 172; 88; 42,5; 22,5 |
| ARI no melhor d | 0,96 | 0,95 | 0,90 | 0,59 | 0,10 | 0,00 | |

- **As regras quebram antes do problema:** em p/n 2 o melhor *d* ainda dá 0,59.
- **No GMM com split**, o sinal some em p/n 2, antes de MP, análise paralela, d = K e d = K − 1 quebrarem.
- **Sem split**, a análise paralela acerta em p/n 2 nos dois algoritmos, e no GMM d = K e d = K − 1 também.
- **Limite teórico:** a força do sinal é ℓ = separação²/K = 2,5, e a transição BBP o perde em γ = ℓ² = 6,25, com γ o p/n do treino. Com 70% no treino, isso é p/n ≈ 4,4. O autovalor do sinal, (1 + ℓ)(1 + γ/ℓ), fica 14% acima da borda (1 + √γ)² em p/n 1 e só 3,6% em p/n 2.
- **Essa conta explica o MP, não todas as regras.** O *d* do MP cai de 9 para 4,5. Já a análise paralela ainda escolhe 23 em p/n 2, e d = K e d = K − 1 nem olham os autovalores. Por que essas três também erram em p/n 2 não foi investigado.

### No MNIST com GMM acontece o inverso (com split)

| Regra \ p/n | 0,078 | 0,22 | 0,56 | 1,1 | 1,6 | 2,2 | 3,1 | 5,2 | 7,8 |
|---|---|---|---|---|---|---|---|---|---|
| MP, σ² estimado | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | · |
| MP, σ² = 1 | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | · |
| análise paralela | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | · |
| d = K e d = K − 1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · |
| 90% da variância | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | · |
| Kaiser e cotovelo | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | · |
| sem PCA | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | · |
| d do MP, σ² estimado | 257 | 206,5 | 164 | 123,5 | 93 | 69 | 52,5 | 32,5 | 22,5 |
| d da análise paralela | 43 | 39 | 34 | 30 | 26 | 24 | 19,5 | 16 | 13 |
| melhor d (mediana do `oracle_cv`) | 8 | 11 | 7 | 11 | 93 | 13 | 19 | 9,5 | 6 |
| ARI no melhor d | 0,32 | 0,33 | 0,32 | 0,26 | 0,27 | 0,24 | 0,19 | 0,19 | 0,14 |

- **Com muitos dados as regras de ruído erram:** elas contam muito mais componentes do que o melhor *d*.
- **Com poucos dados elas acertam, mas isso é evidência fraca de que escolhem bem.** A partir de p/n 1,1 até o sem PCA acerta, com mais de 500 dimensões, e o MP acerta com d = 123,5 contra um melhor *d* de 11. A margem sobe de 0,027 em p/n 0,078 para 0,059 em p/n 5,2, o que indica que o teste perde poder para separar as regras.
- **O melhor *d* do GMM** fica entre 6 e 19 nesses pontos, exceto 93 em p/n 1,6.
- **Nenhuma regra passa a errar com p/n alto.** A exceção é o MP com σ² = 1, que erra em todos os pontos com sinal.
- **No K-means com split**, todas as regras acertam de p/n 0,078 a 7,8.

### O d muda com p/n? (H2)

- **No MNIST, o *d* das regras de ruído cai** quando p/n sobe.
- **No sintético, as regras de ruído se dividem:** o do MP fica em 9 até p/n 1 e depois cai; o da análise paralela sobe de 15,5 para 25,5 e só depois cai.
- **d = K e d = K − 1** são fixos por definição.
- **O melhor *d* não tem tendência clara.** Onde a curva é plana (K-means, e os dois algoritmos no sintético), o máximo cai em qualquer ponto do platô: no sintético com K-means, ele vai de 200 a 10. Isso não deve ser lido como resultado.

## Fora da apresentação

- **Overfitting (H4 antiga):** a diferença entre o ARI de treino e o de teste cresce com p/n no MNIST, até 0,17 no GMM sem PCA com n = 100. O PCA no melhor *d* é indiferente para ela, exceto por uma piora no K-means em p/n 5,2.
- **d = K estimado:** no `digits`, com K estimado sem PCA, a perda vai de 0,018 a 0,055, na faixa do d = K com o K verdadeiro (0,038 e 0,051).

## Limitações

- K fixo, igual ao número de classes. Os rótulos são o gabarito e podem não ser os grupos naturais.
- Poucos datasets reais, e só o MNIST foi subamostrado ao longo de p/n.
- GMM com uma inicialização por semente: as curvas dele oscilam mais.
- MNIST e Fashion-MNIST com 10 000 imagens e grade esparsa de *d*.
- `tumors` sem split: os dados são os mesmos em todas as sementes, e o desvio mede só a inicialização.
- Margem de 1 desvio-padrão, platô de 95% (`d_plateau`) e corte de 50% em "sem sinal" são escolhas nossas, sem fonte.
- Com n pequeno a margem é larga, e parte dos acertos é falta de poder do teste.

## Trabalhos futuros

- **Recursão:** estimar K, reduzir para K dimensões e repetir até K estabilizar. Depende de um critério de K que funcione nos dados reais, e a definição não cobre o caso em que K aumenta entre níveis: não há como tirar 5 componentes de uma projeção em 4 dimensões.
- **Quais componentes separam os grupos:** hoje sabemos quantos componentes rendem o melhor clustering, não quais. As regras contam sinal, e sinal não é o mesmo que separação: Chang (1983) mostra que a separação pode estar nos componentes de menor autovalor.
