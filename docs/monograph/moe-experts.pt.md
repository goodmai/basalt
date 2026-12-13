# Extração, redução e transferência cross-arquitetural de especialistas em modelos Mixture-of-Experts: mecanismos de sincronização e ajuste de roteadores

As arquiteturas esparsas de mistura de especialistas (Sparsely-Gated Mixture-of-Experts, SMoE) escalam a capacidade de transformers linguísticos e multimodais para centenas de bilhões e trilhões de parâmetros com custo computacional fixo por token, mas geram uma acentuada assimetria entre memória e computação: em modelos de granularidade fina com 256 especialistas por camada, as sub-redes roteadas ocupam até 89.6% de todos os pesos (32.212 bilhões de 35.952 bilhões de parâmetros) com a ativação de apenas 3.1% dos parâmetros dos especialistas por token, o que forma uma razão de memória para computação de 32:1. Esta monografia sistematiza os mecanismos matemáticos, algoritmos e protocolos de engenharia para extração, remoção (poda), fusão e transferência de especialistas em arquiteturas homogêneas e heterogêneas, bem como os métodos de sincronização de pesos e frequências de ativação e de calibração de roteadores (routers) até dezembro de 2026. A análise baseia-se em publicações revisadas por pares e preprints científicos nos seis idiomas oficiais da ONU: o corpus em língua inglesa das conferências NeurIPS, ICLR, ICML, ACL e EMNLP (2022–2026); estudos sistêmicos em língua chinesa nos periódicos *计算机研究与发展* (*Journal of Computer Research and Development*), *自动化学报*, *软件学报* e relatórios técnicos das famílias DeepSeek, Qwen e GLM; trabalhos em língua russa nos *Anais do ISP RAN* (*Труды ИСП РАН*) e publicações arquiteturais dos desenvolvedores dos modelos híbridos GigaChat 4; trabalhos em língua francesa do arquivo HAL, do CNRS e da conferência CORIA-TALN; publicações em língua espanhola da sociedade SEPLN/IberLEF e do ecossistema BSC; bem como o corpus científico em língua árabe e os desenvolvimentos dos centros MBZUAI, KAUST e SDAIA.

A síntese de estimativas teóricas e dados experimentais de 2024–2026 revela quatro regularidades-chave da engenharia de modelos de especialistas. Em primeiro lugar, em SMoEs de granularidade fina, a remoção de especialistas em etapa única considerando a norma de ativação e os pesos da porta (`REAP`, `MAN`, `DO-ACP`, `OptEP`) supera sistematicamente a fusão ingênua de pesos em tarefas generativas de programação e matemática: a fusão priva o roteador da capacidade de modular as sub-redes de forma independente e introduz um erro irredutível proporcional à variância da política de roteamento $\operatorname{Var}[r(x)]$, causando uma compressão de até 100 vezes na dispersão do subespaço funcional nas camadas tardias. Em segundo lugar, na remoção ou desativação de especialistas, vigora uma rigorosa **regra da escala treinada** (*Trained Scale Rule*): a renormalização forçada dos pesos dos especialistas sobreviventes para a unidade em modelos treinados sem normalização pós-TopK (`DeepSeek-V2-Lite`, `OLMoE`) viola o equilíbrio de amplitude com o fluxo residual (residual stream) e provoca um aumento da perplexidade de 17.21 para 258 621.64, ao passo que a ausência de renormalização em arquiteturas normalizadas (`Qwen3`, `Granite`, `Moonlight`) enfraquece artificialmente a contribuição do ramo de especialistas.

Em terceiro lugar, a calibração isolada apenas dos parâmetros do roteador (`Router-Only FT` ou `Router-Only KD`) após uma compressão agressiva é capaz de corrigir o deslocamento dos pesos de mistura ($e_{\text{route}}^p$), mas, com as sub-redes congeladas, não elimina a distorção funcional dos caminhos de especialistas perdidos ($e_{\text{path}}^p$): em uma comparação normalizada por recursos em 28 benchmarks, o ajuste apenas do roteador proporciona em média +0.08...+0.13 ponto percentual (p.p.) de recuperação de acurácia, contra +2.78...+3.49 p.p. no ajuste fino conjunto de todos os pesos sobreviventes (`Full FT`) ou na sua reconstrução camada por camada (`EWU`). Em quarto lugar, na transferência heterogênea entre arquiteturas com modelos de larguras e profundidades distintas, a auditoria teórico-informacional de transferibilidade de parâmetros (dezembro de 2026) mostra que a projeção estática de pesos sem o uso de ativações pareadas ou saídas do professor frequentemente se reduz a um efeito de regularização no lado do modelo receptor: na rota `Qwen → Llama`, o percurso completo proporciona +12.86 de macro-F1 em relação ao modelo base, porém a substituição de controle do doador-alvo por um adaptador válido do mesmo posto proveniente de uma tarefa alheia altera o resultado em apenas +0.19 de macro-F1 (intervalo de confiança de 95% de -1.67 a +2.05 cruza o zero), em razão do que a transferência interfamiliar verificável apoia-se no alinhamento de ativações pareadas pelo método de Procrustes ortogonal (`THESEUS`), correlação de distância browniana (`BDC-Merge`) ou transporte ótimo (`Transport and Merge`).

## Capítulo 1. Base arquitetural das misturas esparsas de especialistas e corpus científico nos idiomas da ONU

### 1.1. Panorama multilíngue da pesquisa em IA nos idiomas oficiais da ONU (2022–2026)

A descentralização da pesquisa em modelos fundacionais formou escolas científicas complementares e uma terminologia consolidada em todos os seis idiomas oficiais da ONU. O corpus em língua inglesa de preprints do arXiv e anais das conferências NeurIPS, ICLR, ICML, ACL e EMNLP estabelece o aparato matemático de avaliação de importância, poda cooperativa (`REAP`, `OptEP`, `PRIME`, `DPMA`, `MESA`), conversão `MoE-to-Dense` e transporte entre arquiteturas de subespaços. A literatura periódica em língua chinesa — em particular, a revisão fundamental de Shi Hongzhi et al. em *计算机研究与发展* (2025, v. 62, n. 5, pp. 1164–1189, «大模型时代的混合专家系统优化综述»), o trabalho de Zhang Yunqiu e Yin Ce em *软件学报* (2025, v. 36, n. 11, pp. 5213–5226) sobre otimização de inferência de MoE sob mutações bruscas de parâmetros, publicações em *自动化学报* (2026, v. 52, n. 4 e n. 8) sobre fusão dinâmica de especialistas LoRA e balanceamento de roteamento, bem como trabalhos setoriais sobre codesign de Multi-head Latent Attention (MLA) com a estrutura «1 especialista compartilhado + 256 especialistas roteados» — concentra-se na segmentação de FFN de granularidade fina, no controle de carga sem penalidades e na superação de limitações de memória via interconexões CXL e offloading híbrido.

No corpus acadêmico e industrial em língua russa, as pesquisas desenvolvem-se em duas direções: a análise matemática de misturas de especialistas clássicas e profundas (publicações nos portais Math-Net.ru, CyberLeninka e ISP RAS) e a criação de sistemas MoE híbridos em larga escala. Nos *Anais do ISP RAN* (*Труды ИСП РАН*, 2026, v. 38, fasc. 6, parte 1, pp. 123–138), D.R. Poymanov formalizou uma modificação da quantização pós-treinamento GPTQ para MoE, incluindo a formação de um conjunto de calibração multidomínio de entropia elevada, a ponderação dos hessianos pelos coeficientes do roteador $G_i(x)$ e a precisão mista INT2/INT3 segundo a métrica de sensibilidade dos especialistas, permitindo comprimir `Qwen3-30B-A3B` e `Mixtral-8x7B` para uma média de 2.8 bits com perda mínima na qualidade de geração. Segundo publicação técnica dos desenvolvedores da Sber no Habr (2026, com participação de pesquisadores da AIRI em núcleos computacionais e dados agênticos), a família aberta `GigaChat 4` (modelos de 37 bilhões e 708 bilhões de parâmetros com contexto nativo de até 1 milhão de tokens) combina camadas recorrentes Gated DeltaNet (GDN), atenção latente MLA com mecanismo esparso DSA e camadas MoE (192 ou 256 especialistas roteados mais 1 especialista compartilhado na seleção Top-8), e para sincronização de trajetórias no aprendizado por reforço (RL) emprega o mecanismo de reprodução de rotas `R3`.

O corpus em língua francesa (arquivo de ciência aberta HAL, laboratórios do CNRS, Sorbonne Université, INRIA, conferências CORIA-TALN 2025 e RÉCITAL/TALN 2026, bem como o vocabulário normativo de IA do OQLF) desenvolve o roteamento teórico-informacional e misturas generativas de especialistas: o sistema `MOSAIC` (Dubois, Piantanida, Yvon, CORIA-TALN 2025) deriva os pesos ótimos do roteador sobre um ensemble de modelos de linguagem por meio do arrependimento minimax de Kullback-Leibler e da maximização da informação mútua condicional, enquanto a arquitetura `GZSL-MoE` (Alboody et al., HAL 2025) incorpora camadas esparsas de especialistas (8 especialistas, seleção Top-2) no gerador e no discriminador para segmentação zero-shot de nuvens de pontos 3D LiDAR. As pesquisas em língua espanhola (conferências SEPLN e IberLEF 2020–2026, arquivos Dialnet, UNED, UPV e modelos do Barcelona Supercomputing Center) concentram-se em MoEs aplicados multicodificadores e multilíngues: no âmbito da competição WomenHelp na IberLEF/SEPLN 2026, Algarra e Gimeno (BBVA AI Factory) apresentaram a arquitetura leve `MoECORN`, que combina 10 transformers pré-treinados de diferentes dimensões (incluindo `BSC-LT/ModernBERT`, larguras de 384 a 1024) por meio de camadas de projeção, um ramo residual global e um roteador Softmax específico por limiar. No segmento em língua árabe e nos centros de pesquisa do Oriente Médio (universidade MBZUAI nos EAU, KAUST e SDAIA/HUMAIN na Arábia Saudita, o índice acadêmico Shamra Academia e as revisões em árabe da Hyper.ai) foram criados o framework modular de montagem de MoE a partir de checkpoints arbitrários `MixtureKit` (Chamma, El Herraoui, Shang, MBZUAI, ACL 2026, verificado em alternância de código árabe-latino) e modelos soberanos árabe-inglês (`Jais 2` 8B/70B, `ALLaM`), além de serem ativamente disseminados métodos de extração neural cross-lingual de especialistas (como `NeuronMoE` / `نيورون موي`, Li & Yanaka, apresentado na EACL 2026 em Rabat).

| Conceito / Mecanismo | Russo (RU) | Inglês (EN) | Chinês (ZH) | Francês (FR) | Espanhol (ES) | Árabe (AR) |
| --- | --- | --- | --- | --- | --- | --- |
| **Mistura de especialistas** | Разреженная смесь экспертов | Sparsely-Gated Mixture-of-Experts (SMoE) | 稀疏混合专家模型 | Mélange d'experts parcimonieux | Mezcla de expertos dispersa | خليط الخبراء المتفرق / مزيج الخبراء |
| **Remoção (poda) de especialistas** | Прунинг / отсечение экспертов | Expert pruning / dropping | 专家剪枝 | Élagage d'experts | Poda de expertos | تقليم الخبراء |
| **Fusão de especialistas** | Слияние / объединение экспертов | Expert merging / fusion | 专家合并 / 参数融合 | Fusion d'experts | Fusión de expertos | دمج النماذج / الخبراء |
| **Roteador (porta)** | Маршрутизатор / роутер / шлюзовая функция | Router / gating network | 路由网络 / 门控网络 | Routeur / mécanisme de porte | Mecanismo de enrutamiento | آلية التوجيه / الموجّه |
| **Balanceamento de carga** | Балансировка нагрузки экспертов | Load balancing (AL-LB / ALF-LB) | 路由负载均衡 | Équilibrage de charge | Equilibrio de carga | موازنة الحمل وتوجيه الرموز |
| **Sincronização e alinhamento de pesos** | Выравнивание и синхронизация весов | Weight alignment / permutation matching | 权重对齐 / 神经元对齐 | Alignement des poids | Alineación de pesos | مواءمة الأوزان والمعلمات |
| **Upcycling / Downcycling** | Модернизация плотной модели в MoE / сжатие в плотную | Sparse upcycling / MoE-to-Dense downcycling | 稠密升级改造 / 稠密化蒸馏 | Conversion dense-vers-MoE | Conversión denso a MoE | تحويل النماذج الكثيفة إلى مزيج خبراء |

   
### 1.2. Formalização das camadas SMoE: topologias de granularidade grossa, granularidade fina e híbridas

Em um transformer com $L$ camadas, o bloco denso padrão de alimentação direta (FFN) na camada $l \in \{1, \dots, L\}$ é substituído por um pool de $N_r$ especialistas roteados $\{E_{l,i}^{(r)}\}_{i=1}^{N_r}$, um conjunto opcional de $N_s \ge 0$ especialistas compartilhados permanentemente ativos $\{E_{l,m}^{(s)}\}_{m=1}^{N_s}$ e um roteador $G_l$. Nos modelos de linguagem modernos, cada especialista consiste em um bloco SwiGLU com porta (gated) com dimensão de entrada $d$ e dimensão intermediária $d_{\text{expert}}$, parametrizado por três matrizes $W_{\text{gate}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$, $W_{\text{up}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$ e $W_{\text{down}}^{(i)} \in \mathbb{R}^{d \times d_{\text{expert}}}$:

$E_{l,i}(x) = \left( \operatorname{SiLU}\!\left(x W_{\text{gate}}^{(i)\top}\right) \odot \left(x W_{\text{up}}^{(i)\top}\right) \right) W_{\text{down}}^{(i)\top}, \qquad \operatorname{SiLU}(u) = \frac{u}{1 + e^{-u}}$ A partir da representação oculta do token $x_{l,t} \in \mathbb{R}^d$, o roteador linear calcula o vetor de logits $z_{l,t} = W_{r,l} x_{l,t} \in \mathbb{R}^{N_r}$, em que as linhas da matriz $W_{r,l} \in \mathbb{R}^{N_r \times d}$ atuam como centroides dos especialistas. A semântica da transformação dos logits $z_{l,t}$ no conjunto ativo de índices $\mathcal{K}_{l,t}$ ($|\mathcal{K}_{l,t}| = k$) e nos pesos de mistura $g_{l,t,i}$ forma três famílias arquiteturais, cujas diferenças determinam diretamente a corretude das operações de remoção, transferência e rerroteamento.

A primeira família implementa o esquema **TopK-então-Softmax** (`Mixtral-8x7B` e configurações clássicas de upcycling): primeiro seleciona-se $\mathcal{K}_{l,t} = \operatorname{TopK}(z_{l,t}, k)$, após o que o Softmax é calculado apenas sobre os $k$ logits selecionados, $g_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j \in \mathcal{K}_{l,t}} \exp(z_{l,t,j})}$. A soma dos pesos ativos aqui é sempre igual a 1, o que garante a coincidência funcional com o doador denso no passo zero do upcycling quando $k > 1$, mas ignora a massa absoluta dos logits descartados. A segunda família utiliza a ordem **Softmax-então-TopK**, calculando a distribuição sobre todo o banco $p_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j=1}^{N_r} \exp(z_{l,t,j})}$ antes da seleção $\mathcal{K}_{l,t} = \operatorname{TopK}(p_{l,t}, k)$, e divide-se em dois subtipos: *modelos não normalizados* (`Raw`, por exemplo `OLMoE-1B-7B` e `DeepSeek-V2-Lite`), em que $g_{l,t,i} = p_{l,t,i}$ e o peso total do ramo de especialistas é estritamente menor que um ($m_{\mathcal{K}} = \sum_{i \in \mathcal{K}_{l,t}} p_{l,t,i} < 1$), e *modelos renormalizados* (`Renorm`, por exemplo `Qwen3-30B-A3B`, `Qwen3-235B-A22B`, `IBM Granite`), em que os pesos são divididos pela soma do pool ativo $g_{l,t,i} = \frac{p_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} p_{l,t,j}}$, restaurando $m_{\mathcal{K}} = 1$. A terceira família — **roteamento sigmoidal independente com viés de seleção** (`DeepSeek-V3`, `Moonlight`, `GLM-5`, `MiniMax-M2`) — avalia a afinidade de cada especialista por meio de $s_{l,t,i} = \sigma(z_{l,t,i}) \in (0, 1)$, eliminando a competição mútua no denominador do Softmax. A seleção Top-$k$ é feita com base nos escores deslocados $s_{l,t,j} + b_{l,j}$ (frequentemente com filtragem prévia por grupo `n_group` → `topk_group`), enquanto o peso final da porta é formado a partir dos escores originais sem viés $s_{l,t,i}$ com normalização e multiplicação pela constante de escala $c$ (`routed_scaling_factor`, igual a 2.446 no `Moonlight`):

$\mathcal{K}_{l,t} = \operatorname{TopK}\!\left(\{s_{l,t,j} + b_{l,j}\}_{j=1}^{N_r},\; k\right), \qquad g_{l,t,i} = c \cdot \frac{s_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} s_{l,t,j} + \varepsilon}, \quad i \in \mathcal{K}_{l,t}$ A saída de uma camada MoE híbrida com conexão residual soma o vetor de entrada, a contribuição dos especialistas compartilhados permanentemente ativos (que acumulam conhecimentos básicos interdomínio) e a resposta ponderada das sub-redes roteadas selecionadas:

$h'_{l,t} = x_{l,t} + \sum_{m=1}^{N_s} E_{l,m}^{(s)}(x_{l,t}) + \sum_{i \in \mathcal{K}_{l,t}} g_{l,t,i} \, E_{l,i}^{(r)}(x_{l,t})$ A transição da indústria em 2024–2026 de arquiteturas de granularidade grossa (`Mixtral-8x7B`, 8 especialistas com largura total de FFN) para topologias de granularidade fina (`Qwen3`, `DeepSeek-V3`, `Qwen3.8-Flash-Next`, `GigaChat 4` com 128–512 especialistas estreitos por camada) alterou radicalmente tanto a capacidade combinatória das combinações de especialistas quanto a estrutura de sua redundância.

| Modelo / Família | Parâmetros totais / ativos | Camadas ($L$) e tipo de atenção | $d_{\text{model}}$ / $d_{\text{expert}}$ | Pool de especialistas ($N_r + N_s$) e $k$ | Semântica da porta e escala |
| --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B-v0.1 / Instruct** | 47B / ~13B | 32 camadas (GQA) | 4096 / 14336 | 8 + 0, Top-2 | TopK-then-Softmax (norm., $\lambda_{\text{aux}} \approx 0.001$) |
| **DeepSeek-V2-Lite** | 16B / ~2.4B | 26 camadas MoE (MLA) | 2048 / 1408 | 64 + 2, Top-6 | Softmax sem renormalização pós-TopK (`Raw`) |
| **GPT-OSS-20B** | 20B / ~3.6B | 24 camadas (768 espec. no total) | 2880 / 2880 | 32 + 0, Top-4 | Softmax (modo superdisperso, $\lambda_{\text{aux}} = 0.9$) |
| **Qwen3-30B-A3B** | 30B / 3.0B (6.25% espec.) | 48 camadas (GQA) | 2048 / 768 | 128 + 0, Top-8 | Softmax com renormalização pós-TopK (`Renorm`) |
| **GigaChat 4 37B** (relatório Sber) | 37B / ~3.8B | 32 camadas (24 GDN / 8 MLA+DSA) | 2560 / gran. fina | 192 + 1, Top-8 | Roteamento híbrido + `R3` RL-replay |
| **Qwen3.8-Flash-Next** | ~80B+ (87.25 GiB em 4 bits) | 48 camadas (36 rec. / 12 full) | 2560 / 640 | 512 + 1, Top-10 | Roteador normalizado de granularidade fina |
| **Qwen3.5-122B-A10B** | 122B / 10B | 48 camadas | gran. fina | 256 + compartilhados, Top-8 | Softmax normalizado |
| **Qwen3-235B-A22B** | 235B / 22B | Pilha profunda GQA | gran. fina | 128 + 0, Top-8 | Softmax com renormalização pós-TopK |
| **DeepSeek-V3** | 671B (685B com MTP) / 37B | 61 camadas (MLA + MTP) | 7168 / 2048 | 256 + 1, Top-8 | Sigmoide + viés ALF-LB $b_i$ + TopK por grupo |
| **GigaChat 4 708B** (relatório Sber) | 708B / ~41B | 64 camadas (48 GDN / 16 MLA+DSA) | 7168 / gran. fina | 256 + 1, Top-8 | GatedNorm, ProRes, logit softcap, `R3` replay |

   A decomposição em valores singulares espectral das matrizes de saídas médias dos especialistas $W^{(l)} = [\mu_1^{(l)}, \dots, \mu_N^{(l)}]^\top \in \mathbb{R}^{N \times d}$ em modelos de granularidade fina (`DeepSeek-V2-Lite` com N = 64 e `Qwen3-30B-A3B` com N = 128) mostra alta redundância linear dentro de cada camada: o posto estável máximo $r_{\text{stable}} = \|W^{(l)}\|_F^2 / \|W^{(l)}\|_2^2$ em todas as camadas é de apenas **9.3–16.4**, e o número máximo de modos efetivos da distribuição não ultrapassa **21.2–27.2** (a redundância é estimada em 63–65%). Simultaneamente, em modelos com roteamento balanceado sem especialistas mortos, observa-se uma rigorosa segregação interdomínio: em uma arquitetura de 256 especialistas, a interseção dos top-64 especialistas para texto geral (`WikiText`) e código de programação é de **0.164** — visivelmente abaixo do nível de base aleatório de **0.250**; a união de seus conjuntos top-128 já cobre 198 dos 256 especialistas, e o índice de especialização aumenta com a profundidade de 0.135 nat na camada 0 para 0.338 nat na camada 39. Como consequência, modelos podados para um único domínio estreito perdem transferibilidade para outros domínios, e a preservação da multitarefa exige algoritmos de seleção que levem em conta a geometria dos subespaços e a distribuição dos domínios.
## Capítulo 2. Seleção e remoção de especialistas: das métricas de primeira ordem à otimização cooperativa e contínua

### 2.1. O dilema teórico da redução: preservação da variedade na poda versus colapso na fusão

A redução pós-treinamento do pool de especialistas de uma camada de $N$ para um orçamento-alvo $K_{\text{ret}} = \lfloor r N \rfloor$ apoia-se em três operações elementares sobre parâmetros e slots de roteamento: **remoção (poda)** de um especialista com mascaramento de seu slot no roteador, **fusão (merging)** dos parâmetros de vários especialistas em um único módulo e **substituição ou absorção de slot (slot replacement / absorption)**, na qual as matrizes de pesos são removidas, mas o slot de roteamento é redirecionado para um especialista sobrevivente ou para um aproximador compacto.

Nos trabalhos iniciais sobre compressão de MoE predominava a hipótese de que a fusão de especialistas (`MC-SMoE`, `HC-SMoE`, `EEP`) seria preferível à poda, pois preserva uma representação média das sub-redes menos significativas e apresenta ganhos em perplexidade e em testes de múltipla escolha (MCQA). A comparação analítica dos erros quadráticos médios de reconstrução $E = \|h(x) - \hat{h}(x)\|_2^2$, realizada por Lasby et al. (`REAP`, 2025/2026), revelou a causa do comportamento oposto em tarefas generativas e em SMoEs de granulação fina.

Na redução elementar de um par de especialistas $(f_i, f_j)$ a um único módulo em uma camada normalizada ($\sum_{k \in T(x)} g_k(x) = 1$), a remoção do especialista $j$ produz a saída renormalizada $\bar{h}(x) = \sum_{k \neq j} \frac{g_k(x)}{1 - g_j(x)} f_k(x)$, ao passo que a fusão em um passo substitui o par pela função $\tilde{f}(x)$ e soma seus gates: $\tilde{h}(x) = (g_i(x) + g_j(x))\tilde{f}(x) + \sum_{k \neq i,j} g_k(x) f_k(x)$. Ao definir um coeficiente de mistura local dependente da entrada $r(x) := \frac{g_i(x)}{g_i(x) + g_j(x)} \in [0, 1]$ no conjunto de tokens com $g_i(x) + g_j(x) > 0$, a contribuição original do par é escrita como:

$g_i(x) f_i(x) + g_j(x) f_j(x) = \big(g_i(x) + g_j(x)\big) \Big[ r(x) f_i(x) + \big(1 - r(x)\big) f_j(x) \Big]$Como o especialista fundido $\tilde{f}(x)$ não depende da razão dinâmica $r(x)$, o acoplamento dos dois gates na soma $g_i(x) + g_j(x)$ priva o roteador de um grau de liberdade e gera um **erro irredutível proporcional à variância da política de roteamento** $\operatorname{Var}[r(x)]$ no suporte de ativação conjunta de ambos os especialistas. Em arquiteturas de granulação fina, o roteador varia ativamente $r(x)$ de token para token com valores individuais pequenos de $g_j(x)$: a perda desse controle fino provoca um colapso funcional do subespaço (até 100 vezes de compressão da dispersão das componentes principais de PCA nas camadas tardias) e distorce a topologia da variedade ao introduzir uma funcionalidade híbrida ausente no modelo original. Já o erro da poda ocorre apenas quando $j \in T(x)$, é proporcional a $g_j(x)$ e não depende de $\operatorname{Var}[r(x)]$: no `Qwen3-Coder-480B` e no `Kimi-K2`, a remoção de 50% dos especialistas pelo critério `REAP` proporciona uma compressão praticamente sem perdas ($\Delta\text{acc} \le 2\%$) na geração de código e dispensa a requantização de formatos em bloco com fatores de escala compartilhados (`NVFP4`, `IQ4_XS`, `IQ2_XXS`).

### 2.2. Parametrização unificada dos critérios de primeira ordem e diagnóstico multidimensional MC-Suite

Os métodos de poda de primeira ordem passam pelo modelo um conjunto de calibração $\mathcal{D}$ de $M$ tokens, atribuem a cada especialista $j \in \{1, \dots, N\}$ uma pontuação escalar de importância $S_j$ independentemente dos demais especialistas e removem uma fração fixa das sub-redes com os menores valores de $S_j$. Liu et al. (pré-print `arXiv:2606.15716`, outubro de 2026) unificaram as heurísticas dispersas de primeira ordem em uma única família paramétrica, controlada pelo expoente de média por frequência $b \in \{0, 1\}$, pelo expoente do peso do gate $\alpha \in \{0, 1, 2\}$ e pelo expoente da norma da ativação de saída $\beta \in \{0, 1, 2\}$:

$S_j(b, \alpha, \beta) := \frac{1}{N_j^b} \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}^{\alpha} \, \|f_{j,t}\|_2^{\beta}, \qquad N_j = \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t]$Aqui, $N_j$ é o número de tokens de calibração que ativaram o especialista $j$, e $\|f_{j,t}\|_2 = \|E_j(x_t)\|_2$ é a norma euclidiana de seu vetor de saída. A escolha específica dos parâmetros $(b, \alpha, \beta)$ define o equilíbrio entre a frequência de invocação e a contribuição energética da sub-rede.

| Critério de seleção | Tripla $(b, \alpha, \beta)$ | Fórmula analítica da pontuação $S_j$ | Propriedades, vieses e domínio de aplicação ideal |
| --- | --- | --- | --- |
| **Frequency (EUF)** | (0, 0, 0) | $N_j = \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t]$ | Frequência pura de ativação; ignora a amplitude da saída; descarta especialistas de domínio raros (sobreposição entre corpora @50% = 0.58). |
| **SEER-MoE** | (0, 1, 0) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}$ | Massa total do gate; supera a frequência simples no ranqueamento global, mas não considera a norma das matrizes do especialista. |
| **EAN** | (0, 0, 1) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Norma total das ativações; considera a energia da saída, mas mantém viés em favor de tokens frequentes na calibração. |
| **REAP (total / condicional)** | (0, 1, 1) ou (1, 1, 1) | $\frac{1}{N_j^b} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t} |f_{j,t}|_2$ | Minimiza o limite superior do erro de reconstrução; a média condicional ($b = 1$, Lasby et al.) reduz o viés de frequência contra especialistas raros e é altamente eficaz em tarefas generativas. |
| **EASY-EP** | Ponderado por token | $\sum_{t=1}^M w_{\text{tok}}(x_t) \mathbf{1}[j \in \mathcal{K}_t] g_{j,t} |f_{j,t}|_2$ | Pondera os tokens pela similaridade das representações de entrada e saída da camada em demonstrações de domínio. |
| **MAN** | (1, 0, 1) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Norma média de ativação sem peso de gate; alta robustez à troca do conjunto de dados de calibração (sobreposição @50% = **0.78**). |
| **MSAN** | (1, 0, 2) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2^2$ | Média do quadrado da norma de ativação; divide com `MAN` as duas primeiras posições no modo agnóstico à tarefa (+4.0 p.p. em média e até +8.8 p.p. acima das heurísticas de base em 16 benchmarks). |

A verificação experimental em quatro modelos (`OLMoE-1B-7B`, `DeepSeek-V2-Lite`, `ERNIE-4.5-21B-A3B`, `Qwen3-30B-A3B`) e três conjuntos de calibração heterogêneos (`C4`, `EvolCodeAlpaca-v1`, `Tulu-3-SFT-PersonasMath`) revela um princípio claro de seleção de métrica. Para a **compressão universal (task-agnostic)**, são preferíveis os critérios de ativação com média sobre tokens ativos ($b = 1$) e livres de pesos de gate ($\alpha = 0$), `MAN` e `MSAN`, pois a frequência $N_j$ e os pesos $g_{j,t}$ dependem fortemente da temática da calibração, enquanto a amplitude condicional de resposta $\|f_{j,t}\|_2$ é estável entre domínios (a fração de coincidência dos especialistas podados entre diferentes corpora de calibração sobe de 0.39–0.48 para 0.66 com 25% de poda e de 0.58–0.65 para 0.78 com 50% de poda). Em contrapartida, para a **extração direcionada (task-specific) de um submodelo** para um domínio específico ou um par de idiomas de tradução automática, a retenção da informação de frequência ($b = 0$) e de gate ($\alpha > 0$) remove deliberadamente os ramos não requisitados. Além disso, o estudo sobre o design de amostras de calibração (`arXiv:2610.15578`) mostra que, para a poda de domínio geral, bastam **64 exemplos** de um corpus amplo como o `C4` (aumentar o volume de 32 para 1024 exemplos produz efeito mínimo, e a calibração apenas em inglês transfere-se com sucesso para sete idiomas tipologicamente distintos, incluindo russo, árabe, chinês e francês).

O diagnóstico estendido do papel de cada sub-rede é sistematizado no pacote `MC-Suite` (Jaiswal et al., `arXiv:2504.05586`), que reúne 16 critérios para identificar «especialistas críticos» (*fantastic experts*, cuja remoção isolada provoca um salto abrupto na perplexidade do `Mixtral-8x7B`). Quatro critérios baseados em pesos não exigem dados e analisam a similaridade de cosseno de matrizes suavizadas (`EWS`), a norma $L_2$ das colunas do roteador (`RWN`), o posto espectral estável (`WSR`) e a norma dos pesos do especialista (`EWN`); quatro critérios comportamentais rastreiam a frequência de invocação (`EUF`), a matriz de coativação pareada de especialistas (`ECP`), a cobertura do vocabulário $|V|$ (`EVTC`) e a interseção dos conjuntos de tokens de entrada (`ETS`); quatro critérios de ativação medem a similaridade das representações intermediárias (`EAS`), a entropia diferencial $\sum_j \log \sigma(A_{E_p}^j)$ (`EAE`), o número de outliers $3\sigma$ (`EAO`, que identifica «superespecialistas» com ativações extremas) e a norma `EAN`; por fim, quatro critérios de gradiente avaliam a similaridade (`EGS`), a entropia (`EGE`), os outliers (`EGO`) e a norma (`EGN`) dos gradientes dos pesos. As métricas de ativação e de gradiente destacam consistentemente sub-redes mais compactas e precisas (proporcionando, com esparsidade ≥50%, uma aceleração ≥1.27× com consumo de memória ≤0.55×), enquanto em MoEs multimodais (`MAEP`, NeurIPS 2026) as pontuações de importância precisam ser decompostas por modalidade, já que a correlação de Spearman entre os ranques de especialistas em tokens textuais e visuais é próxima de zero (de -0.11 a 0.05).

### 2.3. Mecanismos de segunda geração: reconstrução, subespaços e métodos cooperativos

A limitação geral das métricas de primeira ordem reside na avaliação independente de cada especialista: um conjunto de especialistas individualmente fortes frequentemente mostra-se funcionalmente redundante, ao passo que um especialista com pontuação mediana pode fornecer uma correção ortogonal que os demais módulos sobreviventes não conseguem reproduzir. Para levar em conta as interações coletivas, foram desenvolvidos métodos de reconstrução direta da camada, cobertura geométrica de subespaços e teoria dos jogos cooperativos.

O algoritmo pioneiro de reconstrução `NAEE` (Lu et al., ACL 2024) formulou a seleção de um subconjunto $C$ de $r$ especialistas por meio da minimização direta da norma de Frobenius do erro da saída da camada $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ via busca exaustiva $\binom{n}{r}$, complementando-a com o salto dinâmico do segundo especialista na inferência quando a razão de pesos é $w_{e_1} / w_{e_0} < \beta$ (em que $\beta$ é a mediana por camada na calibração). No `Mixtral-8x7B` de granulação grossa, mantendo r = 4 de 8 especialistas, o `NAEE` reduz o consumo de memória para 46 879 MB, supera a esparsificação estruturada 2:4 `Wanda` (59.57 contra 57.51 pontos) e acelera a inferência em 1.27 vez (1.33× com o salto dinâmico no `Mixtral-8x7B-Instruct`). Contudo, em pools de granulação fina (E = 60–128), a busca exaustiva é combinatoriamente inviável. Essa barreira é superada pela busca genética multicamada em uma janela de $T$ camadas (`KT-Receptive Field`), pela otimização rápida por gradiente sem coeficientes de penalidade por violação de orçamento `RCO` (superando a busca evolutiva de 5.8 horas `EvoESAP` em apenas 10 minutos no `OLMoE-1B-7B` com ganho de +2.7 p.p. em 300 passos) e pelo método de **relaxamento contínuo `OptEP`** (Zhu, Mazumder et al., pré-print `arXiv:2610.27123`, outubro de 2026).

No `OptEP`, os indicadores binários de retenção de especialistas $z_e \in \{0, 1\}$ ($\sum_{e \in \mathcal{E}} z_e = s$) são relaxados em variáveis contínuas diferenciáveis dentro de um substituto suave da saída da camada com renormalização dos pesos ativos $\pi_e(x; \mathbf{z}) = \frac{z_e a_e(x)}{\sum_{j \in T_K(a(x) \odot \mathbf{z})} z_j a_j(x)}$, mantendo intactos os especialistas compartilhados (por exemplo, no `GLM-4.5-Air`), enquanto a versão ponderada por token `OptEP (w)` eleva o peso dos tokens que passam por especialistas raramente ativados. Após a discretização da máscara $\mathbf{z}$ sob o orçamento fixo $s$, executa-se uma etapa sequencial por camada de **atualização reconstrutiva dos pesos dos especialistas sobreviventes (`EWU`, Expert Weight Updates)** com o roteador congelado e regularização $L_2$ em relação às matrizes pré-treinadas $\theta_e$:

$\min_{\mathbf{\Theta}'} \; \frac{1}{2M} \sum_{m=1}^{M} \frac{1}{T_m} \sum_{n=1}^{T_m} \left\| y\!\left(x_n^{(m)}\right) - \hat{y}^{(K)}\!\left(x_n^{(m)};\, \mathbf{z}, \mathbf{\Theta}'\right) \right\|_2^{\alpha} + \lambda \sum_{e:\, z_e = 1} \|\theta'_e - \theta_e\|_F^2$A combinação `OptEP + EWU` eleva radicalmente o limiar de compressão admissível: o `Qwen3-235B-A22B` preserva **97%** da qualidade original no benchmark matemático após a remoção de 75% dos especialistas, e no `Qwen3-30B-A3B`, mantendo apenas 32 especialistas de 128, a acurácia no `MATH-500` atinge **90.20%** contra **76.07%** do `REAP`, **31.73%** do `EASY-EP`, **1.40%** da seleção por frequência e **1.33%** da fusão `M-SMoE`. Nos casos em que uma etapa de ajuste fino supervisionado (SFT) está disponível *antes* da compressão, o framework `LORE` (`arXiv:2612.15200`, dezembro de 2026) adapta deliberadamente o modelo para depender de um número menor de especialistas já durante o SFT, tornando as sub-redes podadas funcionalmente substituíveis de antemão.

Quando é necessário manter os pesos dos especialistas sobreviventes estritamente inalterados (por exemplo, para preservar byte a byte tensores já quantizados), a seleção cooperativa baseia-se na preservação da geometria da camada ou na atribuição baseada em teoria dos jogos. Os métodos `PEEP` e `DCEP` (`arXiv:2610.41236`, outubro de 2026) minimizam de forma gulosa o desvio estrutural em relação ao pool completo: o `PEEP` maximiza a energia de projeção ponderada $\Delta_{\text{PEEP}}(j) = q_j^\top C^{(l)} q_j$ do resíduo ortogonal unitário $q_j \propto (I - Q Q^\top)\mu_j^{(l)}$ sobre a matriz de Gram $C^{(l)} = (W^{(l)})^\top \operatorname{diag}(w^{(l)}) W^{(l)}$, enquanto o `DCEP` aproxima as saídas dos especialistas por gaussianas diagonais $\mathcal{N}(\mu_i^{(l)}, \operatorname{diag}(\sigma_i^{(l)})^2)$ e seleciona medoides na métrica do quadrado da distância de 2-Wasserstein $d_{i,j}^{(l)} = \|\mu_i^{(l)} - \mu_j^{(l)}\|_2^2 + \|\sigma_i^{(l)} - \sigma_j^{(l)}\|_2^2$, superando os métodos de primeira ordem na retenção de 75% e 50% dos especialistas no `DeepSeek-V2-Lite` e no `Qwen3-30B-A3B`. O critério D-ótimo de espírito semelhante `DO-ACP` (Kim et al., NeurIPS 2026 Oral) maximiza o logaritmo do determinante da matriz de Gram dos especialistas ponderada por importância, possuindo garantia submodular de seleção gulosa e evitando a escolha de especialistas duplicados entre si. Por sua vez, o framework `SHAPE` (`arXiv:2606.09886`, junho de 2026) modela cada conjunto Top-$k$ ativado $A_j \subset \mathcal{N}_l$ no traço de calibração como uma coalizão de jogadores e estima o vetor de Shapley $\phi_i^{t,l}$ aproveitando o fato de que o número de coalizões efetivamente observadas é $J \ll \binom{N}{k}$. Descartando estimativas negativas ruidosas $\phi_i^{t,l} \leftarrow \max(\phi_i^{t,l}, 0)$, o `SHAPE` encontra por bissecção um limiar global de cobertura de qualidade $\alpha \in (0, 1]$ de modo que, em cada camada, o subconjunto mínimo retenha a fração $\alpha$ da massa total de Shapley ($\sum_{i \in S_{t,l}^*} \phi_i^{t,l} \ge \alpha T_{t,l}$), permitindo remover sem ajuste fino até 40% dos especialistas com perda desprezível em tarefas de raciocínio.

### 2.4. Roteamento superdisperso, orçamentos por camada e operadores híbridos de substituição

O comportamento dos algoritmos de poda muda qualitativamente em **modelos superdispersos** (`gpt-oss-20B`, treinado com alto coeficiente de balanceamento $\lambda_{\text{aux}} = 0.9$), onde a entropia global da distribuição de tokens ultrapassa 82% em todas as camadas, diferentemente do `Mixtral-8x7B` ($\lambda_{\text{aux}} \approx 0.001$), onde a entropia cai de ~80% nas camadas iniciais para 64–68% à medida que a especialização cresce com a profundidade. Naphade (`MESA`, pré-print `arXiv:2609.04453`, setembro de 2026) demonstrou que, no regime superdisperso, a avaliação padrão por perplexidade não é informativa: a remoção aleatória de 25% dos especialistas no `gpt-oss-20B` produz a *menor* perplexidade no `WikiText-2` (40.95 — inferior à do modelo intacto devido ao aguçamento da distribuição no mecanismo TopK-depois-Softmax), mas derruba a acurácia em matemática olímpica `AIME'25` de 76.67% para 33.33%. Ao mesmo tempo, a média global de importância sobre uma calibração mista atenua microssinais fracos de domínio, causando distorções severas: o `REAP` preserva `AIME'25` (73.33%), mas perde ~18 p.p. no benchmark científico `GPQA` (47.72% contra 64.47% da linha de base), enquanto a preservação uniforme da massa do roteador `RM-Uniform` sustenta `MMLU` (80.31%), mas derruba `AIME'25` para 46.67%. O algoritmo minimax `MESA` elimina esse defeito sem ajuste fino ao perfilar a massa de roteamento por domínios individuais e elevar iterativamente, com passo decrescente, as pontuações dos especialistas do domínio que sofre a maior perda relativa de massa de roteamento, superando com isso o `REAP` em 7 de 11 benchmarks e elevando o resultado no `GSM8K` para **92.87%** (+4.01 p.p. acima do modelo intacto).

Uma reserva substancial de acurácia advém do abandono da remoção uniforme do mesmo número de especialistas em cada camada em favor de **orçamentos adaptativos por camada** (`DiEP`, `C-Prune`, `SPARE`, `NeuronMoE`, `DPMA`). O método `SPARE` (`arXiv:2610.29662`, outubro de 2026) mede a entropia média por token da distribuição Top-$K$ ativa da camada $\bar{H}_l = \mathbb{E}_x[-\sum_{j \in T_l(x)} g_{l,j}(x) \log g_{l,j}(x)]$ e o fator de atenuação de perturbações ao longo dos blocos subsequentes $\varphi_{\text{stab}}^{(l)} = \exp(-\beta \sum_{k=l+1}^{L-1}(1 - c_k))$ (em que $c_k$ é a similaridade de cosseno média entre entrada e saída da camada $k$, $\beta = 0.6$): camadas de alta entropia distribuem o peso uniformemente entre os especialistas ativos e toleram melhor a remoção de sub-redes do que camadas de baixa entropia com especialização acentuada. A atribuição de cotas de remoção por camada proporcionais a $W_l = R_l^{2.0} \varphi_{\text{stab}}^{(l)}$ por bissecção com 50% de poda eleva a acurácia média em 8 tarefas no `Qwen3-30B-A3B` de 57.2% para **63.8%** (+6.6 p.p.) e, no `DeepSeek-R1`, aumenta a pontuação média em matemática, código e ciência de 80.1 para **82.8**, frente ao nível de base de 83.4. Na tarefa de expansão multilíngue, o método `NeuronMoE` (Lee e Yanaka, EACL 2026) estima o número de neurônios específicos de idioma com precisão média de ativação $AP(n, l) > 0.5$ e revela uma distribuição em forma de U ao longo da profundidade (342 neurônios exclusivos na camada de entrada $L_0$, 111–238 nas camadas de saída $L_{21}\text{–}L_{27}$ e apenas 7 neurônios nas camadas intermediárias $L_7$ e $L_{10}$), permitindo reduzir o número de especialistas alocados no `Llama-3.2-3B` e no `Qwen-1.5-1.8B` em **41.7–50.0%** com divergência no `MMLU` de apenas 0.1–0.4% (com queda moderada de 2.0–2.5% no `ARC-Challenge` devido à compressão das camadas intermediárias).

No final de 2026, a poda, a fusão e a substituição de slots de roteamento removidos foram unificadas em formulações de otimização conjuntas e formatos de serving (em outubro de 2026, foi adicionado ao kit de ferramentas de compressão do `vLLM` um esquema nativo de checkpoints para poda REAP e «especialistas novatos» substitutos). O framework `PRIME` (`arXiv:2610.13982`) reduz a escolha dos papéis de todos os especialistas da camada a um problema global de programação linear inteira (ILP) $\min \sum_{i,j=1}^N f_i D_{ij} x_{ij} + \lambda \sum_{i=1}^N f_i y_i$ sujeito às restrições de completude da atribuição $\sum_{j=1}^N x_{ij} + y_i = 1$, admissibilidade de centroides $x_{ij} \le z_j \le 1 - y_j$, $x_{jj} = z_j$ e orçamento $\sum_{j=1}^N z_j = K$, mantendo simultaneamente especialistas de alta frequência como centroides, fundindo vizinhos funcionalmente próximos e podando outliers isolados. O método diferenciável `DPMA` (`arXiv:2611.27759`) treina em 32 exemplos do `C4` coeficientes de presença $\rho_i \in [0, 1]$, absorção de gate $\alpha_e \in [0, 1]$ e fusão de parâmetros $\beta_e \in \mathbb{R}$, substituindo o par de especialista sobrevivente e removido pela contribuição $(G_r(x) + \alpha_e G_e(x)) E_r(x; \theta_r + \beta_e(\theta_e - \theta_r))$ sob um orçamento global intercamadas e alcançando, com 75% de compressão do `Qwen3-30B-A3B`, 51.5% de acurácia em MCQA contra 44.8% do melhor método de base.

Na análise de operadores de substituição do slot removido (`arXiv:2610.41366` e `ConMoE` `arXiv:2605.29350`), constatou-se que a substituição por um vetor médio constante $g_i \mu_i$ (`MoNE`) preserva 92–97% da acurácia em MCQA com 25% de poda, mas derruba a geração de código (`HumanEval`/`MBPP`) para 0–17%. A adição à constante de uma resposta linear fechada de baixo posto `Tilted Novice` (`Tilt`: $g_i[\mu_i + U_i \operatorname{clip}(V_i(x - \bar{x}_i))]$, que exige com posto r = 32 apenas 1.24–1.82% dos parâmetros do modelo comprimido) proporciona +3.45 p.p. sobre a constante no `OLMoE` e +1.37 p.p. no `Moonlight` com 50% de poda, enquanto o redirecionamento do slot do especialista removido para o protótipo sobrevivente mais próximo em erro quadrático ponderado `ConMoE` ($\pi_l^{\text{func}}(e) \in \arg\min_{p \in C_l} \mathbb{E}[g_{l,e}(h)^2 \|E_{l,e}(h) - E_{l,p}(h)\|_2^2]$ com verificação de concordância em dois folds de calibração), mantendo o roteador inalterado, melhora os pools `Frequency` em +4.73 p.p. e os pools `REAP` em +1.75 p.p.. Na remoção extrema de 75% dos especialistas em modelos de raciocínio de 2 e 4 bits (`Ornith-1.5-122B`, `Qwen3.8-Flash-Next` de 512 → 128 especialistas, `Laguna-S-2.1`, pré-print `arXiv:2611.20419`), identificou-se uma patologia específica de **looping literal das cadeias de raciocínio** (44 ocorrências de looping em 120 tarefas no `LiveCodeBench` com limite de 16 mil tokens, contra 0 no modelo de 2 bits não podado); o ajuste por camada de um adaptador de posto 8 aos especialistas sobreviventes, combinado com a restauração de apenas 2 especialistas por camada e uma política de reinício na detecção de repetição, eleva o número de tarefas resolvidas no `Qwen3.8-Flash-Next` de 63/130 para **109/130** (+35.4 p.p., $p < 0.001$). Por fim, quando todo o pool permanece na memória e o objetivo é acelerar a inferência, a auditoria do truncamento dinâmico do número de especialistas ativos em 9 famílias de granulação fina (`arXiv:2609.25809`) mostra que a redução uniforme de $K$ em aproximadamente um terço (`FIXED-K`, por exemplo, 8 → 6 no `Qwen3-30B-A3B` ou 10 → 7 no `Qwen3-Next-80B`) retém em média **98.8%** da qualidade de base com aceleração da decodificação de **1.2–1.7 vez**, enquanto regras adaptativas por token (`DYNROUTE`, `BAN`, `DIEP`) oferecem ganho perceptível (+2.26...+2.98 p.p.) apenas sob cortes agressivos do orçamento ativo (8 → 3 ou 6 → 2).
## Capítulo 3. Transferência de especialistas para arquiteturas homogêneas e heterogêneas

### 3.1. Transplantação homogênea e montagem de MoE modulares (Dense/MoE → MoE)

A transferência de módulos especialistas divide-se em três regimes arquiteturais, dependendo da coincidência das dimensões da camada oculta, da origem dos pesos e da topologia-alvo: a montagem homogênea de múltiplos doadores especializados em uma única estrutura MoE, a conversão de um modelo esparso em um transformer denso equivalente em largura ativa e o transporte heterogêneo entre arquiteturas distintas entre modelos de diferentes larguras, profundidades e não linearidades.

Quando as dimensões ocultas ($d_A = d_B$) e a topologia das camadas coincidem, aplicam-se quatro mecanismos verificados de transferência homogênea. A montagem sem treinamento `FrankenMoE` no conjunto de ferramentas `MergeKit` (`mergekit-moe`, Goddard et al., Arcee AI, 2025) extrai matrizes FFN de vários modelos densos especializados por domínio da mesma arquitetura (por exemplo, o modelo médico `BioMistral-7B`, além de modificações de código e diálogo do `Mistral-7B`), posiciona-as em slots paralelos de especialistas e herda as camadas de autoatenção, normalização e embeddings de tokens de um único modelo doador base (`base_model`). Graças ao carregamento preguiçoso fora do núcleo (*out-of-core execution*), essa montagem escala para modelos de 70B+ em CPU com 64 GB de RAM sem GPU, mas supera os modelos constituintes originais apenas quando três condições são atendidas: os especialistas devem divergir substancialmente em especialização (combinar modelos ajustados em dados sobrepostos apenas infla a memória multiplicativamente), o tráfego de entrada deve ser misto e o roteador heurístico deve ser suficientemente preciso.

Quando os doadores são obtidos por ajuste fino independente a partir de um checkpoint base comum $\theta_0$ em diferentes corpora, uma maior consistência de representações é assegurada pelo paradigma **Branch-Train-MiX (`BTX`)**, generalizado com roteamento no nível de projeções internas individuais (`gate_proj`, `up_proj`, `down_proj`) no framework de código aberto `MixtureKit` (MBZUAI, ACL 2026). No `BTX` clássico, os blocos FFN das réplicas formam o pool de especialistas, enquanto as camadas não especialistas (atenção e embeddings) são combinadas por média aritmética simples, o que causa interferência destrutiva de parâmetros. A substituição da média simples da estrutura não especialista por algoritmos de supressão de conflitos `TIES-Merging` (zeragem de componentes de pequena magnitude do vetor de tarefa $\tau_i = \theta_i - \theta_0$, seleção do sinal dominante e média disjunta dos valores concordantes) ou `DARE` (descarte aleatório de uma fração dos parâmetros com reescalonamento $\tilde{\tau}_i = \tau_i / (1 - p_{\text{drop}})$) aumenta a acurácia média do modelo MoE montado em relação ao `BTX` em **6.94%** (`TIES`) e **9.72%** (`DARE`), ao mesmo tempo em que eleva a fração de tokens matemáticos (`GSM8K`, `MATH`) direcionados pelo roteador para o especialista matemático dedicado.

Se os modelos doadores divergiram para bacias de otimização distantes e qualquer fusão de suas camadas de atenção destrói a coerência, aplica-se o esquema **Branch-Train-Stitch (`BTS`)** do `MixtureKit`: o hub base e todos os modelos especialistas permanecem totalmente congelados e, a um intervalo definido de camadas (`stitch_freq`), inserem-se módulos leves treináveis de costura (`StitchLayers`), nos quais o fluxo dos especialistas para o hub é ponderado por uma porta Softmax condicionada ao estado do hub, e o fluxo inverso do hub para os especialistas é modulado por uma porta sigmoide. Já para ampliar o número de especialistas dentro de um modelo MoE previamente treinado durante o pré-treinamento contínuo (CPT), o operador `Expert Upcycling` (`arXiv:2604.19835`) utiliza estimativas de utilidade baseadas em gradiente $g_e = \nabla_{w_e}\mathcal{L}$ para a clonagem não uniforme dos especialistas mais relevantes: ao expandir um modelo de 7B para 13B parâmetros, isso economiza ~32% de horas de GPU em relação ao treinamento de tamanho fixo (e ~67% em relação ao treinamento do zero), acelerando em mais de três vezes o fechamento da lacuna de qualidade em comparação à duplicação uniforme. Quando a transplantação de um novo especialista exige perturbação estritamente nula das saídas do modelo no momento da inserção (por exemplo, no aprendizado contínuo ou no enxerto de um especialista reativo de ações `LIFT`), o teorema de preservação de função `Gate-FP` (`arXiv:2607.14571`) inicializa o novo slot especialista com coeficiente de porta nulo (`expert-gate = 0`), garantindo $\Delta A \approx 0$ no passo de expansão (+0.20 PPL no crescimento de MoE 706M → 2.5B). Para transferir tabelas externas de memória condicional `Engram` entre diferentes modelos (`arXiv:2608.17050`), a tabela hash congelada é transferida sem sobrescrita e, no lado do receptor, nas camadas 2 e 10, treina-se um leitor de quatro ramos (R = 4) com projeção compartilhada de valores, atingindo 38.8 pontos em 5 tarefas de QA.

### 3.2. Conversão bidirecional MoE ↔ Dense: extração de sub-redes densas e upcycling esparso

Em plataformas-alvo nas quais o roteamento dinâmico e a coleta esparsa de memória reduzem a utilização de hardware, demanda-se a transferência de conhecimento de um professor MoE para um **transformer denso padrão (MoE-to-Dense)** com largura de FFN igual à largura ativa do MoE por token $d_{\text{dense}} = k \cdot d_{\text{expert}}$. Um estudo abrangente de Kim et al. (NeurIPS 2026 Oral, `arXiv:2605.28207`, 350 configurações em `Qwen3-30B-A3B`, `DeepSeek-V2-Lite` e `GPT-OSS-20B`) determinou o protocolo ótimo em cinco etapas para essa conversão:

- **Avaliação de importância e diversidade**: todos os $E$ especialistas de cada camada são avaliados pelo critério `DO-ACP` (a escolha da métrica de seleção é o fator dominante e gera uma variação de **5.7 p.p.** na acurácia média no `Qwen3-30B-A3B`, enquanto o método de agrupamento altera o resultado em apenas ~1 p.p.).
- **Seleção pura sem fusão ($K = k$)**: nas três arquiteturas, a seleção direta de exatamente $k$ especialistas, descartando integralmente as demais $E - k$ sub-redes, supera a média de pesos por agrupamento (`MC-SMoE`, `HC-SMoE`), atingindo no `Qwen3-30B-A3B` antes da destilação **43.41%** de acurácia média contra **36.31%** das métricas `MC-SMoE` e **37.52%** de `HC-SMoE`.
- **Concatenação em blocos de matrizes**: os pesos dos $k$ especialistas selecionados são concatenados ao longo do eixo intermediário em um bloco SwiGLU denso padrão de largura $d_{\text{dense}}$ (6144 = 3.0d para `Qwen3-30B-A3B`, 11520 = 4.0d para `GPT-OSS-20B`, 8448 ≈ 4.1d para `DeepSeek-V2-Lite`):
   
$W_{\text{gate}}^{\text{dense}} = \begin{bmatrix} W_{\text{gate}}^{(e_1)} \\ \vdots \\ W_{\text{gate}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{(k d_{\text{expert}}) \times d}, \quad W_{\text{up}}^{\text{dense}} = \begin{bmatrix} W_{\text{up}}^{(e_1)} \\ \vdots \\ W_{\text{up}}^{(e_k)} \end{bmatrix}, \quad W_{\text{down}}^{\text{dense}} = \begin{bmatrix} \gamma_1 W_{\text{down}}^{(e_1)}, \dots, \gamma_k W_{\text{down}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{d \times (k d_{\text{expert}})}$- **Escalonamento da projeção de saída**: as matrizes $W_{\text{down}}^{(e_j)}$ são multiplicadas pelos coeficientes $\gamma_j$ (uniformes ou proporcionais à escala média da porta no professor) para preservar a amplitude das ativações de saída.
- **Destilação direta por KL**: o ajuste fino do estudante denso obtido (~3B parâmetros) a partir do professor MoE com um orçamento de ~4 bilhões de tokens supera a poda estrutural densa `Dense-to-Dense` (`Minitron`, `Qwen3-32B → 3.4B`) em **+6.3 p.p.** de acurácia média com aceleração de **1.6x** no tempo de treinamento e proporciona ganhos de +13.3 p.p. (`Qwen3`), +12.1 p.p. (`DeepSeek-V2-Lite`) e +3.7 p.p. (`GPT-OSS-20B`) em relação ao treinamento do estudante a partir de inicialização aleatória. Caso seja necessário extrair um núcleo denso compartilhado dentro do próprio modelo MoE sem abrir mão do roteamento, o método `$D^2$-MoE` (`arXiv:2502.17298`) constrói uma base comum $W_{\text{base}}$ por fusão ponderada pela matriz de Fisher com poda estrutural semidinâmica e comprime os resíduos individuais dos especialistas $\Delta W_i = W_i - W_{\text{base}}$ via SVD truncada com correção pelas estatísticas das ativações de entrada, atingindo até 80% de compressão do `Mixtral-8x7B` (9.33B parâmetros, 17.3 GB de VRAM, 313.29 tokens/s), enquanto o método `Twin-Merging` comprime deltas exclusivos de tarefas por decomposição SVD até o posto r = 1.
   
A transformação inversa — **upcycling esparso (Dense → MoE)** — inicializa o MoE a partir de um checkpoint denso treinado replicando parte (geralmente metade, de preferência as camadas finais ou alternadas) das camadas FFN em $E$ cópias, transferindo as camadas de atenção, normalização e o estado do otimizador (o que acelera de forma consistente a convergência em modelos visuais). Em `T5-Base` e `T5-Large`, o upcycling com 32 especialistas e fator de capacidade C = 2 gera +1.5...+2.0 pontos no `SuperGLUE` com 46–55% do orçamento original de pré-treinamento, enquanto um MoE treinado do zero exige ≥120% do orçamento para igualar a qualidade. Na conversão de um modelo denso em um MoE de *granularidade fina* (`NVIDIA`, `arXiv:2410.07524`), em que $d_{\text{expert}} < d_{\text{ff,dense}}$, o FFN denso é fatiado ao longo do eixo intermediário em $G$ fragmentos, cada fragmento é replicado $E$ vezes e o roteador é inicializado pelo método de **grupos virtuais (`Virtual Group Initialization`)**, garantindo que exatamente uma cópia de cada fragmento entre no Top-$K$ no primeiro passo. Para acelerar a especialização dos clones, foram propostos em 2025–2026 a inicialização do roteador com representações contextuais (`TRSU`/`CRSU` no `Llama-2-7B`, COLING 2025, resultando em +2.1 p.p. sobre o upcycling base), a pré-otimização de vetores de roteamento em 1% dos dados a partir de checkpoints intermediários (`UpIT`), a extração de especialistas internos por padrões de ativações GLU sem treinamento (`ExpertWeaver`) e o escalonamento com preservação de estado até 120B parâmetros e 460 especialistas (`Drop-Upcycling + TQP`, `arXiv:2606.07404`), no qual os especialistas base são quantizados pelo algoritmo `TurboQuant` e os estados do otimizador são mantidos apenas para os 2.26B parâmetros de adaptadores de baixo posto, reduzindo em 45 vezes a memória do otimizador do caminho de especialistas.

### 3.3. Transferência heterogênea entre arquiteturas distintas sob incompatibilidade de dimensões

Quando o modelo doador $A$ e o modelo receptor $B$ pertencem a famílias arquiteturais distintas e diferem na largura das camadas ($d_{\text{in},A} \neq d_{\text{in},B}$, $d_{\text{out},A} \neq d_{\text{out},B}$) ou na profundidade ($L_A \neq L_B$), a cópia direta, o preenchimento com zeros ou a transferência ingênua por meio de matrizes pseudoinversas de Gram das ativações $(H_{\text{in},B}^\top H_{\text{in},B})^\dagger$ levam à instabilidade numérica e à explosão de norma devido ao mau condicionamento das covariâncias dos estados ocultos.

Uma solução geométrica rigorosa para o problema da transferência do incremento especialista $\tau_A = \theta_{\text{ft},A} - \theta_A \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{in},A}}$ é fornecida pelo método de **transporte ortogonal de Procrustes `THESEUS`** (Rinaldi et al., preprint `arXiv:2602.12952v3`, julho de 2026). Em $M$ tokens de calibração compartilhados (quando há diferença no comprimento da sequência $L_A \neq L_B$, aplica-se interpolação bilinear ao longo do eixo do comprimento), coletam-se as matrizes de ativações de entrada e saída $H_{\text{in},A} \in \mathbb{R}^{M \times d_{\text{in},A}}$, $H_{\text{in},B} \in \mathbb{R}^{M \times d_{\text{in},B}}$ e $H_{\text{out},A}, H_{\text{out},B}$. Os mapeamentos de alinhamento $T_{\text{in}} \in \mathbb{R}^{d_{\text{in},A} \times d_{\text{in},B}}$ e $T_{\text{out}} \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{out},B}}$ são obtidos a partir do problema de Procrustes $\min_{T} \|H_A T - H_B\|_F^2$ sob condição de semiortogonalidade via decomposição em valores singulares (SVD) fina das matrizes de covariância cruzada:

$C_{\text{in}} = H_{\text{in},A}^\top H_{\text{in},B} = U_{\text{in}} \Sigma_{\text{in}} V_{\text{in}}^\top \implies T_{\text{in}} = U_{\text{in}} V_{\text{in}}^\top, \qquad C_{\text{out}} = H_{\text{out},A}^\top H_{\text{out},B} = U_{\text{out}} \Sigma_{\text{out}} V_{\text{out}}^\top \implies T_{\text{out}} = U_{\text{out}} V_{\text{out}}^\top$A equiparação das formas bilineares do deslocamento funcional das ativações $\min_{\tau_B} \|H_{\text{in},A} \tau_A^\top H_{\text{out},A}^\top - H_{\text{in},B} \tau_B^\top H_{\text{out},B}^\top\|_F^2$, ao substituir $H_B \approx H_A T$, leva à anulação do operador residual $E := \tau_A^\top - T_{\text{in}} \tau_B^\top T_{\text{out}}^\top = 0$, de onde decorre a regra fechada de transporte para o espaço de parâmetros do modelo $B$ de dimensão $d_{\text{out},B} \times d_{\text{in},B}$:

$\tau_B = T_{\text{out}}^\top \, \tau_A \, T_{\text{in}}, \qquad \theta_B^{\text{new}} = \theta_B + \alpha \tau_B$Na definição equivalente dos projetores transpostos $\widetilde{T} = T^\top = V U^\top$ (a partir da covariância cruzada $H_B^\top H_A$), a fórmula assume a forma $\tau_B = \widetilde{T}_{\text{out}} \tau_A \widetilde{T}_{\text{in}}^\top$. Na transferência de um modelo estreito para um modelo largo ($d_A \le d_B$), as matrizes $T_{\text{in}}$ e $T_{\text{out}}$ possuem linhas ortonormais ($T T^\top = I_{d_A}$), graças ao que a norma de Frobenius da atualização é preservada exatamente ($\|\tau_B\|_F = \|\tau_A\|_F$), ao passo que na transferência de um modelo largo para um modelo estreito ($d_A > d_B$, $T^\top T = I_{d_B}$) a atualização é projetada de forma contrativa sobre o subespaço comum ($\|\tau_B\|_F \le \|\tau_A\|_F$) sem risco de explosão de gradientes ou normas (verificado nas transferências `ViT-B/16 → ViT-B/16+`, `ViT-B/16 → ViT-L/14` com correspondência de camadas e `T5-3B → T5-Large`).

Como a covariância cruzada linear não captura dependências não lineares entre neurônios de famílias heterogêneas, o método **`BDC-Merge`** (2026) constrói sobre as ativações de calibração matrizes de distância euclidiana centradas $(B_Z)_{ab} = (D_Z)_{ab} - \bar{D}_{a\cdot} - \bar{D}_{\cdot b} + \bar{D}_{\cdot\cdot}$ e estima a correlação de distância browniana $\operatorname{BDCorr}(Z_1, Z_2) = \frac{\operatorname{tr}(B_{Z_1} B_{Z_2})}{\sqrt{\operatorname{tr}(B_{Z_1}^2)\operatorname{tr}(B_{Z_2}^2)}} \in [0, 1]$ simultaneamente no nível de canais individuais ($Q_{\text{in}}^{\ell m}, Q_{\text{out}}^{\ell m}$) e no nível de camadas inteiras ($P[\ell, m]$). Isso permite fundir sem treinamento modelos com diferentes números e larguras de camadas segundo a fórmula $W_{A,\text{fused}}^\ell = W_A^\ell + \alpha M_\ell \odot \left(\sum_{m=1}^M P[\ell, m] Q_{\text{out}}^{\ell m} W_B^m (Q_{\text{in}}^{\ell m})^\top - W_A^\ell\right)$. Paralelamente, o método **`Transport and Merge`** (Cui et al., `arXiv:2602.05495`, fevereiro de 2026) calcula correspondências entre camadas e entre neurônios por meio de transporte ótimo sobre as ativações, com ajuste fino opcional dos pesos base mantendo congelados os resíduos transferidos. Em arquiteturas industriais de recomendação com grandes tabelas de embeddings, o framework `CrossAdapt` (`arXiv:2602.01775`) combina projeção ortogonal na expansão de dimensionalidade ($d_S > d_T$) com treinamento em duas fases (primeiro congelando os embeddings transferidos para estabilizar as redes de interação e, em seguida, aplicando codestilação assimétrica online), enquanto dentro de um mesmo modelo o `HyperMoE` (`arXiv:2402.12656`) transfere conhecimento de especialistas não ativados por meio de uma hiper-rede compartilhada $h_\phi(z)$ que gera um adaptador bottleneck compacto ($b \ll d$) do especialista condicional.

Para intervenção direta entre arquiteturas nos estados ocultos durante a inferência (estudo em uma matriz de 5 professores `Llama-3-70B`, `Llama-3-8B`, `Mistral-7B`, `Gemma-2-9B`, `Granite-8B-Code` e 4 estudantes `Llama-3.2-1B`, `Qwen2.5-1.5B`, `Gemma-2-2B`, `Phi-3-Mini`, EMNLP 2026), aplica-se uma projeção ridge afim $\min_W \|H_S - H_T W\|_F^2 + \lambda \|W\|_F^2$ ($\lambda = 0.1$) sobre ativações normalizadas em $L_2$ com restauração da norma do fluxo residual do estudante $h_{\text{final}} = (1 - \alpha) h_S + \alpha (\hat{h}_S \cdot \|h_S\|_2)$, corrigindo de 14.0% a 50.0% dos erros no `TruthfulQA` ($R^2 \approx 0.50$) e de 8.5% a 43.3% no `GSM8K` ($R^2 \approx 0.40$). Ablações de controle nesse trabalho revelaram três propriedades geométricas rígidas dos espaços latentes: substituir a regularização $L_2$ por $L_1$-Lasso esparso derruba o $R^2$ para 0.014 (as características estão distribuídas por todo o vetor), uma rotação de Procrustes pura sem escalonamento e sem vetor de deslocamento $b$ para ativações brutas resulta em $R^2$ negativo (-0.557 e -1.290), e a transferência da matriz de projeção entre os domínios verbal e matemático fracassa completamente ($R^2$ médio $= -3.83$ e $-1.73$), indicando ortogonalidade mútua dos subespaços de domínio.

### 3.4. Alinhamento de funções de ativação e auditoria de portabilidade condicional de parâmetros

Na transferência de um especialista entre modelos com não linearidades distintas — por exemplo, entre o bloco clássico de duas matrizes $\operatorname{FFN}_{\text{GELU}}(x) = \operatorname{GELU}(x W_1^\top) W_2^\top$ e o bloco moderno SwiGLU com porta de três matrizes $\operatorname{FFN}_{\text{SwiGLU}}(x) = (\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)) W_{\text{down}}^\top$ — surge uma incompatibilidade estrutural de ramificação bilinear. Conforme destacado explicitamente na análise de revisão de transformações arquiteturais (`arXiv:2608.30505`), a redução geral sem treinamento de um SwiGLU bilinear de três matrizes para uma FFN de duas matrizes sem porta e sem perda de posto permanece um problema científico em aberto. Contudo, para o par de blocos sem porta `GELU ↔ SiLU` (ou na inicialização do ramo da porta), aplica-se uma relação algébrica exata por meio da aproximação sigmoide `QuickGELU` ($\operatorname{GELU}(z) \approx z \sigma(1.702 z)$): como $\operatorname{SiLU}(u) = u \sigma(u)$, vale a identidade $z \sigma(\kappa z) \equiv \frac{1}{\kappa} \operatorname{SiLU}(\kappa z)$ para $\kappa = 1.702$ (a minimização numérica do erro quadrático médio em entrada gaussiana padrão $\mathcal{N}(0, 1)$ fornece o ótimo $\kappa^* \approx 1.7123$ com RMSE em torno de 0.0069), o que permite recalcular os pesos por escalonamento $W'_1 = \kappa W_1$, $W'_2 = \frac{1}{\kappa} W_2$. Já na conversão de ativações suaves `SiLU`/`GELU` para `ReLU` ou `Squared ReLU` lineares por partes visando o salto por hardware de colunas nulas (`ReluLLaMA`, `ProSparse`), a substituição direta da função exige pré-treinamento contínuo em centenas de bilhões de tokens; por isso, na transferência pós-treinamento, são preferíveis a centralização estatística da moda das ativações `SCAP` (que atinge 48.5% de esparsidade de FFN no `Mistral-7B` com desvio de acurácia de -1.5% sem treinamento), a seleção proxy quantizada de canais em duas etapas `Prox` (`arXiv:2607.27591`) ou o encapsulamento de especialistas heterogêneos em adaptadores de projeção de baixo posto (`HMMoE`, `CoMoL`). Dentro das próprias camadas MoE, a modulação adaptativa da inclinação da porta pela confiança do roteador ($\kappa\text{-SwiGLU}$, `arXiv:2606.00761`) eleva adicionalmente a qualidade do pré-treinamento em +0.6...+1.0 ponto.

Um limite crítico de aplicabilidade de todos os métodos de transferência heterogênea foi delineado pela auditoria teórico-informacional de **portabilidade de parâmetros condicionada ao portador (`Carrier-Conditional Portability`)**, conduzida por Niu et al. (`arXiv:2612.06865`, dezembro de 2026) em seis rotas de transferência com particionamento da informação disponível nos níveis `P0` (apenas parâmetros estáticos do doador), `P1` (+ ativações pareadas), `P2` (+ comportamento do professor) e `P3` (+ exemplos-alvo). Os autores mostraram que um ganho positivo do pipeline completo ($\Delta_{\text{route}}^r > 0$) por si só não comprova a transferência de conhecimento a partir dos parâmetros do doador ($\Delta_{\text{src}}^r > 0$): na auditoria de quatro tarefas `Qwen → Llama` (`HeteroFusion`), a rota completa melhorou a linha de base em **+12.86 macro-F1**, porém a substituição do doador correto por um adaptador válido da mesma família e do mesmo posto treinado em *outra tarefa* produziu uma diferença de apenas **+0.19 macro-F1** (IC 95% de -1.67 a +2.05), enquanto na transferência estática `P0` (`TransFusion` em 1873 imagens de `DTD` livres de vazamento) a diferença entre o doador correto `DTD` e o doador alheio `EuroSAT` foi de **-0.05%** (IC 95% de -0.96 a +0.85). Uma dependência estatisticamente significativa da fonte correta surge apenas na presença de ativações pareadas (`P1`) ou saídas do professor (`P2`), sendo que, se dentre $n$ pares de exemplos de calibração apenas $m$ forem verdadeiramente pareados, a operação de centralização atenua a esperança matemática da covariância cruzada pelo fator $\alpha = \frac{m - 1}{n - 1}$ (e não $m/n$), permitindo recuperar os subespaços principais somente quando a lacuna singular atenuada excede o erro de estimação. Assim, o padrão obrigatório de validação de qualquer transferência de especialistas entre arquiteturas é o teste de controle com troca de doador por tarefa incorreta pareada (*matched wrong-task donor swap*) sob rota fixa.
## Capítulo 4. Sincronização de pesos e frequências de ativação de especialistas

### 4.1. Simetrias de permutação do SwiGLU, transporte ótimo de Sinkhorn e supressão de conflitos paramétricos

Na fusão de especialistas dentro de uma camada MoE ou na integração de um especialista transferido com um módulo residente, a média linear direta das matrizes $\bar{\theta} = \sum_i \omega_i \theta_i$ esbarra em uma barreira energética da paisagem de perda causada pela **simetria de permutação dos neurônios intermediários**: a permutação dos canais ocultos de dimensão $d_{\text{ff}}$ gera uma rede funcionalmente idêntica em outro ponto do espaço de pesos. Para controlar a convergência ou o colapso das representações dos especialistas durante o treinamento e a compressão, utiliza-se o alinhamento centrado de núcleos (`Centered Kernel Alignment`, `CKA`): $\operatorname{CKA}(K, L) = \frac{\operatorname{tr}(K H L H)}{\sqrt{\operatorname{tr}(K H K H)\operatorname{tr}(L H L H)}}$ com matriz de centralização $H_n = I_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$ (no `SimSMoE`, a minimização da similaridade CKA entre especialistas com uma cabeça de projeção de dimensão $\sim N$ previne o colapso de representações na fase de treinamento).

Em um especialista SwiGLU de três matrizes, a multiplicação elemento a elemento $\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)$ impõe uma restrição estrutural rígida ao grupo de simetrias: a transformação por uma matriz de permutação $P \in \Pi_{d_{\text{ff}}}$ ($P^\top P = P P^\top = I_{d_{\text{ff}}}$) mantém a saída do especialista inalterada para todo $x \in \mathbb{R}^d$ se, e somente se, as linhas das matrizes $W_{\text{gate}}$ e $W_{\text{up}}$ forem permutadas **pela mesma matriz $P$**, e as colunas da matriz $W_{\text{down}}$ pela matriz transposta $P^\top$:

$\widetilde{W}_{\text{gate}}^{(B)} = P W_{\text{gate}}^{(B)}, \qquad \widetilde{W}_{\text{up}}^{(B)} = P W_{\text{up}}^{(B)}, \qquad \widetilde{W}_{\text{down}}^{(B)} = W_{\text{down}}^{(B)} P^\top \implies E_{\widetilde{B}}(x) \equiv E_B(x)$ A sincronização dos neurônios do especialista $B$ em relação ao centroide dominante $A$ (mecanismo `Git Re-Basin`, adaptado para MoE em `MC-SMoE`, `HC-SMoE` e estendido em `REAM`, pré-publicação `arXiv:2604.04356`) reduz-se a um problema de atribuição linear (LAP) que maximiza o traço da soma dos produtos escalares de pesos e ativações pelo algoritmo húngaro:

$P^\star = \arg\max_{P \in \Pi_{d_{\text{ff}}}} \operatorname{tr}\!\Big( P^\top \big[ W_{\text{gate}}^{(A)} W_{\text{gate}}^{(B)\top} + W_{\text{up}}^{(A)} W_{\text{up}}^{(B)\top} + W_{\text{down}}^{(A)\top} W_{\text{down}}^{(B)} + \lambda_{\text{act}} C_{\text{act}}(A, B) \big] \Big)$ No algoritmo `REAM`, o agrupamento de especialistas antes do alinhamento baseia-se na soma da similaridade dos perfis de logits do roteador com a similaridade das saídas ponderadas dos especialistas $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$, e a combinação das matrizes de custo de ativação ($C_{\text{act}}$) e de peso ($C_{\text{weight}}$) na busca pela permutação regulariza a correspondência de canais raramente ativados. Quando a correspondência biunívoca dos canais é quebrada pela deriva de características, a permutação rígida é relaxada para um plano suave de **transporte ótimo de Sinkhorn-Knopp** (`Sinkhorn Re-Basin`, `OTFusion`, `Transformer Fusion with OT`): a normalização iterativa de linhas e colunas do núcleo de Gibbs $\exp(-C / \lambda_{\text{sinkhorn}})$ constrói um mapa de transporte duplamente estocástico $T$, que converge para uma permutação exata quando $\lambda_{\text{sinkhorn}} \to 0$. Na fusão de blocos Transformer completos, os mapas de transporte são alinhados nas conexões residuais por uma combinação linear $T_{\text{out}}^{(l)} = (1 - \operatorname{diag}(\gamma^{(l)})) T_{\text{incoming}} + T_{\text{residual}}^{(l)} \operatorname{diag}(\gamma^{(l)})$, em que os pesos dos ramos $\gamma_i^{(l)}$ são estimados pelas normas $L_1$ das ativações do modelo âncora.

Mesmo após o alinhamento por permutação, a média direta dos pesos sofre com conflitos de parâmetros com direções opostas, para cuja eliminação foram desenvolvidos quatro métodos especializados em 2025–2026. Em primeiro lugar, o algoritmo `PuzzleMoE` (`arXiv:2511.04805`) modela os pesos dos especialistas por distribuições gaussianas centradas $w_i \sim \mathcal{N}(0, \sigma_i^2)$ (em que a probabilidade de proximidade relativa de um par de elementos é expressa analiticamente por $\frac{2}{\pi}\arctan(\frac{1+\tau_{\text{sim}}}{1-\tau_{\text{sim}}}) - \frac{2}{\pi}\arctan(\frac{1-\tau_{\text{sim}}}{1+\tau_{\text{sim}}})$) e constrói uma máscara de fusão elemento a elemento com base na proximidade de sinais/amplitudes e na importância das ativações: a 50% de esparsidade, isso mantém a acurácia média do `Mixtral-8x7B` em **72.6%** contra **63.8%** do `HC-SMoE`, e no `DeepSeek-MoE-16B` preserva a perplexidade no `WikiText` igual a **6.88** contra **89.94** do `HC-SMoE` e **13.71** da fusão em subespaço `Sub-MoE`. Em segundo lugar, a fusão orientada à curvatura `CAMEx` (`arXiv:2502.18821`) e o método da solução de barganha de Nash `NAMEx` (ICLR 2026) alinham as atualizações dos especialistas com a geometria do gradiente natural e resolvem conflitos de domínios como um jogo cooperativo de barganha com momento complexo intercamadas. Em terceiro lugar, na fase de treinamento, a média móvel exponencial `EMA`, aplicada exclusivamente aos especialistas Top-$k$ ativos no momento (`PPEM`/`KDEM`, NeurIPS 2025), aproxima antecipadamente as sub-redes que operam em conjunto no espaço de parâmetros sem perda de diversidade de todo o conjunto. Em quarto lugar, a **fusão sequencial camada a camada (`Sequential Merging` em `REAM`)** recalcula as passagens diretas de ativações do modelo após a compressão de cada camada $\ell$ subsequente, eliminando o efeito de obsolescência das estatísticas para a camada $\ell + 1$: a desativação desse recálculo no `Qwen3-Coder-Next` reduz a pontuação generativa média imediatamente de 72.9 para 69.0 (-3.9 p.p.).

### 4.2. Sincronização das frequências de ativação e regra da escala treinada (Trained Scale Rule)

O alinhamento das matrizes de pesos deve ser complementado pela sincronização das **frequências de ativação e da escala de amplitude das portas (gates)**, cuja violação leva à degradação mesmo de sub-redes alinhadas sem erros. Na fusão paramétrica de um cluster $G_j$, os pesos dos especialistas são agregados proporcionalmente às suas frequências empíricas de ativação $f_i$ no conjunto de calibração ($\hat{\theta}_j = \sum_{i \in G_j} f_i \tilde{\theta}_i / \sum_{i \in G_j} f_i$ em `M-SMoE` e `PRIME`) ou à similaridade exponencial com o centroide (`C-Prune`). Na otimização inteira do `PRIME`, a ponderação da matriz de distâncias pelas frequências $f_i$ atua como um estabilizador estrutural: especialistas de alta frequência recebem uma penalidade elevada pelo deslocamento e são automaticamente designados como centroides âncora, ao passo que a substituição de $f_i$ por pesos unitários na compressão para K = 96 derruba a acurácia em MCQA de 70.46% para 66.77% e em geração de código de 82.49% para 79.98%.

O mecanismo central de sincronização de amplitudes entre o ramo de especialistas e a conexão residual $o = h + \sum_{i \in S} g_i y_i$ é a **regra da escala treinada (`Trained Scale Rule`)**, fundamentada independentemente em dois trabalhos de novembro de 2026 (`arXiv:2611.05804` e `arXiv:2610.41366`). A escala ótima das portas dos especialistas sobreviventes $j \in S$ após a remoção do subconjunto $D_{\text{off}}$ deve corresponder exatamente à regra de normalização vigente durante o pré-treinamento do modelo. Nos modelos *não normalizados* (`OLMoE`, `DeepSeek-V2-Lite`), treinados com probabilidades brutas $g_i = p_i$ e soma do ramo $m_T = \sum_{i \in T} p_i < 1$, é necessário manter a escala não normalizada `Keep` ($g_j^{\text{keep}} = p_j$): a tentativa de renormalizar os pesos dos especialistas sobreviventes para um (`Renorm`, $g_j \leftarrow \frac{g_j}{m_T - m_D}$ ou $\frac{p_j}{1 - P_{\text{pruned}}}$) multiplica o ramo de especialistas por um fator de ganho artificial $A_\gamma > 1$, destruindo o equilíbrio com o vetor $h$. No `DeepSeek-V2-Lite`, com 50% de desativação, a preservação da escala (congelamento de $\beta$) resulta em uma perplexidade de **17.21**, enquanto a renormalização ($\gamma$) provoca uma explosão da perplexidade para **258 621.64**; no rerroteamento, `Keep` supera `Renorm` em **+4.67 p.p.** com 50% e em **+8.47 p.p.** com 75% de poda (e no `OLMoE`, ao estreitar a largura ativa do k = 8 treinado para k = 2, a preservação da regra de treinamento produz PPL 55.66 e MMLU 36.3% contra PPL **105 420** e MMLU 25.7% na renormalização). De forma espelhada, nos modelos *normalizados* (`Qwen3`, `Granite`, `Moonlight` sigmoide com $c = 2.446$), treinados com soma fixa dos pesos do conjunto ativo, a recusa em renormalizar sobre o novo conjunto sobrevivente $S$ ($g_j^{\text{renorm}} = c \frac{p_j}{\sum_{e \in S} p_e}$) enfraquece artificialmente o ramo FFN e reduz a acurácia em 1.60–2.08 p.p. Já na redução dinâmica do número de FFNs computadas do $k$ treinado para $k_1 < k$ em modelos normalizados de granulação fina (`arXiv:2609.04575`), a escala treinada exata é preservada dividindo as probabilidades dos $k_1$ especialistas computados pela soma das top-$k_2$ ($k_2 = k$) probabilidades do roteador, disponíveis sem executar as FFNs descartadas.

Dois circuitos adicionais de sincronização de frequências operam em sistemas heterogêneos em largura e distribuídos por dispositivos. Na arquitetura heterogênea `HMoE` (`arXiv:2408.10681`), na qual especialistas de uma mesma camada possuem diferentes dimensões ocultas $h_{\text{ffn},i}$, a perda de balanceamento padrão não impede o desvio das frequências em direção aos especialistas maiores, que detêm maior capacidade. A adição de uma penalidade pelo tamanho dos parâmetros (`Parameter Penalty Loss`), que pondera a frequência de ativação do especialista por sua dimensão média $M_i$, sincroniza a frequência de chamadas com o custo computacional: especialistas pequenos (largura 2304) passam a atender palavras funcionais de alta frequência, os médios (3328–3840) atendem o léxico temático, e os grandes (5376) lidam com morfemas complexos e tarefas difíceis (elevando a fração de parâmetros ativos de 20.23% no `ARC-Easy` para 21.09% no `ARC-Challenge`). No nível sistêmico da inferência sob restrições de memória, os estudos `MatMoE` (`arXiv:2611.01704`), `Fate` (`arXiv:2502.12224`) e `MoE-SpAc` (`arXiv:2603.09983`) levam em conta a não estacionariedade das frequências dos especialistas ao longo do tempo: a comutação aninhada da largura de bits de quantização do `MatMoE` proporciona +4.0...18.3% de acurácia sobre a alocação offline estática de bits, a pré-busca intercamadas do `Fate` prevê os especialistas necessários com 97.15% de acurácia (taxa de acertos de cache de 99.08%, aceleração de até 4.1×), o sensor especulativo de deslocamento de frequências $\Delta_{i,t} = f_{i,t} - f_{i,t-1}$ no `MoE-SpAc` acelera a inferência em média 4.04 vezes, e na inferência distribuída sem fio «um especialista por dispositivo» (`AirMoE`, `arXiv:2608.22932`), a sincronização offline das médias e variâncias por camada das saídas dos especialistas ($\mathbb{E}[s_m] = 0$, variância unitária) permite somar os sinais dos especialistas diretamente no meio sem fio sob sincronização de símbolos `timing advance`.
## Capítulo 5. Ajuste, cirurgia e calibração de roteadores

### 5.1. Inicialização semântica sem treinamento e cirurgia algébrica de roteadores

Ao montar um novo modelo MoE a partir de checkpoints densos ou ao modificar a composição de especialistas, o ajuste da matriz do roteador $W_r \in \mathbb{R}^{N \times d}$ determina se os tokens serão encaminhados às respectivas sub-redes especializadas. De acordo com a documentação do `MergeKit` e a análise da implementação em `mergekit/moe/router.py` (`get_gate_params`), na montagem sem treinamento de `FrankenMoE` aplicam-se três modos de inicialização de gates:

- **Inicialização semântica camada por camada a partir de estados ocultos (`gate_mode: "hidden"`, modo padrão)**: os prompts de demonstração positivos (`positive_prompts`) e opcionais negativos (`negative_prompts`) de cada especialista, com o prefixo `bos_token`, são passados pelo modelo base (há suporte às flags `--load-in-8bit` e `--load-in-4bit`), as representações por camada são extraídas de `output.hidden_states[:-1]` e calculadas pela média ao longo do comprimento da sequência (`hidden_avg`). Para aguçar a seletividade, o vetor de prompts negativos é subtraído camada por camada do vetor de prompts positivos, após o que o centroide é normalizado pela norma $L_2$: $w_{r,l,i} = (\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}) / \|\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}\|_2$, e o procedimento `warn_degenerate_gates` verifica o número de condição da matriz de cada camada via `torch.linalg.cond`, emitindo um alerta sobre degeneração do roteamento quando o valor for superior a **5**.
- **Inicialização por embeddings (`gate_mode: "cheap_embed"`)**: calcula a média e aplica normalização $L_2$ apenas aos vetores da camada de entrada de embeddings de tokens, replicando uma matriz de roteador idêntica para todas as camadas do transformer; não requer passagem direta (*forward pass*) do modelo nem GPU, mas tem desempenho inferior ao modo `"hidden"` devido à rotação da base de representações com a profundidade.
- **Inicialização estocástica (`gate_mode: "random"`)**: preenche $W_r$ com ruído gaussiano `torch.randn` (ou uniformemente em $[-\sqrt{1/d}, +\sqrt{1/d}]$) para treinamento subsequente baseado em gradiente durante o upcycling esparso.

Na **cirurgia de um roteador treinado** após a compressão do pool de $N$ para $K$ especialistas, as operações sobre as linhas de $W_r$ diferem entre remoção e fusão (*merging*). Na poda pura (*pruning*), as linhas dos especialistas removidos $i \in P$ são recortadas da matriz $W_r$ (observando a regra de escala descrita no capítulo 4.2). Contudo, na fusão de clusters $G_1, \dots, G_K$, a massa probabilística do especialista fundido $j$ deve ser igual à soma das probabilidades de todos os especialistas nele incorporados $q_j(h) = \sum_{i \in G_j} p_i^{\text{surv}}(h)$, o que no espaço dos logits corresponde à função não linear $\tilde{l}_j(h) = \log \sum_{i \in G_j} \exp(w_i^\top h)$ e não é reproduzida pela simples média das linhas do roteador. No algoritmo `PRIME`, a matriz linear comprimida do roteador $W'_r \in \mathbb{R}^{K \times d}$ é reconstruída offline em forma fechada via regressão ridge sobre estados ocultos de calibração $H \in \mathbb{R}^{T \times d}$ e logits de grupo alvo $\tilde{Z} \in \mathbb{R}^{T \times K}$ sem retropropagação de erro, preservando o formato padrão de matrizes de roteador nos checkpoints da Hugging Face:

$W'_r = \arg\min_{W \in \mathbb{R}^{K \times d}} \|H W^\top - \tilde{Z}\|_F^2 + \lambda_r \|W\|_F^2 = \tilde{Z}^\top H \left(H^\top H + \lambda_r I_d\right)^{-1}$Um problema análogo de não linearidade surge na fusão de múltiplos modelos MoE ajustados (`Weight Averaging`, `TIES`, `DARE`, `WUDI`, `Fisher`, `RegMean`), em que a interpolação linear das matrizes de roteadores $W_1, \dots, W_D$ destrói a lógica de seleção de especialistas (*routing breakdown*). O método de **calibração hessiana do roteador (`HARC`, pré-publicação `arXiv:2606.03391`)** minimiza a soma das divergências KL esperadas $\sum_{i=1}^D \mathbb{E}_{x \sim \mathcal{D}_i}[\operatorname{KL}(r_i(x) \parallel r_m(x; W_m))]$, aproximando-a por uma forma quadrática de Taylor com a matriz de informação de Fisher empírica $\Sigma_i = \mathbb{E}_{x \sim \mathcal{D}_i}[H_i \otimes (x x^\top)]$ e regularização diagonal para deficiência de posto $\Sigma_{\text{reg},i} = \alpha \Sigma_i + (1 - \alpha)\operatorname{diag}(\Sigma_i)$. Usando a identidade do produto de Kronecker $(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(B X A^\top)$, o `HARC` resolve o sistema linear $\left(\sum_{i=1}^D \Sigma_{\text{reg},i}\right) w_m = \sum_{i=1}^D \Sigma_{\text{reg},i} w_i$ pelo método dos gradientes conjugados (CG) sem materializar a matriz de dimensão $Kd \times Kd$, reduzindo a complexidade de memória de $\mathcal{O}(K^2 d^2)$ para linear $\mathcal{O}(Kd)$ e elevando consistentemente a acurácia de todos os seis métodos de fusão em modelos `OLMoE` de matemática e código.

### 5.2. Balanceamento dinâmico sem perdas auxiliares: controladores PID, micro-viéses e trajetórias de RL

No treinamento, upcycling e ajuste fino de arquiteturas MoE, a perda auxiliar clássica de balanceamento $\mathcal{L}_{\text{bal}} = \alpha N_r \sum_{i=1}^{N_r} f_i P_i$ (complementada pelo estabilizador de magnitude de logits `router z-loss` com peso $3.5 \times 10^{-6}$) gera um conflito irreconciliável de gradientes com a tarefa principal de modelagem de linguagem. A estratégia de **balanceamento de carga sem perda auxiliar (`Auxiliary-Loss-Free Load Balancing`, ALF-LB)**, introduzida por Wang et al. (`arXiv:2408.15664`) e adotada como padrão em `DeepSeek-V3/V4`, `GLM-5`, `MiniMax-M2`, `Kimi K`, `Ling` e `Trinity`, retira o controle de frequências do grafo de gradientes e o move para um vetor não treinável de viéses em buffer `e_score_correction_bias` $\mathbf{b} \in \mathbb{R}^{N_r}$, somado às pontuações de afinidade apenas dentro do operador $\operatorname{TopK}(s_i + b_i)$.

Sob a perspectiva da teoria de controle automático, a regra básica de sinal do `DeepSeek-V3` ($\mathbf{b}^{(t+1)} = \mathbf{b}^{(t)} + \eta \operatorname{sign}(\mathbf{e}^{(t)})$, $\eta = 0.001$, onde o erro normalizado de carga é $e_i^{(t)} = \frac{\bar{n}^{(t)} - n_i^{(t)}}{\bar{n}^{(t)}}$) constitui um controlador integral puro com passo fixo: ele não distingue a magnitude do erro, reage lentamente a picos iniciais e tende ao sobre-sinal (*overshoot*) próximo ao equilíbrio. Em um modelo de 18.9B parâmetros com 768 especialistas (120 bilhões de tokens) e esparsidade Top-3 de 768, o pico de sobrecarga `MaxVio` no método de sinal atinge **211.19** (em Top-5 — 115.82; em Top-10 — 69.07). A abordagem PID unificada **`ID Balancing`** (`arXiv:2609.39137`, outubro de 2026) substitui o passo de sinal por um termo integral proporcional à amplitude $K_i e_i^{(t)}$ e adiciona um termo derivativo com gate de deterioração $K_d g_i^{(t)} \Delta e_i^{(t)}$ (ativado apenas quando o desbalanceamento cresce, $e_i^{(t-1)} \Delta e_i^{(t)} > 0$), com centralização do viés médio em zero:

$\Delta e_i^{(t)} = e_i^{(t)} - e_i^{(t-1)}, \quad g_i^{(t)} = \mathbb{1}\!\left[e_i^{(t-1)} \Delta e_i^{(t)} > 0\right], \quad \tilde{b}_i^{(t+1)} = b_i^{(t)} + K_i e_i^{(t)} + K_d g_i^{(t)} \Delta e_i^{(t)}, \quad b_i^{(t+1)} = \tilde{b}_i^{(t+1)} - \frac{1}{N_r}\sum_{j=1}^{N_r} \tilde{b}_j^{(t+1)}$O `ID Balancing` reduz o pico de `MaxVio` em Top-3/768 em mais de 13 vezes — de 211.19 para **15.33** (e para a metade do controlador quantílico, de 31.11) — e, ao escalar o modelo de 18.9B para **69.9B** parâmetros, mantém o `MaxVio` praticamente estável (**8.36 → 7.79** contra um salto para 75.04 nos esquemas de base). No pré-treinamento em escala 120B (460 especialistas, `arXiv:2606.07404`), a estabilidade é ampliada por um controlador de três zonas com ganho quadrático fora da faixa alvo de carga (`MOE_EXPERT_CAP_HI` = 0.003–0.005) e por uma taxa de aprendizado do roteador desacelerada de 10 a 100 vezes em relação aos especialistas (`0.01` no pré-treinamento e `0.1` em SFT).

O segundo problema dinâmico do ALF-LB está localizado nas **camadas rasas do transformer** (`Findings of EMNLP 2026`): devido à alta homogeneidade das representações de entrada, as margens entre os logits do roteador nas camadas iniciais são estreitas, de modo que aplicar o viés $b^t$, calculado sobre as estatísticas do passo anterior $t - 1$, aos pesos já atualizados $W_t$ gera defasagem e causa quase **60% de divergência de rotas** em relação ao viés antecipatório $b^{t+1}$. O algoritmo de viés duplo **`DLB` (Dual-Bias Load Balancing)** decompõe o viés efetivo em $b_{\text{eff}}^{t,m} = b_g^t + \Delta b_m^t$, atualizando o viés global $b_g^t$ uma vez por passo de gradiente e o micro-resíduo $\Delta b_m^t$ online após cada micro-lote $m$ com pesos $W_t$ fixos, sem passagens adicionais pelo modelo. Já nas etapas de ajuste fino de um modelo pronto, empregam-se fixadores especializados de rotas: em SFT, a ancoragem suave dos logits do roteador ao modelo base (`RPB`, `arXiv:2609.08115`, desativada na fase de avaliação) evita a degradação da especialização e eleva a acurácia em `math20k` de 20.61% (ao reativar LBL) para **28.27%** e em `coding20k` de 33.95% para **39.59%**; no aprendizado por reforço (RL), os algoritmos de reprodução de rotas `R3` (aplicado no `GigaChat 4`) e `PR2` (`arXiv:2606.03391` / registro de MoE RL) gravam os especialistas selecionados durante a geração e os replicam obrigatoriamente no passo de atualização de política, eliminando a dessincronização numérica entre os motores de amostragem e treinamento.

### 5.3. Calibração pós-compressão do roteador e despacho sistêmico de paralelismo

Na literatura de 2026, debateu-se intensamente se, após a remoção ou fusão de especialistas, basta calibrar apenas os parâmetros do roteador. Por um lado, Hyun e Do (`arXiv:2603.02217`) mostraram que a sobreposição dos especialistas Top-8 antes e depois da compressão cai monotonicamente com a profundidade da rede e propuseram a destilação leve `Router KD` com especialistas congelados, observando sua maior utilidade em modelos de granularidade fina (`Qwen3-30B-A3B-Instruct`) em comparação com modelos de granularidade grossa (`Mixtral-8x7B-Instruct`). Por outro lado, uma decomposição rigorosa do resíduo de saída e um estudo em larga escala normalizado por recursos em 28 benchmarks e 12 configurações de compressão (EMNLP 2026) explicaram o limite fundamental do ajuste exclusivo do roteador. Se $S$ e $S'$ são os conjuntos ativos Top-$k$ das camadas original e comprimida, $T = S \cap S'$ é sua interseção, $D = S \setminus S'$ são os especialistas perdidos e $R = S' \setminus S$ são os especialistas substitutos, então o erro da camada se decompõe em dois termos:

$y_{\text{orig}}(x) - y_{\text{pruned}}^{\text{common}}(x) = \underbrace{\sum_{i \in T} \left(\tilde{g}_i^{o,S}(x) - \tilde{g}_i^{p,S'}(x)\right) E_i(x)}_{e_{\text{route}}^p \;\text{(deslocamento dos pesos de mistura)}} + \underbrace{\sum_{i \in D} \tilde{g}_i^{o,S}(x) E_i(x) - \sum_{j \in R} \tilde{g}_j^{p,S'}(x) E_j(x)}_{e_{\text{path}}^p \;\text{(distorção do caminho de especialistas)}}$O treinamento apenas do roteador (`Router-Only FT`, `Router-Only KD`, `DRLM`) reduz $e_{\text{route}}^p$ e desloca as fronteiras de seleção, mas, com as matrizes dos especialistas congeladas, não consegue compensar $e_{\text{path}}^p$; por isso, com orçamento de 1024 exemplos de `C4`, gera apenas **+0.13 p.p.** (`Router-Only FT`), **+0.08 p.p.** (`Router-Only KD`) e **-0.08 p.p.** (`DRLM`). No mesmo orçamento, o ajuste fino padrão de linguagem de todos os parâmetros sobreviventes sem professor (`Full FT`) recupera **+2.78 p.p.** em 0.213 GPU-horas efetivas e 93.7 GiB·h de memória (e em 3000 exemplos de `C4` durante 1 época — **+3.49 p.p.**, fechando **37.3%** das perdas de compressão, incluindo **+9.2 p.p.** em cadeias de raciocínio CoT e **+4.6 p.p.** em MCQA), superando a destilação online com professor `Full KD` (+1.77 p.p. com 177.2 GiB·h) e preservando o ranqueamento das estratégias ao trocar o domínio de calibração para `OpenR1-Math` (correlação de Spearman de 0.973).

Em sistemas de produção para treinamento e serving (`NVIDIA Megatron-Core v0.15`, `DeepSpeed-MoE`, `vLLM`), a operação do roteador integra-se a quatro mecanismos sistêmicos. Em primeiro lugar, ao utilizar um fator rígido de capacidade do especialista $\text{capacity} = \frac{\text{num\_tokens\_per\_rank} \times \text{topk} \times \text{capacity\_factor}}{\text{num\_experts}}$, o descarte de tokens excedentes é executado antes da troca interprocessadores pela política de menores probabilidades `--moe-token-drop-policy probs`; entretanto, para arquiteturas modernas de granularidade fina, tornou-se padrão o **despacho sem perdas (dropless MoE)** via backends `DeepEP` (comunicação entre nós com deduplicação de tokens) e `HybridEP` (dentro do domínio Multi-Node NVLink) com fusão de permutações `--moe-permute-fusion` e sobreposição dos cálculos do especialista compartilhado com a comunicação `All-to-All` (`--moe-shared-expert-overlap`). Em segundo lugar, a tecnologia de **dobramento de paralelismo (`MoE Parallel Folding`)** desacopla os grupos paralelos de atenção dos grupos de MoE: alto paralelismo tensorial (TP) e de contexto (CP) é aplicado à atenção de longo contexto, enquanto especialistas de granularidade fina (largura 640–768, onde a sobrecarga de TP não compensa) são executados com `TP = 1` no kernel agrupado `TEGroupedMLP` sob paralelismo de especialistas puro (EP), dobrando os grupos `CP` e `EP` em um único domínio NVLink e reduzindo o número mínimo de GPUs para a configuração `(CP=8, EP=8)` de 64 para 8 aceleradores. Na etapa de inferência no `vLLM` (v0.28.0), a redução física dos especialistas de `Qwen3-30B-A3B` de 128 para 96 em um único acelerador A800-80GB libera 13.50 GiB de memória de pesos (de 56.93 para 43.43 GiB), que o gerenciador PagedAttention transfere automaticamente para o KV-cache (expandindo-o de 121 968 para 268 400 tokens, 2.20×) e acelerando a geração ponta a ponta em **1.74 vez**.

## Apêndice A. Diagramas arquitetônico-analíticos e matrizes de tomada de decisão

Abaixo apresenta-se um diagrama multidomínio dos perfis de acurácia na poda do modelo superdisperso `gpt-oss-20B` (ilustrando a discrepância entre a perplexidade e a preservação de competências específicas), bem como uma matriz resumida de engenharia para seleção de mecanismos segundo as restrições-alvo.

A matriz resumida de decisões de engenharia abaixo relaciona cenários práticos de transformação de MoE aos mecanismos ótimos de seleção, sincronização e ajuste de roteadores.

| Cenário de engenharia e restrições | Mecanismo ótimo de seleção / transferência | Protocolo de sincronização de pesos e frequências | Ajuste / cirurgia do roteador | Efeito esperado e risco principal |
| --- | --- | --- | --- | --- |
| **Compressão universal de memória em 25–50% sem ajuste fino** (MoE de granularidade fina, tráfego misto) | Poda `MAN`/`MSAN` (task-agnostic) + orçamento de entropia por camada `SPARE` ou ILP `PRIME` | Observância da `Trained Scale Rule` (`Keep` para modelos `Raw`, `Renorm` para normalizados); ancoragem por frequência dos centroides $f_i$ | Recorte das linhas do roteador para os slots removidos; para clusters fundidos — reconstrução ridge `LogSumExp` (`PRIME`) | -23.7% de VRAM dos pesos, 2.20× de KV-cache, 1.74× de throughput no vLLM; risco: violar a regra de escala degrada a PPL em mais de 10 000 vezes. |
| **Compressão extrema em 60–75%** (código, matemática, raciocínio CoT) | Relaxação contínua `OptEP` + atualização de pesos camada por camada `EWU` ou `DPMA` | Recálculo sequencial de ativações camada por camada (`Sequential`); com 75% em 2/4 bits — retorno de 2 especialistas/camada + adaptador de posto 8 | Congelamento do roteador em `EWU` ou `Full FT` em 1024–3000 exemplos (`C4`) preservando a escala do gate | Retenção de 90.2–97.0% de acurácia em `MATH-500`; risco: sem adaptador, na poda de 75% surgem ciclos literais de CoT. |
| **Poda de modelo superdisperso** (treinado com $\lambda_{\text{aux}} \ge 0.1$ elevado, entropia >80%) | Realocação minimax de pontuações por domínio `MESA` em calibração multidomínio | Abandono da orientação pela perplexidade em `WikiText-2` (PPL não se correlaciona com a acurácia); preservação da normalização treinada | Remoção estática das linhas descartadas do roteador sem ajuste fino por gradiente | Proteção de todos os domínios (`GPQA` 65.48%, `GSM8K` 92.87%); risco: métricas globais derrubam ciências em ~18 p.p.. |
| **Montagem de um MoE unificado a partir de múltiplos modelos densos de domínio de mesma largura** | `MixtureKit BTX` (doadores próximos de uma mesma base) ou `BTS` (doadores distantes congelados) | Fusão de camadas de atenção e embeddings via `DARE` ou `TIES` em vez de média simples (+6.9–9.7% de acurácia) | Sem treinamento: `mergekit-moe` `hidden` (diferença $L_2$ de prompts, controle $\operatorname{cond}(W_r) \le 5$); na fusão de MoE — `HARC` CG | Consolidação de habilidades sem pré-treinamento completo; risco: prompts colineares ($\operatorname{cond} > 5$) levam à degeneração do gate. |
| **Conversão MoE → Modelo denso** (para edge/NPU sem roteamento dinâmico) | Seleção pura dos top-$k$ especialistas por `DO-ACP` ($\log\det$ da matriz de Gram) sem média de pesos | Concatenação em $d_{\text{dense}} = k \cdot d_{\text{expert}}$ + escalonamento das matrizes $W_{\text{down}}$ para a escala média de gate do professor | Remoção completa do roteador; destilação direta por KL a partir do professor MoE em ~4 bilhões de tokens | +6.3 p.p. de acurácia e treinamento 1.6× mais rápido que a poda densa `Minitron`. |
| **Transferência cross-arquitetural de especialista / vetor de tarefa** ($d_A \neq d_B$, $L_A \neq L_B$, ativações distintas) | Transporte semiortogonal de Procrustes `THESEUS` (para $\tau_A$) ou `BDC-Merge` / OT em dois níveis | SVD reduzida (*thin SVD*) da covariância cruzada de ativações pareadas (`P1`/`P2`, preservação de norma quando $d_A \le d_B$); escalonamento $\kappa \approx 1.702$ para GELU↔SiLU | Auditoria de troca por doador alheio (*wrong-task swap*); na implantação em MoE — gate zero `Gate-FP` + adaptação curta | Transferência correta entre larguras e profundidades; risco: a transferência estática `P0` sem ativações não carrega sinal do doador. |
| **Pré-treinamento / Upcycling de pool grande** (128–768 especialistas, proteção contra colapso e sobrecargas de EP) | Segmentação de fragmentos + `Virtual Group Init` (para Dense→MoE) ou `Expert Upcycling` baseado em gradiente | Pontuações sigmoides de afinidade + `router z-loss` ($3.5 \times 10^{-6}$) + `Parameter Penalty` para tamanhos distintos de especialistas | Buffer `e_score_correction_bias`: `ID Balancing` (PID com gate de deterioração) + micro-viés intrapasso `DLB` + `R3` em RL | Redução do pico de `MaxVio` de 211.19 para 15.33 sem interferência de gradiente no objetivo principal de linguagem. |
## Apêndice B. Tabelas Resumo de Benchmarks Verificados (2024–2026)

Todos os resultados numéricos nas tabelas abaixo são apresentados estritamente de acordo com os protocolos experimentais primários dos respectivos estudos.

### B.1. Poda Agressiva de Modelos de Granularidade Fina (`OptEP + EWU` e `PRIME`)

A primeira tabela apresenta os resultados de compressão de `Qwen3-30B-A3B` (128 especialistas por camada, Top-8; métricas do modelo completo: `MATH-500` = **96.40 ± 0.12%**, `LiveCodeBench v4–v5` = **60.57 ± 0.45%**) em três sementes de calibração (média ± erro padrão).

| Método de compressão | MATH-500: s = 32 (75% removidos) | MATH-500: s = 48 (62.5% removidos) | MATH-500: s = 64 (50% removidos) | LiveCodeBench: s = 48 (62.5% removidos) | LiveCodeBench: s = 64 (50% removidos) | LiveCodeBench: s = 96 (25% removidos) |
| --- | --- | --- | --- | --- | --- | --- |
| **Random (Aleatório)** | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| **Frequency (Frequência)** | 1.40 ± 0.12 | 19.27 ± 4.48 | 66.33 ± 7.80 | 0.00 ± 0.00 | 1.87 ± 0.43 | 61.44 ± 0.25 |
| **M-SMoE (Fusão com alinhamento)** | 1.33 ± 0.29 | 1.00 ± 0.31 | 1.07 ± 0.41 | 0.00 ± 0.00 | 0.00 ± 0.00 | 59.83 ± 0.90 |
| **EASY-EP (Ponderado por demonstrações)** | 31.73 ± 4.68 | 93.73 ± 0.13 | 94.60 ± 0.40 | 17.54 ± 1.92 | 54.73 ± 0.97 | 61.07 ± 0.69 |
| **REAP (Gate × Norma de ativação)** | 76.07 ± 3.21 | 91.93 ± 0.58 | 94.73 ± 0.24 | 38.43 ± 1.68 | 52.49 ± 0.76 | 59.83 ± 1.06 |
| **OptEP (uw, relaxação contínua)** | 88.40 ± 0.50 | 93.40 ± 0.20 | 94.67 ± 0.29 | 50.50 ± 1.63 | 56.22 ± 0.82 | 60.57 ± 1.19 |
| **OptEP (w, ponderado por raros)** | 83.47 ± 1.44 | 93.53 ± 0.55 | 95.47 ± 0.35 | 48.88 ± 0.37 | 54.60 ± 1.96 | **61.44 ± 1.43** |
| **OptEP (uw) + EWU (atualização de pesos)** | **90.20 ± 0.53** | 93.27 ± 0.58 | 95.33 ± 0.41 | 52.11 ± 1.86 | **57.71 ± 0.25** | 60.70 ± 0.33 |
| **OptEP (w) + EWU (atualização de pesos)** | 87.40 ± 2.10 | **94.40 ± 0.12** | **96.13 ± 0.07** | **53.48 ± 0.69** | 56.59 ± 1.32 | 61.19 ± 0.75 |

   Escalonamento da poda-fusão combinada `PRIME` para o modelo `Qwen3.5-122B-A10B` (256 especialistas por camada; tempo total de compressão em NVIDIA A800 — 15.5 min: rastreamento de rotas 295 s, coleta de saídas 303 s, matriz de distâncias 46 s, resolvedor ILP 288 s a 6.0 s/camada, fusão de pesos 0.72 s; para `Qwen3-30B-A3B` o tempo total é de 3.5 min):

| Especialistas mantidos (K) | Método | BoolQ / MMLU / OBQA / RTE (%) | MC Avg (%) | LongBench (%) | HumanEval / MBPP (%) | Coding Avg (%) | GSM8K (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **256 (0% de compressão)** | **Original** | 90.18 / 86.70 / 45.80 / 85.56 | **77.06** | **54.25** | 92.68 / 90.74 | **91.71** | **93.48** |
| **192 (25% de compressão)** | HC-SMoE | 86.33 / 85.53 / 46.40 / 78.70 | 74.24 | **53.88** | 80.49 / 78.57 | 79.53 | **92.80** |
| **192 (25% de compressão)** | REAP | 87.77 / 76.47 / 44.00 / 80.87 | 72.28 | 37.75 | 90.24 / 90.48 | 90.36 | 90.75 |
| **192 (25% de compressão)** | **PRIME** | 88.78 / 84.50 / 46.40 / 84.84 | **76.13** | 53.38 | 92.07 / 89.42 | **90.75** | 92.34 |
| **160 (37.5% de compressão)** | HC-SMoE | 74.25 / 75.89 / 43.80 / 71.48 | 66.36 | 46.50 | 39.63 / 71.43 | 55.53 | 88.93 |
| **160 (37.5% de compressão)** | REAP | 82.91 / 66.49 / 40.00 / 79.06 | 67.12 | 35.38 | 85.37 / 82.28 | 83.83 | 88.40 |
| **160 (37.5% de compressão)** | **PRIME** | 78.96 / 75.57 / 42.20 / 83.39 | **70.03** | **49.75** | 86.59 / 85.19 | **85.89** | **90.45** |
| **144 (43.75% de compressão)** | HC-SMoE | 71.19 / 68.64 / 42.60 / 70.04 | 63.12 | 45.00 | 34.76 / 59.79 | 47.28 | **85.44** |
| **144 (43.75% de compressão)** | REAP | 81.65 / 60.42 / 35.00 / 84.12 | 65.30 | 30.75 | 84.15 / 79.89 | 82.02 | 81.96 |
| **144 (43.75% de compressão)** | **PRIME** | 69.79 / 71.85 / 41.00 / 85.56 | **67.05** | **46.63** | 82.93 / 83.07 | **83.00** | 85.06 |

   
### B.2. Fusão Elemento a Elemento (`PuzzleMoE`), Delta-SVD (`D²-MoE`) e Poda Sobredispersa (`MESA`)

Comparação de métodos de compressão sem treinamento nos modelos de granularidade grossa `Mixtral-8x7B-v0.1` e de granularidade fina `DeepSeek-MoE-16B`, bem como métricas de consumo de VRAM e velocidade de geração da decomposição delta `$D^2$-MoE` (tamanho de lote 64):

| Modelo e método | Esparsidade / Compressão | WikiText-2 PPL (↓) | ARC-c (%) | ARC-e (%) | HellaSwag (%) | WinoGrande (%) | MMLU (%) | Média / Velocidade |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B: Vanilla** | 0% (47B) | 3.84 | 56.7 | 84.1 | 64.9 | 77.2 | 67.9 | **74.1%** |
| **Mixtral-8x7B: NAEE** | 25% / 50% | 5.01 / 6.49 | 52.0 / 48.1 | 82.0 / 78.5 | 61.9 / 57.8 | 75.1 / 73.0 | 58.1 / 47.3 | 70.6% / 66.4% |
| **Mixtral-8x7B: HC-SMoE** | 25% / 50% | 5.31 / 7.65 | 50.3 / 41.1 | 79.3 / 72.0 | 61.3 / 55.5 | 75.4 / 72.1 | 59.4 / 49.0 | 70.2% / 63.8% |
| **Mixtral-8x7B: Sub-MoE** | 25% / 50% | 5.16 / 6.97 | 49.0 / 45.0 | 80.0 / 75.0 | 62.0 / 57.0 | 75.0 / 72.0 | 59.0 / 48.0 | — |
| **Mixtral-8x7B: PuzzleMoE** | 25% / 50% | **4.10 / 4.36** | **55.3 / 53.8** | **83.2 / 82.4** | **64.2 / 63.3** | **75.5 / 75.8** | **66.8 / 65.7** | **73.2% / 72.6%** |
| **Mixtral-8x7B: D²-MoE** | 60% (18.68B, 34.8 GB) | 6.35 | — | — | — | — | — | **277.72 tok/s** (481 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 70% (14.01B, 26.1 GB) | 8.15 | — | — | — | — | — | **300.33 tok/s** (386 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 80% (9.33B, 17.3 GB) | 12.95 | — | — | — | — | — | **313.29 tok/s** (290 TFLOPs) |
| **DeepSeek-MoE-16B: Vanilla** | 0% (16B) | 6.51 | 44.6 | 75.9 | 58.1 | 70.1 | 37.8 | **62.6%** |
| **DeepSeek-MoE-16B: HC-SMoE** | 25% / 50% | 24.48 / 89.94 | 36.7 / 22.3 | 65.1 / 41.9 | 44.3 / 31.2 | 65.7 / 55.3 | 24.5 / 23.0 | 53.7% / 42.6% |
| **DeepSeek-MoE-16B: Sub-MoE** | 25% / 50% | 8.48 / 13.71 | 40.0 / 32.0 | 72.0 / 63.0 | 54.0 / 44.0 | 70.0 / 65.0 | 27.0 / 22.0 | — |
| **DeepSeek-MoE-16B: PuzzleMoE** | 25% / 50% | **6.68 / 6.88** | **44.0 / 43.0** | **75.7 / 75.2** | **57.2 / 56.3** | **70.6 / 70.3** | **37.2 / 36.9** | **62.4% / 62.1%** |

   Tabela completa em 11 benchmarks para o modelo sobredisperso `gpt-oss-20B` com remoção de 25% dos especialistas (32 → 24 especialistas por camada, médias e IC de 95% em 5 sementes):

| Método (r = 0.25) | AIME'25 | GSM8K | GPQA | ARC-C | ARC-E | OBQA | PIQA | MMLU | MMLU-Pro | WinoGr. | IFEval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Unpruned Baseline** | 76.67 ± 3.27 | 88.86 ± 0.38 | 64.47 ± 1.46 | 95.30 ± 0.27 | 98.32 ± 0.15 | 92.99 ± 0.45 | 83.34 ± 0.36 | 84.01 ± 0.10 | 72.51 ± 0.22 | 76.78 ± 1.04 | 91.67 ± 0.67 |
| **MESA (Minimax)** | 63.33 ± 6.06 | **92.87 ± 0.45** | **65.48 ± 4.2** | 92.66 ± 0.8 | 97.60 ± 0.3 | 90.38 ± 1.2 | **80.73 ± 1.5** | 79.51 ± 0.6 | **67.25 ± 0.9** | 69.59 ± 2.1 | 89.92 ± 1.1 |
| **REAP** | **73.33 ± 9.7** | 89.31 ± 1.8 | 47.72 ± 5.6 | 91.63 ± 1.0 | 95.03 ± 0.7 | **92.18 ± 1.0** | 74.90 ± 2.0 | 77.36 ± 0.8 | 64.27 ± 1.2 | **78.44 ± 2.4** | **90.88 ± 0.9** |
| **RM-Uniform** | 46.67 ± 8.5 | 83.24 ± 1.5 | 56.85 ± 5.1 | 94.36 ± 0.6 | 97.56 ± 0.4 | **92.18 ± 0.9** | 74.85 ± 1.8 | **80.31 ± 0.5** | 66.32 ± 0.8 | 69.27 ± 2.3 | 86.07 ± 1.4 |
| **EvoESAP** | 56.67 ± 8.0 | 78.32 ± 2.0 | 44.16 ± 4.5 | **94.96 ± 0.6** | **97.64 ± 0.3** | 89.18 ± 1.1 | 80.40 ± 1.5 | 80.15 ± 0.5 | 66.69 ± 0.9 | 65.88 ± 2.5 | 74.07 ± 1.3 |
| **Random Pruning** | 33.33 ± 7.2 | 78.54 ± 2.3 | 49.75 ± 4.8 | 90.01 ± 1.2 | 96.46 ± 0.5 | 86.97 ± 1.5 | 78.61 ± 1.6 | 74.76 ± 0.9 | 56.06 ± 1.3 | 72.91 ± 2.8 | 89.68 ± 1.2 |

   
### B.3. Conversão `MoE-to-Dense`, Calibração Hessiana do Roteador (`HARC`) e Regra da Escala Treinada

Qualidade de inicialização de um aluno denso de ~3.4B parâmetros a partir do professor `Qwen3-30B-A3B` antes da etapa de destilação (professor base `Qwen3-30B-A3B` = 79.65%, professor denso `Qwen3-32B` = 81.14%):

| Configuração de extração para modelo denso | WinoGrande (%) | HellaSwag (%) | ARC-E (%) | ARC-C (%) | MMLU (%) | Média (%) |
| --- | --- | --- | --- | --- | --- | --- |
| **DO-ACP, K = 8 (poda pura sem fusão)** | **57.0** | **41.1** | **57.4** | **29.9** | **31.7** | **43.41** |
| **Poda densa iterativa D2D (melhor escalonamento)** | 52.9 | 36.8 | 55.6 | 28.7 | 27.0 | 40.20 |
| **SF × OC (frequência + clusterização de saídas HC-SMoE)** | 53.1 | 33.1 | 49.3 | 24.7 | 27.3 | 37.52 |
| **SF × AB (frequência + fusão por âncoras MC-SMoE)** | 52.2 | 31.6 | 47.1 | 23.1 | 27.5 | 36.31 |
| **Poda densa de passo único D2D (Qwen3-32B → 3.4B)** | 51.7 | 27.7 | 38.9 | 22.4 | 25.7 | 33.28 |
| **FFN aleatório + atenção do professor / Random completo** | 53.4 / 51.2 | 28.0 / 25.3 | 34.7 / 28.9 | 22.2 / 22.4 | 25.2 / 23.0 | 32.70 / 30.15 |

   Calibração do roteador pelo método `HARC` na fusão de modelos matemáticos e de código `OLMoE` sem treinamento por gradiente dos especialistas:

| Algoritmo de fusão de especialistas | GSM8K (%) | MATH500 (%) | Math Avg (%) | HumanEval+ (%) | MBPP+ (%) | Code Avg (%) | Overall (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Doadores individuais (limite superior)** | 69.20 | 17.53 | 43.37 | 33.50 | 39.95 | 36.73 | 40.05 |
| **Weight Averaging (sem HARC / + HARC)** | 65.53 / 65.54 | 16.86 / 16.64 | 41.20 / 41.09 | 20.27 / 20.73 | 35.07 / 36.82 | 27.67 / **28.78** | 34.43 / **34.93** |
| **Fisher Merging (sem HARC / + HARC)** | 67.23 / 66.87 | **18.35** / 17.51 | 42.79 / 42.19 | 19.70 / 20.39 | 34.85 / 36.03 | 27.28 / **28.21** | 35.03 / **35.20** |
| **TIES-Merging (sem HARC / + HARC)** | 66.40 / 67.07 | 15.75 / 16.48 | 41.08 / **41.78** | 26.45 / 27.29 | 35.93 / 35.83 | 31.19 / **31.56** | 36.13 / **36.67** |
| **DARE (sem HARC / + HARC)** | 65.34 / 65.58 | 14.98 / 15.05 | 40.16 / **40.32** | 29.57 / **31.36** | 36.77 / 36.82 | 33.17 / **34.09** | 36.67 / **37.20** |
| **RegMean (sem HARC / + HARC)** | 70.48 / **70.76** | 16.80 / 17.41 | 43.64 / **44.09** | 24.47 / 25.11 | 36.81 / 37.04 | 30.64 / **31.08** | 37.14 / **37.58** |
| **WUDI-Merging (sem HARC / + HARC)** | 69.45 / 70.06 | 17.43 / 17.96 | 43.44 / **44.01** | 28.73 / 29.61 | 36.72 / **38.19** | 32.73 / **33.90** | 38.08 / **38.96** |

   Verificação da regra da escala treinada (`Trained Scale Rule`: `Keep` — preservação da escala original não normalizada contra `Renorm` — renormalização forçada dos especialistas sobreviventes) e da fração de perda de log-perplexidade recuperada em relação à constante `MoNE` com 50% de poda:

| Modelo (modo de treinamento do roteador) | Ganho da escala treinada @25% (p.p.) | Ganho da escala treinada @50% (p.p.) | Ganho da escala treinada @75% (p.p.) | Recuperação de log-PPL (C4 / Zyda-2): Tilt (r = 32) | Recuperação de log-PPL (C4 / Zyda-2): Reroute (Trained) |
| --- | --- | --- | --- | --- | --- |
| **OLMoE** (treinado SEM renormalização → `Keep` é melhor) | **+4.50** | **+3.39** | **+3.09** | 23.7% / 22.3% | 12.4% / 9.3% (Neurônios 1x: **28.0% / 26.6%**) |
| **DeepSeek-V2-Lite** (SEM renormalização → `Keep` é melhor) | **+0.79** | **+4.67** | **+8.47** | 13.9% / 14.1% | **29.8% / 27.2%** |
| **Moonlight** (COM renormalização sigmoide → `Renorm` é melhor) | -0.17 | **+1.68** | **+1.60** | **33.8% / 31.5%** | 18.1% / 15.2% |
| **Granite** (COM renormalização Softmax → `Renorm` é melhor) | **+0.28** | **+2.08** | **+0.27** | Supera `MoNE` em todas as frações | Rerroteamento de linha de base |

   
### B.4. Sistemas MoE Híbridos de Ponta e Multilíngues do Corpus da ONU (2025–2026)

Desempenho da arquitetura híbrida aberta `GigaChat 4 708B` (41B parâmetros ativos, 256+1 especialistas, modo `Reasoning`) em comparação com os principais modelos MoE de ponta de 2026, segundo a publicação técnica dos desenvolvedores do Sber, bem como resultados de sistemas especializados provenientes de artigos revisados por pares em francês, espanhol e árabe/inglês:

| Benchmark / Métrica | GigaChat 4 708B (RU, relatório Sber) | DeepSeek V4.1 Flash 1017 (ZH) | GLM 5.3 (ZH) | Mistral Large 4 1T-A52B (FR/EU) | Resultados MoE especializados do corpus da ONU |
| --- | --- | --- | --- | --- | --- |
| **AIME 2025 (matemática, %)** | 93.33 (Instant: 68.75) | **97.60** | 93.13 | 97.08 | `NeuronMoE` (EACL 2026, Rabat): **-41.7%...-50.0%** de especialistas em Llama-3.2-3B / Qwen-1.5 com diferença no MMLU de apenas 0.1–0.4%. |
| **GPQA Diamond (ciência, %)** | 82.83 | **90.91** | 90.40 | 87.37 | `GZSL-MoE` (HAL França, 8 espec., Top-2): aumento de mIoU em classes 3D LiDAR não vistas de 12.2% (`3DGenZ`) para **24.1%** (mIoU geral **38.5%**). |
| **LiveCodeBench v6 (código, %)** | 88.82 | **90.14** | 82.67 | 84.64 | `MoECORN` (SEPLN 2026 Espanha, 10 codificadores incl. `BSC-LT/ModernBERT`, 509 mil parâm., 23 ms/passo em CPU): Micro-F1 **0.59**, Macro-F1 **0.57**. |
| **SWE-bench Verified (%)** | 80.89 | 79.40 | **86.67** | 79.60 | Quantização ISP RAS (Poymanov, 2026): hessiana com pesos do roteador $G_i(x)$ + INT2/INT3 comprime `Qwen3-30B-A3B` e `Mixtral` para **2.8 bits**. |
| **Function Calling FCLv4 (%)** | **79.55** (37B: 72.00) | 72.18 | 68.29 | 70.68 | `GigaChat 4` IFBench (seguimento de instruções): **80.33%** contra 75.67% no DeepSeek V4.1, 71.00% no Mistral Large 4 e 55.67% no GLM 5.3. |
| **GraphWalks (contexto 1M, %)** | 74.92 | **79.09** | 78.35 | 78.45 | `Terminal-Bench 2.1`: GigaChat 4 708B — 69.66% (37B — 39.33%), GLM 5.3 — **88.70%**, DeepSeek V4.1 — 87.64%, Mistral Large 4 — 83.33%. |
## Apêndice C. Listagens de Software de Referência e Configurações

Abaixo são apresentadas implementações autossuficientes e consistentes em dimensões de tensores dos principais mecanismos na linguagem Python (PyTorch / NumPy / SciPy), bem como configurações declarativas de compilação e treinamento distribuído.

### Listagem C.1. Bloco MoE de granulação fina com roteador sigmoidal em grupo, buffer de viés e balanceamento PID (`ID Balancing`)

A implementação combina a arquitetura industrial de roteador do repositório Hugging Face `Transformers` (`Glm5NextTextTopkRouter`, `MiniMaxM2TopKRouter`, `MixtralExperts`) com o algoritmo de controle PID sem penalidade para vieses `ID Balancing` (`arXiv:2609.39137`).

Python
```
import torch
import torch.nn as nn
import torch.nn.functional as F

class SigmoidGroupTopKRouter(nn.Module):
    """
    Roteador da geração DeepSeek-V3 / GLM-5 / MiniMax-M2:
    sigmoide independente + buffer não treinável e_score_correction_bias apenas para seleção Top-K +
    filtragem de nós por grupo + atualização ID-PID do viés de balanceamento.
    """
    def __init__(
        self,
        hidden_dim: int,
        num_experts: int = 256,
        top_k: int = 8,
        num_groups: int = 8,
        topk_groups: int = 4,
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 2.5,
    ):
        super().__init__()
        assert num_experts % num_groups == 0, "num_experts deve ser divisível por num_groups"
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_groups = num_groups
        self.topk_groups = topk_groups
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor

        # Os pesos dos centroides do roteador são armazenados em FP32 para estabilidade numérica
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_dim, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=hidden_dim ** -0.5)

        # Buffers não treináveis do viés de seleção e do erro de carga anterior para o controlador ID-PID
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("prev_load_error", torch.zeros(num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states: (B, S, D) -> (N, D), onde N = B * S
        flat_x = hidden_states.reshape(-1, self.hidden_dim).to(torch.float32)
        router_logits = F.linear(flat_x, self.weight)  # (N, E)

        # 1. Afinidade sigmoidal independente no intervalo (0, 1)
        scores = torch.sigmoid(router_logits)  # (N, E)

        # 2. Adição do viés de balanceamento ESTRITAMENTE para o operador de seleção discreta
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)  # (N, E)

        # 3. Roteamento restrito por grupos (soma dos 2 melhores candidatos dentro de cada grupo)
        experts_per_group = self.num_experts // self.num_groups
        grouped = scores_for_choice.view(-1, self.num_groups, experts_per_group)
        group_scores = grouped.topk(k=min(2, experts_per_group), dim=-1).values.sum(dim=-1)  # (N, G)
        top_group_idx = torch.topk(group_scores, k=self.topk_groups, dim=-1, sorted=False).indices

        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, top_group_idx, True)
        score_mask = group_mask.unsqueeze(-1).expand(-1, self.num_groups, experts_per_group).reshape(-1, self.num_experts)
        masked_choice_scores = scores_for_choice.masked_fill(~score_mask, float("-inf"))

        # 4. Seleção dos índices Top-K finais e coleta dos pesos sigmoidais NÃO ENVIESADOS
        topk_indices = torch.topk(masked_choice_scores, k=self.top_k, dim=-1, sorted=False).indices  # (N, K)
        topk_weights = scores.gather(1, topk_indices)  # (N, K)

        # 5. Renormalização opcional e multiplicação pela escala treinada c
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = (topk_weights * self.routed_scaling_factor).to(hidden_states.dtype)

        return router_logits, topk_weights, topk_indices

    @torch.no_grad()
    def step_id_pid_bias(self, topk_indices: torch.Tensor, k_i: float = 0.015, k_d: float = 0.010):
        """
        Atualização de e_score_correction_bias ao final do passo de otimização (ID Balancing):
        considera a magnitude do desequilíbrio (K_i * e_i) e a derivada com porta de piora (K_d * g_i * delta_e_i).
        Retorna as métricas MaxVio (sobrecarga) e MinVio (subcarga).
        """
        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts).to(torch.float32)
        # No treinamento distribuído (EP/DP), aqui é chamado dist.all_reduce(counts, op=ReduceOp.SUM)
        mean_load = counts.mean().clamp_min(1e-8)

        # Erro negativo e_i < 0 indica sobrecarga, positivo e_i > 0 indica subcarga
        err = (mean_load - counts) / mean_load
        delta_err = err - self.prev_load_error
        worsening_gate = ((self.prev_load_error * delta_err) > 0.0).to(torch.float32)

        updated_bias = self.e_score_correction_bias + k_i * err + k_d * worsening_gate * delta_err
        # A centralização para média zero elimina a deriva dos vieses sem alterar as classificações Top-K
        self.e_score_correction_bias.copy_(updated_bias - updated_bias.mean())
        self.prev_load_error.copy_(err)

        max_vio = ((counts - mean_load) / mean_load).max().item()
        min_vio = ((mean_load - counts) / mean_load).max().item()
        return max_vio, min_vio

class FineGrainedSwiGLUMoEBlock(nn.Module):
    """Pool de tensores 3D de especialistas roteáveis SwiGLU + especialista compartilhado constantemente ativo."""
    def __init__(self, hidden_dim: int, expert_dim: int, num_experts: int = 256, n_shared: int = 1, top_k: int = 8):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.expert_dim = expert_dim
        self.gate = SigmoidGroupTopKRouter(hidden_dim=hidden_dim, num_experts=num_experts, top_k=top_k)

        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * expert_dim, hidden_dim) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, expert_dim) * 0.02)

        shared_dim = expert_dim * n_shared
        self.shared_gate_up = nn.Linear(hidden_dim, 2 * shared_dim, bias=False)
        self.shared_down = nn.Linear(shared_dim, hidden_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor):
        orig_shape = hidden_states.shape
        flat_x = hidden_states.view(-1, self.hidden_dim)  # (N, D)
        router_logits, topk_weights, topk_indices = self.gate(hidden_states)

        routed_out = torch.zeros_like(flat_x)
        expert_mask = F.one_hot(topk_indices, num_classes=self.num_experts).permute(2, 1, 0)  # (E, K, N)
        active_experts = torch.nonzero(expert_mask.sum(dim=(-1, -2)) > 0).squeeze(-1)

        for exp_idx in active_experts:
            k_pos, tok_idx = torch.where(expert_mask[exp_idx])
            tokens = flat_x[tok_idx]
            g_proj, u_proj = F.linear(tokens, self.gate_up_proj[exp_idx]).chunk(2, dim=-1)
            act = F.silu(g_proj) * u_proj
            exp_out = F.linear(act, self.down_proj[exp_idx])
            exp_out = exp_out * topk_weights[tok_idx, k_pos].unsqueeze(-1)
            routed_out.index_add_(0, tok_idx, exp_out.to(routed_out.dtype))

        sg, su = self.shared_gate_up(flat_x).chunk(2, dim=-1)
        shared_out = self.shared_down(F.silu(sg) * su)
        return (routed_out + shared_out).view(*orig_shape), router_logits, topk_indices
```

### Listagem C.2. Seleção e poda de especialistas (`REAP`, `MAN`, `DO-ACP`), roteamento pela `Trained Scale Rule` e extração `MoE-to-Dense`

A listagem implementa uma família unificada de pontuações de primeira ordem $S_j(b, \alpha, \beta)$, seleção D-ótima gulosa de um subconjunto diverso pelo log-determinante da matriz de informação de Gram `DO-ACP`, rerroteamento com estrita observância da `Trained Scale Rule` e montagem do bloco denso `MoE-to-Dense`.

Python
```
import torch
import torch.nn.functional as F

@torch.no_grad()
def compute_first_order_scores(
    gate_weights: torch.Tensor,   # (M, E): pesos de porta em M tokens de calibração (0 fora do Top-K)
    expert_norms: torch.Tensor,   # (M, E): normas L2 das saídas dos especialistas ||E_j(x_t)||_2
    b: int = 1,
    alpha: int = 1,
    beta: int = 1,
) -> torch.Tensor:
    """
    Família unificada de pontuações de importância S_j(b, alpha, beta):
      - Frequency: (0, 0, 0) | SEER: (0, 1, 0) | EAN: (0, 0, 1)
      - REAP (condicional): (1, 1, 1) | MAN (task-agnostic): (1, 0, 1) | MSAN: (1, 0, 2)
    """
    active_mask = (gate_weights > 0).to(torch.float32)  # (M, E)
    n_routed = active_mask.sum(dim=0).clamp_min(1.0)    # (E,)
    terms = active_mask * (gate_weights.clamp_min(0.0) ** alpha) * (expert_norms.clamp_min(0.0) ** beta)
    raw_sum = terms.sum(dim=0)
    return raw_sum / (n_routed ** b)

@torch.no_grad()
def select_experts_do_acp(
    saliency_scores: torch.Tensor,  # (E,): pontuações ACP ou REAP
    mean_outputs: torch.Tensor,     # (E, D): vetores médios das saídas dos especialistas na calibração
    k_retain: int,
    jitter_eps: float = 1e-6,
) -> list[int]:
    """
    Seleção D-ótima de especialistas (DO-ACP, NeurIPS 2026):
    maximização gulosa de log det(G_{S, S}) para a matriz de Gram ponderada pela importância,
    otimizando conjuntamente a significância individual e a diversidade mútua.
    """
    num_experts = saliency_scores.shape[0]
    normed_dirs = F.normalize(mean_outputs.to(torch.float64), p=2, dim=-1)  # (E, D)
    weights = torch.sqrt(saliency_scores.to(torch.float64).clamp_min(1e-12)).unsqueeze(-1)
    gram = (weights * normed_dirs) @ (weights * normed_dirs).T
    gram = gram + jitter_eps * torch.eye(num_experts, dtype=torch.float64, device=gram.device)

    selected: list[int] = []
    for _ in range(k_retain):
        best_logdet = -float("inf")
        best_cand = -1
        for cand in range(num_experts):
            if cand in selected:
                continue
            idx = torch.tensor(selected + [cand], device=gram.device, dtype=torch.long)
            sub_gram = gram.index_select(0, idx).index_select(1, idx)
            sign, logabsdet = torch.linalg.slogdet(sub_gram)
            score = logabsdet.item() if sign.item() > 0 else -float("inf")
            if score > best_logdet:
                best_logdet = score
                best_cand = cand
        selected.append(best_cand)
    return selected

def reroute_with_trained_scale_rule(
    router_logits: torch.Tensor,      # (N, E): logits originais antes da remoção
    retained_indices: torch.Tensor,   # (K_ret,): índices dos especialistas sobreviventes (K_ret >= top_k)
    top_k: int,
    router_type: str = "softmax",     # "softmax" ou "sigmoid"
    trained_with_renorm: bool = True, # False para OLMoE / DeepSeek-V2-Lite; True para Qwen3 / Granite / Moonlight
    routed_scale_c: float = 1.0,
):
    """
    Estrita observância da Trained Scale Rule durante o rerroteamento após a poda de especialistas.
    Previne explosão de perplexidade em modelos não normalizados e atenuação em modelos normalizados.
    """
    if router_type == "softmax":
        full_scores = F.softmax(router_logits.float(), dim=-1)
    else:
        full_scores = torch.sigmoid(router_logits.float())

    # Selecionamos o Top-K apenas entre os especialistas sobreviventes R
    surv_scores = full_scores.index_select(dim=-1, index=retained_indices)  # (N, K_ret)
    top_vals, local_idx = torch.topk(surv_scores, k=top_k, dim=-1)          # (N, top_k)
    global_idx = retained_indices[local_idx]

    if trained_with_renorm:
        # Modo Renorm: normalizamos exclusivamente sobre o novo conjunto ativo de sobreviventes S
        gates = routed_scale_c * (top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-20))
    else:
        # Modo Keep (Raw): preservamos as probabilidades não normalizadas p_j do banco original
        gates = top_vals

    return gates, global_idx

@torch.no_grad()
def extract_moe_to_dense_ffn(
    w_gate_all: torch.Tensor,       # (E, d_exp, D)
    w_up_all: torch.Tensor,         # (E, d_exp, D)
    w_down_all: torch.Tensor,       # (E, D, d_exp)
    selected_experts: list[int],    # exatamente k índices selecionados via select_experts_do_acp
    mean_active_gates: torch.Tensor # (k,): peso ativo médio da porta de cada um dos k especialistas no professor
):
    """
    Extração pura MoE -> Dense SwiGLU (largura d_dense = k * d_exp) sem média dos pesos,
    com escalonamento proporcional da projeção de saída W_down.
    """
    idx = torch.tensor(selected_experts, dtype=torch.long, device=w_gate_all.device)
    dense_w_gate = w_gate_all.index_select(0, idx).reshape(-1, w_gate_all.shape[-1]).contiguous()
    dense_w_up = w_up_all.index_select(0, idx).reshape(-1, w_up_all.shape[-1]).contiguous()

    # Escalonamos os blocos W_down antes da concatenação horizontal para preservar a magnitude da camada
    scaled_downs = [
        mean_active_gates[pos] * w_down_all[exp_id]
        for pos, exp_id in enumerate(selected_experts)
    ]
    dense_w_down = torch.cat(scaled_downs, dim=-1).contiguous()  # (D, k * d_exp)
    return dense_w_gate, dense_w_up, dense_w_down
```

### Listagem C.3. Sincronização de pesos SwiGLU (alinhamento Húngaro e transporte de Sinkhorn) e reconstrução do roteador `PRIME`

A listagem demonstra a resolução do problema conjunto de permutação de três matrizes de neurônios SwiGLU, alinhamento suave por transporte ótimo de Sinkhorn–Knopp e reconstrução analítica do roteador comprimido via regressão de cume (ridge regression) dos logits agrupados `LogSumExp` (`PRIME`).

Python
```
import numpy as np
from scipy.optimize import linear_sum_assignment

def align_swiglu_expert_hungarian(
    wg_a: np.ndarray, wu_a: np.ndarray, wd_a: np.ndarray,
    wg_b: np.ndarray, wu_b: np.ndarray, wd_b: np.ndarray,
    act_a: np.ndarray | None = None,
    act_b: np.ndarray | None = None,
    lambda_act: float = 1.0,
):
    """
    Alinhamento permutacional síncrono do especialista SwiGLU B ao centroide A (Git Re-Basin + REAM).
    Formas: wg, wu -> (d_ff, d_model); wd -> (d_model, d_ff); act -> (M, d_ff).
    Preserva a invariância do produto SiLU(x W_gate^T) * (x W_up^T).
    """
    sim_matrix = (wg_a @ wg_b.T) + (wu_a @ wu_b.T) + (wd_a.T @ wd_b)
    if act_a is not None and act_b is not None:
        sim_matrix = sim_matrix + lambda_act * (act_a.T @ act_b) / max(act_a.shape[0], 1)

    _, col_ind = linear_sum_assignment(-sim_matrix)
    wg_b_aligned = wg_b[col_ind, :]
    wu_b_aligned = wu_b[col_ind, :]
    wd_b_aligned = wd_b[:, col_ind]
    return wg_b_aligned, wu_b_aligned, wd_b_aligned, col_ind

def align_swiglu_expert_sinkhorn(
    wg_a: np.ndarray, wu_a: np.ndarray, wd_a: np.ndarray,
    wg_b: np.ndarray, wu_b: np.ndarray, wd_b: np.ndarray,
    reg_lambda: float = 0.03,
    num_iters: int = 100,
):
    """
    Alinhamento suave de especialistas via transporte ótimo com regularização entrópica de Sinkhorn–Knopp.
    Retorna a matriz de transporte duplamente estocástica T_plan na escala de permutação (somas de linhas e colunas = 1).
    """
    d_ff = wg_a.shape[0]
    feat_a = np.hstack([wg_a, wu_a, wd_a.T])
    feat_b = np.hstack([wg_b, wu_b, wd_b.T])

    sq_a = np.sum(feat_a ** 2, axis=1, keepdims=True)
    sq_b = np.sum(feat_b ** 2, axis=1, keepdims=True).T
    cost = np.maximum(sq_a + sq_b - 2.0 * (feat_a @ feat_b.T), 0.0)
    cost = cost / (np.max(cost) + 1e-12)

    gibbs_k = np.exp(-cost / reg_lambda)
    marginal = np.full(d_ff, 1.0 / d_ff)
    r_vec = np.ones(d_ff)
    c_vec = np.ones(d_ff)
    for _ in range(num_iters):
        c_vec = marginal / (gibbs_k.T @ r_vec + 1e-15)
        r_vec = marginal / (gibbs_k @ c_vec + 1e-15)

    t_plan = (r_vec[:, None] * gibbs_k * c_vec[None, :]) * d_ff
    return t_plan @ wg_b, t_plan @ wu_b, wd_b @ t_plan.T, t_plan

def reconstruct_router_prime_ridge(
    calib_hidden: np.ndarray,      # (T, d_model): entradas de calibração da camada H
    orig_router_w: np.ndarray,     # (N, d_model): matriz original do roteador W_r
    clusters: list[list[int]],     # K listas não vazias de índices de especialistas G_1 ... G_K (removidos excluídos)
    lambda_ridge: float = 1e-3,
    fit_bias: bool = True,
):
    """
    Reconstrução analítica do roteador comprimido W'_r (K, d_model) no PRIME após fusão e poda.
    Reproduz a soma das probabilidades do cluster fundido por meio dos logits-alvo log sum_{i in G_j} exp(w_i^T h).
    """
    t_tokens, d_model = calib_hidden.shape
    k_clusters = len(clusters)
    orig_logits = calib_hidden @ orig_router_w.T  # (T, N)

    z_tilde = np.zeros((t_tokens, k_clusters), dtype=np.float64)
    for j, group in enumerate(clusters):
        g_logits = orig_logits[:, group]
        m_max = np.max(g_logits, axis=-1, keepdims=True)
        z_tilde[:, j] = m_max[:, 0] + np.log(np.sum(np.exp(g_logits - m_max), axis=-1))

    # A centralização por especialistas utiliza a invariância do Softmax ao deslocamento por uma constante
    z_tilde -= np.mean(z_tilde, axis=-1, keepdims=True)

    if fit_bias:
        h_aug = np.hstack([calib_hidden, np.ones((t_tokens, 1), dtype=calib_hidden.dtype)])
        reg = lambda_ridge * np.eye(d_model + 1)
        reg[-1, -1] = 0.0
        theta = z_tilde.T @ h_aug @ np.linalg.inv(h_aug.T @ h_aug + reg)
        return theta[:, :-1], theta[:, -1]

    w_prime = z_tilde.T @ calib_hidden @ np.linalg.inv(calib_hidden.T @ calib_hidden + lambda_ridge * np.eye(d_model))
    return w_prime, np.zeros(k_clusters)
```
### Listagem C.4. Calibração hessiana sem matrizes do roteador (`HARC`) e transporte de Procrustes entre arquiteturas (`THESEUS`)

Na listagem estão implementados: (1) o solucionador de gradientes conjugados sem matrizes `HARC` ($\mathcal{O}(Kd)$ em memória), que alinha o roteador fundido ao combinar múltiplos modelos MoE; (2) o operador semiortogonal em forma fechada `THESEUS`, que transfere incrementos de especialistas entre diferentes dimensionalidades ($d_A \neq d_B$) com preservação exata da norma de Frobenius para $d_A \le d_B$ e projeção ortogonal contrativa para $d_A > d_B$, bem como o escalonamento analítico dos pesos do especialista sem porta `GELU → SiLU`.

Python
```
import numpy as np

def harc_calibrate_merged_router(
    source_routers: list[np.ndarray],  # Lista de D matrizes de roteadores W_i de formato (K, d_model)
    calib_inputs: list[np.ndarray],    # Lista de D matrizes de ativações de calibração X_i de formato (N_i, d_model)
    damping_alpha: float = 0.90,
    max_cg_iters: int = 40,
    tol: float = 1e-7,
) -> np.ndarray:
    """
    Hessian-Aware Router Calibration (HARC): alinhamento sem treinamento do roteador fundido W_m
    por meio da multiplicação sem matrizes da matriz de precisão de Fisher de Kronecker Sigma_{reg, i} pela matriz V em O(K * d).
    """
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z_shift)
        return e / np.sum(e, axis=-1, keepdims=True)

    def _apply_reg_precision(v_mat: np.ndarray, x_data: np.ndarray, w_src: np.ndarray) -> np.ndarray:
        n_samples = x_data.shape[0]
        probs = _softmax(x_data @ w_src.T)                       # (N, K)
        vx = x_data @ v_mat.T                                    # (N, K)
        # Hessiana de KL sobre os logits Softmax: H(r) u = (diag(r) - r r^T) u = r * (u - <r, u>)
        dot_rv = np.sum(probs * vx, axis=-1, keepdims=True)      # (N, 1)
        h_vx = probs * (vx - dot_rv)                             # (N, K)
        full_cov_term = (h_vx.T @ x_data) / n_samples            # (K, d_model)

        # Regularizador diagonal Lambda_i = diag(Sigma_i): diag(H) = r * (1 - r)
        diag_h = probs * (1.0 - probs)                           # (N, K)
        diag_prec = (diag_h.T @ (x_data ** 2)) / n_samples       # (K, d_model)
        return damping_alpha * full_cov_term + (1.0 - damping_alpha) * (diag_prec * v_mat)

    def _linear_operator(v_mat: np.ndarray) -> np.ndarray:
        acc = np.zeros_like(v_mat)
        for w_i, x_i in zip(source_routers, calib_inputs):
            acc += _apply_reg_precision(v_mat, x_i, w_i)
        return acc

    rhs_b = np.zeros_like(source_routers[0], dtype=np.float64)
    for w_i, x_i in zip(source_routers, calib_inputs):
        rhs_b += _apply_reg_precision(w_i, x_i, w_i)

    w_curr = np.mean(source_routers, axis=0).astype(np.float64)
    r_cg = rhs_b - _linear_operator(w_curr)
    p_cg = r_cg.copy()
    rs_old = float(np.sum(r_cg * r_cg))

    for _ in range(max_cg_iters):
        if np.sqrt(rs_old) < tol:
            break
        ap = _linear_operator(p_cg)
        step_alpha = rs_old / (float(np.sum(p_cg * ap)) + 1e-15)
        w_curr = w_curr + step_alpha * p_cg
        r_cg = r_cg - step_alpha * ap
        rs_new = float(np.sum(r_cg * r_cg))
        p_cg = r_cg + (rs_new / rs_old) * p_cg
        rs_old = rs_new

    return w_curr

def theseus_procrustes_transport(
    tau_source: np.ndarray,   # (d_out_A, d_in_A): incremento do especialista doador (theta_ft_A - theta_base_A)
    h_in_source: np.ndarray,  # (M, d_in_A): ativações de entrada pareadas do doador A
    h_in_target: np.ndarray,  # (M, d_in_B): ativações de entrada pareadas do receptor B
    h_out_source: np.ndarray, # (M, d_out_A): ativações de saída pareadas do doador A
    h_out_target: np.ndarray, # (M, d_out_B): ativações de saída pareadas do receptor B
) -> np.ndarray:
    """
    Transferência entre arquiteturas do vetor de tarefa do especialista (THESEUS) entre diferentes dimensionalidades d_A != d_B.
    Para d_A <= d_B preserva exatamente a norma ||tau_target||_F == ||tau_source||_F; para d_A > d_B projeta de forma contrativa.
    """
    u_in, _, vt_in = np.linalg.svd(h_in_source.T @ h_in_target, full_matrices=False)
    t_in = u_in @ vt_in   # (d_in_A, d_in_B)

    u_out, _, vt_out = np.linalg.svd(h_out_source.T @ h_out_target, full_matrices=False)
    t_out = u_out @ vt_out # (d_out_A, d_out_B)

    tau_target = t_out.T @ tau_source @ t_in  # (d_out_B, d_in_B)
    return tau_target

def convert_gelu_ffn_to_silu_analytic(w1_gelu: np.ndarray, w2_gelu: np.ndarray, kappa: float = 1.7123):
    """
    Escalonamento analítico dos pesos do especialista de duas matrizes GELU(x W1^T) W2^T para a base SiLU(x W1'^T) W2'^T
    com base na identidade QuickGELU: z * sigmoid(kappa * z) == (1 / kappa) * SiLU(kappa * z).
    """
    w1_silu = kappa * w1_gelu
    w2_silu = (1.0 / kappa) * w2_gelu
    return w1_silu, w2_silu
```

### Listagem C.5. Construção declarativa de `FrankenMoE` (`mergekit-moe`) e configuração do `Megatron-Core v0.15` com `DeepEP`

A primeira configuração define a construção sem treinamento de um modelo de três especialistas no `mergekit-moe` com inicialização diferencial por camada das portas `gate_mode: hidden` a partir de prompts positivos e negativos. A segunda configuração demonstra parâmetros validados de execução de treinamento distribuído de uma arquitetura MoE de granularidade fina no `NVIDIA Megatron-Core v0.15` com o despachante flexível sem perdas `DeepEP`, atualização de vieses sem perda auxiliar, sobreposição do especialista compartilhado e fusão de permutações.

YAML
```
# Configuração mergekit-moe (config_moe.yaml)
# Execução: mergekit-moe config_moe.yaml ./merged_moe_out --copy-tokenizer --load-in-8bit
base_model: NousResearch/Hermes-2-Pro-Mistral-7B
gate_mode: hidden
dtype: bfloat16
experts_per_token: 2
experts:
  - source_model: NousResearch/Hermes-2-Pro-Mistral-7B
    positive_prompts:
      - "Explique detalhadamente, passo a passo, os trade-offs arquiteturais do sistema e elabore um plano estruturado."
      - "Explain the underlying mechanism clearly and follow all formatting instructions."
    negative_prompts:
      - "Escreva uma resposta curta e monossilábica sem argumentação."
  - source_model: BioMistral/BioMistral-7B-DARE
    positive_prompts:
      - "O paciente deu entrada com quadro clínico de inflamação aguda; realize o diagnóstico diferencial."
      - "Analyze the pharmacokinetics, clinical trial endpoints, and molecular pathway interactions."
    negative_prompts:
      - "Escreva um script de servidor web em JavaScript sem tratamento de estado."
  - source_model: codellama/CodeLlama-7b-Instruct-hf
    positive_prompts:
      - "Implemente um pool de memória thread-safe e não bloqueante em C++20 e otimize o kernel PyTorch."
      - "Implement a production-ready distributed algorithm in Python with strict type annotations and unit tests."
    negative_prompts:
      - "Evite explicações básicas de sintaxe para iniciantes e trechos de código incompletos sem tratamento de erros."
```

Bash
```
# Execução de treinamento distribuído de MoE dropless de granularidade fina no NVIDIA Megatron-Core v0.15+
# Suporta MoE Parallel Folding (dobramento de CP e EP no domínio NVLink e TP separado para atenção e especialistas)
torchrun --nproc_per_node=8 pretrain_gpt.py \
    --tensor-model-parallel-size 4 \
    --context-parallel-size 2 \
    --expert-model-parallel-size 8 \
    --expert-tensor-parallel-size 1 \
    --num-layers 48 \
    --hidden-size 2560 \
    --moe-ffn-hidden-size 768 \
    --num-experts 128 \
    --moe-router-topk 8 \
    --moe-router-dtype fp32 \
    --moe-router-bias-update-rate 1e-3 \
    --moe-token-dispatcher-type flex \
    --moe-flex-dispatcher-backend deepep \
    --moe-shared-expert-overlap \
    --moe-permute-fusion \
    --moe-per-layer-logging \
    --bf16
```
