# **Evolução Cronológica dos Métodos de Ajuste Fino de Grandes Redes Neurais (2018–2027): Taxonomia, Mecanismos Matemáticos, Benchmarks e Protocolos**

**Autor:** Aleksei Boklag · **Licença:** texto [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), listagens de código MIT · Publicado em [basalt](https://github.com/goodmai/basalt), 3 de dezembro de 2026 · Parte II (continuação da [Monografia 1](evo.en.md)) · Caderno de problemas: issue [#1075](https://github.com/goodmai/basalt/issues/1075) · Traduzido do original em russo com assistência de IA; a [versão em russo](finetune.ru.md) é a versão autoritativa. · Idiomas: [Русский](finetune.ru.md) · **English** · [Français](finetune.fr.md) · [Español](finetune.es.md) · [中文](finetune.zh.md) · [العربية](finetune.ar.md) · [日本語](finetune.ja.md) · [Bahasa Indonesia](finetune.id.md) · [Kiswahili](finetune.sw.md)

## **Introdução**

A evolução do ajuste fino (*fine-tuning*) de grandes redes neurais entre 2018 e 2027 representa uma transição contínua de atualizações intensivas em recursos de todos os parâmetros do modelo para a adaptação de precisão de subespaços de baixa dimensão, matrizes de 4 bits nativas de hardware e políticas de raciocínio estocástico. O principal impulsionador desse processo foi o crescimento exponencial da escala das arquiteturas-base — de 120M de parâmetros no GPT-1 e 1.5B no GPT-2 para 175B no GPT-3 e estimados 1.76T em modelos da classe GPT-4 (segundo o levantamento de Wang et al., 2025) —, que superou os ganhos em capacidade de VRAM e largura de banda de memória dos aceleradores. Os métodos de Ajuste Fino Eficiente em Parâmetros (*Parameter-Efficient Fine-Tuning*, PEFT) possibilitaram adaptar modelos de linguagem, difusão e multimodais a tarefas especializadas treinando menos de 0,01–1% do total de parâmetros, reduzindo os requisitos de VRAM em 3–16× e frequentemente alcançando paridade com o Ajuste Fino Completo (*Full Fine-Tuning*, FFT) ou superando-o.  
Uma enumeração bibliográfica direta de mais de mil publicações individuais em um único relatório analítico é impraticável; portanto, a base empírica deste estudo é construída sobre uma síntese de recortes cienciométricos, metalevantamentos revisados por pares e fontes primárias que abrangem milhares de trabalhos de 2018–2026 (até o final de 2026, com tendências industriais verificadas extrapoladas para 2027). O volume anual total de publicações científicas sobre modelagem de linguagem cresceu de 3.050 artigos em 2020 para 96.922 artigos em 2025; uma revisão sistemática dedicada sobre adaptação de LLMs e precisão factual (2021–2025) indexou 818 artigos primários entre IEEE Xplore, arXiv, ACM DL, ScienceDirect e SpringerLink; e uma análise bibliométrica de pequenos modelos de linguagem energeticamente eficientes (2021–2026) registrou um salto de 3 artigos em 2021 para 256 em 2024 e 735 em 2025. O artigo fundador do LoRA (Hu et al., 2021) acumulou mais de 26.600 citações no Semantic Scholar até 2026, e o artigo do QLoRA (Dettmers et al., 2023) quase 6.500 citações (com os próprios autores treinando mais de 1.000 modelos dentro de um único ciclo empírico). Grandes levantamentos taxonômicos na *Nature Machine Intelligence* (Ding et al., 2023; 1.387 citações), *arXiv:2403.14608* (Han et al., 2024; 837 citações), *Artificial Intelligence Review* (Wang et al., 2025; mais de 100 métodos), *IEEE TPAMI* (Xu et al., 2026), *TACL* (2026) e *Findings of EMNLP* (Ploner & Akbik, 2026) confirmam que variantes da família LoRA respondem por aproximadamente 70% de todas as inovações metodológicas no PEFT moderno.  
Toda a história do ajuste fino divide-se em três ondas tecnológicas. A primeira onda (2018–2022) resolveu o problema da explosão de parâmetros, progredindo do descongelamento camada a camada e adaptadores de gargalo (*bottleneck adapters*) conectáveis à reparametrização linear com latência zero na inferência (LoRA) e ao alinhamento às preferências humanas via RLHF/PPO. A segunda onda (2023–2024) superou a barreira de VRAM e a lacuna de otimização em relação ao ajuste fino completo por meio da quantização em 4 bits (QLoRA), alocação adaptativa de posto (AdaLoRA), decomposição de pesos em magnitude e direção (DoRA), inicialização espectral (PiSSA, OLoRA), projeção de gradientes (GaLore) e eliminação de modelos de recompensa ou crítico (DPO, ORPO, SimPO, GRPO). A terceira onda (2025–2027) deslocou o centro de gravidade do simples ajuste fino supervisionado (SFT) para o aprendizado por reforço em recompensas verificáveis para raciocínio (RLVR: DeepSeek-R1, DAPO), treinamento nativo em hardware de 4 bits (NVFP4, MXFP4), composição dinâmica de microadaptadores (MoE-LoRA, LoRA Soups), codesign de compressão do cache KV e filtragem econômica rigorosa na qual atualizações de pesos são combinadas com evolução automatizada de prompts (DSPy + GEPA).

## **Classificação das Abordagens de Ajuste Fino**

Nos metalevantamentos de 2023–2026, a divisão clássica tripartida do PEFT (métodos aditivos, seletivos e de reparametrização) foi expandida para sete classes funcionais, passando a abranger também a otimização de memória de gradientes, o treinamento consciente de quantização, o alinhamento de políticas e a composição de adaptadores.

| Classe de Abordagem | Mecanismo Central | Técnicas Representativas | Fração de Parâmetros Treináveis | Latência na Inferência | Compromisso Principal (*Trade-off*) |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **1. Ajuste Fino Completo e Projeção de Gradientes** | Atualização de todos os pesos $W \in \mathbb{R}^{d \times k}$ diretamente ou via projeção de baixo posto dos gradientes e estados do otimizador | ULMFiT (2018), GaLore (2024), Q-GaLore (2024), GRASS (2026) | 100% (atualização de posto completo) | Zero | Expressividade máxima sem teto de baixo posto, porém maior risco de esquecimento catastrófico |
| **2. Métodos Aditivos (Módulos e Soft Prompts)** | Injeção de novas camadas sequenciais/paralelas ("gargalos") ou prefixos contínuos treináveis com a base congelada | Adaptadores de Houlsby / Pfeiffer (2019), Prefix-Tuning (2021), Prompt Tuning (2021), MAM / UniPELT (2022), (IA)³ (2022) | 0,02–6,0% | Desaceleração de 20–60% (exceto (IA)³) | Alta modularidade, mas maior latência na inferência e consumo da janela de contexto para prefixos |
| **3. Métodos Seletivos e Esparsos** | Descongelamento de um subconjunto restrito de pesos existentes ou treinamento de máscaras esparsas nos domínios espacial ou wavelet | Diff Pruning (2020), BitFit (2021), FishMask (2021), SHiRA (2024), WaveFT (2026) | 0,01–0,5% | Zero (após adição) | Capaz de formar atualizações de posto completo (WaveFT), mas gradientes esparsos são mais difíceis de vetorizar em hardware |
| **4. Reparametrização (Família LoRA)** | Aproximação da atualização de peso $\Delta W$ como produto de matrizes de baixo posto, decomposição de norma ou bases espectrais | LoRA (2021), AdaLoRA (2023), VeRA (2023), rsLoRA (2023), DoRA (2024), PiSSA (2024), LoRA+ (2024), HiRA (2025), LR-LoRA (2026) | 0,01–1,5% | Zero (após fusão $W_0 + \Delta W$) | Equilíbrio ótimo entre qualidade e velocidade; alta sensibilidade à taxa de aprendizado e à escolha de módulos (all-linear) |
| **5. Ajuste Fino Consciente de Quantização (Q-PEFT / FP4 QAT)** | Armazenamento da base em 2–4 bits com desquantização em tempo real (NF4) ou multiplicações matriciais nativas em 4 bits (NVFP4/MXFP4) | QLoRA (2023), LoftQ (2023), QA-LoRA (2023), QDoRA (2024), QPiSSA (2024), IR-QLoRA (2024), QATFactory / NVFP4 (2025–2026) | 0,1–1,5% (ou 100% em QAT) | Zero (com FP4 nativo ou QA-LoRA) | Economia de até 75–79% de VRAM, embora no QLoRA clássico fundir diretamente um adaptador de 16 bits em uma base de 4 bits perca precisão |
| **6. Alinhamento de Preferências e Pós-Treinamento com RL** | Otimização de políticas sobre preferências pareadas, feedback binário ou verificadores determinísticos (RLVR) | RLHF/PPO (2022), DPO (2023), GRPO (2024), ORPO (2024), SimPO (2024), RLOO (2024), DAPO (2025), GDPO (2026) | Modelo completo ou LoRA (até $r = 1$) | Zero | RL generaliza melhor para raciocínio complexo do que SFT (que tende a memorizar), mas requer controle de entropia |
| **7. Composição, Fusão e Evolução de Prompts** | Combinação de adaptadores independentes no espaço de pesos (fusão), roteamento por token (MoE-LoRA) ou compilação evolutiva de instruções | TIES-Merging (2023), DARE (2023), LoRA Soups / CAT (2024), HydraLoRA (2024), MoLoRA (2025), DSPy + GEPA (2025–2026) | 0% (fusão / GEPA) ou pequeno roteador | Zero a mínima | Mitiga conflitos entre tarefas ("efeito gangorra") e frequentemente substitui o treinamento de pesos em conjuntos de dados pequenos |

O significado prático dessa classificação é governado por três gargalos sistêmicos do treinamento de redes neurais: a pegada de memória dos estados do otimizador, a memória dos pesos-base e das ativações durante a retropropagação, e a latência de atendimento (*serving*). Em estudos iniciais de 2019–2021, a redução na contagem de parâmetros treináveis era frequentemente equiparada a economias proporcionais de memória de GPU. Contudo, auditorias empíricas em larga escala de Lialin et al. (2023) e análises de ativações de Zhang et al. (2023) mostraram que essa relação é não linear: mesmo quando 99,5% dos pesos da rede-base estão congelados, a retropropagação através dos adaptadores ainda exige o armazenamento das ativações intermediárias, enquanto a própria base congelada de 65B parâmetros em formato de 16 bits ocupa cerca de 130 GB. Foi a remoção sequencial desses gargalos — primeiro os estados do otimizador, depois o armazenamento dos pesos-base, em seguida as ativações e, por fim, a qualidade do raciocínio — que ditou toda a lógica cronológica do desenvolvimento da área.

## **2018–2019: Aprendizado por Transferência Universal e os Primeiros Adaptadores Aditivos**

### **2018: ULMFiT e o Nascimento do Ajuste Fino Estável de Modelos de Linguagem**

Antes de 2018, o aprendizado por transferência no processamento de linguagem natural (PLN) restringia-se em grande medida à transferência de embeddings estáticos de palavras na primeira camada de uma rede. O **ULMFiT** (*Universal Language Model Fine-Tuning*, Howard & Ruder, ACL 2018) demonstrou que um modelo de linguagem pré-treinado pode passar por ajuste fino de ponta a ponta e de forma estável em uma tarefa-alvo sem esquecimento catastrófico. Os autores formularam um protocolo em três estágios (pré-treinamento em domínio geral → ajuste fino do modelo de linguagem em textos do domínio → ajuste fino do classificador) e introduziram três técnicas algorítmicas que se tornaram prática padrão:

> 1. **Ajuste Fino Discriminativo (*Discriminative Fine-Tuning*).** Como as camadas inferiores capturam características linguísticas gerais enquanto as camadas superiores codificam semântica de domínio, os parâmetros $\theta$ são particionados em camadas $\{\theta^1, \dots, \theta^L\}$ com taxas de aprendizado geometricamente decrescentes:
>
> $$\theta_t^l = \theta_{t-1}^l - \eta^l \cdot \nabla_{\theta^l} J(\theta), \qquad \eta^{l-1} = \frac{\eta^l}{2.6}$$
>
> O divisor 2,6 ajustado empiricamente protege as representações fundamentais das camadas inferiores contra degradação.  
> 2. **Taxas de Aprendizado Triangulares Inclinadas (*Slanted Triangular Learning Rates*, STLR).** A taxa de aprendizado $\eta_t$ primeiro sobe linearmente ao longo de uma fração $\text{cut\_frac}$ das iterações (tipicamente 0,1 do total de passos $T$) e depois decai suavemente com uma razão mínimo-para-máximo $\text{ratio}$ (tipicamente 32):
>
> $$\text{cut} = \lfloor T \cdot \text{cut\_frac} \rfloor, \quad p = \begin{cases} t / \text{cut}, & \text{if } t < \text{cut} \\ 1 - \dfrac{t - \text{cut}}{\text{cut} \cdot (\text{cut\_frac}^{-1} - 1)}, & \text{otherwise} \end{cases}, \quad \eta_t = \eta_{\max} \cdot \frac{1 + p \cdot (\text{ratio} - 1)}{\text{ratio}}$$
>
> Esse cronograma estabeleceu o padrão para os cronogramas modernos de taxa de aprendizado com aquecimento seguido de decaimento (*warmup-plus-decay*).  
> 3. **Descongelamento Gradual (*Gradual Unfreezing*).** Durante o estágio de classificação, o treinamento começa apenas com a camada final descongelada, após o que uma camada inferior adicional é descongelada a cada época.

Em seis benchmarks de classificação de texto, o ULMFiT reduziu as taxas de erro em 18–24% (incluindo 23,7% no AG News) e, com apenas 100 exemplos rotulados, igualou a qualidade do treinamento do zero em um conjunto de dados 100× maior.

### **2019: Adaptadores Aditivos de Houlsby (Adaptadores de Gargalo)**

À medida que a indústria migrou para transformers (BERT, GPT-2), verificou-se que o ajuste fino completo produzia um checkpoint separado de vários gigabytes de pesos para cada tarefa. Em 2019, Neil Houlsby e coautores (ICML 2019) introduziram o **Adapter Tuning** (adaptadores de Houlsby, *AdapterH*) — o primeiro método PEFT sistemático para arquiteturas transformer.  
Todos os pesos originais da rede são congelados, e módulos compactos com arquitetura de gargalo (*bottleneck*) e conexão residual são inseridos após as subcamadas de autoatenção e FFN:  

$$h_{\text{out}} = h + f(h W_{\text{down}}) W_{\text{up}}$$

em que a matriz $W_{\text{down}} \in \mathbb{R}^{d \times r}$ comprime a representação oculta $h \in \mathbb{R}^d$ na dimensão $r \ll d$, $f(\cdot)$ é uma ativação não linear e $W_{\text{up}} \in \mathbb{R}^{r \times d}$ restaura a dimensionalidade. A inicialização próxima de zero dos pesos do adaptador garante que, na partida, o bloco se comporte quase como um mapeamento identidade. Treinando 0,1–6% dos parâmetros, os adaptadores de Houlsby igualaram o ajuste fino completo. Uma variante mais enxuta, **AdapterP** (Pfeiffer et al., 2020/2021), manteve apenas um adaptador após a FFN e a LayerNorm. No entanto, análises comparativas subsequentes expuseram duas desvantagens sérias da família: o AdapterP ficou atrás do AdapterH em até 15 pontos percentuais à medida que a escala do modelo cresceu, e a inserção sequencial de camadas aumentou a latência na inferência em 20–60%.

## **2020: Adaptação Esparsa e a Hipótese da Baixa Dimensionalidade Intrínseca**

Em 2020, surgiram duas novas direções: atualizações esparsas seletivas de pesos existentes e uma justificativa teórica para comprimir o espaço de adaptação. No **Diff Pruning** (Guo et al., ACL 2020/2021), os pesos atualizados são escritos como $\theta = \theta_0 + \delta$, onde uma aproximação diferenciável da norma $L_0$ é imposta ao vetor delta $\delta$ por meio de máscaras estocásticas:

$$\min_{\delta} \; \mathcal{L}(\theta_0 + \delta) + \lambda \|\delta\|_0$$

Embora apenas cerca de 0,5% dos parâmetros sejam modificados após o treinamento, o próprio treinamento exige o armazenamento de máscaras densas e gradientes de dimensão completa (até 200% da contagem de parâmetros-base), limitando sua adoção prática. Nesse mesmo ano, Zhao et al. (EMNLP 2020) demonstraram desempenho competitivo aprendendo máscaras binárias sobre modelos de linguagem congelados.  
O avanço teórico fundamental do ano foi o artigo de Aghajanyan et al. **"Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning"** (2020 / ACL 2021). Otimizando um vetor compacto $\theta^d \in \mathbb{R}^d$ projetado no espaço completo de pesos $\mathbb{R}^D$ por meio da transformada Fastfood ($\theta^D = \theta_0^D + P(\theta^d)$ — o esquema Intrinsic SAID), os autores mediram a dimensionalidade intrínseca $d_{90}$ (os graus mínimos de liberdade necessários para atingir 90% da qualidade do ajuste fino completo). Para o RoBERTa-base (125M de parâmetros), $d_{90}$ foi de apenas 896 parâmetros (contra 0,3M no LoRA subsequente), e quanto maior a escala de pré-treinamento de um modelo, *menor* se tornava sua dimensionalidade intrínseca em tarefas downstream. Essa lei preparou diretamente o caminho para o avanço conceitual de 2021.

## **2021: A Revolução LoRA, Ajuste Fino Seletivo e Soft Prompts**

### **LoRA (Low-Rank Adaptation, Hu et al.)**

Em junho de 2021, pesquisadores da Microsoft Research publicaram o **LoRA** (ICLR 2022), que se tornou o padrão de referência para o ajuste fino eficiente em parâmetros. Transpondo a hipótese da baixa dimensionalidade intrínseca para o *incremento* $\Delta W$ de cada matriz linear $W_0 \in \mathbb{R}^{d \times k}$ de um transformer, o LoRA congela $W_0$ e representa a atualização como o produto de duas matrizes de baixo posto $B \in \mathbb{R}^{d \times r}$ e $A \in \mathbb{R}^{r \times k}$ com $r \ll \min(d, k)$:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x$$

Aqui $\alpha$ é um hiperparâmetro de escala (frequentemente fixado em 16/32 ou definido proporcionalmente ao posto como $\alpha = 2r$) que estabiliza a magnitude da atualização conforme $r$ varia.  
A inicialização é projetada para que o treinamento comece idêntico ao modelo-base: $A$ é preenchida com ruído gaussiano aleatório (ou distribuição uniforme de Kaiming na biblioteca PEFT da Hugging Face) e $B$ estritamente com zeros, produzindo $\Delta W = BA = 0$ no passo zero. Sua principal vantagem de engenharia foi a linearidade da transformação: uma vez concluído o treinamento, o adaptador dobra-se matematicamente para dentro dos pesos-base:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

proporcionando **sobrecarga zero na inferência** — o modelo executa exatamente com a mesma latência da rede original. Sob a perspectiva da dinâmica de otimização, os gradientes em relação às matrizes do adaptador assumem a forma:

$$\nabla_A \mathcal{L} = \frac{\alpha}{r} B^\top (\nabla_W \mathcal{L}), \qquad \nabla_B \mathcal{L} = \frac{\alpha}{r} (\nabla_W \mathcal{L}) A^\top$$

Para uma taxa de aprendizado pequena $\eta$, a mudança efetiva da matriz por iteração aproxima-se de $\Delta W_{t+1} - \Delta W_t \approx -\eta \left(\frac{\alpha}{r}\right)^2 (B_t B_t^\top \nabla_W \mathcal{L} + \nabla_W \mathcal{L} A_t^\top A_t)$, o que significa que o LoRA atua matematicamente como um compressor implícito dos gradientes completos da camada-base.  
No GPT-3 175B, aplicar LoRA ($r = 4$ nas projeções $W_q, W_v$) reduziu os parâmetros treináveis em 10.000× (para 4,7M, aproximadamente 0,003–0,01% da base), diminuiu a VRAM de treinamento em 3× (de 1,2 TB para 350 GB), encolheu o tamanho do checkpoint de 350 GB para 35 MB (permitindo que 100 adaptadores especializados coubessem em 354 GB em vez de 35 TB) e acelerou o treinamento em cerca de 25% (a vazão na V100 subiu de 32,5 para 43,1 tokens/s). Ao mesmo tempo, no MNLI-matched, o LoRA alcançou 91,7% contra 89,5% do ajuste fino completo.

### **Direções Paralelas em 2021: BitFit, Prefix/Prompt Tuning, Compacter e FishMask**

Nesse mesmo ano surgiram ramos alternativos de PEFT que obtinham adaptação sem fatoração matricial de pesos. O **BitFit** (Ben-Zaken et al., 2021 / ACL 2022) mostrou que descongelar unicamente os vetores de viés (*bias*) — aproximadamente 0,05–0,1% dos parâmetros — alcança resultados competitivos em NLU. O **Prefix-Tuning** (Li & Liang, 2021) prefixou vetores de prefixo contínuos treináveis $P_K, P_V \in \mathbb{R}^{l_p \times d}$ às chaves e aos valores de cada camada de atenção — $\text{Attn}(Q, [P_K; K], [P_V; V])$ — usando uma rede MLP auxiliar durante o treinamento para estabilizar a convergência. O **Prompt Tuning** (Lester et al., 2021) simplificou essa ideia para "soft tokens" apenas na entrada da rede (~0,1% dos parâmetros), mostrando que a lacuna em relação ao ajuste fino completo desaparece acima de 10B de parâmetros, enquanto o **P-Tuning** (Liu et al.) adicionou posicionamento flexível de prompts com um codificador LSTM. Por fim, o **Compacter** (Karimi Mahabadi et al., 2021) comprimiu adaptadores para 0,05–0,07% dos parâmetros via produtos de Kronecker hipercomplexos, e o **FishMask** (Sung et al., 2021) utilizou uma aproximação diagonal da matriz de informação de Fisher para treinar seletivamente os 0,01–0,5% pesos mais importantes.

## **2022: Unificação do PEFT, Escalonamento de Ativações e o Nascimento do RLHF**

### **Uma Visão Unificada do PEFT, (IA)³, DyLoRA e Produtos Tensoriais**

Em 2022, **Towards a Unified View of Parameter-Efficient Transfer Learning** (He et al., ICLR 2022) unificou adaptadores, Prefix-Tuning e LoRA em uma formulação matemática comum que modifica estados ocultos via $h \leftarrow h + s \cdot \Delta h$. Isso levou a arquiteturas híbridas como o **MAM Adapter** (combinando adaptadores paralelos escalonados na FFN com prefixos na atenção; 0,5% de parâmetros) e o **UniPELT** (Mao et al., ACL 2022; combinação com portas de LoRA, prefixos e adaptadores; 1,0% de parâmetros), embora testes independentes posteriormente tenham revelado sensibilidade elevada a hiperparâmetros sob regimes com restrição de recursos.  
Concomitantemente, surgiram três importantes mecanismos alternativos de parametrização. O **(IA)³** (*Infused Adapter by Inhibiting and Amplifying Inner Activations*, Liu et al., NeurIPS 2022) substituiu adaptadores matriciais por reescalonamento elemento a elemento de ativações por meio de três vetores aprendidos $l_k, l_v, l_{\text{ff}}$:

$$\text{Attn}(Q, l_k \odot K, l_v \odot V), \qquad \text{FFN}(x) = (l_{\text{ff}} \odot \gamma(x W_1)) W_2$$

Usando apenas 0,02% dos parâmetros, o (IA)³ demonstrou que o PEFT de poucos exemplos (*few-shot*) supera o aprendizado em contexto (*in-context learning*) em precisão, sendo substancialmente mais barato na inferência. O **DyLoRA** (Valipour et al., 2022) introduziu o truncamento estocástico de posto (análogo ao Nested Dropout), treinando um único par $(A, B)$ simultaneamente ao longo de um intervalo de postos $b \in [1, r_{\max}]$ sem novas execuções. Expressividade algébrica adicional veio do **LoHa** (produto de Hadamard de fatores de baixo posto) e do **KronA** (produto de Kronecker, 0,07% dos parâmetros).

### **InstructGPT e a Ascensão do RLHF/PPO**

Em 2022, o próprio objetivo do ajuste fino passou por uma mudança radical. O estudo **InstructGPT** da OpenAI (Ouyang et al., 2022) demonstrou que o ajuste fino supervisionado (SFT) por si só é insuficiente para seguir intenções complexas do usuário, estabelecendo o pipeline de **RLHF** (*Reinforcement Learning from Human Feedback*) em três estágios:

> 1. **Ajuste Fino Supervisionado (SFT)** em demonstrações de especialistas para obter uma política-base $\pi_{\text{SFT}}$.  
> 2. **Treinamento do Modelo de Recompensa** $r_\phi(x, y)$ em pares de respostas ranqueados por humanos $(y_w \succ y_l \mid x)$ sob o modelo de Bradley–Terry:
>
> $$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \right]$$
>  
> 3. **Otimização de Política via PPO (PPO-ptx):** maximização da recompensa prevista com uma penalidade KL contra o desvio em relação a $\pi_{\text{ref}} = \pi_{\text{SFT}}$ (prevenindo *reward hacking*), além de uma mistura de gradientes de pré-treinamento:
>
> $$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \Big[ r_\phi(x, y) - \beta \, \mathbb{D}_{\text{KL}}\big[\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big] \Big] + \gamma \, \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}} \big[ \log \pi_\theta(x) \big]$$

O efeito foi dramático: avaliadores humanos preferiram as saídas de um modelo InstructGPT alinhado de 1.3B em relação ao GPT-3 base de 175B. Contudo, a necessidade de manter quatro modelos pesados na memória simultaneamente (política, modelo de referência, modelo de recompensa e crítico) e a instabilidade do PPO impulsionaram uma onda de simplificações em 2023–2025.
## **2023: Quantização (QLoRA), Ranks Adaptativos (AdaLoRA), Contexto Longo, DPO e Fusão de Adaptadores**

Após o lançamento dos pesos abertos do LLaMA, 2023 trouxe avanços simultâneos em cinco frentes: alocação adaptativa de orçamento de rank, treinamento em 4 bits em uma única GPU, extensão de contexto, alinhamento por preferências sem modelo crítico e fusão de adaptadores.

### **AdaLoRA: Alocação Adaptativa de Orçamento de Rank (Zhang et al., ICLR 2023)**

O LoRA padrão atribui um rank fixo idêntico $r$ a todas as camadas e matrizes $(W_q, W_k, W_v, W_o, \text{MLP})$, embora os módulos variem acentuadamente em sua contribuição para a adaptação. O **AdaLoRA** (Zhang et al., 2023) parametriza a atualização em uma forma que imita a decomposição em valores singulares (SVD) sem exigir uma SVD exata custosa a cada passo:

$$W = W_0 + \Delta W = W_0 + P \Lambda Q$$

em que $P \in \mathbb{R}^{d_1 \times r}$ e $Q \in \mathbb{R}^{r \times d_2}$ representam os vetores singulares à esquerda e à direita, e $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_r)$ é a matriz diagonal de valores singulares. A ortogonalidade é imposta por meio de uma penalidade na função de perda:

$$\mathcal{R}(P, Q) = \|P^\top P - I\|_F^2 + \|Q Q^\top - I\|_F^2$$

A importância de cada tripleto $(P_{*, i}, \lambda_i, Q_{i, *})$ é pontuada pelo produto peso-gradiente $I(\theta) = |\theta \cdot \nabla_\theta \mathcal{L}|$. Para suprimir o ruído estocástico, são introduzidas uma sensibilidade suavizada exponencialmente $\bar{I}^{(t)}$ e uma estimativa de incerteza $U^{(t)}$:

$$\bar{I}^{(t)}(\theta) = \beta_1 \bar{I}^{(t-1)}(\theta) + (1 - \beta_1) I^{(t)}(\theta), \qquad U^{(t)}(\theta) = \beta_2 U^{(t-1)}(\theta) + (1 - \beta_2) \big| I^{(t)}(\theta) - \bar{I}^{(t)}(\theta) \big|$$

A pontuação resultante por elemento $s(\theta) = \bar{I}^{(t)}(\theta) \cdot U^{(t)}(\theta)$ é agregada por tripleto. Partindo de um rank inicial mais alto $r_{\text{init}}$, um escalonador global zera progressivamente os $\lambda_i$ menos significativos em camadas "redundantes", realocando o orçamento para blocos FFN críticos e camadas superiores de atenção. No DeBERTaV3-base (GLUE), o AdaLoRA (1.27M parâmetros) atingiu média de 89.46% contra 88.50% do LoRA (1.33M) e 88.25% do ajuste fino completo, e com um orçamento abaixo de 0.1% dos parâmetros alcançou +1.2% de F1 no SQuAD 2.0.

### **QLoRA: Democratização do Ajuste Fino em 4 Bits (Dettmers et al., NeurIPS 2023)**

Embora o LoRA tenha reduzido drasticamente a memória dos estados do otimizador, carregar o modelo base em si em BF16 continuava sendo a principal barreira. O **QLoRA** (Dettmers et al., maio de 2023) reduziu os requisitos de VRAM para ajustar um modelo de 65B de mais de 780 GB para menos de 48 GB, viabilizando o treinamento em uma única GPU sem degradar a qualidade do treinamento em 16 bits. O QLoRA apoia-se em três inovações:

> 1. **NormalFloat de 4 bits (NF4).** Um tipo de dado de 4 bits ótimo do ponto de vista da teoria da informação para pesos normalmente distribuídos $\mathcal{N}(0, \sigma^2)$. Ao contrário do INT4 uniforme, os 16 níveis de quantização do NF4 são construídos a partir de quantis da distribuição normal padrão (7 níveis negativos, 0 exato e 8 níveis positivos normalizados em $[-1, 1]$), concentrando a resolução próximo de zero:
>
> $$q_i = \frac{1}{2}\left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right)$$
>
> Os 16 níveis NF4 computados: [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0910, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0].  
> 2. **Quantização Dupla (DQ).** Com quantização por blocos de tamanho 64, as constantes de escala FP32 $c_2^{\text{FP32}}$ consomem $32 / 64 = 0.500$ bits por parâmetro. Requantizar as próprias constantes de escala em FP8 de 8 bits em blocos de 256 com constantes de segundo nível $c_1^{\text{FP32}}$ reduz a sobrecarga para $8/64 + 32/(64 \cdot 256) \approx 0.127$ bits por parâmetro — uma economia líquida de 0.373 bits por parâmetro, ou cerca de 3.03 GB para um modelo de 65B.  
> 3. **Otimizadores Paginados (Paged Optimizers).** Uso da CUDA Unified Memory para paginar automaticamente os estados do otimizador AdamW para a RAM do sistema durante picos de ativação (gradient checkpointing em sequências longas) e de volta para a VRAM no passo do otimizador.

Durante as passagens forward e backward, os pesos são desquantizados dinamicamente de NF4 para o tipo de dado de computação BF16, enquanto os gradientes de peso são computados unicamente para os adaptadores de 16 bits $L_1, L_2$:

$$Y^{\text{BF16}} = X^{\text{BF16}} \, \text{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{FP8}},\, W^{\text{NF4}}\right) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

Nas médias 5-shot de MMLU no LLaMA 7B–65B (Alpaca e FLAN v2), o QLoRA com NF4+DQ atingiu 53.1% contra 53.0% do BF16 e 52.2% do FP4, enquanto o modelo ajustado **Guanaco 65B** alcançou 99.3% da qualidade do ChatGPT no Vicuna em 24 horas em uma única GPU.  
Uma limitação crítica do QLoRA clássico continuou sendo a perda de acurácia ao fundir diretamente um adaptador de 16 bits em uma base de 4 bits (exigindo recarregar a base BF16 para a fusão), bem como a divergência no modo de 2 bits devido ao erro inicial de quantização $W - q_N(W)$. No final de 2023, surgiram duas soluções direcionadas. O **LoftQ** (Li et al., outubro de 2023 / ICLR 2024) alterna iterativamente a quantização residual e a inicialização SVD do adaptador antes do treinamento:

$$Q_t = q_N\!\left(W - A_{t-1} B_{t-1}^\top\right), \qquad (A_t, B_t) = \text{SVD}_r(W - Q_t)$$

No modo NF2 de 2 bits no DeBERTaV3-base, o LoftQ proporcionou mais de +8 p.p. no MNLI (87.3–88.0% contra 76.5–79.9% do QLoRA) e convergiu de forma confiável no CoLA (59.1–60.5), onde o QLoRA divergiu. Por sua vez, o **QA-LoRA** (Xu et al., 2023 / ICLR 2024) alinhou a dimensionalidade do adaptador aos grupos de quantização, permitindo a fusão de pesos diretamente no espaço quantizado sem retornar a FP16.

### **Outras Inovações-Chave de 2023: Ativações, Compressão, Contexto Longo, DPO e Fusão**

Em paralelo ao QLoRA e ao AdaLoRA, pesquisadores superaram outros cinco gargalos sistêmicos. O **LoRA-FA (Frozen-A)** (Zhang et al., agosto de 2023) atacou a memória de *ativação*: congelar a matriz inicializada aleatoriamente $A$ e treinar apenas $B$ exige salvar apenas a projeção comprimida $XA \in \mathbb{R}^{b \times s \times r}$ ocupando $8 b s r L$ bytes em formato de 16 bits durante a retropropagação ($\nabla_B \mathcal{L} = (XA)^\top \nabla_Y \mathcal{L}$), reduzindo o pico de VRAM no LLaMA2-7B de 55.6 GB para 42.3 GB (economia de até 1.4×). O **VeRA** (Kopiczko et al., outubro de 2023 / ICLR 2024) congelou matrizes aleatórias compartilhadas $A$ e $B$ em todas as camadas (reconstruídas a partir de uma única seed) e deixou treináveis apenas dois vetores diagonais de escala $d$ e $b$:

$$h = W_0 x + \Lambda_b B \Lambda_d A x$$

reduzindo a contagem de parâmetros de $2 L_{\text{tuned}} d_{\text{model}} r$ para $L_{\text{tuned}}(d_{\text{model}} + r)$ e encolhendo o arquivo do adaptador em 10–100× (para centenas de kilobytes). O **rsLoRA** (Kalajdzievski, novembro de 2023) eliminou o desvanecimento de gradiente em ranks altos ($r \ge 64$) substituindo o fator $\alpha / r$ pelo multiplicador estabilizado pelo rank $\alpha / \sqrt{r}$:

$$h = W_0 x + \frac{\alpha}{\sqrt{r}} (B A) x$$

viabilizando a escalabilidade ascendente eficaz da capacidade do adaptador.  
O problema da extensão da janela de contexto foi abordado pelo **LongLoRA** (Chen et al., setembro de 2023 / ICLR 2024). Para contornar a complexidade quadrática $O(n^2)$ de treinamento, o método introduziu a **atenção esparsa deslocada ($\text{S}^2\text{-Attn}$)**: as cabeças são divididas ao meio, os tokens da segunda metade são deslocados por metade do tamanho de um grupo e a atenção é computada localmente dentro dos grupos (de forma análoga ao Swin Transformer), preservando o fluxo de informação ponta a ponta. Na inferência, o modelo retorna à atenção completa padrão (compatível com FlashAttention-2). Notavelmente, os autores descobriram a necessidade de descongelar as camadas de embedding (<2% dos parâmetros) e de normalização (≤0.004%). Em 65,536 tokens, a participação da atenção nos FLOPs caiu de 72.2% para 39.4% e, em um único nó 8×A100, o contexto do LLaMA2-7B foi estendido para 100,000 tokens (perplexidade no PG-19 de 2.48–2.50 contra 2.98–3.73 do LoRA padrão).  
No alinhamento, o **DPO** (*Direct Preference Optimization*, Rafailov et al., maio de 2023) provocou uma mudança de paradigma ao eliminar tanto o modelo de recompensa quanto o laço PPO. Da maximização de recompensa regularizada por KL decorre uma expressão em forma fechada para a política ótima:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right) \implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

A substituição no modelo de Bradley–Terry cancela a função de partição $Z(x)$ e produz uma perda de classificação direta sobre pares $(y_w, y_l)$:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

Segundo replicações agregadas da indústria, o DPO se aproxima da qualidade do PPO em até 0.3 pontos no MT-Bench a um custo computacional aproximadamente 10× menor.  
Por fim, para fundir modelos e adaptadores treinados de forma independente sem interferência de ruído ou conflitos de sinal, foram introduzidos o **TIES-Merging** (Yadav et al., NeurIPS 2023) e o **DARE** (Yu et al., 2023). Operando sobre vetores de tarefa $\tau_t = \theta_t - \theta_{\text{init}}$, o TIES-Merging executa três passos: (1) **Trim** — zerar os parâmetros de menor magnitude mantendo os $k\%$ superiores (produzindo $\hat{\tau}_t$); (2) **Elect Sign** — selecionar o sinal dominante pela magnitude total $\gamma_m^p = \text{sgn}\!\left(\sum_{t=1}^n \hat{\tau}_t^p\right)$; (3) **Disjoint Merge** — calcular a média apenas dos valores não nulos $\hat{\tau}_t^p$ que correspondem ao sinal eleito, produzindo os pesos finais $\theta_m = \theta_{\text{init}} + \lambda \tau_m$. O **DARE** (*Drop And REscale*) primeiro descarta aleatoriamente uma fração $p$ dos pesos delta e reescala o restante por $\frac{1}{1-p}$, preservando a esperança matemática enquanto atenua colisões (o híbrido **DARE-TIES** tornou-se o padrão no MergeKit e no PEFT).

## **2024: Decomposição de Pesos (DoRA), Inicialização Espectral (PiSSA/OLoRA), Projeção de Gradientes (GaLore) e RL sem Crítico**

Em 2024, os desafios centrais passaram a ser fechar a lacuna na dinâmica de treinamento entre o PEFT e o ajuste fino completo, acelerar a convergência por meio de inicialização matematicamente fundamentada, viabilizar a otimização de rank completo em GPUs de consumo e eliminar modelos críticos volumosos.

### **DoRA: Decomposição de Pesos em Magnitude e Direção (Liu et al., ICML 2024 Oral)**

No **DoRA** (*Weight-Decomposed Low-Rank Adaptation*, ICML 2024 Oral — 1.5% de aceitação), a NVIDIA Research descobriu a causa raiz da divergência entre as dinâmicas do LoRA e do ajuste fino completo. Decompondo uma matriz de pesos $W \in \mathbb{R}^{d \times k}$ em um vetor de magnitude $m \in \mathbb{R}^{1 \times k}$ e um componente direcional $V \in \mathbb{R}^{d \times k}$, eles estabeleceram que, sob ajuste fino completo, as atualizações de magnitude e direção exibem **correlação negativa** (a rede pode rotacionar sutilmente a direção sem alterar bruscamente a norma), ao passo que no LoRA clássico elas estão ligadas por **correlação positiva**, restringindo a acurácia do ajuste fino granular.  
O DoRA desacopla explicitamente esses dois graus de liberdade:

$$W' = m \cdot \frac{V + \Delta V}{\|V + \Delta V\|_c} = m \cdot \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}$$

em que $\|\cdot\|_c$ é a norma vetorial $L_2$ por coluna, $m$ é inicializado com $\|W_0\|_c$ e treinado diretamente (adicionando apenas ~0.01% de parâmetros), e o LoRA cuida apenas do deslocamento direcional. Para evitar sobrecarregar a memória com um grafo backward através da norma do denominador, $C = \|V'\|_c$ é desacoplado do grafo de gradientes (gradient detachment) com perda desprezível de acurácia. Após o treinamento, $W'$ é dobrado em uma única matriz com latência zero de inferência.  
Em oito benchmarks de raciocínio de senso comum, o DoRA superou o LoRA em toda a família LLaMA: +3.7 p.p. no LLaMA-7B (78.4% contra 74.7%), +1.0 p.p. no LLaMA-13B (81.5% contra 80.5%), +2.1 p.p. no LLaMA2-7B (79.7% contra 77.6%) e +4.4 p.p. no LLaMA3-8B (85.2% contra 80.8%). O ganho é especialmente pronunciado em ranks ultrabaixos: em $r = 4$, o DoRA retém 61.89% de acurácia contra 39.49% do LoRA e, em $r = 8$, atinge 77.96% contra 40.74%. Combinar o DoRA com quantização da base em 4 bits (**QDoRA**) permitiu superar o QLoRA em hardware restrito.

### **LoRA+: Assimetria da Taxa de Aprendizado (Hayou et al., ICML 2024)**

A análise do LoRA sob a teoria de largura infinita ($\mu\text{P}$, Tensor Programs; Hayou et al., fevereiro de 2024) mostrou que, devido aos formatos transpostos de $A \in \mathbb{R}^{r \times n}$ e $B \in \mathbb{R}^{n \times r}$, uma única taxa de aprendizado $\eta_A = \eta_B$ produz uma dinâmica subótima de aprendizado de características em redes largas. Manter atualizações de características de ordem $\Theta(1)$ quando $n \to \infty$ exige escalonamento assimétrico:

$$\eta_A = \Theta(n^{-1}), \qquad \eta_B = \Theta(1) \implies \eta_B = \lambda \eta_A, \quad \lambda \gg 1$$

Na prática, escolher um multiplicador fixo $\lambda > 1$ (em torno de 16 em configurações típicas de LLMs) acelera a convergência em até 2× e melhora a acurácia em 1–2% a custo adicional zero de memória ou computação.

### **Inicialização Espectral e Bases Alternativas: PiSSA, OLoRA, EVA, IR-QLoRA e FourierFT**

Em 2024, vários artigos mostraram simultaneamente que substituir a inicialização aleatória de $(A, B)$ por uma decomposição estrutural da matriz base ou das ativações acelera drasticamente a convergência. O **PiSSA** (*Principal Singular Values and Singular Vectors Adaptation*, Meng et al., NeurIPS 2024) realiza uma SVD rápida de $W = U \Sigma V^\top$, colocando os $r$ principais componentes singulares nas matrizes treináveis $B$ e $A$ e a "cauda" no resíduo congelado $W^{\text{res}}$:

$$W = W^{\text{pri}} + W^{\text{res}}, \qquad B = U_{[:, :r]} \Sigma_{[:r, :r]}^{1/2}, \quad A = \Sigma_{[:r, :r]}^{1/2} V_{[:, :r]}^\top, \quad W^{\text{res}} = W - B A$$

Esse esquema adapta as direções principais dos pesos base desde o primeiro passo. Na variante de 4 bits **QPiSSA**, é o resíduo $W^{\text{res}}$ que é quantizado para NF4, reduzindo o erro de quantização em 19–20% em média (e até 49% nas projeções key do LLaMA-3-70B), elevando a acurácia do LLaMA-3-70B no GSM8K de 81.73% (QLoRA) para 86.05%. O método intimamente relacionado **OLoRA** (Büyükakyüz, junho de 2024) substitui a SVD por uma fatoração QR fina rápida $W = QR$ ($B = Q_{[:, :r]}$, $A = R_{[:r, :]}$, $W_{\text{res}} = W - sBA$), melhorando o condicionamento dos gradientes a um custo único mínimo de inicialização.  
Na adaptação ciente de quantização de 2024, ao lado de LoftQ e QA-LoRA, destacou-se o **IR-QLoRA** (Qin et al., 2024), ao minimizar a perda de informação sob quantização de 4 bits preservando a entropia e as estatísticas da distribuição de pesos junto aos adaptadores de baixo rank. A inicialização dependente de dados avançou com o **EVA** (Paischer et al., 2024 — SVD das ativações de entrada com alocação de rank por variância explicada) e o **CorDA** (Yang et al., 2024 — modo de adaptação acelerada IPM e modo de preservação de conhecimento KPM). Para além dos produtos matriciais, o **FourierFT** (Gao et al., ICML 2024 — aprendizado de coeficientes esparsos de 2D-DFT, superando o LoRA no LLaMA2-7B com 0.064M parâmetros em vez de 33.5M) e o **RED** (*Representation Editing* — escalonamento e deslocamento diretos de vetores ocultos $h_2 = l_{\text{scaling}} \odot h_1 + l_{\text{bias}}$) abriram caminhos não matriciais.

### **GaLore e Q-GaLore: Treinamento de Rank Completo via Projeção de Gradientes (Zhao et al., ICML 2024)**

O **GaLore** (*Gradient Low-Rank Projection*, Zhao et al., março de 2024) moveu a aproximação de baixo rank dos pesos para os *gradientes*, mostrando que a matriz de gradientes $G_t = -\nabla_W \phi_t(W_t) \in \mathbb{R}^{m \times n}$ ($m \le n$) torna-se de baixo rank durante o treinamento. A cada $T$ passos, um projetor ortogonal $P_t = U_{[:, :r]} \in \mathbb{R}^{m \times r}$ é computado via SVD do gradiente; os momentos do Adam $(M_t, V_t)$ são então mantidos no espaço compacto $\mathbb{R}^{r \times n}$, e o passo resultante é projetado de volta para o espaço completo de pesos:

$$R_t = P_t^\top G_t, \qquad N_t = \text{AdamUpdate}(R_t), \qquad W_{t+1} = W_t + \eta \alpha \, P_t N_t$$

Como o subespaço $P_t$ alterna periodicamente, a atualização cumulativa em $W$ permanece de rank completo. A memória total para pesos e estados do otimizador é $(mn + mr + 2nr)$ contra $(mn + 3mr + 3nr)$ do LoRA. Combinado com Adam de 8 bits e atualizações de pesos por camada, o **GaLore de 8 bits** reduziu a VRAM do pré-treinamento do LLaMA-7B no C4 de 58 GB para 22.0 GB (−63.3% de memória total e −82.5% de memória do otimizador), cabendo o treinamento de rank completo de 7B em uma única RTX 4090 de consumo (24 GB) com perplexidade de validação de ~14.6–15 ao longo de 20B de tokens. Seu sucessor quantizado **Q-GaLore** (projeção INT4 e adaptação de rank por camada) treinou o LLaMA-7B do zero em uma única RTX 4060 Ti (16 GB).

### **RL sem Crítico e Alinhamento sem Modelo de Referência: GRPO, RLOO, ORPO, SimPO e KTO**

Em 2024, um afastamento sistêmico do custoso esquema PPO-RLHF desdobrou-se em duas direções. No RL online, o **DeepSeekMath** (Shao et al., fevereiro de 2024) introduziu o **GRPO** (*Group Relative Policy Optimization*), removendo completamente o modelo crítico e economizando cerca de 40% de memória de GPU. Para cada prompt $q$, um grupo de $G$ saídas $\{o_1, \dots, o_G\}$ com recompensas $\{r_1, \dots, r_G\}$ é amostrado da política antiga $\pi_{\theta_{\text{old}}}$, e a vantagem de cada token na resposta $o_i$ é definida pela padronização intragrupo:

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

O objetivo do GRPO combina o substituto recortado (clipped surrogate) do PPO com um estimador não enviesado garantidamente não negativo da divergência KL sobre os tokens amostrados:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\Big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$

em que $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ e $\mathbb{D}_{\text{KL}} \approx \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$. O método relacionado **RLOO** (*REINFORCE Leave-One-Out*, Ahmadian et al., 2024) estima a vantagem por meio de uma linha de base *leave-one-out* sobre os outros $G-1$ rollouts do grupo: $\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j$.  
No alinhamento offline, três novos métodos eliminaram a necessidade de armazenar um modelo de referência $\pi_{\text{ref}}$ e mitigaram o viés de comprimento do DPO. O **ORPO** (Hong et al., EMNLP 2024) fundiu o SFT e o alinhamento em uma única função de perda monolítica por meio de razões de chances (odds ratios) $\text{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$:

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w \mid x) - \lambda \log \sigma\!\left( \log \frac{\text{odds}_\theta(y_w \mid x)}{\text{odds}_\theta(y_l \mid x)} \right)$$

O Mistral-ORPO-$\beta$ (7B) atingiu 12.20% no AlpacaEval 2.0 e 7.32 no MT-Bench em um único estágio. O **SimPO** (Meng et al., NeurIPS 2024) definiu a recompensa implícita como log-probabilidade *normalizada pelo comprimento* com uma margem alvo $\gamma > 0$:

$$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]$$
  
No Gemma-2-9B-it, uma única iteração do SimPO elevou a taxa de vitórias controlada por comprimento no AlpacaEval 2.0 de 51.1% para 74.6% com respostas mais concisas. Em paralelo, o **KTO** (Ethayarajh et al., 2024) adaptou a teoria da perspectiva de Kahneman–Tversky para o treinamento em sinais binários não pareados ("bom" / "ruim").

### **Composição de Habilidades: LoRA Soups (CAT) e MoE-LoRA**

Para superar o "efeito gangorra" no treinamento multitarefa, a composição modular de adaptadores ganhou destaque em 2024. O **LoRA Soups** (Prabhakar et al., outubro de 2024) introduziu a concatenação aprendível por camada **CAT** ($\Delta W^{(\ell)} = \sum_{i=1}^M \alpha_i^{(\ell)} B_i^{(\ell)} A_i^{(\ell)}$), em que os coeficientes $\alpha_i^{(\ell)}$ são ajustados em uma época em uma fatia de calibração (5% dos conjuntos de treinamento) com os adaptadores congelados, eliminando a interferência cruzada $B_i A_j$. Os autores apontaram uma limitação: os experimentos cobriram a composição binária de duas habilidades e, em um teste de robustez com três formatos de prompt, a mistura clássica de dados (DATA-MIX) ainda superou os métodos de fusão. No ramo dinâmico, o **MoELoRA** e o **HydraLoRA** (Tian et al., 2024) combinaram uma matriz de compressão compartilhada $A$ com múltiplas matrizes de expansão especializadas $B_i$ comutadas por um roteador treinável.
## **2025: A Era do Raciocínio RLVR (DeepSeek-R1, DAPO), "LoRA Without Regret" e Evolução de Prompts (GEPA)**

Em 2025, consolidou-se a transição do SFT imitativo (que memoriza predominantemente padrões do conjunto de treinamento) para o aprendizado por reforço com recompensas verificáveis (**RLVR**), que impulsiona a generalização das habilidades de raciocínio.

### **DeepSeek-R1 e DAPO: Estabilizando o Fine-Tuning por RL em Larga Escala**

Em janeiro de 2025, o lançamento do **DeepSeek-R1** (arXiv:2501.12948) demonstrou que aplicar GRPO com verificadores determinísticos (verificação de expressões matemáticas, testes unitários de código, validação formal de esquemas) eleva a acurácia na olimpíada de matemática AIME de 15,6% para 71,0%, induzindo autoverificação e revisão de conclusões intermediárias.  
Nas reproduções abertas no Qwen2.5-32B, o GRPO ingênuo atingiu um teto de 30 pontos no AIME 2024 contra 47 para o DeepSeek-R1-Zero-Qwen-32B. Em março de 2025, a ByteDance Seed e a Universidade Tsinghua introduziram o **DAPO** (*Decoupled Clip and Dynamic sAmpling Policy Optimization*, Yu et al., 2025), identificando quatro causas de falha e fornecendo correções exatas:

> 1. **Clipping Assimétrico (Clip-Higher).** Sob $\varepsilon = 0.2$ simétrico, um token de alta confiança com probabilidade 0,9 pode subir para 1,08 (nunca atingindo o limite superior), enquanto um token exploratório raro com probabilidade 0,01 é cortado em 0,012, causando colapso de entropia. Desacoplar os limites para $\varepsilon_{\text{low}} = 0.2$ e $\varepsilon_{\text{high}} = 0.28$ mantém a entropia de geração próxima a 0,4 e preserva a diversidade de exploração.  
> 2. **Amostragem Dinâmica (Dynamic Sampling).** Se todas as $G$ respostas em um grupo estiverem corretas ou todas incorretas, a variância da recompensa é zero ($\hat{A}_{i,t} = 0$) e o gradiente desaparece. O DAPO reamostra os lotes até que cada grupo satisfaça a não degenerescência:
>
> $$0 < \Big| \{ o_i \mid \texttt{is\_equivalent}(a, o_i) \} \Big| < G$$
>  
> 3. **Perda em Nível de Token (Token-Level Loss).** Calcular a média da perda primeiro dentro de cada resposta ($\frac{1}{|o_i|}$) e depois ao longo do grupo ($\frac{1}{G}$) no GRPO dilui o peso dos tokens em cadeias de raciocínio longas e incentiva o inchaço em respostas erradas. O DAPO calcula a média da perda uniformemente sobre todos os tokens do grupo e desativa a penalidade KL:
>
> $$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\!\Big( \rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t} \Big) \right]$$
>  
> 4. **Modelagem Suave de Recompensa por Comprimento Excessivo (Soft Overlong Reward Shaping).** Truncar rigidamente a geração no limite $L_{\max}$ com recompensa $-1$ injeta ruído no gradiente. Uma zona de buffer linear $L_{\text{cache}}$ é introduzida (nos experimentos $L_{\max} = 20\,480$, $L_{\text{cache}} = 4\,096$):
>
> $$R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\text{cache}} \\ \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}$$

A ativação sequencial desses mecanismos elevou a pontuação do Qwen2.5-32B no AIME 2024 de 30 para 50 pontos (superando os 47 pontos do DeepSeek-R1-Zero-Qwen-32B na metade dos passos de treinamento), embora analistas observem que a ablação original cobriu apenas um único benchmark e modelo base, sem estimativas de variância entre sementes. Ainda assim, em 2026, `loss_type="dapo"` tornou-se o padrão no `GRPOTrainer` da TRL da Hugging Face.

### **"LoRA Without Regret" (Schulman & Thinking Machines Lab, Setembro de 2025)**

Em 2024, "LoRA Learns Less and Forgets Less" (Biderman et al.) documentou que a LoRA ficava atrás do fine-tuning completo em matemática e programação (onde o FFT induz perturbações de posto 10–100× maior). No entanto, em setembro de 2025, **"LoRA Without Regret"**, de John Schulman e Thinking Machines Lab, revisou esse consenso para a era de pós-treinamento. Sob GRPO em benchmarks de matemática (MATH, GSM8K), até mesmo a **LoRA de posto $r = 1$** alcançou paridade com o fine-tuning completo. Em uma replicação independente (blog da Orchestra Research, final de 2025–janeiro de 2026), a LoRA de posto 1 atingiu 56% de acurácia no passo 50 (estabilizando-se perto de 52%) com 100% de adesão ao formato, enquanto o fine-tuning completo colapsou para 0% com uma taxa de aprendizado alta e degradou de um pico de 43,8% para 33,3% com uma taxa de aprendizado baixa. A receita prática fundamental foi passar de adaptar apenas as camadas de atenção para **todas as camadas lineares** (`target_modules="all-linear"`, incluindo MLP) com uma taxa de aprendizado elevada. De acordo com estudos de caso de engenharia da NVIDIA NeMo, em dezembro de 2025 a equipe do Mind Lab escalou o GRPO com LoRA para um modelo de 1T de parâmetros em 64 GPUs H800.

### **Adaptadores de Alto Posto, Codesign de Sistemas e Evolução de Prompts (GEPA)**

Três vetores tecnológicos adicionais tomaram forma em 2025. Primeiro, métodos para superar o teto de baixo posto sem inchaço de parâmetros: **HiRA** (Huang et al., ICLR 2025) usou o produto de Hadamard elemento a elemento para gerar atualizações de alto posto, atingindo 81,42% no LLaMA2-7B contra 79,69% para DoRA e 77,61% para LoRA; **RoRA** (2025) estabilizou gradientes até o posto $r = 128$, elevando o LLaMA3-8B para 87,3% e superando a LoRA em +5,7 pp no Sheared-LLaMA-1.3B podado; **ElaLoRA** (Chang et al., 2025) combinou poda e expansão dinâmica de posto; e **LoRAM** (NeurIPS 2025 Spotlight) substituiu a custosa SVD no PiSSA por bases determinísticas de transformada discreta do seno (DST).  
Segundo, otimização algorítmica e de sistemas: **LoRAFusion** (setembro de 2025) otimizou o paralelismo de pipeline e a fusão de kernels para LoRA; **QRPO** (NeurIPS 2025) reformulou o treinamento com recompensas absolutas em regressão offline com função de partição analítica $Z_q(x) = \beta(\exp(1/\beta) - 1)$; e **LoRA on the Go (LoGo)** (novembro de 2025) permitiu a seleção dinâmica sem treinamento de adaptadores $\text{top-}k$ em tempo real por meio de normas de ativação e entropia. Terceiro, um avanço na adaptação não paramétrica: **GEPA** (*Genetic-Pareto Reflective Prompt Evolution*, Agrawal et al., 2025 / ICLR 2026) combinou reflexão em linguagem natural sobre rastros de falha com seleção de candidatos por Pareto e superou o GRPO em 6–19 pp (até 20%) usando até 35× menos rollouts em tarefas multi-hop (HotpotQA, HoVer, PUPA).

## **2026–2027: FP4 Nativo (NVFP4/MXFP4), Codesign de Cache KV, Filtragem Econômica e Fine-Tuning Local**

No final de 2026 rumo a 2027, o fine-tuning havia amadurecido em uma pilha vertical de hardware e software na qual formatos numéricos, kernels de atenção, gerenciamento de cache KV e compilação de prompts são projetados em conjunto.

### **Formato Nativo de 4 Bits: NVFP4 vs. MXFP4 e QAT/QAD Alinhados à Implantação**

A transição de hardware definidora de 2025–2027 foi a substituição da desquantização por software do QLoRA (NF4 → BF16) pela **computação nativa W4A4** em NVIDIA Blackwell (B200/B300), NVIDIA Rubin (especificações do fabricante citam até 35 PFLOPS em treinamento e 50 PFLOPS em inferência em NVFP4, 288 GB HBM4 com largura de banda declarada de até 22 TB/s e estimativas da indústria de ~20 TB/s para lotes iniciais; entregas a hyperscalers a partir do 2S 2026, aluguel amplo em nuvem em 2027) e AMD Instinct MI355X / MI455X (432 GB HBM4).  
Ambos os formatos da indústria codificam elementos individuais em E2M1 de 4 bits (1 bit de sinal, 2 bits de expoente, 1 bit de mantissa — exatamente 16 níveis $V_{\text{E2M1}} = \{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$), diferindo na granularidade de escalonamento por blocos:

> * **NVFP4 (NVIDIA):** um esquema de dois níveis — uma escala E4M3 de 8 bits por 16 pesos mais uma escala global FP32: $Q_{\text{NVFP4}}(W) \to (C_{\text{E2M1}}, s_{\text{E4M3}}^{(16)}, s_{\text{FP32}})$, resultando em 4 + 8/16 = 4,50 bits efetivos/peso. Segundo benchmarks do fabricante (NVIDIA Transformer Engine no B300, formatos de modelo 5B), o NVFP4 acelera um passo completo de treinamento em 2,03× sobre BF16 (e a multiplicação GEMM pura em 3,55×).  
> * **MXFP4 (Open Compute Project / AMD / OpenAI):** uma escala E8M0 de potência de dois em nível único ($\hat{W}_i = 2^{p_b} \cdot C_i$) por bloco de 32 pesos — 4 + 8/32 = 4,25 bits/peso. MXFP4 é o formato usado para quantizar especialistas no modelo MoE aberto da OpenAI gpt-oss-120b (117B no total, 5,1B ativos) para que caiba em 80 GB de VRAM. Na submissão da AMD ao MLPerf Training v6.1 (MI355X, receita ALTO e kernels FlyDSL), os pesos base congelados são quantizados para MXFP4 uma única vez no carregamento, enquanto o ramo LoRA é executado diretamente dentro do **epílogo do kernel GEMM**, eliminando escritas intermediárias na HBM e acelerando o treinamento do Llama 3.1 8B em 1,19× (de 86,84 para 72,94 min).

Para eliminar a queda de acurácia ao implantar pesos e ativações de 4 bits, surgiu em 2026 o **QAT/QAD/QARL Alinhado à Implantação** (framework **QATFactory**, 2026). Emular a aritmética alvo NVFP4/MXFP4/`Q4_K` permite destilação consciente de quantização (QAD) e RL (QARL) mesmo em H100s que não possuem tensor cores FP4 nativos, com exportação direta para vLLM, SGLang e llama.cpp. No Qwen3.5-9B, o QAD elevou a acurácia média de 65,4% (melhor PTQ) para 68,9% sob NVFP4 e de 56,4% para 66,0% sob MXFP4, enquanto o NVFP4 QARL entregou +2,7 pp de acurácia e aceleração de 1,23× sobre BF16 RL seguido de PTQ (embora os autores tenham observado que a LoRA de posto 16, apesar de reduzir a memória em 2,9×, não fecha totalmente a lacuna em relação ao QAD de parâmetros completos). Para reduzir o erro de quantização, o **FlipQuant** (2026) fechou 42,5% da lacuna de perplexidade entre NVFP4 e BF16 contra 13,3% do FourOverSix.

### **A Nova Onda de PEFT Expressivo e o Debate Científico de 2026**

A pesquisa de 2026 reexaminou ativamente a própria restrição de baixo posto. **WaveFT** e **SHiRA** (ICLR 2026) treinam um conjunto esparso de $p$ coordenadas aleatórias no domínio wavelet da atualização ($\Delta W = \mathcal{W}^{-1}(C)$), apoiando-se em um lema assintótico comprovado: uma matriz esparsa aleatória $n \times n$ com $p = n(\ln n + c_n)$ entradas não nulas à medida que $c_n \to \infty$ tem **posto completo** com probabilidade tendendo a 1, com latência de inferência zero após a adição. O **LR-LoRA** (2026) aplica uma não linearidade aprendível $\phi(BA)$ sobre uma base *shifted-sinc* diretamente ao produto $BA$ (adicionando apenas 0,5–1,0% de sobrecarga por passo e 0% na inferência após a fusão), alcançando 88,22% no LLaMA3-8B (170k) contra 87,05% para ElaLoRA, 85,88% para AdaLoRA e 85,24% para LoRA. O levantamento *Findings of EMNLP 2026* (Ploner & Akbik) unificou métodos de posto variável em quatro classes (crescimento, poda, realocação, pré-alocação), enquanto o **GDPO** (janeiro de 2026) introduziu a normalização desacoplada de recompensas heterogêneas para RL multiobjetivo estável.  
Um contrapeso importante a essa corrida pela complexidade foi a crítica de maio de 2026 **"Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning."** Seus autores demonstraram extrema sensibilidade da LoRA à taxa de aprendizado, mostrando que, com ajuste cuidadoso de hiperparâmetros, a LoRA padrão iguala ou supera a maioria das variantes mais recentes; a revisão do IJSRT (2026) igualmente apontou que a padronização de benchmarks ficava atrás da velocidade de publicação. A conclusão prática sóbria para 2027 é rigorosa: LoRA/DoRA *all-linear* bem ajustadas permanecem como a linha de base, e variantes especializadas são introduzidas apenas diante de um platô de validação verificado empiricamente.

### **Contexto Ultralongo, Codesign de Cache KV e Filtragem Econômica (2026–2027)**

Em contextos de 100K–1M tokens, a memória de ativação e o cache KV tornaram-se as restrições dominantes. Segundo relatos da indústria, o lançamento de março de 2026 da Unsloth com FP8 RL permitiu executar GRPO no Qwen3-8B em contexto de 110K em uma única H100 (80 GB) e QLoRA no gpt-oss até 380K tokens em uma única B200 (192 GB). Na interseção entre PEFT e compressão de cache KV (KVzip, ChunkKV, DynSplit-KV), surgiram arquiteturas híbridas: **PatchKV** (2026) compensa perdas de compressão agressiva do cache KV por meio de um patch contextual analítico nos pesos MLP durante o prefill (verificado até 170K tokens no SCBench); **Multi-LoRA Shared-A KV Caching** (2026) permite que sistemas multiagente com adaptadores diferentes compartilhem um único cache KV através de uma matriz de compressão compartilhada $A$; e motores como SGLang (roteiro do 1T 2026) e FastLibra unificaram a troca de adaptadores LoRA (incluindo camadas MoE) com o gerenciamento de blocos do cache KV.  
Em paralelo, os casos de uso de PEFT passaram por uma rigorosa filtragem econômica. A indústria afastou-se em grande medida da injeção de novos fatos nos pesos via LoRA em favor de RAG e ferramentas de agentes (em um experimento de 48 edições contrafactuais, o RAG com reindexação instantânea atingiu 95,8% de acurácia e um agente com uso de ferramentas atingiu 91,7%). Ainda assim, dois conjuntos de dados independentes de 2026 demarcam a fronteira exata entre a evolução de prompts e o fine-tuning de pesos:

> * **Em tarefas restritas com modelos pequenos (Qwen3 0.6B–4B):** um benchmark controlado de 17 tarefas (OpenReview, 2026) mostrou que o aprendizado em contexto (ICL) satura em 25–50 exemplos, enquanto além de ~50 exemplos rotulados a LoRA fundida supera tanto o ICL quanto o GEPA (sem cadeia de pensamento) em acurácia e custo total de propriedade ($C_{\text{total}}(Q) = C_{\text{setup}} + Q \cdot c_{\text{query}}$), ganhando até +66,6 pp em edição de texto e mascaramento de PII. Da mesma forma, um estudo da indústria pela Highlighter.ai (2025) sobre classificadores fechados mostrou o Qwen2.5-7B ajustado atingindo 88% de acurácia contra 31% para um modelo de fronteira via prompt.  
> * **Em tarefas agênticas multipasso e tráfego médio:** estimativas da indústria (LLM-Stats, 2026) mostram que o cache de prefixo dos provedores deslocou o ponto de equilíbrio para fine-tuning customizado de 10.000 para 50.000–100.000 requisições/dia. Consequentemente, o padrão de 2026–2027 tornou-se a cascata híbrida **BetterTogether**: assinatura declarativa DSPy → evolução de prompts GEPA/MIPROv2 (ou reflexão linear NPO) → cache de prefixo → destilação/SFT em um modelo compacto (3B–14B) → RLVR (GRPO/DAPO) → reotimização de prompts sobre os pesos atualizados (+2–5 pp, enquanto o **MetaTuner 2026** conjunto discreto-contínuo supera o BetterTogether em etapas por mais 10–17%). Estudos de caso da NVIDIA NeMo confirmam a economia: a CodeRabbit (agosto de 2026) treinou um roteador de revisão de código via LoRA SFT de posto 8 + GRPO em menos de 3 horas e \$100 (elevando a concordância de 75,8% para 80,7% pela metade do custo de inferência), e a Atlassian (novembro de 2026) realizou o fine-tuning do Nemotron 3 Nano 4B (SFT+DPO em 5 horas em 1×H200), elevando o F1 de moderação de 0,66 para 0,81 e reduzindo a latência de 740 para 350 ms.

### **PEFT no Dispositivo e Federado**

Forte alta nos preços de varejo de GPUs discretas de consumo em 2026 (segundo análises de hardware de outubro de 2026, uma RTX 5090 com MSRP de \$1.999 era vendida nos EUA a partir de \$4.300) acelerou a migração do fine-tuning local para sistemas de **memória unificada**: Apple Mac Studio com M5 Ultra (até 512 GB a 1,2 TB/s), NVIDIA DGX Spark e mini-PCs Ryzen AI Max+ 395 (128 GB a 273 e 256 GB/s, respectivamente). O **Apple MLX** (`mlx_lm.lora`) suporta nativamente LoRA, DoRA e QLoRA automático em checkpoints de 4 bits, permitindo treinar adaptadores pessoais localmente sem enviar dados para nuvens externas. Em ambientes distribuídos e clínicos, essa trajetória é complementada por protocolos de PEFT federado — **Per-FedLoRA** (separação hierárquica de representações sob heterogeneidade entre tarefas) e **FedMed-LoRA** (ramos LoRA duplos para adaptação médica com preservação de privacidade).
## **Apêndice A: Tabelas Resumo de Benchmarks**

Abaixo estão os valores empíricos verificados compilados a partir de publicações científicas primárias e comparações reproduzidas (2021–2026). Um travessão ("—") indica que a métrica estava ausente no protocolo original da tabela.

### **Tabela A1. Compreensão de Linguagem Natural (GLUE): DeBERTaV3-base e RoBERTa-base**

*Fontes: protocolos AdaLoRA / IncreLoRA / PRILoRA / PiSSA no DeBERTaV3-base (média sobre 3–5 execuções); comparação GaLore vs. LoRA no RoBERTa-base. CoLA reporta a correlação de Matthews, STS-B reporta a correlação de Pearson/Spearman, e todas as demais tarefas reportam a acurácia (%).*

| Modelo Base | Método | Parâmetros / Memória | MNLI | SST-2 | CoLA | QQP | QNLI | RTE | MRPC | STS-B | Média |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeBERTaV3-base** | Ajuste Fino Completo | 184M | 89.90 | 95.63 | 69.19 | 92.40 | 94.03 | 83.75 | 89.46 | 91.60 | **88.25** |
| **DeBERTaV3-base** | HAdapter (Houlsby) | 1.22M | 90.13 | 95.53 | 68.64 | 91.91 | 94.11 | 84.48 | 89.95 | 91.48 | **88.28** |
| **DeBERTaV3-base** | PAdapter (Pfeiffer) | 1.18M | 90.33 | 95.61 | 68.77 | 92.04 | 94.29 | 85.20 | 89.46 | 91.54 | **88.41** |
| **DeBERTaV3-base** | LoRA ($r = 8$) | 1.33M | 90.65 | 94.95 | 69.82 | 91.99 | 93.87 | 85.20 | 89.95 | 91.60 | **88.50** |
| **DeBERTaV3-base** | AdaLoRA | 1.27M | 90.76 | 96.10 | 71.45 | 92.23 | 94.55 | 88.09 | 90.69 | 91.84 | **89.46** |
| **DeBERTaV3-base** | IncreLoRA | 1.33M | 90.93 | 96.21 | 71.82 | 92.25 | 94.45 | 88.21 | 91.01 | 91.93 | **89.61** |
| **DeBERTaV3-base** | PiSSA | comparável | — | — | — | — | — | — | — | — | **89.83** |
| **DeBERTaV3-base** | PRILoRA | 1.33M | 90.75 | 96.21 | 72.79 | 92.45 | 94.44 | 89.05 | 92.49 | 91.92 | **90.01** |
| **RoBERTa-base** | Ajuste Fino Completo | 747M (memória) | 87.18 | 94.57 | 62.24 | 92.28 | 92.33 | 79.42 | 91.30 | 90.92 | **86.28** |
| **RoBERTa-base** | LoRA ($r = 4$) | 257M (memória) | 86.82 | 92.89 | 61.38 | 91.29 | 92.18 | 78.70 | 91.07 | 90.57 | **85.61** |
| **RoBERTa-base** | GaLore ($r = 4$) | 253M (memória) | 87.00 | 94.04 | 60.35 | 91.06 | 92.24 | 79.42 | 92.25 | 90.73 | **85.89** |
| **RoBERTa-base** | LoRA ($r = 8$) | 264M (memória) | 86.94 | 93.46 | 61.83 | 91.22 | 92.25 | 79.06 | 91.90 | 90.80 | **85.93** |
| **RoBERTa-base** | GaLore ($r = 8$) | 257M (memória) | 87.17 | 94.38 | 60.06 | 91.11 | 92.20 | 79.78 | 92.01 | 90.82 | **85.94** |

### **Tabela A2. Escala GPT-3 175B, QLoRA (4 bits) e Quantização Extrema de 2 Bits (LoftQ)**

*Fontes: GPT-3 175B; QLoRA 5-shot MMLU (média entre LLaMA 7B–65B no Alpaca e FLAN v2); 2-bit NF2 LoftQ vs. QLoRA no DeBERTaV3-base.*

| Experimento e Modelo | Método | Parâmetros Treináveis / Largura de Bits | Métrica Chave 1 | Métrica Chave 2 | Métrica Chave 3 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **GPT-3 175B** (WikiSQL / MNLI-m) | Ajuste Fino Completo | 175B (100%) | WikiSQL: 73.8% | MNLI-m: 89.5% | VRAM: 1.2 TB |
| **GPT-3 175B** (WikiSQL / MNLI-m) | BitFit | 14.2M | WikiSQL: 71.3% | MNLI-m: — | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | PreEmbed / PreLayer | 3.2M / 20.2M | WikiSQL: 63.1% / 70.1% | MNLI-m: 88.6% / 89.5% | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | AdapterH (Houlsby) | 40.1M | WikiSQL: 73.2% | MNLI-m: 91.5% | +latência de inferência |
| **GPT-3 175B** (WikiSQL / MNLI-m) | **LoRA** | **4.7M (0.003%)** | **WikiSQL: 73.4%** | **MNLI-m: 91.7%** | **VRAM: 350 GB (checkpoint de 35 MB)** |
| **LLaMA 7B–65B** (MMLU médio) | LoRA (base BF16) | base de 16 bits | 5-shot MMLU: 53.0% | 65B VRAM: >780 GB (FFT) | — |
| **LLaMA 7B–65B** (MMLU médio) | QLoRA (base FP4) | FP4 de 4 bits | 5-shot MMLU: 52.2% | — | — |
| **LLaMA 7B–65B** (MMLU médio) | **QLoRA (NF4 + DQ)** | **4.127 bits/peso** | **5-shot MMLU: 53.1%** | **65B VRAM: <48 GB** | **Guanaco 65B: 99.3% ChatGPT** |
| **DeBERTaV3-base** (NF2 de 2 bits) | Ajuste Fino Completo | 16 bits (100%) | MNLI-m/mm: 90.5/90.6 | CoLA: 69.2 | SQuAD F1: 92.8 |
| **DeBERTaV3-base** (NF2 de 2 bits) | QLoRA ($r = 16 / r = 32$) | NF2 de 2 bits | MNLI-m: 76.5 / 79.9 | CoLA: diverge (N.A.) | SQuAD F1: 77.6 / 80.2 |
| **DeBERTaV3-base** (NF2 de 2 bits) | **LoftQ ($r = 16 / r = 32$)** | **NF2 de 2 bits + SVD** | **MNLI-m: 87.3 / 88.0** | **CoLA: 59.1 / 60.5** | **SQuAD F1: 91.2 / 91.6** |

### **Tabela A3. Benchmark de Raciocínio de Senso Comum (8 Conjuntos de Dados) na Família LLaMA**

*Fontes: protocolo unificado de 170K de Raciocínio de Senso Comum do DoRA, RoRA, e a comparação estendida de LLaMA2-7B do SeMi-LoRA (IJCAI 2026).*

| Modelo | Método | Parâmetros | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | Média |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **ChatGPT** (referência) | — | — | 73.1 | 85.4 | 68.5 | 78.5 | 66.1 | 89.8 | 79.9 | 74.8 | **77.0** |
| **LLaMA-7B** | Prefix | 0.11% | 64.3 | 76.8 | 73.9 | 42.1 | 72.1 | 72.9 | 54.0 | 60.6 | **64.6** |
| **LLaMA-7B** | Adaptador em Série | 0.99% | 63.0 | 79.2 | 76.3 | 67.9 | 75.7 | 74.5 | 57.1 | 72.4 | **70.8** |
| **LLaMA-7B** | Adaptador Paralelo | 3.54% | 67.9 | 76.4 | 78.8 | 69.8 | 78.9 | 73.7 | 57.3 | 75.2 | **72.2** |
| **LLaMA-7B** | LoRA | 0.83% | 68.9 | 80.7 | 77.4 | 78.1 | 78.8 | 77.8 | 61.3 | 74.8 | **74.7** |
| **LLaMA-7B** | DoRA | 0.84% | 69.7 | 83.4 | 78.6 | 87.2 | 81.0 | 81.9 | 66.2 | 79.2 | **78.4** |
| **LLaMA-7B** | RoRA | 0.83% | 70.8 | 82.3 | 86.9 | 87.7 | 82.8 | 82.9 | 78.6 | 78.6 | **81.3** |
| **LLaMA-13B** | LoRA | 0.67% | 72.1 | 83.5 | 80.5 | 90.5 | 83.7 | 82.8 | 68.3 | 82.4 | **80.5** |
| **LLaMA-13B** | DoRA | 0.68% | 72.4 | 84.9 | 81.5 | 92.4 | 84.2 | 84.2 | 69.6 | 82.8 | **81.5** |
| **LLaMA-13B** | RoRA | 0.67% | 72.8 | 86.3 | 82.1 | 95.2 | 86.3 | 88.4 | 77.3 | 87.6 | **84.5** |
| **LLaMA2-7B** | VeRA ($r = 1024$) | 1M | 59.0 | 78.0 | 76.7 | 48.5 | 76.9 | 77.1 | 59.6 | 72.8 | **68.6** |
| **LLaMA2-7B** | LoRA ($r = 32$) | 56M (0.83%) | 69.8 | 79.9 | 79.5 | 83.6 | 82.6 | 79.8 | 64.7 | 81.0 | **77.6** |
| **LLaMA2-7B** | MELoRA (32×8) | 56M | 71.9 | 83.0 | 76.1 | 88.4 | 82.7 | 84.5 | 70.5 | 79.2 | **79.5** |
| **LLaMA2-7B** | SeMi-LoRA (8×4) | 14M | 67.8 | 81.2 | 77.8 | 86.6 | 84.1 | 86.1 | 71.8 | 81.2 | **79.6** |
| **LLaMA2-7B** | DoRA ($r = 32$) | 57M (0.84%) | 71.8 | 83.7 | 76.0 | 89.1 | 82.6 | 83.7 | 68.2 | 82.4 | **79.7** |
| **LLaMA2-7B** | HiRA ($r = 32$) | 56M | 71.2 | 83.4 | 79.5 | 88.1 | 84.0 | 86.7 | 73.8 | 84.6 | **81.4** |
| **LLaMA2-7B** | RoRA | 0.84% | 75.4 | 87.3 | 79.5 | 92.7 | 86.1 | 87.4 | 71.7 | 85.3 | **83.2** |
| **LLaMA3-8B** | LoRA | 0.70% | 70.8 | 85.2 | 79.9 | 91.7 | 84.3 | 84.2 | 71.2 | 79.0 | **80.8** |
| **LLaMA3-8B** | DoRA | 0.71% | 74.6 | 89.3 | 79.9 | 95.5 | 85.6 | 90.5 | 80.4 | 85.8 | **85.2** |
| **LLaMA3-8B** | RoRA | 0.71% | 76.6 | 91.7 | 82.2 | 97.4 | 87.6 | 92.5 | 82.3 | 87.8 | **87.3** |

### **Tabela A4. Benchmarks de 2024–2026: Matemática (GSM8K / AIME 2024), Adaptadores Não Lineares (LR-LoRA) e 4 Bits Nativo (NVFP4 / MXFP4)**

*Fontes: PiSSA / QPiSSA; LR-LoRA; DAPO; QATFactory (NVFP4 / MXFP4).*

| Categoria e Modelo | Métodos Comparados | Resultados Principais (Acurácia, %) |
| :---- | :---- | :---- |
| **Matemática GSM8K (LLaMA-3-70B, 4 bits)** | QLoRA vs. **QPiSSA** | QLoRA: **81.73%** → QPiSSA: **86.05%** (+4.32 p.p., −20% de erro de quantização) |
| **Matemática GSM8K (Gemma-7B, BF16)** | LoRA vs. **PiSSA** | LoRA: **74.53%** → PiSSA: **77.78%** (+3.25 p.p.) |
| **Matemática GSM8K (LLaMA-2-7B, comparação PiSSA de 4 bits)** | QLoRA vs. LoftQ vs. **PiSSA** | QLoRA: **39.80%**, LoftQ: **40.71%**, PiSSA: **49.13%** |
| **Matemática Olímpica AIME 2024 (Qwen2.5-32B)** | GRPO Ingênuo vs. **DAPO** vs. R1-Zero | GRPO: **30%**, +Filter: **36%**, +Clip-Higher: **38%**, +SoftLen: **41%**, +TokenLoss: **42%**, **DAPO Completo: 50%** (ref. DeepSeek-R1-Zero: **47%**) |
| **Aprendizado de Posto (LLaMA3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **77.14 / 81.65**, LoRA: **83.09 / 85.24**, AdaLoRA: **83.50 / 85.88**, ElaLoRA: **84.55 / 87.05**, **LR-LoRA: 85.99 / 88.22** |
| **Aprendizado de Posto (Phi-3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **78.63 / 81.40**, LoRA: **80.34 / 84.96**, AdaLoRA: **81.45 / 85.35**, ElaLoRA: **82.55 / 86.20**, **LR-LoRA: 83.90 / 87.30** |
| **NVFP4 de 4 bits nativo (Qwen3.5-9B, média dos benchmarks)** | Melhor PTQ vs. **QAD (QATFactory)** | PTQ NVFP4: **65.4%** → QAD NVFP4: **68.9%** (+3.5 p.p.) |
| **MXFP4 de 4 bits nativo (Qwen3.5-9B, média dos benchmarks)** | Melhor PTQ vs. **QAD (QATFactory)** | PTQ MXFP4: **56.4%** → QAD MXFP4: **66.0%** (+9.6 p.p.) |

### **Tabela A5. Consumo de Memória (VRAM) e Eficiência Computacional**

*Fontes: cálculo estático de VRAM (pesos + gradientes + estados do AdamW em precisão mista); LLaMA-7B GaLore; LongLoRA; benchmark do fornecedor NVIDIA Transformer Engine na B300; submissão AMD MLPerf Training v6.1 (MI355X).*

| Configuração e Escala | Método | Memória (VRAM) | Velocidade / Aceleração | Notas |
| :---- | :---- | :---- | :---- | :---- |
| **Modelo 7B** (memória estática, excl. ativações) | FT Completo / LoRA / QLoRA (NF4+DQ) | **112.0 / 14.7 / 4.3 GB** | — | Com ativações, o QLoRA 8B cabe em 10–12 GB (RTX 3090/4090) |
| **Modelo 70B** (memória estática, excl. ativações) | FT Completo / LoRA / QLoRA (NF4+DQ) | **1120.0 / 146.7 / 42.8 GB** | — | Cabe em 1× A100/H100 80 GB ou 1× 48 GB (65B) |
| **Pré-treinamento C4 do LLaMA-7B** (lote de 256 tokens) | BF16 AdamW / 8-bit Adam / *8-bit GaLore* | **58.0 / 46.5 / 22.0 GB** | Posto completo em 1× RTX 4090 | −63.3% da VRAM total e −82.5% dos estados do otimizador |
| **Contexto longo do LLaMA2-7B** (32K–65K tokens) | Vanilla LoRA / **LongLoRA ($\text{S}^2\text{-Attn}$)** | 25.6–69.8 GB (vs. FFT OOM) | Tempo: 5.2–52.4 h (vs. 39.8–92.5 h) | Participação dos FLOPs de atenção em 65K cai de 72.2% para 39.4% |
| **NVIDIA B300 (GEMM 5B)**, Transformer Engine | BF16 / FP8 (atrasado) / **NVFP4** | 4.50 bits/peso (NVFP4) | **1.00× / 1.61× / 2.03×** (passo) | GEMM NVFP4 puro atinge **3.55×** (dados do fornecedor) |
| **AMD MI355X (Llama 3.1 8B)**, MLPerf v6.1 | Linha de base v6.0 / **MXFP4 + epílogo LoRA FlyDSL** | 4.25 bits/peso (MXFP4) | **86.84 → 72.94 min (1.19×)** | Pesos congelados quantizados uma única vez; adaptador fundido no GEMM |

```mermaid
flowchart LR
    W1["Onda 1 (2018–2022): Compressão de Parâmetros e RLHF — ULMFiT, AdapterH, Diff Pruning, LoRA, (IA)3, PPO"]
    W2["Onda 2 (2023–2024): Barreira de VRAM, Espectro e DPO/GRPO — QLoRA NF4, AdaLoRA, DoRA, LoRA+, PiSSA, GaLore, DPO, GRPO, SimPO"]
    W3["Onda 3 (2025–2027): RLVR, FP4 Nativo e Co-Design — DeepSeek-R1, DAPO, r=1 all-linear, NVFP4/MXFP4, QAD, PatchKV, GEPA, MLX"]
    W1 --> W2 --> W3
```
## **Apêndice B: Listagens Python dos Protocolos de Ajuste Fino**

Abaixo estão implementações reproduzíveis dos protocolos algorítmicos principais, abrangendo desde a matemática matricial pura em PyTorch até a stack de produção atual de 2025–2026 (Hugging Face PEFT, TRL, DSPy e Apple MLX).

### **Listagem B1. Núcleo Matemático de LoRA, rsLoRA, PiSSA, OLoRA, DoRA e AdaLoRA em PyTorch**

Este módulo reproduz as equações-chave dos capítulos de 2021–2024, incluindo o desacoplamento do gradiente da norma do DoRA (`detach()`), a inicialização espectral do PiSSA / QR do OLoRA e a regularização de ortogonalidade do AdaLoRA.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRADoRALinear(nn.Module):
    """Implementação unificada de LoRA, rsLoRA, inicialização PiSSA/OLoRA e DoRA (com norma desacoplada)."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        use_rslora: bool = True,
        use_dora: bool = False,
        init_mode: str = "kaiming",  # "kaiming" | "pissa" | "olora"
    ):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.use_dora = use_dora
        self.scaling = alpha / math.sqrt(r) if use_rslora else alpha / r

        W0 = base_layer.weight.detach().clone().float()
        self.register_buffer(
            "bias",
            base_layer.bias.detach().clone() if base_layer.bias is not None else None,
        )

        self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, r))

        if init_mode == "pissa":
            # PiSSA: componentes singulares principais vão para (B, A), o restante para W_res
            U, S, Vh = torch.linalg.svd(W0, full_matrices=False)
            sqrt_S = torch.sqrt(S[:r])
            B_init = U[:, :r] * sqrt_S.unsqueeze(0)
            A_init = sqrt_S.unsqueeze(1) * Vh[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        elif init_mode == "olora":
            # OLoRA: fatoração QR reduzida
            Q, R = torch.linalg.qr(W0, mode="reduced")
            B_init = Q[:, :r]
            A_init = R[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        else:
            # Inicialização clássica do LoRA (mapeamento identidade na partida)
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
            self.register_buffer("W0", W0)

        if self.use_dora:
            with torch.no_grad():
                W_eff = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
                self.magnitude = nn.Parameter(W_eff.norm(p=2, dim=1, keepdim=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        if not self.use_dora:
            base_out = F.linear(x, self.W0.to(x.dtype), bias)
            lora_out = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
            return base_out + self.scaling * lora_out

        # DoRA: W' = m * (W0 + s*BA) / ||W0 + s*BA||_c (com denominador desacoplado)
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        norm_detached = V_prime.norm(p=2, dim=1, keepdim=True).detach().clamp(min=1e-8)
        W_dora = self.magnitude * (V_prime / norm_detached)
        return F.linear(x, W_dora.to(x.dtype), bias)

    @torch.no_grad()
    def merge_weight(self) -> torch.Tensor:
        """Funde o adaptador em uma única matriz para latência de inferência zero."""
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        if self.use_dora:
            return self.magnitude * (V_prime / V_prime.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8))
        return V_prime


class AdaLoRALinear(nn.Module):
    """Parametrização SVD do AdaLoRA: Delta W = P @ diag(Lambda) @ Q com regularização de ortogonalidade."""

    def __init__(self, base_layer: nn.Linear, init_r: int = 12, alpha: float = 16.0):
        super().__init__()
        d_out, d_in = base_layer.out_features, base_layer.in_features
        self.register_buffer("W0", base_layer.weight.detach().clone())
        self.register_buffer(
            "bias",
            base_layer.bias.detach().clone() if base_layer.bias is not None else None,
        )
        self.init_r = init_r
        self.alpha = alpha

        self.P = nn.Parameter(torch.randn(d_out, init_r) * 0.02)
        self.Lambda = nn.Parameter(torch.zeros(init_r))
        self.Q = nn.Parameter(torch.randn(init_r, d_in) * 0.02)
        self.register_buffer("rank_mask", torch.ones(init_r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        active_r = self.rank_mask.sum().clamp(min=1.0)
        eff_lambda = self.Lambda * self.rank_mask
        delta_W = (self.P * eff_lambda.unsqueeze(0)) @ self.Q
        W = self.W0 + (self.alpha / active_r) * delta_W
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, W.to(x.dtype), bias)

    def orthogonality_loss(self) -> torch.Tensor:
        eye = torch.eye(self.init_r, device=self.P.device, dtype=self.P.dtype)
        loss_P = torch.norm(self.P.T @ self.P - eye, p="fro") ** 2
        loss_Q = torch.norm(self.Q @ self.Q.T - eye, p="fro") ** 2
        return loss_P + loss_Q
```

### **Listagem B2. Protocolo de Produção para QDoRA / rsLoRA / LoRA+ e AdaLoRA no Hugging Face PEFT**

Implementação do padrão atual (`all-linear` + NF4 de 4 bits com dupla quantização + DoRA/rsLoRA + otimizador assimétrico LoRA+, além de uma configuração AdaLoRA com a chamada obrigatória `update_and_allocate`).

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, AdaLoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.optimizers import create_loraplus_optimizer
import bitsandbytes as bnb

MODEL_ID = "Qwen/Qwen3-8B"

# 1. Configuração QLoRA (NF4 + Dupla Quantização + computação em BF16)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)

# 2. Configuração QDoRA + rsLoRA em todas as camadas lineares (receita "LoRA Without Regret")
# Em uma base BF16, pode-se adicionar init_lora_weights="pissa_niter_4" para convergência mais rápida
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules="all-linear",
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    use_dora=True,
    use_rslora=True,
)
peft_model = get_peft_model(model, peft_config)
peft_model.print_trainable_parameters()

# 3. Otimizador LoRA+ (eta_B = 16 * eta_A) com AdamW paginado de 8 bits
optimizer = create_loraplus_optimizer(
    model=peft_model,
    optimizer_cls=bnb.optim.PagedAdamW8bit,
    lr=1e-4,
    loraplus_lr_ratio=16.0,
)

# --- Ramo alternativo: AdaLoRA com realocação dinâmica do orçamento de posto ---
# adalora_config = AdaLoraConfig(
#     init_r=12,
#     target_r=8,
#     tinit=200,
#     tfinal=1000,
#     deltaT=10,
#     beta1=0.85,
#     beta2=0.85,
#     orth_reg_weight=0.5,
#     total_step=2000,
#     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
# )
# No laço de treinamento após optimizer.step(), certifique-se de chamar:
# peft_model.update_and_allocate(global_step)
```

### **Listagem B3. Protocolo de Projeção de Gradiente de Baixo Posto GaLore (PyTorch)**

Implementação por camada do algoritmo GaLore: atualização periódica do projetor ortogonal $P_t$ via SVD do gradiente e atualizações dos momentos Adam $(M_t, V_t)$ no espaço comprimido $\mathbb{R}^{r \times n}$.

```python
import torch


class GaLoreAdamStep:
    """Otimizador GaLore mínimo por camada para uma matriz de pesos W (m <= n)."""

    def __init__(
        self,
        weight: torch.nn.Parameter,
        rank: int = 128,
        update_proj_gap: int = 200,
        lr: float = 1e-4,
        alpha: float = 0.25,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.weight = weight
        self.rank = rank
        self.T = update_proj_gap
        self.lr = lr
        self.alpha = alpha
        self.beta1, self.beta2 = betas
        self.eps = eps

        self.step_idx = 0
        self.P = None
        self.M = None
        self.V = None

    @torch.no_grad()
    def step(self):
        G = self.weight.grad
        if G is None:
            return
        m, n = G.shape
        transpose = m > n
        if transpose:
            G = G.T  # normaliza para m <= n

        # 1. Atualização periódica de subespaço via SVD do gradiente
        if self.step_idx % self.T == 0 or self.P is None:
            U, _, _ = torch.linalg.svd(G.float(), full_matrices=False)
            self.P = U[:, : self.rank].to(G.dtype)

        # 2. Projeta o gradiente no espaço compacto R_t = P^T @ G_t
        R = self.P.T @ G

        if self.M is None:
            self.M = torch.zeros_like(R)
            self.V = torch.zeros_like(R)

        # 3. Passo Adam no espaço comprimido (economiza VRAM do estado do otimizador)
        self.step_idx += 1
        self.M.mul_(self.beta1).add_(R, alpha=1.0 - self.beta1)
        self.V.mul_(self.beta2).addcmul_(R, R, value=1.0 - self.beta2)

        m_hat = self.M / (1.0 - self.beta1 ** self.step_idx)
        v_hat = self.V / (1.0 - self.beta2 ** self.step_idx)
        N_low_rank = m_hat / (v_hat.sqrt() + self.eps)

        # 4. Retroprojeta para o espaço completo de pesos e atualiza W
        update = self.alpha * (self.P @ N_low_rank)
        if transpose:
            update = update.T
        self.weight.data.sub_(update, alpha=self.lr)
```

### **Listagem B4. Ajuste Fino de Raciocínio RLVR via GRPO / DAPO com LoRA (Hugging Face TRL)**

Protocolo atual de pós-treinamento de 2025–2026: RL sem crítico (critic-free) com recompensas verificáveis, função de perda `dapo` em nível de token, recorte assimétrico Clip-Higher e adaptadores de baixo posto em todas as camadas lineares.

```python
import re
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer


def format_reward_func(completions, **kwargs):
    """Verificador para a estrutura de raciocínio <think>...</think><answer>...</answer>."""
    pattern = re.compile(r"^<think>.*?</think>\s*<answer>.*?</answer>$", re.DOTALL)
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        rewards.append(0.5 if pattern.match(text.strip()) else 0.0)
    return rewards


def correctness_reward_func(completions, answer, **kwargs):
    """Verificador determinístico para a resposta final (RLVR)."""
    rewards = []
    for comp, gold in zip(completions, answer):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        pred = match.group(1).strip() if match else ""
        rewards.append(1.0 if pred == str(gold).strip() else 0.0)
    return rewards


dataset = load_dataset("trl-lib/DeepMath-103K", split="train[:5000]")

peft_config = LoraConfig(
    r=8,  # mesmo postos pequenos (r=1..16) são eficazes para RLVR puro
    lora_alpha=16,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

grpo_args = GRPOConfig(
    output_dir="./qwen3-8b-dapo-lora",
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    num_generations=8,          # tamanho do grupo G
    max_completion_length=2048,
    loss_type="dapo",           # perda DAPO em nível de token
    epsilon=0.2,                # limite inferior de recorte
    epsilon_high=0.28,          # Clip-Higher contra colapso de entropia
    beta=0.0,                   # remoção da divergência KL do modelo de referência no estilo DAPO
    bf16=True,
    use_vllm=True,              # geração acelerada de rollouts em grupo via vLLM
    vllm_mode="colocate",
)

trainer = GRPOTrainer(
    model="Qwen/Qwen3-8B",
    reward_funcs=[format_reward_func, correctness_reward_func],
    args=grpo_args,
    train_dataset=dataset,
    peft_config=peft_config,
)
trainer.train()
```

### **Listagem B5. Composição de Adaptadores: Protocolo DARE + TIES-Merging (PyTorch + PEFT)**

Implementação do algoritmo de resolução de conflitos de sinal em três etapas (Trim → Elect Sign → Disjoint Merge) com descarte estocástico DARE e um exemplo de chamada de produção para `add_weighted_adapter`.

```python
import torch


@torch.no_grad()
def dare_ties_merge_deltas(
    task_deltas: list[torch.Tensor],
    weights: list[float],
    density: float = 0.2,         # fração k% de parâmetros a manter (Trim)
    dare_drop_rate: float = 0.0,  # quando > 0, aplica descarte e reescalonamento DARE
    scaling_lambda: float = 1.0,
) -> torch.Tensor:
    """Implementação de DARE + TIES-Merging para uma lista de matrizes delta Delta W_i = B_i @ A_i."""
    processed = []
    for delta, w in zip(task_deltas, weights):
        t = delta.clone().float()

        # Etapa DARE opcional: descarta aleatoriamente a fração p e reescalona por 1/(1-p)
        if dare_drop_rate > 0.0:
            keep_mask = torch.bernoulli(torch.full_like(t, 1.0 - dare_drop_rate))
            t = (t * keep_mask) / (1.0 - dare_drop_rate)

        # Etapa 1 (Trim): retém os top-k% por magnitude e zera o restante
        flat_abs = t.abs().view(-1)
        k = max(1, int(flat_abs.numel() * density))
        threshold = torch.topk(flat_abs, k, largest=True).values[-1]
        t_trimmed = torch.where(t.abs() >= threshold, t, torch.zeros_like(t))
        processed.append(w * t_trimmed)

    stacked = torch.stack(processed, dim=0)  # (N, d_out, d_in)

    # Etapa 2 (Elect Sign): sinal dominante pela amplitude total
    elected_sign = torch.sign(stacked.sum(dim=0))

    # Etapa 3 (Disjoint Merge): calcula a média apenas das entradas não nulas que coincidem com o sinal eleito
    aligned_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    aligned_sum = (stacked * aligned_mask).sum(dim=0)
    aligned_count = aligned_mask.sum(dim=0).clamp(min=1)

    return scaling_lambda * (aligned_sum / aligned_count)


# --- Chamada de produção no Hugging Face PEFT ---
# model.add_weighted_adapter(
#     adapters=["sql_expert", "security_guard", "api_router"],
#     weights=[0.8, 1.0, 0.7],
#     adapter_name="composed_agent",
#     combination_type="dare_ties_svd",
#     density=0.3,
#     svd_rank=32,
# )
# model.set_adapter("composed_agent")
```

### **Listagem B6. Stack Híbrida 2026–2027: Evolução de Prompts (`dspy.GEPA`) e Ajuste Fino Local (`mlx_lm.lora`)**

O protocolo final reflete o padrão de dois laços de 2026–2027: primeiro a compilação não paramétrica de instruções com reflexão de Pareto e, quando a adaptação local privada é necessária, a execução de DoRA de 4 bits no Apple Silicon (MLX).

```python
# Parte 1. Compilação de prompts via DSPy + GEPA (antes de decidir pelo ajuste fino dos pesos)
import dspy


class StrictSchemaExtraction(dspy.Signature):
    """Extrai entidades estruturadas do documento estritamente de acordo com o esquema."""
    document: str = dspy.InputField()
    entities_json: str = dspy.OutputField()


def exact_json_metric(example, pred, trace=None):
    return float(pred.entities_json.strip() == example.entities_json.strip())


lm = dspy.LM("openai/gpt-5.4-nano")
dspy.configure(lm=lm)

program = dspy.ChainOfThought(StrictSchemaExtraction)
optimizer = dspy.GEPA(metric=exact_json_metric, auto="medium")
compiled_program = optimizer.compile(program, trainset=trainset)
compiled_program.save("extractor_gepa_v1.json")

# Parte 2. Ajuste fino local confidencial com QDoRA no Apple Silicon (MLX)
# Executa localmente sem enviar dados para a nuvem (base de 4 bits -> QDoRA automático):
#
# python -m mlx_lm.lora \
#     --model mlx-community/Ministral-8B-Instruct-2410-4bit \
#     --train \
#     --fine-tune-type dora \
#     --data ./local_private_jsonl \
#     --iters 600 \
#     --batch-size 4 \
#     --learning-rate 1e-4 \
#     --num-layers 16 \
#     --adapter-path ./adapters/private_dora
```
## **Apêndice C: Matriz de Suporte para Métodos de Ajuste Fino no `basalt`**

Este apêndice mapeia os mecanismos e protocolos de ajuste fino abordados nesta monografia (2018–2027) para o estado do `basalt` (`main`, `v0.14.0+`) em 3 de dezembro de 2026. O status "**suportado**" é atribuído apenas se o mecanismo for alcançável por meio de um comando CLI registrado, flag, rota REST, destino `QuantizationTarget` ou ferramenta MCP com pesos reais; estruturas internas não conectadas à CLI/aos treinadores, cobertura parcial ou flags experimentais adiadas são marcadas como "**parcial**".

A lista de verificação dessas linhas para o livro de problemas da segunda monografia é acompanhada na issue [#1075](https://github.com/goodmai/basalt/issues/1075) (junto com o livro de problemas da primeira monografia [#816](https://github.com/goodmai/basalt/issues/816)).

### 1. Transferência Clássica, Métodos Seletivos e Reparametrização PEFT (2018–2026)

| Método / mecanismo | Capítulo (ano) | Status no `basalt` | Onde no `basalt` (símbolos, arquivos, issue) |
|---|---|---|---|
| ULMFiT (LR discriminativa, STLR, descongelamento gradual) | 2018 | ainda não | Os treinadores do `basalt` treinam adaptadores PEFT ou linhas esparsas de vocabulário em vez de um modelo completo com um cronograma por camada. |
| Adaptadores aditivos (AdapterH / AdapterP, MAM, UniPELT) | 2019, 2022 | ainda não | Adaptadores de gargalo sequenciais e paralelos não são implementados (em vez disso, são usados adaptadores de inferência de latência zero). |
| Adaptação seletiva e esparsa (Diff Pruning, BitFit, FishMask, SHiRA, WaveFT) | 2020–2026 | parcial | O ajuste fino esparso de linhas individuais de embedding e `lm_head` está implementado ([`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift), [`SparseTokenRowAdapter.swift`](../../Sources/BasaltInference/Training/SparseTokenRowAdapter.swift), [#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)); máscaras Diff Pruning / FishMask e wavelets WaveFT estão ausentes. |
| Prefix-Tuning, Prompt Tuning, P-Tuning e (IA)³ | 2021–2022 | ainda não | Prefixos contínuos treináveis e vetores de escalonamento de ativação $l_k, l_v, l_{\text{ff}}$ não são implementados. |
| LoRA e rsLoRA (+ receita *"LoRA Without Regret"*) | 2021, 2023, 2025; B1, B2 | suportado | `--adapter` ([#179](https://github.com/goodmai/basalt/issues/179)), `--lora-alpha` e `--rslora` ([`AdapterScalePolicy.swift`](../../Sources/BasaltCore/AdapterScalePolicy.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [#1132](https://github.com/goodmai/basalt/issues/1132)), `basalt models train --dataset` ([`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)), `basalt models distill` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)), `basalt compose train` ([`ComposeCommand+Train.swift`](../../Sources/BasaltCLI/ComposeCommand+Train.swift)), `train_experts` / `adapter_apply` via MCP, importação PEFT com `use_rslora` ([`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)) e fusão na conversão ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| DoRA (decomposição de magnitude e direção) | 2024; B1, B2, B6 | suportado | Paridade completa de treinamento, serviço e conversão/fusão (`--adapter-method dora`, `DoRALinear` / `QDoRALinear` em FP32 com piso `1e-8`, norma algébrica sem desquantização, preservação de `globalScale` em NVFP4 e `restorable(_:)` em [`MLXInferenceEngine+LabGate.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabGate.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift), [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift), [`ConvertModelSheet+Adapter.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet+Adapter.swift), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1132](https://github.com/goodmai/basalt/issues/1132)). |
| AdaLoRA (tripletos SVD e orçamento de posto dinâmico) | 2023; B1, B2 | suportado | Cronograma completo de treinamento do AdaLoRA (importância suavizada e incerteza $\bar{I}^{(t)} \cdot U^{(t)}$ segundo Zhang et al., escalonamento de posto ativo $s \cdot r_{\text{init}} / r_{\text{active}}$, `orthRegWeight` configurável, `tinit`/`tfinal`/`deltaT`) conectado em todos os treinadores ([`AdaLoRAAndQuantizedLR.swift`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift), [`AdaLoRALinear.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALinear.swift), [`AdaLoRALoopSupport.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALoopSupport.swift), [`AdaLoRATrainingOptions.swift`](../../Sources/BasaltCLI/AdaLoRATrainingOptions.swift)), além de importação PEFT `ADALORA` (`lora_E`, `ranknum`, `rank_pattern`, `alpha_pattern`) em [`PEFTLoRAReader+AdaLoRA.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader+AdaLoRA.swift) e [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift) ([#617](https://github.com/goodmai/basalt/issues/617), [#1133](https://github.com/goodmai/basalt/issues/1133)). |
| Compacter (PHM) e OFT (adaptação ortogonal) | 2021–2024 | suportado | Totalmente suportado via `--adapter-method phm \| oft` ([`PHMLinear.swift`](../../Sources/BasaltInference/Adapters/PHMLinear.swift), [`OFTLinear.swift`](../../Sources/BasaltInference/Adapters/OFTLinear.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)). |
| Inicialização espectral e QR (PiSSA, OLoRA, EVA, CorDA, LoRAM) | 2024–2025; B1 | suportado | SVD aleatorizada (`pissa`, `--svd-niter`), QR ortogonal (`olora`), SVD de ativação + redistribuição de posto (`eva`, `--eva-samples`, `--eva-redistribute-ranks`), CorDA orientada ao contexto (`corda-ipm`, `corda-kpm` com Woodbury de baixo posto para $d_{\text{in}} > 4096$ e `--corda-protected-prompts`) e DST-II (`loram`, `--loram-energy-select`) para LoRA e DoRA via `--adapter-init` e `--spectral-export compensated \| svd-compressed \| residual-base` ([`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift), [`SpectralInitMath.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath.swift), [`SpectralInitMath+DataDriven.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath+DataDriven.swift), [`ActivationCalibrationCollector.swift`](../../Sources/BasaltInference/Adapters/ActivationCalibrationCollector.swift), [`SpectralDoRALinear.swift`](../../Sources/BasaltInference/Adapters/SpectralDoRALinear.swift), [`SpectralLoRAAdapter+Export.swift`](../../Sources/BasaltInference/Adapters/SpectralLoRAAdapter+Export.swift), [#1133](https://github.com/goodmai/basalt/issues/1133)); `--assume-residual-base` e `quant_aligned_init` suportados durante o serviço e `basalt models convert`. |
| Bases alternativas de baixo posto e não lineares (VeRA, FourierFT, HiRA, RoRA, LR-LoRA, RED) | 2023–2026 | ainda não | Bases aleatórias congeladas (VeRA), DFT 2D (FourierFT), produtos de Hadamard (HiRA) e LR-LoRA não linear não são implementados. |
| LoRA+ (passo assimétrico $\eta_B = \lambda \eta_A$) | 2024; B2 | suportado | Totalmente conectado em CLI/MCP/Compose v2 (`--lora-plus-ratio`, `loraPlusRatio`, `lora_plus_ratio`, [`LoRAPlusMath`](../../Sources/BasaltCore/SpectralVeRAConfig.swift), [`TrainingOptimizerFactory.swift`](../../Sources/BasaltInference/Training/TrainingOptimizerFactory.swift)), com checkpoint/retomada completos em AdamW, Muon, MuonClip e SOAP em [`AdapterCheckpoint+OptimizerState.swift`](../../Sources/BasaltInference/AdapterCheckpoint+OptimizerState.swift) e guardas de [`QuantizedLRPolicy`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift) ([#1132](https://github.com/goodmai/basalt/issues/1132)). |
| GaLore e Q-GaLore (projeção de gradiente de baixo posto) | 2024; B3 | ainda não | Projeção de gradiente SVD $P_t^\top G_t$ e momentos Adam comprimidos no estilo da Listagem B3 não são implementados. |
| Otimizadores matriciais de adaptadores: Muon, MuonClip e SOAP | 2024–2025 | suportado | `--optimizer muon \| muonclip \| soap` ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [`OptimizerTrainingOptions.swift`](../../Sources/BasaltCLI/OptimizerTrainingOptions.swift), [#846](https://github.com/goodmai/basalt/pull/846), [#853](https://github.com/goodmai/basalt/pull/853), [#998](https://github.com/goodmai/basalt/issues/998) / PR [#1003](https://github.com/goodmai/basalt/pull/1003)). |

### 2. Ajuste Fino Consciente de Quantização, FP4 Nativo e Auditoria de Qualidade (2023–2026)

| Método / mecanismo | Capítulo (ano) | Status no `basalt` | Onde no `basalt` (símbolos, arquivos, issue) |
|---|---|---|---|
| QLoRA / NF4 (adaptadores sobre base quantizada e NormalFloat de 4 bits) | 2023; B2 | suportado | Adaptadores treinam e executam sobre bases de 4 bits, `mxfp4` e `nvfp4` ([#675](https://github.com/goodmai/basalt/issues/675), [#746](https://github.com/goodmai/basalt/issues/746)), kernels nativos `nf4:32\|64\|128` ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [`NF4Metal.swift`](../../Sources/BasaltInference/NF4Metal.swift), [#357](https://github.com/goodmai/basalt/issues/357), [#874](https://github.com/goodmai/basalt/pull/874)), `--quantized-base-bits` (`QuantizedLRPolicy`); a fusão de adaptadores ocorre via decodificação densa ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| LoftQ, QA-LoRA, QPiSSA, IR-QLoRA | 2023–2024 | suportado | Inicialização residual em streaming via `--quant-recipe loftq \| qpissa \| ir-qlora` e `--adapter-init loftq \| qpissa \| ir-qlora` ([`QuantAlignedConverter.swift`](../../Sources/BasaltInference/Quantization/QuantAlignedConverter.swift), [`QuantAlignedInitializers.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift), [`QuantAlignedInitializers+IR.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers+IR.swift), [`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)), fusão QA-LoRA sem desquantização por grupos (`--adapter-method qalora`, [`QALoRALinear.swift`](../../Sources/BasaltInference/Adapters/QALoRALinear.swift), [`LoRAUpdate+ZeroDequant.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+ZeroDequant.swift)), IRC em IR-QLoRA ([`IRQLoRALinear.swift`](../../Sources/BasaltInference/Adapters/IRQLoRALinear.swift)) e carregamento de adaptador residual via `--initial-adapter` e `quant_aligned_init` em [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift) ([#1131](https://github.com/goodmai/basalt/issues/1131)). |
| PV-Tuning (otimização pós-quantização de códigos e escalas) | 2024 | suportado | `--pv-tune`, `--pv-preset fast\|balanced\|thorough`, `--pv-teacher` em [`ModelsConvertCommand.swift`](../../Sources/BasaltCLI/ModelsConvertCommand.swift), [`PVTuner.swift`](../../Sources/BasaltInference/PVTuner.swift) e [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) ([#410](https://github.com/goodmai/basalt/issues/410)). |
| MACaQ (transformada de Hadamard por blocos + Flip-Refinement) | 2025–2026 | suportado | Destinos `--to macaq:affine:<b:g> \| macaq-lv:4:<g> \| macaq:mxfp4 \| macaq:moe:<bpw>`, `--experimental-macaq` e `--experimental-macaq-refine` ([`ModelsConvertCommand+MACaQ.swift`](../../Sources/BasaltCLI/ModelsConvertCommand+MACaQ.swift), [`MACaQRefiner.swift`](../../Sources/BasaltInference/MACaQ/MACaQRefiner.swift), [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), [#535](https://github.com/goodmai/basalt/issues/535)). |
| QAT / QAD / QARL (quantização simulada STE e treinamento alinhado à implantação) | 2024–2026 | parcial | O emulador STE [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) (`fakeQuantize`, `qatStep`, [#616](https://github.com/goodmai/basalt/issues/616)) e o serviço de checkpoints QAT pré-treinados (p. ex., Gemma 4 QAT) funcionam, mas `--qat-refine` durante a conversão é atualmente rejeitado (`unwiredOptions` em [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), [#616](https://github.com/goodmai/basalt/issues/616)). |
| 4 bits nativos: NVFP4 e MXFP4 | 2025–2026 | suportado | Integração completa de `nvfp4` e `mxfp4` em [`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift), [`UniversalSourceReader.swift`](../../Sources/BasaltInference/Quantization/UniversalSourceReader.swift), [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), REST `/v1/models/convert*`, [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), importação sem perdas de NVIDIA ModelOpt NVFP4 ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)) e LoRA sobre `nvfp4`/`mxfp4` ([#675](https://github.com/goodmai/basalt/issues/675)). O treinamento W4A4 em hardware na Blackwell/MI355X está fora do escopo do Apple Silicon. |
| e-means (k-means em minilotes com EMA para codebooks e embeddings) | 2026 | parcial | O algoritmo principal está implementado em `basalt emeans` ([`EMeansCommand.swift`](../../Sources/BasaltCLI/EMeansCommand.swift), [`EMeansClustering.swift`](../../Sources/BasaltInference/EMeansClustering.swift), [#836](https://github.com/goodmai/basalt/issues/836)) e [`OnlineSphericalEMeansBank.swift`](../../Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift) ([#1045](https://github.com/goodmai/basalt/pull/1045)); a integração ao MACaQ ([#929](https://github.com/goodmai/basalt/issues/929)), o acoplamento ao LeJEPA ([#930](https://github.com/goodmai/basalt/issues/930)) e o cabeçote de clusters ([#937](https://github.com/goodmai/basalt/issues/937)) estão em andamento. |
| Suíte de Qualidade (divergência KL, top-1 e PPL vs. referência BF16) | 2026 | suportado | `basalt models quality <pack> --reference <file>` ([`ModelsQualityCommand.swift`](../../Sources/BasaltCLI/ModelsQualityCommand.swift), [`MLXInferenceEngine+Quality.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Quality.swift), [#958](https://github.com/goodmai/basalt/issues/958), [#969](https://github.com/goodmai/basalt/pull/969)). |

### 3. Alinhamento de Preferências, Destilação e Pós-Treinamento com RL (2022–2026)

| Método / mecanismo | Capítulo (ano) | Status no `basalt` | Onde no `basalt` (símbolos, arquivos, issue) |
|---|---|---|---|
| RLHF com PPO (modelo de recompensa + crítico PPO-ptx) | 2022 | suportado | Treinador compacto de backbone compartilhado (`RewardHeadTrainer`, `PPOTrainer`, [`PPOTrainer.swift`](../../Sources/BasaltInference/Training/PPOTrainer.swift)): extrator congelado da camada oculta final, `reward_head` de Bradley–Terry, substituto recortado + crítico `value_head` com GAE, recorte KL de Schulman `[-20, 20]` e âncora NLL `ppo-ptx` (`--ppo`, `--ppo-reward-pairs`, `--ppo-reward-head`, `--ppo-ptx-dataset`, [#1135](https://github.com/goodmai/basalt/issues/1135)). |
| DPO e ADPO | 2023 | suportado | DPO offline via `basalt models train --dpo-pairs` ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [`DPOGRPOConfig.swift`](../../Sources/BasaltCore/DPOGRPOConfig.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#840](https://github.com/goodmai/basalt/pull/840)) com guardas contra colapso de entropia (`--max-sharpening-tax`, `--min-entropy`), além de ADPO segmentado + EMA via `train_experts` do MCP ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO / DAPO e RLVR | 2024–2025; B4 | suportado | `basalt models train --grpo` / `--dapo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [`GRPOTrainer+RLVR.swift`](../../Sources/BasaltInference/Training/GRPOTrainer+RLVR.swift), [`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift), [`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift), [`RLVREnvVerifiers.swift`](../../Sources/BasaltCLI/RLVREnvVerifiers.swift), [`GRPOTrainingOptions.swift`](../../Sources/BasaltCLI/GRPOTrainingOptions.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#1091](https://github.com/goodmai/basalt/pull/1091), [#1134](https://github.com/goodmai/basalt/issues/1134)) implementa Clip-Higher, `DynamicPromptPool`, `loss_type="dapo"` no nível de token, modelagem de excesso de comprimento e verificadores determinísticos (`arithmetic`, `math`, `chess`, `draughts100`, `rubik`, `code` offline `@sha256:`). |
| ORPO, SimPO, KTO, RLOO e GDPO | 2024–2026 | suportado | Perdas sem referência (`ORPO`, `SimPO`) e `KTO` não pareado em [`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift) ([#1092](https://github.com/goodmai/basalt/pull/1092), `--kto-z0-ema-decay`, `--entropy-check-every`, SFT→SimPO em dois estágios `beta=2.0`, [#1135](https://github.com/goodmai/basalt/issues/1135)); vantagens normalizadas `RLOO` e `GDPO` multicanal em [`RLVRAdvantageMath`](../../Sources/BasaltCore/RLVRAdvantage.swift) (`--grpo-advantage rloo\|gdpo`, [#1134](https://github.com/goodmai/basalt/issues/1134)). |
| Destilação de conhecimento e raciocínio (Sequence KD e On-Policy Reverse KL) | 2025 | suportado | `basalt models distill` com `--include-reasoning`, `--filter verify` e `--on-policy` via `/v1/score` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift), [`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)). |
### 4. Composição, Cirurgia de Pesos, Co-Design de KV e Evolução de Prompts (2023–2027)

| Método / mecanismo | Capítulo (ano) | Status no `basalt` | Onde no `basalt` (símbolos, arquivos, issue) |
|---|---|---|---|
| DARE + TIES-Merging, LoRA Soups (CAT) e MoE-LoRA | 2023–2025; B5 | suportado | `basalt models compose` (`block-stack`, `task-arithmetic`, `ties`, `dare-linear`, `dare-ties`, `cat`, `moe` com `--moe-shared-a`/`--moe-dataset`), treinamento/serviço `--adapter-method moe-lora` e conversão `--moe-fuse-mean`, REST `POST /v1/models/compose`, MCP `adapter_compose` e `train_experts`; [`SuperAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/SuperAdapterComposer.swift), [`AdapterMergeComposer.swift`](../../Sources/BasaltInference/Adapters/AdapterMergeComposer.swift), [`CATAdapterTrainer.swift`](../../Sources/BasaltInference/Adapters/CATAdapterTrainer.swift), [`MoELoRALinear.swift`](../../Sources/BasaltInference/Adapters/MoELoRALinear.swift), [`MoELoRAAdapter.swift`](../../Sources/BasaltInference/Adapters/MoELoRAAdapter.swift), [`UniversalAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/UniversalAdapterComposer.swift) ([#1136](https://github.com/goodmai/basalt/issues/1136)). |
| Self-Rewriting (autoedição de pesos livre de gradientes) | 2026 | suportado | Motor experimental v1/v2 (`basalt selfedit --experimental-self-rewrite`, MCP `selfedit_start`/`selfedit_status`, [`SelfEditCommand.swift`](../../Sources/BasaltCLI/SelfEditCommand.swift), [`MCPServer+SelfEdit.swift`](../../Sources/BasaltServer/MCP/MCPServer+SelfEdit.swift), [`SelfRewriteSession.swift`](../../Sources/BasaltInference/SelfRewrite/SelfRewriteSession.swift), `--accept-edit`; [#676](https://github.com/goodmai/basalt/issues/676), [#770](https://github.com/goodmai/basalt/issues/770)); Protocol 2, operandos Session-8, compressão de contexto e ponte WSC/DKE são acompanhados em [#1070](https://github.com/goodmai/basalt/issues/1070)–[#1074](https://github.com/goodmai/basalt/issues/1074). |
| Audit / Heal Vocab (reparação de linhas de tokens não treinadas) | 2026 | suportado | `basalt models audit-vocab` ([`ModelsCommand+AuditVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+AuditVocab.swift)), `basalt models heal-vocab` ([`ModelsCommand+HealVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+HealVocab.swift)) e [`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift) ([#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)). |
| BasaltWSC & BasaltDKE (compilador em espaço de pesos, edição `.bwst` e `.bwse`) | 2026 | ainda não | Épico arquitetural [#1029](https://github.com/goodmai/basalt/issues/1029) ([#1030](https://github.com/goodmai/basalt/issues/1030)–[#1038](https://github.com/goodmai/basalt/issues/1038)) e integração [#1074](https://github.com/goodmai/basalt/issues/1074); ainda não há código em `Sources/`. |
| Co-design de KV-cache: LongLoRA ($\text{S}^2\text{-Attn}$), PatchKV, Multi-LoRA Shared-A KV | 2023–2026 | ainda não | [`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift), [`CacheBlend.swift`](../../Sources/BasaltInference/CacheBlend.swift) e namespaces de adaptadores isolados ([`MLXInferenceEngine+Adapters.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Adapters.swift)) são suportados, sem patching analítico de pesos do PatchKV nem KV compartilhado entre múltiplos LoRAs. |
| Evolução de prompts e cascata BetterTogether (DSPy + GEPA, `Harness²`, `evolve`) | 2025–2027; B6 | parcial | O otimizador de Pareto nativo `dspy.GEPA` não está integrado; o otimizador local [`HarnessCommand.swift`](../../Sources/BasaltCLI/HarnessCommand.swift) (`Sources/BasaltHarness/`, [#90](https://github.com/goodmai/basalt/issues/90)) e os hooks do motor para o loop externo `sb-ai-lab/evolution` ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979), PR [#984](https://github.com/goodmai/basalt/pull/984)/[#986](https://github.com/goodmai/basalt/pull/986)) estão implementados. |
| Ajuste fino local e federado (Apple MLX, DiLoCo / ZeRO-2 / Per-FedLoRA) | 2024–2027; B6 | parcial | O treinamento local de adaptadores sobre bases quantizadas no Apple Silicon MLX é totalmente suportado no `basalt` e no `mlx_lm.lora`; [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) e [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564)) não estão conectados à CLI/servidor, e Per-FedLoRA / FedMed-LoRA não estão implementados. |

### 5. Wave 12–17 & `v0.18.0`: Pareto de Quantização, MACaQ, Upcycling, Proveniência de Artefatos e Paridade com Pesos Reais (2026–2027)

| Método / mecanismo | Capítulo (ano) | Status no `basalt` | Onde no `basalt` (símbolos, arquivos, issue) |
|---|---|---|---|
| Pareto de Quantização no Apple Silicon e Calibração de Outliers (Waves 12–17) | 2026; #1214 | suportado | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift) (`QuantizationParetoAnalyzer`, Zero-Swap Watchdog sobre `vm_stat`), [`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift) (`QuantizationPolicyEngine`), [`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift), [apple-silicon-quantization-pareto-2026.md](../research/apple-silicon-quantization-pareto-2026.md) e [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift) ([#1214](https://github.com/goodmai/basalt/issues/1214), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Contêiner `.bslt` RFC-001 e Proveniência de Lockfile (`BSL-301`..`BSL-303`) | 2026; RFC-001 | suportado | Empacotamento de artefatos `.bslt` alinhado em 16 KiB e mmap zero-copy (`--container bslt`, [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [`UniversalModelConverter+BSLT.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+BSLT.swift), [RFC-001](../rfc/RFC-001.md)) além de `basalt lock` / `basalt explain` ([`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift), [#1225](https://github.com/goodmai/basalt/issues/1225), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Paridade de Modelos e Quantização das Waves 12–17 (`Qwen4` MACaQ/MTP/PLE, `Gemma 4`, `Inkling 2`, `GigaChat4`, `Granite Docling V2`, `Unlimited-SVG`) | 2026 | suportado | `Qwen4` MACaQ + primitivas Metal fundidas ([`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), `#1205`, `#1232`), `Gemma 4` (`CellGemmaQuantizationGuard`, `MedGemma2RuntimeAdapter`, PV-MACaQ 3.2 bpw), `Inkling 2` P1–P3 (`#650`), `GigaChat4` (`#894`), `GraniteDocling` V2 (`granite_docling_v2`) e `DeepSeek-VL2` + `Unlimited-SVG` (`SVGStreamSanityHarness`, `#1235`, `#1239`). |
| Runtime Adaptativo e Planejamento Dinâmico de Topologia (`BSL-101..402`) | 2026–2027 | suportado | `BSL-101` (`TensorTopologyScanner`, `ArchitectureIntrospector`, IR exótica `BSL-401`), `BSL-103` (`UMACapacityPlanner`, `MemoryGovernor`), `BSL-201` (`DynamicGraphAssembler`, `LazyWeightStore`) e `BSL-202` (`AdaptiveKVScheduler`) impondo orçamentos de UMA quantizados/adaptados ([#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Kernel Metal fundido de flip do `MACaQ` e quantização 3D MoE / W4A4–W4A8 com pesos reais (`v0.18.0`) | 2026 | suportado | Kernel Metal fundido de flip, aceitação invariante à escala, desempate E2M1, destransformação 3D MoE MACaQ GGUF, `screenMXFP4`, `preScale` BF16 para DiT e fallback W4A4/W4A8 ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)). |
| Upcycling QK-Norm de Qwen3 para `PHOTON` e domínio verificável `TS Solver v3 95%` (`v0.18.0`) | 2026 | suportado | Upcycling opcional de QK-Norm de Qwen3 para `PHOTON` com `recGen` `L=1`, ida e volta em cache esparso, ordem de camadas U-Net e inicialização da ponte ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)), além de **TS Solver v3 95%** (95,00% de domínio em 7 buckets `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |
| Fechamentos multimodais com pesos reais da `v0.18.0` e PromptCache de `Qwen4-35B-A3B` + `Model X-Ray (Glass-Box)` | 2026 | suportado | Fechamentos com pesos reais para `Ideogram-4.6-dev`, `LTX-2.5` (DiT de 48L + VAE 3D), `Mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain` e `Theta-3B`, além de reutilização de PromptCache de `Qwen4-35B-A3B` e `ForwardProbe` do `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287), [#1289](https://github.com/goodmai/basalt/pull/1289)). |

**Total (atualizado até as Waves 12–17 e `v0.18.0`, 2026-12-11): 40 linhas — 28 suportados, 5 parciais, 7 ainda não.**
## **Bibliografia**

O índice bibliográfico inclui **141 fontes primárias** (artigos científicos, levantamentos sistemáticos, relatórios técnicos e repositórios abertos de 2018–2027) nos quais se baseia o texto da monografia:

> 1. Parameter-efficient fine-tuning in large language models: a survey of — [https://www.semanticscholar.org/paper/Parameter-efficient-fine-tuning-in-large-language-a-Wang-Chen/d5c4c77fa4504873e7dad8f9e640b81a7161d5aa](https://www.semanticscholar.org/paper/Parameter-efficient-fine-tuning-in-large-language-a-Wang-Chen/d5c4c77fa4504873e7dad8f9e640b81a7161d5aa)  
> 2. (PDF) Parameter-Efficient Fine-Tuning for Foundation Models — [https://www.researchgate.net/publication/388353705_Parameter-Efficient_Fine-Tuning_for_Foundation_Models](https://www.researchgate.net/publication/388353705_Parameter-Efficient_Fine-Tuning_for_Foundation_Models)  
> 3. Lora: Low-rank adaptation of large lan - arXiv — [https://arxiv.org/pdf/2106.09685](https://arxiv.org/pdf/2106.09685)  
> 4. QLoRA: Efficient Finetuning of Quantized LLMs - arXiv — [https://arxiv.org/html/2305.14314v1](https://arxiv.org/html/2305.14314v1)  
> 5. Large Language Models from Statistical Language Modelling to — [https://www.preprints.org/frontend/manuscript/6c58c59eaabde03070fc0b3b73fb607e/download_pub](https://www.preprints.org/frontend/manuscript/6c58c59eaabde03070fc0b3b73fb607e/download_pub)  
> 6. Augmenting Large Language Models with External Data Sources — [https://www.mdpi.com/2673-9585/6/3/13](https://www.mdpi.com/2673-9585/6/3/13)  
> 7. sustainability and energy efficiency in small language models — [https://www.aimspress.com/article/doi/10.3934/aci.2026009?viewType=HTML](https://www.aimspress.com/article/doi/10.3934/aci.2026009?viewType=HTML)  
> 8. LoRA: Low-Rank Adaptation of Large Language Models — [https://www.semanticscholar.org/paper/LoRA%3A-Low-Rank-Adaptation-of-Large-Language-Models-Hu-Shen/a8ca46b171467ceb2d7652fbfb67fe701ad86092](https://www.semanticscholar.org/paper/LoRA%3A-Low-Rank-Adaptation-of-Large-Language-Models-Hu-Shen/a8ca46b171467ceb2d7652fbfb67fe701ad86092)  
> 9. (PDF) QLoRA: Efficient Finetuning of Quantized LLMs - ResearchGate — [https://www.researchgate.net/publication/370981726_QLoRA_Efficient_Finetuning_of_Quantized_LLMs](https://www.researchgate.net/publication/370981726_QLoRA_Efficient_Finetuning_of_Quantized_LLMs)  
> 10. LoRA+: Efficient Low Rank Adaptation of Large Models — [https://www.semanticscholar.org/paper/LoRA%2B%3A-Efficient-Low-Rank-Adaptation-of-Large-Hayou-Ghosh/241eefc1bb11e693e0fef6977a65a0a822fb8f5e](https://www.semanticscholar.org/paper/LoRA%2B%3A-Efficient-Low-Rank-Adaptation-of-Large-Hayou-Ghosh/241eefc1bb11e693e0fef6977a65a0a822fb8f5e)  
> 11. A Survey on Memory-Efficient Fine-Tuning for Large Language Models — [https://aclanthology.org/2026.tacl-1.43.pdf](https://aclanthology.org/2026.tacl-1.43.pdf)  
> 12. Parameter-Efficient Fine-Tuning for Large Models - 库阅学术 — [https://kuluer.com/paper/doi/10.48550/arxiv.2403.14608](https://kuluer.com/paper/doi/10.48550/arxiv.2403.14608)  
> 13. Research on Fine-Tuning Large Language Models for Teaching — [https://icj-e.org/index.php/ojs/article/view/375](https://icj-e.org/index.php/ojs/article/view/375)  
> 14. (PDF) PEFT unlocked: methodologies, formulas, and applications in — [https://www.researchgate.net/publication/408442226_PEFT_unlocked_methodologies_formulas_and_applications_in_efficient_LLM_adaptation_with_a_specific_focus_on_LoRA](https://www.researchgate.net/publication/408442226_PEFT_unlocked_methodologies_formulas_and_applications_in_efficient_LLM_adaptation_with_a_specific_focus_on_LoRA)  
> 15. A Comprehensive Survey of Rank Budgeting LoRA Variants — [https://aclanthology.org/2026.findings-emnlp.2430.pdf](https://aclanthology.org/2026.findings-emnlp.2430.pdf)  
> 16. QATFactory: A Versatile, Deployment-Aligned Framework for ... - arXiv — [https://arxiv.org/pdf/2609.39223](https://arxiv.org/pdf/2609.39223)  
> 17. Is Fine-Tuning Better Than Prompt Engineering in 2026? - LLM Stats — [https://llm-stats.com/blog/research/fine-tuning-vs-prompt-engineering-2026](https://llm-stats.com/blog/research/fine-tuning-vs-prompt-engineering-2026)  
> 18. GRPO and DAPO: reward dispersion gates the learning signal — [https://diffio.ai/blog/grpo-dapo/](https://diffio.ai/blog/grpo-dapo/)  
> 19. LoRA Soups: Modular Skill Composition - Emergent Mind — [https://www.emergentmind.com/topics/lora-soups](https://www.emergentmind.com/topics/lora-soups)  
> 20. Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning — [https://www.alphaxiv.org/abs/2303.15647](https://www.alphaxiv.org/abs/2303.15647)  
> 21. PEFT: Parameter-Efficient Fine-Tuning Methods for LLMs — [https://huggingface.co/blog/samuellimabraz/peft-methods](https://huggingface.co/blog/samuellimabraz/peft-methods)  
> 22. LoRA-FA: Memory-efficient Low-rank Adaptation for Large ... - arXiv — [https://arxiv.org/html/2308.03303v1](https://arxiv.org/html/2308.03303v1)  
> 23. Universal Language Model Fine-tuning for Text Classification — [https://aclanthology.org/P18-1031/](https://aclanthology.org/P18-1031/)  
> 24. ULMFiT: Universal Language Model Fine-tuning for Text Classification — [https://www.ijamst.latticescipub.com/wp-content/uploads/papers/v4i6/E304904061024.pdf](https://www.ijamst.latticescipub.com/wp-content/uploads/papers/v4i6/E304904061024.pdf)  
> 25. ULMFiT: Universal Language Model Fine-tuning | PDF - Scribd — [https://www.scribd.com/document/463287643/1801-06146](https://www.scribd.com/document/463287643/1801-06146)  
> 26. (PDF) Universal Language Model Fine-tuning for Text Classification — [https://www.researchgate.net/publication/334116365_Universal_Language_Model_Fine-tuning_for_Text_Classification](https://www.researchgate.net/publication/334116365_Universal_Language_Model_Fine-tuning_for_Text_Classification)  
> 27. VeRA: Vector-based Random Matrix Adaptation - arXiv — [https://arxiv.org/pdf/2310.11454](https://arxiv.org/pdf/2310.11454)  
> 28. Parameter-Efficient Transfer Learning for NLP — [https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf)  
> 29. SeMi-LoRA: Enhancing Low-Rank Adaptation via Separation ... - IJCAI — [https://ijcai.org/proceedings/2026/671](https://ijcai.org/proceedings/2026/671)  
> 30. Advancing Parameter Efficiency in Fine-tuning via Representation — [https://research.monash.edu/files/775801175/775800129-oa.pdf](https://research.monash.edu/files/775801175/775800129-oa.pdf)  
> 31. arXiv:2402.15179v3 [cs.LG] 2 Jun 2024 — [https://arxiv.org/pdf/2402.15179](https://arxiv.org/pdf/2402.15179)  
> 32. Low-Rank Adaptation with Task-Relevant Feature Enhancement for — [https://openreview.net/pdf?id=nqiFYh5VOV](https://openreview.net/pdf?id=nqiFYh5VOV)  
> 33. Parameter-Efficient Fine-Tuning for Foundation Models - GitHub — [https://github.com/THUDM/Awesome-Parameter-Efficient-Fine-Tuning-for-Foundation-Models/blob/main/README.md](https://github.com/THUDM/Awesome-Parameter-Efficient-Fine-Tuning-for-Foundation-Models/blob/main/README.md)  
> 34. EXPLORING SPARSITY FOR PARAMETER EFFICIENT FINE — [https://openreview.net/pdf/42192f55682f2bb63496ee2dde448ee782ab8995.pdf](https://openreview.net/pdf/42192f55682f2bb63496ee2dde448ee782ab8995.pdf)  
> 35. LoRA: Low-Rank Adaptation of Large Language Models - arXiv — [https://arxiv.org/html/2106.09685v2](https://arxiv.org/html/2106.09685v2)  
> 36. A Unified Study of LoRA Variants: Taxonomy, Review, Codebase — [https://www.researchgate.net/publication/400340640_A_Unified_Study_of_LoRA_Variants_Taxonomy_Review_Codebase_and_Empirical_Evaluation](https://www.researchgate.net/publication/400340640_A_Unified_Study_of_LoRA_Variants_Taxonomy_Review_Codebase_and_Empirical_Evaluation)  
> 37. LoRA: Low-Rank Adaptation of Large Language Models - alphaXiv — [https://www.alphaxiv.org/abs/2106.09685](https://www.alphaxiv.org/abs/2106.09685)  
> 38. LoRA & QLoRA: Fine-tuning LLMs on a Budget : Guide | Tensoria — [https://tensoria.fr/en/blog/lora-qlora-fine-tuning-guide](https://tensoria.fr/en/blog/lora-qlora-fine-tuning-guide)  
> 39. AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine — [https://arxiv.org/html/2303.10512v2](https://arxiv.org/html/2303.10512v2)  
> 40. Parameter-Efficient Fine-Tuning for Low-Resource Text-to-Speech — [https://www.isca-archive.org/interspeech_2025/kwon25_interspeech.pdf](https://www.isca-archive.org/interspeech_2025/kwon25_interspeech.pdf)  
> 41. LoRA - Hugging Face — [https://huggingface.co/docs/peft/main/en/package_reference/lora](https://huggingface.co/docs/peft/main/en/package_reference/lora)  
> 42. AltLoRA: Towards Better Gradient Approximation in Low-Rank — [https://openreview.net/pdf?id=9YNJ03jYsU](https://openreview.net/pdf?id=9YNJ03jYsU)  
> 43. tune a huge model by training two tiny matrices - Govind Waghmare — [https://www.govindwaghmare.me/papers/pdf/lora-low-rank-adaptation.pdf](https://www.govindwaghmare.me/papers/pdf/lora-low-rank-adaptation.pdf)  
> 44. LoRA: Efficient Adaptation for LLMs | PDF - Scribd — [https://www.scribd.com/document/640655468/LORA-LOW-RANK-ADAPTATION-OF-LARGE-LANGUAGE-MODELS-2106-09685](https://www.scribd.com/document/640655468/LORA-LOW-RANK-ADAPTATION-OF-LARGE-LANGUAGE-MODELS-2106-09685)  
> 45. Parameter-Efficient Fine Tuning Technique In Lightweight Large — [https://www.ijsrtjournal.com/article/parameter-efficient-fine-tuning-technique-in-lightweight-large-language-models-a-comprehensive-review-of-architectures-techniques-applications-challenges-and-future-directions](https://www.ijsrtjournal.com/article/parameter-efficient-fine-tuning-technique-in-lightweight-large-language-models-a-comprehensive-review-of-architectures-techniques-applications-challenges-and-future-directions)  
> 46. lora based parameter efficient fine-tuning using optimal quantization — [https://openreview.net/pdf?id=v4Bl6tfaaO](https://openreview.net/pdf?id=v4Bl6tfaaO)  
> 47. Trans-LoRA : towards data-free Transferable Parameter Efficient — [https://neurips.cc/virtual/2024/poster/94447](https://neurips.cc/virtual/2024/poster/94447)  
> 48. LoRA based Parameter Efficient Fine-Tuning using Optimal — [https://openreview.net/pdf?id=nYyCgHzStF](https://openreview.net/pdf?id=nYyCgHzStF)  
> 49. 1 Introduction - arXiv — [https://arxiv.org/html/2610.37206v1](https://arxiv.org/html/2610.37206v1)  
> 50. Post-Training: RLHF, DPO, and What Builds the Frontier — [https://blog.prompt20.com/posts/post-training-rlhf-dpo/](https://blog.prompt20.com/posts/post-training-rlhf-dpo/)  
> 51. Alignment Methods for Language Models: A Machine Learning — [https://icml.cc/media/icml-2025/Slides/40005_OUy4ZIT.pdf](https://icml.cc/media/icml-2025/Slides/40005_OUy4ZIT.pdf)  
> 52. Alignment Methods for Language Models | PDF - Scribd — [https://www.scribd.com/document/1078086760/Alignment-Methods-for-Language-Models](https://www.scribd.com/document/1078086760/Alignment-Methods-for-Language-Models)  
> 53. (PDF) Bayesian-LoRA: LoRA based Parameter Efficient Fine-Tuning — [https://www.researchgate.net/publication/381580163_Bayesian-LoRA_LoRA_based_Parameter_Efficient_Fine-Tuning_using_Optimal_Quantization_levels_and_Rank_Values_trough_Differentiable_Bayesian_Gates](https://www.researchgate.net/publication/381580163_Bayesian-LoRA_LoRA_based_Parameter_Efficient_Fine-Tuning_using_Optimal_Quantization_levels_and_Rank_Values_trough_Differentiable_Bayesian_Gates)  
> 54. A Bayesian Interpretation of Adaptive Low-Rank Adaptation — [https://publications.idiap.ch/attachments/papers/2025/Chen_ICASSP_2025.pdf](https://publications.idiap.ch/attachments/papers/2025/Chen_ICASSP_2025.pdf)  
> 55. ElaLoRA: Elastic & Learnable Low-Rank Adaptation for Efficient — [https://arxiv.org/html/2504.00254](https://arxiv.org/html/2504.00254)  
> 56. A Comparative Evaluation of QLoRA and AdaLoRA for Parameter — [https://journals.adbascientific.com/aiapp/article/download/111/108/1416](https://journals.adbascientific.com/aiapp/article/download/111/108/1416)  
> 57. AdaLoRA - Hugging Face — [https://huggingface.co/docs/peft/package_reference/adalora](https://huggingface.co/docs/peft/package_reference/adalora)  
> 58. PRILoRA: Pruned and Rank-Increasing Low-Rank Adaptation — [https://aclanthology.org/2024.findings-eacl.18.pdf](https://aclanthology.org/2024.findings-eacl.18.pdf)  
> 59. arXiv:2401.11316v1 [cs.CL] 20 Jan 2024 — [https://arxiv.org/pdf/2401.11316](https://arxiv.org/pdf/2401.11316)  
> 60. QLoRA: Efficient Finetuning of Quantized LLMs - alphaXiv — [https://www.alphaxiv.org/abs/2305.14314](https://www.alphaxiv.org/abs/2305.14314)  
> 61. LoRA-Fine-Tuning-Aware Quantization for Large Language Models — [https://arxiv.org/html/2310.08659v1](https://arxiv.org/html/2310.08659v1)  
> 62. RA-LoRA: Rank-Adaptive Parameter-Efficient Fine-Tuning for — [https://aclanthology.org/2024.findings-acl.933.pdf](https://aclanthology.org/2024.findings-acl.933.pdf)  
> 63. Rank-Insensitive LoRA-Based Quantization Error Compensation for — [https://ojs.aaai.org/index.php/AAAI/article/view/33990/36145](https://ojs.aaai.org/index.php/AAAI/article/view/33990/36145)  
> 64. LoRA-FA: Memory-efficient Low-rank Adaptation for Large Language — [https://openreview.net/forum?id=RbKThNNFxr](https://openreview.net/forum?id=RbKThNNFxr)  
> 65. The Primacy of Magnitude in Low-Rank Adaptation - arXiv — [https://arxiv.org/html/2507.06558v2](https://arxiv.org/html/2507.06558v2)  
> 66. A Categorical Atlas of Parameter-Efficient Fine-Tuning - arXiv — [https://arxiv.org/html/2610.12728v1](https://arxiv.org/html/2610.12728v1)  
> 67. longlora: efficient fine-tuning of long- context large language models — [https://arxiv.org/pdf/2309.12307](https://arxiv.org/pdf/2309.12307)  
> 68. LongLoRA: Efficient Fine-tuning of Long-Context Large Language — [https://www.alphaxiv.org/abs/2309.12307](https://www.alphaxiv.org/abs/2309.12307)  
> 69. GitHub - sarvechqadir/LongLora — [https://github.com/sarvechqadir/LongLora](https://github.com/sarvechqadir/LongLora)  
> 70. TIES-MERGING: Resolving Interference When Merging Models - NIPS — [https://papers.neurips.cc/paper_files/paper/2023/file/1644c9af28ab7916874f6fd6228a9bcf-Paper-Conference.pdf](https://papers.neurips.cc/paper_files/paper/2023/file/1644c9af28ab7916874f6fd6228a9bcf-Paper-Conference.pdf)  
> 71. TIES-Merging: Resolving Interference When Merging Models — [https://www.alphaxiv.org/abs/2306.01708](https://www.alphaxiv.org/abs/2306.01708)  
> 72. Fine-Tuning with LoRA & QLoRA - AI Engineering from Scratch — [https://aiengineeringfromscratch.com/learn/llm-engineering/fine-tuning-lora](https://aiengineeringfromscratch.com/learn/llm-engineering/fine-tuning-lora)  
> 73. Arcee's MergeKit: A Toolkit for Merging Large Language Models — [https://www.researchgate.net/publication/386189130_Arcee's_MergeKit_A_Toolkit_for_Merging_Large_Language_Models](https://www.researchgate.net/publication/386189130_Arcee's_MergeKit_A_Toolkit_for_Merging_Large_Language_Models)  
> 74. LoRA - PEFT - Hugging Face — [https://huggingface.co/docs/peft/v0.12.0/en/package_reference/lora](https://huggingface.co/docs/peft/v0.12.0/en/package_reference/lora)  
> 75. TIES-Merging: Robust Model Integration - Emergent Mind — [https://www.emergentmind.com/topics/ties-merging](https://www.emergentmind.com/topics/ties-merging)  
> 76. DoRA: Weight-Decomposed Low-Rank Adaptation - arXiv — [https://arxiv.org/pdf/2402.09353](https://arxiv.org/pdf/2402.09353)  
> 77. Introducing DoRA, a High-Performing Alternative to LoRA for Fine — [https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/](https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/)  
> 78. DoRA: Weight-Decomposed Low-Rank Adaptation — [https://self-supervised.cs.jhu.edu/fa2024/files/presentations/11-5-Adaptation-Guan-Bafna.pdf](https://self-supervised.cs.jhu.edu/fa2024/files/presentations/11-5-Adaptation-Guan-Bafna.pdf)  
> 79. DoRA: Weight-Decomposed Low-Rank Adaptation [Quick Review] — [https://liner.com/review/dora-weightdecomposed-lowrank-adaptation](https://liner.com/review/dora-weightdecomposed-lowrank-adaptation)  
> 80. DoRA Surpasses LORA: A New Frontier in Weight-Decomposed — [https://medium.com/@az.tayyebi/dora-surpasses-lora-a-new-frontier-in-weight-decomposed-low-rank-adaptation-c0602a3c060c](https://medium.com/@az.tayyebi/dora-surpasses-lora-a-new-frontier-in-weight-decomposed-low-rank-adaptation-c0602a3c060c)  
> 81. DoRA: Weight-Decomposed Low-Rank Adaptation - GitHub — [https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bn/liu24bn.pdf](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bn/liu24bn.pdf)  
> 82. Fine-tuning and low-rank adaptation: a reader on changing a model — [https://www.secsig.org/research-library/artificial-intelligence/fine-tuning-and-lora/](https://www.secsig.org/research-library/artificial-intelligence/fine-tuning-and-lora/)  
> 83. RoRA: Efficient Fine-Tuning of LLM with Reliability Optimization for — [https://www.researchgate.net/publication/387862957_RoRA_Efficient_Fine-Tuning_of_LLM_with_Reliability_Optimization_for_Rank_Adaptation](https://www.researchgate.net/publication/387862957_RoRA_Efficient_Fine-Tuning_of_LLM_with_Reliability_Optimization_for_Rank_Adaptation)  
> 84. DoRA: Weight-Decomposed Low-Rank Adaptation - Shih-Yang Liu — [https://nbasyl.github.io/DoRA-project-page/](https://nbasyl.github.io/DoRA-project-page/)  
> 85. LoRA+: Efficient Low Rank Adaptation of Large Models | alphaXiv — [https://www.alphaxiv.org/abs/2402.12354](https://www.alphaxiv.org/abs/2402.12354)  
> 86. LoRA+: Efficient Low Rank Adaptation of Large Models - OpenReview — [https://openreview.net/pdf?id=NEv8YqBROO](https://openreview.net/pdf?id=NEv8YqBROO)  
> 87. GitHub - nikhilgsh/loraplus — [https://github.com/nikhil-ghosh-berkeley/loraplus](https://github.com/nikhil-ghosh-berkeley/loraplus)  
> 88. PiSSA: Principal Singular Values and Singular Vectors Adaptation of — [https://github.com/GraphPKU/PiSSA](https://github.com/GraphPKU/PiSSA)  
> 89. ORTHONORMAL REGULARIZATION IN LOW-RANK ADAPTATION — [https://openreview.net/pdf?id=qE5RqmebGG](https://openreview.net/pdf?id=qE5RqmebGG)  
> 90. OLoRA: Orthonormal Low-Rank Adaptation of Large Language — [https://www.researchgate.net/publication/381158048_OLoRA_Orthonormal_Low-Rank_Adaptation_of_Large_Language_Models](https://www.researchgate.net/publication/381158048_OLoRA_Orthonormal_Low-Rank_Adaptation_of_Large_Language_Models)  
> 91. SALTQ: SALIENCY-ALLOCATED LOW-BIT TRAINABILITY FOR — [https://openreview.net/pdf?id=2lYGsmAKvN](https://openreview.net/pdf?id=2lYGsmAKvN)  
> 92. LoRA · Hugging Face - 抱抱脸文档 — [https://hugging-face.cn/docs/peft/developer_guides/lora](https://hugging-face.cn/docs/peft/developer_guides/lora)  
> 93. Put the Space of LoRA Initialization to the Extreme to Preserve Pre — [https://ojs.aaai.org/index.php/AAAI/article/view/40608/44569](https://ojs.aaai.org/index.php/AAAI/article/view/40608/44569)  
> 94. Aochuan Chen - Google Scholar — [https://scholar.google.com/citations?user=7pY-Ie8AAAAJ&hl=en](https://scholar.google.com/citations?user=7pY-Ie8AAAAJ&hl=en)  
> 95. Granular Low-Rank Adaptation for Parameter-Efficient Fine-Tuning — [https://www.researchgate.net/publication/411800287_GraLoRA_Granular_Low-Rank_Adaptation_for_Parameter-Efficient_Fine-Tuning](https://www.researchgate.net/publication/411800287_GraLoRA_Granular_Low-Rank_Adaptation_for_Parameter-Efficient_Fine-Tuning)  
> 96. MEMORY-EFFICIENT LLM TRAINING - GALORE - OpenReview — [https://openreview.net/pdf?id=AzqPyO22zt](https://openreview.net/pdf?id=AzqPyO22zt)  
> 97. Memory-Efficient LLM Training by Gradient Low-Rank Projection — [https://arxiv.org/html/2403.03507](https://arxiv.org/html/2403.03507)  
> 98. adaptive gradient rank and moments for memory-efficient llms training — [https://openreview.net/pdf?id=LvNROciCne](https://openreview.net/pdf?id=LvNROciCne)  
> 99. Daily Papers - Hugging Face — [https://huggingface.co/papers?q=RL-tuned%20LoRA](https://huggingface.co/papers?q=RL-tuned%20LoRA)  
> 100. Chenyu Zhu - Homepage — [https://zcy233035.github.io/](https://zcy233035.github.io/)  
> 101. How GRPO Actually Updates a Model - DEV Community — [https://dev.to/tisha/how-grpo-actually-updates-a-model-1hf0](https://dev.to/tisha/how-grpo-actually-updates-a-model-1hf0)  
> 102. GRPO Trainer - Hugging Face — [https://huggingface.co/docs/trl/v0.25.0/en/grpo_trainer](https://huggingface.co/docs/trl/v0.25.0/en/grpo_trainer)  
> 103. Reinforcement Learning from Human Feedback - arXiv — [https://arxiv.org/html/2504.12501v12](https://arxiv.org/html/2504.12501v12)  
> 104. Alignment with Pointwise Regression and Exact Partition Functions — [https://papers.nips.cc/paper_files/paper/2025/file/94840c41497ead6a84f493f029eba7fa-Paper-Conference.pdf](https://papers.nips.cc/paper_files/paper/2025/file/94840c41497ead6a84f493f029eba7fa-Paper-Conference.pdf)  
> 105. SimPO: Simple Preference Optimization with a Reference-Free — [https://openreview.net/forum?id=3Tzcot1LKb](https://openreview.net/forum?id=3Tzcot1LKb)  
> 106. Simple Preference Optimization with a Reference-Free Reward - NIPS — [https://papers.nips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract-Conference.html](https://papers.nips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract-Conference.html)  
> 107. What Is ORPO (Odds Ratio Preference Optimisation)? - Innoline — [https://innoline.ai/en/glossary/orpo/](https://innoline.ai/en/glossary/orpo/)  
> 108. Hybrid Routing for a Mixture of LoRA Experts — [https://ojs.aaai.org/index.php/AAAI/article/download/40383/44344](https://ojs.aaai.org/index.php/AAAI/article/download/40383/44344)  
> 109. LoRA Soups: Merging LoRAs for Practical Skill Composition Tasks — [https://www.alphaxiv.org/abs/2410.13025](https://www.alphaxiv.org/abs/2410.13025)  
> 110. LORA: EFFICIENT AND EFFECTIVE LOW-RANK ADAPTATION — [https://proceedings.iclr.cc/paper_files/paper/2026/file/7b434657e8b8c3bfbf1d61d6e0026f90-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/7b434657e8b8c3bfbf1d61d6e0026f90-Paper-Conference.pdf)  
> 111. LRAgent: Efficient KV Cache Sharing for Multi-LoRA LLM Agents — [https://arxiv.org/html/2602.01053v2](https://arxiv.org/html/2602.01053v2)  
> 112. Fine-Tuning LLMs 2026: LoRA, QLoRA, DPO, GRPO - Future AGI — [https://futureagi.com/blog/fine-tuning-llms-unlocking-peak-performance/](https://futureagi.com/blog/fine-tuning-llms-unlocking-peak-performance/)  
> 113. DAPO: An Open-Source LLM Reinforcement Learning System at Scale — [https://arxiv.org/pdf/2503.14476](https://arxiv.org/pdf/2503.14476)  
> 114. SeedLoRA: A Fusion Approach to Efficient LLM Fine-Tuning — [https://icml.cc/virtual/2025/poster/46328](https://icml.cc/virtual/2025/poster/46328)  
> 115. Lora Qlora Recipes (Grade A) - Claude Skill - Skills Directory — [https://www.skillsdirectory.com/skills/thedixitjain-lora-qlora-recipes](https://www.skillsdirectory.com/skills/thedixitjain-lora-qlora-recipes)  
> 116. Extended Abstract - CS 224R Deep Reinforcement Learning — [https://cs224r.stanford.edu/projects/pdfs/Mark%20William%20Gernitis%20submission_416285813/Final_Report_3.pdf](https://cs224r.stanford.edu/projects/pdfs/Mark%20William%20Gernitis%20submission_416285813/Final_Report_3.pdf)  
> 117. Connecting Low-Rank Adapters and Policy Stability in GRPO Fine — [https://www.merl.com/publications/docs/TR2026-092.pdf](https://www.merl.com/publications/docs/TR2026-092.pdf)  
> 118. How a Physics Student Reproduced Cutting-Edge RL Research in — [https://medium.com/@amberljc/how-i-reproduced-cutting-edge-lora-research-from-thinking-machines-lab-by-just-prompting-the-agent-cbbe04c7d926](https://medium.com/@amberljc/how-i-reproduced-cutting-edge-lora-research-from-thinking-machines-lab-by-just-prompting-the-agent-cbbe04c7d926)  
> 119. NeMo - chrislabs.ai — [https://www.chrislabs.ai/nvidia-software/nemo](https://www.chrislabs.ai/nvidia-software/nemo)  
> 120. arXiv:2504.00254v1 [cs.LG] 31 Mar 2025 — [https://arxiv.org/pdf/2504.00254?](https://arxiv.org/pdf/2504.00254?)  
> 121. The Primacy of Magnitude in Low-Rank Adaptation - OpenReview — [https://openreview.net/forum?id=s4LnWgjacg](https://openreview.net/forum?id=s4LnWgjacg)  
> 122. (PDF) LoRAFusion: Efficient LoRA Fine-Tuning for LLMs — [https://www.researchgate.net/publication/396093963_LoRAFusion_Efficient_LoRA_Fine-Tuning_for_LLMs](https://www.researchgate.net/publication/396093963_LoRAFusion_Efficient_LoRA_Fine-Tuning_for_LLMs)  
> 123. Naive Prompt Optimization: Rethinking the Need for Complex ... - arXiv — [https://arxiv.org/html/2608.27266v1](https://arxiv.org/html/2608.27266v1)  
> 124. GEPA: The Game-Changing DSPy Optimizer for Agentic AI — [https://shashikantjagtap.net/gepa-the-game-changing-dspy-optimizer-for-agentic-ai/](https://shashikantjagtap.net/gepa-the-game-changing-dspy-optimizer-for-agentic-ai/)  
> 125. Fine-Tuning and Prompt Optimization: Two Great Steps that Work — [https://www.researchgate.net/publication/386199911_Fine-Tuning_and_Prompt_Optimization_Two_Great_Steps_that_Work_Better_Together](https://www.researchgate.net/publication/386199911_Fine-Tuning_and_Prompt_Optimization_Two_Great_Steps_that_Work_Better_Together)  
> 126. 3 Ways NVFP4 Accelerates AI Training and Inference — [https://developer.nvidia.com/blog/3-ways-nvfp4-accelerates-ai-training-and-inference/](https://developer.nvidia.com/blog/3-ways-nvfp4-accelerates-ai-training-and-inference/)  
> 127. Best GPU for LLMs in 2027 | Inference, Fine-Tuning, Training — [https://hostkey.com/blog/231-how-to-choose-a-gpu-for-llms-in-2027-inference-fine-tuning-and-training/](https://hostkey.com/blog/231-how-to-choose-a-gpu-for-llms-in-2027-inference-fine-tuning-and-training/)  
> 128. Technical Deep Dive into AMD MLPerf Training v6.1 Results — [https://rocm.blogs.amd.com/artificial-intelligence/mlperf-training-v6.1/README.html](https://rocm.blogs.amd.com/artificial-intelligence/mlperf-training-v6.1/README.html)  
> 129. Parameter-Efficient Fine-Tuning with Learnable Rank - arXiv — [https://arxiv.org/html/2606.04325v1](https://arxiv.org/html/2606.04325v1)  
> 130. Shih-Yang Liu | alphaXiv — [https://www.alphaxiv.org/@shih-yang-liu](https://www.alphaxiv.org/@shih-yang-liu)  
> 131. Quantization, LoRA & Serving: LLM Deployment Guide 2025 — [https://datacouch.io/blog/quantization-lora-serving-efficient-llm-deployment-guide/](https://datacouch.io/blog/quantization-lora-serving-efficient-llm-deployment-guide/)  
> 132. Context Compression for Long-Horizon AI Agents: Lifecycle — [https://www.preprints.org/manuscript/202607.0924](https://www.preprints.org/manuscript/202607.0924)  
> 133. ChunkKV: Semantic-Preserving KV Cache Compression for Efficient — [https://www.researchgate.net/publication/411791924_ChunkKV_Semantic-Preserving_KV_Cache_Compression_for_Efficient_Long-Context_LLM_Inference](https://www.researchgate.net/publication/411791924_ChunkKV_Semantic-Preserving_KV_Cache_Compression_for_Efficient_Long-Context_LLM_Inference)  
> 134. PatchKV: Weight-Space Compensation of KV Cache - arXiv — [https://arxiv.org/html/2609.39329](https://arxiv.org/html/2609.39329)  
> 135. Top 20 LLM (Large Language Models) Interview Questions: [2026] — [https://www.techinterview.net/questions/large-language-models-interview-questions](https://www.techinterview.net/questions/large-language-models-interview-questions)  
> 136. When Does Fine-Tuning Overtake Prompting? An Accuracy and — [https://openreview.net/pdf?id=DONjzNvUq2](https://openreview.net/pdf?id=DONjzNvUq2)  
> 137. Apple MLX in 2026: A Developer Guide to Local AI on Mac — [https://www.digitalapplied.com/blog/apple-mlx-framework-local-ai-developers-2026-guide](https://www.digitalapplied.com/blog/apple-mlx-framework-local-ai-developers-2026-guide)  
> 138. Train Your Own LLM on MacBook: A Fine-tuning Guide with MLX — [https://medium.com/@dummahajan/train-your-own-llm-on-macbook-a-15-minute-guide-with-mlx-6c6ed9ad036a](https://medium.com/@dummahajan/train-your-own-llm-on-macbook-a-15-minute-guide-with-mlx-6c6ed9ad036a)  
> 139. Efficient Fine-tuning of Large Language Models Based on — [https://www.researchgate.net/publication/400517693_Efficient_Fine-tuning_of_Large_Language_Models_Based_on_Parameter-efficient_LoRA_Techniques](https://www.researchgate.net/publication/400517693_Efficient_Fine-tuning_of_Large_Language_Models_Based_on_Parameter-efficient_LoRA_Techniques)  
> 140. Hebbian-Guided Bi-Directional Rank Adaptation for Parameter — [https://aclanthology.org/2026.findings-acl.954.pdf](https://aclanthology.org/2026.findings-acl.954.pdf)  
> 141. arXiv:2308.12043v1 [cs.CL] 23 Aug 2023 — [https://arxiv.org/pdf/2308.12043](https://arxiv.org/pdf/2308.12043)
