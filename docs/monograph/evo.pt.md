# **A Evolução das Arquiteturas de Redes Neurais, Mecanismos Matemáticos e Algoritmos de Treinamento (1958–2027): Uma Monografia Cronológica, Benchmarks, Implementações de Referência e Bibliografia**

**Autor:** Aleksei Boklag · **Licença:** texto [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), listagens de código MIT · Publicado em [basalt](https://github.com/goodmai/basalt), 26 de novembro de 2026 · Traduzido do original em russo com assistência de IA; a [versão russa](evo.ru.md) é a versão de referência. · Idiomas: [Русский](evo.ru.md) · **English** · [Français](evo.fr.md) · [Español](evo.es.md) · [中文](evo.zh.md) · [العربية](evo.ar.md) · [日本語](evo.ja.md) · [Bahasa Indonesia](evo.id.md) · [Kiswahili](evo.sw.md)

Ao longo de sete décadas de desenvolvimento — desde o perceptron de hardware Mark I (1958) até os modelos híbridos esparsos de trilhões de parâmetros, sistemas de fala full-duplex e transformadores de difusão de profundidade recorrente na virada de 2026–2027 —, a teoria e a engenharia de redes neurais evoluíram ao longo de quatro eixos matemáticos fundamentais: **topologia de roteamento de pesos** (de matrizes densas a Mixture-of-Experts de granularidade fina em um subespaço latente), **compressão de contexto temporal** (de RNNs não lineares e atenção quadrática ![](images/image1.png) a modelos duais de espaço de estados, à regra delta e à atenção esparsa alinhada ao hardware), **profundidade de computação iterativa** (de conexões residuais a hiperconexões projetadas sobre a variedade de Birkhoff e loops de raciocínio latente) e **transporte probabilístico contínuo e discreto** (de limites variacionais a fluxos de Flow Matching retificados, autoencoders causais 3D e quantização vetorial residual de áudio)1. Esta monografia apresenta uma reconstrução contínua ano a ano dessa evolução, com granularidade de exatamente um ano por capítulo ao longo de todo o período de 70 anos, de **1958 a 2027**. Ela abre com um guia de leitura e um glossário rigoroso de notação tensorial, e fecha com tabelas resumidas de benchmarks verificados (Apêndice A), implementações de referência executáveis em PyTorch de todos os mecanismos-chave (Apêndice B) e uma bibliografia sistematizada de **445 artigos científicos, livros fundamentais e repositórios abertos**6.  
Ao interpretar as métricas empíricas, duas ressalvas metodológicas devem ser mantidas em mente em **25 de novembro de 2026**. Primeiro, os resultados das arquiteturas emblemáticas de 2025–2026 (DeepSeek-V3.2 e V4 Pro, Kimi K2.5 e K3, Qwen3.8, Gemma 4, GLM-5, Nemotron 3 e 3.5, Wan 2.2, LTX-2.5, PersonaPlex) dependem substancialmente do orçamento de raciocínio alocado na inferência (reasoning\_effort, comprimento da trajetória de CoT), do formato de quantização (BF16, FP8, MXFP4, NVFP4) e dos protocolos de avaliação; o texto e as tabelas do Apêndice A distinguem, portanto, os dados dos relatórios técnicos dos desenvolvedores de medições independentes (Artificial Analysis, Epoch AI, InferenceX, Full-Duplex-Bench)10. Segundo, o capítulo de **2027** baseia-se exclusivamente em trabalhos documentados até novembro de 2026 que foram aceitos nos anais das conferências de inverno–primavera de 2027 (WACV 2027, AAAI/IAAI 2027, WSDM 2027, DATE 2027) e em submissões abertas revisadas por pares do ICLR 2027 na plataforma OpenReview, sem previsões especulativas15.

## **Introdução: A Arquitetônica da Evolução das Redes Neurais e um Guia de Leitura**

A história do aprendizado profundo é frequentemente contada como uma série de "invernos" desconexos e saltos empíricos repentinos, mas uma análise das fontes primárias revela uma linhagem matemática contínua de ideias7. O método contínuo das equações adjuntas de Henry Kelley (1960), a descida de gradiente estocástico de ponta a ponta de Shun'ichi Amari para redes de cinco camadas (1967), as redes polinomiais de oito camadas de Alexey Ivakhnenko (1965–1971) e a diferenciação automática em modo reverso de Seppo Linnainmaa (1970, 1976\) formaram o aparato analítico completo do treinamento muito antes de o backpropagation se tornar amplamente difundido no ano de 1986 7. Uma ligação genética igualmente direta conecta a regra de correção de erro de Widrow–Hoff (1960) e os Fast Weight Programmers (1991–1992, 2021\) aos transformadores lineares modernos baseados na regra delta (DeltaNet, Gated DeltaNet, Kimi Delta Attention, RWKV-7), reformulados em operações matriciais paralelas em bloco nos núcleos tensoriais de GPU9.  
Macroscopicamente, a trajetória de 70 anos reduz-se à fusão de quatro linhas historicamente isoladas, através de três eras tecnológicas, em uma única pilha multimodal de 2026–2027 1:

| Eixo de projeto | Fundação clássica (1958–2011) | Era das redes profundas e da atenção (2012–2023) | Núcleo convergente (2024–2027) |
| :---- | :---- | :---- | :---- |
| **Capacidade de pesos e roteamento** | Perceptron, MLP, mistura local de especialistas MoE (1991) | Sparsely-Gated MoE, Switch Top-1, Mixtral Top-2 | **LatentMoE** Shared \+ Routed de granularidade fina com balanceamento sem perda (sem penalidades de perda auxiliar)27 |
| **Memória de contexto temporal** | Redes de Amari–Hopfield, RNN, LSTM com forget gate, Fast Weights | Atenção escalada ![](images/image1.png), RoPE, GQA, FlashAttention, S4, Mamba | Híbridos 3:1 (**Gated DeltaNet / KDA / Mamba-3** \+ **MLA / DSA / CSA**) com janela de mais de 1M de tokens4 |
| **Topologia e profundidade de computação** | Neocognitron, LeNet, autoencoders camada a camada, normalização de pesos | ResNet, Pre-LN, RMSNorm, ACT, Universal Transformer, DEQ, ViT | Hiperconexões no politopo de Birkhoff (**mHC**), **Attention Residuals** e redes em loop (**Huginn, Ouro, PLT**)2 |
| **Transporte probabilístico e codecs** | Máquinas de Boltzmann, RBM (CD\-![](images/image2.png)), Score Matching e DSM (2005–2011) | VAE, GAN, VQ-VAE, DDPM/SDE, SoundStream/EnCodec (RVQ), LDM, DiT | **Rectified Flow / MMDiT**, alinhamento **REPA**, difusão mascarada de texto (**dLLM**) e o codec Full-Duplex **Mimi** (12,5 Hz)26 |

Para o uso eficiente desta obra de referência, recomenda-se a seguinte ordem de leitura:

> 1. **Um sistema unificado de notação (próxima seção):** antes de ler as fórmulas e o código, consulte o glossário de dimensões tensoriais e de vinte e dois mecanismos básicos — ele elimina discrepâncias entre a terminologia da teoria de controle (SSM), da física estatística (difusão) e do processamento de fala (transdutores e codecs).  
> 2. **Busca cronológica e por domínio nos capítulos (1958–2027):** cada um dos 70 capítulos é intitulado com um ano e traz, em sua primeira linha, etiquetas de filtro por domínio (Fundamentos, Otimização, Encoder, Attention/LLM, MoE, Loops/SSM, Difusão, Vídeo, STT, TTS, STS). Dentro de um capítulo você encontrará a derivação matemática do mecanismo-chave do ano, seus compromissos computacionais e referências na forma (No. 1)–(No. 445\) para o índice bibliográfico completo.  
> 3. **Verificação quantitativa (Apêndice A):** para comparação rápida de modelos, utilize a Tabela A.1 (o índice ano a ano ao longo de 70 anos) e as Tabelas de perfil A.2–A.6 (arquiteturas e benchmarks de LLMs, modelos em loop e de difusão, geradores de vídeo, sistemas de fala e bibliotecas de código aberto).  
> 4. **Implementação de engenharia (Apêndice B):** doze listagens modulares em PyTorch (B.1–B.12) permitem passar diretamente das equações analíticas para código tensorial funcional para cada mecanismo.

## **Glossário de Termos e Notação Matemática**

A tabela abaixo fixa as dimensões e os operadores comuns utilizados em todos os capítulos e listagens da monografia:

| Notação | Objeto matemático e dimensão | Significado físico / algorítmico |
| :---- | :---- | :---- |
| **![](images/image3.png)** | Números naturais ![](images/image4.png) | Tamanho do mini-lote (![](images/image5.png)), comprimento da sequência de tokens ou quadros (![](images/image6.png)), dimensão oculta do modelo (![](images/image7.png) ou ![](images/image8.png)) |
| ![](images/image9.png) | Números naturais ![](images/image4.png) | Número de camadas físicas únicas (![](images/image10.png)) e número de iterações recorrentes em profundidade / loops (![](images/image11.png))3 |
| ![](images/image12.png) | Números naturais ![](images/image4.png) | Número de cabeças de consulta (![](images/image13.png)), número de cabeças de chave-valor (![](images/image14.png) em GQA/MQA) e a dimensão de uma única cabeça (![](images/image15.png))30 |
| ![](images/image16.png) | Vetores ![](images/image17.png) | Vetor de entrada no passo ![](images/image18.png) e estado oculto na camada ![](images/image19.png) no passo ![](images/image18.png) |
| ![](images/image20.png) | Matriz ![](images/image21.png) ou vetor ![](images/image22.png) | Estado recorrente de tamanho fixo (pesos rápidos / memória associativa) em SSMs e atenção linear25 |
| ![](images/image23.png) | Operadores tensoriais binários | Produto de Hadamard elemento a elemento (![](images/image24.png)) e produto externo / de Kronecker (![](images/image25.png)) |
| ![](images/image26.png) | Funções de ativação não lineares | Sigmoide logística ![](images/image27.png) e a função ![](images/image28.png) (Swish-1) |
| ![](images/image29.png) | Funcional ![](images/image30.png) | Divergência de Kullback–Leibler ![](images/image31.png) |

Abaixo estão as definições rigorosas dos principais mecanismos arquitetônicos e algorítmicos:

* **Diferenciação Automática em Modo Reverso (Reverse-Mode AD / Backpropagation)** — um algoritmo para o cálculo exato do gradiente de uma função de perda escalar ![](images/image32.png) em relação a todos os nós de um grafo computacional acíclico em tempo proporcional a uma passagem direta, propagando recursivamente as derivadas adjuntas ![](images/image33.png) da saída para a entrada7.  
* **Tempo de Computação Adaptativo (ACT / Early Exit Gate)** — um mecanismo para alocar dinamicamente o número de iterações recorrentes ![](images/image34.png) para cada token por meio de um portão de parada aprendível ![](images/image35.png), o que permite gastar mais operações aritméticas em posições logicamente difíceis41.  
* **Pesos Rápidos e Treinamento em Tempo de Teste (Fast Weights / Test-Time Training, TTT)** — os parâmetros de uma sub-rede interna ou da matriz de memória associativa ![](images/image36.png), que são atualizados dinamicamente em tempo de inferência (por meio da regra de Hebb, da regra delta ou de um passo de descida de gradiente em uma perda autossupervisionada) para comprimir um contexto longo em uma quantidade fixa de memória44.  
* **Quantização Vetorial, Residual e Escalar Finita (VQ / RVQ / FSQ)** — discretização de um vetor latente contínuo ![](images/image37.png) pela busca da entrada mais próxima do livro de códigos (VQ), pela quantização em cascata de resíduos ao longo de ![](images/image38.png) livros de códigos (Residual VQ em SoundStream, EnCodec, Mimi) ou pelo arredondamento direto coordenada a coordenada em uma rede inteira limitada sem livro de códigos aprendível (Finite Scalar Quantization em CosyVoice 3\)46.  
* **Grouped-Query Attention (GQA) e Multi-Query Attention (MQA)** — compartilhamento de um único conjunto de projeções de chave e valor ![](images/image39.png) entre todas as ![](images/image13.png) cabeças de consulta (![](images/image40.png), MQA) ou dentro de ![](images/image14.png) grupos (![](images/image41.png), GQA) para reduzir por um grande fator o tamanho do cache KV e o tráfego a partir da memória de vídeo HBM durante a decodificação39.  
* **Multi-Head Latent Attention (MLA)** — um mecanismo que projeta o estado oculto em um único vetor de posto baixo ![](images/image42.png) (![](images/image43.png)) com um ramo separado de pequena dimensão para codificação posicional Decoupled RoPE; na inferência apenas o latente comprimido é armazenado em cache, reduzindo a memória do cache KV em 93,3% no nível do modelo (até 98,24% por camada em relação à MHA de 128 cabeças)50.  
* **Group Relative Policy Optimization (GRPO)** — um algoritmo de aprendizado por reforço sem rede crítica separada (modelo de valor), que estima a vantagem ![](images/image44.png) padronizando as recompensas dentro de um grupo de ![](images/image45.png) trajetórias geradas para um único prompt53.  
* **A regra delta na atenção linear (DeltaNet / Gated DeltaNet / KDA)** — substituição da escrita aditiva ![](images/image46.png) por uma reflexão de Householder generalizada com decaimento ![](images/image47.png), que apaga o valor antigo armazenado sob a chave ![](images/image48.png) antes de escrever o novo valor ![](images/image49.png) (onde ![](images/image50.png) é o escalar ![](images/image51.png) em GDN ou a matriz diagonal ![](images/image52.png) em KDA)24.  
* **Difusão discreta de texto (Masked / Uniform Diffusion Language Models, dLLM / MDM / UDLM)** — modelos de linguagem não autorregressivos baseados em um transformador bidirecional que recuperam tokens em paralelo a partir de máscaras \[MASK\] (MDM: MDLM, LLaDA, Dream, Mercury) ou de substituições aleatórias de vocabulário (UDLM) minimizando um limite variacional ponderado de verossimilhança35.  
* **Alinhamento de Representações (REPA / JEPA)** — uma família de princípios de treinamento: na compreensão do mundo visual (I-JEPA, V-JEPA), a rede prediz as representações ocultas de blocos mascarados no espaço de um codificador EMA sem gerar pixels; na geração por difusão (REPA), as camadas intermediárias de um DiT são alinhadas, por similaridade de cosseno, às características de um professor visual pré-treinado (por exemplo, DINOv2)36.  
* **Hiperconexões Restritas à Variedade (Manifold-Constrained Hyper-Connections, mHC)** — uma expansão do fluxo residual do transformador de um único vetor ![](images/image17.png) para ![](images/image53.png) faixas paralelas ![](images/image54.png), onde a matriz de mistura de faixas é projetada pelo algoritmo de Sinkhorn–Knopp sobre o politopo de Birkhoff das matrizes duplamente estocásticas para propagação de sinal não expansiva (![](images/image55.png)) em profundidade arbitrária2.  
* **Modelos de Espaço de Estados Estruturados (SSM / S4 / Mamba)** — sistemas dinâmicos lineares ![](images/image56.png), discretizados com passo ![](images/image57.png); em SSMs seletivos (Mamba-1/2/3) os parâmetros ![](images/image58.png) dependem da entrada, o que proporciona treinamento paralelo linear em ![](images/image6.png) e memória constante ![](images/image59.png) por passo na inferência32.  
* **Predição Multi-Token (Multi-Token Prediction, MTP)** — uma arquitetura de treinamento e decodificação autoespeculativa na qual, sobre um tronco compartilhado do modelo, cabeças em cascata predizem vários tokens de texto futuros ou os níveis residuais de livros de códigos de áudio RVQ29.  
* **Momentum Matricial Ortogonalizado (Muon / MuonClip)** — um otimizador para camadas matriciais bidimensionais que substitui o escalonamento de gradiente coordenada a coordenada por uma ortogonalização aproximada da matriz de momentum ![](images/image60.png) por iterações polinomiais de Newton–Schulz (![](images/image61.png)), achatando o espectro de valores singulares do passo de atualização65.  
* **Conexões residuais com atenção ao longo da profundidade (Attention Residuals, AttnRes)** — substituição da soma fixa das saídas de todas as camadas anteriores por atenção softmax aprendível ao longo do eixo de profundidade (sobre os blocos anteriores), o que elimina a diluição da norma das características em transformadores Pre-LN profundos34.  
* **Modelos Speech-to-Speech Full-Duplex (Full-Duplex Speech-to-Speech, STS)** — arquiteturas (Moshi, PersonaPlex, NemotronLabs VoiceChat) que processam sincronamente o fluxo de entrada dos tokens de áudio do usuário e geram fluxos paralelos de um "monólogo interior" (texto) e de tokens de áudio de resposta, sem segmentação em turnos de fala alternados, o que suporta interrupções e sinais de retorno (backchannels) com latência de 160–205 ms68.  
* **Incorporação Posicional Rotativa (RoPE / p-RoPE / 3D-RoPE / TMRoPE)** — codificação de posição relativa pela rotação de pares de coordenadas de consulta ![](images/image62.png) e coordenadas de chave ![](images/image63.png) por ângulos ![](images/image64.png), de modo que o produto escalar ![](images/image65.png) dependa apenas do deslocamento ![](images/image66.png); generaliza-se para a rotação de uma fração do subespaço (![](images/image67.png)\-RoPE) e para os eixos espaço-temporais de vídeo e áudio (3D-RoPE, TMRoPE)71.  
* **Mistura Esparsa de Especialistas (Sparse Mixture-of-Experts, MoE / LatentMoE)** — substituição de uma camada FFN densa por um conjunto de ![](images/image68.png) sub-redes especialistas, com ![](images/image69.png) especialistas ativados por token; no **LatentMoE** o vetor de entrada é primeiramente comprimido em um latente de baixa dimensão para reduzir o tráfego de leitura de pesos e as transferências All-to-All entre servidores27.  
* **Atenção esparsa alinhada ao hardware (NSA / DSA / CSA)** — mecanismos aprendíveis de atenção esparsa (Native Sparse Attention, DeepSeek Sparse Attention, Compressed Sparse Attention) que usam compressão hierárquica em bloco ou um indexador leve (lightning indexer) para selecionar as top\-![](images/image2.png) chaves por consulta, reduzindo a complexidade da atenção de ![](images/image1.png) para ![](images/image70.png)31.  
* **Transformador de profundidade recorrente (em loop) (Looped / Recurrent-Depth Transformer, PLT)** — uma arquitetura com compartilhamento de pesos ao longo da profundidade que passa o estado oculto por um bloco compartilhado de camadas ![](images/image11.png) vezes (Huginn, Ouro); no **Parallel Loop Transformer (PLT)**, as iterações sequenciais de tokens vizinhos são executadas em pipeline dentro de uma única passagem paralela (Cross-Loop Parallelism)3.  
* **Fluxos retificados e Flow Matching (Flow Matching / Rectified Flow)** — treinamento de uma EDO generativa ![](images/image71.png) por regressão direta de um campo de velocidade ao longo da interpolação linear ![](images/image72.png) entre dados e ruído gaussiano, o que permite geração determinística rápida em um pequeno número de passos de Euler5.  
* **Transdutor de Token e Duração (Token-and-Duration Transducer, TDT)** — uma extensão do decodificador ASR em streaming RNN-T que prediz conjuntamente um token de subpalavra e o número de quadros acústicos ![](images/image73.png) que ele cobre, a fim de pular segmentos estacionários e pausas na inferência79.

## **1958**

**Domínios:** Fundamentos  
O ponto de partida do treinamento paramétrico de redes neurais artificiais foi a publicação por Frank Rosenblatt de *"The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain"* no periódico *Psychological Review* (No. 1\) e a implementação em hardware da máquina Mark I Perceptron no Cornell Aeronautical Laboratory (previamente simulada em um mainframe IBM 704\)82. Diferentemente dos elementos lógicos fixos de McCulloch e Pitts (1943), o perceptron de Rosenblatt separava uma retina sensorial (a unidade ![](images/image74.png)), uma camada de projeções associativas não lineares aleatórias (a unidade ![](images/image75.png), características ![](images/image76.png)) e um somador de limiar treinável (a unidade ![](images/image11.png)) definindo um hiperplano separador:  
![](images/image77.png)  
A regra de correção de erro atualizava os pesos ![](images/image78.png) apenas nas amostras classificadas incorretamente ![](images/image79.png), onde ![](images/image80.png), pela fórmula ![](images/image81.png)83. No mesmo ano de 1958, a monografia de John von Neumann *"The Computer and the Brain"* (No. 2) foi publicada postumamente; ela foi a primeira a contrastar a arquitetura massivamente paralela e de baixa frequência da memória sináptica do cérebro com o gargalo sequencial dos computadores digitais. Embora Rosenblatt já considerasse esquemas multicamadas em 1958, faltava-lhe um algoritmo diferenciável de atribuição de crédito para camadas ocultas7.

## **1959**

**Domínios:** Encoder Fundamentos  
Em 1959 surgiram três pilares conceituais das futuras redes profundas: a hierarquia neurofisiológica de filtros visuais, o reconhecimento paralelo em cascata e a inicialização iterativa (bootstrapping) de uma função de avaliação ao longo do tempo. David Hubel e Torsten Wiesel, em um artigo no *The Journal of Physiology* (No. 3\), descobriram no córtex estriado do gato campos receptivos locais seletivos à orientação, que se tornaram o protótipo biológico dos núcleos convolucionais85. Ao mesmo tempo, Oliver Selfridge apresentou no simpósio de Teddington a arquitetura **Pandemonium** (No. 4\) — uma hierarquia paralela de "demônios de características", "demônios cognitivos" que os ponderam e um "demônio de decisão" no topo que seleciona a resposta máxima ![](images/image82.png)87. No mesmo ano, Arthur Samuel publicou no *IBM Journal of Research and Development* seu famoso trabalho sobre um jogador de damas autoaprendiz (No. 5), estabelecendo o termo *machine learning* e introduzindo uma atualização dos pesos de um polinômio de avaliação pela diferença entre as avaliações das posições atual e seguinte — um protótipo direto do método de diferença temporal (TD learning) e do crítico no aprendizado por reforço.

## **1960**

**Domínios:** Fundamentos Otimização  
A transição da regra de limiar descontínua do perceptron para a otimização suave por gradiente foi feita por Bernard Widrow e Marcian Hoff, que apresentaram o nó linear adaptativo **ADALINE** e o algoritmo de mínimos quadrados médios **LMS** (Widrow–Hoff / Regra Delta, No. 6\)88. A principal novidade do ADALINE foi que o erro era calculado a partir da saída linear contínua ![](images/image83.png) *antes* do quantizador de limiar binário. A descida de gradiente estocástico sobre o erro quadrático instantâneo ![](images/image84.png) deu origem à regra delta clássica:  
![](images/image85.png)  
É precisamente essa equação — reescrita para uma memória associativa matricial na forma ![](images/image86.png) — que forma a base dos transformadores lineares modernos **DeltaNet** e **Gated DeltaNet** (2024–2026)25. No mesmo ano de 1960, Henry Kelley publicou no *ARS Journal* o artigo *"Gradient Theory of Optimal Flight Paths"* (No. 7), derivando o método contínuo das equações adjuntas para retropropagar derivadas de um funcional de custo ao longo da trajetória de um sistema dinâmico — um precursor analítico tanto do backpropagation quanto da Neural ODE7.

## **1961**

**Domínios:** Loops Memória Fundamentos  
Em 1961 o ciberneticista alemão Karl Steinbuch publicou no primeiro volume do periódico *Kybernetik* o artigo *"Die Lernmatrix"* ("A Matriz de Aprendizado", No. 8\) — a primeira arquitetura matricial de memória heteroassociativa em uma rede cruzada de condutores91. Na matriz de Steinbuch, o vetor de características de entrada ![](images/image87.png) e o código de classe ![](images/image88.png) eram vinculados por uma regra local do tipo hebbiano ![](images/image89.png), e a recuperação era realizada por uma multiplicação matriz–vetor paralela ![](images/image90.png) com seleção competitiva do máximo. Algebricamente, a "matriz de aprendizado" lançou o protótipo das memórias associativas lineares chave–valor modernas ![](images/image91.png). No mesmo ano, Eduardo Caianiello, no *Journal of Theoretical Biology* (No. 9\), dividiu a dinâmica de redes neurais em duas escalas de tempo acopladas: "equações neurônicas" rápidas para o relaxamento das ativações e "equações mnemônicas" lentas e adiabáticas para a plasticidade dos pesos sinápticos.

## **1962**

**Domínios:** Fundamentos Encoder  
Em abril de 1962 o matemático Albert Novikoff apresentou uma prova rigorosa e concisa do **teorema de convergência do perceptron** (No. 10; limites relacionados foram publicados no mesmo ano por H. D. Block, No. 13\)92. Novikoff mostrou que, se uma amostra ![](images/image92.png) com norma de entrada limitada ![](images/image93.png) for linearmente separável por um vetor unitário ![](images/image94.png) (![](images/image95.png)) com uma margem positiva ![](images/image96.png), então o algoritmo do perceptron iniciado a partir do vetor nulo ![](images/image97.png) termina após no máximo ![](images/image98.png) atualizações. A cada erro, o produto escalar com o oráculo aumenta em pelo menos ![](images/image99.png) (![](images/image100.png)), ao passo que a condição de erro ![](images/image101.png) limita por cima o crescimento da norma quadrática por ![](images/image102.png) (![](images/image103.png)), de onde decorre um limite completamente independente da dimensão do espaço ![](images/image104.png)83:  
![](images/image105.png)  
No mesmo ano apareceram a monografia de síntese de Frank Rosenblatt *"Principles of Neurodynamics"* (No. 11), a arquitetura linear por partes **MADALINE** de Bernard Widrow (No. 12\) e o artigo clássico de Hubel e Wiesel (No. 14), que descreveu a alternância de *células simples* (detectores lineares locais de bordas) e *células complexas* (pooling espacialmente invariante) no córtex visual87.
## **1963**

**Domínios:** Fundamentos Otimização  
Desenvolvendo a geometria da margem de separação ![](images/image99.png), Vladimir Vapnik e Alexander Lerner publicaram na revista *Avtomatika i Telemekhanika* (*Automation and Remote Control*) o artigo *"Pattern Recognition Using Generalized Portraits"* (n.º 15\)97. Em vez de buscar um hiperplano separador arbitrário, os autores formularam um problema de otimização quadrática para encontrar o **hiperplano de margem máxima** único (um protótipo linear do método de vetores de suporte, SVM), cujo vetor normal é expandido apenas em termos dos vetores de suporte extremos da amostra ![](images/image106.png). Assim, o princípio de controlar a norma dos pesos ![](images/image107.png) como medida da capacidade de um classificador entrou na teoria da aprendizagem. No mesmo ano, Steinbuch e Piske publicaram em *IEEE Transactions on Electronic Computers* uma análise de matrizes de memória contínua sob sinais ruidosos (n.º 16), e Stuart Dreyfus simplificou a derivação da regra da cadeia de multiplicadores adjuntos por meio de programação dinâmica (n.º 17\)7.

## **1964**

**Domínios:** Otimização Fundamentos  
Em 1964 foram criadas três ferramentas matemáticas que operam diretamente nos frameworks modernos de aprendizagem profunda. Boris Teodorovich Polyak publicou no *Zhurnal Vychislitel'noi Matematiki i Matematicheskoi Fiziki* (*USSR Computational Mathematics and Mathematical Physics*) o método inercial da **"bola pesada" (Heavy-Ball Momentum)** (n.º 18\) para acelerar a descida de gradiente em problemas mal condicionados em forma de ravina100:  
![](images/image108.png)  
O termo inercial ![](images/image109.png) suprime as oscilações transversais do gradiente e reduz o número de condicionamento efetivo de um problema quadrático de ![](images/image110.png) para ![](images/image111.png). Ao mesmo tempo, Mark Aizerman, Emmanuil Braverman e Lev Rozonoer introduziram em *Avtomatika i Telemekhanika* o **método das funções potenciais** (n.º 19\) — uma justificativa rigorosa do *truque do kernel* (*kernel trick*) ![](images/image112.png), diretamente relacionado à futura fatoração por kernel da atenção linear20. No mesmo ano, Robert Wengert apresentou em *Communications of the ACM* (n.º 20\) um algoritmo programático de **diferenciação automática em modo direto (Forward-Mode AD)** sobre uma lista de operações elementares.

## **1965**

**Domínios:** Fundamentos Otimização  
Em 1965, Alexey Grigorievich Ivakhnenko e Valentin Grigorievich Lapa publicaram a monografia *"Cybernetic Predicting Devices"* (n.º 21), descrevendo os primeiros algoritmos funcionais para o treinamento camada por camada de **perceptrons multicamadas profundos** com um número arbitrário de camadas ocultas7. Cada nó da rede calculava um polinômio quadrático de Kolmogorov–Gabor com produtos multiplicativos das entradas (![](images/image113.png) — um precursor algébrico dos blocos de gating GLU e SwiGLU), os coeficientes eram encontrados pelo método dos mínimos quadrados, e uma amostra de validação filtrava os neurônios com sobreajuste antes da construção da camada seguinte7.  
Em paralelo, Thomas Cover demonstrou em *IEEE Transactions on Electronic Computers* o fundamental **teorema de Cover sobre a capacidade de separação linear** (n.º 22): o número de partições binárias linearmente realizáveis de ![](images/image114.png) pontos em posição geral em ![](images/image115.png) é igual a ![](images/image116.png), o que representa exatamente metade de todas as ![](images/image117.png) dicotomias quando ![](images/image118.png) e tende exponencialmente a zero quando ![](images/image119.png). Esse fato geométrico explica a necessidade de projeções de características amplas nas camadas ocultas de MLPs e MoEs. O ano foi complementado pelo livro clássico de Nils Nilsson *"Learning Machines"* (n.º 23\)88 e pelo método do gradiente de Ho–Kashyap para sistemas de desigualdades lineares (n.º 24).

## **1966**

**Domínios:** Otimização Fundamentos  
Em 1966, Yakov Zalmanovich Tsypkin, em seu trabalho *"Adaptation, Learning and Self-Learning in Automatic Systems"* (*Avtomatika i Telemekhanika*, n.º 25\), reduziu as regras dispersas dos perceptrons, do ADALINE e da filtragem a um único problema variacional de **minimização do valor esperado de uma função de perda (o risco médio)** ![](images/image120.png) por meio da aproximação estocástica recorrente de Robbins–Monro ![](images/image121.png)105. Essa formulação tornou-se a linguagem padrão da teoria moderna de otimização de redes neurais. No mesmo ano, Emmanuil Braverman estendeu o método das funções potenciais ao problema de autoaprendizagem e agrupamento não supervisionado (n.º 26\)20, e Lawrence Fogel, Alvin Owens e Michael Walsh publicaram a monografia *"Artificial Intelligence through Simulated Evolution"* (n.º 27), que abriu a direção da busca evolutiva livre de gradientes.

## **1967**

**Domínios:** Fundamentos Otimização  
Em junho de 1967, Shun'ichi Amari publicou em *IEEE Transactions on Electronic Computers* o artigo *"A Theory of Adaptive Pattern Classifiers"* (n.º 28\) — o primeiro trabalho da história em que a **descida de gradiente estocástica de ponta a ponta (end-to-end SGD)** foi aplicada para treinar uma rede neural multicamadas com camadas ocultas não lineares em distribuições linearmente não separáveis7. Substituindo o degrau de limiar por funções de ativação diferenciáveis suaves, Amari derivou a regra da cadeia para corrigir os pesos ocultos ![](images/image122.png) e treinou experimentalmente um classificador de 5 camadas dezenove anos antes da publicação de 1986 na *Nature*7.  
No mesmo ano apareceram dois trabalhos de enorme importância prospectiva: Thomas Cover e Peter Hart demonstraram um limite assintótico para o erro da regra do vizinho mais próximo (![](images/image123.png), n.º 29), lançando a base teórica da busca vetorial e dos sistemas RAG, enquanto Richard Sinkhorn e Paul Knopp publicaram no *Pacific Journal of Mathematics* um teorema e um algoritmo iterativo para normalizar alternadamente as linhas e colunas de uma matriz positiva até a forma duplamente estocástica (n.º 30\) — o próprio operador **Sinkhorn–Knopp** que, na virada de 2025–2026, garantiu a estabilidade das hiperconexões multi-faixa **mHC** nas arquiteturas DeepSeek2.

## **1968**

**Domínios:** Fundamentos Laços  
Em 1968, Alexey Ivakhnenko formalizou o **Método de Agrupamento de Dados (Group Method of Data Handling, GMDH)** na revista *Avtomatika* (n.º 31\)104, sistematizando o crescimento automático de redes polinomiais profundas com seleção regular dos melhores neurônios e parada antecipada da profundidade em um conjunto de validação independente. Em paralelo, Stephen Grossberg publicou em *PNAS* o modelo não linear de aprendizagem associativa **Outstar** e um sistema de equações diferenciais para memória de curto prazo (STM) e de longo prazo (LTM) (n.º 32\)109:  
![](images/image124.png)  
provando a convergência incondicional dos pesos sinápticos para as proporções espaciais do padrão de entrada. No mesmo ano, Vladimir Vapnik e Alexey Chervonenkis publicaram em *Doklady Akademii Nauk SSSR* (*Proceedings of the USSR Academy of Sciences*) um teorema sobre a convergência uniforme das frequências empíricas para probabilidades sobre uma classe de eventos, introduzindo uma medida combinatória da capacidade de famílias de funções — a **dimensão de Vapnik–Chervonenkis (VC-dimension)** (n.º 33).

## **1969**

**Domínios:** Fundamentos Codificador Otimização  
Em 1969, Marvin Minsky e Seymour Papert lançaram a monografia analítica *"Perceptrons: An Introduction to Computational Geometry"* (n.º 34\)7. Utilizando a teoria de invariância de grupos, os autores provaram rigorosamente que um perceptron de camada única com características locais de ordem limitada não pode realizar o predicado de paridade (incluindo o **XOR** de dois bits) nem o predicado de conexidade topológica. Embora os autores tenham observado que redes multicamadas estão livres dessa limitação, a ausência de um algoritmo eficiente para treinar camadas ocultas que fosse amplamente conhecido no Ocidente provocou um esfriamento do interesse pelo conexionismo na comunidade acadêmica de língua inglesa7.  
Contudo, no mesmo ano de 1969, dois elementos-chave da aprendizagem profunda moderna foram publicados. Arthur Bryson e Yu-Chi Ho, no livro *"Applied Optimal Control"* (n.º 35\), escreveram fórmulas discretas explícitas para retropropagar multiplicadores de Lagrange através de cascatas multiestágio ![](images/image125.png)7. Ao mesmo tempo, Kunihiko Fukushima, no artigo *"Visual Feature Extraction by a Multilayered Network of Analog Threshold Elements"* (*IEEE Transactions on Systems Science and Cybernetics*, n.º 36\)85, introduziu uma rede visual multicamadas com **retificadores analógicos de meia onda** ![](images/image126.png) — historicamente o primeiro uso da função de ativação **ReLU** em redes neurais multicamadas7.

## **1970**

**Domínios:** Fundamentos Otimização  
Em 1970, o matemático finlandês Seppo Linnainmaa defendeu uma dissertação de mestrado na Universidade de Helsinque (n.º 37\)7, na qual formulou e implementou pela primeira vez em código de máquina um algoritmo geral de **diferenciação automática em modo reverso (Reverse-Mode Automatic Differentiation)** para grafos computacionais arbitrários. Se o cálculo da função de perda escalar ![](images/image127.png) é decomposto em nós elementares ![](images/image128.png) (![](images/image129.png)), então a passagem reversa de ![](images/image130.png) até ![](images/image131.png) acumula recursivamente as derivadas parciais:  
![](images/image132.png)  
Calcular o vetor gradiente completo ![](images/image133.png) em relação a um número arbitrário de parâmetros ![](images/image134.png) requer apenas um múltiplo constante do número de operações de uma passagem direta114. No mesmo ano de 1970, Broyden, Fletcher, Goldfarb e Shanno derivaram independentemente o método quasi-Newton de segunda ordem **BFGS** (n.º 38), e Ivakhnenko publicou na revista internacional *Automatica* uma revisão da auto-organização heurística de redes profundas (n.º 39\)115.

## **1971**

**Domínios:** Fundamentos Memória  
Em outubro de 1971, Alexey Ivakhnenko publicou em *IEEE Transactions on Systems, Man, and Cybernetics* o artigo *"Polynomial Theory of Complex Systems"* (n.º 40\)115, descrevendo em detalhes a construção e o treinamento de uma rede feedforward **profunda de 8 camadas** pelo método GMDH com seleção regularizada de características em uma amostra de validação7. Essa publicação tornou-se um dos primeiros exemplos amplamente citados na literatura internacional de treinamento prático de uma arquitetura profunda de oito camadas7.  
No mesmo ano, David Marr publicou em *Philosophical Transactions of the Royal Society B* um modelo matemático do hipocampo, *"Simple Memory: A Theory for Archicortex"* (n.º 41\)7. Marr mostrou que a codificação esparsa de vetores de entrada em um espaço de alta dimensão, combinada com plasticidade hebbiana local e um limiar inibitório adaptativo, permite armazenar um grande número de associações episódicas em uma única passagem e recuperá-las sem erro a partir de pistas parciais — um princípio subjacente aos módulos esparsos modernos de memória externa e paramétrica.

## **1972**

**Domínios:** Laços Memória  
Em novembro de 1972, Shun'ichi Amari publicou em *IEEE Transactions on Computers* o artigo *"Learning Patterns and Pattern Sequences by Self-Organizing Nets of Threshold Elements"* (n.º 42), derivando, dez anos antes da publicação de Hopfield, as equações de estabilidade de redes associativas recorrentes discretas (a **rede de Amari–Hopfield**) tanto para atratores estáticos com matriz de pesos simétrica quanto para cadeias dinâmicas de sequências com matriz assimétrica7:  
![](images/image135.png)  
No mesmo ano de 1972, Teuvo Kohonen introduziu independentemente memórias de matriz de correlação em *IEEE Transactions on Computers* (n.º 43\)118, James Anderson descreveu uma memória interativa linear-limiar em *Mathematical Biosciences* (n.º 44), Kaoru Nakano construiu o sistema associativo **Associatron** (n.º 45\)7, e Hugh Wilson e Jack Cowan derivaram no *Biophysical Journal* um sistema não linear de EDOs para populações neurais excitatórias e inibitórias acopladas (![](images/image136.png), n.º 46), provando analiticamente a conexão entre ciclos limite de oscilações e histerese de memória multiestável119.

## **1973**

**Domínios:** Codificador Laços  
Em 1973, Christoph von der Malsburg publicou em *Kybernetik* o artigo *"Self-Organization of Orientation Sensitive Cells in the Striate Cortex"* (n.º 47\)115 — a primeira demonstração computacional de **aprendizagem competitiva** de detectores locais de características. Combinando excitação intracortical de curto alcance, inibição lateral e a regra hebbiana com **conservação da norma** ![](images/image137.png) **das sinapses de entrada de cada neurônio** (![](images/image138.png)), von der Malsburg demonstrou a formação espontânea de mapas ordenados de colunas de orientação sem professor.  
Ao mesmo tempo, Stephen Grossberg publicou em *Studies in Applied Mathematics* uma análise rigorosa de **redes recorrentes de derivação (shunting recurrent networks)** com saturação multiplicativa e inibição lateral divisiva (n.º 48\)109: ele provou que é precisamente a característica de transferência sigmoidal que suprime o ruído de fundo de pequena amplitude e preserva o contraste relativo do padrão sem saturação à medida que o brilho global da entrada cresce arbitrariamente — o fundamento teórico das camadas de normalização de ativação. Hugh Wilson e Jack Cowan generalizaram sua dinâmica populacional para campos neurais espacialmente contínuos do córtex e do tálamo (n.º 49\)124.

## **1974**

**Domínios:** Fundamentos Otimização Laços  
Em 1974, Paul Werbos defendeu na Universidade Harvard sua tese de doutorado *"Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences"* (n.º 50\)7. Werbos formulou o método da "retroalimentação dinâmica" — fórmulas explícitas para a retropropagação em cadeia das derivadas de uma função objetivo através de redes multicamadas arbitrárias com nós não lineares, preparando a aplicação direta do método a redes neurais no início da década de 1980115.  
No mesmo ano, o físico William Little publicou em *Mathematical Biosciences* o artigo *"The Existence of Persistent States in the Brain"* (n.º 51\)126, que estabeleceu uma correspondência direta entre a física estatística dos **sistemas de spin de Ising** e redes neurais recorrentes estocásticas. Introduzindo uma temperatura efetiva do ruído sináptico ![](images/image139.png) e uma probabilidade logística de disparo de um neurônio ![](images/image140.png), Little descreveu a memória de longo prazo como autoestados dominantes degenerados da matriz de transição de Markov — o fundamento das máquinas de Boltzmann e dos modelos generativos termodinâmicos.

## **1975**

**Domínios:** Codificador Memória Fundamentos  
Em 1975, Kunihiko Fukushima apresentou em *Biological Cybernetics* a rede auto-organizável multicamadas **Cognitron** (n.º 52\)86. No Cognitron, campos receptivos locais excitatórios e inibitórios eram combinados com uma razão divisiva de derivação (shunting) ![](images/image141.png) e fortalecimento competitivo das sinapses apenas do neurônio mais ativo em uma vizinhança; a rede, contudo, ainda não compartilhava pesos por todo o plano e, portanto, permanecia sensível a deslocamentos da imagem129.  
Em paralelo, apareceram três trabalhos marcantes em áreas vizinhas: James Albus criou a arquitetura rápida de hashing de localidade do controlador cerebelar **CMAC** com campos receptivos grosseiros sobrepostos (n.º 53\)130; David Sherrington e Scott Kirkpatrick introduziram em *Physical Review Letters* o modelo solúvel de **vidro de spin SK** com acoplamentos aleatórios de sinal alternado ![](images/image142.png) (n.º 54\)126, cujo método analítico das réplicas se tornou a base para o cálculo de transições de fase e da capacidade de redes neurais; e John Holland publicou a monografia *"Adaptation in Natural and Artificial Systems"* (n.º 55), que lançou as bases matemáticas dos algoritmos genéticos.

## **1976**

**Domínios:** Otimização Laços Fundamentos  
Em junho de 1976, Seppo Linnainmaa publicou na revista internacional *BIT Numerical Mathematics* o artigo em inglês *"Taylor Expansion of the Accumulated Rounding Error"* (n.º 56\)23. Além dos algoritmos completos de primeira e alta ordem de diferenciação reversa em um grafo computacional, Linnainmaa foi o primeiro a analisar o problema fundamental de memória da passagem reversa — a necessidade de armazenar os estados intermediários de todas as operações e formas de reduzir o consumo de pico de memória — antecipando as técnicas modernas de recomputação seletiva de ativações (**activation / gradient checkpointing**, usada, em particular, no treinamento de Ring Attention e DeepSeek mHC2).  
No mesmo ano, Stephen Grossberg, em um trabalho em duas partes em *Biological Cybernetics* (n.º 57\)126, formulou o **dilema estabilidade–plasticidade** (como continuar treinando uma rede em novas classes sem destruição catastrófica das representações aprendidas anteriormente) e propôs um mecanismo de filtragem ressonante de características ascendentes (bottom-up) por expectativas descendentes (top-down) (**Teoria da Ressonância Adaptativa, ART**), enquanto David Willshaw e Christoph von der Malsburg construíram um modelo sináptico da auto-organização de projeções topográficas contínuas da retina (n.º 58).

## **1977**

**Domínios:** Laços Memória Otimização  
Em 1977, James Anderson, Jack Silverstein, Stephen Ritz e Randall Jones publicaram em *Psychological Review* o modelo recorrente não linear de memória categórica **Brain-State-in-a-Box (BSB)** (n.º 59\)122, que confina a trajetória de retroalimentação positiva dentro das paredes de um hipercubo unitário ![](images/image143.png):  
![](images/image144.png)  
A matriz simétrica de acoplamento hebbiano ![](images/image145.png) amplifica as projeções ao longo dos autovetores principais até que o estado se estabilize em um vértice do hipercubo correspondente a um protótipo discreto puro de memória. No mesmo ano, Shun'ichi Amari publicou a teoria matemática canônica de excitações localizadas ("bumps" da memória de trabalho) em campos neurais contínuos com inibição lateral (n.º 60\)124, Teuvo Kohonen publicou a monografia *"Associative Memory"* (n.º 61), e Arthur Dempster, Nan Laird e Donald Rubin formalizaram em *JRSS-B* o **algoritmo EM** para maximização de verossimilhança em modelos com variáveis latentes por meio do limite variacional de Jensen (n.º 62\) — o fundamento analítico do treinamento de MoE e autoencoders variacionais.

## **1978**

**Domínios:** Memória Laços Fundamentos  
Em 1978, William Little e Gordon Shaw publicaram em *Mathematical Biosciences* o trabalho *"Analytic Study of the Memory Storage Capacity of a Neural Network"* (n.º 63\)127. Resolvendo analiticamente um modelo linearizado de uma rede neural estocástica com conexões plásticas, os autores demonstraram rigorosamente que a capacidade de informação de uma memória neural distribuída escala em proporção ao **número de sinapses** ![](images/image146.png), e não ao número de neurônios ![](images/image114.png)127. Na engenharia moderna, é exatamente essa lei que explica por que armazenar fatos do mundo exige escalar o número total de parâmetros de peso até centenas de bilhões e trilhões em arquiteturas MoE esparsas, mesmo quando um pequeno subconjunto ativo de neurônios basta para processar um único token.  
No mesmo ano, Gideon Schwarz introduziu nos *Annals of Statistics* o critério de informação bayesiano **BIC** para selecionar a dimensão de modelos paramétricos (n.º 64), Stephen Grossberg apresentou uma teoria de agrupamento hierárquico (chunking) de sequências na memória de trabalho (n.º 65\)109, e Kunihiko Fukushima aprimorou a regra sináptica do tipo erro quadrático médio para autoaprendizagem profunda não supervisionada (n.º 66\)129.

## **1979**

**Domínios:** Codificador Fundamentos  
Em outubro de 1979, Kunihiko Fukushima publicou na revista japonesa *Transactions of the IECE of Japan* (vol. J62-A, n.º 10, pp. 658–665) o primeiro artigo sobre a arquitetura **Neocognitron** — a primeira rede neural convolucional profunda invariante a deslocamentos espaciais dos padrões de entrada (n.º 67\)7. Inspirado pela descoberta de Hubel e Wiesel, Fukushima organizou a rede como uma alternância multiestágio de pares de camadas de dois tipos: planos de **células** ![](images/image74.png), nos quais todos os neurônios de um plano têm *pesos compartilhados identicamente iguais* (weight sharing) e extraem uma característica local em cada ponto de um campo bidimensional (a operação de convolução 2D com um retificador ReLU), e planos de **células** ![](images/image147.png), que agregam as respostas da vizinhança local de células ![](images/image74.png) com redução de resolução (a operação de pooling espacial), graças ao que o erro de deslocamento tolerável se acumula suavemente de camada para camada sem perda da geometria mútua dos detalhes87. No mesmo ano, Leon Cooper, F. Liberman e Erkki Oja publicaram em *Biological Cybernetics* um modelo sináptico da formação de seletividade neuronal no córtex visual (n.º 68).

## **1980**

**Domínios:** Codificador Otimização  
Em abril de 1980, a clássica publicação em inglês de Kunihiko Fukushima, *"Neocognitron: A Self-Organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position"* (n.º 69\)86, apareceu em *Biological Cybernetics* (vol. 36, pp. 193–202), tornando a hierarquia convolução–pooling conhecida por toda a comunidade mundial. A resposta de uma célula ![](images/image74.png) na posição ![](images/image148.png) do plano de características ![](images/image2.png) da camada ![](images/image19.png), sob inibição divisiva pela atividade média quadrática ![](images/image149.png) em uma janela local ![](images/image150.png), era dada pela equação:  
![](images/image151.png)  
Assim, toda a topologia estrutural das redes visuais profundas — convoluções 2D multicanal com compartilhamento de pesos, retificação ![](images/image152.png), normalização média quadrática local e pooling espacial — estava inteiramente construída, aguardando a substituição das regras locais de auto-organização pela descida de gradiente global87. No mesmo ano, Stephen Grossberg publicou em *Psychological Review* um artigo de síntese sobre códigos cognitivos ressonantes (n.º 70), e Walter Baur e Volker Strassen provaram o famoso teorema de complexidade algébrica (o Teorema de Baur–Strassen, n.º 71): calcular o gradiente de qualquer função racional de muitas variáveis em um circuito aritmético requer no máximo cinco vezes o número de operações necessárias para calcular a própria função114.

## **1981**

**Domínios:** Memória Laços Otimização  
Em 1981, Geoffrey Hinton e James Anderson lançaram a monografia coletiva programática *"Parallel Models of Associative Memory"* (n.º 72\)140, que justificou a transição de nós localistas simbólicos ("um conceito — uma célula") para **representações vetoriais distribuídas** densas (distributed representations), nas quais cada conceito é codificado por um padrão de atividade de muitos elementos, proporcionando generalização automática por similaridade de microcaracterísticas. No mesmo ano, James McClelland e David Rumelhart apresentaram em *Psychological Review* o **modelo de ativação interativa** de percepção de letras e palavras com retroalimentação bidirecional entre camadas (n.º 73), e Andrew Barto, Richard Sutton e Peter Brouwer publicaram em *Biological Cybernetics* o modelo de uma **rede de busca associativa** (n.º 74), unindo geração estocástica de ações com aprendizagem a partir de um sinal escalar de reforço — um predecessor direto dos métodos de gradiente da aprendizagem por reforço.
## **1982**

**Domínios:** Loops Memória Encoder Fundamentos  
Em abril de 1982, John Hopfield publicou na *PNAS* o famoso artigo *"Neural Networks and Physical Systems with Emergent Collective Computational Abilities"* (n.º 75\)124. Ao atribuir a uma rede recorrente binária ![](images/image153.png) com uma matriz de pesos simétrica ![](images/image154.png) (![](images/image155.png)) uma **função de energia de Lyapunov** física explícita:  
![](images/image156.png)  
Hopfield provou o não crescimento monotônico da energia (![](images/image157.png)) sob atualizações assíncronas por limiar ![](images/image158.png) e a convergência para mínimos locais — atratores de memória endereçável por conteúdo (a capacidade da versão binária clássica é de cerca de ![](images/image159.png) padrões não correlacionados, enquanto as modernas redes de Hopfield exponenciais de 2016–2020 têm capacidade exponencial e são equivalentes à atenção softmax do transformer142).  
No mesmo ano de 1982, Paul Werbos, na conferência IFIP, publicou explicitamente pela primeira vez a aplicação da retropropagação diretamente a redes neurais artificiais (n.º 76\)7; Teuvo Kohonen criou os **mapas de características auto-organizáveis (SOM)** topográficos (n.º 77); Erkki Oja derivou a regra de plasticidade normalizada local ![](images/image160.png) (**regra de Oja**, n.º 78), que extrai o autovetor principal da matriz de covariância dos dados (PCA neural); Bienenstock, Cooper e Munro propuseram a regra não linear de modificação sináptica com limiar deslizante, **BCM** (n.º 79); e o livro fundamental de David Marr, *"Vision"* (n.º 80), foi publicado postumamente.

## **1983**

**Domínios:** Otimização Loops  
Em 1983, Yurii Evgenievich Nesterov publicou em *Doklady Akademii Nauk SSSR* (*Soviet Mathematics Doklady*, 27(2), 372–376) um método ótimo para minimizar funções convexas suaves com taxa de convergência ![](images/image161.png) — o **método do gradiente acelerado de Nesterov (NAG)** (n.º 81\)143:  
![](images/image162.png)  
O cálculo do gradiente no ponto inercial antecipado ![](images/image163.png) proporcionou a correção da trajetória em curvas acentuadas da paisagem de perda e tornou-se padrão nas modificações modernas do SGD, no NAdam e no momento ortogonalizado do Muon. Na edição de maio da *Science*, Scott Kirkpatrick, Charles Gelatt e Mario Vecchi apresentaram a otimização global estocástica pelo método de **Recozimento Simulado (Simulated Annealing)** com probabilidade de transição de Metropolis ![](images/image164.png) (n.º 82\)144, e Andrew Barto, Richard Sutton e Charles Anderson publicaram na *IEEE TSMC* a arquitetura neural **Actor–Critic** na tarefa de equilíbrio de pêndulo invertido (pole-balancing) (n.º 83\)144.

## **1984**

**Domínios:** Fundamentos Loops Difusão  
Em novembro de 1984, Leslie Valiant publicou na *Communications of the ACM* o artigo *"A Theory of the Learnable"* (n.º 84\)146, que lançou a base computacional-estatística rigorosa da **aprendizagem Provavelmente Aproximadamente Correta (PAC Learning)**: uma formalização da complexidade amostral e computacional para atingir um erro de generalização ![](images/image165.png) com confiança ![](images/image166.png). No mesmo ano, John Hopfield generalizou seu modelo para circuitos dinâmicos contínuos com uma sigmoide monótona suave ![](images/image167.png) e um funcional de Lyapunov contínuo (n.º 85), os irmãos Stuart e Donald Geman introduziram na *IEEE TPAMI* a **Amostragem de Gibbs (Gibbs Sampling)** em campos aleatórios de Markov com a distribuição de Gibbs ![](images/image168.png) para restauração bayesiana de imagens ruidosas (n.º 86), e Teuvo Kohonen lançou a monografia expandida *"Self-Organization and Associative Memory"* (n.º 87).

## **1985**

**Domínios:** Fundamentos Memória Difusão  
Em 1985, David Ackley, Geoffrey Hinton e Terrence Sejnowski publicaram na *Cognitive Science* o algoritmo de treinamento para **máquinas de Boltzmann** (n.º 88\)146 — redes estocásticas baseadas em energia com *variáveis ocultas* ![](images/image169.png), modelando a distribuição de vetores visíveis ![](images/image170.png) por marginalização ![](images/image171.png). O gradiente da divergência de Kullback–Leibler em relação a um peso simétrico ![](images/image172.png) reduziu-se a uma diferença de correlações pareadas em dois regimes termodinâmicos:  
![](images/image173.png)  
Embora o longo recozimento por MCMC limitasse o tamanho das máquinas de Boltzmann totalmente conectadas, esta foi a primeira demonstração teoricamente rigorosa de aprendizado de representações distribuídas profundas em redes generativas150. No mesmo ano de 1985, Yann LeCun na conferência *Cognitiva 85* em Paris (n.º 89\) e David Parker em um relatório do MIT, *"Learning-Logic"* (n.º 90\), publicaram independentemente esquemas de retropropagação de gradiente para redes multicamadas, e David Rumelhart e David Zipser sistematizaram o agrupamento competitivo de características (n.º 91).

## **1986**

**Domínios:** Fundamentos Loops Otimização  
Em outubro de 1986, David Rumelhart, Geoffrey Hinton e Ronald Williams publicaram na *Nature* o famoso artigo *"Learning Representations by Back-Propagating Errors"* (n.º 92), simultaneamente ao lançamento da obra fundamental em dois volumes do grupo PDP, *"Parallel Distributed Processing"* (MIT Press, n.º 93\)7. Os autores mostraram que um perceptron multicamadas (MLP) com ativações suaves ![](images/image174.png), treinado por propagação recursiva do vetor de sensibilidade:  
![](images/image175.png)  
constrói representações semânticas não triviais nas camadas intermediárias e resolve predicados não linearmente separáveis151. Na mesma edição do PDP, Paul Smolensky introduziu a rede de energia bipartida sem conexões intracamada, o **Harmonium** — matematicamente equivalente à **máquina de Boltzmann restrita (RBM)** com inferência condicional exata em um único passo ![](images/image176.png) (n.º 94); Michael Jordan propôs uma rede recorrente com realimentação da saída para um vetor de estado de contexto ![](images/image177.png) (**RNN de Jordan**, n.º 95); e Terrence Sejnowski e Charles Rosenberg demonstraram o sintetizador de transcrição fonêmica de texto em inglês **NETtalk** (n.º 96).

## **1987**

**Domínios:** STT Loops Encoder  
Em 1987, Alexander Waibel, Toshiyuki Hanazawa, Geoffrey Hinton, Kiyohiro Shikano e Kevin Lang criaram a **Rede Neural com Atraso Temporal (Time-Delay Neural Network — TDNN)** para reconhecimento de fonemas da fala (n.º 97\)87 — a primeira rede convolucional unidimensional ao longo do eixo temporal com pesos compartilhados, invariante a deslocamentos de formantes acústicos e treinável por retropropagação. No mesmo ano, Geoffrey Hinton e David Plaut publicaram o trabalho *"Using Fast Weights to Deblur Old Memories"* (n.º 98\)45, dotando cada conexão de um par composto por um peso lento de longo prazo e um peso contextual de decaimento rápido (**Fast Weights**) — uma fonte conceitual direta das camadas modernas de atenção linear e treinamento em tempo de teste (TTT e Titans). Em paralelo, Dana Ballard na conferência AAAI propôs o pré-treinamento modular camada por camada de hierarquias profundas com uma **pilha de autoencoders** (n.º 99), Gail Carpenter e Stephen Grossberg formalizaram a arquitetura de ressonância adaptativa **ART 1** (n.º 100\)110, e Fernando Pineda derivou na *Physical Review Letters* a retropropagação contínua de gradientes para pontos fixos de atratores recorrentes ![](images/image178.png) (**Retropropagação Recorrente**, n.º 101\) — um predecessor analítico das redes de equilíbrio DEQ.

## **1988**

**Domínios:** Encoder Otimização Loops  
Em 1988, Wei Zhang e coautores publicaram a primeira **rede neural convolucional bidimensional invariante a deslocamento (Shift-Invariant 2D CNN)** para reconhecimento de caracteres, treinada diretamente pelo método de retropropagação (n.º 102\)20. David Broomhead e David Lowe introduziram na *Complex Systems* as **redes de funções de base radial (RBF Networks)** ![](images/image179.png) (n.º 103). Na teoria da aprendizagem, Richard Sutton publicou no periódico *Machine Learning* o trabalho fundamental sobre **aprendizagem por diferenças temporais TD(![](images/image180.png))** (n.º 104\)152, que atualiza os parâmetros do preditor pelo resíduo de Bellman ![](images/image181.png) antes do término do episódio. Ao mesmo tempo, Hervé Bourlard e Yves Kamp provaram que um autoencoder linear com um gargalo estreito de dimensão ![](images/image182.png) aprende um projetor ortogonal sobre os subespaços singulares principais da SVD (n.º 105), e Bart Kosko introduziu a memória heteroassociativa bidirecional **BAM** (n.º 106).

## **1989**

**Domínios:** Encoder Fundamentos Otimização Loops  
Em 1989, Yann LeCun, Bernhard Boser, John Denker, Donnie Henderson, Richard Howard, Wayne Hubbard e Lawrence Jackel publicaram na *Neural Computation* o artigo *"Backpropagation Applied to Handwritten Zip Code Recognition"* (n.º 107\)87, treinando uma rede convolucional profunda com filtros 5×5 compartilhados e subamostragem (stride 2\) diretamente em pixels normalizados de códigos postais manuscritos do USPS e demonstrando uma melhoria acentuada na generalização devido ao compartilhamento espacial de pesos. No mesmo ano, George Cybenko (n.º 108\) e, independentemente, Kurt Hornik, Maxwell Stinchcombe e Halbert White (n.º 109\) provaram o **teorema da aproximação universal** para funções contínuas em conjuntos compactos por perceptrons de duas camadas com uma ativação não polinomial. O ano também foi marcado pelo algoritmo de treinamento online para redes recorrentes **RTRL** de Ronald Williams e David Zipser (n.º 110), pela criação do **Q-learning** na tese de Christopher Watkins (n.º 111), pelo método de memória limitada **L-BFGS** de Dong Liu e Jorge Nocedal (n.º 112\)153 e pela interpretação probabilística da função **Softmax** por John Bridle (n.º 113).

## **1990**

**Domínios:** Loops Otimização Fundamentos  
Em 1990, Jeffrey Elman publicou na *Cognitive Science* o artigo *"Finding Structure in Time"* (n.º 114\)154, que tornou a **rede recorrente simples (Simple RNN / Rede de Elman)** ![](images/image183.png) a ferramenta básica para modelagem de sequências e mostrou o surgimento espontâneo de agrupamentos sintático-semânticos no espaço oculto ao prever a próxima palavra. Paul Werbos nos *Proceedings of the IEEE* estabeleceu a formulação geral da **retropropagação através do tempo (BPTT)** pelo desenrolamento passo a passo do grafo (n.º 115). Na conferência NIPS, Yann LeCun, John Denker e Sara Solla apresentaram o método de poda esparsa de pesos de segunda ordem **Optimal Brain Damage (OBD)** baseado na diagonal da Hessiana ![](images/image184.png) (n.º 116\) — um predecessor direto dos algoritmos modernos de compressão de LLMs. Em paralelo, Jürgen Schmidhuber propôs um jogo minimax de duas redes dentro da **curiosidade artificial adversarial** (n.º 117\)7, e Lars Hansen e Peter Salamon justificaram a redução da variância do erro em **conjuntos (ensembles) de redes neurais** (n.º 118).

## **1991**

**Domínios:** MoE Loops Atenção/LLM Fundamentos  
Em 1991, três mecanismos fundamentais foram estabelecidos que determinam a arquitetura dos modelos de ponta de 2024–2027. Robert Jacobs, Michael Jordan, Steven Nowlan e Geoffrey Hinton publicaram na *Neural Computation* o artigo *"Adaptive Mixtures of Local Experts"* (o **primeiro MoE**, n.º 119\)156. Substituindo a média do erro quadrático pela maximização da log-verossimilhança de uma mistura gaussiana governada por uma rede de roteamento (gating network) ![](images/image185.png):  
![](images/image186.png)  
os autores alcançaram a especialização competitiva dos especialistas ![](images/image187.png) em diferentes regiões do espaço de entrada, uma vez que o gradiente é recebido predominantemente pelo especialista com a maior responsabilidade a posteriori pelo exemplo.  
Em junho do mesmo ano de 1991, Sepp Hochreiter defendeu, sob a orientação de Jürgen Schmidhuber, uma tese de diploma (n.º 120\)7, fornecendo pela primeira vez uma análise rigorosa do **desvanecimento e explosão de gradientes** em redes profundas e recorrentes através do produto de jacobianas ![](images/image188.png). E na primavera de 1991, Schmidhuber propôs a arquitetura **Fast Weight Programmers** (n.º 121; publicação em periódico em 1992\)7, na qual uma rede lenta gera dinamicamente vetores chave e valor para sobrescrita aditiva da matriz de pesos rápidos ![](images/image189.png) e para leitura ![](images/image190.png) — uma construção matematicamente isomórfica à autoatenção linear não normalizada22. O ano foi completado pelos autoencoders não lineares de cinco camadas de Mark Kramer (n.º 122\) e pelo livro-texto clássico sobre mecânica estatística de redes neurais de Hertz, Krogh e Palmer (n.º 123).

## **1992**

**Domínios:** Otimização Loops Fundamentos  
Em 1992, Ronald Williams publicou no *Machine Learning* o estimador de gradiente de política **REINFORCE** com uma linha de base subtraída ![](images/image191.png) para redução de variância (n.º 124):  
![](images/image192.png)  
que se tornou a base direta para a otimização de modelos de linguagem de raciocínio pelos métodos PPO e GRPO53. Ao mesmo tempo, Jürgen Schmidhuber introduziu na *Neural Computation* o **compressor neural de histórico** (n.º 125\)22 — pré-treinamento autossupervisionado hierárquico de RNNs que passa para o nível superior apenas tokens imprevisíveis ("surpreendentes"), seguido pela compressão ("destilação") de um professor profundo em uma rede estudante compacta7. Boris Polyak e Anatoli Juditsky provaram a otimalidade assintótica da **média da trajetória de pesos do SGD** ![](images/image193.png) (n.º 126\) — a base teórica dos alvos EMA em DINO, JEPA e difusão; Anders Krogh e John Hertz justificaram a regularização por decaimento de pesos (**Weight Decay**, n.º 127); e Boser, Guyon e Vapnik combinaram a margem do hiperplano com o truque do kernel na COLT (n.º 128).

## **1993**

**Domínios:** Encoder Fundamentos Otimização  
Em 1993, Jane Bromley, Isabelle Guyon, Yann LeCun e coautores apresentaram na NIPS as **redes neurais siamesas (Siamese Networks)** (n.º 129): duas torres convolucionais idênticas com pesos compartilhados mapeiam um par de entradas em um espaço métrico comum de proximidade por cosseno — o paradigma subjacente a todos os encoders contrastivos modernos (CLIP, SigLIP, recuperação densa). Na conferência COLT, Geoffrey Hinton e Drew van Camp formularam o princípio do comprimento mínimo de descrição dos pesos através da minimização da energia livre variacional ![](images/image194.png) (**inferência bayesiana variacional em redes neurais**, n.º 130), que antecipou o funcional ELBO. No mesmo ano, Andrew Barron provou que a taxa de aproximação ![](images/image195.png) de uma rede de duas camadas é independente da dimensão do espaço ![](images/image104.png) para funções com norma espectral de Fourier limitada (n.º 131), e Babak Hassibi e David Stork generalizaram a poda por Hessiana para o método completo não diagonal **Optimal Brain Surgeon (OBS)** (n.º 132\) — a base matemática dos quantizadores modernos de pesos de LLMs (GPTQ).

## **1994**

**Domínios:** Loops MoE Otimização  
Em 1994, Yoshua Bengio, Patrice Simard e Paolo Frasconi publicaram na *IEEE Transactions on Neural Networks* o teorema rigoroso *"Learning Long-Term Dependencies with Gradient Descent is Difficult"* (n.º 133), provando um conflito fundamental de sistemas dinâmicos não lineares: o armazenamento robusto a ruído de um bit em um atrator hiperbólico requer autovalores da jacobiana ![](images/image196.png), o que causa automaticamente um decaimento exponencial do gradiente do erro ao longo do tempo. No mesmo ano, Michael Jordan e Robert Jacobs generalizaram a mistura de especialistas para a **mistura hierárquica de especialistas (HME)** em estrutura de árvore com treinamento EM rápido (n.º 134), Barak Pearlmutter derivou o operador diferencial ![](images/image197.png) para multiplicação exata Hessiana–vetor em ![](images/image198.png) operações sem armazenar a matriz de segundas derivadas (n.º 135), e foi publicada a primeira edição do curso fundamental de Simon Haykin, *"Neural Networks: A Comprehensive Foundation"* (n.º 136).

## **1995**

**Domínios:** Fundamentos Difusão Encoder  
Em maio de 1995, Geoffrey Hinton, Peter Dayan, Brendan Frey e Radford Neal publicaram na *Science* a arquitetura da **máquina de Helmholtz** e o algoritmo em duas fases **Wake–Sleep** (n.º 137), pareando um modelo generativo direcionado ![](images/image199.png) com uma rede rápida de inferência de reconhecimento ![](images/image200.png) — um predecessor estrutural direto do autoencoder variacional. Anthony Bell e Terrence Sejnowski criaram o algoritmo de separação cega de sinais **InfoMax ICA** maximizando a entropia de uma saída não linear (n.º 138); Corinna Cortes e Vladimir Vapnik introduziram o classificador de margem suave **Support-Vector Networks** (n.º 139\)149; Yann LeCun e Yoshua Bengio sistematizaram arquiteturas convolucionais 1D/2D para fala e imagens (n.º 140); e Christopher Bishop lançou a monografia clássica *"Neural Networks for Pattern Recognition"* (Oxford University Press, n.º 141\)88, que estabeleceu o tratamento bayesiano e probabilístico das funções de perda e regularização.

## **1996**

**Domínios:** Encoder Fundamentos Loops  
Em junho de 1996, Bruno Olshausen e David Field mostraram no periódico *Nature* (*"Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images"*, n.º 142) que minimizar o erro quadrático de reconstrução de imagens naturais com um dicionário supercompleto e uma penalidade de esparsidade ![](images/image137.png) ![](images/image201.png) forma espontaneamente wavelets de Gabor orientadas e localizadas — a base matemática tanto da codificação esparsa quanto dos modernos Sparse Autoencoders (SAE) para interpretabilidade de LLMs. No mesmo ano, Radford Neal na monografia *"Bayesian Learning for Neural Networks"* (n.º 143\) provou a convergência de redes neurais inicializadas aleatoriamente de largura infinita (![](images/image202.png)) para **processos gaussianos (NNGP)**, Christoph Goller e Andreas Küchler introduziram a retropropagação através de grafos acíclicos e árvores sintáticas (n.º 144), e foi publicado o livro de Brian Ripley *"Pattern Recognition and Neural Networks"* (n.º 145).

## **1997**

**Domínios:** Loops Memória Otimização  
Em novembro de 1997, Sepp Hochreiter e Jürgen Schmidhuber publicaram na *Neural Computation* a arquitetura **Long Short-Term Memory (LSTM)** (n.º 146\)7. Para superar o desvanecimento de gradientes, os autores substituíram a transformação de estado não linear contrativa por um **Carrossel de Erro Constante (Constant Error Carousel — CEC)** linear ![](images/image203.png) com jacobiana unitária ao longo do tempo, protegendo a escrita e a leitura com portas (gates) multiplicativas de entrada (![](images/image204.png)) e de saída (![](images/image205.png)):  
![](images/image206.png)  
No mesmo ano de 1997, Mike Schuster e Kuldip Paliwal criaram na *IEEE TSP* as **redes recorrentes bidirecionais (BiRNN)** (n.º 147), combinando desenrolamentos temporais para a frente e para trás para codificação contextual completa; Hochreiter e Schmidhuber introduziram o critério de busca por **mínimos planos (Flat Minima)** de baixa curvatura hessiana para melhorar a generalização (n.º 148); e Yoav Freund e Robert Schapire publicaram o algoritmo de boosting ponderado **AdaBoost** (n.º 149).

## **1998**

**Domínios:** Encoder Otimização Fundamentos  
Em novembro de 1998, Yann LeCun, Léon Bottou, Yoshua Bengio e Patrick Haffner publicaram nos *Proceedings of the IEEE* o artigo monumental *"Gradient-Based Learning Applied to Document Recognition"* (n.º 150), estabelecendo a rede convolucional de referência de 7 camadas **LeNet-5** (0,8% de erro no conjunto de dados MNIST) e as **redes transformadoras de grafos (GTN)** treináveis globalmente para leitura de documentos multicaracteres sem segmentação prévia, complementado pelo guia prático de escalonamento de ativação e inicialização *"Efficient BackProp"* (n.º 151). Ao mesmo tempo, Shun'ichi Amari derivou na *Neural Computation* o **gradiente natural (Natural Gradient)** ![](images/image207.png) na métrica riemanniana da matriz de informação de Fisher ![](images/image208.png) (n.º 152\)159 — o fundamento invariante à parametrização dos algoritmos de segunda ordem K-FAC, Shampoo, SOAP e das regiões de confiança do PPO160. No mesmo ano, foram publicadas as monografias clássicas de Richard Sutton e Andrew Barto sobre aprendizagem por reforço (n.º 153\)152 e de Vladimir Vapnik, *"Statistical Learning Theory"* (n.º 154\)99.

## **1999**

**Domínios:** Loops Memória Fundamentos  
Em fluxos contínuos sem marcadores de reinicialização, a célula de memória linear ![](images/image209.png) da LSTM original de 1997 saturava sem limite. Felix Gers, Jürgen Schmidhuber e Fred Cummins resolveram esse problema na conferência ICANN 1999 (n.º 155\)155 ao introduzir a **porta de esquecimento (Forget Gate)** multiplicativa ![](images/image210.png), que permitiu à célula apagar dinamicamente o estado desatualizado. Notavelmente, a transição da DeltaNet linear para a **Gated DeltaNet** e **KDA** em 2024–2025 reproduziu exatamente a mesma ideia matemática de introduzir um fator de decaimento dependente da entrada ![](images/image211.png) à frente da memória matricial24. No mesmo ano, Daniel Lee e Sebastian Seung publicaram na *Nature* a **fatoração por matrizes não negativas (NMF)** (n.º 156), mostrando que proibir a subtração mútua de características quando ![](images/image212.png) extrai componentes aditivos interpretáveis (um princípio transportado em 2025 para as projeções não negativas ![](images/image213.png) da arquitetura **mHC** da DeepSeek2), e Ning Qian forneceu uma análise espectral exata do momento na descida de gradiente (n.º 157).

## **2000**

**Domínios:** Loops Memória Fundamentos  
Em 2000, Gers, Schmidhuber e Cummins publicaram a versão completa em periódico da **LSTM com porta de esquecimento** na *Neural Computation* (n.º 158\) e a complementaram com **conexões espiãs (Peephole Connections)** do estado da célula ![](images/image214.png) diretamente para as portas para contagem precisa de intervalos de tempo (n.º 159):  
![](images/image215.png)  
Na conferência NIPS 2000, Charles Dugas, Yoshua Bengio e coautores introduziram a função de ativação suave estritamente positiva **Softplus** ![](images/image216.png) (n.º 160\)161, a antiderivada da sigmoide logística, que nos SSMs modernos (Mamba-1/2/3) e redes delta é o parametrizador padrão do passo de discretização ![](images/image217.png)24. Ao mesmo tempo, o periódico *Science* trouxe os algoritmos geométricos para desdobramento não linear de variedades de dados, **Isomap** de Tenenbaum et al. (n.º 161\) e **LLE** de Roweis e Saul (n.º 162).

## **2001**

**Domínios:** Loops Encoder Fundamentos  
Em 2001, Herbert Jaeger apresentou o conceito de computação de reservatório (reservoir computing) em um relatório sobre **Echo State Networks (ESN)** (n.º 163): um grande reservatório recorrente fixo com raio espectral ![](images/image218.png) projeta não linearmente o histórico de entrada em um estado de alta dimensão ![](images/image219.png), sobre o qual apenas a matriz de leitura de saída é treinada por regressão linear, sem BPTT. Na conferência ICML 2001, John Lafferty, Andrew McCallum e Fernando Pereira introduziram os **Campos Aleatórios Condicionais (Conditional Random Fields — CRF)** (n.º 164), que normalizam globalmente as probabilidades de toda a sequência de saída ![](images/image220.png) e eliminaram o viés de rótulo (label bias) dos modelos de Markov normalizados localmente. No mesmo ano, foi publicada a primeira edição da monografia estatística fundamental de Hastie, Tibshirani e Friedman, *"The Elements of Statistical Learning"* (n.º 165).
## **2002**

**Domínios:** Difusão Fundamentos Loops  
Em 2002, Geoffrey Hinton publicou na *Neural Computation* o algoritmo de **divergência contrastiva (Contrastive Divergence de ![](images/image2.png) passos, CD\-![](images/image2.png))** (n.º 166\)142, que acelerou radicalmente o treinamento de modelos baseados em energia e RBMs: em vez de uma longa convergência de uma cadeia de Markov até a densidade modelada em equilíbrio, a fase negativa do gradiente é aproximada com apenas ![](images/image221.png) passo de amostragem de Gibbs, partindo de um vetor de dados real. Wolfgang Maass, Thomas Natschläger e Henry Markram apresentaram o análogo de disparos (spiking) das redes de reservatório — as **máquinas de estado líquido (liquid state machines, LSM)** (n.º 167); Michael Collins, na EMNLP, generalizou o perceptron e o teorema de Novikoff para tarefas de predição estruturada de sequências com decodificação de Viterbi (n.º 168); e Ronan Collobert, Samy Bengio e Johnny Mariéthoz lançaram a biblioteca modular aberta em C++ **Torch** (n.º 169), que se tornou a precursora do PyTorch moderno.

## **2003**

**Domínios:** Fundamentos Atenção/LLM Codificador  
Em 2003, Yoshua Bengio, Réjean Ducharme, Pascal Vincent e Christian Jauvin publicaram no *JMLR* o artigo *"A Neural Probabilistic Language Model"* (n.º 170), que substituiu as contagens discretas de ![](images/image53.png)\-gramas por uma matriz treinável de **embeddings densos de palavras** ![](images/image222.png) e um perceptron suave sobre uma janela concatenada de tokens precedentes ![](images/image223.png):  
![](images/image224.png)  
O treinamento conjunto dos embeddings e da camada oculta transferiu massa de probabilidade para combinações de palavras semanticamente próximas que nunca ocorreram literalmente no corpus, abrindo o caminho direto para os LLMs modernos. No mesmo ano, Patrice Simard, Dave Steinkraus e John Platt introduziram distorções elásticas de dados e padronizaram práticas convolucionais simples na ICDAR (0,4% de erro no MNIST, n.º 171), e David MacKay lançou a obra fundamental *"Information Theory, Inference, and Learning Algorithms"* (n.º 172).

## **2004**

**Domínios:** Otimização Fundamentos  
Em 2004, Kyoung-Su Oh e Keechul Jung publicaram na *Pattern Recognition* o artigo *"GPU Implementation of Neural Networks"* (n.º 173), que pela primeira vez reestruturou as multiplicações matriciais de uma rede neural totalmente conectada para o pipeline de pixel-shaders de uma placa gráfica (ATI Radeon 9700 Pro) com uma **aceleração de 20×** em relação ao processador central7. Na conferência ICML 2004, Andrew Ng provou rigorosamente que, na presença de um número exponencial de atributos de ruído, a complexidade amostral da regularização ![](images/image137.png) cresce apenas logaritmicamente ![](images/image225.png), ao passo que para métodos invariantes à rotação com penalidade ![](images/image226.png) ela cresce linearmente ![](images/image227.png) (n.º 174). Na NIPS, Max Welling, Michal Rosen-Zvi e Geoffrey Hinton estenderam a arquitetura RBM para distribuições contínuas da família exponencial (**Exponential Family Harmoniums**, n.º 175\)162.

## **2005**

**Domínios:** Difusão STT Codificador Fundamentos  
Em 2005, Aapo Hyvärinen publicou no *JMLR* o método de **correspondência de escore (Score Matching)** (n.º 176\)161, que tornou possível treinar densidades baseadas em energia não normalizadas ![](images/image228.png) sem calcular a função de partição ![](images/image229.png) ao minimizar a discrepância dos gradientes da log-densidade em relação ao vetor de dados ![](images/image230.png) (eliminando a incógnita ![](images/image231.png) por integração por partes):  
![](images/image232.png)  
No mesmo ano, Alex Graves e Jürgen Schmidhuber combinaram a LSTM com portas ao desenrolamento bidirecional no tempo (**BiLSTM**) e à retropropagação completa através das portas para classificação de fonemas na fala (n.º 177); Sumit Chopra, Raia Hadsell e Yann LeCun introduziram na CVPR a função de perda métrica **Contrastive Loss** (n.º 178); Marco Gori, Gabriele Monfardini e Franco Scarselli propuseram a primeira formulação das **redes neurais em grafos (graph neural networks, GNN)** (n.º 179); e Frederic Morin e Yoshua Bengio aceleraram a camada de saída de modelos de linguagem de ![](images/image233.png) para ![](images/image234.png) por meio do **Softmax hierárquico** sobre uma árvore binária de palavras (n.º 180).

## **2006**

**Domínios:** STT Fundamentos Codificador  
Na conferência ICML 2006, Alex Graves, Santiago Fernández, Faustino Gomez e Jürgen Schmidhuber apresentaram o mecanismo **Connectionist Temporal Classification (CTC)** (n.º 181), que liberou o reconhecimento de fala e de escrita manuscrita da necessidade de rotulagem de fonemas quadro a quadro. Estendendo o alfabeto com um símbolo vazio ![](images/image235.png) (blank) e introduzindo um operador que colapsa repetições e símbolos vazios ![](images/image236.png), o CTC calcula a probabilidade exata da transcrição-alvo ![](images/image237.png) somando sobre todos os caminhos de alinhamento admissíveis de comprimento ![](images/image6.png) com um método de programação dinâmica forward–backward em ![](images/image238.png):  
![](images/image239.png)  
Ao mesmo tempo, Geoffrey Hinton, Simon Osindero e Yee-Whye Teh publicaram o pré-treinamento camada por camada de **Redes de Crença Profundas (Deep Belief Nets)** a partir de uma pilha de RBMs (n.º 182\)142, e Hinton e Ruslan Salakhutdinov demonstraram na revista *Science* a compressão não linear de dados por autoencoders profundos com ajuste fino por retropropagação (n.º 183), trazendo as redes profundas de volta ao centro das atenções científicas. O ano foi completado por uma revisão fundamental de modelos baseados em energia por Yann LeCun e coautores (n.º 184\) e pelo livro-texto clássico de Christopher Bishop, *"Pattern Recognition and Machine Learning"* (n.º 185\)164.

## **2007**

**Domínios:** Fundamentos Otimização Codificador  
Em 2007, Yoshua Bengio, Pascal Lamblin, Dan Popovici e Hugo Larochelle mostraram na NIPS (*"Greedy Layer-Wise Training of Deep Networks"*, n.º 186\)163 que o pré-treinamento guloso camada por camada de autoencoders determinísticos inicializa redes profundas com tanto sucesso quanto RBMs estocásticas. Na mesma conferência, Léon Bottou e Olivier Bousquet publicaram o trabalho *"The Tradeoffs of Large Scale Learning"* (n.º 187), provando que, para um orçamento fixo de tempo de computação no regime de grandes amostras, a simples descida do gradiente estocástico (SGD) de primeira ordem minimiza o risco de generalização esperado assintoticamente com maior eficiência do que otimizadores pesados de segunda ordem. Andriy Mnih e Geoffrey Hinton introduziram o **Modelo de Linguagem Log-Bilinear (Log-Bilinear Language Model)** (n.º 188), e Ruslan Salakhutdinov, Andriy Mnih e Geoffrey Hinton aplicaram RBMs à filtragem de recomendação no estilo de fatoração de matrizes no Netflix Prize (n.º 189).

## **2008**

**Domínios:** Codificador Difusão Atenção/LLM  
Na conferência ICML 2008, Pascal Vincent, Hugo Larochelle, Yoshua Bengio e Pierre-Antoine Manzagol apresentaram os **autoencoders de remoção de ruído (Denoising Autoencoders, DAE)** (n.º 190\)161: o vetor de entrada é deliberadamente corrompido pelo zeramento aleatório de componentes (mascaramento) ou por ruído gaussiano ![](images/image240.png), e a rede é treinada para projetar o ponto ruidoso de volta na variedade (manifold) de dados limpos ![](images/image241.png)165. Essa simples substituição da reconstrução identidade pela remoção de ruído tornou-se uma ponte conceitual direta tanto para a modelagem de linguagem mascarada (BERT, LLaDA) quanto para a correspondência de escore por difusão (diffusion score matching). Na mesma ICML, Ronan Collobert e Jason Weston treinaram uma única arquitetura convolucional com embeddings de palavras pré-treinados na Wikipédia para resolver seis tarefas de PLN em conjunto sem engenharia manual de atributos (n.º 191), e Laurens van der Maaten e Geoffrey Hinton introduziram no *JMLR* o algoritmo de visualização de variedades **t-SNE** (n.º 192).

## **2009**

**Domínios:** Codificador Otimização Fundamentos  
Em 2009, três eventos coincidiram e prepararam o terreno para a escalabilidade do aprendizado profundo moderno. Jia Deng, Fei-Fei Li e coautores apresentaram na CVPR o corpus hierárquico **ImageNet** (mais de 14 milhões de imagens rotuladas, n.º 193\)167; Rajat Raina, Anand Madhavan e Andrew Ng treinaram na ICML redes profundas de 100 milhões de parâmetros nos núcleos programáveis de uma **GPU CUDA** com uma **aceleração de 70×** em relação a CPUs multicore (n.º 194); e Yoshua Bengio, Jérôme Louradour, Ronan Collobert e Jason Weston formalizaram o **aprendizado curricular (Curriculum Learning)** (n.º 195\) — o aumento gradual da dificuldade e do comprimento dos exemplos de treinamento, que se tornou uma etapa obrigatória do treinamento progressivo para contexto longo e alta resolução em todos os LLMs modernos e geradores de vídeo59. No mesmo ano, Salakhutdinov e Hinton criaram as **máquinas de Boltzmann profundas (DBM)** com conexões bidirecionais entre camadas (n.º 196), e Franco Scarselli et al. estabeleceram a convergência matemática das redes em grafos **GNN** na *IEEE TNN* (n.º 197).

## **2010**

**Domínios:** Fundamentos Otimização Loops  
Em 2010, os principais obstáculos para treinar redes feedforward profundas do zero sem pré-treinamento camada por camada foram removidos. Xavier Glorot e Yoshua Bengio mostraram na conferência AISTATS (n.º 198\) que, para preservar simultaneamente a variância do sinal na passagem direta e a variância dos gradientes na passagem reversa, os pesos das camadas devem ser inicializados com a variância de **Glorot (Xavier Initialization)**:  
![](images/image242.png)  
Na conferência ICML 2010, Vinod Nair e Geoffrey Hinton publicaram o trabalho *"Rectified Linear Units Improve Restricted Boltzmann Machines"* (n.º 199), trazendo para a prática ampla a ativação linear por partes **ReLU** ![](images/image243.png) com derivada unitária no semieixo positivo. No mesmo ano, Tomáš Mikolov e coautores apresentaram na Interspeech o **modelo de linguagem com rede neural recorrente (RNNLM)** para reconhecimento de fala (n.º 200), Michael Gutmann e Aapo Hyvärinen derivaram a **estimação contrastiva por ruído (noise-contrastive estimation, NCE)** (n.º 201), James Martens treinou redes profundas sem pré-treinamento pelo método de segunda ordem **Hessian-Free** (n.º 202), e surgiu o compilador de diferenciação automática de tensores simbólicos em GPU **Theano**, de James Bergstra e do grupo de Bengio (n.º 203).

## **2011**

**Domínios:** Otimização Difusão Fundamentos STT  
Em 2011, John Duchi, Elad Hazan e Yoram Singer publicaram no *JMLR* o otimizador adaptativo **AdaGrad** (n.º 204\)168, que normaliza o passo de cada coordenada pela raiz quadrada da soma acumulada dos quadrados de seus gradientes passados ![](images/image244.png), dando início a toda a família de métodos de otimização adaptativa para redes profundas.  
No verão de 2011, Pascal Vincent publicou na *Neural Computation* o artigo teórico fundamental *"A Connection Between Score Matching and Denoising Autoencoders"* (**Denoising Score Matching, DSM**, n.º 205\)161. Vincent provou rigorosamente que treinar um autoencoder para suprimir ruído gaussiano ![](images/image245.png) equivale a estimar a função escore da densidade suavizada de Parzen ![](images/image246.png) *sem calcular derivadas segundas do Jacobiano*166:  
![](images/image247.png)  
Dado que ![](images/image248.png), esta fórmula constitui o núcleo matemático direto de todos os modelos de difusão contínuos (NCSN, DDPM, Score SDE)142. No mesmo ano, Glorot, Bordes e Bengio justificaram a esparsidade das redes ReLU profundas (n.º 206), Max Welling e Yee-Whye Teh uniram o gradiente estocástico à dinâmica de Langevin no **SGLD** (n.º 207), Frank Seide, Gang Li e Dong Yu alcançaram um avanço no reconhecimento industrial de fala conversacional com o híbrido **CD-DNN-HMM** (n.º 208), e Collobert et al. publicaram o artigo-síntese *"Natural Language Processing (Almost) from Scratch"* no *JMLR* (n.º 209).

## **2012**

**Domínios:** Codificador STT Otimização Loops  
Em dezembro de 2012, Alex Krizhevsky, Ilya Sutskever e Geoffrey Hinton apresentaram na NIPS a rede convolucional de oito camadas **AlexNet** (n.º 210\)96, que reduziu o erro Top-5 no ImageNet ILSVRC-2012 de 26,2% para **15,3%** (acurácia Top-1 de 63,3%). O sucesso da AlexNet combinou 60 milhões de parâmetros, a não linearidade **ReLU** (que acelerou a convergência em 6× em comparação com ![](images/image249.png)), o descarte estocástico de neurônios, o **Dropout**, para suprimir a coadaptação de atributos (Hinton et al., 2012, n.º 212\) e o treinamento em duas placas gráficas NVIDIA GTX 580 com paralelismo de modelo167.  
Ao mesmo tempo, em novembro de 2012, Alex Graves publicou a arquitetura **RNN-Transducer (RNN-T)** (n.º 211), que removeu a suposição de independência condicional das saídas do CTC ao combinar um codificador acústico ![](images/image250.png) e uma rede autorregressiva de predição de texto ![](images/image251.png) em uma rede conjunta **Joiner** ![](images/image252.png) com marginalização sobre a rede bidimensional ![](images/image253.png) — o padrão de todos os sistemas de reconhecimento de fala em streaming até o moderno TDT170. No mesmo ano surgiram o escalonamento de passo pela média quadrática móvel **RMSProp**, de Hinton, e o método adimensional **Adadelta**, de Matthew Zeiler (n.º 213), o framework distribuído para clusters **DistBelief**, de Jeff Dean et al. (n.º 214), os ensembles GPU-CNN de Dan Cireşan, Ueli Meier e Jürgen Schmidhuber com a primeira acurácia sobre-humana no reconhecimento de placas de trânsito (n.º 215\)155 e a prova da eficácia da busca aleatória de hiperparâmetros por Bergstra e Bengio (n.º 216).

## **2013**

**Domínios:** Codificador Difusão Fundamentos Otimização  
Em dezembro de 2013, Diederik Kingma e Max Welling publicaram o **Autoencoder Variacional (Variational Autoencoder, VAE)** (*"Auto-Encoding Variational Bayes"*, n.º 217; independentemente Danilo Rezende, Shakir Mohamed e Daan Wierstra, n.º 218), que maximiza o limite inferior variacional da verossimilhança (**ELBO**):  
![](images/image254.png)  
O **truque da reparametrização** ![](images/image255.png) introduzido pelos autores moveu a aleatoriedade para um ruído externo e tornou possível treinar codificadores probabilísticos profundos arbitrários por retropropagação comum; são precisamente os espaços comprimidos de VAE que formam hoje o substrato latente de todos os principais geradores de imagens, vídeo e fala longa74.  
Em paralelo, Tomáš Mikolov e coautores no Google apresentaram as arquiteturas contrastivas **Word2Vec** (Skip-Gram e CBOW com amostragem negativa, n.º 219), que escalaram o treinamento de representações vetoriais de palavras para corpora de bilhões de palavras com uma estrutura semântica linear. Min Lin, Qiang Chen e Shuicheng Yan introduziram convoluções pontuais 1×1 e pooling médio global em **Network in Network** (n.º 220), Ian Goodfellow et al. propuseram a ativação **Maxout** (n.º 221), Volodymyr Mnih e a equipe da DeepMind combinaram uma rede convolucional com Q-learning e um buffer de experiência no **DQN** em jogos de Atari (n.º 222), Andrew Saxe, James McClelland e Surya Ganguli provaram a preservação dos valores singulares do Jacobiano sob **inicialização ortogonal** de redes profundas (n.º 223\)175, e Rie Johnson e Tong Zhang introduziram a redução de variância do gradiente **SVRG** (n.º 224).

## **2014**

**Domínios:** Atenção/LLM Loops Difusão Codificador Otimização  
Em 2014 nasceram a atenção diferenciável suave, as redes adversariais generativas e o principal otimizador do aprendizado profundo moderno. Seguindo o modelo **Seq2Seq** de Ilya Sutskever, Oriol Vinyals e Quoc Le (n.º 225), que comprimia a frase de entrada em um único vetor fixo de LSTM, Dzmitry Bahdanau, Kyunghyun Cho e Yoshua Bengio (*"Neural Machine Translation by Jointly Learning to Align and Translate"*, n.º 226\) removeram o gargalo de informação do vetor fixo, permitindo que o decodificador a cada passo ![](images/image256.png) ponderasse dinamicamente todos os estados ocultos do codificador ![](images/image257.png) (**atenção aditiva**):  
![](images/image258.png)  
No mesmo ano, Kyunghyun Cho et al. simplificaram a célula recorrente com portas para duas portas na **GRU** (![](images/image259.png), n.º 227), e Alex Graves, Greg Wayne e Ivo Danihelka equiparam uma rede neural com uma memória matricial externa diferenciável na **Neural Turing Machine (NTM)** (n.º 228). Na NIPS 2014, Ian Goodfellow e coautores formularam o jogo minimax entre gerador e discriminador, a **GAN** (![](images/image260.png), n.º 229), e em dezembro Diederik Kingma e Jimmy Ba publicaram o otimizador **Adam** (n.º 230), que combinou estimativas móveis exponenciais do primeiro e do segundo momentos do gradiente com correção do viés em zero. Em visão computacional e embeddings surgiram as cascatas de kernels estreitos 3×3, **VGG**, por Simonyan e Zisserman (n.º 231\)176, os blocos multiescala **GoogLeNet / Inception** por Szegedy et al. (n.º 232), a fatoração da matriz de coocorrência de palavras **GloVe** por Pennington et al. (n.º 233), o trabalho de Goodfellow et al. sobre a natureza linear das **perturbações adversariais (FGSM)** (n.º 234\) e a biblioteca **Caffe** por Yangqing Jia (n.º 235).

## **2015**

**Domínios:** Fundamentos Difusão Codificador Otimização STT  
Em 2015, a barreira da degradação pela profundidade da rede foi superada e, ao mesmo tempo, a difusão termodinâmica foi formulada. Desenvolvendo as vias com portas das **Highway Networks** de Rupesh Srivastava, Klaus Greff e Jürgen Schmidhuber (![](images/image261.png), n.º 236\)7, Kaiming He, Xiangyu Zhang, Shaoqing Ren e Jian Sun simplificaram a passagem do sinal para uma adição de identidade pura na **ResNet-152** (n.º 237; juntamente com a inicialização **Kaiming Init** ![](images/image262.png) para ReLU, n.º 238\)61:  
![](images/image263.png)  
A unidade aditiva ![](images/image264.png) no Jacobiano garantiu um fluxo de gradiente não evanescente através de centenas de camadas e trouxe a vitória na ILSVRC-2015 com um erro de ensemble de 3,57%34.  
No mesmo ano, Sergey Ioffe e Christian Szegedy introduziram a **Batch Normalization** (n.º 239\)178; Olaf Ronneberger, Philipp Fischer e Thomas Brox criaram a arquitetura convolucional simétrica codificador–decodificador com passagem direta por conexões de salto dos mapas de atributos espaciais, a **U-Net** (n.º 240\)179; e Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan e Surya Ganguli publicaram na ICML 2015 o artigo pioneiro *"Deep Unsupervised Learning using Nonequilibrium Thermodynamics"* (n.º 241), introduzindo uma cadeia de Markov direta de adição de ruído por difusão ![](images/image265.png) e uma cadeia reversa treinável de restauração generativa ![](images/image266.png). O ano foi complementado pela **destilação de conhecimento (knowledge distillation)** baseada em temperatura de Hinton, Vinyals e Dean (n.º 242), pela aproximação de Fisher **K-FAC** de Martens e Grosse (n.º 243), pela atenção escalar de Luong (n.º 244), pelas arquiteturas de fala ponta a ponta **LAS** de Chan et al. (n.º 245\) e **DeepSpeech 2** de Amodei et al. (n.º 246), pela segmentação em subpalavras **BPE** de Sennrich et al. (n.º 247\) e pelo lançamento aberto do framework **TensorFlow** (n.º 248).

## **2016**

**Domínios:** TTS Loops Fundamentos Otimização Codificador  
Em 2016, tomaram forma os mecanismos de normalização por token, loops recorrentes adaptativos e síntese de áudio autorregressiva. Jimmy Ba, Jamie Kiros e Geoffrey Hinton propuseram a **Layer Normalization (LayerNorm)** (n.º 249), que normaliza o vetor de atributos de cada token individual independentemente do tamanho do lote, e Kaiming He et al. provaram que mover a normalização para dentro do ramo residual (**Pre-LN ResNet**: ![](images/image267.png), n.º 250\) preserva um tronco identidade puro a uma profundidade de mais de 1000 camadas61. Alex Graves introduziu o mecanismo **Adaptive Computation Time (ACT)** (n.º 251\)41, que permite a uma rede executar um número variável e aprendível de iterações internas sobre cada token sob o controle de uma porta de parada sigmoidal (ponder cost) — a base direta da profundidade adaptativa no Universal Transformer, Ouro e Huginn41. Dan Hendrycks e Kevin Gimpel propuseram a não linearidade probabilística suave **GELU** ![](images/image268.png) (n.º 252).  
Na síntese de fala, Aäron van den Oord e a equipe da DeepMind apresentaram o **WaveNet** (n.º 253\) — uma pilha de convoluções 1D dilatadas causais com crescimento exponencial da dilatação ![](images/image269.png) e não linearidades com portas ![](images/image270.png), que pela primeira vez aproximou a síntese de formas de onda de uma voz natural. No mesmo ano, Laurent Dinh, Jascha Sohl-Dickstein e Samy Bengio criaram os fluxos normalizadores invertíveis **RealNVP** (n.º 254); Eric Jang et al. derivaram a relaxação categórica diferenciável **Gumbel-Softmax** (n.º 255\)54; Thomas Kipf e Max Welling formalizaram as **redes convolucionais em grafos (GCN)** espectrais (n.º 256); Gao Huang et al. apresentaram a **DenseNet** (n.º 257\)180; Ilya Loshchilov e Frank Hutter introduziram o agendamento cossenoidal da taxa de aprendizado **SGDR / Cosine Annealing** (n.º 258); e surgiu o livro-texto clássico de Goodfellow, Bengio e Courville, *"Deep Learning"* (MIT Press, n.º 259\)8.

## **2017**

**Domínios:** Atenção/LLM MoE TTS Codificador Otimização  
Em junho de 2017, Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan Gomez, Łukasz Kaiser e Illia Polosukhin publicaram o artigo *"Attention Is All You Need"* (n.º 260\)182, substituindo cadeias recorrentes e convoluções pela arquitetura **Transformer**, baseada em autoatenção multicabeça por produto escalar escalonado (**Multi-Head Attention, MHA**):  
![](images/image271.png)  
O fator ![](images/image272.png) estabiliza a variância dos logits antes do softmax, o comprimento do caminho do sinal entre quaisquer duas posições da sequência é reduzido para ![](images/image59.png), e o paralelismo total sobre todos os ![](images/image6.png) tokens em tempo de treinamento mapeia-se idealmente para multiplicações de tensores em GPU, ao preço de complexidade quadrática ![](images/image273.png).  
No mesmo ano de 2017, surgiram mais cinco trabalhos que moldaram a aparência dos sistemas multimodais e esparsos modernos. Noam Shazeer e coautores apresentaram na ICLR a **Sparsely-Gated Mixture-of-Experts** (n.º 261\)184, escalando um modelo de linguagem para 137 bilhões de parâmetros por meio de roteamento esparso ![](images/image274.png) com uma penalidade auxiliar de balanceamento de carga entre especialistas. Aäron van den Oord, Oriol Vinyals e Koray Kavukcuoglu criaram o **VQ-VAE** (n.º 262), introduzindo a quantização vetorial do espaço latente em um codebook discreto com estimação de gradiente ponta a ponta pelo Straight-Through Estimator — o mecanismo base de todos os codecs neurais de áudio modernos. Yuxuan Wang et al. (**Tacotron**, n.º 263\) e Jonathan Shen et al. (**Tacotron 2**, n.º 264\) construíram a síntese de fala ponta a ponta "texto ![](images/image275.png) espectrograma mel ![](images/image275.png) vocoder neural". Em otimização, Ilya Loshchilov e Frank Hutter desacoplaram o decaimento de pesos (weight decay) do segundo momento adaptativo no **AdamW** (![](images/image276.png), n.º 265), John Schulman et al. criaram o gradiente de política substituto com recorte **PPO** (n.º 266\)158, e Martin Arjovsky, Soumith Chintala e Léon Bottou estabilizaram redes adversariais com a métrica de Wasserstein, **WGAN** (n.º 267). O arsenal arquitetural foi suplementado pelas convoluções separáveis em profundidade **MobileNets** de Howard et al. (n.º 268), pela atenção de canal **SENet** de Hu et al. (n.º 269), pela ativação **Swish / SiLU** ![](images/image277.png) de Ramachandran et al. (n.º 270\) e pela atenção em grafos **GAT** de Veličković et al. (n.º 271).
## **2018**

**Domínios:** Encoder Atenção/LLM Loops TTS Otimização  
Em 2018, o pré-treinamento de transformers em grandes corpora não rotulados dividiu-se em dois ramos complementares. Seguindo as representações contextuais BiLSTM do **ELMo** por Matthew Peters et al. (No. 272), Alec Radford e coautores na OpenAI apresentaram o decodificador causal autorregressivo **GPT-1** (No. 273), e Jacob Devlin, Ming-Wei Chang, Kenton Lee e Kristina Toutanova no Google criaram o codificador bidirecional profundo **BERT** (No. 274\)186, treinado para recuperar 15% dos tokens mascarados aleatoriamente (**Masked Language Modeling, MLM**) a partir de todo o contexto à esquerda e à direita.  
Ao mesmo tempo, Mostafa Dehghani e coautores introduziram o **Universal Transformer** (No. 275\)187 — o primeiro transformer em loop com compartilhamento de pesos ao longo da profundidade e parada ACT por token, provando sua universalidade computacional em profundidade variável e lançando a base direta dos modelos modernos Huginn e Ouro. Ricky Chen, Yulia Rubanova, Jesse Bettencourt e David Duvenaud passaram ao limite contínuo da rede residual ![](images/image278.png) na **Neural ODE**, com treinamento pelo método da equação adjunta em memória ![](images/image59.png) em relação à profundidade (No. 276\)190. No mesmo ano, Aäron van den Oord, Yazhe Li e Oriol Vinyals formularam o funcional contrastivo **InfoNCE** dentro do **CPC** (No. 277\)191; Kingma e Dhariwal criaram o gerador invertível **Glow** (No. 278), adaptado por Ryan Prenger et al. no rápido vocoder de fala baseado em fluxo **WaveGlow** (No. 279); Yuxin Wu e Kaiming He introduziram o **GroupNorm** (No. 280); em otimização surgiram o **Adafactor** de posto baixo por Shazeer e Stern (No. 281\)192 e o pré-condicionador de curvatura matricial **Shampoo** por Gupta, Koren e Singer (No. 282\)160; Arthur Jacot et al. descreveram o regime de **neural tangent kernel (NTK)** (No. 283); e Taku Kudo e John Richardson lançaram o tokenizador **SentencePiece** (No. 284\)73.

## **2019**

**Domínios:** Atenção/LLM Loops TTS Difusão Otimização  
Em 2019, tomou forma a estrutura de engenharia do decodificador de LLM moderno e da infraestrutura para seu treinamento distribuído. Alec Radford e coautores no **GPT-2** (1,5B de parâmetros, No. 285\)1 estabeleceram o esquema **Pre-LN** e a execução de tarefas zero-shot por continuação de linguagem. Biao Zhang e Rico Sennrich apresentaram o **RMSNorm** (No. 286\)28, descartando a centralização pela média do LayerNorm e mantendo apenas a normalização invariante à escala pela amplitude média quadrática:  
![](images/image279.png)  
o que acelerou a normalização em GPUs e tornou-se o padrão de praticamente todas as arquiteturas abertas de 2023–2026196. Em novembro, Noam Shazeer publicou a **Multi-Query Attention (MQA)** (No. 287\)49, apontando a limitação da decodificação autorregressiva pela largura de banda da memória HBM ao ler o cache KV e propondo projeções compartilhadas ![](images/image39.png) para todas as cabeças de consulta.  
Em modelos em loop e de contexto longo, Shaojie Bai, Zico Kolter e Vladlen Koltun criaram os **Deep Equilibrium Models (DEQ)** (No. 288), que encontram o ponto fixo do laço ![](images/image178.png) com um solucionador numérico de raízes e o diferenciam analiticamente por meio do teorema da função implícita em memória ![](images/image59.png); Zhenzhong Lan et al. aplicaram o compartilhamento de ponta a ponta dos pesos das camadas no **ALBERT** (No. 289\)189; Colin Raffel et al. introduziram um viés tabular de atenção relativa no **T5** (No. 290\)72; e Zihang Dai et al. combinaram recorrência de segmentos com posições relativas no **Transformer-XL** (No. 291\)190. Na síntese de fala, Yi Ren et al. criaram o transformer não autorregressivo **FastSpeech** com um regulador explícito de duração de fonemas (**Length Regulator**, No. 292), acelerando a geração de espectrogramas mel em duas ordens de grandeza sem perda de estabilidade. Yang Song e Stefano Ermon reviveram a modelagem generativa por score em uma grade multiescala de ruídos no **NCSN** (No. 293). O ano foi completado pelo escalonamento composto de CNNs, **EfficientNet**, por Tan e Le (No. 294\)178, pelo codificador de áudio autossupervisionado **wav2vec** por Schneider et al. (No. 295), pelo paralelismo de tensores intracamada **Megatron-LM** da NVIDIA (No. 296\)198, pelo particionamento (*sharding*) de estados do otimizador e pesos **ZeRO** do Microsoft DeepSpeed (No. 297\)73 e pelo artigo de referência de Adam Paszke et al. sobre o **PyTorch** (No. 298).

## **2020**

**Domínios:** Atenção/LLM Difusão Encoder STT TTS Loops/SSM  
Em 2020, os modelos de linguagem, a geração baseada em difusão, a visão computacional e a tecnologia de fala foram transformados todos ao mesmo tempo. Jared Kaplan e coautores estabeleceram as **leis de escala** (*scaling laws*) em lei de potência da perda do modelo de linguagem em função da contagem de parâmetros, dos dados e do orçamento de FLOPs ![](images/image280.png) (No. 299\)4, que Tom Brown e a equipe da OpenAI concretizaram no **GPT-3** de 175 bilhões de parâmetros com aprendizado emergente em contexto (No. 300). Noam Shazeer introduziu a família com portas de blocos totalmente conectados **SwiGLU** ![](images/image281.png) (No. 301\)199, que substituiu o MLP comum de duas camadas nos LLMs modernos, enquanto Angelos Katharopoulos et al. fatoraram a atenção por meio de um núcleo de características positivo ![](images/image282.png) na **Linear Attention** (No. 302\)25, mostrando a dualidade entre um transformer linear e uma RNN com memória matricial ![](images/image283.png) de complexidade ![](images/image284.png).  
Em modelos generativos, Jonathan Ho, Ajay Jain e Pieter Abbeel publicaram o **DDPM** (No. 303\)37, reduzindo o treinamento variacional da cadeia de Markov reversa à previsão do ruído gaussiano adicionado ![](images/image285.png); Jiaming Song, Chenlin Meng e Stefano Ermon construíram as trajetórias determinísticas não markovianas de amostragem acelerada do **DDIM** (No. 304\)5; e Yang Song et al. unificaram a difusão e a estimação de score em equações diferenciais estocásticas contínuas (**Score SDE**) e na **Probability Flow ODE** determinística (No. 305\)5. Em visão computacional, Alexey Dosovitskiy, Lucas Beyer et al. apresentaram o transformer puro de patches **ViT** (a imagem dividida em patches 16×16 sem convoluções, 88,55% Top-1 no ImageNet para o ViT-H/14, No. 306\)73, juntamente com o avanço do aprendizado autossupervisionado contrastivo **SimCLR** (No. 311\)202, **MoCo** (No. 312\) e o **BYOL** sem amostras negativas (No. 313).  
No processamento de áudio, surgiram três componentes básicos da pilha moderna de fala: o híbrido convolução-transformer **Conformer** por Anmol Gulati et al. (Macaron-FFN \+ MHSA \+ DepthwiseConv, que atingiu **1,9% / 3,9% WER** no LibriSpeech test-clean / test-other, No. 307\)203, o codificador autossupervisionado com quantização de forma de onda bruta **wav2vec 2.0** por Alexei Baevski et al. (No. 308\)191 e o vocoder generativo adversarial multiperíodo **HiFi-GAN** por Jungil Kong et al. (No. 309\)206. Por fim, Albert Gu, Tri Dao e coautores derivaram os operadores de projeção polinomial ortogonal do histórico contínuo do sinal, **HiPPO** (No. 310\)62 (a base teórica do S4 e do Mamba), Patrick Lewis et al. criaram a arquitetura **RAG** (No. 314), e Dmitry Lepikhin et al. escalaram MoE para 600B de parâmetros no sistema **GShard** (No. 315\)27.

## **2021**

**Domínios:** Atenção/LLM MoE Encoder Loops/SSM TTS Difusão Otimização  
Em 2021, tomaram forma os padrões de codificação posicional relativa, adaptação de posto baixo, espaços de estados estruturados e difusão latente. Jianlin Su e coautores introduziram o **rotary position embedding (RoPE)** no **RoFormer** (No. 316\)72, multiplicando pares de coordenadas de consulta e chave por matrizes de rotação ortogonais no plano complexo com um espectro geométrico de frequências ![](images/image286.png):  
![](images/image287.png)  
Ofir Press et al. propuseram as penalidades posicionais lineares de atenção **ALiBi** (No. 317); William Fedus, Barret Zoph e Noam Shazeer simplificaram o MoE para roteamento **Top-1** no **Switch Transformer** de 1,6 trilhão de parâmetros (No. 318); e Edward Hu et al. criaram o método **LoRA** (No. 319\)210, que congela as matrizes pré-treinadas ![](images/image288.png) e treina apenas uma atualização de posto baixo ![](images/image289.png) de posto ![](images/image290.png), sem latência na inferência.  
Entre codificadores multimodais e visuais, Alec Radford et al. alinharam espaços de imagem e texto em 400M de pares no **CLIP** (No. 320\)212, Kaiming He et al. criaram o autoencoder assimétrico de patches mascarados **MAE** (75% dos patches mascarados, No. 321), Mathilde Caron et al. descobriram a autodestilação sem rótulos de vision transformers, **DINO** (No. 322\)213, e Ze Liu et al. introduziram janelas deslocadas hierárquicas no **Swin Transformer** (No. 323). Na modelagem de sequências longas, Albert Gu, Karan Goel e Christopher Ré publicaram **S4 (Structured State Spaces)** (No. 324\)62: ao decompor a matriz HiPPO na soma de uma matriz normal e uma de posto baixo (**NPLR**: ![](images/image291.png)), eles reduziram o cálculo de um kernel de convolução de comprimento ![](images/image10.png) a um núcleo de Cauchy e uma FFT em ![](images/image292.png), resolvendo pela primeira vez a tarefa Path-X de comprimento 16.384 no Long Range Arena (pontuação média 86,09)216; em paralelo, Imanol Schlag, Kazuki Irie e Jürgen Schmidhuber introduziram a regra delta de sobrescrita nos transformers lineares na ICML 2021 (**Fast Weight Programmers**, No. 325\)157, o que se tornou a fonte teórica direta da DeltaNet.  
Nos domínios de fala e generativo, Jaehyeon Kim, Jungil Kong e Juhee Son combinaram inferência variacional, fluxos normalizadores e síntese adversarial de forma de onda no **VITS** (No. 326\)217; Neil Zeghidour et al. criaram o primeiro codec neural de áudio de ponta a ponta com **quantização vetorial residual (RVQ)**, **SoundStream** (No. 327\)47; Wei-Ning Hsu et al. apresentaram o codificador de fala mascarado **HuBERT** (No. 328\)191; Prafulla Dhariwal e Alex Nichol demonstraram a superioridade da difusão sobre GANs na qualidade de imagem no **ADM** (No. 329\)219; Jacob Austin et al. formalizaram a difusão discreta com um token absorvente \[MASK\] no **D3PM** (No. 330\)35; e, em dezembro, Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser e Björn Ommer moveram a difusão para o espaço comprimido de um autoencoder perceptual com atenção cruzada de texto nos **Latent Diffusion Models (LDM / Stable Diffusion)** (No. 331\)179.

## **2022**

**Domínios:** Atenção/LLM Otimização Difusão STT TTS  
Em 2022, algoritmos de memória conscientes de hardware, leis de escala ótimas em computação e fluxos ODE em linha reta mudaram a economia dos modelos grandes. Tri Dao, Daniel Fu, Stefano Ermon, Atri Rudra e Christopher Ré publicaram o **FlashAttention** (No. 332\)199: ao dividir as matrizes ![](images/image293.png) em blocos na rápida memória **SRAM** no chip da GPU e aplicar o reescalonamento exato por blocos com o **online softmax** (remontando a Milakov e Gimelshein, No. 333):  
![](images/image294.png)  
os autores calcularam a atenção matematicamente exata sem gravar a matriz ![](images/image295.png) na memória HBM global, reduzindo o consumo de memória para ![](images/image296.png)223. Jordan Hoffmann et al. no **Chinchilla** (No. 334\)224 mostraram que, com um orçamento fixo de FLOPs, o regime ótimo de treinamento exige o escalonamento proporcional do número de parâmetros e dos tokens de treinamento (![](images/image297.png)), enquanto Greg Yang, Edward Hu et al. derivaram a parametrização ![](images/image298.png)**P** para transferência zero-shot de hiperparâmetros de modelos pequenos para execuções gigantes (No. 335).  
Na modelagem generativa, Jonathan Ho e Tim Salimans introduziram o **classifier-free guidance (CFG)** (No. 336), Tero Karras et al. sistematizaram o pré-condicionamento de ruído e amostradores de segunda ordem no **EDM** (No. 337\)37, e, no outono de 2022, Xingchao Liu, Chengyue Gong e Qiang Liu (**Rectified Flow**, No. 338), Yaron Lipman, Ricky Chen et al. (**Flow Matching**, No. 339\) e Michael Albergo com Eric Vanden-Eijnden (**Stochastic Interpolants**, No. 340\) moveram a geração para o treinamento de campos vetoriais de velocidade de ODE em linha reta ![](images/image71.png) ao longo da interpolação linear ![](images/image299.png), com o procedimento de retificação de trajetória **Reflow**5. Em dezembro, William Peebles e Saining Xie substituíram a U-Net na difusão latente por um transformer escalável com normalização adaptativa **adaLN-Zero**, o **Diffusion Transformer (DiT)** (FID 2,27 no ImageNet 256×256, No. 341\)219. Em áudio e pós-treinamento, surgiram o transformer ASR multilíngue **Whisper** por Alec Radford et al., treinado em 680.000 horas de dados fracamente rotulados (No. 342\)229, o codec RVQ aberto de 24 kHz **EnCodec** por Alexandre Défossez et al. (No. 343\)231, o alinhamento em três etapas com preferências humanas **InstructGPT (RLHF)** por Long Ouyang et al. (No. 344), o prompting de raciocínio **Chain-of-Thought** por Jason Wei et al. (No. 345\) e os otimizadores de 8 bits quantizados por blocos de Tim Dettmers et al. (No. 346\)169.

## **2023**

**Domínios:** Atenção/LLM MoE Loops/SSM Encoder Vídeo STT TTS STS Otimização  
Em 2023, o ecossistema aberto de LLMs recebeu um padrão para decodificação eficiente, e modelos linear-recorrentes desafiaram os transformers pela primeira vez em tarefas de linguagem. Joshua Ainslie et al. introduziram a **Grouped-Query Attention (GQA)** (No. 347\)39, compartilhando ![](images/image14.png) grupos de chaves e valores entre ![](images/image13.png) cabeças de consulta (adotada no **Llama 2 70B** por Touvron et al., No. 348194); Woosuk Kwon et al. eliminaram a fragmentação de memória de GPU do cache KV com o mecanismo de paginação **PagedAttention** no motor **vLLM** (No. 349\)232; Tri Dao otimizou o paralelismo em nível de warp no **FlashAttention-2** (No. 350\)198; Hao Liu, Matei Zaharia e Pieter Abbeel criaram a **Ring Attention**, atenção distribuída em um anel de aceleradores para contextos de milhões de tokens (No. 351\)132; a equipe da Mistral AI lançou a mistura esparsa aberta de especialistas **Mixtral 8x7B** (Top-2 de 8, No. 352\)234; e Rafael Rafailov et al. derivaram uma forma fechada de alinhamento de política sem um modelo de recompensa, a **Direct Preference Optimization (DPO)** (No. 353\)158:  
![](images/image300.png)  
Ao mesmo tempo, desenrolou-se uma ofensiva de arquiteturas subquadráticas com memória constante na inferência ![](images/image59.png): **RWKV-4** por Bo Peng et al. (No. 354\)236, a rede de retenção multiescala **RetNet** por Yutao Sun et al. (No. 355\)49 e, em dezembro, **Mamba (S6)** por Albert Gu e Tri Dao (No. 356\)25. Ao tornar os parâmetros do espaço de estados ![](images/image58.png) funções do token de entrada atual (**Selective SSM**) e implementar uma varredura associativa paralela consciente de hardware na SRAM, o Mamba resolveu o problema da filtragem de contexto dependente de conteúdo com complexidade linear ![](images/image296.png).  
Nos domínios de visão, difusão de texto e fala surgiram o preditor latente não generativo de imagens **I-JEPA** por Assran, LeCun et al. (No. 357), o codificador contrastivo sigmoide pareado sem softmax **SigLIP** por Zhai et al. (No. 358\)212, o modelo fundacional visual **DINOv2** por Oquab et al. (No. 359\)176, o gerador de vídeo **Stable Video Diffusion** por Blattmann et al. (No. 360), a difusão discreta com estimação de razão de probabilidades **SEDD** por Lou, Meng e Ermon (No. 361\)57, o primeiro modelo de linguagem de codec para síntese de fala zero-shot a partir de uma amostra de 3 segundos, **VALL-E** por Wang et al. (No. 362\)218, o codec de áudio aprimorado **DAC** por Kumar et al. (No. 363\)55, o modelo conversacional de fala **SpeechGPT** por Zhang et al. (No. 364\)240, o codificador com quadro de 80 ms acelerado em 2,8×, **FastConformer**, por Rekesh et al. (No. 365\)171, o transdutor que pula quadros vazios, **Token-and-Duration Transducer (TDT)**, por Xu, Majumdar e Ginsburg (No. 366\)79, a adaptação de 4 bits **QLoRA** por Dettmers et al. (No. 367), a extensão de janela RoPE **YaRN** por Peng et al. (No. 368\)30 e o livro-texto de Simon Prince *"Understanding Deep Learning"* (MIT Press, No. 369\)8.

## **2024**

**Domínios:** Atenção/LLM MoE Loops/SSM Difusão Vídeo Encoder STT TTS STS Otimização

### **Atenção latente MLA, balanceamento de MoE sem penalidade e pré-treinamento quantizado**

Em 2024, uma série de trabalhos do laboratório DeepSeek-AI revisitou a arquitetura da atenção e do roteamento de especialistas. No **DeepSeekMoE** (arXiv:2401.06066, No. 370\)29, os especialistas foram divididos em pequenas sub-redes especializadas combinadas com *shared experts* isolados e sempre ativos. Em maio, o **DeepSeek-V2** (arXiv:2405.04434, 236B parâmetros totais / 21B ativos, No. 371\)50 introduziu o mecanismo **Multi-Head Latent Attention (MLA)**:  
![](images/image301.png)  
Graças à absorção das matrizes de descompressão ![](images/image302.png) nas projeções de consulta e saída no momento da inferência, apenas o vetor comprimido ![](images/image303.png) de ![](images/image304.png) elementos por camada é armazenado em memória, em vez dos 32.768 de uma MHA de 128 cabeças, uma redução do cache KV de 98,24% por camada (e de 93,3% no nível de todo o modelo V2 em comparação com o denso DeepSeek 67B)50. Em dezembro, o **DeepSeek-V3** (arXiv:2412.19437, 671B parâmetros totais / 37B ativos, 14,8T tokens, No. 372\)29 combinou **balanceamento de carga de especialistas sem perda auxiliar** por meio de um viés dinâmico ![](images/image305.png) na seleção Top\-![](images/image306.png) (desenvolvendo o Loss-Free Balancing de Wang et al., No. 37327), o módulo em cascata **Multi-Token Prediction (MTP)** (motivado antes, em abril, por Fabian Gloeckle et al. da Meta, arXiv:2404.19737, No. 37464), o pipeline de sobreposição de comunicação **DualPipe** e treinamento estável em precisão **FP8** em 2,788 milhões de GPU-horas de H800 (cerca de \$5,576M à taxa assumida de \$2/hora, excluindo execuções preliminares de pesquisa e ablações; MMLU 88,5%, MATH-500 90,2%)29. Já em fevereiro, Zhihong Shao et al. apresentaram o algoritmo de RL sem crítico **GRPO** no **DeepSeekMath** (arXiv:2402.03300, No. 375\)53. Em paralelo, Shuming Ma et al. mostraram a viabilidade de pesos ternários ![](images/image307.png) no **BitNet b1.58** (arXiv:2402.17764, No. 376\)51, enquanto a linha aberta de transformers densos foi liderada por **Llama 3.1 405B** (No. 377\)246 e **Qwen2.5** (No. 378\)247.

### **Dualidade de SSM, Gated DeltaNet, TTT e otimizadores de segunda geração**

No eixo dos modelos recorrentes de sequência, Tri Dao e Albert Gu provaram no **Mamba-2** (arXiv:2405.21060, No. 379\)32 uma dualidade estrutural rigorosa (**SSD**) entre SSMs seletivos com uma transição escalar ![](images/image308.png) e atenção linear semisseparável ![](images/image309.png), levando o treinamento de SSMs para blocos matriciais de Tensor Cores. Maximilian Beck e Sepp Hochreiter escalaram uma LSTM com portas exponenciais e memória matricial de covariância, **mLSTM**, no **xLSTM** (arXiv:2405.04517, No. 380\)183; Songlin Yang et al. paralelizaram o transformer linear com a regra delta por meio da representação de Householder WY por blocos (**DeltaNet**, No. 381248) e, em dezembro, em conjunto com Jan Kautz e Ali Hatamizadeh, combinaram a regra delta com o decaimento adaptativo do Mamba-2 no **Gated DeltaNet** (arXiv:2412.06464, No. 382\)157:  
![](images/image310.png)  
O mesmo ano viu o **RWKV-5/6 (Eagle & Finch)** matriz-recorrente de Bo Peng et al. (No. 383\)249, o híbrido Mamba–Transformer–MoE **Jamba** de Opher Lieber et al. (No. 384\)184, os fluxos residuais multivia **Hyper-Connections (HC)** de Defa Zhu et al. (arXiv:2409.19606, No. 385\)61 e as camadas **Test-Time Training (TTT-Linear / TTT-MLP)** de Yu Sun, Karan Dalal et al. (arXiv:2407.04620, No. 386\)44, que transformaram o próprio estado oculto em um perceptron de duas camadas treinado no contexto de teste. Em hardware e otimização numérica surgiram o **FlashAttention-3** assíncrono para chips Hopper H100 (740 TFLOPs/s em FP16, No. 387\)252, o pré-condicionador **SOAP** de Nikhil Vyas, Sham Kakade et al. (arXiv:2409.11321, executando o AdamW na autobase das matrizes do Shampoo, com uma redução de mais de 35% no tempo de treinamento com lotes grandes, No. 388\)168 e o momento matricial ortogonalizante **Muon** de Keller Jordan (No. 389\)65.

### **DiT multimodal, VAEs de vídeo, REPA e o diálogo full-duplex do Moshi**

Na geração de imagens e vídeo, Patrick Esser et al. no **Stable Diffusion 3** (arXiv:2403.03206, No. 390\)174 e a equipe da Black Forest Labs no **FLUX.1** (12B de parâmetros, No. 391\)174 estabeleceram a arquitetura de dois fluxos **MMDiT** com Rectified Flow. Modelos convolucionais de vídeo foram superados por 3D-DiTs espaço-temporais sobre 3D-VAEs causais (compressão 4×8×8): **CogVideoX** por Zhuoyi Yang et al. (No. 392\)255, **Mochi 1** (No. 393\)254, o **HunyuanVideo** de 13 bilhões de parâmetros por Weijie Kong et al. com codificação de prompt via MLLM e 3D-RoPE (arXiv:2412.03603, No. 394\)256 e o ultrarrápido **LTX-Video** da Lightricks com compressão Video-VAE de 1:192 (arXiv:2501.00103, No. 395\)258. Sihyun Yu et al. aceleraram a convergência de transformers de difusão em mais de **17,5×** ao alinhar patches latentes com características do DINOv2 (**REPA**, arXiv:2410.06940, FID 1,42 no ImageNet 256×256, No. 396\)36; Subham Sahoo et al. derivaram o limite contínuo da difusão de texto mascarado no **MDLM** (arXiv:2406.07524, No. 397\)222; Adrien Bardes et al. apresentaram o codificador de previsão de características de vídeo **V-JEPA** (arXiv:2404.08471, No. 398\)60; e Benjamin Warner et al. atualizaram os codificadores bidirecionais de texto e código para uma janela de 8.192 tokens no **ModernBERT** (arXiv:2412.13663, alternando atenção global e de janela deslizante em 1:2, RoPE, GeGLU, unpadding, No. 399\)186.  
Na interação por fala, Alexandre Défossez et al. do laboratório Kyutai lançaram o **Moshi** e o codec neural em streaming **Mimi** (arXiv:2410.00037, No. 400\)26, o primeiro LLM de fala full-duplex aberto com latência teórica de **160 ms** (200 ms na prática, contra a pausa média de ~230 ms na fala humana). O codec Mimi comprime uma forma de onda de 24 kHz a uma taxa de **12,5 Hz** (passo de 80 ms) em 8 codebooks RVQ de 2.048 entradas cada (**1,1 kbit/s**) com destilação da semântica do WavLM no primeiro codebook, enquanto uma hierarquia composta por um Temporal Transformer de 7B e um pequeno Depth Transformer prevê em paralelo o "monólogo interior" em texto (Inner Monologue) e dois fluxos de áudio sem dividir a conversa em turnos26. A pilha de 2024 foi complementada pelo codificador não autorregressivo **SenseVoice** (15× mais rápido que o Whisper-Large) e o sintetizador **CosyVoice** (FunAudioLLM, No. 401\)263, o **F5-TTS** em streaming (No. 402\)264, o **Fish-Speech** em duas cascatas (No. 403\)265, bem como por novos livros-texto fundamentais de Christopher e Hugh Bishop, *"Deep Learning: Foundations and Concepts"* (Springer, No. 404\)266, e de Sebastian Raschka, *"Build a Large Language Model (From Scratch)"* (Manning, No. 405\)267.
## **2025**

**Domínios:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **RL de raciocínio verificável, atenção esparsa, mHC e modelos Muon na escala de trilhões de parâmetros**

Em janeiro de 2025, a publicação do **DeepSeek-R1** (arXiv:2501.12948, publicado na revista *Nature* em setembro de 2025, n.º 406\)50 mostrou, no experimento **DeepSeek-R1-Zero**, que a escalagem pura de aprendizado por reforço **GRPO** sobre regras verificáveis, sem um estágio inicial de SFT, forma espontaneamente longas cadeias de autoverificação e reflexão, elevando a acurácia no AIME 2024 de 15,6% para 71,0%, enquanto o **DeepSeek-R1** completo em múltiplos estágios alcançou **79,8% Pass@1 no AIME 2024** e **97,3% no MATH-500**, com destilação bem-sucedida do raciocínio para modelos densos de 1,5B–70B269. Em fevereiro, Jingyang Yuan et al. apresentaram a **Native Sparse Attention (NSA)** (arXiv:2502.11089, Best Paper da ACL 2025, n.º 407\)50, dividindo a atenção em ramos comprimido, seletivo e de janela local, com aceleração na decodificação de até 11,6×76. Em dezembro veio o **DeepSeek-V3.2** (arXiv:2512.02556, n.º 408\)10, que incorporou à MLA o mecanismo **DeepSeek Sparse Attention (DSA)** com um indexador rápido (*lightning*) e seleção de tokens top\-![](images/image2.png) de complexidade ![](images/image311.png) (a variante de alto orçamento V3.2-Speciale obteve resultados em nível de ouro na IMO 2025 e na IOI 2025 segundo o relato dos autores)10, além do trabalho de Zhenda Xie, Shengding Hu et al. sobre **Manifold-Constrained Hyper-Connections (mHC)** (arXiv:2512.24880, n.º 409\)2, que projetou as matrizes de mistura de vias do fluxo residual sobre o politopo de Birkhoff das matrizes duplamente estocásticas com o algoritmo de Sinkhorn–Knopp (uma garantia de ![](images/image55.png) e apenas 6,7% de sobrecarga temporal com ![](images/image312.png))2.  
Em paralelo, a equipe da Moonshot AI demonstrou a escalabilidade do otimizador matricial **Muon** (arXiv:2502.16982, n.º 410\)65 e, em julho, treinou, em 15,5 trilhões de tokens sem um único pico de perda, o modelo emblemático agêntico na escala de trilhões de parâmetros **Kimi K2** (arXiv:2507.20534, 1.04T parâmetros totais / 32.6B ativos, 8 de 384 especialistas \+ 1 compartilhado, n.º 411\) usando a combinação **MuonClip** (iterações de Newton–Schulz \+ a restrição de logit máximo de atenção **QK-Clip**)66, complementado em outubro pela arquitetura híbrida **Kimi Linear** com decaimento delta por canal **KDA** (arXiv:2510.26692, aceleração de decodificação de até 6× em contexto de 1M, n.º 412\)278. A fronteira aberta foi expandida pela família de raciocínio controlável **Qwen3** (até 235B-A22B em 36T tokens, arXiv:2505.09388, n.º 413\)247, pelos modelos nativamente multimodais de fusão precoce **Llama 4 Scout** (109B-A17B, contexto de 10 milhões de tokens) e **Llama 4 Maverick** (400B-A17B, n.º 414\)280, pelo modelo agêntico **GLM-4.5** (355B-A32B, arXiv:2508.06471, n.º 415\)282 e pelo híbrido Mamba-2 \+ GQA \+ MoE em formato NVFP4 **NVIDIA Nemotron 3 Nano** (31.6B-A3.2B, contexto de 1M, arXiv:2512.20848, n.º 416\)13.

### **Profundidade recorrente, memória em tempo de inferência, LLMs de difusão e vídeo MoE**

Em fevereiro de 2025, Jonas Geiping, Tom Goldstein et al. escalaram o raciocínio latente ao longo da profundidade no modelo **Huginn-0125** (3.5B parâmetros, 800B tokens, arXiv:2502.05171, n.º 417\)3: um esquema em sanduíche ![](images/image313.png) executa repetidamente um núcleo de 4 camadas com inicialização aleatória ![](images/image314.png) e reinjeção da entrada ![](images/image315.png) até ![](images/image316.png) vezes (132 camadas efetivas), embora estudos de sondagem subsequentes (Lu et al., arXiv:2507.02199) tenham apontado para a ambiguidade de interpretar diretamente as iterações ocultas intermediárias como texto e para uma reserva mais modesta de memória factual (MMLU 31,4%) em comparação com modelos treinados em 4T tokens187. Em outubro, Rui-Jie Zhu et al. (ByteDance) treinaram, em 7.7T tokens, os modelos totalmente em laço com saída adaptativa **Ouro-1.4B e Ouro-2.6B** (arXiv:2510.25741, n.º 418\)77, onde o modelo de 2.6B com ![](images/image317.png) alcançou 90,8% no MATH-500 e igualou modelos densos de até 12B graças à composição de conhecimento em múltiplos passos, enquanto Boheng Wu et al. eliminaram a penalidade de latência sequencial dos laços com o escalonamento em pipeline **Cross-Loop Parallelism** no **Parallel Loop Transformer (PLT)** (arXiv:2510.24824, n.º 419\)33. Ao mesmo tempo, Ali Behrouz et al. criaram a memória neural de longo prazo **Titans**, atualizada em tempo de inferência por gradiente com momento (arXiv:2501.00663, n.º 420\)288, Tianyuan Zhang et al. escalaram o treinamento de pesos rápidos em blocos para 1M tokens no **LaCT** (arXiv:2505.23884, n.º 421\)289, Maximilian Beck e Sepp Hochreiter lançaram o **xLSTM 7B** (arXiv:2503.13427, n.º 422\)183, e Bo Peng et al. lançaram o **RWKV-7 "Goose"** com evolução dinâmica de estado de baixo posto (arXiv:2503.14456, n.º 423\)236.  
Na difusão discreta de texto surgiram o **LLaDA-8B** (e sua variante MoE 7B-A1B) de Shen Nie et al., treinado do zero com a perda ELBO ponderada ![](images/image318.png) (arXiv:2502.09992, n.º 424\)35, a família comercial **Mercury Coder** da Inception Labs com velocidade de geração paralela de **1.109 tokens/s** em uma H100 (arXiv:2506.17298, n.º 425\)58 e o **Dream 7B** de Jiacheng Ye et al. (arXiv:2508.15487, n.º 426\)294. Na geração de vídeo, a equipe da Alibaba disponibilizou em código aberto sob a licença Apache 2.0 os modelos **Wan 2.1** (arXiv:2503.20314, n.º 427\) e **Wan 2.2** (n.º 428\), a primeira arquitetura de difusão de vídeo com um **denoiser MoE temporal de dois especialistas** (27B parâmetros totais / 14B ativos, alternando entre um especialista de estrutura grosseira e um especialista de detalhes finos por um limiar de SNR sem aumento no custo por passo, além do modelo compacto **TI2V-5B** com compressão VAE 4×16×16 para uma única RTX 4090\)172. Também foram lançados o **HunyuanVideo 1.5** (8.3B parâmetros, 75 s de renderização em uma RTX 4090 em modo destilado por passos, arXiv:2511.18870, n.º 429\)297, o editor em contexto e gerador de 32 bilhões de parâmetros **FLUX.1 Kontext / FLUX.2** (Mistral-3 24B \+ VAE de 128 canais, n.º 430\)174, o codificador multilíngue **SigLIP 2** (arXiv:2502.14786, 85,0% zero-shot no ImageNet para ViT-g/16, n.º 431\)239, o modelo de mundo em vídeo com planejamento robótico **V-JEPA 2** (arXiv:2506.09985, n.º 432\)59 e o codificador visual de 7 bilhões de parâmetros **DINOv3** com o mecanismo **Gram Anchoring** para preservar mapas densos de segmentação durante treinamentos longos (arXiv:2508.10104, 55,9 mIoU no ADE20k, n.º 433\)301.  
Na pilha de áudio, a Alibaba apresentou os modelos omnimodais **Qwen2.5-Omni** (arXiv:2503.20215, n.º 434\) e **Qwen3-Omni** (arXiv:2509.17765, uma arquitetura **Thinker–Talker MoE** \+ um codificador **AuT** de 12,5 Hz treinado em 20 milhões de horas de áudio \+ o decodificador causal instantâneo Code2Wav, sem queda no MMLU textual, n.º 435\)303. Ao lado deles surgiram o **Step-Audio** de 130 bilhões de parâmetros (arXiv:2502.11946, n.º 436\)306, o modelo em streaming **LLaMA-Omni2** (arXiv:2505.02625, n.º 437\)308, o sintetizador com quantização FSQ **CosyVoice 3** (arXiv:2505.17589, n.º 438\)46, os modelos abertos locais **Kokoro-82M**, **Orpheus-3B** e **Chatterbox**311, o gerador de diálogos de 90 minutos sobre um ![](images/image319.png)\-VAE contínuo **Microsoft VibeVoice** (arXiv:2508.19205, n.º 439\)173, os LMs de áudio contínuo da Kyutai (arXiv:2509.06926, n.º 440\)315, o LLM de áudio **Mistral Voxtral** (arXiv:2507.13264, n.º 441\)316, os ultrarrápidos **NVIDIA Canary-1B-v2 e Parakeet-TDT-0.6B-v3** (arXiv:2509.14128, 3.332,7 RTFx, n.º 442\)229 e o **GigaAM-v3**317.

## **2026**

**Domínios:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **Modelos emblemáticos ultraesparsos, atenção ao longo da profundidade (AttnRes) e economia global de KV-cache**

Em novembro de 2026, as arquiteturas abertas (sistematizadas na *LLM Architecture Gallery* de Sebastian Raschka, com 132 modelos, e em sua monografia *"Build a Reasoning Model (From Scratch)"*, junho de 2026, n.º 445\)1 haviam migrado para a ativação ultraesparsa de pesos (3–6% por token) e a compressão híbrida de atenção. O modelo **DeepSeek V4 Pro** (lançamento 0813 em agosto de 2026, licença MIT) escalou o MoE para **1,6 trilhão de parâmetros com ~49B ativos por token (~3,06%)** e janela de 1M de tokens (treinado em >32T tokens com o otimizador Muon): a combinação de **Compressed Sparse Attention (CSA)** e **Heavily Compressed Attention (HCA)** reduziu o custo computacional em contexto de 1M para 27% dos FLOPs e a memória de KV-cache para 10% do nível do V3.2 (revisões publicadas e materiais de lançamento relatam 93–94% no LiveCodeBench, >90% no GPQA Diamond e 62,7 no DeepSWE)31.  
Após o modelo visual-agêntico **Kimi K2.5** (arXiv:2602.02276), a equipe da Moonshot AI lançou o método **Attention Residuals (AttnRes)** (arXiv:2603.15031), que substitui a acumulação uniforme do fluxo residual por atenção softmax em blocos aprendível ao longo do eixo da profundidade sobre as camadas anteriores, e em julho de 2026 disponibilizou em código aberto o então maior modelo emblemático de 2,8 trilhões de parâmetros **Kimi K3** (arXiv:2607.24653, 104B parâmetros ativos — 16 de 896 especialistas roteados \+ 2 compartilhados, janela de 1M, checkpoint MXFP4 nativo, n.º 443\)4. O Kimi K3 utiliza uma intercalação 3:1 de camadas lineares **KDA** (com um log-decaimento sigmoidal limitado inferiormente que cabe na faixa dinâmica BF16 em kernels matriciais densos de Tensor Core) e camadas globais **Gated MLA sem nenhuma codificação posicional (NoPE)**, bem como **Normalized LatentMoE** com uma camada RMSNorm antes da projeção ascendente4. A série de grandes MoEs com atenção esparsa foi complementada pelo **GLM-5** (arXiv:2602.15763, 744B-A40B, MLA \+ DSA \+ o RL agêntico assíncrono APRIL, 77,8% no SWE-bench Verified e 50,4 no AA Index v4.0)321, **Tencent Hy4** (770B-A49B, Gated MLA \+ DSA com um IndexCache intercamadas e hiperconexões de 4 vias iHC)1 e **Meta Muse Spark Open** (816B-A42B)1.  
No polo dos sistemas locais compactos, o **Google Gemma 4** (arXiv:2607.02770, Apache 2.0, tamanhos E2B, E4B, 12B Unified, 26B-A4B MoE e 31B Dense) introduziu três mecanismos arquiteturais de uma só vez: tabelas de embeddings por camada, **Per-Layer Embeddings (PLE)**, nos modelos menores; uma **projeção totalmente sem codificador (Encoder-Free)** de fragmentos brutos de áudio de 40 ms e *patches* de imagem diretamente para o decodificador no 12B Unified; e **reutilização de chaves como valores (![](images/image320.png))** juntamente com rotação parcial, ![](images/image67.png)**\-RoPE (![](images/image321.png))**, nas camadas de atenção global (razão local-para-global de 5:1), o que reduziu o cache KV global em **37,5%**73. Apesar das altas pontuações em benchmarks de matemática e ciências (89,2% no AIME 2026 e 84,3% no GPQA Diamond para o 31B em modo Thinking), o arquivo independente Artificial Analysis v5.0.1 observou que o modelo de 31B fica atrás dos grandes sistemas na escala de trilhões de parâmetros em cenários agênticos complexos de múltiplos passos324.

### **Híbridos 3:1 (Qwen 3.8, Nemotron 3/3.5), Mamba-3, FlashAttention-4 e modelos de difusão em laço**

A hibridização da memória matricial linear com atenção total esparsa consolidou-se no **Alibaba Qwen 3.8-27B** (agosto de 2026, Apache 2.0, uma arquitetura VLM densa de 64 camadas: 16 blocos de 3 camadas **Gated DeltaNet** e 1 camada **Gated Attention**, em paralelo com o modelo fechado/emblemático de 2.4T-A95B Qwen 3.8-Max)11. As 48 camadas Gated DeltaNet armazenam matrizes de estado fixas de 48 cabeças de valor ![](images/image322.png), ocupando constantes **72,0 MiB em BF16** (**144,0 MiB / 151,0 MB em FP32**) em qualquer comprimento de sequência, ao passo que as 16 camadas Gated Attention exigem quatro vezes menos memória de KV-cache do que um transformer uniforme de 64 camadas30. Na família **NVIDIA Nemotron 3 Super** (120B-A12B, arXiv:2604.12374), **Nemotron 3 Ultra** (550B-A55B, 108 camadas, arXiv:2606.15007) e **Nemotron 3.5 Super & Lightning** (arXiv:2610.38095), um híbrido Mamba-2 \+ GQA é combinado com **LatentMoE** (![](images/image323.png)) e um rascunhador MTP recursivo para decodificação especulativa em contextos de até 1M tokens27.  
Os próprios kernels centrais de SSM e atenção receberam uma atualização fundamental. Aakash Lahoti, Tri Dao, Albert Gu et al. apresentaram o **Mamba-3** (arXiv:2603.15569, ICLR 2026\)32: a mudança para uma **discretização exponencial-trapezoidal** com precisão de segunda ordem ![](images/image324.png) eliminou a necessidade de uma convolução 1D externa, **transições de estado com valores complexos** (equivalentes a uma rotação **RoPE** dependente da entrada) tornaram possível rastrear paridade (Parity) com 100% de acurácia, e a **formulação MIMO** de posto ![](images/image11.png) elevou a intensidade aritmética da decodificação em 4× sem aumento de latência, equiparando o estado ![](images/image325.png) ao ![](images/image326.png) anterior329. Ali Hatamizadeh, Yejin Choi e Jan Kautz separaram as portas de apagamento e escrita no **Gated DeltaNet-2** (arXiv:2605.22791)248, e o laboratório de Tri Dao lançou o **FlashAttention-4** (arXiv:2603.05451) para o escalonamento assimétrico dos aceleradores **NVIDIA Blackwell (B200/GB200)**: a emulação polinomial da exponencial em unidades FMA e o **salto condicional do reescalonamento de online-softmax** quando ![](images/image327.png) entregaram 1.600 TFLOPs/s (71% do pico), enquanto a escrita do kernel na **CuTe-DSL** em Python reduziu o tempo de compilação por um fator de 20–30 em comparação com templates C++223. Na interseção entre laços e difusão, Sanghyun Lee et al. criaram os **Looped Diffusion Language Models (LoopMDM)** (arXiv:2605.26106, NeurIPS 2026), colocando em laço as camadas iniciais-intermediárias de um LM de difusão mascarada com economia de até **3,34× em FLOPs de treinamento**188 (desenvolvidos ainda mais nos **Looped UDLMs**, arXiv:2610.3006656); também foram lançados um estudo sobre a saturação do codificador de 7B **LoopCoder-v2 (PLT-7B)** (arXiv:2606.18023)38, **Hyperloop Transformers** (arXiv:2604.21254)334, **LoopFold** (arXiv:2610.35556)194 e o modelo MoE aberto em laço **Inkling 2 Mini** (Thinking Machines Lab, 26.4B-A3.4B, 3 passagens pelas camadas intermediárias \+ AttnRes)197.

### **Síntese síncrona de áudio e vídeo LTX-2.5 e agentes de voz full-duplex com ferramentas**

Em vídeo generativo, a Lightricks publicou o **LTX-2** (arXiv:2601.03233, um DiT assimétrico de dois fluxos com um fluxo de vídeo de 14B com 3D-RoPE e um fluxo de áudio de 5B com 1D-RoPE, ligados por atenção cruzada bidirecional ao longo do tempo)335 e em agosto de 2026 lançou o **LTX-2.5** de 22 bilhões de parâmetros (codificador de texto Gemma 4 12B, geração de vídeo sincronizado em até 4K e até 20 s de duração juntamente com som estéreo de 24 kHz em uma única passagem, continuidade de cena multicorte e controle IC-LoRA)258, enquanto na geração de imagens o transformer desacoplado **DDT-XL/2** de Wang et al. (CVPR 2026, arXiv:2504.05741) reduziu o FID no ImageNet 256×256 para **1,26**219. Na fala full-duplex, a equipe da NVIDIA apresentou o **PersonaPlex 7B** (arXiv:2602.06053, um prompt híbrido de papel e amostra de voz fixado no contexto sobre a arquitetura Moshi \+ Mimi: naturalidade DMOS **3,90 ± 0,15** e similaridade de clonagem de voz SSIM **0,57**)68 e o **NemotronLabs VoiceChat** (arXiv:2609.21967, o primeiro modelo STS Full-Duplex aberto com Tool Calling nativo, transcrição RNN-T auxiliar, 100% de tratamento de interrupções e 93% de continuação da fala após interjeições do ouvinte)69. A pilha de voz em streaming foi completada pelo **Qwen3-TTS** (arXiv:2601.15621, um ramo causal de 12,5 Hz com um MTP de 16 codebooks e latência do primeiro pacote de cerca de **97–100 ms**) e **Qwen-Audio-3.0-TTS** (arXiv:2607.23938)54, **Qwen3.5-Omni** (arXiv:2604.15804, alinhamento ARIA)342, **Fish Audio S2-Pro** (arXiv:2603.08823, TTFA ~100 ms, RTF 0,195) e **Drama 3** (arXiv:2610.18010)158, **Kyutai Pocket TTS** (100M parâmetros, MIT), que roda 6× mais rápido que o tempo real em dois núcleos de CPU de laptop344, o modelo em streaming **Mistral Voxtral Realtime** (arXiv:2602.11298, 480 ms de latência)345, **GigaAM Multilingual** (arXiv:2607.10371, Interspeech 2026\)346 e o modelo de dois ramos **Nemotron 3.5 Transcribe** (TDT \+ diarizador Sortformer)348.

## **2027**

**Domínios:** Attention/LLM Loops/SSM Diffusion Video Optimization  
O programa de pesquisa de **2027**, consolidado até novembro de 2026 por meio de publicações aceitas nas conferências de inverno–primavera **WACV 2027**, **AAAI / IAAI 2027**, **WSDM 2027**, **DATE 2027** e pelo corpus aberto de revisão por pares de 37.028 submissões da **ICLR 2027** no OpenReview, concentra-se na unificação teórica dos paradigmas generativos e na eliminação de patologias sutis numérico-fásicas de redes híbridas e em laço15. No artigo aceito na WACV 2027 de Amandeep Kumar, Nithin Nair e Vishal Patel, *"Scale-wise VAR is Secretly Discrete Diffusion"* (n.º 444\)17, prova-se rigorosamente que os modelos visuais autorregressivos de predição da próxima escala (VAR) são funcionalmente equivalentes à difusão mascarada discreta por escala em um espaço latente multiescala. Os anais da WACV 2027 e da AAAI/IAAI 2027 também apresentam os transformers mascarados de vídeo para segmentação de longo prazo **LVMT** (Norouzi et al.)16, esquemas de fluxo em um passo (arXiv:2608.09579), os decodificadores de difusão **PixCell** (arXiv:2611.01141), vieses estruturais de atenção (arXiv:2611.04657) e arquiteturas industriais de recuperação autoritativa limitada (arXiv:2611.20398)19.  
Três mecanismos fundamentais de próxima geração foram identificados no corpus de revisão por pares da ICLR 2027. Primeiro, uma análise da compressão de KV-cache em blocos (*"Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression"*) mostrou que, em modelos da classe DeepSeek-V4, a acurácia de recuperação de fatos varia em até **40 pontos percentuais** dependendo da fase da posição do token em relação às fronteiras da janela de compressão, devido ao surgimento de cabeças especializadas em fase15. Segundo, um trabalho sobre a estabilidade numérica da passagem reversa da atenção (OpenReview:LJvGaCWmFh) estabeleceu que explosões tardias de gradiente no treinamento com **BF16 FlashAttention-3** são causadas pelo arredondamento em BF16 violando a lei exata de conservação da soma dos gradientes de uma linha softmax (erro mediano do gradiente de consulta de 219%), e propôs uma correção do kernel reverso que reduz o erro para **0,34% / 0,37%** (o nível de FP32) ao custo de apenas 4,7% por passo352. Terceiro, foram propostos: **Variable-Width ("Hourglass") Transformers** que se estreitam no meio, **Matryoshka Language Model Suites** aninhadas (economia de 36% no cômputo de treinamento para uma família de tamanhos) e o método **SafeBridge** para alinhar a segurança de modelos em laço em todas as profundidades de recursão, em resposta à descoberta de que reduzir pela metade o número de laços na inferência no Ouro e no Huginn preserva 89% de acurácia no GSM8K, mas destrói o vetor de recusa de formação tardia, aumentando a vulnerabilidade a solicitações prejudiciais em 5,3–9,9 vezes15.
## **Apêndice A. Tabelas-resumo de arquiteturas, benchmarks, estatísticas e repositórios**

### **Tabela A.1. Matriz cronológica completa de arquiteturas e mecanismos (1958–2027, passo de um ano)**

| Ano | Domínio / Tags | Arquitetura / algoritmo principal | Mecanismo matemático central | Marcos, autores e número na Bibliografia |
| :---- | :---- | :---- | :---- | :---- |
| **1958** | Fundamentos | Perceptron Mark I | Hiperplano ![](images/image328.png), correção de erro | Rosenblatt (No. 1), von Neumann (No. 2\) |
| **1959** | Codificador Fundamentos | Pandemonium; Damas com TD; Campos receptivos de V1 | Seleção paralela ![](images/image82.png); diferença temporal de avaliação de posição | Hubel & Wiesel (No. 3), Selfridge (No. 4), Samuel (No. 5\) |
| **1960** | Fundamentos Otimização | ADALINE / regra LMS; Gradiente conjugado | Regra delta ![](images/image329.png); EDOs adjuntas contínuas | Widrow & Hoff (No. 6), Kelley (No. 7\)7 |
| **1961** | Laços Memória | Die Lernmatrix; Equações mnemônicas | Memória heteroassociativa matricial ![](images/image89.png) | Steinbuch (No. 8\)91, Caianiello (No. 9\) |
| **1962** | Fundamentos Codificador | Teorema da convergência do perceptron; MADALINE | Limitante de erro ![](images/image330.png); células simples e complexas do córtex | Novikoff (No. 10\)93, Hubel & Wiesel (No. 14\) |
| **1963** | Fundamentos Otimização | Retrato generalizado (SVM linear) | Hiperplano de margem máxima ![](images/image331.png) | Vapnik & Lerner (No. 15\)98 |
| **1964** | Otimização Fundamentos | Método do momentum de Polyak; Funções potenciais | Heavy-ball ![](images/image332.png); truque do kernel; AD direta | Polyak (No. 18\)101, Aizerman et al. (No. 19), Wengert (No. 20\) |
| **1965** | Fundamentos | Primeiros MLPs profundos; Teorema de Cover | Seleção camada a camada de polinômios de Kolmogorov–Gabor; número de dicotomias ![](images/image333.png) | Ivakhnenko & Lapa (No. 21\)7, Cover (No. 22\) |
| **1966** | Otimização Fundamentos | Minimização do risco médio na aprendizagem | Aproximação estocástica ![](images/image121.png) | Tsypkin (No. 25\)106, Braverman (No. 26\) |
| **1967** | Fundamentos Otimização | SGD multicamada ponta a ponta; Sinkhorn–Knopp | Descida de gradiente em uma rede de 5 camadas; projeção de matrizes duplamente estocásticas | Amari (No. 28\)21, Sinkhorn & Knopp (No. 30\)61 |
| **1968** | Fundamentos Laços | GMDH; Redes Outstar; Teoria VC | Regularização por validação da profundidade; equações de plasticidade STM/LTM | Ivakhnenko (No. 31), Grossberg (No. 32), Vapnik (No. 33\) |
| **1969** | Fundamentos Codificador | Limites dos perceptrons; ReLU analógica | Inseparabilidade do XOR por uma única camada; retificador multicamada ![](images/image334.png) | Minsky & Papert (No. 34), Bryson & Ho (No. 35), Fukushima (No. 36\)85 |
| **1970** | Fundamentos Otimização | Diferenciação automática em modo reverso; BFGS | Regra da cadeia exata em um grafo ![](images/image335.png); quase-Newton | Linnainmaa (No. 37\)113, BFGS (No. 38\) |
| **1971** | Fundamentos Memória | Rede GMDH de 8 camadas; Teoria do arquicórtex | Rede polinomial profunda; memória associativa esparsa do hipocampo | Ivakhnenko (No. 40\)115, Marr (No. 41\) |
| **1972** | Laços Memória | Rede de Amari–Hopfield; Populações de Wilson–Cowan | Atratores recorrentes ![](images/image336.png); ciclos limite E–I | Amari (No. 42\)115, Kohonen (No. 43), Wilson & Cowan (No. 46\)120 |
| **1973** | Codificador Laços | Auto-organização do córtex V1; Redes shunting | Regra hebbiana competitiva com ![](images/image137.png)\-normalização dos pesos; contraste divisivo | von der Malsburg (No. 47\)123, Grossberg (No. 48\) |
| **1974** | Fundamentos Laços | Backprop para redes neurais; Modelo de spin do cérebro | Retroalimentação dinâmica de derivadas; distribuição de Ising com temperatura | Werbos (No. 50\)123, Little (No. 51\)127 |
| **1975** | Codificador Memória | Cognitron; CMAC; Vidro de spin SK | Inibição divisiva de camadas; codificação hash local; hamiltoniano SK | Fukushima (No. 52\)122, Albus (No. 53), SK (No. 54\) |
| **1976** | Otimização Laços | AD reversa impressa (BIT); Precursora da ART | Expansão de Taylor com trade-off de memória; dilema estabilidade–plasticidade | Linnainmaa (No. 56\)23, Grossberg (No. 57\) |
| **1977** | Laços Otimização | Brain-State-in-a-Box (BSB); Algoritmo EM | Atratores no hipercubo ![](images/image337.png); limitante inferior da verossimilhança de variáveis latentes | Anderson et al. (No. 59\)122, Dempster et al. (No. 62\) |
| **1978** | Memória Fundamentos | Capacidade de memória sináptica; Critério BIC | Escalonamento da capacidade de memória ![](images/image146.png) com o número de sinapses | Little & Shaw (No. 63\)127, Schwarz (No. 64\) |
| **1979** | Codificador | Neocognitron (publicação original) | Cascata de planos compartilhados de células ![](images/image74.png) (convolução) e células ![](images/image147.png) (pooling) | Fukushima (No. 67\)86 |
| **1980** | Codificador Otimização | Neocognitron (internacional); Limitante de Baur–Strassen | Invariância ao deslocamento por meio de uma cascata ![](images/image338.png); estimativa de complexidade de gradiente ![](images/image339.png) | Fukushima (No. 69\)129, Baur & Strassen (No. 71\) |
| **1981** | Memória Laços | Representações distribuídas; RL associativo | Ativação interativa de características; gradiente de busca por reforço | Hinton & Anderson (No. 72), Barto et al. (No. 74\) |
| **1982** | Laços Codificador | Rede de Hopfield; Mapas de Kohonen (SOM); Regra de Oja | Função de Lyapunov ![](images/image340.png); aprendizagem topográfica; PCA neural | Hopfield (No. 75), Werbos (No. 76), Kohonen (No. 77), Oja (No. 78\) |
| **1983** | Otimização Laços | Método acelerado de Nesterov; Recozimento simulado | Descida ótima ![](images/image161.png) em um ponto antecipado; RL Actor–Critic | Nesterov (No. 81\)143, Kirkpatrick (No. 82), Barto (No. 83\) |
| **1984** | Fundamentos Difusão | Aprendizagem PAC; Hopfield contínua; Amostrador de Gibbs | Aprendizagem polinomial ![](images/image341.png); relaxação MCMC em campos MRF | Valiant (No. 84\)147, Hopfield (No. 85), Geman (No. 86\) |
| **1985** | Fundamentos Difusão | Máquina de Boltzmann; Derivações independentes do Backprop | Gradiente da diferença das correlações de fase ![](images/image342.png) | Ackley, Hinton & Sejnowski (No. 88\)150, LeCun (No. 89\) |
| **1986** | Fundamentos Laços | MLP \+ Backpropagation; RBM (Harmonium); RNN de Jordan | Gradiente em cadeia das representações ocultas ![](images/image343.png); energia bipartida sem ciclos | Rumelhart, Hinton & Williams (No. 92), Smolensky (No. 94), Jordan (No. 95\) |
| **1987** | STT Laços | TDNN; Fast Weights; Pilha de autoencoders | Convolução 1D no tempo para fala; incremento plástico de pesos contextuais | Waibel (No. 97), Hinton & Plaut (No. 98), Ballard (No. 99), Pineda (No. 101\) |
| **1988** | Codificador Otimização | CNN 2D com backprop; Redes RBF; Aprendizagem TD(![](images/image180.png)) | Convolução bidimensional com aprendizagem orientada por erro; bootstrapping do resíduo de Bellman | Zhang (No. 102\)20, Broomhead (No. 103), Sutton (No. 104\) |
| **1989** | Codificador Fundamentos | Rede convolucional de LeCun (USPS); Teorema da aproximação | Backprop ponta a ponta através de kernels 2D com stride; densidade de MLPs em ![](images/image344.png); Q-learning | LeCun et al. (No. 107), Cybenko (No. 108), Hornik (No. 109), Watkins (No. 111\) |
| **1990** | Laços Otimização | Rede de Elman (Simple RNN); BPTT; Optimal Brain Damage | Contexto oculto ![](images/image345.png); poda pela diagonal da hessiana | Elman (No. 114), Werbos (No. 115), LeCun et al. (No. 116), Schmidhuber (No. 117\) |
| **1991** | MoE Laços Atenção | Mixture of Experts; Desvanecimento de gradiente; Fast Weights | Rede de roteamento ![](images/image346.png); análise de ![](images/image347.png); autoatenção linear | Jacobs et al. (No. 119), Hochreiter (No. 120), Schmidhuber (No. 121\)22 |
| **1992** | Otimização Laços | REINFORCE; Compressor neural de histórico; Média de Polyak | Gradiente de política ![](images/image348.png); destilação de RNN; média de trajetória de SGD | Williams (No. 124), Schmidhuber (No. 125), Polyak & Juditsky (No. 126\) |
| **1993** | Codificador Fundamentos | Redes siamesas; MDL variacional; Limitante de Barron | Torres métricas com pesos compartilhados; energia livre dos pesos; poda OBS | Bromley & LeCun (No. 129), Hinton & van Camp (No. 130), Barron (No. 131\) |
| **1994** | Laços MoE | Teorema da dependência de longo prazo; MoE hierárquica | Incompatibilidade entre armazenamento estável e gradiente em RNNs; operador ![](images/image349.png) em ![](images/image198.png) | Bengio et al. (No. 133), Jordan & Jacobs (No. 134), Pearlmutter (No. 135\) |
| **1995** | Fundamentos Difusão | Máquina de Helmholtz (Wake–Sleep); SVM de margem suave | Par gerador/rede de inferência ![](images/image350.png); maximização da informação mútua | Hinton et al. (No. 137), Cortes & Vapnik (No. 139), Bishop (No. 141\) |
| **1996** | Codificador Fundamentos | Codificação esparsa de V1; Limite gaussiano de largura infinita | Reconstrução ![](images/image137.png) com um dicionário supercompleto; convergência de ![](images/image202.png) para NNGP | Olshausen & Field (No. 142), Neal (No. 143), Goller & Küchler (No. 144\) |
| **1997** | Laços Memória | LSTM; RNN Bidirecional (BiRNN); Mínimos planos | Célula aditiva ![](images/image203.png) (CEC); ramos direto e reverso no tempo | Hochreiter & Schmidhuber (No. 146), Schuster & Paliwal (No. 147\) |
| **1998** | Codificador Otimização | LeNet-5; Gradiente natural de Amari | Cascata Conv–Pool–FC \+ rede transformadora de grafos; métrica de Fisher ![](images/image351.png) | LeCun et al. (No. 150), Amari (No. 152), Sutton & Barto (No. 153\) |
| **1999** | Laços Fundamentos | Porta de esquecimento da LSTM; Fatoração de matrizes não negativas NMF | Reinicialização multiplicativa ![](images/image352.png); características aditivas ![](images/image212.png) | Gers, Schmidhuber & Cummins (No. 155\)155, Lee & Seung (No. 156\) |
| **2000** | Laços Fundamentos | LSTM com peephole; Softplus; Aprendizagem de variedades (Isomap/LLE) | Acoplamento da célula ![](images/image214.png) com as portas; ativação suave ![](images/image353.png) | Gers et al. (No. 158, 159), Dugas et al. (No. 160), Tenenbaum (No. 161\) |
| **2001** | Laços Codificador | Echo State Networks (ESN); Campos aleatórios condicionais (CRF) | Reservatório evanescente ![](images/image354.png); normalização global de caminhos ![](images/image355.png) | Jaeger (No. 163), Lafferty et al. (No. 164), Hastie et al. (No. 165\) |
| **2002** | Difusão Fundamentos | Divergência contrastiva (CD\-![](images/image2.png)); Perceptron estruturado | Estimativa MCMC de um passo do gradiente da RBM a partir dos dados; biblioteca Torch | Hinton (No. 166), Collins (No. 168), Collobert et al. (No. 169\) |
| **2003** | Fundamentos Atenção/LLM | Modelo neural probabilístico de linguagem (NPLM) | Embeddings de palavras densos aprendíveis ![](images/image356.png); distorções elásticas para CNNs | Bengio et al. (No. 170), Simard et al. (No. 171), MacKay (No. 172\) |
| **2004** | Otimização Fundamentos | Primeira aceleração em GPU de redes neurais; teoria ![](images/image137.png) vs ![](images/image226.png) | Operações matriciais em shaders de GPU (20×); complexidade logarítmica ![](images/image137.png) | Oh & Jung (No. 173), Ng (No. 174), Welling et al. (No. 175\) |
| **2005** | Difusão STT Fundamentos | Score Matching; BiLSTM para fala; Redes neurais em grafos (GNN) | Estimação de ![](images/image357.png) sem a função de partição ![](images/image229.png); Softmax hierárquico | Hyvärinen (No. 176\)163, Graves (No. 177), Gori et al. (No. 179\) |
| **2006** | STT Fundamentos | CTC; Redes de crença profunda (DBN) e autoencoders | Somatório de alinhamentos com o símbolo branco ![](images/image235.png); pilha camada a camada de RBMs | Graves et al. (No. 181), Hinton et al. (No. 182, 183), Bishop (No. 185\) |
| **2007** | Fundamentos Otimização | Assintótica do SGD em big data; Pilha de autoencoders | Otimalidade do SGD de primeira ordem sob um limite de tempo de computação | Bengio et al. (No. 186), Bottou & Bousquet (No. 187), Mnih (No. 188\) |
| **2008** | Codificador Difusão | Autoencoders de remoção de ruído (DAE); CNN-NLP unificada | Reconstrução de ![](images/image241.png) limpo a partir de ![](images/image358.png) ruidoso; embeddings multitarefa; t-SNE | Vincent et al. (No. 190), Collobert & Weston (No. 191), t-SNE (No. 192\) |
| **2009** | Codificador Otimização | ImageNet; Aprendizagem profunda em CUDA; Curriculum Learning | Escalonamento para 14M de imagens e CUDA (70×); cronograma de dificuldade | Deng et al. (No. 193), Raina, Madhavan & Ng (No. 194), Bengio (No. 195\) |
| **2010** | Fundamentos Otimização | Inicialização Xavier; ReLU em redes profundas; RNNLM; NCE | Preservação de variância ![](images/image359.png); linearidade por partes ![](images/image152.png); Theano | Glorot & Bengio (No. 198), Nair & Hinton (No. 199), Mikolov (No. 200\) |
| **2011** | Otimização Difusão | AdaGrad; Denoising Score Matching (DSM); CD-DNN-HMM | Escalonamento por coordenada ![](images/image360.png); equivalência entre DAE e ![](images/image361.png) | Duchi et al. (No. 204), Vincent (No. 205\)166, Seide et al. (No. 208\) |
| **2012** | Codificador STT | AlexNet; RNN-Transducer (RNN-T); Dropout; RMSProp | CNN profunda em GPU com ReLU e Dropout; treliça conjunta Joiner ![](images/image253.png) para ASR online | Krizhevsky et al. (No. 210\)167, Graves (No. 211), Hinton (No. 212\) |
| **2013** | Codificador Difusão | Variational Autoencoder (VAE); Word2Vec; NiN; DQN | Limitante inferior ELBO \+ reparametrização ![](images/image362.png); Skip-Gram contrastivo | Kingma & Welling (No. 217), Mikolov (No. 219), Lin (No. 220), Mnih (No. 222\) |
| **2014** | Atenção Difusão | Seq2Seq \+ Atenção de Bahdanau; GRU; GAN; Otimizador Adam | Alinhamento suave de contexto ![](images/image363.png); minimax ![](images/image364.png); momentos adaptativos | Sutskever (No. 225), Bahdanau (No. 226), Cho (No. 227), GAN (No. 229), Adam (No. 230\) |
| **2015** | Fundamentos Difusão | ResNet \+ Inicialização Kaiming; BatchNorm; U-Net; Difusão | Atalho de identidade ![](images/image365.png); codificador-decodificador com skip; inversão de uma cadeia de Markov | He et al. (No. 237), Ioffe (No. 239), U-Net (No. 240), Sohl-Dickstein (No. 241\) |
| **2016** | TTS Laços Fundamentos | LayerNorm; Pre-LN ResNet; ACT; GELU; WaveNet | Normalização sobre características do token; porta aprendível de parada do laço; convoluções dilatadas | Ba (No. 249), He (No. 250), Graves (No. 251), GELU (No. 252), WaveNet (No. 253\) |
| **2017** | Atenção/LLM MoE TTS | Transformer Canônico; Sparse MoE; VQ-VAE; AdamW; PPO | ![](images/image366.png); roteamento Top\-![](images/image306.png); livro de códigos discreto; decaimento de peso desacoplado | Vaswani (No. 260), Shazeer (No. 261), VQ-VAE (No. 262), AdamW (No. 265), PPO (No. 266\) |
| **2018** | Codificador LLM Laços | BERT; GPT-1; Universal Transformer; Neural ODE; InfoNCE; Shampoo | MLM bidirecional vs AR causal; laço de transformer com ACT; profundidade contínua | Devlin (No. 274), Radford (No. 273), Dehghani (No. 275), Chen (No. 276), Shampoo (No. 282\) |
| **2019** | Atenção/LLM Laços TTS | GPT-2; RMSNorm; MQA; DEQ; FastSpeech; NCSN; ZeRO/Megatron | Normalização sem deslocamento; uma única cabeça KV; ponto fixo implícito ![](images/image178.png); regulador de comprimento | Radford (No. 285), RMSNorm (No. 286), MQA (No. 287), DEQ (No. 288), FastSpeech (No. 292\) |
| **2020** | LLM Difusão STT | GPT-3 e Leis de Escalonamento; SwiGLU; Linear Attn; DDPM/SDE; ViT; Conformer | FFN com porta; kernel ![](images/image367.png); perda de ruído ![](images/image368.png); patches 16×16; híbrido Conv+Attn | Brown (No. 300), SwiGLU (No. 301), DDPM (No. 303), ViT (No. 306), Conformer (No. 307\) |
| **2021** | LLM Laços/SSM TTS | RoPE; ALiBi; Switch MoE; LoRA; CLIP; S4; VITS; SoundStream; LDM | Rotação complexa ![](images/image369.png); adaptador ![](images/image370.png) de posto ![](images/image371.png); SSM NPLR; codec de áudio RVQ; difusão em um VAE | RoPE (No. 316), LoRA (No. 319), CLIP (No. 320), S4 (No. 324), SoundStream (No. 327), LDM (No. 331\) |
| **2022** | LLM Difusão STT | FlashAttention; Chinchilla; DiT; Flow Matching / Rectified Flow; Whisper | Tiling em SRAM com softmax online; ![](images/image372.png); transformer adaLN-Zero; EDOs retas ![](images/image373.png) | Dao (No. 332), Chinchilla (No. 334), Rectified Flow (No. 338), DiT (No. 341), Whisper (No. 342\) |
| **2023** | LLM Laços/SSM STS | GQA; vLLM; Mixtral 8x7B; Mamba (S6); RWKV/RetNet; SigLIP; VALL-E; TDT; DPO | KV agrupado; ![](images/image58.png) dependente da entrada; perda sigmoide; salto de quadros por duração | GQA (No. 347), Mamba (No. 356), SigLIP (No. 358), VALL-E (No. 362), TDT (No. 366), DPO (No. 353\) |
| **2024** | LLM MoE Laços STS | DeepSeek-V2/V3 (MLA, Aux-Free MoE, MTP); Mamba-2; xLSTM; GDN; MMDiT; Moshi | Cache KV de baixo posto da MLA; balanceamento baseado em viés ![](images/image374.png); regra delta ![](images/image20.png); Full-Duplex 160 ms (Mimi) | DeepSeek (No. 371, 372), Mamba-2 (No. 379), GDN (No. 382), HunyuanVideo (No. 394), Moshi (No. 400\) |
| **2025** | LLM Laços Difusão Vídeo | DeepSeek-R1 & V3.2 (DSA) & mHC; Kimi K2 (MuonClip) & KDA; Huginn/Ouro/PLT; LLaDA/Mercury; Wan 2.2 | GRPO verificável; projeção de Sinkhorn sobre o politopo de Birkhoff; laços latentes; dLLM; vídeo MoE | R1 (No. 406), V3.2 (No. 408), mHC (No. 409), K2 (No. 411), Huginn (No. 417), Ouro (No. 418), LLaDA (No. 424\) |
| **2026** | LLM Híbridos Vídeo STS | DeepSeek V4 Pro; Kimi K3 (AttnRes); Gemma 4; Qwen 3.8; Nemotron 3/3.5; Mamba-3; FA-4; LTX-2.5; PersonaPlex | CSA+HCA (10% KV); atenção ao longo da profundidade; ![](images/image320.png) \+ ![](images/image67.png)\-RoPE; híbrido GDN 3:1; SSM MIMO complexo; DiT áudio-vídeo | K3 (No. 443\)4, Gemma 4156, Qwen 3.830, Mamba-332, LTX-2.5297 |
| **2027** | LLM Difusão Otimização | Scale-wise VAR \= dLLM; Análise de fase do KV do DeepSeek-V4; Exact BF16 FA-bwd; Hourglass LM; SafeBridge | Isomorfismo entre VAR e difusão mascarada; lei de conservação do gradiente do softmax; segurança através de laços | Kumar et al. (WACV'27, No. 444\)17, OpenReview ICLR'2715 |

Duas mudanças sistêmicas determinantes nas arquiteturas abertas de linguagem de 2024–2026 situam-se no plano do gerenciamento de memória de GPU: a compressão radical do estado de contexto (por meio do cache MLA de baixo posto e da substituição de 75% das camadas de atenção pela memória matricial constante, independente do comprimento, do Gated DeltaNet ou do KDA) e a transição para uma ativação ultraesparsa de pesos, na qual, de uma capacidade total de conhecimento de 0,7–2,8 trilhões de parâmetros, apenas 3,1–10,0% da rede são ativados para cada token4.  
![](images/image375.png)  
A comparação dos volumes de memória apresentados explica a economia prática da inferência agêntica de longo contexto: em modelos uniformes de atenção completa, o crescimento linear do cache KV excede rapidamente o tamanho dos próprios pesos do modelo, forçando a distribuição da inferência por vários nós apenas para armazenar o histórico do diálogo196. Em contraste, a arquitetura híbrida 3:1 congela completamente o crescimento da memória em 75% das camadas da rede (mantendo-a igual a 72 MiB em BF16 independentemente de o comprimento do contexto ser de 32K ou 1M de tokens) e, em combinação com 3–5% de especialistas ativos, permite servir trajetórias em múltiplas etapas uma ordem de grandeza mais barato com qualidade igual30.
### **Tabela A.2. Especificações arquiteturais e benchmarks de LLMs e híbridos abertos de ponta (2024–2026)**

*Nota sobre atribuição (em 25.11.2026):* As métricas são fornecidas de acordo com os relatórios técnicos oficiais e model cards dos desenvolvedores; onde medições ou análises independentes estão disponíveis (Epoch AI, Artificial Analysis, resumos técnicos), a fonte é explicitamente indicada na célula31. Um travessão (—) significa que não existe publicação comparável da métrica na fonte primária.

| Modelo (Lançamento, Licença) | Pesos totais / ativos | Arquitetura de atenção / SSM e especialistas | Janela de contexto | MMLU-Pro (%) | GPQA Diamond (%) | AIME 24 / 25 / 26 (%) | LiveCodeBench (%) | SWE-bench Verified (%) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeepSeek-V3 / 0324** (dez. 2024, MIT)29 | 671B / 37B (5.5%) | 61 camadas: MLA \+ Aux-Loss-Free MoE (8/256 \+ 1 compartilhado) \+ MTP | 128K | 75.9 (81.2 no 0324\) | 59.1 (68.4 no 0324\) | 39.2 ('24; 59.4 no 0324\) | 46.9 (v6, 0324\) | 38.8 (Agentic, 0324\) |
| **DeepSeek-R1 / 0528** (jan./mai. 2025, MIT)268 | 671B / 37B (5.5%) | Base V3 \+ RL verificável multiestágio (GRPO) | 128K | 84.0 | 71.5 (81.0 no 0528\) | 79.8 ('24) / 70\.0$\rightarrow$87.5 ('25) | 63\.5$\rightarrow$73.3 (v6) | 49.2 |
| **Llama 4 Maverick** (abr. 2025, Llama 4\)280 | 400B / 17B (4.3%) | Camadas densas e MoE alternadas (1/128 \+ 1 compartilhado), fusão precoce | 1M (10M para Scout) | — | 67.0 (Epoch AI) | — | — | — |
| **Qwen3-235B-A22B** (mai./jul. 2025, Apache 2.0)247 | 235B / 22B (9.4%) | 94 camadas: GQA (64Q / 4KV) \+ MoE (8/128), modo Think/Non-Think | 128K–262K (1M DCA) | 77.3 (non-think) | 62.9 (non-think) | 85.7 ('24) / 81.5 ('25, think) | 70.7 (v5, think) | 34.4 (non-think) |
| **Kimi K2 Instruct** (jul. 2025, Mod. MIT)66 | 1.04T / 32.6B (3.1%) | 61 camadas: MLA (64 cabeças) \+ MoE (8/384 \+ 1 compartilhado), treinado com MuonClip | 128K | 81.1 | 75.1 | 69.6 ('24) / 49.5 ('25) | 53.7 (v6, non-think) | 65.8 (71.6 multi) |
| **GLM-4.5** (jul. 2025, MIT)282 | 355B / 32B (9.0%) | Deep MoE \+ GQA \+ MTP, híbrido Thinking / Non-Thinking | 128K | 84.6 | 79.1 | 91.0 (AIME'24) | 72.9 | 64.2 |
| **DeepSeek-V3.2** (dez. 2025, MIT)10 | 671B / 37B (5.5%) | MLA \+ **DeepSeek Sparse Attention (DSA)** \+ GRPO agêntico unificado | 128K | \~85.0 | 82.4 | 94.17 (AIME'26) | — | 70.2 (Multilingual) |
| **Nemotron 3 Nano** (dez. 2025, OpenMDW)184 | 31.6B / 3.2B (10.1%) | Híbrido Mamba-2 \+ GQA \+ MoE granular (6/128), NVFP4 | 1M (RULER 86.3) | 78.3 | 73.0 (75.0 ferramentas) | 89.1 ('25) / 99.2 (ferramentas) | 68.3 (v6) | 38.8 (OpenHands) |
| **GLM-5 / GLM-5.1** (fev./abr. 2026, MIT)321 | 744B / 40B (5.4%) | 80 camadas: MLA \+ **DSA** \+ 256 especialistas \+ Muon \+ RL assíncrono APRIL | 200K–1M | — | — | 95.4 / 95.3 (AIME'26) | — | 77.8 |
| **Qwen3.5-397B-A17B** (primavera de 2026, Apache 2.0)353 | 397B / 17B (4.3%) | Híbrido 3:1 (75% **Gated DeltaNet** \+ 25% GQA) \+ Sparse MoE | 256K | — | 88.4 (resumo) | 91.3 (AIME'26) | 83.6 (v6) | — |
| **Gemma 4 31B Dense** (abr./jul. 2026, Apache 2.0)324 | 30.7B / 30.7B (100%) | 60 camadas: 5:1 SWA/Global, ![](images/image320.png) **\+ ![](images/image67.png)\-RoPE** (37.5% de economia de KV), MTP | 256K | 85.2 | 84.3 (75.8 mín. Epoch) | 89.2 (AIME'26) | 80.0 (v6) | — |
| **Gemma 4 26B-A4B** (abr./jul. 2026, Apache 2.0)324 | 25.2B / 3.8B (15.1%) | 30 camadas: 5:1 SWA/Global (![](images/image320.png), ![](images/image67.png)\-RoPE) \+ MoE (8/128 \+ 1 compartilhado) | 256K | 82.6 | 82.3 | 88.3 (AIME'26) | 77.1 (v6) | — |
| **Nemotron 3 Ultra** (jun. 2026, OpenMDW)326 | 550B / 55B (10.0%) | 108 camadas: Mamba-2 \+ GQA (64Q/2KV) \+ **LatentMoE** (22/512) \+ 2 MTP | 1M | — | — (AA Index 56.4) | — | — | — |
| **Kimi K3** (jul. 2026, Kimi K3 Lic.)4 | 2.8T / 104B (3.7%) | Híbrido 3:1 (**KDA** \+ Gated MLA NoPE) \+ **AttnRes** \+ Stable LatentMoE (16/896) | 1M | — | — | — | — | 81.2 (FrontierSWE) |
| **DeepSeek V4 Pro** (ago. 2026, MIT)31 | 1.6T / \~49B (3.1%) | Híbrido **CSA \+ HCA** (27% dos FLOPs e 10% do KV em relação ao V3.2 em 1M) \+ Muon (\>32T tok.) | 1M | — | \>90.0 (análise de lançamento) | — | 93–94 (análise de lançamento) | 62.7 (DeepSWE) |
| **Qwen3.8-27B** (ago. 2026, Apache 2.0)30 | 27B / 27B (100%, VLM) | 64 camadas: **48 Gated DeltaNet** (48V/16QK) \+ **16 Gated Attn** (24Q/4KV) \+ MTP | 262K (1M YaRN) | — | — (AA v4.3.2: 33.7) | — | — | 42.2 (DeepSWE 1.1) |
| **Tencent Hy4** (ago. 2026, Aberta)1 | 770B / 49B (6.4%) | 78 camadas: Gated MLA \+ **DSA (IndexCache)** \+ **iHC** de 4 vias \+ MoE (8/256 \+ 1\) | — | — | — | — | — | — |
| **Nemotron 3.5 Super** (out. 2026, OpenMDW)327 | 120B / 12B (10.0%) | Híbrido Mamba-2 \+ GQA \+ LatentMoE (512 esp.) \+ drafter MTP recursivo | 1M | — | — | — | — | 86\.9$\rightarrow$92.1 (Pro V2 \+ RL) |

A dinâmica da densidade de inteligência entre as gerações de 2025 e 2026 fica especialmente clara ao comparar tarefas científicas e olímpicas difíceis (GPQA Diamond e AIME 2026\) com a eficiência paramétrica de modelos de profundidade recorrente10.  
![](images/image376.png)  
Os dados apresentados revelam uma regularidade importante: em tarefas de inferência dedutiva sequencial (AIME, MATH-500), o fator decisivo não é o número bruto de parâmetros únicos, mas a *profundidade efetiva de transformações não lineares sequenciais*, alcançada seja explicitamente por meio de um modo de raciocínio em contexto (o modo Thinking no Gemma 4 26B-A4B com 3.8B parâmetros ativos eleva o AIME 2026 para 88.3%, contra 20.8% do Gemma 3 27B sem raciocínio) ou implicitamente dentro do estado oculto por meio de ![](images/image317.png) passagens recorrentes sobre uma pilha compartilhada de camadas no Ouro-2.6B286.

### **Tabela A.3. Modelos de linguagem de profundidade recorrente (em laço) e de difusão (2025–2026)**

| Modelo / Arquitetura | Paradigma e topologia de profundidade | Parâmetros únicos / Tokens de treinamento | Principais métricas experimentais e acelerações |
| :---- | :---- | :---- | :---- |
| **Huginn-0125** (arXiv:2502.05171)3 | Laço sanduíche ![](images/image313.png) com injeção por concatenação da entrada ![](images/image315.png) e ![](images/image314.png), ![](images/image316.png) (![](images/image377.png)) | 3.5B / 800B tokens (4,096 MI250X) | À medida que o número de laços cresce ![](images/image378.png): ARC-Easy 49.07%![](images/image275.png)69.91%, HellaSwag 43.46%![](images/image275.png)65.21%, GSM8K CoT ![](images/image275.png)42.08%; compartilhamento de KV zero-shot entre 4 slots sem perda no MT-Bench (5.86)284 |
| **Ouro-1.4B & Ouro-2.6B** (arXiv:2510.25741)286 | Laço de pilha completa (![](images/image317.png)) com uma porta de saída antecipada aprendível (ACT gate) | 1.4B e 2.6B / 7.7T tokens | **Ouro-1.4B**: MMLU 67.3%, GSM8K 78.9%, MATH-500 82.4%; **Ouro-2.6B**: MMLU 74.6%, MMLU-Pro 55.7%, BBH 80.5%, MATH-500 **90.8%** (comparável a modelos densos de até 12B)286 |
| **PLT & LoopCoder-v2 7B** (arXiv:2510.24824, 2606.18023)33 | Pipeline de Cross-Loop Parallelism (CLP) \+ KV compartilhado do primeiro laço \+ Gated SWA (![](images/image379.png)) | 1.7B ativos / 7B densos (18T tokens de código e texto) | Elimina a penalidade de latência sequencial (+96%![](images/image275.png)\~4% de sobrecarga em ![](images/image380.png)); \+5.0 pp de acurácia com 2 laços, saturação diagnosticada em ![](images/image381.png) devido ao deslocamento de fase do CLP33 |
| **Inkling 2 Mini** (Thinking Machines, nov. 2026\)197 | Sanduíche de ![](images/image382.png) aplicações de 24 camadas \+ AttnRes \+ MoE (8/128) | 26.4B totais / 3.4B únicos ativos (5.4B ativações) | Contexto de 1,048,576 tokens, Apache 2.0, 5 SWA locais (1024) \+ 1 GQA global por bloco, cache KV de 192 KiB/token197 |
| **LLaDA-8B / LLaDA-MoE** (arXiv:2502.09992)35 | Transformador de difusão mascarada bidirecional (MDM, ELBO ponderado por ![](images/image318.png)) | 8B denso; 7B-A1B MoE | Paridade com LLaMA-3 8B com FLOPs iguais; Instruct (desmascaramento em bloco): GSM8K **78.6%**, MATH **42.2%**, CMMLU 69.9%; supera a maldição da reversão57 |
| **Dream 7B** (arXiv:2508.15487)57 | LLM de difusão discreta inicializado a partir de pesos autorregressivos | 7B denso | MATH **51.2%**, HumanEval **54.3%**, forte planejamento e preenchimento bidirecional57 |
| **Mercury Coder Mini / Small** (arXiv:2506.17298)58 | LLM comercial de difusão para código com geração paralela de tokens | Escala fechada (trilhões de tokens) | Vazão em NVIDIA H100 padrão: **1,109 tok/s** (Mini) e **737 tok/s** (Small), segundo medição da Artificial Analysis (até 10× mais rápido que modelos AR)58 |
| **LoopMDM & Looped UDLM** (arXiv:2605.26106, 2610.30066)56 | Laço seletivo sobre camadas iniciais-intermediárias dentro de um denoiser de difusão discreta | 125M–170M (NeurIPS 2026\) | Atinge o mesmo NLL de validação com **3.34× menos FLOPs de treinamento** no FineWeb-Edu; \+8.5 pp no GSM8K; saída adaptativa economiza até 34.8% dos laços56 |

### **Tabela A.4. Codificadores visuais e modelos generativos para imagens e vídeo (2012–2026)**

| Modelo (Ano) | Tipo e mecanismo principal | Escala / Compressão latente | Métricas verificadas de qualidade e velocidade |
| :---- | :---- | :---- | :---- |
| **AlexNet** (2012) ![](images/image275.png) **ResNet-152** (2015) ![](images/image275.png) **ViT-H/14** (2020)167 | Evolução de CNNs 2D (ReLU+Dropout) para redes residuais e transformadores de patches | 60M ![](images/image275.png) 60M ![](images/image275.png) 632M | Acurácia Top-1 no ImageNet-1K: **63.3%** (AlexNet) ![](images/image275.png) **78.3%** (ResNet-152, ensemble 3.57% de erro Top-5) ![](images/image275.png) **88.55%** (ViT-H/14 JFT)177 |
| **SigLIP 2** (fev. 2025, arXiv:2502.14786)300 | ViT multilíngue (109 idiomas): perda Sigmoid \+ decodificador LocCa \+ SILC/TIPS \+ NaFlex | 86M (B), 303M (L), 400M (So400m), 1B (g) | ImageNet-1K zero-shot Top-1: **84.3%** (So400m/16 @ 512px) e **85.0%** (ViT-g/16 @ 384px); COCO T2I R@1: 53.2% para B/16300 |
| **V-JEPA 2** (jun. 2025, arXiv:2506.09985)59 | Predição autossupervisionada de características de vídeo sem pixels e texto \+ V-JEPA 2-AC | Treinado no VideoMix22M (até 64 quadros de 384×384) | Something-Something v2: **77.3%** Top-1; PerceptionTest: **84.0%**; Epic-Kitchens-100 antecipação de ações: **39.7 R@5** (+44% rel.)59 |
| **DINOv3** (ago. 2025, arXiv:2508.10104)301 | Autodestilação em 1.7B imagens \+ **Gram Anchoring** de mapas densos de patches | De 21.6M (ViT-S/16) a **7B** (ViT-7B/16) | Sondagem linear de características congeladas: ImageNet-1K **88.0%**, segmentação ADE20k **55.9 mIoU** (contra 49.5 do DINOv2-g/14)301 |
| **ADM** ![](images/image275.png) **LDM-4** ![](images/image275.png) **DiT-XL/2** ![](images/image275.png) **SiT-XL/2 \+ REPA** ![](images/image275.png) **DDT-XL/2**36 | Evolução da geração no ImageNet 256×256: pixel U-Net ![](images/image275.png) VAE U-Net ![](images/image275.png) DiT ![](images/image275.png) alinhamento com DINOv2 ![](images/image275.png) DiT desacoplado | 554M / 400M / 675M / 675M / 675M | FID-50K no ImageNet 256×256 (com CFG, menor é melhor): **4.59** (ADM) ![](images/image275.png) **3.60** (LDM-4) ![](images/image275.png) **2.27** (DiT-XL/2) ![](images/image275.png) **2.06** (SiT-XL/2) ![](images/image275.png) **1.42** (+REPA, convergência 17.5× mais rápida) ![](images/image275.png) **1.26** (DDT-XL/2, 2025–2026)36 |
| **FLUX.1** (2024) ![](images/image275.png) **FLUX.2** (nov. 2025, BFL)174 | Latent Rectified Flow \+ MMDiT; na 2ª versão o VLM Mistral-3 24B \+ VAE de 128 canais | 12B (FLUX.1) ![](images/image275.png) 32B (FLUX.2 \[dev\]) | Geração unificada e edição de múltiplas imagens até 4 MP com número controlável de passos e tipografia precisa299 |
| **HunyuanVideo** (dez. 2024\) & **1.5** (nov. 2025\)257 | DiT Dual-to-Single Stream \+ codificador de texto MLLM \+ Causal 3D-VAE \+ 3D-RoPE | 13B (v1.0, compressão 4×8×8) / **8.3B** (v1.5) | v1.0: 66.5% de qualidade de movimento em teste cego (60–80 GB VRAM); v1.5: renderização em **~75 s em uma única RTX 4090** (destilado em passos)297 |
| **Wan 2.1** (fev. 2025\) & **Wan 2.2** (jul. 2025, Apache 2.0)172 | Flow-Matching DiT; na 2.2, um **MoE temporal de 2 especialistas por SNR** e um VAE comprimido | **27B-A14B MoE** (4×8×8) e **TI2V-5B** (4×16×16) | Líder entre modelos abertos em estética (85.3 no Wan-Bench 2.0) e VBVR (0.371 contra 0.273 do CogVideoX-1.5); o modelo 5B renderiza 720p@24fps em uma única RTX 4090172 |
| **LTX-Video** ![](images/image275.png) **LTX-2** ![](images/image275.png) **LTX-2.5** (ago. 2026, Lightricks)259 | Video-VAE ultracomprimido (1:192) ![](images/image275.png) **DiT áudio-vídeo assimétrico de dois fluxos** com atenção cruzada 1D/3D-RoPE | 2B/13B ![](images/image275.png) 19B (14B V \+ 5B A) ![](images/image275.png) **22B** (+Gemma 4 12B) | Geração síncrona de vídeo até 4K (até 20 s no modo Fast) e som estéreo a 24 kHz (diálogo, foley, sincronização labial) em uma única passagem; roda a partir de 12–24 GB de VRAM em FP8297 |

Até 2026, nos domínios visual e de fala simultaneamente, os modelos generativos aproximaram-se de dois limites físicos fundamentais: o limite de precisão de reconstrução do próprio autoencoder latente (rFID \= 1.20 para o SD-VAE padrão no ImageNet 256×256) e a duração média de uma pausa natural entre turnos na conversa humana ao vivo (230 ms segundo medições translinguísticas)70.  
![](images/image383.png)  
O fato de os denoisers terem atingido um limiar de FID de 1.26 contra os 1.20 do próprio SD-VAE explica por que o foco da pesquisa na segunda metade de 2025–2026 deslocou-se de modificar o próprio transformador de difusão para redesenhar os espaços latentes dos autoencoders, desde o ajuste ponta a ponta do VAE com REPA-E até o espaço de 128 canais do **FLUX.2-VAE** e o espaço de vídeo altamente comprimido do **Wan2.2-VAE**36. Por sua vez, na pilha de fala, a transição para a taxa de quadros ultrabaixa de **12.5 Hz** (um passo de 80 ms no Mimi, Qwen3-Omni e Qwen3-TTS) tornou possível encaixar a geração do primeiro pacote de áudio em um ou dois passos do decodificador autorregressivo, tornando a comunicação de voz ao vivo com interrupções indistinguível em tempo de uma conversa entre pessoas48.

### **Tabela A.5. Características resumidas e métricas da pilha de fala: STT (ASR), TTS e Full-Duplex STS (2020–2026)**

| Sistema (Desenvolvedor, Ano) | Classe e arquitetura | Taxa de tokens / Codec | Métricas verificadas de acurácia, velocidade e latência |
| :---- | :---- | :---- | :---- |
| **Conformer** (Google, 2020\)203 | STT híbrido Macaron FFN \+ MHSA \+ DepthwiseConv \+ RNN-T | 25 Hz (subamostragem 4×) | WER no LibriSpeech test-clean / test-other: **2.1% / 4.3%** (sem LM), **1.9% / 3.9%** (com LM); versão 10M: 2.7% / 6.3%203 |
| **Whisper Large-v3** (OpenAI, 2022–2023)229 | STT Encoder-Decoder Transformer de 1.55B (32+32 camadas, mel de 128 bins) | Codificador de 50 Hz (janela de 30 s) | LibriSpeech test-clean **1.86–2.01% WER**, test-other **4.2–5.0% WER**; média FLEURS em 99 idiomas ~10.6% WER; velocidade ~145.5 RTFx229 |
| **SenseVoice-Small** (Alibaba, 2024\)263 | STT codificador ASR não autorregressivo \+ emoções (SER) \+ eventos | NAR ponta a ponta | Mais de **15× mais rápido** que o Whisper-Large e **5× mais rápido** que o Whisper-Small, com reconhecimento de emoções e eventos sonoros263 |
| **Parakeet-TDT-0.6B-v3 & Canary-1B-v2** (NVIDIA, set. 2025\)193 | STT FastConformer (stride 8×) \+ **TDT** (pulando 0–4 quadros) / AED | **12.5 Hz** (quadro de 80 ms) | **Parakeet-TDT-0.6B-v3**: 6.32% WER médio a uma velocidade de **3,332.7 RTFx** (54× mais rápido que LLM-ASR); **Canary-1B-v2**: 25 idiomas, 7.15% WER em EN, 749 RTFx229 |
| **Voxtral / Voxtral Realtime** (Mistral, 2025–2026)316 | STT LLM de áudio nativo (3B/24B, contexto de 32K \= 40 min \+ chamada de funções) | Codificação em streaming | Apache 2.0; **Voxtral Realtime** a **480 ms** de latência é comparável ao Whisper offline, e a 960 ms supera as linhas de base316 |
| **GigaAM-v3 & Multilingual** (Sber, 2025–2026)317 | STT Conformer SSL (estilo HuBERT em 2M h com balanceamento de grafos) | 25 Hz (passo de 40 ms) | Supera o Whisper Large-v3 e o Omnilingual-1B em corpora sub-representados da Ásia Central e telefônicos espontâneos317 |
| **Nemotron 3.5 Transcribe** (NVIDIA, out. 2026\)348 | STT codificador especialista paralelo (0.6B TDT \+ Sortformer congelado) \+ LLM | Blocos de 30 s (375 quadros, 12.5 Hz) | Transcrição literal e formatada simultânea, carimbos de tempo por palavra e diarização de locutores ponta a ponta ao longo de 65K tokens (BF16/FP8/NVFP4)348 |
| **CosyVoice 3** (Alibaba, mai. 2025\)46 | TTS AR-LLM de tokens de fala \+ gerador Flow-Matching \+ RL DiffRO | **FSQ** de fluxo único de **25 Hz** (MinMo) | Líder no benchmark de referência CV3-Eval "in-the-wild", bi\-streaming bidirecional e clonagem de voz translinguística46 |
| **Qwen3-TTS** (Alibaba, jan. 2026\)341 | TTS LLM de trilha dupla (0.6B/1.7B, 5M h) \+ **MTP** de 16 codebooks | **12.5 Hz** (16 RVQ) ou **25 Hz** (DiT) | Primeiro pacote de áudio em **~97–100 ms** no caminho causal de 12.5 Hz; redução de erro de 66% para ZH$\rightarrow$KO em relação ao CosyVoice 3 (4.82 contra 14.4 WER); \>10 min de fala estável63 |
| **Kyutai Pocket TTS** (jan. 2026, MIT)315 | TTS LM de áudio contínuo com ruído latente (100M parâmetros) | Saída a 24 kHz sem GPU | Roda **~6× mais rápido que o tempo real em 2 núcleos de CPU** (MacBook Air M4), latência do primeiro bloco ~200 ms, clonagem de voz, 6 idiomas344 |
| **Fish Audio S2-Pro** (mar. 2026\)158 | TTS Dual-AR sequencial (Fast AR sobre codebooks) \+ GRPO \+ SGLang | RVQ de 10 codebooks (base DAC) | 80+ idiomas, **TTFA ~100 ms**, **RTF 0.195** em uma H200 (\>3000 tok/s), 81.88% de vitórias no EmergentTTS-Eval (91.61% em paralinguística)55 |
| **Moshi \+ Mimi** (Kyutai, out. 2024\)26 | STS Full-duplex RQ-Transformer (7B Helium \+ Depth Tr.) \+ Inner Monologue | **Mimi: 12.5 Hz**, 8 RVQ, **1.1 kbit/s** | Primeiro STS Full-Duplex aberto: latência **160 ms** teór. / **200 ms** prát.; WER de TTS em streaming 4.7%, WER de ASR 5.7%26 |
| **Qwen3-Omni & 3.5-Omni** (Alibaba, 2025–2026)303 | STS omnimodal **Thinker–Talker MoE** \+ codificador **AuT** \+ Code2Wav causal | **12.5 Hz** RVQ \+ MTP (ARIA no 3.5) | Latência de diálogo por áudio **234 ms** (547 ms áudio+vídeo), SOTA aberto em 32 de 36 benchmarks de áudio sem queda no MMLU em texto (81.69%)304 |
| **NVIDIA PersonaPlex 7B** (jan. 2026\)68 | STS Full-Duplex (base Moshi \+ Mimi) com um prompt híbrido fixado (texto+voz) | **12.5 Hz** Mimi (janela de 2,048 quadros) | Naturalidade DMOS no Full-Duplex-Bench **3.90 ± 0.15** (contra 3.72 do Gemini e 3.11 do Moshi), similaridade de voz clonada SSIM **0.57**68 |
| **NemotronLabs VoiceChat** (NVIDIA, set. 2026\)69 | STS decodificador Full-Duplex \+ codificador em streaming \+ ramo auxiliar RNN-T \+ **Tool Calling** | Saída paralela em streaming | Full-Duplex-Bench 1.0: **100% de tratamento de interrupções**, qualidade de resposta 4.33/5; FDB 1.5: **93% de retorno à fala** após interjeições; FDB 3.0: **82.5% de F1 na seleção de ferramentas**69 |
### **Tabela A.6. Registro dos principais repositórios abertos de arquiteturas de redes neurais e kernels (Ecossistema Open-Source)**

| Domínio | Repositório (GitHub / Organização) | Licença | Mecanismos implementados e valor de engenharia |
| :---- | :---- | :---- | :---- |
| **Catálogo de arquiteturas de LLM** | rasbt/llm-architecture-gallery197 | Apache-2.0 | Metadados models.yml, diagramas e uma calculadora de memória para 132 arquiteturas modernas de LLM (atualizado em novembro de 2026\) |
| **Kernels de atenção (Hopper / Blackwell)** | Dao-AILab/flash-attention223 | BSD-3 | FlashAttention-1/2/3 e **FlashAttention-4** em Python CuTe-DSL (softmax online condicional, pipelines assíncronos no B200) |
| **Atenção latente e esparsa \+ MoE** | deepseek-ai/DeepSeek-V3, DeepSeek-V3.2-Exp, FlashMLA, DeepEP, DeepGEMM50 | MIT | Implementações de referência de MLA, DeepSeek Sparse Attention (DSA), FP8 GEMM e roteamento de especialistas entre servidores |
| **Hiperconexões na variedade de Birkhoff** | tokenbender/mHC-manifold-constrained-hyper-connections384 | MIT | Implementação de pesquisa do **mHC** da DeepSeek (arXiv:2512.24880) com projeção de Sinkhorn–Knopp |
| **Atenção linear e redes delta** | fla-org/flash-linear-attention9 | MIT | Kernels Triton / TileLang de alta velocidade para **Gated DeltaNet**, **GDN-2**, **Kimi Delta Attention (KDA)**, GLA, RetNet, RWKV-7 e **AttnRes** |
| **Modelos de espaço de estados (SSM)** | state-spaces/mamba (s4)207 | Apache-2.0 | Scanners CUDA oficiais e blocos para **S4**, **S4D**, **Mamba-1**, **Mamba-2 (SSD)** e **Mamba-3 (MIMO \+ Complex RoPE)** |
| **Matrix LSTM e RNNs dinâmicas** | NX-AI/xlstm, mlstm\_kernels; BlinkDL/RWKV-LM175 | Apache-2.0 | Kernels Triton/CUDA para **mLSTM / xLSTM 7B** e a evolução dinâmica de estado do **RWKV-5/6/7 ("Goose")** |
| **Profundidade recorrente e LMs em laço** | seal-rg/recurrent-pretraining (Huginn); rkstgr/LoopLM (Ouro)42 | Apache-2.0 | Pré-treinamento de profundidade recorrente do **Huginn-0125** e saída adaptativa nos modelos em laço **Ouro** |
| **Treinamento de pesos rápidos na inferência** | a1600012888/LaCT; nikhilvyas/SOAP192 | MIT | Treinamento em tempo de teste com grandes blocos **LaCT** em PyTorch puro e o pré-condicionador de segunda ordem **SOAP** |
| **LLMs de difusão e codificadores modernos** | ML-GSAI/LLaDA; AnswerDotAI/ModernBERT; google-research/big\_vision186 | MIT / Apache-2.0 | Difusão de texto mascarado **LLaDA-8B / MoE**, o codificador de contexto longo **ModernBERT** e **SigLIP 2** |
| **Geração DiT de imagem e áudio-vídeo** | CompVis/latent-diffusion, black-forest-labs/flux, Wan-Video/Wan2.2, Tencent-Hunyuan/HunyuanVideo-1.5, Lightricks/LTX-2296 | Apache-2.0 / Comercial | Toda a pilha desde o primeiro LDM até o gerador de vídeo MoE **Wan 2.2** e o modelo síncrono de áudio e vídeo **LTX-2 / LTX-2.5** |
| **Pilha de fala e full-duplex** | kyutai-labs/moshi, kyutai-labs/pocket-tts, NVIDIA/personaplex, NVIDIA/NeMo, QwenLM/Qwen3-Omni, QwenLM/Qwen3-TTS, FunAudioLLM/CosyVoice, fishaudio/fish-speech, salute-developers/GigaAM26 | MIT / Apache-2.0 | O codec **Mimi**, os modelos full-duplex **Moshi** e **PersonaPlex**, os decodificadores **FastConformer / TDT**, o modelo omni **Qwen3-Omni** e a síntese em CPU **Pocket TTS** |
## **Apêndice B. Listagens de programas de referência de todos os mecanismos principais**

Abaixo estão doze módulos Python (torch) autocontidos que implementam os mecanismos matemáticos centrais de todos os dez domínios abordados nos capítulos de 1958–2027.

### **Listagem B.1. Perceptron (1958) e o motor de diferenciação automática em modo reverso (1970–1986)**

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RosenblattPerceptron:
    """1958–1962: Rosenblatt's linear perceptron with Novikoff's convergence bound (R/gamma)^2."""
    def __init__(self, dim: int, lr: float = 1.0):
        self.w = torch.zeros(dim)
        self.b = torch.zeros(1)
        self.lr = lr

    def fit_step(self, x: torch.Tensor, y: float) -> bool:
        margin = y * (torch.dot(self.w, x) + self.b)
        if margin <= 0.0:
            self.w = self.w + self.lr * y * x
            self.b = self.b + self.lr * y
            return True
        return False

class ScalarNode:
    """1970, 1976, 1986: Reverse-mode automatic differentiation (Linnainmaa / Rumelhart et al.)."""
    def __init__(self, val: float, parents: tuple = ()):
        self.val = float(val)
        self.grad = 0.0
        self._parents = parents

    def __add__(self, other: "ScalarNode") -> "ScalarNode":
        return ScalarNode(self.val + other.val, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other: "ScalarNode") -> "ScalarNode":
        return ScalarNode(self.val * other.val, ((self, other.val), (other, self.val)))

    def tanh(self) -> "ScalarNode":
        t = math.tanh(self.val)
        return ScalarNode(t, ((self, 1.0 - t * t),))

    def backward(self) -> None:
        topo, visited = [], set()

        def build(node: "ScalarNode") -> None:
            if node not in visited:
                visited.add(node)
                for parent, _ in node._parents:
                    build(parent)
                topo.append(node)

        build(self)
        self.grad = 1.0
        for node in reversed(topo):
            for parent, local_deriv in node._parents:
                parent.grad += node.grad * local_deriv
```

### **Listagem B.2. Blocos básicos do Transformer++: RMSNorm (2019), SwiGLU (2020) e o bloco Conformer (2020)**

```python
class RMSNorm(nn.Module):
    """2019: Root Mean Square Layer Normalization without mean centering (Zhang & Sennrich)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight

class SwiGLUFFN(nn.Module):
    """2020: The gated fully connected subnetwork SwiGLU (Shazeer)."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class ConformerConvModule(nn.Module):
    """2020: Convolution module of Conformer / FastConformer (Pointwise GLU -> Depthwise Conv1d -> SiLU)."""
    def __init__(self, d_model: int, kernel_size: int = 15):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.pw_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size,
                            padding=kernel_size // 2, groups=d_model)
        self.gn = nn.GroupNorm(1, d_model)
        self.pw_out = nn.Conv1d(d_model, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        a, b = self.pw_in(h).chunk(2, dim=1)
        h = a * torch.sigmoid(b)
        h = self.pw_out(F.silu(self.gn(self.dw(h)))).transpose(1, 2)
        return x + h
```

### **Listagem B.3. Evolução da memória com portas: LSTM com porta de esquecimento (1997–2000) versus mLSTM no xLSTM (2024–2025)**

```python
class ForgetGateLSTMCell(nn.Module):
    """1997–2000: Classic LSTM cell with the constant error carousel (CEC) and a forget gate."""
    def __init__(self, d_in: int, d_hid: int):
        super().__init__()
        self.proj = nn.Linear(d_in + d_hid, 4 * d_hid)

    def forward(self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h_prev, c_prev = state
        i, f, o, g = self.proj(torch.cat([x_t, h_prev], dim=-1)).chunk(4, dim=-1)
        c_t = torch.sigmoid(f) * c_prev + torch.sigmoid(i) * torch.tanh(g)
        h_t = torch.sigmoid(o) * torch.tanh(c_t)
        return h_t, c_t

class MatrixLSTMCell(nn.Module):
    """2024–2025: mLSTM cell from xLSTM 7B with matrix memory C_t and soft-capping of the gates."""
    def __init__(self, d_model: int, d_head: int = 64, softcap: float = 15.0):
        super().__init__()
        self.scale = d_head ** -0.5
        self.softcap = softcap
        self.wq = nn.Linear(d_model, d_head, bias=False)
        self.wk = nn.Linear(d_model, d_head, bias=False)
        self.wv = nn.Linear(d_model, d_head, bias=False)
        self.gates = nn.Linear(d_model, 2)
        self.wo = nn.Linear(d_model, d_head, bias=False)

    def _cap(self, x: torch.Tensor) -> torch.Tensor:
        return self.softcap * torch.tanh(x / self.softcap)

    def step(self, x_t: torch.Tensor, C_prev: torch.Tensor, n_prev: torch.Tensor, m_prev: torch.Tensor):
        q = self.wq(x_t).unsqueeze(-1)
        k = (self.wk(x_t) * self.scale).unsqueeze(-1)
        v = self.wv(x_t).unsqueeze(-1)
        raw_i, raw_f = self._cap(self.gates(x_t)).chunk(2, dim=-1)
        log_f = -F.softplus(-raw_f).unsqueeze(-1)
        log_i = raw_i.unsqueeze(-1)

        m_t = torch.maximum(log_f + m_prev, log_i)
        i_t = torch.exp(log_i - m_t)
        f_t = torch.exp(log_f + m_prev - m_t)

        C_t = f_t * C_prev + i_t * (v @ k.transpose(-1, -2))
        n_t = f_t * n_prev + i_t * k
        denom = torch.clamp((n_t.transpose(-1, -2) @ q).abs(), min=1.0)
        h_tilde = (C_t @ q) / denom
        h_t = torch.sigmoid(self.wo(x_t)) * h_tilde.squeeze(-1)
        return h_t, C_t, n_t, m_t
```

### **Listagem B.4. Otimizadores matriciais: Muon com iteração de Newton–Schulz e QK-Clip (2024–2026) e SOAP (2024–2025)**

```python
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """2024–2026: Five-step polynomial orthogonalization of the momentum matrix in the Muon optimizer."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() / (G.norm() + eps)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X

@torch.no_grad()
def apply_qk_clip(wq: torch.Tensor, wk: torch.Tensor, max_attn_logit: float, tau: float = 100.0) -> None:
    """2025: The QK-Clip attention-logit stabilizer from Kimi K2 (MuonClip)."""
    if max_attn_logit > tau:
        scale = (tau / max_attn_logit) ** 0.5
        wq.mul_(scale)
        wk.mul_(scale)

class MinimalSOAPStep:
    """2024–2025: The SOAP optimizer step — running Adam in the eigenbasis of the Shampoo preconditioner."""
    def __init__(self, shape: tuple[int, int], lr: float = 1e-3, beta1: float = 0.9,
                 beta2: float = 0.999, precond_freq: int = 10):
        m, n = shape
        self.lr, self.b1, self.b2, self.freq = lr, beta1, beta2, precond_freq
        self.step_idx = 0
        self.L, self.R = torch.zeros(m, m), torch.zeros(n, n)
        self.QL, self.QR = torch.eye(m), torch.eye(n)
        self.exp_avg, self.exp_avg_sq = torch.zeros(m, n), torch.zeros(m, n)

    @torch.no_grad()
    def step(self, W: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        self.step_idx += 1
        self.L.lerp_(G @ G.T, 1.0 - self.b2)
        self.R.lerp_(G.T @ G, 1.0 - self.b2)

        G_rot = self.QL.T @ G @ self.QR
        self.exp_avg.lerp_(G_rot, 1.0 - self.b1)
        self.exp_avg_sq.lerp_(G_rot.pow(2), 1.0 - self.b2)

        step_rot = self.exp_avg / (self.exp_avg_sq.sqrt() + 1e-8)
        W.sub_(self.lr * (self.QL @ step_rot @ self.QR.T))

        if self.step_idx % self.freq == 0:
            _, QL_new = torch.linalg.eigh(self.L + 1e-6 * torch.eye(self.L.size(0), device=G.device))
            _, QR_new = torch.linalg.eigh(self.R + 1e-6 * torch.eye(self.R.size(0), device=G.device))
            self.exp_avg = QL_new.T @ self.QL @ self.exp_avg @ self.QR.T @ QR_new
            self.QL, self.QR = QL_new, QR_new
        return W
```

### **Listagem B.5. A pilha moderna de atenção: p-RoPE (2021/2026), softmax online do FlashAttention-4 (2022–2026), MLA (2024) e DSA (2025)**

```python
def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, p_ratio: float = 0.25) -> torch.Tensor:
    """2021, 2026: Partial rotary position embedding p-RoPE (RoFormer / Gemma 4 / Qwen 3.8)."""
    rot_dim = int(x.size(-1) * p_ratio) // 2 * 2
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    x1, x2 = x_rot[..., ::2], x_rot[..., 1::2]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return torch.cat([rotated, x_pass], dim=-1)

def flash_attention_v4_tiled(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                             block_size: int = 64, tau: float = 0.25) -> torch.Tensor:
    """2022–2026: Blockwise online softmax with conditional skipping of rescaling (FlashAttention-4)."""
    B, H, T, D = Q.shape
    scale = D ** -0.5
    O = torch.zeros_like(Q)
    m = torch.full((B, H, T, 1), -float("inf"), device=Q.device, dtype=Q.dtype)
    ell = torch.zeros((B, H, T, 1), device=Q.device, dtype=Q.dtype)

    for j in range(0, T, block_size):
        Kj = K[:, :, j:j + block_size]
        Vj = V[:, :, j:j + block_size]
        Sj = torch.matmul(Q, Kj.transpose(-1, -2)) * scale

        mj_cand = torch.maximum(m, Sj.amax(dim=-1, keepdim=True))
        need_rescale = (mj_cand - m) > tau
        mj = torch.where(need_rescale, mj_cand, m)
        alpha = torch.where(need_rescale, torch.exp(m - mj), torch.ones_like(m))

        Pj = torch.exp(Sj - mj)
        ell = alpha * ell + Pj.sum(dim=-1, keepdim=True)
        O = alpha * O + torch.matmul(Pj, Vj)
        m = mj
    return O / ell

class MultiHeadLatentAttentionDSA(nn.Module):
    """2024–2026: Compressed MLA cache (DeepSeek-V2/V3) with the lightweight top-k DSA indexer (DeepSeek-V3.2)."""
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_head: int = 64,
                 d_latent_kv: int = 128, top_k_tokens: int = 64):
        super().__init__()
        self.n_heads, self.d_head, self.top_k = n_heads, d_head, top_k_tokens
        self.wq = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.w_dkv = nn.Linear(d_model, d_latent_kv, bias=False)
        self.w_uk = nn.Linear(d_latent_kv, n_heads * d_head, bias=False)
        self.w_uv = nn.Linear(d_latent_kv, n_heads * d_head, bias=False)
        self.idx_q = nn.Linear(d_model, 32, bias=False)
        self.idx_k = nn.Linear(d_latent_kv, 32, bias=False)
        self.wo = nn.Linear(n_heads * d_head, d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        c_kv = self.w_dkv(h)
        q = self.wq(h).view(B, T, self.n_heads, self.d_head)

        k_sel = min(self.top_k, T)
        idx_scores = torch.matmul(self.idx_q(h), self.idx_k(c_kv).transpose(-1, -2))
        causal = torch.triu(torch.full((T, T), -float("inf"), device=h.device), diagonal=1)
        _, top_indices = torch.topk(idx_scores + causal, k=k_sel, dim=-1)

        c_selected = c_kv.unsqueeze(1).expand(B, T, T, -1).gather(
            2, top_indices.unsqueeze(-1).expand(-1, -1, -1, c_kv.size(-1))
        )
        k = self.w_uk(c_selected).view(B, T, k_sel, self.n_heads, self.d_head)
        v = self.w_uv(c_selected).view(B, T, k_sel, self.n_heads, self.d_head)

        attn_logits = torch.einsum("bthd,btkhd->bthk", q, k) * (self.d_head ** -0.5)
        attn_weights = F.softmax(attn_logits, dim=-1)
        out = torch.einsum("bthk,btkhd->bthd", attn_weights, v).reshape(B, T, -1)
        return self.wo(out)
```

### **Listagem B.6. Normalized LatentMoE esparso com balanceamento de perda sem penalidade (2024–2026)**

```python
class NormalizedLatentMoE(nn.Module):
    """2024–2026: A synthesis of Aux-Loss-Free MoE (DeepSeek-V3) and Normalized LatentMoE (Nemotron 3 / Kimi K3)."""
    def __init__(self, d_model: int = 512, d_latent: int = 192, n_routed: int = 16,
                 top_k: int = 4, d_expert: int = 256, bias_lr: float = 1e-3):
        super().__init__()
        self.top_k, self.bias_lr = top_k, bias_lr
        self.down_proj = nn.Linear(d_model, d_latent, bias=False)
        self.up_proj = nn.Linear(d_latent, d_model, bias=False)
        self.post_agg_norm = RMSNorm(d_latent)

        self.router = nn.Linear(d_model, n_routed, bias=False)
        self.register_buffer("expert_bias", torch.zeros(n_routed))

        self.shared_expert = SwiGLUFFN(d_model, 2 * d_expert)
        self.experts = nn.ModuleList([SwiGLUFFN(d_latent, d_expert) for _ in range(n_routed)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.view(-1, D)
        z_flat = self.down_proj(x_flat)

        scores = torch.sigmoid(self.router(x_flat))
        _, top_idx = torch.topk(scores + self.expert_bias, k=self.top_k, dim=-1)
        weights = torch.gather(scores, 1, top_idx)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)

        if self.training:
            with torch.no_grad():
                counts = torch.bincount(top_idx.reshape(-1), minlength=len(self.experts)).float()
                self.expert_bias.add_(self.bias_lr * torch.sign(counts.mean() - counts))

        agg_latent = torch.zeros_like(z_flat)
        for i, expert in enumerate(self.experts):
            tok_ids, slot_ids = torch.where(top_idx == i)
            if tok_ids.numel() > 0:
                agg_latent.index_add_(0, tok_ids, expert(z_flat[tok_ids]) * weights[tok_ids, slot_ids, None])

        routed_out = self.up_proj(self.post_agg_norm(agg_latent))
        return (routed_out + self.shared_expert(x_flat)).view(B, T, D)
```

### **Listagem B.7. Redes delta lineares e SSMs: Gated DeltaNet / KDA (2024–2026) e Mamba-3 MIMO RoPE-SSM (2026)**

```python
class KimiDeltaAttentionLayer(nn.Module):
    """2024–2026: Gated DeltaNet / Kimi Delta Attention (KDA) with bounded per-channel decay."""
    def __init__(self, d_model: int = 256, d_k: int = 64, d_v: int = 64, g_min: float = -4.0):
        super().__init__()
        self.d_k, self.d_v, self.g_min = d_k, d_v, g_min
        self.wq = nn.Linear(d_model, d_k, bias=False)
        self.wk = nn.Linear(d_model, d_k, bias=False)
        self.wv = nn.Linear(d_model, d_v, bias=False)
        self.w_beta = nn.Linear(d_model, 1)
        self.w_decay = nn.Linear(d_model, d_k)
        self.w_gate = nn.Linear(d_model, d_v)
        self.wo = nn.Linear(d_v, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = F.normalize(self.wq(x), dim=-1)
        k = F.normalize(self.wk(x), dim=-1)
        v = self.wv(x)
        beta = torch.sigmoid(self.w_beta(x)).unsqueeze(-1)
        alpha = torch.exp(self.g_min * torch.sigmoid(self.w_decay(x)))

        S = torch.zeros(B, self.d_v, self.d_k, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(T):
            S_pred = S * alpha[:, t].unsqueeze(1)
            k_t = k[:, t].unsqueeze(-1)
            v_t = v[:, t].unsqueeze(-1)
            residual = v_t - torch.matmul(S_pred, k_t)
            S = S_pred + beta[:, t] * torch.matmul(residual, k_t.transpose(-1, -2))
            y_t = torch.matmul(S, q[:, t].unsqueeze(-1)).squeeze(-1)
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1) * F.silu(self.w_gate(x))
        return self.wo(y), S

class Mamba3MIMOCell(nn.Module):
    """2026: The Mamba-3 core — trapezoidal discretization, RoPE rotation in the state and MIMO rank R."""
    def __init__(self, d_model: int = 256, state_dim: int = 64, mimo_rank: int = 4):
        super().__init__()
        self.N, self.R = state_dim, mimo_rank
        self.w_x = nn.Linear(d_model, d_model * mimo_rank, bias=False)
        self.w_bc = nn.Linear(d_model, 2 * state_dim * mimo_rank)
        self.w_dt_lam = nn.Linear(d_model, 2)
        self.w_theta = nn.Linear(d_model, state_dim // 2)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    @staticmethod
    def _rotate(v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        v1, v2 = v[..., ::2], v[..., 1::2]
        return torch.stack([v1 * cos - v2 * sin, v1 * sin + v2 * cos], dim=-1).flatten(-2)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T, D = u.shape
        H = torch.zeros(B, D, self.N, device=u.device, dtype=u.dtype)
        prev_u_proj = torch.zeros(B, D, self.N, device=u.device, dtype=u.dtype)
        outs = []

        for t in range(T):
            ut = u[:, t]
            dt_raw, lam_raw = self.w_dt_lam(ut).chunk(2, dim=-1)
            dt = F.softplus(dt_raw).unsqueeze(-1)
            lam = torch.sigmoid(lam_raw).unsqueeze(-1)
            alpha = torch.exp(-dt)

            theta = self.w_theta(ut)
            cos, sin = torch.cos(theta).unsqueeze(1), torch.sin(theta).unsqueeze(1)

            x_r = self.w_x(ut).view(B, D, self.R)
            b_r, c_r = self.w_bc(ut).chunk(2, dim=-1)
            b_r = b_r.view(B, self.R, self.N)
            c_r = c_r.view(B, self.N, self.R)

            cur_u_proj = dt * torch.matmul(x_r, b_r)
            H_rot = self._rotate(H, cos, sin)
            H = alpha * H_rot + (1.0 - lam) * alpha * prev_u_proj + lam * cur_u_proj
            prev_u_proj = cur_u_proj

            yt = torch.matmul(H, c_r).mean(dim=-1)
            outs.append(yt)
        return self.wo(torch.stack(outs, dim=1))
```
### **Listagem B.8. Topologia de profundidade: hiperconexões mHC (2025–2026), Attention Residuals (2026) e Test-Time Training (2024–2025)**

```python
def sinkhorn_knopp_birkhoff(logits: torch.Tensor, iters: int = 8, eps: float = 1e-6) -> torch.Tensor:
    """1967 / 2025: Projeção de uma matriz no politopo de Birkhoff de matrizes duplamente estocásticas (mHC)."""
    P = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    for _ in range(iters):
        P = P / (P.sum(dim=-1, keepdim=True) + eps)
        P = P / (P.sum(dim=-2, keepdim=True) + eps)
    return P

class ManifoldHyperConnectionBlock(nn.Module):
    """2025–2026: A camada Manifold-Constrained Hyper-Connections (DeepSeek mHC, arXiv:2512.24880)."""
    def __init__(self, d_model: int, n_streams: int = 4):
        super().__init__()
        self.h_res_logits = nn.Parameter(torch.eye(n_streams) * 2.0)
        self.h_pre_logits = nn.Parameter(torch.zeros(n_streams))
        self.h_post_logits = nn.Parameter(torch.zeros(n_streams))
        self.norm = RMSNorm(d_model)
        self.sublayer = SwiGLUFFN(d_model, 2 * d_model)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        H_res = sinkhorn_knopp_birkhoff(self.h_res_logits)
        h_pre = F.softmax(self.h_pre_logits, dim=0)
        h_post = F.softplus(self.h_post_logits)

        layer_in = torch.einsum("n,btnd->btd", h_pre, streams)
        layer_out = self.sublayer(self.norm(layer_in))
        mixed = torch.einsum("mn,btnd->btmd", H_res, streams)
        return mixed + torch.einsum("m,btd->btmd", h_post, layer_out)

class AttentionResidualAggregator(nn.Module):
    """2026: Attention Residuals (AttnRes, Kimi K3, arXiv:2603.15031) — atenção ao longo do eixo de profundidade."""
    def __init__(self, d_model: int):
        super().__init__()
        self.q_proj = nn.Parameter(torch.randn(d_model) * 0.02)
        self.k_norm = RMSNorm(d_model)

    def forward(self, block_history: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(block_history, dim=2)
        keys = self.k_norm(stacked)
        scores = torch.einsum("d,btmd->btm", self.q_proj, keys) * (stacked.size(-1) ** -0.5)
        weights = F.softmax(scores, dim=-1)
        return torch.einsum("btm,btmd->btd", weights, stacked)

class LargeChunkTTTLayer(nn.Module):
    """2024–2025: Treinamento de pesos rápidos por blocos na inferência (TTT / Titans / LaCT)."""
    def __init__(self, d_model: int = 256, inner_lr: float = 0.1):
        super().__init__()
        self.inner_lr = inner_lr
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.w_fast_init = nn.Parameter(torch.eye(d_model) * 0.1)

    def forward(self, x: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        B, T, D = x.shape
        W_fast = self.w_fast_init.unsqueeze(0).expand(B, D, D).clone()
        outs = []
        for s in range(0, T, chunk_size):
            xc = x[:, s:s + chunk_size]
            qc, kc, vc = self.wq(xc), F.normalize(self.wk(xc), dim=-1), self.wv(xc)
            outs.append(torch.matmul(qc, W_fast.transpose(-1, -2)))
            err = torch.matmul(kc, W_fast.transpose(-1, -2)) - vc
            grad_w = torch.matmul(err.transpose(-1, -2), kc) / xc.size(1)
            W_fast = W_fast - self.inner_lr * grad_w
        return torch.cat(outs, dim=1)
```

### **Listagem B.9. Redes de profundidade recorrente (em laço): Looped Transformer com ACT (2025) e o pipeline PLT (2025–2026)**

```python
class LoopedTransformerACT(nn.Module):
    """2025–2026: Um modelo com profundidade recorrente, injeção de entrada e uma porta ACT (Huginn / Ouro)."""
    def __init__(self, vocab_size: int, d_model: int = 256, n_heads: int = 4,
                 core_layers: int = 2, max_loops: int = 4):
        super().__init__()
        self.max_loops = max_loops
        self.emb = nn.Embedding(vocab_size, d_model)
        self.inject_proj = nn.Linear(2 * d_model, d_model)
        self.core = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(core_layers)
        ])
        self.exit_gate = nn.Linear(d_model, 1)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor, n_loops: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        R = n_loops or self.max_loops
        e = self.emb(idx)
        s = e
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)

        remaining_prob = torch.ones(B, T, 1, device=idx.device)
        weighted_state = torch.zeros_like(e)
        halt_probs = []

        for r in range(R):
            h = self.inject_proj(torch.cat([s, e], dim=-1))
            for layer in self.core:
                h = layer(h, src_mask=causal_mask, is_causal=True)
            s = h
            p_r = torch.sigmoid(self.exit_gate(s)) if r < R - 1 else torch.ones_like(remaining_prob)
            step_weight = remaining_prob * p_r
            weighted_state = weighted_state + step_weight * s
            remaining_prob = remaining_prob * (1.0 - p_r)
            halt_probs.append(step_weight)

        return self.head(self.norm(weighted_state)), torch.cat(halt_probs, dim=-1)

class ParallelLoopCoreSimulator(nn.Module):
    """2025–2026: O pipeline de paralelismo entre laços (PLT, Wu et al.): 1 passagem por token para R laços."""
    def __init__(self, d_model: int = 256, n_loops: int = 3):
        super().__init__()
        self.R = n_loops
        self.shared_block = nn.Sequential(RMSNorm(d_model), SwiGLUFFN(d_model, 2 * d_model))

    def decode_pipeline(self, token_embs: torch.Tensor) -> torch.Tensor:
        B, T, _ = token_embs.shape
        states = [[None for _ in range(self.R + 1)] for _ in range(T)]
        for t in range(T):
            states[t][0] = token_embs[:, t]

        for s in range(T + self.R - 1):
            active_coords = [
                (s - r, r) for r in range(self.R) if 0 <= (s - r) < T and states[s - r][r] is not None
            ]
            if active_coords:
                batch_in = torch.stack([states[tok][lp] for tok, lp in active_coords], dim=1)
                batch_out = batch_in + self.shared_block(batch_in)
                for idx, (tok, lp) in enumerate(active_coords):
                    states[tok][lp + 1] = batch_out[:, idx]

        return torch.stack([states[t][self.R] for t in range(T)], dim=1)
```

### **Listagem B.10. Rectified Flow contínuo com REPA (2022–2026) e difusão mascarada discreta LLaDA (2025)**

```python
def rectified_flow_repa_loss(dit_step_fn, proj_mlp: nn.Module, x_0: torch.Tensor,
                             dino_clean_feats: torch.Tensor, repa_weight: float = 0.5) -> torch.Tensor:
    """2022–2026: Perda conjunta de Flow Matching + REPA (alinhamento de uma camada oculta com DINOv2/v3)."""
    B = x_0.size(0)
    t = torch.sigmoid(torch.randn(B, device=x_0.device))
    t_view = t.view(B, *([1] * (x_0.ndim - 1)))

    noise = torch.randn_like(x_0)
    x_t = (1.0 - t_view) * x_0 + t_view * noise
    v_pred, mid_hidden = dit_step_fn(x_t, t)

    fm_loss = F.mse_loss(v_pred, noise - x_0)
    aligned = F.normalize(proj_mlp(mid_hidden), dim=-1)
    target = F.normalize(dino_clean_feats.detach(), dim=-1)
    repa_loss = -(aligned * target).sum(dim=-1).mean()
    return fm_loss + repa_weight * repa_loss

def llada_masked_diffusion_loss(bidir_transformer: nn.Module, clean_ids: torch.Tensor,
                                mask_token_id: int, eps: float = 1e-3) -> torch.Tensor:
    """2024–2026: Perda ELBO estrita ponderada por 1/t de difusão mascarada discreta (MDLM / LLaDA)."""
    B, L = clean_ids.shape
    t = eps + (1.0 - eps) * torch.rand(B, 1, device=clean_ids.device)
    mask = torch.rand(B, L, device=clean_ids.device) < t
    noisy_ids = torch.where(mask, mask_token_id, clean_ids)

    logits = bidir_transformer(noisy_ids)
    tok_nll = F.cross_entropy(logits.transpose(1, 2), clean_ids, reduction="none")
    weighted_nll = (tok_nll * mask.float()) / t
    return weighted_nll.sum(dim=-1).mean() / L
```

### **Listagem B.11. Treinamento para raciocínio e alinhamento sem crítico: DPO (2023) e GRPO (2024–2026)**

```python
def dpo_preference_loss(policy_w_logp: torch.Tensor, policy_l_logp: torch.Tensor,
                        ref_w_logp: torch.Tensor, ref_l_logp: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    """2023: Direct Preference Optimization, DPO (Rafailov et al.)."""
    logits = (policy_w_logp - ref_w_logp) - (policy_l_logp - ref_l_logp)
    return -F.logsigmoid(beta * logits).mean()

def grpo_policy_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, logp_ref: torch.Tensor,
                     rewards: torch.Tensor, resp_mask: torch.Tensor,
                     clip_eps: float = 0.2, kl_beta: float = 0.04) -> torch.Tensor:
    """2024–2026: Group Relative Policy Optimization (DeepSeekMath / DeepSeek-R1 / Qwen3 / GLM-5)."""
    mean_r = rewards.mean(dim=-1, keepdim=True)
    std_r = rewards.std(dim=-1, keepdim=True) + 1e-6
    advantages = ((rewards - mean_r) / std_r).unsqueeze(-1)

    ratio = torch.exp(logp_new - logp_old.detach())
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages

    log_ratio_ref = logp_ref.detach() - logp_new
    kl_per_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

    per_tok_obj = torch.minimum(surr1, surr2) - kl_beta * kl_per_tok
    return -(per_tok_obj * resp_mask).sum() / (resp_mask.sum() + 1e-6)
```

### **Listagem B.12. A pilha completa de fala: CTC (2006), RVQ e FSQ (2021–2025), TDT (2023) e o passo Full-Duplex do Moshi / PersonaPlex (2024–2026)**

```python
def ctc_forward_log_likelihood(log_probs: torch.Tensor, targets: list[int], blank: int = 0) -> torch.Tensor:
    """2006: O algoritmo forward exato de programação dinâmica do CTC em espaço logarítmico (Graves et al.)."""
    ext = [blank]
    for y in targets:
        ext.extend([y, blank])
    L_ext, T_steps = len(ext), log_probs.size(0)
    alpha = log_probs.new_full((T_steps, L_ext), -float("inf"))
    alpha[0, 0] = log_probs[0, ext[0]]
    if L_ext > 1:
        alpha[0, 1] = log_probs[0, ext[1]]

    for t in range(1, T_steps):
        for s in range(L_ext):
            prev = [alpha[t - 1, s]]
            if s >= 1:
                prev.append(alpha[t - 1, s - 1])
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                prev.append(alpha[t - 1, s - 2])
            alpha[t, s] = torch.logsumexp(torch.stack(prev), dim=0) + log_probs[t, ext[s]]

    end_terms = [alpha[-1, -1]] + ([alpha[-1, -2]] if L_ext > 1 else [])
    return torch.logsumexp(torch.stack(end_terms), dim=0)

class ResidualVQTokenizer(nn.Module):
    """2021–2026: Quantização vetorial residual de áudio, RVQ (SoundStream / EnCodec / Mimi / Qwen3-TTS)."""
    def __init__(self, d_latent: int = 128, n_codebooks: int = 8, codebook_size: int = 2048):
        super().__init__()
        self.codebooks = nn.ModuleList([nn.Embedding(codebook_size, d_latent) for _ in range(n_codebooks)])

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual, z_q_total, codes_all, commit_loss = z, torch.zeros_like(z), [], z.new_zeros(())
        for cb in self.codebooks:
            dist = residual.pow(2).sum(-1, keepdim=True) - 2 * (residual @ cb.weight.t()) + cb.weight.pow(2).sum(-1)
            idx = dist.argmin(dim=-1)
            q = cb(idx)
            commit_loss = commit_loss + F.mse_loss(residual, q.detach()) + 0.25 * F.mse_loss(residual.detach(), q)
            z_q_total = z_q_total + (residual + (q - residual).detach())
            residual = residual - q.detach()
            codes_all.append(idx)
        return z_q_total, torch.stack(codes_all, dim=-1), commit_loss

class FiniteScalarQuantizer(nn.Module):
    """2023–2025: Quantização escalar sem codebook FSQ com gradiente straight-through (CosyVoice 3)."""
    def __init__(self, d_in: int = 256, levels: list[int] = [8, 5, 5, 5]):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.float32))
        self.proj_down = nn.Linear(d_in, len(levels))
        self.proj_up = nn.Linear(len(levels), d_in)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half_w = (self.levels - 1.0) * 0.5
        z = torch.tanh(self.proj_down(h)) * half_w
        z_q = z + (torch.round(z) - z).detach()
        bases = torch.cumprod(torch.cat([torch.ones(1, device=h.device), self.levels[:-1]]), dim=0)
        indices = ((torch.round(z) + half_w) * bases).long().sum(dim=-1)
        return self.proj_up(z_q), indices

@torch.no_grad()
def tdt_frame_skipping_greedy_decode(enc_frames: torch.Tensor, pred_step_fn, joiner_fn,
                                     blank_id: int = 0, durations: tuple = (0, 1, 2, 3, 4)) -> list[int]:
    """2023–2026: Decodificação Token-and-Duration Transducer com salto de quadros (Parakeet-TDT)."""
    T_frames = enc_frames.size(0)
    t, pred_state, transcript, last_tok = 0, None, [], blank_id
    while t < T_frames:
        pred_vec, cand_state = pred_step_fn(last_tok, pred_state)
        tok_logits, dur_logits = joiner_fn(enc_frames[t], pred_vec)
        tok = int(tok_logits.argmax().item())
        skip = durations[int(dur_logits.argmax().item())]
        if tok != blank_id:
            transcript.append(tok)
            last_tok, pred_state = tok, cand_state
            t += max(1, skip) if skip > 0 else 1
        else:
            t += max(1, skip)
    return transcript

class FullDuplexRQStep(nn.Module):
    """2024–2026: Um único passo de 80 ms (12.5 Hz) do modelo full-duplex Moshi / PersonaPlex."""
    def __init__(self, d_temporal: int = 512, d_depth: int = 256, n_cb: int = 8,
                 text_vocab: int = 4096, audio_vocab: int = 2048):
        super().__init__()
        self.n_cb = n_cb
        self.user_embs = nn.ModuleList([nn.Embedding(audio_vocab, d_temporal) for _ in range(n_cb)])
        self.agent_embs = nn.ModuleList([nn.Embedding(audio_vocab, d_temporal) for _ in range(n_cb)])
        self.text_emb = nn.Embedding(text_vocab, d_temporal)

        self.temporal_cell = nn.GRUCell(d_temporal, d_temporal)
        self.inner_monologue_head = nn.Linear(d_temporal, text_vocab)
        self.to_depth = nn.Linear(d_temporal, d_depth)
        self.depth_cell = nn.GRUCell(d_depth, d_depth)
        self.cb_emb_depth = nn.ModuleList([nn.Embedding(audio_vocab, d_depth) for _ in range(n_cb)])
        self.cb_heads = nn.ModuleList([nn.Linear(d_depth, audio_vocab) for _ in range(n_cb)])

    def step_80ms(self, user_codes_t: torch.Tensor, prev_agent_codes: torch.Tensor,
                  prev_text_tok: torch.Tensor, h_temporal: torch.Tensor):
        u_sum = sum(emb(user_codes_t[:, q]) for q, emb in enumerate(self.user_embs))
        a_sum = sum(emb(prev_agent_codes[:, q]) for q, emb in enumerate(self.agent_embs))
        h_temporal = self.temporal_cell(u_sum + a_sum + self.text_emb(prev_text_tok), h_temporal)
        agent_text_tok = self.inner_monologue_head(h_temporal).argmax(dim=-1)

        h_d = self.to_depth(h_temporal)
        d_in = self.cb_emb_depth[0](agent_text_tok % self.cb_heads[0].out_features)
        agent_codes_out = []
        for q in range(self.n_cb):
            h_d = self.depth_cell(d_in, h_d)
            code_q = self.cb_heads[q](h_d).argmax(dim=-1)
            agent_codes_out.append(code_q)
            d_in = self.cb_emb_depth[q](code_q)

        return agent_text_tok, torch.stack(agent_codes_out, dim=-1), h_temporal
```
## **Apêndice C. O que da monografia o basalt já suporta**

Este apêndice mapeia os tipos de modelos e mecanismos que a monografia trata como marcos (em sua maioria de 2012–2027, além das bases nas quais o basalt se apoia) para a branch main do basalt em 2026-11-27. Uma linha é *suportada* apenas quando um `model_type` registrado, uma flag aceita ou um endpoint roteado a alcança com pesos reais. Núcleos autônomos, flags recusadas ou apenas experimentais e módulos que carregam pesos em regime de melhor esforço sobre um esqueleto inicializado com semente contam como *parcial*. Onde o README do basalt discordar do código ou do CHANGELOG, o código e o CHANGELOG prevalecem.

Os links para `https://github.com/goodmai/mlx-swift-lm/...` apontam para a revisão fixada do fork `8e76c2f` (`Package.swift`), que contém a maioria das definições de arquitetura.

A lista de verificação dessas linhas para o caderno de problemas da monografia é acompanhada na issue [#816](https://github.com/goodmai/basalt/issues/816).

### Fundamentos (Basis)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| Perceptron Mark I como uma máquina de hardware | 1958; B.1 | fora de escopo | Um dispositivo físico. A unidade linear em si é `MLXNN.Linear`. |
| Autodiff em modo reverso e retropropagação | 1970–1986; B.1 | suportado | MLX `valueAndGrad` nos treinadores de adaptadores: [`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift), [`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift), [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) |
| Redes convolucionais (LeNet, AlexNet, VGG, Inception) | 1989–2014 | parcial | Convoluções aparecem apenas dentro de codificadores e decodificadores: o gargalo SAM em [`DeepSeekOCRSAM.swift`](../../Sources/BasaltInference/DeepSeekOCRSAM.swift) e [`CausalConv3d.swift`](../../Sources/BasaltInference/Video/CausalConv3d.swift). Sem endpoint de classificação de imagens. |
| Conexões residuais e o ramo Pre-LN (ResNet, Pre-LN ResNet, GPT-2) | 2015–2019 | suportado | Todo bloco decodificador no fork, por ex. [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) e [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) |
| LSTM e GRU | 1997, 2014; B.3 | parcial | Apenas sLSTM, uma célula LSTM com gating exponencial, como um bloco opcional de `xlstm` ([`XLSTMOps.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMOps.swift), [#864](https://github.com/goodmai/basalt/pull/864)). É sintético: não possui layout público de checkpoint e é testado apenas em uma fixture minúscula contra uma referência de CPU. Sem LSTM ou GRU clássicos. |
| Seq2Seq com atenção aditiva (Bahdanau) | 2014 | parcial | O padrão codificador→decodificador existe apenas como codificador de áudio → LLM (Nemotron 3.5 Transcribe, [`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)) e como atenção cruzada de texto nos arcabouços DiT. A pontuação aditiva está ausente. |
| Transformer com atenção multi-cabeça e o LM causal apenas-decodificador (GPT-1…3) | 2017–2020 | suportado | SDPA fundida do MLX em todos os modelos do fork. Os caminhos fundidos do basalt estão em [`FusedTransformerKernels.swift`](../../Sources/BasaltInference/FusedTransformerKernels.swift). Servido por `basalt serve` pelas APIs da OpenAI e da Anthropic ([commands](../commands.md)). |
| Codificador bidirecional BERT e LM mascarado | 2018 | parcial | Codificadores da família BERT atendem `/v1/embeddings` e `/v1/rerank` ([`Bert.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXEmbedders/Models/Bert.swift), [#178](https://github.com/goodmai/basalt/issues/178)). Não há cabeça MLM nem treinamento MLM. |
| ModernBERT | 2024 | ainda não | O MLXEmbedders inclui Bert, NomicBert, Qwen3, Gemma3 e LFM2Bidirectional, e não inclui ModernBERT. |
| Leis de escala, Chinchilla, μP | 2020–2022 | fora de escopo | Elas regem a alocação de computação de pré-treinamento, e o basalt não faz pré-treinamento. |

### Atenção e codificação posicional (Attention/LLM)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| MQA e GQA | 2019, 2023 | suportado | Cabeças KV compartilhadas em toda atenção do fork. Qwen3.8-27B usa 4 cabeças KV. As camadas globais do Gemma 4 12B usam `num_global_key_value_heads = 1`. O dimensionamento de KV está em [models](../models.md). |
| FlashAttention: atenção em blocos (tiled) com softmax online | 2022; B.5 | suportado | SDPA Metal fundida (`MLXFast.scaledDotProductAttention`). Chunks de prefill não fundidos são limitados por [`PrefillAttentionScratch.swift`](../../Sources/BasaltInference/PrefillAttentionScratch.swift) ([#762](https://github.com/goodmai/basalt/issues/762)). |
| Kernels FlashAttention-2/3/4 | 2023–2026; B.5 | fora de escopo | Kernels CUDA para Ampere, Hopper e Blackwell (especialização de warp, TMA, exp emulada via FMA). Em GPUs Apple, a SDPA Metal do MLX cumpre esse papel. |
| RoPE | 2021 | suportado | Todas as famílias de LLMs servidas, por ex. [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) |
| Extensão de contexto YaRN | 2023 | suportado | `--rope-yarn` para Qwen 3.5/3.6/3.8 ([`RopeYarnStage.swift`](../../Sources/BasaltInference/RopeYarnStage.swift), [#729](https://github.com/goodmai/basalt/issues/729)) |
| ALiBi | 2021 | ainda não | Nenhuma evidência encontrada. |
| Viés de posição relativa (T5) | 2019 | parcial | Inkling 2 adiciona um viés relativo aprendido (`d_rel` 16, `rel_extent` 1024) em [`Inkling2Attention.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Attention.swift). O viés em compartimentos no estilo T5 está ausente. |
| Intercalação local/global com janelas deslizantes (ModernBERT 1:2, Gemma 4 5:1) | 2024–2026 | suportado | Gemma 4 usa uma janela de 1024 tokens em 5:1. A decodificação em lote passa por [`BatchRotatingKVCache.swift`](../../Sources/BasaltInference/BatchRotatingKVCache.swift) ([#255](https://github.com/goodmai/basalt/issues/255)). |
| Rotação parcial p-RoPE | 2026; B.5 | suportado | `partial_rotary_factor` 0.25 nas camadas globais do Gemma 4 ([`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift)). YaRN é recusado em p-RoPE ([#729](https://github.com/goodmai/basalt/issues/729)). |
| Chaves reutilizadas como valores, K = V (Gemma 4) | 2026 | suportado | O fork lê `attention_k_eq_v`. `--experimental-kv-shared-row` armazena uma linha de 640 valores por cabeça, 0.625× o KV global ([`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift), [#645](https://github.com/goodmai/basalt/issues/645)). |
| Camadas NoPE (camadas globais do Kimi K3) | 2026 | suportado | `no_rope_layer_indices` no Flint ([`FlintConfiguration.swift`](../../Sources/BasaltInference/Models/Flint/FlintConfiguration.swift)). Ripple-65B usa NoPE com RoPE parcial ([#520](https://github.com/goodmai/basalt/issues/520)). |
| Saída de atenção com gate (Qwen 3.8 Gated Attention) | 2026 | suportado | `sigmoidMultiply(merged, gate)` em [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift), controlado pela configuração `attn_output_gate`. |
| MLA, atenção latente multi-cabeça | 2024; B.5 | suportado | deepseek_v2/v3 ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)) mantêm o cache descomprimido por cabeça ([models](../models.md)). bailing_hybrid mantém um cache latente absorvido ([`BailingHybridMLAAbsorption.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridMLAAbsorption.swift), [#672](https://github.com/goodmai/basalt/issues/672)). |
| MLA com gate (Kimi K3, Tencent Hy4) | 2026 | parcial | `GatedMLAAttention` com gates de saída e de valor e NoPE ([`GatedMLAAttention.swift`](../../Sources/BasaltInference/Attention/GatedMLAAttention.swift), [#864](https://github.com/goodmai/basalt/pull/864)) corresponde a uma referência de CPU em fixtures minúsculas, mas nenhum tipo de modelo a utiliza. A MLA do bailing_hybrid também aceita as opções de NoPE e gate de saída, ainda sem execução com pesos reais ([#672](https://github.com/goodmai/basalt/issues/672)). Nenhum checkpoint de Kimi K3 ou Tencent Hy4 foi executado. |
| Native Sparse Attention (NSA) | 2025 | parcial | `--attention-backend nsa` com `--nsa-window` ([`KVCacheOptions.swift`](../../Sources/BasaltCLI/KVCacheOptions.swift), [`SageMXKVCache+NSA.swift`](../../Sources/BasaltInference/Attention/SageMXKVCache+NSA.swift), [#864](https://github.com/goodmai/basalt/pull/864)) executa uma aproximação experimental dos três ramos: compressão por pooling de média, blocos top-k via [`BlockSparseRoutingMetal.swift`](../../Sources/BasaltInference/Attention/BlockSparseRoutingMetal.swift) e uma janela deslizante, misturados por gates fixos em vez de treinados. Ainda não há tabela de velocidade ou perplexidade em modelo real. |
| DeepSeek Sparse Attention (DSA) com um indexador lightning | 2025; B.5 | parcial | O indexador lightning e sua atenção esparsa top-k possuem kernels Metal que correspondem a uma referência de CPU em fixtures minúsculas ([`DSALightningIndexer.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexer.swift), [`DSALightningIndexerMetal.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexerMetal.swift), [#864](https://github.com/goodmai/basalt/pull/864)), e bailing_hybrid aceita um indexador por meio das chaves de configuração `dsa_*`. Nenhum checkpoint aberto de 40B ou menos traz pesos treinados de indexador, e `--attention-backend dsa` não é exposto. |
| Atenção comprimida CSA + HCA (DeepSeek V4) | 2026 | ainda não | Nenhuma evidência encontrada. |
| Projeção multimodal sem codificador (Gemma 4 12B Unified) | 2026 | parcial | `gemma4_unified` está registrado, e os patches de imagem vão diretamente para o decodificador (`Gemma4UnifiedVisionEmbedder` em [`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift)). O basalt envia áudio por meio de transcrição ([`PipelineRunner.swift`](../../Sources/BasaltServer/REST/PipelineRunner.swift)), não como chunks brutos de 40 ms. |
| Per-Layer Embeddings (PLE, Gemma 4 E2B/E4B) | 2026 | suportado | Entradas por camada em [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) e [`Gemma3nText.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma3nText.swift). gemma-4-e2b e e4b estão listados em [models](../models.md). |

### Mistura de especialistas e roteamento (MoE)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| MoE com gating esparso e roteamento top-k (Jacobs MoE, Shazeer, Switch top-1, Mixtral top-2) | 1991, 2017, 2021, 2023 | suportado | Roteamento SwitchGLU em qwen3_moe, `mixtral` e Gemma 4 26B-A4B (golden, [`GoldenLogitsTests.swift`](../../Tests/BasaltTests/GoldenLogitsTests.swift)). O roteador fundido é [`FusedMoERouterKernel.swift`](../../Sources/BasaltInference/FusedMoERouterKernel.swift). Mixtral não está na tabela verificada do basalt, portanto seus recursos de serve permanecem desativados ([`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)). |
| Especialistas roteados de granularidade fina mais especialistas compartilhados (DeepSeekMoE) | 2024 | suportado | deepseek_v3. Flint tem 512 especialistas roteados, top-10, mais 1 compartilhado ([#518](https://github.com/goodmai/basalt/issues/518)). Gemma 4 tem uma MLP compartilhada. |
| Balanceamento de carga: perda auxiliar e viés sem perda (DeepSeek-V3) | 2017, 2024; B.6 | parcial | A inferência aplica o `e_score_correction_bias` treinado ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)). O basalt não treina roteadores. |
| LatentMoE (Nemotron 3/3.5; variante normalizada no Kimi K3) | 2026; B.6 | suportado | `NemotronLatentMoEMixer` com `fc1/fc2_latent_proj` ([`NemotronLightningModel.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningModel.swift), [#521](https://github.com/goodmai/basalt/issues/521)). Nenhuma evidência encontrada para a variante com RMSNorm antes da up-projection. |
| Inferência MoE ultra-esparsa, 3–6% dos pesos ativos | 2025–2026 | suportado | Streaming de especialistas via SSD, `--expert-streaming` ([`ExpertStreamingLoader.swift`](../../Sources/BasaltInference/ExpertStreamingLoader.swift), [#225](https://github.com/goodmai/basalt/issues/225), [#477](https://github.com/goodmai/basalt/issues/477), [#478](https://github.com/goodmai/basalt/issues/478)). Os especialistas são transmitidos automaticamente quando o espaço de KV está curto ([#793](https://github.com/goodmai/basalt/issues/793)). |
| Paralelismo de especialistas entre dispositivos (GShard) | 2020 | parcial | [`ZeroBubbleAndExpertParallel.swift`](../../Sources/BasaltInference/Distributed/ZeroBubbleAndExpertParallel.swift) ([#568](https://github.com/goodmai/basalt/issues/568)) não é referenciado fora de `Distributed/`. |

### Modelos de espaço de estados, atenção linear e regras delta (Loops/SSM)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| Atenção linear (Katharopoulos) | 2020 | parcial | Presente apenas por meio de seus descendentes delta com gate (Gated DeltaNet, KDA). Não há atenção linear com mapa de características por kernel. |
| S4 e HiPPO | 2020–2021 | ainda não | Nenhuma evidência encontrada. |
| SSM seletivo, Mamba | 2023 | suportado | O tipo de modelo `jamba` possui um mixer Mamba com `dt_proj` e `A_log` ([`Jamba.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Jamba.swift)). Ele não está na tabela verificada do basalt. |
| Mamba-2 e dualidade SSD | 2024 | suportado | nemotron_h (fixture golden), falcon_h1, mamba2 ([`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift), [`Mamba2.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Mamba2.swift)) |
| Regra delta até Gated DeltaNet (Fast Weight Programmers, DeltaNet, GDN) | 1991, 2021, 2024; B.7 | suportado | Apenas na forma com gate, nos híbridos qwen3_5/3.6/3.8 (Qwen3.8-27B tem teste golden). O caminho rápido em Metal é [`GatedDeltaFastPath.swift`](../../Sources/BasaltInference/Kernels/GatedDeltaFastPath.swift). |
| Kimi Delta Attention (KDA) | 2025; B.7 | suportado | bailing_hybrid (Ling-3.0) com um kernel Metal KDA por canal ([`BailingHybridKDAKernel.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridKDAKernel.swift), [#672](https://github.com/goodmai/basalt/issues/672)). O tipo de modelo `kimi_linear` em si não está registrado. Em pesos reais, `rapid-mlx/Ling-3.0-tiny-MLX-4bit` atinge 1.09 bits/byte em prosa e 0.15 em código ([#672](https://github.com/goodmai/basalt/issues/672), [#871](https://github.com/goodmai/basalt/pull/871)); os itens P3 restantes (passkey, TTFT, throughput em release) estão em aberto. |
| Núcleos SSM e delta de segunda geração: Mamba-3 (MIMO, transições complexas) e Gated DeltaNet-2 | 2026; B.7 | parcial | `mamba3` ([`Mamba3Model.swift`](../../Sources/BasaltInference/Models/Mamba3/Mamba3Model.swift), [#867](https://github.com/goodmai/basalt/pull/867)) carrega os pesos reais de `state-spaces/mamba3-mimo-187m` (após uma conversão segura de `.bin` → safetensors) com cada tensor verificado e, em float32, sua decodificação passo a passo iguala a passagem em chunks ([#871](https://github.com/goodmai/basalt/pull/871)). Com o tokenizador Llama-3.1 ele atinge 1.42 bits/byte em prosa e 1.17 em código ([#847](https://github.com/goodmai/basalt/issues/847)); usá-lo ainda requer a conversão manual de `.bin` e a injeção de `model_type`. `gdn2` ([`GatedDeltaNet2Model.swift`](../../Sources/BasaltInference/Models/GatedDeltaNet2/GatedDeltaNet2Model.swift), [#867](https://github.com/goodmai/basalt/pull/867)) executa apenas em uma fixture minúscula; não existe checkpoint. |
| Outros LMs recorrentes: RWKV-4…7, RetNet, xLSTM/mLSTM | 2023–2025; B.3 | parcial | `rwkv7` ([`RWKV7Model.swift`](../../Sources/BasaltInference/Models/RWKV7/RWKV7Model.swift), [#840](https://github.com/goodmai/basalt/pull/840)) executa em pesos reais: `fla-hub/rwkv7-2.9B-world` atinge 1.02 bits/byte em prosa, com o tokenizador RWKV World ([#871](https://github.com/goodmai/basalt/pull/871)). `xlstm` ([`XLSTMModel.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMModel.swift), [#864](https://github.com/goodmai/basalt/pull/864)) executa em pesos reais: `NX-AI/xLSTM-7b` atinge cerca de 1.01 bits/byte em prosa após respeitar `force_bos_token_insert` ([#871](https://github.com/goodmai/basalt/pull/871)). Seu bloco sLSTM é sintético e não possui checkpoint. RetNet não é suportado. |
| Híbrido 3:1 de atenção linear e completa (Qwen 3.5/3.8) | 2026 | suportado | Qwen3.8-27B tem 48 camadas GDN e 16 camadas de atenção com gate e possui teste golden. Instantâneos de estado recorrente permitem o reúso do cache de prompt ([`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#79](https://github.com/goodmai/basalt/issues/79)). |
| Híbrido de Mamba-2, GQA e MoE (Jamba, Nemotron 3/3.5) | 2024–2026 | suportado | nemotron_h e Nemotron-3.5-Lightning ([#521](https://github.com/goodmai/basalt/issues/521)) |
| Camadas de treinamento em tempo de teste: TTT, Titans, LaCT | 2024–2025; B.8 | parcial | `ttt` (Linear e MLP), `titans` (MAC, MAG, MAL) e `lact` ([`TTTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TTTModel.swift), [`TitansModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TitansModel.swift), [`LaCTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/LaCTModel.swift), [#867](https://github.com/goodmai/basalt/pull/867)) atualizam pesos rápidos dentro da camada na inferência. Eles correspondem a referências escalares de CPU em fixtures minúsculas; nenhum layout de checkpoint upstream está mapeado ou executado. |

### Topologia de profundidade (Loops)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| Hyper-Connections (HC), mHC no politopo de Birkhoff, iHC | 2024–2026; B.8 | parcial | `mhc`, `ihc` e `hyper_connection` ([`HyperConnectionModel.swift`](../../Sources/BasaltInference/Models/HyperConnection/HyperConnectionModel.swift), [#864](https://github.com/goodmai/basalt/pull/864)), com uma projeção Sinkhorn–Knopp em Metal sobre o politopo de Birkhoff ([`HyperConnectionSinkhornKernel.swift`](../../Sources/BasaltInference/Kernels/HyperConnectionSinkhornKernel.swift)). Testado apenas em fixtures minúsculas; nenhum checkpoint aberto de 40B ou menos usa mHC ou iHC. |
| Attention Residuals (AttnRes), atenção ao longo da profundidade | 2026; B.8 | suportado | Inkling 2 faz atenção sobre blocos residuais de 6 camadas (`depthAttention` em [`Inkling2Layers.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Layers.swift)), com paridade em relação ao mlx-lm ([#755](https://github.com/goodmai/basalt/issues/755)). |
| Profundidade em laço com compartilhamento de pesos (do Universal Transformer aos LMs em laço) | 2018–2026; B.9 | suportado | O driver de laço do Inkling 2 executa as camadas 6–17 três vezes, totalizando 48 visitas a camadas ([`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift), [#650](https://github.com/goodmai/basalt/issues/650)). |
| Huginn-0125, Ouro e Parallel Loop Transformer (paralelismo entre laços) | 2025; B.9 | suportado | Huginn-0125 (`huginn_raven`, [`HuginnModel.swift`](../../Sources/BasaltInference/Models/Huginn/HuginnModel.swift), [#838](https://github.com/goodmai/basalt/pull/838)), Ouro (`ouro`, [`OuroModel.swift`](../../Sources/BasaltInference/Models/Ouro/OuroModel.swift), [#832](https://github.com/goodmai/basalt/pull/832)) e LoopCoder-V2 (`iquestpltcoder`, [`PLTModel.swift`](../../Sources/BasaltInference/Models/PLT/PLTModel.swift), [#869](https://github.com/goodmai/basalt/pull/869)) executam em pesos reais; LoopCoder-V2 atinge perplexidade 1.93 em código com 2 laços contra 15.5 com 1. O KV compartilhado do laço 0 e a janela deslizante com gate do PLT estão implementados. O paralelismo entre laços executa todos os laços de um passo de decodificação como uma única passagem em lote ([#875](https://github.com/goodmai/basalt/pull/875)): LoopCoder-V2 decodifica a 46.7 tok/s com 2 laços contra 26.0 sequencialmente, com a mesma perplexidade. |
| Parada adaptativa (ACT) e gates de saída antecipada (Ouro) | 2016, 2025; B.9 | suportado | `--experimental-loop-exit <threshold>` ([`LoopExit.swift`](../../Sources/BasaltInference/Models/LoopExit.swift), [#820](https://github.com/goodmai/basalt/issues/820)): Ouro usa seu gate de saída treinado; Inkling 2 e Huginn usam uma saída sem treinamento baseada na variação relativa do resíduo entre passagens. No Huginn-0125, o limiar 0.1 dá velocidade de decodificação de 2.3× com +1.9% de perplexidade ([#849](https://github.com/goodmai/basalt/pull/849)). |
| Transformers Hourglass de largura variável, suítes Matryoshka, segurança SafeBridge através de profundidades de laço | 2027 | ainda não | Nenhuma evidência encontrada. Ferramentas de direção de recusa existem (`steer_search`, [research tools](../research-tools.md)), mas não atuam sobre nada por profundidade de laço. |
### Normalização e ativações (Base)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| ReLU, incluindo ReLU ao quadrado | 2010–2012 | suportado | O MLP `relu2` em [`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift) |
| GELU/GeGLU, Swish/SiLU e SwiGLU | 2016, 2017, 2020; B.2 | suportado | Os MLPs do Gemma usam GeGLU e os MLPs do Qwen usam SwiGLU ([`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift), [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift)). |
| LayerNorm e RMSNorm | 2016, 2019; B.2 | suportado | LayerNorm em torres de visão e codificadores BERT. RMSNorm em todas as famílias de decodificadores servidos. |

### Otimizadores e treinamento (Otimização)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| Adam e AdamW | 2014, 2017 | suportado | Adam aciona os treinadores de destilação, corpus e LoRA on-policy ([`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift)). AdamW aciona os treinadores LeJEPA e de banco de decisões ([`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift)). |
| Outros otimizadores: AdaGrad, RMSProp, Adafactor, Shampoo/SOAP, otimizadores de 8 bits | 2011–2024; B.4 | parcial | `--optimizer soap` ([`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [#853](https://github.com/goodmai/basalt/pull/853)) treina adaptadores LoRA e foi executado no Gemma 4 12B (NLL em held-out 5.954 → 3.010 em 20 passos). AdaGrad, RMSProp e Adafactor vêm incluídos no [MLXOptimizers](https://github.com/ml-explore/mlx-swift/blob/0.33.0/Source/MLXOptimizers/Optimizers.swift), mas o basalt não os constrói. Nenhuma evidência encontrada para Shampoo isolado ou estados de 8 bits. |
| Muon e MuonClip (Newton–Schulz, QK-Clip) | 2024–2025; B.4 | suportado | `--optimizer muon` executa Matched-RMS Muon com Newton–Schulz ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [#840](https://github.com/goodmai/basalt/pull/840), [#853](https://github.com/goodmai/basalt/pull/853)) nos treinadores de adaptadores (Gemma 4 12B NLL em held-out 5.954 → 3.530 em 20 passos). `--optimizer muonclip` descongela QK-norms (ou `q_proj`/`k_proj` densos em modelos sem QK-norm) e aplica QK-Clip por passo ([`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`QKClipController+AdapterSupport.swift`](../../Sources/BasaltInference/Training/QKClipController+AdapterSupport.swift), [#998](https://github.com/goodmai/basalt/issues/998)), registrando curvas `maxLogit` pré-recorte por passo em `adapter_provenance.json`; em `mlx-community/gemma-4-e2b-it-4bit` (16 passos, `lr=1e-3`), `--optimizer muonclip --qk-clip-tau 11.3` reduziu a NLL em held-out de 5.799 → 1.973 (com QK-norms descongeladas, vs 1.719 sem recorte e 2.326 para Muon apenas com LoRA) enquanto recortava os logits de volta para τ a cada passo (`maxLogit` pré-recorte: passo 0 `20.25` → passos 3–15 `11.47–12.24`, vs pico sem recorte `22.63`). |
| LoRA | 2021 | suportado | `--adapter name=dir` ([#179](https://github.com/goodmai/basalt/issues/179)), `models distill`, MCP `train_experts` e importação PEFT com exportação fundida ([#675](https://github.com/goodmai/basalt/issues/675)) |
| QLoRA: LoRA sobre uma base quantizada | 2023 | suportado | Adaptadores treinam e servem sobre bases de 4 bits, mxfp4 e nvfp4 ([#746](https://github.com/goodmai/basalt/issues/746), [#675](https://github.com/goodmai/basalt/issues/675)). |
| Destilação de conhecimento e destilação de raciocínio em modelos densos (R1) | 2015, 2025 | suportado | `basalt models distill` a partir de um professor via API, com KD em nível de sequência e KL reversa `--on-policy` ([comandos](../commands.md), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)) |
| RLHF com PPO (InstructGPT) | 2017, 2022 | ainda não | Nenhuma evidência encontrada. |
| DPO | 2023; B.11 | suportado | `basalt models train --dpo-pairs` treina um LoRA com DPO offline ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [#840](https://github.com/goodmai/basalt/pull/840)). No Gemma 4 12B, 4 passos elevaram a margem de preferência de 0 para 4.74. Uma perda no formato DPO também é executada via MCP `train_experts` ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO | 2024; B.11 | parcial | `basalt models train --grpo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [#840](https://github.com/goodmai/basalt/pull/840)) aplica atualizações relativas ao grupo com recorte estilo PPO, verificadas em uma fixture minúscula. A execução no Gemma 4 12B resolveu todos os rollouts aritméticos, de modo que cada grupo teve vantagem zero e nenhuma atualização foi aplicada ([#822](https://github.com/goodmai/basalt/issues/822)). |
| RL com recompensas verificáveis (DeepSeek-R1-Zero) | 2025 | parcial | `train_experts` mantém apenas as respostas que o verificador aceita, treina um LoRA e reverte caso a KL ou a PPL em held-out regrida ([`MLXInferenceEngine+LabTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabTrain.swift), [ferramentas de pesquisa](../research-tools.md#self-training-train_experts)). Atualizações de gradiente de política sobre recompensas verificáveis existem via `--grpo`, mas ainda não alteraram pesos reais (ver GRPO). |
| Cadeia de pensamento (chain-of-thought), modos de pensamento e computação em tempo de teste | 2022, 2025 | suportado | `--reasoning-effort`, orçamentos de pensamento ([`ThinkingSplitter.swift`](../../Sources/BasaltInference/ThinkingSplitter.swift)) e `--experimental-adaptive-thinking-budget` ([#41](https://github.com/goodmai/basalt/issues/41)) |
| Treinamento paralelo de dados, tensor e pipeline (ZeRO, Megatron, DDP) | 2019 | parcial | [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) e [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564)) não são referenciados fora de `Distributed/`. |
| Pré-treinamento em FP8 e DualPipe (DeepSeek-V3) | 2024 | fora de escopo | GPUs da Apple não possuem aritmética FP8, e DualPipe é comunicação de pré-treinamento multinó. |
| Passo backward corrigido do FlashAttention em BF16 (submissão ICLR 2027) | 2027 | ainda não | Nenhuma evidência encontrada. O basalt treina adaptadores por meio do MLX SDPA. |

### Quantização e compressão

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| Pesos NF4 (do QLoRA) | 2023 | suportado | `models convert --quantize nf4:32`, experimental ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [#357](https://github.com/goodmai/basalt/issues/357)) |
| Pesos ternários, BitNet b1.58 | 2024 | suportado | `bitnet_b1_58` está registrado ([`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)). O Bonsai 2 27B ternário executa em 7.4 GB ([`PrismHadamard.swift`](../../Sources/BasaltInference/PrismHadamard.swift), [modelos](../models.md)). |
| FP8 e MXFP8 | 2024 | parcial | Camadas FP8 do ModelOpt são importadas como 8 bits afim, e FP8 por canal é recusado ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)). LoRA executa sobre bases mxfp8 ([#675](https://github.com/goodmai/basalt/issues/675)). Não há aritmética FP8. |
| MXFP4 (nativo no Kimi K3) | 2026 | suportado | alvos `mxfp4` e `macaq:mxfp4` ([`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift)) |
| NVFP4 (Nemotron 3 Nano) | 2025 | suportado | `models convert --to nvfp4` e importação ModelOpt sem perdas ([#677](https://github.com/goodmai/basalt/issues/677)) |
| Treinamento consciente de quantização (QAT) e de baixa precisão | 2024 | parcial | Há um núcleo de quantização simulada (fake-quant) via STE, [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) ([#616](https://github.com/goodmai/basalt/issues/616)), mas a CLI recusa conversão QAT ([CHANGELOG 0.13.0](../../CHANGELOG.md)). Checkpoints QAT existentes, como Gemma 4 QAT, funcionam. |
| Poda com saliência de segunda ordem (OBD, OBS) | 1990, 1993 | parcial | O núcleo de compensação OBR [`OBRAndSharedBasisMoE.swift`](../../Sources/BasaltInference/Quantization/OBRAndSharedBasisMoE.swift) ([#552](https://github.com/goodmai/basalt/issues/552)) não possui caso em `QuantizationTarget`. |

### Cache KV e contexto longo

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| Quantização de cache KV e zonas exatas (economizando KV global) | 2024–2026 | suportado | `--kv-bits 4|8|auto|k8v4` com `--kv-zones` ([`ZonedKVCache.swift`](../../Sources/BasaltInference/ZonedKVCache.swift), [comandos](../commands.md)). `turbo*`, `polar4` e `kvarn` são experimentais. |
| Memória KV paginada (vLLM PagedAttention) | 2023 | parcial | Compartilhamento de KV em árvore de prefixos ([`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift)) e KV em lote (`--batch-slots`, [`BatchKVCache.swift`](../../Sources/BasaltInference/BatchKVCache.swift)). Não há alocador paginado em blocos. |
| Ring Attention entre dispositivos | 2023 | ainda não | Nenhuma evidência encontrada. |
| Sensibilidade de fase da compressão de KV em blocos (submissão ICLR 2027) | 2027 | parcial | Existem KV zoneado por grupo e execuções de passkey em múltiplas profundidades (`--kv-zones`). Nada analisa a fase dos tokens em relação aos limites dos blocos de compressão. |

### Decodificação especulativa, multitoken e por difusão

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| Decodificação especulativa: rascunho e verificação | 2023–2026 | suportado | Busca no prompt com `--speculative-lookup` ([`PromptLookupTokenIterator.swift`](../../Sources/BasaltInference/PromptLookupTokenIterator.swift), [#239](https://github.com/goodmai/basalt/issues/239), [#265](https://github.com/goodmai/basalt/issues/265)) e `--speculative-recycling` |
| Cabeças de predição multitoken, incluindo o gerador de rascunho MTP recursivo (Nemotron 3.5) | 2024, 2026 | suportado | `--mtp` ([`MTPSidecar.swift`](../../Sources/BasaltInference/MTPSidecar.swift)) cobre Qwen 3.5/3.8 MTP ([`Qwen35MTP.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35MTP.swift)), o gerador de rascunho Nemotron ([`NemotronLightningMTP.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningMTP.swift)) e Inkling 2 DSpark ([#728](https://github.com/goodmai/basalt/issues/728)). O gerador de rascunho Gemma 4 do fork ([`Gemma4Assistant.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4Assistant.swift)) não está conectado. |
| LMs de difusão discreta mascarada (D3PM, SEDD, MDLM, LLaDA, Dream, Mercury) | 2021–2025; B.10 | suportado | LLaDA-8B (`llada`, [`LLaDAModel.swift`](../../Sources/BasaltInference/Models/LLaDA/LLaDAModel.swift)) executa com pesos reais sob `--experimental-dllm` por meio do executor Fast-dLLM ([`FastDLLMRunner.swift`](../../Sources/BasaltInference/DiffusionLLM/FastDLLMRunner.swift), [#832](https://github.com/goodmai/basalt/pull/832), [#833](https://github.com/goodmai/basalt/pull/833)) com um kernel fundido de atenção de bloco duplo ([#840](https://github.com/goodmai/basalt/pull/840)). Dream e Mercury não são suportados. O `nemotron_labs_diffusion` do fork é acionado apenas em seu caminho autorregressivo. |
| LMs de difusão em laço (LoopMDM, Looped UDLM) e VAR por escala como difusão discreta (WACV 2027) | 2026–2027 | ainda não | Nenhuma evidência encontrada. |

### Codificadores de visão e multimodalidade (Codificador)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| ViT | 2020 | suportado | Torres de VLM ([`Qwen3VL.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Qwen3VL.swift), [`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift)) com um teste em modelo real ([`VisionRealModelTests.swift`](../../Tests/BasaltTests/VisionRealModelTests.swift)) |
| Codificadores contrastivos imagem–texto: CLIP, SigLIP, SigLIP 2 | 2021, 2023, 2025 | parcial | Eles aparecem apenas como torres: CLIP-L dentro do DeepSeek-OCR ([`DeepSeekOCR.swift`](../../Sources/BasaltInference/DeepSeekOCR.swift)) e SigLIP dentro do PaliGemma e Idefics3 ([`Paligemma.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Paligemma.swift)). Não há endpoint de embedding imagem–texto ou zero-shot, nem treinamento contrastivo. |
| MAE e DINO / DINOv2 / DINOv3 | 2021–2025 | ainda não | Nenhuma evidência encontrada. |
| Família JEPA: I-JEPA, V-JEPA 2, LeJEPA | 2023–2026 | parcial | `basalt models train-jepa` treina um LoRA e projetor LeJEPA em texto multivisão ([`LeJEPALoss.swift`](../../Sources/BasaltInference/LeJEPALoss.swift), [comandos](../commands.md)). Não há JEPA de imagem ou vídeo. |
| LLMs multimodais nativos com RoPE multimodal/3D (Llama 4 early fusion, Qwen-VL M-RoPE, Kimi K2.5) | 2024–2026 | suportado | Famílias MLXVLM gemma4, qwen3_5, qwen3_vl, mistral3 e muse_glimmer. O `mrope_section` do Qwen3.8 é tratado no fork. O OCR executa em DeepSeek-OCR-2 e PaddleOCR-VL. Vídeo utiliza [`Fractional3DMultimodalRoPE.swift`](../../Sources/BasaltInference/Video/Fractional3DMultimodalRoPE.swift). |

### Fala e áudio full-duplex (STT / TTS / STS)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| CTC | 2006; B.12 | parcial | Um núcleo de alinhamento forçado CTC (`Qwen3CTCAlignerCore` em [`SpeechEnhancementAndAligner.swift`](../../Sources/BasaltInference/Speech/SpeechEnhancementAndAligner.swift)) sem endpoint |
| RNN-Transducer e TDT | 2012, 2023; B.12 | ainda não | O Nemotron 3.5 Transcribe decodifica com seu LLM, não com uma cabeça transducer. |
| Codificador Conformer e LLM de áudio com diarização (Conformer, SALM / Voxtral, Nemotron 3.5 Transcribe) | 2020, 2025–2026; B.2 | suportado | O Nemotron 3.5 Transcribe combina um codificador Conformer ([`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)), um diarizador Sortformer ([`NemotronTranscribeDiarizer.swift`](../../Sources/BasaltInference/NemotronTranscribeDiarizer.swift)) e um LLM Nemotron-H por trás de `/v1/audio/transcriptions` ([#230](https://github.com/goodmai/basalt/issues/230)). Ele possui um teste em modelo real ([`NemotronTranscribeTests.swift`](../../Tests/BasaltTests/NemotronTranscribeTests.swift)). |
| Whisper e ASR rápido (Parakeet-TDT, Canary, SenseVoice, GigaAM, Voxtral Realtime) | 2022–2026 | suportado | `/v1/audio/transcriptions` roteia Whisper (`whisper`, [`Speech/Whisper`](../../Sources/BasaltInference/Speech/Whisper/), [#838](https://github.com/goodmai/basalt/pull/838)) e Parakeet-TDT ([`Speech/Parakeet`](../../Sources/BasaltInference/Speech/Parakeet/), [#839](https://github.com/goodmai/basalt/pull/839)) por meio de `SpeechRecognitionModel`, medidos em pesos reais em [#818](https://github.com/goodmai/basalt/issues/818). Repositórios Whisper da mlx-community ainda precisam de um `tokenizer.json` ([#851](https://github.com/goodmai/basalt/issues/851)). Canary, SenseVoice, GigaAM e Voxtral Realtime não são suportados. |
| Codificadores de fala autossupervisionados (wav2vec 2.0, HuBERT, WavLM) | 2019–2021 | ainda não | Nenhuma evidência encontrada. |
| Modelos de forma de onda autorregressivos e baseados em fluxo (WaveNet, RealNVP, Glow, WaveGlow) | 2016–2018 | ainda não | Nenhuma evidência encontrada. |
| Vocoder treinado com GAN ou decodificador de codec (HiFi-GAN, DAC) | 2020, 2023 | suportado | O ZONOS3-Mini decodifica com um decodificador no estilo DAC ([`Zonos3MiniCodec.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniCodec.swift), [`Zonos3MiniTests.swift`](../../Tests/BasaltTests/Zonos3MiniTests.swift)). Os módulos iSTFTNet e Vocos nos demais backends de TTS são esqueletos (scaffolds). |
| TTS não autorregressivo com preditor de duração (FastSpeech, VITS, Kokoro) | 2019, 2021, 2025 | parcial | O módulo Kokoro-82M ([`KokoroMLXSynthesizer.swift`](../../Sources/BasaltInference/TTS/KokoroMLXSynthesizer.swift)) carrega apenas pesos cuja chave e forma correspondem a um esqueleto inicializado com semente ([`TTSAudioConditioning.swift`](../../Sources/BasaltInference/TTS/TTSAudioConditioning.swift)). Nenhum teste de paridade encontrado. |
| Codecs neurais RVQ (SoundStream, EnCodec, Mimi) e Pocket TTS construído sobre Mimi | 2021–2026; B.12 | parcial | Módulos de codec no estilo Mimi e SNAC partem de uma inicialização `.tiny` aleatória ([`StreamingAudioCodecs.swift`](../../Sources/BasaltInference/Speech/StreamingAudioCodecs.swift)). `PocketTTSSynthesizer` é um placeholder que mapeia caracteres para códigos por meio de um embedding aleatório ([`SopranoAndPocketSynthesizers.swift`](../../Sources/BasaltInference/Speech/SopranoAndPocketSynthesizers.swift)). |
| Codebooks FSQ (CosyVoice 3) | 2025; B.12 | suportado | O ZONOS3-Mini usa um DAC multicabeça FSQ de 32 codebooks ([#525](https://github.com/goodmai/basalt/issues/525), [#527](https://github.com/goodmai/basalt/issues/527)). |
| TTS por modelo de linguagem de codec (VALL-E, Fish-Speech, Qwen3-TTS) | 2023–2026 | suportado | O ZONOS3-Mini executa um backbone Llama de 1.6B sobre tokens de codec a RTF 0.23–0.26 ([`Zonos3MiniLM.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniLM.swift), [#527](https://github.com/goodmai/basalt/issues/527)). O módulo Qwen3-TTS ([`Qwen3TTSSynthesizer.swift`](../../Sources/BasaltInference/TTS/Qwen3TTSSynthesizer.swift)) é um esqueleto (scaffold). |
| TTS por flow-matching (F5-TTS, CosyVoice 3) | 2024–2025 | parcial | [`CosyVoice3Modules.swift`](../../Sources/BasaltInference/TTS/CosyVoice3Modules.swift) é um esqueleto inicializado com semente que carrega pesos no modo melhor esforço (best-effort). |
| LM de fala full-duplex (Moshi com Mimi) | 2024; B.12 | parcial | O executor de sessão duplex LFM2.5-Audio não carrega pesos ([`LFM25AudioSessionRunner.swift`](../../Sources/BasaltInference/Speech/LFM25AudioSessionRunner.swift)). A voz viva-voz (hands-free) do aplicativo Mac é uma cascata de SpeechAnalyzer, LLM e TTS ([#604](https://github.com/goodmai/basalt/issues/604)). |
| Duplex condicionado por persona, duplex com chamadas de ferramentas e Omni Thinker–Talker (PersonaPlex, NemotronLabs VoiceChat, Qwen-Omni) | 2025–2026; B.12 | ainda não | Nenhuma evidência encontrada. |
### Geração de imagem e vídeo (Difusão / Vídeo)

Os backends de imagem e vídeo são roteados (`/v1/images/*`, `/v1/videos/*` em [`RESTServer.swift`](../../Sources/BasaltServer/REST/RESTServer.swift)). Cada um constrói um esqueleto com semente fixa e copia apenas os safetensors cuja chave e formato correspondem ([`ImageRunnerCore.swift`](../../Sources/BasaltInference/Image/ImageRunnerCore.swift), [`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift)). O condicionamento de texto para imagem é um embedder de hash de Fourier ([`SharedTextEncoderBridge.swift`](../../Sources/BasaltInference/Image/SharedTextEncoderBridge.swift)). Nenhum teste de paridade com checkpoint real foi encontrado, portanto esses mecanismos são classificados como parciais.

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| VAE | 2013 | parcial | Decodificadores VAE nos esqueletos (scaffolds) de imagem e vídeo ([`Causal3DVAE.swift`](../../Sources/BasaltInference/Video/Causal3DVAE.swift)) |
| GAN | 2014 | parcial | Apenas inferência, de decodificadores treinados com GAN, como o ZONOS3 DAC. Sem treinamento adversarial. |
| DDPM, DDIM, Score SDE e EDM | 2015–2022 | ainda não | Nenhuma predição de ε ou amostrador DDIM encontrado. Os amostradores integram um campo de velocidade. |
| Classifier-free guidance | 2022 | suportado | ZONOS3 usa CFG 1.5 ([`Zonos3MiniSampling.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniSampling.swift), [#527](https://github.com/goodmai/basalt/issues/527)). Os esqueletos de imagem e vídeo também aceitam uma escala de orientação (guidance scale). |
| Difusão latente com um DiT e adaLN-Zero (LDM, DiT) | 2021–2022 | parcial | [`ImageDiTModules.swift`](../../Sources/BasaltInference/Image/ImageDiTModules.swift) e [`PixelDiTModules.swift`](../../Sources/BasaltInference/Image/PixelDiTModules.swift) (esqueleto) |
| Rectified flow e flow matching | 2022; B.10 | parcial | Amostradores de campo de velocidade em [`S3DiTSynthesizer.swift`](../../Sources/BasaltInference/Image/S3DiTSynthesizer.swift) e [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift) (esqueleto) |
| Blocos MMDiT de fluxo duplo e único, e edição em contexto (SD3, FLUX.1, FLUX.1 Kontext / FLUX.2) | 2024–2025 | parcial | `dualBlocks` e `singleBlocks` em [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift). Edições com imagem de referência passam por `/v1/images/edits` ([`ReferenceImageKVCache.swift`](../../Sources/BasaltInference/Image/ReferenceImageKVCache.swift), [#605](https://github.com/goodmai/basalt/issues/605)) (esqueleto). |
| REPA e o DDT desacoplado | 2024–2026; B.10 | ainda não | Ambos são alinhamento em tempo de treinamento com características do DINOv2. Nenhuma evidência encontrada. |
| DiT de vídeo sobre um VAE 3D causal, incluindo o denoiser de dois especialistas com chaveamento por SNR do Wan 2.2 (CogVideoX, HunyuanVideo, LTX-Video, Wan) | 2024–2025 | parcial | `serve --video-model` e `/v1/videos/generations` ([`PhasedVideoRunnerActor.swift`](../../Sources/BasaltInference/Video/PhasedVideoRunnerActor.swift), [#608](https://github.com/goodmai/basalt/issues/608)–[#611](https://github.com/goodmai/basalt/issues/611)). O DiT de vídeo roteia tokens sobre especialistas genéricos (4 especialistas, top-2), sem chaveamento por SNR ([`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift)). |
| DiT de fluxo duplo áudio–vídeo (LTX-2, LTX-2.5) | 2026 | parcial | Um fluxo de entrada de áudio em [`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift). Diretórios `ltx_2_5_av` são detectados por [`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift) (esqueleto). |

### Tokenização e embeddings

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| Tokenizadores BPE e SentencePiece/Unigram | 2015, 2018 | suportado | Tokenizadores swift-transformers atendem a todos os modelos ([CHANGELOG 0.10.0](../../CHANGELOG.md)). |
| Embeddings contrastivos de texto e recuperação (InfoNCE/CPC, RAG) | 2018, 2020 | parcial | `/v1/embeddings` e `/v1/rerank` ([#178](https://github.com/goodmai/basalt/issues/178)), além do cache semântico LANTERN ([#625](https://github.com/goodmai/basalt/issues/625)). Nenhum índice de recuperação ou pipeline RAG encontrado. |

### Famílias de modelos principais (Tabelas A.2–A.3)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| Famílias já servidas: Qwen3 e Qwen 3.5/3.8, Gemma 4, Nemotron 3/3.5, GLM-4.5, Inkling 2 Mini | 2025–2026 | suportado | Linhas verificadas em [`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift). Testes golden cobrem Gemma 4 26B-A4B, Qwen3.8-27B e nemotron_h. `glm4_moe` vem do fork e não foi verificado. Inkling 2 tem paridade com mlx-lm ([#755](https://github.com/goodmai/basalt/issues/755)). |
| DeepSeek-V3 / R1 | 2024–2025 | suportado | `deepseek_v3` ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)), não verificado no basalt. Com 671B, excede a maioria dos Macs. |
| Kimi K2 | 2025 | parcial | O layout DeepSeek-V3 carrega, mas o tipo de modelo `kimi_k2` não está mapeado. Apenas o seu parser de chamadas de ferramentas (tool-call) existe ([`ToolCallFormat.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLMCommon/Tool/ToolCallFormat.swift)). |
| Llama 4 Scout / Maverick | 2025 | ainda não | Não há tipo de modelo `llama4` na fábrica do fork ([`LLMModelFactory.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/LLMModelFactory.swift)). |
| Modelos de fronteira com atenção esparsa: DeepSeek-V3.2, GLM-5, DeepSeek V4 Pro, Kimi K3, Tencent Hy4 | 2025–2026 | ainda não | Nenhum tipo de modelo para essas famílias. DSA, Gated MLA e iHC existem apenas como mecanismos em fixtures minúsculas ([#864](https://github.com/goodmai/basalt/pull/864)), e CSA/HCA está ausente. KDA e AttnRes existem separadamente (bailing_hybrid, Inkling 2). |

### Runtime adaptativo, artefatos binários e arquiteturas das Ondas 12–17 (`BSL-101..402`)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| Runtime adaptativo, topologia declarativa e `.bslt` RFC-001 (`BSL-101..402`) | 2026–2027 | suportado | `BSL-101` ([`TensorTopologyScanner.swift`](../../Sources/BasaltCore/Topology/TensorTopologyScanner.swift), [`ArchitectureIntrospector.swift`](../../Sources/BasaltCore/Topology/ArchitectureIntrospector.swift), IR exótico `BSL-401`), `BSL-103` ([`UMACapacityPlanner.swift`](../../Sources/BasaltCore/UMA/UMACapacityPlanner.swift), [`MemoryGovernor.swift`](../../Sources/BasaltInference/UMA/MemoryGovernor.swift)), `BSL-201` ([`DynamicGraphAssembler.swift`](../../Sources/BasaltInference/DynamicGraph/DynamicGraphAssembler.swift), [`LazyWeightStore.swift`](../../Sources/BasaltInference/DynamicGraph/LazyWeightStore.swift)), `BSL-202` ([`AdaptiveKVScheduler.swift`](../../Sources/BasaltInference/UMA/AdaptiveKVScheduler.swift)), `BSL-301`/`BSL-302` (`basalt explain`, `basalt lock`, [`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift)) e `BSL-303` (contêiner `.bslt` [RFC-001](../rfc/RFC-001.md) alinhado a 16 KiB em [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Híbridos Qwen4 (`qwen4`, `qwen4_exp`: GDN + QSA, MACaQ, MTP, PLE) | 2026 | suportado | [`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4ExpModel.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpModel.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), [`Qwen4ExpMTP.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpMTP.swift) e kernels Metal fundidos ([`Qwen4Primitives+Fused.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Primitives+Fused.swift)) com paridade MACaQ ([#1205](https://github.com/goodmai/basalt/issues/1205), [#1231](https://github.com/goodmai/basalt/pull/1231), [#1232](https://github.com/goodmai/basalt/pull/1232)). |
| Família Gemma 4 (`gemma4`, `gemma4_unified`, QAT / MACaQ / PLE, MedGemma 2, CellGemma) | 2026 | suportado | `Gemma4Text` / `Gemma4` (janela deslizante 5:1 + p-RoPE 0.25 global, `K=V` [`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift), PLE, `gemma-4-26B-A4B-it-qat-4bit` verificado com golden test, PV-MACaQ 3.2 bpw) além de [`MedGemma2Profile.swift`](../../Sources/BasaltCore/MedGemma/MedGemma2Profile.swift) e [`CellGemmaProfile.swift`](../../Sources/BasaltCore/CellGemma/CellGemmaProfile.swift) ([#645](https://github.com/goodmai/basalt/issues/645), [#1235](https://github.com/goodmai/basalt/pull/1235)). |
| Inkling 2 P1–P3 (`inkling2`, `inkling2_loop`, AttnRes + DSpark + saída de loop) | 2026 | suportado | [`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift), [`Inkling2Checkpoint.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Checkpoint.swift), [`Inkling2DSpark.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2DSpark.swift), [`Inkling2WindowKVCache.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2WindowKVCache.swift) e [`Inkling2LoopExit.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2LoopExit.swift) completando a paridade P1–P3 ([#650](https://github.com/goodmai/basalt/issues/650), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| GigaChat4 e DeepSeek-V1 (`gigachat4`, `deepseek`) | 2026 | suportado | [`GigaChat4Model.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4Model.swift), [`GigaChat4Configuration.swift`](../../Sources/BasaltCore/Models/GigaChat4Configuration.swift), [`GigaChat4AttentionAndMoE.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4AttentionAndMoE.swift) ([#894](https://github.com/goodmai/basalt/issues/894)) e `DeepSeek-MoE v1` (`deepseek`, [#896](https://github.com/goodmai/basalt/issues/896), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Granite Docling V2 e DeepSeek-VL2 + Unlimited-SVG | 2026 | suportado | [`GraniteDoclingModel.swift`](../../Sources/BasaltInference/Models/GraniteDocling/GraniteDoclingModel.swift) (`granite_docling_v2`, [`OCRRecipe.swift`](../../Sources/BasaltCore/OCR/OCRRecipe.swift)) e [`DeepseekVLV2Model.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2Model.swift) com validação limitada de Unlimited-SVG (`SVGStreamSanityHarness` / `SVGStreamValidator` em [`DeepseekVLV2DeepEncoder.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2DeepEncoder.swift), [#1235](https://github.com/goodmai/basalt/pull/1235)). |

### Fechamentos com pesos reais das Ondas 12–13 e `v0.18.0` (2026–2027)

| Mecanismo / tipo de modelo | Capítulo (ano) | Status no basalt | Onde no basalt |
|---|---|---|---|
| `Ideogram-4.6-dev` e `Kandinsky-ImageSR-2.0` (`ideogram_4_6`, `kandinsky_sr2`) | 2026 | suportado | `Ideogram46Model` / `Ideogram46Synthesizer` com codificador de texto Qwen3-VL e paridade com o VAE do Flux2 ([`Ideogram46Model.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Model.swift), [`Ideogram46Synthesizer.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Synthesizer.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1275](https://github.com/goodmai/basalt/pull/1275), [#1289](https://github.com/goodmai/basalt/pull/1289)) e `KandinskyImageSR2Model` / `KandinskyImageSR2Loader` com roteamento de VAE de diffusers e checkpoint unificado ([`KandinskyImageSR2Model.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Model.swift), [`KandinskyImageSR2Loader.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Loader.swift), [#1259](https://github.com/goodmai/basalt/issues/1259), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1285](https://github.com/goodmai/basalt/pull/1285)). |
| `LTX-2.5` (AV-DiT de 48 camadas + VAE 3D) e `Magenta-RT3` (`ltx_2_5_av`, `magenta_realtime_3`) | 2026 | suportado | `LTX25RealTransformer` de 48 camadas com pesos reais + `LTX25RealVideoVAE` ([`LTX25RealTransformer.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealTransformer.swift), [`LTX25RealVideoVAE.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealVideoVAE.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1279](https://github.com/goodmai/basalt/pull/1279), [#1289](https://github.com/goodmai/basalt/pull/1289)) e geração de áudio em streaming `Magenta-Realtime-3` ([`MagentaRealtime3Blocks.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Blocks.swift), [`MagentaRealtime3Checkpoint.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Checkpoint.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| `Mirage` e `Theta-3B` (`mirage`, `theta`) | 2026 | suportado | Carregador de pesos reais `Mirage` com tokenizador `.cact`, visão `level_memory`/letterbox/pré-norma densa e paridade `HadamardMLP` ([`MirageDecoder.swift`](../../Sources/BasaltInference/Models/Mirage/MirageDecoder.swift), [`MirageCheckpoint.swift`](../../Sources/BasaltInference/Models/Mirage/MirageCheckpoint.swift), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1288](https://github.com/goodmai/basalt/pull/1288)), além de paridade em tarefa real do `Theta-3B` ([`ThetaModel.swift`](../../Sources/BasaltInference/Models/Theta/ThetaModel.swift), [`ThetaAutoEncoder.swift`](../../Sources/BasaltInference/Models/Theta/ThetaAutoEncoder.swift), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| Segmentação de visão, pose 3D e modelos fundacionais neurais (`SAM3`, `SAM3DBody`, `UniversalBrain`) | 2026 | suportado | `facebook/sam3` com transposição de convolução OIHW ([`SAM3MaskDecoder.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3MaskDecoder.swift), [`SAM3Loader.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3Loader.swift)), `sam-3d-body-dinov3` ([`SAM3DBodyConfiguration.swift`](../../Sources/BasaltCore/Models/SAM3DBodyConfiguration.swift)) e `universal-brain-base` ([`UniversalBrainBaseModel.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseModel.swift), [`UniversalBrainBaseLoader.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseLoader.swift)) fechamentos com pesos reais ([#1260](https://github.com/goodmai/basalt/issues/1260), [#1271](https://github.com/goodmai/basalt/pull/1271), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1279](https://github.com/goodmai/basalt/pull/1279), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| LM autorregressivo latente hierárquico `PHOTON` (`photon`) | 2026 | suportado | Níveis U-Net hierárquicos com QK-Norm opcional para upcycling de Qwen3, `recGen` com `L=1`, ida e volta (round-trip) de cache esparso e inicialização de ponte ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)). |
| PromptCache do `Qwen4-35B-A3B` + `Model X-Ray (Glass-Box)`, kernel Metal fundido de flip `MACaQ` e `TS Solver v3 95%` | 2026 | suportado | Reuso de PromptCache do `Qwen4-35B-A3B` e `ForwardProbe` do `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287)); kernel Metal fundido de flip do `MACaQ`, aceitação invariante à escala, empates E2M1, destransformação GGUF MoE 3D e fallback W4A4/W4A8 ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)); e **TS Solver v3 95%** (95.00% de domínio em 7 categorias `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |

**Total (atualizado até as Ondas 12–17 e `v0.18.0`, 2026-12-11): 132 linhas — suportado 69, parcial 41, ainda não 18, fora de escopo 4.**
## **Bibliografia**

A bibliografia inclui **445 fontes primárias numeradas individualmente** (publicações científicas, monografias fundamentais e repositórios abertos para o período de 1958–2027), organizadas cronologicamente:

> 1. Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. *Psychological Review*, 65(6), 386–408.82  
> 2. von Neumann, J. (1958). *The Computer and the Brain*. Yale University Press.  
> 3. Hubel, D. H., & Wiesel, T. N. (1959). Receptive fields of single neurones in the cat's striate cortex. *The Journal of Physiology*, 148(3), 574–591.86  
> 4. Selfridge, O. G. (1959). Pandemonium: A paradigm for learning. *Proceedings of the Symposium on Mechanisation of Thought Processes*, HMSO, 511–529.87  
> 5. Samuel, A. L. (1959). Some studies in machine learning using the game of checkers. *IBM Journal of Research and Development*, 3(3), 210–229.  
> 6. Widrow, B., & Hoff, M. E. (1960). Adaptive switching circuits (ADALINE & LMS). *IRE WESCON Convention Record*, Part 4, 96–104.88  
> 7. Kelley, H. J. (1960). Gradient theory of optimal flight paths. *ARS Journal*, 30(10), 947–954.7  
> 8. Steinbuch, K. (1961). Die Lernmatrix. *Kybernetik*, 1(1), 36–45.91  
> 9. Caianiello, E. R. (1961). Outline of a theory of thought-processes and thinking machines. *Journal of Theoretical Biology*, 1(2), 204–235.  
> 10. Novikoff, A. B. J. (1962). On convergence proofs on perceptrons. *Proceedings of the Symposium on the Mathematical Theory of Automata*, 12, 615–622.92  
> 11. Rosenblatt, F. (1962). *Principles of Neurodynamics: Perceptrons and the Theory of Brain Mechanisms*. Spartan Books.  
> 12. Widrow, B. (1962). Generalization and information storage in networks of adaline "neurons" (MADALINE). *Self-Organizing Systems*, Spartan Books, 435–461.  
> 13. Block, H. D. (1962). The perceptron: A model for brain functioning. I. *Reviews of Modern Physics*, 34(1), 123–135.94  
> 14. Hubel, D. H., & Wiesel, T. N. (1962). Receptive fields, binocular interaction and functional architecture in the cat's visual cortex. *The Journal of Physiology*, 160(1), 106–154.96  
> 15. Vapnik, V. N., & Lerner, A. Y. (1963). Pattern recognition using generalized portraits. *Avtomatika i Telemekhanika*, 24(6), 774–780.98  
> 16. Steinbuch, K., & Piske, U. A. W. (1963). Learning matrices and their applications. *IEEE Transactions on Electronic Computers*, EC-12(6), 846–862.  
> 17. Dreyfus, S. E. (1962/1963). Variational problems with inequality constraints. *Journal of Mathematical Analysis and Applications*, 4(2), 297–308.7  
> 18. Polyak, B. T. (1964). Some methods of speeding up the convergence of iteration methods (Heavy-Ball Momentum). *USSR Computational Mathematics and Mathematical Physics*, 4(5), 1–17.100  
> 19. Aizerman, M. A., Braverman, E. M., & Rozonoer, L. I. (1964). Theoretical foundations of the potential function method in pattern recognition learning. *Automation and Remote Control*, 25, 821–837.20  
> 20. Wengert, R. E. (1964). A simple automatic derivative evaluation program. *Communications of the ACM*, 7(8), 463–464.  
> 21. Ivakhnenko, A. G., & Lapa, V. G. (1965). *Cybernetic Predicting Devices* (Кибернетические предсказывающие устройства). Наукова думка.7  
> 22. Cover, T. M. (1965). Geometrical and statistical properties of systems of linear inequalities with applications in pattern recognition. *IEEE Transactions on Electronic Computers*, EC-14(3), 326–334.  
> 23. Nilsson, N. J. (1965). *Learning Machines: Foundations of Trainable Pattern-Classifying Systems*. McGraw-Hill.88  
> 24. Ho, Y.-C., & Kashyap, R. L. (1965). An algorithm for linear inequalities and its applications. *IEEE Transactions on Electronic Computers*, EC-14(5), 683–688.  
> 25. Tsypkin, Y. Z. (1966). Adaptation, training and self-organization in automatic systems. *Avtomatika i Telemekhanika*, 27(1), 23–61.106  
> 26. Braverman, E. M. (1966). The method of potential functions in the problem of training machines to recognize patterns without a teacher. *Avtomatika i Telemekhanika*, 27(10), 100–121.103  
> 27. Fogel, L. J., Owens, A. J., & Walsh, M. J. (1966). *Artificial Intelligence through Simulated Evolution*. John Wiley & Sons.  
> 28. Amari, S.-I. (1967). A theory of adaptive pattern classifiers. *IEEE Transactions on Electronic Computers*, EC-16(3), 299–307.21  
> 29. Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.  
> 30. Sinkhorn, R., & Knopp, P. (1967). Concerning nonnegative matrices and doubly stochastic matrices. *Pacific Journal of Mathematics*, 21(2), 343–348.61  
> 31. Ivakhnenko, A. G. (1968). The group method of data handling — a rival of the method of stochastic approximation. *Soviet Automatic Control*, 13(3), 43–55.104  
> 32. Grossberg, S. (1968). Some nonlinear networks capable of learning a spatial pattern of arbitrary complexity. *PNAS*, 59(2), 368–372.109  
> 33. Vapnik, V. N., & Chervonenkis, A. Y. (1968). On the uniform convergence of relative frequencies of events to their probabilities. *Doklady Akademii Nauk SSSR*, 181(4), 781–783.  
> 34. Minsky, M., & Papert, S. (1969). *Perceptrons: An Introduction to Computational Geometry*. MIT Press.82  
> 35. Bryson, A. E., & Ho, Y.-C. (1969). *Applied Optimal Control: Optimization, Estimation, and Control*. Blaisdell Publishing.7  
> 36. Fukushima, K. (1969). Visual feature extraction by a multilayered network of analog threshold elements. *IEEE Transactions on Systems Science and Cybernetics*, 5(4), 322–333.85  
> 37. Linnainmaa, S. (1970). *The representation of the cumulative rounding error of an algorithm as a Taylor expansion of the local rounding errors*. Master's Thesis, University of Helsinki.113  
> 38. Goldfarb, D. (1970). A family of variable-metric methods derived by variational means (BFGS). *Mathematics of Computation*, 24(109), 23–26.  
> 39. Ivakhnenko, A. G. (1970). Heuristic self-organization in problems of engineering cybernetics. *Automatica*, 6(2), 207–219.115  
> 40. Ivakhnenko, A. G. (1971). Polynomial theory of complex systems. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-1(4), 364–378.115  
> 41. Marr, D. (1971). Simple memory: A theory for archicortex. *Philosophical Transactions of the Royal Society of London B*, 262(841), 23–81.7  
> 42. Amari, S.-I. (1972). Learning patterns and pattern sequences by self-organizing nets of threshold elements. *IEEE Transactions on Computers*, C-21(11), 1197–1206.115  
> 43. Kohonen, T. (1972). Correlation matrix memories. *IEEE Transactions on Computers*, C-21(4), 353–359.118  
> 44. Anderson, J. A. (1972). A simple neural network generating an interactive memory. *Mathematical Biosciences*, 14(3–4), 197–220.  
> 45. Nakano, K. (1972). Associatron — A model of associative memory. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-2(3), 380–388.7  
> 46. Wilson, H. R., & Cowan, J. D. (1972). Excitatory and inhibitory interactions in localized populations of model neurons. *Biophysical Journal*, 12(1), 1–24.119  
> 47. von der Malsburg, C. (1973). Self-organization of orientation sensitive cells in the striate cortex. *Kybernetik*, 14(2), 85–100.123  
> 48. Grossberg, S. (1973). Contour enhancement, short term memory, and constancies in reverberating neural networks. *Studies in Applied Mathematics*, 52(3), 213–257.109  
> 49. Wilson, H. R., & Cowan, J. D. (1973). A mathematical theory of the functional dynamics of cortical and thalamic nervous tissue. *Kybernetik*, 13(2), 55–80.125  
> 50. Werbos, P. J. (1974). *Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences*. PhD Thesis, Harvard University.123  
> 51. Little, W. A. (1974). The existence of persistent states in the brain. *Mathematical Biosciences*, 19(1–2), 101–120.127  
> 52. Fukushima, K. (1975). Cognitron: A self-organizing multilayered neural network. *Biological Cybernetics*, 20(3–4), 121–136.86  
> 53. Albus, J. S. (1975). A new approach to manipulator control: The cerebellar model articulation controller (CMAC). *Transactions of the ASME, Journal of Dynamic Systems, Measurement, and Control*, 97(3), 220–227.130  
> 54. Sherrington, D., & Kirkpatrick, S. (1975). Solvable model of a spin-glass. *Physical Review Letters*, 35(26), 1792–1796.  
> 55. Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.  
> 56. Linnainmaa, S. (1976). Taylor expansion of the accumulated rounding error. *BIT Numerical Mathematics*, 16(2), 146–160.23  
> 57. Grossberg, S. (1976). Adaptive pattern classification and universal recoding: I & II. *Biological Cybernetics*, 23, 121–134 & 187–202.89  
> 58. Willshaw, D. J., & von der Malsburg, C. (1976). How patterned neural connections can be set up by self-organization. *Proceedings of the Royal Society of London B*, 194(1117), 431–445.  
> 59. Anderson, J. A., Silverstein, J. W., Ritz, S. A., & Jones, R. S. (1977). Distinctive features, categorical perception, and probability learning: Some applications of a neural model (BSB). *Psychological Review*, 84(5), 413–451.122  
> 60. Amari, S.-I. (1977). Dynamics of pattern formation in lateral-inhibition type neural fields. *Biological Cybernetics*, 27(2), 77–87.124  
> 61. Kohonen, T. (1977). *Associative Memory: A System-Theoretical Approach*. Springer-Verlag.  
> 62. Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *JRSS: Series B*, 39(1), 1–38.  
> 63. Little, W. A., & Shaw, G. L. (1978). Analytic study of the memory storage capacity of a neural network. *Mathematical Biosciences*, 39(3–4), 281–290.127  
> 64. Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6(2), 461–464.  
> 65. Grossberg, S. (1978). A theory of human memory: Self-organization and performance of sensory-motor codes, maps, and plans. *Progress in Theoretical Biology*, 5, 233–374.  
> 66. Fukushima, K. (1979). Improved Cognitron with r.m.s.-type synapses. *Biological Cybernetics*, 32, 97–108.129  
> 67. Fukushima, K. (1979). Neural network model for a mechanism of pattern recognition unaffected by shift in position — Neocognitron (in Japanese). *Transactions of the IECE of Japan*, J62-A(10), 658–665.86  
> 68. Cooper, L. N., Liberman, F., & Oja, E. (1979). A theory for the acquisition and loss of neuron specificity in visual cortex. *Biological Cybernetics*, 33(1), 9–28.  
> 69. Fukushima, K. (1980). Neocognitron: A self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position. *Biological Cybernetics*, 36(4), 193–202.129  
> 70. Grossberg, S. (1980). How does a brain build a cognitive code? *Psychological Review*, 87(1), 1–51.  
> 71. Baur, W., & Strassen, V. (1983/1980). The complexity of partial derivatives. *Theoretical Computer Science*, 22(3), 317–330.114  
> 72. Hinton, G. E., & Anderson, J. A. (Eds.). (1981). *Parallel Models of Associative Memory*. Lawrence Erlbaum Associates.  
> 73. McClelland, J. L., & Rumelhart, D. E. (1981). An interactive activation model of context effects in letter perception: Part 1\. *Psychological Review*, 88(5), 375–407.  
> 74. Barto, A. G., Sutton, R. S., & Brouwer, P. S. (1981). Associative search network: A reinforcement learning associative memory. *Biological Cybernetics*, 40(3), 201–211.  
> 75. Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *PNAS*, 79(8), 2554–2558.124  
> 76. Werbos, P. J. (1982). Applications of advances in nonlinear sensitivity analysis. *System Modeling and Optimization (IFIP)*, Springer, 762–770.7  
> 77. Kohonen, T. (1982). Self-organized formation of topologically correct feature maps. *Biological Cybernetics*, 43(1), 59–69.  
> 78. Oja, E. (1982). Simplified neuron model as a principal component analyzer. *Journal of Mathematical Biology*, 15(3), 267–273.  
> 79. Bienenstock, E. L., Cooper, L. N., & Munro, P. W. (1982). Theory for the development of neuron selectivity: Orientation specificity and binocular interaction in visual cortex. *Journal of Neuroscience*, 2(1), 32–48.  
> 80. Marr, D. (1982). *Vision: A Computational Investigation into the Human Representation and Processing of Visual Information*. W. H. Freeman.  
> 81. Nesterov, Y. E. (1983). A method for solving the convex programming problem with convergence rate ![](images/image384.png). *Doklady Akademii Nauk SSSR*, 269(3), 543–547 (*Soviet Math. Dokl.*, 27(2), 372–376).143  
> 82. Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by simulated annealing. *Science*, 220(4598), 671–680.144  
> 83. Barto, A. G., Sutton, R. S., & Anderson, C. W. (1983). Neuronlike adaptive elements that can solve difficult learning control problems. *IEEE TSMC*, SMC-13(5), 834–846.  
> 84. Valiant, L. G. (1984). A theory of the learnable. *Communications of the ACM*, 27(11), 1134–1142.147  
> 85. Hopfield, J. J. (1984). Neurons with graded response have collective computational properties like those of two-state neurons. *PNAS*, 81(10), 3088–3092.  
> 86. Geman, S., & Geman, D. (1984). Stochastic relaxation, Gibbs distributions, and the Bayesian restoration of images. *IEEE TPAMI*, 6(6), 721–741.  
> 87. Kohonen, T. (1984). *Self-Organization and Associative Memory*. Springer-Verlag.  
> 88. Ackley, D. H., Hinton, G. E., & Sejnowski, T. J. (1985). A learning algorithm for Boltzmann machines. *Cognitive Science*, 9(1), 147–169.149  
> 89. LeCun, Y. (1985). Une procédure d'apprentissage pour réseau à seuil asymétrique. *Proceedings of Cognitiva 85*, 599–604.  
> 90. Parker, D. B. (1985). *Learning-Logic*. Technical Report TR-47, Center for Computational Research in Economics and Management Science, MIT.  
> 91. Rumelhart, D. E., & Zipser, D. (1985). Feature discovery by competitive learning. *Cognitive Science*, 9(1), 75–112.  
> 92. Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323(6088), 533–536.115  
> 93. Rumelhart, D. E., McClelland, J. L., & the PDP Research Group. (1986). *Parallel Distributed Processing: Explorations in the Microstructure of Cognition* (Vols. 1 & 2). MIT Press.150  
> 94. Smolensky, P. (1986). Information processing in dynamical systems: Foundations of harmony theory. In *Parallel Distributed Processing* (Vol. 1, pp. 194–281). MIT Press.  
> 95. Jordan, M. I. (1986). *Attractor dynamics and parallelism in a connectionist sequential machine*. Proceedings of the 8th Annual Conference of the Cognitive Science Society, 531–546.  
> 96. Sejnowski, T. J., & Rosenberg, C. R. (1987/1986). Parallel networks that learn to pronounce English text (NETtalk). *Complex Systems*, 1(1), 145–168.  
> 97. Waibel, A., Hanazawa, T., Hinton, G., Shikano, K., & Lang, K. J. (1989/1987). Phoneme recognition using time-delay neural networks (TDNN). *IEEE TASSP*, 37(3), 328–339 (ATR TR-I-0006, 1987).87  
> 98. Hinton, G. E., & Plaut, D. C. (1987). Using fast weights to deblur old memories. *Proceedings of the 9th Annual Conference of the Cognitive Science Society*, 177–186.45  
> 99. Ballard, D. H. (1987). Modular learning in neural networks. *Proceedings of AAAI-87*, 279–284.  
> 100. Carpenter, G. A., & Grossberg, S. (1987). A massively parallel architecture for a self-organizing neural pattern recognition machine (ART 1). *Computer Vision, Graphics, and Image Processing*, 37(1), 54–115.  
> 101. Pineda, F. J. (1987). Generalization of back-propagation to recurrent neural networks. *Physical Review Letters*, 59(19), 2229–2232.  
> 102. Zhang, W., Tanida, J., Itoh, K., & Ichioka, Y. (1988). Shift-invariant pattern recognition neural network and its optical architecture. *Proceedings of Annual Conference of the Japan Society of Applied Physics*, 2147–2151.20  
> 103. Broomhead, D. S., & Lowe, D. (1988). Multivariable functional interpolation and adaptive networks (RBF). *Complex Systems*, 2, 321–355.  
> 104. Sutton, R. S. (1988). Learning to predict by the methods of temporal differences. *Machine Learning*, 3(1), 9–44.  
> 105. Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer perceptrons and singular value decomposition. *Biological Cybernetics*, 59(4–5), 291–294.  
> 106. Kosko, B. (1988). Bidirectional associative memories. *IEEE TSMC*, 18(1), 49–60.  
> 107. LeCun, Y., Boser, B., Denker, J. S., Henderson, D., Howard, R. E., Hubbard, W., & Jackel, L. D. (1989). Backpropagation applied to handwritten zip code recognition. *Neural Computation*, 1(4), 541–551.96  
> 108. Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals, and Systems*, 2(4), 303–314.  
> 109. Hornik, K., Stinchcombe, M., & White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks*, 2(5), 359–366.  
> 110. Williams, R. J., & Zipser, D. (1989). A learning algorithm for continually running fully recurrent neural networks (RTRL). *Neural Computation*, 1(2), 270–280.  
> 111. Watkins, C. J. C. H. (1989). *Learning from Delayed Rewards*. PhD Thesis, King's College, University of Cambridge.  
> 112. Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming*, 45(1–3), 503–528.153  
> 113. Bridle, J. S. (1990/1989). Probabilistic interpretation of feedforward classification network outputs, with relationships to statistical pattern recognition (Softmax). *Neurocomputing*, Springer, 227–236.  
> 114. Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.154  
> 115. Werbos, P. J. (1990). Backpropagation through time: What it does and how to do it. *Proceedings of the IEEE*, 78(10), 1550–1560.  
> 116. LeCun, Y., Denker, J. S., & Solla, S. A. (1990). Optimal brain damage. *NeurIPS*, 2, 598–605.  
> 117. Schmidhuber, J. (1990). Making the world differentiable: On using self-supervised fully recurrent neural networks for dynamic reinforcement learning and planning in non-stationary environments. Technical Report FKI-126-90, TU Munich.7  
> 118. Hansen, L. K., & Salamon, P. (1990). Neural network ensembles. *IEEE TPAMI*, 12(10), 993–1001.  
> 119. Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). Adaptive mixtures of local experts. *Neural Computation*, 3(1), 79–87.156  
> 120. Hochreiter, S. (1991). *Untersuchungen zu dynamischen neuronalen Netzen*. Diploma Thesis, Institut für Informatik, Technische Universität München.7  
> 121. Schmidhuber, J. (1992/1991). Learning to control fast-weight memories: An alternative to dynamic recurrent networks. *Neural Computation*, 4(1), 131–139 (TR FKI-147-91, March 1991).22  
> 122. Kramer, M. A. (1991). Nonlinear principal component analysis using autoassociative neural networks. *AIChE Journal*, 37(2), 233–243.  
> 123. Hertz, J., Krogh, A., & Palmer, R. G. (1991). *Introduction to the Theory of Neural Computation*. Addison-Wesley.  
> 124. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning (REINFORCE). *Machine Learning*, 8(3–4), 229–256.  
> 125. Schmidhuber, J. (1992). Learning complex, extended sequences using the principle of history compression. *Neural Computation*, 4(2), 234–242.22  
> 126. Polyak, B. T., & Juditsky, A. B. (1992). Acceleration of stochastic approximation by averaging. *SIAM Journal on Control and Optimization*, 30(4), 838–855.  
> 127. Krogh, A., & Hertz, J. A. (1992). A simple weight decay can improve generalization. *NeurIPS*, 4, 950–957.  
> 128. Boser, B. E., Guyon, I. M., & Vapnik, V. N. (1992). A training algorithm for optimal margin classifiers. *Proceedings of COLT*, 144–152.  
> 129. Bromley, J., Guyon, I., LeCun, Y., Säckinger, E., & Shah, R. (1993). Signature verification using a "Siamese" time delay neural network. *NeurIPS*, 6, 737–744.  
> 130. Hinton, G. E., & van Camp, D. (1993). Keeping the neural networks simple by minimizing the description length of the weights. *Proceedings of COLT*, 5–13.  
> 131. Barron, A. R. (1993). Universal approximation bounds for superpositions of a sigmoidal function. *IEEE Transactions on Information Theory*, 39(3), 930–945.  
> 132. Hassibi, B., & Stork, D. G. (1993). Second order derivatives for network pruning: Optimal Brain Surgeon. *NeurIPS*, 5, 164–171.  
> 133. Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks*, 5(2), 157–166.  
> 134. Jordan, M. I., & Jacobs, R. A. (1994). Hierarchical mixtures of experts and the EM algorithm. *Neural Computation*, 6(2), 181–214.  
> 135. Pearlmutter, B. A. (1994). Fast exact multiplication by the Hessian. *Neural Computation*, 6(1), 147–160.  
> 136. Haykin, S. (1994). *Neural Networks: A Comprehensive Foundation*. Macmillan / Prentice Hall.  
> 137. Hinton, G. E., Dayan, P., Frey, B. J., & Neal, R. M. (1995). The "wake-sleep" algorithm for unsupervised neural networks. *Science*, 268(5214), 1158–1161.  
> 138. Bell, A. J., & Sejnowski, T. J. (1995). An information-maximization approach to blind separation and blind deconvolution. *Neural Computation*, 7(6), 1129–1159.  
> 139. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.149  
> 140. LeCun, Y., & Bengio, Y. (1995). Convolutional networks for images, speech, and time series. In *The Handbook of Brain Theory and Neural Networks* (pp. 255–258). MIT Press.  
> 141. Bishop, C. M. (1995). *Neural Networks for Pattern Recognition*. Oxford University Press.88  
> 142. Olshausen, B. A., & Field, D. J. (1996). Emergence of simple-cell receptive field properties by learning a sparse code for natural images. *Nature*, 381(6583), 607–609.  
> 143. Neal, R. M. (1996). *Bayesian Learning for Neural Networks*. Lecture Notes in Statistics, Vol. 118, Springer.  
> 144. Goller, C., & Küchler, A. (1996). Learning task-dependent distributed representations by backpropagation through structure. *Proceedings of IEEE ICNN*, 1, 347–352.  
> 145. Ripley, B. D. (1996). *Pattern Recognition and Neural Networks*. Cambridge University Press.  
> 146. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.155  
> 147. Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, 45(11), 2673–2681.  
> 148. Hochreiter, S., & Schmidhuber, J. (1997). Flat minima. *Neural Computation*, 9(1), 1–42.  
> 149. Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting (AdaBoost). *Journal of Computer and System Sciences*, 55(1), 119–139.  
> 150. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition (LeNet-5). *Proceedings of the IEEE*, 86(11), 2278–2324.  
> 151. LeCun, Y., Bottou, L., Orr, G. B., & Müller, K.-R. (1998). Efficient BackProp. In *Neural Networks: Tricks of the Trade* (pp. 9–50). Springer.  
> 152. Amari, S.-I. (1998). Natural gradient works efficiently in learning. *Neural Computation*, 10(2), 251–276.159  
> 153. Sutton, R. S., & Barto, A. G. (1998/2018). *Reinforcement Learning: An Introduction*. MIT Press.152  
> 154. Vapnik, V. N. (1998). *Statistical Learning Theory*. John Wiley & Sons.99  
> 155. Gers, F. A., Schmidhuber, J., & Cummins, F. (1999). Learning to forget: Continual prediction with LSTM. *Proceedings of ICANN*, 2, 850–855.155  
> 156. Lee, D. D., & Seung, H. S. (1999). Learning the parts of objects by non-negative matrix factorization. *Nature*, 401(6755), 788–791.  
> 157. Qian, N. (1999). On the momentum term in gradient descent learning algorithms. *Neural Networks*, 12(1), 145–151.  
> 158. Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM. *Neural Computation*, 12(10), 2451–2471.  
> 159. Gers, F. A., & Schmidhuber, J. (2000). Recurrent nets that time and count (Peephole LSTM). *Proceedings of IEEE IJCNN*, 3, 189–194.  
> 160. Dugas, C., Bengio, Y., Bélisle, F., Nadeau, C., & Garcia, R. (2000). Incorporating second-order functional knowledge for better option pricing (Softplus). *NeurIPS*, 13, 472–478.  
> 161. Tenenbaum, J. B., de Silva, V., & Langford, J. C. (2000). A global geometric framework for nonlinear dimensionality reduction (Isomap). *Science*, 290(5500), 2319–2323.  
> 162. Roweis, S. T., & Saul, L. K. (2000). Nonlinear dimensionality reduction by locally linear embedding (LLE). *Science*, 290(5500), 2323–2326.  
> 163. Jaeger, H. (2001). *The "echo state" approach to analysing and training recurrent neural networks*. GMD Report 148, German National Research Center for Information Technology.  
> 164. Lafferty, J., McCallum, A., & Pereira, F. C. N. (2001). Conditional random fields: Probabilistic models for segmenting and labeling sequence data. *ICML*, 282–289.  
> 165. Hastie, T., Tibshirani, R., & Friedman, J. (2001). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. Springer.  
> 166. Hinton, G. E. (2002). Training products of experts by minimizing contrastive divergence. *Neural Computation*, 14(8), 1771–1800.142  
> 167. Maass, W., Natschläger, T., & Markram, H. (2002). Real-time computing without stable states: A new framework for neural computation based on perturbations (LSM). *Neural Computation*, 14(11), 2531–2560.  
> 168. Collins, M. (2002). Discriminative training methods for hidden Markov models: Theory and experiments with perceptron algorithms. *EMNLP*, 1–8.  
> 169. Collobert, R., Bengio, S., & Mariéthoz, J. (2002). *Torch: A modular machine learning software library*. Technical Report IDIAP-RR 02-46.  
> 170. Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003). A neural probabilistic language model. *Journal of Machine Learning Research*, 3, 1137–1155.  
> 171. Simard, P. Y., Steinkraus, D., & Platt, J. C. (2003). Best practices for convolutional neural networks applied to visual document analysis. *ICDAR*, 958–963.  
> 172. MacKay, D. J. C. (2003). *Information Theory, Inference, and Learning Algorithms*. Cambridge University Press.  
> 173. Oh, K.-S., & Jung, K. (2004). GPU implementation of neural networks. *Pattern Recognition*, 37(6), 1311–1314.  
> 174. Ng, A. Y. (2004). Feature selection, ![](images/image137.png) vs. ![](images/image226.png) regularization, and rotational invariance. *ICML*, 78\.  
> 175. Welling, M., Rosen-Zvi, M., & Hinton, G. E. (2004). Exponential family harmoniums with an application to information retrieval. *NeurIPS*, 17, 1481–1488.163  
> 176. Hyvärinen, A. (2005). Estimation of non-normalized statistical models by score matching. *Journal of Machine Learning Research*, 6, 695–709.163  
> 177. Graves, A., & Schmidhuber, J. (2005). Framewise phoneme classification with bidirectional LSTM and other neural network architectures. *Neural Networks*, 18(5–6), 602–610.  
> 178. Chopra, S., Hadsell, R., & LeCun, Y. (2005). Learning a similarity metric discriminatively, with application to face verification. *CVPR*, 1, 539–546.  
> 179. Gori, M., Monfardini, G., & Scarselli, F. (2005). A new model for learning in graph domains. *IEEE IJCNN*, 2, 729–734.  
> 180. Morin, F., & Bengio, Y. (2005). Hierarchical probabilistic neural network language model. *AISTATS*, 246–252.  
> 181. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks (CTC). *ICML*, 369–376.  
> 182. Hinton, G. E., Osindero, S., & Teh, Y.-W. (2006). A fast learning algorithm for deep belief nets. *Neural Computation*, 18(7), 1527–1554.142  
> 183. Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science*, 313(5786), 504–507.  
> 184. LeCun, Y., Chopra, S., Hadsell, R., Ranzato, M., & Huang, F. J. (2006). A tutorial on energy-based learning. *Predicting Structured Data*, MIT Press, 1–59.  
> 185. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.164  
> 186. Bengio, Y., Lamblin, P., Popovici, D., & Larochelle, H. (2007). Greedy layer-wise training of deep networks. *NeurIPS*, 19, 153–160.163  
> 187. Bottou, L., & Bousquet, O. (2007). The tradeoffs of large scale learning. *NeurIPS*, 20, 161–168.  
> 188. Mnih, A., & Hinton, G. (2007). Three new graphical models for statistical language modelling. *ICML*, 641–648.  
> 189. Salakhutdinov, R., Mnih, A., & Hinton, G. (2007). Restricted Boltzmann machines for collaborative filtering. *ICML*, 791–798.  
> 190. Vincent, P., Larochelle, H., Bengio, Y., & Manzagol, P.-A. (2008). Extracting and composing robust features with denoising autoencoders. *ICML*, 1096–1103.161  
> 191. Collobert, R., & Weston, J. (2008). A unified architecture for natural language processing: Deep neural networks with multitask learning. *ICML*, 160–167.  
> 192. van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.  
> 193. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *CVPR*, 248–255.  
> 194. Raina, R., Madhavan, A., & Ng, A. Y. (2009). Large-scale deep unsupervised learning using graphics processors. *ICML*, 873–880.  
> 195. Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum learning. *ICML*, 41–48.  
> 196. Salakhutdinov, R., & Hinton, G. E. (2009). Deep Boltzmann machines. *AISTATS*, 448–455.  
> 197. Scarselli, F., Gori, M., Tsoi, A. C., Hagenbuchner, M., & Monfardini, G. (2009). The graph neural network model. *IEEE Transactions on Neural Networks*, 20(1), 61–80.  
> 198. Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks (Xavier Init). *AISTATS*, 249–256.  
> 199. Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines (ReLU). *ICML*, 807–814.  
> 200. Mikolov, T., Karafiát, M., Burget, L., Černocký, J., & Khudanpur, S. (2010). Recurrent neural network based language model. *Interspeech*, 1045–1048.  
> 201. Gutmann, M., & Hyvärinen, A. (2010). Noise-contrastive estimation: A new estimation principle for unnormalized statistical models (NCE). *AISTATS*, 297–304.  
> 202. Martens, J. (2010). Deep learning via Hessian-free optimization. *ICML*, 735–742.  
> 203. Bergstra, J., Breuleux, O., Bastien, F., Lamblin, P., Pascanu, R., Desjardins, G., Turian, J., Warde-Farley, D., & Bengio, Y. (2010). Theano: A CPU and GPU math compiler in Python. *SciPy*, 3–10.  
> 204. Duchi, J., Hazan, E., & Singer, Y. (2011). Adaptive subgradient methods for online learning and stochastic optimization (AdaGrad). *Journal of Machine Learning Research*, 12, 2121–2159.168  
> 205. Vincent, P. (2011). A connection between score matching and denoising autoencoders (DSM). *Neural Computation*, 23(7), 1661–1674.161  
> 206. Glorot, X., Bordes, A., & Bengio, Y. (2011). Deep sparse rectifier neural networks. *AISTATS*, 315–323.  
> 207. Welling, M., & Teh, Y. W. (2011). Bayesian learning via stochastic gradient Langevin dynamics (SGLD). *ICML*, 681–688.  
> 208. Seide, F., Li, G., & Yu, D. (2011). Conversational speech transcription using context-dependent deep neural networks. *Interspeech*, 437–440.  
> 209. Collobert, R., Weston, J., Bottou, L., Karlen, M., Kavukcuoglu, K., & Kuksa, P. (2011). Natural language processing (almost) from scratch. *JMLR*, 12, 2493–2537.  
> 210. Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks (AlexNet). *NeurIPS*, 25, 1097–1105.96  
> 211. Graves, A. (2012). Sequence transduction with recurrent neural networks (RNN-T). *arXiv preprint arXiv:1211.3711*.  
> 212. Hinton, G. E., Srivastava, N., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. R. (2012). Improving neural networks by preventing co-adaptation of feature detectors (Dropout). *arXiv:1207.0580* (*JMLR* 2014).  
> 213. Zeiler, M. D. (2012). ADADELTA: An adaptive learning rate method. *arXiv preprint arXiv:1212.5701*.  
> 214. Dean, J., Corrado, G., Monga, R., Chen, K., Devin, M., Mao, M., ... & Ng, A. Y. (2012). Large scale distributed deep networks (DistBelief). *NeurIPS*, 25, 1223–1231.  
> 215. Cireşan, D., Meier, U., & Schmidhuber, J. (2012). Multi-column deep neural networks for image classification. *CVPR*, 3642–3649.155  
> 216. Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR*, 13, 281–305.  
> 217. Kingma, D. P., & Welling, M. (2013). Auto-encoding variational Bayes (VAE). *arXiv preprint arXiv:1312.6114* (ICLR 2014).  
> 218. Rezende, D. J., Mohamed, S., & Wierstra, D. (2014/2013). Stochastic backpropagation and approximate inference in deep generative models. *ICML*, 1278–1286.  
> 219. Mikolov, T., Sutskever, I., Chen, K., Corrado, G. S., & Dean, J. (2013). Distributed representations of words and phrases and their compositionality (Word2Vec). *NeurIPS*, 26, 3111–3119.  
> 220. Lin, M., Chen, Q., & Yan, S. (2013). Network in network. *arXiv preprint arXiv:1312.4400*.  
> 221. Goodfellow, I. J., Warde-Farley, D., Mirza, M., Courville, A., & Bengio, Y. (2013). Maxout networks. *ICML*, 1319–1327.  
> 222. Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., & Riedmiller, M. (2013/2015). Playing Atari with deep reinforcement learning (DQN). *arXiv:1312.5602* (*Nature* 2015).  
> 223. Saxe, A. M., McClelland, J. L., & Ganguli, S. (2013). Exact solutions to the nonlinear dynamics of learning in deep linear neural networks. *arXiv:1312.6120* (ICLR 2014).  
> 224. Johnson, R., & Zhang, T. (2013). Accelerating stochastic gradient descent using predictive variance reduction (SVRG). *NeurIPS*, 26, 315–323.  
> 225. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. *NeurIPS*, 27, 3104–3112.  
> 226. Bahdanau, D., Cho, K., & Bengio, Y. (2014). Neural machine translation by jointly learning to align and translate. *arXiv preprint arXiv:1409.0473* (ICLR 2015).  
> 227. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation (GRU). *EMNLP*, 1724–1734.  
> 228. Graves, A., Wayne, G., & Danihelka, I. (2014). Neural Turing machines. *arXiv preprint arXiv:1410.5401*.  
> 229. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). Generative adversarial nets (GAN). *NeurIPS*, 27, 2672–2680.  
> 230. Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization. *arXiv preprint arXiv:1412.6980* (ICLR 2015).  
> 231. Simonyan, K., & Zisserman, A. (2014). Very deep convolutional networks for large-scale image recognition (VGG). *arXiv preprint arXiv:1409.1556*.176  
> 232. Szegedy, C., Liu, W., Jia, Y., Sermanet, P., Reed, S., Anguelov, D., ... & Rabinovich, A. (2015/2014). Going deeper with convolutions (GoogLeNet). *CVPR*, 1–9 (arXiv:1409.4842).  
> 233. Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. *EMNLP*, 1532–1543.  
> 234. Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples. *arXiv preprint arXiv:1412.6572* (ICLR 2015).  
> 235. Jia, Y., Shelhamer, E., Donahue, J., Karayev, S., Long, J., Girshick, R., Guadarrama, S., & Darrell, T. (2014). Caffe: Convolutional architecture for fast feature embedding. *ACM Multimedia*, 675–678.  
> 236. Srivastava, R. K., Greff, K., & Schmidhuber, J. (2015). Highway networks. *arXiv preprint arXiv:1505.00387*.  
> 237. He, K., Zhang, X., Ren, S., & Sun, J. (2016/2015). Deep residual learning for image recognition (ResNet). *CVPR*, 770–778 (arXiv:1512.03385).61  
> 238. He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification (Kaiming Init). *ICCV*, 1026–1034.  
> 239. Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML*, 448–456.178  
> 240. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*, Springer, 234–241.179  
> 241. Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., & Ganguli, S. (2015). Deep unsupervised learning using nonequilibrium thermodynamics. *ICML*, 2256–2265.  
> 242. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. *arXiv preprint arXiv:1503.02531*.  
> 243. Martens, J., & Grosse, R. (2015). Optimizing neural networks with Kronecker-factored approximate curvature (K-FAC). *ICML*, 2408–2417.  
> 244. Luong, M.-T., Pham, H., & Manning, C. D. (2015). Effective approaches to attention-based neural machine translation. *EMNLP*, 1412–1421.  
> 245. Chan, W., Jaitly, N., Le, Q., & Vinyals, O. (2016/2015). Listen, attend and spell (LAS). *ICASSP*, 4960–4964 (arXiv:1508.01211).  
> 246. Amodei, D., Ananthanarayanan, S., Anubhai, R., Bai, J., Battenberg, E., Case, C., ... & Zhu, Z. (2016/2015). Deep Speech 2: End-to-end speech recognition in English and Mandarin. *ICML*, 173–182 (arXiv:1512.02595).  
> 247. Sennrich, R., Haddow, B., & Birch, A. (2016/2015). Neural machine translation of rare words with subword units (BPE). *ACL*, 1715–1725 (arXiv:1508.07909).  
> 248. Abadi, M., Barham, P., Chen, J., Chen, Z., Davis, A., Dean, J., ... & Zheng, X. (2016/2015). TensorFlow: A system for large-scale machine learning. *OSDI*, 265–283 (github.com/tensorflow/tensorflow).  
> 249. Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer normalization. *arXiv preprint arXiv:1607.06450*.  
> 250. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Identity mappings in deep residual networks (Pre-LN ResNet). *ECCV*, 630–645.61  
> 251. Graves, A. (2016). Adaptive computation time for recurrent neural networks (ACT). *arXiv preprint arXiv:1603.08983*.41  
> 252. Hendrycks, D., & Gimpel, K. (2016). Gaussian error linear units (GELUs). *arXiv preprint arXiv:1606.08415*.  
> 253. van den Oord, A., Dieleman, S., Zen, H., Simonyan, K., Vinyals, O., Graves, A., Kalchbrenner, N., Senior, A., & Kavukcuoglu, K. (2016). WaveNet: A generative model for raw audio. *arXiv:1609.03499*.  
> 254. Dinh, L., Sohl-Dickstein, J., & Bengio, S. (2016). Density estimation using Real NVP. *arXiv preprint arXiv:1605.08803* (ICLR 2017).  
> 255. Jang, E., Gu, S., & Poole, B. (2016). Categorical reparameterization with Gumbel-Softmax. *arXiv preprint arXiv:1611.01144* (ICLR 2017).54  
> 256. Kipf, T. N., & Welling, M. (2016). Semi-supervised classification with graph convolutional networks (GCN). *arXiv preprint arXiv:1609.02907* (ICLR 2017).  
> 257. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017/2016). Densely connected convolutional networks (DenseNet). *CVPR*, 4700–4708 (arXiv:1608.06993).180  
> 258. Loshchilov, I., & Hutter, F. (2016). SGDR: Stochastic gradient descent with warm restarts (Cosine Annealing). *arXiv:1608.03983* (ICLR 2017).  
> 259. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.8  
> 260. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *NeurIPS*, 30, 5998–6008.182  
> 261. Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. *ICLR* (arXiv:1701.06538).184  
> 262. van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). Neural discrete representation learning (VQ-VAE). *NeurIPS*, 30, 6306–6315.  
> 263. Wang, Y., Skerry-Ryan, R., Stanton, D., Wu, Y., Weiss, R. J., Jaitly, N., ... & Saurous, R. A. (2017). Tacotron: Towards end-to-end speech synthesis. *Interspeech*, 4006–4010.  
> 264. Shen, J., Pang, R., Weiss, R. J., Schuster, M., Jaitly, N., Yang, Z., ... & Wu, Y. (2018/2017). Natural TTS synthesis by conditioning WaveNet on mel spectrogram predictions (Tacotron 2). *ICASSP*, 4779–4783 (arXiv:1712.05884).  
> 265. Loshchilov, I., & Hutter, F. (2017). Decoupled weight decay regularization (AdamW). *arXiv preprint arXiv:1711.05101* (ICLR 2019).  
> 266. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms (PPO). *arXiv preprint arXiv:1707.06347*.158  
> 267. Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein generative adversarial networks (WGAN). *ICML*, 214–223.  
> 268. Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M., & Adam, H. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. *arXiv:1704.04861*.  
> 269. Hu, J., Shen, L., & Sun, G. (2018/2017). Squeeze-and-excitation networks (SENet). *CVPR*, 7132–7141 (arXiv:1709.01507).  
> 270. Ramachandran, P., Zoph, B., & Le, Q. V. (2017). Searching for activation functions (Swish). *arXiv preprint arXiv:1710.05941*.  
> 271. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2017). Graph attention networks (GAT). *arXiv:1710.10903* (ICLR 2018).  
> 272. Peters, M. E., Neumann, M., Iyyer, M., Gardner, M., Clark, C., Lee, K., & Zettlemoyer, L. (2018). Deep contextualized word representations (ELMo). *NAACL-HLT*, 2227–2237.  
> 273. Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). Improving language understanding by generative pre-training (GPT-1). *OpenAI Technical Report*.  
> 274. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019/2018). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT*, 4171–4186 (arXiv:1810.04805).186  
> 275. Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., & Kaiser, Ł. (2018). Universal transformers. *arXiv preprint arXiv:1807.03819* (ICLR 2019).41  
> 276. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. K. (2018). Neural ordinary differential equations. *NeurIPS*, 31, 6571–6583.  
> 277. van den Oord, A., Li, Y., & Vinyals, O. (2018). Representation learning with contrastive predictive coding (CPC / InfoNCE). *arXiv preprint arXiv:1807.03748*.191  
> 278. Kingma, D. P., & Dhariwal, P. (2018). Glow: Generative flow with invertible 1x1 convolutions. *NeurIPS*, 31, 10215–10224.  
> 279. Prenger, R., Valle, R., & Catanzaro, B. (2019/2018). WaveGlow: A flow-based generative network for speech synthesis. *ICASSP*, 3617–3621 (arXiv:1811.00002).  
> 280. Wu, Y., & He, K. (2018). Group normalization. *ECCV*, 3–19.  
> 281. Shazeer, N., & Stern, M. (2018). Adafactor: Adaptive learning rates with sublinear memory cost. *ICML*, 4596–4604.192  
> 282. Gupta, V., Koren, T., & Singer, Y. (2018). Shampoo: Preconditioned stochastic tensor optimization. *ICML*, 1842–1850.160  
> 283. Jacot, A., Gabriel, F., & Hongler, C. (2018). Neural tangent kernel: Convergence and generalization in neural networks. *NeurIPS*, 31, 8571–8580.  
> 284. Kudo, T., & Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. *EMNLP Demo*, 66–71 (github.com/google/sentencepiece).193  
> 285. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners (GPT-2). *OpenAI Blog*, 1(8), 9\.194  
> 286. Zhang, B., & Sennrich, R. (2019). Root mean square layer normalization (RMSNorm). *NeurIPS*, 32, 12360–12371.73  
> 287. Shazeer, N. (2019). Fast transformer decoding: One write-head is all you need (MQA). *arXiv preprint arXiv:1911.02150*.156  
> 288. Bai, S., Kolter, J. Z., & Koltun, V. (2019). Deep equilibrium models (DEQ). *NeurIPS*, 32, 690–701.  
> 289. Lan, Z., Chen, M., Goodman, S., Gimpel, K., Sharma, P., & Soricut, R. (2019). ALBERT: A lite BERT for self-supervised learning of language representations. *arXiv:1909.11942* (ICLR 2020).189  
> 290. Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020/2019). Exploring the limits of transfer learning with a unified text-to-text transformer (T5). *JMLR*, 21(140), 1–67 (arXiv:1910.10683).72  
> 291. Dai, Z., Yang, Z., Yang, Y., Carbonell, J., Le, Q. V., & Salakhutdinov, R. (2019). Transformer-XL: Attentive language models beyond a fixed-length context. *ACL*, 2978–2988.190  
> 292. Ren, Y., Ruan, Y., Tan, X., Qin, T., Zhao, S., Zhao, Z., & Liu, T.-Y. (2019). FastSpeech: Fast, robust and controllable text to speech. *NeurIPS*, 32, 3171–3180.  
> 293. Song, Y., & Ermon, S. (2019). Generative modeling by estimating gradients of the data distribution (NCSN). *NeurIPS*, 32, 11895–11907.  
> 294. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, 6105–6114.178  
> 295. Schneider, S., Baevski, A., Collobert, R., & Auli, M. (2019). wav2vec: Unsupervised pre-training for speech recognition. *Interspeech*, 3465–3469.  
> 296. Shoeybi, M., Patwary, M., Puri, R., LeGresley, P., Casper, J., & Catanzaro, B. (2019). Megatron-LM: Training multi-billion parameter language models using model parallelism. *arXiv:1909.08053* (github.com/NVIDIA/Megatron-LM).198  
> 297. Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. (2020/2019). ZeRO: Memory optimizations toward training trillion parameter models. *SC20* (arXiv:1910.02054, github.com/microsoft/DeepSpeed).73  
> 298. Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*, 32, 8024–8035 (github.com/pytorch/pytorch).  
> 299. Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., ... & Amodei, D. (2020). Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*.4  
> 300. Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., ... & Amodei, D. (2020). Language models are few-shot learners (GPT-3). *NeurIPS*, 33, 1877–1901.  
> 301. Shazeer, N. (2020). GLU variants improve transformer (SwiGLU / GeGLU). *arXiv preprint arXiv:2002.05202*.199  
> 302. Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). Transformers are RNNs: Fast autoregressive transformers with linear attention. *ICML*, 5156–5165.25  
> 303. Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models (DDPM). *NeurIPS*, 33, 6840–6851.37  
> 304. Song, J., Meng, C., & Ermon, S. (2020). Denoising diffusion implicit models (DDIM). *arXiv preprint arXiv:2010.02502* (ICLR 2021).5  
> 305. Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2020). Score-based generative modeling through stochastic differential equations (Score SDE). *arXiv:2011.13456* (ICLR 2021).37  
> 306. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., ... & Houlsby, N. (2020). An image is worth 16x16 words: Transformers for image recognition at scale (ViT). *arXiv:2010.11929* (ICLR 2021).73  
> 307. Gulati, A., Qin, J., Chiu, C.-C., Parmar, N., Zhang, Y., Yu, J., ... & Pang, R. (2020). Conformer: Convolution-augmented transformer for speech recognition. *Interspeech*, 5036–5040 (arXiv:2005.08100).203  
> 308. Baevski, A., Zhou, Y., Mohamed, A., & Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. *NeurIPS*, 33, 12449–12460.191  
> 309. Kong, J., Kim, J., & Bae, J. (2020). HiFi-GAN: Generative adversarial networks for efficient and high fidelity speech synthesis. *NeurIPS*, 33, 17022–17033.206  
> 310. Gu, A., Dao, T., Ermon, S., Rudra, A., & Ré, C. (2020). HiPPO: Recurrent memory with optimal polynomial projections. *NeurIPS*, 33, 1474–1487 (arXiv:2008.07669).207  
> 311. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations (SimCLR). *ICML*, 1597–1607.202  
> 312. He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020). Momentum contrast for unsupervised visual representation learning (MoCo). *CVPR*, 9729–9738.  
> 313. Grill, J.-B., Strub, F., Altché, F., Tallec, C., Richemond, P., Buchatskaya, E., ... & Valko, M. (2020). Bootstrap your own latent — A new approach to self-supervised learning (BYOL). *NeurIPS*, 33, 21271–21284.  
> 314. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., ... & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks (RAG). *NeurIPS*, 33, 9459–9474.  
> 315. Lepikhin, D., Lee, H., Xu, Y., Chen, D., Firat, O., Huang, Y., ... & Chen, Z. (2020). GShard: Scaling giant models with conditional computation and automatic sharding. *arXiv:2006.16668* (ICLR 2021).27  
> 316. Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2021). RoFormer: Enhanced transformer with rotary position embedding (RoPE). *arXiv:2104.09864* (*Neurocomputing*, 568, 2024).190  
> 317. Press, O., Smith, N. A., & Lewis, M. (2021). Train short, test long: Attention with linear biases enables input length extrapolation (ALiBi). *arXiv:2108.12409* (ICLR 2022).  
> 318. Fedus, W., Zoph, B., & Shazeer, N. (2021/2022). Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. *JMLR*, 23(120), 1–39 (arXiv:2101.03961).  
> 319. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-rank adaptation of large language models. *arXiv:2106.09685* (ICLR 2022, github.com/microsoft/LoRA).210  
> 320. Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., ... & Sutskever, I. (2021). Learning transferable visual models from natural language supervision (CLIP). *ICML*, 8748–8763 (github.com/openai/CLIP).212  
> 321. He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2022/2021). Masked autoencoders are scalable vision learners (MAE). *CVPR*, 16000–16009 (arXiv:2111.06377).  
> 322. Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., & Joulin, A. (2021). Emerging properties in self-supervised vision transformers (DINO). *ICCV*, 9650–9660.214  
> 323. Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical vision transformer using shifted windows. *ICCV*, 10012–10022.  
> 324. Gu, A., Goel, K., & Ré, C. (2021). Efficiently modeling long sequences with structured state spaces (S4). *arXiv:2111.00396* (ICLR 2022, github.com/state-spaces/s4).62  
> 325. Schlag, I., Irie, K., & Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers. *ICML*, 9355–9366 (arXiv:2102.11174).157  
> 326. Kim, J., Kong, J., & Son, J. (2021). Conditional variational autoencoder with adversarial learning for end-to-end text-to-speech (VITS). *ICML*, 5530–5540 (arXiv:2106.06103).217  
> 327. Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., & Tagliasacchi, M. (2021). SoundStream: An end-to-end neural audio codec. *IEEE/ACM TASLP*, 30, 495–507 (arXiv:2107.03312).47  
> 328. Hsu, W.-N., Bolte, B., Tsai, Y.-H. H., Lakhotia, K., Salakhutdinov, R., & Mohamed, A. (2021). HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM TASLP*, 29, 3451–3460.191  
> 329. Dhariwal, P., & Nichol, A. (2021). Diffusion models beat GANs on image synthesis (ADM). *NeurIPS*, 34, 8780–8794.219  
> 330. Austin, J., Johnson, D. D., Ho, J., Tarlow, D., & van den Berg, R. (2021). Structured denoising diffusion models in discrete state-spaces (D3PM). *NeurIPS*, 34, 17981–17993.35  
> 331. Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022/2021). High-resolution image synthesis with latent diffusion models (LDM / Stable Diffusion). *CVPR*, 10684–10695 (arXiv:2112.10752, github.com/CompVis/latent-diffusion).179  
> 332. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *NeurIPS*, 35, 16344–16359 (github.com/Dao-AILab/flash-attention).199  
> 333. Milakov, M., & Gimelshein, N. (2018/2022). Online normalizer calculation for softmax. *arXiv preprint arXiv:1805.02867*.  
> 334. Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., ... & Sifre, L. (2022). Training compute-optimal large language models (Chinchilla). *NeurIPS*, 35, 30016–30030 (arXiv:2203.15556).  
> 335. Yang, G., Hu, E. J., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., ... & Chen, J. (2022). Tensor programs V: Tuning large neural networks via zero-shot hyperparameter transfer (![](images/image298.png)P). *NeurIPS*, 35, 17084–17097.  
> 336. Ho, J., & Salimans, T. (2022). Classifier-free diffusion guidance (CFG). *NeurIPS 2021 Workshop on Deep Generative Models* (arXiv:2207.12598).  
> 337. Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the design space of diffusion-based generative models (EDM). *NeurIPS*, 35, 26565–26577 (arXiv:2206.00364).37  
> 338. Liu, X., Gong, C., & Liu, Q. (2022). Flow straight and fast: Learning to generate and transfer data with rectified flow. *arXiv:2209.03003* (ICLR 2023).5  
> 339. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). Flow matching for generative modeling. *arXiv:2210.02747* (ICLR 2023).37  
> 340. Albergo, M. S., & Vanden-Eijnden, E. (2022). Building normalizing flows with stochastic interpolants. *arXiv:2209.15571* (ICLR 2023).78  
> 341. Peebles, W., & Xie, S. (2023/2022). Scalable diffusion models with transformers (DiT). *ICCV*, 4195–4205 (arXiv:2212.09748).219  
> 342. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023/2022). Robust speech recognition via large-scale weak supervision (Whisper). *ICML*, 28492–28518 (arXiv:2212.04356, github.com/openai/whisper).229  
> 343. Défossez, A., Copet, J., Synnaeve, G., & Adi, Y. (2022). High fidelity neural audio compression (EnCodec). *arXiv:2210.13438* (*TMLR* 2023, github.com/facebookresearch/encodec).231  
> 344. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., ... & Lowe, R. (2022). Training language models to follow instructions with human feedback (InstructGPT). *NeurIPS*, 35, 27730–27744.  
> 345. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., & Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large language models. *NeurIPS*, 35, 24824–24837.  
> 346. Dettmers, T., Lewis, M., Shleifer, S., & Zettlemoyer, L. (2022). 8-bit optimizers via block-wise quantization (bitsandbytes). *ICLR* (openreview.net/forum?id=shpkpVXzo3h).169  
> 347. Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. *EMNLP*, 4895–4901 (arXiv:2305.13245).39  
> 348. Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., ... & Scialom, T. (2023). Llama 2: Open foundation and fine-tuned chat models. *arXiv:2307.09288*.194  
> 349. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., & Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention (vLLM). *SOSP*, 611–626 (github.com/vllm-project/vllm).232  
> 350. Dao, T. (2023). FlashAttention-2: Faster attention with better parallelism and work partitioning. *arXiv:2307.08691* (ICLR 2024).198  
> 351. Liu, H., Zaharia, M., & Abbeel, P. (2023). Ring Attention with blockwise transformers for near-infinite context. *arXiv:2310.01889* (ICLR 2024).132  
> 352. Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., ... & Sayed, W. E. (2024/2023). Mixtral of experts. *arXiv:2401.04088* (open weights Dec 2023).234  
> 353. Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model (DPO). *NeurIPS*, 36, 53728–53741 (arXiv:2305.18290).158  
> 354. Peng, B., Alcaide, E., Anthony, Q., Albalak, A., Arcadinho, S., Biderman, S., ... & Zhu, R.-J. (2023). RWKV: Reinventing RNNs for the transformer era. *Findings of EMNLP*, 14048–14077 (arXiv:2305.13048, github.com/BlinkDL/RWKV-LM).175  
> 355. Sun, Y., Dong, L., Huang, S., Ma, S., Xia, Y., Xue, J., Wang, J., & Wei, F. (2023). Retentive network: A successor to transformer for large language models (RetNet). *arXiv:2307.08621*.49  
> 356. Gu, A., & Dao, T. (2023). Mamba: Linear-time sequence modeling with selective state spaces. *arXiv:2312.00752* (COLM 2024, github.com/state-spaces/mamba).25  
> 357. Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). Self-supervised learning from images with a joint-embedding predictive architecture (I-JEPA). *CVPR*, 15619–15629 (arXiv:2301.08243).  
> 358. Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). Sigmoid loss for language image pre-training (SigLIP). *ICCV*, 11975–11986 (arXiv:2303.15343).212  
> 359. Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., ... & Bojanowski, P. (2023). DINOv2: Learning robust visual features without supervision. *arXiv:2304.07193* (*TMLR* 2024, github.com/facebookresearch/dinov2).176  
> 360. Blattmann, A., Dockhorn, T., Kulal, S., Mendelevitch, D., Kilian, M., Lorenz, D., ... & Rombach, R. (2023). Stable Video Diffusion: Scaling latent video diffusion models to large datasets. *arXiv:2311.15127*.  
> 361. Lou, A., Meng, C., & Ermon, S. (2023). Discrete diffusion modeling by estimating the ratios of the data distribution (SEDD). *arXiv:2310.16834* (ICML 2024 Best Paper).56  
> 362. Wang, C., Chen, S., Wu, Y., Zhang, Z., Zhou, L., Liu, S., ... & Wei, F. (2023). Neural codec language models are zero-shot text to speech synthesizers (VALL-E). *arXiv:2301.02111*.218  
> 363. Kumar, R., Seetharaman, P., Luebs, A., Kumar, I., & Kumar, K. (2023). High-fidelity audio compression with improved RVQGAN (DAC). *NeurIPS*, 36 (arXiv:2306.06546).55  
> 364. Zhang, D., Li, S., Zhang, X., Zhan, J., Wang, P., Zhou, Y., & Qiu, X. (2023). SpeechGPT: Empowering large language models with intrinsic cross-modal conversational abilities. *Findings of EMNLP*, 15757–15773 (arXiv:2305.11000).240  
> 365. Rekesh, D., Koluguri, N. R., Kriman, S., Majumdar, S., Noroozi, V., Huang, H., ... & Ginsburg, B. (2023). Fast Conformer with linearly scalable attention for efficient speech recognition. *IEEE ASRU*, 1–8 (arXiv:2305.05084).81  
> 366. Xu, H., Jia, F., Majumdar, S., Huang, H., Watanabe, S., & Ginsburg, B. (2023). Efficient sequence transduction by jointly predicting tokens and durations (TDT). *ICML*, 38464–38484 (arXiv:2304.06795, github.com/NVIDIA/NeMo).79  
> 367. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS*, 36, 10088–10115.  
> 368. Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2023). YaRN: Efficient context window extension of large language models. *arXiv:2309.00071* (ICLR 2024).30  
> 369. Prince, S. J. D. (2023). *Understanding Deep Learning*. MIT Press (udlbook.github.io/udlbook).8  
> 370. Dai, D., Deng, C., Zhao, C., Xu, R. X., Gao, H., Chen, D., ... & Liang, W. (2024). DeepSeekMoE: Towards ultimate expert specialization in mixture-of-experts language models. *ACL* (arXiv:2401.06066).29  
> 371. DeepSeek-AI. (2024). DeepSeek-V2: A strong, economical, and efficient mixture-of-experts language model (MLA). *arXiv:2405.04434*.51  
> 372. DeepSeek-AI, Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., ... & Liang, W. (2024). DeepSeek-V3 Technical Report. *arXiv:2412.19437* (github.com/deepseek-ai/DeepSeek-V3).29  
> 373. Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024). Auxiliary-loss-free load balancing strategy for mixture-of-experts. *arXiv:2408.15664*.27  
> 374. Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., & Synnaeve, G. (2024). Better & faster large language models via multi-token prediction (MTP). *ICML* (arXiv:2404.19737).13  
> 375. Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., ... & Guo, D. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models (GRPO). *arXiv:2402.03300*.53  
> 376. Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Xue, J., & Wei, F. (2024). The era of 1-bit LLMs: All large language models are in 1.58 bits (BitNet b1.58). *arXiv:2402.17764*.51  
> 377. Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., ... & Meta Llama Team. (2024). The Llama 3 herd of models. *arXiv:2407.21783*.246  
> 378. Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., ... & Qwen Team. (2024). Qwen2.5 technical report. *arXiv:2412.15115*.247  
> 379. Dao, T., & Gu, A. (2024). Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality (Mamba-2). *ICML* (arXiv:2405.21060).184  
> 380. Beck, M., Pöppel, K., Spanring, M., Auer, A., Prudnikova, O., Kopp, M., Klambauer, G., Brandstetter, J., & Hochreiter, S. (2024). xLSTM: Extended long short-term memory. *NeurIPS* (arXiv:2405.04517, github.com/NX-AI/xlstm).183  
> 381. Yang, S., Wang, B., Zhang, Y., Shen, Y., & Kim, Y. (2024). Parallelizing linear transformers with the delta rule over sequence length (DeltaNet). *NeurIPS* (arXiv:2406.06484, github.com/fla-org/flash-linear-attention).9  
> 382. Yang, S., Kautz, J., & Hatamizadeh, A. (2024). Gated Delta Networks: Improving Mamba2 with delta rule. *arXiv:2412.06464* (ICLR 2025).157  
> 383. Peng, B., Goldstein, D., Anthony, Q., Albalak, A., Alcaide, E., Biderman, S., ... & Zhu, R.-J. (2024). Eagle and Finch: RWKV with matrix-valued states and dynamic recurrence (RWKV-5/6). *COLM* (arXiv:2404.05892).236  
> 384. Lieber, O., Lenz, B., Bata, H., Cohen, G., Osin, J., Dalmedigos, I., ... & Shoham, Y. (2024). Jamba: A hybrid Transformer-Mamba language model. *arXiv:2403.19887*.184  
> 385. Zhu, D., Huang, H., Huang, Z., Zeng, Y., Mao, Y., Wu, B., Min, Q., & Zhou, X. (2024). Hyper-Connections. *arXiv:2409.19606* (ICLR 2025).61  
> 386. Sun, Y., Li, X., Dalal, K., Xu, J., Vikram, A., Zhang, G., Dubois, Y., Chen, X., Wang, X., Koyejo, S., Hashimoto, T., & Guestrin, C. (2024). Learning to (learn at test time): RNNs with expressive hidden states (TTT). *arXiv:2407.04620* (ICML 2025).44  
> 387. Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., & Dao, T. (2024). FlashAttention-3: Fast and accurate attention with asynchrony and low-precision. *NeurIPS* (arXiv:2407.08608).198  
> 388. Vyas, N., Morwani, D., Zhao, R., Kwun, M., Shapira, I., Brandfonbrener, D., Janson, L., & Kakade, S. (2024). SOAP: Improving and stabilizing Shampoo using Adam. *arXiv:2409.11321* (ICLR 2025, github.com/nikhilvyas/SOAP).192  
> 389. Jordan, K., Jin, Y., Boza, V., Jiacheng, Y., Cecista, F., Newhouse, L., & Bernstein, J. (2024). Muon: An optimizer for hidden layers in neural networks (github.com/KellerJordan/Muon).65  
> 390. Esser, P., Kulal, S., Blattmann, A., Entezari, R., Müller, J., Saini, H., ... & Rombach, R. (2024). Scaling rectified flow transformers for high-resolution image synthesis (Stable Diffusion 3 / MMDiT). *ICML* (arXiv:2403.03206).174  
> 391. Black Forest Labs. (2024). FLUX.1: 12B Rectified Flow Transformer (github.com/black-forest-labs/flux).254  
> 392. Yang, Z., Teng, J., Zheng, W., Ding, M., Huang, S., Xu, J., ... & Tang, J. (2024). CogVideoX: Text-to-video diffusion models with an expert transformer. *arXiv:2408.06072* (ICLR 2025).255  
> 393. Genmo Team. (2024). Mochi 1: Asymmetric Diffusion Transformer for Video Generation (github.com/genmoai/mochi).254  
> 394. Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J., ... & Zhong, Z. (2024). HunyuanVideo: A systematic framework for large video generative models. *arXiv:2412.03603* (github.com/Tencent-Hunyuan/HunyuanVideo).256  
> 395. HaCohen, Y., Chiprut, N., Brazowski, B., Shalem, D., Moshe, D., Richardson, E., ... & Lightricks Team. (2024). LTX-Video: Realtime video latent diffusion. *arXiv:2501.00103* (github.com/Lightricks/LTX-Video).258  
> 396. Yu, S., Kwak, S., Jang, H., Jeong, J., Huang, J., Shin, J., & Xie, S. (2024). Representation alignment for generation: Training diffusion transformers is easier than you think (REPA). *arXiv:2410.06940* (ICLR 2025).36  
> 397. Sahoo, S. S., Arriola, M., Schiff, Y., Gokaslan, A., Marroquin, E., Chiu, J. T., Rush, A., & Kuleshov, V. (2024). Simple and effective masked diffusion language models (MDLM). *NeurIPS* (arXiv:2406.07524).56  
> 398. Bardes, A., Garrido, Q., Ponce, J., Chen, X., Rabbat, M., LeCun, Y., Assran, M., & Ballas, N. (2024). Revisiting feature prediction for learning visual representations from video (V-JEPA). *TMLR* (arXiv:2404.08471).60  
> 399. Warner, B., Chaffin, A., Clavié, B., Weller, O., Hallström, O., Taghadouini, S., ... & Poli, I. (2024). Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference (ModernBERT). *arXiv:2412.13663* (github.com/AnswerDotAI/ModernBERT).186  
> 400. Défossez, A., Mazaré, L., Orsini, M., Royer, A., Pérez, P., Jégou, H., Grave, E., & Zeghidour, N. (2024). Moshi: A speech-text foundation model for real-time dialogue (and Mimi codec). *arXiv:2410.00037* (github.com/kyutai-labs/moshi).26  
> 401. An, K., Chen, Q., Deng, C., Du, Z., Gao, C., Gao, Z., ... & FunAudioLLM Team. (2024). FunAudioLLM: Voice understanding and generation foundation models for natural interaction between humans and LLMs (SenseVoice & CosyVoice). *arXiv:2407.04051* (github.com/FunAudioLLM).407  
> 402. Chen, Y., Niu, Z., Ma, Z., Deng, K., Wang, C., Zhao, J., Yu, K., & Chen, X. (2024). F5-TTS: A fairytaler that fakes fluent and faithful speech with flow matching. *arXiv:2410.06885*.264  
> 403. Liao, S., Wang, Y., Li, T., Cheng, Y., Zhang, R., Zhou, R., & Xing, Y. (2024). Fish-Speech: Leveraging large language models for advanced multilingual text-to-speech synthesis. *arXiv:2411.01156* (github.com/fishaudio/fish-speech).265  
> 404. Bishop, C. M., & Bishop, H. (2024). *Deep Learning: Foundations and Concepts*. Springer Nature (bishopbook.com).8  
> 405. Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning Publications.196  
> 406. DeepSeek-AI, Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., ... & Liang, W. (2025). DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv:2501.12948* (*Nature*, Sept 2025).50  
> 407. Yuan, J., Gao, H., Dai, D., Luo, J., Zhao, L., Zhang, Z., Xie, Z., Wei, Y. X., Wang, L., Xiao, Z., Wang, Y., Ruan, C., Zhang, M., Liang, W., & Zeng, W. (2025). Native Sparse Attention: Hardware-aligned and natively trainable sparse attention (NSA). *ACL* (Best Paper), 23078–23097 (arXiv:2502.11089).50  
> 408. DeepSeek-AI. (2025). DeepSeek-V3.2: Pushing the frontier of open large language models (DeepSeek Sparse Attention, DSA). *arXiv:2512.02556* (github.com/deepseek-ai/DeepSeek-V3.2-Exp).10  
> 409. Xie, Z., Hu, S., Wang, Y., Yuan, J., Wang, L., & Liang, W. (2025/2026). Manifold-Constrained Hyper-Connections (mHC). *arXiv:2512.24880* (github.com/tokenbender/mHC-manifold-constrained-hyper-connections).61  
> 410. Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., ... & Moonshot AI. (2025). Muon is scalable for LLM training (Moonlight). *arXiv:2502.16982*.65  
> 411. Kimi Team, Bai, Y., Du, Y., ... & Moonshot AI. (2025). Kimi K2: Open agentic intelligence (MuonClip). *arXiv:2507.20534* (github.com/MoonshotAI/Kimi-K2).66  
> 412. Kimi Team, Moonshot AI. (2025). Kimi Linear: An expressive, efficient attention architecture (Kimi Delta Attention, KDA). *arXiv:2510.26692*.24  
> 413. Yang, A., ... & Qwen Team. (2025). Qwen3 technical report. *arXiv:2505.09388* (github.com/QwenLM/Qwen3).247  
> 414. Meta AI. (2025). The Llama 4 herd: Scout & Maverick natively multimodal MoE models (ai.meta.com/blog/llama-4-multimodal-intelligence, huggingface.co/meta-llama).280  
> 415. GLM-4.5 Team, Zhipu AI. (2025). GLM-4.5: Agentic, reasoning, and coding open-weight MoE models. *arXiv:2508.06471* (github.com/zai-org).282  
> 416. NVIDIA, Blakeman, A., et al. (2025). Nemotron 3 Nano: Open, efficient mixture-of-experts hybrid Mamba-Transformer model for agentic reasoning. *arXiv:2512.20848*.184  
> 417. Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). Scaling up test-time compute with latent reasoning: A recurrent depth approach (Huginn-0125). *arXiv:2502.05171* (github.com/seal-rg/recurrent-pretraining).3  
> 418. Zhu, R.-J., Wang, Z., Hua, K., ... & ByteDance. (2025). Scaling latent reasoning via looped language models (Ouro-1.4B / 2.6B). *arXiv:2510.25741* (github.com/rkstgr/LoopLM).42  
> 419. Wu, B., Chen, M., Luo, X., ... & ByteDance Seed. (2025). Parallel Loop Transformer for efficient test-time computation scaling (PLT). *arXiv:2510.24824*.287  
> 420. Behrouz, A., Zhong, P., & Mirrokni, V. (2025). Titans: Learning to memorize at test time. *arXiv:2501.00663*.288  
> 421. Zhang, T., Bi, S., Hong, Y., Zhang, K., Luan, F., Yang, S., Sunkavalli, K., Freeman, W. T., & Tan, H. (2025/2026). Test-time training done right (LaCT). *arXiv:2505.23884* (ICLR 2026, github.com/a1600012888/LaCT).45  
> 422. Beck, M., Pöppel, K., Lippe, P., Kurle, R., Blies, P. M., Klambauer, G., Böck, S., & Hochreiter, S. (2025). xLSTM 7B: A recurrent LLM for fast and efficient inference. *arXiv:2503.13427* (github.com/NX-AI/xlstm-jax).183  
> 423. Peng, B., ... & RWKV Community. (2025). RWKV-7 "Goose" with expressive dynamic state evolution. *arXiv:2503.14456*.249  
> 424. Nie, S., Zhu, F., You, Z., Zhang, X., Ou, J., Hu, J., Zhou, J., Lin, Y., Wen, J.-R., & Li, C. (2025). Large language diffusion models (LLaDA). *arXiv:2502.09992* (github.com/ML-GSAI/LLaDA).35  
> 425. Khanna, S., Kharbanda, S., Li, S., Varma, H., Wang, E., Birnbaum, S., Luo, Z., Miraoui, Y., Palrecha, A., Ermon, S., Grover, A., & Kuleshov, V. (2025). Mercury: Ultra-fast language models based on diffusion. *arXiv:2506.17298*.58  
> 426. Ye, J., Xie, Z., Zheng, L., Gao, J., Wu, Z., Jiang, X., Li, Z., & Kong, L. (2025). Dream 7B: Diffusion large language models. *arXiv:2508.15487*.294  
> 427. Team Wan, Wang, A., Ai, B., Wen, B., ... & Alibaba Cloud. (2025). Wan: Open and advanced large-scale video generative models (Wan 2.1). *arXiv:2503.20314*.421  
> 428. Wan Team, Alibaba Cloud. (2025). Wan 2.2: Mixture-of-Experts video diffusion models & TI2V-5B (wan.video/blog/wan2.2, huggingface.co/Wan-AI).172  
> 429. Wu, B., ... & Tencent Hunyuan Foundation Model Team. (2025). HunyuanVideo 1.5 technical report. *arXiv:2511.18870* (github.com/Tencent-Hunyuan/HunyuanVideo-1.5).298  
> 430. Black Forest Labs. (2025). FLUX.1 Kontext & FLUX.2: Frontier visual intelligence (bfl.ai/blog/flux-2).174  
> 431. Tschannen, M., Gritsenko, A., Wang, X., Naeem, M. F., Alabdulmohsin, I., ... & Zhai, X. (2025). SigLIP 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. *arXiv:2502.14786* (github.com/google-research/big\_vision).212  
> 432. Assran, M., ... & Ballas, N., Rabbat, M. (2025). V-JEPA 2: Self-supervised video models enable understanding, prediction and planning. *arXiv:2506.09985*.59  
> 433. Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., ... & Meta AI. (2025). DINOv3. *arXiv:2508.10104*.371  
> 434. Xu, J., Guo, Z., He, J., Hu, H., ... & Lin, J. (2025). Qwen2.5-Omni technical report. *arXiv:2503.20215* (github.com/QwenLM/Qwen2.5-Omni).305  
> 435. Xu, J., Guo, Z., Hu, H., Chu, Y., ... & Lin, J. (2025). Qwen3-Omni technical report. *arXiv:2509.17765* (github.com/QwenLM/Qwen3-Omni).303  
> 436. Huang, A., ... & StepFun. (2025). Step-Audio: Unified understanding and generation in intelligent speech interaction. *arXiv:2502.11946*.306  
> 437. Fang, Q., Zhou, Y., Guo, S., Zhang, S., & Feng, Y. (2025). LLaMA-Omni2: LLM-based real-time spoken chatbot with autoregressive streaming speech synthesis. *ACL* (arXiv:2505.02625, github.com/ictnlp/LLaMA-Omni2).308  
> 438. Du, Z., Gao, C., ... & Ye, J. (2025). CosyVoice 3: Towards in-the-wild speech generation via scaling-up and post-training. *arXiv:2505.17589*.310  
> 439. Microsoft VibeVoice Team. (2025). VibeVoice: Continuous speech tokenizers and long-form dialogue synthesis. *arXiv:2508.19205* (github.com/microsoft/VibeVoice).173  
> 440. Kyutai Labs. (2025/2026). Continuous audio language models & Pocket TTS. *arXiv:2509.06926* (github.com/kyutai-labs/pocket-tts).315  
> 441. Mistral AI. (2025/2026). Voxtral (arXiv:2507.13264) & Voxtral Realtime (arXiv:2602.11298).316  
> 442. NVIDIA NeMo Speech Team. (2025/2026). Canary-1B-v2 & Parakeet-TDT-0.6B-v3 (arXiv:2509.14128), PersonaPlex (arXiv:2602.06053, Roy et al., github.com/NVIDIA/personaplex), NemotronLabs VoiceChat (arXiv:2609.21967, Balam et al.) & Nemotron 3.5 Transcribe; Kuzmenko, A., et al. (2026). GigaAM Multilingual (*Interspeech 2026*, arXiv:2607.10371, github.com/salute-developers/GigaAM); Hu, H., et al. (2026). Qwen3-TTS (arXiv:2601.15621) & Qwen-Audio-3.0-TTS (arXiv:2607.23938); Liao, S., et al. (2026). Fish Audio S2 (arXiv:2603.08823) & Drama 3 (arXiv:2610.18010).54  
> 443. Kimi Team (2026). Kimi K2.5 (arXiv:2602.02276), Attention Residuals (arXiv:2603.15031) & Kimi K3: Open frontier intelligence (arXiv:2607.24653); GLM-5 Team (2026). GLM-5 (arXiv:2602.15763); Gemma Team (2026). Gemma 4 (arXiv:2607.02770); NVIDIA (2026). Nemotron 3 Super (arXiv:2604.12374), Ultra (arXiv:2606.15007) & Nemotron 3.5 (arXiv:2610.38095); Alibaba Qwen (2026). Qwen3.5-Omni (arXiv:2604.15804) & Qwen3.8-27B; DeepSeek-AI (2026). DeepSeek V4 Pro; Lahoti, A., Dao, T., Gu, A., et al. (2026). Mamba-3 (arXiv:2603.15569); Hatamizadeh, A., Choi, Y., & Kautz, J. (2026). Gated DeltaNet-2 (arXiv:2605.22791); Dao-AILab (2026). FlashAttention-4 (arXiv:2603.05451); Lee, S., et al. (2026). Looped Diffusion LMs (arXiv:2605.26106, NeurIPS 2026); HaCohen, Y., et al. (2026). LTX-2 (arXiv:2601.03233) & LTX-2.5; Wang, Z., et al. (2026). DDT (CVPR 2026, arXiv:2504.05741).4  
> 444. Kumar, A., Nair, N. G., & Patel, V. M. (2027). Scale-wise VAR is secretly discrete diffusion (*WACV 2027*); Norouzi, N., et al. (2027). LVMT: Video Mask Transformer (*WACV 2027*); Fu, Y., & Gabriel, N. (2027). Bounded retrieval control-logic LLM (*AAAI/IAAI 2027*, arXiv:2611.20398); OpenReview ICLR 2027 Corpus (Periodic Weak Spots in Chunked KV-Cache Compression, Variable-Width Transformers, Matryoshka Language Model Suites, SafeBridge: Aligning Safety Across Recurrent Depths, OpenReview:LJvGaCWmFh BF16 FlashAttention-3 backward conservation).15  
> 445. Raschka, S. (2026). *Build a Reasoning Model (From Scratch)* (Manning, ISBN 978-1-63343-467-7) & *LLM Architecture Gallery* (github.com/rasbt/llm-architecture-gallery); Schmidhuber, J. (2022/2025). Annotated history of modern AI and deep learning (arXiv:2212.11279); Канал «Скрытый слой» (2026). *Обучил 6 нейросетей из разных эпох на «Анне Карениной». От перцептрона до трансформера*.116
#### **Obras citadas**

> 1. LLM Architecture Gallery \| Sebastian Raschka, PhD, [https\://sebastianraschka.com/llm-architecture-gallery/](https://sebastianraschka.com/llm-architecture-gallery/)  
> 2. mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/html/2512.24880v2](https://arxiv.org/html/2512.24880v2)  
> 3. 1 Scaling by Thinking in Continuous Space \- arXiv, [https\://arxiv.org/html/2502.05171v1](https://arxiv.org/html/2502.05171v1)  
> 4. Kimi K3: Open Frontier Intelligence \- arXiv, [https\://arxiv.org/pdf/2607.24653](https://arxiv.org/pdf/2607.24653)  
> 5. Rectified Flow \- UT Austin Computer Science, [https\://www\.cs.utexas.edu/\~lqiang/rectflow/html/intro.html](https://www.cs.utexas.edu/~lqiang/rectflow/html/intro.html)  
> 6. Inside the LLM Architecture Gallery \| Sebastian Raschka, PhD, [https\://sebastianraschka.com/blog/2026/llm-architecture-gallery.html](https://sebastianraschka.com/blog/2026/llm-architecture-gallery.html)  
> 7. Annotated history of modern AI and deep neural networks, [https\://shuyuej.com/resources/Annotated-History-of-Modern-AI-and-Deep-Learning.pdf](https://shuyuej.com/resources/Annotated-History-of-Modern-AI-and-Deep-Learning.pdf)  
> 8. machinelearning/docs/02\_-\_resources.md at main \- GitHub, [https\://github.com/diegoandresalvarez/machinelearning/blob/main/docs/02\_-\_resources.md](https://github.com/diegoandresalvarez/machinelearning/blob/main/docs/02_-_resources.md)  
> 9. GitHub \- fla-org/flash-linear-attention: Efficient implementations for, [https\://github.com/fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)  
> 10. Paper page \- DeepSeek-V3.2: Pushing the Frontier of Open Large, [https\://huggingface.co/papers/2512.02556](https://huggingface.co/papers/2512.02556)  
> 11. Qwen3.8 27B (eager) — Architecture, Evals & Inference Performance, [https\://inferencex.semianalysis.com/model/qwen-3-8-27b-eager](https://inferencex.semianalysis.com/model/qwen-3-8-27b-eager)  
> 12. Qwen 3.8 27B Release: A Deep Dive \- Kie.ai, [https\://kie.ai/blog/qwen-3-8-27b-27b-dense-multimodal-local-model](https://kie.ai/blog/qwen-3-8-27b-27b-dense-multimodal-local-model)  
> 13. NVIDIA Nemotron 3: Efficient and Open Intelligence, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-White-Paper.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-White-Paper.pdf)  
> 14. Kimi K3: Moonshot's 2.8T Flagship, Open Weights, 1M Context \- Morph, [https\://www\.morphllm.com/kimi-k3](https://www.morphllm.com/kimi-k3)  
> 15. Paper Digest: ICLR 2027 Top-Rated Submissions & Review Score, [https\://www\.paperdigest.org/2026/11/iclr-2027-papers-highlights/](https://www.paperdigest.org/2026/11/iclr-2027-papers-highlights/)  
> 16. Publications \- Daan de Geus, [https\://daandegeus.com/publications/](https://daandegeus.com/publications/)  
> 17. Nithin Gopalakrishnan Nair, [https\://nithin-gk.github.io/](https://nithin-gk.github.io/)  
> 18. Computer Science \- arXiv, [https\://arxiv.org/list/cs/new?skip=500](https://arxiv.org/list/cs/new?skip=500)  
> 19. Computer Science \- arXiv, [https\://www\.arxiv.org/list/cs/new?skip=875\&show=1000](https://www.arxiv.org/list/cs/new?skip=875&show=1000)  
> 20. Annotated History of Modern AI and Deep Learning, [https\://people.idsia.ch/\~juergen/deep-learning-history.html](https://people.idsia.ch/~juergen/deep-learning-history.html)  
> 21. Optimization Methods for Large-Scale Machine Learning, [https\://epubs.siam.org/doi/10.1137/16M1080173](https://epubs.siam.org/doi/10.1137/16M1080173)  
> 22. Who Invented Deep Learning?, [https\://people.idsia.ch/\~juergen/who-invented-deep-learning.html](https://people.idsia.ch/~juergen/who-invented-deep-learning.html)  
> 23. Taylor expansion of the accumulated rounding error, [https\://papers.baulab.info/papers/also/Linnainmaa-1976.pdf](https://papers.baulab.info/papers/also/Linnainmaa-1976.pdf)  
> 24. Inside Kimi K3 Technical Report \| Towards AI, [https\://towardsai.com/p/machine-learning/inside-kimi-k3-technical-report](https://towardsai.com/p/machine-learning/inside-kimi-k3-technical-report)  
> 25. Kalman Delta Networks: Uncertainty-aware Associative Memory, [https\://arxiv.org/pdf/2609.07816](https://arxiv.org/pdf/2609.07816)  
> 26. GitHub \- kyutai-labs/moshi: Moshi is a speech-text foundation model, [https\://github.com/kyutai-labs/moshi](https://github.com/kyutai-labs/moshi)  
> 27. Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/html/2604.12374v1](https://arxiv.org/html/2604.12374v1)  
> 28. Kimi K3: Open Frontier Intelligence \- arXiv, [https\://arxiv.org/html/2607.24653v2](https://arxiv.org/html/2607.24653v2)  
> 29. DeepSeek-V3 Technical Report \- arXiv, [https\://arxiv.org/pdf/2412.19437](https://arxiv.org/pdf/2412.19437)  
> 30. Qwen/Qwen3.8-27B \- Hugging Face, [https\://huggingface.co/Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)  
> 31. [https\://www\.eigent.ai/blog/deepseek-v4-pro](https://www.eigent.ai/blog/deepseek-v4-pro)  
> 32. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/pdf/2603.15569](https://arxiv.org/pdf/2603.15569)  
> 33. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/pdf/2510.24824](https://arxiv.org/pdf/2510.24824)  
> 34. Attention Residuals \- arXiv, [https\://arxiv.org/pdf/2603.15031](https://arxiv.org/pdf/2603.15031)  
> 35. LLaDA \- Large Language Diffusion Models, [https\://ml-gsai.github.io/LLaDA-demo/](https://ml-gsai.github.io/LLaDA-demo/)  
> 36. Representation Alignment for Generation: Training Diffusion, [https\://www\.alphaxiv.org/abs/2410.06940](https://www.alphaxiv.org/abs/2410.06940)  
> 37. Rectified Diffusion: Straightness Is Not Your Need in Rectified Flow, [https\://arxiv.org/html/2410.07303v1](https://arxiv.org/html/2410.07303v1)  
> 38. LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation, [https\://arxiv.org/html/2606.18023v1](https://arxiv.org/html/2606.18023v1)  
> 39. GQA: Training Generalized Multi-Query Transformer Models ... \- arXiv, [https\://arxiv.org/abs/2305.13245](https://arxiv.org/abs/2305.13245)  
> 40. MAMBA-3: IMPROVED SEQUENCE MODELING USING STATE, [https\://openreview.net/pdf?id=HwCvaJOiCj](https://openreview.net/pdf?id=HwCvaJOiCj)  
> 41. Depth-adaptive Inference of Looped Language Models via ... \- arXiv, [https\://arxiv.org/pdf/2608.09444](https://arxiv.org/pdf/2608.09444)  
> 42. rkstgr/LoopLM: Implementation of "Scaling Latent Reasoning via, [https\://github.com/rkstgr/LoopLM](https://github.com/rkstgr/LoopLM)  
> 43. Running Fewer Loops Removes Refusal Behaviour in Recurrent, [https\://www\.researchgate.net/publication/415749610\_Running\_Fewer\_Loops\_Removes\_Refusal\_Behaviour\_in\_Recurrent-Depth\_Language\_Models](https://www.researchgate.net/publication/415749610_Running_Fewer_Loops_Removes_Refusal_Behaviour_in_Recurrent-Depth_Language_Models)  
> 44. Learning to (Learn at Test Time): RNNs with Expressive Hidden States, [https\://icml.cc/virtual/2025/poster/43617](https://icml.cc/virtual/2025/poster/43617)  
> 45. TEST-TIME TRAINING DONE RIGHT \- ICLR Proceedings, [https\://proceedings.iclr.cc/paper\_files/paper/2026/file/ffbfff81fb78e4bb558273b91e12e318-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/ffbfff81fb78e4bb558273b91e12e318-Paper-Conference.pdf)  
> 46. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://arxiv.org/html/2505.17589v1](https://arxiv.org/html/2505.17589v1)  
> 47. SoundStream: An End-to-End Neural Audio Codec \- arXiv, [https\://arxiv.org/abs/2107.03312](https://arxiv.org/abs/2107.03312)  
> 48. Full-Duplex Speech-to-Speech AI Explained: Audio Tokens and, [https\://safeguard.sh/resources/blog/full-duplex-speech-to-speech-ai-models-explained-audio-tokens-neural-codecs-why-they-sound-human-and-how-to-label-synthetic-speech](https://safeguard.sh/resources/blog/full-duplex-speech-to-speech-ai-models-explained-audio-tokens-neural-codecs-why-they-sound-human-and-how-to-label-synthetic-speech)  
> 49. A Survey of Techniques to Extend the Context Length in Large, [https\://arxiv.org/html/2402.02244v2](https://arxiv.org/html/2402.02244v2)  
> 50. Chinese AI Labs: The Complete Guide to DeepSeek, Qwen, Kimi, [https\://blog.prompt20.com/posts/chinese-ai-labs-complete-guide/](https://blog.prompt20.com/posts/chinese-ai-labs-complete-guide/)  
> 51. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)  
> 52. [unknown\_url](http://docs.google.com/unknown_url)  
> 53. Boosting Long-Context Efficiency with DeepSeek Sparse Attention, [https\://aarnphm.xyz/thoughts/papers/DeepSeek\_V3\_2.pdf](https://aarnphm.xyz/thoughts/papers/DeepSeek_V3_2.pdf)  
> 54. Qwen-Audio-3.0-TTS: Freely Controllable and Highly Robust ... \- arXiv, [https\://arxiv.org/pdf/2607.23938](https://arxiv.org/pdf/2607.23938)  
> 55. Fish Audio S2 Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2603.08823](https://www.alphaxiv.org/abs/2603.08823)  
> 56. Looped Uniform Diffusion Language Models \- arXiv, [https\://arxiv.org/pdf/2610.30066](https://arxiv.org/pdf/2610.30066)  
> 57. Diffusion Language Models: LLaDA, Masked Discrete Diffusion, [https\://iotdigitaltwinplm.com/diffusion-language-models-llada-masked-discrete-diffusion-vs-autoregressive-parallel-decoding-2026/](https://iotdigitaltwinplm.com/diffusion-language-models-llada-masked-discrete-diffusion-vs-autoregressive-parallel-decoding-2026/)  
> 58. arXiv:2506.17298v1 \[cs.CL\] 17 Jun 2025, [https\://arxiv.org/pdf/2506.17298](https://arxiv.org/pdf/2506.17298)  
> 59. V-JEPA 2: Self-Supervised Video Models Enable Understanding, [https\://arxiv.org/html/2506.09985v1](https://arxiv.org/html/2506.09985v1)  
> 60. Revisiting Feature Prediction for Learning Visual Representations, [https\://arxiv.org/abs/2404.08471](https://arxiv.org/abs/2404.08471)  
> 61. mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/pdf/2512.24880](https://arxiv.org/pdf/2512.24880)  
> 62. EFFICIENTLY MODELING LONG SEQUENCES WITH, [https\://openreview.net/pdf?id=uYLFoz1vlAC](https://openreview.net/pdf?id=uYLFoz1vlAC)  
> 63. (PDF) Qwen3-TTS Technical Report \- ResearchGate, [https\://www\.researchgate.net/publication/400002843\_Qwen3-TTS\_Technical\_Report](https://www.researchgate.net/publication/400002843_Qwen3-TTS_Technical_Report)  
> 64. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/pdf/2404.19737](https://arxiv.org/pdf/2404.19737)  
> 65. Muon is Scalable for LLM Training \- arXiv, [https\://arxiv.org/pdf/2502.16982](https://arxiv.org/pdf/2502.16982)  
> 66. Kimi K2: Open Agentic Intelligence \- arXiv, [https\://arxiv.org/html/2507.20534?ref=nextomoro.com](https://arxiv.org/html/2507.20534?ref=nextomoro.com)  
> 67. \[2603.15031\] Attention Residuals \- arXiv, [https\://arxiv.org/abs/2603.15031](https://arxiv.org/abs/2603.15031)  
> 68. personaplex: voice and role control for full duplex conversational, [https\://www\.rivista.ai/wp-content/uploads/2026/01/personaplex\_preprint.pdf](https://www.rivista.ai/wp-content/uploads/2026/01/personaplex_preprint.pdf)  
> 69. NemotronLabs VoiceChat: An Open Full-duplex Speech-to ... \- arXiv, [https\://arxiv.org/pdf/2609.21967](https://arxiv.org/pdf/2609.21967)  
> 70. Moshi: a speech-text foundation model for real-time dialogue, [https\://www\.researchgate.net/publication/384563750\_Moshi\_a\_speech-text\_foundation\_model\_for\_real-time\_dialogue](https://www.researchgate.net/publication/384563750_Moshi_a_speech-text_foundation_model_for_real-time_dialogue)  
> 71. Qwen2.5-Omni Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2503.20215](https://www.alphaxiv.org/abs/2503.20215)  
> 72. roformer: enhanced transformer with rotary position embedding, [https\://zhanggroup.org/teaching/literature/Su\_2022\_RoFormer.pdf](https://zhanggroup.org/teaching/literature/Su_2022_RoFormer.pdf)  
> 73. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/pdf/2607.02770](https://arxiv.org/pdf/2607.02770)  
> 74. HunyuanVideo: A Systematic Framework For Large Video ... \- arXiv, [https\://arxiv.org/html/2412.03603v1](https://arxiv.org/html/2412.03603v1)  
> 75. DeepSeek-V3.2: Pushing the Frontier of Open Large Language, [https\://cocoxu.github.io/CS8803-LLM-spring2026/presentations/2026-03-02/deepseek-v3-2-pushing-the-frontier-of-open-large.pdf](https://cocoxu.github.io/CS8803-LLM-spring2026/presentations/2026-03-02/deepseek-v3-2-pushing-the-frontier-of-open-large.pdf)  
> 76. Optimizing Native Sparse Attention with Latent Attention and Local, [https\://arxiv.org/html/2511.00819v1](https://arxiv.org/html/2511.00819v1)  
> 77. Scaling Latent Reasoning via Looped Language Models, [https\://www\.farez.ai/papers/looped-language-models/](https://www.farez.ai/papers/looped-language-models/)  
> 78. Improving the Training of Rectified Flows \- arXiv, [https\://arxiv.org/html/2405.20320v1](https://arxiv.org/html/2405.20320v1)  
> 79. Efficient Sequence Transduction by Jointly Predicting Tokens and, [https\://huggingface.co/papers/2304.06795](https://huggingface.co/papers/2304.06795)  
> 80. arXiv:2409.05601v1 \[eess.AS\] 9 Sep 2024, [https\://arxiv.org/pdf/2409.05601?](https://arxiv.org/pdf/2409.05601)  
> 81. Parakeet TDT vs. Whisper on Apple Silicon \- Lapis, [https\://lapis.lvrpiz.com/en/blog/parakeet-vs-whisper-apple-silicon](https://lapis.lvrpiz.com/en/blog/parakeet-vs-whisper-apple-silicon)  
> 82. The Perceptron Convergence Theorem \| by dilli\_hangrae \- Medium, [https\://medium.com/@dillihangrae/the-perceptron-convergence-theorem-c71d0efbc334](https://medium.com/@dillihangrae/the-perceptron-convergence-theorem-c71d0efbc334)  
> 83. Novikoff 's Proof for Perceptron Convergence \- Math Stack Exchange, [https\://math.stackexchange.com/questions/2183227/novikoff-s-proof-for-perceptron-convergence](https://math.stackexchange.com/questions/2183227/novikoff-s-proof-for-perceptron-convergence)  
> 84. The Perceptron as a prototype for machine learning theory., [https\://archives.argmin.net/2021/11/04/perceptron/](https://archives.argmin.net/2021/11/04/perceptron/)  
> 85. Visual Feature Extraction by a Multilayered Network of Analog, [https\://www\.semanticscholar.org/paper/Visual-Feature-Extraction-by-a-Multilayered-Network-Fukushima/30ed843e8e1f4893f5885bdc419e1df67b01dde3](https://www.semanticscholar.org/paper/Visual-Feature-Extraction-by-a-Multilayered-Network-Fukushima/30ed843e8e1f4893f5885bdc419e1df67b01dde3)  
> 86. Neocognitron \- Wikipedia, [https\://en.wikipedia.org/wiki/Neocognitron](https://en.wikipedia.org/wiki/Neocognitron)  
> 87. The neocognitron (October 1979–April 1980\) \- The History of AI, [https\://thehistoryofai.com/en/timeline/papers?milestone=neocognitron\&pdf=schmidhuber-2022-historia](https://thehistoryofai.com/en/timeline/papers?milestone=neocognitron&pdf=schmidhuber-2022-historia)  
> 88. Neural Networks for Pattern Recognition, [https\://people.sabanciuniv.edu/berrin/cs512/lectures/Book-Bishop-Neural%20Networks%20for%20Pattern%20Recognition.pdf](https://people.sabanciuniv.edu/berrin/cs512/lectures/Book-Bishop-Neural%20Networks%20for%20Pattern%20Recognition.pdf)  
> 89. 30 years of adaptive neural networks \- Information Systems Laboratory, [https\://www-isl.stanford.edu/\~widrow/papers/j199030years.pdf](https://www-isl.stanford.edu/~widrow/papers/j199030years.pdf)  
> 90. UNIVERSITÉ DU QUÉBEC À RIMOUSKI \- UQAR, [https\://semaphore.uqar.ca/id/eprint/3305/1/Samira\_Mohammadi\_mars2025.pdf](https://semaphore.uqar.ca/id/eprint/3305/1/Samira_Mohammadi_mars2025.pdf)  
> 91. Neural Nets \| Quarterly Reviews of Biophysics \| Cambridge Core, [https\://www\.cambridge.org/core/journals/quarterly-reviews-of-biophysics/article/neural-nets/28E212CF4A4133332FD563BAE6DBAFEC](https://www.cambridge.org/core/journals/quarterly-reviews-of-biophysics/article/neural-nets/28E212CF4A4133332FD563BAE6DBAFEC)  
> 92. On Convergence proofs for perceptrons, [https\://cs.uwaterloo.ca/\~y328yu/classics/novikoff.pdf](https://cs.uwaterloo.ca/~y328yu/classics/novikoff.pdf)  
> 93. Exploration 2.4: Perceptron Convergence Theorem and Proof, [https\://web.engr.oregonstate.edu/\~huanlian/teaching/ML/2024fall/unit2/convergence.html](https://web.engr.oregonstate.edu/~huanlian/teaching/ML/2024fall/unit2/convergence.html)  
> 94. The Perceptron Mistake Bound, [https\://svivek.com/teaching/machine-learning/lectures/slides/perceptron/perceptron-mistake-bound.pdf](https://svivek.com/teaching/machine-learning/lectures/slides/perceptron/perceptron-mistake-bound.pdf)  
> 95. Perceptrons, [https\://academicweb.nd.edu/\~dchiang/teaching/tonn/2024/chapter2.pdf](https://academicweb.nd.edu/~dchiang/teaching/tonn/2024/chapter2.pdf)  
> 96. GitHub \- ishandutta2007/Awesome-Neocognitron, [https\://github.com/ishandutta2007/Awesome-Neocognitron](https://github.com/ishandutta2007/Awesome-Neocognitron)  
> 97. Early History of Support Vector Machines \- ResearchGate, [https\://www\.researchgate.net/publication/297645312\_Early\_History\_of\_Support\_Vector\_Machines](https://www.researchgate.net/publication/297645312_Early_History_of_Support_Vector_Machines)  
> 98. Master's Thesis \- LUTPub, [https\://lutpub.lut.fi/bitstream/handle/10024/163995/diplomityo\_lunttila\_jenni.pdf?sequence=1\&isAllowed=y](https://lutpub.lut.fi/bitstream/handle/10024/163995/diplomityo_lunttila_jenni.pdf?sequence=1&isAllowed=y)  
> 99. Support Vector Method for Novelty Detection, [http\://papers.neurips.cc/paper/1723-support-vector-method-for-novelty-detection.pdf](http://papers.neurips.cc/paper/1723-support-vector-method-for-novelty-detection.pdf)  
> 100. by James Martens A thesis submitted in conformity with ... \- toronto.edu, [https\://www\.cs.toronto.edu/\~jmartens/docs/thesis\_phd\_martens.pdf](https://www.cs.toronto.edu/~jmartens/docs/thesis_phd_martens.pdf)  
> 101. Optimization of Fast Deep Learning Models for Audio Analysis and, [https\://ai.honu.io/misc/Deep%20learning%20networks%20for%20audio%20analysis%20and%20synthesis.pdf](https://ai.honu.io/misc/Deep%20learning%20networks%20for%20audio%20analysis%20and%20synthesis.pdf)  
> 102. Deep Learning Architectures \- A Mathematical Approach \[1, [https\://dokumen.pub/deep-learning-architectures-a-mathematical-approach-1nbsped-9783030367206-9783030367213.html](https://dokumen.pub/deep-learning-architectures-a-mathematical-approach-1nbsped-9783030367206-9783030367213.html)  
> 103. On pattern classification algorithms introduction and survey \- SciSpace, [https\://scispace.com/pdf/on-pattern-classification-algorithms-introduction-and-survey-1zxhwc4y39.pdf](https://scispace.com/pdf/on-pattern-classification-algorithms-introduction-and-survey-1zxhwc4y39.pdf)  
> 104. Deep learning in neural networks: An overview, [https\://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/DeepLearningInNeuralNetworksOverview.JSchmidhuber2015.pdf](https://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/DeepLearningInNeuralNetworksOverview.JSchmidhuber2015.pdf)  
> 105. A Historical Perspective of Adaptive Control and Learning \- arXiv, [https\://arxiv.org/pdf/2108.11336](https://arxiv.org/pdf/2108.11336)  
> 106. A Historical Perspective of Adaptive Control and Learning \- arXiv, [https\://arxiv.org/html/2108.11336v2](https://arxiv.org/html/2108.11336v2)  
> 107. A Theory of Pattern Recognition \- J-Stage, [https\://www\.jstage.jst.go.jp/article/sicejl1962/7/3/7\_3\_180/\_article/-char/en](https://www.jstage.jst.go.jp/article/sicejl1962/7/3/7_3_180/_article/-char/en)  
> 108. Residual Networks, Neural Differential Equations and Transformers, [https\://hal.science/tel-04955468v1/file/Manuscript\_HAL.pdf](https://hal.science/tel-04955468v1/file/Manuscript_HAL.pdf)  
> 109. SELF-ORGANIZING NEURAL NETWORKS FOR STABLE, [https\://sites.bu.edu/steveg/files/2016/06/Gro1993SelfOrganNN.pdf](https://sites.bu.edu/steveg/files/2016/06/Gro1993SelfOrganNN.pdf)  
> 110. Neural Network Models for Pattern Recognition and Associative, [https\://papers.baulab.info/papers/also/Carpenter-1991.pdf](https://papers.baulab.info/papers/also/Carpenter-1991.pdf)  
> 111. Visual Feature Extraction by a Multilayered Network of Analog, [https\://colab.ws/articles/10.1109%2FTSSC.1969.300225](https://colab.ws/articles/10.1109%2FTSSC.1969.300225)  
> 112. Neural network (machine learning) \- Wikipedia, [https\://en.wikipedia.org/wiki/Neural\_network\_(machine\_learning)](https://en.wikipedia.org/wiki/Neural_network_\(machine_learning\))  
> 113. Seppo Linnainmaa \- Wikipedia, la enciclopedia libre, [https\://es.wikipedia.org/wiki/Seppo\_Linnainmaa](https://es.wikipedia.org/wiki/Seppo_Linnainmaa)  
> 114. Taylor expansion of the accumulated rounding error, [https\://www\.semanticscholar.org/paper/Taylor-expansion-of-the-accumulated-rounding-error-Linnainmaa/f49101078fb25f714a9813259ece149581017782](https://www.semanticscholar.org/paper/Taylor-expansion-of-the-accumulated-rounding-error-Linnainmaa/f49101078fb25f714a9813259ece149581017782)  
> 115. History of artificial neural networks \- Wikipedia, [https\://en.wikipedia.org/wiki/History\_of\_artificial\_neural\_networks](https://en.wikipedia.org/wiki/History_of_artificial_neural_networks)  
> 116. Modern Artificial Intelligence in the 1970s \- Bryant McGill \- Substack, [https\://bryantmcgill.substack.com/p/modern-artificial-intelligence-in](https://bryantmcgill.substack.com/p/modern-artificial-intelligence-in)  
> 117. devoted to the Group Method of Data Handling \- GMDH, [http\://www\.gmdh.net/articles/rus/list.pdf](http://www.gmdh.net/articles/rus/list.pdf)  
> 118. Deep Learning in Neural Networks: An Overview Technical Report, [https\://arxiv.org/html/1404.7828v4](https://arxiv.org/html/1404.7828v4)  
> 119. excitatory and inhibitory interactions in localized populations, [https\://case.edu/artsci/math/thomas/b378s08/WilsonCowan1972BiophysicalJournal.pdf](https://case.edu/artsci/math/thomas/b378s08/WilsonCowan1972BiophysicalJournal.pdf)  
> 120. Excitatory and inhibitory interactions in localized populations of, [https\://www\.semanticscholar.org/paper/Excitatory-and-inhibitory-interactions-in-localized-Wilson-Cowan/ebe6859ace06f9fde4edcb46e1c1612c7dd026e1](https://www.semanticscholar.org/paper/Excitatory-and-inhibitory-interactions-in-localized-Wilson-Cowan/ebe6859ace06f9fde4edcb46e1c1612c7dd026e1)  
> 121. Excitatory and Inhibitory Interactions in Localized Populations of, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC1484078/](https://pmc.ncbi.nlm.nih.gov/articles/PMC1484078/)  
> 122. Perceptron PDF \| PDF \| Red neuronal artificial \- Scribd, [https\://es.scribd.com/document/96839153/Perceptron-pdf](https://es.scribd.com/document/96839153/Perceptron-pdf)  
> 123. Eine Einführung \- Literaturverzeichnis \- Neuronale Netze, [https\://www\.neuronalesnetz.de/literaturverzeichnis.html](https://www.neuronalesnetz.de/literaturverzeichnis.html)  
> 124. Excitatory and Inhibitory Interactions in Localized Populations of, [https\://scispace.com/papers/excitatory-and-inhibitory-interactions-in-localized-4861zp0jf0](https://scispace.com/papers/excitatory-and-inhibitory-interactions-in-localized-4861zp0jf0)  
> 125. Hugh R. Wilson \| alphaXiv, [https\://www\.alphaxiv.org/@hugh-r-wilson](https://www.alphaxiv.org/@hugh-r-wilson)  
> 126. Spiking Neuron Models \- Laboratory of Computational Neuroscience, [https\://lcnwww.epfl.ch/gerstner/PUBLICATIONS/SpikingNeuronM-extracts.pdf](https://lcnwww.epfl.ch/gerstner/PUBLICATIONS/SpikingNeuronM-extracts.pdf)  
> 127. Analytic study of the memory storage capacity of a neural network, [https\://www\.semanticscholar.org/paper/Analytic-study-of-the-memory-storage-capacity-of-a-Little-Shaw/55df761c57a71bc14ac36323d3ba49062d48243e](https://www.semanticscholar.org/paper/Analytic-study-of-the-memory-storage-capacity-of-a-Little-Shaw/55df761c57a71bc14ac36323d3ba49062d48243e)  
> 128. Demystifying Deep Learning \[1 ed.\] 9781394205608 \- dokumen.pub, [https\://dokumen.pub/demystifying-deep-learning-1nbsped-9781394205608.html](https://dokumen.pub/demystifying-deep-learning-1nbsped-9781394205608.html)  
> 129. Neocognitron: A self-organizing neural network model for a, [https\://www\.rctn.org/bruno/public/papers/Fukushima1980.pdf](https://www.rctn.org/bruno/public/papers/Fukushima1980.pdf)  
> 130. 过程神经元网络的若干理论问题, [http\://devp-service.oss-cn-beijing.aliyuncs.com/c1bef5bc349340ef8ae8faa19e39d47e/file\_1562050542944.pdf](http://devp-service.oss-cn-beijing.aliyuncs.com/c1bef5bc349340ef8ae8faa19e39d47e/file_1562050542944.pdf)  
> 131. Seppo Linnainmaa \- Wikipedia, [https\://en.wikipedia.org/wiki/Seppo\_Linnainmaa](https://en.wikipedia.org/wiki/Seppo_Linnainmaa)  
> 132. Ring Attention with Blockwise Transformers for Near-Infinite Context., [https\://arxiv.org/pdf/2310.01889](https://arxiv.org/pdf/2310.01889)  
> 133. artificial general intelligence systems challenges \- ResearchGate, [https\://www\.researchgate.net/publication/370818366\_ARTIFICIAL\_GENERAL\_INTELLIGENCE\_SYSTEMS\_CHALLENGES](https://www.researchgate.net/publication/370818366_ARTIFICIAL_GENERAL_INTELLIGENCE_SYSTEMS_CHALLENGES)  
> 134. Neural Networks and Statistical Learning \[2nd ed. 2019\] 978-1-4471, [https\://dokumen.pub/neural-networks-and-statistical-learning-2nd-ed-2019-978-1-4471-7451-6-978-1-4471-7452-3.html](https://dokumen.pub/neural-networks-and-statistical-learning-2nd-ed-2019-978-1-4471-7451-6-978-1-4471-7452-3.html)  
> 135. International Joint Conference on Neural Networks ... \- Gwern.net, [https\://gwern.net/doc/ai/nn/1990-caudill-internationaljointconferenceonneuralnetworks1990-v1.pdf](https://gwern.net/doc/ai/nn/1990-caudill-internationaljointconferenceonneuralnetworks1990-v1.pdf)  
> 136. The eigenvalues of a deterministic neural net \- ScienceDirect \- DOI, [https\://doi.org/10.1016/0025-5564(81)90003-1](https://doi.org/10.1016/0025-5564\(81\)90003-1)  
> 137. Active Filtering: A Predictive Function of Recurrent Circuits of, [https\://www\.annualreviews.org/content/journals/10.1146/annurev-vision-101922-041523?crawler=true](https://www.annualreviews.org/content/journals/10.1146/annurev-vision-101922-041523?crawler=true)  
> 138. Neocognitron \- Scholarpedia, [http\://www\.scholarpedia.org/article/Neocognitron](http://www.scholarpedia.org/article/Neocognitron)  
> 139. a self organizing neural network model for a mechanism of pattern, [https\://pubmed.ncbi.nlm.nih.gov/7370364/](https://pubmed.ncbi.nlm.nih.gov/7370364/)  
> 140. Neural associative memories and sparse coding \- MIT, [https\://www\.mit.edu/\~9.54/fall14/Classes/class07/Palm.pdf](https://www.mit.edu/~9.54/fall14/Classes/class07/Palm.pdf)  
> 141. Lagrangian Density Space-Time Deep Neural Network Topology, [https\://arxiv.org/pdf/2207.12209](https://arxiv.org/pdf/2207.12209)  
> 142. A Connection Between Score Matching and Denoising Autoencoders, [https\://portal.mardi4nfdi.de/wiki/A\_Connection\_Between\_Score\_Matching\_and\_Denoising\_Autoencoders](https://portal.mardi4nfdi.de/wiki/A_Connection_Between_Score_Matching_and_Denoising_Autoencoders)  
> 143. 「量子(68)アニーリングの基礎」の参考文献の参考文献 \- Qiita, [https\://qiita.com/kaizen\_nagoya/items/2b2fe08b5824c6c3c68d](https://qiita.com/kaizen_nagoya/items/2b2fe08b5824c6c3c68d)  
> 144. Untitled \- IIIA-CSIC, [https\://www\.iiia.csic.es/\~raquel.ros/publications/2024\_CCIA\_Sanz\_Proceedings.pdf](https://www.iiia.csic.es/~raquel.ros/publications/2024_CCIA_Sanz_Proceedings.pdf)  
> 145. Proceedings of Abstracts – ICRAMCS 2026 \- Sciencesconf.org, [https\://icramcs2026.sciencesconf.org/data/Proceedings\_Abstracts\_ICRAMCS\_2026.pdf](https://icramcs2026.sciencesconf.org/data/Proceedings_Abstracts_ICRAMCS_2026.pdf)  
> 146. \[PDF\] Learning Disjunction of Conjunctions \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Learning-Disjunction-of-Conjunctions-Valiant/6bee88f11407225011db66795bf0d74f9bedffad](https://www.semanticscholar.org/paper/Learning-Disjunction-of-Conjunctions-Valiant/6bee88f11407225011db66795bf0d74f9bedffad)  
> 147. Connectionist Learning Procedures \- University of Toronto, [https\://www\.cs.toronto.edu/\~hinton/absps/clp.pdf](https://www.cs.toronto.edu/~hinton/absps/clp.pdf)  
> 148. The Lagrangian Brain:A Constraint Mechanics of Mind and Machine, [https\://arxiv.org/html/2611.10737v1](https://arxiv.org/html/2611.10737v1)  
> 149. Important papers in the history of artificial intelligence \- GitHub, [https\://github.com/beamlab-hsph/journalclub](https://github.com/beamlab-hsph/journalclub)  
> 150. Scaling Relationships in Back-Propagation Learning \- Wolfram, [https\://content.wolfram.com/sites/13/2018/02/01-2-7.pdf](https://content.wolfram.com/sites/13/2018/02/01-2-7.pdf)  
> 151. DOCUMENT RESUME TM 011 451 Hinton, Geoffrey E ... \- ERIC, [https\://files.eric.ed.gov/fulltext/ED294889.pdf](https://files.eric.ed.gov/fulltext/ED294889.pdf)  
> 152. A Technical Review of Quantum Computing Use-Cases for Finance, [https\://www\.preprints.org/manuscript/202511.1802](https://www.preprints.org/manuscript/202511.1802)  
> 153. Numerical methods for large-scale minimization \- ECMWF, [https\://www\.ecmwf.int/sites/default/files/elibrary/1991/74609-numerical-methods-large-scale-minimization\_0.pdf](https://www.ecmwf.int/sites/default/files/elibrary/1991/74609-numerical-methods-large-scale-minimization_0.pdf)  
> 154. Systematic Generalization in Connectionist Models \- Róbert Csordás, [https\://robertcsordas.github.io/data/thesis.pdf](https://robertcsordas.github.io/data/thesis.pdf)  
> 155. Understanding Artificial Neural Networks \| PDF \| Deep Learning, [https\://www\.scribd.com/document/817384772/Neural-network-machine-learning](https://www.scribd.com/document/817384772/Neural-network-machine-learning)  
> 156. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/html/2607.02770v2](https://arxiv.org/html/2607.02770v2)  
> 157. Allocating Recurrent Compute in Looped Language Models, [https\://www\.researchgate.net/publication/412820914\_Allocating\_Recurrent\_Compute\_in\_Looped\_Language\_Models](https://www.researchgate.net/publication/412820914_Allocating_Recurrent_Compute_in_Looped_Language_Models)  
> 158. Fish Audio S2 Technical Report \- arXiv, [https\://arxiv.org/html/2603.08823v1](https://arxiv.org/html/2603.08823v1)  
> 159. Optimization Methods for Large-Scale Machine Learning \- arXiv, [https\://arxiv.org/pdf/1606.04838v1.pdf?source=post\_page---------------------------](https://arxiv.org/pdf/1606.04838v1.pdf?source=post_page---------------------------)  
> 160. \[PDF\] SOAP: Improving and Stabilizing Shampoo using Adam, [https\://www\.semanticscholar.org/paper/8c21832fb5a2294281d4190ec53e8bbc3bb74702](https://www.semanticscholar.org/paper/8c21832fb5a2294281d4190ec53e8bbc3bb74702)  
> 161. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.researchgate.net/publication/51050318\_A\_Connection\_Between\_Score\_Matching\_and\_Denoising\_Autoencoders](https://www.researchgate.net/publication/51050318_A_Connection_Between_Score_Matching_and_Denoising_Autoencoders)  
> 162. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.semanticscholar.org/paper/A-Connection-Between-Score-Matching-and-Denoising-Vincent/872bae24c109f7c30e052ac218b17a8b028d08a0](https://www.semanticscholar.org/paper/A-Connection-Between-Score-Matching-and-Denoising-Vincent/872bae24c109f7c30e052ac218b17a8b028d08a0)  
> 163. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.iro.umontreal.ca/\~vincentp/Publications/smdae\_techreport.pdf](https://www.iro.umontreal.ca/~vincentp/Publications/smdae_techreport.pdf)  
> 164. \[N\] New book by Bishop: Deep Learning Foundations and Concepts, [https\://www\.reddit.com/r/MachineLearning/comments/18pp37w/n\_new\_book\_by\_bishop\_deep\_learning\_foundations/](https://www.reddit.com/r/MachineLearning/comments/18pp37w/n_new_book_by_bishop_deep_learning_foundations/)  
> 165. A connection between Score Matching and Denoising Autoencoders, [https\://citeseerx.ist.psu.edu/document?repid=rep1\&type=pdf\&doi=00832729e722d619a8508190ee538ba0dd245946](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=00832729e722d619a8508190ee538ba0dd245946)  
> 166. Score Matching and Denoising Autoencoders: A Connection, [https\://hunterheidenreich.com/notes/machine-learning/generative-models/score-matching-denoising-autoencoders/](https://hunterheidenreich.com/notes/machine-learning/generative-models/score-matching-denoising-autoencoders/)  
> 167. ImageNet Classification with Deep Convolutional Neural Networks, [https\://medium.com/@alriffaud/imagenet-classification-with-deep-convolutional-neural-networks-a-detailed-analysis-of-krizhevsky-d41d6fe418fd](https://medium.com/@alriffaud/imagenet-classification-with-deep-convolutional-neural-networks-a-detailed-analysis-of-krizhevsky-d41d6fe418fd)  
> 168. SOAP: Improving and Stabilizing Shampoo using Adam \- arXiv, [https\://arxiv.org/html/2409.11321v1](https://arxiv.org/html/2409.11321v1)  
> 169. SOAP: Improving and Stabilizing Shampoo using Adam, [https\://www\.researchgate.net/publication/384085944\_SOAP\_Improving\_and\_Stabilizing\_Shampoo\_using\_Adam](https://www.researchgate.net/publication/384085944_SOAP_Improving_and_Stabilizing_Shampoo_using_Adam)  
> 170. Label-Looping: Highly Efficient Decoding for Transducers \- arXiv, [https\://arxiv.org/html/2406.06220v1](https://arxiv.org/html/2406.06220v1)  
> 171. FastConformer, explained \| Quran Lab, [https\://fastconformer.com/](https://fastconformer.com/)  
> 172. Wan2.2 \- Wan AI: Leading AI Video Generation Model, [https\://wan.video/blog/wan2.2](https://wan.video/blog/wan2.2)  
> 173. VibeVoice Technical Report \- arXiv, [https\://arxiv.org/html/2508.19205v1](https://arxiv.org/html/2508.19205v1)  
> 174. FLUX.2 latent-space representation comparison \- Black Forest Labs, [https\://bfl.ai/research/representation-comparison](https://bfl.ai/research/representation-comparison)  
> 175. RWKV (pronounced RwaKuv) is an RNN with great LLM ... \- GitHub, [https\://github.com/blinkdl/rwkv-lm](https://github.com/blinkdl/rwkv-lm)  
> 176. Comparative Analysis of ImageNet Pre-Trained Deep Learning, [https\://arxiv.org/pdf/2402.07595](https://arxiv.org/pdf/2402.07595)  
> 177. Daily Papers \- Hugging Face, [https\://huggingface.co/papers?q=32-layer%20ResNet](https://huggingface.co/papers?q=32-layer+ResNet)  
> 178. High-Performance Large-Scale Image Recognition Without ... \- arXiv, [https\://arxiv.org/pdf/2102.06171](https://arxiv.org/pdf/2102.06171)  
> 179. High-Resolution Image Synthesis With Latent Diffusion Models, [https\://openaccess.thecvf.com/content/CVPR2022/papers/Rombach\_High-Resolution\_Image\_Synthesis\_With\_Latent\_Diffusion\_Models\_CVPR\_2022\_paper.pdf](https://openaccess.thecvf.com/content/CVPR2022/papers/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.pdf)  
> 180. Model Zoo — FiftyOne Docs, [https\://docs.voxel51.com/model\_zoo/](https://docs.voxel51.com/model_zoo/)  
> 181. Foundations of Deep Learning \- Penn State, [https\://www\.cse.psu.edu/\~mzm616/courses/cse580/slides/cse580\_syllabus\_spring2025.pdf](https://www.cse.psu.edu/~mzm616/courses/cse580/slides/cse580_syllabus_spring2025.pdf)  
> 182. TRANSFORMERS AS IN-CONTEXT SAMPLERS \- OpenReview, [https\://openreview.net/pdf?id=Ga6UG3NWAE](https://openreview.net/pdf?id=Ga6UG3NWAE)  
> 183. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \- arXiv, [https\://arxiv.org/html/2503.13427v1](https://arxiv.org/html/2503.13427v1)  
> 184. Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf)  
> 185. Fish Audio Drama 3 Technical Report \- arXiv, [https\://arxiv.org/html/2610.18010v1](https://arxiv.org/html/2610.18010v1)  
> 186. arXiv:2412.13663v2 \[cs.CL\] 19 Dec 2024, [https\://arxiv.org/pdf/2412.13663](https://arxiv.org/pdf/2412.13663)  
> 187. Research Library \| RecurrentDepth.org, [https\://recurrentdepth.org/research](https://recurrentdepth.org/research)  
> 188. Looped Diffusion Language Models \- arXiv, [https\://arxiv.org/pdf/2605.26106](https://arxiv.org/pdf/2605.26106)  
> 189. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/html/2510.24824v1](https://arxiv.org/html/2510.24824v1)  
> 190. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://www\.semanticscholar.org/paper/RoFormer%3A-Enhanced-Transformer-with-Rotary-Position-Su-Ahmed/66c10bf1f11bc1b2d92204d8f8391d087f6de1c4](https://www.semanticscholar.org/paper/RoFormer%3A-Enhanced-Transformer-with-Rotary-Position-Su-Ahmed/66c10bf1f11bc1b2d92204d8f8391d087f6de1c4)  
> 191. Recent Advances in Speech Language Models: A Survey, [https\://aclanthology.org/2025.acl-long.682.pdf](https://aclanthology.org/2025.acl-long.682.pdf)  
> 192. Soap: Improving and stabilizing shampoo using adam. \- arXiv, [https\://arxiv.org/pdf/2409.11321](https://arxiv.org/pdf/2409.11321)  
> 193. nvidia/canary-1b-v2 · Hugging Face, [https\://huggingface.co/nvidia/canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2)  
> 194. LoopFold: Parallelizing Recurrent Depth in Looped Transformers, [https\://arxiv.org/html/2610.35556v1](https://arxiv.org/html/2610.35556v1)  
> 195. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \| alphaXiv, [https\://www\.alphaxiv.org/abs/2503.13427](https://www.alphaxiv.org/abs/2503.13427)  
> 196. LLM Architecture in 2026: What You Need to Know with Sebastian, [https\://podcasts.apple.com/ie/podcast/llm-architecture-in-2026-what-you-need-to-know-with/id1610318868?i=1000761022875](https://podcasts.apple.com/ie/podcast/llm-architecture-in-2026-what-you-need-to-know-with/id1610318868?i=1000761022875)  
> 197. rasbt/llm-architecture-gallery \- GitHub, [https\://github.com/rasbt/llm-architecture-gallery](https://github.com/rasbt/llm-architecture-gallery)  
> 198. A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long, [https\://www\.semanticscholar.org/paper/Smarter%2C-Better%2C-Faster%2C-Longer%3A-A-Modern-Encoder-Warner-Chaffin/8dc5a5f57b5a4564536badf3ca98e5680f313314](https://www.semanticscholar.org/paper/Smarter%2C-Better%2C-Faster%2C-Longer%3A-A-Modern-Encoder-Warner-Chaffin/8dc5a5f57b5a4564536badf3ca98e5680f313314)  
> 199. TabiBERT:A Large-Scale ModernBERT Foundation Model and A, [https\://arxiv.org/html/2512.23065v2](https://arxiv.org/html/2512.23065v2)  
> 200. Kimi K2 Explained: Agentic Architecture & MCP Integration \- Cirra AI, [https\://cirra.ai/articles/kimi-k2-agentic-llm-mcp](https://cirra.ai/articles/kimi-k2-agentic-llm-mcp)  
> 201. when diffusion recommenders stop sampling: preserving generative di, [https\://arxiv.org/pdf/2610.36954](https://arxiv.org/pdf/2610.36954)  
> 202. arXiv:2003.10580v4 \[cs.LG\] 1 Mar 2021, [https\://arxiv.org/pdf/2003.10580](https://arxiv.org/pdf/2003.10580)  
> 203. Convolution-augmented Transformer for Speech Recognition \- arXiv, [https\://arxiv.org/abs/2005.08100](https://arxiv.org/abs/2005.08100)  
> 204. Convolution-augmented Transformer for Speech Recognition \- GptGet, [https\://gptget.net/papers/2005.08100?lang=en](https://gptget.net/papers/2005.08100?lang=en)  
> 205. Audio Representation Learning and Downstream Task Modeling, [https\://openreview.net/pdf/257c18c46a6e177d783e176a6cf6e792b72e58ff.pdf](https://openreview.net/pdf/257c18c46a6e177d783e176a6cf6e792b72e58ff.pdf)  
> 206. LLaMA-Omni2: LLM-based Real-time Spoken Chatbot with ... \- arXiv, [https\://arxiv.org/pdf/2505.02625](https://arxiv.org/pdf/2505.02625)  
> 207. raminmh/l-state-spaces: Sequence Modeling with Structured State, [https\://github.com/raminmh/l-state-spaces](https://github.com/raminmh/l-state-spaces)  
> 208. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864)  
> 209. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://www\.researchgate.net/publication/351019664\_RoFormer\_Enhanced\_Transformer\_with\_Rotary\_Position\_Embedding](https://www.researchgate.net/publication/351019664_RoFormer_Enhanced_Transformer_with_Rotary_Position_Embedding)  
> 210. LoRA: Low-Rank Adaptation of Large Language Models \- arXiv, [https\://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)  
> 211. ON MULTI-TOKEN PREDICTION FOR EFFICIENT LLM INFERENCE, [https\://openreview.net/pdf?id=gKInyC9nlQ](https://openreview.net/pdf?id=gKInyC9nlQ)  
> 212. SigLIP 2: Enhanced Multilingual Encoders \| PDF \- Scribd, [https\://www\.scribd.com/document/863972086/SigLIP-2-Multilingual-Vision-Language-Encoders-with-Improved-Semantic-Understanding-Localization-and-Dense-Features](https://www.scribd.com/document/863972086/SigLIP-2-Multilingual-Vision-Language-Encoders-with-Improved-Semantic-Understanding-Localization-and-Dense-Features)  
> 213. DINOv3 Guide: Train Meta's Self-Supervised Vision Model \- Roboflow, [https\://roboflow.com/blog/train-dinov3](https://roboflow.com/blog/train-dinov3)  
> 214. PABLO GOMEZ ARENILLAS \| Procesado Avanzado de Señales y, [https\://blogs.upm.es/pasd/perfil/8133a865-9acc-4a76-b68b-626327ac6919/](https://blogs.upm.es/pasd/perfil/8133a865-9acc-4a76-b68b-626327ac6919/)  
> 215. Efficiently Modeling Long Sequences with Structured State Spaces, [https\://arxiv.org/abs/2111.00396](https://arxiv.org/abs/2111.00396)  
> 216. Efficiently Modeling Long Sequences with Structured State Spaces, [https\://research.rudrite.com/s4](https://research.rudrite.com/s4)  
> 217. Conditional Variational Autoencoder with Adversarial Learning for, [https\://arxiv.org/abs/2106.06103](https://arxiv.org/abs/2106.06103)  
> 218. Qwen3-TTS Technical Report \- Scilit, [https\://www\.scilit.com/publications/4846dcfdba06efd8bf7fa6a37d5d61ee](https://www.scilit.com/publications/4846dcfdba06efd8bf7fa6a37d5d61ee)  
> 219. Decoupled Diffusion Transformer for Enhanced Image Generation, [https\://www\.studocu.vn/vn/document/truong-dai-hoc-an-giang/assessment-in-education/ddt-decoupled-diffusion-transformer-for-enhanced-image-generation/167900363](https://www.studocu.vn/vn/document/truong-dai-hoc-an-giang/assessment-in-education/ddt-decoupled-diffusion-transformer-for-enhanced-image-generation/167900363)  
> 220. High-Resolution Image Synthesis with Latent Diffusion Models \- arXiv, [https\://arxiv.org/abs/2112.10752](https://arxiv.org/abs/2112.10752)  
> 221. High-Resolution Image Synthesis with Latent Diffusion Models, [https\://research.rudrite.com/latent-diffusion](https://research.rudrite.com/latent-diffusion)  
> 222. Language Models Can Control Their Own Attention \- arXiv, [https\://arxiv.org/html/2609.02737v1](https://arxiv.org/html/2609.02737v1)  
> 223. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design ... \- arXiv, [https\://arxiv.org/html/2603.05451v1](https://arxiv.org/html/2603.05451v1)  
> 224. LEARNING TO COPY, LEARNING TO DEPEND \- OpenReview, [https\://openreview.net/pdf?id=wTZ679dxjO](https://openreview.net/pdf?id=wTZ679dxjO)  
> 225. Elucidating the Design Space of Diffusion-Based Generative Models, [https\://arxiv.org/abs/2206.00364](https://arxiv.org/abs/2206.00364)  
> 226. Learning to Generate and Transfer Data with Rectified Flow \- arXiv, [https\://arxiv.org/abs/2209.03003](https://arxiv.org/abs/2209.03003)  
> 227. Representation Entanglement for Generation: Training Diffusion, [https\://www\.alphaxiv.org/abs/2507.01467](https://www.alphaxiv.org/abs/2507.01467)  
> 228. A U-Shaped Transformer for Efficient End-to-End Pixel Diffusion \- arXiv, [https\://arxiv.org/html/2606.27760v1](https://arxiv.org/html/2606.27760v1)  
> 229. Canary-1B-v2 & Parakeet-TDT-0.6B-v3 \- alphaXiv, [https\://www\.alphaxiv.org/abs/2509.14128](https://www.alphaxiv.org/abs/2509.14128)  
> 230. WHISPER LARGE V3 Speech Recognition Model \- Local AI Master, [https\://localaimaster.com/models/whisper-large-v3](https://localaimaster.com/models/whisper-large-v3)  
> 231. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/html/2404.19737](https://arxiv.org/html/2404.19737)  
> 232. Hybrid Latent Attention for Looped Language Models \- ResearchGate, [https\://www\.researchgate.net/publication/415321441\_Hybrid\_Latent\_Attention\_for\_Looped\_Language\_Models](https://www.researchgate.net/publication/415321441_Hybrid_Latent_Attention_for_Looped_Language_Models)  
> 233. Ring Attention with Blockwise Transformers for Near-Infinite Context, [https\://arxiv.org/abs/2310.01889](https://arxiv.org/abs/2310.01889)  
> 234. Moshi: a speech-text foundation model for real-time dialogue, [https\://research.rudrite.com/moshi](https://research.rudrite.com/moshi)  
> 235. Direct Preference Optimization: Your Language Model is Secretly a, [https\://arxiv.org/abs/2305.18290](https://arxiv.org/abs/2305.18290)  
> 236. EmbeddingRWKV: State-Centric Retrieval with Reusable States, [https\://arxiv.org/html/2601.07861v1](https://arxiv.org/html/2601.07861v1)  
> 237. BRIDGING TRANSFORMERS AND RWKV: TOWARDS EFFICIENT, [https\://openreview.net/pdf?id=kmNqnwA4aV](https://openreview.net/pdf?id=kmNqnwA4aV)  
> 238. paperwave/mamba-3: Mamba SSM architecture \- GitHub, [https\://github.com/paperwave/mamba-3](https://github.com/paperwave/mamba-3)  
> 239. SigLIP 2: Multilingual Vision-Language Encoders with Improved, [https\://arxiv.org/pdf/2502.14786?](https://arxiv.org/pdf/2502.14786)  
> 240. LLaMA-Omni: Seamless Speech Interaction with Large Language, [https\://www\.researchgate.net/publication/383918535\_LLaMA-Omni\_Seamless\_Speech\_Interaction\_with\_Large\_Language\_Models](https://www.researchgate.net/publication/383918535_LLaMA-Omni_Seamless_Speech_Interaction_with_Large_Language_Models)  
> 241. Deep Learning – Foundations and Concepts (Chris Bishop), [https\://news.ycombinator.com/item?id=38605453](https://news.ycombinator.com/item?id=38605453)  
> 242. Hardware-Aligned and Natively Trainable Sparse Attention, [https\://www\.researchgate.net/publication/389091440\_Native\_Sparse\_Attention\_Hardware-Aligned\_and\_Natively\_Trainable\_Sparse\_Attention](https://www.researchgate.net/publication/389091440_Native_Sparse_Attention_Hardware-Aligned_and_Natively_Trainable_Sparse_Attention)  
> 243. \[2412.19437\] DeepSeek-V3 Technical Report \- arXiv, [https\://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)  
> 244. DeepSeek-V3 Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2412.19437](https://www.alphaxiv.org/abs/2412.19437)  
> 245. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/abs/2404.19737](https://arxiv.org/abs/2404.19737)  
> 246. Hyperloop Transformers \- arXiv, [https\://arxiv.org/html/2604.21254v1](https://arxiv.org/html/2604.21254v1)  
> 247. Qwen3 Technical Report \- arXiv, [https\://arxiv.org/html/2505.09388v1](https://arxiv.org/html/2505.09388v1)  
> 248. 1 Introduction \- arXiv, [https\://arxiv.org/html/2610.00232v1](https://arxiv.org/html/2610.00232v1)  
> 249. RWKV Language Model, [https\://wiki.rwkv.com/](https://wiki.rwkv.com/)  
> 250. \[2409.19606\] Hyper-Connections \- arXiv, [https\://arxiv.org/abs/2409.19606](https://arxiv.org/abs/2409.19606)  
> 251. Learning to (Learn at Test Time): RNNs with Expressive Hidden States, [https\://arxiv.org/abs/2407.04620](https://arxiv.org/abs/2407.04620)  
> 252. (PDF) FlashAttention-3: Fast and Accurate Attention with Asynchrony, [https\://www\.researchgate.net/publication/382178162\_FlashAttention-3\_Fast\_and\_Accurate\_Attention\_with\_Asynchrony\_and\_Low-precision](https://www.researchgate.net/publication/382178162_FlashAttention-3_Fast_and_Accurate_Attention_with_Asynchrony_and_Low-precision)  
> 253. Scaling Rectified Flow Transformers for High-Resolution Image, [https\://arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206)  
> 254. 视频与世界模型· 一个产品经理的观察笔记, [https\://www\.yukipeng.com/research/video-model-survey-reader.html](https://www.yukipeng.com/research/video-model-survey-reader.html)  
> 255. \[2408.06072\] CogVideoX: Text-to-Video Diffusion Models with An, [https\://arxiv.org/abs/2408.06072](https://arxiv.org/abs/2408.06072)  
> 256. A Systematic Framework For Large Video Generative Models \- arXiv, [https\://arxiv.org/abs/2412.03603](https://arxiv.org/abs/2412.03603)  
> 257. HunyuanVideo: A Systematic Framework For Large Video ... \- GitHub, [https\://github.com/Tencent-Hunyuan/HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo)  
> 258. GitHub \- Lightricks/LTX-Video: Official repository for LTX-Video, [https\://github.com/Lightricks/ltx-video](https://github.com/Lightricks/ltx-video)  
> 259. LTX-Video : Realtime Video Latent Diffusion \| LTX Research, [https\://ltx.io/publications/ltx-video-realtime-video-latent-diffusion](https://ltx.io/publications/ltx-video-realtime-video-latent-diffusion)  
> 260. Training Diffusion Transformers Is Easier Than You Think, [https\://www\.researchgate.net/publication/384770224\_Representation\_Alignment\_for\_Generation\_Training\_Diffusion\_Transformers\_Is\_Easier\_Than\_You\_Think](https://www.researchgate.net/publication/384770224_Representation_Alignment_for_Generation_Training_Diffusion_Transformers_Is_Easier_Than_You_Think)  
> 261. Looped Diffusion Language Models (NeurIPS 2026\) \- scime atlas, [https\://atlas.scime.ai/paper/95446/looped-diffusion-language-models](https://atlas.scime.ai/paper/95446/looped-diffusion-language-models)  
> 262. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for, [https\://arxiv.org/abs/2412.13663](https://arxiv.org/abs/2412.13663)  
> 263. FunAudioLLM: Voice Understanding and Generation Foundation, [https\://arxiv.org/html/2407.04051v1](https://arxiv.org/html/2407.04051v1)  
> 264. VoiceAssistant-Eval: Benchmarking AI Assistants ... \- OpenReview, [https\://openreview.net/attachment?id=PLWFoRWVci\&name=pdf](https://openreview.net/attachment?id=PLWFoRWVci&name=pdf)  
> 265. Fish-Speech: Leveraging Large Language Models for Advanced, [https\://www\.researchgate.net/publication/385529582\_Fish-Speech\_Leveraging\_Large\_Language\_Models\_for\_Advanced\_Multilingual\_Text-to-Speech\_Synthesis](https://www.researchgate.net/publication/385529582_Fish-Speech_Leveraging_Large_Language_Models_for_Advanced_Multilingual_Text-to-Speech_Synthesis)  
> 266. Ready to Read Deep Learning Foundations and Concepts \- Scribd, [https\://www\.scribd.com/document/1077973245/Ready-to-Read-Deep-Learning-Foundations-and-Concepts](https://www.scribd.com/document/1077973245/Ready-to-Read-Deep-Learning-Foundations-and-Concepts)  
> 267. Machine Learning and Data Science Experts to Follow \- Engatica, [https\://engatica.com/blog/machine-learning-experts-to-follow/](https://engatica.com/blog/machine-learning-experts-to-follow/)  
> 268. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via, [https\://www\.beri.net/learning/deepseek-r1-paper](https://www.beri.net/learning/deepseek-r1-paper)  
> 269. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs ... \- arXiv, [https\://arxiv.org/html/2501.12948v1](https://arxiv.org/html/2501.12948v1)  
> 270. DeepSeek R1 Just Got Eyes with Fireworks Document Inlining, [https\://fireworks.ai/blog/deepseek-r1-got-eyes](https://fireworks.ai/blog/deepseek-r1-got-eyes)  
> 271. AI-Knowledge/sources/frontier-reasoning/md/deepseek-r1 ... \- GitHub, [https\://github.com/frederictriquet/AI-Knowledge/blob/master/sources/frontier-reasoning/md/deepseek-r1.md](https://github.com/frederictriquet/AI-Knowledge/blob/master/sources/frontier-reasoning/md/deepseek-r1.md)  
> 272. Hardware-Aligned and Natively Trainable Sparse Attention, [https\://aclanthology.org/2025.acl-long.1126.pdf](https://aclanthology.org/2025.acl-long.1126.pdf)  
> 273. Foreign Sparse Attention: Effective Distillation into ... \- OpenReview, [https\://openreview.net/pdf?id=SUupmv3fn4](https://openreview.net/pdf?id=SUupmv3fn4)  
> 274. DeepSeek-V3.2: Pushing the Frontier of Open Large Language, [https\://arxiv.org/abs/2512.02556](https://arxiv.org/abs/2512.02556)  
> 275. deepseek-ai/DeepSeek-V3.2 \- Hugging Face, [https\://huggingface.co/deepseek-ai/DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)  
> 276. \[2502.16982\] Muon is Scalable for LLM Training \- arXiv, [https\://arxiv.org/abs/2502.16982](https://arxiv.org/abs/2502.16982)  
> 277. Kimi K2 is the large language model series developed by Moonshot, [https\://github.com/moonshotai/kimi-k2](https://github.com/moonshotai/kimi-k2)  
> 278. Kimi Linear: An Attention Architecture That Outperforms Full Attention, [https\://www\.developersdigest.tech/blog/kimi-linear-attention-architecture-hn-analysis](https://www.developersdigest.tech/blog/kimi-linear-attention-architecture-hn-analysis)  
> 279. Qwen3 · LLM Wiki, [https\://vivarium.sh/wiki/wiki/Qwen3.html](https://vivarium.sh/wiki/wiki/Qwen3.html)  
> 280. The Llama 4 herd: The beginning of a new era of natively ... \- Meta AI, [https\://ai.meta.com/blog/llama-4-multimodal-intelligence/](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)  
> 281. Llama 4 Scout / Maverick — Base / pretrained models \- AI Potluck, [https\://www\.aipotluck.org/product/llama](https://www.aipotluck.org/product/llama)  
> 282. GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models, [https\://arxiv.org/html/2508.06471v1](https://arxiv.org/html/2508.06471v1)  
> 283. Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2512.20848](https://arxiv.org/abs/2512.20848)  
> 284. Report 02 · Scaling up Test-Time Compute with Latent Reasoning, [https\://github.com/asimfish/awesome\_loop\_transformer/blob/main/reports/en/02\_recurrent\_depth\_huginn.md](https://github.com/asimfish/awesome_loop_transformer/blob/main/reports/en/02_recurrent_depth_huginn.md)  
> 285. What Is a Looped Transformer? Complete Guide to Recurrent Depth, [https\://tosea.ai/blog/looped-transformer-recurrent-depth-astra-guide](https://tosea.ai/blog/looped-transformer-recurrent-depth-astra-guide)  
> 286. Looped Language Models: Ouro, [https\://ouro-llm.github.io/](https://ouro-llm.github.io/)  
> 287. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/abs/2510.24824](https://arxiv.org/abs/2510.24824)  
> 288. Titans: Learning to Memorize at Test Time \- arXiv, [https\://arxiv.org/html/2501.00663v1](https://arxiv.org/html/2501.00663v1)  
> 289. \[2505.23884\] Test-Time Training Done Right \- arXiv, [https\://arxiv.org/abs/2505.23884](https://arxiv.org/abs/2505.23884)  
> 290. Test-Time Training Done Right \- OpenReview, [https\://openreview.net/forum?id=Tb9qAxT3xv](https://openreview.net/forum?id=Tb9qAxT3xv)  
> 291. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \- arXiv, [https\://arxiv.org/abs/2503.13427](https://arxiv.org/abs/2503.13427)  
> 292. GitHub \- ML-GSAI/LLaDA: Official PyTorch implementation for, [https\://github.com/ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)  
> 293. (PDF) Mercury: Ultra-Fast Language Models Based on Diffusion, [https\://www\.researchgate.net/publication/392941742\_Mercury\_Ultra-Fast\_Language\_Models\_Based\_on\_Diffusion](https://www.researchgate.net/publication/392941742_Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion)  
> 294. \[2508.15487\] Dream 7B: Diffusion Large Language Models \- arXiv, [https\://arxiv.org/abs/2508.15487](https://arxiv.org/abs/2508.15487)  
> 295. Alibaba's Wan 2.2 Video Models Adopt a New Architecture To Sort, [https\://www\.deeplearning.ai/the-batch/alibabas-wan-2-2-video-models-adopt-a-new-architecture-to-sort-noisy-from-less-noisy-inputs](https://www.deeplearning.ai/the-batch/alibabas-wan-2-2-video-models-adopt-a-new-architecture-to-sort-noisy-from-less-noisy-inputs)  
> 296. Wan2.2: Alibaba's Open‑Source Breakthrough in AI Video Generation, [https\://rits.shanghai.nyu.edu/ai/wan2-2-alibabas-open%E2%80%91source-breakthrough-in-ai-video-generation/](https://rits.shanghai.nyu.edu/ai/wan2-2-alibabas-open%E2%80%91source-breakthrough-in-ai-video-generation/)  
> 297. Best Video Generation AI Models in 2026 \| Pinggy Blog, [https\://pinggy.io/blog/best\_video\_generation\_ai\_models/](https://pinggy.io/blog/best_video_generation_ai_models/)  
> 298. Paper page \- HunyuanVideo 1.5 Technical Report \- Hugging Face, [https\://huggingface.co/papers/2511.18870](https://huggingface.co/papers/2511.18870)  
> 299. FLUX.2: Frontier Visual Intelligence \| Black Forest Labs, [https\://bfl.ai/blog/flux-2](https://bfl.ai/blog/flux-2)  
> 300. SigLIP 2 Explained: ImageNet Zero-Shot Accuracy & Benchmarks, [https\://biff.ai/releases-under-the-radar-siglip-2/](https://biff.ai/releases-under-the-radar-siglip-2/)  
> 301. DINOv3 \- alphaXiv, [https\://www\.alphaxiv.org/abs/2508.10104](https://www.alphaxiv.org/abs/2508.10104)  
> 302. \[2508.10104\] DINOv3 \- arXiv, [https\://arxiv.org/abs/2508.10104](https://arxiv.org/abs/2508.10104)  
> 303. Qwen3-Omni Technical Report \- arXiv, [https\://arxiv.org/html/2509.17765v1](https://arxiv.org/html/2509.17765v1)  
> 304. Qwen3-Omni Technical Report \| alphaXiv, [https\://www\.alphaxiv.org/abs/2509.17765](https://www.alphaxiv.org/abs/2509.17765)  
> 305. \[2503.20215\] Qwen2.5-Omni Technical Report \- arXiv, [https\://arxiv.org/abs/2503.20215](https://arxiv.org/abs/2503.20215)  
> 306. Step-Audio: Unified Understanding and Generation in Intelligent, [https\://arxiv.org/html/2502.11946v2](https://arxiv.org/html/2502.11946v2)  
> 307. VoiceAssistant-Eval: Benchmarking AI Assistants across Listening, [https\://arxiv.org/html/2509.22651v1](https://arxiv.org/html/2509.22651v1)  
> 308. \[2505.02625\] LLaMA-Omni2: LLM-based Real-time Spoken Chatbot, [https\://arxiv.org/abs/2505.02625](https://arxiv.org/abs/2505.02625)  
> 309. LLaMA-Omni2: LLM-based Real-time Spoken Chatbot with, [https\://www\.chapterpal.com/s/m3i8y4lz/llama-omni2-llm-based-real-time-spoken-chatbot-with-autoregressive-streaming-speech-synthesis](https://www.chapterpal.com/s/m3i8y4lz/llama-omni2-llm-based-real-time-spoken-chatbot-with-autoregressive-streaming-speech-synthesis)  
> 310. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://arxiv.org/abs/2505.17589](https://arxiv.org/abs/2505.17589)  
> 311. GitHub \- ai4s-research/awesome-text-to-speech: A curated list of the, [https\://github.com/ai4s-research/awesome-text-to-speech](https://github.com/ai4s-research/awesome-text-to-speech)  
> 312. Open-source text to speech compared (2026) \- Bland AI, [https\://www\.bland.ai/blog/open-source-tts-compared](https://www.bland.ai/blog/open-source-tts-compared)  
> 313. 10 Best Open Source TTS Models in 2026 (License-Checked), [https\://www\.cekura.ai/blogs/open-source-tts](https://www.cekura.ai/blogs/open-source-tts)  
> 314. \[2508.19205\] VibeVoice Technical Report \- arXiv, [https\://arxiv.org/abs/2508.19205](https://arxiv.org/abs/2508.19205)  
> 315. Continuous Audio Language Models \- arXiv, [https\://arxiv.org/html/2509.06926v3](https://arxiv.org/html/2509.06926v3)  
> 316. Voxtral \- arXiv, [https\://arxiv.org/html/2507.13264v1](https://arxiv.org/html/2507.13264v1)  
> 317. GitHub \- salute-developers/GigaAM: Foundational Model for Speech, [https\://github.com/salute-developers/GigaAM](https://github.com/salute-developers/GigaAM)  
> 318. DeepSeek V4 Pro Hardware Requirements: RAM, VRAM & GPU, [https\://shop.zimaspace.com/pages/deepseek-v4-pro-hardware-requirements](https://shop.zimaspace.com/pages/deepseek-v4-pro-hardware-requirements)  
> 319. deepseek-v4-pro-0813-2026-en.md \- GitHub Gist, [https\://gist.github.com/sing1ee/4a9df17182e25b176416b6c99cf76555](https://gist.github.com/sing1ee/4a9df17182e25b176416b6c99cf76555)  
> 320. \[2602.02276\] Kimi K2.5: Visual Agentic Intelligence \- arXiv, [https\://arxiv.org/abs/2602.02276](https://arxiv.org/abs/2602.02276)  
> 321. GLM-5: from Vibe Coding to Agentic Engineering \- arXiv, [https\://arxiv.org/pdf/2602.15763](https://arxiv.org/pdf/2602.15763)  
> 322. GLM-5 / GLM-5.1 — Architecture, Evals & Inference Performance, [https\://inferencex.semianalysis.com/model/glm-5-1](https://inferencex.semianalysis.com/model/glm-5-1)  
> 323. GLM-5: Zhipu AI's Agentic Engineering Breakthrough \- LLM Stats, [https\://llm-stats.com/blog/research/glm-5-launch](https://llm-stats.com/blog/research/glm-5-launch)  
> 324. google/gemma-4-31B · Hugging Face, [https\://huggingface.co/google/gemma-4-31B](https://huggingface.co/google/gemma-4-31B)  
> 325. Gemma 4 — Base / pretrained models — Open Source AI Map, [https\://www\.aipotluck.org/product/gemma](https://www.aipotluck.org/product/gemma)  
> 326. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf)  
> 327. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/html/2610.38095v1](https://arxiv.org/html/2610.38095v1)  
> 328. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/abs/2603.15569](https://arxiv.org/abs/2603.15569)  
> 329. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/html/2603.15569v1](https://arxiv.org/html/2603.15569v1)  
> 330. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://www\.wispaper.ai/en/blog/mamba-3-improved-sequence-modeling-using-state-space-principles-20260320/eng](https://www.wispaper.ai/en/blog/mamba-3-improved-sequence-modeling-using-state-space-principles-20260320/eng)  
> 331. Allocating Recurrent Compute in Looped Language Models \- arXiv, [https\://arxiv.org/html/2608.18230v1](https://arxiv.org/html/2608.18230v1)  
> 332. (PDF) FlashAttention-4: Algorithm and Kernel Pipelining Co-Design, [https\://www\.researchgate.net/publication/401599856\_FlashAttention-4\_Algorithm\_and\_Kernel\_Pipelining\_Co-Design\_for\_Asymmetric\_Hardware\_Scaling](https://www.researchgate.net/publication/401599856_FlashAttention-4_Algorithm_and_Kernel_Pipelining_Co-Design_for_Asymmetric_Hardware_Scaling)  
> 333. \[2605.26106\] Looped Diffusion Language Models \- arXiv, [https\://arxiv.org/abs/2605.26106](https://arxiv.org/abs/2605.26106)  
> 334. Hyperloop Transformers \- arXiv, [https\://arxiv.org/pdf/2604.21254](https://arxiv.org/pdf/2604.21254)  
> 335. LTX-2: Efficient Joint Audio-Visual Foundation Model \- arXiv, [https\://arxiv.org/html/2601.03233v1](https://arxiv.org/html/2601.03233v1)  
> 336. (PDF) LTX-2: Efficient Joint Audio-Visual Foundation Model, [https\://www\.researchgate.net/publication/399522516\_LTX-2\_Efficient\_Joint\_Audio-Visual\_Foundation\_Model](https://www.researchgate.net/publication/399522516_LTX-2_Efficient_Joint_Audio-Visual_Foundation_Model)  
> 337. LTX 2.5: video con IA y sonido, hasta 4K \- Morphic, [https\://morphic.com/es/resources/models/ltx-2-5](https://morphic.com/es/resources/models/ltx-2-5)  
> 338. DDT: Decoupled Diffusion Transformer \| CVF Open Access, [https\://openaccess.thecvf.com/content/CVPR2026/papers/Wang\_DDT\_Decoupled\_Diffusion\_Transformer\_CVPR\_2026\_paper.pdf](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_DDT_Decoupled_Diffusion_Transformer_CVPR_2026_paper.pdf)  
> 339. GitHub \- NVIDIA/personaplex, [https\://github.com/NVIDIA/personaplex](https://github.com/NVIDIA/personaplex)  
> 340. NemotronLabs VoiceChat: An Open Full-duplex Speech-to ... \- arXiv, [https\://arxiv.org/abs/2609.21967](https://arxiv.org/abs/2609.21967)  
> 341. Qwen3-TTS Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2601.15621](https://www.alphaxiv.org/abs/2601.15621)  
> 342. Qwen3.5-Omni Technical Report \- arXiv, [https\://arxiv.org/html/2604.15804v2](https://arxiv.org/html/2604.15804v2)  
> 343. Fish Audio Drama 3 Technical Report \- arXiv, [https\://arxiv.org/pdf/2610.18010](https://arxiv.org/pdf/2610.18010)  
> 344. kyutai/pocket-tts \- Hugging Face, [https\://huggingface.co/kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts)  
> 345. Voxtral Realtime \- arXiv, [https\://arxiv.org/pdf/2602.11298](https://arxiv.org/pdf/2602.11298)  
> 346. \[2607.10371\] GigaAM Multilingual: Foundation Model for ... \- arXiv, [https\://arxiv.org/abs/2607.10371](https://arxiv.org/abs/2607.10371)  
> 347. GigaAM Multilingual \- arXiv, [https\://arxiv.org/pdf/2607.10371](https://arxiv.org/pdf/2607.10371)  
> 348. Nemotron 3.5 Transcribe Technical Report \- Research at NVIDIA, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf)  
> 349. Exploiting Biases in Attention for Transformers \- arXiv, [https\://arxiv.org/html/2611.04657](https://arxiv.org/html/2611.04657)  
> 350. You Only Flow Once: Calibrated and Real-Time Radar Pose ... \- arXiv, [https\://arxiv.org/abs/2608.09579](https://arxiv.org/abs/2608.09579)  
> 351. GESTALT: Fast, Generalizable Histopathology Image Synthesis from, [https\://arxiv.org/abs/2611.01141](https://arxiv.org/abs/2611.01141)  
> 352. WHY FLASHATTENTION GRADIENTS BLOW UP LATE IN TRAINING, [https\://openreview.net/pdf?id=LJvGaCWmFh](https://openreview.net/pdf?id=LJvGaCWmFh)  
> 353. Qwen 3.5 to 3.8: Alibaba Open-Weights Guide (2026) \- Codersera, [https\://codersera.com/blog/qwen-3-5-complete-guide-2026/](https://codersera.com/blog/qwen-3-5-complete-guide-2026/)  
> 354. DeepSeek-V3: The 671B MoE Model You Can Run Locally in 2026, [https\://dev.to/rams901/deepseek-v3-the-671b-moe-model-you-can-run-locally-in-2026-30o4](https://dev.to/rams901/deepseek-v3-the-671b-moe-model-you-can-run-locally-in-2026-30o4)  
> 355. DeepSeek R1: Reasoning Model Benchmarks & How to Use, [https\://deepseekai.guide/models/deepseek-r1/](https://deepseekai.guide/models/deepseek-r1/)  
> 356. meta-llama/Llama-4-Maverick-17B-128E-Instruct \- Hugging Face, [https\://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct)  
> 357. Qwen/Qwen3-235B-A22B-Instruct-2507 \- Hugging Face, [https\://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507)  
> 358. GLM-4.5 by Z.ai — Specs, Benchmarks, Pricing \| AI/TLDR, [https\://ai-tldr.dev/models/glm-4-5/](https://ai-tldr.dev/models/glm-4-5/)  
> 359. DeepSeek V3.2 Explained: How Data, RL, and Sparse Attention, [https\://kili-technology.com/blog/data-story-deepseek-v3-2](https://kili-technology.com/blog/data-story-deepseek-v3-2)  
> 360. nvidia / nemotron-3-nano-30b-a3b, [https\://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-nano-30b-a3b](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-nano-30b-a3b)  
> 361. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/html/2607.02770v1](https://arxiv.org/html/2607.02770v1)  
> 362. AI Models database \- Epoch AI, [https\://epoch.ai/data/all\_ai\_models.csv](https://epoch.ai/data/all_ai_models.csv)  
> 363. qwen3-8-27b-2026-en.md \- GitHub Gist, [https\://gist.github.com/sing1ee/4864458ec409d10d7accaa5c3a0e31ad](https://gist.github.com/sing1ee/4864458ec409d10d7accaa5c3a0e31ad)  
> 364. (PDF) What RL on Expert-Built Tasks Teaches Nemotron 3.5 Super, [https\://www\.researchgate.net/publication/418027056\_What\_RL\_on\_Expert-Built\_Tasks\_Teaches\_Nemotron\_35\_Super](https://www.researchgate.net/publication/418027056_What_RL_on_Expert-Built_Tasks_Teaches_Nemotron_35_Super)  
> 365. 2-3x parameter efficiency achieved by Looped Language Models, [https\://note.com/ainest/n/na07f61d4b3f9?hl=en](https://note.com/ainest/n/na07f61d4b3f9?hl=en)  
> 366. Large Language Diffusion Models \- arXiv, [https\://arxiv.org/html/2502.09992v3](https://arxiv.org/html/2502.09992v3)  
> 367. Continuous-Space Diffusion and Flow Language Models: A Survey, [https\://www\.preprints.org/frontend/manuscript/08712a3d1efdbe2664ab275bca8a4f0a/download\_pub](https://www.preprints.org/frontend/manuscript/08712a3d1efdbe2664ab275bca8a4f0a/download_pub)  
> 368. \[2502.14786\] SigLIP 2: Multilingual Vision-Language Encoders with, [https\://arxiv.org/abs/2502.14786](https://arxiv.org/abs/2502.14786)  
> 369. SigLIP 2 review: pricing and verdict (2026) \- ReviewRamble, [https\://www\.reviewramble.com/models/siglip-2](https://www.reviewramble.com/models/siglip-2)  
> 370. V-JEPA 2: Self-Supervised Video Models Enable Understanding, [https\://arxiv.org/abs/2506.09985](https://arxiv.org/abs/2506.09985)  
> 371. Paper page \- DINOv3 \- Hugging Face, [https\://huggingface.co/papers/2508.10104](https://huggingface.co/papers/2508.10104)  
> 372. HunyuanVideo: A Systematic Framework For Large Video ... \- alphaXiv, [https\://www\.alphaxiv.org/abs/2412.03603](https://www.alphaxiv.org/abs/2412.03603)  
> 373. Wan 2.2, HunyuanVideo & LTX-2.3 GPU VRAM Requirements, [https\://www\.spheron.network/blog/ai-video-generation-gpu-guide/](https://www.spheron.network/blog/ai-video-generation-gpu-guide/)  
> 374. A Very Big Video Reasoning Suite \- arXiv, [https\://arxiv.org/html/2602.20159v1](https://arxiv.org/html/2602.20159v1)  
> 375. whisper-large-v3.md \- transcribe.cpp \- GitHub, [https\://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/whisper-large-v3.md](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/whisper-large-v3.md)  
> 376. Multi-Emotion Modeling for Instruction-Following TTS \- arXiv, [https\://arxiv.org/html/2608.30325v1](https://arxiv.org/html/2608.30325v1)  
> 377. Qwen3-TTS Technical Report \- arXiv, [https\://arxiv.org/html/2601.15621v1](https://arxiv.org/html/2601.15621v1)  
> 378. Fish Speech \- Fish Audio, [https\://speech.fish.audio/](https://speech.fish.audio/)  
> 379. (PDF) Qwen3-Omni Technical Report \- ResearchGate, [https\://www\.researchgate.net/publication/395725723\_Qwen3-Omni\_Technical\_Report](https://www.researchgate.net/publication/395725723_Qwen3-Omni_Technical_Report)  
> 380. PersonaPlex: Voice and Role Control for Full Duplex Conversational, [https\://www\.alphaxiv.org/abs/2602.06053](https://www.alphaxiv.org/abs/2602.06053)  
> 381. DeepSeek-V3.2-Exp/DeepSeek\_V3\_2.pdf at main ... \- GitHub, [https\://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek\_V3\_2.pdf](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf)  
> 382. TILELANG: BRIDGE PROGRAMMABILITY AND PERFORMANCE IN, [https\://proceedings.iclr.cc/paper\_files/paper/2026/file/76fb92288bf90360c527efb0d1c2aba6-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/76fb92288bf90360c527efb0d1c2aba6-Paper-Conference.pdf)  
> 383. DeepSeek-V3/README.md at main \- GitHub, [https\://github.com/deepseek-ai/DeepSeek-V3/blob/main/README.md](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README.md)  
> 384. mHC-manifold-constrained-hyper-connections \- GitHub, [https\://github.com/tokenbender/mHC-manifold-constrained-hyper-connections](https://github.com/tokenbender/mHC-manifold-constrained-hyper-connections)  
> 385. Releases · fla-org/flash-linear-attention \- GitHub, [https\://github.com/fla-org/flash-linear-attention/releases](https://github.com/fla-org/flash-linear-attention/releases)  
> 386. Mamba-3 public release · state-spaces/mamba3-mimo-187m at, [https\://huggingface.co/state-spaces/mamba3-mimo-187m/commit/8fd6e9eb7b795f2e15d7f6353251d0137980c43e](https://huggingface.co/state-spaces/mamba3-mimo-187m/commit/8fd6e9eb7b795f2e15d7f6353251d0137980c43e)  
> 387. tomg-group-umd/huginn-0125 \- Hugging Face, [https\://huggingface.co/tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125)  
> 388. a1600012888/LaCT: Code release for paper "Test-Time ... \- GitHub, [https\://github.com/a1600012888/LaCT](https://github.com/a1600012888/LaCT)  
> 389. Paper page \- SigLIP 2: Multilingual Vision-Language Encoders with, [https\://huggingface.co/papers/2502.14786](https://huggingface.co/papers/2502.14786)  
> 390. Revealing Massive Activations in Diffusion Transformers \- arXiv, [https\://arxiv.org/html/2605.13974v2](https://arxiv.org/html/2605.13974v2)  
> 391. High-Resolution Image Synthesis with Latent Diffusion Models, [https\://github.com/compvis/latent-diffusion](https://github.com/compvis/latent-diffusion)  
> 392. Qwen3-TTS is an open-source series of TTS models ... \- GitHub, [https\://github.com/QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)  
> 393. Steering intonational tunes in text-to-speech synthesis \- arXiv, [https\://arxiv.org/html/2610.27403v1](https://arxiv.org/html/2610.27403v1)  
> 394. Qwen3-omni is a natively end-to-end, omni-modal LLM ... \- GitHub, [https\://github.com/QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni)  
> 395. (PDF) Step size self-adaptation for SGD \- ResearchGate, [https\://www\.researchgate.net/publication/350699516\_Step\_size\_self-adaptation\_for\_SGD](https://www.researchgate.net/publication/350699516_Step_size_self-adaptation_for_SGD)  
> 396. Pascal Vincent \- DBLP, [https\://dblp.org/pid/43/861](https://dblp.org/pid/43/861)  
> 397. A Systematic Framework For Large Video Generative Models, [https\://www\.chapterpal.com/s/3p2aksnp/hunyuanvideo-a-systematic-framework-for-large-video-generative-models](https://www.chapterpal.com/s/3p2aksnp/hunyuanvideo-a-systematic-framework-for-large-video-generative-models)  
> 398. A Survey of Linear Attention: Algorithm, Theory, Application, and, [https\://www\.techrxiv.org/doi/pdf/10.36227/techrxiv.177032877.70562626](https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.177032877.70562626)  
> 399. Titans: Learning to Memorize at Test Time \- NeurIPS 2026, [https\://neurips.cc/virtual/2025/poster/119639](https://neurips.cc/virtual/2025/poster/119639)  
> 400. \[2409.11321\] SOAP: Improving and Stabilizing Shampoo using Adam, [https\://arxiv.org/abs/2409.11321](https://arxiv.org/abs/2409.11321)  
> 401. SOAP: Improving and Stabilizing Shampoo using Adam for, [https\://openreview.net/forum?id=IDxZhXrpNf](https://openreview.net/forum?id=IDxZhXrpNf)  
> 402. tencent/HunyuanVideo-I2V \- Byte Goose AI, [https\://bytegoose.com/models/518](https://bytegoose.com/models/518)  
> 403. LTX-2: Efficient Joint Audio-Visual Foundation Model \| alphaXiv, [https\://www\.alphaxiv.org/abs/2601.03233](https://www.alphaxiv.org/abs/2601.03233)  
> 404. \[PDF\] Large Language Diffusion Models \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Large-Language-Diffusion-Models-Nie-Zhu/0d11a9674b68216b92e08cf7617a93fbd3fb91f4](https://www.semanticscholar.org/paper/Large-Language-Diffusion-Models-Nie-Zhu/0d11a9674b68216b92e08cf7617a93fbd3fb91f4)  
> 405. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for, [https\://portkey.ai/blog/smarter-better-faster-longer-a-modern-bidirectional-encoder-for-fast-memory-efficient-and-long-context-finetuning-and-inference-summary-2/](https://portkey.ai/blog/smarter-better-faster-longer-a-modern-bidirectional-encoder-for-fast-memory-efficient-and-long-context-finetuning-and-inference-summary-2/)  
> 406. STT Kyutai Operator \- LOPs, [https\://docs.dotsimulate.com/operators/pipelines/stt\_kyutai/](https://docs.dotsimulate.com/operators/pipelines/stt_kyutai/)  
> 407. FunAudioLLM: Voice Understanding and Generation Foundation, [https\://arxiv.org/abs/2407.04051](https://arxiv.org/abs/2407.04051)  
> 408. Voice Understanding and Generation Foundation Models for Natural, [https\://huggingface.co/papers/2407.04051](https://huggingface.co/papers/2407.04051)  
> 409. NeurIPS Poster Jailbreak-AudioBench: In-Depth Evaluation and, [https\://neurips.cc/virtual/2025/poster/121592](https://neurips.cc/virtual/2025/poster/121592)  
> 410. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://www\.semanticscholar.org/paper/CosyVoice-3%3A-Towards-In-the-wild-Speech-Generation-Du-Gao/138a2de840af1726ec5daa51c43e44825b51f528](https://www.semanticscholar.org/paper/CosyVoice-3%3A-Towards-In-the-wild-Speech-Generation-Du-Gao/138a2de840af1726ec5daa51c43e44825b51f528)  
> 411. Zhengyan Zhang \- Google 学术搜索, [https\://scholar.google.com/citations?user=GJ0K8HEAAAAJ\&hl=zh-CN](https://scholar.google.com/citations?user=GJ0K8HEAAAAJ&hl=zh-CN)  
> 412. \[2512.24880\] mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/abs/2512.24880](https://arxiv.org/abs/2512.24880)  
> 413. \[2507.20534\] Kimi K2: Open Agentic Intelligence \- arXiv, [https\://arxiv.org/abs/2507.20534](https://arxiv.org/abs/2507.20534)  
> 414. (PDF) Kimi Linear: An Expressive, Efficient Attention Architecture, [https\://www\.researchgate.net/publication/397088634\_Kimi\_Linear\_An\_Expressive\_Efficient\_Attention\_Architecture](https://www.researchgate.net/publication/397088634_Kimi_Linear_An_Expressive_Efficient_Attention_Architecture)  
> 415. Qwen3 is the large language model series developed by ... \- GitHub, [https\://github.com/qwenLM/qwen3](https://github.com/qwenLM/qwen3)  
> 416. Paper page \- Scaling Latent Reasoning via Looped Language Models, [https\://huggingface.co/papers/2510.25741](https://huggingface.co/papers/2510.25741)  
> 417. Bohong Wu \- Google Scholar, [https\://scholar.google.com/citations?user=iVx8sqAAAAAJ\&hl=en](https://scholar.google.com/citations?user=iVx8sqAAAAAJ&hl=en)  
> 418. RWKV-7 ”Goose” with Expressive Dynamic State Evolution \- arXiv, [https\://arxiv.org/html/2503.14456v2](https://arxiv.org/html/2503.14456v2)  
> 419. \[2502.09992\] Large Language Diffusion Models \- arXiv, [https\://arxiv.org/abs/2502.09992](https://arxiv.org/abs/2502.09992)  
> 420. Revision History for Mercury: Ultra-Fast Language Models, [https\://openreview.net/revisions?id=9pvOtC5Cuj](https://openreview.net/revisions?id=9pvOtC5Cuj)  
> 421. Wan-AI/Wan2.2-TI2V-5B \- Hugging Face, [https\://huggingface.co/Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)  
> 422. Wan: Open and Advanced Large-Scale Video Generative Models, [https\://arxiv.org/abs/2503.20314](https://arxiv.org/abs/2503.20314)  
> 423. Wan-AI/Wan2.2-T2V-A14B \- Hugging Face, [https\://huggingface.co/Wan-AI/Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B)  
> 424. \[2511.18870\] HunyuanVideo 1.5 Technical Report \- arXiv, [https\://arxiv.org/abs/2511.18870](https://arxiv.org/abs/2511.18870)  
> 425. Revision History for DINOv3 \- OpenReview, [https\://openreview.net/revisions?id=3osoGC7A6B](https://openreview.net/revisions?id=3osoGC7A6B)  
> 426. Paper page \- Qwen2.5-Omni Technical Report \- Hugging Face, [https\://huggingface.co/papers/2503.20215](https://huggingface.co/papers/2503.20215)  
> 427. \[PDF\] Qwen3-Omni Technical Report \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Qwen3-Omni-Technical-Report-Xu-Guo/edfa18a4dd07afe54d18bab5c0dd3e24596ef9ef](https://www.semanticscholar.org/paper/Qwen3-Omni-Technical-Report-Xu-Guo/edfa18a4dd07afe54d18bab5c0dd3e24596ef9ef)  
> 428. Paper page \- LLaMA-Omni2: LLM-based Real-time Spoken Chatbot, [https\://huggingface.co/papers/2505.02625](https://huggingface.co/papers/2505.02625)  
> 429. Qingkai Fang \- Google Scholar, [https\://scholar.google.com/citations?user=n2lRntoAAAAJ\&hl=en](https://scholar.google.com/citations?user=n2lRntoAAAAJ&hl=en)  
> 430. \[2601.15621\] Qwen3-TTS Technical Report \- arXiv, [https\://arxiv.org/abs/2601.15621](https://arxiv.org/abs/2601.15621)  
> 431. KIT's Submission to Cross-Lingual Voice Cloning in IWSLT 2026, [https\://arxiv.org/pdf/2606.07240](https://arxiv.org/pdf/2606.07240)  
> 432. \[2509.14128\] Canary-1B-v2 & Parakeet-TDT-0.6B-v3: Efficient and, [https\://arxiv.org/abs/2509.14128](https://arxiv.org/abs/2509.14128)  
> 433. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2606.15007](https://arxiv.org/abs/2606.15007)  
> 434. Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2604.12374](https://arxiv.org/abs/2604.12374)  
> 435. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/abs/2610.38095](https://arxiv.org/abs/2610.38095)  
> 436. Build a Reasoning Model (from Scratch) von Sebastian Raschka, [https\://www\.lehmanns.de/shop/technik/86731182-9781633434677-build-a-reasoning-model-from-scratch](https://www.lehmanns.de/shop/technik/86731182-9781633434677-build-a-reasoning-model-from-scratch)  
> 437. The Basics of AI Essentials \- YouTube, [https\://www\.youtube.com/watch?v=KqkIMU-0aSU](https://www.youtube.com/watch?v=KqkIMU-0aSU)
