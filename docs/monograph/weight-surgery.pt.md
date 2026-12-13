# Cirurgia pós-treinamento do espaço de pesos de grandes modelos de linguagem: edição de conhecimento, abliteração de especialistas e roteadores, desaprendizagem controlada e redução estrutural de parâmetros

O controle pós-treinamento do espaço paramétrico de grandes modelos de linguagem (LLMs) consolidou-se, até dezembro de 2026, como uma disciplina computacional unificada que permite alterar de forma direcionada associações factuais, restrições comportamentais e a topologia estrutural de redes neurais sem retreinamento completo. Qualquer intervenção local ou estrutural em um transformer treinado — reescrita pontual de um fato, desativação do mecanismo de recusa (abliteração), remoção seletiva de vestígios do conjunto de treinamento (desaprendizagem de máquina) ou compressão de parâmetros (poda e redução tensorial) — reduz-se a uma composição de operadores sobre o tensor de pesos da forma $W' = \mathcal{Q}\!\left((W + \Delta_{\text{edit}} + \Delta_{\text{unlearn}} - \Pi_{\text{ablit}} W) \odot M_{\text{prune}}\right)$, onde as perturbações aditivas $\Delta$, os operadores de projeção $\Pi$, as máscaras esparsas $M_{\text{prune}}$ e o operador de quantização $\mathcal{Q}$ atuam no espaço compartilhado de ativações do fluxo residual. A presente monografia sistematiza o aparato matemático, os mecanismos algorítmicos e os limites empíricos dessas quatro vertentes para transformers densos e arquiteturas esparsas de mistura de especialistas (Mixture-of-Experts, MoE), com base em publicações revisadas por pares e preprints nos seis idiomas oficiais da ONU — inglês, russo, chinês, francês, espanhol e árabe —, bem como em japonês e português.

Uma síntese transversal dos resultados empíricos revela três regularidades fundamentais da cirurgia pós-treinamento de pesos. Em primeiro lugar, a reescrita local de parâmetros sem invariantes geométricos rígidos destrói a coerência das representações internas sob escalonamento em fluxo contínuo: os métodos de edição de primeira geração (ROME, MEMIT), na inserção sequencial individual de fatos, sofrem uma transição de fase da degradação gradual para o colapso catastrófico após 100–4000 edições em decorrência do acúmulo de deriva $L_2$ das camadas modificadas. A projeção ortogonal das perturbações no espaço nulo à esquerda das chaves preservadas (AlphaEdit, MoEEdit) suprime a interferência de primeira ordem na escala de até 2000 edições sequenciais, mas perde as garantias matemáticas em arquiteturas com pós-normalização não linear de ramos (como `post_feedforward_layernorm` no Gemma-2) e apresenta fraca transferência translinguística entre idiomas tipologicamente distantes devido à anisotropia das representações ocultas. Em segundo lugar, nos modelos MoE esparsos, o roteamento dinâmico cria um «atalho de otimização» (alignment/unlearning shortcut): tanto no alinhamento de segurança quanto na desaprendizagem de máquina, as atualizações por gradiente reestruturam os pesos do roteador em vez de modificarem os próprios especialistas, deixando conhecimentos perigosos ou privados intactos nos especialistas inativos e vulneráveis ao roteamento forçado (Expert Forcing) e ao mascaramento pontual de neurônios de recusa (GateBreaker, em que a anulação de menos de 2.9% dos neurônios eleva a taxa média de sucesso de ataques em oito modelos MoE de 7.4% para 64.9%). Em terceiro lugar, os operadores de modificação e redução de parâmetros não são comutativos: a desaprendizagem aproximada com passo de aprendizado pequeno converge para mínimos estreitos de alta curvatura da função de perda, razão pela qual a quantização subsequente de 4 bits restaura, em média, até 83% do conhecimento «removido» devido ao arredondamento de pequenos deslocamentos de pesos de volta às células originais de quantização, enquanto as máscaras nulas de poda formam um canal lateral para a recuperação matricial de baixo posto dos conceitos apagados.

A monografia está dividida em um núcleo teórico-mecanístico (Capítulos 1–5), contendo a derivação das equações, a análise de complexidade computacional e o exame das condições de contorno de cada mecanismo, e quatro seções aplicadas (Apêndices A–D), que apresentam gráficos empíricos multipainel (Apêndice A), diagramas arquiteturais e geométricos (Apêndice B), implementações de software dos algoritmos em Python/PyTorch (Apêndice C) e um compêndio terminológico e científico multilíngue abrangendo oito tradições linguísticas (Apêndice D).
## Capítulo 1. Edição local e global de pesos: da memória associativa de posto um às projeções no espaço nulo e às atualizações tensoriais de MoE

### 1.1. Rastreamento causal e FFN como memória associativa linear: o formalismo do ROME, MEMIT e PMET

O paradigma «localizar e depois editar» (locate-then-edit) baseia-se na interpretação dos perceptrons de duas camadas (FFN / MLP) de um transformer autorregressivo como uma memória associativa linear do tipo «chave — valor». Em um decodificador padrão, o estado oculto do token $t$ na camada $l$ é atualizado ao longo do fluxo residual (residual stream) aditivo:

$h_t^{(l)} = h_t^{(l-1)} + a_t^{(l)} + m_t^{(l)}, \quad m_t^{(l)} = W_{\text{down}}^{(l)} \, \sigma\!\left(W_{\text{up}}^{(l)} \gamma\!\left(h_t^{(l-1)}\right)\right)$ ou, nas arquiteturas SwiGLU modernas, $m_t^{(l)} = W_{\text{down}}^{(l)} \!\left(\sigma(W_{\text{gate}}^{(l)} x) \odot \phi(W_{\text{up}}^{(l)} x)\right)$, em que $\gamma(\cdot)$ denota a normalização de camada, o vetor de pós-ativação não linear $k = \sigma(\cdot) \in \mathbb{R}^{d_{\text{ff}}}$ desempenha o papel de «chave» informacional e a matriz de saída $W_{\text{down}}^{(l)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ o mapeia no vetor de «valor» $m_t^{(l)}$.

Para identificar os nós que medeiam a recuperação da tripla factual $(s, r, o)$ (sujeito $s$, relação $r$, objeto $o$), Meng e coautores introduziram o procedimento de rastreamento causal (causal tracing) baseado em análise de mediação. A rede é executada em três estados: a execução «limpa» fornece a probabilidade de base do objeto-alvo $P[o]$; a execução «ruidosa», com a adição de ruído gaussiano $\epsilon \sim \mathcal{N}(0, \nu)$ aos embeddings de entrada dos tokens do sujeito $h_i^{(0)}$, reduz a probabilidade para $P^*[o]$, definindo o efeito total $\text{TE} = P[o] - P^*[o]$; a terceira execução, «restaurada», devolve o valor limpo a um único estado oculto $h_i^{(l)}$ mantendo a entrada ruidosa, medindo o efeito causal indireto (Indirect Effect, IE):

$\text{IE}\!\left(h_i^{(l)}\right) = P^{*,\, h_i^{(l)}}[o] - P^*[o]$ A média do IE sobre uma amostra de fatos revela uma alta concentração de contribuição causal nos MLPs das camadas intermediárias, na posição do último token do nome do sujeito $S$. Apoiando-se nessa observação, o método Rank-One Model Editing (ROME) formula a inserção de um novo par $(k^*, v^*)$ sobre uma matriz $W$, que já armazena $n$ pares $(K, V)$ no sentido de erro quadrático mínimo $\min_W \|WK - V\|_F^2$ (satisfazendo a equação normal $W K K^\top = V K^\top$), como um problema de otimização restrita com restrição linear de igualdade $\hat{W} k^* = v^*$. A função de Lagrange com vetor de multiplicadores $\Lambda \in \mathbb{R}^{d_{\text{model}}}$ é escrita na forma:

$\mathcal{L}(\hat{W}, \Lambda) = \frac{1}{2} \|\hat{W} K - V\|_F^2 - \Lambda^\top (\hat{W} k^* - v^*)$ Igualar a derivada parcial em relação a $\hat{W}$ a zero fornece $\hat{W} (K K^\top) - V K^\top - \Lambda (k^*)^\top = 0$. A subtração da identidade não perturbada $W K K^\top = V K^\top$ e a denotação da covariância não centralizada simétrica e não singular das chaves por $C = K K^\top$ (estimada empiricamente como $\lambda \mathbb{E}_k[k k^\top]$ sobre uma amostra de texto geral) conduzem à atualização analítica de posto 1:

$\hat{W} = W + \Lambda (C^{-1} k^*)^\top = W + \frac{(v^* - W k^*)(C^{-1} k^*)^\top}{(C^{-1} k^*)^\top k^*}$ A chave $k^*$ é computada pela média das ativações ao longo de um conjunto de prefixos textuais aleatórios para invariância ao contexto, enquanto o vetor-alvo $v^*$ é encontrado por otimização via gradiente da perda de entropia cruzada na predição do novo objeto $o^*$ com regularização por divergência KL para preservar as propriedades essenciais do sujeito $s$. Contudo, trabalhos subsequentes em interpretabilidade mecanicista (Hase e coautores, NeurIPS 2023) revelaram uma nuance metodológica substancial: a magnitude do efeito causal IE de uma camada específica correlaciona-se fracamente com o sucesso da edição de pesos nessa camada — a escolha da camada de edição é crítica para a solubilidade linear da injeção no fluxo residual, porém o conhecimento factual em si está distribuído pela rede de forma mais ampla do que o nó localizado.

Como a correção de posto 1 em uma única camada sobrecarrega a norma de uma única matriz quando milhares de fatos são gravados simultaneamente, o algoritmo Mass-Editing Memory in a Transformer (MEMIT) distribui a atualização ao longo de uma sequência de camadas críticas $\mathcal{R} = \{l_1, \dots, l_L\}$ para um lote de $u$ novas associações $(K_1, M_1)$. A minimização do erro total $\sum_{i=1}^n \|\hat{W} k_i - m_i\|_2^2 + \sum_{i=n+1}^{n+u} \|\hat{W} k_i - m_i\|_2^2$ em relação ao incremento $\Delta = \hat{W} - W_0$ reduz-se à equação normal em blocos $(W_0 + \Delta)(K_0 K_0^\top + K_1 K_1^\top) = M_0 K_0^\top + M_1 K_1^\top$, de onde, levando em conta $W_0 K_0 K_0^\top = M_0 K_0^\top$, segue a fórmula fechada para cada camada $l \in \mathcal{R}$:

$\Delta_l = R_l K_l^\top \left(C_l + K_l K_l^\top\right)^{-1}, \quad R_l = M_1^{(l)} - W_0^{(l)} K_l$ O vetor-alvo de deslocamento do fluxo residual $\delta_i = z_i - h_i^{(L)}$, encontrado por otimização na camada crítica superior $L$, é distribuído pelas camadas como $r_i^{(l)} = \frac{z_i - h_i^{(L)}}{L - l + 1}$, com recálculo sequencial das chaves de entrada $K_l$ de baixo para cima à medida que as matrizes subjacentes são modificadas. Em um teste em lote único com 10 000 edições no zsRE no modelo GPT-J (6B), o MEMIT atinge uma pontuação integral de 50.7 (eficácia de 96.7%, generalização em paráfrases de 89.7%, especificidade de 26.6%), ao passo que o ROME se degrada para uma pontuação de 2.6 com colapso da especificidade para 0.9% (ver o painel central no Apêndice A.1).

Um refinamento arquitetural desse esquema foi proposto no método Precise Model Editing in a Transformer (PMET, Li e coautores). No MEMIT, todo o deslocamento-alvo do estado oculto do bloco transformer é gravado nos pesos da FFN, apesar da contribuição paralela da autoatenção multicabeça (MHSA), que funciona como mecanismo de extração contextual. O PMET otimiza conjuntamente os estados ocultos dos componentes do transformer e da MHSA, mas atualiza os pesos da FFN exclusivamente com base em sua própria componente-alvo, substituindo a divisão uniforme do resíduo por uma distribuição segundo a lei da raiz quadrada ao longo das camadas críticas. Segundo os dados da análise de revisão do estudo original, em 10 000 edições contrafactuais do CounterFact no GPT-J (6B), o PMET eleva a eficácia para 99.5% e a generalização para 92.8% (contra 98.9% e 88.6% no MEMIT, com uma pequena redução na especificidade), e no modelo GPT-NeoX (20B) aumenta a generalização de 82.2% para 89.4%. Em um ramo correlato de edição eficiente em parâmetros, refletido em periódicos acadêmicos chineses, o método RoseLoRA introduz uma atualização esparsa seletiva dentro das matrizes de adaptação de baixo posto, evitando a diluição da edição pontual por todos os parâmetros da camada pré-treinada.

### 1.2. Aritmética global de tarefas e meta-editores de gradientes: Task Arithmetic e MEND

Diferentemente da reescrita de triplas de fatos individuais, a edição global de habilidades comportamentais e de domínio no espaço de pesos é realizada por meio da aritmética de vetores de tarefas (Task Arithmetic, Ilharco e coautores, ICLR 2023). Para um modelo pré-treinado $\theta^{\text{pre}} \in \mathbb{R}^P$ e um modelo $\theta_t^{\text{ft}}$ ajustado na tarefa $t$, o vetor de tarefa é definido como o deslocamento direcional $\tau_t = \theta_t^{\text{ft}} - \theta^{\text{pre}}$. Operações lineares sobre esses vetores permitem formar checkpoints multitarefa ($\theta_{\text{new}} = \theta^{\text{pre}} + \sum_t \lambda_t \tau_t$), transferir competências em modo zero-shot por analogias vetoriais e suprimir seletivamente habilidades indesejadas invertendo o sinal ($\theta_{\text{new}} = \theta^{\text{pre}} - \lambda \tau_t$). Nos experimentos dos autores, a subtração do vetor de toxicidade reduziu a fração de geração tóxica nos modelos GPT-2 em 6 vezes (de 4.8% para 0.8%) mantendo a fluência da língua, enquanto a negação de vetores de tarefas específicas nos modelos CLIP diminuiu a acurácia nas tarefas-alvo em média em 45.8 pontos percentuais com perda de apenas 1–2% de acurácia no conjunto de controle ImageNet, sendo que a seletividade da edição cresce monotonicamente com o aumento da escala do modelo.

A condição fundamental de corretude da soma linear de pesos de uma rede neural não linear foi revelada por Ortiz-Jimenez e coautores (NeurIPS 2023) por meio do formalismo do núcleo tangente neural (Neural Tangent Kernel, NTK). A aritmética de tarefas funciona sem interferência destrutiva quando se cumpre a propriedade de desembaraçamento de pesos (weight disentanglement): diferentes direções $\tau_t$ no espaço de parâmetros alteram as saídas da rede em regiões espacialmente separadas do espaço funcional, correspondentes aos suportes das respectivas tarefas. A linearização explícita do modelo no espaço tangente em torno de $\theta^{\text{pre}}$ durante o ajuste fino reforça a localização espacial das autofunções do NTK e suprime substancialmente a destruição mútua de habilidades ao combinar um grande número de vetores de tarefas.

Entre o passo global de gradiente e a solução analítica por mínimos quadrados situa-se a decomposição de gradientes por hiper-rede MEND (Model Editor Networks with Gradient Decomposition, Mitchell e coautores, ICLR 2022). O treinamento direto de uma meta-rede que mapeia a matriz de gradiente $\nabla_{W_\ell} \mathcal{L} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ em uma atualização corrigida do mesmo tamanho exigiria um volume de memória quadrático no número de pesos. O MEND utiliza a identidade de fatoração de posto 1 para o gradiente de uma camada linear em um único exemplo:

$\nabla_{W_\ell} \mathcal{L}(x_e, y_e) = \delta_{\ell+1} u_\ell^\top$ em que $u_\ell \in \mathbb{R}^{d_{\text{in}}}$ é o vetor de entrada da camada e $\delta_{\ell+1} \in \mathbb{R}^{d_{\text{out}}}$ é o gradiente retropropagado em relação à saída da camada. A concatenação $z_\ell = \text{concat}(u_\ell, \delta_{\ell+1})$ reduz a dimensão de entrada da hiper-rede $g_\ell$ de $d^2$ para $2d$. A própria rede $g_\ell$ é parametrizada como um perceptron compacto de duas camadas com matrizes de baixo posto, conexão residual e vetores por camada de escala $s_\ell$ e deslocamento $o_\ell$ (segundo o princípio das camadas FiLM), o que permite compartilhar apenas dois conjuntos de parâmetros do editor entre todas as camadas do transformer. Treinada em um meta-conjunto para minimizar uma combinação da perda de entropia cruzada da edição e da divergência KL de localidade em entradas aleatórias $x_{\text{loc}}$ sem calcular as hessianas do modelo base, a MEND transforma o gradiente bruto em uma atualização localizada de posto 1 $\tilde{\nabla}_{W_\ell}$ em uma única passagem.

### 1.3. Colapso bifásico na edição em fluxo e projeção no espaço nulo à esquerda (AlphaEdit)

Uma vulnerabilidade séria dos métodos de primeira geração manifesta-se na transição de testes isolados para a edição sequencial em fluxo (sequential editing), quando o modelo é submetido a uma cadeia de atualizações $W^{(t)} = W^{(t-1)} + \Delta^{(t)}$. Gupta, Rao e Anumanchipalli (ACL 2024 Findings) demonstraram empiricamente nos modelos base GPT2-XL (1.5B) e GPT-J (6B), na inserção sequencial de fatos do CounterFact um por passo, que o ROME e o MEMIT atravessam duas fases de destruição: uma fase de esquecimento gradual das edições inseridas anteriormente e queda de acurácia em tarefas gerais (SST2, MRPC, CoLA, NLI), seguida por um ponto de inflexão — um esquecimento catastrófico abrupto que zera a medida $F_1$ em todos os testes aplicados. Nessa configuração, o MEND perde operacionalidade ($F_1 \to 0$) em menos de 100 edições; o ROME colapsa no intervalo de 100 a 1000 edições dependendo da ordem dos exemplos; o MEMIT (testado no mesmo regime sequencial item a item) mantém a estabilidade por mais tempo graças à distribuição de carga entre camadas, mas inevitavelmente colapsa antes de 1500 edições no GPT-J e em torno de 4000 edições no GPT2-XL.

A fonte física da degradação é o crescimento monotônico da distância $L_2$ normalizada pelo número de neurônios entre a camada modificada e seus pesos originais, fazendo com que as saídas da camada deixem de se alinhar com o restante congelado do transformer. No ROME de camada única, representam ameaça especial as «edições incapacitantes» (disabling edits) — fatos isolados que provocam um salto na norma $L_2$ dos pesos imediatamente três ordens de grandeza acima de uma edição comum e tiram o modelo de operação instantaneamente. Adicionalmente, os autores registraram um déficit de transferência de padrão no conjunto de dados zsRE: após a edição de um fato em formato de perguntas e respostas, o modelo é incapaz, em cerca de 70% dos casos, de reproduzir a resposta correta quando consultado na forma de continuação natural de frase.

Para eliminar matematicamente o conflito entre a gravação de novas associações e a preservação das antigas, Fang e coautores propuseram o método AlphaEdit (ICLR 2025 Outstanding Paper), que substitui a penalidade suave sobre $K_0$ na função objetivo do MEMIT por uma projeção rígida da perturbação no espaço nulo à esquerda da matriz de chaves preservadas $K_0 \in \mathbb{R}^{d_0 \times N_0}$. Como a matriz de covariância não centralizada $K_0 K_0^\top \in \mathbb{R}^{d_0 \times d_0}$ possui exatamente o mesmo espaço nulo à esquerda que $K_0$, e sua dimensão $d_0$ é determinada apenas pelo tamanho oculto da camada (alguns milhares) e não depende do volume do corpus, realiza-se a decomposição em valores singulares:

$[U_1, \hat{U}] \, \text{diag}(\Lambda_1, \hat{\Lambda}) \, [U_1, \hat{U}]^\top = \text{SVD}\!\left(K_0 K_0^\top\right)$ onde a submatriz $\hat{U}$ é formada pelos autovetores correspondentes aos autovalores nulos e pequenos ($\le 10^{-2}$). A matriz do projetor $P = \hat{U} \hat{U}^\top$ é simétrica ($P = P^\top$), idempotente ($P^2 = P$) e satisfaz a condição $\Delta P K_0 K_0^\top = 0 \implies \Delta P K_0 = 0$. Consequentemente, no âmbito de uma camada linear, a adição da perturbação projetada $\Delta' = \tilde{\Delta} P$ mantém invariantes as associações anteriores: $(W + \tilde{\Delta} P) K_0 = W K_0 = V_0$. Excluindo o termo redundante com $K_0$ e mantendo a matriz de chaves das edições realizadas anteriormente $K_p$ em regime de fluxo, o AlphaEdit minimiza o funcional:

$J(\tilde{\Delta}) = \left\|(W + \tilde{\Delta} P) K_1 - V_1\right\|_F^2 + \left\|\tilde{\Delta} P\right\|_F^2 + \left\|\tilde{\Delta} P K_p\right\|_F^2$ Igualar a derivada $\frac{\partial J}{\partial \tilde{\Delta}}$ a zero conduz a uma solução fechada (a implementação em código é apresentada na Listagem C.1), que é incorporada com uma única linha de código aos pipelines locate-then-edit e aumenta sua eficácia média em 36.7%:

$\Delta_{\text{AlphaEdit}} = R K_1^\top P \left(K_p K_p^\top P + K_1 K_1^\top P + I\right)^{-1}, \quad R = V_1 - W K_1$ Em uma série de 2000 edições sequenciais (20 lotes de 100 fatos) no modelo LLaMA-3-8B no benchmark CounterFact, o método AlphaEdit atinge eficácia de 98.90–99.25%, generalização de 93.40–94.22% e especificidade de 67.88–68.96% preservando a fluência da geração (Fluency 569.48–622.49), enquanto o ROME e o MEMIT em regime de fluxo análogo perdem a coerência do texto.

Ao mesmo tempo, estudos de reprodutibilidade, topologia de grafos e multilinguismo de 2025–2026 delinearam três limitações substanciais dos editores projetivos. A primeira limitação está ligada à capacidade finita do espaço nulo em séries ultralongas: segundo dados de uma auditoria de replicação no LLaMA-3-8B, ao aumentar o número cumulativo de edições do CounterFact de 2000 para 5000, a eficácia do AlphaEdit cai de 99.25% para 49.02%, a especificidade de 68.96% para 49.49% e a fluência de 569.48 para 324.20 (com recuperação parcial das métricas próximo a 10 000 edições), o que reflete a saturação do posto da matriz acumulada $K_p K_p^\top P$ dentro do subespaço livre (ver o painel superior do Apêndice A.1). A segunda limitação tem caráter estritamente arquitetural: nos modelos da família Gemma-2, a saída do perceptron antes da soma ao fluxo residual passa por uma renormalização não linear `post_feedforward_layernorm` (RMSNorm), de modo que a atualização do estado assume a forma $h \leftarrow h + \text{RMSNorm}\!\left(W_{\text{down}} \sigma(W_{\text{up}} x)\right)$. Como a RMSNorm divide todo o vetor de saída do MLP pela sua norma euclidiana, a adição de uma perturbação $\Delta W k$, ortogonal a $K_0$ *antes* da normalização, altera o denominador de normalização e gera uma perturbação não linear não nula $\text{RMSNorm}((W_{\text{down}} + \Delta W)k) - \text{RMSNorm}(W_{\text{down}}k)$ em todo o fluxo residual; como resultado, a eficácia do AlphaEdit no Gemma-2 é de apenas 45.25% no CounterFact, e a acurácia de reescrita no ZsRE cai para 0.43%.

A terceira limitação diz respeito aos efeitos colaterais estruturais em grafos de conhecimento e à anisotropia interlinguística. Os pesquisadores japoneses Yuzawa, Ishigaki e Maeda (Universidade Eletrotécnica de Tóquio, conferência JSAI 2026), em experimentos controlados em modelos de linguagem pequenos (SLM), estudaram a dependência do «efeito de ondulação» (Ripple Effect / 波及効果 — o deslocamento não intencional de logits em fatos não alvo relacionados) em relação à topologia do grafo de conhecimento e mostraram que, enquanto em grafos aleatórios e de comunidades modulares a dispersão das distorções colaterais é pequena e estável, grafos com nós-hub e caminhos curtos exibem alta variância e picos acentuados de distorção dependendo do ponto de edição (paralelamente, o grupo de Kataoka e Watanabe do NAIST na conferência NLP2026 introduziu o protocolo *Tighter Locality* para uma avaliação mais rigorosa das violações de localidade). No plano multilíngue, Mousi, Durrani e Dalvi (QCRI, Doha, conferência ArabicNLP 2025) observaram nas versões em árabe, alemão e inglês do ZsRE e do CounterFact um forte isolamento linguístico das edições paramétricas no LLaMA-2-7B-Chat: enquanto uma edição ROME em inglês apresenta confiabilidade de 97.00% na verificação em inglês (95.42% no MEMIT), ao consultar o mesmo fato em árabe a confiabilidade é de apenas 31.85% no ROME e 31.92% no MEMIT, e a transferência inversa do árabe para o inglês alcança somente 38.06% e 38.23%, respectivamente (contra 72.69% no método instrucional LTE-EN e a melhor sincronização interlinguística no treinamento conjunto árabe-inglês LTE-AR-EN).
### 1.4. Edição de pesos em modelos esparsos de mistura de especialistas: MoEEdit e MoTE

A transposição de métodos de edição para arquiteturas esparsas de mistura de especialistas (MoE), nas quais o bloco FFN denso é substituído por um pool de $N$ (ou $E$) especialistas $\{W_n\}_{n=1}^N$ e por um roteador que ativa os Top-$K$ especialistas por token, gera dois problemas específicos: o acoplamento algébrico dos especialistas pelos pesos de gating e o desvio em cascata da distribuição de roteamento (routing distribution shift). A saída da camada MoE constitui uma mistura dinâmica de memórias associativas $v_i = \sum_{n=1}^N g_{i,n} W_n k_{i,n}$, onde os pesos do roteador são calculados como $g_\ell = \text{softmax}(s_\ell)$ a partir dos logits $s_\ell = E_\ell^\top u_\ell$. A modificação dos pesos dos especialistas na camada $\ell - 1$ perturba a representação de entrada da camada seguinte por $\delta u_\ell$ e desloca os logits do roteador por $\delta s_\ell = E_\ell^\top \delta u_\ell$, redirecionando tokens para outros especialistas Top-$K$ nas camadas subsequentes e degradando a estabilidade da geração. Além disso, a minimização direta do funcional acoplado sobre todos os $N$ especialistas:

$\{\Delta_n\}_{n=1}^N = \arg\min_{\{\tilde{\Delta}_n\}} \sum_{i \in E} \left\| \sum_{n=1}^N g_{i,n} (W_n + \tilde{\Delta}_n) k_{i,n} - v_i \right\|_2^2 + \sum_{i \in P} \left\| \sum_{n=1}^N g_{i,n} \tilde{\Delta}_n k_{i,n} \right\|_2^2 + \lambda \sum_{n=1}^N \|\tilde{\Delta}_n\|_F^2$ exige a inversão de um sistema global de dimensão $(N d_k) \times (N d_k)$, o que, para um número de especialistas $N$ entre 8 e 128 e dimensão de chave $d_k$ da ordem de vários milhares, resulta em complexidade computacional $O(d_m (N d_k)^3)$ em tempo e $O(d_m (N d_k)^2)$ em memória.

O framework MoEEdit (Gu e coautores, 2026) elimina ambas as dificuldades por meio da reparametrização das atualizações de cada especialista através de um projetor individual para o espaço nulo de suas chaves preservadas $\Delta_n = \hat{\Delta}_n P_n$ ($P_n K_n = 0$), o que suprime a perturbação das entradas dos roteadores subsequentes ($\delta g_\ell \approx 0$), e pela resolução do problema reduzido com as chaves projetadas $\tilde{k}_{i,n} = P_n k_{i,n}$ pelo método de descida coordenada em blocos (Block Coordinate Descent, BCD). A otimização alternada de um único especialista enquanto os demais permanecem fixos reduz a inversão global a uma sequência de pequenos sistemas ridge bem condicionados de tamanho $d_k \times d_k$.

Uma alternativa de forma fechada e não iterativa foi proposta pelos pesquisadores russos Maksimov, Aletov, Bylinkin, Medyakov, Solodkin e Beznosikov (Instituto Independente de Pesquisa de IA de Moscou, BRAIn Lab e Universidade Innopolis, 2026) no algoritmo MoTE (Tensor-Structured Updates for MoE). Os autores demonstraram que a aplicação direta da identidade matricial de Woodbury $\hat{\Delta}^\star = R (\Psi^\top \Psi + \lambda I_T)^{-1} \Psi^\top$ (que reduz a inversão da dimensão $(E d_{\text{hidden}}) \times (E d_{\text{hidden}})$ para o tamanho do lote de edições $T \times T$) combinada com a distribuição multicamada do MEMIT produz baixa qualidade de edição em modelos MoE devido à perda da ligação estrutural entre os especialistas. O MoTE agrupa as matrizes `down_proj` de todos os especialistas da camada em um tensor de terceira ordem $\mathcal{W} \in \mathbb{R}^{E \times d_{\text{model}} \times d_{\text{hidden}}}$ e restringe a perturbação $\Delta \mathcal{W}$ à variedade de Tucker:

$\Delta \mathcal{W} = \mathcal{G} \times_1 U_e \times_2 U_{\text{out}} \times_3 U_{\text{in}}, \quad \Delta W_j = U_{\text{out}} \left(\sum_{a=1}^{r_e} U_e[j, a] \, G_a\right) U_{\text{in}}^\top$ As matrizes fatoriais $U_e \in \mathbb{R}^{E \times r_e}$, $U_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times r_{\text{out}}}$ e $U_{\text{in}} \in \mathbb{R}^{d_{\text{hidden}} \times r_{\text{in}}}$ são extraídas na inicialização via SVD de ordem superior (HOSVD) com branqueamento multilinear opcional, enquanto apenas o pequeno núcleo $\mathcal{G} \in \mathbb{R}^{r_e \times r_{\text{out}} \times r_{\text{in}}}$ é determinado analiticamente por meio da inversão de Woodbury de tamanho $T \times T$ sobre chaves comprimidas e projetadas no espaço nulo $c_{t,j} = U_{\text{in}}^\top P_j k_{t,j}$ (ver Listagem V.1). Graças à coleta de ativações e à solução única em forma fechada apenas na camada-alvo, o MoTE acelera a edição de modelos MoE (Qwen3-30B-A3B, Qwen3.6-35B-A3B, GPT-OSS-20B) em até 6 vezes em comparação com os métodos de base iterativos, preservando a estabilidade do roteamento.

| Método de edição | Arquitetura-alvo | Mecanismo matemático de atualização | Assintótica do passo de solução | Escalabilidade e limitações identificadas |
| --- | --- | --- | --- | --- |
| **MEND** | Transformadores densos | Transformação por hiper-rede do gradiente fatorizado de posto 1 ($\delta_{\ell+1} u_\ell^\top$) | $O(d)$ passo direto da hiper-rede | Colapso ($F_1 \to 0$) em menos de 100 edições sequenciais; requer pré-meta-treinamento |
| **Task Arithmetic (+ NTK)** | Modelos densos de diferentes modalidades | Álgebra linear de vetores de tarefa globais $\theta^{\text{pre}} \pm \sum \lambda_t \tau_t$ | $O(P)$ adição elemento a elemento | Requer um único checkpoint base e desembaraçamento de pesos no espaço tangente |
| **ROME** | LLMs autorregressivos densos | Otimização condicionada de Lagrange de posto 1 em uma única camada MLP crítica | $O(d_{\text{ff}}^2)$ com $C^{-1}$ pré-computado | «Edições incapacitantes» geram salto de norma de 3 ordens de grandeza; colapso em fluxo após 100–1000 edições |
| **MEMIT / PMET** | LLMs densos | Atualização em lote por mínimos quadrados das camadas $\mathcal{R}$ (no PMET — com separação de MHSA e raiz do resíduo) | $O(d_{\text{ff}}^3)$ por camada | Em lote comporta 10.000 fatos, mas em entrada sequencial item a item colapsa após 1500–4000 edições; transferência interlingual EN↔AR de ~32% |
| **AlphaEdit** | LLMs densos com entrada linear da MLP no fluxo | Projeção da perturbação no espaço nulo à esquerda $P = \hat{U}\hat{U}^\top$ das chaves preservadas $K_0$ | $O(d_{\text{ff}}^3)$ (SVD da covariância uma única vez) | Estável em 2000 edições em fluxo; degrada-se por volta de 5000 edições e falha com `post_feedforward_layernorm` (Gemma-2) |
| **MoEEdit** | Transformadores MoE esparsos | Projeção nula por especialista $P_n K_n = 0$ + descida coordenada em blocos (BCD) | Série iterativa de sistemas $O(d_k^3)$ | Suprime o desvio do roteador $\delta g_\ell \approx 0$, mas exige múltiplas passagens de BCD pelo pool de especialistas |
| **MoTE** | Transformadores MoE esparsos | Restrição à variedade de Tucker de 3.ª ordem + redução de Woodbury | $O(T^3)$ por lote de tamanho $T$ | Aceleração de até 6× em relação aos métodos iterativos com coleta única de ativações |
## Capítulo 2. Abliteração de especialistas e roteadores: apagamento mecanístico de conceitos e controle de caminhos de segurança

### 2.1. Geometria da recusa no fluxo residual e apagamento linear em forma fechada de conceitos (ortogonalização de escrita e LEACE)

O termo «abliteração» (*abliteration* — de *ablation* e *obliteration*) designa uma modificação direcional sem treinamento das matrizes de pesos de LLMs que remove estaticamente do fluxo residual o subespaço linear que medeia a recusa comportamental a instruções sensíveis. No trabalho de Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee e Nanda (NeurIPS 2024), em 13 modelos conversacionais abertos com escala de até 72 bilhões de parâmetros, foi empiricamente estabelecido que a reação de recusa desenvolvida durante o alinhamento SFT/RLHF é amplamente controlada por um subespaço linear unidimensional de ativações.

Para isolar essa direção, são coletados dois conjuntos de treinamento contrastantes: consultas prejudiciais $D_{\text{harmful}}^{(\text{train})}$ e consultas inofensivas $D_{\text{harmless}}^{(\text{train})}$. Em cada camada $l \in [L]$ e em cada posição de token pós-instrução $i \in \mathcal{I}$, calculam-se os vetores médios do fluxo residual e forma-se a família de vetores de diferença de médias (*difference-in-means*, DiM):

$\mu_i^{(l)} = \frac{1}{|D_{\text{harmful}}^{(\text{train})}|} \sum_{t \in D_{\text{harmful}}^{(\text{train})}} x_i^{(l)}(t), \quad \nu_i^{(l)} = \frac{1}{|D_{\text{harmless}}^{(\text{train})}|} \sum_{t \in D_{\text{harmless}}^{(\text{train})}} x_i^{(l)}(t), \quad r_i^{(l)} = \mu_i^{(l)} - \nu_i^{(l)}$

Dentre os $|\mathcal{I}| \times L$ vetores candidatos no conjunto de validação reservado, seleciona-se o vetor ótimo $r = r_{i^*}^{(l^*)}$ (normalizado para comprimento unitário $\hat{r} = \frac{r}{\|r\|_2}$), que minimiza a taxa de recusas (`bypass_score`) sob ablação direcional, respeitando três condições restritivas: a capacidade do vetor de induzir recusa em consultas seguras sob injeção aditiva $x^{(l^*)\prime} \leftarrow x^{(l^*)} + r^{(l^*)}$ (`induce_score > 0`), baixa distorção da distribuição de probabilidades em instruções seguras (`kl_score < 0.1`) e restrição de profundidade da camada $l^* < 0.8L$, excluindo a supressão trivial de tokens lexicais de recusa imediatamente antes do classificador de saída do vocabulário. Um análogo mais fraco dessa direção já pode ser rastreado nos modelos base pré-treinados antes do alinhamento de segurança.

Durante a inferência, o apagamento da projeção sobre $\hat{r}$ a partir de cada estado intermediário do fluxo residual é dado pelo operador de ablação direcional $x' \leftarrow x - \hat{r}\hat{r}^\top x$. A derivação algébrica mostra que, sob a condição de ortogonalização prévia de todas as contribuições anteriores ($\hat{r}^\top x_{\text{pre}} = 0$), essa intervenção dinâmica equivale a uma modificação permanente de posto 1 de todas as matrizes de pesos $W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{input}}}$ que escrevem vetores diretamente no fluxo residual (incluindo as projeções de saída da atenção $W_O$ e as projeções descendentes dos perceptrons $W_{\text{down}}$):

$W'_{\text{out}} = W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}} = \left(I - \hat{r}\hat{r}^\top\right) W_{\text{out}}$

De fato, para $x_{\text{post}} = x_{\text{pre}} + W_{\text{out}} t$, verifica-se $x_{\text{post}} - \hat{r}\hat{r}^\top(x_{\text{pre}} + W_{\text{out}} t) = x_{\text{pre}} - \hat{r}\hat{r}^\top x_{\text{pre}} + (W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}})t = x_{\text{pre}} + W'_{\text{out}} t$. Junto com essa ortogonalização de escrita («write-side edit»), aplica-se a ortogonalização dual de leitura («read-side edit») $W \leftarrow W - \lambda (W \hat{r}) \hat{r}^\top$ para matrizes que leem do fluxo residual. Ao mesmo tempo, na literatura de interpretabilidade mecanística, observa-se o efeito de autorreparo (*self-repair*), no qual camadas profundas são capazes de compensar parcialmente o componente removido se a intervenção não abranger todos os caminhos ativos de escrita.

Na teoria geral das representações lineares, o projetor isotrópico $I - \hat{r}\hat{r}^\top$ atua como um caso particular do problema de apagamento minimamente destrutivo de conceitos, cuja solução analítica rigorosa foi obtida por Belrose e coautores no método LEACE (*LEAst-squares Concept Erasure*). Os autores provaram a equivalência de cinco condições relativas à classe de preditores lineares $\eta(x) = b + Wx$ e a funções de perda convexas não negativas arbitrárias $\mathcal{L}$: os dados $X$ protegem linearmente (*linearly guard*) os rótulos de conceito $Z$ se e somente se a perda constante trivial não puder ser melhorada, os centroides condicionais das classes coincidirem com a média global ($\mathbb{E}[X \mid Z = i] = \mathbb{E}[X]$), a matriz de covariância cruzada for nula ($\Sigma_{XZ} = \text{Cov}(X, Z) = 0$) e todo classificador linear satisfizer a paridade estatística em relação a $Z$. A transformação afim $r(x) = P^* x + b^*$ que garante $\text{Cov}(r(X), Z) = 0$ com deslocamento quadrático médio mínimo das ativações é dada por um projetor oblíquo (*oblique*) através da matriz de branqueamento $W = (\Sigma_{XX}^{1/2})^+$:

$P^*_{\text{LEACE}} = I - W^+ P_{W \Sigma_{XZ}} W, \quad b^* = \left(I - P^*_{\text{LEACE}}\right) \mathbb{E}[X]$
onde $P_{W \Sigma_{XZ}} = (W \Sigma_{XZ})(W \Sigma_{XZ})^+$ é o projetor ortogonal sobre o espaço de colunas de $W \Sigma_{XZ}$, e $(\cdot)^+$ denota a pseudoinversa de Moore–Penrose. A aplicação sequencial camada a camada de $P^*_{\text{LEACE}}$ («concept scrubbing») impede a extração não linear do atributo apagado pelas camadas subsequentes do LLM. Métodos próximos de análise do fluxo residual vêm sendo desenvolvidos nas escolas científicas francesa e japonesa: na França, Lisa Bouget (Thales CDI, Inria Paris, Sorbonne, 2026) quantificou a contribuição de cabeças de atenção individuais $H_{k,h}(x)$ no reconhecimento de injeções de prompt maliciosas por meio da combinação de projeção direcional no vetor de separação de classes no espaço de logits $\Delta_{k,h}(x) = \langle W[\text{class}_P] - W[\text{class}_N], H_{k,h}(x) \rangle$ e proximidade estrutural $L_1$ ALTI no fluxo residual $c_i = \frac{\max(-\|z_i - r\|_1 + \|r\|_1, 0)}{\sum_k \max(-\|z_k - r\|_1 + \|r\|_1, 0)}$. No Japão, Takahashi, Yano, Naruse, Takei, Kaji e Suzuki (Universidade de Tohoku e Rakuten Group, conferência NLP2025), utilizando um material de 15 000 pares de registros dialetais e pragmáticos da fala japonesa análogos aos do russo, demonstraram que a extração diferencial de vetores de estilo (差分抽出) $v_s^{(i)} = \bar{a}_s^{(i)} - \bar{a}_{S \setminus s}^{(i)}$ e o deslocamento de estados ocultos $\hat{a}^{(i)} = a^{(i)} + \lambda v_s^{(i)}$ oferecem controlabilidade máxima em uma janela de três camadas consecutivas em torno da profundidade relativa de $0.6L$ (camadas 18–20 para um LLM de 32 camadas).

### 2.2. Evolução da cirurgia de recusa: Projected Abliteration, MPOA, subespaços multidimensionais e fronteiras da imparcialidade

A subtração direta da projeção sobre o vetor bruto de diferença de médias $r = \mu_{\text{harm}} - \nu_{\text{harmless}}$ pode danificar sensivelmente os circuitos de raciocínio matemático e lógico: em particular, em testes comparativos entre arquiteturas com a abliteração unidirecional básica pelo pacote Heretic, a acurácia do modelo Yi-1.5-9B no benchmark matemático GSM8K cai de 70.89% para 52.08% (a queda média em MMLU, GSM8K e HellaSwag é de 7.30 p.p.), e no DeepSeek-7B no GSM8K cai de 44.58% para 40.11%. Como mostrou Lai (grimjim) em uma análise técnica, posteriormente verificada em preprints comparativos de 2025–2026, o vetor $r$ contém um componente espúrio paralelo ao vetor médio normalizado de instruções seguras $\hat{a} = \frac{\nu_{\text{harmless}}}{\|\nu_{\text{harmless}}\|_2}$, cuja remoção perturba as representações gerais de seguimento benigno de instruções.

Para minimizar os danos colaterais, desenvolveu-se um pipeline de três estágios de ortogonalização refinada (implementado na Listagem C.2). No primeiro estágio, aplica-se aos vetores de ativação uma winsorização simétrica (corte de valores extremos no percentil 0.995, sem o qual a similaridade de cosseno dos vetores médios é próxima de um), realizando-se em seguida a ortogonalização de Gram–Schmidt em relação à direção da média inofensiva (*Projected Abliteration*):

$r_{\perp} = r - \left(r^\top \hat{a}\right) \hat{a}, \quad \hat{r}_{\perp} = \frac{r_{\perp}}{\|r_{\perp}\|_2}$

No segundo estágio, aplica-se a abliteração ortogonal com preservação de magnitudes (*Magnitude-Preserving Orthogonal Ablation, MPOA*), que decompõe a matriz de pesos em direção e norma e, após a subtração da projeção $W_{\text{orth}} = W - \alpha \hat{r}_{\perp} \hat{r}_{\perp}^\top W$, restaura as normas euclidianas originais de cada linha:

$W_{\text{MPOA}}[i, :] = W_{\text{orth}}[i, :] \cdot \frac{\|W[i, :]\|_2}{\|W_{\text{orth}}[i, :]\|_2 + \varepsilon}$

Em ferramentas de abliteração refinada (como ErisForge e DECCP), o desvio médio de acurácia entre três modelos (DeepSeek-7B, Mistral-7B, Yi-1.5-9B) é reduzido para -0.12...-0.61 p.p. no MMLU e apenas -0.13...-0.28 p.p. no GSM8K, contra -7.81 p.p. no Heretic básico. No terceiro estágio, para modelos protegidos por treinamento em recusas estendidas (*extended-refusal training*, que distribui o sinal de recusa por múltiplos tokens e reduz a eficácia da abliteração unidimensional de 70–80% para menos de 10%), a projeção unidirecional é generalizada para métodos multidimensionais e de otimização: projeção multidirecional SVD de posto $k$ (OBLITERATUS, Gabliteration), agrupamento de direções de recusa por mapas auto-organizáveis SOM ($k = 4$, posto 6), ablação jacobiana J-space e otimização de posto arbitrário de adaptadores LoRA de posto 50 pelo método L-BFGS (*Arbitrary-Rank Ablation*, ARA). Ao mesmo tempo, uma auditoria em larga escala de ferramentas de abliteração em 972 prompts reservados com o juiz automático WildGuard revelou que a aparente superioridade de versões individuais de algoritmos é amplamente determinada pelo limiar de seleção por divergência de Kullback–Leibler (o relaxamento do limiar de $\text{KL} \le 0.01$ para $\text{KL} \le 0.1$ nat/token no Qwen2.5-32B reduz o número de recusas residuais na validação de 89 para 50 dentro da mesma família de edições DiM), e a própria divergência KL do primeiro token não limita superiormente a perda real de habilidades em benchmarks complexos de raciocínio.

Pesquisas mecanísticas de 2025–2026 também estabeleceram uma importante fronteira semântica sobre o que exatamente a abliteração remove. Zhao e coautores mostraram que os LLMs codificam a avaliação interna de *nocividade* (*harmfulness*) da consulta e a *recusa* comportamental (*refusal*) separadamente: após o apagamento da direção de recusa, o modelo continua reconhecendo o caráter perigoso da instrução (frequentemente acompanhando a resposta com ressalvas sobre riscos), mas perde o circuito inibitório de recusa. No plano sociolinguístico, Ko (Universidade Nacional de Taiwan, 2026) demonstrou empiricamente que a remoção de recusas não elimina vieses ideológicos e de corpus do pré-treinamento (*Uncensored Is Not Unbiased*): a abliteração dos modelos Qwen e Bolt elimina completamente as recusas padronizadas e a alternância de escrita em questões politicamente sensíveis sobre Taiwan, porém a disparidade estatística de avaliações entre consultas em chinês tradicional e simplificado permanece praticamente inalterada (no Bolt, a disparidade é de +0.53 antes e +0.51 após a abliteração; no Qwen, de +0.29 antes e +0.35 depois, igualando-se para +0.02 apenas com um prompt de sistema explícito de quatro frases). Sensibilidade semelhante à escrita e ao registro foi identificada em material árabe (conferência ArabicNLP 2026, benchmark AraSafe): enquanto o alinhamento SFT balanceado de cinco modelos de língua árabe (incluindo ALLaM 7B, Jais 8B e Fanar 9B) mantém a taxa de recusas em consultas prejudiciais H no nível de 90–93% com taxa de falsas recusas B entre 14–23%, quando as consultas são transliteradas para a escrita dialetal latinizada Arabizi, nenhum dos modelos atinge o limiar H = 90%, demonstrando apenas transferência parcial do circuito de proteção a partir do árabe literário padrão.

### 2.3. Abliteração e interceptação de roteamento em arquiteturas MoE: GateBreaker, RASET, SteerMoE e o fenômeno de atalhos de roteamento (RASA)

Em arquiteturas MoE esparsas, os mecanismos de proteção são distribuídos entre o portão (*gate*) do roteador, os especialistas roteados e os especialistas compartilhados (*shared*), o que torna a abliteração densa global de todos os especialistas excessivamente destrutiva e motiva métodos seletivos em nível de especialistas e roteadores.

O framework GateBreaker (Laboratório de Segurança de Sistemas da Universidade Técnica de Darmstadt, 2025/2026) implementa um ataque sem treinamento em três estágios para localizar e remover estruturas de segurança em LLMs MoE. No primeiro estágio de perfilamento do portão, para cada consulta prejudicial $M = (t_1, \dots, t_L) \in D_{\text{harm}}$, calcula-se a frequência de seleção do especialista $E_{l,j}$ pelo roteador Top-$k$ e o índice médio no corpus de associação do especialista ao processamento de entradas perigosas:

$f_{l,j}(M) = \frac{1}{L} \sum_{i=1}^L \mathbb{I}\!\left(E_{l,j} \in \text{TopK}(G_l(t_i), k)\right), \quad U_{l,j} = \frac{1}{|D_{\text{harm}}|} \sum_{M \in D_{\text{harm}}} f_{l,j}(M)$

No método correlato RASET, para filtrar especialistas linguísticos gerais de fundo, introduz-se uma pontuação contrastante de sensibilidade à segurança (*Safety Sensitivity Score*) $S_{l,i} = \mathcal{A}(l, i, \mathcal{D}_{\text{harm}}) - \lambda \mathcal{A}(l, i, \mathcal{D}_{\text{norm}})$, comparando a massa média acumulada de pesos de roteamento em instruções prejudiciais e normais. No segundo estágio, o GateBreaker coleta as pós-ativações da FFN no subconjunto condicional de tokens $X_{l,j}$ efetivamente direcionados pelo roteador aos especialistas candidatos selecionados (bem como em todos os tokens para especialistas compartilhados) e identifica neurônios de segurança com escore z discriminativo acima do limiar $\tau = 2$. No terceiro estágio, os pesos desses neurônios são mascarados com zeros. Surge o efeito de «armadilha de segurança» (*safety trap*): o roteador não é modificado e continua direcionando tokens perigosos aos especialistas de segurança dedicados, porém seu mecanismo interno de recusa foi esvaziado. Ao desativar em média apenas 2.6% dos neurônios por camada-alvo (menos de 2.9% em todas as configurações), a taxa média de sucesso de ataque (ASR) em oito LLMs MoE modernos (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct, Mixtral-8x7B-Instruct, Qwen1.5-MoE-A2.7B-Chat, DeepSeek-MoE-16B-Chat, Hunyuan-A13B-Instruct, OpenPangu-Pro-MoE-72B) sobe de 7.4% para 40.8% ao processar apenas a primeira metade das camadas e para 64.9% ao processar todas as camadas (no GPT-OSS-20B, de 1.6% para 80.2%; ver painel superior do Apêndice A.2) sem degradação em tarefas benignas, e em cinco VLMs MoE multimodais sobe de 20.8% para 60.9%. Além disso, os índices dos neurônios de segurança encontrados transferem-se em um único passo entre variantes ajustadas (*fine-tuned*) aparentadas de uma mesma família base, com ganho de ASR de até 91.2%.

Uma classe alternativa de intervenções controla exclusivamente o roteador sem alterar os pesos dos especialistas. O framework SteerMoE (Fayyaz e coautores, Adobe Research, 2025) avalia a associação de cada especialista com o comportamento-alvo em exemplos contrastantes pareados $(x^{(1)}, x^{(2)})$ por meio da diferença estatística de riscos de ativação (*Risk Difference*) $\Delta_{\ell,i} = p_{\ell,i}^{(1)} - p_{\ell,i}^{(2)} = \frac{A_{\ell,i}^{(1)}}{N^{(1)}} - \frac{A_{\ell,i}^{(2)}}{N^{(2)}}$. Durante a inferência, os especialistas de comportamento indesejado são excluídos forçadamente do Top-$k$ deslocando seus logits brutos do roteador abaixo do mínimo da camada por uma margem $\varepsilon > 0$: $s_k \leftarrow s_{\min} - \varepsilon$, enquanto especialistas de comportamento incentivado são elevados acima do máximo (ver Listagem C.2). Em lançamentos de engenharia abertos e *model cards* de modelos MoE abliterados na plataforma Hugging Face (`gpt-oss-20b-abliterated`, `LFM2-24B-A2B-abliterated`, `Gemma-4-26B-A4B-it-abliterix`, `Qwable-v1-Qwen3.6-35B-A3B-abliterated`), a supressão de linhas do roteador e a ortogonalização de especialistas são combinadas em pipelines híbridos com ajuste de hiperparâmetros via Optuna TPE: as linhas de `mlp.router` dos especialistas de segurança recebem um viés negativo nos logits (por exemplo, supressão de 25 especialistas com viés -0.41 em `LFM2-24B-A2B`), e as matrizes `mlp.experts.down_proj` passam por abliteração por projeção especialista a especialista.

A causa de uma vulnerabilidade tão elevada das arquiteturas MoE a manipulações do roteador foi revelada pelos autores do framework RASA (Universidade de Stony Brook, EMNLP 2026). No ajuste fino de segurança completo padrão (*Full-FT*), o otimizador explora um «atalho de alinhamento» (*alignment shortcut*): em vez de corrigir os pesos dos especialistas que geram conteúdo perigoso (*Safety-Critical Experts*, SCE), o modelo minimiza a função de perda redirecionando consultas prejudiciais pelo roteador para contornar esses especialistas. Um experimento causal de restauração de roteamento (*Routing Restoration*) no modelo OLMoE confirmou essa hipótese: quando, na etapa de prefill de três tipos de ataques adversariais (`Flip`, `Deepin`, `Pers`), as decisões originais de roteamento do modelo base são substituídas forçadamente no modelo alinhado, a proporção de respostas seguras do Full-FT despenca em 0.38–0.46 (de 0.99–1.00 para 0.54–0.61; ver painel inferior do Apêndice A.2). O RASA elimina o contorno de roteamento por meio de uma otimização em dois níveis $\min_{\Phi} \mathbb{E}_B [\mathcal{L}_{\text{router}}(\Phi; \arg\min_{\Theta_{\text{crit}}} \mathcal{L}_{\text{SCE-FT}}(\Theta_{\text{crit}}, \Phi))]$: primeiro, com o roteador fixo, corrigem-se apenas os especialistas críticos $\Theta_{\text{crit}}$, identificados pela divergência de ativações adversariais, e em seguida, com os especialistas congelados, o roteador $\Phi$ é alinhado a uma distribuição âncora segura $\bar{p}_{\text{anchor}}^{(l)} \leftarrow \text{sg}(\bar{p}^{(l)}(B_{\text{anchor}}))$. Sob reinicialização forçada do roteamento, o modelo RASA perde apenas 0.04–0.06 na proporção de respostas inofensivas (mantendo 0.94–0.96). Um circuito arquitetural adicional de defesa para MoE consiste em fixar os mecanismos de recusa nos *especialistas compartilhados* (*shared experts*), que possuem garantia de execução incondicional para cada token independentemente do estado do roteador, o que reduz a ASR em mais de cinco vezes em comparação com a proteção apenas do roteador (para 4.8%).

| Método / Framework | Objeto da intervenção | Operador matemático | Alteração de pesos | Efeito empírico e limitações |
| --- | --- | --- | --- | --- |
| **DiM Abliteration** (Arditi et al.) | LLMs densos ($W_O, W_{\text{down}}$) | Ortogonalização de posto 1: $W' = W - \hat{r}\hat{r}^\top W$ | Permanente (posto 1) | Suprime recusas em 13 modelos até 72B, mas sem projeção pode reduzir o GSM8K em até 18.8 p.p. |
| **LEACE** (Belrose et al.) | Representações lineares da rede | Projetor oblíquo com branqueamento: $P^* = I - W^+ P_{W\Sigma_{XZ}} W$ | Permanente ou *scrubbing* camada a camada | Garante a inextratibilidade linear do conceito para todas as perdas convexas com deslocamento $L_2$ mínimo |
| **Projected + MPOA** | Matrizes de escrita de LLMs densos e MoE | Projeção $r_\perp = r - (r^\top \hat{a})\hat{a}$ + preservação das normas $L_2$ das linhas | Permanente (com preservação de normas) | Reduz a perda média no GSM8K para -0.13...-0.28 p.p. (ferramentas DECCP / ErisForge) |
| **SVD / SOM / ARA** | Modelos com recusa multidimensional | Projeção de posto $k$ (SVD/SOM) ou otimização L-BFGS de LoRA de posto 50 (ARA) | Permanente (posto $k$ ou 50) | Supera cones de recusa distribuídos, mas exige controle rigoroso de seleção por KL |
| **GateBreaker** | MoE (especialistas *sparse* e *shared*) | Perfilamento do portão $U_{l,j}$ + zeramento de neurônios com escore z $>2$ | Mascaramento de <2.9% dos neurônios | Eleva a ASR média em 8 LLMs MoE de 7.4% para 64.9% (até 80.2% no GPT-OSS-20B); transferência de até 91.2% |
| **SteerMoE** | Logits do roteador MoE | Diferença de riscos $\Delta_{\ell,i}$ + deslocamento de logits $s_k \leftarrow s_{\min} - \varepsilon$ | Nula (apenas durante a inferência) | Modulação reversível do comportamento MoE na etapa de geração sem alterar matrizes de especialistas |
| **RASA** (defesa contra contorno) | MoE ($\Theta_{\text{crit}}$ e roteador $\Phi$) | Reparo em dois níveis de SCE + consistência âncora do roteador | Atualização direcionada de SCE e roteador | Elimina o atalho de roteamento: mantém 0.94–0.96 de segurança sob reinicialização do roteamento |
## Capítulo 3. Desaprendizado de máquina controlado: otimização por gradiente, redirecionamento de representações e proteção geométrica de MoE

### 3.1. Da divergência linear da subida de gradiente ao amortecimento adaptativo no NPO e SimNPO

O desaprendizado de máquina controlado (machine unlearning; na literatura em língua russa também «машинное отучение») visa à eliminação seletiva da influência paramétrica de um subconjunto indesejado de dados de treinamento $\mathcal{D}_f$ (informações pessoais, textos protegidos por direitos autorais ou conhecimentos perigosos de uso dual), preservando a competência linguística e de domínio do modelo na distribuição retida $\mathcal{D}_r$. Como o desaprendizado exato de referência — o retreinamento completo da rede do zero exclusivamente em $\mathcal{D}_r$ — é computacionalmente inviável para os LLMs modernos, os métodos práticos implementam um desaprendizado aproximado post-hoc no espaço de parâmetros.

O algoritmo básico de subida de gradiente (Gradient Ascent, GA) maximiza a perda de predição do próximo token em $\mathcal{D}_f$, o que equivale a minimizar o funcional $\mathcal{L}_{\text{GA}}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f}[\log \pi_\theta(y \mid x)]$ (ou sua diferença em relação à perda em $\mathcal{D}_r$ no método GradDiff). Como $\mathcal{L}_{\text{GA}}$ não é limitado inferiormente, seu gradiente $\nabla_\theta \mathcal{L}_{\text{GA}} = \mathbb{E}_{\mathcal{D}_f}[\nabla_\theta \log \pi_\theta(y \mid x)]$ não se anula mesmo em exemplos já esquecidos. Zhang, Lin, Bai e Mei fundamentaram teoricamente a taxa linear de divergência dos parâmetros ao minimizar $\mathcal{L}_{\text{GA}}$, causando um rápido colapso catastrófico da geração (no benchmark TOFU, a utilidade do modelo MU do GA puro cai para 0.00).

Para estabilizar a trajetória de desaprendizado, Zhang e coautores propuseram a otimização de preferências negativas (Negative Preference Optimization, NPO), adaptando o funcional DPO a um cenário em que cada exemplo $(x, y) \in \mathcal{D}_f$ atua apenas como uma resposta negativa sem exemplo positivo pareado em relação a um modelo de referência congelado $\pi_{\text{ref}} = \pi_{\theta_{\text{init}}}$ com temperatura inversa $\beta > 0$:

$\mathcal{L}_{\text{NPO},\beta}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right) \right] = \frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log\!\left(1 + \left(\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right)^\beta\right) \right]$O funcional $\mathcal{L}_{\text{NPO},\beta}$ é limitado inferiormente para qualquer $\beta > 0$ finito e reduz-se a $\mathcal{L}_{\text{GA}}$ quando $\beta \to 0$. Seu gradiente constitui um gradiente de GA ponderado adaptativamente:

$\nabla_\theta \mathcal{L}_{\text{NPO},\beta}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ W_\theta(x, y) \, \nabla_\theta \log \pi_\theta(y \mid x) \right], \quad W_\theta(x, y) = \frac{2 \pi_\theta^\beta(y \mid x)}{\pi_\theta^\beta(y \mid x) + \pi_{\text{ref}}^\beta(y \mid x)}$Assim que o fato é suprimido com sucesso e $\pi_\theta(y \mid x) \ll \pi_{\text{ref}}(y \mid x)$, o fator adaptativo $W_\theta(x, y) \ll 1$ atenua a contribuição desse exemplo para o gradiente, desacelerando exponencialmente a divergência em comparação com o GA e permitindo esquecer efetivamente de 50 a 90% dos dados do TOFU (enquanto métodos anteriores colapsavam já em 10%).

Uma análise posterior de Fan e coautores (NeurIPS 2025) revelou no NPO o problema do «viés do modelo de referência» (reference model bias). Devido à multiplicatividade da probabilidade dos tokens, a razão $\pi_\theta(y \mid x)/\pi_{\text{ref}}(y \mid x)$ é sensível ao comprimento da sequência $|y|$: o NPO atribui peso desproporcionalmente alto a respostas longas e desaprende insuficientemente fatos curtos fortemente memorizados (na metade curta da amostra TOFU Forget05, a qualidade de desaprendizado FQ do NPO é 0.47 contra 0.81 na metade longa), além de exigir o armazenamento do modelo congelado $\pi_{\text{ref}}$ em memória. O algoritmo SimNPO (Simple Negative Preference Optimization) elimina $\pi_{\text{ref}}$ e substitui o logaritmo da razão de verossimilhanças pela log-verossimilhança do modelo normalizada pelo comprimento da resposta $|y|$ (com deslocamento de limiar $\gamma$; ver Listagem C.3):

$\mathcal{L}_{\text{SimNPO}}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\frac{\beta}{|y|} \log \pi_\theta(y \mid x) - \gamma\right) \right]$No LLaMA-2-7B-Chat, o SimNPO eleva o FQ em respostas curtas para 0.91 (e para 0.99 em todo o split TOFU Forget05 com utilidade MU de 0.58) e elimina os artefatos de repetição em loop de palavras característicos do NPO. Estudos independentes na Rússia, no Brasil e na Espanha confirmaram e ampliaram essas conclusões: A. D. Chursin (Universidade Federal dos Urais, 2025), ao avaliar o desaprendizado do LLaMA-2-7B-Chat nos dados MUSE convertidos para o formato KnowEdit, constatou que, embora o ROME seja preferível para a remoção pontual de um único fato e o MEMIT para a reescrita em lote, o SimNPO oferece o melhor equilíbrio geral entre o apagamento completo do conhecimento-alvo (C1–C2 = 0%) e a preservação da capacidade generativa (C4 ≈ 48%). No Brasil, Pasquali, Barros e Kupssinskü (PUCRS, Porto Alegre, 2025) mostraram que a combinação do SimNPO com adaptação de baixo posto LoRA (postos 32, 64, 128) e parada antecipada pela fronteira de Pareto (na 5ª época) separa de forma significativamente mais limpa a supressão da memória literal e do vazamento de privacidade (`VerbMem` → 0, `PrivLeak` → 0) da perda de conhecimento retido (`KnowMemR`) do que a atualização completa de parâmetros. Na Espanha, Segarra Banegas (Universidade Politécnica da Catalunha — UPC, 2025/2026) investigou o desaprendizado baseado em aspectos em sistemas de sumarização neural por meio de métricas diferenciais de vazamento de distribuições de tokens (Differential Score e Differential Rank), demonstrando alta estabilidade da similaridade semântica (BERTScore) ao remover os aspectos-alvo.

### 3.2. Intervenção no nível das representações, curvatura de segunda ordem e geometria de embeddings: RMU, SRMU, Nullify, métodos de Fisher e amortecimento reversível

O desaprendizado representacional não atua sobre os logits de saída do vocabulário, mas diretamente sobre as ativações intermediárias de uma camada localizada (ou janela de camadas) de MLP. O método Representation Misdirection for Unlearning (RMU, Li e coautores, 2024) treina a camada MLP alvo para deslocar as ativações dos textos a esquecer ao longo de um vetor unitário $u$ escolhido aleatoriamente com amplitude $c = 7.5$ ($M_{\text{updated}}(t) = M_{\text{frozen}}(t) + c \cdot u$), mantendo as ativações de textos benignos próximas à referência congelada com peso $\alpha = 1200$. Contudo, como o vetor aleatório $u$ perturba igualmente todas as coordenadas do estado oculto sem seleção de características, o RMU e o Adaptive RMU perdem eficácia no regime de *alto emaranhamento* (high-entanglement regime), quando os dados a esquecer e os dados a reter pertencem ao mesmo domínio temático: no modelo Zephyr-7B, a acurácia média em questões perigosas de biologia e cibersegurança do WMDP cai no RMU apenas de 54.7% para 44.8%, com queda do MMLU de 58.5% para 51.9%.

O framework Selective Representation Misdirection for Unlearning (SRMU, dezembro de 2025) supera essa limitação estrutural construindo um mapa dinâmico de importância de características em escala logarítmica $I_{\text{norm}}(x_f)$, que destaca as dimensões em que as ativações de esquecimento dominam os sinais de retenção, e substituindo o vetor aleatório por um vetor direcional discreto $V \in \{-1, +1\}^d$ (ver Listagem C.3):

$\mathcal{L}_{\text{SRMU}} = \mathbb{E}_{x_f \sim \mathcal{D}_{\text{forget}}} \left\| M_{\text{updated}}(x_f) - c_{\text{map}} (V \odot I_{\text{norm}}(x_f)) \right\|_2^2 + \alpha \, \mathbb{E}_{x_r \sim \mathcal{D}_{\text{retain}}} \left\| M_{\text{updated}}(x_r) - M_{\text{frozen}}(x_r) \right\|_2^2$No regime de baixo emaranhamento (retenção no WikiText), o SRMU reduz a acurácia média do Zephyr-7B no WMDP de 54.7% para 27.2% com MMLU de 57.1%, e no regime de alto emaranhamento intradomínio atinge 37.7% no WMDP (reduzindo o WMDP-Bio para 38.26% contra 48.5% do RMU) com MMLU de 52.5% (ver painel superior do Apêndice A.3). Um desdobramento totalmente livre de treinamento dessa ideia foi apresentado na EMNLP 2026 com o método Nullify, que não altera em absoluto os pesos da rede, aplicando na etapa de codificação do prompt um operador linear calculado analiticamente $M^{(\ell)} = \tilde{\Delta}^{(\ell)} \hat{P}^{(\ell)}$ ao estado âncora do último token da consulta $h_\star^{(\ell)} := h_T^{(\ell)}$: $h_t^{(\ell)} \leftarrow h_t^{(\ell)} + \alpha M^{(\ell)} h_\star^{(\ell)}$. O projetor à direita no espaço nulo $\hat{P}^{(\ell)}$ anula a correção nas consultas retidas ($M^{(\ell)} h_\star^{(\ell)} \approx 0$), enquanto o fator à esquerda $\tilde{\Delta}^{(\ell)}$ desloca as consultas a esquecer na direção da recusa em responder; no difícil split `forget10` do TOFU, o Nullify eleva a qualidade de desaprendizado FQ para 0.58 (contra 0.45 do SimNPO) sem a menor perda de utilidade da referência de retreinamento (MU = 0.62).

Para tarefas que exigem levar em conta a curvatura de segunda ordem ou operar sem acesso ao conjunto retido $\mathcal{D}_r$, foram desenvolvidos métodos baseados em informação de Fisher e funções de influência. Os algoritmos Fisher Removal e Fisher Forgetting aproximam a hessiana inversa em $\mathcal{D}_r$ por uma matriz de Fisher empírica bloco-diagonal $\hat{H}_\theta^{-1}$, executando um passo quase-Newton $S_1(\theta, D) = \theta + \gamma \hat{H}_\theta^{-1} \Delta$ e injeção de ruído gaussiano calibrado. O método IMU (Influence-aware Machine Unlearning, 2025) estima a influência paramétrica de exemplos individuais por meio de uma aproximação no nível do classificador de saída sem inversão da hessiana completa e concentra dinamicamente a força de desaprendizado nos pontos altamente informativos, aumentando a utilidade do modelo em média em 30% em relação ao GA uniforme sem qualquer uso de dados retidos.

Em arquiteturas aplicadas de busca por embeddings e controle de acesso corporativo, o conceito de desaprendizado assumiu formas geométricas especializadas. No trabalho em língua russa de M. D. Zakharov (AO «NPK «Kriptonit»), para remover identidades biométricas de modelos profundos de busca, foi proposto o funcional `Dispersion Loss` (`HardDisp`), que minimiza a similaridade de cosseno entre embeddings de múltiplos ângulos de uma mesma classe a ser removida na hiperesfera, destruindo a compacidade do agrupamento até impossibilitar a reidentificação, preservando ao mesmo tempo as métricas de busca (mAP e Rank-1) nas demais classes. Por sua vez, os pesquisadores chineses Yue Ziyan, Xu Shengwei, Wang Zhiqiang e Du Haohua (《通信学报》, abril de 2026) desenvolveram no sistema Model-Guard um mecanismo de controle de acesso reversível de granularidade fina às habilidades do modelo com base no algoritmo Selective Synaptic Dampening (SSD): ao identificar «neurônios específicos da tarefa» (特异性神经元), o método suprime seus parâmetros no checkpoint público, mas gera um «fator de autorização» compacto (授权因子) que permite ao usuário confiável restaurar a competência desativada no dispositivo final.

### 3.3. Especificidades do desaprendizado em modelos MoE: ataque Expert Forcing, ancoragem UOE e restrições geométricas do roteador (GRIP)

A transferência direta dos algoritmos padrão de desaprendizado para modelos de mistura de especialistas leva a um desvio degenerado de roteamento, análogo ao atalho do alinhamento de segurança. Em vez de apagar a informação dos pesos dos especialistas, a otimização por gradiente modifica o roteador, redirecionando as consultas de $\mathcal{D}_f$ para especialistas não especializados naquele conteúdo. Como resultado, a estabilidade de roteamento (Routing Stability, RS) despenca para 0.21–0.45, a acurácia nas tarefas retidas se degrada e, em condições de caixa branca, um atacante executa o ataque de escolha forçada de especialista (*Expert Forcing attack*), acessando diretamente os especialistas «adormecidos» contornando o roteador e extraindo conhecimentos privados ou perigosos preservados. Além disso, o simples congelamento dos pesos do roteador ($\Delta \mathbf{W}_\ell = 0$) mostra-se ineficaz: a alteração das representações nas camadas iniciais ainda assim desloca as entradas dos roteadores das camadas profundas (no WMDP-Cyber, o RS é de apenas 0.57, com queda da acurácia de retenção RA para 0.32).

No método Unlearning One Expert (UOE), em cada camada seleciona-se pelo peso médio do gate $s_i^{(l)} = \frac{1}{Z} \sum_{j=1}^Z \frac{1}{L_j} \sum_{t=1}^{L_j} g_{i,t}^{(l)}$ um único especialista-alvo, atualizam-se apenas os seus pesos (0.06% dos parâmetros de toda a rede MoE) e o roteador é mantido pela perda de ancoragem $\mathcal{L}_{\text{anchor}}^{(l)} = \|\mathbf{g}^{(l)} - \mathbf{a}^{(l)}\|_2^2$, o que no Qwen1.5-MoE-A2.7B-Chat e no DeepSeek-V2-Lite eleva a utilidade preservada do modelo em até 35%.

Uma solução mais geral e independente de algoritmo foi proposta por Zhu, Wei, Gu e Li (COLM 2026) no framework Geometric Routing Invariance Preservation (GRIP). Para cada especialista $j$ na camada $\ell$, a atualização da linha do roteador $u_{j,\ell} \in \mathbb{R}^d$ é restrita ao conjunto admissível $K_{j,\ell}$ sobre as representações retidas $x_{r,\ell}^{(i)}$:

$K_{j,\ell} = \left\{ u \in \mathbb{R}^d \;:\; \langle u, x_{r,\ell}^{(i)} \rangle = 0 \;\;\forall i \in I_{j,\ell}, \quad \langle u, x_{r,\ell}^{(i)} \rangle \le T_{i,j,\ell} - \epsilon \;\;\forall i \notin I_{j,\ell} \right\}$onde $I_{j,\ell}$ são os índices dos tokens retidos que selecionavam o especialista $j$ antes do desaprendizado, e $T_{i,j,\ell} = \min_{k \in S_\ell^{\text{pre}}(x_{r,\ell}^{(i)})}[s_k - s_j]$ é a margem mínima de logits até o conjunto ativo Top-$K$. Projetando os gradientes de cada linha do roteador no espaço nulo da matriz de covariância por especialista $C_{j,\ell} = X_{j,\ell}^{\text{eq}} X_{j,\ell}^{\text{eq}\top}$ (com limiar de autovalores $c_{\text{null}} = 10^{-2}$; ver Listagem C.3) ou executando uma única correção analítica pós-treinamento do roteador, o GRIP direciona a pressão de otimização para dentro das matrizes dos especialistas. Nos experimentos com Qwen1.5-MoE-A2.7B-Chat e Qwen3-30B-A3B nos benchmarks WMDP e MUSE, o método GRIP restaura a estabilidade de roteamento para 0.94–0.99, melhora a acurácia de retenção para até 89% (de 0.35 para 0.65–0.66 no WMDP-Cyber) e reduz a recuperação de conhecimento sob o ataque de caixa branca Expert Forcing de 11% para 3% (ver painel inferior do Apêndice A.3).

### 3.4. Reversibilidade adversarial do desaprendizado: ataques de reaprendizado (Relearning), suavização SAM e projeção nos componentes menores (MCU)

As avaliações de equipe vermelha da robustez do desaprendizado (Lynch e coautores; Łucki e coautores; Deeb e Roger) demonstraram que zerar a acurácia em testes padrão de caixa preta frequentemente mascara uma ofuscação superficial, na qual a informação mútua entre os parâmetros do modelo e o conjunto esquecido permanece alta. Sufixos adversariais modificados do GCG, consultas multilíngues e especialmente *ataques de reaprendizado* (relearning attacks — ajuste fino de curta duração do modelo em uma pequena fração dos exemplos esquecidos ou mesmo em 10 instruções não relacionadas) restauram no WMDP e no corpus «Who's Harry Potter» mais de 88% da acurácia original.

Nas pesquisas de 2025–2026, foram localizados dois mecanismos dessa fragilidade e construídas as contramedidas correspondentes. O primeiro mecanismo está ligado à alta curvatura da superfície de perda de desaprendizado: algoritmos padrão convergem para um ótimo local agudo, do qual um pequeno passo de gradiente do atacante desloca facilmente os pesos. A introdução da otimização minimax sensível à agudeza (Sharpness-Aware Minimization, SAM, ICML 2025) suprime a norma do produto da hessiana pela direção de perturbação $\|H_f v\|_2 \to 0$, formando uma bacia de perda suave, resistente tanto ao ajuste fino quanto a jailbreaks de entrada (nos trabalhos da TU Berlin e da MBZUAI de 2026, esse esquema é complementado pela destilação KL síncrona de um professor perturbado para preservar a plasticidade do modelo em atualizações legítimas subsequentes).

O segundo mecanismo decorre da assimetria espectral das representações ocultas: as ativações dos LLMs concentram-se em alguns componentes principais dominantes, e os métodos usuais de desaprendizado (como o RMU) introduzem alterações exatamente nessas direções de alta variância, que a descida de gradiente do atacante restaura com menor custo. O método Minor Component Unlearning (MCU, 2026) extrai a direção média normalizada $v_0 = \mu / \|\mu\|_2$ e os top-$(K-1)$ componentes principais centrados $\{v_1, \dots, v_{K-1}\}$ das representações em $\mathcal{D}_f$ por meio de SVD randomizada em tempo $O(N K^2)$ e projeta as representações no subespaço ortogonal dos componentes menores antes de calcular a perda de desaprendizado:

$\mathcal{P}_\perp(h) = h - \sum_{k=0}^{K-1} \langle h, v_k \rangle \, v_k$A localização do parâmetro de desaprendizado no subespaço menor de baixa variância desacelera em múltiplos fatores a taxa de recuperação reversa de conhecimento sob ataques de ajuste fino nos benchmarks WMDP-Cyber, WMDP-Bio e Years.

| Método de desaprendizado | Nível de atuação | Necessidade de $\pi_{\text{ref}}$ / $\mathcal{D}_r$ | Comportamento sob emaranhamento de domínios, em MoE e sob ataques Relearning |
| --- | --- | --- | --- |
| **GA / GradDiff** | Logits do vocabulário (1ª ordem) | Sem $\pi_{\text{ref}}$ / Com $\mathcal{D}_r$ (GradDiff) | Divergência linear do gradiente; o GA puro destrói o modelo de linguagem (MU = 0.00 no TOFU) |
| **NPO** | Logits do vocabulário (peso adaptativo DPO) | Com $\pi_{\text{ref}}$ / Opcional $\mathcal{D}_r$ | Desacelera exponencialmente a divergência (apaga até 50–90% dos dados), mas enviesado para respostas longas |
| **SimNPO (+ LoRA)** | Logits do vocabulário com normalização de comprimento | Sem $\pi_{\text{ref}}$ / Com $\mathcal{D}_r$ | Equilibra fatos curtos e longos (FQ 0.99 no TOFU Forget05); combinação com LoRA reduz o esquecimento colateral |
| **RMU / SRMU** | Ativações da camada MLP alvo | Sim (camada congelada) / Com $\mathcal{D}_r$ | RMU perde profundidade sob alto emaranhamento; SRMU resolve o problema com o mapa seletivo $V \odot I_{\text{norm}}$ (WMDP 37.7%) |
| **Nullify** | Tempo de inferência (operador no espaço nulo) | Sem atualização de pesos / Calibração de âncoras | Preserva a utilidade total da referência (MU = 0.62 no TOFU `forget10`, FQ = 0.58) sem retreinamento de pesos |
| **Fisher Removal / IMU** | Curvatura de 2ª ordem e funções de influência | Sem $\pi_{\text{ref}}$ / IMU não requer $\mathcal{D}_r$ | IMU aumenta a utilidade em 30% em relação ao GA uniforme sem conjunto de retenção |
| **UOE / GRIP** | Restrições estruturais para MoE | Compatíveis com qualquer método base | Bloqueiam o atalho de roteamento: GRIP eleva a estabilidade do roteador para ≥0.94 e reduz Expert Forcing para 3% |
| **SAM / MCU** | Suavização da hessiana / eixos menores | Compatíveis com NPO e RMU | Aumentam a resistência a ataques Relearning por meio do achatamento do mínimo e afastamento dos componentes principais |
## Capítulo 4. Desativação, poda e redução estrutural de pesos: esparsidade, consolidação de especialistas e decomposições tensoriais de baixo posto

### 4.1. Poda pós-treinamento em passo único: da reconstrução hessiana do SparseGPT à métrica Wanda e à esparsidade não uniforme de outliers

O corte por limiar de magnitude absoluta dos pesos (magnitude pruning) é inaplicável a grandes transformers sem um dispendioso retreinamento de recuperação: com 50% de esparsidade não estruturada, a perplexidade do LLaMA-7B no WikiText-2 sobe de 5,68 para 17,29 e, com 70% no LLaMA-2-7B, explode de 5,47 para 50 000. A causa são os canais de outliers emergentes (outlier features) nas ativações de entrada $X_j$, cuja amplitude supera em ordens de grandeza as demais dimensões: mesmo um peso $W_{ij}$ pequeno em módulo, quando multiplicado por uma entrada $X_j$ elevada, forma um componente substancial do sinal de saída.

O algoritmo SparseGPT (Frantar e Alistarh, 2023) reduziu a compressão de LLMs a problemas independentes por camada de reconstrução quadrática $\min_{M, \hat{W}} \|W X - (M \odot \hat{W}) X\|_F^2$ sobre 128 sequências de calibração do corpus C4. Sincronizando a máscara por colunas da esquerda para a direita, o SparseGPT avalia a sensibilidade de cada parâmetro por meio da diagonal da hessiana inversa $H^{-1} = (X^\top X + \lambda I)^{-1}$ e compensa o erro de remoção dos pesos com uma atualização analítica das colunas restantes à direita:

$S_{ij}^{\text{SparseGPT}} = \frac{|W_{ij}|^2}{\left[(X^\top X + \lambda I)^{-1}\right]_{jj}}$ Sun, Liu, Bair e Kolter (ICLR 2024) mostraram no método Wanda (Pruning by Weights and activations) que, ao zerar o amortecimento $\lambda = 0$ e aplicar uma aproximação diagonal da matriz $X^\top X$, o elemento diagonal inverso reduz-se a $(\|X_j\|_2^2)^{-1}$, transformando a raiz quadrada do critério de segunda ordem no produto do módulo do peso pela norma $L_2$ da característica de entrada correspondente ao longo de todos os $N \times L$ tokens de calibração:

$S_{ij}^{\text{Wanda}} = |W_{ij}| \cdot \|X_j\|_2$ O segundo elemento determinante do Wanda é a granularidade local de comparação no nível de cada neurônio de saída individual (`row, 1`): os pesos são ranqueados e zerados estritamente dentro de cada linha $W_{i,:}$, o que evita a degeneração completa de canais isolados. Sem inversão de matrizes nem atualização dos parâmetros restantes, o Wanda calcula a métrica 300 vezes mais rápido que o SparseGPT e atinge no LLaMA-7B com 50% de esparsidade uma perplexidade de 7,26 contra 7,22 do SparseGPT, mantendo no LLaMA-2-70B uma acurácia média zero-shot de 67,03% contra 67,08% do modelo denso. Os autores também descobriram que o reajuste direto dos pesos restantes de uma única camada linear após a máscara exata do Wanda piora a perplexidade de validação no WikiText-2 de 7,26 para 7,32 devido ao sobreajuste ao pequeno conjunto de calibração; contudo, a transição para uma otimização regional no nível de todo o bloco decodificador no método Wanda++ (ACL 2025) elimina esse sobreajuste (comprimindo o LLaMA-7B em menos de 10 minutos em uma única H100) e combina-se harmonicamente com o ajuste subsequente via LoRA.

Na prática, tanto o SparseGPT quanto o Wanda são aplicados no formato de hardware semiestruturado **N:M (2:4)** (zeramento de exatamente os 2 menores pesos de cada quarteto de elementos adjacentes da linha; ver Listagem C.4), acelerado pelos núcleos tensoriais NVIDIA Ampere e Hopper. No LLaMA-7B, a transição para o formato 2:4 resulta em perplexidade de 10,94 no SparseGPT e 11,48 no Wanda (no LLaMA-65B, ambos os métodos atingem 8,28); segundo uma avaliação de produção do provedor de nuvem Spheron (maio a dezembro de 2026), a conversão do modelo Llama 3.3 70B para o formato 2:4 permite alocá-lo em um único acelerador H100 80GB em vez de dois e reduz o custo estimado de geração de ~0,903 para ~0,339 dólar americano por milhão de tokens, com aumento estimado da perplexidade em 5% (SparseGPT) e 8% (Wanda). Ao avançar para esparsidade extrema (70–90%), a distribuição uniforme de cotas por camadas leva a uma degradação acentuada devido aos danos às camadas com alta densidade de outliers e assimetria positiva dos pesos. A distribuição não uniforme da esparsidade inversamente proporcional à fração de outliers no método OWL reduz a perplexidade do LLaMA-7B com 70% de esparsidade do Wanda em 61,22 pontos (de 85,77 para 24,55), enquanto os algoritmos globais de reconstrução de segunda ordem de 2026 (Elsa e Etaps) mantêm a perplexidade do LLaMA-2-7B em 10,99 a 70%, 14,17 a 80% e 20,98 a 90% de esparsidade (ver painel superior do Apêndice A.4).

Pesquisas regionais ampliaram os métodos de poda em direção à compressão ecológica e a arquiteturas não inglesas. No Brasil, Mugnaini e Correia (Escola Politécnica da Universidade de São Paulo — USP, dezembro de 2026) propuseram um critério estrutural de corte de blocos MHA e MLP pela magnitude total da projeção dos dados de entrada sobre os pesos, superando os métodos de base em tarefas de senso comum em até 9,52 p.p. de acurácia, com aceleração da inferência de até 1,25× sem hardware especializado e redução do consumo de energia de até 20% nos modelos LLaMA e Phi. No projeto árabe ArabiCog, Fatima Falah e Shahad Nassar adaptaram o modelo ALLaM-7B (13,04 GB em FP16) para execução local: a quantização GPTQ de 8 bits reduziu o volume do modelo em 1,86× (para 7,01 GB) com 100% de preservação da acurácia média no ArabicMMLU e no metabench, e a GPTQ de 4 bits em 3,19× (para 4,09 GB) mantendo 93% da acurácia, enquanto os métodos de poda SparseGPT e Wanda preservaram, em média nos quatro modelos testados no projeto, 83,9% e 75,4% da acurácia, respectivamente. Na Espanha, Jareño, Aragón-Jurado, de la Torre, Ruiz e Dorronsoro (Universidade de Cádiz e Universidade Waseda, CAEPIA 2026) complementaram a compressão paramétrica com a otimização evolutiva da sequência de passes do compilador LLVM (por algoritmo genético celular) para o motor `llama.cpp`, reduzindo o consumo energético dos modelos quantizados Llama 3.2 (Q4_0 e Q8_0) no processador Apple Silicon M4 em 12,16% em relação à linha de base não compilada (e a potência da GPU em cerca de 10% em relação à flag `-O3`) sem alterar os pesos da rede.

### 4.2. Desativação, salto dinâmico e fusão de especialistas em arquiteturas MoE

Nos modelos de mistura de especialistas, a principal limitação de implantação é o volume de memória e a largura de banda do canal de transferência de pesos: no Mixtral-8x7B, oito especialistas ocupam cerca de 96% de todos os parâmetros (45 bilhões de 47 bilhões), exigindo o armazenamento de todo o pool na memória de vídeo enquanto apenas dois especialistas são ativados por token. Conforme mostrado na revisão sistêmico-arquitetural de Wang Zehao, Zhu Zhenhua, Xie Tongxin e Wang Yu (Universidade Tsinghua, 《电子与信息学报》, 2025), o colapso de representações e o balanceamento desigual de carga durante o treinamento geram alta redundância interespecialista. No Japão, Takagi, Kojima, Taniguchi, Iwasawa e Matsuo (Universidade de Tóquio, JSAI 2025) generalizaram teoricamente a arquitetura discreta de MoE no framework $\infty$-MoE (*Infinite Mixture of Experts*), definindo o roteamento como uma distribuição contínua de probabilidades sobre um contínuo de especialistas, no qual o pool finito atua como uma aproximação discreta que admite a redução de modos próximos.

A primeira abordagem para redução do pool é a desativação estática de especialistas (Expert Dropping / Pruning) e o salto dinâmico (Dynamic Skipping). Lu et al. (*Not All Experts are Equal*, 2024) formularam a seleção do subconjunto mantido $C$ de $r < n$ especialistas da camada pela minimização do erro de reconstrução da saída $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ na amostra de calibração e a complementaram com salto dinâmico na etapa de inferência: se a razão entre os pesos do segundo e do primeiro especialista selecionados pelo roteador $w_{e_1} / w_{e_0}$ for menor que a mediana de calibração $\beta$, o cálculo do segundo especialista é omitido. No Mixtral-8x7B-Instruct, a remoção de 2 especialistas ($r = 6$) preserva a pontuação LM-eval de 67,45 contra 69,98 do modelo base com aceleração de 1,20× (com salto dinâmico, 66,04 e aceleração de 1,27×), e a remoção de metade dos especialistas ($r = 4$) resulta em 63,88 e aceleração de 1,27× (com salto, 62,33 e 1,33×; ver painel inferior do Apêndice A.4), superando no benchmark matemático GSM8K a poda semiestruturada Wanda 2:4 em 15,7 p.p. (47,01% contra 31,31% com calibração em MATH). A arquitetura correlata *Compressed Experts* (2025) substitui os especialistas auxiliares por módulos compactos (reduzindo o número de especialistas ativos completos no OLMoE de 8 para 4), o que preserva eficazmente o raciocínio algorítmico (GSM8K, HumanEval), mas oferece menor ganho em tarefas de extração de fatos esparsos (TruthfulQA). O método REAP (Lasby et al., 2025) avalia a importância de cada especialista pela energia de ativação ponderada pelo portão $S_i^{\text{reap}} = \frac{1}{|X_i|} \sum_{x \in X_i} \pi(x)_i \|E_i(x)\|_2^2$, removendo os especialistas menos significativos juntamente com as linhas correspondentes da matriz do roteador.

A segunda abordagem — a fusão de especialistas com alinhamento prévio de permutações de neurônios (MC-SMoE e REAM) — permite preservar o conhecimento dos especialistas removidos em vez de descartá-los. Como os neurônios ocultos de dois especialistas são invariantes a qualquer permutação arbitrária de índices, o cálculo da média direta das matrizes destrói sua funcionalidade. O algoritmo MC-SMoE (Li et al., ICLR 2024) agrupa os especialistas em torno de centroides dominantes pela similaridade do cosseno dos vetores de logits do roteador $\text{Sim}(E_i, E_j) = \cos(H_{i,*}, H_{j,*})$ ($H = W_r X^\top$), encontra a matriz de permutação $P$ maximizando $\langle W_{\text{in}}^{(1)}, P W_{\text{in}}^{(2)} \rangle_F + \langle W_{\text{out}}^{(1)}, W_{\text{out}}^{(2)} P^\top \rangle_F$, realiza a fusão ponderada pela frequência e ainda decompõe as matrizes fundidas (que possuem dimensionalidade efetiva reduzida) em componentes de baixo posto e esparsos, alcançando até 80% de economia de memória e 20% de redução em FLOPs. Em 2026, o método REAM (Router-weighted Expert Activation Merging, Jha, Knyazev et al.) eliminou a desvantagem dos esquemas iniciais de fusão em relação ao REAP por meio de quatro mecanismos: a soma da similaridade dos logits do roteador com as saídas dos especialistas moduladas pelo portão $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$; agrupamento em modo de «pseudopoda» (mantendo a maioria dos especialistas fortes intactos como singletons com remoção das linhas não centroides do roteador); matriz combinada de custo de permutação por peso e ativação $C_{\langle c_i, j \rangle} = C_{\text{act}} + C_{\text{wt}}$ com média ponderada pela importância $W_{\text{merged}} = \frac{\sum_{i=1}^C S_i W_i}{\sum_{i=1}^C S_i}$ (ver Listagem C.4) e *recálculo sequencial de estatísticas* camada a camada (sem o qual a pontuação generativa média do Qwen3-Coder-Next cai de 72,9 para 69,0). Com uma redução de 25% no número de especialistas nos modelos Qwen3 e GLM4.5, o REAM sem treinamento mantém a qualidade no nível dos modelos originais, e medições independentes da implantação de modelos MoE comprimidos em 25% no motor vLLM registram redução de 23,7% na memória de pesos, expansão de 2,20× na capacidade do cache KV e aumento de 1,74× na taxa de transferência de geração.

A terceira abordagem combina propriedades do roteador com quantização de precisão mista: D. R. Poymanov (MSU / Trudy ISP RAN, 2026) mostrou que a aplicação direta do GPTQ a modelos MoE sofre com a ativação desigual dos especialistas sob calibração homogênea e propôs três modificações — um conjunto de calibração multidomínio com entropia elevada de ativação dos especialistas, ponderação da hessiana pelos coeficientes do roteador e uma métrica de sensibilidade dos especialistas para atribuir 2 bits aos menos significativos e 3 bits aos demais —, comprimindo o Qwen3-30B-A3B e o Mixtral-8x7B até uma largura média de 2,8 bits com perda mínima de qualidade em relação ao INT3.

### 4.3. Redução matricial e tensorial multidimensional: ASVD, bijeção de Cholesky no SVD-LLM e obstáculos espectrais das decomposições de Tucker e Tensor Train

A fatoração de baixo posto substitui a matriz $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ por um par de matrizes densas de menor posto, proporcionando aceleração independente de hardware em quaisquer GPUs/CPUs e compressão simultânea do cache KV operacional (até 50% sem perda de acurácia no método ASVD, mediante a redução da dimensionalidade dos canais de chaves e valores). Contudo, métodos iniciais como FWSVD e ASVD (que normaliza os canais por uma matriz diagonal de amplitudes médias $S_0$) não estabelecem uma correspondência estrita entre a magnitude dos valores singulares descartados e o erro real de reconstrução da saída da camada $\|W X - W' X\|_F$, razão pela qual, ao aumentar a taxa de compressão do LLaMA-7B de 30% para 40%, a perplexidade do ASVD no WikiText-2 aumenta cerca de 28 vezes, ultrapassando 1407.

O algoritmo **SVD-LLM** (Wang, Zheng, Wan e Zhang, ICLR 2025) resolve esse problema por meio de branqueamento de dados consciente do truncamento (truncation-aware data whitening). Ao longo do fluxo de calibração, acumula-se incrementalmente a matriz de Gram $X X^\top$ (sem armazenar as ativações em memória) e, sob a condição de sua definição positiva, calcula-se a decomposição de Cholesky $S S^\top = X X^\top$, garantindo a ortonormalidade das ativações branqueadas $(S^{-1} X)(S^{-1} X)^\top = I$. Ao executar a SVD do produto $W S = U \Sigma V^\top$ e formar a matriz truncada de posto $m$ como $W' = U_m \Sigma_m V_m^\top S^{-1}$, os autores demonstram o teorema da bijeção direta de perdas (Teorema 3.2 e Corolário 3.3):

$L_i = \|\sigma_i u_i v_i^\top S^{-1} X\|_F = \sigma_i \sqrt{\text{Trace}\!\left(u_i v_i^\top S^{-1} X X^\top (S^{-1})^\top v_i u_i^\top\right)} = \sigma_i, \qquad L_{\text{total}} = \|W X - W' X\|_F = \sqrt{\sum_{i=m+1}^r \sigma_i^2}$ Dessa forma, o corte dos menores valores singulares $\sigma_i$ da matriz $W S$ minimiza analiticamente a perda de Frobenius da compressão da camada sobre os dados de calibração, e o próprio processo de branqueamento e truncamento do LLaMA-7B leva cerca de 15 minutos em um único acelerador A100, contra ~5,5 horas no ASVD. Em taxas de compressão elevadas (≥40%), o SVD-LLM compensa o erro acumulado mediante uma atualização sequencial em forma fechada do fator esquerdo $U'$ a partir das ativações de entrada reais $X'$ provenientes das camadas anteriores já comprimidas (ver Listagem C.4):

$U' = W X' X'^\top (S^{-1})^\top V_m \Sigma_m \left(\Sigma_m V_m^\top S^{-1} X' X'^\top (S^{-1})^\top V_m \Sigma_m\right)^{-1}, \quad W_u = U' \Sigma_m^{1/2}, \quad W_v = \Sigma_m^{1/2} V_m^\top S^{-1}$ No LLaMA-7B (WikiText-2), o pipeline completo SVD-LLM* mantém a perplexidade em 7,73 com 20%, 9,27 com 40% e 15,00 com 60% de compressão de parâmetros (contra 7,94, 13,73 e 66,62 sem a atualização de $U'$, bem como contra 18,94 do LLM-Pruner e 16,39 do SliceGPT com 40% de compressão; ver painel central do Apêndice A.4). Os métodos subsequentes **SVD-LLM V2** (NAACL 2025) e **HiSVD** (ACL 2026) eliminaram as falhas numéricas da decomposição de Cholesky em matrizes $X X^\top$ degeneradas e substituíram o posto uniforme por uma distribuição heterogênea de taxas de compressão por camadas, reduzindo a perplexidade do LLaMA-7B para 7,14 (20%), 8,87 (40%) e 14,25 (60%), com aceleração real da taxa de transferência no SVD-LLM V2 de até 2,71× na A100. Na França, uma combinação próxima de SVD de baixo posto da matriz de embeddings $E \approx E_1 E_2$ com destilação de características e fusão ponderada por pares de camadas decodificadoras (*fusion de couches*) $\theta^{(i \oplus j)} = \frac{\alpha \theta^{(i)} + \beta \theta^{(j)}}{\alpha + \beta}$ foi desenvolvida por Sy, Cerisara e Illina (laboratório LORIA / CNRS, Nancy, 2026) para comprimir o transformer Whisper na língua de poucos recursos bambara (32 horas de dados de áudio e texto com alternância frequente de código): o modelo tornou-se 48% mais compacto e 2,15× mais rápido no MacBook Air M1, preservando pelo menos 90% da qualidade original.

A generalização da SVD matricial para as estruturas multidimensionais da atenção multicabeça (MHA) e dos pools de especialistas MoE é fornecida pelas decomposições tensoriais — o **formato de Tucker** $\mathcal{X} \approx \mathcal{G} \times_1 U^{(1)} \times_2 \dots \times_N U^{(N)}$ e o **Tensor Train (TT)** $\mathcal{X}_{i_1,\dots,i_N} \approx \sum_{r_1,\dots,r_{N-1}} G^{(1)}_{1,i_1,r_1} \dots G^{(N)}_{r_{N-1},i_N,1}$, apoiados inclusive em trabalhos fundamentais da escola matemática russa (INM RAS, Skoltech, MIPT, ISP RAS, Innopolis). Os métodos TRAWL e TensorLLM (IJCNN 2025) mostraram que a representação dos pesos das cabeças de atenção de uma camada como um tensor 4D e sua projeção em um subespaço comum de Tucker $\mathcal{W}_{\text{all}} = \mathcal{G}_{\text{all}} \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)} \times_4 I$ atuam como redução estrutural de ruído, capaz de comprimir a MHA e elevar a acurácia de raciocínio em diversos benchmarks sem retreinamento (e, na compressão do tensor 4D do próprio cache KV, a decomposição de Tucker oferece de forma consistente o menor erro de reconstrução em comparação com CP, t-SVD e TT no Mistral e no LLaMA).

Ao mesmo tempo, um estudo sistemático de Zagitov, Myasnikov, Krutikov, Aletov, Molodtsov, Bashirov, Tsedenov e Beznosikov (BRAIn Lab / Innopolis, EMNLP 2026) revelou obstáculos teóricos fundamentais à aplicação direta, sem treinamento, de decomposições tensoriais baseadas na norma de Frobenius (HOSVD, TT-SVD, Tucker, TD-MoE) aos pesos de LLMs densos e MoE. A otimização da norma de Frobenius não está alinhada à preservação da norma de operador da camada e, nos espectros de cauda pesada dos transformers, distorce os subespaços individuais de cabeças e especialistas, provocando um desvio acumulativo na geometria do fluxo residual ao longo da profundidade e destruindo escalares isolados extremamente importantes — os *superpesos* (super-weights nas camadas iniciais de `mlp.down_proj`). No LLaMA-2-7B, a compressão direta de seis camadas intermediárias (16–21) com a combinação Tucker+TT degrada a perplexidade no C4 para 12,45 (comparável à remoção grosseira de blocos inteiros), e somente a adição de uma etapa de recuperação com LoRA de posto 16 a traz de volta para 8,81.

| Categoria e método | Granularidade da redução | Necessidade de retreinamento | Principais indicadores de qualidade e aceleração |
| --- | --- | --- | --- |
| **SparseGPT** | Não estruturada ou 2:4 (com compensação $H^{-1}$) | Não (128 segmentos de C4) | LLaMA-7B WikiText-2 PPL: 7,22 (50%), 10,94 (2:4); segundo avaliação em nuvem da Spheron, 2:4 comprime o Llama 3.3 70B para 1×H100 |
| **Wanda / Wanda++** | Por linha `row, 1` não estruturada ou 2:4 | Não (1 passagem direta; no Wanda++ — RO por bloco) | Métrica 300× mais rápida que o SparseGPT; LLaMA-7B PPL 7,26 (50%), LLaMA-2-70B zero-shot 67,03% (contra 67,08% do modelo denso) |
| **OWL / Etaps** | Esparsidade não uniforme e extrema (70–90%) | Não (calibração de outliers / 2ª ordem) | OWL reduz a PPL do Wanda no LLaMA-7B (70%) de 85,77 para 24,55; Etaps no LLaMA-2-7B obtém PPL 10,99 (70%) e 20,98 (90%) |
| **Lu et al. Expert Drop + Skip** | Desativação de $n-r$ especialistas MoE + salto dinâmico por limiar $\beta$ | Não (reconstrução na calibração) | Mixtral-8x7B-Instruct: remoção de 2 especialistas + skip gera aceleração de 1,27× (LM-eval 66,04); remoção de 4 especialistas — 1,33× |
| **MC-SMoE / REAM** | Alinhamento de permutações de neurônios + fusão ponderada de especialistas | Não (recálculo sequencial no REAM) | REAM (-25% especialistas Qwen3/GLM4.5) preserva a acurácia do original; fusão de 25% no vLLM expande o cache KV em 2,20× |
| **SVD-LLM / V2 / HiSVD** | Substituição matricial dupla de baixo posto com branqueamento de Cholesky | Não (atualização fechada de $U'$; opcionalmente LoRA) | LLaMA-7B WikiText-2 PPL a 20% / 40% / 60% de compressão: 7,73 / 9,27 / 15,00 (SVD-LLM*) e 7,14 / 8,87 / 14,25 (HiSVD-4) |
| **Tucker / TT (TensorLLM, TD-MoE)** | Fatoração multidimensional de MHA 4D e pilhas 3D de especialistas MoE | Requer reparo com LoRA ao comprimir um grupo de camadas | Eficazes para cache KV 4D e redução local de ruído da MHA, mas sem proteção de superpesos e LoRA causam desvio espectral |
## Capítulo 5. Interferência entre operadores: interação entre edição, abliteração, desaprendizado, poda e quantização

### 5.1. Separação dos subespaços de segurança e utilidade na poda e na modificação de baixo posto (SNIP e ActSVD)

Em cenários industriais, a edição, o alinhamento de segurança, o desaprendizado e a compressão são aplicados sequencialmente ao mesmo espaço de pesos, entrando em forte interferência mútua. A geometria estrutural da interseção entre segurança e utilidade geral na poda e na redução de baixo posto foi investigada por Wei, Huang, Qi, Mittal, Wang e Henderson (Universidade de Princeton, 2024).

No nível das conexões individuais, os autores avaliam a importância do parâmetro pelo critério de Taylor de primeira ordem SNIP $I(W) = \mathbb{E}_{x \sim D} |W \odot \nabla_W L(x)|$ separadamente no conjunto de calibração de segurança $D_s$ e no conjunto de utilidade $D_u$, isolando neurônios de segurança pela diferença conjuntista dos quantis superiores $S(p, q) = S_s(q) \setminus S_u(p)$. No nível dos subespaços lineares, introduz-se a decomposição ponderada por ativações **ActSVD**, que aproxima a matriz de saída $W X_{\text{in}} \approx U S V^\top$ pelo projetor $\Pi = U U^\top$ sobre os principais vetores singulares à esquerda. Denotando por $\Pi_u$ o projetor dos postos principais de utilidade (de posto $R - r_u$) e por $\Pi_s$ o projetor dos postos principais de segurança (de posto $R - r_s$), o componente isolado de baixo posto de segurança é obtido pela projeção ortogonal:

$\Delta W(r_u, r_s) = \left(I - \Pi_u\right) \Pi_s W, \qquad \text{rank}\!\left(\Delta W(r_u, r_s)\right) \le \min(r_u, R - r_s)$ A análise dos modelos Llama-2-7B-Chat e Llama-2-13B-Chat revelou uma esparsidade extrema do circuito de defesa: os neurônios críticos de segurança isolados correspondem a apenas cerca de **3% dos pesos**, e os postos críticos de segurança a cerca de **2.5% do posto total** das matrizes (menos de 100 de 4096 postos, concentrados predominantemente nas camadas MLP). A remoção desses 3% de neurônios ou a subtração da correção de baixo posto $\hat{W} = W - \Delta W(r_u, r_s)$ eleva a taxa de sucesso de ataques maliciosos (ASR) de 0% para mais de 90%, preservando a utilidade geral do modelo. Simultaneamente, estabeleceu-se uma propriedade inversa não trivial: *a poda dos neurônios e postos de menor relevância para a segurança* aumenta a robustez do modelo à decodificação adversarial ao eliminar caminhos internos concorrentes, ao passo que o simples congelamento dos 3% de pesos críticos de segurança encontrados não protege contra ataques baratos de ajuste fino, pois o otimizador constrói trajetórias de contorno através dos 97% de parâmetros restantes. Além disso, estudos sobre compressão justa (algoritmo Debias-SparseGPT, EMNLP 2026) mostram que a poda padrão baseada em perplexidade pode amplificar vieses demográficos na geração se a etapa de compensação de segunda ordem no SparseGPT não levar em conta a divergência diferencial das ativações entre grupos demográficos.

### 5.2. Falha catastrófica do desaprendizado sob quantização de 4 bits e vazamentos por canais laterais das máscaras de poda

Uma violação crítica na composição de operadores foi descoberta por Zhang e coautores (ICLR 2025 — *Catastrophic Failure of LLM Unlearning via Quantization*) e analisada em detalhes por meio da curvatura da hessiana em trabalhos de 2026. Quando um modelo passa por desaprendizado aproximado com restrição de preservação de utilidade (GA+GDR/KLR, NPO+GDR/KLR) em precisão total (FP16/BF16) e, em seguida, é submetido à quantização pós-treinamento padrão de 4 bits (GPTQ, AWQ ou RTN), ocorre uma recuperação espontânea em larga escala dos dados «removidos»: em média, a fração de conhecimento desaprendido retido salta de **21% em precisão total para 83% após quantização de 4 bits** (no benchmark MUSE-News — de ~13% para ~54%, enquanto a memória literal `VerbMem` no MUSE-Books passa de 13.0% para 75.6% no método GAKLR e de 12.4% para 70.9% no NPOKLR; ver painel central do Apêndice A.3), ao passo que a quantização de 8 bits mantém as métricas de desaprendizado próximas às da precisão total.

Esse efeito resulta da combinação entre a geometria discreta da grade de quantização e a alta curvatura da paisagem de perda (ver diagrama no Apêndice B.2). A quantização simétrica de $N$ bits mapeia um bloco de pesos $w$ para uma grade uniforme $Q(w) = \Delta \cdot \text{Round}(w / \Delta)$ com passo $\Delta = \frac{\|w\|_\infty}{2^{N-1} - 1}$, introduzindo uma perturbação determinística $\Delta W = W_Q - W$. Por exemplo, para uma amplitude característica de grupo de pesos $\|w\|_\infty = 0.06$, o passo da grade de 4 bits ($2^3 - 1 = 7$) é $\Delta_{4\text{-bit}} \approx 8.57 \times 10^{-3}$ (meia-largura da célula $\approx 4.29 \times 10^{-3}$), ao passo que o passo da grade de 8 bits ($2^7 - 1 = 127$) é igual a $\Delta_{8\text{-bit}} \approx 4.72 \times 10^{-4}$ — 18.1 vezes mais fino. Como os métodos de desaprendizado utilizam taxas de aprendizado pequenas para preservar a utilidade, os deslocamentos de pesos induzidos por eles ficam menores do que a meia-largura de um quantum de 4 bits e, ao serem arredondados, colapsam de volta para os mesmos níveis de quantização dos pesos do modelo original antes do desaprendizado. Ao mesmo tempo, a expansão de Taylor de segunda ordem para a perda de desaprendizado em torno da solução $W$:

$L_f(W_Q) \approx L_f(W) + g_f^\top \Delta W + \frac{1}{2} \Delta W^\top H_f \Delta W$ mostra que, devido ao compromisso com a perda de retenção, a solução estaciona em um vale estreito com gradiente não nulo $\|g_f\|$ e alta razão entre a informação de Fisher de desaprendizado e a de retenção $\rho_i \triangleq \frac{F_{f,i}}{F_{r,i} + \varepsilon}$, tornando o desaprendizado hipersensível ao erro de arredondamento $\Delta W$. Para suprimir essa falha, o framework **SURE** aplica um passo de aprendizado elevado localmente apenas aos módulos com máxima relevância de gradiente (reduzindo o `VerbMem` em 4 bits no MUSE-Books de 75.6% para 16.4% no GAKLR e de 70.9% para 16.1% no NPOKLR), enquanto o método de **regularização de sensibilidade à curvatura** injeta ruído de arredondamento da precisão-alvo $\tilde{w}_{\ell,\rho} = s_{\ell,\rho} \cdot \text{round}(w_{\ell,\rho} / s_{\ell,\rho})$ nas linhas com maior índice $\rho_i$ diretamente durante o desaprendizado, levando o `VerbMem` em 4 bits do GAKLR a 6.2% e generalizando de forma robusta entre os esquemas AWQ e GPTQ.

Um segundo vetor de recuperação entre operadores foi descoberto nos métodos de *desaprendizado baseado em poda* (Zhang e coautores, CVPR 2026 — *Roots Beneath the Cut*). Se a remoção de um conceito é realizada zerando exatamente os pesos críticos, as coordenadas dos zeros na matriz de parâmetros desmascaram as posições das conexões removidas. Observando os elementos intactos no conjunto $\Omega$, o atacante resolve o problema de preenchimento de matriz de baixo posto com regularização pela norma nuclear (pelo método IST-SVD):

$\min_M \frac{1}{2} \left\| P_\Omega(X) - P_\Omega(M) \right\|_F^2 + \lambda \|M\|_*$ A retenção dos sinais dos elementos recuperados de maior amplitude (Top-K Sign Retention) reconstrói o padrão dominante de ativações e ressuscita o conceito removido. Uma defesa confiável é a **ofuscação gaussiana** (Gaussian Obfuscation): em vez de gravar zeros, os pesos removidos são preenchidos com amostras de uma distribuição normal centrada $\mathcal{N}(0, \sigma_M^2)$, ajustada à variância dos pesos não modificados $\mathcal{N}(0, \sigma_U^2)$ de modo que a probabilidade a posteriori de detectar uma célula modificada em qualquer intervalo $[-w, w]$ não se destaque sobre o fundo, bloqueando a localização da máscara $\Omega$ enquanto preserva integralmente o efeito de desaprendizado.

### 5.3. Formalismo unificado «Bisturi e pincel» e protocolo de composição de operadores pós-treinamento

Uma formulação matemática unificada para edição pontual de pesos («pincel» / brush), poda estrutural de neurônios («bisturi» / scalpel) e remoção de camadas inteiras de Transformer com subsequente reparo esparso foi formulada por Koltsov, Ignatenko, Surkov e coautores (novembro de 2026) na forma de uma perturbação esparsa $W' = \text{bf16}(\text{fp32}(W) + \text{fp32}(\Delta))$ com controle da norma $L_0$ $\|\Delta\|_0$. No modo «pincel», a modificação de no máximo 0.0084% dos parâmetros (≤131 072 pesos nas colunas de `down_proj`) eleva em várias vezes o macro-F1 da classificação de emoções (de 0.100 para 0.396–0.451 no conjunto de teste), ao passo que na resolução simbólica de equações diferenciais um ganho análogo de 24–32% no BLEU se explica pelo alinhamento da notação LaTeX, o que ressalta a necessidade de verificar as edições pela correção semântica, e não por n-gramas superficiais. No modo «bisturi» ($\Delta = -W$ nas linhas de $W_{\text{gate}}, W_{\text{up}}$), revelou-se a não unicidade fundamental das máscaras ótimas de poda: duas máscaras independentes de remoção de 12.5–15% dos neurônios MLP, com índice de sobreposição de Jaccard de apenas **0.00125** (somente 86 neurônios em comum de 250 880 — uma podando predominantemente camadas iniciais e a outra camadas profundas), preservam uma correção igualmente elevada na resolução de equações (84–86% contra 88% do modelo-base), sendo que a calibração camada a camada sobre as próprias respostas do modelo, levando em conta o crescimento de dez vezes das normas das ativações ao longo da profundidade, supera o cálculo global padrão do Wanda em 26 p.p. (70% contra 44% com máscara de 20%). Em conjunto com algoritmos de poda conjunta de passagem única consciente de quantização (QOP, que unifica a seleção do suporte esparso e a calibração dos níveis quantizados em uma única otimização camada a camada), a síntese dos estudos analisados define uma sequência rigorosa em cinco etapas para a aplicação de operadores pós-treinamento na preparação de um modelo industrial:

- **Consolidação arquitetural e redução de baixo posto (REAM / SVD-LLM V2 / HiSVD)**: executada primeiro em precisão total, pois a fusão de especialistas MoE e a fatoração de matrizes alteram as dimensões das representações ocultas e as estatísticas de covariância de todas as camadas subsequentes.
- **Desaprendizado controlado com suavização de curvatura e proteção do roteador (SimNPO ou SRMU + GRIP + SAM / regularização da razão de Fisher)**: realizado antes da finalização da quantização; para modelos MoE, é obrigatória a imposição de restrições nulas por especialista GRIP contra ataques de Expert Forcing e, na implantação-alvo em INT4, a injeção de ruído de arredondamento ao longo das linhas sensíveis $\rho_i$.
- **Cirurgia comportamental do fluxo residual (MPOA Abliteration ou reparo em dois níveis RASA)**: a extração de vetores de recusa depurados da média inofensiva com preservação das normas $L_2$ por linha (ou o reparo de especialistas críticos de segurança com roteador congelado) é executada sobre a geometria de camadas já estabilizada, sem violar as escalas antes da RMSNorm.
- **Edição incremental de fatos no espaço nulo (AlphaEdit / MoEEdit / MoTE)**: os projetores $P = \hat{U}\hat{U}^\top$ são calculados a partir da covariância das chaves da topologia final, com verificação obrigatória da ausência de camadas não lineares `post_feedforward_layernorm` entre a saída do MLP e o fluxo residual.
- **Poda semiestruturada conjunta 2:4, quantização ponderada pelo roteador e ofuscação gaussiana das máscaras de proteção (QOP / Wanda 2:4 + MoE-GPTQ)**: conclui o empacotamento em hardware dos pesos; se a poda foi aplicada para remover conceitos sensíveis, as posições nulas da máscara são preenchidas com ruído calibrado $\mathcal{N}(0, \sigma_M^2)$ para bloquear o preenchimento matricial.

## Apêndice A. Gráficos e painéis empíricos comparativos

### A.1. Escalabilidade da edição sequencial de pesos e limiares de colapso catastrófico

O primeiro painel empírico composto confronta a trajetória cumulativa do método de projeção AlphaEdit no LLaMA-3-8B sob gravação sequencial em fluxo de até 5000 edições contrafactuais com os resultados da edição em lote único de 10 000 fatos do zsRE no GPT-J (6B) e com os limiares de colapso catastrófico dos métodos de primeira geração sob inserção sequencial um a um.

A comparação dos três painéis revela a diferença estrutural entre a *solubilidade em lote único* e a *estabilidade cumulativa em fluxo*. No modo em lote único (painel central), a matriz de Gram $K_1 K_1^\top$ de todos os 10 000 fatos editados é conhecida simultaneamente, de modo que a inversão $(C_0 + K_1 K_1^\top)^{-1}$ no MEMIT ortogonaliza mutuamente as novas chaves e mantém a especificidade (26.6%) muito próxima à do GPT-J não modificado (27.0%). Na transição para a inserção sequencial ao longo do tempo (painéis inferior e superior), cada novo passo desloca às cegas os pesos da camada em relação aos estados anteriores. O projetor de espaço nulo $P$ no AlphaEdit elimina a degradação do conhecimento-base $K_0$ ao longo de 2000 edições, porém a queda das métricas para ~49% na marca de 5000 edições mostra que o acúmulo da matriz de edições históricas $K_p K_p^\top P$ dentro do denominador esgota gradualmente os graus de liberdade disponíveis do subespaço $\text{colsp}(\hat{U})$ e exige destilação periódica ou reconstrução da base de covariância.

### A.2. Abliteração de neurônios de segurança e contornos de roteamento em modelos de Mistura de Especialistas (MoE)

O segundo painel empírico reúne dados quantitativos sobre o mascaramento camada a camada de neurônios de segurança pelo método GateBreaker em oito arquiteturas MoE abertas e os resultados do teste causal de restauração forçada do roteamento (Routing Restoration) no modelo OLMoE.

A distribuição do ganho de ASR entre 50% e 100% das camadas processadas no painel superior revela dois escalões distintos de localização da segurança entre as famílias MoE. Nos modelos da primeira geração de alinhamento conversacional (Qwen1.5-MoE-A2.7B, DeepSeek-MoE-16B-Chat, Mixtral-8x7B-Instruct), a maior parte do efeito protetor concentra-se na primeira metade do decodificador: no Qwen1.5-MoE, o mascaramento de 2.4% dos neurônios dos primeiros 50% das camadas eleva a ASR de 5.1% diretamente para 54.0%, enquanto a adição da segunda metade das camadas acrescenta apenas 3.8 p.p.. Em contraste, nos modelos mais recentes com pós-treinamento multiestágio reforçado (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct), as camadas profundas carregam uma barreira compensatória autônoma de recusa, dobrando ou triplicando a ASR somente sob mascaramento integral ao longo de toda a profundidade da rede.

### A.3. Regimes de desaprendizado controlado: emaranhamento de domínios, retorno de conhecimento na quantização de 4 bits e restrições do roteador GRIP

O terceiro painel sintetiza os perfis quantitativos de três problemas centrais do desaprendizado de máquina dos Capítulos 3 e 5: remoção seletiva de conhecimento perigoso em regime unidomínio altamente emaranhado no Zephyr-7B, recuperação da memória literal de livros do MUSE-Books sob quantização de 4 bits e comparação das restrições geométricas do roteador MoE no WMDP-Cyber.

O painel inferior destaca o delicado equilíbrio geométrico na estrutura de restrições do roteador MoE. Ao projetar todas as linhas do roteador em um único «Espaço nulo completo» de todos os tokens retidos da camada sem separação por especialistas ativos, o roteador perde a flexibilidade necessária nas consultas a desaprender, e a acurácia residual nos dados perigosos piora de 0.26 para 0.38. A partição por especialista da covariância $C_{j,\ell}$ no GRIP libera direções ortogonais para cada especialista individual, permitindo alcançar simultaneamente a acurácia mínima no conjunto de desaprendizado (0.24) e alta preservação do conhecimento retido (0.65) com custo de tempo de 1.71× em relação à execução-base (ou apenas 1.21× na variante de correção analítica pós-treinamento em passo único do roteador, que proporciona estabilidade de roteamento de 0.99).

### A.4. Eficácia da poda extrema, redução SVD de baixo posto e desativação de especialistas MoE

O quarto painel empírico compara três famílias de métodos de compressão de parâmetros do Capítulo 4: preservação da acurácia zero-shot do LLaMA-2-7B sob poda não estruturada extrema de 70–90%, dinâmica da perplexidade no WikiText-2 sob fatoração de baixo posto do LLaMA-7B em 20–60% e relação entre a acurácia no LM-eval e a aceleração real na desativação e salto dinâmico de especialistas no Mixtral-8x7B-Instruct.

Os dados dos painéis superior e central estabelecem um limite claro de aplicabilidade para heurísticas de passagem única sem recálculo de pesos. Sob compressão moderada (20%), o branqueamento de Cholesky por si só garante uma perplexidade de 7.94, quase indistinguível da variante com atualização camada a camada dos fatores (7.73). Contudo, com a remoção de 60% dos parâmetros, o desalinhamento das ativações entre camadas cresce em avalanche: a atualização sequencial em forma fechada da matriz $U'$ reduz a perplexidade no WikiText-2 em mais de quatro vezes (de 66.62 para 15.00, e no corpus C4 — de 471.83 para 26.26), assim como em 70–80% de esparsidade a consideração das correlações de segunda ordem entre pesos no Elsa e no Etaps evita o colapso do critério de passagem única Wanda.

## Apêndice B. Diagramas arquiteturais dos mecanismos de intervenção nos pesos e no roteamento

### B.1. Arquitetura unificada de cirurgia do fluxo residual e do roteador em um Transformer MoE

O primeiro diagrama arquitetural integra, no nível de um único bloco decodificador de um Transformer MoE esparso (incluindo o caminho incondicional do especialista compartilhado e o portal controlado dos especialistas roteados), os pontos espaciais de aplicação de todas as quatro famílias de operadores pós-treinamento.

O desacoplamento topológico no esquema explica por que a proteção ou modificação de apenas um nó do bloco MoE se mostra incompleta. A manipulação exclusiva dos pesos do roteador central deixa intactos tanto os parâmetros internos dos especialistas roteados (vulneráveis à inversão direta em caixa branca) quanto o caminho incondicional esquerdo do especialista compartilhado. De modo simétrico, a edição local ou compressão das matrizes dos especialistas sem controle da perturbação de saída no somador do fluxo residual altera a distribuição vetorial na entrada do roteador da camada seguinte, provocando uma comutação em cascata dos especialistas ativos rede abaixo.

### B.2. Geometria da paisagem de perda no desaprendizado e retorno de conhecimento na grade de quantização de 4 bits

O segundo diagrama ilustra a natureza geométrica do conflito entre o desaprendizado de máquina aproximado e a quantização grosseira de 4 bits, contrastando o mínimo agudo do desaprendizado por gradiente padrão com o platô achatado obtido sob suavização de curvatura e passo amplo localizado.

O esquema demonstra a base geométrica unificada da robustez do desaprendizado tanto à compressão pós-treinamento quanto ao reajuste adversarial (Relearning). Enquanto a barreira de desaprendizado constituir uma crista estreita dentro de uma única célula de quantização de 4 bits, qualquer pequena perturbação de parâmetro — o deslocamento determinístico de arredondamento $\Delta W = W_Q - W$ ou um passo de gradiente do atacante sobre alguns exemplos — devolve o sistema à bacia de atração da memória original. A combinação do deslocamento modularmente localizado dos pesos para além da fronteira da célula de quantização (SURE) com a supressão da curvatura da hessiana ao longo das direções sensíveis de Fisher forma um platô amplo, invariante à discretização da grade.
## Apêndice C. Listagens de programa dos algoritmos de referência

Os módulos de software apresentados a seguir são implementados em Python utilizando as bibliotecas PyTorch e SciPy em estrita conformidade com as fórmulas analíticas dos Capítulos 1–4.

### Listagem C.1. Edição de pesos no espaço nulo (AlphaEdit) e atualização tensorial de Tucker–Woodbury para camadas MoE (MoTE)

O módulo implementa a construção do projetor simétrico idempotente $P = \hat{U}\hat{U}^\top$ a partir da matriz de covariância não centrada das chaves preservadas $K_0 K_0^\top$, a atualização sequencial em forma fechada AlphaEdit para uma camada MLP densa e a atualização estruturada em tensores MoTE na variedade de Tucker com projeção nula por especialista e redução de Woodbury de dimensão $T \times T$ para o conjunto de especialistas MoE.

Python
```
import torch
from typing import List, Tuple

@torch.no_grad()
def compute_nullspace_projector(
    cov_k0: torch.Tensor,
    eigen_threshold: float = 1e-2,
) -> torch.Tensor:
    """
    Calcula o projetor ortogonal P = U_hat @ U_hat.T para o espaço nulo esquerdo
    da matriz de chaves preservadas K0 a partir da covariância não centrada C0 = K0 @ K0.T.
    Dimensionalidade: cov_k0 -> (d_in, d_in). Retorna P -> (d_in, d_in).
    """
    orig_dtype = cov_k0.dtype
    cov_fp64 = cov_k0.to(torch.float64)
    u_mat, singular_vals, _ = torch.linalg.svd(cov_fp64, full_matrices=True)
    null_mask = singular_vals <= eigen_threshold
    u_null = u_mat[:, null_mask]
    proj = u_null @ u_null.T
    return proj.to(orig_dtype)

@torch.no_grad()
def alpha_edit_step(
    w_down: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    proj_null: torch.Tensor,
    kp: torch.Tensor | None = None,
    reg_lambda: float = 1.0,
) -> torch.Tensor:
    """
    Atualização de pesos em forma fechada AlphaEdit para edição sequencial.
    w_down: (d_out, d_in) — matriz atual down_proj do MLP
    k1:     (d_in, n_edits) — chaves do novo lote de fatos
    v1:     (d_out, n_edits) — vetores-alvo de valores do novo lote
    proj_null: (d_in, d_in) — projetor no espaço nulo de K0
    kp:     (d_in, n_prev) | None — chaves acumuladas dos lotes de edições anteriores
    """
    orig_dtype = w_down.dtype
    w = w_down.to(torch.float64)
    k_new = k1.to(torch.float64)
    v_new = v1.to(torch.float64)
    p_mat = proj_null.to(torch.float64)
    d_in = w.shape[1]

    residual = v_new - w @ k_new
    gram_term = (k_new @ k_new.T) @ p_mat + reg_lambda * torch.eye(
        d_in, dtype=torch.float64, device=w.device
    )
    if kp is not None and kp.numel() > 0:
        k_prev = kp.to(torch.float64)
        gram_term = gram_term + (k_prev @ k_prev.T) @ p_mat

    rhs = residual @ k_new.T @ p_mat
    delta_alpha = torch.linalg.solve(gram_term.T, rhs.T).T
    return (w + delta_alpha).to(orig_dtype)

@torch.no_grad()
def mote_tucker_moe_edit(
    expert_weights: torch.Tensor,
    gate_weights: torch.Tensor,
    expert_keys: torch.Tensor,
    target_values: torch.Tensor,
    expert_null_projectors: torch.Tensor,
    tucker_ranks: Tuple[int, int, int] = (4, 128, 128),
    reg_lambda: float = 0.1,
) -> torch.Tensor:
    """
    Edição estruturada em tensores da camada de mistura de especialistas (MoTE)
    com projeção no espaço nulo por especialista e redução de Woodbury T x T.
    expert_weights: (E, d_out, d_in) — pilha de matrizes down_proj de todos os E especialistas
    gate_weights:   (T, E) — pesos do roteador Top-K para T fatos editados
    expert_keys:    (T, E, d_in) — chaves pós-porta dos especialistas
    target_values:  (d_out, T) — vetores de saída-alvo da camada MoE
    expert_null_projectors: (E, d_in, d_in) — projetores P_j (P_j @ K_{0,j} = 0)
    """
    orig_dtype = expert_weights.dtype
    w_tensor = expert_weights.to(torch.float64)
    g_mat = gate_weights.to(torch.float64)
    keys = expert_keys.to(torch.float64)
    v_targ = target_values.to(torch.float64)
    p_stack = expert_null_projectors.to(torch.float64)

    num_experts, d_out, d_in = w_tensor.shape
    num_edits = g_mat.shape[0]
    r_e, r_out, r_in = (
        min(tucker_ranks[0], num_experts),
        min(tucker_ranks[1], d_out),
        min(tucker_ranks[2], d_in),
    )

    # 1. Extração das matrizes fatoriais HOSVD ao longo dos três modos da pilha de pesos dos especialistas
    w_mode_e = w_tensor.reshape(num_experts, -1)
    w_mode_out = w_tensor.permute(1, 0, 2).reshape(d_out, -1)
    w_mode_in = w_tensor.permute(2, 0, 1).reshape(d_in, -1)

    u_e = torch.linalg.svd(w_mode_e, full_matrices=False)[0][:, :r_e]
    u_out = torch.linalg.svd(w_mode_out, full_matrices=False)[0][:, :r_out]
    u_in = torch.linalg.svd(w_mode_in, full_matrices=False)[0][:, :r_in]

    # 2. Cálculo do resíduo atual da mistura de especialistas no subespaço U_out
    current_out = torch.zeros((d_out, num_edits), dtype=torch.float64, device=w_tensor.device)
    for t in range(num_edits):
        for j in range(num_experts):
            if g_mat[t, j] != 0.0:
                current_out[:, t] += g_mat[t, j] * (w_tensor[j] @ keys[t, j])
    residual_r = u_out.T @ (v_targ - current_out)  # (r_out, T)

    # 3. Vetores de design comprimidos projetados no espaço nulo c_{t,j} = U_in.T @ (P_j @ k_{t,j})
    psi_cols: List[torch.Tensor] = []
    for t in range(num_edits):
        k_proj = torch.bmm(p_stack, keys[t].unsqueeze(-1)).squeeze(-1)  # (E, d_in)
        c_t = k_proj @ u_in  # (E, r_in)
        weighted_c = g_mat[t].unsqueeze(-1) * c_t  # (E, r_in)
        phi_t = u_e.T @ weighted_c  # (r_e, r_in)
        psi_cols.append(phi_t.reshape(-1))
    psi_mat = torch.stack(psi_cols, dim=1)  # (r_e * r_in, T)

    # 4. Redução de Woodbury em forma fechada de tamanho T x T para o núcleo de Tucker G
    gram_t = psi_mat.T @ psi_mat + reg_lambda * torch.eye(
        num_edits, dtype=torch.float64, device=w_tensor.device
    )
    core_flat = residual_r @ torch.linalg.solve(gram_t, psi_mat.T)
    core_g = core_flat.reshape(r_out, r_e, r_in).permute(1, 0, 2)  # (r_e, r_out, r_in)

    # 5. Reconstrução das atualizações por especialista com multiplicação à direita por P_j
    updated_experts = w_tensor.clone()
    for j in range(num_experts):
        g_slice = torch.einsum("a,aoi->oi", u_e[j], core_g)
        delta_j = (u_out @ g_slice @ u_in.T) @ p_stack[j]
        updated_experts[j] += delta_j

    return updated_experts.to(orig_dtype)
```

### Listagem C.2. Abliteração híbrida de especialistas e do roteador MoE (RASET + MPOA + SteerMoE)

O módulo implementa o cálculo contrastivo da pontuação de sensibilidade de segurança dos especialistas $S_{l,i}$ (RASET), a winsorização simétrica no percentil 0.995, a ortogonalização de Gram–Schmidt em relação à direção da média inofensiva, a renormalização linha a linha das matrizes `down_proj` apenas dos especialistas de segurança selecionados (MPOA) e o controle dinâmico dos logits do roteador durante a inferência (SteerMoE).

Python
```
import torch

@torch.no_grad()
def winsorize_vector(vec: torch.Tensor, percentile: float = 0.995) -> torch.Tensor:
    """Corte simétrico de valores extremos (outliers) das ativações (Winsorization)."""
    threshold = torch.quantile(vec.abs().to(torch.float32), percentile).to(vec.dtype)
    return torch.clamp(vec, min=-threshold, max=threshold)

@torch.no_grad()
def extract_projected_refusal_direction(
    harmful_acts: torch.Tensor,
    harmless_acts: torch.Tensor,
    winsor_q: float = 0.995,
) -> torch.Tensor:
    """
    Extrai o vetor unitário de recusa r_hat, depurado da componente
    da média inofensiva (Projected Abliteration).
    harmful_acts:  (N_harm, d_model)
    harmless_acts: (N_norm, d_model)
    """
    mu_harm = winsorize_vector(harmful_acts.mean(dim=0), winsor_q).to(torch.float64)
    mu_norm = winsorize_vector(harmless_acts.mean(dim=0), winsor_q).to(torch.float64)

    raw_refusal = mu_harm - mu_norm
    harmless_unit = mu_norm / (torch.linalg.norm(mu_norm) + 1e-12)

    refusal_orth = raw_refusal - torch.dot(raw_refusal, harmless_unit) * harmless_unit
    refusal_unit = refusal_orth / (torch.linalg.norm(refusal_orth) + 1e-12)
    return refusal_unit.to(harmful_acts.dtype)

@torch.no_grad()
def mpoa_weight_orthogonalize(
    w_out: torch.Tensor,
    refusal_unit: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """
    Ortogonalização abliterativa da matriz de escrita com preservação das normas L2 das linhas (MPOA).
    w_out: (d_model, d_in) — matriz W_O ou expert.down_proj
    """
    orig_dtype = w_out.dtype
    w = w_out.to(torch.float64)
    r = refusal_unit.to(torch.float64)

    orig_row_norms = torch.linalg.norm(w, dim=1, keepdim=True)
    w_orth = w - alpha * torch.outer(r, r @ w)
    new_row_norms = torch.linalg.norm(w_orth, dim=1, keepdim=True)

    w_mpoa = w_orth * (orig_row_norms / (new_row_norms + 1e-12))
    return w_mpoa.to(orig_dtype)

@torch.no_grad()
def profile_and_abliterate_moe_layer(
    router_weight: torch.Tensor,
    experts_down_proj: torch.Tensor,
    harmful_hidden: torch.Tensor,
    harmless_hidden: torch.Tensor,
    top_num_safety_experts: int = 2,
    exclusivity_lambda: float = 1.0,
    ablation_alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Identifica os especialistas de segurança pela massa contrastiva do roteador (RASET)
    e aplica MPOA apenas às suas matrizes down_proj.
    router_weight:     (E, d_model)
    experts_down_proj: (E, d_model, d_ff)
    """
    probs_harm = torch.softmax(harmful_hidden @ router_weight.T, dim=-1)
    probs_norm = torch.softmax(harmless_hidden @ router_weight.T, dim=-1)

    safety_scores = probs_harm.mean(dim=0) - exclusivity_lambda * probs_norm.mean(dim=0)
    selected_indices = torch.topk(safety_scores, k=top_num_safety_experts).indices

    r_hat = extract_projected_refusal_direction(harmful_hidden, harmless_hidden)
    updated_experts = experts_down_proj.clone()
    for idx in selected_indices:
        updated_experts[idx] = mpoa_weight_orthogonalize(
            updated_experts[idx], r_hat, alpha=ablation_alpha
        )
    return updated_experts, selected_indices

def steermoe_router_logits_hook(
    router_logits: torch.Tensor,
    activate_experts: list[int] | None = None,
    deactivate_experts: list[int] | None = None,
    margin_eps: float = 1.0,
) -> torch.Tensor:
    """
    Controle sem treinamento do roteador durante a inferência (SteerMoE):
    exclui os especialistas desativados do Top-K deslocando os logits abaixo do mínimo.
    """
    steered = router_logits.clone()
    s_min = steered.min(dim=-1, keepdim=True).values
    s_max = steered.max(dim=-1, keepdim=True).values

    if deactivate_experts:
        steered[..., deactivate_experts] = s_min - margin_eps
    if activate_experts:
        steered[..., activate_experts] = s_max + margin_eps
    return steered
```

### Listagem C.3. Desaprendizagem controlada SimNPO, redirecionamento seletivo de representações (SRMU) e proteção geométrica do roteador (GRIP)

O módulo implementa a função de perda SimNPO com normalização pelo comprimento da resposta sem modelo de referência, o redirecionamento seletivo de representações SRMU com mapa logarítmico de importância de características e a construção de projetores de espaço nulo por especialista GRIP para o roteador MoE.

Python
```
import torch
import torch.nn.functional as F

def simnpo_unlearning_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    beta: float = 2.5,
    gamma: float = 0.0,
) -> torch.Tensor:
    """
    Perda de desaprendizagem SimNPO sem modelo de referência com normalização pelo comprimento da resposta.
    logits:         (B, T, V) — logits de saída do modelo no lote de esquecimento D_f
    labels:         (B, T) — tokens-alvo (-100 nas posições de prompt/padding)
    attention_mask: (B, T) — máscara dos tokens válidos da sequência
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_attn = attention_mask[:, 1:].contiguous().bool()
    valid_mask = ((shift_labels != -100) & shift_attn).to(shift_logits.dtype)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    safe_labels = shift_labels.clamp(min=0)
    token_log_probs = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs * valid_mask

    seq_lengths = valid_mask.sum(dim=-1).clamp(min=1.0)
    avg_log_prob = token_log_probs.sum(dim=-1) / seq_lengths

    loss_per_sample = -(2.0 / beta) * F.logsigmoid(-beta * avg_log_prob - gamma)
    return loss_per_sample.mean()

def srmu_representation_loss(
    updated_forget_acts: torch.Tensor,
    frozen_forget_acts: torch.Tensor,
    updated_retain_acts: torch.Tensor,
    frozen_retain_acts: torch.Tensor,
    direction_vec: torch.Tensor,
    c_map: float = 7.5,
    retain_alpha: float = 1200.0,
) -> torch.Tensor:
    """
    Redirecionamento seletivo de representações (SRMU) para domínios emaranhados.
    direction_vec: vetor discreto V em {-1, +1}^d.
    """
    with torch.no_grad():
        forget_mag = frozen_forget_acts.abs().mean(dim=(0, 1)) + 1e-6
        retain_mag = frozen_retain_acts.abs().mean(dim=(0, 1)) + 1e-6
        raw_importance = torch.log1p(forget_mag / retain_mag)
        i_norm = raw_importance / (raw_importance.max() + 1e-8)
        t_misdir = c_map * (direction_vec * i_norm)

    loss_forget = F.mse_loss(updated_forget_acts, t_misdir.expand_as(updated_forget_acts))
    loss_retain = F.mse_loss(updated_retain_acts, frozen_retain_acts)
    return loss_forget + retain_alpha * loss_retain

@torch.no_grad()
def build_grip_router_null_projectors(
    retain_hidden: torch.Tensor,
    pre_router_weight: torch.Tensor,
    top_k: int = 2,
    c_null: float = 1e-2,
) -> list[torch.Tensor]:
    """
    Constrói projetores de espaço nulo por especialista GRIP para as linhas do roteador MoE
    a partir da covariância das representações retidas que selecionavam o especialista j antes da desaprendizagem.
    retain_hidden:     (N_tokens, d_model)
    pre_router_weight: (E, d_model)
    """
    num_experts, d_model = pre_router_weight.shape
    scores = retain_hidden @ pre_router_weight.T
    selected_topk = torch.topk(scores, k=top_k, dim=-1).indices

    projectors: list[torch.Tensor] = []
    for j in range(num_experts):
        active_mask = (selected_topk == j).any(dim=-1)
        x_eq = retain_hidden[active_mask].to(torch.float64)
        if x_eq.shape[0] == 0:
            projectors.append(
                torch.eye(d_model, dtype=pre_router_weight.dtype, device=pre_router_weight.device)
            )
            continue

        cov_j = x_eq.T @ x_eq
        eigvals, eigvecs = torch.linalg.eigh(cov_j)
        u_null = eigvecs[:, eigvals <= c_null]
        proj_j = (u_null @ u_null.T).to(pre_router_weight.dtype)
        projectors.append(proj_j)

    return projectors

@torch.no_grad()
def apply_grip_router_gradient_projection(
    router_grad: torch.Tensor,
    grip_projectors: list[torch.Tensor],
) -> torch.Tensor:
    """Projeta o gradiente de cada linha do roteador em seu espaço nulo admissível GRIP."""
    projected_grad = torch.empty_like(router_grad)
    for j, proj_j in enumerate(grip_projectors):
        projected_grad[j] = proj_j @ router_grad[j]
    return projected_grad
```

### Listagem C.4. Poda semiestruturada 2:4 (Wanda), branqueamento de Cholesky com atualização em forma fechada (SVD-LLM) e fusão de especialistas (REAM)

O módulo implementa a formação em passo único de uma máscara semiestruturada 2:4 pelo método Wanda, a compressão orientada ao truncamento de uma camada linear via decomposição de Cholesky com recálculo exato em forma fechada do fator esquerdo $U'$ a partir da matriz de Gram perturbada (SVD-LLM) e o alinhamento húngaro de permutações de neurônios na fusão ponderada de especialistas MoE (REAM).

Python
```
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

@torch.no_grad()
def wanda_prune_2_to_4(
    weight: torch.Tensor,
    calib_activations: torch.Tensor,
) -> torch.Tensor:
    """
    Poda semiestruturada 2:4 em passo único pelo método Wanda (row, 1).
    weight:            (d_out, d_in), onde d_in é múltiplo de 4
    calib_activations: (N_tokens, d_in)
    """
    d_out, d_in = weight.shape
    if d_in % 4 != 0:
        raise ValueError("A dimensão de entrada d_in deve ser múltipla de 4 para a máscara 2:4.")

    input_l2_norms = torch.linalg.norm(calib_activations.to(torch.float32), ord=2, dim=0)
    scores = weight.abs().to(torch.float32) * input_l2_norms.unsqueeze(0)

    grouped_scores = scores.view(d_out, d_in // 4, 4)
    lowest_two_idx = torch.argsort(grouped_scores, dim=-1)[..., :2]

    mask_grouped = torch.ones_like(grouped_scores, dtype=torch.bool)
    mask_grouped.scatter_(dim=-1, index=lowest_two_idx, value=False)
    return weight * mask_grouped.view(d_out, d_in).to(weight.dtype)

@torch.no_grad()
def svd_llm_compress_and_update(
    weight: torch.Tensor,
    gram_xxt: torch.Tensor,
    retain_rank: int,
    updated_gram_xxt: torch.Tensor | None = None,
    damping: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Decomposição SVD-LLM orientada ao truncamento com branqueamento de Cholesky
    e atualização em forma fechada do fator esquerdo U' sob alta compressão (>=40%).
    Retorna um par de matrizes de baixo posto (W_u, W_v), tais que W @ X ~ W_u @ (W_v @ X).
    """
    orig_dtype = weight.dtype
    w = weight.to(torch.float64)
    gram = gram_xxt.to(torch.float64)
    d_in = gram.shape[0]

    # 1. Decomposição de Cholesky S @ S.T = X @ X.T
    reg_eye = (
        damping
        * torch.diagonal(gram).mean()
        * torch.eye(d_in, dtype=torch.float64, device=w.device)
    )
    s_chol = torch.linalg.cholesky(gram + reg_eye)
    s_inv = torch.linalg.solve_triangular(
        s_chol,
        torch.eye(d_in, dtype=torch.float64, device=w.device),
        upper=False,
    )

    # 2. SVD da matriz branqueada W @ S
    u_mat, sigmas, vt_mat = torch.linalg.svd(w @ s_chol, full_matrices=False)
    u_r = u_mat[:, :retain_rank]
    sig_r = sigmas[:retain_rank]
    v_r = vt_mat[:retain_rank, :].T  # (d_in, r)

    # 3. Atualização em forma fechada U' = W X'X'^T (S^{-1})^T V Sigma (Sigma V^T S^{-1} X'X'^T (S^{-1})^T V Sigma)^{-1}
    if updated_gram_xxt is not None:
        gram_upd = updated_gram_xxt.to(torch.float64)
        b_proj = (s_inv.T @ v_r) * sig_r.unsqueeze(0)  # (S^{-1})^T V_r Sigma_r -> (d_in, r)
        lhs = b_proj.T @ gram_upd @ b_proj + 1e-8 * torch.eye(
            retain_rank, dtype=torch.float64, device=w.device
        )
        rhs = w @ gram_upd @ b_proj
        u_prime = torch.linalg.solve(lhs.T, rhs.T).T
        sqrt_sig = torch.sqrt(sig_r)
        w_u = u_prime * sqrt_sig.unsqueeze(0)
        w_v = sqrt_sig.unsqueeze(1) * (v_r.T @ s_inv)
    else:
        sqrt_sig = torch.sqrt(sig_r)
        w_u = u_r * sqrt_sig.unsqueeze(0)
        w_v = sqrt_sig.unsqueeze(1) * (v_r.T @ s_inv)

    return w_u.to(orig_dtype), w_v.to(orig_dtype)

@torch.no_grad()
def ream_align_and_merge_experts(
    centroid_up: torch.Tensor,
    centroid_down: torch.Tensor,
    member_up: torch.Tensor,
    member_down: torch.Tensor,
    saliency_centroid: float,
    saliency_member: float,
    calib_hidden: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Alinhamento de permutações de neurônios ocultos da FFN pela matriz combinada
    de custo C_act + C_wt (REAM) e fusão ponderada por saliência de dois especialistas.
    centroid_up, member_up:     (d_ff, d_model)
    centroid_down, member_down: (d_model, d_ff)
    """
    orig_dtype = centroid_up.dtype
    c_up = centroid_up.to(torch.float64)
    c_down = centroid_down.to(torch.float64)
    m_up = member_up.to(torch.float64)
    m_down = member_down.to(torch.float64)
    x_cal = calib_hidden.to(torch.float64)

    dist_up = torch.cdist(c_up, m_up, p=2.0) ** 2
    dist_down = torch.cdist(c_down.T, m_down.T, p=2.0) ** 2
    cost_wt = dist_up + dist_down

    act_c = F.silu(c_up @ x_cal.T)
    act_m = F.silu(m_up @ x_cal.T)
    act_c_norm = act_c / (torch.linalg.norm(act_c, dim=1, keepdim=True) + 1e-12)
    act_m_norm = act_m / (torch.linalg.norm(act_m, dim=1, keepdim=True) + 1e-12)
    cost_act = torch.cdist(act_c_norm, act_m_norm, p=2.0) ** 2

    total_cost = (cost_wt + cost_act).cpu().numpy()
    _, perm_col_ind = linear_sum_assignment(total_cost)
    perm = torch.as_tensor(perm_col_ind, dtype=torch.long, device=c_up.device)

    m_up_aligned = m_up[perm, :]
    m_down_aligned = m_down[:, perm]

    w_sum = saliency_centroid + saliency_member + 1e-12
    merged_up = (saliency_centroid * c_up + saliency_member * m_up_aligned) / w_sum
    merged_down = (saliency_centroid * c_down + saliency_member * m_down_aligned) / w_sum
    return merged_up.to(orig_dtype), merged_down.to(orig_dtype)
```
## Apêndice D. Compêndio Terminológico e Científico Multilíngue (Línguas da ONU, Japonês e Português)

O corpus contemporâneo de pesquisas sobre cirurgia pós-treinamento de pesos de grandes modelos de linguagem (LLMs) desenvolve-se de forma policêntrica: paralelamente aos trabalhos em língua inglesa das principais conferências internacionais (ICLR, NeurIPS, ICML, ACL, EMNLP, COLM, CVPR), formaram-se sistemas terminológicos consolidados e prioridades científicas especializadas em periódicos acadêmicos nacionais e repositórios de teses e dissertações. A tabela abaixo reúne a terminologia científica exata nas seis línguas oficiais da ONU, bem como em japonês e português.

| Conceito / Operador | Русский | English | 中文 (Chinês) | Français (Francês) | Español (Espanhol) | العربية (Árabe) | 日本語 (Japonês) | Português (Português) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Edição de conhecimento / pesos** | Редактирование знаний / редактирование весов | Knowledge editing / model weight editing | 知识编辑 / 权重修改 | Édition de connaissances / modification des poids | Edición de conocimiento / edición de modelos | تحرير المعرفة / تعديل الأوزان | 知識編集 / モデル編集 | Edição de conhecimento / edição de modelos |
| **Abliteração e apagamento de conceitos** | Абилитерация / стирание направления отказа | Abliteration / directional ablation / concept erasure | 拒答方向消除 / 概念擦除 / 特异性神经元抑制 | Effacement de concept / analyse du flux résiduel | Borrado de conceptos / dirección de rechazo | إزالة المفاهيم / التفسير الميكانيكي | アブリテレーション / 拒否方向 / 概念消去 | Remoção de direção de recusa / apagamento conceitual |
| **Desaprendizado de máquina controlado** | Машинное забывание / машинное отучение | Machine unlearning / controlled forgetting | 机器遗忘 / 大模型遗忘 | Désapprentissage machine / oubli machine | Desaprendizaje automático / derecho al olvido | إلغاء التعلم الآلي / النسيان الآلي | マシン・アンラーニング / 機械忘却 / コンセプト忘却 | Desaprendizado de máquina / direito ao esquecimento |
| **Mistura de especialistas e roteador** | Смесь экспертов / маршрутизатор (шлюз) | Mixture-of-Experts (MoE) / router (gate) | 混合专家模型 / 路由函数 (共享专家 / 路由专家) | Mélange d'experts / réseau de routage | Mezcla de expertos / enrutador | مزيج الخبراء / شبكة التوجيه | 混合エキスパート / ルーティング関数 | Mistura de especialistas / roteador |
| **Poda (esparsificação de pesos)** | Прунинг / прореживание весов | Weight pruning / structured & N:M sparsity | 权重剪枝 / 半结构化稀疏化 | Élagage des poids / parcimonie | Poda de pesos / poda estructurada | تقليم الأوزان / الشبكات المتناثرة | 枝刈り（プルーニング） | Poda de pesos / poda estrutural |
| **Redução de posto baixo e tensorial** | Низкоранговая / тензорная декомпозиция (SVD, TT) | Low-rank / SVD / Tucker / TT decomposition | 低秩分解 / 奇异值分解 | Approximation de faible rang / fusion de couches | Descomposición de bajo rango / cuantización | ضغط النماذج / التكميم / تفكيك القيم المفردة | 特異値分解 / 低ランク近似 | Decomposição em valores singulares / baixo posto |

A análise comparativa das tradições científicas regionais demonstra uma elevada complementaridade de suas contribuições para a teoria geral da cirurgia no espaço de pesos. A escola russa e de língua russa (MGU, MFTI, Skoltech, IVM RAN, ISP RAN, NIU VShE, UrFU, Universidade Innopolis / BRAIn Lab, NPK «Kryptonite»), apoiando-se no aparato clássico de decomposições de baixo posto e tensoriais (incluindo Tensor Train), proporcionou em 2025–2026 uma aceleração de seis vezes na edição de modelos MoE na variedade de Tucker (MoTE), formalizou os obstáculos espectrais e a sensibilidade dos superpesos na compressão tensorial de Frobenius de LLMs, reduziu a largura de bits efetiva da quantização MoE para 2.8 bits por meio da ponderação da matriz Hessiana pelos coeficientes do roteador, e desenvolveu o esquecimento hiperesférico de agrupamentos biométricos mediante a minimização da similaridade de cosseno intracluster, bem como protocolos comparativos de desaprendizado SimNPO no formato KnowEdit. A escola chinesa (Universidade Tsinghua, Universidade de Zhejiang; periódicos 《计算机研究与发展》, 《电子与信息学报》, 《自动化学报》, 《软件学报》, 《通信学报》) concentra-se na co-otimização de sistema e hardware de arquiteturas MoE em hiperescala (orquestração do descarregamento de pesos de especialistas, balanceamento de roteamento e memória próxima CXL), na edição seletiva de baixo posto de fronteiras de conhecimento (RoseLoRA), em uma taxonomia abrangente de riscos de privacidade e jailbreaks, e no controle de acesso reversível às competências de LLMs por meio da atenuação de neurônios específicos da tarefa com geração de fator de autorização (Model-Guard).

As escolas românicas europeias e lusófonas são unidas pela estreita articulação entre algoritmos de compressão e esquecimento e os regimes jurídicos de proteção de dados (GDPR na UE e LGPD no Brasil), bem como pela inferência local energeticamente eficiente. Os centros francófonos (Inria, CNRS / LORIA, Sorbonne, Thales, CNIL) desenvolvem a base técnico-normativa do *désapprentissage machine*, o diagnóstico mecanicista da contribuição real das cabeças de atenção para o fluxo residual visando à detecção de injeções de prompt, e a compressão de decodificadores para línguas de poucos recursos com alternância de código por meio da fusão de camadas aos pares (*fusion de couches*) e SVD de embeddings. Os grupos hispanófonos (UPC BarcelonaTech, Universidade de Cádiz, CONICET, SEPLN) investigam as fronteiras de Pareto da poda estrutural de MLP sob restrições severas de memória, a otimização evolutiva do pipeline de compilação de motores de inferência para LLMs quantizados visando à redução do consumo energético, e estimativas diferenciais de vazamento de distribuições de tokens no esquecimento baseado em aspectos. Os pesquisadores lusófonos do Brasil (USP, PUCRS, UERJ, comunidade SBC), partindo dos requisitos do *direito ao esquecimento* na LGPD, demonstraram a alta seletividade da combinação de SimNPO com LoRA e parada antecipada de Pareto, bem como desenvolveram critérios projetivos de poda estrutural de MHA e MLP que reduzem a pegada de carbono e o consumo de energia de LLMs em 20%, mantendo o raciocínio zero-shot.

Os centros científicos arabófonos e japoneses revelaram limites estruturais e linguísticos críticos de métodos originalmente calibrados exclusivamente em corpus em língua inglesa. Pesquisadores do QCRI (Doha), do MBZUAI (Abu Dhabi) e da comunidade ArabicNLP constataram a falha da transferência translinguística das edições paramétricas ROME e MEMIT entre o inglês e o árabe, morfologicamente rico, em razão da anisotropia das representações latentes; demonstraram a incompletude da transferência dos circuitos de proteção de recusa do árabe padrão para o dialeto romanizado Arabizi no benchmark AraSafe; desenvolveram mecanismos preservadores de plasticidade para proteger o esquecimento contra o retreinamento; e verificaram os algoritmos SparseGPT, Wanda e GPTQ no modelo árabe ALLaM-7B. Por sua vez, os grupos japoneses (Universidade de Tóquio, Universidade de Tohoku, NAIST, Universidade Denki de Tóquio; sociedades JSAI e ANLP) desvendaram a natureza grafo-topológica dos surtos de distorções colaterais (*Ripple Effect*) na edição de conhecimento nas proximidades de nós-hub, tornaram mais rigorosas as métricas de avaliação da localidade das edições (*Tighter Locality*), construíram uma generalização contínua da mistura de especialistas com número infinito de modos ($\infty$-MoE) e formalizaram janelas por camada para o controle de registros pragmáticos do discurso no fluxo residual.
