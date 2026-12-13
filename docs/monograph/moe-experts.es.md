# Extracción, reducción y transferencia entre arquitecturas de expertos en modelos Mixture-of-Experts: mecanismos de sincronización y ajuste de enrutadores

Las arquitecturas dispersas de mezcla de expertos (Sparsely-Gated Mixture-of-Experts, SMoE) escalan la capacidad de los transformadores lingüísticos y multimodales hasta cientos de miles de millones y billones de parámetros con un costo computacional fijo por token; sin embargo, generan una pronunciada asimetría entre memoria y cómputo: en modelos de grano fino con 256 expertos por capa, las subredes enrutadas ocupan hasta el 89.6% de todos los pesos (32.212 mil millones de 35.952 mil millones de parámetros) mientras activan solo el 3.1% de los parámetros de expertos por token, lo que configura una relación memoria-cómputo de 32:1. La presente monografía sistematiza los mecanismos matemáticos, algoritmos y protocolos de ingeniería para la extracción, eliminación (poda), fusión y transferencia de expertos en arquitecturas homogéneas y heterogéneas, así como los métodos de sincronización de pesos y frecuencias de activación y calibración de enrutadores (routers) hasta diciembre de 2026. El análisis se basa en publicaciones arbitradas y preprints científicos en los seis idiomas oficiales de la ONU: el corpus en inglés de las conferencias NeurIPS, ICLR, ICML, ACL y EMNLP (2022–2026), los estudios sistémicos en chino en las revistas *计算机研究与发展* (*Journal of Computer Research and Development*), *自动化学报*, *软件学报* y los informes técnicos de las familias DeepSeek, Qwen y GLM, los trabajos en ruso en *Trudy ISP RAN* (*Actas del ISP RAN*) y las publicaciones arquitectónicas de los desarrolladores de los modelos híbridos GigaChat 4, los trabajos en francés del archivo HAL, CNRS y la conferencia CORIA-TALN, las publicaciones en español de la sociedad SEPLN/IberLEF y el ecosistema BSC, así como el corpus científico en árabe y los desarrollos de los centros MBZUAI, KAUST y SDAIA.

La síntesis de las estimaciones teóricas y los datos experimentales de 2024–2026 revela cuatro regularidades clave de la ingeniería de modelos de expertos. En primer lugar, en los SMoE de grano fino, la eliminación en un solo paso de expertos considerando la norma de activación y los pesos de puerta (`REAP`, `MAN`, `DO-ACP`, `OptEP`) supera sistemáticamente a la fusión ingenua de pesos en tareas generativas de programación y matemáticas: la fusión priva al router de la capacidad de modular independientemente las subredes e introduce un error irreducible proporcional a la varianza de la política de enrutamiento $\operatorname{Var}[r(x)]$, provocando una compresión de hasta 100 veces en la dispersión del subespacio funcional en las capas tardías. En segundo lugar, al eliminar o desactivar expertos rige una estricta **regla de escala entrenada** (*Trained Scale Rule*): la renormalización forzada a la unidad de los pesos de los expertos sobrevivientes en modelos entrenados sin normalización post-TopK (`DeepSeek-V2-Lite`, `OLMoE`) altera el equilibrio de amplitud con el flujo residual (residual stream) y provoca un aumento de la perplejidad de 17.21 a 258 621.64, mientras que omitir la renormalización en arquitecturas normalizadas (`Qwen3`, `Granite`, `Moonlight`) debilita artificialmente la contribución de la rama de expertos.

En tercer lugar, la calibración aislada únicamente de los parámetros del router (`Router-Only FT` o `Router-Only KD`) tras una compresión agresiva es capaz de corregir el desplazamiento de los pesos de mezcla ($e_{\text{route}}^p$), pero con las subredes congeladas no elimina la distorsión funcional de las rutas de expertos perdidas ($e_{\text{path}}^p$): en una comparación normalizada por recursos en 28 benchmarks, el ajuste solo del router aporta en promedio +0.08...+0.13 puntos porcentuales (p.p.) de recuperación de precisión frente a +2.78...+3.49 p.p. con el ajuste fino conjunto de todos los pesos sobrevivientes (`Full FT`) o su reconstrucción capa por capa (`EWU`). En cuarto lugar, en la transferencia heterogénea entre arquitecturas de distinto ancho y profundidad, una auditoría teórico-informacional de la transferibilidad de parámetros (diciembre de 2026) muestra que la proyección estática de pesos sin utilizar activaciones emparejadas ni salidas del maestro suele reducirse a un efecto de regularización en el modelo receptor: en la ruta `Qwen → Llama`, el trayecto completo aporta +12.86 de macro-F1 respecto al modelo base, pero la sustitución de control del donante objetivo por un adaptador válido del mismo rango proveniente de una tarea ajena cambia el resultado en apenas +0.19 de macro-F1 (el intervalo de confianza del 95%, de -1.67 a +2.05, cruza el cero), por lo que la transferencia verificable entre familias se apoya en la alineación de activaciones emparejadas mediante el método ortogonal de Procrustes (`THESEUS`), la correlación de distancia browniana (`BDC-Merge`) o el transporte óptimo (`Transport and Merge`).

## Capítulo 1. Base arquitectónica de las mezclas dispersas de expertos y corpus científico en los idiomas de la ONU

### 1.1. Panorama multilingüe de la investigación en IA en los idiomas oficiales de la ONU (2022–2026)

La descentralización de la investigación en modelos fundacionales ha conformado escuelas científicas complementarias y una terminología consolidada en los seis idiomas oficiales de la ONU. El corpus en inglés de preprints en arXiv y actas de las conferencias NeurIPS, ICLR, ICML, ACL y EMNLP establece el aparato matemático de estimación de relevancia, poda cooperativa (`REAP`, `OptEP`, `PRIME`, `DPMA`, `MESA`), conversión `MoE-to-Dense` y transporte de subespacios entre arquitecturas. La literatura periódica en chino —en particular, la revisión fundamental de Shi Hongzhi et al. en *计算机研究与发展* (2025, vol. 62, n.º 5, págs. 1164–1189, «大模型时代的混合专家系统优化综述»), el trabajo de Zhang Yunqiu y Yin Ce en *软件学报* (2025, vol. 36, n.º 11, págs. 5213–5226) sobre optimización de inferencia MoE ante mutaciones abruptas de parámetros, las publicaciones en *自动化学报* (2026, vol. 52, n.º 4 y n.º 8) sobre fusión dinámica de expertos LoRA y balanceo de enrutamiento y los estudios industriales sobre codiseño de Multi-head Latent Attention (MLA) con la estructura «1 experto compartido + 256 expertos enrutados»— se concentra en la segmentación de grano fino de la FFN, la gestión sin penalizaciones de la carga y la superación de las limitaciones de memoria mediante interconexiones CXL y descarga híbrida.

En el corpus académico e industrial en ruso, la investigación se desarrolla en dos direcciones: el análisis matemático de mezclas de expertos clásicas y profundas (publicaciones en los portales Math-Net.ru, CyberLeninka e ISP RAN) y la creación de sistemas MoE híbridos a gran escala. En *Trudy ISP RAN* (*Actas del ISP RAN*, 2026, vol. 38, fasc. 6, parte 1, págs. 123–138), D. R. Poymanov formalizó una modificación de la cuantización postentrenamiento GPTQ para MoE que incluye la conformación de un conjunto de calibración multidominio de entropía elevada, la ponderación de los hessianos mediante los coeficientes del enrutador $G_i(x)$ y precisión mixta INT2/INT3 según la métrica de sensibilidad de los expertos, lo que permitió comprimir `Qwen3-30B-A3B` y `Mixtral-8x7B` hasta un promedio de 2.8 bits con una pérdida mínima en la calidad de generación. Según una publicación técnica de los desarrolladores de Sber en Habr (2026, con la participación de investigadores de AIRI en núcleos computacionales y datos agénticos), la familia abierta `GigaChat 4` (modelos de 37 mil millones y 708 mil millones de parámetros con contexto nativo de hasta 1 millón de tokens) combina capas recurrentes Gated DeltaNet (GDN), atención latente MLA con el mecanismo disperso DSA y capas MoE (192 o 256 expertos enrutados más 1 experto compartido con selección Top-8), y para sincronizar trayectorias en aprendizaje por refuerzo (RL) emplea el mecanismo de reproducción de rutas `R3`.

El corpus en francés (archivo de ciencia abierta HAL, laboratorios del CNRS, Sorbonne Université, INRIA, conferencias CORIA-TALN 2025 y RÉCITAL/TALN 2026, así como el diccionario normativo de IA de la OQLF) desarrolla el enrutamiento teórico-informacional y las mezclas generativas de expertos: el sistema `MOSAIC` (Dubois, Piantanida, Yvon, CORIA-TALN 2025) deduce pesos óptimos del router sobre un ensamble de modelos de lenguaje mediante arrepentimiento minimax de Kullback-Leibler y maximización de la información mutua condicional, mientras que la arquitectura `GZSL-MoE` (Alboody et al., HAL 2025) integra capas dispersas de expertos (8 expertos, selección Top-2) en el generador y el discriminador para la segmentación zero-shot de nubes de puntos 3D LiDAR. Los estudios en español (conferencias SEPLN e IberLEF 2020–2026, archivos Dialnet, UNED, UPV y modelos del Barcelona Supercomputing Center) se centran en MoE multicodificador y multilingües aplicados: en el marco de la competición WomenHelp en IberLEF/SEPLN 2026, Algarra y Gimeno (BBVA AI Factory) presentaron la arquitectura ligera `MoECORN`, que combina 10 transformadores preentrenados de distintos tamaños (incluido `BSC-LT/ModernBERT`, con anchos de 384 a 1024) mediante capas de proyección, una rama residual global y un router Softmax específico por umbral. En el segmento en árabe y los centros de investigación de Oriente Medio (la universidad MBZUAI en los EAU, KAUST y SDAIA/HUMAIN en Arabia Saudí, el índice académico Shamra Academia y las reseñas en árabe de Hyper.ai) se han creado el marco modular de ensamblaje de MoE a partir de puntos de control arbitrarios `MixtureKit` (Chamma, El Herraoui, Shang, MBZUAI, ACL 2026, verificado en cambio de código árabe-latino) y modelos soberanos árabe-inglés (`Jais 2` 8B/70B, `ALLaM`), además de traducirse activamente métodos de extracción neuronal de expertos entre lenguas (como `NeuronMoE` / `نيورون موي`, Li y Yanaka, presentado en EACL 2026 en Rabat).

| Concepto / Mecanismo | Ruso (RU) | Inglés (EN) | Chino (ZH) | Francés (FR) | Español (ES) | Árabe (AR) |
| --- | --- | --- | --- | --- | --- | --- |
| **Mezcla de expertos** | Разреженная смесь экспертов | Sparsely-Gated Mixture-of-Experts (SMoE) | 稀疏混合专家模型 | Mélange d'experts parcimonieux | Mezcla de expertos dispersa | خليط الخبراء المتفرق / مزيج الخبراء |
| **Eliminación (poda) de expertos** | Прунинг / отсечение экспертов | Expert pruning / dropping | 专家剪枝 | Élagage d'experts | Poda de expertos | تقليم الخبراء |
| **Fusión de expertos** | Слияние / объединение экспертов | Expert merging / fusion | 专家合并 / 参数融合 | Fusion d'experts | Fusión de expertos | دمج النماذج / الخبراء |
| **Enrutador (puerta)** | Маршрутизатор / роутер / шлюзовая функция | Router / gating network | 路由网络 / 门控网络 | Routeur / mécanisme de porte | Mecanismo de enrutamiento | آلية التوجيه / الموجّه |
| **Equilibrio de carga** | Балансировка нагрузки экспертов | Load balancing (AL-LB / ALF-LB) | 路由负载均衡 | Équilibrage de charge | Equilibrio de carga | موازنة الحمل وتوجيه الرموز |
| **Sincronización y alineación de pesos** | Выравнивание и синхронизация весов | Weight alignment / permutation matching | 权重对齐 / 神经元对齐 | Alignement des poids | Alineación de pesos | مواءمة الأوزان والمعلمات |
| **Upcycling / Downcycling** | Модернизация плотной модели в MoE / сжатие в плотную | Sparse upcycling / MoE-to-Dense downcycling | 稠密升级改造 / 稠密化蒸馏 | Conversion dense-vers-MoE | Conversión denso a MoE | تحويل النماذج الكثيفة إلى مزيج خبراء |

   
### 1.2. Formalización de las capas SMoE: topologías de grano grueso, grano fino e híbridas

En un transformador de $L$ capas, el bloque estándar denso de alimentación hacia adelante (FFN) en la capa $l \in \{1, \dots, L\}$ se reemplaza por un conjunto de $N_r$ expertos enrutados $\{E_{l,i}^{(r)}\}_{i=1}^{N_r}$, un conjunto opcional de $N_s \ge 0$ expertos compartidos continuamente activos $\{E_{l,m}^{(s)}\}_{m=1}^{N_s}$ y un enrutador $G_l$. En los modelos de lenguaje modernos, cada experto es un bloque SwiGLU con puerta, dimensión de entrada $d$ y dimensión intermedia $d_{\text{expert}}$, parametrizado por tres matrices $W_{\text{gate}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$, $W_{\text{up}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$ y $W_{\text{down}}^{(i)} \in \mathbb{R}^{d \times d_{\text{expert}}}$:

$E_{l,i}(x) = \left( \operatorname{SiLU}\!\left(x W_{\text{gate}}^{(i)\top}\right) \odot \left(x W_{\text{up}}^{(i)\top}\right) \right) W_{\text{down}}^{(i)\top}, \qquad \operatorname{SiLU}(u) = \frac{u}{1 + e^{-u}}$A partir de la representación oculta del token $x_{l,t} \in \mathbb{R}^d$, el enrutador lineal calcula el vector de logits $z_{l,t} = W_{r,l} x_{l,t} \in \mathbb{R}^{N_r}$, donde las filas de la matriz $W_{r,l} \in \mathbb{R}^{N_r \times d}$ actúan como centroides de los expertos. La semántica de transformación de los logits $z_{l,t}$ en el conjunto activo de índices $\mathcal{K}_{l,t}$ ($|\mathcal{K}_{l,t}| = k$) y los pesos de mezcla $g_{l,t,i}$ conforma tres familias arquitectónicas cuyas diferencias determinan directamente la corrección de las operaciones de eliminación, transferencia y reenrutamiento.

La primera familia implementa el esquema **TopK-luego-Softmax** (`Mixtral-8x7B` y configuraciones clásicas de upcycling): primero se selecciona $\mathcal{K}_{l,t} = \operatorname{TopK}(z_{l,t}, k)$ y después se calcula Softmax únicamente sobre los $k$ logits seleccionados, $g_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j \in \mathcal{K}_{l,t}} \exp(z_{l,t,j})}$. Aquí la suma de los pesos activos es siempre igual a 1, lo que garantiza la coincidencia funcional con el donante denso en el paso cero del upcycling cuando $k > 1$, pero ignora la masa absoluta de los logits descartados. La segunda familia emplea el orden **Softmax-luego-TopK**, calculando la distribución sobre todo el banco $p_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j=1}^{N_r} \exp(z_{l,t,j})}$ antes de seleccionar $\mathcal{K}_{l,t} = \operatorname{TopK}(p_{l,t}, k)$, y se divide en dos subtipos: *modelos no normalizados* (`Raw`, por ejemplo `OLMoE-1B-7B` y `DeepSeek-V2-Lite`), donde $g_{l,t,i} = p_{l,t,i}$ y el peso total de la rama de expertos es estrictamente menor que la unidad ($m_{\mathcal{K}} = \sum_{i \in \mathcal{K}_{l,t}} p_{l,t,i} < 1$), y *modelos renormalizados* (`Renorm`, por ejemplo `Qwen3-30B-A3B`, `Qwen3-235B-A22B`, `IBM Granite`), donde los pesos se dividen por la suma del conjunto activo $g_{l,t,i} = \frac{p_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} p_{l,t,j}}$, restaurando $m_{\mathcal{K}} = 1$. La tercera familia —**enrutamiento sigmoideo independiente con sesgo de selección** (`DeepSeek-V3`, `Moonlight`, `GLM-5`, `MiniMax-M2`)— evalúa la afinidad de cada experto mediante $s_{l,t,i} = \sigma(z_{l,t,i}) \in (0, 1)$, eliminando la competencia mutua en el denominador de Softmax. La selección Top-$k$ se realiza sobre las puntuaciones desplazadas $s_{l,t,j} + b_{l,j}$ (a menudo con filtrado grupal previo `n_group` → `topk_group`), mientras que el peso final de puerta se forma a partir de las puntuaciones originales sin sesgo $s_{l,t,i}$ con normalización y multiplicación por la constante de escala $c$ (`routed_scaling_factor`, igual a 2.446 en `Moonlight`):

$\mathcal{K}_{l,t} = \operatorname{TopK}\!\left(\{s_{l,t,j} + b_{l,j}\}_{j=1}^{N_r},\; k\right), \qquad g_{l,t,i} = c \cdot \frac{s_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} s_{l,t,j} + \varepsilon}, \quad i \in \mathcal{K}_{l,t}$La salida de la capa MoE híbrida con conexión residual suma el vector de entrada, la contribución de los expertos compartidos continuamente activos (que acumulan conocimientos básicos interdominio) y la respuesta ponderada de las subredes enrutadas seleccionadas:

$h'_{l,t} = x_{l,t} + \sum_{m=1}^{N_s} E_{l,m}^{(s)}(x_{l,t}) + \sum_{i \in \mathcal{K}_{l,t}} g_{l,t,i} \, E_{l,i}^{(r)}(x_{l,t})$La transición de la industria en 2024–2026 desde arquitecturas de grano grueso (`Mixtral-8x7B`, 8 expertos de ancho FFN completo) hacia topologías de grano fino (`Qwen3`, `DeepSeek-V3`, `Qwen3.8-Flash-Next`, `GigaChat 4` con 128–512 expertos estrechos por capa) transformó radicalmente tanto la capacidad combinatoria de las combinaciones de expertos como la estructura de su redundancia.

| Modelo / Familia | Parámetros totales / activos | Capas ($L$) y tipo de atención | $d_{\text{model}}$ / $d_{\text{expert}}$ | Grupo de expertos ($N_r + N_s$) y $k$ | Semántica de puerta y escala |
| --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B-v0.1 / Instruct** | 47B / ~13B | 32 capas (GQA) | 4096 / 14336 | 8 + 0, Top-2 | TopK-then-Softmax (norm., $\lambda_{\text{aux}} \approx 0.001$) |
| **DeepSeek-V2-Lite** | 16B / ~2.4B | 26 capas MoE (MLA) | 2048 / 1408 | 64 + 2, Top-6 | Softmax sin renormalización post-TopK (`Raw`) |
| **GPT-OSS-20B** | 20B / ~3.6B | 24 capas (768 exp. en total) | 2880 / 2880 | 32 + 0, Top-4 | Softmax (modo sobredisperso, $\lambda_{\text{aux}} = 0.9$) |
| **Qwen3-30B-A3B** | 30B / 3.0B (6.25% exp.) | 48 capas (GQA) | 2048 / 768 | 128 + 0, Top-8 | Softmax con renormalización post-TopK (`Renorm`) |
| **GigaChat 4 37B** (informe de Sber) | 37B / ~3.8B | 32 capas (24 GDN / 8 MLA+DSA) | 2560 / de grano fino | 192 + 1, Top-8 | Enrutamiento híbrido + `R3` RL-replay |
| **Qwen3.8-Flash-Next** | ~80B+ (87.25 GiB en 4 bits) | 48 capas (36 recurr. / 12 full) | 2560 / 640 | 512 + 1, Top-10 | Enrutador normalizado de grano fino |
| **Qwen3.5-122B-A10B** | 122B / 10B | 48 capas | de grano fino | 256 + compartidos, Top-8 | Softmax normalizado |
| **Qwen3-235B-A22B** | 235B / 22B | Pila profunda GQA | de grano fino | 128 + 0, Top-8 | Softmax con renormalización post-TopK |
| **DeepSeek-V3** | 671B (685B con MTP) / 37B | 61 capas (MLA + MTP) | 7168 / 2048 | 256 + 1, Top-8 | Sigmoide + sesgo ALF-LB $b_i$ + TopK grupal |
| **GigaChat 4 708B** (informe de Sber) | 708B / ~41B | 64 capas (48 GDN / 16 MLA+DSA) | 7168 / de grano fino | 256 + 1, Top-8 | GatedNorm, ProRes, logit softcap, `R3` replay |

   La descomposición espectral en valores singulares de las matrices de salidas promedio de los expertos $W^{(l)} = [\mu_1^{(l)}, \dots, \mu_N^{(l)}]^\top \in \mathbb{R}^{N \times d}$ en modelos de grano fino (`DeepSeek-V2-Lite` con N = 64 y `Qwen3-30B-A3B` con N = 128) muestra una alta redundancia lineal dentro de cada capa: el rango estable máximo $r_{\text{stable}} = \|W^{(l)}\|_F^2 / \|W^{(l)}\|_2^2$ a lo largo de todas las capas es de apenas **9.3–16.4**, y el número máximo de modos efectivos de la distribución no supera **21.2–27.2** (la redundancia se estima en un 63–65%). Al mismo tiempo, en modelos con enrutamiento equilibrado sin expertos muertos se observa una estricta segregación interdominio: en una arquitectura de 256 expertos, la intersección del top-64 de expertos para texto general (`WikiText`) y código de programación es de **0.164** —notablemente inferior al nivel base aleatorio de **0.250**—, la unión de sus conjuntos top-128 cubre ya 198 de los 256 expertos, y el índice de especialización aumenta con la profundidad desde 0.135 nats en la capa 0 hasta 0.338 nats en la capa 39. En consecuencia, los modelos recortados para un único dominio estrecho pierden transferibilidad hacia otros dominios, y preservar la capacidad multitarea exige algoritmos de selección que tengan en cuenta la geometría de los subespacios y la distribución de los dominios.
## Capítulo 2. Selección y eliminación de expertos: de métricas de primer orden a la optimización cooperativa y continua

### 2.1. El dilema teórico de la reducción: preservación de la variedad mediante poda frente al colapso por fusión

La reducción postentrenamiento del conjunto de expertos de una capa de $N$ a un presupuesto objetivo $K_{\text{ret}} = \lfloor r N \rfloor$ se apoya en tres operaciones elementales sobre los parámetros y las ranuras de enrutamiento: la **eliminación (poda)** de un experto con enmascaramiento de su ranura en el enrutador, la **fusión (merging)** de los parámetros de varios expertos en un único módulo, y la **sustitución o absorción de ranura (slot replacement / absorption)**, en la que se eliminan las matrices de pesos pero la ranura de enrutamiento se redirige a un experto superviviente o a un aproximador compacto.

En los primeros trabajos sobre compresión de MoE predominaba la hipótesis de que la fusión de expertos (`MC-SMoE`, `HC-SMoE`, `EEP`) es preferible a la poda, ya que conserva una representación promediada de las subredes menos significativas y muestra mejoras en la perplejidad y en las pruebas de opción múltiple (MCQA). La comparación analítica de los errores cuadráticos medios de reconstrucción $E = \|h(x) - \hat{h}(x)\|_2^2$, realizada por Lasby et al. (`REAP`, 2025/2026), reveló la causa del comportamiento inverso en tareas generativas y en SMoE de grano fino.

En la reducción elemental de un par de expertos $(f_i, f_j)$ a un solo módulo dentro de una capa normalizada ($\sum_{k \in T(x)} g_k(x) = 1$), la eliminación del experto $j$ produce una salida renormalizada $\bar{h}(x) = \sum_{k \neq j} \frac{g_k(x)}{1 - g_j(x)} f_k(x)$, mientras que la fusión en un paso sustituye el par por una función $\tilde{f}(x)$ y suma sus compuertas: $\tilde{h}(x) = (g_i(x) + g_j(x))\tilde{f}(x) + \sum_{k \neq i,j} g_k(x) f_k(x)$. Si se define el coeficiente de mezcla local dependiente de la entrada $r(x) := \frac{g_i(x)}{g_i(x) + g_j(x)} \in [0, 1]$ sobre el conjunto de tokens con $g_i(x) + g_j(x) > 0$, la contribución original del par se expresa como:

$g_i(x) f_i(x) + g_j(x) f_j(x) = \big(g_i(x) + g_j(x)\big) \Big[ r(x) f_i(x) + \big(1 - r(x)\big) f_j(x) \Big]$Dado que el experto fusionado $\tilde{f}(x)$ no depende de la razón dinámica $r(x)$, acoplar ambas compuertas en la suma $g_i(x) + g_j(x)$ priva al enrutador de un grado de libertad y genera un **error irreducible proporcional a la varianza de la política de enrutamiento** $\operatorname{Var}[r(x)]$ sobre el soporte de activación conjunta de ambos expertos. En las arquitecturas de grano fino, el enrutador varía activamente $r(x)$ de un token a otro con valores individuales pequeños de $g_j(x)$: la pérdida de este control fino provoca un colapso funcional del subespacio (una compresión de hasta 100 veces de la dispersión de los componentes principales PCA en las capas tardías) y distorsiona la topología de la variedad al introducir una funcionalidad híbrida inexistente en el modelo original. En cambio, el error de la poda solo aparece cuando $j \in T(x)$, es proporcional a $g_j(x)$ y no depende de $\operatorname{Var}[r(x)]$: en `Qwen3-Coder-480B` y `Kimi-K2`, la eliminación del 50% de los expertos según el criterio `REAP` logra una compresión prácticamente sin pérdidas ($\Delta\text{acc} \le 2\%$) en generación de código y no requiere recuantización de los formatos por bloques con factores de escala compartidos (`NVFP4`, `IQ4_XS`, `IQ2_XXS`).

### 2.2. Parametrización unificada de criterios de primer orden y diagnóstico multidimensional MC-Suite

Los métodos de poda de primer orden pasan a través del modelo un conjunto de calibración $\mathcal{D}$ de $M$ tokens, asignan a cada experto $j \in \{1, \dots, N\}$ una puntuación escalar de importancia $S_j$ de forma independiente del resto de los expertos y eliminan una fracción fija de las subredes con los valores más bajos de $S_j$. Liu et al. (preprint `arXiv:2606.15716`, octubre de 2026) unificaron las heurísticas dispersas de primer orden en una sola familia paramétrica gobernada por el exponente de promediado por frecuencia $b \in \{0, 1\}$, el exponente del peso de compuerta $\alpha \in \{0, 1, 2\}$ y el exponente de la norma de activación de salida $\beta \in \{0, 1, 2\}$:

$S_j(b, \alpha, \beta) := \frac{1}{N_j^b} \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}^{\alpha} \, \|f_{j,t}\|_2^{\beta}, \qquad N_j = \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t]$Aquí $N_j$ es el número de tokens de calibración que activaron al experto $j$, y $\|f_{j,t}\|_2 = \|E_j(x_t)\|_2$ es la norma euclidiana de su vector de salida. La elección concreta de los parámetros $(b, \alpha, \beta)$ establece el equilibrio entre la frecuencia de invocación y la contribución energética de la subred.

| Criterio de selección | Terna $(b, \alpha, \beta)$ | Fórmula analítica de la puntuación $S_j$ | Propiedades, sesgos y ámbito óptimo de aplicación |
| --- | --- | --- | --- |
| **Frequency (EUF)** | (0, 0, 0) | $N_j = \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t]$ | Frecuencia pura de activación; ignora la amplitud de salida; descarta especialistas de dominio poco frecuentes (solapamiento entre corpus @50% = 0.58). |
| **SEER-MoE** | (0, 1, 0) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}$ | Masa total de compuerta; supera a la frecuencia simple en el ordenamiento global, pero no tiene en cuenta la norma de las matrices del experto. |
| **EAN** | (0, 0, 1) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Norma total de las activaciones; tiene en cuenta la energía de salida, pero mantiene el sesgo a favor de los tokens frecuentes de calibración. |
| **REAP (total / condicional)** | (0, 1, 1) o (1, 1, 1) | $\frac{1}{N_j^b} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t} |f_{j,t}|_2$ | Minimiza la cota superior del error de reconstrucción; la media condicional ($b = 1$, Lasby et al.) reduce el sesgo de frecuencia en contra de los especialistas poco frecuentes y resulta altamente eficaz en tareas generativas. |
| **EASY-EP** | Pond. por token | $\sum_{t=1}^M w_{\text{tok}}(x_t) \mathbf{1}[j \in \mathcal{K}_t] g_{j,t} |f_{j,t}|_2$ | Pondera los tokens según la similitud de las representaciones de entrada y salida de la capa en demostraciones de dominio. |
| **MAN** | (1, 0, 1) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Norma media de activación sin peso de compuerta; alta robustez frente al cambio de conjunto de calibración (solapamiento @50% = **0.78**). |
| **MSAN** | (1, 0, 2) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2^2$ | Media del cuadrado de la norma de activación; comparte con `MAN` los dos primeros puestos en modo task-agnostic (+4.0 p.p. de media y hasta +8.8 p.p. sobre las heurísticas base en 16 benchmarks). |

La verificación experimental en cuatro modelos (`OLMoE-1B-7B`, `DeepSeek-V2-Lite`, `ERNIE-4.5-21B-A3B`, `Qwen3-30B-A3B`) y tres conjuntos de calibración heterogéneos (`C4`, `EvolCodeAlpaca-v1`, `Tulu-3-SFT-PersonasMath`) revela un principio claro de selección de métricas. Para la **compresión universal (task-agnostic)** son preferibles los criterios de activación promediados sobre los tokens activos ($b = 1$) y libres de pesos de compuerta ($\alpha = 0$), `MAN` y `MSAN`, ya que la frecuencia $N_j$ y los pesos $g_{j,t}$ dependen en gran medida de la temática de la calibración, mientras que la amplitud condicional de respuesta $\|f_{j,t}\|_2$ es estable entre dominios (la proporción de coincidencia de los expertos descartados entre distintos corpus de calibración aumenta de 0.39–0.48 a 0.66 con un 25% de poda y de 0.58–0.65 a 0.78 con un 50% de poda). Por el contrario, para la **extracción específica de submodelos (task-specific)** destinados a un dominio concreto o a un par de idiomas de traducción automática, conservar la información de frecuencia ($b = 0$) y de compuerta ($\alpha > 0$) elimina de forma dirigida las ramas no demandadas. Al mismo tiempo, un estudio sobre el diseño de muestras de calibración (`arXiv:2610.15578`) demuestra que para la poda de dominio general bastan **64 ejemplos** de un corpus amplio como `C4` (aumentar el tamaño de 32 a 1024 ejemplos produce un efecto mínimo, y la calibración realizada únicamente en inglés se transfiere con éxito a siete idiomas tipológicamente distintos, incluidos el ruso, el árabe, el chino y el francés).

El diagnóstico ampliado del papel de las subredes individuales está sistematizado en el paquete `MC-Suite` (Jaiswal et al., `arXiv:2504.05586`), que reúne 16 criterios para localizar «expertos críticos» (*fantastic experts*, cuya eliminación individual provoca un salto brusco en la perplejidad de `Mixtral-8x7B`). Cuatro criterios basados en pesos no requieren datos y analizan la similitud coseno de matrices suavizadas (`EWS`), la norma $L_2$ de las columnas del enrutador (`RWN`), el rango espectral estable (`WSR`) y la norma de los pesos del experto (`EWN`); cuatro criterios conductuales registran la frecuencia de invocación (`EUF`), la matriz de coactivación por pares de expertos (`ECP`), la cobertura del vocabulario $|V|$ (`EVTC`) y la intersección de conjuntos de tokens de entrada (`ETS`); cuatro criterios de activación miden la similitud de las representaciones intermedias (`EAS`), la entropía diferencial $\sum_j \log \sigma(A_{E_p}^j)$ (`EAE`), el número de valores atípicos $3\sigma$ (`EAO`, que identifica a los «superexpertos» con activaciones extremas) y la norma `EAN`; por último, cuatro criterios de gradiente evalúan la similitud (`EGS`), la entropía (`EGE`), los valores atípicos (`EGO`) y la norma (`EGN`) de los gradientes de los pesos. Las métricas de activación y gradiente identifican de manera consistente subredes más compactas y precisas (logrando con una dispersión ≥50% una aceleración ≥1.27× con un consumo de memoria ≤0.55×), mientras que en los MoE multimodales (`MAEP`, NeurIPS 2026) las puntuaciones de importancia deben descomponerse por modalidades, dado que la correlación de Spearman entre los rangos de expertos en tokens textuales y visuales es cercana a cero (de -0.11 a 0.05).

### 2.3. Mecanismos reconstructivos, subespaciales y cooperativos de segunda generación

La limitación común de las métricas de primer orden reside en la evaluación independiente de cada experto: un conjunto de expertos individualmente fuertes suele resultar funcionalmente redundante, mientras que un experto con una puntuación media puede aportar una corrección ortogonal que el resto de los módulos supervivientes es incapaz de reproducir. Para tener en cuenta las interacciones colectivas, se han desarrollado métodos de reconstrucción directa de la capa, cobertura geométrica de subespacios y teoría de juegos cooperativos.

El algoritmo reconstructivo pionero `NAEE` (Lu et al., ACL 2024) formuló la selección de un subconjunto $C$ de $r$ expertos mediante la minimización directa de la norma de Frobenius del error de salida de la capa $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ por búsqueda exhaustiva $\binom{n}{r}$, complementándola con la omisión dinámica del segundo experto durante la inferencia cuando la razón de pesos cumple $w_{e_1} / w_{e_0} < \beta$ (donde $\beta$ es la mediana por capa en la calibración). En el modelo de grano grueso `Mixtral-8x7B`, al retener r = 4 de 8 expertos, `NAEE` reduce el consumo de memoria a 46 879 MB, supera a la dispersión estructurada 2:4 `Wanda` (59.57 frente a 57.51 puntos) y acelera la inferencia 1.27 veces (1.33× junto con la omisión dinámica en `Mixtral-8x7B-Instruct`). Sin embargo, en conjuntos de grano fino (E = 60–128), la búsqueda exhaustiva es combinatoriamente inviable. Esta barrera se supera mediante la búsqueda genética multicapa en una ventana de $T$ capas (`KT-Receptive Field`), la optimización rápida por gradiente sin coeficientes de penalización por incumplimiento del presupuesto `RCO` (que supera a la búsqueda evolutiva de 5.8 horas `EvoESAP` en tan solo 10 minutos sobre `OLMoE-1B-7B` con una ganancia de +2.7 p.p. en 300 pasos) y el método de **relajación continua `OptEP`** (Zhu, Mazumder et al., preprint `arXiv:2610.27123`, octubre de 2026).

En `OptEP`, los indicadores binarios de retención de expertos $z_e \in \{0, 1\}$ ($\sum_{e \in \mathcal{E}} z_e = s$) se relajan a variables continuas diferenciables dentro de un sustituto suave de la salida de la capa con renormalización de los pesos activos $\pi_e(x; \mathbf{z}) = \frac{z_e a_e(x)}{\sum_{j \in T_K(a(x) \odot \mathbf{z})} z_j a_j(x)}$, manteniendo intactos los expertos compartidos (por ejemplo, en `GLM-4.5-Air`), mientras que la versión ponderada por tokens `OptEP (w)` incrementa el peso de los tokens que pasan por expertos activados con poca frecuencia. Tras la discretización de la máscara $\mathbf{z}$ bajo un presupuesto fijo $s$, se ejecuta capa por capa una etapa de **actualización reconstructiva de los pesos de los expertos supervivientes (`EWU`, Expert Weight Updates)** con el enrutador congelado y regularización $L_2$ respecto a las matrices preentrenadas $\theta_e$:

$\min_{\mathbf{\Theta}'} \; \frac{1}{2M} \sum_{m=1}^{M} \frac{1}{T_m} \sum_{n=1}^{T_m} \left\| y\!\left(x_n^{(m)}\right) - \hat{y}^{(K)}\!\left(x_n^{(m)};\, \mathbf{z}, \mathbf{\Theta}'\right) \right\|_2^{\alpha} + \lambda \sum_{e:\, z_e = 1} \|\theta'_e - \theta_e\|_F^2$La combinación `OptEP + EWU` eleva radicalmente el umbral de compresión admisible: `Qwen3-235B-A22B` conserva el **97%** de la calidad original en el benchmark matemático tras eliminar el 75% de los expertos, y en `Qwen3-30B-A3B`, al conservar tan solo 32 expertos de 128, la precisión en `MATH-500` alcanza el **90.20%** frente al **76.07%** de `REAP`, el **31.73%** de `EASY-EP`, el **1.40%** de la selección por frecuencia y el **1.33%** de la fusión `M-SMoE`. En los casos en que se dispone de una etapa de ajuste fino supervisado (SFT) *antes* de la compresión, el marco `LORE` (`arXiv:2612.15200`, diciembre de 2026) adapta de manera dirigida el modelo para apoyarse en un menor número de expertos ya durante el SFT, haciendo de antemano funcionalmente reemplazables a las subredes que se van a podar.

Cuando es necesario dejar estrictamente inalterados los pesos de los expertos supervivientes (por ejemplo, para preservar byte a byte tensores ya cuantizados), la selección cooperativa se basa en la preservación de la geometría de la capa o en la atribución de teoría de juegos. Los métodos `PEEP` y `DCEP` (`arXiv:2610.41236`, octubre de 2026) minimizan de forma voraz la desviación estructural respecto al conjunto completo: `PEEP` maximiza la energía de proyección ponderada $\Delta_{\text{PEEP}}(j) = q_j^\top C^{(l)} q_j$ del residuo ortogonal unitario $q_j \propto (I - Q Q^\top)\mu_j^{(l)}$ sobre la matriz de Gram $C^{(l)} = (W^{(l)})^\top \operatorname{diag}(w^{(l)}) W^{(l)}$, mientras que `DCEP` aproxima las salidas de los expertos mediante gaussianas diagonales $\mathcal{N}(\mu_i^{(l)}, \operatorname{diag}(\sigma_i^{(l)})^2)$ y selecciona medoides bajo la métrica del cuadrado de la 2-distancia de Wasserstein $d_{i,j}^{(l)} = \|\mu_i^{(l)} - \mu_j^{(l)}\|_2^2 + \|\sigma_i^{(l)} - \sigma_j^{(l)}\|_2^2$, superando a los métodos de primer orden al retener el 75% y el 50% de los expertos en `DeepSeek-V2-Lite` y `Qwen3-30B-A3B`. De espíritu afín, el criterio D-óptimo `DO-ACP` (Kim et al., NeurIPS 2026 Oral) maximiza el logaritmo del determinante de la matriz de Gram de los expertos ponderada por importancia, contando con una garantía submodular de selección voraz y evitando la elección de especialistas que se duplican entre sí. Por su parte, el marco `SHAPE` (`arXiv:2606.09886`, junio de 2026) modela cada conjunto Top-$k$ activado $A_j \subset \mathcal{N}_l$ en la traza de calibración como una coalición de jugadores y estima el vector de Shapley $\phi_i^{t,l}$ aprovechando que el número de coaliciones realmente observadas cumple $J \ll \binom{N}{k}$. Tras descartar las estimaciones negativas ruidosas $\phi_i^{t,l} \leftarrow \max(\phi_i^{t,l}, 0)$, `SHAPE` halla mediante bisección un umbral global de cobertura de calidad $\alpha \in (0, 1]$ tal que, en cada capa, el subconjunto mínimo retenga una fracción $\alpha$ de la masa total de Shapley ($\sum_{i \in S_{t,l}^*} \phi_i^{t,l} \ge \alpha T_{t,l}$), lo que permite eliminar sin reajuste hasta el 40% de los expertos con una pérdida despreciable en tareas de razonamiento.

### 2.4. Enrutamiento sobredisperso, presupuestos por capa y operadores híbridos de sustitución

El comportamiento de los algoritmos de poda cambia cualitativamente en los **modelos sobredispersos** (`gpt-oss-20B`, entrenado con un alto coeficiente de balanceo $\lambda_{\text{aux}} = 0.9$), donde la entropía global de la distribución de tokens supera el 82% en todas las capas, a diferencia de `Mixtral-8x7B` ($\lambda_{\text{aux}} \approx 0.001$), donde la entropía desciende de ~80% en las capas tempranas a 64–68% conforme aumenta la especialización con la profundidad. Nafade (`MESA`, preprint `arXiv:2609.04453`, septiembre de 2026) demostró que en el régimen sobredisperso la evaluación estándar mediante perplejidad no resulta informativa: la eliminación aleatoria del 25% de los expertos en `gpt-oss-20B` produce la perplejidad *más baja* en `WikiText-2` (40.95 —inferior a la del modelo intacto debido al aguzamiento de la distribución en el mecanismo TopK-luego-Softmax), pero desploma la precisión en matemáticas de olimpiada `AIME'25` del 76.67% al 33.33%. Al mismo tiempo, el promediado global de la importancia sobre una calibración mixta atenúa las microseñales débiles de dominio, provocando sesgos severos: `REAP` conserva `AIME'25` (73.33%), pero pierde ~18 p.p. en el benchmark científico `GPQA` (47.72% frente al 64.47% de la línea base), mientras que la preservación uniforme de masa del enrutador `RM-Uniform` mantiene `MMLU` (80.31%), pero hace caer `AIME'25` al 46.67%. El algoritmo minimax `MESA` corrige este defecto sin reajuste, perfilando la masa de enrutamiento por dominios individuales e incrementando iterativamente con paso decreciente las puntuaciones de los expertos del dominio que sufre las mayores pérdidas relativas de masa de enrutamiento, gracias a lo cual supera a `REAP` en 7 de 11 benchmarks y eleva el resultado en `GSM8K` hasta el **92.87%** (+4.01 p.p. por encima del modelo intacto).

Un margen sustancial de precisión proviene de abandonar la eliminación uniforme del mismo número de expertos en cada capa en favor de **presupuestos adaptativos por capa** (`DiEP`, `C-Prune`, `SPARE`, `NeuronMoE`, `DPMA`). El método `SPARE` (`arXiv:2610.29662`, octubre de 2026) mide la entropía promedio por token de la distribución Top-$K$ activa de la capa $\bar{H}_l = \mathbb{E}_x[-\sum_{j \in T_l(x)} g_{l,j}(x) \log g_{l,j}(x)]$ y el factor de atenuación de perturbaciones a lo largo de los bloques posteriores $\varphi_{\text{stab}}^{(l)} = \exp(-\beta \sum_{k=l+1}^{L-1}(1 - c_k))$ (donde $c_k$ es la similitud coseno media entre la entrada y la salida de la capa $k$, $\beta = 0.6$): las capas de alta entropía distribuyen el peso de manera uniforme entre los expertos activos y toleran mejor la eliminación de subredes que las capas de baja entropía con especialización aguda. La asignación de cuotas de eliminación por capa proporcionales a $W_l = R_l^{2.0} \varphi_{\text{stab}}^{(l)}$ mediante bisección con un 50% de poda incrementa la precisión media en 8 tareas sobre `Qwen3-30B-A3B` del 57.2% al **63.8%** (+6.6 p.p.), y en `DeepSeek-R1` eleva la puntuación media de matemáticas, código y ciencia de 80.1 a **82.8** frente a un nivel base de 83.4. En la tarea de expansión multilingüe, el método `NeuronMoE` (Li y Yanaka, EACL 2026) estima el número de neuronas específicas de cada idioma con una precisión media de activación $AP(n, l) > 0.5$ y revela una distribución en forma de U según la profundidad (342 neuronas únicas en la capa de entrada $L_0$, 111–238 en las capas de salida $L_{21}\text{–}L_{27}$ y apenas 7 neuronas en las capas medias $L_7$ y $L_{10}$), lo que permite reducir el número de expertos asignados en `Llama-3.2-3B` y `Qwen-1.5-1.8B` en un **41.7–50.0%** con una divergencia en `MMLU` de solo 0.1–0.4% (con una caída moderada de 2.0–2.5% en `ARC-Challenge` debido a la compresión de las capas medias).

A finales de 2026, la poda, la fusión y la sustitución de ranuras de enrutamiento eliminadas se unificaron en formulaciones de optimización conjuntas y formatos de servicio (en octubre de 2026 se añadió al conjunto de herramientas de compresión `vLLM` un esquema estándar de puntos de control para la poda REAP y los «expertos novatos» sustitutos). El marco `PRIME` (`arXiv:2610.13982`) reduce la selección de roles de todos los expertos de una capa a un problema global de programación lineal entera (ILP) $\min \sum_{i,j=1}^N f_i D_{ij} x_{ij} + \lambda \sum_{i=1}^N f_i y_i$ sujeto a las restricciones de completitud de asignación $\sum_{j=1}^N x_{ij} + y_i = 1$, admisibilidad de centroides $x_{ij} \le z_j \le 1 - y_j$, $x_{jj} = z_j$ y presupuesto $\sum_{j=1}^N z_j = K$, manteniendo simultáneamente a los expertos de alta frecuencia como centroides, fusionando a los vecinos funcionalmente próximos y podando los valores atípicos aislados. El método diferenciable `DPMA` (`arXiv:2611.27759`) entrena sobre 32 ejemplos de `C4` los coeficientes de presencia $\rho_i \in [0, 1]$, absorción de compuerta $\alpha_e \in [0, 1]$ y fusión de parámetros $\beta_e \in \mathbb{R}$, sustituyendo el par formado por un experto superviviente y uno eliminado por la contribución $(G_r(x) + \alpha_e G_e(x)) E_r(x; \theta_r + \beta_e(\theta_e - \theta_r))$ bajo un presupuesto global entre capas, y alcanzando con un 75% de compresión de `Qwen3-30B-A3B` un 51.5% de precisión en MCQA frente al 44.8% del mejor método base.

Al analizar los operadores de sustitución de una ranura eliminada (`arXiv:2610.41366` y `ConMoE` `arXiv:2605.29350`), se determinó que reemplazarla por un vector medio constante $g_i \mu_i$ (`MoNE`) conserva el 92–97% de la precisión en MCQA con un 25% de poda, pero desploma la generación de código (`HumanEval`/`MBPP`) hasta el 0–17%. Añadir a la constante una respuesta lineal de rango bajo en forma cerrada `Tilted Novice` (`Tilt`: $g_i[\mu_i + U_i \operatorname{clip}(V_i(x - \bar{x}_i))]$, que con rango r = 32 requiere solo un 1.24–1.82% de los parámetros del modelo comprimido) aporta +3.45 p.p. sobre la constante en `OLMoE` y +1.37 p.p. en `Moonlight` con un 50% de poda, mientras que la reasignación de la ranura del experto eliminado al prototipo superviviente más cercano según el error cuadrático ponderado `ConMoE` ($\pi_l^{\text{func}}(e) \in \arg\min_{p \in C_l} \mathbb{E}[g_{l,e}(h)^2 \|E_{l,e}(h) - E_{l,p}(h)\|_2^2]$ con verificación de concordancia en dos pliegues de calibración) manteniendo el enrutador sin cambios mejora los conjuntos de `Frequency` en +4.73 p.p. y los de `REAP` en +1.75 p.p.. En la eliminación extrema del 75% de expertos en modelos de razonamiento de 2 y 4 bits (`Ornith-1.5-122B`, `Qwen3.8-Flash-Next` de 512 → 128 expertos, `Laguna-S-2.1`, preprint `arXiv:2611.20419`), se detectó una patología específica de **bucles literales en las cadenas de razonamiento** (44 bucles de 120 tareas en `LiveCodeBench` con un límite de 16 mil tokens frente a 0 en el modelo de 2 bits sin recortar); el ajuste capa por capa de un adaptador de rango 8 sobre los expertos supervivientes, combinado con la restitución de tan solo 2 expertos por capa y una política de reinicio al detectar repetición, incrementa el número de tareas resueltas en `Qwen3.8-Flash-Next` de 63/130 a **109/130** (+35.4 p.p., $p < 0.001$). Por último, si todo el conjunto permanece en memoria y el objetivo es acelerar la inferencia, la auditoría del truncamiento dinámico del número de expertos activos en 9 familias de grano fino (`arXiv:2609.25809`) muestra que una reducción uniforme de $K$ de aproximadamente un tercio (`FIXED-K`, por ejemplo 8 → 6 en `Qwen3-30B-A3B` o 10 → 7 en `Qwen3-Next-80B`) retiene de media el **98.8%** de la calidad base con una aceleración de la decodificación de **1.2–1.7 veces**, mientras que las reglas adaptativas por token (`DYNROUTE`, `BAN`, `DIEP`) ofrecen una mejora apreciable (+2.26...+2.98 p.p.) únicamente ante un recorte agresivo del presupuesto activo (8 → 3 o 6 → 2).
## Capítulo 3. Transferencia de expertos en arquitecturas homogéneas y heterogéneas

### 3.1. Trasplante homogéneo y ensamblaje de MoE modulares (Dense/MoE → MoE)

La transferencia de módulos expertos se divide en tres regímenes arquitectónicos según la coincidencia de las dimensiones de la capa oculta, el origen de los pesos y la topología de destino: el ensamblaje homogéneo de varios donantes especializados en una única estructura MoE, la conversión de un modelo disperso en un transformador denso equivalente en anchura activa y el transporte heterogéneo entre arquitecturas con diferente anchura, profundidad y no linealidad.

Cuando coinciden las dimensiones ocultas ($d_A = d_B$) y la topología de las capas, se aplican cuatro mecanismos verificados de transferencia homogénea. El ensamblaje sin entrenamiento `FrankenMoE` en el conjunto de herramientas `MergeKit` (`mergekit-moe`, Goddard et al., Arcee AI, 2025) extrae las matrices FFN de varios modelos densos especializados por dominio con la misma arquitectura (por ejemplo, `BioMistral-7B` médico y modificaciones de código y diálogo de `Mistral-7B`), las ubica en ranuras de expertos paralelas y toma las capas de autoatención, normalización y embeddings de tokens de un único modelo donante base (`base_model`). Gracias a la carga diferida de tensores fuera de núcleo (*out-of-core execution*), este ensamblaje escala hasta modelos de 70B+ en CPU con 64 GB de RAM sin GPU; sin embargo, solo supera a los modelos componentes originales cuando se cumplen tres condiciones: los expertos deben divergir sustancialmente en su especialización (combinar modelos ajustados sobre datos solapados solo multiplica el consumo de memoria), el tráfico de entrada debe ser mixto y el enrutador heurístico debe ser suficientemente preciso.

Cuando los donantes se obtienen mediante ajuste fino independiente a partir de un checkpoint base común $\theta_0$ sobre diferentes corpus, el paradigma **Branch-Train-MiX (`BTX`)**, generalizado con enrutamiento a nivel de proyecciones internas individuales (`gate_proj`, `up_proj`, `down_proj`) en el framework abierto `MixtureKit` (MBZUAI, ACL 2026), garantiza una mayor coherencia de las representaciones. En el `BTX` clásico, los bloques FFN de las réplicas forman el conjunto de expertos, mientras que las capas no expertas (atención y embeddings) se combinan mediante un promedio aritmético simple, lo que provoca una interferencia destructiva de parámetros. Sustituir el promedio simple de la estructura no experta por algoritmos de supresión de conflictos `TIES-Merging` (anulación de las componentes pequeñas en magnitud del vector de tarea $\tau_i = \theta_i - \theta_0$, selección del signo dominante y promedio disjunto de los valores concordantes) o `DARE` (descarte aleatorio de una fracción de parámetros con reescalado $\tilde{\tau}_i = \tau_i / (1 - p_{\text{drop}})$) aumenta la precisión media del modelo MoE ensamblado respecto a `BTX` en un **6.94%** (`TIES`) y un **9.72%** (`DARE`), incrementando al mismo tiempo la proporción de tokens matemáticos (`GSM8K`, `MATH`) dirigidos por el enrutador al experto especializado en matemáticas.

Si los modelos donantes han divergido hacia cuencas de optimización distantes y cualquier fusión de sus capas de atención destruye la coherencia, se aplica el esquema **Branch-Train-Stitch (`BTS`)** de `MixtureKit`: el hub base y todos los modelos expertos permanecen completamente congelados, y cada cierto intervalo de capas (`stitch_freq`) se insertan módulos ligeros entrenables de costura (`StitchLayers`), donde el flujo desde los expertos hacia el hub se pondera mediante una compuerta Softmax según el estado del hub, mientras que el flujo inverso desde el hub hacia los expertos se modula mediante una compuerta sigmoidea. Por su parte, para aumentar el número de expertos dentro de un modelo MoE ya entrenado durante el preentrenamiento continuo (CPT), el operador `Expert Upcycling` (`arXiv:2604.19835`) utiliza estimaciones de utilidad basadas en gradientes $g_e = \nabla_{w_e}\mathcal{L}$ para clonar de manera desigual a los expertos más significativos: al expandir un modelo de 7B a 13B parámetros, esto ahorra ~32% de horas de GPU respecto al entrenamiento con tamaño fijo (y ~67% respecto al entrenamiento desde cero), acelerando en más de tres veces el cierre de la brecha de calidad en comparación con la duplicación uniforme. Cuando al trasplantar un nuevo experto se requiere una perturbación estrictamente nula de las salidas del modelo en el momento de la inserción (por ejemplo, en el aprendizaje continuo o al injertar el experto reactivo de acciones `LIFT`), el teorema de preservación de función `Gate-FP` (`arXiv:2607.14571`) inicializa la nueva ranura de experto con un coeficiente de compuerta nulo (`expert-gate = 0`), garantizando $\Delta A \approx 0$ en el paso de expansión (+0.20 PPL al escalar el MoE de 706M → 2.5B). Para transferir tablas externas de memoria condicional `Engram` entre distintos modelos (`arXiv:2608.17050`), la tabla hash congelada se transfiere sin sobrescribirla, y en el lado receptor, en las capas 2 y 10, se entrena un lector de cuatro ramas (R = 4) con una proyección de valores compartida, alcanzando 38.8 puntos en 5 tareas de QA.

### 3.2. Conversión bidireccional MoE ↔ Dense: extracción de subredes densas y upcycling disperso

En plataformas de destino donde el enrutamiento dinámico y la recolección dispersa de memoria reducen la utilización del hardware, resulta muy demandada la transferencia de conocimiento desde un profesor MoE hacia un **transformador denso estándar (MoE-to-Dense)** con una anchura FFN igual a la anchura activa del MoE por token $d_{\text{dense}} = k \cdot d_{\text{expert}}$. Un estudio integral de Kim et al. (NeurIPS 2026 Oral, `arXiv:2605.28207`, 350 configuraciones en `Qwen3-30B-A3B`, `DeepSeek-V2-Lite` y `GPT-OSS-20B`) determinó el protocolo óptimo de cinco pasos para dicha conversión:

- **Evaluación de importancia y diversidad**: todos los $E$ expertos de cada capa se evalúan con el criterio `DO-ACP` (la elección de la métrica de selección es el factor dominante y produce una variación de **5.7 p.p.** en la precisión media sobre `Qwen3-30B-A3B`, mientras que el método de agrupamiento solo cambia el resultado en ~1 p.p.).
- **Selección pura sin fusión ($K = k$)**: en las tres arquitecturas, la selección directa de exactamente $k$ expertos descartando por completo las $E - k$ subredes restantes supera al promedio de pesos basado en clústeres (`MC-SMoE`, `HC-SMoE`), logrando en `Qwen3-30B-A3B` antes de la destilación una precisión media del **43.41%** frente al **36.31%** de las métricas `MC-SMoE` y el **37.52%** de `HC-SMoE`.
- **Concatenación por bloques de matrices**: los pesos de los $k$ expertos seleccionados se combinan a lo largo del eje intermedio en un bloque denso estándar SwiGLU de anchura $d_{\text{dense}}$ (6144 = 3.0d para `Qwen3-30B-A3B`, 11520 = 4.0d para `GPT-OSS-20B`, 8448 ≈ 4.1d para `DeepSeek-V2-Lite`):

$W_{\text{gate}}^{\text{dense}} = \begin{bmatrix} W_{\text{gate}}^{(e_1)} \\ \vdots \\ W_{\text{gate}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{(k d_{\text{expert}}) \times d}, \quad W_{\text{up}}^{\text{dense}} = \begin{bmatrix} W_{\text{up}}^{(e_1)} \\ \vdots \\ W_{\text{up}}^{(e_k)} \end{bmatrix}, \quad W_{\text{down}}^{\text{dense}} = \begin{bmatrix} \gamma_1 W_{\text{down}}^{(e_1)}, \dots, \gamma_k W_{\text{down}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{d \times (k d_{\text{expert}})}$

- **Escalado de la proyección de salida**: las matrices $W_{\text{down}}^{(e_j)}$ se multiplican por coeficientes $\gamma_j$ (uniformes o proporcionales a la escala media de la compuerta en el profesor) para preservar la amplitud de las activaciones de salida.
- **Destilación directa por KL**: el ajuste fino del estudiante denso resultante (~3B parámetros) a partir del profesor MoE con un presupuesto de ~4 mil millones de tokens supera a la poda estructural densa `Dense-to-Dense` (`Minitron`, `Qwen3-32B → 3.4B`) en **+6.3 p.p.** de precisión media con una aceleración del tiempo de entrenamiento de **1.6 veces**, y aporta una ganancia de +13.3 p.p. (`Qwen3`), +12.1 p.p. (`DeepSeek-V2-Lite`) y +3.7 p.p. (`GPT-OSS-20B`) respecto al entrenamiento del estudiante desde inicialización aleatoria. Por otro lado, si se requiere extraer un núcleo denso compartido dentro del propio modelo MoE sin renunciar al enrutamiento, el método `$D^2$-MoE` (`arXiv:2502.17298`) conforma una base compartida $W_{\text{base}}$ mediante fusión ponderada por la matriz de Fisher con poda estructural semidinámica, y comprime los residuos individuales de los expertos $\Delta W_i = W_i - W_{\text{base}}$ mediante SVD truncada con corrección por estadísticas de activaciones de entrada, alcanzando hasta un 80% de compresión en `Mixtral-8x7B` (9.33B parámetros, 17.3 GB de VRAM, 313.29 tokens/s), mientras que el método `Twin-Merging` comprime los deltas exclusivos de las tareas mediante descomposición SVD hasta un rango r = 1.

La transformación inversa —el **upcycling disperso (Dense → MoE)**— inicializa un MoE a partir de un checkpoint denso entrenado replicando una parte (normalmente la mitad, preferiblemente las capas tardías o alternas) de las capas FFN en $E$ copias, transfiriendo al mismo tiempo las capas de atención, la normalización y el estado del optimizador (lo que acelera de forma estable la convergencia en modelos visuales). En `T5-Base` y `T5-Large`, el upcycling con 32 expertos y un factor de capacidad C = 2 aporta +1.5...+2.0 puntos en `SuperGLUE` con el 46–55% del presupuesto original de preentrenamiento, mientras que un MoE desde cero requiere ≥120% del presupuesto para igualar la calidad. Al convertir un modelo denso en un MoE de *grano fino* (`NVIDIA`, `arXiv:2410.07524`), donde $d_{\text{expert}} < d_{\text{ff,dense}}$, el FFN denso se divide a lo largo del eje intermedio en $G$ fragmentos, cada fragmento se replica $E$ veces y el enrutador se inicializa mediante el método de **grupos virtuales (`Virtual Group Initialization`)**, que garantiza que exactamente una copia de cada fragmento entre en el Top-$K$ en el primer paso. Para acelerar la especialización de los clones, entre 2025 y 2026 se han propuesto la inicialización del enrutador con representaciones contextuales (`TRSU`/`CRSU` en `Llama-2-7B`, COLING 2025, que aporta +2.1 p.p. sobre el upcycling base), la preoptimización de vectores de enrutamiento sobre el 1% de los datos a partir de checkpoints intermedios (`UpIT`), la extracción de expertos internos según patrones de activaciones GLU sin entrenamiento (`ExpertWeaver`) y el escalado con preservación de estado hasta 120B parámetros y 460 expertos (`Drop-Upcycling + TQP`, `arXiv:2606.07404`), donde los expertos base se cuantizan con el algoritmo `TurboQuant` y los estados del optimizador se almacenan únicamente para 2.26B parámetros de adaptadores de bajo rango, reduciendo en 45 veces la memoria del optimizador de la ruta de expertos.

### 3.3. Transferencia heterogénea entre arquitecturas con discordancia de dimensiones

Cuando el modelo donante $A$ y el modelo receptor $B$ pertenecen a familias arquitectónicas diferentes y difieren en la anchura de las capas ($d_{\text{in},A} \neq d_{\text{in},B}$, $d_{\text{out},A} \neq d_{\text{out},B}$) o en la profundidad ($L_A \neq L_B$), la copia directa, el relleno con ceros o la transferencia ingenua mediante pseudoinversas de las matrices de Gram de las activaciones $(H_{\text{in},B}^\top H_{\text{in},B})^\dagger$ conducen a inestabilidad numérica y explosión de la norma debido al mal condicionamiento de las covarianzas de los estados ocultos.

Una solución geométrica rigurosa al problema de transferir el incremento experto $\tau_A = \theta_{\text{ft},A} - \theta_A \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{in},A}}$ la proporciona el método de **transporte ortogonal de Procrustes `THESEUS`** (Rinaldi et al., preimpresión `arXiv:2602.12952v3`, julio de 2026). Sobre $M$ tokens de calibración comunes (cuando la longitud de secuencia difiere, $L_A \neq L_B$, se aplica interpolación bilineal a lo largo del eje de longitud) se recopilan las matrices de activaciones de entrada y salida $H_{\text{in},A} \in \mathbb{R}^{M \times d_{\text{in},A}}$, $H_{\text{in},B} \in \mathbb{R}^{M \times d_{\text{in},B}}$ y $H_{\text{out},A}, H_{\text{out},B}$. Los mapeos de alineación $T_{\text{in}} \in \mathbb{R}^{d_{\text{in},A} \times d_{\text{in},B}}$ y $T_{\text{out}} \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{out},B}}$ se obtienen a partir del problema de Procrustes $\min_{T} \|H_A T - H_B\|_F^2$ bajo la condición de semiortogonalidad mediante la descomposición en valores singulares (SVD) reducida de las matrices de covarianza cruzada:

$C_{\text{in}} = H_{\text{in},A}^\top H_{\text{in},B} = U_{\text{in}} \Sigma_{\text{in}} V_{\text{in}}^\top \implies T_{\text{in}} = U_{\text{in}} V_{\text{in}}^\top, \qquad C_{\text{out}} = H_{\text{out},A}^\top H_{\text{out},B} = U_{\text{out}} \Sigma_{\text{out}} V_{\text{out}}^\top \implies T_{\text{out}} = U_{\text{out}} V_{\text{out}}^\top$

Igualar las formas bilineales del desplazamiento funcional de las activaciones $\min_{\tau_B} \|H_{\text{in},A} \tau_A^\top H_{\text{out},A}^\top - H_{\text{in},B} \tau_B^\top H_{\text{out},B}^\top\|_F^2$ tras sustituir $H_B \approx H_A T$ conduce a la anulación del operador residual $E := \tau_A^\top - T_{\text{in}} \tau_B^\top T_{\text{out}}^\top = 0$, de donde se deduce la regla cerrada de transporte al espacio de parámetros del modelo $B$ de dimensión $d_{\text{out},B} \times d_{\text{in},B}$:

$\tau_B = T_{\text{out}}^\top \, \tau_A \, T_{\text{in}}, \qquad \theta_B^{\text{new}} = \theta_B + \alpha \tau_B$

Bajo la definición equivalente de los proyectores transpuestos $\widetilde{T} = T^\top = V U^\top$ (a partir de la covarianza cruzada $H_B^\top H_A$), la fórmula adopta la forma $\tau_B = \widetilde{T}_{\text{out}} \tau_A \widetilde{T}_{\text{in}}^\top$. Al transferir de un modelo estrecho a uno ancho ($d_A \le d_B$), las matrices $T_{\text{in}}$ y $T_{\text{out}}$ poseen filas ortonormales ($T T^\top = I_{d_A}$), gracias a lo cual la norma de Frobenius de la actualización se conserva exactamente ($\|\tau_B\|_F = \|\tau_A\|_F$), mientras que al transferir de un modelo ancho a uno estrecho ($d_A > d_B$, $T^\top T = I_{d_B}$), la actualización se proyecta contractivamente sobre el subespacio común ($\|\tau_B\|_F \le \|\tau_A\|_F$) sin riesgo de explosión de gradientes ni de normas (verificado en las transferencias `ViT-B/16 → ViT-B/16+`, `ViT-B/16 → ViT-L/14` con emparejamiento de capas y `T5-3B → T5-Large`).

Dado que la covarianza cruzada lineal no captura las dependencias no lineales entre neuronas de familias heterogéneas, el método **`BDC-Merge`** (2026) construye sobre las activaciones de calibración matrices de distancias euclidianas centradas $(B_Z)_{ab} = (D_Z)_{ab} - \bar{D}_{a\cdot} - \bar{D}_{\cdot b} + \bar{D}_{\cdot\cdot}$ y evalúa la correlación de distancia browniana $\operatorname{BDCorr}(Z_1, Z_2) = \frac{\operatorname{tr}(B_{Z_1} B_{Z_2})}{\sqrt{\operatorname{tr}(B_{Z_1}^2)\operatorname{tr}(B_{Z_2}^2)}} \in [0, 1]$ simultáneamente a nivel de canales individuales ($Q_{\text{in}}^{\ell m}, Q_{\text{out}}^{\ell m}$) y a nivel de capas completas ($P[\ell, m]$). Esto permite fusionar sin entrenamiento modelos con distinto número y anchura de capas según la fórmula $W_{A,\text{fused}}^\ell = W_A^\ell + \alpha M_\ell \odot \left(\sum_{m=1}^M P[\ell, m] Q_{\text{out}}^{\ell m} W_B^m (Q_{\text{in}}^{\ell m})^\top - W_A^\ell\right)$. Paralelamente, el método **`Transport and Merge`** (Cui et al., `arXiv:2602.05495`, febrero de 2026) calcula las correspondencias entre capas y entre neuronas mediante transporte óptimo sobre las activaciones, con ajuste fino opcional de los pesos base manteniendo congelados los residuos transferidos. En arquitecturas industriales de recomendación con grandes tablas de embeddings, el framework `CrossAdapt` (`arXiv:2602.01775`) combina la proyección ortogonal ante expansión de dimensionalidad ($d_S > d_T$) con un entrenamiento en dos fases (primero congelación de los embeddings transferidos para estabilizar las redes de interacción, luego codestilación asimétrica en línea), mientras que dentro de un mismo modelo `HyperMoE` (`arXiv:2402.12656`) transfiere conocimiento de expertos no activados a través de una hiperred compartida $h_\phi(z)$ que genera un adaptador bottleneck compacto ($b \ll d$) del experto condicional.

Para la intervención directa entre arquitecturas en los estados ocultos durante la inferencia (estudio sobre una matriz de 5 profesores `Llama-3-70B`, `Llama-3-8B`, `Mistral-7B`, `Gemma-2-9B`, `Granite-8B-Code` y 4 estudiantes `Llama-3.2-1B`, `Qwen2.5-1.5B`, `Gemma-2-2B`, `Phi-3-Mini`, EMNLP 2026), se aplica una proyección ridge afín $\min_W \|H_S - H_T W\|_F^2 + \lambda \|W\|_F^2$ ($\lambda = 0.1$) sobre activaciones normalizadas en $L_2$ con restauración de la norma del flujo residual del estudiante $h_{\text{final}} = (1 - \alpha) h_S + \alpha (\hat{h}_S \cdot \|h_S\|_2)$, corrigiendo entre el 14.0% y el 50.0% de los errores en `TruthfulQA` ($R^2 \approx 0.50$) y entre el 8.5% y el 43.3% en `GSM8K` ($R^2 \approx 0.40$). Las ablaciones de control en este trabajo revelaron tres propiedades geométricas estrictas de los espacios latentes: sustituir la regularización $L_2$ por un Lasso $L_1$ disperso desploma $R^2$ hasta 0.014 (las características están distribuidas por todo el vector), una rotación pura de Procrustes sin escalado ni vector de sesgo $b$ para las activaciones crudas arroja un $R^2$ negativo (-0.557 y -1.290), y la transferencia de la matriz de proyección entre los dominios verbal y matemático fracasa por completo ($R^2$ medio de $-3.83$ y $-1.73$), lo que indica la ortogonalidad mutua de los subespacios de dominio.

### 3.4. Alineación de funciones de activación y auditoría de portabilidad condicional de parámetros

Al transferir un experto entre modelos con diferentes no linealidades —por ejemplo, entre el bloque clásico de dos matrices $\operatorname{FFN}_{\text{GELU}}(x) = \operatorname{GELU}(x W_1^\top) W_2^\top$ y el bloque moderno con compuertas de tres matrices SwiGLU $\operatorname{FFN}_{\text{SwiGLU}}(x) = (\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)) W_{\text{down}}^\top$— surge una discordancia estructural debida a la ramificación bilineal. Como se señala explícitamente en el análisis de revisión sobre transformaciones arquitectónicas (`arXiv:2608.30505`), la reducción general sin entrenamiento de un SwiGLU bilineal de tres matrices a un FFN sin compuertas de dos matrices sin pérdida de rango sigue siendo un problema científico abierto. No obstante, para el par de bloques sin compuertas `GELU ↔ SiLU` (o al inicializar la rama de la compuerta) es aplicable una relación algebraica exacta mediante la aproximación sigmoidea `QuickGELU` ($\operatorname{GELU}(z) \approx z \sigma(1.702 z)$): dado que $\operatorname{SiLU}(u) = u \sigma(u)$, se cumple la identidad $z \sigma(\kappa z) \equiv \frac{1}{\kappa} \operatorname{SiLU}(\kappa z)$ para $\kappa = 1.702$ (la minimización numérica del error cuadrático medio sobre una entrada gaussiana estándar $\mathcal{N}(0, 1)$ da un óptimo $\kappa^* \approx 1.7123$ con un RMSE cercano a 0.0069), lo que permite recalcular los pesos mediante el escalado $W'_1 = \kappa W_1$, $W'_2 = \frac{1}{\kappa} W_2$. En cambio, al convertir activaciones suaves `SiLU`/`GELU` en activaciones lineales a trozos `ReLU` o `Squared ReLU` para aprovechar la omisión por hardware de columnas nulas (`ReluLLaMA`, `ProSparse`), la sustitución directa de la función requiere un preentrenamiento continuo sobre cientos de miles de millones de tokens; por ello, en la transferencia postentrenamiento resultan preferibles el centrado estadístico del modo de las activaciones `SCAP` (que alcanza un 48.5% de dispersión en FFN sobre `Mistral-7B` con una desviación de precisión de -1.5% sin entrenamiento), la selección cuantizada de canales en dos etapas mediante proxy `Prox` (`arXiv:2607.27591`) o el encapsulamiento de expertos heterogéneos en adaptadores de proyección de bajo rango (`HMMoE`, `CoMoL`). Dentro de las propias capas MoE, la modulación adaptativa de la pendiente de la compuerta según la confianza del enrutador ($\kappa\text{-SwiGLU}$, `arXiv:2606.00761`) mejora adicionalmente la calidad del preentrenamiento en +0.6...+1.0 puntos.

El límite crítico de aplicabilidad de todos los métodos de transferencia heterogénea fue trazado por la auditoría teórico-informacional de la **portabilidad de parámetros condicionada al portador (`Carrier-Conditional Portability`)**, realizada por Niu et al. (`arXiv:2612.06865`, diciembre de 2026) sobre seis rutas de transferencia desglosando la información disponible en los niveles `P0` (solo parámetros estáticos del donante), `P1` (+ activaciones emparejadas), `P2` (+ comportamiento del profesor) y `P3` (+ ejemplos objetivo). Los autores demostraron que una ganancia positiva del pipeline completo ($\Delta_{\text{route}}^r > 0$) por sí sola no confirma la transferencia de conocimiento desde los parámetros del donante ($\Delta_{\text{src}}^r > 0$): en la auditoría de cuatro tareas `Qwen → Llama` (`HeteroFusion`), la ruta completa mejoró la línea base en **+12.86 macro-F1**, pero sustituir el donante correcto por un adaptador válido de la misma familia y rango entrenado en *otra tarea* arrojó una diferencia de apenas **+0.19 macro-F1** (IC del 95% de -1.67 a +2.05), mientras que en la transferencia estática `P0` (`TransFusion` sobre 1873 imágenes de `DTD` depuradas de fugas) la diferencia entre el donante correcto `DTD` y el donante ajeno `EuroSAT` fue de **-0.05%** (IC del 95% de -0.96 a +0.85). Una dependencia estadísticamente significativa respecto a la fuente correcta solo emerge cuando se dispone de activaciones emparejadas (`P1`) o salidas del profesor (`P2`), y si de $n$ pares de ejemplos de calibración únicamente $m$ están verdaderamente emparejados, la operación de centrado atenúa la esperanza matemática de la covarianza cruzada por un factor $\alpha = \frac{m - 1}{n - 1}$ (y no $m/n$), permitiendo recuperar los subespacios principales solo cuando la brecha singular atenuada supera el error de estimación. De este modo, el estándar obligatorio de validación para cualquier transferencia de expertos entre arquitecturas es la prueba de control mediante intercambio por un donante de tarea ajena emparejado (*matched wrong-task donor swap*) con la ruta fijada.
## Capítulo 4. Sincronización de pesos y frecuencias de activación de expertos

### 4.1. Simetrías de permutación de SwiGLU, transporte óptimo de Sinkhorn y supresión de conflictos paramétricos

Al fusionar expertos dentro de una capa MoE o integrar un experto transferido con un módulo residente, el promedio lineal directo de las matrices $\bar{\theta} = \sum_i \omega_i \theta_i$ choca contra una barrera energética en el paisaje de pérdida causada por la **simetría de permutación de las neuronas intermedias**: la permutación de los canales ocultos de dimensión $d_{\text{ff}}$ genera una red funcionalmente idéntica en otro punto del espacio de pesos. Para controlar la convergencia o el colapso de las representaciones de los expertos durante el entrenamiento y la compresión se utiliza la alineación centrada de núcleos (`Centered Kernel Alignment`, `CKA`): $\operatorname{CKA}(K, L) = \frac{\operatorname{tr}(K H L H)}{\sqrt{\operatorname{tr}(K H K H)\operatorname{tr}(L H L H)}}$ con la matriz de centrado $H_n = I_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$ (en `SimSMoE`, la minimización de la similitud CKA entre expertos con una cabeza de proyección de dimensión $\sim N$ previene el colapso de representaciones durante la fase de entrenamiento).

En un experto SwiGLU de tres matrices, la multiplicación elemento a elemento $\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)$ impone una restricción estructural estricta sobre el grupo de simetrías: la transformación mediante una matriz de permutación $P \in \Pi_{d_{\text{ff}}}$ ($P^\top P = P P^\top = I_{d_{\text{ff}}}$) mantiene invariante la salida del experto para todo $x \in \mathbb{R}^d$ si y solo si las filas de las matrices $W_{\text{gate}}$ y $W_{\text{up}}$ se permutan mediante **la misma matriz $P$**, y las columnas de la matriz $W_{\text{down}}$ mediante la matriz transpuesta $P^\top$:

$\widetilde{W}_{\text{gate}}^{(B)} = P W_{\text{gate}}^{(B)}, \qquad \widetilde{W}_{\text{up}}^{(B)} = P W_{\text{up}}^{(B)}, \qquad \widetilde{W}_{\text{down}}^{(B)} = W_{\text{down}}^{(B)} P^\top \implies E_{\widetilde{B}}(x) \equiv E_B(x)$La sincronización de las neuronas del experto $B$ respecto al centroide dominante $A$ (mecanismo `Git Re-Basin`, adaptado para MoE en `MC-SMoE`, `HC-SMoE` y ampliado en `REAM`, preprint `arXiv:2604.04356`) se reduce a un problema de asignación lineal (LAP), que maximiza la traza de la suma de los productos escalares de pesos y activaciones mediante el algoritmo húngaro:

$P^\star = \arg\max_{P \in \Pi_{d_{\text{ff}}}} \operatorname{tr}\!\Big( P^\top \big[ W_{\text{gate}}^{(A)} W_{\text{gate}}^{(B)\top} + W_{\text{up}}^{(A)} W_{\text{up}}^{(B)\top} + W_{\text{down}}^{(A)\top} W_{\text{down}}^{(B)} + \lambda_{\text{act}} C_{\text{act}}(A, B) \big] \Big)$En el algoritmo `REAM`, el agrupamiento de expertos previo a la alineación se apoya en la suma de la similitud de los perfiles de logits del enrutador y la similitud de las salidas ponderadas de los expertos $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$, mientras que la combinación de las matrices de costo de activación ($C_{\text{act}}$) y de pesos ($C_{\text{weight}}$) durante la búsqueda de la permutación regulariza el emparejamiento de canales activados con poca frecuencia. Cuando la correspondencia biunívoca de canales se ve alterada por la deriva de características, la permutación rígida se relaja hacia un plan suave de **transporte óptimo de Sinkhorn-Knopp** (`Sinkhorn Re-Basin`, `OTFusion`, `Transformer Fusion with OT`): la normalización iterativa de filas y columnas del núcleo de Gibbs $\exp(-C / \lambda_{\text{sinkhorn}})$ construye un mapa de transporte doblemente estocástico $T$, que converge hacia una permutación exacta cuando $\lambda_{\text{sinkhorn}} \to 0$. Al fusionar bloques transformer completos, los mapas de transporte se concilian en las conexiones residuales mediante la combinación lineal $T_{\text{out}}^{(l)} = (1 - \operatorname{diag}(\gamma^{(l)})) T_{\text{incoming}} + T_{\text{residual}}^{(l)} \operatorname{diag}(\gamma^{(l)})$, donde los pesos de las ramas $\gamma_i^{(l)}$ se estiman a partir de las normas $L_1$ de las activaciones del modelo ancla.

Incluso después de la alineación por permutación, el promedio directo de pesos sufre conflictos entre parámetros de direcciones opuestas, para cuya eliminación se desarrollaron en 2025–2026 cuatro métodos especializados. En primer lugar, el algoritmo `PuzzleMoE` (`arXiv:2511.04805`) modela los pesos de los expertos mediante distribuciones gaussianas centradas $w_i \sim \mathcal{N}(0, \sigma_i^2)$ (donde la probabilidad de proximidad relativa de un par de elementos se expresa analíticamente mediante $\frac{2}{\pi}\arctan(\frac{1+\tau_{\text{sim}}}{1-\tau_{\text{sim}}}) - \frac{2}{\pi}\arctan(\frac{1-\tau_{\text{sim}}}{1+\tau_{\text{sim}}})$) y conforma una máscara de fusión elemento a elemento según la proximidad de signos/amplitudes y la importancia de las activaciones: con un 50% de dispersidad, esto mantiene la precisión media de `Mixtral-8x7B` en un **72.6%** frente al **63.8%** de `HC-SMoE`, y en `DeepSeek-MoE-16B` conserva una perplejidad en `WikiText` igual a **6.88** frente a **89.94** en `HC-SMoE` y **13.71** en la fusión en subespacios `Sub-MoE`. En segundo lugar, la fusión guiada por curvatura `CAMEx` (`arXiv:2502.18821`) y el método de solución de negociación de Nash `NAMEx` (ICLR 2026) alinean las actualizaciones de los expertos con la geometría del gradiente natural y resuelven los conflictos entre dominios como un juego cooperativo de negociación con momento complejo entre capas. En tercer lugar, durante la fase de entrenamiento, el promedio móvil exponencial `EMA`, aplicado exclusivamente a los Top-$k$ expertos activos actuales (`PPEM`/`KDEM`, NeurIPS 2025), acerca de antemano las subredes que trabajan conjuntamente en el espacio de parámetros sin perder la diversidad de todo el conjunto. En cuarto lugar, la **fusión secuencial capa por capa (`Sequential Merging` en `REAM`)** recalcula los pasos hacia adelante de las activaciones del modelo tras comprimir cada capa sucesiva $\ell$, eliminando el efecto de obsolescencia de las estadísticas para la capa $\ell + 1$: desactivar este recálculo en `Qwen3-Coder-Next` reduce la puntuación generativa media inmediatamente de 72.9 a 69.0 (-3.9 p.p.).

### 4.2. Sincronización de frecuencias de activación y la regla de escala entrenada (Trained Scale Rule)

La conciliación de las matrices de pesos debe complementarse con la sincronización de las **frecuencias de activación y de la escala de amplitud de las compuertas**, cuya alteración conduce a la degradación incluso de subredes alineadas sin errores. En la fusión paramétrica del clúster $G_j$, los pesos de los expertos se agregan de forma proporcional a sus frecuencias empíricas de activación $f_i$ sobre el conjunto de calibración ($\hat{\theta}_j = \sum_{i \in G_j} f_i \tilde{\theta}_i / \sum_{i \in G_j} f_i$ en `M-SMoE` y `PRIME`) o según la similitud exponencial con el centroide (`C-Prune`). En la optimización entera de `PRIME`, la ponderación de la matriz de distancias por las frecuencias $f_i$ actúa como un estabilizador estructural: los expertos de alta frecuencia reciben una penalización elevada por desplazamiento y se designan automáticamente como centroides ancla, mientras que sustituir $f_i$ por pesos unitarios al comprimir hasta K = 96 hace caer la precisión en MCQA del 70.46% al 66.77% y en generación de código del 82.49% al 79.98%.

El mecanismo central de sincronización de amplitudes entre la rama de expertos y la conexión residual $o = h + \sum_{i \in S} g_i y_i$ es la **regla de escala entrenada (`Trained Scale Rule`)**, fundamentada de manera independiente en dos trabajos de noviembre de 2026 (`arXiv:2611.05804` y `arXiv:2610.41366`). La escala óptima de las compuertas de los expertos supervivientes $j \in S$ tras eliminar el subconjunto $D_{\text{off}}$ debe corresponder exactamente a la regla de normalización vigente durante el preentrenamiento del modelo. En los modelos *no normalizados* (`OLMoE`, `DeepSeek-V2-Lite`), entrenados con probabilidades brutas $g_i = p_i$ y suma de rama $m_T = \sum_{i \in T} p_i < 1$, es necesario preservar la escala no normalizada `Keep` ($g_j^{\text{keep}} = p_j$): intentar renormalizar los pesos de los expertos supervivientes hasta la unidad (`Renorm`, $g_j \leftarrow \frac{g_j}{m_T - m_D}$ o $\frac{p_j}{1 - P_{\text{pruned}}}$) multiplica la rama de expertos por un factor de amplificación artificial $A_\gamma > 1$, destruyendo el equilibrio con el vector $h$. En `DeepSeek-V2-Lite` con un 50% de desactivación, mantener la escala (congelación de $\beta$) produce una perplejidad de **17.21**, mientras que la renormalización ($\gamma$) provoca una explosión de la perplejidad hasta **258 621.64**; al reenrutar, `Keep` supera a `Renorm` en **+4.67 p.p.** con un 50% de poda y en **+8.47 p.p.** con un 75% (y en `OLMoE`, al estrechar el ancho activo desde el k = 8 entrenado hasta k = 2, conservar la regla de entrenamiento arroja una PPL de 55.66 y MMLU de 36.3% frente a una PPL de **105 420** y MMLU de 25.7% al renormalizar). De forma especular, en los modelos *normalizados* (`Qwen3`, `Granite`, `Moonlight` sigmoideo con $c = 2.446$), entrenados con una suma fija de pesos del conjunto activo, omitir la renormalización sobre el nuevo conjunto superviviente $S$ ($g_j^{\text{renorm}} = c \frac{p_j}{\sum_{e \in S} p_e}$) debilita artificialmente la rama FFN y reduce la precisión en 1.60–2.08 p.p.. Por su parte, ante la reducción dinámica del número de FFN computadas desde el $k$ entrenado hasta $k_1 < k$ en modelos normalizados de grano fino (`arXiv:2609.04575`), la escala entrenada exacta se preserva dividiendo las probabilidades de los $k_1$ expertos computados por la suma de las top-$k_2$ ($k_2 = k$) probabilidades del enrutador, disponibles sin ejecutar las FFN descartadas.

Dos circuitos adicionales de sincronización de frecuencias operan en sistemas heterogéneos en ancho y distribuidos entre dispositivos. En la arquitectura heterogénea `HMoE` (`arXiv:2408.10681`), donde los expertos de una misma capa tienen distinta dimensión oculta $h_{\text{ffn},i}$, la pérdida de balanceo estándar no impide el desplazamiento de las frecuencias hacia los expertos grandes, dotados de mayor capacidad. La incorporación de una penalización por tamaño de parámetros (`Parameter Penalty Loss`), que pondera la frecuencia de activación del experto por su dimensión media $M_i$, sincroniza la frecuencia de llamadas con el coste computacional: los expertos pequeños (ancho 2304) pasan a atender palabras funcionales de alta frecuencia, los medianos (3328–3840) el vocabulario de dominio, y los grandes (5376) los morfemas complejos y tareas difíciles (elevando la proporción de parámetros activos del 20.23% en `ARC-Easy` al 21.09% en `ARC-Challenge`). A nivel de sistema durante la inferencia en condiciones de memoria limitada, los estudios `MatMoE` (`arXiv:2611.01704`), `Fate` (`arXiv:2502.12224`) y `MoE-SpAc` (`arXiv:2603.09983`) tienen en cuenta la no estacionariedad temporal de las frecuencias de los expertos: la conmutación anidada de la precisión de bits de cuantización de `MatMoE` aporta +4.0...18.3% de precisión respecto a la asignación estática offline de anchura de bits, la prelectura entre capas de `Fate` predice los expertos necesarios con una precisión del 97.15% (tasa de aciertos de caché del 99.08%, aceleración de hasta 4.1×), el sensor especulativo de desplazamiento de frecuencias $\Delta_{i,t} = f_{i,t} - f_{i,t-1}$ en `MoE-SpAc` acelera la inferencia un promedio de 4.04 veces, y en la inferencia distribuida inalámbrica «un experto por dispositivo» (`AirMoE`, `arXiv:2608.22932`), la sincronización offline de las medias y varianzas por capa de las salidas de los expertos ($\mathbb{E}[s_m] = 0$, varianza unitaria) permite sumar las señales de los expertos directamente en el espectro radioeléctrico mediante sincronización simbólica `timing advance`.
## Capítulo 5. Ajuste, cirugía y calibración de enrutadores

### 5.1. Inicialización semántica sin entrenamiento y cirugía algebraica de enrutadores

Al ensamblar un nuevo modelo MoE a partir de checkpoints densos o modificar la composición de expertos, el ajuste de la matriz del enrutador $W_r \in \mathbb{R}^{N \times d}$ determina si los tokens llegan a las subredes especializadas correspondientes. De acuerdo con la documentación de `MergeKit` y el análisis de la implementación en `mergekit/moe/router.py` (`get_gate_params`), durante el ensamblaje sin entrenamiento de `FrankenMoE` se aplican tres modos de inicialización de compuertas:

- **Inicialización semántica capa por capa a partir de estados ocultos (`gate_mode: "hidden"`, modo predeterminado)**: las consultas de demostración positivas (`positive_prompts`) y opcionales negativas (`negative_prompts`) de cada experto con el prefijo `bos_token` se pasan por el modelo base (se admiten las banderas `--load-in-8bit` y `--load-in-4bit`), se extraen las representaciones por capa de `output.hidden_states[:-1]` y se promedian a lo largo de la longitud de la secuencia (`hidden_avg`). Para agudizar la selectividad, del vector de prompts positivos se resta capa por capa el vector de prompts negativos, tras lo cual el centroide se normaliza según la norma $L_2$: $w_{r,l,i} = (\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}) / \|\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}\|_2$, y el procedimiento `warn_degenerate_gates` verifica el número de condición de la matriz de cada capa mediante `torch.linalg.cond`, emitiendo una advertencia sobre degeneración del enrutamiento cuando el valor supera **5**.
- **Inicialización por embeddings (`gate_mode: "cheap_embed"`)**: promedia y normaliza según la norma $L_2$ los vectores únicamente de la capa de entrada de embeddings de tokens, replicando una matriz de enrutador idéntica en todas las capas del transformer; no requiere pasada hacia adelante del modelo ni GPU, pero es inferior a `"hidden"` debido a la rotación de la base de representaciones con la profundidad.
- **Inicialización estocástica (`gate_mode: "random"`)**: rellena $W_r$ con ruido gaussiano `torch.randn` (o uniformemente en $[-\sqrt{1/d}, +\sqrt{1/d}]$) para el posterior entrenamiento por gradiente durante el upcycling disperso.

En la **cirugía de un enrutador entrenado**, tras comprimir el grupo de $N$ a $K$ expertos, las operaciones sobre las filas de $W_r$ difieren entre eliminación y fusión. En la poda pura, las filas de los expertos eliminados $i \in P$ se recortan de la matriz $W_r$ (respetando la regla de escala descrita en el capítulo 4.2). Sin embargo, al fusionar los clústeres $G_1, \dots, G_K$, la masa de probabilidad del experto fusionado $j$ debe igualar la suma de las probabilidades de todos los expertos integrados en él, $q_j(h) = \sum_{i \in G_j} p_i^{\text{surv}}(h)$, lo cual en el espacio de logits corresponde a la función no lineal $\tilde{l}_j(h) = \log \sum_{i \in G_j} \exp(w_i^\top h)$ y no se reproduce mediante un simple promedio de las filas del enrutador. En el algoritmo `PRIME`, la matriz lineal comprimida del enrutador $W'_r \in \mathbb{R}^{K \times d}$ se reconstruye offline en forma cerrada mediante regresión ridge sobre los estados ocultos de calibración $H \in \mathbb{R}^{T \times d}$ y los logits de grupo objetivo $\tilde{Z} \in \mathbb{R}^{T \times K}$ sin retropropagación del error, conservando el formato estándar de las matrices de enrutador en los checkpoints de Hugging Face:

$W'_r = \arg\min_{W \in \mathbb{R}^{K \times d}} \|H W^\top - \tilde{Z}\|_F^2 + \lambda_r \|W\|_F^2 = \tilde{Z}^\top H \left(H^\top H + \lambda_r I_d\right)^{-1}$Un problema de no linealidad análogo surge al fusionar varios modelos MoE ajustados (`Weight Averaging`, `TIES`, `DARE`, `WUDI`, `Fisher`, `RegMean`), donde la interpolación lineal de las matrices de enrutadores $W_1, \dots, W_D$ destruye la lógica de selección de expertos (*routing breakdown*). El método de **calibración hessiana del enrutador (`HARC`, preimpresión `arXiv:2606.03391`)** minimiza la suma de las divergencias KL esperadas $\sum_{i=1}^D \mathbb{E}_{x \sim \mathcal{D}_i}[\operatorname{KL}(r_i(x) \parallel r_m(x; W_m))]$, aproximándola mediante una forma cuadrática de Taylor con la matriz empírica de información de Fisher $\Sigma_i = \mathbb{E}_{x \sim \mathcal{D}_i}[H_i \otimes (x x^\top)]$ y regularización diagonal por deficiencia de rango $\Sigma_{\text{reg},i} = \alpha \Sigma_i + (1 - \alpha)\operatorname{diag}(\Sigma_i)$. Utilizando la identidad del producto de Kronecker $(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(B X A^\top)$, `HARC` resuelve el sistema lineal $\left(\sum_{i=1}^D \Sigma_{\text{reg},i}\right) w_m = \sum_{i=1}^D \Sigma_{\text{reg},i} w_i$ mediante el método de gradientes conjugados (CG) sin materializar la matriz de tamaño $Kd \times Kd$, reduciendo la complejidad en memoria de $\mathcal{O}(K^2 d^2)$ a lineal $\mathcal{O}(Kd)$ y elevando de forma estable la precisión de los seis métodos de fusión en los modelos matemáticos y de código `OLMoE`.

### 5.2. Balanceo dinámico sin pérdidas auxiliares: controladores PID, microdesplazamientos y trayectorias de RL

Durante el entrenamiento, el upcycling y el ajuste fino de arquitecturas MoE, la pérdida auxiliar clásica de balanceo $\mathcal{L}_{\text{bal}} = \alpha N_r \sum_{i=1}^{N_r} f_i P_i$ (complementada con el estabilizador de magnitud de logits `router z-loss` con peso $3.5 \times 10^{-6}$) genera un conflicto irreductible de gradientes con la tarea lingüística principal. La estrategia de **balanceo de carga sin pérdidas auxiliares (`Auxiliary-Loss-Free Load Balancing`, ALF-LB)**, introducida por Wang et al. (`arXiv:2408.15664`) y convertida en estándar en `DeepSeek-V3/V4`, `GLM-5`, `MiniMax-M2`, `Kimi K`, `Ling` y `Trinity`, extrae el control de frecuencias del grafo de gradientes hacia un vector no entrenable de sesgos de búfer `e_score_correction_bias` $\mathbf{b} \in \mathbb{R}^{N_r}$, que se suma a las puntuaciones de afinidad únicamente dentro del operador $\operatorname{TopK}(s_i + b_i)$.

Desde el punto de vista de la teoría del control automático, la regla de signo básica de `DeepSeek-V3` ($\mathbf{b}^{(t+1)} = \mathbf{b}^{(t)} + \eta \operatorname{sign}(\mathbf{e}^{(t)})$, $\eta = 0.001$, donde el error de carga normalizado es $e_i^{(t)} = \frac{\bar{n}^{(t)} - n_i^{(t)}}{\bar{n}^{(t)}}$) constituye un controlador integral puro con paso fijo: no distingue la magnitud del error, reacciona lentamente ante picos iniciales y tiende a sobreoscilar cerca del equilibrio. En un modelo de 18.9B parámetros con 768 expertos (120 mil millones de tokens) con dispersión Top-3 de 768, la sobrecarga pico `MaxVio` del método de signo alcanza **211.19** (con Top-5 — 115.82, con Top-10 — 69.07). El enfoque PID unificado **`ID Balancing`** (`arXiv:2609.39137`, octubre de 2026) sustituye el paso de signo por un término integral proporcional a la amplitud $K_i e_i^{(t)}$ y añade un término derivativo con compuerta de deterioro $K_d g_i^{(t)} \Delta e_i^{(t)}$ (que se activa solo cuando crece el desequilibrio $e_i^{(t-1)} \Delta e_i^{(t)} > 0$) con centrado del sesgo medio a cero:

$\Delta e_i^{(t)} = e_i^{(t)} - e_i^{(t-1)}, \quad g_i^{(t)} = \mathbb{1}\!\left[e_i^{(t-1)} \Delta e_i^{(t)} > 0\right], \quad \tilde{b}_i^{(t+1)} = b_i^{(t)} + K_i e_i^{(t)} + K_d g_i^{(t)} \Delta e_i^{(t)}, \quad b_i^{(t+1)} = \tilde{b}_i^{(t+1)} - \frac{1}{N_r}\sum_{j=1}^{N_r} \tilde{b}_j^{(t+1)}$`ID Balancing` reduce el pico de `MaxVio` en Top-3/768 en más de 13 veces — de 211.19 a **15.33** (y a la mitad que el controlador cuantil de 31.11), y al escalar el modelo de 18.9B a **69.9B** parámetros mantiene `MaxVio` prácticamente plano (**8.36 → 7.79** frente al salto hasta 75.04 en los esquemas de referencia). En el preentrenamiento a escala 120B (460 expertos, `arXiv:2606.07404`), la estabilidad se incrementa adicionalmente mediante un controlador de tres zonas con ganancia cuadrática fuera de la banda de carga objetivo (`MOE_EXPERT_CAP_HI` = 0.003–0.005) y una tasa de aprendizaje del enrutador ralentizada entre 10 y 100 veces respecto a los expertos (`0.01` en preentrenamiento y `0.1` en SFT).

El segundo problema dinámico de ALF-LB se localiza en las **capas superficiales del transformer** (`Findings of EMNLP 2026`): debido a la alta homogeneidad de las representaciones de entrada, las brechas entre los logits del enrutador en las capas tempranas son estrechas, por lo que aplicar un sesgo $b^t$, calculado a partir de las estadísticas del paso anterior $t - 1$, a los pesos ya actualizados $W_t$ produce un retardo y provoca casi un **60% de divergencia de rutas** respecto al sesgo anticipado $b^{t+1}$. El algoritmo de doble sesgo **`DLB` (Dual-Bias Load Balancing)** descompone el sesgo efectivo en $b_{\text{eff}}^{t,m} = b_g^t + \Delta b_m^t$, actualizando el sesgo global $b_g^t$ una vez por paso de gradiente y el microrresiduo $\Delta b_m^t$ en línea después de cada microlote $m$ con los pesos $W_t$ fijos y sin pasadas adicionales del modelo. En las etapas de ajuste fino de un modelo ya entrenado se aplican fijadores de rutas especializados: en SFT, el anclaje suave de los logits del enrutador al modelo base (`RPB`, `arXiv:2609.08115`, desactivable en la fase de evaluación) evita la degradación de la especialización y eleva la precisión en `math20k` del 20.61% (al reactivar LBL) al **28.27%** y en `coding20k` del 33.95% al **39.59%**; en el aprendizaje por refuerzo (RL), los algoritmos de reproducción de rutas `R3` (aplicado en `GigaChat 4`) y `PR2` (`arXiv:2606.03391` / registro MoE RL) registran los expertos seleccionados durante la generación y los fuerzan a repetirse en el paso de actualización de la política, eliminando la desincronización numérica entre los motores de muestreo y entrenamiento.

### 5.3. Calibración poscompresión del enrutador y despacho sistemático del paralelismo

En la literatura de 2026 se debatió activamente si tras la eliminación o fusión de expertos basta con calibrar únicamente los parámetros del enrutador. Por un lado, Hyun y Do (`arXiv:2603.02217`) demostraron que el solapamiento de los Top-8 expertos antes y después de la compresión cae monótonamente con la profundidad de la red y propusieron una destilación ligera `Router KD` con expertos congelados, señalando su mayor utilidad en modelos de grano fino (`Qwen3-30B-A3B-Instruct`) en comparación con modelos de grano grueso (`Mixtral-8x7B-Instruct`). Por otro lado, la descomposición estricta del residuo de salida y un estudio a gran escala normalizado por recursos en 28 benchmarks y 12 configuraciones de compresión (EMNLP 2026) explicaron el límite fundamental de ajustar únicamente el enrutador. Si $S$ y $S'$ son los conjuntos Top-$k$ activos de las capas original y comprimida, $T = S \cap S'$ es su intersección, $D = S \setminus S'$ son los expertos perdidos y $R = S' \setminus S$ son los expertos sustitutos, entonces el error de la capa se descompone en dos términos:

$y_{\text{orig}}(x) - y_{\text{pruned}}^{\text{common}}(x) = \underbrace{\sum_{i \in T} \left(\tilde{g}_i^{o,S}(x) - \tilde{g}_i^{p,S'}(x)\right) E_i(x)}_{e_{\text{route}}^p \;\text{(desplazamiento de los pesos de mezcla)}} + \underbrace{\sum_{i \in D} \tilde{g}_i^{o,S}(x) E_i(x) - \sum_{j \in R} \tilde{g}_j^{p,S'}(x) E_j(x)}_{e_{\text{path}}^p \;\text{(distorsión de la ruta de expertos)}}$El entrenamiento exclusivo del enrutador (`Router-Only FT`, `Router-Only KD`, `DRLM`) reduce $e_{\text{route}}^p$ y desplaza los límites de selección, pero con las matrices de expertos congeladas es incapaz de compensar $e_{\text{path}}^p$, por lo que con un presupuesto de 1024 ejemplos de `C4` aporta apenas **+0.13 p.p.** (`Router-Only FT`), **+0.08 p.p.** (`Router-Only KD`) y **-0.08 p.p.** (`DRLM`). Con el mismo presupuesto, el ajuste fino lingüístico estándar de todos los parámetros supervivientes sin maestro (`Full FT`) recupera **+2.78 p.p.** en 0.213 horas-GPU efectivas y 93.7 GiB·h de memoria (y con 3000 ejemplos de `C4` durante 1 época — **+3.49 p.p.**, cerrando el **37.3%** de las pérdidas de compresión, incluyendo **+9.2 p.p.** en cadenas de razonamiento CoT y **+4.6 p.p.** en MCQA), superando a la destilación en línea con maestro `Full KD` (+1.77 p.p. con 177.2 GiB·h) y conservando el ordenamiento de estrategias al cambiar el dominio de calibración a `OpenR1-Math` (correlación de Spearman de 0.973).

En los sistemas de entrenamiento y servicio en producción (`NVIDIA Megatron-Core v0.15`, `DeepSpeed-MoE`, `vLLM`), el funcionamiento del enrutador se integra con cuatro mecanismos del sistema. En primer lugar, al utilizar un factor estricto de capacidad del experto $\text{capacity} = \frac{\text{num\_tokens\_per\_rank} \times \text{topk} \times \text{capacity\_factor}}{\text{num\_experts}}$, el descarte de tokens desbordados se ejecuta antes del intercambio entre procesadores según la política de probabilidades mínimas `--moe-token-drop-policy probs`; sin embargo, para las arquitecturas modernas de grano fino se ha convertido en estándar el **despacho sin pérdidas (dropless MoE)** mediante los backends `DeepEP` (comunicación entre nodos con deduplicación de tokens) y `HybridEP` (dentro del dominio Multi-Node NVLink) con fusión de permutaciones `--moe-permute-fusion` y solapamiento de los cálculos del experto compartido con la comunicación `All-to-All` (`--moe-shared-expert-overlap`). En segundo lugar, la tecnología de **plegado de paralelismo (`MoE Parallel Folding`)** desacopla los grupos paralelos de atención de los grupos MoE: se aplica un alto paralelismo tensorial (TP) y de contexto (CP) a la atención de contexto largo, mientras que los expertos de grano fino (ancho 640–768, donde la sobrecarga de TP resulta desfavorable) se ejecutan con `TP = 1` en el kernel agrupado `TEGroupedMLP` bajo paralelismo experto (EP) puro, plegando los grupos `CP` y `EP` en un único dominio NVLink y reduciendo el número mínimo de GPUs para la configuración `(CP=8, EP=8)` de 64 a 8 aceleradores. En la fase de inferencia en `vLLM` (v0.28.0), la reducción física de expertos de `Qwen3-30B-A3B` de 128 a 96 en un solo acelerador A800-80GB libera 13.50 GiB de memoria de pesos (de 56.93 a 43.43 GiB), que el gestor PagedAttention transfiere automáticamente a la caché KV (ampliándola de 121 968 a 268 400 tokens, 2.20×) y acelerando la generación de extremo a extremo en **1.74 veces**.

## Apéndice A. Diagramas arquitectónico-analíticos y matrices de toma de decisiones

A continuación se presenta un diagrama multidominio de los perfiles de precisión durante la poda del modelo sobredisperso `gpt-oss-20B` (que ilustra la divergencia entre la perplejidad y la preservación de competencias específicas), así como una matriz de ingeniería resumida para la selección de mecanismos según las restricciones objetivo.

La matriz resumida de decisiones de ingeniería a continuación compara los escenarios prácticos de transformación de MoE con los mecanismos óptimos de selección, sincronización y ajuste de enrutadores.

| Escenario de ingeniería y restricciones | Mecanismo óptimo de extracción / transferencia | Protocolo de sincronización de pesos y frecuencias | Ajuste / cirugía del enrutador | Efecto esperado y riesgo clave |
| --- | --- | --- | --- | --- |
| **Compresión universal de memoria del 25–50% sin ajuste fino** (MoE de grano fino, tráfico mixto) | Poda `MAN`/`MSAN` (agnóstica a la tarea) + presupuesto de entropía por capa `SPARE` o ILP `PRIME` | Cumplimiento de `Trained Scale Rule` (`Keep` para modelos `Raw`, `Renorm` para normalizados); anclaje por frecuencia de centroides $f_i$ | Recorte de filas del enrutador para los espacios eliminados; para clústeres fusionados — reconstrucción ridge `LogSumExp` (`PRIME`) | -23.7% VRAM de pesos, 2.20× caché KV, 1.74× rendimiento en vLLM; riesgo: violar la regla de escala degrada la PPL en más de 10 000 veces. |
| **Compresión extrema del 60–75%** (código, matemáticas, razonamiento CoT) | Relajación continua `OptEP` + actualización de pesos por capa `EWU` o `DPMA` | Recálculo secuencial de activaciones capa por capa (`Sequential`); al 75% en 2/4 bits — retorno de 2 expertos/capa + adaptador de rango 8 | Congelación del enrutador con `EWU` o bien `Full FT` sobre 1024–3000 ejemplos (`C4`) preservando la escala de compuerta | Retención del 90.2–97.0% de precisión en `MATH-500`; riesgo: sin adaptador con una poda del 75% surgen bucles literales de CoT. |
| **Poda de un modelo sobredisperso** (entrenado con alto $\lambda_{\text{aux}} \ge 0.1$, entropía >80%) | Redistribución minimax de puntuaciones por dominio `MESA` sobre calibración multidominio | Abandono de la orientación por perplejidad `WikiText-2` (la PPL no correlaciona con la precisión); preservación de la normalización entrenada | Eliminación estática de las filas recortadas del enrutador sin ajuste fino por gradiente | Protección de todos los dominios (`GPQA` 65.48%, `GSM8K` 92.87%); riesgo: las métricas globales desploman ciencias en ~18 p.p. |
| **Ensamblaje de un MoE único a partir de varios modelos densos de dominio del mismo ancho** | `MixtureKit BTX` (donantes cercanos de una misma base) o `BTS` (donantes congelados distantes) | Fusión de capas de atención y embeddings mediante `DARE` o `TIES` en lugar del promedio simple (+6.9–9.7% de precisión) | Sin entrenamiento: `mergekit-moe` `hidden` (diferencia $L_2$ de prompts, control $\operatorname{cond}(W_r) \le 5$); al fusionar MoE — `HARC` CG | Consolidación de habilidades sin preentrenamiento completo; riesgo: los prompts colineales ($\operatorname{cond} > 5$) conducen a la degeneración de la compuerta. |
| **Conversión MoE → Modelo denso** (para edge/NPU sin enrutamiento dinámico) | Selección pura de los top-$k$ expertos mediante `DO-ACP` ($\log\det$ de la matriz de Gram) sin promediar pesos | Concatenación en $d_{\text{dense}} = k \cdot d_{\text{expert}}$ + escalado de matrices $W_{\text{down}}$ a la escala de compuerta promedio del maestro | Eliminación completa del enrutador; destilación KL directa desde el maestro MoE sobre ~4 mil millones de tokens | +6.3 p.p. de precisión y entrenamiento 1.6× más rápido que la poda densa `Minitron`. |
| **Transferencia entre arquitecturas de un experto / vector de tarea** ($d_A \neq d_B$, $L_A \neq L_B$, distintas activaciones) | Transporte semiortogonal de Procrustes `THESEUS` (para $\tau_A$) o `BDC-Merge` / OT de dos niveles | SVD delgada de covarianza cruzada de activaciones emparejadas (`P1`/`P2`, preservación de norma cuando $d_A \le d_B$); escalado $\kappa \approx 1.702$ para GELU↔SiLU | Auditoría de sustitución por donante ajeno (*wrong-task swap*); al implantar en MoE — compuerta cero `Gate-FP` + adaptación breve | Transferencia correcta entre anchos y profundidades; riesgo: la transferencia estática `P0` sin activaciones no transporta señal del donante. |
| **Preentrenamiento / Upcycling de un grupo grande** (128–768 expertos, protección contra colapso y sobrecargas de EP) | Segmentación en fragmentos + `Virtual Group Init` (para Dense→MoE) o `Expert Upcycling` por gradiente | Puntuaciones de afinidad sigmoides + `router z-loss` ($3.5 \times 10^{-6}$) + `Parameter Penalty` con distintos tamaños de expertos | Búfer `e_score_correction_bias`: `ID Balancing` (PID con compuerta de deterioro) + microdesplazamiento intrapaso `DLB` + `R3` en RL | Reducción del pico de `MaxVio` de 211.19 a 15.33 sin interferencias de gradiente sobre el objetivo lingüístico principal. |
## Apéndice B. Tablas resumen de benchmarks verificados (2024–2026)

Todos los resultados numéricos de las tablas siguientes se presentan estrictamente según los protocolos experimentales primarios de los estudios correspondientes.

### B.1. Poda agresiva de modelos de grano fino (`OptEP + EWU` y `PRIME`)

En la primera tabla se presentan los resultados de compresión de `Qwen3-30B-A3B` (128 expertos por capa, Top-8; métricas del modelo completo: `MATH-500` = **96.40 ± 0.12%**, `LiveCodeBench v4–v5` = **60.57 ± 0.45%**) en tres semillas de calibración (media ± error estándar).

| Método de compresión | MATH-500: s = 32 (75% eliminado) | MATH-500: s = 48 (62.5% eliminado) | MATH-500: s = 64 (50% eliminado) | LiveCodeBench: s = 48 (62.5% eliminado) | LiveCodeBench: s = 64 (50% eliminado) | LiveCodeBench: s = 96 (25% eliminado) |
| --- | --- | --- | --- | --- | --- | --- |
| **Random (Aleatorio)** | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| **Frequency (Frecuencia)** | 1.40 ± 0.12 | 19.27 ± 4.48 | 66.33 ± 7.80 | 0.00 ± 0.00 | 1.87 ± 0.43 | 61.44 ± 0.25 |
| **M-SMoE (Fusión con alineación)** | 1.33 ± 0.29 | 1.00 ± 0.31 | 1.07 ± 0.41 | 0.00 ± 0.00 | 0.00 ± 0.00 | 59.83 ± 0.90 |
| **EASY-EP (Ponderado por demos)** | 31.73 ± 4.68 | 93.73 ± 0.13 | 94.60 ± 0.40 | 17.54 ± 1.92 | 54.73 ± 0.97 | 61.07 ± 0.69 |
| **REAP (Compuerta × Norma de activación)** | 76.07 ± 3.21 | 91.93 ± 0.58 | 94.73 ± 0.24 | 38.43 ± 1.68 | 52.49 ± 0.76 | 59.83 ± 1.06 |
| **OptEP (uw, relajación continua)** | 88.40 ± 0.50 | 93.40 ± 0.20 | 94.67 ± 0.29 | 50.50 ± 1.63 | 56.22 ± 0.82 | 60.57 ± 1.19 |
| **OptEP (w, ponderado por raros)** | 83.47 ± 1.44 | 93.53 ± 0.55 | 95.47 ± 0.35 | 48.88 ± 0.37 | 54.60 ± 1.96 | **61.44 ± 1.43** |
| **OptEP (uw) + EWU (actualización de pesos)** | **90.20 ± 0.53** | 93.27 ± 0.58 | 95.33 ± 0.41 | 52.11 ± 1.86 | **57.71 ± 0.25** | 60.70 ± 0.33 |
| **OptEP (w) + EWU (actualización de pesos)** | 87.40 ± 2.10 | **94.40 ± 0.12** | **96.13 ± 0.07** | **53.48 ± 0.69** | 56.59 ± 1.32 | 61.19 ± 0.75 |

   Escalado de la poda-fusión unificada `PRIME` al modelo `Qwen3.5-122B-A10B` (256 expertos por capa; tiempo total de compresión en NVIDIA A800 de 15.5 min: trazado de rutas 295 s, recolección de salidas 303 s, matriz de distancias 46 s, solucionador ILP 288 s a 6.0 s/capa, fusión de pesos 0.72 s; para `Qwen3-30B-A3B` el tiempo total es de 3.5 min):

| Expertos retenidos (K) | Método | BoolQ / MMLU / OBQA / RTE (%) | MC Avg (%) | LongBench (%) | HumanEval / MBPP (%) | Coding Avg (%) | GSM8K (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **256 (0% de compresión)** | **Original** | 90.18 / 86.70 / 45.80 / 85.56 | **77.06** | **54.25** | 92.68 / 90.74 | **91.71** | **93.48** |
| **192 (25% de compresión)** | HC-SMoE | 86.33 / 85.53 / 46.40 / 78.70 | 74.24 | **53.88** | 80.49 / 78.57 | 79.53 | **92.80** |
| **192 (25% de compresión)** | REAP | 87.77 / 76.47 / 44.00 / 80.87 | 72.28 | 37.75 | 90.24 / 90.48 | 90.36 | 90.75 |
| **192 (25% de compresión)** | **PRIME** | 88.78 / 84.50 / 46.40 / 84.84 | **76.13** | 53.38 | 92.07 / 89.42 | **90.75** | 92.34 |
| **160 (37.5% de compresión)** | HC-SMoE | 74.25 / 75.89 / 43.80 / 71.48 | 66.36 | 46.50 | 39.63 / 71.43 | 55.53 | 88.93 |
| **160 (37.5% de compresión)** | REAP | 82.91 / 66.49 / 40.00 / 79.06 | 67.12 | 35.38 | 85.37 / 82.28 | 83.83 | 88.40 |
| **160 (37.5% de compresión)** | **PRIME** | 78.96 / 75.57 / 42.20 / 83.39 | **70.03** | **49.75** | 86.59 / 85.19 | **85.89** | **90.45** |
| **144 (43.75% de compresión)** | HC-SMoE | 71.19 / 68.64 / 42.60 / 70.04 | 63.12 | 45.00 | 34.76 / 59.79 | 47.28 | **85.44** |
| **144 (43.75% de compresión)** | REAP | 81.65 / 60.42 / 35.00 / 84.12 | 65.30 | 30.75 | 84.15 / 79.89 | 82.02 | 81.96 |
| **144 (43.75% de compresión)** | **PRIME** | 69.79 / 71.85 / 41.00 / 85.56 | **67.05** | **46.63** | 82.93 / 83.07 | **83.00** | 85.06 |

   
### B.2. Fusión elemento a elemento (`PuzzleMoE`), delta-SVD (`D²-MoE`) y poda sobredispersa (`MESA`)

Comparación de métodos de compresión sin entrenamiento en el modelo de grano grueso `Mixtral-8x7B-v0.1` y el modelo de grano fino `DeepSeek-MoE-16B`, así como las métricas de consumo de VRAM y velocidad de generación de la descomposición delta `$D^2$-MoE` (tamaño de lote 64):

| Modelo y método | Esparsidad / Compresión | WikiText-2 PPL (↓) | ARC-c (%) | ARC-e (%) | HellaSwag (%) | WinoGrande (%) | MMLU (%) | Promedio / Velocidad |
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

   Tabla completa de 11 benchmarks para el modelo sobredisperso `gpt-oss-20B` al eliminar el 25% de los expertos (32 → 24 expertos por capa, medias e IC del 95% en 5 semillas):

| Método (r = 0.25) | AIME'25 | GSM8K | GPQA | ARC-C | ARC-E | OBQA | PIQA | MMLU | MMLU-Pro | WinoGr. | IFEval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Unpruned Baseline** | 76.67 ± 3.27 | 88.86 ± 0.38 | 64.47 ± 1.46 | 95.30 ± 0.27 | 98.32 ± 0.15 | 92.99 ± 0.45 | 83.34 ± 0.36 | 84.01 ± 0.10 | 72.51 ± 0.22 | 76.78 ± 1.04 | 91.67 ± 0.67 |
| **MESA (Minimax)** | 63.33 ± 6.06 | **92.87 ± 0.45** | **65.48 ± 4.2** | 92.66 ± 0.8 | 97.60 ± 0.3 | 90.38 ± 1.2 | **80.73 ± 1.5** | 79.51 ± 0.6 | **67.25 ± 0.9** | 69.59 ± 2.1 | 89.92 ± 1.1 |
| **REAP** | **73.33 ± 9.7** | 89.31 ± 1.8 | 47.72 ± 5.6 | 91.63 ± 1.0 | 95.03 ± 0.7 | **92.18 ± 1.0** | 74.90 ± 2.0 | 77.36 ± 0.8 | 64.27 ± 1.2 | **78.44 ± 2.4** | **90.88 ± 0.9** |
| **RM-Uniform** | 46.67 ± 8.5 | 83.24 ± 1.5 | 56.85 ± 5.1 | 94.36 ± 0.6 | 97.56 ± 0.4 | **92.18 ± 0.9** | 74.85 ± 1.8 | **80.31 ± 0.5** | 66.32 ± 0.8 | 69.27 ± 2.3 | 86.07 ± 1.4 |
| **EvoESAP** | 56.67 ± 8.0 | 78.32 ± 2.0 | 44.16 ± 4.5 | **94.96 ± 0.6** | **97.64 ± 0.3** | 89.18 ± 1.1 | 80.40 ± 1.5 | 80.15 ± 0.5 | 66.69 ± 0.9 | 65.88 ± 2.5 | 74.07 ± 1.3 |
| **Random Pruning** | 33.33 ± 7.2 | 78.54 ± 2.3 | 49.75 ± 4.8 | 90.01 ± 1.2 | 96.46 ± 0.5 | 86.97 ± 1.5 | 78.61 ± 1.6 | 74.76 ± 0.9 | 56.06 ± 1.3 | 72.91 ± 2.8 | 89.68 ± 1.2 |

   
### B.3. Conversión `MoE-to-Dense`, calibración hessiana del enrutador (`HARC`) y regla de escala entrenada

Calidad de inicialización de un estudiante denso de ~3.4B parámetros a partir del profesor `Qwen3-30B-A3B` antes de la etapa de destilación (profesor base `Qwen3-30B-A3B` = 79.65%, profesor denso `Qwen3-32B` = 81.14%):

| Configuración de extracción al modelo denso | WinoGrande (%) | HellaSwag (%) | ARC-E (%) | ARC-C (%) | MMLU (%) | Promedio (%) |
| --- | --- | --- | --- | --- | --- | --- |
| **DO-ACP, K = 8 (poda pura sin fusión)** | **57.0** | **41.1** | **57.4** | **29.9** | **31.7** | **43.41** |
| **Poda densa iterativa D2D (mejor programación)** | 52.9 | 36.8 | 55.6 | 28.7 | 27.0 | 40.20 |
| **SF × OC (frecuencia + agrupamiento de salidas HC-SMoE)** | 53.1 | 33.1 | 49.3 | 24.7 | 27.3 | 37.52 |
| **SF × AB (frecuencia + fusión con anclaje MC-SMoE)** | 52.2 | 31.6 | 47.1 | 23.1 | 27.5 | 36.31 |
| **Poda densa D2D en un solo paso (Qwen3-32B → 3.4B)** | 51.7 | 27.7 | 38.9 | 22.4 | 25.7 | 33.28 |
| **FFN aleatorio + atención del profesor / Random completo** | 53.4 / 51.2 | 28.0 / 25.3 | 34.7 / 28.9 | 22.2 / 22.4 | 25.2 / 23.0 | 32.70 / 30.15 |

   Calibración del enrutador mediante el método `HARC` al fusionar los modelos `OLMoE` de matemáticas y código sin entrenamiento por gradiente de los expertos:

| Algoritmo de fusión de expertos | GSM8K (%) | MATH500 (%) | Math Avg (%) | HumanEval+ (%) | MBPP+ (%) | Code Avg (%) | Overall (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Donantes individuales (límite superior)** | 69.20 | 17.53 | 43.37 | 33.50 | 39.95 | 36.73 | 40.05 |
| **Weight Averaging (sin HARC / + HARC)** | 65.53 / 65.54 | 16.86 / 16.64 | 41.20 / 41.09 | 20.27 / 20.73 | 35.07 / 36.82 | 27.67 / **28.78** | 34.43 / **34.93** |
| **Fisher Merging (sin HARC / + HARC)** | 67.23 / 66.87 | **18.35** / 17.51 | 42.79 / 42.19 | 19.70 / 20.39 | 34.85 / 36.03 | 27.28 / **28.21** | 35.03 / **35.20** |
| **TIES-Merging (sin HARC / + HARC)** | 66.40 / 67.07 | 15.75 / 16.48 | 41.08 / **41.78** | 26.45 / 27.29 | 35.93 / 35.83 | 31.19 / **31.56** | 36.13 / **36.67** |
| **DARE (sin HARC / + HARC)** | 65.34 / 65.58 | 14.98 / 15.05 | 40.16 / **40.32** | 29.57 / **31.36** | 36.77 / 36.82 | 33.17 / **34.09** | 36.67 / **37.20** |
| **RegMean (sin HARC / + HARC)** | 70.48 / **70.76** | 16.80 / 17.41 | 43.64 / **44.09** | 24.47 / 25.11 | 36.81 / 37.04 | 30.64 / **31.08** | 37.14 / **37.58** |
| **WUDI-Merging (sin HARC / + HARC)** | 69.45 / 70.06 | 17.43 / 17.96 | 43.44 / **44.01** | 28.73 / 29.61 | 36.72 / **38.19** | 32.73 / **33.90** | 38.08 / **38.96** |

   Verificación de la regla de escala entrenada (`Trained Scale Rule`: `Keep` — conservación de la escala original sin normalizar frente a `Renorm` — renormalización forzada de los expertos supervivientes) y de la fracción de pérdida de log-perplejidad recuperada respecto a la constante `MoNE` con un 50% de poda:

| Modelo (modo de entrenamiento del enrutador) | Ganancia de escala entrenada @25% (p.p.) | Ganancia de escala entrenada @50% (p.p.) | Ganancia de escala entrenada @75% (p.p.) | Recuperación de log-PPL (C4 / Zyda-2): Tilt (r = 32) | Recuperación de log-PPL (C4 / Zyda-2): Reroute (Trained) |
| --- | --- | --- | --- | --- | --- |
| **OLMoE** (entrenado SIN renormalización → `Keep` es mejor) | **+4.50** | **+3.39** | **+3.09** | 23.7% / 22.3% | 12.4% / 9.3% (Neuronas 1x: **28.0% / 26.6%**) |
| **DeepSeek-V2-Lite** (SIN renormalización → `Keep` es mejor) | **+0.79** | **+4.67** | **+8.47** | 13.9% / 14.1% | **29.8% / 27.2%** |
| **Moonlight** (Con renormalización sigmoidea → `Renorm` es mejor) | -0.17 | **+1.68** | **+1.60** | **33.8% / 31.5%** | 18.1% / 15.2% |
| **Granite** (Con renormalización Softmax → `Renorm` es mejor) | **+0.28** | **+2.08** | **+0.27** | Supera a `MoNE` en todas las proporciones | Reenrutamiento base |

   
### B.4. Sistemas MoE híbridos y multilingües insignia del corpus de la ONU (2025–2026)

Métricas de la arquitectura híbrida abierta `GigaChat 4 708B` (41B de parámetros activos, 256+1 expertos, modo `Reasoning`) en comparación con los principales sistemas MoE insignia de 2026 según la publicación técnica de los desarrolladores de Sber, así como resultados de sistemas especializados procedentes de trabajos revisados por pares en francés, español y árabe/inglés:

| Benchmark / Métrica | GigaChat 4 708B (RU, informe de Sber) | DeepSeek V4.1 Flash 1017 (ZH) | GLM 5.3 (ZH) | Mistral Large 4 1T-A52B (FR/EU) | Resultados MoE especializados del corpus de la ONU |
| --- | --- | --- | --- | --- | --- |
| **AIME 2025 (matemáticas, %)** | 93.33 (Instant: 68.75) | **97.60** | 93.13 | 97.08 | `NeuronMoE` (EACL 2026, Rabat): **-41.7%...-50.0%** de expertos en Llama-3.2-3B / Qwen-1.5 con una diferencia en MMLU de solo 0.1–0.4%. |
| **GPQA Diamond (ciencia, %)** | 82.83 | **90.91** | 90.40 | 87.37 | `GZSL-MoE` (HAL Francia, 8 exp., Top-2): aumento de mIoU en clases 3D LiDAR no vistas del 12.2% (`3DGenZ`) al **24.1%** (mIoU global **38.5%**). |
| **LiveCodeBench v6 (código, %)** | 88.82 | **90.14** | 82.67 | 84.64 | `MoECORN` (SEPLN 2026 España, 10 codificadores incl. `BSC-LT/ModernBERT`, 509 mil parám., 23 ms/paso en CPU): Micro-F1 **0.59**, Macro-F1 **0.57**. |
| **SWE-bench Verified (%)** | 80.89 | 79.40 | **86.67** | 79.60 | Cuantización de ISP RAS (Poymanov, 2026): hessiano con pesos del enrutador $G_i(x)$ + INT2/INT3 comprime `Qwen3-30B-A3B` y `Mixtral` hasta **2.8 bits**. |
| **Function Calling FCLv4 (%)** | **79.55** (37B: 72.00) | 72.18 | 68.29 | 70.68 | `GigaChat 4` IFBench (seguimiento de instrucciones): **80.33%** frente a 75.67% en DeepSeek V4.1, 71.00% en Mistral Large 4 y 55.67% en GLM 5.3. |
| **GraphWalks (contexto 1M, %)** | 74.92 | **79.09** | 78.35 | 78.45 | `Terminal-Bench 2.1`: GigaChat 4 708B — 69.66% (37B — 39.33%), GLM 5.3 — **88.70%**, DeepSeek V4.1 — 87.64%, Mistral Large 4 — 83.33%. |
## Apéndice C. Listados de software y configuraciones de referencia

A continuación se presentan implementaciones autónomas y consistentes en cuanto a las dimensiones de los tensores de los mecanismos principales en el lenguaje Python (PyTorch / NumPy / SciPy), así como configuraciones declarativas de compilación y entrenamiento distribuido.

### Listado C.1. Bloque MoE de grano fino con enrutador grupal sigmoidal, búfer de sesgo y balanceo PID (`ID Balancing`)

La implementación combina la arquitectura industrial de enrutador del repositorio de Hugging Face `Transformers` (`Glm5NextTextTopkRouter`, `MiniMaxM2TopKRouter`, `MixtralExperts`) con el algoritmo de control PID de sesgos sin penalización `ID Balancing` (`arXiv:2609.39137`).

Python
```
import torch
import torch.nn as nn
import torch.nn.functional as F

class SigmoidGroupTopKRouter(nn.Module):
    """
    Enrutador de la generación DeepSeek-V3 / GLM-5 / MiniMax-M2:
    sigmoide independiente + búfer no entrenable e_score_correction_bias solo para la selección Top-K +
    filtrado grupal de nodos + actualización ID-PID del sesgo de balanceo.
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
        assert num_experts % num_groups == 0, "num_experts debe ser divisible por num_groups"
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_groups = num_groups
        self.topk_groups = topk_groups
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor

        # Los pesos de los centroides del enrutador se almacenan en FP32 para estabilidad numérica
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_dim, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=hidden_dim ** -0.5)

        # Búferes no entrenables del sesgo de selección y del error de carga previo para el regulador ID-PID
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("prev_load_error", torch.zeros(num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states: (B, S, D) -> (N, D), donde N = B * S
        flat_x = hidden_states.reshape(-1, self.hidden_dim).to(torch.float32)
        router_logits = F.linear(flat_x, self.weight)  # (N, E)

        # 1. Afinidad sigmoidal independiente en el intervalo (0, 1)
        scores = torch.sigmoid(router_logits)  # (N, E)

        # 2. Adición del sesgo de balanceo ESTRICTAMENTE para el operador de selección discreta
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)  # (N, E)

        # 3. Enrutamiento restringido por grupos (suma de los top-2 candidatos dentro de cada grupo)
        experts_per_group = self.num_experts // self.num_groups
        grouped = scores_for_choice.view(-1, self.num_groups, experts_per_group)
        group_scores = grouped.topk(k=min(2, experts_per_group), dim=-1).values.sum(dim=-1)  # (N, G)
        top_group_idx = torch.topk(group_scores, k=self.topk_groups, dim=-1, sorted=False).indices

        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, top_group_idx, True)
        score_mask = group_mask.unsqueeze(-1).expand(-1, self.num_groups, experts_per_group).reshape(-1, self.num_experts)
        masked_choice_scores = scores_for_choice.masked_fill(~score_mask, float("-inf"))

        # 4. Selección de los índices Top-K finales y recopilación de los pesos sigmoidales NO SESGADOS
        topk_indices = torch.topk(masked_choice_scores, k=self.top_k, dim=-1, sorted=False).indices  # (N, K)
        topk_weights = scores.gather(1, topk_indices)  # (N, K)

        # 5. Renormalización opcional y multiplicación por la escala aprendida c
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = (topk_weights * self.routed_scaling_factor).to(hidden_states.dtype)

        return router_logits, topk_weights, topk_indices

    @torch.no_grad()
    def step_id_pid_bias(self, topk_indices: torch.Tensor, k_i: float = 0.015, k_d: float = 0.010):
        """
        Actualización de e_score_correction_bias al final del paso de optimización (ID Balancing):
        tiene en cuenta la magnitud del desequilibrio (K_i * e_i) y la derivada con compuerta de empeoramiento (K_d * g_i * delta_e_i).
        Devuelve las métricas MaxVio (sobrecarga) y MinVio (subcarga).
        """
        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts).to(torch.float32)
        # En el entrenamiento distribuido (EP/DP) aquí se llama a dist.all_reduce(counts, op=ReduceOp.SUM)
        mean_load = counts.mean().clamp_min(1e-8)

        # Un error negativo e_i < 0 indica sobrecarga; un error positivo e_i > 0 indica subcarga
        err = (mean_load - counts) / mean_load
        delta_err = err - self.prev_load_error
        worsening_gate = ((self.prev_load_error * delta_err) > 0.0).to(torch.float32)

        updated_bias = self.e_score_correction_bias + k_i * err + k_d * worsening_gate * delta_err
        # El centrado a media cero elimina la deriva de los sesgos sin alterar los rangos Top-K
        self.e_score_correction_bias.copy_(updated_bias - updated_bias.mean())
        self.prev_load_error.copy_(err)

        max_vio = ((counts - mean_load) / mean_load).max().item()
        min_vio = ((mean_load - counts) / mean_load).max().item()
        return max_vio, min_vio

class FineGrainedSwiGLUMoEBlock(nn.Module):
    """Conjunto de tensores 3D de expertos enrutados SwiGLU + experto compartido siempre activo."""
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

### Listado C.2. Selección y poda de expertos (`REAP`, `MAN`, `DO-ACP`), enrutamiento según `Trained Scale Rule` y extracción `MoE-to-Dense`

El listado implementa la familia unificada de puntuaciones de primer orden $S_j(b, \alpha, \beta)$, la selección D-óptima voraz de un subconjunto diverso mediante el log-determinante de la matriz de información de Gram `DO-ACP`, el reenrutamiento con estricto cumplimiento de `Trained Scale Rule` y el ensamblaje del bloque denso `MoE-to-Dense`.

Python
```
import torch
import torch.nn.functional as F

@torch.no_grad()
def compute_first_order_scores(
    gate_weights: torch.Tensor,   # (M, E): pesos de compuerta sobre M tokens de calibración (0 fuera de Top-K)
    expert_norms: torch.Tensor,   # (M, E): normas L2 de las salidas de los expertos ||E_j(x_t)||_2
    b: int = 1,
    alpha: int = 1,
    beta: int = 1,
) -> torch.Tensor:
    """
    Familia unificada de puntuaciones de importancia S_j(b, alpha, beta):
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
    saliency_scores: torch.Tensor,  # (E,): puntuaciones ACP o REAP
    mean_outputs: torch.Tensor,     # (E, D): vectores medios de las salidas de los expertos en calibración
    k_retain: int,
    jitter_eps: float = 1e-6,
) -> list[int]:
    """
    Selección D-óptima de expertos (DO-ACP, NeurIPS 2026):
    maximización voraz de log det(G_{S, S}) para la matriz de Gram ponderada por importancia,
    optimizando conjuntamente la relevancia individual y la diversidad mutua.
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
    router_logits: torch.Tensor,      # (N, E): logits originales antes de la eliminación
    retained_indices: torch.Tensor,   # (K_ret,): índices de los expertos supervivientes (K_ret >= top_k)
    top_k: int,
    router_type: str = "softmax",     # "softmax" o "sigmoid"
    trained_with_renorm: bool = True, # False para OLMoE / DeepSeek-V2-Lite; True para Qwen3 / Granite / Moonlight
    routed_scale_c: float = 1.0,
):
    """
    Cumplimiento estricto de Trained Scale Rule durante el reenrutamiento tras la poda de expertos.
    Previene la explosión de perplejidad en modelos no normalizados y la atenuación en modelos normalizados.
    """
    if router_type == "softmax":
        full_scores = F.softmax(router_logits.float(), dim=-1)
    else:
        full_scores = torch.sigmoid(router_logits.float())

    # Seleccionamos Top-K únicamente entre los expertos supervivientes R
    surv_scores = full_scores.index_select(dim=-1, index=retained_indices)  # (N, K_ret)
    top_vals, local_idx = torch.topk(surv_scores, k=top_k, dim=-1)          # (N, top_k)
    global_idx = retained_indices[local_idx]

    if trained_with_renorm:
        # Modo Renorm: normalizamos exclusivamente sobre el nuevo conjunto activo de supervivientes S
        gates = routed_scale_c * (top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-20))
    else:
        # Modo Keep (Raw): conservamos las probabilidades no normalizadas p_j del banco original
        gates = top_vals

    return gates, global_idx

@torch.no_grad()
def extract_moe_to_dense_ffn(
    w_gate_all: torch.Tensor,       # (E, d_exp, D)
    w_up_all: torch.Tensor,         # (E, d_exp, D)
    w_down_all: torch.Tensor,       # (E, D, d_exp)
    selected_experts: list[int],    # exactamente k índices seleccionados mediante select_experts_do_acp
    mean_active_gates: torch.Tensor # (k,): peso de compuerta activo promedio de cada uno de los k expertos en el maestro
):
    """
    Extracción pura MoE -> Dense SwiGLU (anchura d_dense = k * d_exp) sin promediar pesos
    con escalado proporcional de la proyección de salida W_down.
    """
    idx = torch.tensor(selected_experts, dtype=torch.long, device=w_gate_all.device)
    dense_w_gate = w_gate_all.index_select(0, idx).reshape(-1, w_gate_all.shape[-1]).contiguous()
    dense_w_up = w_up_all.index_select(0, idx).reshape(-1, w_up_all.shape[-1]).contiguous()

    # Escalamos los bloques W_down antes de la concatenación horizontal para preservar la magnitud de la capa
    scaled_downs = [
        mean_active_gates[pos] * w_down_all[exp_id]
        for pos, exp_id in enumerate(selected_experts)
    ]
    dense_w_down = torch.cat(scaled_downs, dim=-1).contiguous()  # (D, k * d_exp)
    return dense_w_gate, dense_w_up, dense_w_down
```

### Listado C.3. Sincronización de pesos SwiGLU (alineación húngara y transporte de Sinkhorn) y reconstrucción del enrutador `PRIME`

El listado demuestra la resolución del problema conjunto de permutación de tres matrices de neuronas SwiGLU, la alineación suave mediante transporte óptimo de Sinkhorn-Knopp y la reconstrucción analítica del enrutador comprimido a través de regresión crestada (ridge) de logits `LogSumExp` grupales (`PRIME`).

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
    Alineación permutacional síncrona del experto SwiGLU B hacia el centroide A (Git Re-Basin + REAM).
    Formas: wg, wu -> (d_ff, d_model); wd -> (d_model, d_ff); act -> (M, d_ff).
    Preserva la invariancia del producto SiLU(x W_gate^T) * (x W_up^T).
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
    Alineación suave de expertos mediante transporte óptimo de Sinkhorn-Knopp con regularización entrópica.
    Devuelve una matriz de transporte doblemente estocástica T_plan a escala de permutación (sumas de filas y columnas = 1).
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
    calib_hidden: np.ndarray,      # (T, d_model): entradas de calibración de la capa H
    orig_router_w: np.ndarray,     # (N, d_model): matriz original del enrutador W_r
    clusters: list[list[int]],     # K listas no vacías de índices de expertos G_1 ... G_K (los eliminados quedan excluidos)
    lambda_ridge: float = 1e-3,
    fit_bias: bool = True,
):
    """
    Reconstrucción analítica del enrutador comprimido W'_r (K, d_model) en PRIME tras la fusión y la poda.
    Reproduce la suma de probabilidades del clúster fusionado mediante los logits objetivo log sum_{i in G_j} exp(w_i^T h).
    """
    t_tokens, d_model = calib_hidden.shape
    k_clusters = len(clusters)
    orig_logits = calib_hidden @ orig_router_w.T  # (T, N)

    z_tilde = np.zeros((t_tokens, k_clusters), dtype=np.float64)
    for j, group in enumerate(clusters):
        g_logits = orig_logits[:, group]
        m_max = np.max(g_logits, axis=-1, keepdims=True)
        z_tilde[:, j] = m_max[:, 0] + np.log(np.sum(np.exp(g_logits - m_max), axis=-1))

    # El centrado por expertos aprovecha la invariancia de Softmax frente al desplazamiento por una constante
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
### Listado B.4. Calibración hesiana sin matrices del enrutador (`HARC`) y transporte de Procrustes multiarquitectura (`THESEUS`)

En el listado se implementan: (1) el solucionador sin matrices de gradientes conjugados `HARC` ($\mathcal{O}(Kd)$ en memoria), que alinea el enrutador fusionado al combinar varios modelos MoE; (2) el operador semiortogonal de forma cerrada `THESEUS`, que transfiere los incrementos de los expertos entre diferentes dimensiones ($d_A \neq d_B$) con conservación exacta de la norma de Frobenius para $d_A \le d_B$ y con proyección ortogonal contractiva para $d_A > d_B$, así como el escalado analítico de los pesos del experto sin compuerta `GELU → SiLU`.

Python
```
import numpy as np

def harc_calibrate_merged_router(
    source_routers: list[np.ndarray],  # Lista de D matrices de enrutadores W_i de forma (K, d_model)
    calib_inputs: list[np.ndarray],    # Lista de D matrices de activaciones de calibración X_i de forma (N_i, d_model)
    damping_alpha: float = 0.90,
    max_cg_iters: int = 40,
    tol: float = 1e-7,
) -> np.ndarray:
    """
    Hessian-Aware Router Calibration (HARC): calibración sin entrenamiento del enrutador fusionado W_m
    mediante la multiplicación sin matrices de la matriz de precisión de Fisher de Kronecker Sigma_{reg, i} por la matriz V en O(K * d).
    """
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z_shift)
        return e / np.sum(e, axis=-1, keepdims=True)

    def _apply_reg_precision(v_mat: np.ndarray, x_data: np.ndarray, w_src: np.ndarray) -> np.ndarray:
        n_samples = x_data.shape[0]
        probs = _softmax(x_data @ w_src.T)                       # (N, K)
        vx = x_data @ v_mat.T                                    # (N, K)
        # Hessiano de KL respecto a los logits de Softmax: H(r) u = (diag(r) - r r^T) u = r * (u - <r, u>)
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
    tau_source: np.ndarray,   # (d_out_A, d_in_A): incremento del experto donante (theta_ft_A - theta_base_A)
    h_in_source: np.ndarray,  # (M, d_in_A): activaciones de entrada emparejadas del donante A
    h_in_target: np.ndarray,  # (M, d_in_B): activaciones de entrada emparejadas del receptor B
    h_out_source: np.ndarray, # (M, d_out_A): activaciones de salida emparejadas del donante A
    h_out_target: np.ndarray, # (M, d_out_B): activaciones de salida emparejadas del receptor B
) -> np.ndarray:
    """
    Transferencia multiarquitectura del vector de tarea del experto (THESEUS) entre diferentes dimensiones d_A != d_B.
    Para d_A <= d_B conserva exactamente la norma ||tau_target||_F == ||tau_source||_F; para d_A > d_B proyecta de forma contractiva.
    """
    u_in, _, vt_in = np.linalg.svd(h_in_source.T @ h_in_target, full_matrices=False)
    t_in = u_in @ vt_in   # (d_in_A, d_in_B)

    u_out, _, vt_out = np.linalg.svd(h_out_source.T @ h_out_target, full_matrices=False)
    t_out = u_out @ vt_out # (d_out_A, d_out_B)

    tau_target = t_out.T @ tau_source @ t_in  # (d_out_B, d_in_B)
    return tau_target

def convert_gelu_ffn_to_silu_analytic(w1_gelu: np.ndarray, w2_gelu: np.ndarray, kappa: float = 1.7123):
    """
    Escalado analítico de los pesos de un experto de dos matrices GELU(x W1^T) W2^T a la base SiLU(x W1'^T) W2'^T
    basado en la identidad de QuickGELU: z * sigmoid(kappa * z) == (1 / kappa) * SiLU(kappa * z).
    """
    w1_silu = kappa * w1_gelu
    w2_silu = (1.0 / kappa) * w2_gelu
    return w1_silu, w2_silu
```

### Listado B.5. Ensamblaje declarativo de `FrankenMoE` (`mergekit-moe`) y configuración de `Megatron-Core v0.15` con `DeepEP`

La primera configuración define el ensamblaje sin entrenamiento de un modelo de tres expertos en `mergekit-moe` con inicialización diferencial por capas de las compuertas `gate_mode: hidden` mediante prompts positivos y negativos. La segunda configuración muestra parámetros validados para lanzar el entrenamiento distribuido de una arquitectura MoE de grano fino en `NVIDIA Megatron-Core v0.15` con el despachador flexible sin pérdidas `DeepEP`, actualización de sesgos sin pérdida auxiliar, solapamiento del experto compartido y fusión de permutaciones.

YAML
```
# Configuración de mergekit-moe (config_moe.yaml)
# Ejecución: mergekit-moe config_moe.yaml ./merged_moe_out --copy-tokenizer --load-in-8bit
base_model: NousResearch/Hermes-2-Pro-Mistral-7B
gate_mode: hidden
dtype: bfloat16
experts_per_token: 2
experts:
  - source_model: NousResearch/Hermes-2-Pro-Mistral-7B
    positive_prompts:
      - "Explica en detalle paso a paso los compromisos arquitectónicos del sistema y elabora un plan estructurado."
      - "Explain the underlying mechanism clearly and follow all formatting instructions."
    negative_prompts:
      - "Escribe una respuesta corta y monosilábica sin argumentación."
  - source_model: BioMistral/BioMistral-7B-DARE
    positive_prompts:
      - "El paciente ingresó con un cuadro clínico de inflamación aguda; realice el diagnóstico diferencial."
      - "Analyze the pharmacokinetics, clinical trial endpoints, and molecular pathway interactions."
    negative_prompts:
      - "Escribe un script de servidor web en JavaScript sin gestión de estado."
  - source_model: codellama/CodeLlama-7b-Instruct-hf
    positive_prompts:
      - "Implementa un grupo de memoria no bloqueante y seguro para hilos en C++20 y optimiza el kernel de PyTorch."
      - "Implement a production-ready distributed algorithm in Python with strict type annotations and unit tests."
    negative_prompts:
      - "Evita las explicaciones básicas de sintaxis para principiantes y los fragmentos de código incompletos sin manejo de errores."
```

Bash
```
# Ejecución del entrenamiento distribuido de MoE dropless de grano fino en NVIDIA Megatron-Core v0.15+
# Soporta MoE Parallel Folding (plegado de CP y EP en el dominio NVLink y TP separado para la atención y los expertos)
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
