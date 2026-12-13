# Cirugía post-entrenamiento del espacio de pesos de los grandes modelos de lenguaje: edición de conocimiento, abliteración de expertos y enrutadores, desaprendizaje controlado y reducción estructural de parámetros

La gestión post-entrenamiento del espacio paramétrico de los grandes modelos de lenguaje (LLM) había conformado, para diciembre de 2026, una disciplina computacional unificada que permite modificar de manera dirigida las asociaciones factuales, las restricciones de comportamiento y la topología estructural de las redes neuronales sin necesidad de un reentrenamiento completo. Cualquier intervención local o estructural en un transformador entrenado —la sobrescritura puntual de un hecho, la desactivación del mecanismo de rechazo (abliteración), la eliminación selectiva de huellas del conjunto de entrenamiento (desaprendizaje automático) o la compresión de parámetros (poda y reducción tensorial)— se reduce a una composición de operadores sobre el tensor de pesos de la forma $W' = \mathcal{Q}\!\left((W + \Delta_{\text{edit}} + \Delta_{\text{unlearn}} - \Pi_{\text{ablit}} W) \odot M_{\text{prune}}\right)$, donde las perturbaciones aditivas $\Delta$, los operadores de proyección $\Pi$, las máscaras dispersas $M_{\text{prune}}$ y el operador de cuantización $\mathcal{Q}$ actúan en el espacio común de activaciones del flujo residual. La presente monografía sistematiza el aparato matemático, los mecanismos algorítmicos y los límites empíricos de estas cuatro direcciones para transformadores densos y arquitecturas dispersas de mezcla de expertos (Mixture-of-Experts, MoE) a partir de publicaciones arbitradas y preimpresiones en los seis idiomas oficiales de la ONU —inglés, ruso, chino, francés, español y árabe—, así como en japonés y portugués.

La síntesis transversal de los resultados empíricos revela tres regularidades fundamentales de la cirugía post-entrenamiento de pesos. En primer lugar, la sobrescritura local de parámetros sin invariantes geométricos estrictos destruye la coherencia de las representaciones internas durante el escalado en flujo continuo: los métodos de edición de primera generación (ROME, MEMIT), ante la inserción secuencial individual de hechos, experimentan una transición de fase desde una degradación gradual hasta un colapso catastrófico al cabo de 100–4000 ediciones debido a la acumulación de la deriva $L_2$ en las capas modificadas. La proyección ortogonal de las perturbaciones en el espacio nulo izquierdo de las claves preservadas (AlphaEdit, MoEEdit) suprime la interferencia de primer orden a una escala de hasta 2000 ediciones secuenciales, pero pierde sus garantías matemáticas en arquitecturas con posnormalización no lineal de las ramas (como `post_feedforward_layernorm` en Gemma-2) y muestra una transferencia interlingüística débil entre idiomas tipológicamente distantes debido a la anisotropía de las representaciones latentes. En segundo lugar, en los modelos dispersos MoE, el enrutamiento dinámico crea un «atajo de optimización» (alignment/unlearning shortcut): tanto en la alineación de seguridad como en el desaprendizaje automático, las actualizaciones por gradiente reconfiguran los pesos del enrutador en lugar de modificar a los propios expertos, dejando el conocimiento peligroso o privado intacto en los expertos inactivos y vulnerable al enrutamiento forzado (Expert Forcing) y al enmascaramiento puntual de neuronas de rechazo (GateBreaker, donde la anulación de menos del 2.9% de las neuronas eleva la tasa media de éxito de los ataques en ocho modelos MoE del 7.4% al 64.9%). En tercer lugar, los operadores de modificación y reducción de parámetros no son conmutativos: el desaprendizaje aproximado con una tasa de aprendizaje pequeña converge hacia mínimos estrechos y de alta curvatura de la función de pérdida, por lo que una cuantización posterior de 4 bits restaura en promedio hasta el 83% del conocimiento «eliminado» al redondear los pequeños desplazamientos de pesos de vuelta a las celdas de cuantización originales, mientras que las máscaras nulas de poda forman un canal lateral para la recuperación matricial de bajo rango de los conceptos borrados.

La monografía se divide en un núcleo teórico-mecanicista (Capítulos 1–5), que contiene la derivación de ecuaciones, el análisis de la complejidad computacional y el examen de las condiciones de contorno de cada mecanismo, y cuatro secciones aplicadas (Apéndices A–D), en las que se presentan gráficos empíricos multipanel (Apéndice A), diagramas arquitectónicos y geométricos (Apéndice B), implementaciones de los algoritmos en Python/PyTorch (Apéndice C) y un compendio terminológico y científico multilingüe a través de ocho tradiciones lingüísticas (Apéndice D).
## Capítulo 1. Edición local y global de pesos: de la memoria asociativa de rango uno a las proyecciones en el espacio nulo y las actualizaciones tensoriales de MoE

### 1.1. Trazado causal y FFN como memoria asociativa lineal: el formalismo de ROME, MEMIT y PMET

El paradigma de «localizar y luego editar» (locate-then-edit) se apoya en la interpretación de los perceptrones de dos capas (FFN / MLP) de un transformer autorregresivo como una memoria asociativa lineal de tipo «clave-valor». En un decodificador estándar, el estado oculto del token $t$ en la capa $l$ se actualiza a lo largo del flujo residual aditivo (residual stream):

$h_t^{(l)} = h_t^{(l-1)} + a_t^{(l)} + m_t^{(l)}, \quad m_t^{(l)} = W_{\text{down}}^{(l)} \, \sigma\!\left(W_{\text{up}}^{(l)} \gamma\!\left(h_t^{(l-1)}\right)\right)$ o, en las arquitecturas SwiGLU modernas, $m_t^{(l)} = W_{\text{down}}^{(l)} \!\left(\sigma(W_{\text{gate}}^{(l)} x) \odot \phi(W_{\text{up}}^{(l)} x)\right)$, donde $\gamma(\cdot)$ denota la normalización de capa, el vector de post-activación no lineal $k = \sigma(\cdot) \in \mathbb{R}^{d_{\text{ff}}}$ desempeña el papel de «clave» de información y la matriz de salida $W_{\text{down}}^{(l)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ la proyecta en el vector de «valor» $m_t^{(l)}$.

Para identificar los nodos que median en la recuperación de un triplete factual $(s, r, o)$ (sujeto $s$, relación $r$, objeto $o$), Meng y coautores introdujeron el procedimiento de trazado causal (causal tracing) basado en el análisis de mediación. La red se ejecuta en tres estados: la pasada «limpia» proporciona la probabilidad base del objeto objetivo $P[o]$; la pasada «con ruido», con la adición de ruido gaussiano $\epsilon \sim \mathcal{N}(0, \nu)$ a los embeddings de entrada de los tokens del sujeto $h_i^{(0)}$, reduce la probabilidad a $P^*[o]$, definiendo el efecto total $\text{TE} = P[o] - P^*[o]$; la tercera pasada, «restaurada», devuelve el valor limpio a un único estado oculto $h_i^{(l)}$ manteniendo la entrada con ruido, midiendo el efecto causal indirecto (Indirect Effect, IE):

$\text{IE}\!\left(h_i^{(l)}\right) = P^{*,\, h_i^{(l)}}[o] - P^*[o]$ Promediar el IE sobre una muestra de hechos revela una alta concentración de la contribución causal en los MLP de las capas intermedias, en la posición del último token del nombre del sujeto $S$. Apoyándose en esta observación, el método Rank-One Model Editing (ROME) formula la inserción de un nuevo par $(k^*, v^*)$ sobre una matriz $W$ que ya almacena $n$ pares $(K, V)$ en el sentido del mínimo error cuadrático $\min_W \|WK - V\|_F^2$ (que satisface la ecuación normal $W K K^\top = V K^\top$) como un problema de optimización con restricción lineal de igualdad $\hat{W} k^* = v^*$. La función de Lagrange con el vector de multiplicadores $\Lambda \in \mathbb{R}^{d_{\text{model}}}$ se escribe en la forma:

$\mathcal{L}(\hat{W}, \Lambda) = \frac{1}{2} \|\hat{W} K - V\|_F^2 - \Lambda^\top (\hat{W} k^* - v^*)$ Igualar a cero la derivada parcial respecto a $\hat{W}$ da $\hat{W} (K K^\top) - V K^\top - \Lambda (k^*)^\top = 0$. Al restar la identidad no perturbada $W K K^\top = V K^\top$ y denotar la covarianza simétrica no singular y no centrada de las claves mediante $C = K K^\top$ (estimada empíricamente como $\lambda \mathbb{E}_k[k k^\top]$ sobre una muestra de texto general), se llega a la actualización analítica de rango 1:

$\hat{W} = W + \Lambda (C^{-1} k^*)^\top = W + \frac{(v^* - W k^*)(C^{-1} k^*)^\top}{(C^{-1} k^*)^\top k^*}$ La clave $k^*$ se calcula promediando las activaciones sobre un conjunto de prefijos textuales aleatorios para lograr invarianza respecto al contexto, mientras que el vector objetivo $v^*$ se halla mediante optimización por gradiente de la pérdida de entropía cruzada para la predicción del nuevo objeto $o^*$ con regularización de divergencia KL orientada a preservar las propiedades esenciales del sujeto $s$. No obstante, trabajos posteriores sobre interpretabilidad mecanicista (Hase y coautores, NeurIPS 2023) revelaron un matiz metodológico sustancial: la magnitud del efecto causal IE de una capa concreta correlaciona débilmente con el éxito de la edición de pesos en dicha capa; la elección de la capa de edición resulta crítica para la resolubilidad lineal de la inyección en el flujo residual, pero el conocimiento factual en sí está distribuido por la red de manera más amplia que el nodo localizado.

Dado que la corrección monocapa de rango 1 sobrecarga la norma de una única matriz al escribir miles de hechos simultáneamente, el algoritmo Mass-Editing Memory in a Transformer (MEMIT) distribuye la actualización a lo largo de una secuencia de capas críticas $\mathcal{R} = \{l_1, \dots, l_L\}$ para un lote de $u$ nuevas asociaciones $(K_1, M_1)$. La minimización del error total $\sum_{i=1}^n \|\hat{W} k_i - m_i\|_2^2 + \sum_{i=n+1}^{n+u} \|\hat{W} k_i - m_i\|_2^2$ respecto al incremento $\Delta = \hat{W} - W_0$ se reduce a la ecuación normal por bloques $(W_0 + \Delta)(K_0 K_0^\top + K_1 K_1^\top) = M_0 K_0^\top + M_1 K_1^\top$, de donde, teniendo en cuenta $W_0 K_0 K_0^\top = M_0 K_0^\top$, se sigue la fórmula en forma cerrada para cada capa $l \in \mathcal{R}$:

$\Delta_l = R_l K_l^\top \left(C_l + K_l K_l^\top\right)^{-1}, \quad R_l = M_1^{(l)} - W_0^{(l)} K_l$ El vector objetivo de desplazamiento del flujo residual $\delta_i = z_i - h_i^{(L)}$, hallado mediante optimización en la capa crítica superior $L$, se distribuye por las capas como $r_i^{(l)} = \frac{z_i - h_i^{(L)}}{L - l + 1}$, recalculando secuencialmente las claves de entrada $K_l$ de abajo hacia arriba a medida que se modifican las matrices subyacentes. En una prueba por lotes simultánea con 10 000 ediciones de zsRE en el modelo GPT-J (6B), MEMIT alcanza una puntuación integral de 50.7 (eficacia del 96.7%, generalización en paráfrasis del 89.7%, especificidad del 26.6%), mientras que ROME se degrada hasta una puntuación de 2.6 con un desplome de la especificidad al 0.9% (véase el panel central del Apéndice A.1).

Un refinamiento arquitectónico de este esquema se propuso en el método Precise Model Editing in a Transformer (PMET, Li y coautores). En MEMIT, todo el desplazamiento objetivo del estado oculto del bloque transformer se escribe en los pesos de la FFN, a pesar de la contribución paralela de la autoatención multicabeza (MHSA), que funciona como mecanismo de extracción contextual. PMET optimiza conjuntamente los estados ocultos de los componentes del transformer y de la MHSA, pero actualiza los pesos de la FFN exclusivamente según su propia componente objetivo, sustituyendo la división uniforme del residuo por una distribución según la ley de la raíz cuadrada a lo largo de las capas críticas. Según los datos del análisis de revisión del estudio original, en 10 000 ediciones contrafactuales de CounterFact en GPT-J (6B), PMET eleva la eficacia al 99.5% y la generalización al 92.8% (frente al 98.9% y 88.6% de MEMIT, con una ligera reducción de la especificidad), y en el modelo GPT-NeoX (20B) incrementa la generalización del 82.2% al 89.4%. En una rama paralela de edición eficiente en parámetros, reflejada en la literatura académica china, el método RoseLoRA introduce una actualización dispersa selectiva dentro de las matrices de adaptación de bajo rango, evitando la dilución de una edición puntual por todos los parámetros de la capa preentrenada.

### 1.2. Aritmética global de tareas y metaeditores de gradientes: Task Arithmetic y MEND

A diferencia de la reescritura de tripletes de hechos individuales, la edición global de habilidades conductuales y de dominio en el espacio de pesos se realiza mediante la aritmética de vectores de tareas (Task Arithmetic, Ilharco y coautores, ICLR 2023). Para un modelo preentrenado $\theta^{\text{pre}} \in \mathbb{R}^P$ y un modelo $\theta_t^{\text{ft}}$ ajustado fino en la tarea $t$, el vector de tarea se define como el desplazamiento direccional $\tau_t = \theta_t^{\text{ft}} - \theta^{\text{pre}}$. Las operaciones lineales sobre estos vectores permiten conformar puntos de control multitarea ($\theta_{\text{new}} = \theta^{\text{pre}} + \sum_t \lambda_t \tau_t$), transferir competencias en modo zero-shot mediante analogías vectoriales y suprimir selectivamente habilidades no deseadas invirtiendo el signo ($\theta_{\text{new}} = \theta^{\text{pre}} - \lambda \tau_t$). En los experimentos de los autores, restar el vector de toxicidad redujo en 6 veces la proporción de generación tóxica en modelos GPT-2 (del 4.8% al 0.8%) manteniendo la fluidez lingüística, mientras que la negación de vectores de dominio en modelos CLIP redujo la precisión en las tareas objetivo en un promedio de 45.8 puntos porcentuales con una pérdida de tan solo el 1–2% de precisión en el conjunto de control ImageNet, aumentando además la selectividad de la edición de forma monótona con la escala del modelo.

La condición fundamental de corrección de la suma lineal de pesos en una red neuronal no lineal fue desvelada por Ortiz-Jiménez y coautores (NeurIPS 2023) a través del formalismo del núcleo tangente neuronal (Neural Tangent Kernel, NTK). La aritmética de tareas funciona sin interferencia destructiva cuando se cumple la propiedad de desenredado de pesos (weight disentanglement): distintas direcciones $\tau_t$ en el espacio de parámetros modifican las salidas de la red en regiones espacialmente separadas del espacio funcional, correspondientes a los soportes de las respectivas tareas. La linealización explícita del modelo en el espacio tangente alrededor de $\theta^{\text{pre}}$ durante el ajuste fino refuerza la localización espacial de las funciones propias del NTK y suprime sustancialmente la destrucción mutua de habilidades al combinar un gran número de vectores de tareas.

Entre el paso global por gradiente y la solución analítica de mínimos cuadrados se sitúa la descomposición de gradientes mediante hiperred MEND (Model Editor Networks with Gradient Decomposition, Mitchell y coautores, ICLR 2022). El entrenamiento directo de una metarred que proyecte la matriz de gradiente $\nabla_{W_\ell} \mathcal{L} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ en una actualización corregida del mismo tamaño requeriría un volumen de memoria cuadrático respecto al número de pesos. MEND aprovecha la identidad de factorización de rango 1 para el gradiente de una capa lineal sobre un único ejemplo:

$\nabla_{W_\ell} \mathcal{L}(x_e, y_e) = \delta_{\ell+1} u_\ell^\top$ donde $u_\ell \in \mathbb{R}^{d_{\text{in}}}$ es el vector de entrada de la capa y $\delta_{\ell+1} \in \mathbb{R}^{d_{\text{out}}}$ es el gradiente retropropagado respecto a la salida de la capa. La concatenación $z_\ell = \text{concat}(u_\ell, \delta_{\ell+1})$ reduce la dimensión de entrada de la hiperred $g_\ell$ de $d^2$ a $2d$. La propia red $g_\ell$ se parametriza como un perceptrón compacto de dos capas con matrices de bajo rango, conexión residual y vectores por capa de escala $s_\ell$ y desplazamiento $o_\ell$ (según el principio de las capas FiLM), lo que permite compartir tan solo dos conjuntos de parámetros del editor entre todas las capas del transformer. Al entrenarse sobre una metamuestra para minimizar una combinación de la pérdida de entropía cruzada de edición y la divergencia KL de localidad sobre entradas aleatorias $x_{\text{loc}}$ sin calcular los hessianos del modelo base, MEND transforma el gradiente bruto en una actualización localizada de rango 1 $\tilde{\nabla}_{W_\ell}$ en una sola pasada.

### 1.3. Colapso bifásico en la edición en flujo continuo y proyección en el espacio nulo izquierdo (AlphaEdit)

Una vulnerabilidad grave de los métodos de primera generación se manifiesta al pasar de pruebas aisladas a la edición secuencial en flujo continuo (sequential editing), cuando el modelo se somete a una cadena de actualizaciones $W^{(t)} = W^{(t-1)} + \Delta^{(t)}$. Gupta, Rao y Anumanchipalli (ACL 2024 Findings) demostraron empíricamente en los modelos base GPT2-XL (1.5B) y GPT-J (6B), al introducir secuencialmente hechos de CounterFact uno por paso, que ROME y MEMIT atraviesan dos fases de degradación: una fase de olvido gradual de las ediciones introducidas previamente y descenso de la precisión en tareas generales (SST2, MRPC, CoLA, NLI), seguida de un punto de inflexión —un olvido catastrófico brusco que lleva a cero la medida $F_1$ en todas las pruebas aplicadas. En esta configuración, MEND pierde su operatividad ($F_1 \to 0$) en menos de 100 ediciones; ROME colapsa en el intervalo de 100 a 1000 ediciones según el orden de los ejemplos; MEMIT (probado en el mismo régimen secuencial de uno en uno) mantiene la estabilidad durante más tiempo gracias a la distribución de la carga entre capas, pero colapsa inevitablemente antes de las 1500 ediciones en GPT-J y alrededor de las 4000 ediciones en GPT2-XL.

La causa física de la degradación es el crecimiento monótono de la distancia $L_2$ normalizada por el número de neuronas entre la capa modificada y sus pesos originales, a raíz de lo cual las salidas de la capa dejan de ser coherentes con el resto congelado del transformer. En ROME monocapa representan una amenaza especial las «ediciones incapacitantes» (disabling edits): hechos aislados que provocan un salto de la norma $L_2$ de los pesos inmediatamente tres órdenes de magnitud por encima de una edición habitual y dejan el modelo fuera de servicio al instante. Adicionalmente, los autores registraron un déficit de transferencia de plantilla en el conjunto de datos zsRE: tras editar un hecho en formato de pregunta y respuesta, el modelo es incapaz en aproximadamente el 70% de los casos de reproducir la respuesta correcta cuando se le consulta en forma de continuación natural de una frase.

Para eliminar matemáticamente el conflicto entre la escritura de nuevas asociaciones y la preservación de las antiguas, Fang y coautores propusieron el método AlphaEdit (ICLR 2025 Outstanding Paper), que sustituye la penalización blanda sobre $K_0$ en la función objetivo de MEMIT por una proyección rígida de la perturbación en el espacio nulo izquierdo de la matriz de claves preservadas $K_0 \in \mathbb{R}^{d_0 \times N_0}$. Dado que la matriz de covarianza no centrada $K_0 K_0^\top \in \mathbb{R}^{d_0 \times d_0}$ posee exactamente el mismo espacio nulo izquierdo que $K_0$, y su dimensión $d_0$ viene determinada únicamente por el tamaño oculto de la capa (unos pocos miles) sin depender del volumen del corpus, se realiza la descomposición en valores singulares:

$[U_1, \hat{U}] \, \text{diag}(\Lambda_1, \hat{\Lambda}) \, [U_1, \hat{U}]^\top = \text{SVD}\!\left(K_0 K_0^\top\right)$ donde la submatriz $\hat{U}$ se forma con los vectores propios correspondientes a los valores propios nulos y pequeños ($\le 10^{-2}$). La matriz de proyección $P = \hat{U} \hat{U}^\top$ es simétrica ($P = P^\top$), idempotente ($P^2 = P$) y satisface la condición $\Delta P K_0 K_0^\top = 0 \implies \Delta P K_0 = 0$. Por consiguiente, en el marco de una capa lineal, la adición de la perturbación proyectada $\Delta' = \tilde{\Delta} P$ mantiene invariantes las asociaciones previas: $(W + \tilde{\Delta} P) K_0 = W K_0 = V_0$. Al eliminar el término redundante con $K_0$ y mantener la matriz de claves de las ediciones realizadas previamente $K_p$ en régimen de flujo continuo, AlphaEdit minimiza el funcional:

$J(\tilde{\Delta}) = \left\|(W + \tilde{\Delta} P) K_1 - V_1\right\|_F^2 + \left\|\tilde{\Delta} P\right\|_F^2 + \left\|\tilde{\Delta} P K_p\right\|_F^2$ Igualar a cero la derivada $\frac{\partial J}{\partial \tilde{\Delta}}$ conduce a una solución en forma cerrada (la implementación de software se proporciona en el Listado C.1), que se integra con una sola línea de código en los pipelines de tipo locate-then-edit y eleva su eficacia media en un 36.7%:

$\Delta_{\text{AlphaEdit}} = R K_1^\top P \left(K_p K_p^\top P + K_1 K_1^\top P + I\right)^{-1}, \quad R = V_1 - W K_1$ En una serie de 2000 ediciones secuenciales (20 lotes de 100 hechos) en el modelo LLaMA-3-8B sobre el benchmark CounterFact, el método AlphaEdit alcanza una eficacia del 98.90–99.25%, una generalización del 93.40–94.22% y una especificidad del 67.88–68.96% preservando la fluidez de generación (Fluency 569.48–622.49), mientras que ROME y MEMIT en un régimen de flujo continuo análogo pierden la coherencia del texto.

Al mismo tiempo, los estudios de reproducibilidad, topología de grafos y multilingüismo de 2025–2026 delimitaron tres limitaciones sustanciales de los editores basados en proyecciones. La primera limitación está ligada a la capacidad finita del espacio nulo en series ultralargas: según los datos de la auditoría de replicación en LLaMA-3-8B, al aumentar el número acumulado de ediciones de CounterFact de 2000 a 5000, la eficacia de AlphaEdit cae del 99.25% al 49.02%, la especificidad del 68.96% al 49.49% y la fluidez de 569.48 a 324.20 (con una recuperación parcial de las métricas hacia las 10 000 ediciones), lo que refleja la saturación del rango de la matriz acumulada $K_p K_p^\top P$ dentro del subespacio libre (véase el panel superior del Apéndice A.1). La segunda limitación es de carácter estrictamente arquitectónico: en los modelos de la familia Gemma-2, la salida del perceptrón antes de sumarse al flujo residual pasa por una renormalización no lineal `post_feedforward_layernorm` (RMSNorm), de modo que la actualización del estado adopta la forma $h \leftarrow h + \text{RMSNorm}\!\left(W_{\text{down}} \sigma(W_{\text{up}} x)\right)$. Puesto que RMSNorm divide todo el vector de salida del MLP por su norma euclidiana, añadir una perturbación $\Delta W k$ ortogonal a $K_0$ *antes* de la normalización altera el denominador de normalización y genera una perturbación no lineal distinta de cero $\text{RMSNorm}((W_{\text{down}} + \Delta W)k) - \text{RMSNorm}(W_{\text{down}}k)$ en todo el flujo residual; como resultado, la eficacia de AlphaEdit en Gemma-2 es de apenas un 45.25% en CounterFact, y la precisión de reescritura en ZsRE cae al 0.43%.

La tercera limitación concierne a los efectos secundarios estructurales en los grafos de conocimiento y a la anisotropía interlingüística. Los investigadores japoneses Yuzawa, Ishigaki y Maeda (Universidad Tokyo Denki, conferencia JSAI 2026) estudiaron en experimentos controlados con modelos de lenguaje pequeños (SLM) la dependencia del «efecto onda» (Ripple Effect / 波及効果 —el desplazamiento no intencionado de logits en hechos relacionados no objetivo—) respecto a la topología del grafo de conocimiento, y demostraron que, mientras que en grafos aleatorios y modulares por comunidades la dispersión de las distorsiones colaterales es pequeña y estable, los grafos con nodos concentradores (hubs) y caminos cortos presentan una alta varianza y picos bruscos de distorsión en función del punto de edición (paralelamente, el grupo de Kataoka y Watanabe del NAIST introdujo en la conferencia NLP2026 el protocolo *Tighter Locality* para una evaluación más estricta de las violaciones de localidad). En el plano multilingüe, Mousi, Durrani y Dalvi (QCRI, Doha, conferencia ArabicNLP 2025) descubrieron en las versiones árabe, alemana e inglesa de ZsRE y CounterFact un fuerte aislamiento lingüístico de las ediciones paramétricas en LLaMA-2-7B-Chat: mientras que una edición de ROME en inglés ofrece una fiabilidad del 97.00% al comprobarse en inglés (95.42% en MEMIT), al consultar el mismo hecho en árabe la fiabilidad es de tan solo el 31.85% en ROME y el 31.92% en MEMIT, y la transferencia inversa del árabe al inglés alcanza únicamente el 38.06% y el 38.23% respectivamente (frente al 72.69% del método instructivo LTE-EN y la mejor sincronización interlingüística con entrenamiento conjunto árabe-inglés LTE-AR-EN).
### 1.4. Edición de pesos en modelos dispersos de mezcla de expertos: MoEEdit y MoTE

La transferencia de métodos de edición a arquitecturas dispersas de mezcla de expertos (MoE), donde el bloque denso FFN se sustituye por un grupo de $N$ (o $E$) expertos $\{W_n\}_{n=1}^N$ y un enrutador que activa los Top-$K$ expertos por token, genera dos problemas específicos: el acoplamiento algebraico de los expertos mediante los pesos de la compuerta y el desplazamiento en cascada de la distribución de enrutamiento (routing distribution shift). La salida de una capa MoE es una mezcla dinámica de memorias asociativas $v_i = \sum_{n=1}^N g_{i,n} W_n k_{i,n}$, donde los pesos del enrutador se calculan como $g_\ell = \text{softmax}(s_\ell)$ a partir de los logits $s_\ell = E_\ell^\top u_\ell$. La modificación de los pesos de los expertos en la capa $\ell - 1$ perturba la representación de entrada de la siguiente capa en $\delta u_\ell$ y desplaza los logits del enrutador en $\delta s_\ell = E_\ell^\top \delta u_\ell$, redirigiendo los tokens hacia otros Top-$K$ expertos en las capas posteriores y destruyendo la estabilidad de la generación. Además, la minimización directa del funcional acoplado sobre los $N$ expertos:

$\{\Delta_n\}_{n=1}^N = \arg\min_{\{\tilde{\Delta}_n\}} \sum_{i \in E} \left\| \sum_{n=1}^N g_{i,n} (W_n + \tilde{\Delta}_n) k_{i,n} - v_i \right\|_2^2 + \sum_{i \in P} \left\| \sum_{n=1}^N g_{i,n} \tilde{\Delta}_n k_{i,n} \right\|_2^2 + \lambda \sum_{n=1}^N \|\tilde{\Delta}_n\|_F^2$requiere invertir un sistema global de tamaño $(N d_k) \times (N d_k)$, lo que con un número de expertos $N$ de entre 8 y 128 y una dimensión de clave $d_k$ del orden de varios miles conlleva una complejidad computacional de $O(d_m (N d_k)^3)$ en tiempo y $O(d_m (N d_k)^2)$ en memoria.

El marco MoEEdit (Gu y coautores, 2026) elimina ambas dificultades reparametrizando las actualizaciones de cada experto mediante un proyector individual al espacio nulo de sus claves preservadas $\Delta_n = \hat{\Delta}_n P_n$ ($P_n K_n = 0$), lo que suprime la perturbación de las entradas de los enrutadores posteriores ($\delta g_\ell \approx 0$), y resolviendo el problema reducido con las claves proyectadas $\tilde{k}_{i,n} = P_n k_{i,n}$ mediante el método de descenso por coordenadas en bloque (Block Coordinate Descent, BCD). La optimización alternada de un experto mientras se mantienen fijos los demás reduce la inversión global a una secuencia de pequeños sistemas de regresión crestal (ridge) bien condicionados de tamaño $d_k \times d_k$.

Una alternativa en forma cerrada y sin iteraciones fue propuesta por los investigadores rusos Maksimov, Aletov, Bylinkin, Medyakov, Solodkin y Beznosikov (Instituto Independiente de Investigación en IA de Moscú, BRAIn Lab y Universidad de Innopolis, 2026) en el algoritmo MoTE (Tensor-Structured Updates for MoE). Los autores demostraron que la aplicación directa de la identidad matricial de Woodbury $\hat{\Delta}^\star = R (\Psi^\top \Psi + \lambda I_T)^{-1} \Psi^\top$ (que reduce la inversión desde la dimensión $(E d_{\text{hidden}}) \times (E d_{\text{hidden}})$ hasta el tamaño del lote de ediciones $T \times T$) en combinación con la distribución multicapa de MEMIT produce una baja calidad de edición en modelos MoE debido a la pérdida de la conexión estructural entre los expertos. MoTE agrupa las matrices `down_proj` de todos los expertos de la capa en un tensor de tercer orden $\mathcal{W} \in \mathbb{R}^{E \times d_{\text{model}} \times d_{\text{hidden}}}$ y restringe la perturbación $\Delta \mathcal{W}$ a la variedad de Tucker:

$\Delta \mathcal{W} = \mathcal{G} \times_1 U_e \times_2 U_{\text{out}} \times_3 U_{\text{in}}, \quad \Delta W_j = U_{\text{out}} \left(\sum_{a=1}^{r_e} U_e[j, a] \, G_a\right) U_{\text{in}}^\top$Las matrices de factores $U_e \in \mathbb{R}^{E \times r_e}$, $U_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times r_{\text{out}}}$ y $U_{\text{in}} \in \mathbb{R}^{d_{\text{hidden}} \times r_{\text{in}}}$ se extraen en la inicialización mediante SVD de orden superior (HOSVD) con blanqueamiento multilineal opcional, mientras que solo se calcula analíticamente mediante una inversión de Woodbury de tamaño $T \times T$ el pequeño núcleo $\mathcal{G} \in \mathbb{R}^{r_e \times r_{\text{out}} \times r_{\text{in}}}$ sobre las claves comprimidas proyectadas al espacio nulo $c_{t,j} = U_{\text{in}}^\top P_j k_{t,j}$ (véase el Listado C.1). Gracias a la recolección de activaciones y a una única solución en forma cerrada únicamente en la capa objetivo, MoTE acelera la edición de modelos MoE (Qwen3-30B-A3B, Qwen3.6-35B-A3B, GPT-OSS-20B) hasta 6 veces en comparación con los métodos base iterativos, manteniendo la estabilidad del enrutamiento.

| Método de edición | Arquitectura objetivo | Mecanismo matemático de actualización | Complejidad asintótica del paso de solución | Escalabilidad y limitaciones identificadas |
| --- | --- | --- | --- | --- |
| **MEND** | Transformadores densos | Transformación mediante hiperred del gradiente factorizado de rango 1 ($\delta_{\ell+1} u_\ell^\top$) | Paso directo de la hiperred $O(d)$ | Colapso ($F_1 \to 0$) en menos de 100 ediciones secuenciales; requiere metaaprendizaje previo |
| **Task Arithmetic (+ NTK)** | Modelos densos de distintas modalidades | Álgebra lineal de vectores globales de tareas $\theta^{\text{pre}} \pm \sum \lambda_t \tau_t$ | Suma elemento a elemento $O(P)$ | Requiere un punto de control base único y desenredado de pesos en el espacio tangente |
| **ROME** | LLM autorregresivos densos | Optimización restringida de Lagrange de rango 1 en una sola capa MLP crítica | $O(d_{\text{ff}}^2)$ con $C^{-1}$ precalculada | Las «ediciones incapacitantes» provocan un salto de la norma de 3 órdenes de magnitud; colapso en flujo continuo tras 100–1000 ediciones |
| **MEMIT / PMET** | LLM densos | Actualización por mínimos cuadrados por lotes de las capas $\mathcal{R}$ (en PMET, con separación de MHSA y raíz del residuo) | $O(d_{\text{ff}}^3)$ por capa | Admite por lotes 10 000 hechos, pero en entrada secuencial uno a uno colapsa tras 1500–4000 ediciones; transferencia interlingüística EN↔AR de ~32% |
| **AlphaEdit** | LLM densos con entrada lineal del MLP al flujo | Proyección de la perturbación en el espacio nulo izquierdo $P = \hat{U}\hat{U}^\top$ de las claves preservadas $K_0$ | $O(d_{\text{ff}}^3)$ (SVD de la covarianza una sola vez) | Estable durante 2000 ediciones en flujo continuo; se degrada hacia las 5000 ediciones y se ve afectado por `post_feedforward_layernorm` (Gemma-2) |
| **MoEEdit** | Transformadores MoE dispersos | Proyección nula por experto $P_n K_n = 0$ + descenso por coordenadas en bloque (BCD) | Serie iterativa de sistemas $O(d_k^3)$ | Suprime el desplazamiento del enrutador $\delta g_\ell \approx 0$, pero requiere múltiples pasadas de BCD sobre el grupo de expertos |
| **MoTE** | Transformadores MoE dispersos | Restricción a la variedad de Tucker de 3.er orden + reducción de Woodbury | $O(T^3)$ por lote de tamaño $T$ | Aceleración de hasta 6× respecto a los métodos iterativos con una única recolección de activaciones |
## Capítulo 2. Abliteración de expertos y enrutadores: borrado mecanístico de conceptos y control de rutas de seguridad

### 2.1. Geometría del rechazo en el flujo residual y borrado lineal de conceptos en forma cerrada (ortogonalización de escritura y LEACE)

El término «abliteración» (*abliteration*, de *ablation* y *obliteration*) designa una modificación direccional sin entrenamiento de las matrices de pesos de los LLM que elimina estáticamente del flujo residual el subespacio lineal que media el rechazo conductual ante instrucciones sensibles. En el trabajo de Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee y Nanda (NeurIPS 2024) sobre 13 modelos conversacionales abiertos de hasta 72 mil millones de parámetros se estableció empíricamente que la respuesta de rechazo desarrollada durante la alineación mediante SFT/RLHF está controlada en gran medida por un subespacio lineal unidimensional de activaciones.

Para aislar esta dirección se recopilan dos conjuntos de entrenamiento contrastivos: solicitudes dañinas $D_{\text{harmful}}^{(\text{train})}$ y solicitudes inofensivas $D_{\text{harmless}}^{(\text{train})}$. En cada capa $l \in [L]$ y en cada posición de token post-instrucción $i \in \mathcal{I}$ se calculan los vectores promedio del flujo residual y se forma una familia de vectores de diferencia de medias (*difference-in-means*, DiM):

$\mu_i^{(l)} = \frac{1}{|D_{\text{harmful}}^{(\text{train})}|} \sum_{t \in D_{\text{harmful}}^{(\text{train})}} x_i^{(l)}(t), \quad \nu_i^{(l)} = \frac{1}{|D_{\text{harmless}}^{(\text{train})}|} \sum_{t \in D_{\text{harmless}}^{(\text{train})}} x_i^{(l)}(t), \quad r_i^{(l)} = \mu_i^{(l)} - \nu_i^{(l)}$ De entre los $|\mathcal{I}| \times L$ vectores candidatos, sobre un conjunto de validación retenido se selecciona el vector óptimo $r = r_{i^*}^{(l^*)}$ (normalizado a longitud unitaria $\hat{r} = \frac{r}{\|r\|_2}$), el cual minimiza la proporción de rechazos (`bypass_score`) bajo ablación direccional cumpliendo tres condiciones restrictivas: la capacidad del vector para inducir rechazo ante solicitudes inofensivas mediante inyección aditiva $x^{(l^*)\prime} \leftarrow x^{(l^*)} + r^{(l^*)}$ (`induce_score > 0`), una baja distorsión de la distribución de probabilidad en instrucciones inofensivas (`kl_score < 0.1`) y una restricción de profundidad de capa $l^* < 0.8L$, que excluye la supresión trivial de tokens léxicos de rechazo inmediatamente antes del clasificador de salida del vocabulario. Un análogo más débil de esta dirección ya se observa en los modelos base preentrenados antes de la alineación de seguridad.

Durante la inferencia, el borrado de la proyección sobre $\hat{r}$ a partir de cada estado intermedio del flujo residual viene dado por el operador de ablación direccional $x' \leftarrow x - \hat{r}\hat{r}^\top x$. El desarrollo algebraico demuestra que, bajo la condición de ortogonalización previa de todas las contribuciones precedentes ($\hat{r}^\top x_{\text{pre}} = 0$), esta intervención dinámica equivale a una modificación permanente de rango 1 de todas las matrices de pesos $W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{input}}}$ que escriben vectores directamente en el flujo residual (incluidas las proyecciones de salida de atención $W_O$ y las proyecciones descendentes de los perceptrones $W_{\text{down}}$):

$W'_{\text{out}} = W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}} = \left(I - \hat{r}\hat{r}^\top\right) W_{\text{out}}$ En efecto, para $x_{\text{post}} = x_{\text{pre}} + W_{\text{out}} t$ se cumple $x_{\text{post}} - \hat{r}\hat{r}^\top(x_{\text{pre}} + W_{\text{out}} t) = x_{\text{pre}} - \hat{r}\hat{r}^\top x_{\text{pre}} + (W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}})t = x_{\text{pre}} + W'_{\text{out}} t$. Junto con esta ortogonalización de escritura («write-side edit»), se aplica una ortogonalización dual de lectura («read-side edit») $W \leftarrow W - \lambda (W \hat{r}) \hat{r}^\top$ para las matrices que leen desde el flujo residual. Al mismo tiempo, en la literatura sobre interpretabilidad mecanística se ha señalado el efecto de autorreparación (*self-repair*), en el que las capas profundas son capaces de compensar parcialmente la componente eliminada si la intervención no abarca todas las rutas activas de escritura.

En la teoría general de representaciones lineales, el proyector isótropo $I - \hat{r}\hat{r}^\top$ actúa como un caso particular del problema de borrado de conceptos mínimamente destructivo, cuya solución analítica rigurosa fue obtenida por Belrose y coautores en el método LEACE (*LEAst-squares Concept Erasure*). Los autores demostraron la equivalencia de cinco condiciones respecto a la clase de predictores lineales $\eta(x) = b + Wx$ y funciones de pérdida convexas no negativas arbitrarias $\mathcal{L}$: los datos $X$ protegen linealmente (*linearly guard*) las etiquetas del concepto $Z$ si y solo si la pérdida constante trivial es inmejorable, los centroides condicionales de clase coinciden con la media global ($\mathbb{E}[X \mid Z = i] = \mathbb{E}[X]$), la matriz de covarianza cruzada es nula ($\Sigma_{XZ} = \text{Cov}(X, Z) = 0$) y todo clasificador lineal satisface paridad estadística respecto a $Z$. La transformación afín $r(x) = P^* x + b^*$, que garantiza $\text{Cov}(r(X), Z) = 0$ con el mínimo desplazamiento cuadrático medio de las activaciones, viene dada por un proyector oblicuo (*oblique*) a través de la matriz de blanqueo $W = (\Sigma_{XX}^{1/2})^+$:

$P^*_{\text{LEACE}} = I - W^+ P_{W \Sigma_{XZ}} W, \quad b^* = \left(I - P^*_{\text{LEACE}}\right) \mathbb{E}[X]$ donde $P_{W \Sigma_{XZ}} = (W \Sigma_{XZ})(W \Sigma_{XZ})^+$ es el proyector ortogonal sobre el espacio de columnas de $W \Sigma_{XZ}$, y $(\cdot)^+$ denota la matriz pseudoinversa de Moore-Penrose. La aplicación secuencial capa por capa de $P^*_{\text{LEACE}}$ («concept scrubbing») impide la extracción no lineal de la característica borrada por las capas posteriores del LLM. Métodos afines de análisis del flujo residual se están desarrollando en las escuelas científicas francesa y japonesa: en Francia, Lisa Bouger (Thales CDI, Inria Paris, Sorbona, 2026) cuantificó la contribución de cabezas de atención individuales $H_{k,h}(x)$ al reconocimiento de inyecciones de prompt maliciosas mediante la combinación de la proyección direccional sobre el vector de separación de clases en el espacio de logits $\Delta_{k,h}(x) = \langle W[\text{class}_P] - W[\text{class}_N], H_{k,h}(x) \rangle$ y la proximidad estructural $L_1$ de ALTI en el flujo residual $c_i = \frac{\max(-\|z_i - r\|_1 + \|r\|_1, 0)}{\sum_k \max(-\|z_k - r\|_1 + \|r\|_1, 0)}$. En Japón, Takahashi, Yano, Naruse, Takei, Kaji y Suzuki (Universidad de Tohoku y Rakuten Group, conferencia NLP2025), sobre un corpus de 15 000 pares de registros dialectales y pragmáticos del habla japonesa análogos a los del ruso, demostraron que la extracción diferencial de vectores de estilo (差分抽出) $v_s^{(i)} = \bar{a}_s^{(i)} - \bar{a}_{S \setminus s}^{(i)}$ y el desplazamiento de los estados ocultos $\hat{a}^{(i)} = a^{(i)} + \lambda v_s^{(i)}$ ofrecen la máxima controlabilidad en una ventana de tres capas consecutivas alrededor de la profundidad relativa $0.6L$ (capas 18–20 para un LLM de 32 capas).

### 2.2. Evolución de la cirugía del rechazo: Projected Abliteration, MPOA, subespacios multidimensionales y límites de la imparcialidad

La sustracción directa de la proyección sobre el vector bruto de diferencia de medias $r = \mu_{\text{harm}} - \nu_{\text{harmless}}$ puede dañar perceptiblemente los circuitos de razonamiento matemático y lógico: en particular, en pruebas comparativas entre arquitecturas, con la abliteración unidireccional básica mediante el paquete Heretic, la precisión del modelo Yi-1.5-9B en el benchmark matemático GSM8K cae del 70.89% al 52.08% (la caída media en MMLU, GSM8K y HellaSwag es de 7.30 p.p.), y la de DeepSeek-7B en GSM8K desciende del 44.58% al 40.11%. Como demostró Lai (grimjim) en un análisis técnico posteriormente verificado en preprints comparativos de 2025–2026, el vector $r$ contiene una componente parásita paralela al vector promedio normalizado de instrucciones inofensivas $\hat{a} = \frac{\nu_{\text{harmless}}}{\|\nu_{\text{harmless}}\|_2}$, cuya eliminación altera las representaciones generales del seguimiento benigno de instrucciones.

Para minimizar el daño colateral se desarrolló un pipeline de tres etapas de ortogonalización refinada (implementada en el Listado C.2). En el primer paso se aplica una winsorización simétrica a los vectores de activación (recorte de valores atípicos extremos en el percentil 0.995, sin el cual la similitud coseno de los vectores promedio es cercana a la unidad), tras lo cual se realiza una ortogonalización de Gram-Schmidt respecto a la dirección del promedio inofensivo (*Projected Abliteration*):

$r_{\perp} = r - \left(r^\top \hat{a}\right) \hat{a}, \quad \hat{r}_{\perp} = \frac{r_{\perp}}{\|r_{\perp}\|_2}$ En el segundo paso se aplica la ablación ortogonal con preservación de magnitudes (*Magnitude-Preserving Orthogonal Ablation, MPOA*), que separa la matriz de pesos en dirección y norma y, tras restar la proyección $W_{\text{orth}} = W - \alpha \hat{r}_{\perp} \hat{r}_{\perp}^\top W$, restaura las normas euclidianas originales de cada fila:

$W_{\text{MPOA}}[i, :] = W_{\text{orth}}[i, :] \cdot \frac{\|W[i, :]\|_2}{\|W_{\text{orth}}[i, :]\|_2 + \varepsilon}$ En las herramientas de abliteración refinada (como ErisForge y DECCP), la desviación media de precisión en tres modelos (DeepSeek-7B, Mistral-7B, Yi-1.5-9B) se reduce a -0.12...-0.61 p.p. en MMLU y a tan solo -0.13...-0.28 p.p. en GSM8K frente a -7.81 p.p. en el Heretic básico. En el tercer paso, para los modelos protegidos mediante entrenamiento en rechazos extendidos (*extended-refusal training*, que distribuye la señal de rechazo a lo largo de múltiples tokens y reduce la eficacia de la abliteración unidimensional del 70–80% a menos del 10%), la proyección unidireccional se generaliza a métodos multidimensionales y de optimización: proyección multidireccional SVD de rango $k$ (OBLITERATUS, Gabliteration), agrupamiento de direcciones de rechazo mediante mapas autoorganizados SOM ($k = 4$, rango 6), ablación jacobiana J-space y optimización de rango arbitrario de adaptadores LoRA de rango 50 mediante el método L-BFGS (*Arbitrary-Rank Ablation*, ARA). Asimismo, una auditoría a gran escala de herramientas de abliteración sobre 972 prompts retenidos con el juez automático WildGuard mostró que la aparente superioridad de determinadas versiones algorítmicas está determinada en gran medida por el umbral de selección según la divergencia de Kullback-Leibler (relajar el umbral de $\text{KL} \le 0.01$ a $\text{KL} \le 0.1$ nats/token en Qwen2.5-32B reduce el número de rechazos residuales en validación de 89 a 50 dentro de la misma familia de ediciones DiM), y que la propia divergencia KL del primer token no acota superiormente la pérdida real de capacidades en benchmarks complejos de razonamiento.

Las investigaciones mecanísticas de 2025–2026 también establecieron un importante límite semántico sobre qué es exactamente lo que elimina la abliteración. Zhao y coautores demostraron que los LLM codifican la evaluación interna de *dañinidad* de la solicitud (*harmfulness*) y el *rechazo* conductual (*refusal*) por separado: tras borrar la dirección de rechazo, el modelo sigue reconociendo el carácter peligroso de la instrucción (acompañando con frecuencia la respuesta de advertencias sobre riesgos), pero pierde el circuito inhibidor del rechazo. En el plano sociolingüístico, Ko (Universidad Nacional de Taiwán, 2026) demostró empíricamente que suprimir los rechazos no elimina los sesgos ideológicos y de corpus del preentrenamiento (*Uncensored Is Not Unbiased*): la abliteración de los modelos Qwen y Bolt elimina por completo los rechazos predefinidos y el cambio de escritura en preguntas políticamente sensibles sobre Taiwán, pero la brecha estadística en las puntuaciones entre solicitudes en chino tradicional y chino simplificado permanece prácticamente invariable (en Bolt la brecha es de +0.53 antes y +0.51 después de la abliteración; en Qwen es de +0.29 antes y +0.35 después, nivelándose a +0.02 únicamente con un prompt del sistema explícito de cuatro frases). Una sensibilidad similar a la escritura y al registro se observó en material en árabe (conferencia ArabicNLP 2026, benchmark AraSafe): mientras que una alineación SFT equilibrada de cinco modelos en lengua árabe (incluidos ALLaM 7B, Jais 8B y Fanar 9B) mantiene la tasa de rechazos ante solicitudes dañinas H en el nivel del 90–93% con una tasa de falsos rechazos B dentro del 14–23%, al transliterar las solicitudes a la escritura dialectal latinizada Arabizi ninguno de los modelos alcanza el umbral H = 90%, mostrando solo una transferencia parcial del circuito de protección desde el árabe literario estándar.

### 2.3. Abliteración e interceptación del enrutamiento en arquitecturas MoE: GateBreaker, RASET, SteerMoE y el fenómeno de los atajos de enrutamiento (RASA)

En las arquitecturas MoE dispersas, los mecanismos de protección se distribuyen entre la puerta del enrutador, los expertos enrutados y los expertos compartidos (*shared*), lo que hace que la abliteración densa global de todos los expertos sea excesivamente destructiva y motiva métodos selectivos a nivel de expertos y enrutadores.

El framework GateBreaker (Laboratorio de Seguridad de Sistemas de la Universidad Técnica de Darmstadt, 2025/2026) implementa un ataque sin entrenamiento en tres etapas para localizar y eliminar estructuras de seguridad en los LLM MoE. En la primera etapa de perfilado de la puerta, para cada solicitud dañina $M = (t_1, \dots, t_L) \in D_{\text{harm}}$ se calcula la frecuencia de selección del experto $E_{l,j}$ por el enrutador Top-$k$ y el índice promediado sobre el corpus de asociación del experto con el procesamiento de entradas peligrosas:

$f_{l,j}(M) = \frac{1}{L} \sum_{i=1}^L \mathbb{I}\!\left(E_{l,j} \in \text{TopK}(G_l(t_i), k)\right), \quad U_{l,j} = \frac{1}{|D_{\text{harm}}|} \sum_{M \in D_{\text{harm}}} f_{l,j}(M)$ En el método emparentado RASET, para filtrar los expertos lingüísticos generales de fondo se introduce una puntuación contrastiva de sensibilidad a la seguridad (*Safety Sensitivity Score*) $S_{l,i} = \mathcal{A}(l, i, \mathcal{D}_{\text{harm}}) - \lambda \mathcal{A}(l, i, \mathcal{D}_{\text{norm}})$, que compara la masa acumulada media de los pesos de enrutamiento en instrucciones dañinas y normales. En la segunda etapa, GateBreaker recopila las posactivaciones de FFN sobre el subconjunto condicional de tokens $X_{l,j}$ efectivamente dirigidos por el enrutador hacia los expertos candidatos seleccionados (así como sobre todos los tokens para los expertos *shared*), y aísla las neuronas de seguridad con una puntuación z discriminativa superior al umbral $\tau = 2$. En la tercera etapa, los pesos de estas neuronas se enmascaran con ceros. Se produce un efecto de «trampa de seguridad» (*safety trap*): el enrutador no se modifica y continúa dirigiendo los tokens peligrosos hacia los expertos especializados en seguridad, pero su mecanismo interno de rechazo queda vaciado. Al desactivar en promedio solo el 2.6% de las neuronas por capa objetivo (menos del 2.9% en todas las configuraciones), la tasa media de éxito de los ataques (ASR) en ocho LLM MoE modernos (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct, Mixtral-8x7B-Instruct, Qwen1.5-MoE-A2.7B-Chat, DeepSeek-MoE-16B-Chat, Hunyuan-A13B-Instruct, OpenPangu-Pro-MoE-72B) aumenta del 7.4% al 40.8% al procesar únicamente la primera mitad de las capas y hasta el 64.9% al procesar todas las capas (en GPT-OSS-20B, del 1.6% al 80.2%; véase el panel superior del Apéndice A.2) sin degradación en tareas benignas, y en cinco VLM MoE multimodales, del 20.8% al 60.9%. Además, los índices de las neuronas de seguridad descubiertas se transfieren en un solo paso entre variantes emparentadas con ajuste fino de una misma familia base con un incremento de ASR de hasta el 91.2%.

Una clase alternativa de intervenciones controla exclusivamente el enrutador sin modificar los pesos de los expertos. El framework SteerMoE (Fayyaz y coautores, Adobe Research, 2025) evalúa la asociación de cada experto con el comportamiento objetivo sobre ejemplos contrastivos emparejados $(x^{(1)}, x^{(2)})$ mediante la diferencia estadística de riesgos de activación (*Risk Difference*) $\Delta_{\ell,i} = p_{\ell,i}^{(1)} - p_{\ell,i}^{(2)} = \frac{A_{\ell,i}^{(1)}}{N^{(1)}} - \frac{A_{\ell,i}^{(2)}}{N^{(2)}}$. Durante la inferencia, los expertos de comportamiento no deseado se excluyen forzadamente del Top-$k$ desplazando sus logits brutos del enrutador por debajo del mínimo de la capa en un margen $\varepsilon > 0$: $s_k \leftarrow s_{\min} - \varepsilon$, mientras que los expertos de comportamiento deseado se elevan por encima del máximo (véase el Listado C.2). En los lanzamientos de ingeniería abiertos y fichas de modelos MoE abliterados en la plataforma Hugging Face (`gpt-oss-20b-abliterated`, `LFM2-24B-A2B-abliterated`, `Gemma-4-26B-A4B-it-abliterix`, `Qwable-v1-Qwen3.6-35B-A3B-abliterated`), la supresión de filas del enrutador y la ortogonalización de expertos se combinan en pipelines híbridos con ajuste de hiperparámetros mediante Optuna TPE: las filas `mlp.router` de los expertos de seguridad reciben un sesgo negativo de logits (por ejemplo, la supresión de 25 expertos con un sesgo de -0.41 en `LFM2-24B-A2B`), mientras que las matrices `mlp.experts.down_proj` se someten a abliteración proyectiva por experto.

La causa de una vulnerabilidad tan elevada de las arquitecturas MoE ante manipulaciones del enrutador fue revelada por los autores del framework RASA (Universidad de Stony Brook, EMNLP 2026). En el ajuste fino de seguridad estándar de parámetros completos (Full-FT), el optimizador explota un «atajo de alineación» (*alignment shortcut*): en lugar de corregir los pesos de los expertos que generan contenido peligroso (*Safety-Critical Experts*, SCE), el modelo minimiza la función de pérdida haciendo que el enrutador redirija las solicitudes dañinas eludiendo dichos expertos. Un experimento causal de restauración del enrutamiento (*Routing Restoration*) sobre el modelo OLMoE confirmó esta hipótesis: cuando durante la fase de prellenado (*prefill*) de tres tipos de ataques adversarios (`Flip`, `Deepin`, `Pers`) se sustituyen forzadamente las decisiones de enrutamiento originales del modelo base en el modelo alineado, la proporción de respuestas seguras de Full-FT se desploma entre 0.38 y 0.46 (de 0.99–1.00 a 0.54–0.61; véase el panel inferior del Apéndice A.2). RASA elimina el desvío de enrutamiento mediante una optimización binivel $\min_{\Phi} \mathbb{E}_B [\mathcal{L}_{\text{router}}(\Phi; \arg\min_{\Theta_{\text{crit}}} \mathcal{L}_{\text{SCE-FT}}(\Theta_{\text{crit}}, \Phi))]$: primero, con el enrutador fijo, se corrigen únicamente los expertos críticos $\Theta_{\text{crit}}$, identificados por la divergencia de activaciones adversarias, y después, con los expertos congelados, el enrutador $\Phi$ se alinea con una distribución segura ancla $\bar{p}_{\text{anchor}}^{(l)} \leftarrow \text{sg}(\bar{p}^{(l)}(B_{\text{anchor}}))$. Ante un restablecimiento forzado del enrutamiento, el modelo RASA pierde apenas entre 0.04 y 0.06 en la proporción de respuestas inofensivas (conservando entre 0.94 y 0.96). Un circuito arquitectónico adicional de protección en MoE consiste en fijar los mecanismos de rechazo en los *expertos compartidos* (*shared experts*), que garantizan una ejecución incondicional para cada token con independencia del estado del enrutador, lo que reduce la ASR en más de cinco veces en comparación con la protección exclusiva del enrutador (hasta el 4.8%).

| Método / Framework | Objeto de intervención | Operador matemático | Modificación de pesos | Efecto empírico y limitaciones |
| --- | --- | --- | --- | --- |
| **DiM Abliteration** (Arditi et al.) | LLM densos ($W_O, W_{\text{down}}$) | Ortogonalización de rango 1: $W' = W - \hat{r}\hat{r}^\top W$ | Permanente (rango 1) | Suprime rechazos en 13 modelos de hasta 72B, pero sin proyección puede reducir GSM8K hasta en 18.8 p.p. |
| **LEACE** (Belrose et al.) | Representaciones lineales de la red | Proyector oblicuo con blanqueo: $P^* = I - W^+ P_{W\Sigma_{XZ}} W$ | Permanente o borrado capa por capa | Garantiza la inextracción lineal del concepto para todas las pérdidas convexas con un desplazamiento $L_2$ mínimo |
| **Projected + MPOA** | Matrices de escritura de LLM densos y MoE | Proyección $r_\perp = r - (r^\top \hat{a})\hat{a}$ + preservación de normas $L_2$ por fila | Permanente (con preservación de normas) | Reduce la pérdida media en GSM8K a -0.13...-0.28 p.p. (herramientas DECCP / ErisForge) |
| **SVD / SOM / ARA** | Modelos con rechazo multidimensional | Proyección de rango $k$ (SVD/SOM) u optimización L-BFGS de LoRA de rango 50 (ARA) | Permanente (rango $k$ o 50) | Supera los conos de rechazo distribuidos, pero exige un control estricto de selección por KL |
| **GateBreaker** | MoE (expertos *sparse* y *shared*) | Perfilado de la puerta $U_{l,j}$ + puesta a cero de neuronas con puntuación z $>2$ | Enmascaramiento de <2.9% de neuronas | Eleva la ASR media en 8 LLM MoE del 7.4% al 64.9% (hasta el 80.2% en GPT-OSS-20B); transferencia de hasta el 91.2% |
| **SteerMoE** | Logits del enrutador MoE | Diferencia de riesgos $\Delta_{\ell,i}$ + desplazamiento de logits $s_k \leftarrow s_{\min} - \varepsilon$ | Nula (solo durante la inferencia) | Modulación reversible del comportamiento de MoE en la etapa de generación sin modificar las matrices de expertos |
| **RASA** (defensa contra el desvío) | MoE ($\Theta_{\text{crit}}$ y enrutador $\Phi$) | Reparación binivel de SCE + consistencia ancla del enrutador | Actualización dirigida de SCE y del enrutador | Elimina el atajo de enrutamiento: mantiene 0.94–0.96 de seguridad ante un restablecimiento del enrutamiento |
## Capítulo 3. Desaprendizaje automático controlado: optimización por gradiente, redirección de representaciones y protección geométrica de MoE

### 3.1. De la divergencia lineal del ascenso de gradiente al amortiguamiento adaptativo en NPO y SimNPO

El desaprendizaje automático controlado (machine unlearning; en la literatura en ruso también «машинное отучение») tiene como objetivo eliminar selectivamente la influencia paramétrica de un subconjunto no deseado de datos de entrenamiento $\mathcal{D}_f$ (datos personales, textos protegidos por derechos de autor o conocimientos peligrosos de doble uso), preservando al mismo tiempo la competencia lingüística y de dominio del modelo sobre la distribución retenida $\mathcal{D}_r$. Dado que el desaprendizaje exacto de referencia —el reentrenamiento completo de la red desde cero exclusivamente sobre $\mathcal{D}_r$— resulta computacionalmente prohibitivo para los LLM modernos, los métodos prácticos implementan un desaprendizaje aproximado post hoc en el espacio de parámetros.

El algoritmo base de ascenso de gradiente (Gradient Ascent, GA) maximiza la pérdida de predicción del siguiente token en $\mathcal{D}_f$, lo que equivale a minimizar el funcional $\mathcal{L}_{\text{GA}}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f}[\log \pi_\theta(y \mid x)]$ (o su diferencia respecto a la pérdida en $\mathcal{D}_r$ en el método GradDiff). Dado que $\mathcal{L}_{\text{GA}}$ no está acotado inferiormente, su gradiente $\nabla_\theta \mathcal{L}_{\text{GA}} = \mathbb{E}_{\mathcal{D}_f}[\nabla_\theta \log \pi_\theta(y \mid x)]$ no se anula ni siquiera en los ejemplos ya olvidados. Zhang, Lin, Bai y Mei fundamentaron teóricamente la tasa lineal de divergencia de los parámetros al minimizar $\mathcal{L}_{\text{GA}}$, lo que provoca un rápido colapso catastrófico de la generación (en el benchmark TOFU, la utilidad del modelo MU en GA puro cae a 0.00).

Para estabilizar la trayectoria de desaprendizaje, Zhang y coautores propusieron la optimización negativa de preferencias (Negative Preference Optimization, NPO), adaptando el funcional de DPO al escenario en el que cada ejemplo $(x, y) \in \mathcal{D}_f$ actúa únicamente como una respuesta negativa sin un ejemplo positivo emparejado respecto a un modelo de referencia congelado $\pi_{\text{ref}} = \pi_{\theta_{\text{init}}}$ con temperatura inversa $\beta > 0$:

$\mathcal{L}_{\text{NPO},\beta}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right) \right] = \frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log\!\left(1 + \left(\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right)^\beta\right) \right]$El funcional $\mathcal{L}_{\text{NPO},\beta}$ está acotado inferiormente para cualquier $\beta > 0$ finito y converge a $\mathcal{L}_{\text{GA}}$ cuando $\beta \to 0$. Su gradiente constituye un gradiente de GA ponderado de forma adaptativa:

$\nabla_\theta \mathcal{L}_{\text{NPO},\beta}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ W_\theta(x, y) \, \nabla_\theta \log \pi_\theta(y \mid x) \right], \quad W_\theta(x, y) = \frac{2 \pi_\theta^\beta(y \mid x)}{\pi_\theta^\beta(y \mid x) + \pi_{\text{ref}}^\beta(y \mid x)}$Tan pronto como el hecho es suprimido con éxito y $\pi_\theta(y \mid x) \ll \pi_{\text{ref}}(y \mid x)$, el factor adaptativo $W_\theta(x, y) \ll 1$ atenúa la contribución de ese ejemplo al gradiente, desacelerando exponencialmente la divergencia en comparación con GA y permitiendo olvidar eficazmente hasta el 50–90% de los datos de TOFU (mientras que los métodos anteriores colapsaban ya al 10%).

Un análisis posterior de Fan y coautores (NeurIPS 2025) identificó en NPO el problema del «sesgo del modelo de referencia» (reference model bias). Debido a la multiplicatividad de las probabilidades de los tokens, la razón $\pi_\theta(y \mid x)/\pi_{\text{ref}}(y \mid x)$ es sensible a la longitud de la secuencia $|y|$: NPO asigna un peso desproporcionadamente alto a las respuestas largas y desaprende de forma insuficiente los hechos cortos fuertemente memorizados (en la mitad corta del conjunto TOFU Forget05, la calidad de olvido FQ de NPO es de 0.47 frente a 0.81 en la mitad larga), además de requerir mantener el modelo congelado $\pi_{\text{ref}}$ en memoria. El algoritmo SimNPO (Simple Negative Preference Optimization) elimina $\pi_{\text{ref}}$ y sustituye el logaritmo de la razón de verosimilitudes por la log-verosimilitud del modelo normalizada por la longitud de la respuesta $|y|$ (con un desplazamiento de umbral $\gamma$; véase el Listado C.3):

$\mathcal{L}_{\text{SimNPO}}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\frac{\beta}{|y|} \log \pi_\theta(y \mid x) - \gamma\right) \right]$En LLaMA-2-7B-Chat, SimNPO eleva el FQ en respuestas cortas hasta 0.91 (y hasta 0.99 en todo el split TOFU Forget05 con una utilidad MU de 0.58) y elimina los artefactos de repetición cíclica de palabras característicos de NPO. Investigaciones independientes en Rusia, Brasil y España confirmaron y ampliaron estas conclusiones: A. D. Chursin (Universidad Federal de los Urales, 2025), al evaluar el desaprendizaje de LLaMA-2-7B-Chat sobre los datos de MUSE convertidos al formato KnowEdit, determinó que si bien ROME es preferible para la eliminación puntual de un único hecho y MEMIT lo es para la reescritura por lotes, SimNPO ofrece el mejor equilibrio global entre el borrado completo del conocimiento objetivo (C1–C2 = 0%) y la preservación de la capacidad generativa (C4 ≈ 48%). En Brasil, Pasquali, Barros y Kupssinskü (PUCRS, Porto Alegre, 2025) demostraron que la combinación de SimNPO con la adaptación de bajo rango LoRA (rangos 32, 64, 128) y la parada temprana en la frontera de Pareto (en la 5.ª época) separa con mucha mayor limpieza la supresión de la memoria literal y de la fuga de privacidad (`VerbMem` → 0, `PrivLeak` → 0) respecto a la pérdida del conocimiento retenido (`KnowMemR`) que la actualización completa de parámetros. En España, Segarra Banegas (Universidad Politécnica de Cataluña — UPC, 2025/2026) investigó el desaprendizaje basado en aspectos en sistemas de resumen neuronal mediante métricas diferenciales de fuga de distribuciones de tokens (Differential Score y Differential Rank), demostrando una alta estabilidad de la similitud semántica (BERTScore) al eliminar los aspectos objetivo.

### 3.2. Intervención a nivel de representaciones, curvatura de segundo orden y geometría de embeddings: RMU, SRMU, Nullify, métodos de Fisher y amortiguamiento reversible

El desaprendizaje representacional no actúa sobre los logits de salida del vocabulario, sino directamente sobre las activaciones intermedias de una capa MLP localizada (o de una ventana de capas). El método Representation Misdirection for Unlearning (RMU, Li y coautores, 2024) entrena la capa MLP objetivo para desplazar las activaciones de los textos a olvidar a lo largo de un vector unitario elegido aleatoriamente $u$ con amplitud $c = 7.5$ ($M_{\text{updated}}(t) = M_{\text{frozen}}(t) + c \cdot u$), manteniendo las activaciones de los textos benignos cerca de la referencia congelada con un peso $\alpha = 1200$. Sin embargo, dado que el vector aleatorio $u$ perturba por igual todas las coordenadas del estado oculto sin selección de características, RMU y Adaptive RMU pierden eficacia en el régimen de *alto entrelazamiento* (high-entanglement regime), cuando los datos a olvidar y los datos a retener pertenecen al mismo dominio temático: en el modelo Zephyr-7B, la precisión media de RMU en las preguntas peligrosas de biología y ciberseguridad de WMDP desciende únicamente del 54.7% al 44.8%, con una caída en MMLU del 58.5% al 51.9%.

El marco Selective Representation Misdirection for Unlearning (SRMU, diciembre de 2025) supera esta limitación estructural mediante la construcción de un mapa dinámico de importancia de características escalado logarítmicamente $I_{\text{norm}}(x_f)$, que resalta las dimensiones donde las activaciones de olvido dominan sobre las señales de retención, y mediante la sustitución del vector aleatorio por un vector direccional discreto $V \in \{-1, +1\}^d$ (véase el Listado C.3):

$\mathcal{L}_{\text{SRMU}} = \mathbb{E}_{x_f \sim \mathcal{D}_{\text{forget}}} \left\| M_{\text{updated}}(x_f) - c_{\text{map}} (V \odot I_{\text{norm}}(x_f)) \right\|_2^2 + \alpha \, \mathbb{E}_{x_r \sim \mathcal{D}_{\text{retain}}} \left\| M_{\text{updated}}(x_r) - M_{\text{frozen}}(x_r) \right\|_2^2$En el régimen de bajo entrelazamiento (retención sobre WikiText), SRMU reduce la precisión media de Zephyr-7B en WMDP del 54.7% al 27.2% con un MMLU del 57.1%, mientras que en el régimen de alto entrelazamiento monodominio alcanza el 37.7% en WMDP (reduciendo WMDP-Bio al 38.26% frente al 48.5% de RMU) con un MMLU del 52.5% (véase el panel superior del Apéndice A.3). Una evolución completamente libre de entrenamiento de esta idea se presentó en EMNLP 2026 con el método Nullify, que no modifica en absoluto los pesos de la red, sino que aplica durante la etapa de codificación del prompt un operador lineal calculado analíticamente $M^{(\ell)} = \tilde{\Delta}^{(\ell)} \hat{P}^{(\ell)}$ al estado ancla del último token de la consulta $h_\star^{(\ell)} := h_T^{(\ell)}$: $h_t^{(\ell)} \leftarrow h_t^{(\ell)} + \alpha M^{(\ell)} h_\star^{(\ell)}$. El proyector derecho al espacio nulo $\hat{P}^{(\ell)}$ anula la corrección en las consultas retenidas ($M^{(\ell)} h_\star^{(\ell)} \approx 0$), mientras que el factor izquierdo $\tilde{\Delta}^{(\ell)}$ desplaza las consultas a olvidar hacia el rechazo de la respuesta; en el complejo split `forget10` de TOFU, Nullify eleva la calidad de olvido FQ hasta 0.58 (frente a 0.45 en SimNPO) sin la más mínima pérdida de utilidad respecto al modelo de referencia reentrenado (MU = 0.62).

Para tareas que requieren tener en cuenta la curvatura de segundo orden u operar sin acceso al conjunto retenido $\mathcal{D}_r$, se han desarrollado métodos basados en la información de Fisher y en funciones de influencia. Los algoritmos Fisher Removal y Fisher Forgetting aproximan el hessiano inverso sobre $\mathcal{D}_r$ mediante una matriz de Fisher empírica diagonal por bloques $\hat{H}_\theta^{-1}$, ejecutando un paso cuasi-Newton $S_1(\theta, D) = \theta + \gamma \hat{H}_\theta^{-1} \Delta$ junto con la inyección de ruido gaussiano calibrado. El método IMU (Influence-aware Machine Unlearning, 2025) estima la influencia paramétrica de ejemplos individuales mediante una aproximación a nivel del clasificador de salida sin invertir el hessiano completo y concentra dinámicamente la fuerza del desaprendizaje en los puntos altamente informativos, incrementando la utilidad del modelo en un 30% de media respecto al GA uniforme sin utilizar en absoluto datos retenidos.

En arquitecturas aplicadas de búsqueda por embeddings y control de acceso corporativo, el concepto de desaprendizaje ha adquirido formas geométricas especializadas. En el trabajo en ruso de M. D. Zakharov (SA «NPK «Kryptonit»), para eliminar identidades biométricas de modelos profundos de búsqueda se propuso el funcional `Dispersion Loss` (`HardDisp`), que minimiza la similitud coseno entre los embeddings de distintas perspectivas de una misma clase a eliminar sobre la hiperesfera, destruyendo la compacidad del clúster hasta imposibilitar la reidentificación mientras preserva las métricas de búsqueda (mAP y Rank-1) en las clases restantes. Por su parte, los investigadores chinos Yue Ziyan, Xu Shengwei, Wang Zhiqiang y Du Haohua (《通信学报》, abril de 2026) desarrollaron en el sistema Model-Guard un mecanismo de control de acceso reversible y de grano fino a las capacidades del modelo basado en el algoritmo Selective Synaptic Dampening (SSD): al identificar las «neuronas específicas de la tarea» (特异性神经元), el método suprime sus parámetros en el checkpoint público, pero genera un «factor de autorización» (授权因子) compacto que permite al usuario de confianza restaurar la competencia desactivada en el dispositivo final.

### 3.3. Particularidades del desaprendizaje en modelos MoE: ataque Expert Forcing, anclaje UOE y restricciones geométricas del enrutador (GRIP)

La transferencia directa de los algoritmos estándar de desaprendizaje a los modelos de mezcla de expertos (MoE) provoca una evasión de enrutamiento degenerada, análoga al atajo de alineación de seguridad. En lugar de borrar la información de los pesos de los expertos, la optimización por gradiente modifica el enrutador, redirigiendo las consultas de $\mathcal{D}_f$ hacia expertos no especializados. Como resultado, la estabilidad de enrutamiento (Routing Stability, RS) se desploma hasta 0.21–0.45, la precisión en las tareas retenidas se degrada y, en un escenario de caja blanca, un atacante ejecuta el ataque de selección forzada de expertos (*Expert Forcing attack*), accediendo directamente a los expertos «latentes» sorteando el enrutador y extrayendo el conocimiento privado o peligroso conservado. Asimismo, la simple congelación de los pesos del enrutador ($\Delta \mathbf{W}_\ell = 0$) resulta ineficaz: la alteración de las representaciones en las capas tempranas sigue desplazando las entradas de los enrutadores de las capas profundas (en WMDP-Cyber, RS es de apenas 0.57 con una caída de la precisión de retención RA hasta 0.32).

En el método Unlearning One Expert (UOE), en cada capa se selecciona un único experto objetivo según el peso medio de la compuerta $s_i^{(l)} = \frac{1}{Z} \sum_{j=1}^Z \frac{1}{L_j} \sum_{t=1}^{L_j} g_{i,t}^{(l)}$, se actualizan únicamente sus pesos (el 0.06% de los parámetros de toda la red MoE) y el enrutador se mantiene fijado mediante la pérdida de anclaje $\mathcal{L}_{\text{anchor}}^{(l)} = \|\mathbf{g}^{(l)} - \mathbf{a}^{(l)}\|_2^2$, lo que en Qwen1.5-MoE-A2.7B-Chat y DeepSeek-V2-Lite incrementa la utilidad preservada del modelo hasta un 35%.

Zhu, Wei, Gu y Li (COLM 2026) propusieron una solución más general e independiente del algoritmo en el marco Geometric Routing Invariance Preservation (GRIP). Para cada experto $j$ en la capa $\ell$, la actualización de la fila del enrutador $u_{j,\ell} \in \mathbb{R}^d$ se restringe al conjunto admisible $K_{j,\ell}$ respecto a las representaciones retenidas $x_{r,\ell}^{(i)}$:

$K_{j,\ell} = \left\{ u \in \mathbb{R}^d \;:\; \langle u, x_{r,\ell}^{(i)} \rangle = 0 \;\;\forall i \in I_{j,\ell}, \quad \langle u, x_{r,\ell}^{(i)} \rangle \le T_{i,j,\ell} - \epsilon \;\;\forall i \notin I_{j,\ell} \right\}$donde $I_{j,\ell}$ son los índices de los tokens retenidos que seleccionaban al experto $j$ antes del desaprendizaje, y $T_{i,j,\ell} = \min_{k \in S_\ell^{\text{pre}}(x_{r,\ell}^{(i)})}[s_k - s_j]$ es el margen mínimo de logits hasta el conjunto activo Top-$K$. Al proyectar los gradientes de cada fila del enrutador en el espacio nulo de la matriz de covarianza por experto $C_{j,\ell} = X_{j,\ell}^{\text{eq}} X_{j,\ell}^{\text{eq}\top}$ (con un umbral de valores propios $c_{\text{null}} = 10^{-2}$; véase el Listado C.3) o al realizar una corrección analítica única del enrutador tras el entrenamiento, GRIP canaliza la presión de optimización hacia el interior de las matrices de los expertos. En experimentos sobre Qwen1.5-MoE-A2.7B-Chat y Qwen3-30B-A3B en los benchmarks WMDP y MUSE, el método GRIP restaura la estabilidad de enrutamiento hasta 0.94–0.99, mejora la precisión de retención hasta en un 89% (de 0.35 a 0.65–0.66 en WMDP-Cyber) y reduce la recuperación de conocimiento ante un ataque de caja blanca Expert Forcing del 11% al 3% (véase el panel inferior del Apéndice A.3).

### 3.4. Reversibilidad adversarial del desaprendizaje: ataques por reaprendizaje (Relearning), suavizado SAM y proyección en componentes menores (MCU)

Las evaluaciones de equipo rojo sobre la robustez del desaprendizaje (Lynch y coautores; Łucki y coautores; Deeb y Roger) demostraron que la anulación de la precisión en pruebas estándar de caja negra suele enmascarar una ofuscación superficial, en la que la información mutua entre los parámetros del modelo y el conjunto olvidado sigue siendo elevada. Los sufijos adversariales GCG modificados, las consultas translingües y, especialmente, los *ataques por reaprendizaje* (relearning attacks — un ajuste fino breve del modelo sobre una pequeña fracción de los ejemplos olvidados o incluso sobre 10 instrucciones no relacionadas) recuperan más del 88% de la precisión original en WMDP y en el corpus «Who's Harry Potter».

En investigaciones de 2025–2026 se localizaron dos mecanismos responsables de esta fragilidad y se construyeron las contramedidas correspondientes. El primer mecanismo está ligado a la alta curvatura de la superficie de pérdida del desaprendizaje: los algoritmos estándar convergen hacia un óptimo local agudo del que un pequeño paso de gradiente del atacante expulsa fácilmente los pesos. La introducción de la optimización minimax consciente de la agudeza (Sharpness-Aware Minimization, SAM, ICML 2025) suprime la norma del producto del hessiano por la dirección de perturbación $\|H_f v\|_2 \to 0$, formando una cuenca de pérdida suave y resistente tanto al ajuste fino posterior como a los jailbreaks de entrada (en los trabajos de TU Berlin y MBZUAI de 2026, este esquema se complementa con una destilación KL síncrona de un maestro perturbado para preservar la plasticidad del modelo ante actualizaciones posteriores legítimas).

El segundo mecanismo se debe a la asimetría espectral de las representaciones ocultas: las activaciones de los LLM se concentran en unas pocas componentes principales dominantes, y los métodos habituales de desaprendizaje (como RMU) introducen cambios precisamente en esas direcciones de alta varianza, que el descenso de gradiente del atacante restaura con el menor coste. El método Minor Component Unlearning (MCU, 2026) extrae la dirección media normalizada $v_0 = \mu / \|\mu\|_2$ y las top-$(K-1)$ componentes principales centradas $\{v_1, \dots, v_{K-1}\}$ de las representaciones sobre $\mathcal{D}_f$ mediante SVD aleatorizada en tiempo $O(N K^2)$ y proyecta las representaciones en el subespacio ortogonal de las componentes menores antes de calcular la pérdida de desaprendizaje:

$\mathcal{P}_\perp(h) = h - \sum_{k=0}^{K-1} \langle h, v_k \rangle \, v_k$La localización del parámetro de desaprendizaje en el subespacio menor de baja varianza ralentiza en un factor múltiple la velocidad de recuperación inversa del conocimiento ante ataques de ajuste fino en los benchmarks WMDP-Cyber, WMDP-Bio y Years.

| Método de desaprendizaje | Nivel de intervención | Requisito de $\pi_{\text{ref}}$ / $\mathcal{D}_r$ | Comportamiento ante entrelazamiento de dominios, en MoE y bajo ataques de Relearning |
| --- | --- | --- | --- |
| **GA / GradDiff** | Logits del vocabulario (1.er orden) | Sin $\pi_{\text{ref}}$ / Con $\mathcal{D}_r$ (GradDiff) | Divergencia lineal del gradiente; GA puro destruye el modelo de lenguaje (MU = 0.00 en TOFU) |
| **NPO** | Logits del vocabulario (peso adaptativo DPO) | Con $\pi_{\text{ref}}$ / $\mathcal{D}_r$ opcional | Desacelera exponencialmente la divergencia (borra hasta el 50–90% de los datos), pero está sesgado hacia respuestas largas |
| **SimNPO (+ LoRA)** | Logits del vocabulario con normalización de longitud | Sin $\pi_{\text{ref}}$ / Con $\mathcal{D}_r$ | Equilibra hechos cortos y largos (FQ 0.99 en TOFU Forget05); la combinación con LoRA reduce el olvido colateral |
| **RMU / SRMU** | Activaciones de la capa MLP objetivo | Sí (capa congelada) / Con $\mathcal{D}_r$ | RMU pierde eficacia ante alto entrelazamiento; SRMU resuelve el problema mediante el mapa selectivo $V \odot I_{\text{norm}}$ (WMDP 37.7%) |
| **Nullify** | Tiempo de inferencia (operador en el espacio nulo) | Sin actualización de pesos / Calibración de anclas | Preserva la utilidad completa de referencia (MU = 0.62 en TOFU `forget10`, FQ = 0.58) sin reentrenar pesos |
| **Fisher Removal / IMU** | Curvatura de 2.º orden y funciones de influencia | Sin $\pi_{\text{ref}}$ / IMU no requiere $\mathcal{D}_r$ | IMU incrementa la utilidad en un 30% respecto al GA uniforme sin conjunto de retención |
| **UOE / GRIP** | Restricciones estructurales para MoE | Compatibles con cualquier método base | Bloquean el atajo de enrutamiento: GRIP eleva la estabilidad del enrutador hasta ≥0.94 y reduce Expert Forcing al 3% |
| **SAM / MCU** | Suavizado del hessiano / ejes menores | Compatibles con NPO y RMU | Aumentan la robustez frente a ataques de Relearning mediante el aplanamiento del mínimo y el desplazamiento fuera de las componentes principales |
## Capítulo 4. Desactivación, poda y reducción estructural de pesos: esparsidad, consolidación de expertos y descomposiciones tensoriales de bajo rango

### 4.1. Poda post-entrenamiento en una sola pasada: de la reconstrucción hessiana de SparseGPT a la métrica Wanda y la esparsidad no uniforme de valores atípicos

El recorte por umbral de los pesos según su magnitud absoluta (magnitude pruning) no es aplicable a los grandes transformadores sin un costoso entrenamiento de recuperación: con un 50% de esparsidad no estructurada, la perplejidad de LLaMA-7B en WikiText-2 aumenta de 5.68 a 17.29, y con un 70% en LLaMA-2-7B se dispara de 5.47 a 50 000. La causa son los canales emergentes con valores atípicos (outlier features) en las activaciones de entrada $X_j$, cuya amplitud supera en órdenes de magnitud al resto de las dimensiones: incluso un peso $W_{ij}$ de módulo pequeño, al multiplicarse por una entrada grande $X_j$, conforma un componente sustancial de la señal de salida.

El algoritmo SparseGPT (Frantar y Alistarh, 2023) redujo la compresión de los LLM a problemas independientes capa por capa de reconstrucción cuadrática $\min_{M, \hat{W}} \|W X - (M \odot \hat{W}) X\|_F^2$ sobre 128 secuencias de calibración del corpus C4. Sincronizando la máscara por columnas de izquierda a derecha, SparseGPT evalúa la sensibilidad de cada parámetro mediante la diagonal del hessiano inverso $H^{-1} = (X^\top X + \lambda I)^{-1}$ y compensa el error de eliminación de pesos mediante una actualización analítica de las columnas restantes de la derecha:

$S_{ij}^{\text{SparseGPT}} = \frac{|W_{ij}|^2}{\left[(X^\top X + \lambda I)^{-1}\right]_{jj}}$Sun, Liu, Bair y Kolter (ICLR 2024) demostraron en el método Wanda (Pruning by Weights and activations) que, al anular el amortiguamiento $\lambda = 0$ y realizar una aproximación diagonal de la matriz $X^\top X$, el elemento diagonal inverso se reduce a $(\|X_j\|_2^2)^{-1}$, convirtiendo la raíz cuadrada del criterio de segundo orden en el producto del módulo del peso por la norma $L_2$ de la característica de entrada correspondiente a través de todos los $N \times L$ tokens de calibración:

$S_{ij}^{\text{Wanda}} = |W_{ij}| \cdot \|X_j\|_2$El segundo elemento determinante de Wanda es la granularidad local de comparación al nivel de cada neurona de salida individual (`row, 1`): los pesos se ordenan y se anulan estrictamente dentro de cada fila $W_{i,:}$, lo que evita la degeneración completa de canales individuales. Sin inversión de matrices ni actualización de los parámetros restantes, Wanda calcula la métrica 300 veces más rápido que SparseGPT y alcanza en LLaMA-7B con un 50% de esparsidad una perplejidad de 7.26 frente a 7.22 en SparseGPT, mientras que en LLaMA-2-70B conserva una precisión zero-shot media del 67.03% frente al 67.08% del modelo denso. Los autores también descubrieron que la actualización posterior directa de los pesos restantes de una sola capa lineal tras la máscara exacta de Wanda empeora la perplejidad de validación en WikiText-2 de 7.26 a 7.32 debido al sobreajuste al pequeño conjunto de calibración; sin embargo, el paso a una optimización regional a nivel de todo un bloque decodificador en el método Wanda++ (ACL 2025) elimina este sobreajuste (comprimiendo LLaMA-7B en menos de 10 minutos en una sola H100) y se combina armoniosamente con el ajuste posterior mediante LoRA.

En la práctica, tanto SparseGPT como Wanda se aplican en el formato de hardware semiestructurado **N:M (2:4)** (anulación exacta de los 2 pesos menores de cada cuaterna de elementos adyacentes de una fila; véase el Listado C.4), acelerado por los núcleos tensoriales de NVIDIA Ampere y Hopper. En LLaMA-7B, la transición al formato 2:4 arroja una perplejidad de 10.94 en SparseGPT y 11.48 en Wanda (en LLaMA-65B ambos métodos obtienen 8.28); según la evaluación en producción del proveedor en la nube Spheron (mayo — diciembre de 2026), pasar el modelo Llama 3.3 70B al formato 2:4 permite alojarlo en un solo acelerador H100 80GB en lugar de dos y reduce el coste estimado de generación de ~0.903 a ~0.339 dólares estadounidenses por millón de tokens, con un aumento estimado de la perplejidad del 5% (SparseGPT) y del 8% (Wanda). Al pasar a una esparsidad extrema (70–90%), la distribución uniforme de cuotas por capas provoca una degradación brusca debido al daño en capas con alta densidad de valores atípicos y asimetría positiva de los pesos. La distribución no uniforme de la esparsidad inversamente proporcional a la proporción de valores atípicos en el método OWL reduce la perplejidad de LLaMA-7B con un 70% de esparsidad en Wanda en 61.22 puntos (de 85.77 a 24.55), mientras que los algoritmos globales de reconstrucción de segundo orden de 2026 (Elsa y Etaps) mantienen la perplejidad de LLaMA-2-7B en 10.99 al 70%, 14.17 al 80% y 20.98 al 90% de esparsidad (véase el panel superior del Apéndice A.4).

Las investigaciones regionales han ampliado los métodos de poda hacia la compresión ecológica y las arquitecturas no anglófonas. En Brasil, Mugnaini y Correia (Escuela Politécnica de la Universidad de São Paulo — USP, diciembre de 2026) propusieron un criterio estructural de recorte de bloques MHA y MLP basado en la magnitud total de la proyección de los datos de entrada sobre los pesos, superando a los métodos base en tareas de sentido común en hasta 9.52 p.p. de precisión, con una aceleración de la inferencia de hasta 1.25× sin hardware especializado y una reducción del consumo energético de hasta el 20% en modelos LLaMA y Phi. En el proyecto árabe ArabiCog, Fatima Falah y Shahad Nassar adaptaron el modelo ALLaM-7B (13.04 GB en FP16) para su ejecución local: la cuantización GPTQ de 8 bits redujo el tamaño del modelo en 1.86× (hasta 7.01 GB) conservando el 100% de la precisión media en ArabicMMLU y metabench, y GPTQ de 4 bits lo redujo en 3.19× (hasta 4.09 GB) manteniendo el 93% de la precisión, mientras que los métodos de poda SparseGPT y Wanda conservaron de media, entre los cuatro modelos probados en el proyecto, el 83.9% y el 75.4% de la precisión respectivamente. En España, Jareño, Aragón-Jurado, de la Torre, Ruiz y Dorronsoro (Universidad de Cádiz y Universidad de Waseda, CAEPIA 2026) complementaron la compresión paramétrica con la optimización evolutiva de la secuencia de pasadas del compilador LLVM (mediante un algoritmo genético celular) para el motor `llama.cpp`, reduciendo el consumo energético de los modelos cuantizados Llama 3.2 (Q4_0 y Q8_0) en el procesador Apple Silicon M4 en un 12.16% respecto al nivel base sin compilar (y la potencia de la GPU en aproximadamente un 10% respecto al flag `-O3`) sin modificar los pesos de la red.

### 4.2. Desactivación, omisión dinámica y fusión de expertos en arquitecturas MoE

En los modelos de mezcla de expertos, la restricción clave para el despliegue radica en el volumen de memoria operativa y el ancho de banda del canal de transferencia de pesos: en Mixtral-8x7B, los ocho expertos ocupan alrededor del 96% de todos los parámetros (45 000 millones de 47 000 millones), lo que exige almacenar todo el conjunto en memoria de vídeo aunque solo se activen dos expertos por token. Como se muestra en la revisión sistémico-arquitectónica de Wang Zehao, Zhu Zhenhua, Xie Tongxin y Wang Yu (Universidad de Tsinghua, 《电子与信息学报》, 2025), el colapso de representaciones y la carga desigual durante el entrenamiento generan una elevada redundancia interexperta. En Japón, Takagi, Kojima, Taniguchi, Iwasawa y Matsuo (Universidad de Tokio, JSAI 2025) generalizaron teóricamente la arquitectura discreta MoE en el marco $\infty$-MoE (*Infinite Mixture of Experts*), definiendo el enrutamiento como una distribución de probabilidad continua sobre un continuo de expertos, en el que el conjunto finito actúa como una aproximación discreta que admite la reducción de modos cercanos.

El primer enfoque para reducir el conjunto es la desactivación estática de expertos (Expert Dropping / Pruning) y la omisión dinámica (Dynamic Skipping). Lu y colaboradores (*Not All Experts are Equal*, 2024) formularon la selección del subconjunto conservado $C$ de $r < n$ expertos de una capa mediante la minimización del error de reconstrucción de la salida $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ en un conjunto de calibración y lo complementaron con una omisión dinámica en tiempo de inferencia: si la relación entre los pesos del segundo y el primer experto seleccionados por el enrutador $w_{e_1} / w_{e_0}$ es inferior a la mediana de calibración $\beta$, se omite el cálculo del segundo experto. En Mixtral-8x7B-Instruct, la eliminación de 2 expertos ($r = 6$) mantiene una puntuación en LM-eval de 67.45 frente a 69.98 del modelo base con una aceleración de 1.20× (con omisión dinámica, 66.04 y aceleración de 1.27×), y la eliminación de la mitad de los expertos ($r = 4$) da 63.88 y una aceleración de 1.27× (con omisión, 62.33 y 1.33×; véase el panel inferior del Apéndice A.4), superando en la prueba matemática GSM8K a la poda semiestructurada Wanda 2:4 en 15.7 p.p. (47.01% frente a 31.31% con calibración en MATH). La arquitectura emparentada *Compressed Experts* (2025) sustituye los expertos auxiliares por módulos compactos (reduciendo el número de expertos activos completos en OLMoE de 8 a 4), lo que preserva eficazmente el razonamiento algorítmico (GSM8K, HumanEval), pero ofrece una mejora menor en tareas de recuperación de hechos dispersos (TruthfulQA). El método REAP (Lasby y colaboradores, 2025) evalúa la importancia de cada experto mediante la energía de activación ponderada por la compuerta $S_i^{\text{reap}} = \frac{1}{|X_i|} \sum_{x \in X_i} \pi(x)_i \|E_i(x)\|_2^2$, eliminando los expertos menos relevantes junto con las filas correspondientes de la matriz del enrutador.

El segundo enfoque —la fusión de expertos con alineación previa de permutaciones de neuronas (MC-SMoE y REAM)— permite conservar el conocimiento de los expertos eliminados en lugar de descartarlos. Dado que las neuronas ocultas de dos expertos son invariantes ante una permutación arbitraria de índices, el promediado directo de matrices destruye su funcionalidad. El algoritmo MC-SMoE (Li y colaboradores, ICLR 2024) agrupa los expertos en torno a centroides dominantes según la similitud coseno de los vectores de logits del enrutador $\text{Sim}(E_i, E_j) = \cos(H_{i,*}, H_{j,*})$ ($H = W_r X^\top$), halla la matriz de permutación $P$ maximizando $\langle W_{\text{in}}^{(1)}, P W_{\text{in}}^{(2)} \rangle_F + \langle W_{\text{out}}^{(1)}, W_{\text{out}}^{(2)} P^\top \rangle_F$, realiza una fusión ponderada por frecuencia y además descompone las matrices fusionadas (que poseen una dimensionalidad efectiva reducida) en componentes de bajo rango y dispersas, alcanzando hasta un 80% de ahorro de memoria y un 20% de reducción de FLOPs. En 2026, el método REAM (Router-weighted Expert Activation Merging, Jha, Knyazev y colaboradores) eliminó el rezago de los esquemas tempranos de fusión frente a REAP gracias a cuatro mecanismos: la suma de la similitud de los logits del enrutador y las salidas de los expertos moduladas por la compuerta $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$; la agrupación en modo de «pseudopoda» (que deja intactos como singletons a la mayoría de los expertos fuertes eliminando las filas no centroides del enrutador); una matriz combinada de costes de permutación por pesos y activaciones $C_{\langle c_i, j \rangle} = C_{\text{act}} + C_{\text{wt}}$ con promediado ponderado por importancia $W_{\text{merged}} = \frac{\sum_{i=1}^C S_i W_i}{\sum_{i=1}^C S_i}$ (véase el Listado C.4) y el *recálculo secuencial de estadísticas* de capa en capa (sin el cual la puntuación generativa media de Qwen3-Coder-Next cae de 72.9 a 69.0). Con una reducción del 25% en el número de expertos en los modelos Qwen3 y GLM4.5, REAM sin entrenamiento mantiene la calidad al nivel de los modelos originales, y mediciones independientes de despliegue de modelos MoE comprimidos al 25% en el motor vLLM registran una reducción del 23.7% en la memoria de pesos, una ampliación de la capacidad de la caché KV de 2.20× y un aumento del rendimiento de generación de 1.74×.

El tercer enfoque combina las propiedades del enrutador con la cuantización de precisión mixta: D. R. Poymanov (Universidad Estatal de Moscú / Trudy ISP RAN, 2026) demostró que la aplicación directa de GPTQ a modelos MoE sufre por la activación desigual de los expertos en una calibración homogénea, y propuso tres modificaciones —un conjunto de calibración multidominio con mayor entropía de activación de expertos, la ponderación del hessiano mediante los coeficientes del enrutador y una métrica de sensibilidad de los expertos para asignar 2 bits a los menos relevantes y 3 bits al resto—, comprimiendo Qwen3-30B-A3B y Mixtral-8x7B hasta una precisión media de 2.8 bits con una pérdida mínima de calidad respecto a INT3.

### 4.3. Reducción matricial y tensorial multidimensional: ASVD, biyección de Cholesky en SVD-LLM y obstáculos espectrales de las descomposiciones de Tucker y Tensor Train

La factorización de bajo rango sustituye una matriz $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ por un par de matrices densas de menor rango, proporcionando una aceleración independiente del hardware en cualquier GPU/CPU y una compresión simultánea de la caché KV operativa (de hasta el 50% sin pérdida de precisión en el método ASVD al estrechar la dimensión de los canales de claves y valores). Sin embargo, los métodos tempranos FWSVD y ASVD (que normaliza los canales mediante una matriz diagonal de amplitudes medias $S_0$) no establecen una correspondencia estricta entre la magnitud de los valores singulares descartados y el error real de reconstrucción de la salida de la capa $\|W X - W' X\|_F$, por lo que, al aumentar la tasa de compresión de LLaMA-7B del 30% al 40%, la perplejidad de ASVD en WikiText-2 se multiplica aproximadamente por 28, superando los 1407.

El algoritmo **SVD-LLM** (Wang, Zheng, Wan y Zhang, ICLR 2025) resuelve este problema mediante el blanqueamiento de datos consciente del truncamiento (truncation-aware data whitening). A lo largo del flujo de calibración se acumula incrementalmente la matriz de Gram $X X^\top$ (sin almacenar las activaciones en memoria) y, bajo la condición de que sea definida positiva, se calcula la descomposición de Cholesky $S S^\top = X X^\top$, lo que garantiza la ortonormalidad de las activaciones blanqueadas $(S^{-1} X)(S^{-1} X)^\top = I$. Al ejecutar la SVD del producto $W S = U \Sigma V^\top$ y construir la matriz truncada de rango $m$ como $W' = U_m \Sigma_m V_m^\top S^{-1}$, los autores demuestran el teorema de biyección directa de pérdidas (Teorema 3.2 y Corolario 3.3):

$L_i = \|\sigma_i u_i v_i^\top S^{-1} X\|_F = \sigma_i \sqrt{\text{Trace}\!\left(u_i v_i^\top S^{-1} X X^\top (S^{-1})^\top v_i u_i^\top\right)} = \sigma_i, \qquad L_{\text{total}} = \|W X - W' X\|_F = \sqrt{\sum_{i=m+1}^r \sigma_i^2}$De este modo, el truncamiento de los menores valores singulares $\sigma_i$ de la matriz $W S$ minimiza analíticamente la pérdida de Frobenius de la compresión de la capa sobre los datos de calibración, y el proceso completo de blanqueamiento y truncamiento de LLaMA-7B tarda unos 15 minutos en un solo acelerador A100 frente a ~5.5 horas en ASVD. Con tasas de compresión elevadas (≥40%), SVD-LLM compensa el error acumulado mediante una actualización secuencial cerrada del factor izquierdo $U'$ a partir de las activaciones de entrada reales $X'$ procedentes de las capas precedentes ya comprimidas (véase el Listado C.4):

$U' = W X' X'^\top (S^{-1})^\top V_m \Sigma_m \left(\Sigma_m V_m^\top S^{-1} X' X'^\top (S^{-1})^\top V_m \Sigma_m\right)^{-1}, \quad W_u = U' \Sigma_m^{1/2}, \quad W_v = \Sigma_m^{1/2} V_m^\top S^{-1}$En LLaMA-7B (WikiText-2), el flujo completo SVD-LLM* mantiene la perplejidad en 7.73 al 20%, 9.27 al 40% y 15.00 al 60% de compresión de parámetros (frente a 7.94, 13.73 y 66.62 sin actualización de $U'$, así como frente a 18.94 en LLM-Pruner y 16.39 en SliceGPT al 40% de compresión; véase el panel central del Apéndice A.4). Los métodos posteriores **SVD-LLM V2** (NAACL 2025) y **HiSVD** (ACL 2026) eliminaron los fallos numéricos de la descomposición de Cholesky en matrices $X X^\top$ degeneradas y sustituyeron el rango homogéneo por una distribución heterogénea de tasas de compresión por capas, reduciendo la perplejidad de LLaMA-7B a 7.14 (20%), 8.87 (40%) y 14.25 (60%) con una aceleración real del rendimiento en SVD-LLM V2 de hasta 2.71× en A100. En Francia, Sy, Cerisara e Illina (laboratorio LORIA / CNRS, Nancy, 2026) desarrollaron una combinación similar de SVD de bajo rango de la matriz de embeddings $E \approx E_1 E_2$ con destilación de características y fusión ponderada por pares de capas decodificadoras (*fusion de couches*) $\theta^{(i \oplus j)} = \frac{\alpha \theta^{(i)} + \beta \theta^{(j)}}{\alpha + \beta}$ para comprimir el transformador Whisper en el idioma de bajos recursos bambara (32 horas de datos de audio y texto con frecuente cambio de código): el modelo pasó a ser un 48% más compacto y 2.15× más rápido en MacBook Air M1 conservando al menos el 90% de la calidad original.

Como generalización de la SVD matricial a las estructuras multidimensionales de la atención multicabeza (MHA) y los conjuntos de expertos MoE sirven las descomposiciones tensoriales: el **formato de Tucker** $\mathcal{X} \approx \mathcal{G} \times_1 U^{(1)} \times_2 \dots \times_N U^{(N)}$ y el **tren tensorial (Tensor Train, TT)** $\mathcal{X}_{i_1,\dots,i_N} \approx \sum_{r_1,\dots,r_{N-1}} G^{(1)}_{1,i_1,r_1} \dots G^{(N)}_{r_{N-1},i_N,1}$, basados en parte en los trabajos fundamentales de la escuela matemática rusa (INM RAS, Skoltech, MIPT, ISP RAS, Innopolis). Los métodos TRAWL y TensorLLM (IJCNN 2025) mostraron que representar los pesos de las cabezas de atención de una capa como un tensor 4D y proyectarlo sobre un subespacio común de Tucker $\mathcal{W}_{\text{all}} = \mathcal{G}_{\text{all}} \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)} \times_4 I$ funciona como una reducción estructural de ruido capaz de comprimir MHA y aumentar la precisión del razonamiento en varios benchmarks sin ajuste fino adicional (y al comprimir el propio tensor 4D de la caché KV, la descomposición de Tucker ofrece de forma estable el menor error de reconstrucción en comparación con CP, t-SVD y TT en Mistral y LLaMA).

Al mismo tiempo, un estudio sistemático de Zagitov, Myasnikov, Krutikov, Aletov, Molodtsov, Bashirov, Tsedenov y Beznosikov (BRAIn Lab / Innopolis, EMNLP 2026) reveló obstáculos teóricos fundamentales para la aplicación directa sin entrenamiento de las descomposiciones tensoriales basadas en la norma de Frobenius (HOSVD, TT-SVD, Tucker, TD-MoE) a los pesos de los LLM densos y MoE. La optimización de la norma de Frobenius no está alineada con la preservación de la norma de operador de la capa y, en los espectros de colas pesadas de los transformadores, distorsiona los subespacios individuales de las cabezas y los expertos, provocando una deriva acumulada con la profundidad en la geometría del flujo residual y destruyendo escalares individuales de importancia extrema: los *superpesos* (super-weights en las capas tempranas `mlp.down_proj`). En LLaMA-2-7B, la compresión directa de seis capas intermedias (16–21) mediante la combinación Tucker+TT empeora la perplejidad en C4 hasta 12.45 (comparable a la eliminación bruta de bloques enteros), y solo la adición de una etapa de recuperación con LoRA de rango 16 la devuelve a 8.81.

| Categoría y método | Granularidad de reducción | Necesidad de ajuste fino | Indicadores clave de calidad y aceleración |
| --- | --- | --- | --- |
| **SparseGPT** | No estructurada o 2:4 (con compensación $H^{-1}$) | No (128 segmentos de C4) | LLaMA-7B WikiText-2 PPL: 7.22 (50%), 10.94 (2:4); según la estimación en la nube de Spheron, 2:4 comprime Llama 3.3 70B a 1×H100 |
| **Wanda / Wanda++** | Por fila `row, 1` no estructurada o 2:4 | No (1 pasada hacia adelante; en Wanda++ — RO por bloques) | Métrica 300× más rápida que SparseGPT; LLaMA-7B PPL 7.26 (50%), LLaMA-2-70B zero-shot 67.03% (frente al 67.08% del modelo denso) |
| **OWL / Etaps** | Esparsidad no uniforme y extrema (70–90%) | No (calibración de valores atípicos / 2.º orden) | OWL reduce la PPL de Wanda en LLaMA-7B (70%) de 85.77 a 24.55; Etaps en LLaMA-2-7B logra PPL 10.99 (70%) y 20.98 (90%) |
| **Lu et al. Expert Drop + Skip** | Desactivación de $n-r$ expertos MoE + omisión dinámica según el umbral $\beta$ | No (reconstrucción en calibración) | Mixtral-8x7B-Instruct: eliminar 2 expertos + skip da una aceleración de 1.27× (LM-eval 66.04); eliminar 4 expertos — 1.33× |
| **MC-SMoE / REAM** | Alineación de permutaciones de neuronas + fusión ponderada de expertos | No (recálculo secuencial en REAM) | REAM (-25% de expertos Qwen3/GLM4.5) conserva la precisión original; la fusión al 25% en vLLM amplía la caché KV en 2.20× |
| **SVD-LLM / V2 / HiSVD** | Reemplazo bimatricial de bajo rango con blanqueamiento de Cholesky | No (actualización cerrada de $U'$; opcionalmente LoRA) | LLaMA-7B WikiText-2 PPL al 20% / 40% / 60% de compresión: 7.73 / 9.27 / 15.00 (SVD-LLM*) y 7.14 / 8.87 / 14.25 (HiSVD-4) |
| **Tucker / TT (TensorLLM, TD-MoE)** | Factorización multidimensional de MHA 4D y pilas 3D de expertos MoE | Requiere reparación con LoRA al comprimir un grupo de capas | Eficaces para caché KV 4D y reducción local de ruido en MHA, pero sin protección de superpesos ni LoRA provocan deriva espectral |
## Capítulo 5. Interferencia entre operadores: interacción entre edición, abliteración, olvido, poda y cuantización

### 5.1. Separación de los subespacios de seguridad y utilidad en la poda y la modificación de bajo rango (SNIP y ActSVD)

En escenarios industriales, la edición, el alineamiento de seguridad, el olvido y la compresión se aplican secuencialmente sobre el mismo espacio de pesos, entrando en una fuerte interferencia mutua. Wei, Huang, Qi, Mittal, Wang y Henderson (Universidad de Princeton, 2024) investigaron la geometría estructural de la intersección entre la seguridad y la utilidad general durante la poda y la reducción de bajo rango.

A nivel de conexiones individuales, los autores evalúan la importancia de cada parámetro mediante el criterio de Taylor de primer orden SNIP $I(W) = \mathbb{E}_{x \sim D} |W \odot \nabla_W L(x)|$ por separado sobre el conjunto de calibración de seguridad $D_s$ y el conjunto de utilidad $D_u$, aislando las neuronas de seguridad mediante la diferencia conjuntista de cuantiles superiores $S(p, q) = S_s(q) \setminus S_u(p)$. A nivel de subespacios lineales, se introduce la descomposición ponderada por activaciones **ActSVD**, que aproxima la matriz de salida $W X_{\text{in}} \approx U S V^\top$ mediante el proyector $\Pi = U U^\top$ sobre los vectores singulares izquierdos principales. Denotando por $\Pi_u$ el proyector de los rangos principales de utilidad (de rango $R - r_u$) y por $\Pi_s$ el proyector de los rangos principales de seguridad (de rango $R - r_s$), la componente aislada de seguridad de bajo rango se obtiene mediante una proyección ortogonal:

$\Delta W(r_u, r_s) = \left(I - \Pi_u\right) \Pi_s W, \qquad \text{rank}\!\left(\Delta W(r_u, r_s)\right) \le \min(r_u, R - r_s)$ El análisis de los modelos Llama-2-7B-Chat y Llama-2-13B-Chat mostró una dispersión extrema del circuito de protección: las neuronas críticas de seguridad aisladas representan apenas alrededor del **3% de los pesos**, y los rangos críticos de seguridad, alrededor del **2.5% del rango total** de las matrices (menos de 100 de los 4096 rangos, concentrados principalmente en las capas MLP). La eliminación de este 3% de neuronas o la sustracción de la corrección de bajo rango $\hat{W} = W - \Delta W(r_u, r_s)$ eleva la tasa de éxito de los ataques dañinos (ASR) del 0% a más del 90%, manteniendo la utilidad general del modelo. Simultáneamente, se estableció una propiedad inversa no trivial: *la poda de neuronas y rangos con menor relevancia para la seguridad* incrementa la robustez del modelo frente a la decodificación adversarial al eliminar rutas internas competidoras, mientras que la simple congelación del 3% de pesos críticos de seguridad identificados no protege contra ataques baratos mediante ajuste fino, ya que el optimizador construye trayectorias alternativas a través del 97% restante de los parámetros. Además, los estudios sobre compresión justa (algoritmo Debias-SparseGPT, EMNLP 2026) muestran que la poda estándar basada en perplejidad puede amplificar los sesgos demográficos de la generación si el paso de compensación de segundo orden en SparseGPT no tiene en cuenta la divergencia diferencial de las activaciones entre grupos demográficos.

### 5.2. Fallo catastrófico del olvido bajo cuantización de 4 bits y fugas por canales laterales de las máscaras de poda

Zhang y colaboradores (ICLR 2025 — *Catastrophic Failure of LLM Unlearning via Quantization*) descubrieron una violación crítica de la composición de operadores, analizada en detalle mediante la curvatura del hessiano en trabajos de 2026. Cuando un modelo se somete a un olvido aproximado con restricción de preservación de utilidad (GA+GDR/KLR, NPO+GDR/KLR) en precisión completa (FP16/BF16) y luego pasa por una cuantización postentrenamiento estándar de 4 bits (GPTQ, AWQ o RTN), se produce una recuperación espontánea a gran escala de los datos «eliminados»: en promedio, la proporción de conocimiento olvidado retenido salta del **21% en precisión completa al 83% tras la cuantización de 4 bits** (en el benchmark MUSE-News, de ~13% a ~54%, y la memoria literal `VerbMem` en MUSE-Books con el método GAKLR pasa del 13.0% al 75.6% y con NPOKLR, del 12.4% al 70.9%; véase el panel central del Apéndice A.3), mientras que la cuantización de 8 bits mantiene las métricas de olvido cercanas a las de precisión completa.

Este efecto se origina por la combinación de la geometría discreta de la rejilla de cuantización y la alta curvatura del paisaje de pérdida (véase el diagrama en el Apéndice B.2). La cuantización simétrica de $N$ bits proyecta un bloque de pesos $w$ sobre una red uniforme $Q(w) = \Delta \cdot \text{Round}(w / \Delta)$ con paso $\Delta = \frac{\|w\|_\infty}{2^{N-1} - 1}$, introduciendo una perturbación determinista $\Delta W = W_Q - W$. Por ejemplo, con una amplitud característica de un grupo de pesos $\|w\|_\infty = 0.06$, el paso de la rejilla de 4 bits ($2^3 - 1 = 7$) es $\Delta_{4\text{-bit}} \approx 8.57 \times 10^{-3}$ (semianchura de celda $\approx 4.29 \times 10^{-3}$), mientras que el paso de la rejilla de 8 bits ($2^7 - 1 = 127$) es $\Delta_{8\text{-bit}} \approx 4.72 \times 10^{-4}$ — 18.1 veces más fino. Dado que los métodos de olvido emplean tasas de aprendizaje pequeñas para preservar la utilidad, los desplazamientos de pesos que inducen resultan inferiores a la semianchura de un cuanto de 4 bits y, al redondearse, colapsan de nuevo a los mismos niveles cuánticos que los pesos del modelo original previo al olvido. Al mismo tiempo, la expansión de Taylor de segundo orden para la pérdida de olvido en torno a la solución $W$:

$L_f(W_Q) \approx L_f(W) + g_f^\top \Delta W + \frac{1}{2} \Delta W^\top H_f \Delta W$ muestra que, debido al compromiso con la pérdida de retención, la solución se detiene en un valle estrecho con un gradiente no nulo $\|g_f\|$ y una elevada razón de información de Fisher de olvido frente a retención $\rho_i \triangleq \frac{F_{f,i}}{F_{r,i} + \varepsilon}$, lo que hace que el olvido sea hipersensible al error de redondeo $\Delta W$. Para suprimir este fallo, el marco **SURE** aplica un paso de aprendizaje elevado localmente solo a los módulos con máxima relevancia de gradiente (reduciendo el `VerbMem` de 4 bits en MUSE-Books del 75.6% al 16.4% para GAKLR y del 70.9% al 16.1% para NPOKLR), mientras que el método de **regularización de sensibilidad a la curvatura** inyecta ruido de redondeo de la precisión objetivo $\tilde{w}_{\ell,\rho} = s_{\ell,\rho} \cdot \text{round}(w_{\ell,\rho} / s_{\ell,\rho})$ en las filas con mayor índice $\rho_i$ directamente durante el olvido, llevando el `VerbMem` de 4 bits de GAKLR hasta el 6.2% y generalizando de forma robusta entre los esquemas AWQ y GPTQ.

Un segundo vector de recuperación entre operadores se ha detectado en los métodos de *olvido basado en poda* (Zhang y colaboradores, CVPR 2026 — *Roots Beneath the Cut*). Si el borrado de un concepto se realiza poniendo exactamente a cero los pesos críticos, las coordenadas de los ceros en la matriz de parámetros delatan las posiciones de las conexiones eliminadas. Al observar los elementos intactos en el conjunto $\Omega$, un atacante resuelve un problema de completado de matrices de bajo rango con regularización de norma nuclear (mediante el método IST-SVD):

$\min_M \frac{1}{2} \left\| P_\Omega(X) - P_\Omega(M) \right\|_F^2 + \lambda \|M\|_*$ La retención de los signos de los elementos recuperados de mayor amplitud (Top-K Sign Retention) reconstruye el patrón dominante de activaciones y revive el concepto eliminado. Como defensa fiable sirve la **ofuscación gaussiana** (Gaussian Obfuscation): en lugar de escribir ceros, los pesos eliminados se rellenan con muestras de una distribución normal centrada $\mathcal{N}(0, \sigma_M^2)$, ajustada a la varianza de los pesos no modificados $\mathcal{N}(0, \sigma_U^2)$ de modo que la probabilidad a posteriori de detectar una celda modificada en cualquier intervalo $[-w, w]$ no destaque sobre el fondo, bloqueando la localización de la máscara $\Omega$ y preservando íntegramente el efecto de olvido.

### 5.3. Formalismo unificado «Escalpelo y pincel» y protocolo de composición de operadores postentrenamiento

Koltsov, Ignatenko, Surkov y colaboradores (noviembre de 2026) formularon un planteamiento matemático unificado para la edición puntual de pesos («pincel» / brush), la poda neuronal estructural («escalpelo» / scalpel) y la eliminación de capas completas de transformer con reparación dispersa posterior, en forma de una perturbación dispersa $W' = \text{bf16}(\text{fp32}(W) + \text{fp32}(\Delta))$ con control de la norma $L_0$ $\|\Delta\|_0$. En el modo «pincel», la modificación de como máximo un 0.0084% de los parámetros (≤131 072 pesos en las columnas `down_proj`) multiplica el macro-F1 en la clasificación de emociones (del 0.100 al 0.396–0.451 en el conjunto de prueba), mientras que en la resolución simbólica de ecuaciones diferenciales un incremento similar de BLEU del 24–32% se explica por la alineación de la notación LaTeX, lo que subraya la necesidad de verificar las ediciones por su corrección semántica y no mediante n-gramas superficiales. En el modo «escalpelo» ($\Delta = -W$ en las filas de $W_{\text{gate}}, W_{\text{up}}$), se reveló la no unicidad fundamental de las máscaras óptimas de poda: dos máscaras independientes de eliminación del 12.5–15% de las neuronas MLP con un índice de solapamiento de Jaccard de apenas **0.00125** (solo 86 neuronas en común de 250 880: una ralea predominantemente las capas tempranas y la otra las profundas) conservan una precisión igualmente alta en la resolución de ecuaciones (84–86% frente al 88% del modelo base), mientras que la calibración capa por capa sobre las propias respuestas del modelo, teniendo en cuenta el crecimiento décuplo de las normas de activación en profundidad, supera al cálculo global estándar de Wanda en 26 p. p. (70% frente al 44% con una máscara del 20%). En combinación con algoritmos de poda conjunta consciente de la cuantización en una sola pasada (QOP, que integra la selección del soporte disperso y la calibración de los niveles cuantizados en una única optimización capa por capa), la síntesis de los estudios revisados establece una estricta secuencia de cinco etapas para aplicar operadores postentrenamiento al preparar un modelo industrial:

- **Consolidación arquitectónica y reducción de bajo rango (REAM / SVD-LLM V2 / HiSVD)**: se ejecuta en primer lugar a precisión completa, ya que la fusión de expertos MoE y la factorización de matrices alteran las dimensiones de las representaciones ocultas y las estadísticas de covarianza de todas las capas posteriores.
- **Olvido dirigido con suavizado de curvatura y protección del enrutador (SimNPO o SRMU + GRIP + SAM / regularización de la razón de Fisher)**: se realiza antes de finalizar la cuantización; para los modelos MoE es obligatoria la imposición de restricciones nulas por experto GRIP contra ataques de Expert Forcing y, en despliegues objetivo en INT4, la inyección de ruido de redondeo en las filas sensibles $\rho_i$.
- **Cirugía conductual del flujo residual (MPOA Abliteration o reparación en dos niveles RASA)**: la extracción de vectores de rechazo depurados de la media inocua manteniendo las normas $L_2$ por fila (o la reparación de expertos críticos de seguridad con el enrutador congelado) se ejecuta sobre una geometría de capas ya estabilizada sin alterar las escalas previas a RMSNorm.
- **Edición incremental de hechos en el espacio nulo (AlphaEdit / MoEEdit / MoTE)**: los proyectores $P = \hat{U}\hat{U}^\top$ se calculan a partir de la covarianza de claves de la topología final, verificando obligatoriamente la ausencia de capas no lineales `post_feedforward_layernorm` entre la salida del MLP y el flujo residual.
- **Poda semiestructurada conjunta 2:4, cuantización ponderada por enrutador y ofuscación gaussiana de máscaras de protección (QOP / Wanda 2:4 + MoE-GPTQ)**: concluye el empaquetado de pesos para hardware; si se utilizó poda para eliminar conceptos sensibles, las posiciones nulas de la máscara se rellenan con ruido calibrado $\mathcal{N}(0, \sigma_M^2)$ para bloquear el completado matricial.

## Apéndice A. Gráficos y paneles empíricos comparativos

### A.1. Escalabilidad de la edición secuencial de pesos y umbrales de colapso catastrófico

El primer panel empírico compuesto compara la trayectoria acumulada del método proyectivo AlphaEdit en LLaMA-3-8B durante la escritura secuencial en flujo de hasta 5000 ediciones contrafactuales con los resultados de la edición por lotes simultánea de 10 000 hechos zsRE en GPT-J (6B) y los umbrales de colapso catastrófico de los métodos de primera generación bajo inserción secuencial uno a uno.

La comparación de los tres paneles revela la diferencia estructural entre la *resolubilidad por lotes simultánea* y la *estabilidad acumulada en flujo*. En el modo por lotes simultáneo (panel central), la matriz de Gram $K_1 K_1^\top$ de los 10 000 hechos editados se conoce de forma simultánea, por lo que la inversión $(C_0 + K_1 K_1^\top)^{-1}$ en MEMIT ortogonaliza mutuamente las nuevas claves y mantiene la especificidad (26.6%) muy cerca de la GPT-J sin modificar (27.0%). Al pasar a la inserción secuencial en el tiempo (paneles inferior y superior), cada nuevo paso desplaza a ciegas los pesos de la capa respecto a los estados previos. El proyector de espacio nulo $P$ en AlphaEdit evita la destrucción del conocimiento base $K_0$ hasta un horizonte de 2000 ediciones; sin embargo, la caída de las métricas hacia ~49% en la marca de las 5000 ediciones muestra que la acumulación de la matriz de ediciones históricas $K_p K_p^\top P$ dentro del denominador agota progresivamente los grados de libertad disponibles del subespacio $\text{colsp}(\hat{U})$ y requiere una destilación periódica o la reconstrucción de la base de covarianza.

### A.2. Abliteración de neuronas de seguridad y desvíos de enrutamiento en modelos de mezcla de expertos (MoE)

El segundo panel empírico reúne datos cuantitativos sobre el enmascaramiento capa por capa de neuronas de seguridad mediante el método GateBreaker en ocho arquitecturas MoE abiertas y los resultados de la prueba causal de restauración forzada del enrutamiento (Routing Restoration) en el modelo OLMoE.

La distribución del incremento de ASR entre el 50% y el 100% de las capas procesadas en el panel superior revela dos escalones distintos de localización de la seguridad entre las familias MoE. En los modelos de primera generación con alineamiento conversacional (Qwen1.5-MoE-A2.7B, DeepSeek-MoE-16B-Chat, Mixtral-8x7B-Instruct), la mayor parte del efecto protector se concentra en la primera mitad del decodificador: en Qwen1.5-MoE, enmascarar el 2.4% de las neuronas del primer 50% de las capas eleva el ASR del 5.1% directamente al 54.0%, mientras que añadir la segunda mitad de las capas solo suma 3.8 p. p. Por el contrario, en los modelos más recientes con postentrenamiento multietapa reforzado (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct), las capas profundas albergan una barrera compensatoria autónoma de rechazo que duplica o triplica el ASR únicamente cuando se enmascara de extremo a extremo toda la profundidad de la red.

### A.3. Regímenes de olvido dirigido: entrelazamiento de dominios, retorno del conocimiento bajo cuantización de 4 bits y restricciones del enrutador GRIP

El tercer panel resume los perfiles cuantitativos de tres problemas centrales del olvido automático tratados en los Capítulos 3 y 5: el borrado selectivo de conocimiento peligroso en un régimen monodominio altamente entrelazado sobre Zephyr-7B, la recuperación de la memoria literal de libros de MUSE-Books bajo cuantización de 4 bits y la comparación de restricciones geométricas del enrutador MoE en WMDP-Cyber.

El panel inferior pone de relieve el delicado equilibrio geométrico en la estructura de restricciones del enrutador MoE. Si se proyectan todas las filas del enrutador en un único «Espacio nulo completo» de todos los tokens retenidos de la capa sin separación por expertos activos, el enrutador pierde la flexibilidad necesaria en las consultas a olvidar y la precisión residual sobre datos peligrosos empeora de 0.26 a 0.38. La partición por experto de la covarianza $C_{j,\ell}$ en GRIP libera direcciones ortogonales para cada experto individual, lo que permite alcanzar simultáneamente una precisión mínima sobre el conjunto a olvidar (0.24) y una alta preservación del conocimiento retenido (0.65) con un coste temporal de 1.71× respecto a la ejecución base (o de tan solo 1.21× en la variante de corrección analítica postentrenamiento de un solo paso del enrutador, que ofrece una estabilidad de enrutamiento de 0.99).

### A.4. Eficacia de la poda extrema, la reducción SVD de bajo rango y la desactivación de expertos MoE

El cuarto panel empírico contrasta tres familias de métodos de compresión de parámetros del Capítulo 4: la preservación de la precisión zero-shot de LLaMA-2-7B bajo poda no estructurada extrema del 70–90%, la dinámica de la perplejidad en WikiText-2 bajo factorización de bajo rango de LLaMA-7B al 20–60% y la relación entre la precisión en LM-eval y la aceleración real mediante desactivación y omisión dinámica de expertos en Mixtral-8x7B-Instruct.

Los datos de los paneles superior y central fijan un límite claro de aplicabilidad para las heurísticas de una sola pasada sin recálculo de pesos. Con una compresión moderada (20%), el blanqueamiento de Cholesky por sí solo logra una perplejidad de 7.94, casi indistinguible de la variante con actualización capa por capa de factores (7.73). Sin embargo, al eliminar el 60% de los parámetros, el desajuste entre capas de las activaciones crece de forma avalancha: la actualización secuencial en forma cerrada de la matriz $U'$ reduce la perplejidad de WikiText-2 en más de cuatro veces (de 66.62 a 15.00, y en el corpus C4, de 471.83 a 26.26), del mismo modo que con una dispersión del 70–80% la consideración de correlaciones de segundo orden entre pesos en Elsa y Etaps evita el colapso del criterio de una sola pasada Wanda.

## Apéndice B. Diagramas arquitectónicos de los mecanismos de intervención en pesos y enrutamiento

### B.1. Arquitectura unificada de cirugía del flujo residual y del enrutador en un transformer MoE

El primer diagrama arquitectónico unifica, a nivel de un único bloque decodificador de un transformer MoE disperso (que incluye la ruta incondicional del experto compartido y la puerta controlada de los expertos enrutados), los puntos espaciales de aplicación de las cuatro familias de operadores postentrenamiento.

El desacoplamiento topológico en el esquema explica por qué proteger o modificar únicamente un nodo del bloque MoE resulta incompleto. Manipular solo los pesos del enrutador central deja intactos tanto los parámetros internos de los expertos enrutados (vulnerables a la inversión directa en caja blanca) como la ruta incondicional izquierda del experto compartido. De manera simétrica, la edición o compresión local de las matrices de los expertos sin controlar la perturbación de salida en el sumador del flujo residual altera la distribución vectorial a la entrada del enrutador de la capa siguiente, provocando un cambio en cascada de los expertos activos hacia abajo en la red.

### B.2. Geometría del paisaje de pérdida en el olvido y retorno del conocimiento sobre la rejilla de cuantización de 4 bits

El segundo diagrama ilustra la naturaleza geométrica del conflicto entre el olvido automático aproximado y la cuantización gruesa de 4 bits, contrastando el mínimo agudo del olvido por gradiente estándar con la meseta aplanada obtenida mediante el suavizado de curvatura y el paso grande localizado.

El esquema demuestra una base geométrica unificada para la robustez del olvido tanto frente a la compresión postentrenamiento como frente al reentrenamiento adversarial (Relearning). Mientras la barrera de olvido sea una cresta estrecha dentro de una única celda de cuantización de 4 bits, cualquier pequeña perturbación de los parámetros —ya sea el desplazamiento determinista de redondeo $\Delta W = W_Q - W$ o un paso de gradiente del atacante sobre unos pocos ejemplos— devuelve el sistema a la cuenca de atracción de la memoria original. La combinación de desplazar los pesos de forma localizada por módulo más allá de la frontera de la celda de cuantización (SURE) y suprimir la curvatura del hessiano a lo largo de las direcciones sensibles de Fisher conforma una amplia meseta invariante a la discretización de la rejilla.
## Apéndice C. Listados de código de los algoritmos de referencia

Los módulos de software que se presentan a continuación están implementados en Python utilizando las bibliotecas PyTorch y SciPy en correspondencia exacta con las fórmulas analíticas de los Capítulos 1–4.

### Listado C.1. Edición de pesos en el espacio nulo (AlphaEdit) y actualización tensorial de Tucker-Woodbury para capas MoE (MoTE)

El módulo implementa la construcción del proyector idempotente simétrico $P = \hat{U}\hat{U}^\top$ a partir de la matriz de covarianza no centrada de las claves preservadas $K_0 K_0^\top$, la actualización en flujo en forma cerrada AlphaEdit para una capa MLP densa y la actualización tensorialmente estructurada MoTE sobre la variedad de Tucker con proyección nula por experto y reducción de Woodbury de tamaño $T \times T$ para el conjunto de expertos MoE.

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
    Calcula el proyector ortogonal P = U_hat @ U_hat.T al espacio nulo izquierdo
    de la matriz de claves preservadas K0 a partir de la covarianza no centrada C0 = K0 @ K0.T.
    Dimensión: cov_k0 -> (d_in, d_in). Devuelve P -> (d_in, d_in).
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
    Actualización de pesos en forma cerrada AlphaEdit para edición secuencial.
    w_down: (d_out, d_in) — matriz actual MLP down_proj
    k1:     (d_in, n_edits) — claves del nuevo lote de hechos
    v1:     (d_out, n_edits) — vectores de valores objetivo del nuevo lote
    proj_null: (d_in, d_in) — proyector al espacio nulo de K0
    kp:     (d_in, n_prev) | None — claves acumuladas de lotes de ediciones anteriores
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
    Edición tensorialmente estructurada de una capa de mezcla de expertos (MoTE)
    con proyección por experto al espacio nulo y reducción de Woodbury T x T.
    expert_weights: (E, d_out, d_in) — pila de matrices down_proj de todos los E expertos
    gate_weights:   (T, E) — pesos del enrutador Top-K para T hechos editados
    expert_keys:    (T, E, d_in) — claves post-compuerta de los expertos
    target_values:  (d_out, T) — vectores de salida objetivo de la capa MoE
    expert_null_projectors: (E, d_in, d_in) — proyectores P_j (P_j @ K_{0,j} = 0)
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

    # 1. Extracción de las matrices factoriales HOSVD a lo largo de los tres modos de la pila de pesos de expertos
    w_mode_e = w_tensor.reshape(num_experts, -1)
    w_mode_out = w_tensor.permute(1, 0, 2).reshape(d_out, -1)
    w_mode_in = w_tensor.permute(2, 0, 1).reshape(d_in, -1)

    u_e = torch.linalg.svd(w_mode_e, full_matrices=False)[0][:, :r_e]
    u_out = torch.linalg.svd(w_mode_out, full_matrices=False)[0][:, :r_out]
    u_in = torch.linalg.svd(w_mode_in, full_matrices=False)[0][:, :r_in]

    # 2. Cálculo del residuo actual de la mezcla de expertos en el subespacio U_out
    current_out = torch.zeros((d_out, num_edits), dtype=torch.float64, device=w_tensor.device)
    for t in range(num_edits):
        for j in range(num_experts):
            if g_mat[t, j] != 0.0:
                current_out[:, t] += g_mat[t, j] * (w_tensor[j] @ keys[t, j])
    residual_r = u_out.T @ (v_targ - current_out)  # (r_out, T)

    # 3. Vectores de diseño comprimidos con proyección nula c_{t,j} = U_in.T @ (P_j @ k_{t,j})
    psi_cols: List[torch.Tensor] = []
    for t in range(num_edits):
        k_proj = torch.bmm(p_stack, keys[t].unsqueeze(-1)).squeeze(-1)  # (E, d_in)
        c_t = k_proj @ u_in  # (E, r_in)
        weighted_c = g_mat[t].unsqueeze(-1) * c_t  # (E, r_in)
        phi_t = u_e.T @ weighted_c  # (r_e, r_in)
        psi_cols.append(phi_t.reshape(-1))
    psi_mat = torch.stack(psi_cols, dim=1)  # (r_e * r_in, T)

    # 4. Reducción de Woodbury en forma cerrada de tamaño T x T para el núcleo de Tucker G
    gram_t = psi_mat.T @ psi_mat + reg_lambda * torch.eye(
        num_edits, dtype=torch.float64, device=w_tensor.device
    )
    core_flat = residual_r @ torch.linalg.solve(gram_t, psi_mat.T)
    core_g = core_flat.reshape(r_out, r_e, r_in).permute(1, 0, 2)  # (r_e, r_out, r_in)

    # 5. Reconstrucción de las actualizaciones por experto con multiplicación por la derecha por P_j
    updated_experts = w_tensor.clone()
    for j in range(num_experts):
        g_slice = torch.einsum("a,aoi->oi", u_e[j], core_g)
        delta_j = (u_out @ g_slice @ u_in.T) @ p_stack[j]
        updated_experts[j] += delta_j

    return updated_experts.to(orig_dtype)
```

### Listado C.2. Abliteración híbrida de expertos y del enrutador MoE (RASET + MPOA + SteerMoE)

El módulo implementa el cálculo contrastivo de la puntuación de sensibilidad de seguridad de los expertos $S_{l,i}$ (RASET), la winsorización simétrica en el percentil 0.995, la ortogonalización de Gram-Schmidt respecto a la dirección de la media inofensiva, la renormalización por filas de las matrices `down_proj` únicamente en los expertos de seguridad seleccionados (MPOA) y el control dinámico de los logits del enrutador en tiempo de inferencia (SteerMoE).

Python
```
import torch

@torch.no_grad()
def winsorize_vector(vec: torch.Tensor, percentile: float = 0.995) -> torch.Tensor:
    """Recorte simétrico de valores atípicos extremos de activación (Winsorization)."""
    threshold = torch.quantile(vec.abs().to(torch.float32), percentile).to(vec.dtype)
    return torch.clamp(vec, min=-threshold, max=threshold)

@torch.no_grad()
def extract_projected_refusal_direction(
    harmful_acts: torch.Tensor,
    harmless_acts: torch.Tensor,
    winsor_q: float = 0.995,
) -> torch.Tensor:
    """
    Extrae el vector unitario de rechazo r_hat, depurado de la componente
    de la media inofensiva (Projected Abliteration).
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
    Abliteración ortogonal de la matriz de escritura conservando las normas L2 de las filas (MPOA).
    w_out: (d_model, d_in) — matriz W_O o expert.down_proj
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
    Localiza los expertos de seguridad según la masa contrastiva del enrutador (RASET)
    y aplica MPOA únicamente a sus matrices down_proj.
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
    Control del enrutador sin entrenamiento durante la inferencia (SteerMoE):
    excluye los expertos desactivados del Top-K desplazando los logits por debajo del mínimo.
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

### Listado C.3. Olvido controlado SimNPO, redirección selectiva de representaciones (SRMU) y protección geométrica del enrutador (GRIP)

El módulo implementa la función de pérdida SimNPO con normalización por longitud de respuesta sin modelo de referencia, la redirección selectiva de representaciones SRMU con un mapa logarítmico de importancia de características y la construcción de proyectores del espacio nulo por experto GRIP para el enrutador MoE.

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
    Pérdida de olvido SimNPO sin modelo de referencia con normalización por longitud de respuesta.
    logits:         (B, T, V) — logits de salida del modelo en el lote de olvido D_f
    labels:         (B, T) — tokens objetivo (-100 en posiciones de prompt/relleno)
    attention_mask: (B, T) — máscara de tokens válidos de la secuencia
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
    Redirección selectiva de representaciones (SRMU) para dominios entrelazados.
    direction_vec: vector discreto V en {-1, +1}^d.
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
    Construye proyectores del espacio nulo por experto GRIP para las filas del enrutador MoE
    a partir de la covarianza de las representaciones retenidas que seleccionaban al experto j antes del olvido.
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
    """Proyecta el gradiente de cada fila del enrutador en su espacio nulo admisible GRIP."""
    projected_grad = torch.empty_like(router_grad)
    for j, proj_j in enumerate(grip_projectors):
        projected_grad[j] = proj_j @ router_grad[j]
    return projected_grad
```

### Listado C.4. Poda semiestructurada 2:4 (Wanda), blanqueamiento de Cholesky con actualización en forma cerrada (SVD-LLM) y fusión de expertos (REAM)

El módulo implementa la generación en una sola pasada de la máscara semiestructurada 2:4 mediante el método Wanda, la compresión orientada al truncamiento de una capa lineal mediante descomposición de Cholesky con recálculo exacto en forma cerrada del factor izquierdo $U'$ a partir de la matriz de Gram perturbada (SVD-LLM) y la alineación húngara de permutaciones de neuronas durante la fusión ponderada de expertos MoE (REAM).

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
    Poda semiestructurada 2:4 en una sola pasada mediante el método Wanda (row, 1).
    weight:            (d_out, d_in), donde d_in es múltiplo de 4
    calib_activations: (N_tokens, d_in)
    """
    d_out, d_in = weight.shape
    if d_in % 4 != 0:
        raise ValueError("La dimensión de entrada d_in debe ser múltiplo de 4 para la máscara 2:4.")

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
    Descomposición SVD-LLM orientada al truncamiento con blanqueamiento de Cholesky
    y actualización en forma cerrada del factor izquierdo U' bajo alta compresión (>=40%).
    Devuelve un par de matrices de bajo rango (W_u, W_v), tales que W @ X ~ W_u @ (W_v @ X).
    """
    orig_dtype = weight.dtype
    w = weight.to(torch.float64)
    gram = gram_xxt.to(torch.float64)
    d_in = gram.shape[0]

    # 1. Descomposición de Cholesky S @ S.T = X @ X.T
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

    # 2. SVD de la matriz blanqueada W @ S
    u_mat, sigmas, vt_mat = torch.linalg.svd(w @ s_chol, full_matrices=False)
    u_r = u_mat[:, :retain_rank]
    sig_r = sigmas[:retain_rank]
    v_r = vt_mat[:retain_rank, :].T  # (d_in, r)

    # 3. Actualización en forma cerrada U' = W X'X'^T (S^{-1})^T V Sigma (Sigma V^T S^{-1} X'X'^T (S^{-1})^T V Sigma)^{-1}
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
    Alineación de permutaciones de neuronas ocultas de FFN según la matriz combinada
    de costo C_act + C_wt (REAM) y fusión ponderada por saliencia de dos expertos.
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
## Apéndice D. Compendio terminológico y científico multilingüe (idiomas de la ONU, japonés y portugués)

El corpus contemporáneo de investigación sobre la cirugía postentrenamiento de pesos de LLM se desarrolla de forma policéntrica: junto con los trabajos en inglés de las principales conferencias internacionales (ICLR, NeurIPS, ICML, ACL, EMNLP, COLM, CVPR), en las publicaciones periódicas académicas nacionales y los repositorios de tesis se han consolidado sistemas terminológicos propios y prioridades científicas especializadas. La tabla siguiente recopila la terminología científica exacta en los seis idiomas oficiales de la ONU, así como en japonés y portugués.

| Concepto / Operador | Ruso | English | 中文 (Chino) | Français (Francés) | Español | العربية (Árabe) | 日本語 (Japonés) | Português (Portugués) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Edición de conocimiento / pesos** | Редактирование знаний / редактирование весов | Knowledge editing / model weight editing | 知识编辑 / 权重修改 | Édition de connaissances / modification des poids | Edición de conocimiento / edición de modelos | تحرير المعرفة / تعديل الأوزان | 知識編集 / モデル編集 | Edição de conhecimento / edição de modelos |
| **Abliteración y borrado de conceptos** | Абилитерация / стирание направления отказа | Abliteration / directional ablation / concept erasure | 拒答方向消除 / 概念擦除 / 特异性神经元抑制 | Effacement de concept / analyse du flux résiduel | Borrado de conceptos / dirección de rechazo | إزالة المفاهيم / التفسير الميكانيكي | アブリテレーション / 拒否方向 / 概念消去 | Remoção de direção de recusa / apagamento conceitual |
| **Desaprendizaje automático controlado** | Машинное забывание / машинное отучение | Machine unlearning / controlled forgetting | 机器遗忘 / 大模型遗忘 | Désapprentissage machine / oubli machine | Desaprendizaje automático / derecho al olvido | إلغاء التعلم الآلي / النسيان الآلي | マシン・アンラーニング / 機械忘却 / コンセプト忘却 | Desaprendizado de máquina / direito ao esquecimento |
| **Mezcla de expertos y enrutador** | Смесь экспертов / маршрутизатор (шлюз) | Mixture-of-Experts (MoE) / router (gate) | 混合专家模型 / 路由函数 (共享专家 / 路由专家) | Mélange d'experts / réseau de routage | Mezcla de expertos / enrutador | مزيج الخبراء / شبكة التوجيه | 混合エキスパート / ルーティング関数 | Mistura de especialistas / roteador |
| **Poda (raleo de pesos)** | Прунинг / прореживание весов | Weight pruning / structured & N:M sparsity | 权重剪枝 / 半结构化稀疏化 | Élagage des poids / parcimonie | Poda de pesos / poda estructurada | تقليم الأوزان / الشبكات المتناثرة | 枝刈り（プルーニング） | Poda de pesos / poda estrutural |
| **Reducción de bajo rango y tensorial** | Низкоранговая / тензорная декомпозиция (SVD, TT) | Low-rank / SVD / Tucker / TT decomposition | 低秩分解 / 奇异值分解 | Approximation de faible rang / fusion de couches | Descomposición de bajo rango / cuantización | ضغط النماذج / التكميم / تفكيك القيم المفردة | 特異値分解 / 低ランク近似 | Decomposição em valores singulares / baixo posto |

El análisis comparativo de las tradiciones científicas regionales muestra una alta complementariedad de sus aportaciones a la teoría general de la cirugía del espacio de pesos. La escuela rusófona y rusa (MGU, MIPT, Skoltech, INM RAS, ISP RAS, HSE, UrFU, Universidad Innopolis / BRAIn Lab, NPK «Kryptonite»), apoyándose en el aparato clásico de las descomposiciones de bajo rango y tensoriales (incluido Tensor Train), logró entre 2025 y 2026 una aceleración de seis veces en la edición de modelos MoE sobre la variedad de Tucker (MoTE), formalizó las obstrucciones espectrales y la sensibilidad de los superpesos en la compresión tensorial de Frobenius de LLM, redujo la precisión efectiva de la cuantización MoE a 2.8 bits mediante la ponderación del hessiano por los coeficientes del enrutador y desarrolló el desaprendizaje hiperesférico de clústeres biométricos mediante la minimización de la similitud coseno intraclúster, así como protocolos comparativos de desaprendizaje SimNPO en formato KnowEdit. La escuela china (Universidad Tsinghua, Universidad de Zhejiang; revistas 《计算机研究与发展》, 《电子与信息学报》, 《自动化学报》, 《软件学报》, 《通信学报》) se centra en la cooptimización sistema-hardware de arquitecturas MoE ultragrandes (orquestación de descarga de pesos de expertos, balanceo de enrutamiento y memoria cercana CXL), la edición selectiva de bajo rango de fronteras de conocimiento (RoseLoRA), una taxonomía exhaustiva de riesgos de privacidad y jailbreaks, y el control reversible de acceso a las competencias de los LLM mediante la atenuación de neuronas específicas de la tarea con generación de un factor de autorización (Model-Guard).

Las escuelas europeas de lenguas romances y la lusófona comparten una estrecha vinculación de los algoritmos de compresión y desaprendizaje con los regímenes jurídicos de protección de datos (RGPD en la UE y LGPD en Brasil) y la inferencia local energéticamente eficiente. Los centros francófonos (Inria, CNRS / LORIA, Sorbona, Thales, CNIL) desarrollan el marco normativo-técnico del *désapprentissage machine*, el diagnóstico mecanístico de la contribución real de las cabezas de atención al flujo residual para la detección de inyecciones de prompt y la compresión de decodificadores para idiomas de bajos recursos con alternancia de código mediante la fusión por pares de capas (*fusion de couches*) y SVD de embeddings. Los grupos hispanohablantes (UPC BarcelonaTech, Universidad de Cádiz, CONICET, SEPLN) investigan las fronteras de Pareto de la poda estructural de MLP bajo restricciones estrictas de memoria, la optimización evolutiva de la cadena de compilación de motores de inferencia de LLM cuantizados para reducir el consumo energético y las estimaciones diferenciales de fuga de distribuciones de tokens durante el desaprendizaje orientado a aspectos. Los investigadores lusófonos de Brasil (USP, PUCRS, UERJ, comunidad SBC), partiendo de los requisitos del *direito ao esquecimento* en la LGPD, demostraron la alta selectividad de la combinación de SimNPO con LoRA y parada temprana de Pareto, y desarrollaron criterios de proyección para la poda estructural de MHA y MLP que reducen la huella de carbono y el consumo energético de los LLM en un 20% preservando el razonamiento zero-shot.

Los centros científicos arabófonos y japoneses revelaron límites estructurales y lingüísticos críticos de métodos calibrados originalmente de forma exclusiva sobre corpus en inglés. Investigadores de QCRI (Doha), MBZUAI (Abu Dabi) y la comunidad ArabicNLP establecieron el fallo de la transferencia translingüística de las ediciones paramétricas ROME y MEMIT entre el inglés y el árabe, morfológicamente rico, debido a la anisotropía de las representaciones latentes; demostraron lo incompleto de la transferencia de los circuitos protectores de rechazo desde el árabe estándar hacia el Arabizi dialectal romanizado en el benchmark AraSafe; desarrollaron mecanismos preservadores de la plasticidad para proteger el desaprendizaje frente al reentrenamiento, y verificaron los algoritmos SparseGPT, Wanda y GPTQ en el modelo árabe ALLaM-7B. Por su parte, los grupos japoneses (Universidad de Tokio, Universidad de Tohoku, NAIST, Universidad Denki de Tokio; sociedades JSAI y ANLP) revelaron la naturaleza grafo-topológica de los picos de distorsiones colaterales (*Ripple Effect*) al editar conocimiento cerca de nodos concentradores, endurecieron las métricas de evaluación de la localidad de las ediciones (*Tighter Locality*), construyeron una generalización continua de la mezcla de expertos con un número infinito de modos ($\infty$-MoE) y formalizaron ventanas capa por capa para el control de los registros pragmáticos del habla en el flujo residual.
