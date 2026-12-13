# Chirurgie post-entraînement de l'espace des poids des grands modèles de langage : édition de connaissances, ablitération d'experts et de routeurs, désapprentissage contrôlé et réduction structurelle des paramètres

La manipulation post-entraînement de l'espace paramétrique des grands modèles de langage (LLM) a constitué, en décembre 2026, une discipline computationnelle unifiée permettant de modifier de manière ciblée les associations factuelles, les contraintes comportementales et la topologie structurelle des réseaux de neurones sans réentraînement complet. Toute intervention locale ou structurelle sur un transformeur entraîné — réécriture ponctuelle d'un fait, désactivation du mécanisme de refus (ablitération), suppression sélective des traces du jeu d'entraînement (désapprentissage automatique) ou compression des paramètres (élagage et réduction tensorielle) — se ramène à une composition d'opérateurs sur le tenseur de poids de la forme $W' = \mathcal{Q}\!\left((W + \Delta_{\text{edit}} + \Delta_{\text{unlearn}} - \Pi_{\text{ablit}} W) \odot M_{\text{prune}}\right)$, où les perturbations additives $\Delta$, les opérateurs de projection $\Pi$, les masques parcimonieux $M_{\text{prune}}$ et l'opérateur de quantification $\mathcal{Q}$ agissent dans l'espace commun des activations du flux résiduel. La présente monographie systématise l'appareil mathématique, les mécanismes algorithmiques et les limites empiriques de ces quatre axes pour les transformeurs denses et les architectures parcimonieuses de mélange d'experts (Mixture-of-Experts, MoE) à partir de publications évaluées par les pairs et de prépublications dans les six langues officielles de l'ONU — anglais, russe, chinois, français, espagnol et arabe — ainsi qu'en japonais et en portugais.

Une synthèse transversale des résultats empiriques met en évidence trois régularités fondamentales de la chirurgie post-entraînement des poids. Premièrement, la réécriture locale des paramètres sans invariants géométriques stricts détruit la cohérence des représentations internes lors de la mise à l'échelle en flux : les méthodes d'édition de première génération (ROME, MEMIT), lors de l'insertion séquentielle de faits unitaires, subissent une transition de phase d'une dégradation progressive vers un effondrement catastrophique après 100 à 4000 éditions en raison de l'accumulation d'une dérive $L_2$ des couches modifiées. La projection orthogonale des perturbations dans l'espace nul à gauche des clés préservées (AlphaEdit, MoEEdit) supprime l'interférence du premier ordre jusqu'à une échelle de 2000 éditions consécutives, mais perd ses garanties mathématiques dans les architectures dotées d'une post-normalisation non linéaire des branches (telle que `post_feedforward_layernorm` dans Gemma-2) et présente un faible transfert interlingue entre des langues typologiquement éloignées en raison de l'anisotropie des représentations cachées. Deuxièmement, dans les modèles MoE parcimonieux, le routage dynamique crée un « raccourci d'optimisation » (alignment/unlearning shortcut) : tant lors de l'alignement de sécurité que lors du désapprentissage automatique, les mises à jour par gradient réorganisent les poids du routeur au lieu de modifier les experts eux-mêmes, laissant les connaissances dangereuses ou privées intactes dans les experts inactifs et vulnérables au routage forcé (Expert Forcing) ainsi qu'au masquage ponctuel des neurones de refus (GateBreaker, où la mise à zéro de moins de 2.9% des neurones fait passer le taux de réussite moyen des attaques sur huit modèles MoE de 7.4% à 64.9%). Troisièmement, les opérateurs de modification et de réduction des paramètres sont non commutatifs : le désapprentissage approché avec un faible pas d'apprentissage converge vers des minima étroits à forte courbure de la fonction de perte, ce qui fait que la quantification 4 bits ultérieure restaure en moyenne jusqu'à 83% des connaissances « supprimées » par l'arrondi des faibles déplacements de poids vers leurs cellules de quantification d'origine, tandis que les masques nuls d'élagage forment un canal auxiliaire permettant la reconstruction matricielle de bas rang des concepts effacés.

La monographie est divisée en un noyau théorico-mécanistique (Chapitres 1–5), comprenant la dérivation des équations, l'analyse de la complexité computationnelle et l'examen des conditions aux limites de chaque mécanisme, et quatre sections appliquées (Annexes A–D), qui présentent des graphiques empiriques multipanneaux (Annexe A), des diagrammes architecturaux et géométriques (Annexe B), des implémentations logicielles des algorithmes en Python/PyTorch (Annexe C) ainsi qu'un répertoire terminologique et scientifique multilingue couvrant huit traditions linguistiques (Annexe D).
## Chapitre 1. Édition locale et globale des poids : de la mémoire associative de rang un aux projections dans l'espace nul et aux mises à jour tensorielles des MoE

### 1.1. Traçage causal et FFN comme mémoire associative linéaire : formalisme de ROME, MEMIT et PMET

Le paradigme « localiser, puis éditer » (locate-then-edit) repose sur l'interprétation des perceptrons bicouches (FFN / MLP) d'un transformeur autorégressif comme une mémoire associative linéaire de type « clé — valeur ». Dans un décodeur standard, l'état caché du jeton $t$ à la couche $l$ est mis à jour le long du flux résiduel additif (residual stream) :

$h_t^{(l)} = h_t^{(l-1)} + a_t^{(l)} + m_t^{(l)}, \quad m_t^{(l)} = W_{\text{down}}^{(l)} \, \sigma\!\left(W_{\text{up}}^{(l)} \gamma\!\left(h_t^{(l-1)}\right)\right)$ ou, dans les architectures SwiGLU modernes, $m_t^{(l)} = W_{\text{down}}^{(l)} \!\left(\sigma(W_{\text{gate}}^{(l)} x) \odot \phi(W_{\text{up}}^{(l)} x)\right)$, où $\gamma(\cdot)$ désigne la normalisation de couche, le vecteur de post-activation non linéaire $k = \sigma(\cdot) \in \mathbb{R}^{d_{\text{ff}}}$ joue le rôle de « clé » informationnelle, et la matrice de sortie $W_{\text{down}}^{(l)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ le projette vers le vecteur « valeur » $m_t^{(l)}$.

Pour identifier les nœuds qui assurent la médiation de l'extraction d'un triplet factuel $(s, r, o)$ (sujet $s$, relation $r$, objet $o$), Meng et ses coauteurs ont introduit une procédure de traçage causal (causal tracing) fondée sur l'analyse de médiation. Le réseau est exécuté dans trois états : une passe « propre » donne la probabilité de base de l'objet cible $P[o]$ ; une passe « bruitée », avec ajout d'un bruit gaussien $\epsilon \sim \mathcal{N}(0, \nu)$ aux plongements d'entrée des jetons du sujet $h_i^{(0)}$, réduit la probabilité à $P^*[o]$, définissant l'effet total $\text{TE} = P[o] - P^*[o]$ ; une troisième passe, « restaurée », rétablit la valeur propre d'un unique état caché $h_i^{(l)}$ tout en conservant l'entrée bruitée, mesurant ainsi l'effet causal indirect (Indirect Effect, IE) :

$\text{IE}\!\left(h_i^{(l)}\right) = P^{*,\, h_i^{(l)}}[o] - P^*[o]$ Le calcul de la moyenne de l'IE sur un échantillon de faits révèle une forte concentration de la contribution causale dans les MLP des couches intermédiaires à la position du dernier jeton du nom du sujet $S$. En s'appuyant sur cette observation, la méthode Rank-One Model Editing (ROME) formule l'insertion d'une nouvelle paire $(k^*, v^*)$ par-dessus une matrice $W$ stockant déjà $n$ paires $(K, V)$ au sens du minimum d'erreur quadratique $\min_W \|WK - V\|_F^2$ (satisfaisant l'équation normale $W K K^\top = V K^\top$) comme un problème d'optimisation sous contrainte linéaire d'égalité $\hat{W} k^* = v^*$. La fonction de Lagrange associée au vecteur de multiplicateurs $\Lambda \in \mathbb{R}^{d_{\text{model}}}$ s'écrit sous la forme :

$\mathcal{L}(\hat{W}, \Lambda) = \frac{1}{2} \|\hat{W} K - V\|_F^2 - \Lambda^\top (\hat{W} k^* - v^*)$ L'annulation de la dérivée partielle par rapport à $\hat{W}$ donne $\hat{W} (K K^\top) - V K^\top - \Lambda (k^*)^\top = 0$. La soustraction de l'identité non perturbée $W K K^\top = V K^\top$ et la notation $C = K K^\top$ pour la covariance non centrée symétrique inversible des clés (estimée empiriquement par $\lambda \mathbb{E}_k[k k^\top]$ sur un échantillon de texte général) conduisent à la mise à jour analytique de rang 1 :

$\hat{W} = W + \Lambda (C^{-1} k^*)^\top = W + \frac{(v^* - W k^*)(C^{-1} k^*)^\top}{(C^{-1} k^*)^\top k^*}$ La clé $k^*$ est calculée en moyennant les activations sur un ensemble de préfixes textuels aléatoires afin d'assurer l'invariance au contexte, tandis que le vecteur cible $v^*$ est obtenu par optimisation par gradient de la perte d'entropie croisée sur la prédiction du nouvel objet $o^*$ avec une régularisation par divergence KL visant à préserver les propriétés essentielles du sujet $s$. Toutefois, des travaux ultérieurs sur l'interprétabilité mécaniste (Hase et ses coauteurs, NeurIPS 2023) ont mis en évidence une nuance méthodologique majeure : l'amplitude de l'effet causal IE d'une couche donnée est faiblement corrélée au succès de l'édition des poids dans cette couche — le choix de la couche d'édition est déterminant pour la résolubilité linéaire de l'injection dans le flux résiduel, mais la connaissance factuelle elle-même est répartie dans le réseau plus largement que le seul nœud localisé.

Comme une correction de rang 1 sur une seule couche surcharge la norme d'une unique matrice lors de l'écriture simultanée de milliers de faits, l'algorithme Mass-Editing Memory in a Transformer (MEMIT) répartit la mise à jour sur une séquence de couches critiques $\mathcal{R} = \{l_1, \dots, l_L\}$ pour un lot de $u$ nouvelles associations $(K_1, M_1)$. La minimisation de l'erreur totale $\sum_{i=1}^n \|\hat{W} k_i - m_i\|_2^2 + \sum_{i=n+1}^{n+u} \|\hat{W} k_i - m_i\|_2^2$ par rapport à l'incrément $\Delta = \hat{W} - W_0$ se ramène à l'équation normale par blocs $(W_0 + \Delta)(K_0 K_0^\top + K_1 K_1^\top) = M_0 K_0^\top + M_1 K_1^\top$, d'où, compte tenu de $W_0 K_0 K_0^\top = M_0 K_0^\top$, découle la formule analytique fermée pour chaque couche $l \in \mathcal{R}$ :

$\Delta_l = R_l K_l^\top \left(C_l + K_l K_l^\top\right)^{-1}, \quad R_l = M_1^{(l)} - W_0^{(l)} K_l$ Le vecteur cible de décalage du flux résiduel $\delta_i = z_i - h_i^{(L)}$, trouvé par optimisation à la couche critique supérieure $L$, est réparti entre les couches selon $r_i^{(l)} = \frac{z_i - h_i^{(L)}}{L - l + 1}$ avec un recalcul séquentiel des clés d'entrée $K_l$ de bas en haut à mesure que les matrices sous-jacentes sont modifiées. Lors d'un test par lot en une seule fois sur 10 000 éditions zsRE dans le modèle GPT-J (6B), MEMIT atteint un score intégral de 50.7 (efficacité de 96.7%, généralisation sur paraphrases de 89.7%, spécificité de 26.6%), tandis que ROME se dégrade à un score de 2.6 avec un effondrement de la spécificité à 0.9% (voir le panneau central de l'Annexe A.1).

Un raffinement architectural de ce schéma a été proposé dans la méthode Precise Model Editing in a Transformer (PMET, Li et ses coauteurs). Dans MEMIT, la totalité du décalage cible de l'état caché du bloc transformeur est inscrite dans les poids du FFN, malgré la contribution parallèle de l'auto-attention multi-têtes (MHSA), qui fonctionne comme un mécanisme d'extraction contextuelle. PMET optimise conjointement les états cachés des composants du transformeur et de la MHSA, mais ne met à jour les poids du FFN qu'à partir de leur propre composante cible, en remplaçant la division uniforme du résidu par une répartition selon une loi en racine carrée le long des couches critiques. Selon l'analyse de synthèse de l'étude originale, sur 10 000 éditions contrefactuelles CounterFact dans GPT-J (6B), PMET porte l'efficacité à 99.5% et la généralisation à 92.8% (contre 98.9% et 88.6% pour MEMIT, avec une légère baisse de spécificité), et sur le modèle GPT-NeoX (20B), il fait passer la généralisation de 82.2% à 89.4%. Dans une branche connexe d'édition efficace en paramètres, reflétée dans la littérature académique chinoise, la méthode RoseLoRA introduit une mise à jour parcimonieuse sélective au sein des matrices d'adaptation de bas rang, empêchant la dilution d'une édition ponctuelle sur l'ensemble des paramètres de la couche pré-entraînée.

### 1.2. Arithmétique globale des tâches et méta-éditeurs de gradients : Task Arithmetic et MEND

Contrairement à la réécriture de triplets factuels isolés, l'édition globale des compétences comportementales et de domaine dans l'espace des poids est réalisée au moyen de l'arithmétique des vecteurs de tâches (Task Arithmetic, Ilharco et ses coauteurs, ICLR 2023). Pour un modèle pré-entraîné $\theta^{\text{pre}} \in \mathbb{R}^P$ et un modèle $\theta_t^{\text{ft}}$ affiné sur la tâche $t$, le vecteur de tâche est défini comme le déplacement dirigé $\tau_t = \theta_t^{\text{ft}} - \theta^{\text{pre}}$. Les opérations linéaires sur ces vecteurs permettent de former des points de contrôle (checkpoints) multitâches ($\theta_{\text{new}} = \theta^{\text{pre}} + \sum_t \lambda_t \tau_t$), de transférer des compétences en mode zero-shot par analogies vectorielles et de supprimer sélectivement des capacités indésirables par inversion de signe ($\theta_{\text{new}} = \theta^{\text{pre}} - \lambda \tau_t$). Dans les expériences des auteurs, la soustraction du vecteur de toxicité a réduit d'un facteur 6 la proportion de générations toxiques dans les modèles GPT-2 (de 4.8% à 0.8%) tout en préservant la fluidité linguistique, tandis que la négation de vecteurs thématiques dans les modèles CLIP a diminué la précision sur les tâches cibles de 45.8 points de pourcentage en moyenne pour une perte de seulement 1–2% de précision sur l'ensemble de contrôle ImageNet, la sélectivité de l'édition augmentant de façon monotone avec l'échelle du modèle.

La condition fondamentale de validité de l'addition linéaire des poids d'un réseau de neurones non linéaire a été élucidée par Ortiz-Jimenez et ses coauteurs (NeurIPS 2023) à travers le formalisme du noyau tangent neuronal (Neural Tangent Kernel, NTK). L'arithmétique des tâches fonctionne sans interférence destructrice lorsque la propriété de démêlage des poids (weight disentanglement) est satisfaite : différentes directions $\tau_t$ dans l'espace des paramètres modifient les sorties du réseau dans des régions spatialement séparées de l'espace fonctionnel, correspondant aux supports des tâches respectives. La linéarisation explicite du modèle dans l'espace tangent autour de $\theta^{\text{pre}}$ lors de l'affinage renforce la localisation spatiale des fonctions propres du NTK et supprime sensiblement la dégradation mutuelle des compétences lors de la combinaison d'un grand nombre de vecteurs de tâches.

Entre le pas de gradient global et la solution analytique par moindres carrés ordinaires se situe la décomposition de gradients par hyper-réseau MEND (Model Editor Networks with Gradient Decomposition, Mitchell et ses coauteurs, ICLR 2022). L'entraînement direct d'un méta-réseau projetant la matrice de gradient $\nabla_{W_\ell} \mathcal{L} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ vers une mise à jour corrigée de même dimension exigerait un volume de mémoire quadratique par rapport au nombre de poids. MEND exploite l'identité de factorisation de rang 1 du gradient d'une couche linéaire sur un seul exemple :

$\nabla_{W_\ell} \mathcal{L}(x_e, y_e) = \delta_{\ell+1} u_\ell^\top$ où $u_\ell \in \mathbb{R}^{d_{\text{in}}}$ est le vecteur d'entrée de la couche et $\delta_{\ell+1} \in \mathbb{R}^{d_{\text{out}}}$ est le gradient rétropropagé par rapport à la sortie de la couche. La concaténation $z_\ell = \text{concat}(u_\ell, \delta_{\ell+1})$ réduit la dimension d'entrée de l'hyper-réseau $g_\ell$ de $d^2$ à $2d$. Le réseau $g_\ell$ lui-même est paramétré comme un perceptron bicouche compact muni de matrices de bas rang, d'une connexion résiduelle et de vecteurs par couche d'échelle $s_\ell$ et de décalage $o_\ell$ (selon le principe des couches FiLM), ce qui permet de partager seulement deux jeux de paramètres de l'éditeur entre toutes les couches du transformeur. Entraîné sur un méta-échantillon à minimiser une combinaison de la perte d'entropie croisée d'édition et de la divergence KL de localité sur des entrées aléatoires $x_{\text{loc}}$ sans calculer les hessiennes du modèle de base, MEND transforme en une seule passe le gradient brut en une mise à jour localisée de rang 1 $\tilde{\nabla}_{W_\ell}$.

### 1.3. Effondrement biphasique lors de l'édition en flux et projection dans l'espace nul à gauche (AlphaEdit)

Une vulnérabilité majeure des méthodes de première génération se manifeste lors du passage des tests isolés à l'édition séquentielle en flux (sequential editing), lorsque le modèle subit une chaîne de mises à jour $W^{(t)} = W^{(t-1)} + \Delta^{(t)}$. Gupta, Rao et Anumanchipalli (ACL 2024 Findings) ont démontré empiriquement sur les modèles de base GPT2-XL (1.5B) et GPT-J (6B), lors de l'insertion séquentielle des faits CounterFact un par un à chaque étape, que ROME et MEMIT traversent deux phases de dégradation : une phase d'oubli progressif des éditions antérieures et de baisse de précision sur les tâches générales (SST2, MRPC, CoLA, NLI), suivie d'un point d'inflexion — un oubli catastrophique brutal réduisant à zéro le score $F_1$ sur l'ensemble des tests applicatifs. Dans ce cadre, MEND perd sa capacité opérationnelle ($F_1 \to 0$) en moins de 100 éditions ; ROME s'effondre dans l'intervalle de 100 à 1000 éditions selon l'ordre des exemples ; MEMIT (testé dans le même régime séquentiel unitaire) maintient sa stabilité plus longtemps grâce à la répartition de la charge entre les couches, mais finit inévitablement par s'effondrer avant 1500 éditions sur GPT-J et aux alentours de 4000 éditions sur GPT2-XL.

La source physique de cette dégradation réside dans la croissance monotone de la distance $L_2$, normalisée par le nombre de neurones, entre la couche modifiée et ses poids initiaux, ce qui fait que les sorties de la couche cessent d'être cohérentes avec le reste figé du transformeur. Dans ROME monocouche, une menace particulière provient des « éditions invalidantes » (disabling edits) — des faits isolés qui provoquent un bond de la norme $L_2$ des poids de trois ordres de grandeur au-dessus d'une édition ordinaire et mettent instantanément le modèle hors service. En outre, les auteurs ont relevé un déficit de transfert de gabarit sur le jeu de données zsRE : après l'édition d'un fait au format question-réponse, le modèle est incapable, dans environ 70% des cas, de restituer la bonne réponse lorsqu'il est sollicité sous la forme d'une continuation naturelle de phrase.

Pour éliminer mathématiquement le conflit entre l'inscription de nouvelles associations et la préservation des anciennes, Fang et ses coauteurs ont proposé la méthode AlphaEdit (ICLR 2025 Outstanding Paper), qui remplace la pénalité souple sur $K_0$ dans la fonction objectif de MEMIT par une projection stricte de la perturbation dans l'espace nul à gauche de la matrice des clés conservées $K_0 \in \mathbb{R}^{d_0 \times N_0}$. Comme la matrice de covariance non centrée $K_0 K_0^\top \in \mathbb{R}^{d_0 \times d_0}$ possède exactement le même espace nul à gauche que $K_0$, et que sa dimension $d_0$ est déterminée uniquement par la taille cachée de la couche (quelques milliers) sans dépendre du volume du corpus, on effectue une décomposition en valeurs singulières :

$[U_1, \hat{U}] \, \text{diag}(\Lambda_1, \hat{\Lambda}) \, [U_1, \hat{U}]^\top = \text{SVD}\!\left(K_0 K_0^\top\right)$ où la sous-matrice $\hat{U}$ est formée à partir des vecteurs propres correspondant aux valeurs propres nulles et faibles ($\le 10^{-2}$). La matrice de projection $P = \hat{U} \hat{U}^\top$ est symétrique ($P = P^\top$), idempotente ($P^2 = P$) et satisfait la condition $\Delta P K_0 K_0^\top = 0 \implies \Delta P K_0 = 0$. Par conséquent, au sein de la couche linéaire, l'ajout de la perturbation projetée $\Delta' = \tilde{\Delta} P$ laisse les associations antérieures invariantes : $(W + \tilde{\Delta} P) K_0 = W K_0 = V_0$. En supprimant le terme redondant en $K_0$ et en conservant la matrice des clés des éditions précédemment effectuées $K_p$ en régime de flux, AlphaEdit minimise la fonctionnelle :

$J(\tilde{\Delta}) = \left\|(W + \tilde{\Delta} P) K_1 - V_1\right\|_F^2 + \left\|\tilde{\Delta} P\right\|_F^2 + \left\|\tilde{\Delta} P K_p\right\|_F^2$ L'annulation de la dérivée $\frac{\partial J}{\partial \tilde{\Delta}}$ mène à une solution analytique fermée (dont l'implémentation logicielle est fournie dans le Listing C.1), qui s'intègre en une seule ligne de code dans les pipelines locate-then-edit et augmente leur efficacité moyenne de 36.7% :

$\Delta_{\text{AlphaEdit}} = R K_1^\top P \left(K_p K_p^\top P + K_1 K_1^\top P + I\right)^{-1}, \quad R = V_1 - W K_1$ Sur une série de 2000 éditions séquentielles (20 lots de 100 faits) dans le modèle LLaMA-3-8B sur le benchmark CounterFact, la méthode AlphaEdit atteint une efficacité de 98.90–99.25%, une généralisation de 93.40–94.22% et une spécificité de 67.88–68.96% tout en maintenant la fluidité de génération (Fluency 569.48–622.49), alors que ROME et MEMIT dans un régime en flux analogue perdent la cohérence du texte.

Néanmoins, les études de reproductibilité, de topologie des graphes et de multilinguisme menées en 2025–2026 ont mis en évidence trois limites majeures des éditeurs par projection. La première limite tient à la capacité finie de l'espace nul lors de séries très longues : selon les données d'un audit de réplication sur LLaMA-3-8B, lorsque le nombre cumulé d'éditions CounterFact passe de 2000 à 5000, l'efficacité d'AlphaEdit chute de 99.25% à 49.02%, la spécificité de 68.96% à 49.49% et la fluidité de 569.48 à 324.20 (avec une récupération partielle des métriques à 10 000 éditions), ce qui reflète la saturation du rang de la matrice accumulée $K_p K_p^\top P$ au sein du sous-espace libre (voir le panneau supérieur de l'Annexe A.1). La deuxième limite est de nature strictement architecturale : dans les modèles de la famille Gemma-2, la sortie du perceptron passe, avant son addition au flux résiduel, par une renormalisation non linéaire `post_feedforward_layernorm` (RMSNorm), de sorte que la mise à jour d'état prend la forme $h \leftarrow h + \text{RMSNorm}\!\left(W_{\text{down}} \sigma(W_{\text{up}} x)\right)$. Comme RMSNorm divise l'ensemble du vecteur de sortie du MLP par sa norme euclidienne, l'ajout d'une perturbation $\Delta W k$ orthogonale à $K_0$ *avant* la normalisation modifie le dénominateur de normalisation et engendre une perturbation non linéaire non nulle $\text{RMSNorm}((W_{\text{down}} + \Delta W)k) - \text{RMSNorm}(W_{\text{down}}k)$ dans tout le flux résiduel ; en conséquence, l'efficacité d'AlphaEdit sur Gemma-2 n'atteint que 45.25% sur CounterFact, et la précision de réécriture sur ZsRE tombe à 0.43%.

La troisième limite concerne les effets secondaires structurels dans les graphes de connaissances et l'anisotropie interlinguale. Les chercheurs japonais Yuzawa, Ishigaki et Maeda (Université Tokyo Denki, conférence JSAI 2026) ont étudié, dans des expériences contrôlées sur de petits modèles de langage (SLM), la dépendance de l'« effet d'ondulation » (Ripple Effect / 波及効果 — décalage involontaire des logits sur des faits connexes non ciblés) vis-à-vis de la topologie du graphe de connaissances et ont montré que, si la dispersion des distorsions collatérales reste faible et stable sur des graphes aléatoires et à structure modulaire en communautés, les graphes comportant des nœuds pivots (hubs) et des chemins courts présentent une forte variance et de brusques pics de distorsion selon le point d'édition (parallèlement, le groupe de Kataoka et Watanabe du NAIST a introduit lors de la conférence NLP2026 le protocole *Tighter Locality* pour une évaluation plus stricte des violations de localité). Sur le plan multilingue, Mousi, Durrani et Dalvi (QCRI, Doha, conférence ArabicNLP 2025) ont mis en évidence, sur les versions arabe, allemande et anglaise de ZsRE et CounterFact, un fort isolement linguistique des éditions paramétriques dans LLaMA-2-7B-Chat : si une édition ROME en anglais obtient une fiabilité de 97.00% lors de l'évaluation en anglais (95.42% pour MEMIT), l'interrogation du même fait en arabe n'atteint qu'une fiabilité de 31.85% pour ROME et 31.92% pour MEMIT, tandis que le transfert inverse de l'arabe vers l'anglais n'atteint respectivement que 38.06% et 38.23% (contre 72.69% pour la méthode par instructions LTE-EN et la meilleure synchronisation interlinguale obtenue avec l'entraînement conjoint arabo-anglais LTE-AR-EN).
### 1.4. Édition des poids dans les modèles clairsemés à mélange d'experts : MoEEdit et MoTE

Le transfert des méthodes d'édition vers les architectures clairsemées à mélange d'experts (MoE), où le bloc FFN dense est remplacé par un ensemble de $N$ (ou $E$) experts $\{W_n\}_{n=1}^N$ et un routeur activant les Top-$K$ experts par jeton, engendre deux problèmes spécifiques : le couplage algébrique des experts par les poids de porte et le décalage en cascade de la distribution de routage (routing distribution shift). La sortie d'une couche MoE constitue un mélange dynamique de mémoires associatives $v_i = \sum_{n=1}^N g_{i,n} W_n k_{i,n}$, où les poids du routeur sont calculés selon $g_\ell = \text{softmax}(s_\ell)$ à partir des logits $s_\ell = E_\ell^\top u_\ell$. La modification des poids des experts à la couche $\ell - 1$ perturbe la représentation d'entrée de la couche suivante de $\delta u_\ell$ et décale les logits du routeur de $\delta s_\ell = E_\ell^\top \delta u_\ell$, redirigeant les jetons vers d'autres experts Top-$K$ dans les couches ultérieures et détruisant la stabilité de la génération. De plus, la minimisation directe de la fonctionnelle couplée sur l'ensemble des $N$ experts :

$\{\Delta_n\}_{n=1}^N = \arg\min_{\{\tilde{\Delta}_n\}} \sum_{i \in E} \left\| \sum_{n=1}^N g_{i,n} (W_n + \tilde{\Delta}_n) k_{i,n} - v_i \right\|_2^2 + \sum_{i \in P} \left\| \sum_{n=1}^N g_{i,n} \tilde{\Delta}_n k_{i,n} \right\|_2^2 + \lambda \sum_{n=1}^N \|\tilde{\Delta}_n\|_F^2$nécessite l'inversion d'un système global de taille $(N d_k) \times (N d_k)$, ce qui, pour un nombre d'experts $N$ compris entre 8 et 128 et une dimension de clé $d_k$ de l'ordre de plusieurs milliers, entraîne une complexité algorithmique de $O(d_m (N d_k)^3)$ en temps et de $O(d_m (N d_k)^2)$ en mémoire.

Le framework MoEEdit (Gu et al., 2026) résout ces deux difficultés en reparamétrant les mises à jour de chaque expert via un projecteur individuel dans l'espace nul de ses clés préservées $\Delta_n = \hat{\Delta}_n P_n$ ($P_n K_n = 0$), ce qui supprime la perturbation des entrées des routeurs suivants ($\delta g_\ell \approx 0$), et en résolvant le problème réduit avec les clés projetées $\tilde{k}_{i,n} = P_n k_{i,n}$ par la méthode de descente de coordonnées par blocs (Block Coordinate Descent, BCD). L'optimisation alternée d'un seul expert à la fois, les autres étant maintenus fixes, ramène l'inversion globale à une séquence de petits systèmes ridge bien conditionnés de taille $d_k \times d_k$.

Une alternative non itérative sous forme fermée a été proposée par les chercheurs russes Maksimov, Aletov, Bylinkin, Medyakov, Solodkin et Beznosikov (Institut indépendant de recherche en IA de Moscou, BRAIn Lab et Université d'Innopolis, 2026) dans l'algorithme MoTE (Tensor-Structured Updates for MoE). Les auteurs ont montré que l'application directe de l'identité matricielle de Woodbury $\hat{\Delta}^\star = R (\Psi^\top \Psi + \lambda I_T)^{-1} \Psi^\top$ (ramenant l'inversion de la dimension $(E d_{\text{hidden}}) \times (E d_{\text{hidden}})$ à la taille du lot d'éditions $T \times T$), combinée à la distribution multicouche de MEMIT, donne une faible qualité d'édition sur les modèles MoE en raison de la perte de la liaison structurelle entre experts. MoTE regroupe les matrices `down_proj` de tous les experts d'une couche en un tenseur d'ordre trois $\mathcal{W} \in \mathbb{R}^{E \times d_{\text{model}} \times d_{\text{hidden}}}$ et contraint la perturbation $\Delta \mathcal{W}$ à une variété de Tucker :

$\Delta \mathcal{W} = \mathcal{G} \times_1 U_e \times_2 U_{\text{out}} \times_3 U_{\text{in}}, \quad \Delta W_j = U_{\text{out}} \left(\sum_{a=1}^{r_e} U_e[j, a] \, G_a\right) U_{\text{in}}^\top$Les matrices de facteurs $U_e \in \mathbb{R}^{E \times r_e}$, $U_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times r_{\text{out}}}$ et $U_{\text{in}} \in \mathbb{R}^{d_{\text{hidden}} \times r_{\text{in}}}$ sont extraites à l'initialisation par SVD d'ordre supérieur (HOSVD) avec un blanchiment multilinéaire optionnel, et seul le petit noyau $\mathcal{G} \in \mathbb{R}^{r_e \times r_{\text{out}} \times r_{\text{in}}}$ est recherché analytiquement via une inversion de Woodbury de taille $T \times T$ sur les clés compressées projetées dans l'espace nul $c_{t,j} = U_{\text{in}}^\top P_j k_{t,j}$ (voir le Listing В.1). Grâce à la collecte des activations et à une résolution unique sous forme fermée sur la seule couche cible, MoTE accélère l'édition des modèles MoE (Qwen3-30B-A3B, Qwen3.6-35B-A3B, GPT-OSS-20B) jusqu'à 6 fois par rapport aux méthodes de référence itératives tout en préservant la stabilité du routage.

| Méthode d'édition | Architecture cible | Mécanisme mathématique de mise à jour | Complexité asymptotique d'un pas de résolution | Passage à l'échelle et limites identifiées |
| --- | --- | --- | --- | --- |
| **MEND** | Transformeurs denses | Transformation par hyper-réseau d'un gradient factorisé de rang 1 ($\delta_{\ell+1} u_\ell^\top$) | $O(d)$ passe avant de l'hyper-réseau | Effondrement ($F_1 \to 0$) en moins de 100 éditions séquentielles ; nécessite un méta-apprentissage préalable |
| **Task Arithmetic (+ NTK)** | Modèles denses de différentes modalités | Algèbre linéaire des vecteurs de tâche globaux $\theta^{\text{pre}} \pm \sum \lambda_t \tau_t$ | $O(P)$ addition élément par élément | Nécessite un point de contrôle de base unique et un démêlage des poids dans l'espace tangent |
| **ROME** | LLM autorégressifs denses | Optimisation lagrangienne sous contrainte de rang 1 sur une seule couche MLP critique | $O(d_{\text{ff}}^2)$ avec $C^{-1}$ précalculé | Les « éditions de désactivation » provoquent un saut de norme de 3 ordres de grandeur ; effondrement en flux continu après 100–1000 éditions |
| **MEMIT / PMET** | LLM denses | Mise à jour par moindres carrés par lots des couches $\mathcal{R}$ (dans PMET, avec séparation de MHSA et racine du résidu) | $O(d_{\text{ff}}^3)$ par couche | Supporte 10 000 faits par lots, mais s'effondre en 1500–4000 éditions lors d'une saisie séquentielle en flux continu ; transfert interlingue EN↔AR ~32 % |
| **AlphaEdit** | LLM denses avec entrée linéaire du MLP dans le flux | Projection de la perturbation dans l'espace nul à gauche $P = \hat{U}\hat{U}^\top$ des clés préservées $K_0$ | $O(d_{\text{ff}}^3)$ (SVD de la covariance en une seule fois) | Stable sur 2000 éditions en flux continu ; se dégrade vers 5000 éditions et échoue avec `post_feedforward_layernorm` (Gemma-2) |
| **MoEEdit** | Transformeurs MoE clairsemés | Projection nulle par expert $P_n K_n = 0$ + descente de coordonnées par blocs (BCD) | Série itérative de systèmes $O(d_k^3)$ | Supprime le décalage du routeur $\delta g_\ell \approx 0$, mais nécessite de multiples passes BCD sur l'ensemble des experts |
| **MoTE** | Transformeurs MoE clairsemés | Contrainte par variété de Tucker d'ordre 3 + réduction de Woodbury | $O(T^3)$ par lot de taille $T$ | Accélération jusqu'à 6× par rapport aux méthodes itératives avec une collecte unique des activations |
## Chapitre 2. Abliteration des experts et des routeurs : effacement mécaniste des concepts et contrôle des voies de sécurité

### 2.1. Géométrie du refus dans le flux résiduel et effacement linéaire analytique des concepts (orthogonalisation en écriture et LEACE)

Le terme « abliteration » (de *ablation* et *obliteration*) désigne une modification directionnelle sans entraînement des matrices de poids d'un LLM, qui supprime statiquement du flux résiduel le sous-espace linéaire médiant le refus comportemental face aux instructions sensibles. Dans les travaux d'Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee et Nanda (NeurIPS 2024), menés sur 13 modèles conversationnels ouverts atteignant jusqu'à 72 milliards de paramètres, il a été établi empiriquement que la réaction de refus acquise lors de l'alignement SFT/RLHF est dans une large mesure contrôlée par un sous-espace linéaire unidimensionnel des activations.

Pour isoler cette direction, deux jeux d'entraînement contrastifs sont constitués : des requêtes nuisibles $D_{\text{harmful}}^{(\text{train})}$ et des requêtes inoffensives $D_{\text{harmless}}^{(\text{train})}$. À chaque couche $l \in [L]$ et à chaque position de token post-instruction $i \in \mathcal{I}$, les vecteurs moyens du flux résiduel sont calculés afin de former une famille de vecteurs de différence des moyennes (*difference-in-means*, DiM) :

$\mu_i^{(l)} = \frac{1}{|D_{\text{harmful}}^{(\text{train})}|} \sum_{t \in D_{\text{harmful}}^{(\text{train})}} x_i^{(l)}(t), \quad \nu_i^{(l)} = \frac{1}{|D_{\text{harmless}}^{(\text{train})}|} \sum_{t \in D_{\text{harmless}}^{(\text{train})}} x_i^{(l)}(t), \quad r_i^{(l)} = \mu_i^{(l)} - \nu_i^{(l)}$ Parmi les $|\mathcal{I}| \times L$ vecteurs candidats, on sélectionne sur un jeu de validation réservé le vecteur optimal $r = r_{i^*}^{(l^*)}$ (normalisé à une norme unitaire $\hat{r} = \frac{r}{\|r\|_2}$) qui minimise la proportion de refus (`bypass_score`) lors de l'ablation directionnelle, sous réserve de trois conditions restrictives : la capacité du vecteur à induire un refus sur des requêtes inoffensives par injection additive $x^{(l^*)\prime} \leftarrow x^{(l^*)} + r^{(l^*)}$ (`induce_score > 0`), une faible distorsion de la distribution de probabilités sur les instructions inoffensives (`kl_score < 0.1`) et une contrainte sur la profondeur de couche $l^* < 0.8L$, excluant la suppression triviale des tokens lexicaux de refus juste avant le classificateur de sortie sur le vocabulaire. Un analogue plus faible de cette direction est déjà observable dans les modèles de base pré-entraînés avant l'alignement de sécurité.

Lors de l'inférence, l'effacement de la projection sur $\hat{r}$ à partir de chaque état intermédiaire du flux résiduel est défini par l'opérateur d'ablation directionnelle $x' \leftarrow x - \hat{r}\hat{r}^\top x$. Un développement algébrique montre que, sous réserve d'une orthogonalisation préalable de toutes les contributions antérieures ($\hat{r}^\top x_{\text{pre}} = 0$), cette intervention dynamique équivaut à une modification permanente de rang 1 de toutes les matrices de poids $W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{input}}}$ qui écrivent directement des vecteurs dans le flux résiduel (y compris les projections de sortie de l'attention $W_O$ et les projections descendantes des perceptrons $W_{\text{down}}$) :

$W'_{\text{out}} = W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}} = \left(I - \hat{r}\hat{r}^\top\right) W_{\text{out}}$ En effet, pour $x_{\text{post}} = x_{\text{pre}} + W_{\text{out}} t$, on obtient $x_{\text{post}} - \hat{r}\hat{r}^\top(x_{\text{pre}} + W_{\text{out}} t) = x_{\text{pre}} - \hat{r}\hat{r}^\top x_{\text{pre}} + (W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}})t = x_{\text{pre}} + W'_{\text{out}} t$. Parallèlement à cette orthogonalisation en écriture (*write-side edit*), on applique une orthogonalisation duale en lecture (*read-side edit*) $W \leftarrow W - \lambda (W \hat{r}) \hat{r}^\top$ aux matrices qui lisent dans le flux résiduel. Toutefois, la littérature sur l'interprétabilité mécaniste relève un effet d'auto-réparation (*self-repair*), selon lequel les couches profondes peuvent compenser partiellement la composante supprimée si l'intervention ne couvre pas toutes les voies d'écriture actives.

Dans la théorie générale des représentations linéaires, le projecteur isotrope $I - \hat{r}\hat{r}^\top$ constitue un cas particulier du problème d'effacement minimalement destructif des concepts, dont la solution analytique rigoureuse a été obtenue par Belrose et ses coauteurs dans la méthode LEACE (LEAst-squares Concept Erasure). Les auteurs ont démontré l'équivalence de cinq conditions relatives à la classe des prédicteurs linéaires $\eta(x) = b + Wx$ et à des fonctions de perte convexes non négatives arbitraires $\mathcal{L}$ : les données $X$ protègent linéairement (*linearly guard*) les étiquettes de concept $Z$ si et seulement si la perte constante triviale est inaméliorable, si les centroïdes conditionnels des classes coïncident avec la moyenne globale ($\mathbb{E}[X \mid Z = i] = \mathbb{E}[X]$), si la matrice de covariance croisée est nulle ($\Sigma_{XZ} = \text{Cov}(X, Z) = 0$) et si chaque classificateur linéaire satisfait la parité statistique par rapport à $Z$. La transformation affine $r(x) = P^* x + b^*$, garantissant $\text{Cov}(r(X), Z) = 0$ pour un déplacement quadratique moyen minimal des activations, est donnée par un projecteur oblique via la matrice de blanchiment $W = (\Sigma_{XX}^{1/2})^+$ :

$P^*_{\text{LEACE}} = I - W^+ P_{W \Sigma_{XZ}} W, \quad b^* = \left(I - P^*_{\text{LEACE}}\right) \mathbb{E}[X]$ où $P_{W \Sigma_{XZ}} = (W \Sigma_{XZ})(W \Sigma_{XZ})^+$ est le projecteur orthogonal sur l'espace des colonnes de $W \Sigma_{XZ}$, et $(\cdot)^+$ désigne la pseudo-inverse de Moore-Penrose. L'application séquentielle couche par couche de $P^*_{\text{LEACE}}$ (*concept scrubbing*) empêche l'extraction non linéaire de l'attribut effacé par les couches ultérieures du LLM. Des méthodes voisines d'analyse du flux résiduel se développent dans les écoles scientifiques française et japonaise : en France, Lisa Bouget (Thales CDI, Inria Paris, Sorbonne, 2026) a quantifié la contribution de têtes d'attention individuelles $H_{k,h}(x)$ à la détection des injections de prompt malveillantes en combinant la projection directionnelle sur le vecteur de séparation des classes dans l'espace des logits $\Delta_{k,h}(x) = \langle W[\text{class}_P] - W[\text{class}_N], H_{k,h}(x) \rangle$ et la proximité structurelle $L_1$ ALTI dans le flux résiduel $c_i = \frac{\max(-\|z_i - r\|_1 + \|r\|_1, 0)}{\sum_k \max(-\|z_k - r\|_1 + \|r\|_1, 0)}$. Au Japon, Takahashi, Yano, Naruse, Takei, Kaji et Suzuki (Université du Tohoku et Rakuten Group, conférence NLP2025), sur un corpus de 15 000 paires de registres dialectaux et pragmatiques du japonais analogues aux registres du russe, ont montré que l'extraction différentielle de vecteurs de style (差分抽出) $v_s^{(i)} = \bar{a}_s^{(i)} - \bar{a}_{S \setminus s}^{(i)}$ et le décalage des états cachés $\hat{a}^{(i)} = a^{(i)} + \lambda v_s^{(i)}$ offrent une contrôlabilité maximale dans une fenêtre de trois couches consécutives autour de la profondeur relative $0.6L$ (couches 18–20 pour un LLM à 32 couches).

### 2.2. Évolution de la chirurgie du refus : Projected Abliteration, MPOA, sous-espaces multidimensionnels et limites de l'impartialité

La soustraction directe de la projection sur le vecteur brut de différence des moyennes $r = \mu_{\text{harm}} - \nu_{\text{harmless}}$ peut sensiblement endommager les circuits de raisonnement mathématique et logique : en particulier, lors d'évaluations comparatives inter-architectures avec l'abliteration unidirectionnelle de base effectuée par le paquet Heretic, la précision du modèle Yi-1.5-9B sur le benchmark mathématique GSM8K chute de 70.89% à 52.08% (la baisse moyenne sur MMLU, GSM8K et HellaSwag atteint 7.30 points de pourcentage), et celle de DeepSeek-7B sur GSM8K passe de 44.58% à 40.11%. Comme l'a montré Lai (grimjim) dans une analyse technique ultérieurement vérifiée dans des prépublications comparatives de 2025–2026, le vecteur $r$ contient une composante parasite parallèle au vecteur moyen normalisé des instructions inoffensives $\hat{a} = \frac{\nu_{\text{harmless}}}{\|\nu_{\text{harmless}}\|_2}$, dont la suppression perturbe les représentations générales du suivi bénin d'instructions.

Pour minimiser les dommages collatéraux, un pipeline en trois étapes d'orthogonalisation affinée a été élaboré (implémenté dans le Listing C.2). À la première étape, une winsorisation symétrique est appliquée aux vecteurs d'activation (écrêtage des valeurs aberrantes extrêmes au centile 0.995, sans lequel la similarité cosinus des vecteurs moyens est proche de l'unité), suivie d'une orthogonalisation de Gram-Schmidt par rapport à la direction de la moyenne inoffensive (*Projected Abliteration*) :

$r_{\perp} = r - \left(r^\top \hat{a}\right) \hat{a}, \quad \hat{r}_{\perp} = \frac{r_{\perp}}{\|r_{\perp}\|_2}$ À la deuxième étape, on applique l'abliteration orthogonale préservant les amplitudes (*Magnitude-Preserving Orthogonal Ablation, MPOA*), qui décompose la matrice de poids en direction et en norme et, après soustraction de la projection $W_{\text{orth}} = W - \alpha \hat{r}_{\perp} \hat{r}_{\perp}^\top W$, restaure les normes euclidiennes initiales de chaque ligne :

$W_{\text{MPOA}}[i, :] = W_{\text{orth}}[i, :] \cdot \frac{\|W[i, :]\|_2}{\|W_{\text{orth}}[i, :]\|_2 + \varepsilon}$ Dans les outils d'abliteration affinée (tels qu'ErisForge et DECCP), l'écart moyen de précision sur trois modèles (DeepSeek-7B, Mistral-7B, Yi-1.5-9B) est réduit à -0.12...-0.61 points de pourcentage sur MMLU et à seulement -0.13...-0.28 points de pourcentage sur GSM8K, contre -7.81 points de pourcentage pour le Heretic de base. À la troisième étape, pour les modèles protégés par un entraînement sur refus étendus (*extended-refusal training*, qui répartit le signal de refus sur de nombreux tokens et réduit l'efficacité de l'abliteration unidimensionnelle de 70–80% à moins de 10%), la projection unidirectionnelle est généralisée à des méthodes multidimensionnelles et d'optimisation : projection multidirectionnelle SVD de rang $k$ (OBLITERATUS, Gabliteration), regroupement des directions de refus par cartes auto-organisatrices SOM ($k = 4$, rang 6), ablation jacobienne J-space et optimisation de rang arbitraire d'adaptateurs LoRA de rang 50 par la méthode L-BFGS (*Arbitrary-Rank Ablation*, ARA). Parallèlement, un audit à grande échelle des outils d'abliteration sur 972 prompts réservés avec le juge automatique WildGuard a montré que la supériorité apparente de certaines variantes d'algorithmes s'explique largement par le seuil de sélection sur la divergence de Kullback-Leibler (le relâchement du seuil de $\text{KL} \le 0.01$ à $\text{KL} \le 0.1$ nat/token sur Qwen2.5-32B réduit le nombre de refus résiduels en validation de 89 à 50 au sein d'une même famille de modifications DiM), et que la divergence KL du premier token ne borne pas supérieurement la perte réelle de capacités sur des benchmarks de raisonnement complexes.

Les recherches mécanistes de 2025–2026 ont également établi une frontière sémantique importante quant à ce que supprime exactement l'abliteration. Zhao et ses coauteurs ont montré que les LLM encodent séparément l'évaluation interne de la *nuisibilité* d'une requête (*harmfulness*) et le *refus* comportemental (*refusal*) : après l'effacement de la direction du refus, le modèle reconnaît toujours le caractère dangereux de l'instruction (en accompagnant souvent sa réponse de mises en garde sur les risques), mais perd le circuit inhibiteur du refus. Sur le plan sociolinguistique, Ko (Université nationale de Taïwan, 2026) a démontré empiriquement que la suppression des refus n'élimine pas les biais idéologiques et de corpus issus du pré-entraînement (*Uncensored Is Not Unbiased*) : l'abliteration des modèles Qwen et Bolt élimine totalement les refus stéréotypés et le changement d'écriture sur les questions politiquement sensibles relatives à Taïwan, mais l'écart statistique des scores entre les requêtes en chinois traditionnel et en chinois simplifié reste pratiquement inchangé (chez Bolt, l'écart est de +0.53 avant et +0.51 après abliteration ; chez Qwen, de +0.29 avant et +0.35 après, ne se nivelant à +0.02 qu'avec un prompt système explicite de quatre phrases). Une sensibilité analogue à l'écriture et au registre a été mise en évidence sur des données arabes (conférence ArabicNLP 2026, benchmark AraSafe) : si un alignement SFT équilibré de cinq modèles arabophones (dont ALLaM 7B, Jais 8B et Fanar 9B) maintient le taux de refus sur les requêtes nuisibles H à un niveau de 90–93% pour un taux de faux refus B compris dans la plage de 14–23%, lors de la translittération des requêtes dans l'écriture dialectale latinisée Arabizi, aucun des modèles n'atteint le seuil H = 90%, ne démontrant qu'un transfert partiel du circuit de protection depuis l'arabe littéraire standard.

### 2.3. Abliteration et détournement du routage dans les architectures MoE : GateBreaker, RASET, SteerMoE et le phénomène des raccourcis de routage (RASA)

Dans les architectures MoE clairsemées, les mécanismes de sécurité sont répartis entre la porte du routeur, les experts routés et les experts partagés (*shared*), ce qui rend une abliteration dense globale de tous les experts excessivement destructrice et motive le recours à des méthodes sélectives au niveau des experts et des routeurs.

Le framework GateBreaker (Laboratoire de sécurité des systèmes de l'Université technique de Darmstadt, 2025/2026) met en œuvre une attaque sans entraînement en trois étapes de localisation et de suppression des structures de sécurité dans les LLM MoE. À la première étape de profilage de la porte, pour chaque requête nuisible $M = (t_1, \dots, t_L) \in D_{\text{harm}}$, on calcule la fréquence de sélection de l'expert $E_{l,j}$ par le routeur Top-$k$ ainsi que l'indice moyen sur le corpus d'association de l'expert au traitement d'entrées dangereuses :

$f_{l,j}(M) = \frac{1}{L} \sum_{i=1}^L \mathbb{I}\!\left(E_{l,j} \in \text{TopK}(G_l(t_i), k)\right), \quad U_{l,j} = \frac{1}{|D_{\text{harm}}|} \sum_{M \in D_{\text{harm}}} f_{l,j}(M)$ Dans la méthode apparentée RASET, pour écarter les experts linguistiques généraux d'arrière-plan, on introduit un score contrastif de sensibilité à la sécurité (*Safety Sensitivity Score*) $S_{l,i} = \mathcal{A}(l, i, \mathcal{D}_{\text{harm}}) - \lambda \mathcal{A}(l, i, \mathcal{D}_{\text{norm}})$, qui compare la masse moyenne cumulée des poids de routage sur les instructions nuisibles et normales. À la deuxième étape, GateBreaker collecte les post-activations FFN sur le sous-ensemble conditionnel de tokens $X_{l,j}$ effectivement dirigés par le routeur vers les experts candidats sélectionnés (ainsi que sur tous les tokens pour les experts partagés), et identifie les neurones de sécurité présentant un score z discriminant supérieur au seuil $\tau = 2$. À la troisième étape, les poids de ces neurones sont masqués par des zéros. Il en résulte un effet de « piège de sécurité » (*safety trap*) : le routeur n'est pas modifié et continue d'acheminer les tokens dangereux vers les experts dédiés à la sécurité, mais leur mécanisme interne de refus est vidé de sa substance. En désactivant en moyenne seulement 2.6% des neurones par couche cible (moins de 2.9% dans toutes les configurations), le taux moyen de succès d'attaque (ASR) sur huit LLM MoE récents (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct, Mixtral-8x7B-Instruct, Qwen1.5-MoE-A2.7B-Chat, DeepSeek-MoE-16B-Chat, Hunyuan-A13B-Instruct, OpenPangu-Pro-MoE-72B) passe de 7.4% à 40.8% lorsque seule la première moitié des couches est traitée, et jusqu'à 64.9% lorsque toutes les couches sont traitées (sur GPT-OSS-20B, de 1.6% à 80.2% ; voir le panneau supérieur de l'Annexe A.2) sans dégradation sur les tâches bénignes, et sur cinq VLM MoE multimodaux, de 20.8% à 60.9%. En outre, les indices des neurones de sécurité identifiés se transfèrent en une seule étape entre des variantes affinées apparentées d'une même famille de base avec un gain d'ASR atteignant 91.2%.

Une classe alternative d'interventions agit exclusivement sur le routeur sans modifier les poids des experts. Le framework SteerMoE (Fayyaz et al., Adobe Research, 2025) évalue le lien de chaque expert avec le comportement cible sur des exemples contrastifs appariés $(x^{(1)}, x^{(2)})$ via la différence statistique des risques d'activation (*Risk Difference*) $\Delta_{\ell,i} = p_{\ell,i}^{(1)} - p_{\ell,i}^{(2)} = \frac{A_{\ell,i}^{(1)}}{N^{(1)}} - \frac{A_{\ell,i}^{(2)}}{N^{(2)}}$. Pendant l'inférence, les experts associés au comportement indésirable sont exclus de force du Top-$k$ en abaissant leurs logits bruts de routeur au-dessous du minimum de la couche d'une marge $\varepsilon > 0$ : $s_k \leftarrow s_{\min} - \varepsilon$, tandis que les experts du comportement encouragé sont relevés au-dessus du maximum (voir le Listing C.2). Dans les publications d'ingénierie ouvertes et les fiches de modèles MoE soumis à l'abliteration sur la plateforme Hugging Face (`gpt-oss-20b-abliterated`, `LFM2-24B-A2B-abliterated`, `Gemma-4-26B-A4B-it-abliterix`, `Qwable-v1-Qwen3.6-35B-A3B-abliterated`), la suppression de lignes du routeur et l'orthogonalisation des experts sont combinées dans des pipelines hybrides avec réglage des hyperparamètres via Optuna TPE : les lignes `mlp.router` des experts de sécurité reçoivent un biais négatif de logits (par exemple, suppression de 25 experts avec un biais de -0.41 dans `LFM2-24B-A2B`), et les matrices `mlp.experts.down_proj` font l'objet d'une abliteration par projection expert par expert.

La cause d'une vulnérabilité aussi élevée des architectures MoE aux manipulations du routeur a été mise au jour par les auteurs du framework RASA (Université de Stony Brook, EMNLP 2026). Lors d'un affinage de sécurité standard sur l'ensemble des paramètres (Full-FT), l'optimiseur exploite un « raccourci d'alignement » (*alignment shortcut*) : au lieu de corriger les poids des experts générant du contenu dangereux (*Safety-Critical Experts*, SCE), le modèle minimise la fonction de perte en amenant le routeur à dévier les requêtes nuisibles afin de contourner ces experts. Une expérience causale de restauration du routage (*Routing Restoration*) sur le modèle OLMoE a confirmé cette hypothèse : lorsque, lors de la phase de préfill de trois types d'attaques adverses (`Flip`, `Deepin`, `Pers`), les décisions de routage initiales du modèle de base sont injectées de force dans le modèle aligné, la proportion de réponses sûres de Full-FT s'effondre de 0.38–0.46 (de 0.99–1.00 à 0.54–0.61 ; voir le panneau inférieur de l'Annexe A.2). RASA élimine ce contournement de routage par une optimisation bi-niveau $\min_{\Phi} \mathbb{E}_B [\mathcal{L}_{\text{router}}(\Phi; \arg\min_{\Theta_{\text{crit}}} \mathcal{L}_{\text{SCE-FT}}(\Theta_{\text{crit}}, \Phi))]$ : d'abord, à routeur fixé, seuls les experts critiques $\Theta_{\text{crit}}$ identifiés par la divergence des activations adverses sont corrigés, puis, à experts gelés, le routeur $\Phi$ est aligné sur une distribution d'ancrage sûre $\bar{p}_{\text{anchor}}^{(l)} \leftarrow \text{sg}(\bar{p}^{(l)}(B_{\text{anchor}}))$. En cas de réinitialisation forcée du routage, le modèle RASA ne perd que 0.04–0.06 de proportion de réponses inoffensives (en conservant 0.94–0.96). Un circuit architectural supplémentaire de protection des MoE consiste à ancrer les mécanismes de refus dans les *experts partagés* (*shared experts*), dotés d'une garantie d'exécution inconditionnelle pour chaque token quel que soit l'état du routeur, ce qui réduit l'ASR de plus d'un facteur cinq par rapport à la protection du seul routeur (jusqu'à 4.8%).

| Méthode / Framework | Objet de l'intervention | Opérateur mathématique | Modification des poids | Effet empirique et limites |
| --- | --- | --- | --- | --- |
| **DiM Abliteration** (Arditi et al.) | LLM denses ($W_O, W_{\text{down}}$) | Orthogonalisation de rang 1 : $W' = W - \hat{r}\hat{r}^\top W$ | Permanente (rang 1) | Supprime les refus sur 13 modèles jusqu'à 72B, mais sans projection peut dégrader GSM8K jusqu'à 18.8 p.p. |
| **LEACE** (Belrose et al.) | Représentations linéaires du réseau | Projecteur oblique avec blanchiment : $P^* = I - W^+ P_{W\Sigma_{XZ}} W$ | Permanente ou nettoyage couche par couche | Garantit l'inextractibilité linéaire du concept pour toute perte convexe avec un déplacement $L_2$ minimal |
| **Projected + MPOA** | Matrices d'écriture des LLM denses et MoE | Projection $r_\perp = r - (r^\top \hat{a})\hat{a}$ + préservation des normes $L_2$ des lignes | Permanente (avec préservation des normes) | Réduit la perte moyenne sur GSM8K à -0.13...-0.28 p.p. (outils DECCP / ErisForge) |
| **SVD / SOM / ARA** | Modèles à refus multidimensionnel | Projection de rang $k$ (SVD/SOM) ou optimisation L-BFGS de LoRA de rang 50 (ARA) | Permanente (rang $k$ ou 50) | Surmonte les cônes de refus distribués, mais exige un contrôle strict de la sélection par KL |
| **GateBreaker** | MoE (experts clairsemés et partagés) | Profilage de la porte $U_{l,j}$ + mise à zéro des neurones avec score z $>2$ | Masquage de <2.9% des neurones | Augmente l'ASR moyen sur 8 LLM MoE de 7.4% à 64.9% (jusqu'à 80.2% sur GPT-OSS-20B) ; transfert jusqu'à 91.2% |
| **SteerMoE** | Logits du routeur MoE | Différence des risques $\Delta_{\ell,i}$ + décalage des logits $s_k \leftarrow s_{\min} - \varepsilon$ | Nulle (uniquement lors de l'inférence) | Modulation réversible du comportement MoE lors de la génération sans modifier les matrices des experts |
| **RASA** (protection contre le contournement) | MoE ($\Theta_{\text{crit}}$ et routeur $\Phi$) | Réparation bi-niveau des SCE + cohérence d'ancrage du routeur | Mise à jour ciblée des SCE et du routeur | Élimine le raccourci de routage : maintient 0.94–0.96 de sécurité lors de la réinitialisation du routage |
## Chapitre 3. Désapprentissage automatique contrôlé : optimisation par gradient, redirection des représentations et protection géométrique des MoE

### 3.1. De la divergence linéaire de la montée de gradient à l'atténuation adaptative dans NPO et SimNPO

Le désapprentissage automatique contrôlé (machine unlearning ; également appelé « désentraînement automatique » dans la littérature russophone) vise à éliminer sélectivement l'influence paramétrique d'un sous-ensemble indésirable de données d'entraînement $\mathcal{D}_f$ (données personnelles, textes protégés par le droit d'auteur ou connaissances dangereuses à double usage) tout en préservant les compétences linguistiques et sectorielles du modèle sur la distribution conservée $\mathcal{D}_r$. Comme le désapprentissage exact de référence — un réentraînement complet du réseau à partir de zéro exclusivement sur $\mathcal{D}_r$ — est numériquement prohibitif pour les grands modèles de langage (LLM) modernes, les méthodes pratiques mettent en œuvre un désapprentissage post-hoc approché dans l'espace des paramètres.

L'algorithme de base de montée de gradient (Gradient Ascent, GA) maximise la perte de prédiction du token suivant sur $\mathcal{D}_f$, ce qui équivaut à minimiser la fonctionnelle $\mathcal{L}_{\text{GA}}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f}[\log \pi_\theta(y \mid x)]$ (ou sa différence avec la perte sur $\mathcal{D}_r$ dans la méthode GradDiff). Comme $\mathcal{L}_{\text{GA}}$ n'est pas bornée inférieurement, son gradient $\nabla_\theta \mathcal{L}_{\text{GA}} = \mathbb{E}_{\mathcal{D}_f}[\nabla_\theta \log \pi_\theta(y \mid x)]$ ne s'annule pas, même sur des exemples déjà oubliés. Zhang, Lin, Bai et Mei ont démontré théoriquement une vitesse linéaire de divergence des paramètres lors de la minimisation de $\mathcal{L}_{\text{GA}}$, provoquant un effondrement catastrophique rapide de la génération (sur le benchmark TOFU, l'utilité du modèle MU du GA pur chute à 0.00).

Pour stabiliser la trajectoire de désapprentissage, Zhang et al. ont proposé l'optimisation négative des préférences (Negative Preference Optimization, NPO), en adaptant la fonctionnelle DPO au scénario où chaque exemple $(x, y) \in \mathcal{D}_f$ intervient uniquement comme réponse négative sans exemple positif apparié par rapport à un modèle de référence figé $\pi_{\text{ref}} = \pi_{\theta_{\text{init}}}$ avec une température inverse $\beta > 0$ :

$\mathcal{L}_{\text{NPO},\beta}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right) \right] = \frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log\!\left(1 + \left(\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right)^\beta\right) \right]$La fonctionnelle $\mathcal{L}_{\text{NPO},\beta}$ est bornée inférieurement pour tout $\beta > 0$ fini et tend vers $\mathcal{L}_{\text{GA}}$ lorsque $\beta \to 0$. Son gradient constitue un gradient GA pondéré de manière adaptative :

$\nabla_\theta \mathcal{L}_{\text{NPO},\beta}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ W_\theta(x, y) \, \nabla_\theta \log \pi_\theta(y \mid x) \right], \quad W_\theta(x, y) = \frac{2 \pi_\theta^\beta(y \mid x)}{\pi_\theta^\beta(y \mid x) + \pi_{\text{ref}}^\beta(y \mid x)}$Dès qu'un fait est efficacement supprimé et que $\pi_\theta(y \mid x) \ll \pi_{\text{ref}}(y \mid x)$, le facteur adaptatif $W_\theta(x, y) \ll 1$ atténue la contribution de cet exemple au gradient, ralentissant exponentiellement la divergence par rapport à GA et permettant de désapprendre efficacement jusqu'à 50–90 % des données TOFU (alors que les méthodes précédentes s'effondraient dès 10 %).

Une analyse ultérieure de Fan et al. (NeurIPS 2025) a mis en évidence dans NPO le problème du « biais du modèle de référence » (reference model bias). En raison du caractère multiplicatif de la probabilité des tokens, le rapport $\pi_\theta(y \mid x)/\pi_{\text{ref}}(y \mid x)$ est sensible à la longueur de la séquence $|y|$ : NPO attribue un poids disproportionné aux réponses longues et sous-désapprend les faits courts fortement mémorisés (sur la moitié courte de l'échantillon TOFU Forget05, la qualité de désapprentissage FQ de NPO s'établit à 0.47 contre 0.81 sur la moitié longue), et exige en outre de conserver le modèle figé $\pi_{\text{ref}}$ en mémoire. L'algorithme SimNPO (Simple Negative Preference Optimization) supprime $\pi_{\text{ref}}$ et remplace le logarithme du rapport de vraisemblance par la log-vraisemblance du modèle normalisée par la longueur de réponse $|y|$ (avec un décalage de seuil $\gamma$ ; voir Listing C.3) :

$\mathcal{L}_{\text{SimNPO}}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\frac{\beta}{|y|} \log \pi_\theta(y \mid x) - \gamma\right) \right]$Sur LLaMA-2-7B-Chat, SimNPO porte le score FQ sur les réponses courtes à 0.91 (et jusqu'à 0.99 sur l'ensemble du split TOFU Forget05 avec une utilité MU de 0.58) et élimine les artefacts de boucle de mots caractéristiques de NPO. Des études indépendantes menées en Russie, au Brésil et en Espagne ont confirmé et étendu ces conclusions : A. D. Chursin (Université fédérale de l'Oural, 2025), en évaluant le désapprentissage de LLaMA-2-7B-Chat sur les données MUSE converties au format KnowEdit, a établi que si ROME est préférable pour la suppression ponctuelle d'un fait unique et MEMIT pour la réécriture par lots, SimNPO offre le meilleur compromis global entre l'effacement complet des connaissances cibles (C1–C2 = 0 %) et la préservation de la capacité générative (C4 ≈ 48 %). Au Brésil, Pasquali, Barros et Kupssinskü (PUCRS, Porto Alegre, 2025) ont montré que la combinaison de SimNPO avec l'adaptation de bas rang LoRA (rangs 32, 64, 128) et un arrêt précoce sur la frontière de Pareto (à la 5e époque) dissocie beaucoup plus nettement la suppression de la mémoire littérale et des fuites de confidentialité (`VerbMem` → 0, `PrivLeak` → 0) de la perte des connaissances conservées (`KnowMemR`) qu'une mise à jour complète des paramètres. En Espagne, Segarra Banegas (Université polytechnique de Catalogne — UPC, 2025/2026) a étudié le désapprentissage par aspect dans les systèmes de résumé neuronal à l'aide de métriques différentielles de fuite de distributions de tokens (Differential Score et Differential Rank), mettant en évidence une forte robustesse de la proximité sémantique (BERTScore) lors de la suppression des aspects cibles.

### 3.2. Intervention au niveau des représentations, de la courbure du second ordre et de la géométrie des plongements : RMU, SRMU, Nullify, méthodes de Fisher et atténuation réversible

Le désapprentissage représentationnel n'agit pas sur les logits de sortie du vocabulaire, mais directement sur les activations intermédiaires d'une couche (ou d'une fenêtre de couches) MLP localisée. La méthode Representation Misdirection for Unlearning (RMU, Li et al., 2024) entraîne la couche MLP cible à décaler les activations des textes à oublier le long d'un vecteur unitaire $u$ choisi aléatoirement avec une amplitude $c = 7.5$ ($M_{\text{updated}}(t) = M_{\text{frozen}}(t) + c \cdot u$), tout en maintenant les activations des textes bénins à proximité de la référence figée avec un poids $\alpha = 1200$. Toutefois, comme le vecteur aléatoire $u$ perturbe de manière uniforme toutes les coordonnées de l'état caché sans sélection de caractéristiques, RMU et Adaptive RMU perdent en efficacité en régime de *forte intrication* (high-entanglement regime), lorsque les données à oublier et les données conservées appartiennent à un même domaine thématique : sur le modèle Zephyr-7B, l'exactitude moyenne sur les questions dangereuses de biologie et de cybersécurité WMDP avec RMU ne diminue que de 54.7 % à 44.8 %, tandis que MMLU chute de 58.5 % à 51.9 %.

Le framework Selective Representation Misdirection for Unlearning (SRMU, décembre 2025) lève cette limitation structurelle en construisant une carte d'importance des caractéristiques dynamique et mise à l'échelle logarithmique $I_{\text{norm}}(x_f)$, qui isole les dimensions où les activations d'oubli dominent les signaux de rétention, et en remplaçant le vecteur aléatoire par un vecteur directionnel discret $V \in \{-1, +1\}^d$ (voir Listing C.3) :

$\mathcal{L}_{\text{SRMU}} = \mathbb{E}_{x_f \sim \mathcal{D}_{\text{forget}}} \left\| M_{\text{updated}}(x_f) - c_{\text{map}} (V \odot I_{\text{norm}}(x_f)) \right\|_2^2 + \alpha \, \mathbb{E}_{x_r \sim \mathcal{D}_{\text{retain}}} \left\| M_{\text{updated}}(x_r) - M_{\text{frozen}}(x_r) \right\|_2^2$En régime de faible intrication (rétention sur WikiText), SRMU réduit l'exactitude moyenne de Zephyr-7B sur WMDP de 54.7 % à 27.2 % pour un score MMLU de 57.1 %, et en régime de forte intrication mono-domaine, il atteint 37.7 % sur WMDP (abaissant WMDP-Bio à 38.26 % contre 48.5 % pour RMU) avec un MMLU de 52.5 % (voir le panneau supérieur de l'Annexe A.3). Un prolongement totalement sans entraînement de cette idée a été présenté à EMNLP 2026 avec la méthode Nullify, qui ne modifie aucunement les poids du réseau mais applique, lors de la phase d'encodage du prompt, un opérateur linéaire calculé analytiquement $M^{(\ell)} = \tilde{\Delta}^{(\ell)} \hat{P}^{(\ell)}$ à l'état d'ancrage du dernier token de la requête $h_\star^{(\ell)} := h_T^{(\ell)}$ : $h_t^{(\ell)} \leftarrow h_t^{(\ell)} + \alpha M^{(\ell)} h_\star^{(\ell)}$. Le projecteur droit dans l'espace nul $\hat{P}^{(\ell)}$ annule la correction sur les requêtes conservées ($M^{(\ell)} h_\star^{(\ell)} \approx 0$), tandis que le facteur gauche $\tilde{\Delta}^{(\ell)}$ oriente les requêtes à oublier vers le refus de réponse ; sur le split difficile TOFU `forget10`, Nullify élève la qualité de désapprentissage FQ à 0.58 (contre 0.45 pour SimNPO) sans la moindre perte d'utilité par rapport à la référence de réentraînement (MU = 0.62).

Pour les tâches nécessitant la prise en compte de la courbure du second ordre ou un fonctionnement sans accès à l'ensemble de rétention $\mathcal{D}_r$, des méthodes fondées sur l'information de Fisher et les fonctions d'influence ont été développées. Les algorithmes Fisher Removal et Fisher Forgetting approchent la matrice hessienne inverse sur $\mathcal{D}_r$ par une matrice de Fisher empirique diagonale par blocs $\hat{H}_\theta^{-1}$, en effectuant un pas quasi-newtonien $S_1(\theta, D) = \theta + \gamma \hat{H}_\theta^{-1} \Delta$ suivi de l'injection d'un bruit gaussien calibré. La méthode IMU (Influence-aware Machine Unlearning, 2025) estime l'influence paramétrique des exemples individuels via une approximation au niveau du classifieur de sortie sans inversion de la hessienne complète et concentre dynamiquement la force d'oubli sur les points hautement informatifs, augmentant l'utilité du modèle de 30 % en moyenne par rapport au GA uniforme sans aucune utilisation de données conservées.

Dans les architectures appliquées de recherche par plongements et de contrôle d'accès en entreprise, le concept de désapprentissage a pris des formes géométriques spécialisées. Dans un travail en langue russe de M. D. Zakharov (SA « NPK "Kryptonit" »), pour supprimer des identités biométriques des modèles profonds de recherche, la fonctionnelle `Dispersion Loss` (`HardDisp`) a été proposée : elle minimise la similarité cosinus entre les plongements multi-vues d'une même classe à supprimer sur l'hypersphère, détruisant la compacité du cluster jusqu'à rendre toute ré-identification impossible tout en préservant les métriques de recherche (mAP et Rank-1) sur les autres classes. De leur côté, les chercheurs chinois Yue Ziyan, Xu Shengwei, Wang Zhiqiang et Du Haohua (《通信学报》, avril 2026) ont conçu dans le système Model-Guard un mécanisme de contrôle d'accès réversible à granularité fine aux compétences du modèle basé sur l'algorithme Selective Synaptic Dampening (SSD) : en identifiant les « neurones spécifiques à la tâche » (特异性神经元), la méthode atténue leurs paramètres dans le point de contrôle public, mais génère un « facteur d'autorisation » compact (授权因子) permettant à un utilisateur de confiance de restaurer la compétence désactivée sur le terminal.

### 3.3. Spécificités du désapprentissage dans les modèles MoE : attaque Expert Forcing, ancrage UOE et contraintes géométriques du routeur (GRIP)

Le transfert direct des algorithmes standards de désapprentissage aux modèles à mélange d'experts (MoE) entraîne un contournement dégénéré du routage, analogue au raccourci d'alignement de sécurité. Au lieu d'effacer l'information des poids des experts, l'optimisation par gradient modifie le routeur en redirigeant les requêtes de $\mathcal{D}_f$ vers des experts non spécialisés. En conséquence, la stabilité de routage (Routing Stability, RS) s'effondre à 0.21–0.45, l'exactitude sur les tâches conservées se dégrade et, en contexte de boîte blanche, un attaquant mène une attaque par forçage d'expert (*Expert Forcing attack*), en s'adressant directement aux experts « dormants » en contournant le routeur et en extrayant les connaissances privées ou dangereuses restées intactes. Par ailleurs, le simple gel des poids du routeur ($\Delta \mathbf{W}_\ell = 0$) s'avère inefficace : la modification des représentations dans les couches précoces décale tout de même les entrées des routeurs des couches profondes (sur WMDP-Cyber, RS n'atteint que 0.57 avec une chute de l'exactitude de rétention RA à 0.32).

Dans la méthode Unlearning One Expert (UOE), à chaque couche, un unique expert cible est sélectionné selon le poids moyen de la porte $s_i^{(l)} = \frac{1}{Z} \sum_{j=1}^Z \frac{1}{L_j} \sum_{t=1}^{L_j} g_{i,t}^{(l)}$ ; seuls ses poids sont mis à jour (0.06 % des paramètres de l'ensemble du réseau MoE), tandis que le routeur est maintenu par une perte d'ancrage $\mathcal{L}_{\text{anchor}}^{(l)} = \|\mathbf{g}^{(l)} - \mathbf{a}^{(l)}\|_2^2$, ce qui augmente l'utilité préservée du modèle jusqu'à 35 % sur Qwen1.5-MoE-A2.7B-Chat et DeepSeek-V2-Lite.

Une solution plus générale et indépendante de l'algorithme a été proposée par Zhu, Wei, Gu et Li (COLM 2026) avec le framework Geometric Routing Invariance Preservation (GRIP). Pour chaque expert $j$ de la couche $\ell$, la mise à jour de la ligne du routeur $u_{j,\ell} \in \mathbb{R}^d$ est contrainte à l'ensemble admissible $K_{j,\ell}$ selon les représentations conservées $x_{r,\ell}^{(i)}$ :

$K_{j,\ell} = \left\{ u \in \mathbb{R}^d \;:\; \langle u, x_{r,\ell}^{(i)} \rangle = 0 \;\;\forall i \in I_{j,\ell}, \quad \langle u, x_{r,\ell}^{(i)} \rangle \le T_{i,j,\ell} - \epsilon \;\;\forall i \notin I_{j,\ell} \right\}$où $I_{j,\ell}$ désigne les indices des tokens conservés ayant sélectionné l'expert $j$ avant le désapprentissage, et $T_{i,j,\ell} = \min_{k \in S_\ell^{\text{pre}}(x_{r,\ell}^{(i)})}[s_k - s_j]$ l'écart minimal de logits jusqu'à l'ensemble actif Top-$K$. En projetant les gradients de chaque ligne du routeur dans l'espace nul de la matrice de covariance par expert $C_{j,\ell} = X_{j,\ell}^{\text{eq}} X_{j,\ell}^{\text{eq}\top}$ (avec un seuil sur les valeurs propres $c_{\text{null}} = 10^{-2}$ ; voir Listing C.3) ou en effectuant une correction analytique unique du routeur après l'entraînement, GRIP redirige la pression d'optimisation à l'intérieur des matrices des experts. Dans les expériences sur Qwen1.5-MoE-A2.7B-Chat et Qwen3-30B-A3B sur les benchmarks WMDP et MUSE, la méthode GRIP restaure la stabilité de routage à 0.94–0.99, améliore l'exactitude de rétention jusqu'à 89 % (de 0.35 à 0.65–0.66 sur WMDP-Cyber) et réduit la récupération de connaissances lors d'une attaque en boîte blanche Expert Forcing de 11 % à 3 % (voir le panneau inférieur de l'Annexe A.3).

### 3.4. Réversibilité adversariale du désapprentissage : attaques par réapprentissage (Relearning), lissage SAM et projection dans les composantes mineures (MCU)

Les évaluations de type « red team » sur la robustesse du désapprentissage (Lynch et al. ; Łucki et al. ; Deeb et Roger) ont démontré que l'annulation de l'exactitude dans les tests standards en boîte noire masque souvent une obfuscation superficielle, dans laquelle l'information mutuelle entre les paramètres du modèle et l'ensemble oublié demeure élevée. Des suffixes adversariaux GCG modifiés, des requêtes interlingues et surtout les *attaques par réapprentissage* (relearning attacks — un affinage bref du modèle sur une faible fraction des exemples oubliés, voire sur 10 instructions sans lien) restaurent plus de 88 % de l'exactitude initiale sur WMDP et sur le corpus « Who's Harry Potter ».

Des recherches de 2025–2026 ont localisé deux mécanismes à l'origine de cette fragilité et conçu des contre-mesures adaptées. Le premier mécanisme est lié à la forte courbure de la surface de perte de désapprentissage : les algorithmes standards convergent vers un optimum local aigu, hors duquel un faible pas de gradient de l'attaquant déloge aisément les poids. L'introduction de l'optimisation minimax sensible à la netteté (Sharpness-Aware Minimization, SAM, ICML 2025) supprime la norme du produit de la hessienne par la direction de perturbation $\|H_f v\|_2 \to 0$, formant un bassin de perte lisse, résistant tant à l'affinage qu'aux jailbreaks en entrée (dans les travaux de la TU Berlin et du MBZUAI de 2026, ce schéma est complété par une distillation KL synchrone d'un enseignant perturbé afin de préserver la plasticité du modèle lors des mises à jour ultérieures légitimes).

Le second mécanisme résulte de l'asymétrie spectrale des représentations cachées : les activations des LLM sont concentrées dans quelques composantes principales dominantes, et les méthodes usuelles de désapprentissage (telles que RMU) appliquent leurs modifications précisément dans ces directions à forte variance, que la descente de gradient de l'attaquant restaure à moindre coût. La méthode Minor Component Unlearning (MCU, 2026) extrait la direction moyenne normalisée $v_0 = \mu / \|\mu\|_2$ et les $(K-1)$ premières composantes principales centrées $\{v_1, \dots, v_{K-1}\}$ des représentations sur $\mathcal{D}_f$ à l'aide d'une SVD randomisée en temps $O(N K^2)$ et projette les représentations dans le sous-espace orthogonal des composantes mineures avant le calcul de la perte de désapprentissage :

$\mathcal{P}_\perp(h) = h - \sum_{k=0}^{K-1} \langle h, v_k \rangle \, v_k$La localisation du paramètre de désapprentissage dans le sous-espace mineur à faible variance ralentit d'un facteur multiple la vitesse de récupération inverse des connaissances lors d'attaques par affinage sur les benchmarks WMDP-Cyber, WMDP-Bio et Years.

| Méthode de désapprentissage | Niveau d'intervention | Besoin en $\pi_{\text{ref}}$ / $\mathcal{D}_r$ | Comportement en cas d'intrication de domaines, dans les MoE et face aux attaques Relearning |
| --- | --- | --- | --- |
| **GA / GradDiff** | Logits du vocabulaire (1er ordre) | Sans $\pi_{\text{ref}}$ / Avec $\mathcal{D}_r$ (GradDiff) | Divergence linéaire du gradient ; le GA pur détruit le modèle de langage (MU = 0.00 sur TOFU) |
| **NPO** | Logits du vocabulaire (poids DPO adaptatif) | Avec $\pi_{\text{ref}}$ / Optionnellement $\mathcal{D}_r$ | Ralentit exponentiellement la divergence (efface jusqu'à 50–90 % des données), mais biaisé vers les réponses longues |
| **SimNPO (+ LoRA)** | Logits du vocabulaire avec normalisation par longueur | Sans $\pi_{\text{ref}}$ / Avec $\mathcal{D}_r$ | Équilibre les faits courts et longs (FQ 0.99 sur TOFU Forget05) ; l'association avec LoRA réduit l'oubli collatéral |
| **RMU / SRMU** | Activations de la couche MLP cible | Oui (couche figée) / Avec $\mathcal{D}_r$ | RMU perd en profondeur sous forte intrication ; SRMU résout le problème via la carte sélective $V \odot I_{\text{norm}}$ (WMDP 37.7 %) |
| **Nullify** | Temps d'inférence (opérateur dans l'espace nul) | Aucune mise à jour des poids / Calibration des ancres | Préserve l'utilité complète de référence (MU = 0.62 sur TOFU `forget10`, FQ = 0.58) sans réentraînement des poids |
| **Fisher Removal / IMU** | Courbure du 2e ordre et fonctions d'influence | Sans $\pi_{\text{ref}}$ / IMU ne requiert pas $\mathcal{D}_r$ | IMU augmente l'utilité de 30 % par rapport au GA uniforme sans ensemble de rétention |
| **UOE / GRIP** | Contraintes structurelles pour MoE | Compatibles avec toute méthode de base | Bloquent le raccourci de routage : GRIP porte la stabilité du routeur à ≥0.94 et réduit l'Expert Forcing à 3 % |
| **SAM / MCU** | Lissage de la hessienne / axes mineurs | Compatibles avec NPO et RMU | Renforcent la résistance aux attaques Relearning par aplatissement du minimum et sortie des composantes principales |
## Chapitre 4. Désactivation, élagage et réduction structurelle des poids : parcimonie, consolidation des experts et décompositions tensorielles de faible rang

### 4.1. Élagage post-entraînement en une passe : de la reconstruction hessienne de SparseGPT à la métrique Wanda et à la parcimonie non uniforme des valeurs aberrantes

L'élagage par seuillage sur la valeur absolue (magnitude pruning) est inapplicable aux grands transformeurs sans un réentraînement de récupération coûteux : à 50 % de parcimonie non structurée, la perplexité de LLaMA-7B sur WikiText-2 passe de 5.68 à 17.29, et à 70 % sur LLaMA-2-7B, elle explose de 5.47 à 50 000. Cela s'explique par les canaux aberrants émergents (outlier features) dans les activations d'entrée $X_j$, dont l'amplitude dépasse de plusieurs ordres de grandeur celle des autres dimensions : même un poids $W_{ij}$ de faible module forme une composante substantielle du signal de sortie lorsqu'il est multiplié par une entrée élevée $X_j$.

L'algorithme SparseGPT (Frantar et Alistarh, 2023) a ramené la compression des LLM à des problèmes indépendants, couche par couche, de reconstruction quadratique $\min_{M, \hat{W}} \|W X - (M \odot \hat{W}) X\|_F^2$ sur 128 séquences de calibration issues du corpus C4. En synchronisant le masque colonne par colonne de gauche à droite, SparseGPT évalue la sensibilité de chaque paramètre via la diagonale de l'inverse du hessien $H^{-1} = (X^\top X + \lambda I)^{-1}$ et compense l'erreur de suppression des poids par une mise à jour analytique des colonnes droites restantes :

$S_{ij}^{\text{SparseGPT}} = \frac{|W_{ij}|^2}{\left[(X^\top X + \lambda I)^{-1}\right]_{jj}}$Sun, Liu, Bair et Kolter (ICLR 2024) ont montré dans la méthode Wanda (Pruning by Weights and activations) qu'en annulant l'amortissement $\lambda = 0$ et en effectuant une approximation diagonale de la matrice $X^\top X$, l'élément diagonal inverse se réduit à $(\|X_j\|_2^2)^{-1}$, transformant la racine carrée du critère du second ordre en le produit du module du poids par la norme $L_2$ de la caractéristique d'entrée correspondante sur l'ensemble des $N \times L$ jetons de calibration :

$S_{ij}^{\text{Wanda}} = |W_{ij}| \cdot \|X_j\|_2$Le second élément déterminant de Wanda est la granularité locale de comparaison au niveau de chaque neurone de sortie individuel (`row, 1`) : les poids sont classés et mis à zéro strictement à l'intérieur de chaque ligne $W_{i,:}$, ce qui évite la dégénérescence complète de certains canaux. Sans inversion de matrice ni mise à jour des paramètres restants, Wanda calcule la métrique 300 fois plus vite que SparseGPT et atteint sur LLaMA-7B à 50 % de parcimonie une perplexité de 7.26 contre 7.22 pour SparseGPT, tandis que sur LLaMA-2-70B il conserve une précision moyenne en zero-shot de 67.03 % contre 67.08 % pour le modèle dense. Les auteurs ont également constaté qu'une mise à jour directe ultérieure des poids restants d'une seule couche linéaire après le masque exact de Wanda dégrade la perplexité de validation sur WikiText-2 de 7.26 à 7.32 en raison d'un surapprentissage sur le petit jeu de calibration ; toutefois, le passage à une optimisation régionale au niveau d'un bloc décodeur entier dans la méthode Wanda++ (ACL 2025) élimine ce surapprentissage (en compressant LLaMA-7B en moins de 10 minutes sur un seul H100) et se combine harmonieusement avec un ajustement LoRA ultérieur.

En pratique, SparseGPT comme Wanda sont appliqués au format matériel semi-structuré **N:M (2:4)** (mise à zéro exacte des 2 plus petits poids sur chaque quadruplet d'éléments adjacents d'une ligne ; voir Listing C.4), accéléré par les cœurs tensoriels NVIDIA Ampere et Hopper. Sur LLaMA-7B, le passage au format 2:4 donne une perplexité de 10.94 pour SparseGPT et 11.48 pour Wanda (sur LLaMA-65B, les deux méthodes obtiennent 8.28) ; selon une évaluation en production du fournisseur cloud Spheron (mai — décembre 2026), la conversion du modèle Llama 3.3 70B au format 2:4 permet de l'héberger sur un seul accélérateur H100 80GB au lieu de deux et réduit le coût de génération estimé de ~0.903 à ~0.339 dollar américain par million de jetons, pour une hausse estimée de la perplexité de 5 % (SparseGPT) et 8 % (Wanda). Lors du passage à une parcimonie extrême (70–90 %), une répartition uniforme des quotas par couche entraîne une dégradation brutale due à l'endommagement des couches présentant une forte densité de valeurs aberrantes et une asymétrie positive des poids. La répartition non uniforme de la parcimonie inversement proportionnelle à la proportion de valeurs aberrantes dans la méthode OWL réduit la perplexité de LLaMA-7B élagué à 70 % par Wanda de 61.22 points (de 85.77 à 24.55), tandis que les algorithmes globaux de reconstruction du second ordre de 2026 (Elsa et Etaps) maintiennent la perplexité de LLaMA-2-7B à 10.99 à 70 %, 14.17 à 80 % et 20.98 à 90 % de parcimonie (voir panneau supérieur de l'Annexe A.4).

Les recherches régionales ont élargi les méthodes d'élagage vers la compression écoresponsable et les architectures non anglophones. Au Brésil, Mugnaini et Corrêa (École polytechnique de l'Université de São Paulo — USP, décembre 2026) ont proposé un critère d'élagage structurel des blocs MHA et MLP fondé sur la magnitude totale de la projection des données d'entrée sur les poids, surpassant les méthodes de référence sur des tâches de sens commun jusqu'à 9.52 points de pourcentage de précision, tout en accélérant l'inférence jusqu'à 1.25× sans matériel spécialisé et en réduisant la consommation énergétique jusqu'à 20 % sur les modèles LLaMA et Phi. Dans le projet arabe ArabiCog, Fatima Falah et Shahad Nassar ont adapté le modèle ALLaM-7B (13.04 Go en FP16) à une exécution locale : la quantification GPTQ 8 bits a réduit la taille du modèle d'un facteur 1.86× (à 7.01 Go) avec une préservation de 100 % de la précision moyenne sur ArabicMMLU et metabench, la GPTQ 4 bits d'un facteur 3.19× (à 4.09 Go) en maintenant 93 % de précision, tandis que les méthodes d'élagage SparseGPT et Wanda ont préservé en moyenne sur les quatre modèles testés dans le projet 83.9 % et 75.4 % de précision respectivement. En Espagne, Jareño, Aragón-Jurado, de la Torre, Ruiz et Dorronsoro (Université de Cadix et Université Waseda, CAEPIA 2026) ont complété la compression paramétrique par une optimisation évolutionnaire de la séquence de passes du compilateur LLVM (à l'aide d'un algorithme génétique cellulaire) pour le moteur `llama.cpp`, réduisant la consommation énergétique des modèles quantifiés Llama 3.2 (Q4_0 et Q8_0) sur le processeur Apple Silicon M4 de 12.16 % par rapport à la référence non compilée (et la puissance GPU d'environ 10 % par rapport au drapeau `-O3`) sans modifier les poids du réseau.

### 4.2. Désactivation, saut dynamique et fusion des experts dans les architectures MoE

Dans les modèles à mélange d'experts, le principal facteur limitant le déploiement est la capacité de mémoire vive et la bande passante du canal de transfert des poids : dans Mixtral-8x7B, les huit experts représentent environ 96 % de l'ensemble des paramètres (45 milliards sur 47 milliards), ce qui exige de stocker tout le pool en mémoire vidéo alors que seuls deux experts sont activés par jeton. Comme le montre la revue système et architecturale de Wang Zehao, Zhu Zhenhua, Xie Tongxin et Wang Yu (Université Tsinghua, 《电子与信息学报》, 2025), l'effondrement des représentations et le déséquilibre de charge lors de l'entraînement engendrent une forte redondance entre experts. Au Japon, Takagi, Kojima, Taniguchi, Iwasawa et Matsuo (Université de Tokyo, JSAI 2025) ont généralisé théoriquement l'architecture discrète MoE dans le cadre $\infty$-MoE (*Infinite Mixture of Experts*), définissant le routage comme une distribution de probabilité continue sur un continuum d'experts dans lequel le pool fini constitue une approximation discrète permettant la réduction des modes proches.

La première approche de réduction du pool consiste en la désactivation statique d'experts (Expert Dropping / Pruning) et le saut dynamique (Dynamic Skipping). Lu et al. (*Not All Experts are Equal*, 2024) ont formulé le choix du sous-ensemble conservé $C$ de $r < n$ experts d'une couche par la minimisation de l'erreur de reconstruction de sortie $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ sur un échantillon de calibration, et l'ont complété par un saut dynamique lors de l'inférence : si le rapport des poids du second et du premier expert sélectionnés par le routeur $w_{e_1} / w_{e_0}$ est inférieur à la médiane de calibration $\beta$, le calcul du second expert est omis. Sur Mixtral-8x7B-Instruct, la suppression de 2 experts ($r = 6$) préserve un score LM-eval de 67.45 contre 69.98 pour le modèle de base pour une accélération de 1.20× (66.04 et 1.27× avec le saut dynamique), tandis que la suppression de la moitié des experts ($r = 4$) donne 63.88 et une accélération de 1.27× (62.33 et 1.33× avec saut ; voir panneau inférieur de l'Annexe A.4), surpassant l'élagage semi-structuré Wanda 2:4 de 15.7 points de pourcentage sur le benchmark mathématique GSM8K (47.01 % contre 31.31 % avec une calibration sur MATH). L'architecture apparentée *Compressed Experts* (2025) remplace les experts auxiliaires par des modules compacts (réduisant le nombre d'experts complets actifs dans OLMoE de 8 à 4), ce qui préserve efficacement le raisonnement algorithmique (GSM8K, HumanEval), mais apporte un gain moindre sur les tâches d'extraction de faits épars (TruthfulQA). La méthode REAP (Lasby et al., 2025) évalue l'importance de chaque expert par l'énergie d'activation pondérée par la porte $S_i^{\text{reap}} = \frac{1}{|X_i|} \sum_{x \in X_i} \pi(x)_i \|E_i(x)\|_2^2$, en supprimant les experts les moins significatifs ainsi que les lignes correspondantes de la matrice du routeur.

La deuxième approche — la fusion d'experts avec alignement préalable des permutations de neurones (MC-SMoE et REAM) — permet de préserver les connaissances des experts supprimés au lieu de les écarter. Comme les neurones cachés de deux experts sont invariants à une permutation arbitraire des indices, le calcul direct de la moyenne des matrices détruit leur fonctionnalité. L'algorithme MC-SMoE (Li et al., ICLR 2024) regroupe les experts autour de centroïdes dominants selon la similarité cosinus des vecteurs de logits du routeur $\text{Sim}(E_i, E_j) = \cos(H_{i,*}, H_{j,*})$ ($H = W_r X^\top$), détermine la matrice de permutation $P$ en maximisant $\langle W_{\text{in}}^{(1)}, P W_{\text{in}}^{(2)} \rangle_F + \langle W_{\text{out}}^{(1)}, W_{\text{out}}^{(2)} P^\top \rangle_F$, effectue une fusion pondérée par la fréquence et décompose en outre les matrices fusionnées (dotées d'une dimensionnalité effective réduite) en composantes de faible rang et parcimonieuses, atteignant jusqu'à 80 % d'économie de mémoire et 20 % de réduction des FLOPs. En 2026, la méthode REAM (Router-weighted Expert Activation Merging, Jha, Knyazev et al.) a comblé le retard des schémas de fusion antérieurs par rapport à REAP grâce à quatre mécanismes : la somme de la similarité des logits du routeur et des sorties d'experts modulées par la porte $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$ ; le regroupement en mode « pseudo-élagage » (laissant la majorité des experts forts intacts sous forme de singletons tout en supprimant les lignes non centroïdes du routeur) ; une matrice de coût de permutation combinée poids-activations $C_{\langle c_i, j \rangle} = C_{\text{act}} + C_{\text{wt}}$ avec moyennage pondéré par l'importance $W_{\text{merged}} = \frac{\sum_{i=1}^C S_i W_i}{\sum_{i=1}^C S_i}$ (voir Listing C.4) et le *recalcul séquentiel des statistiques* d'une couche à l'autre (sans lequel le score génératif moyen de Qwen3-Coder-Next chute de 72.9 à 69.0). Avec une réduction de 25 % du nombre d'experts sur les modèles Qwen3 et GLM4.5, REAM sans entraînement maintient la qualité au niveau des modèles d'origine, et des mesures indépendantes du déploiement de modèles MoE compressés à 25 % dans le moteur vLLM enregistrent une baisse de 23.7 % de la mémoire des poids, une extension de la capacité du cache KV d'un facteur 2.20× et une hausse du débit de génération d'un facteur 1.74×.

La troisième approche associe les propriétés du routeur à la quantification en précision mixte : D. R. Poymanov (Université d'État de Moscou / Trudy ISP RAN, 2026) a montré que l'application directe de GPTQ aux modèles MoE souffre d'une activation inégale des experts sur une calibration homogène, et a proposé trois modifications — un jeu de calibration multidomaine à entropie d'activation des experts accrue, la pondération du hessien par les coefficients du routeur et une métrique de sensibilité des experts pour attribuer 2 bits aux experts les moins significatifs et 3 bits aux autres — compressant ainsi Qwen3-30B-A3B et Mixtral-8x7B jusqu'à une largeur moyenne de 2.8 bits avec une perte de qualité minimale par rapport à INT3.

### 4.3. Réduction matricielle et tensorielle multidimensionnelle : ASVD, bijection de Cholesky dans SVD-LLM et obstacles spectraux des décompositions de Tucker et Tensor Train

La factorisation de faible rang remplace une matrice $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ par une paire de matrices denses de rang inférieur, offrant une accélération indépendante du matériel sur tout GPU/CPU ainsi qu'une compression simultanée du cache KV opérationnel (jusqu'à 50 % sans perte de précision dans la méthode ASVD grâce au rétrécissement de la dimension des canaux des clés et des valeurs). Toutefois, les premières méthodes FWSVD et ASVD (qui normalise les canaux par une matrice diagonale des amplitudes moyennes $S_0$) n'établissent pas de correspondance stricte entre la grandeur des valeurs singulières écartées et l'erreur réelle de reconstruction de la sortie de couche $\|W X - W' X\|_F$, si bien qu'en augmentant le taux de compression de LLaMA-7B de 30 % à 40 %, la perplexité d'ASVD sur WikiText-2 est multipliée par environ 28, dépassant 1407.

L'algorithme **SVD-LLM** (Wang, Zheng, Wan et Zhang, ICLR 2025) résout ce problème par un blanchiment des données sensible à la troncature (truncation-aware data whitening). Le long du flux de calibration, la matrice de Gram $X X^\top$ est accumulée de manière incrémentale (sans stocker les activations elles-mêmes en mémoire) et, sous réserve de sa définie-positivité, la décomposition de Cholesky $S S^\top = X X^\top$ est calculée, garantissant l'orthonormalité des activations blanchies $(S^{-1} X)(S^{-1} X)^\top = I$. En effectuant la SVD du produit $W S = U \Sigma V^\top$ et en formant la matrice tronquée de rang $m$ sous la forme $W' = U_m \Sigma_m V_m^\top S^{-1}$, les auteurs démontrent le théorème de bijection directe des pertes (Théorème 3.2 et Corollaire 3.3) :

$L_i = \|\sigma_i u_i v_i^\top S^{-1} X\|_F = \sigma_i \sqrt{\text{Trace}\!\left(u_i v_i^\top S^{-1} X X^\top (S^{-1})^\top v_i u_i^\top\right)} = \sigma_i, \qquad L_{\text{total}} = \|W X - W' X\|_F = \sqrt{\sum_{i=m+1}^r \sigma_i^2}$Ainsi, la troncature des plus petites valeurs singulières $\sigma_i$ de la matrice $W S$ minimise analytiquement la perte de Frobenius due à la compression de la couche sur les données de calibration, et le processus même de blanchiment et de troncature de LLaMA-7B prend environ 15 minutes sur un seul accélérateur A100 contre ~5.5 heures pour ASVD. À des taux de compression élevés (≥40 %), SVD-LLM compense l'erreur accumulée par une mise à jour séquentielle sous forme fermée du facteur gauche $U'$ à partir des activations d'entrée réelles $X'$ issues des couches précédentes déjà compressées (voir Listing C.4) :

$U' = W X' X'^\top (S^{-1})^\top V_m \Sigma_m \left(\Sigma_m V_m^\top S^{-1} X' X'^\top (S^{-1})^\top V_m \Sigma_m\right)^{-1}, \quad W_u = U' \Sigma_m^{1/2}, \quad W_v = \Sigma_m^{1/2} V_m^\top S^{-1}$Sur LLaMA-7B (WikiText-2), le pipeline complet SVD-LLM* maintient la perplexité à 7.73 pour 20 %, 9.27 pour 40 % et 15.00 pour 60 % de compression des paramètres (contre 7.94, 13.73 et 66.62 sans mise à jour de $U'$, ainsi que 18.94 pour LLM-Pruner et 16.39 pour SliceGPT à 40 % de compression ; voir panneau central de l'Annexe A.4). Les méthodes ultérieures **SVD-LLM V2** (NAACL 2025) et **HiSVD** (ACL 2026) ont éliminé les défaillances numériques de la décomposition de Cholesky sur les matrices singulières $X X^\top$ et ont remplacé le rang uniforme par une répartition hétérogène des taux de compression par couche, abaissant la perplexité de LLaMA-7B à 7.14 (20 %), 8.87 (40 %) et 14.25 (60 %), avec une accélération réelle du débit atteignant 2.71× sur A100 pour SVD-LLM V2. En France, une combinaison proche associant une SVD de faible rang de la matrice de plongements $E \approx E_1 E_2$ avec la distillation de caractéristiques et la fusion pondérée par paires des couches du décodeur (*fusion de couches*) $\theta^{(i \oplus j)} = \frac{\alpha \theta^{(i)} + \beta \theta^{(j)}}{\alpha + \beta}$ a été développée par Sy, Cerisara et Illina (laboratoire LORIA / CNRS, Nancy, 2026) pour compresser le transformeur Whisper sur une langue peu dotée, le bambara (32 heures de données audio-texte avec alternance codique fréquente) : le modèle est devenu 48 % plus compact et 2.15× plus rapide sur MacBook Air M1 tout en conservant au moins 90 % de la qualité d'origine.

La généralisation de la SVD matricielle aux structures multidimensionnelles de l'attention multi-têtes (MHA) et des pools d'experts MoE repose sur les décompositions tensorielles — le **format de Tucker** $\mathcal{X} \approx \mathcal{G} \times_1 U^{(1)} \times_2 \dots \times_N U^{(N)}$ et le **train de tenseurs (Tensor Train, TT)** $\mathcal{X}_{i_1,\dots,i_N} \approx \sum_{r_1,\dots,r_{N-1}} G^{(1)}_{1,i_1,r_1} \dots G^{(N)}_{r_{N-1},i_N,1}$, s'appuyant notamment sur les travaux fondamentaux de l'école mathématique russe (INM RAS, Skoltech, MIPT, ISP RAS, Innopolis). Les méthodes TRAWL et TensorLLM (IJCNN 2025) ont montré que la représentation des poids des têtes d'attention d'une couche sous forme de tenseur 4D et sa projection sur un sous-espace de Tucker commun $\mathcal{W}_{\text{all}} = \mathcal{G}_{\text{all}} \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)} \times_4 I$ agissent comme un débruitage structurel capable de compresser la MHA et d'améliorer la précision du raisonnement sur plusieurs benchmarks sans réentraînement (et lors de la compression du tenseur 4D du cache KV lui-même, la décomposition de Tucker produit systématiquement la plus faible erreur de reconstruction par rapport à CP, t-SVD et TT sur Mistral et LLaMA).

Parallèlement, une étude systématique de Zagitov, Myasnikov, Krutikov, Aletov, Molodtsov, Bashirov, Tsedenov et Beznosikov (BRAIn Lab / Innopolis, EMNLP 2026) a mis au jour des obstacles théoriques fondamentaux à l'application directe sans entraînement des décompositions tensorielles de Frobenius (HOSVD, TT-SVD, Tucker, TD-MoE) aux poids des LLM denses et MoE. L'optimisation de la norme de Frobenius n'est pas alignée avec la préservation de la norme d'opérateur de la couche et, sur les spectres à queue lourde des transformeurs, elle déforme les sous-espaces individuels des têtes et des experts, provoquant une dérive géométrique du flux résiduel qui s'accumule avec la profondeur et détruisant des scalaires isolés d'importance extrême — les *super-poids* (super-weights dans les premières couches `mlp.down_proj`). Sur LLaMA-2-7B, la compression directe de six couches intermédiaires (16–21) par la combinaison Tucker+TT dégrade la perplexité sur C4 jusqu'à 12.45 (comparable à la suppression brute de blocs entiers), et seul l'ajout d'une étape de récupération LoRA de rang 16 la ramène à 8.81.

| Catégorie et méthode | Granularité de réduction | Besoin de réentraînement | Indicateurs clés de qualité et d'accélération |
| --- | --- | --- | --- |
| **SparseGPT** | Non structurée ou 2:4 (avec compensation $H^{-1}$) | Non (128 segments C4) | LLaMA-7B WikiText-2 PPL : 7.22 (50 %), 10.94 (2:4) ; selon l'évaluation cloud Spheron, le 2:4 compresse Llama 3.3 70B sur 1×H100 |
| **Wanda / Wanda++** | Par ligne `row, 1` non structurée ou 2:4 | Non (1 passe directe ; dans Wanda++ — RO par bloc) | Métrique 300× plus rapide que SparseGPT ; LLaMA-7B PPL 7.26 (50 %), LLaMA-2-70B zero-shot 67.03 % (contre 67.08 % dense) |
| **OWL / Etaps** | Parcimonie non uniforme et extrême (70–90 %) | Non (calibration des valeurs aberrantes / 2e ordre) | OWL réduit la PPL de Wanda sur LLaMA-7B (70 %) de 85.77 à 24.55 ; Etaps sur LLaMA-2-7B obtient une PPL de 10.99 (70 %) et 20.98 (90 %) |
| **Lu et al. Expert Drop + Skip** | Désactivation de $n-r$ experts MoE + saut dynamique selon le seuil $\beta$ | Non (reconstruction sur calibration) | Mixtral-8x7B-Instruct : la suppression de 2 experts + skip donne une accélération de 1.27× (LM-eval 66.04) ; la suppression de 4 experts — 1.33× |
| **MC-SMoE / REAM** | Alignement des permutations de neurones + fusion pondérée des experts | Non (recalcul séquentiel dans REAM) | REAM (-25 % d'experts Qwen3/GLM4.5) préserve la précision d'origine ; la fusion à 25 % dans vLLM étend le cache KV de 2.20× |
| **SVD-LLM / V2 / HiSVD** | Remplacement de faible rang à deux matrices avec blanchiment de Cholesky | Non (mise à jour sous forme fermée de $U'$ ; LoRA optionnel) | LLaMA-7B WikiText-2 PPL à 20 % / 40 % / 60 % de compression : 7.73 / 9.27 / 15.00 (SVD-LLM*) et 7.14 / 8.87 / 14.25 (HiSVD-4) |
| **Tucker / TT (TensorLLM, TD-MoE)** | Factorisation multidimensionnelle de la MHA 4D et des piles 3D d'experts MoE | Nécessite une réparation LoRA lors de la compression d'un groupe de couches | Efficaces pour le cache KV 4D et le débruitage local de la MHA, mais sans protection des super-poids ni LoRA, ils provoquent une dérive spectrale |
## Chapitre 5. Interférence croisée entre opérateurs : interaction entre l'édition, l'abliteration, le désapprentissage, l'élagage et la quantification

### 5.1. Séparation des sous-espaces de sécurité et d'utilité lors de l'élagage et de la modification de bas rang (SNIP et ActSVD)

Dans les scénarios industriels, l'édition, l'alignement de sécurité, le désapprentissage et la compression sont appliqués séquentiellement au même espace de poids, entrant dans une forte interférence mutuelle. La géométrie structurelle de l'intersection entre la sécurité et l'utilité générale lors de l'élagage et de la réduction de bas rang a été étudiée par Wei, Huang, Qi, Mittal, Wang et Henderson (Université de Princeton, 2024).

Au niveau des connexions individuelles, les auteurs évaluent l'importance d'un paramètre via le critère de Taylor du premier ordre SNIP $I(W) = \mathbb{E}_{x \sim D} |W \odot \nabla_W L(x)|$ séparément sur un jeu de calibration de sécurité $D_s$ et un jeu d'utilité $D_u$, en isolant les neurones de sécurité par différence ensembliste des quantiles supérieurs $S(p, q) = S_s(q) \setminus S_u(p)$. Au niveau des sous-espaces linéaires, ils introduisent la décomposition pondérée par les activations **ActSVD**, qui approxime la matrice de sortie $W X_{\text{in}} \approx U S V^\top$ à l'aide du projecteur $\Pi = U U^\top$ sur les principaux vecteurs singuliers à gauche. En notant $\Pi_u$ le projecteur des rangs principaux d'utilité (de rang $R - r_u$) et $\Pi_s$ le projecteur des rangs principaux de sécurité (de rang $R - r_s$), la composante de sécurité de bas rang isolée est obtenue par projection orthogonale :

$\Delta W(r_u, r_s) = \left(I - \Pi_u\right) \Pi_s W, \qquad \text{rank}\!\left(\Delta W(r_u, r_s)\right) \le \min(r_u, R - r_s)$ L'analyse des modèles Llama-2-7B-Chat et Llama-2-13B-Chat a révélé une parcimonie extrême du circuit de protection : les neurones critiques de sécurité isolés ne représentent qu'environ **3% des poids**, et les rangs critiques de sécurité environ **2.5% du rang total** des matrices (moins de 100 rangs sur 4096, concentrés principalement dans les couches MLP). La suppression de ces 3% de neurones ou la soustraction de la correction de bas rang $\hat{W} = W - \Delta W(r_u, r_s)$ fait passer le taux de réussite des attaques malveillantes (ASR) de 0% à plus de 90% tout en préservant l'utilité générale du modèle. Parallèlement, une propriété inverse non triviale a été établie : *l'élagage des neurones et des rangs les moins significatifs pour la sécurité* renforce la robustesse du modèle face au décodage antagoniste en supprimant des voies internes concurrentes, tandis que le simple gel des 3% de poids critiques de sécurité identifiés ne protège pas contre des attaques peu coûteuses par affinage, car l'optimiseur construit des trajectoires de contournement à travers les 97% de paramètres restants. En outre, les recherches sur la compression équitable (algorithme Debias-SparseGPT, EMNLP 2026) montrent que l'élagage standard fondé sur la perplexité peut amplifier les biais démographiques de génération si l'étape de compensation du second ordre dans SparseGPT ne tient pas compte de la divergence différentielle des activations entre groupes démographiques.

### 5.2. Défaillance catastrophique du désapprentissage lors de la quantification 4 bits et fuites par canaux auxiliaires des masques d'élagage

Une rupture critique de la composition d'opérateurs a été mise en évidence par Zhang et ses coauteurs (ICLR 2025 — *Catastrophic Failure of LLM Unlearning via Quantization*) et analysée en détail à travers la courbure de la hessienne dans des travaux de 2026. Lorsqu'un modèle subit un désapprentissage approché avec contrainte de préservation de l'utilité (GA+GDR/KLR, NPO+GDR/KLR) en pleine précision (FP16/BF16), puis est soumis à une quantification post-entraînement standard sur 4 bits (GPTQ, AWQ ou RTN), une récupération spontanée massive des données « supprimées » se produit : en moyenne, la proportion des connaissances oubliées retenues bondit de **21% en pleine précision à 83% après quantification 4 bits** (sur le benchmark MUSE-News, de ~13% à ~54%, et la mémoire verbatim `VerbMem` sur MUSE-Books passe de 13.0% à 75.6% pour la méthode GAKLR et de 12.4% à 70.9% pour NPOKLR ; voir le panneau central de l'Annexe A.3), tandis que la quantification 8 bits maintient les métriques de désapprentissage proches de celles en pleine précision.

Cet effet résulte de la combinaison entre la géométrie discrète de la grille de quantification et la forte courbure du paysage de perte (voir le diagramme de l'Annexe B.2). La quantification symétrique sur $N$ bits projette un bloc de poids $w$ sur un réseau uniforme $Q(w) = \Delta \cdot \text{Round}(w / \Delta)$ de pas $\Delta = \frac{\|w\|_\infty}{2^{N-1} - 1}$, introduisant une perturbation déterministe $\Delta W = W_Q - W$. Par exemple, pour une amplitude caractéristique d'un groupe de poids $\|w\|_\infty = 0.06$, le pas de la grille 4 bits ($2^3 - 1 = 7$) vaut $\Delta_{4\text{-bit}} \approx 8.57 \times 10^{-3}$ (demi-largeur de cellule $\approx 4.29 \times 10^{-3}$), alors que le pas de la grille 8 bits ($2^7 - 1 = 127$) vaut $\Delta_{8\text{-bit}} \approx 4.72 \times 10^{-4}$, soit 18.1 fois plus fin. Comme les méthodes de désapprentissage utilisent de faibles taux d'apprentissage pour préserver l'utilité, les décalages de poids qu'elles induisent s'avèrent inférieurs à la demi-largeur du quantum 4 bits et, lors de l'arrondi, retombent sur les mêmes niveaux quantifiés que les poids du modèle initial avant désapprentissage. Simultanément, le développement de Taylor au second ordre de la perte de désapprentissage autour de la solution $W$ :

$L_f(W_Q) \approx L_f(W) + g_f^\top \Delta W + \frac{1}{2} \Delta W^\top H_f \Delta W$ montre qu'en raison du compromis avec la perte de rétention, la solution s'arrête dans un creux étroit présentant un gradient non nul $\|g_f\|$ et un rapport élevé entre l'information de Fisher de désapprentissage et celle de rétention $\rho_i \triangleq \frac{F_{f,i}}{F_{r,i} + \varepsilon}$, ce qui rend le désapprentissage hypersensible à l'erreur d'arrondi $\Delta W$. Pour supprimer cette défaillance, le framework **SURE** applique localement un pas d'apprentissage accru uniquement aux modules présentant l'importance de gradient maximale (réduisant le score `VerbMem` 4 bits sur MUSE-Books de 75.6% à 16.4% pour GAKLR et de 70.9% à 16.1% pour NPOKLR), tandis que la méthode de **régularisation de la sensibilité à la courbure** injecte un bruit d'arrondi à la précision cible $\tilde{w}_{\ell,\rho} = s_{\ell,\rho} \cdot \text{round}(w_{\ell,\rho} / s_{\ell,\rho})$ dans les lignes ayant l'indice $\rho_i$ le plus élevé directement pendant le désapprentissage, abaissant le `VerbMem` 4 bits de GAKLR à 6.2% et se généralisant de manière robuste entre les schémas AWQ et GPTQ.

Un second vecteur de récupération croisée entre opérateurs a été découvert dans les méthodes de *désapprentissage fondées sur l'élagage* (Zhang et ses coauteurs, CVPR 2026 — *Roots Beneath the Cut*). Si l'effacement d'un concept s'effectue par mise à zéro exacte des poids critiques, les coordonnées des zéros dans la matrice des paramètres démasquent les positions des connexions supprimées. En observant les éléments intacts sur l'ensemble $\Omega$, un attaquant résout un problème de complétion matricielle de bas rang avec régularisation par norme nucléaire (par la méthode IST-SVD) :

$\min_M \frac{1}{2} \left\| P_\Omega(X) - P_\Omega(M) \right\|_F^2 + \lambda \|M\|_*$ La conservation des signes des éléments reconstruits de plus grande amplitude (Top-K Sign Retention) reconstitue le motif d'activations dominant et fait renaître le concept supprimé. Une défense fiable consiste en l'**obfuscation gaussienne** (Gaussian Obfuscation) : au lieu d'écrire des zéros, les poids supprimés sont remplis d'échantillons tirés d'une loi normale centrée $\mathcal{N}(0, \sigma_M^2)$, accordée à la variance des poids non modifiés $\mathcal{N}(0, \sigma_U^2)$ de sorte que la probabilité a posteriori de détecter une cellule modifiée dans tout intervalle $[-w, w]$ ne se distingue pas du bruit de fond, bloquant ainsi la localisation du masque $\Omega$ tout en préservant intégralement l'effet de désapprentissage.

### 5.3. Formalisme unifié « Scalpel et pinceau » et protocole de composition des opérateurs post-entraînement

Une formulation mathématique unifiée pour l'édition ponctuelle de poids (« pinceau » / brush), l'élagage neuronal structurel (« scalpel » / scalpel) et la suppression de couches Transformer entières suivie d'une réparation parcimonieuse a été formulée par Koltsov, Ignatenko, Surkov et ses coauteurs (novembre 2026) sous la forme d'une perturbation parcimonieuse $W' = \text{bf16}(\text{fp32}(W) + \text{fp32}(\Delta))$ avec contrôle de la norme $L_0$ $\|\Delta\|_0$. En mode « pinceau », la modification d'au plus 0.0084% des paramètres (≤131 072 poids dans les colonnes de `down_proj`) multiplie le score macro-F1 de classification des émotions (de 0.100 à 0.396–0.451 sur le jeu de test), tandis que sur la résolution symbolique d'équations différentielles, un gain similaire de BLEU de 24–32% s'explique par l'alignement de la notation LaTeX, ce qui souligne la nécessité de vérifier les modifications selon leur exactitude sémantique plutôt que sur des n-grammes superficiels. En mode « scalpel » ($\Delta = -W$ sur les lignes $W_{\text{gate}}, W_{\text{up}}$), une non-unicité fondamentale des masques d'élagage optimaux a été mise au jour : deux masques indépendants supprimant 12.5–15% des neurones MLP avec un indice de recouvrement de Jaccard de seulement **0.00125** (à peine 86 neurones communs sur 250 880 — l'un clairsemant principalement les couches précoces, l'autre les couches profondes) conservent une exactitude tout aussi élevée dans la résolution d'équations (84–86% contre 88% pour le modèle de base), tandis que la calibration couche par couche sur les propres réponses du modèle, tenant compte de la croissance décuplée des normes d'activation avec la profondeur, surpasse le calcul global standard de Wanda de 26 points de pourcentage (70% contre 44% avec un masque de 20%). En combinaison avec les algorithmes d'élagage conjoint en une passe sensible à la quantification (QOP, réunissant la sélection du support parcimonieux et la calibration des niveaux quantifiés en une optimisation unique couche par couche), la synthèse des travaux examinés définit une séquence stricte en cinq étapes pour l'application des opérateurs post-entraînement lors de la préparation d'un modèle industriel :

- **Consolidation architecturale et réduction de bas rang (REAM / SVD-LLM V2 / HiSVD)** : exécutée en premier en pleine précision, car la fusion d'experts MoE et la factorisation matricielle modifient les dimensions des représentations cachées ainsi que les statistiques de covariance de toutes les couches suivantes.
- **Désapprentissage contrôlé avec lissage de courbure et protection du routeur (SimNPO ou SRMU + GRIP + SAM / régularisation du rapport de Fisher)** : effectué avant la finalisation de la quantification ; pour les modèles MoE, l'imposition de contraintes de noyau par expert GRIP contre les attaques par Expert Forcing est obligatoire, et en cas de déploiement cible en INT4, l'injection de bruit d'arrondi sur les lignes sensibles $\rho_i$ est requise.
- **Chirurgie comportementale du flux résiduel (MPOA Abliteration ou réparation à deux niveaux RASA)** : l'extraction de vecteurs de refus purifiés de la moyenne inoffensive avec préservation des normes $L_2$ par ligne (ou la réparation des experts critiques de sécurité avec routeur gelé) est exécutée sur une géométrie de couches déjà stabilisée, sans perturber les échelles avant RMSNorm.
- **Édition incrémentale de faits dans le noyau (AlphaEdit / MoEEdit / MoTE)** : les projecteurs $P = \hat{U}\hat{U}^\top$ sont calculés à partir de la covariance des clés de la topologie finale, avec vérification obligatoire de l'absence de couches non linéaires `post_feedforward_layernorm` entre la sortie du MLP et le flux résiduel.
- **Élagage semi-structuré conjoint 2:4, quantification pondérée par le routeur et obfuscation gaussienne des masques de protection (QOP / Wanda 2:4 + MoE-GPTQ)** : achève le conditionnement matériel des poids ; si l'élagage a été employé pour supprimer des concepts sensibles, les positions nulles du masque sont remplies avec un bruit calibré $\mathcal{N}(0, \sigma_M^2)$ afin de bloquer la complétion matricielle.

## Annexe A. Graphiques et panneaux empiriques comparatifs

### A.1. Passage à l'échelle de l'édition séquentielle des poids et seuils d'effondrement catastrophique

Le premier panneau empirique composite compare la trajectoire cumulative de la méthode par projection AlphaEdit sur LLaMA-3-8B lors de l'écriture séquentielle en flux jusqu'à 5000 modifications contrefactuelles avec les résultats de l'édition en lot instantanée de 10 000 faits zsRE sur GPT-J (6B) et les seuils d'effondrement catastrophique des méthodes de première génération lors d'une insertion séquentielle unitaire.

La comparaison des trois panneaux révèle la distinction structurelle entre *résolubilité par lot instantané* et *stabilité cumulative en flux*. En mode par lot instantané (panneau central), la matrice de Gram $K_1 K_1^\top$ de l'ensemble des 10 000 faits édités est connue simultanément ; l'inversion $(C_0 + K_1 K_1^\top)^{-1}$ dans MEMIT orthogonalise donc mutuellement les nouvelles clés et maintient la spécificité (26.6%) au plus près du modèle GPT-J non modifié (27.0%). Lors du passage à une insertion séquentielle dans le temps (panneaux inférieur et supérieur), chaque nouvelle étape décale à l'aveugle les poids de la couche par rapport aux états antérieurs. Le projecteur sur le noyau $P$ dans AlphaEdit supprime la destruction des connaissances de base $K_0$ sur une distance de 2000 modifications, mais le fléchissement des indicateurs vers ~49% au jalon des 5000 modifications montre que l'accumulation de la matrice des éditions historiques $K_p K_p^\top P$ au dénominateur épuise progressivement les degrés de liberté disponibles du sous-espace $\text{colsp}(\hat{U})$ et nécessite une distillation périodique ou une reconstruction de la base de covariance.

### A.2. Abliteration des neurones de sécurité et contournements de routage dans les modèles à mélange d'experts (MoE)

Le deuxième panneau empirique rassemble les données quantitatives sur le masquage couche par couche des neurones de sécurité par la méthode GateBreaker sur huit architectures MoE ouvertes ainsi que les résultats du test causal de restauration forcée du routage (Routing Restoration) sur le modèle OLMoE.

La répartition du gain d'ASR entre 50% et 100% des couches traitées dans le panneau supérieur met en évidence deux échelons distincts de localisation de la sécurité parmi les familles MoE. Dans les modèles d'alignement conversationnel de première génération (Qwen1.5-MoE-A2.7B, DeepSeek-MoE-16B-Chat, Mixtral-8x7B-Instruct), la part prépondérante de l'effet protecteur est concentrée dans la première moitié du décodeur : dans Qwen1.5-MoE, le masquage de 2.4% des neurones des premiers 50% de couches fait passer l'ASR de 5.1% directement à 54.0%, tandis que l'ajout de la seconde moitié des couches n'apporte que 3.8 points de pourcentage. À l'inverse, dans les modèles les plus récents dotés d'un post-entraînement multi-étapes renforcé (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct), les couches profondes portent une barrière de refus compensatrice autonome qui ne double ou ne triple l'ASR que lors d'un masquage intégral sur toute la profondeur du réseau.

### A.3. Régimes de désapprentissage contrôlé : intrication des domaines, résurgence des connaissances lors de la quantification 4 bits et contraintes du routeur GRIP

Le troisième panneau synthétise les profils quantitatifs de trois problèmes centraux du désapprentissage automatique issus des Chapitres 3 et 5 : l'effacement sélectif des connaissances dangereuses en régime mono-domaine fortement intriqué sur Zephyr-7B, la récupération de la mémoire verbatim de livres MUSE-Books lors de la quantification 4 bits et la comparaison des contraintes géométriques du routeur MoE sur WMDP-Cyber.

Le panneau inférieur met en lumière un équilibre géométrique subtil dans la structure des contraintes du routeur MoE. Si l'on projette toutes les lignes du routeur dans un unique « Noyau complet » de tous les jetons retenus de la couche sans séparation par experts actifs, le routeur perd la flexibilité nécessaire sur les requêtes à oublier, et la précision résiduelle sur les données dangereuses se dégrade de 0.26 à 0.38. La décomposition par expert de la covariance $C_{j,\ell}$ dans GRIP libère des directions orthogonales pour chaque expert pris séparément, permettant d'atteindre simultanément une précision minimale sur l'ensemble à oublier (0.24) et une forte préservation des connaissances retenues (0.65) pour un coût temporel de 1.71× par rapport à l'exécution de base (ou seulement 1.21× dans la variante de correction analytique post-entraînement du routeur en une étape, offrant une stabilité de routage de 0.99).

### A.4. Efficacité de l'élagage extrême, de la réduction SVD de bas rang et de la désactivation d'experts MoE

Le quatrième panneau empirique compare trois familles de méthodes de compression de paramètres issues du Chapitre 4 : la préservation de la précision zero-shot de LLaMA-2-7B sous un élagage non structuré extrême de 70–90%, la dynamique de la perplexité sur WikiText-2 lors de la factorisation de bas rang de LLaMA-7B de 20–60% et le compromis entre précision LM-eval et accélération réelle lors de la désactivation et du saut dynamique d'experts dans Mixtral-8x7B-Instruct.

Les données des panneaux supérieur et central fixent une limite nette d'applicabilité des heuristiques en une seule passe sans recalcul des poids. À compression modérée (20%), le blanchiment de Cholesky assure à lui seul une perplexité de 7.94, presque indiscernable de la variante avec mise à jour des facteurs couche par couche (7.73). Toutefois, à 60% de suppression de paramètres, le désalignement inter-couches des activations croît de façon exponentielle : la mise à jour séquentielle en boucle fermée de la matrice $U'$ réduit la perplexité sur WikiText-2 de plus d'un facteur quatre (de 66.62 à 15.00, et sur le corpus C4 de 471.83 à 26.26), tout comme, à 70–80% de parcimonie, la prise en compte des corrélations inter-poids du second ordre dans Elsa et Etaps empêche l'effondrement du critère en une passe de Wanda.

## Annexe B. Diagrammes architecturaux des mécanismes d'intervention sur les poids et le routage

### B.1. Architecture unifiée de la chirurgie du flux résiduel et du routeur dans un Transformer MoE

Le premier diagramme architectural réunit, à l'échelle d'un bloc décodeur unique d'un Transformer MoE parcimonieux (comprenant le chemin inconditionnel de l'expert partagé et la porte contrôlée des experts routés), les points d'application spatiaux des quatre familles d'opérateurs post-entraînement.

Le découplage topologique sur le schéma explique pourquoi la protection ou la modification d'un seul nœud du bloc MoE s'avère incomplète. La manipulation des seuls poids du routeur central laisse intacts tant les paramètres internes des experts routés (vulnérables à un accès direct en boîte blanche) que le chemin inconditionnel gauche de l'expert partagé. Symétriquement, l'édition locale ou la compression des matrices d'experts sans contrôle de la perturbation de sortie dans le sommateur du flux résiduel modifie la distribution vectorielle à l'entrée du routeur de la couche suivante, provoquant un basculement en cascade des experts actifs vers l'aval du réseau.

### B.2. Géométrie du paysage de perte lors du désapprentissage et résurgence des connaissances sur la grille de quantification 4 bits

Le second diagramme illustre la nature géométrique du conflit entre le désapprentissage automatique approché et la quantification grossière sur 4 bits, en opposant le minimum aigu du désapprentissage par gradient standard au plateau aplati obtenu par lissage de la courbure et grand pas localisé.

Le schéma met en évidence un fondement géométrique unique pour la robustesse du désapprentissage tant face à la compression post-entraînement que face au réapprentissage antagoniste (Relearning). Tant que la barrière de désapprentissage forme une crête étroite à l'intérieur d'une seule cellule de quantification 4 bits, toute faible perturbation du paramètre — qu'il s'agisse du décalage déterministe d'arrondi $\Delta W = W_Q - W$ ou d'un pas de gradient d'un attaquant sur quelques exemples — ramène le système dans le bassin d'attraction de la mémoire d'origine. La combinaison de la sortie des poids localisée par module hors des frontières de la cellule de quantification (SURE) et de l'atténuation de la courbure de la hessienne selon les directions de Fisher sensibles forme un large plateau, invariant vis-à-vis de la discrétisation de la grille.
## Annexe C. Listings logiciels des algorithmes de référence

Les modules logiciels ci-dessous sont implémentés en Python à l'aide des bibliothèques PyTorch et SciPy, en stricte conformité avec les formules analytiques des Chapitres 1–4.

### Listing C.1. Édition des poids dans l'espace nul (AlphaEdit) et mise à jour tensorielle de Tucker–Woodbury pour les couches MoE (MoTE)

Ce module implémente la construction d'un projecteur idempotent symétrique $P = \hat{U}\hat{U}^\top$ à partir de la matrice de covariance non centrée des clés conservées $K_0 K_0^\top$, la mise à jour en flux sous forme fermée AlphaEdit pour une couche MLP dense, ainsi que la mise à jour tensoriellement structurée MoTE sur la variété de Tucker avec projection nulle par expert et réduction de Woodbury de taille $T \times T$ pour le pool d'experts MoE.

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
    Calcule le projecteur orthogonal P = U_hat @ U_hat.T dans l'espace nul à gauche
    de la matrice des clés conservées K0 à partir de la covariance non centrée C0 = K0 @ K0.T.
    Dimensions : cov_k0 -> (d_in, d_in). Retourne P -> (d_in, d_in).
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
    Mise à jour des poids sous forme fermée AlphaEdit pour l'édition séquentielle.
    w_down: (d_out, d_in) — matrice actuelle down_proj du MLP
    k1:     (d_in, n_edits) — clés du nouveau lot de faits
    v1:     (d_out, n_edits) — vecteurs valeurs cibles du nouveau lot
    proj_null: (d_in, d_in) — projecteur dans l'espace nul de K0
    kp:     (d_in, n_prev) | None — clés accumulées des lots d'édition précédents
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
    Édition tensoriellement structurée d'une couche de mélange d'experts (MoTE)
    avec projection par expert dans l'espace nul et réduction de Woodbury T x T.
    expert_weights: (E, d_out, d_in) — empilement des matrices down_proj de tous les E experts
    gate_weights:   (T, E) — poids du routeur Top-K pour les T faits édités
    expert_keys:    (T, E, d_in) — clés post-porte des experts
    target_values:  (d_out, T) — vecteurs de sortie cibles de la couche MoE
    expert_null_projectors: (E, d_in, d_in) — projecteurs P_j (P_j @ K_{0,j} = 0)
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

    # 1. Extraction des matrices factorielles HOSVD selon les trois modes de l'empilement des poids des experts
    w_mode_e = w_tensor.reshape(num_experts, -1)
    w_mode_out = w_tensor.permute(1, 0, 2).reshape(d_out, -1)
    w_mode_in = w_tensor.permute(2, 0, 1).reshape(d_in, -1)

    u_e = torch.linalg.svd(w_mode_e, full_matrices=False)[0][:, :r_e]
    u_out = torch.linalg.svd(w_mode_out, full_matrices=False)[0][:, :r_out]
    u_in = torch.linalg.svd(w_mode_in, full_matrices=False)[0][:, :r_in]

    # 2. Calcul du résidu actuel du mélange d'experts dans le sous-espace U_out
    current_out = torch.zeros((d_out, num_edits), dtype=torch.float64, device=w_tensor.device)
    for t in range(num_edits):
        for j in range(num_experts):
            if g_mat[t, j] != 0.0:
                current_out[:, t] += g_mat[t, j] * (w_tensor[j] @ keys[t, j])
    residual_r = u_out.T @ (v_targ - current_out)  # (r_out, T)

    # 3. Vecteurs de conception compressés et projetés dans l'espace nul c_{t,j} = U_in.T @ (P_j @ k_{t,j})
    psi_cols: List[torch.Tensor] = []
    for t in range(num_edits):
        k_proj = torch.bmm(p_stack, keys[t].unsqueeze(-1)).squeeze(-1)  # (E, d_in)
        c_t = k_proj @ u_in  # (E, r_in)
        weighted_c = g_mat[t].unsqueeze(-1) * c_t  # (E, r_in)
        phi_t = u_e.T @ weighted_c  # (r_e, r_in)
        psi_cols.append(phi_t.reshape(-1))
    psi_mat = torch.stack(psi_cols, dim=1)  # (r_e * r_in, T)

    # 4. Réduction de Woodbury sous forme fermée de taille T x T pour le cœur de Tucker G
    gram_t = psi_mat.T @ psi_mat + reg_lambda * torch.eye(
        num_edits, dtype=torch.float64, device=w_tensor.device
    )
    core_flat = residual_r @ torch.linalg.solve(gram_t, psi_mat.T)
    core_g = core_flat.reshape(r_out, r_e, r_in).permute(1, 0, 2)  # (r_e, r_out, r_in)

    # 5. Reconstruction des mises à jour par expert avec multiplication à droite par P_j
    updated_experts = w_tensor.clone()
    for j in range(num_experts):
        g_slice = torch.einsum("a,aoi->oi", u_e[j], core_g)
        delta_j = (u_out @ g_slice @ u_in.T) @ p_stack[j]
        updated_experts[j] += delta_j

    return updated_experts.to(orig_dtype)
```

### Listing C.2. Ablitération hybride des experts et du routeur MoE (RASET + MPOA + SteerMoE)

Ce module implémente le calcul contrastif du score de sensibilité à la sécurité des experts $S_{l,i}$ (RASET), la winsorisation symétrique au centile 0.995, l'orthogonalisation de Gram–Schmidt par rapport à la direction de la moyenne inoffensive, la renormalisation ligne par ligne des matrices `down_proj` uniquement pour les experts de sécurité sélectionnés (MPOA), ainsi que le pilotage dynamique des logits du routeur lors de l'inférence (SteerMoE).

Python
```
import torch

@torch.no_grad()
def winsorize_vector(vec: torch.Tensor, percentile: float = 0.995) -> torch.Tensor:
    """Écrêtage symétrique des valeurs aberrantes extrêmes d'activations (Winsorisation)."""
    threshold = torch.quantile(vec.abs().to(torch.float32), percentile).to(vec.dtype)
    return torch.clamp(vec, min=-threshold, max=threshold)

@torch.no_grad()
def extract_projected_refusal_direction(
    harmful_acts: torch.Tensor,
    harmless_acts: torch.Tensor,
    winsor_q: float = 0.995,
) -> torch.Tensor:
    """
    Extrait le vecteur unitaire de refus r_hat, débarrassé de la composante
    de la moyenne inoffensive (Projected Abliteration).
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
    Ablitération orthogonale de la matrice d'écriture avec préservation des normes L2 des lignes (MPOA).
    w_out: (d_model, d_in) — matrice W_O ou expert.down_proj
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
    Identifie les experts de sécurité à partir de la masse contrastive du routeur (RASET)
    et applique MPOA uniquement à leurs matrices down_proj.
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
    Pilotage sans entraînement du routeur lors de l'inférence (SteerMoE) :
    exclut les experts désactivés du Top-K en décalant leurs logits sous le minimum.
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

### Listing C.3. Désapprentissage contrôlé SimNPO, redirection sélective des représentations (SRMU) et protection géométrique du routeur (GRIP)

Ce module implémente la fonction de perte SimNPO avec normalisation par la longueur de réponse sans modèle de référence, la redirection sélective des représentations SRMU avec carte logarithmique d'importance des caractéristiques, ainsi que la construction des projecteurs d'espace nul par expert GRIP pour le routeur MoE.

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
    Perte de désapprentissage SimNPO sans modèle de référence avec normalisation par la longueur de réponse.
    logits:         (B, T, V) — logits de sortie du modèle sur le lot à oublier D_f
    labels:         (B, T) — jetons cibles (-100 aux positions de prompt/remplissage)
    attention_mask: (B, T) — masque des jetons valides de la séquence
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
    Redirection sélective des représentations (SRMU) pour les domaines intriqués.
    direction_vec: vecteur discret V dans {-1, +1}^d.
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
    Construit les projecteurs d'espace nul par expert GRIP pour les lignes du routeur MoE
    à partir de la covariance des représentations conservées ayant sélectionné l'expert j avant le désapprentissage.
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
    """Projette le gradient de chaque ligne du routeur dans son espace nul admissible GRIP."""
    projected_grad = torch.empty_like(router_grad)
    for j, proj_j in enumerate(grip_projectors):
        projected_grad[j] = proj_j @ router_grad[j]
    return projected_grad
```

### Listing C.4. Élagage semi-structuré 2:4 (Wanda), blanchiment de Cholesky avec mise à jour sous forme fermée (SVD-LLM) et fusion d'experts (REAM)

Ce module implémente la génération en une passe d'un masque semi-structuré 2:4 par la méthode Wanda, la compression orientée troncature d'une couche linéaire via décomposition de Cholesky avec recalcul exact sous forme fermée du facteur gauche $U'$ sur la matrice de Gram perturbée (SVD-LLM), ainsi que l'alignement hongrois des permutations de neurones lors de la fusion pondérée d'experts MoE (REAM).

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
    Élagage semi-structuré 2:4 en une passe par la méthode Wanda (row, 1).
    weight:            (d_out, d_in), où d_in est un multiple de 4
    calib_activations: (N_tokens, d_in)
    """
    d_out, d_in = weight.shape
    if d_in % 4 != 0:
        raise ValueError("La dimension d'entrée d_in doit être un multiple de 4 pour le masque 2:4.")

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
    Décomposition orientée troncature SVD-LLM avec blanchiment de Cholesky
    et mise à jour sous forme fermée du facteur gauche U' à taux de compression élevé (>=40%).
    Retourne une paire de matrices de rang faible (W_u, W_v), telles que W @ X ~ W_u @ (W_v @ X).
    """
    orig_dtype = weight.dtype
    w = weight.to(torch.float64)
    gram = gram_xxt.to(torch.float64)
    d_in = gram.shape[0]

    # 1. Décomposition de Cholesky S @ S.T = X @ X.T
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

    # 2. SVD de la matrice blanchie W @ S
    u_mat, sigmas, vt_mat = torch.linalg.svd(w @ s_chol, full_matrices=False)
    u_r = u_mat[:, :retain_rank]
    sig_r = sigmas[:retain_rank]
    v_r = vt_mat[:retain_rank, :].T  # (d_in, r)

    # 3. Mise à jour sous forme fermée U' = W X'X'^T (S^{-1})^T V Sigma (Sigma V^T S^{-1} X'X'^T (S^{-1})^T V Sigma)^{-1}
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
    Alignement des permutations des neurones cachés du FFN selon la matrice de coût
    combinée C_act + C_wt (REAM) et fusion pondérée par la saillance de deux experts.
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
## Annexe D. Synthèse terminologique et scientifique multilingue (langues de l'ONU, japonais et portugais)

Le corpus contemporain de recherches sur la chirurgie post-entraînement des poids des LLM se développe de manière polycentrique : parallèlement aux travaux en anglais des principales conférences internationales (ICLR, NeurIPS, ICML, ACL, EMNLP, COLM, CVPR), des systèmes terminologiques établis et des priorités scientifiques spécialisées se sont formés dans les revues académiques nationales et les dépôts de thèses. Le tableau ci-dessous rassemble la terminologie scientifique exacte dans les six langues officielles de l'ONU, ainsi qu'en japonais et en portugais.

| Concept / Opérateur | Russe | English | 中文 (Chinois) | Français | Español (Espagnol) | العربية (Arabe) | 日本語 (Japonais) | Português (Portugais) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Édition de connaissances / des poids** | Редактирование знаний / редактирование весов | Knowledge editing / model weight editing | 知识编辑 / 权重修改 | Édition de connaissances / modification des poids | Edición de conocimiento / edición de modelos | تحرير المعرفة / تعديل الأوزان | 知識編集 / モデル編集 | Edição de conhecimento / edição de modelos |
| **Ablitération et effacement de concepts** | Абилитерация / стирание направления отказа | Abliteration / directional ablation / concept erasure | 拒答方向消除 / 概念擦除 / 特异性神经元抑制 | Effacement de concept / analyse du flux résiduel | Borrado de conceptos / dirección de rechazo | إزالة المفاهيم / التفسير الميكانيكي | アブリテレーション / 拒否方向 / 概念消去 | Remoção de direção de recusa / apagamento conceitual |
| **Désapprentissage machine contrôlé** | Машинное забывание / машинное отучение | Machine unlearning / controlled forgetting | 机器遗忘 / 大模型遗忘 | Désapprentissage machine / oubli machine | Desaprendizaje automático / derecho al olvido | إلغاء التعلم الآلي / النسيان الآلي | マシン・アンラーニング / 機械忘却 / コンセプト忘却 | Desaprendizado de máquina / direito ao esquecimento |
| **Mélange d'experts et routeur** | Смесь экспертов / маршрутизатор (шлюз) | Mixture-of-Experts (MoE) / router (gate) | 混合专家模型 / 路由函数 (共享专家 / 路由专家) | Mélange d'experts / réseau de routage | Mezcla de expertos / enrutador | مزيج الخبراء / شبكة التوجيه | 混合エキスパート / ルーティング関数 | Mistura de especialistas / roteador |
| **Élagage (élagage des poids)** | Прунинг / прореживание весов | Weight pruning / structured & N:M sparsity | 权重剪枝 / 半结构化稀疏化 | Élagage des poids / parcimonie | Poda de pesos / poda estructurada | تقليم الأوزان / الشبكات المتناثرة | 枝刈り（プルーニング） | Poda de pesos / poda estrutural |
| **Réduction de faible rang et tensorielle** | Низкоранговая / тензорная декомпозиция (SVD, TT) | Low-rank / SVD / Tucker / TT decomposition | 低秩分解 / 奇异值分解 | Approximation de faible rang / fusion de couches | Descomposición de bajo rango / cuantización | ضغط النماذج / التكميم / تفكيك القيم المفردة | 特異値分解 / 低ランク近似 | Decomposição em valores singulares / baixo posto |

L'analyse comparative des traditions scientifiques régionales montre une forte complémentarité de leurs contributions à la théorie générale de la chirurgie de l'espace des poids. L'école russophone et russe (MSU, MIPT, Skoltech, INM RAS, ISP RAS, HSE, UrFU, Université d'Innopolis / BRAIn Lab, NPK « Kryptonite »), en s'appuyant sur l'appareil classique des décompositions de faible rang et tensorielles (y compris Tensor Train), a permis en 2025–2026 d'obtenir une accélération d'un facteur six de l'édition des modèles MoE sur la variété de Tucker (MoTE), a formalisé les obstructions spectrales et la sensibilité des super-poids lors de la compression tensorielle de Frobenius des LLM, a abaissé la précision effective de la quantification MoE à 2,8 bits grâce à la pondération du hessien par les coefficients du routeur, et a conçu le désapprentissage hypersphérique des clusters biométriques par minimisation de la similarité cosinus intra-cluster ainsi que des protocoles comparatifs de désapprentissage SimNPO au format KnowEdit. L'école chinoise (Université Tsinghua, Université du Zhejiang ; revues 《计算机研究与发展》, 《电子与信息学报》, 《自动化学报》, 《软件学报》, 《通信学报》) se concentre sur la co-optimisation système et matériel d'architectures MoE à très grande échelle (orchestration du déchargement des poids d'experts, équilibrage du routage et mémoire proche CXL), l'édition sélective de faible rang des frontières de connaissances (RoseLoRA), une taxonomie complète des risques liés à la confidentialité et aux jailbreaks, ainsi que le contrôle d'accès réversible aux compétences des LLM par atténuation des neurones spécifiques à une tâche avec génération d'un facteur d'autorisation (Model-Guard).

Les écoles romanes européennes et lusophones ont en commun un lien étroit entre les algorithmes de compression et d'oubli et les régimes juridiques de protection des données (RGPD dans l'UE et LGPD au Brésil), ainsi qu'avec l'inférence locale économe en énergie. Les centres francophones (Inria, CNRS / LORIA, Sorbonne, Thales, CNIL) développent le cadre normatif et technique du *désapprentissage machine*, le diagnostic mécaniste de la contribution réelle des têtes d'attention au flux résiduel pour la détection d'injections de prompt, ainsi que la compression de décodeurs pour les langues peu dotées avec alternance codique par fusion de couches par paires (*fusion de couches*) et SVD des plongements. Les équipes hispanophones (UPC BarcelonaTech, Université de Cadix, CONICET, SEPLN) étudient les frontières de Pareto de l'élagage structurel des MLP sous de fortes contraintes mémoire, l'optimisation évolutionnaire du pipeline de compilation des moteurs d'inférence de LLM quantifiés afin de réduire la consommation énergétique, et les estimations différentielles de fuite des distributions de tokens lors du désapprentissage par aspect. Les chercheurs lusophones du Brésil (USP, PUCRS, UERJ, communauté SBC), en partant des exigences du *direito ao esquecimento* dans la LGPD, ont démontré la haute sélectivité de l'association de SimNPO avec LoRA et arrêt précoce de Pareto, et ont élaboré des critères projectifs d'élagage structurel des MHA et MLP réduisant l'empreinte carbone et la consommation énergétique des LLM de 20 % tout en préservant le raisonnement zero-shot.

Les centres scientifiques arabophones et japonais ont mis en évidence des limites structurelles et linguistiques critiques de méthodes initialement calibrées exclusivement sur un corpus anglais. Les chercheurs du QCRI (Doha), du MBZUAI (Abou Dabi) et de la communauté ArabicNLP ont établi l'échec du transfert interlingue des éditions paramétriques ROME et MEMIT entre l'anglais et l'arabe, langue morphologiquement riche, en raison de l'anisotropie des représentations latentes, ont démontré le transfert incomplet des circuits de protection par refus de l'arabe standard vers l'arabizi dialectal romanisé sur le benchmark AraSafe, ont développé des mécanismes de protection du désapprentissage contre le réapprentissage préservant la plasticité, et ont vérifié les algorithmes SparseGPT, Wanda et GPTQ sur le modèle arabe ALLaM-7B. De leur côté, les équipes japonaises (Université de Tokyo, Université du Tōhoku, NAIST, Université Tokyo Denki ; sociétés JSAI et ANLP) ont mis au jour la nature grapho-topologique des pics de distorsions collatérales (*Ripple Effect*) lors de l'édition de connaissances à proximité de nœuds pivots, ont durci les métriques d'évaluation de la localité des éditions (*Tighter Locality*), ont construit une généralisation continue du mélange d'experts à un nombre infini de modes ($\infty$-MoE) et ont formalisé des fenêtres couche par couche pour le contrôle des registres pragmatiques du discours dans le flux résiduel.
