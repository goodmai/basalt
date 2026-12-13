# Extraction, réduction et transfert inter-architectures d'experts dans les modèles Mixture-of-Experts : mécanismes de synchronisation et d'ajustement des routeurs

Les architectures clairsemées de mélange d'experts (Sparsely-Gated Mixture-of-Experts, SMoE) font passer à l'échelle la capacité des transformeurs linguistiques et multimodaux jusqu'à des centaines de milliards et des billions de paramètres à coût de calcul fixe par jeton, mais engendrent une asymétrie marquée entre la mémoire et le calcul : dans les modèles à grain fin comportant 256 experts par couche, les sous-réseaux routés occupent jusqu'à 89,6 % de l'ensemble des poids (32,212 milliards sur 35,952 milliards de paramètres) pour une activation de seulement 3,1 % des paramètres d'experts par jeton, ce qui crée un ratio mémoire-calcul de 32:1. La présente monographie systématise les mécanismes mathématiques, les algorithmes et les protocoles d'ingénierie pour l'extraction, la suppression (élagage), la fusion et le transfert d'experts dans des architectures homogènes et hétérogènes, ainsi que les méthodes de synchronisation des poids et des fréquences d'activation et de calibration des routeurs en date de décembre 2026. L'analyse s'appuie sur des publications évaluées par les pairs et des prépublications scientifiques dans les six langues officielles de l'ONU : le corpus anglophone des conférences NeurIPS, ICLR, ICML, ACL et EMNLP (2022–2026), les recherches systèmes sinophones dans les revues *计算机研究与发展* (*Journal of Computer Research and Development*), *自动化学报*, *软件学报* et les rapports techniques des familles DeepSeek, Qwen et GLM, les travaux russophones dans *Труды ИСП РАН* (*Travaux de l'ISP RAN*) et les publications architecturales des concepteurs des modèles hybrides GigaChat 4, les travaux francophones de l'archive HAL, du CNRS et de la conférence CORIA-TALN, les publications hispanophones de la société SEPLN/IberLEF et de l'écosystème BSC, ainsi que le corpus scientifique arabophone et les travaux des centres MBZUAI, KAUST et SDAIA.

La synthèse des estimations théoriques et des données expérimentales de la période 2024–2026 met en évidence quatre lois clés de l'ingénierie des modèles d'experts. Premièrement, dans les SMoE à grain fin, la suppression en une passe des experts tenant compte de la norme d'activation et des poids de porte (`REAP`, `MAN`, `DO-ACP`, `OptEP`) surpasse systématiquement la fusion naïve de poids sur les tâches génératives de programmation et de mathématiques : la fusion prive le routeur de la capacité de moduler indépendamment les sous-réseaux et introduit une erreur irréductible proportionnelle à la variance de la politique de routage $\operatorname{Var}[r(x)]$, provoquant jusqu'à une compression d'un facteur 100 de la dispersion du sous-espace fonctionnel dans les couches tardives. Deuxièmement, lors de la suppression ou de la désactivation d'experts s'applique une stricte **règle de l'échelle apprise** (*Trained Scale Rule*) : la renormalisation forcée à l'unité des poids des experts survivants dans les modèles entraînés sans normalisation post-TopK (`DeepSeek-V2-Lite`, `OLMoE`) rompt l'équilibre d'amplitude avec le flux résiduel (residual stream) et fait passer la perplexité de 17,21 à 258 621,64, tandis que l'absence de renormalisation dans les architectures normalisées (`Qwen3`, `Granite`, `Moonlight`) affaiblit artificiellement la contribution de la branche experte.

Troisièmement, la calibration isolée des seuls paramètres du routeur (`Router-Only FT` ou `Router-Only KD`) après une compression agressive parvient à corriger le décalage des poids de mélange ($e_{\text{route}}^p$), mais, avec des sous-réseaux gelés, n'élimine pas la distorsion fonctionnelle des chemins d'experts perdus ($e_{\text{path}}^p$) : dans une comparaison normalisée en ressources sur 28 bancs d'essai, l'ajustement du routeur seul n'apporte en moyenne que +0,08 à +0,13 point de pourcentage (p.p.) de récupération de précision contre +2,78 à +3,49 p.p. lors d'un ajustement fin conjoint de tous les poids survivants (`Full FT`) ou de leur reconstruction couche par couche (`EWU`). Quatrièmement, lors d'un transfert inter-architectures hétérogène entre modèles de largeur et de profondeur différentes, l'audit théorique de l'information sur la transférabilité des paramètres (décembre 2026) montre que la projection statique des poids sans recours à des activations appariées ni aux sorties de l'enseignant se réduit souvent à un effet de régularisation côté modèle récepteur : sur le trajet `Qwen → Llama`, le chemin complet donne +12,86 de macro-F1 par rapport au modèle de base, mais le remplacement témoin du donneur cible par un adaptateur valide de même rang issu d'une tâche étrangère ne modifie le résultat que de +0,19 de macro-F1 (l'intervalle de confiance à 95 % de -1,67 à +2,05 traverse zéro), ce qui implique que tout transfert inter-familles vérifiable s'appuie sur l'alignement d'activations appariées par la méthode de Procrustes orthogonale (`THESEUS`), la corrélation de distance brownienne (`BDC-Merge`) ou le transport optimal (`Transport and Merge`).

## Chapitre 1. Base architecturale des mélanges d'experts parcimonieux et corpus scientifique dans les langues de l'ONU

### 1.1. Paysage multilingue de la recherche en IA dans les langues officielles de l'ONU (2022–2026)

La décentralisation de la recherche sur les modèles de fondation a façonné des écoles scientifiques complémentaires et une terminologie établie dans l'ensemble des six langues officielles de l'ONU. Le corpus anglophone des prépublications arXiv et des actes des conférences NeurIPS, ICLR, ICML, ACL et EMNLP établit l'appareil mathématique d'évaluation de l'importance, d'élagage coopératif (`REAP`, `OptEP`, `PRIME`, `DPMA`, `MESA`), de conversion `MoE-to-Dense` et de transport inter-architectures de sous-espaces. La littérature périodique sinophone — notamment l'état de l'art fondamental de Shi Hongzhi et al. dans *计算机研究与发展* (2025, vol. 62, n° 5, pp. 1164–1189, « 大模型时代的混合专家系统优化综述 »), les travaux de Zhang Yunqiu et Yin Ce dans *软件学报* (2025, vol. 36, n° 11, pp. 5213–5226) sur l'optimisation de l'inférence MoE lors de mutations brusques de paramètres, les publications dans *自动化学报* (2026, vol. 52, n° 4 et n° 8) sur la fusion dynamique d'experts LoRA et l'équilibrage du routage, ainsi que les travaux industriels sur la co-conception du Multi-head Latent Attention (MLA) avec la structure « 1 expert partagé + 256 experts routés » — se concentre sur la segmentation à grain fin du FFN, la gestion de charge sans pénalité et le dépassement des limites mémoire via les interconnexions CXL et le déchargement hybride.

Dans le corpus académique et industriel russophone, les recherches se développent selon deux axes : l'analyse mathématique des mélanges d'experts classiques et profonds (publications sur les portails Math-Net.ru, CyberLeninka et à l'ISP RAN) et la création de systèmes MoE hybrides à grande échelle. Dans *Труды ИСП РАН* (2026, vol. 38, fasc. 6, partie 1, pp. 123–138), D.R. Poymanov a formalisé une modification de la quantification post-entraînement GPTQ pour MoE, comprenant la constitution d'un jeu de calibration multi-domaines à entropie accrue, la pondération des hessiens par les coefficients du routeur $G_i(x)$ et une précision mixte INT2/INT3 selon une métrique de sensibilité des experts, permettant de compresser `Qwen3-30B-A3B` et `Mixtral-8x7B` à une moyenne de 2,8 bits avec une perte minimale de qualité de génération. Selon la publication technique des développeurs de Sber sur Habr (2026, avec la participation de chercheurs d'AIRI sur les noyaux de calcul et les données agentiques), la famille ouverte `GigaChat 4` (modèles de 37 milliards et 708 milliards de paramètres avec contexte natif allant jusqu'à 1 million de jetons) combine des couches récurrentes Gated DeltaNet (GDN), l'attention latente MLA avec le mécanisme parcimonieux DSA et des couches MoE (192 ou 256 experts routés plus 1 expert partagé en sélection Top-8), et emploie le mécanisme de rejeu de routes `R3` pour synchroniser les trajectoires en apprentissage par renforcement (RL).

Le corpus francophone (archive ouverte HAL, laboratoires du CNRS, Sorbonne Université, INRIA, conférences CORIA-TALN 2025 et RÉCITAL/TALN 2026, ainsi que le vocabulaire normatif d'IA de l'OQLF) développe le routage théorique de l'information et les mélanges d'experts génératifs : le système `MOSAIC` (Dubois, Piantanida, Yvon, CORIA-TALN 2025) déduit les poids optimaux du routeur sur un ensemble de modèles de langue via le regret minimax de Kullback–Leibler et la maximisation de l'information mutuelle conditionnelle, tandis que l'architecture `GZSL-MoE` (Alboody et al., HAL 2025) intègre des couches expertes parcimonieuses (8 experts, sélection Top-2) dans le générateur et le discriminateur pour la segmentation zero-shot de nuages de points LiDAR 3D. Les recherches hispanophones (conférences SEPLN et IberLEF 2020–2026, archives Dialnet, UNED, UPV et modèles du Barcelona Supercomputing Center) se focalisent sur les MoE multi-encodeurs et multilingues appliqués : dans le cadre de la compétition WomenHelp à IberLEF/SEPLN 2026, Algarra et Jimeno (BBVA AI Factory) ont présenté l'architecture légère `MoECORN`, unifiant 10 transformeurs préentraînés de tailles diverses (dont `BSC-LT/ModernBERT`, largeurs de 384 à 1024) via des couches de projection, une branche résiduelle globale et un routeur Softmax spécifique au seuil. Dans le segment arabophone et les centres de recherche du Moyen-Orient (université MBZUAI aux Émirats arabes unis, KAUST et SDAIA/HUMAIN en Arabie saoudite, index académique Shamra Academia et revues en langue arabe de Hyper.ai), ont été créés le framework modulaire d'assemblage MoE à partir de points de contrôle arbitraires `MixtureKit` (Chamma, El Herraoui, Shang, MBZUAI, ACL 2026, vérifié sur l'alternance codique arabe-latin) et des modèles souverains arabo-anglais (`Jais 2` 8B/70B, `ALLaM`), tandis que sont activement diffusées des méthodes d'extraction neuronale interlinguale d'experts (telles que `NeuronMoE` / `نيورون موي`, Li & Yanaka, présenté à EACL 2026 à Rabat).

| Concept / Mécanisme | Russe (RU) | Anglais (EN) | Chinois (ZH) | Français (FR) | Espagnol (ES) | Arabe (AR) |
| --- | --- | --- | --- | --- | --- | --- |
| **Mélange d'experts** | Разреженная смесь экспертов | Sparsely-Gated Mixture-of-Experts (SMoE) | 稀疏混合专家模型 | Mélange d'experts parcimonieux | Mezcla de expertos dispersa | خليط الخبراء المتفرق / مزيج الخبراء |
| **Suppression (élagage) d'experts** | Прунинг / отсечение экспертов | Expert pruning / dropping | 专家剪枝 | Élagage d'experts | Poda de expertos | تقليم الخبراء |
| **Fusion d'experts** | Слияние / объединение экспертов | Expert merging / fusion | 专家合并 / 参数融合 | Fusion d'experts | Fusión de expertos | دمج النماذج / الخبراء |
| **Routeur (porte)** | Маршрутизатор / роутер / шлюзовая функция | Router / gating network | 路由网络 / 门控网络 | Routeur / mécanisme de porte | Mecanismo de enrutamiento | آلية التوجيه / الموجّه |
| **Équilibrage de charge** | Балансировка нагрузки экспертов | Load balancing (AL-LB / ALF-LB) | 路由负载均衡 | Équilibrage de charge | Equilibrio de carga | موازنة الحمل وتوجيه الرموز |
| **Synchronisation et alignement des poids** | Выравнивание и синхронизация весов | Weight alignment / permutation matching | 权重对齐 / 神经元对齐 | Alignement des poids | Alineación de pesos | مواءمة الأوزان والمعلمات |
| **Upcycling / Downcycling** | Модернизация плотной модели в MoE / сжатие в плотную | Sparse upcycling / MoE-to-Dense downcycling | 稠密升级改造 / 稠密化蒸馏 | Conversion dense-vers-MoE | Conversión denso a MoE | تحويل النماذج الكثيفة إلى مزيج خبراء |

### 1.2. Formalisation des couches SMoE : topologies à gros grain, à grain fin et hybrides

Dans un transformeur à $L$ couches, le bloc dense standard de propagation avant (FFN) de la couche $l \in \{1, \dots, L\}$ est remplacé par un réservoir de $N_r$ experts routés $\{E_{l,i}^{(r)}\}_{i=1}^{N_r}$, un ensemble optionnel de $N_s \ge 0$ experts partagés actifs en permanence $\{E_{l,m}^{(s)}\}_{m=1}^{N_s}$ et un routeur $G_l$. Dans les modèles de langue modernes, chaque expert constitue un bloc SwiGLU à porte de dimension d'entrée $d$ et de dimension intermédiaire $d_{\text{expert}}$, paramétré par trois matrices $W_{\text{gate}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$, $W_{\text{up}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$ et $W_{\text{down}}^{(i)} \in \mathbb{R}^{d \times d_{\text{expert}}}$ :

$E_{l,i}(x) = \left( \operatorname{SiLU}\!\left(x W_{\text{gate}}^{(i)\top}\right) \odot \left(x W_{\text{up}}^{(i)\top}\right) \right) W_{\text{down}}^{(i)\top}, \qquad \operatorname{SiLU}(u) = \frac{u}{1 + e^{-u}}$

À partir de la représentation cachée du jeton $x_{l,t} \in \mathbb{R}^d$, le routeur linéaire calcule un vecteur de logits $z_{l,t} = W_{r,l} x_{l,t} \in \mathbb{R}^{N_r}$, où les lignes de la matrice $W_{r,l} \in \mathbb{R}^{N_r \times d}$ jouent le rôle de centroïdes des experts. La sémantique de la transformation des logits $z_{l,t}$ en un ensemble actif d'indices $\mathcal{K}_{l,t}$ ($|\mathcal{K}_{l,t}| = k$) et en poids de mélange $g_{l,t,i}$ forme trois familles architecturales dont les différences déterminent directement la validité des opérations de suppression, de transfert et de reroutage.

La première famille met en œuvre le schéma **TopK-puis-Softmax** (`Mixtral-8x7B` et configurations classiques d'upcycling) : on sélectionne d'abord $\mathcal{K}_{l,t} = \operatorname{TopK}(z_{l,t}, k)$, puis le Softmax n'est calculé que sur les $k$ logits retenus, $g_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j \in \mathcal{K}_{l,t}} \exp(z_{l,t,j})}$. La somme des poids actifs y est toujours égale à 1, ce qui assure une coïncidence fonctionnelle avec le donneur dense à l'étape zéro de l'upcycling pour $k > 1$, mais ignore la masse absolue des logits écartés. La deuxième famille utilise l'ordre **Softmax-puis-TopK**, en calculant la distribution sur l'ensemble du banc $p_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j=1}^{N_r} \exp(z_{l,t,j})}$ avant la sélection $\mathcal{K}_{l,t} = \operatorname{TopK}(p_{l,t}, k)$, et se scinde en deux sous-types : les *modèles non normalisés* (`Raw`, par exemple `OLMoE-1B-7B` et `DeepSeek-V2-Lite`), où $g_{l,t,i} = p_{l,t,i}$ et le poids total de la branche experte est strictement inférieur à un ($m_{\mathcal{K}} = \sum_{i \in \mathcal{K}_{l,t}} p_{l,t,i} < 1$), et les *modèles renormalisés* (`Renorm`, par exemple `Qwen3-30B-A3B`, `Qwen3-235B-A22B`, `IBM Granite`), où les poids sont divisés par la somme du réservoir actif $g_{l,t,i} = \frac{p_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} p_{l,t,j}}$, restaurant $m_{\mathcal{K}} = 1$. La troisième famille — le **routage sigmoïde indépendant avec biais de sélection** (`DeepSeek-V3`, `Moonlight`, `GLM-5`, `MiniMax-M2`) — évalue l'affinité de chaque expert par $s_{l,t,i} = \sigma(z_{l,t,i}) \in (0, 1)$, supprimant la compétition mutuelle au dénominateur du Softmax. La sélection Top-$k$ s'effectue sur les scores biaisés $s_{l,t,j} + b_{l,j}$ (souvent avec un filtrage préalable par groupes `n_group` → `topk_group`), tandis que le poids de porte final est formé à partir des scores initiaux non biaisés $s_{l,t,i}$ avec normalisation et multiplication par une constante d'échelle $c$ (`routed_scaling_factor`, égale à 2,446 dans `Moonlight`) :

$\mathcal{K}_{l,t} = \operatorname{TopK}\!\left(\{s_{l,t,j} + b_{l,j}\}_{j=1}^{N_r},\; k\right), \qquad g_{l,t,i} = c \cdot \frac{s_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} s_{l,t,j} + \varepsilon}, \quad i \in \mathcal{K}_{l,t}$

La sortie d'une couche MoE hybride avec connexion résiduelle somme le vecteur d'entrée, la contribution des experts partagés actifs en permanence (accumulant les connaissances inter-domaines de base) et la réponse pondérée des sous-réseaux routés sélectionnés :

$h'_{l,t} = x_{l,t} + \sum_{m=1}^{N_s} E_{l,m}^{(s)}(x_{l,t}) + \sum_{i \in \mathcal{K}_{l,t}} g_{l,t,i} \, E_{l,i}^{(r)}(x_{l,t})$

Le passage de l'industrie en 2024–2026 des architectures à gros grain (`Mixtral-8x7B`, 8 experts de pleine largeur FFN) aux topologies à grain fin (`Qwen3`, `DeepSeek-V3`, `Qwen3.8-Flash-Next`, `GigaChat 4` avec 128 à 512 experts étroits par couche) a radicalement transformé tant la capacité combinatoire des associations d'experts que la structure de leur redondance.

| Modèle / Famille | Paramètres totaux / actifs | Couches ($L$) et type d'attention | $d_{\text{model}}$ / $d_{\text{expert}}$ | Réservoir d'experts ($N_r + N_s$) et $k$ | Sémantique de porte et mise à l'échelle |
| --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B-v0.1 / Instruct** | 47B / ~13B | 32 couches (GQA) | 4096 / 14336 | 8 + 0, Top-2 | TopK-then-Softmax (normalisé, $\lambda_{\text{aux}} \approx 0.001$) |
| **DeepSeek-V2-Lite** | 16B / ~2.4B | 26 couches MoE (MLA) | 2048 / 1408 | 64 + 2, Top-6 | Softmax sans renormalisation post-TopK (`Raw`) |
| **GPT-OSS-20B** | 20B / ~3.6B | 24 couches (768 exp. au total) | 2880 / 2880 | 32 + 0, Top-4 | Softmax (régime surdispersé, $\lambda_{\text{aux}} = 0.9$) |
| **Qwen3-30B-A3B** | 30B / 3.0B (6,25 % exp.) | 48 couches (GQA) | 2048 / 768 | 128 + 0, Top-8 | Softmax avec renormalisation post-TopK (`Renorm`) |
| **GigaChat 4 37B** (rapport Sber) | 37B / ~3.8B | 32 couches (24 GDN / 8 MLA+DSA) | 2560 / grain fin | 192 + 1, Top-8 | Routage hybride + `R3` RL-replay |
| **Qwen3.8-Flash-Next** | ~80B+ (87,25 Gio en 4 bits) | 48 couches (36 récurr. / 12 full) | 2560 / 640 | 512 + 1, Top-10 | Routeur normalisé à grain fin |
| **Qwen3.5-122B-A10B** | 122B / 10B | 48 couches | grain fin | 256 + partagés, Top-8 | Softmax normalisé |
| **Qwen3-235B-A22B** | 235B / 22B | Pile GQA profonde | grain fin | 128 + 0, Top-8 | Softmax avec renormalisation post-TopK |
| **DeepSeek-V3** | 671B (685B avec MTP) / 37B | 61 couches (MLA + MTP) | 7168 / 2048 | 256 + 1, Top-8 | Sigmoïde + biais ALF-LB $b_i$ + TopK par groupes |
| **GigaChat 4 708B** (rapport Sber) | 708B / ~41B | 64 couches (48 GDN / 16 MLA+DSA) | 7168 / grain fin | 256 + 1, Top-8 | GatedNorm, ProRes, logit softcap, `R3` replay |

La décomposition spectrale en valeurs singulières des matrices de sorties moyennes des experts $W^{(l)} = [\mu_1^{(l)}, \dots, \mu_N^{(l)}]^\top \in \mathbb{R}^{N \times d}$ dans les modèles à grain fin (`DeepSeek-V2-Lite` avec N = 64 et `Qwen3-30B-A3B` avec N = 128) montre une forte redondance linéaire au sein de chaque couche : le rang stable maximal $r_{\text{stable}} = \|W^{(l)}\|_F^2 / \|W^{(l)}\|_2^2$ sur l'ensemble des couches n'est que de **9,3 à 16,4**, et le nombre maximal de modes effectifs de la distribution ne dépasse pas **21,2 à 27,2** (la redondance est estimée à 63–65 %). Simultanément, dans les modèles à routage équilibré sans experts morts, on observe une ségrégation inter-domaines stricte : dans une architecture à 256 experts, le chevauchement des 64 premiers experts entre le texte général (`WikiText`) et le code logiciel s'élève à **0,164** — nettement inférieur au niveau de base aléatoire de **0,250**, l'union de leurs ensembles Top-128 couvre déjà 198 des 256 experts, et l'indice de spécialisation croît avec la profondeur de 0,135 nat à la couche 0 jusqu'à 0,338 nat à la couche 39. Par conséquent, les modèles taillés pour un seul domaine étroit perdent leur transférabilité vers d'autres domaines, et la préservation de la polyvalence multi-tâches exige des algorithmes de sélection prenant en compte la géométrie des sous-espaces et la distribution des domaines.
## Chapitre 2. Sélection et suppression d'experts : des métriques du premier ordre à l'optimisation coopérative et continue

### 2.1. Le dilemme théorique de la réduction : préservation de la variété lors de l'élagage contre effondrement lors de la fusion

La réduction post-entraînement du pool d'experts d'une couche de $N$ jusqu'à un budget cible $K_{\text{ret}} = \lfloor r N \rfloor$ repose sur trois opérations élémentaires sur les paramètres et les emplacements de routage : la **suppression (élagage)** d'un expert avec masquage de son emplacement dans le routeur, la **fusion (merging)** des paramètres de plusieurs experts en un seul module et le **remplacement ou l'absorption d'emplacement (slot replacement / absorption)**, dans lequel les matrices de poids sont supprimées, mais l'emplacement de routage est redirigé vers un expert survivant ou un approximateur compact.

Dans les premiers travaux sur la compression des MoE prédominait l'hypothèse selon laquelle la fusion d'experts (`MC-SMoE`, `HC-SMoE`, `EEP`) était préférable à l'élagage, car elle préserve une représentation moyennée des sous-réseaux moins importants et affiche des gains en perplexité ainsi que sur les tests à choix multiples (MCQA). La comparaison analytique des erreurs quadratiques moyennes de reconstruction $E = \|h(x) - \hat{h}(x)\|_2^2$, réalisée par Lasby et al. (`REAP`, 2025/2026), a révélé la cause du comportement inverse sur les tâches génératives et les SMoE à granularité fine.

Lors de la réduction élémentaire d'une paire d'experts $(f_i, f_j)$ à un seul module dans une couche normalisée ($\sum_{k \in T(x)} g_k(x) = 1$), la suppression de l'expert $j$ produit une sortie renormalisée $\bar{h}(x) = \sum_{k \neq j} \frac{g_k(x)}{1 - g_j(x)} f_k(x)$, tandis que la fusion en une étape remplace la paire par une fonction $\tilde{f}(x)$ et somme leurs portes : $\tilde{h}(x) = (g_i(x) + g_j(x))\tilde{f}(x) + \sum_{k \neq i,j} g_k(x) f_k(x)$. Si l'on définit le coefficient de mélange local dépendant de l'entrée $r(x) := \frac{g_i(x)}{g_i(x) + g_j(x)} \in [0, 1]$ sur l'ensemble des tokens vérifiant $g_i(x) + g_j(x) > 0$, la contribution initiale de la paire s'écrit sous la forme :

$g_i(x) f_i(x) + g_j(x) f_j(x) = \big(g_i(x) + g_j(x)\big) \Big[ r(x) f_i(x) + \big(1 - r(x)\big) f_j(x) \Big]$

Puisque l'expert fusionné $\tilde{f}(x)$ est indépendant du rapport dynamique $r(x)$, le couplage des deux portes en la somme $g_i(x) + g_j(x)$ prive le routeur d'un degré de liberté et engendre une **erreur irréductible, proportionnelle à la variance de la politique de routage** $\operatorname{Var}[r(x)]$ sur le support d'activation conjointe des deux experts. Dans les architectures à granularité fine, le routeur fait varier activement $r(x)$ d'un token à l'autre pour de faibles valeurs individuelles de $g_j(x)$ : la perte de ce contrôle fin provoque un effondrement fonctionnel du sous-espace (jusqu'à une compression d'un facteur 100 de la dispersion des composantes principales PCA dans les couches tardives) et déforme la topologie de la variété en introduisant une fonctionnalité hybride absente du modèle d'origine. Quant à l'erreur d'élagage, elle n'apparaît que lorsque $j \in T(x)$, est proportionnelle à $g_j(x)$ et ne dépend pas de $\operatorname{Var}[r(x)]$ : sur `Qwen3-Coder-480B` et `Kimi-K2`, la suppression de 50 % des experts selon le critère `REAP` assure une compression pratiquement sans perte ($\Delta\text{acc} \le 2\%$) en génération de code et ne nécessite pas de requantification des formats par blocs à facteurs d'échelle partagés (`NVFP4`, `IQ4_XS`, `IQ2_XXS`).

### 2.2. Paramétrisation unifiée des critères du premier ordre et diagnostic multidimensionnel MC-Suite

Les méthodes d'élagage du premier ordre font passer à travers le modèle un jeu de calibration $\mathcal{D}$ de $M$ tokens, attribuent à chaque expert $j \in \{1, \dots, N\}$ un score d'importance scalaire $S_j$ indépendamment des autres experts et suppriment une fraction fixe des sous-réseaux présentant les valeurs minimales de $S_j$. Liu et al. (prépublication `arXiv:2606.15716`, octobre 2026) ont ramené les heuristiques éparses du premier ordre à une famille paramétrique unique, régie par l'exposant de moyennage fréquentiel $b \in \{0, 1\}$, l'exposant du poids de porte $\alpha \in \{0, 1, 2\}$ et l'exposant de la norme d'activation de sortie $\beta \in \{0, 1, 2\}$ :

$S_j(b, \alpha, \beta) := \frac{1}{N_j^b} \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}^{\alpha} \, \|f_{j,t}\|_2^{\beta}, \qquad N_j = \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t]$

Ici, $N_j$ est le nombre de tokens de calibration ayant activé l'expert $j$, et $\|f_{j,t}\|_2 = \|E_j(x_t)\|_2$ est la norme euclidienne de son vecteur de sortie. Le choix spécifique des paramètres $(b, \alpha, \beta)$ fixe l'équilibre entre la fréquence d'appel et la contribution énergétique du sous-réseau.

| Critère de sélection | Triplet $(b, \alpha, \beta)$ | Formule analytique du score $S_j$ | Propriétés, biais et domaine d'application optimal |
| --- | --- | --- | --- |
| **Frequency (EUF)** | (0, 0, 0) | $N_j = \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t]$ | Fréquence d'activation pure ; ignore l'amplitude de sortie ; écarte les spécialistes de domaine rares (chevauchement entre corpus @50% = 0.58). |
| **SEER-MoE** | (0, 1, 0) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}$ | Masse totale de porte ; surpasse la simple fréquence lors du classement global, mais ne tient pas compte de la norme des matrices de l'expert. |
| **EAN** | (0, 0, 1) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Norme cumulée des activations ; prend en compte l'énergie de sortie, mais conserve un biais en faveur des tokens fréquents de calibration. |
| **REAP (sommé / conditionnel)** | (0, 1, 1) ou (1, 1, 1) | $\frac{1}{N_j^b} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t} |f_{j,t}|_2$ | Minimise la borne supérieure de l'erreur de reconstruction ; la moyenne conditionnelle ($b = 1$, Lasby et al.) réduit le biais fréquentiel envers les spécialistes rares et est très efficace sur les tâches génératives. |
| **EASY-EP** | Pondéré par token | $\sum_{t=1}^M w_{\text{tok}}(x_t) \mathbf{1}[j \in \mathcal{K}_t] g_{j,t} |f_{j,t}|_2$ | Pondère les tokens selon la similarité des représentations d'entrée et de sortie de la couche sur des démonstrations de domaine. |
| **MAN** | (1, 0, 1) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Norme d'activation moyenne sans poids de porte ; grande robustesse au changement de jeu de calibration (chevauchement @50% = **0.78**). |
| **MSAN** | (1, 0, 2) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2^2$ | Moyenne du carré de la norme d'activation ; partage avec `MAN` les deux premières places en mode indépendant de la tâche (+4.0 p.p. en moyenne et jusqu'à +8.8 p.p. par rapport aux heuristiques de base sur 16 benchmarks). |

La vérification expérimentale sur quatre modèles (`OLMoE-1B-7B`, `DeepSeek-V2-Lite`, `ERNIE-4.5-21B-A3B`, `Qwen3-30B-A3B`) et trois jeux de calibration hétérogènes (`C4`, `EvolCodeAlpaca-v1`, `Tulu-3-SFT-PersonasMath`) met en évidence un principe clair de choix de métrique. Pour une **compression universelle (task-agnostic)**, les critères d'activation moyennés sur les tokens actifs ($b = 1$) et indépendants des poids de porte ($\alpha = 0$), `MAN` et `MSAN`, sont préférables, car la fréquence $N_j$ et les poids $g_{j,t}$ dépendent fortement de la thématique de calibration, tandis que l'amplitude conditionnelle de réponse $\|f_{j,t}\|_2$ reste stable d'un domaine à l'autre (le taux de recouvrement des experts écartés entre différents corpus de calibration passe de 0.39–0.48 à 0.66 pour 25 % d'élagage et de 0.58–0.65 à 0.78 pour 50 % d'élagage). À l'inverse, pour l'**extraction ciblée (task-specific) d'un sous-modèle** destiné à un domaine particulier ou à une paire de langues de traduction automatique, la conservation de l'information fréquentielle ($b = 0$) et de porte ($\alpha > 0$) permet de supprimer de manière ciblée les branches inutilisées. Par ailleurs, l'étude sur la conception des échantillons de calibration (`arXiv:2610.15578`) montre que pour un élagage généraliste, **64 exemples** issus d'un corpus large tel que `C4` suffisent (l'augmentation du volume de 32 à 1024 exemples produit un effet minimal, et une calibration effectuée uniquement en anglais se transfère avec succès vers sept langues typologiquement distinctes, dont le russe, l'arabe, le chinois et le français).

Un diagnostic étendu du rôle des différents sous-réseaux est systématisé dans la suite `MC-Suite` (Jaiswal et al., `arXiv:2504.05586`), qui réunit 16 critères de recherche des « experts critiques » (*fantastic experts*, dont la suppression individuelle provoque un bond brutal de la perplexité de `Mixtral-8x7B`). Quatre critères basés sur les poids ne requièrent aucune donnée et analysent la similarité cosinus des matrices lissées (`EWS`), la norme $L_2$ des colonnes du routeur (`RWN`), le rang spectral stable (`WSR`) et la norme des poids de l'expert (`EWN`) ; quatre critères comportementaux suivent la fréquence d'appel (`EUF`), la matrice de co-activation par paires des experts (`ECP`), la couverture du vocabulaire $|V|$ (`EVTC`) et l'intersection des ensembles de tokens d'entrée (`ETS`) ; quatre critères d'activation mesurent la similarité des représentations intermédiaires (`EAS`), l'entropie différentielle $\sum_j \log \sigma(A_{E_p}^j)$ (`EAE`), le nombre de valeurs aberrantes à $3\sigma$ (`EAO`, identifiant les « super-experts » aux activations extrêmes) et la norme `EAN` ; enfin, quatre critères de gradient évaluent la similarité (`EGS`), l'entropie (`EGE`), les valeurs aberrantes (`EGO`) et la norme (`EGN`) des gradients des poids. Les métriques d'activation et de gradient isolent de manière constante des sous-réseaux plus compacts et plus précis (offrant à ≥50 % de parcimonie une accélération ≥1.27× pour une consommation mémoire ≤0.55×), tandis que dans les MoE multimodaux (`MAEP`, NeurIPS 2026), les scores d'importance doivent être décomposés par modalité, car la corrélation de Spearman entre les rangs des experts sur les tokens textuels et visuels est proche de zéro (de -0.11 à 0.05).

### 2.3. Mécanismes de deuxième génération : reconstruction, sous-espaces et approches coopératives

La limitation générale des métriques du premier ordre réside dans l'évaluation indépendante de chaque expert : un ensemble d'experts individuellement forts se révèle souvent fonctionnellement redondant, tandis qu'un expert au score moyen peut apporter une correction orthogonale que les autres modules survivants sont incapables de reproduire. Pour tenir compte des interactions collectives, des méthodes de reconstruction directe de couche, de couverture géométrique des sous-espaces et de théorie des jeux coopératifs ont été développées.

L'algorithme pionnier de reconstruction `NAEE` (Lu et al., ACL 2024) a formulé la sélection d'un sous-ensemble $C$ de $r$ experts via la minimisation directe de la norme de Frobenius de l'erreur de sortie de couche $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ par recherche exhaustive $\binom{n}{r}$, en la complétant par le saut dynamique du second expert lors de l'inférence lorsque le rapport des poids vérifie $w_{e_1} / w_{e_0} < \beta$ (où $\beta$ est la médiane par couche sur la calibration). Sur le modèle à granularité grossière `Mixtral-8x7B`, en conservant r = 4 experts sur 8, `NAEE` réduit la consommation mémoire à 46 879 Mo, surpasse la parcimonie structurée 2:4 `Wanda` (59.57 contre 57.51 points) et accélère l'inférence d'un facteur 1.27 (1.33× avec le saut dynamique sur `Mixtral-8x7B-Instruct`). Toutefois, dans les pools à granularité fine (E = 60–128), la recherche exhaustive est combinatoirement impossible. Cet obstacle est levé par la recherche génétique multicouche sur une fenêtre de $T$ couches (`KT-Receptive Field`), par l'optimisation rapide par gradient sans coefficients de pénalité pour dépassement de budget `RCO` (qui surpasse la recherche évolutionnaire `EvoESAP` de 5.8 heures dès 10 minutes sur `OLMoE-1B-7B` avec un gain de +2.7 p.p. en 300 pas) et par la méthode de **relaxation continue `OptEP`** (Zhu, Mazumder et al., prépublication `arXiv:2610.27123`, octobre 2026).

Dans `OptEP`, les indicateurs binaires de conservation des experts $z_e \in \{0, 1\}$ ($\sum_{e \in \mathcal{E}} z_e = s$) sont relaxés en variables continues différentiables au sein d'un substitut lisse de la sortie de couche avec renormalisation des poids actifs $\pi_e(x; \mathbf{z}) = \frac{z_e a_e(x)}{\sum_{j \in T_K(a(x) \odot \mathbf{z})} z_j a_j(x)}$, tandis que les experts partagés (par exemple dans `GLM-4.5-Air`) sont conservés intacts et que la version pondérée par tokens `OptEP (w)` augmente le poids des tokens passant par des experts rarement activés. Après la discrétisation du masque $\mathbf{z}$ sous un budget fixe $s$, une étape séquentielle couche par couche de **mise à jour reconstructive des poids des experts survivants (`EWU`, Expert Weight Updates)** est exécutée avec routeur gelé et régularisation $L_2$ par rapport aux matrices pré-entraînées $\theta_e$ :

$\min_{\mathbf{\Theta}'} \; \frac{1}{2M} \sum_{m=1}^{M} \frac{1}{T_m} \sum_{n=1}^{T_m} \left\| y\!\left(x_n^{(m)}\right) - \hat{y}^{(K)}\!\left(x_n^{(m)};\, \mathbf{z}, \mathbf{\Theta}'\right) \right\|_2^{\alpha} + \lambda \sum_{e:\, z_e = 1} \|\theta'_e - \theta_e\|_F^2$

La combinaison `OptEP + EWU` relève radicalement le seuil de compression admissible : `Qwen3-235B-A22B` conserve **97%** de sa qualité initiale sur le benchmark mathématique après suppression de 75 % des experts, et sur `Qwen3-30B-A3B`, en ne gardant que 32 experts sur 128, la précision sur `MATH-500` atteint **90.20%** contre **76.07%** pour `REAP`, **31.73%** pour `EASY-EP`, **1.40%** pour la sélection fréquentielle et **1.33%** pour la fusion `M-SMoE`. Dans les cas où une étape de réglage fin supervisé (SFT) est disponible *avant* la compression, le framework `LORE` (`arXiv:2612.15200`, décembre 2026) adapte de manière ciblée le modèle à s'appuyer sur un nombre réduit d'experts dès la phase de SFT, rendant ainsi par avance les sous-réseaux écartés fonctionnellement remplaçables.

Lorsque les poids des experts survivants doivent rester strictement inchangés (par exemple pour la préservation octet pour octet de tenseurs déjà quantifiés), la sélection coopérative s'appuie sur la préservation de la géométrie de la couche ou sur l'attribution issue de la théorie des jeux. Les méthodes `PEEP` et `DCEP` (`arXiv:2610.41236`, octobre 2026) minimisent gloutonnement l'écart structurel par rapport au pool complet : `PEEP` maximise l'énergie de projection pondérée $\Delta_{\text{PEEP}}(j) = q_j^\top C^{(l)} q_j$ du résidu orthogonal unitaire $q_j \propto (I - Q Q^\top)\mu_j^{(l)}$ sur la matrice de Gram $C^{(l)} = (W^{(l)})^\top \operatorname{diag}(w^{(l)}) W^{(l)}$, tandis que `DCEP` approxime les sorties des experts par des gaussiennes diagonales $\mathcal{N}(\mu_i^{(l)}, \operatorname{diag}(\sigma_i^{(l)})^2)$ et sélectionne les médoïdes selon la métrique du carré de la 2-distance de Wasserstein $d_{i,j}^{(l)} = \|\mu_i^{(l)} - \mu_j^{(l)}\|_2^2 + \|\sigma_i^{(l)} - \sigma_j^{(l)}\|_2^2$, surpassant les méthodes du premier ordre lorsque 75 % et 50 % des experts sont conservés sur `DeepSeek-V2-Lite` et `Qwen3-30B-A3B`. Proche dans son esprit, le critère D-optimal `DO-ACP` (Kim et al., NeurIPS 2026 Oral) maximise le logarithme du déterminant de la matrice de Gram des experts pondérée par l'importance, offrant une garantie sous-modulaire de sélection gloutonne et excluant le choix de spécialistes redondants. À son tour, le framework `SHAPE` (`arXiv:2606.09886`, juin 2026) modélise chaque ensemble Top-$k$ activé $A_j \subset \mathcal{N}_l$ sur la trace de calibration comme une coalition de joueurs et estime le vecteur de Shapley $\phi_i^{t,l}$ en tirant parti du fait que le nombre de coalitions réellement observées satisfait $J \ll \binom{N}{k}$. Après avoir éliminé les estimations négatives bruitées $\phi_i^{t,l} \leftarrow \max(\phi_i^{t,l}, 0)$, `SHAPE` trouve par dichotomie un seuil global de couverture de qualité $\alpha \in (0, 1]$ de sorte que, dans chaque couche, le sous-ensemble minimal retienne une fraction $\alpha$ de la masse totale de Shapley ($\sum_{i \in S_{t,l}^*} \phi_i^{t,l} \ge \alpha T_{t,l}$), permettant ainsi de supprimer sans réentraînement jusqu'à 40 % des experts avec une perte négligeable sur les tâches de raisonnement.

### 2.4. Routage surdispersé, budgets par couche et opérateurs hybrides de remplacement

Le comportement des algorithmes d'élagage change qualitativement dans les **modèles surdispersés** (`gpt-oss-20B`, entraîné avec un coefficient d'équilibrage élevé $\lambda_{\text{aux}} = 0.9$), où l'entropie globale de la distribution des tokens dépasse 82 % dans toutes les couches, contrairement à `Mixtral-8x7B` ($\lambda_{\text{aux}} \approx 0.001$), où l'entropie diminue d'environ 80 % dans les couches précoces à 64–68 % à mesure que la spécialisation croît avec la profondeur. Naphade (`MESA`, prépublication `arXiv:2609.04453`, septembre 2026) a montré qu'en régime surdispersé, l'évaluation standard par la perplexité n'est pas informative : la suppression aléatoire de 25 % des experts sur `gpt-oss-20B` donne la *plus faible* perplexité sur `WikiText-2` (40.95 — inférieure à celle du modèle intact en raison du durcissement de la distribution dans le mécanisme TopK-puis-Softmax), mais fait chuter la précision en mathématiques olympiques sur `AIME'25` de 76.67 % à 33.33 %. Simultanément, le moyennage global de l'importance sur une calibration mixte étouffe les micro-signaux faibles propres aux domaines, provoquant de forts déséquilibres : `REAP` préserve `AIME'25` (73.33 %), mais perd ~18 p.p. sur le benchmark scientifique `GPQA` (47.72 % contre 64.47 % de référence), tandis que la conservation uniforme de la masse du routeur `RM-Uniform` maintient `MMLU` (80.31 %), mais fait chuter `AIME'25` à 46.67 %. L'algorithme minimax `MESA` corrige ce défaut sans réentraînement en profilant la masse de routage par domaine individuel et en augmentant itérativement, avec un pas décroissant, les scores des experts du domaine qui subit les plus lourdes pertes relatives de masse de routage, surpassant ainsi `REAP` sur 7 benchmarks sur 11 et portant le score sur `GSM8K` à **92.87%** (+4.01 p.p. au-dessus du modèle intact).

Une réserve significative de précision provient de l'abandon de la suppression uniforme d'un même nombre d'experts dans chaque couche au profit de **budgets adaptatifs par couche** (`DiEP`, `C-Prune`, `SPARE`, `NeuronMoE`, `DPMA`). La méthode `SPARE` (`arXiv:2610.29662`, octobre 2026) mesure l'entropie moyenne par token de la distribution Top-$K$ active de la couche $\bar{H}_l = \mathbb{E}_x[-\sum_{j \in T_l(x)} g_{l,j}(x) \log g_{l,j}(x)]$ ainsi que le facteur d'atténuation des perturbations à travers les blocs suivants $\varphi_{\text{stab}}^{(l)} = \exp(-\beta \sum_{k=l+1}^{L-1}(1 - c_k))$ (où $c_k$ est la similarité cosinus moyenne entre l'entrée et la sortie de la couche $k$, $\beta = 0.6$) : les couches à haute entropie répartissent les poids uniformément entre les experts actifs et supportent mieux la suppression de sous-réseaux que les couches à faible entropie fortement spécialisées. L'attribution de quotas de suppression par couche proportionnels à $W_l = R_l^{2.0} \varphi_{\text{stab}}^{(l)}$ par dichotomie à 50 % d'élagage fait passer la précision moyenne sur 8 tâches de `Qwen3-30B-A3B` de 57.2 % à **63.8%** (+6.6 p.p.), et sur `DeepSeek-R1` élève le score moyen en mathématiques, code et sciences de 80.1 à **82.8** pour un niveau de référence de 83.4. Dans la tâche d'extension multilingue, la méthode `NeuronMoE` (Li et Yanaka, EACL 2026) évalue le nombre de neurones spécifiques à une langue présentant une précision moyenne d'activation $AP(n, l) > 0.5$ et révèle une distribution en U selon la profondeur (342 neurones uniques dans la couche d'entrée $L_0$, 111–238 dans les couches de sortie $L_{21}\text{–}L_{27}$ et seulement 7 neurones chacun dans les couches intermédiaires $L_7$ et $L_{10}$), ce qui permet de réduire le nombre d'experts alloués sur `Llama-3.2-3B` et `Qwen-1.5-1.8B` de **41.7–50.0%** avec un écart sur `MMLU` de seulement 0.1–0.4 % (au prix d'une baisse modérée de 2.0–2.5 % sur `ARC-Challenge` due à la compression des couches intermédiaires).

Fin 2026, l'élagage, la fusion et le remplacement des emplacements de routage supprimés ont été unifiés dans des formulations d'optimisation communes et des formats de service (en octobre 2026, un schéma natif de points de contrôle pour l'élagage REAP et les « experts novices » de remplacement a été ajouté aux outils de compression de `vLLM`). Le framework `PRIME` (`arXiv:2610.13982`) ramène le choix des rôles de tous les experts d'une couche à un problème global de programmation linéaire en nombres entiers (ILP) $\min \sum_{i,j=1}^N f_i D_{ij} x_{ij} + \lambda \sum_{i=1}^N f_i y_i$ sous contraintes de complétude d'affectation $\sum_{j=1}^N x_{ij} + y_i = 1$, d'admissibilité des centroïdes $x_{ij} \le z_j \le 1 - y_j$, $x_{jj} = z_j$ et de budget $\sum_{j=1}^N z_j = K$, tout en conservant simultanément les experts à haute fréquence comme centroïdes, en fusionnant les voisins fonctionnellement proches et en élaguant les valeurs aberrantes isolées. La méthode différentiable `DPMA` (`arXiv:2611.27759`) apprend sur 32 exemples de `C4` les coefficients de présence $\rho_i \in [0, 1]$, d'absorption de porte $\alpha_e \in [0, 1]$ et de fusion de paramètres $\beta_e \in \mathbb{R}$, en remplaçant une paire composée d'un expert survivant et d'un expert à supprimer par la contribution $(G_r(x) + \alpha_e G_e(x)) E_r(x; \theta_r + \beta_e(\theta_e - \theta_r))$ sous un budget inter-couches global et en atteignant, à 75 % de compression de `Qwen3-30B-A3B`, 51.5 % de précision sur MCQA contre 44.8 % pour la meilleure méthode de référence.

Lors de l'analyse des opérateurs de remplacement d'un emplacement supprimé (`arXiv:2610.41366` et `ConMoE` `arXiv:2605.29350`), il a été établi que la substitution d'un vecteur moyen constant $g_i \mu_i$ (`MoNE`) préserve 92–97 % de la précision sur MCQA à 25 % d'élagage, mais fait chuter la génération de code (`HumanEval`/`MBPP`) à 0–17 %. L'ajout à la constante d'une réponse linéaire de faible rang en forme fermée `Tilted Novice` (`Tilt` : $g_i[\mu_i + U_i \operatorname{clip}(V_i(x - \bar{x}_i))]$, ne nécessitant au rang r = 32 que 1.24–1.82 % des paramètres du modèle compressé) apporte +3.45 p.p. par rapport à la constante sur `OLMoE` et +1.37 p.p. sur `Moonlight` à 50 % d'élagage, tandis que la réaffectation de l'emplacement d'un expert supprimé au prototype survivant le plus proche au sens de l'erreur quadratique pondérée `ConMoE` ($\pi_l^{\text{func}}(e) \in \arg\min_{p \in C_l} \mathbb{E}[g_{l,e}(h)^2 \|E_{l,e}(h) - E_{l,p}(h)\|_2^2]$ avec vérification de concordance sur deux plis de calibration) à routeur inchangé améliore les pools `Frequency` de +4.73 p.p. et les pools `REAP` de +1.75 p.p.. Lors d'une suppression extrême de 75 % des experts sur des modèles de raisonnement 2 bits et 4 bits (`Ornith-1.5-122B`, `Qwen3.8-Flash-Next` passant de 512 → 128 experts, `Laguna-S-2.1`, prépublication `arXiv:2611.20419`), une pathologie spécifique de **bouclage mot à mot des chaînes de raisonnement** a été détectée (44 bouclages sur 120 tâches sur `LiveCodeBench` avec une limite de 16 000 tokens contre 0 pour le modèle 2 bits non élagué) ; l'ajustement couche par couche d'un adaptateur de rang 8 sur les experts survivants, combiné à la restauration de seulement 2 experts par couche et à une politique de redémarrage lors de la détection de répétition, augmente le nombre de tâches résolues sur `Qwen3.8-Flash-Next` de 63/130 à **109/130** (+35.4 p.p., $p < 0.001$). Enfin, si l'ensemble du pool reste en mémoire et que l'objectif est d'accélérer l'inférence, un audit de la troncature dynamique du nombre d'experts actifs sur 9 familles à granularité fine (`arXiv:2609.25809`) montre qu'une réduction uniforme de $K$ d'environ un tiers (`FIXED-K`, par exemple 8 → 6 sur `Qwen3-30B-A3B` ou 10 → 7 sur `Qwen3-Next-80B`) préserve en moyenne **98.8%** de la qualité de référence tout en accélérant le décodage d'un facteur **1.2–1.7**, tandis que les règles adaptatives par token (`DYNROUTE`, `BAN`, `DIEP`) n'apportent un gain notable (+2.26...+2.98 p.p.) que lors d'une réduction agressive du budget actif (8 → 3 ou 6 → 2).
## Chapitre 3. Transfert d'experts dans les architectures homogènes et hétérogènes

### 3.1. Transplantation homogène et assemblage de MoE modulaires (Dense/MoE → MoE)

Le transfert de modules experts se divise en trois régimes architecturaux selon la correspondance des dimensions de la couche cachée, l'origine des poids et la topologie cible : l'assemblage homogène de plusieurs donneurs spécialisés dans un squelette MoE unifié, la conversion d'un modèle parcimonieux en un transformeur dense équivalent en largeur active, et le transport hétérogène inter-architectures entre modèles de largeur, de profondeur et de non-linéarité différentes.

Lorsque les dimensions cachées ($d_A = d_B$) et la topologie des couches coïncident, quatre mécanismes vérifiés de transfert homogène s'appliquent. L'assemblage sans entraînement `FrankenMoE` dans la boîte à outils `MergeKit` (`mergekit-moe`, Goddard et al., Arcee AI, 2025) extrait les matrices FFN de plusieurs modèles denses spécialisés par domaine partageant la même architecture (par exemple le modèle médical `BioMistral-7B` et les variantes de code et conversationnelles de `Mistral-7B`), les place dans des emplacements experts parallèles, et emprunte les couches d'auto-attention, de normalisation et de plongements de tokens à un unique modèle donneur de base (`base_model`). Grâce au chargement paresseux hors-cœur des tenseurs (*out-of-core execution*), un tel assemblage passe à l'échelle jusqu'à des modèles de 70B+ sur CPU avec 64 Go de RAM sans GPU, mais ne surpasse les modèles composants d'origine que si trois conditions sont réunies : les experts doivent diverger substantiellement dans leur spécialisation (la fusion de modèles affinés sur des données chevauchantes ne fait que gonfler la mémoire de façon multiplicative), le trafic d'entrée doit être mixte, et le routeur heuristique doit être suffisamment précis.

Lorsque les donneurs sont obtenus par affinage indépendant à partir d'un point de contrôle de base commun $\theta_0$ sur différents corpus, une meilleure cohérence des représentations est assurée par le paradigme **Branch-Train-MiX (`BTX`)**, généralisé avec un routage au niveau des projections internes individuelles (`gate_proj`, `up_proj`, `down_proj`) dans le framework open source `MixtureKit` (MBZUAI, ACL 2026). Dans le `BTX` classique, les blocs FFN des répliques forment un pool d'experts, tandis que les couches non expertes (attention et plongements) sont combinées par simple moyenne arithmétique, ce qui provoque une interférence destructive des paramètres. Le remplacement de la moyenne simple du squelette non expert par les algorithmes de suppression de conflits `TIES-Merging` (mise à zéro des composantes de faible magnitude du vecteur de tâche $\tau_i = \theta_i - \theta_0$, sélection du signe dominant et moyenne disjointe des valeurs concordantes) ou `DARE` (suppression aléatoire d'une fraction des paramètres avec mise à l'échelle $\tilde{\tau}_i = \tau_i / (1 - p_{\text{drop}})$) augmente la précision moyenne du modèle MoE assemblé par rapport à `BTX` de **6.94%** (`TIES`) et **9.72%** (`DARE`), tout en accroissant la proportion de tokens mathématiques (`GSM8K`, `MATH`) orientés par le routeur vers l'expert mathématique spécialisé.

Si les modèles donneurs ont divergé vers des bassins d'optimisation éloignés et que toute fusion de leurs couches d'attention détruit la cohérence, le schéma **Branch-Train-Stitch (`BTS`)** de `MixtureKit` est utilisé : le hub de base et tous les modèles experts restent entièrement gelés, et des modules de couture légers apprenables (`StitchLayers`) sont insérés à un intervalle de couches donné (`stitch_freq`), où le flux des experts vers le hub est pondéré par une porte Softmax selon l'état du hub, tandis que le flux inverse du hub vers les experts est modulé par une porte sigmoïde. Pour augmenter le nombre d'experts au sein d'un modèle MoE déjà entraîné lors d'un pré-entraînement continu (CPT), l'opérateur `Expert Upcycling` (`arXiv:2604.19835`) exploite des estimations d'utilité par gradient $g_e = \nabla_{w_e}\mathcal{L}$ afin de cloner de manière non uniforme les experts les plus significatifs : lors de l'extension d'un modèle de 7B à 13B paramètres, cela économise ~32% d'heures-GPU par rapport à un entraînement à taille fixe (et ~67% par rapport à un entraînement à partir de zéro), accélérant de plus d'un facteur trois le rattrapage de qualité comparé à une duplication uniforme. Lorsque la transplantation d'un nouvel expert exige une perturbation strictement nulle des sorties du modèle au moment de l'insertion (par exemple en apprentissage continu ou lors de la greffe d'un expert réactif d'actions `LIFT`), le théorème de préservation de fonction `Gate-FP` (`arXiv:2607.14571`) initialise le nouvel emplacement expert avec un coefficient de porte nul (`expert-gate = 0`), garantissant $\Delta A \approx 0$ à l'étape d'expansion (+0.20 PPL lors de la croissance d'un MoE 706M → 2.5B). Pour transférer des tables externes de mémoire conditionnelle `Engram` entre différents modèles (`arXiv:2608.17050`), la table de hachage gelée est transférée sans réécriture, et côté récepteur, dans les couches 2 et 10, un lecteur à quatre branches (R = 4) avec projection de valeurs partagée est entraîné, atteignant un score de 38.8 sur 5 tâches de QA.

### 3.2. Conversion bidirectionnelle MoE ↔ Dense : extraction de sous-réseaux denses et upcycling parcimonieux

Sur les plateformes cibles où le routage dynamique et la collecte mémoire parcimonieuse réduisent l'utilisation matérielle, le transfert de connaissances d'un enseignant MoE vers un **transformeur dense standard (MoE-to-Dense)** dont la largeur FFN est égale à la largeur active du MoE par token $d_{\text{dense}} = k \cdot d_{\text{expert}}$ est particulièrement recherché. L'étude de bout en bout de Kim et al. (NeurIPS 2026 Oral, `arXiv:2605.28207`, 350 configurations sur `Qwen3-30B-A3B`, `DeepSeek-V2-Lite` et `GPT-OSS-20B`) a établi le protocole optimal en cinq étapes pour cette conversion :

- **Évaluation de l'importance et de la diversité** : tous les $E$ experts de chaque couche sont évalués selon le critère `DO-ACP` (le choix de la métrique de sélection constitue le facteur dominant et induit un écart de **5.7 points de pourcentage** de précision moyenne sur `Qwen3-30B-A3B`, tandis que la méthode de regroupement ne modifie le résultat que d'environ ~1 point de pourcentage).
- **Sélection pure sans fusion ($K = k$)** : dans les trois architectures, la sélection directe d'exactement $k$ experts avec rejet complet des $E - k$ sous-réseaux restants surpasse la moyenne de poids par clustering (`MC-SMoE`, `HC-SMoE`), obtenant sur `Qwen3-30B-A3B` avant distillation **43.41%** de précision moyenne contre **36.31%** pour les métriques de `MC-SMoE` et **37.52%** pour `HC-SMoE`.
- **Concaténation par blocs des matrices** : les poids des $k$ experts sélectionnés sont assemblés le long de l'axe intermédiaire en un bloc SwiGLU dense standard de largeur $d_{\text{dense}}$ (6144 = 3.0d pour `Qwen3-30B-A3B`, 11520 = 4.0d pour `GPT-OSS-20B`, 8448 ≈ 4.1d pour `DeepSeek-V2-Lite`) :
   
$W_{\text{gate}}^{\text{dense}} = \begin{bmatrix} W_{\text{gate}}^{(e_1)} \\ \vdots \\ W_{\text{gate}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{(k d_{\text{expert}}) \times d}, \quad W_{\text{up}}^{\text{dense}} = \begin{bmatrix} W_{\text{up}}^{(e_1)} \\ \vdots \\ W_{\text{up}}^{(e_k)} \end{bmatrix}, \quad W_{\text{down}}^{\text{dense}} = \begin{bmatrix} \gamma_1 W_{\text{down}}^{(e_1)}, \dots, \gamma_k W_{\text{down}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{d \times (k d_{\text{expert}})}$- **Mise à l'échelle de la projection de sortie** : les matrices $W_{\text{down}}^{(e_j)}$ sont multipliées par les coefficients $\gamma_j$ (uniformes ou proportionnels à l'échelle moyenne de porte chez l'enseignant) afin de préserver l'amplitude des activations de sortie.
- **Distillation KL directe** : le raffinement de l'étudiant dense obtenu (~3B paramètres) à partir de l'enseignant MoE sur un budget d'environ ~4 milliards de tokens surpasse l'élagage dense structurel `Dense-to-Dense` (`Minitron`, `Qwen3-32B → 3.4B`) de **+6.3 points de pourcentage** de précision moyenne tout en accélérant le temps d'entraînement d'un **facteur 1.6**, et apporte un gain de +13.3 points de pourcentage (`Qwen3`), +12.1 points de pourcentage (`DeepSeek-V2-Lite`) et +3.7 points de pourcentage (`GPT-OSS-20B`) par rapport à l'entraînement d'un étudiant depuis une initialisation aléatoire. Si l'on souhaite en revanche isoler un noyau dense partagé à l'intérieur même du modèle MoE sans renoncer au routage, la méthode `$D^2$-MoE` (`arXiv:2502.17298`) construit une base commune $W_{\text{base}}$ par fusion pondérée selon la matrice de Fisher avec élagage structurel semi-dynamique, et compresse les résidus individuels des experts $\Delta W_i = W_i - W_{\text{base}}$ par SVD tronquée ajustée aux statistiques des activations d'entrée, atteignant jusqu'à 80% de compression sur `Mixtral-8x7B` (9.33B paramètres, 17.3 Go de VRAM, 313.29 tokens/s), tandis que la méthode `Twin-Merging` compresse les deltas exclusifs aux tâches par décomposition SVD jusqu'au rang r = 1.
   
La transformation inverse — l'**upcycling parcimonieux (Dense → MoE)** — initialise un MoE à partir d'un point de contrôle dense entraîné en répliquant une partie (généralement la moitié, de préférence les couches tardives ou alternées) des couches FFN en $E$ copies tout en transférant les couches d'attention, la normalisation et l'état de l'optimiseur (ce qui accélère de façon stable la convergence dans les modèles visuels). Sur `T5-Base` et `T5-Large`, l'upcycling avec 32 experts et un facteur de capacité C = 2 apporte +1.5...+2.0 points sur `SuperGLUE` en 46–55% du budget de pré-entraînement initial, alors qu'un MoE entraîné à partir de zéro requiert ≥120% du budget pour égaler cette qualité. Lors de la conversion d'un modèle dense en un MoE *à grain fin* (`NVIDIA`, `arXiv:2410.07524`), où $d_{\text{expert}} < d_{\text{ff,dense}}$, le FFN dense est découpé le long de l'axe intermédiaire en $G$ fragments, chaque fragment est répliqué $E$ fois, et le routeur est initialisé par la méthode des **groupes virtuels (`Virtual Group Initialization`)**, garantissant qu'exactement une copie de chaque fragment soit sélectionnée dans le Top-$K$ dès le premier pas. Pour accélérer la spécialisation des clones en 2025–2026 ont été proposés : l'initialisation du routeur par représentations contextuelles (`TRSU`/`CRSU` sur `Llama-2-7B`, COLING 2025, offrant +2.1 points de pourcentage par rapport à l'upcycling de base), la pré-optimisation des vecteurs de routage sur 1% des données à partir de points de contrôle intermédiaires (`UpIT`), l'extraction d'experts internes à partir des motifs d'activations GLU sans entraînement (`ExpertWeaver`), ainsi que le passage à l'échelle avec préservation d'état jusqu'à 120B paramètres et 460 experts (`Drop-Upcycling + TQP`, `arXiv:2606.07404`), où les experts de base sont quantifiés par l'algorithme `TurboQuant` tandis que les états de l'optimiseur ne sont conservés que pour 2.26B paramètres d'adaptateurs de bas rang, réduisant de 45 fois la mémoire d'optimiseur du chemin expert.

### 3.3. Transfert hétérogène inter-architectures en cas de discordance de dimensions

Lorsque le modèle donneur $A$ et le modèle récepteur $B$ appartiennent à des familles architecturales différentes et diffèrent par la largeur des couches ($d_{\text{in},A} \neq d_{\text{in},B}$, $d_{\text{out},A} \neq d_{\text{out},B}$) ou par la profondeur ($L_A \neq L_B$), la copie directe, le remplissage par des zéros ou le transfert naïf via les pseudo-inverses des matrices de Gram des activations $(H_{\text{in},B}^\top H_{\text{in},B})^\dagger$ conduisent à une instabilité numérique et à une explosion de la norme en raison du mauvais conditionnement des covariances des états cachés.

Une solution géométrique rigoureuse au problème du transfert d'un incrément expert $\tau_A = \theta_{\text{ft},A} - \theta_A \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{in},A}}$ est apportée par la méthode de **transport orthogonal de Procuste `THESEUS`** (Rinaldi et al., prépublication `arXiv:2602.12952v3`, juillet 2026). Sur $M$ tokens de calibration communs (lorsque la longueur de séquence diffère, $L_A \neq L_B$, une interpolation bilinéaire est appliquée le long de l'axe de longueur), on collecte les matrices d'activations d'entrée et de sortie $H_{\text{in},A} \in \mathbb{R}^{M \times d_{\text{in},A}}$, $H_{\text{in},B} \in \mathbb{R}^{M \times d_{\text{in},B}}$ et $H_{\text{out},A}, H_{\text{out},B}$. Les applications d'alignement $T_{\text{in}} \in \mathbb{R}^{d_{\text{in},A} \times d_{\text{in},B}}$ et $T_{\text{out}} \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{out},B}}$ sont obtenues à partir du problème de Procuste $\min_{T} \|H_A T - H_B\|_F^2$ sous contrainte de semi-orthogonalité par décomposition en valeurs singulières (SVD) fine des matrices de covariance croisée :

$C_{\text{in}} = H_{\text{in},A}^\top H_{\text{in},B} = U_{\text{in}} \Sigma_{\text{in}} V_{\text{in}}^\top \implies T_{\text{in}} = U_{\text{in}} V_{\text{in}}^\top, \qquad C_{\text{out}} = H_{\text{out},A}^\top H_{\text{out},B} = U_{\text{out}} \Sigma_{\text{out}} V_{\text{out}}^\top \implies T_{\text{out}} = U_{\text{out}} V_{\text{out}}^\top$L'égalisation des formes bilinéaires du décalage fonctionnel des activations $\min_{\tau_B} \|H_{\text{in},A} \tau_A^\top H_{\text{out},A}^\top - H_{\text{in},B} \tau_B^\top H_{\text{out},B}^\top\|_F^2$ sous la substitution $H_B \approx H_A T$ mène à l'annulation de l'opérateur résiduel $E := \tau_A^\top - T_{\text{in}} \tau_B^\top T_{\text{out}}^\top = 0$, d'où découle la règle de transport sous forme fermée vers l'espace des paramètres du modèle $B$ de dimension $d_{\text{out},B} \times d_{\text{in},B}$ :

$\tau_B = T_{\text{out}}^\top \, \tau_A \, T_{\text{in}}, \qquad \theta_B^{\text{new}} = \theta_B + \alpha \tau_B$Avec la définition équivalente des projecteurs transposés $\widetilde{T} = T^\top = V U^\top$ (issus de la covariance croisée $H_B^\top H_A$), la formule prend la forme $\tau_B = \widetilde{T}_{\text{out}} \tau_A \widetilde{T}_{\text{in}}^\top$. Lors d'un transfert d'un modèle étroit vers un modèle large ($d_A \le d_B$), les matrices $T_{\text{in}}$ et $T_{\text{out}}$ possèdent des lignes orthonormées ($T T^\top = I_{d_A}$), ce qui préserve exactement la norme de Frobenius de la mise à jour ($\|\tau_B\|_F = \|\tau_A\|_F$), tandis que lors d'un transfert d'un modèle large vers un modèle étroit ($d_A > d_B$, $T^\top T = I_{d_B}$), la mise à jour est projetée de manière contractante sur le sous-espace commun ($\|\tau_B\|_F \le \|\tau_A\|_F$) sans risque d'explosion des gradients ni des normes (vérifié sur les transferts `ViT-B/16 → ViT-B/16+`, `ViT-B/16 → ViT-L/14` avec mise en correspondance des couches et `T5-3B → T5-Large`).

Étant donné que la covariance croisée linéaire ne capture pas les dépendances non linéaires entre les neurones de familles hétérogènes, la méthode **`BDC-Merge`** (2026) construit sur les activations de calibration des matrices de distances euclidiennes centrées $(B_Z)_{ab} = (D_Z)_{ab} - \bar{D}_{a\cdot} - \bar{D}_{\cdot b} + \bar{D}_{\cdot\cdot}$ et évalue la corrélation de distance brownienne $\operatorname{BDCorr}(Z_1, Z_2) = \frac{\operatorname{tr}(B_{Z_1} B_{Z_2})}{\sqrt{\operatorname{tr}(B_{Z_1}^2)\operatorname{tr}(B_{Z_2}^2)}} \in [0, 1]$ simultanément au niveau des canaux individuels ($Q_{\text{in}}^{\ell m}, Q_{\text{out}}^{\ell m}$) et au niveau des couches entières ($P[\ell, m]$). Cela permet de fusionner sans entraînement des modèles présentant un nombre et une largeur de couches différents selon la formule $W_{A,\text{fused}}^\ell = W_A^\ell + \alpha M_\ell \odot \left(\sum_{m=1}^M P[\ell, m] Q_{\text{out}}^{\ell m} W_B^m (Q_{\text{in}}^{\ell m})^\top - W_A^\ell\right)$. Parallèlement, la méthode **`Transport and Merge`** (Cui et al., `arXiv:2602.05495`, février 2026) calcule les correspondances inter-couches et inter-neurones par transport optimal sur les activations, avec un raffinement optionnel des poids de base tout en gardant les résidus transférés gelés. Dans les architectures industrielles de recommandation dotées de vastes tables de plongements, le framework `CrossAdapt` (`arXiv:2602.01775`) associe une projection orthogonale lors de l'augmentation de dimension ($d_S > d_T$) à un entraînement en deux phases (d'abord le gel des plongements transférés pour stabiliser les réseaux d'interaction, puis une co-distillation en ligne asymétrique), tandis qu'au sein d'un même modèle `HyperMoE` (`arXiv:2402.12656`) transfère les connaissances des experts non activés via un hyper-réseau partagé $h_\phi(z)$ générant un adaptateur goulet d'étranglement compact ($b \ll d$) pour l'expert conditionnel.

Pour une intervention directe inter-architectures sur les états cachés lors de l'inférence (étude sur une matrice de 5 enseignants `Llama-3-70B`, `Llama-3-8B`, `Mistral-7B`, `Gemma-2-9B`, `Granite-8B-Code` et 4 étudiants `Llama-3.2-1B`, `Qwen2.5-1.5B`, `Gemma-2-2B`, `Phi-3-Mini`, EMNLP 2026), on applique une projection ridge affine $\min_W \|H_S - H_T W\|_F^2 + \lambda \|W\|_F^2$ ($\lambda = 0.1$) sur des activations normalisées en norme $L_2$ avec restauration de la norme du flux résiduel de l'étudiant $h_{\text{final}} = (1 - \alpha) h_S + \alpha (\hat{h}_S \cdot \|h_S\|_2)$, corrigeant de 14.0% à 50.0% des erreurs sur `TruthfulQA` ($R^2 \approx 0.50$) et de 8.5% à 43.3% sur `GSM8K` ($R^2 \approx 0.40$). Les ablations de contrôle dans ce travail ont mis en évidence trois propriétés géométriques strictes des espaces latents : le remplacement de la régularisation $L_2$ par un Lasso $L_1$ parcimonieux fait chuter $R^2$ à 0.014 (les attributs sont répartis sur l'ensemble du vecteur), une rotation pure de Procuste sans mise à l'échelle ni vecteur de décalage $b$ sur les activations brutes donne un $R^2$ négatif (-0.557 et -1.290), et le transfert de la matrice de projection entre le domaine verbal et le domaine mathématique échoue totalement ($R^2$ moyen de $-3.83$ et $-1.73$), indiquant une orthogonalité mutuelle des sous-espaces de domaine.

### 3.4. Alignement des fonctions d'activation et audit de transférabilité conditionnelle des paramètres

Lors du transfert d'un expert entre des modèles dotés de non-linéarités différentes — par exemple entre le bloc classique à deux matrices $\operatorname{FFN}_{\text{GELU}}(x) = \operatorname{GELU}(x W_1^\top) W_2^\top$ et le bloc moderne à porte à trois matrices SwiGLU $\operatorname{FFN}_{\text{SwiGLU}}(x) = (\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)) W_{\text{down}}^\top$ — apparaît une discordance structurelle due au branchement bilinéaire. Comme le souligne explicitement l'analyse de synthèse des transformations architecturales (`arXiv:2608.30505`), la réduction générale sans entraînement d'un SwiGLU bilinéaire à trois matrices vers un FFN sans porte à deux matrices sans perte de rang demeure un problème scientifique ouvert. Toutefois, pour une paire de blocs sans porte `GELU ↔ SiLU` (ou lors de l'initialisation de la branche de porte), une relation algébrique exacte s'applique via l'approximation sigmoïde `QuickGELU` ($\operatorname{GELU}(z) \approx z \sigma(1.702 z)$) : puisque $\operatorname{SiLU}(u) = u \sigma(u)$, l'identité $z \sigma(\kappa z) \equiv \frac{1}{\kappa} \operatorname{SiLU}(\kappa z)$ est vérifiée pour $\kappa = 1.702$ (la minimisation numérique de l'erreur quadratique moyenne sur une entrée gaussienne standard $\mathcal{N}(0, 1)$ donne un optimum $\kappa^* \approx 1.7123$ avec un RMSE d'environ 0.0069), ce qui permet de recalculer les poids par mise à l'échelle $W'_1 = \kappa W_1$, $W'_2 = \frac{1}{\kappa} W_2$. En revanche, lors de la conversion d'activations lisses `SiLU`/`GELU` en fonctions linéaires par morceaux `ReLU` ou `Squared ReLU` afin de sauter matériellement les colonnes nulles (`ReluLLaMA`, `ProSparse`), la substitution directe de la fonction requiert un pré-entraînement continu sur des centaines de milliards de tokens ; c'est pourquoi, lors d'un transfert post-entraînement, on privilégie le centrage statistique du mode des activations `SCAP` (atteignant 48.5% de parcimonie FFN sur `Mistral-7B` pour un écart de précision de -1.5% sans entraînement), la sélection de canaux par proxy quantifié en deux étapes `Prox` (`arXiv:2607.27591`) ou l'encapsulation des experts hétérogènes dans des adaptateurs de projection de bas rang (`HMMoE`, `CoMoL`). Au sein même des couches MoE, la modulation adaptative de la pente de la porte par la confiance du routeur ($\kappa\text{-SwiGLU}$, `arXiv:2606.00761`) améliore en outre la qualité du pré-entraînement de +0.6...+1.0 point.

Une limite critique d'applicabilité de toutes les méthodes de transfert hétérogène a été tracée par l'audit en théorie de l'information de la **transférabilité conditionnelle au porteur des paramètres (`Carrier-Conditional Portability`)**, mené par Niu et al. (`arXiv:2612.06865`, décembre 2026) sur six itinéraires de transfert en décomposant l'information disponible en niveaux `P0` (paramètres statiques du donneur uniquement), `P1` (+ activations appariées), `P2` (+ comportement de l'enseignant) et `P3` (+ exemples cibles). Les auteurs ont montré qu'un gain positif du pipeline complet ($\Delta_{\text{route}}^r > 0$) ne confirme pas en soi un transfert de connaissances issu des paramètres du donneur ($\Delta_{\text{src}}^r > 0$) : dans l'audit de quatre tâches `Qwen → Llama` (`HeteroFusion`), l'itinéraire complet a amélioré la référence de **+12.86 macro-F1**, mais le remplacement du bon donneur par un adaptateur valide de la même famille et du même rang entraîné sur une *autre tâche* n'a produit qu'une différence de **+0.19 macro-F1** (IC à 95% de -1.67 à +2.05), et dans le transfert statique `P0` (`TransFusion` sur 1873 images `DTD` purgées de toute fuite), l'écart entre le bon donneur `DTD` et le donneur étranger `EuroSAT` s'est établi à **-0.05%** (IC à 95% de -0.96 à +0.85). Une dépendance statistiquement significative vis-à-vis de la source correcte n'apparaît qu'en présence d'activations appariées (`P1`) ou de sorties de l'enseignant (`P2`), et si sur $n$ paires d'exemples de calibration seules $m$ sont véritablement appariées, l'opération de centrage atténue l'espérance mathématique de la covariance croisée d'un facteur $\alpha = \frac{m - 1}{n - 1}$ (et non $m/n$), ne permettant de retrouver les sous-espaces dominants que lorsque l'écart singulier atténué dépasse l'erreur d'estimation. Ainsi, le standard obligatoire de validation de tout transfert d'experts inter-architectures est le test de contrôle par substitution d'un donneur d'une tâche étrangère (*matched wrong-task donor swap*) à itinéraire fixé.
## Chapitre 4. Synchronisation des poids et des fréquences d'activation des experts

### 4.1. Symétries de permutation de SwiGLU, transport optimal de Sinkhorn et suppression des conflits paramétriques

Lors de la fusion d'experts au sein d'une couche MoE ou de l'intégration d'un expert transféré avec un module résident, le moyennage linéaire direct des matrices $\bar{\theta} = \sum_i \omega_i \theta_i$ se heurte à une barrière énergétique du paysage de perte, provoquée par la **symétrie de permutation des neurones intermédiaires** : une permutation des canaux cachés de dimension $d_{\text{ff}}$ engendre un réseau fonctionnellement identique en un autre point de l'espace des poids. Pour contrôler le rapprochement ou l'effondrement des représentations des experts durant l'entraînement et la compression, on utilise l'alignement de noyaux centré (`Centered Kernel Alignment`, `CKA`) : $\operatorname{CKA}(K, L) = \frac{\operatorname{tr}(K H L H)}{\sqrt{\operatorname{tr}(K H K H)\operatorname{tr}(L H L H)}}$ avec la matrice de centrage $H_n = I_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$ (dans `SimSMoE`, la minimisation de la similarité CKA entre experts à l'aide d'une tête de projection de dimension $\sim N$ prévient l'effondrement des représentations pendant la phase d'entraînement).

Dans un expert SwiGLU à trois matrices, la multiplication élément par élément $\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)$ impose une contrainte structurelle stricte sur le groupe des symétries : la transformation par une matrice de permutation $P \in \Pi_{d_{\text{ff}}}$ ($P^\top P = P P^\top = I_{d_{\text{ff}}}$) laisse la sortie de l'expert inchangée pour tout $x \in \mathbb{R}^d$ si et seulement si les lignes des matrices $W_{\text{gate}}$ et $W_{\text{up}}$ sont permutées par **une seule et même matrice $P$**, et les colonnes de la matrice $W_{\text{down}}$ par sa matrice transposée $P^\top$ :

$\widetilde{W}_{\text{gate}}^{(B)} = P W_{\text{gate}}^{(B)}, \qquad \widetilde{W}_{\text{up}}^{(B)} = P W_{\text{up}}^{(B)}, \qquad \widetilde{W}_{\text{down}}^{(B)} = W_{\text{down}}^{(B)} P^\top \implies E_{\widetilde{B}}(x) \equiv E_B(x)$ La synchronisation des neurones de l'expert $B$ par rapport au centroïde dominant $A$ (le mécanisme `Git Re-Basin`, adapté au MoE dans `MC-SMoE`, `HC-SMoE` et étendu dans `REAM`, prépublication `arXiv:2604.04356`) se ramène à un problème d'affectation linéaire (LAP) maximisant la trace de la somme des produits scalaires des poids et des activations via l'algorithme hongrois :

$P^\star = \arg\max_{P \in \Pi_{d_{\text{ff}}}} \operatorname{tr}\!\Big( P^\top \big[ W_{\text{gate}}^{(A)} W_{\text{gate}}^{(B)\top} + W_{\text{up}}^{(A)} W_{\text{up}}^{(B)\top} + W_{\text{down}}^{(A)\top} W_{\text{down}}^{(B)} + \lambda_{\text{act}} C_{\text{act}}(A, B) \big] \Big)$ Dans l'algorithme `REAM`, le regroupement des experts avant l'alignement s'appuie sur la somme de la similarité des profils de logits du routeur et de la similarité des sorties pondérées des experts $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$, tandis que la combinaison des matrices de coût d'activation ($C_{\text{act}}$) et de poids ($C_{\text{weight}}$) lors de la recherche de permutation régularise l'appariement des canaux rarement activés. Lorsque la correspondance bijective des canaux est rompue par la dérive des caractéristiques, la permutation stricte est relaxée en un plan souple de **transport optimal de Sinkhorn–Knopp** (`Sinkhorn Re-Basin`, `OTFusion`, `Transformer Fusion with OT`) : la normalisation itérative des lignes et des colonnes du noyau de Gibbs $\exp(-C / \lambda_{\text{sinkhorn}})$ construit une carte de transport doublement stochastique $T$, qui converge vers une permutation exacte lorsque $\lambda_{\text{sinkhorn}} \to 0$. Lors de la fusion de blocs Transformer complets, les cartes de transport sont harmonisées sur les connexions résiduelles par une combinaison linéaire $T_{\text{out}}^{(l)} = (1 - \operatorname{diag}(\gamma^{(l)})) T_{\text{incoming}} + T_{\text{residual}}^{(l)} \operatorname{diag}(\gamma^{(l)})$, où les poids des branches $\gamma_i^{(l)}$ sont estimés à partir des normes $L_1$ des activations du modèle d'ancrage.

Même après l'alignement par permutation, le moyennage direct des poids souffre de conflits de paramètres aux directions opposées, pour l'élimination desquels quatre méthodes spécialisées ont été développées en 2025–2026. Premièrement, l'algorithme `PuzzleMoE` (`arXiv:2511.04805`) modélise les poids des experts par des distributions gaussiennes centrées $w_i \sim \mathcal{N}(0, \sigma_i^2)$ (où la probabilité de proximité relative d'une paire d'éléments s'exprime analytiquement par $\frac{2}{\pi}\arctan(\frac{1+\tau_{\text{sim}}}{1-\tau_{\text{sim}}}) - \frac{2}{\pi}\arctan(\frac{1-\tau_{\text{sim}}}{1+\tau_{\text{sim}}})$) et forme un masque de fusion élément par élément selon la proximité des signes/amplitudes et l'importance des activations : à 50% de parcimonie, cela maintient la précision moyenne de `Mixtral-8x7B` à **72.6%** contre **63.8%** pour `HC-SMoE`, et sur `DeepSeek-MoE-16B`, cela préserve une perplexité `WikiText` de **6.88** contre **89.94** pour `HC-SMoE` et **13.71** pour la fusion de sous-espaces `Sub-MoE`. Deuxièmement, la fusion guidée par la courbure `CAMEx` (`arXiv:2502.18821`) et la méthode de solution de négociation de Nash `NAMEx` (ICLR 2026) alignent les mises à jour des experts sur la géométrie du gradient naturel et résolvent les conflits de domaines comme un jeu coopératif de négociation doté d'un momentum inter-couches complexe. Troisièmement, durant la phase d'entraînement, une moyenne mobile exponentielle `EMA`, appliquée exclusivement aux Top-$k$ experts actuellement actifs (`PPEM`/`KDEM`, NeurIPS 2025), rapproche par avance les sous-réseaux qui collaborent dans l'espace des paramètres sans perdre la diversité de l'ensemble du pool. Quatrièmement, la **fusion séquentielle couche par couche (`Sequential Merging` dans `REAM`)** recalcule les passes avant des activations du modèle après la compression de chaque couche $\ell$ successive, éliminant l'effet d'obsolescence des statistiques pour la couche $\ell + 1$ : la désactivation de ce recalcul sur `Qwen3-Coder-Next` fait chuter le score génératif moyen d'emblée de 72.9 à 69.0 (-3.9 p.p.).

### 4.2. Synchronisation des fréquences d'activation et règle d'échelle apprise (Trained Scale Rule)

L'harmonisation des matrices de poids doit être complétée par la synchronisation des **fréquences d'activation et de l'échelle d'amplitude des portes**, dont la rupture entraîne une dégradation même pour des sous-réseaux alignés sans erreur. Lors de la fusion paramétrique d'un cluster $G_j$, les poids des experts sont agrégés proportionnellement à leurs fréquences empiriques d'activation $f_i$ sur le jeu de calibration ($\hat{\theta}_j = \sum_{i \in G_j} f_i \tilde{\theta}_i / \sum_{i \in G_j} f_i$ dans `M-SMoE` et `PRIME`) ou selon une similarité exponentielle avec le centroïde (`C-Prune`). Dans l'optimisation en nombres entiers de `PRIME`, la pondération de la matrice des distances par les fréquences $f_i$ joue le rôle de stabilisateur structurel : les experts à haute fréquence reçoivent une pénalité de déplacement élevée et sont automatiquement désignés comme centroïdes d'ancrage, tandis que le remplacement de $f_i$ par des poids unitaires lors d'une compression à K = 96 fait chuter la précision en MCQA de 70.46% à 66.77% et en génération de code de 82.49% à 79.98%.

Le mécanisme central de synchronisation des amplitudes entre la branche d'experts et la connexion résiduelle $o = h + \sum_{i \in S} g_i y_i$ est la **règle d'échelle apprise (`Trained Scale Rule`)**, démontrée indépendamment dans deux travaux de novembre 2026 (`arXiv:2611.05804` et `arXiv:2610.41366`). L'échelle optimale des portes des experts survivants $j \in S$ après la suppression du sous-ensemble $D_{\text{off}}$ doit correspondre exactement à la règle de normalisation en vigueur lors du pré-entraînement du modèle. Dans les modèles *non normalisés* (`OLMoE`, `DeepSeek-V2-Lite`), entraînés avec des probabilités brutes $g_i = p_i$ et une somme de branche $m_T = \sum_{i \in T} p_i < 1$, il est nécessaire de conserver l'échelle non normalisée `Keep` ($g_j^{\text{keep}} = p_j$) : toute tentative de renormaliser à l'unité les poids des experts survivants (`Renorm`, $g_j \leftarrow \frac{g_j}{m_T - m_D}$ ou $\frac{p_j}{1 - P_{\text{pruned}}}$) multiplie la branche d'experts par un facteur de gain artificiel $A_\gamma > 1$, détruisant l'équilibre avec le vecteur $h$. Sur `DeepSeek-V2-Lite`, avec 50% de désactivation, la conservation de l'échelle (gel de $\beta$) donne une perplexité de **17.21**, tandis que la renormalisation ($\gamma$) provoque une explosion de la perplexité jusqu'à **258 621.64** ; lors du reroutage, `Keep` devance `Renorm` de **+4.67 p.p.** à 50% et de **+8.47 p.p.** à 75% d'élagage (et sur `OLMoE`, en réduisant la largeur active du k = 8 entraîné à k = 2, le maintien de la règle d'entraînement donne une PPL de 55.66 et un MMLU de 36.3% contre une PPL de **105 420** et un MMLU de 25.7% avec renormalisation). Symétriquement, dans les modèles *normalisés* (`Qwen3`, `Granite`, `Moonlight` sigmoïde avec $c = 2.446$), entraînés avec une somme fixe des poids de l'ensemble actif, le refus de renormaliser sur le nouvel ensemble survivant $S$ ($g_j^{\text{renorm}} = c \frac{p_j}{\sum_{e \in S} p_e}$) affaiblit artificiellement la branche FFN et réduit la précision de 1.60–2.08 p.p.. En revanche, lors de la réduction dynamique du nombre de FFN calculés du $k$ entraîné vers $k_1 < k$ dans les modèles normalisés à granularité fine (`arXiv:2609.04575`), l'échelle apprise exacte est préservée en divisant les probabilités des $k_1$ experts calculés par la somme des top-$k_2$ ($k_2 = k$) probabilités du routeur, disponibles sans exécuter les FFN écartés.

Deux boucles supplémentaires de synchronisation des fréquences opèrent dans les systèmes hétérogènes en largeur et distribués sur plusieurs appareils. Dans l'architecture hétérogène `HMoE` (`arXiv:2408.10681`), où les experts d'une même couche ont des dimensions cachées $h_{\text{ffn},i}$ différentes, la perte d'équilibrage standard n'empêche pas le glissement des fréquences vers les grands experts dotés d'une plus grande capacité. L'ajout d'une pénalité sur la taille des paramètres (`Parameter Penalty Loss`), pondérant la fréquence d'activation de l'expert par sa dimension moyenne $M_i$, synchronise la fréquence d'appel avec le coût de calcul : les petits experts (largeur 2304) prennent en charge les mots fonctionnels à haute fréquence, les moyens (3328–3840) le vocabulaire de domaine, et les grands (5376) les morphèmes complexes et les tâches difficiles (augmentant la part des paramètres actifs de 20.23% sur `ARC-Easy` à 21.09% sur `ARC-Challenge`). Au niveau système de l'inférence sous contrainte de mémoire, les travaux `MatMoE` (`arXiv:2611.01704`), `Fate` (`arXiv:2502.12224`) et `MoE-SpAc` (`arXiv:2603.09983`) prennent en compte la non-stationnarité temporelle des fréquences des experts : la commutation imbriquée de la précision binaire de quantification dans `MatMoE` apporte +4.0...18.3% de précision par rapport à une allocation statique hors ligne du nombre de bits, la prélecture inter-couches de `Fate` prédit les experts requis avec une précision de 97.15% (taux de succès du cache de 99.08%, accélération jusqu'à 4.1×), le détecteur spéculatif de décalage de fréquences $\Delta_{i,t} = f_{i,t} - f_{i,t-1}$ dans `MoE-SpAc` accélère l'inférence d'un facteur 4.04 en moyenne, et lors de l'inférence distribuée sans fil « un expert par appareil » (`AirMoE`, `arXiv:2608.22932`), la synchronisation hors ligne des moyennes et variances par couche des sorties d'experts ($\mathbb{E}[s_m] = 0$, variance unitaire) permet d'additionner les signaux des experts directement par voie hertzienne grâce à la synchronisation au niveau des symboles `timing advance`.
## Chapitre 5. Réglage, chirurgie et calibration des routeurs

### 5.1. Initialisation sémantique sans entraînement et chirurgie algébrique des routeurs

Lors de l'assemblage d'un nouveau modèle MoE à partir de points de contrôle denses ou de la modification de la composition des experts, le réglage de la matrice du routeur $W_r \in \mathbb{R}^{N \times d}$ détermine si les jetons seront acheminés vers les sous-réseaux spécialisés correspondants. Selon la documentation de `MergeKit` et l'analyse de l'implémentation `mergekit/moe/router.py` (`get_gate_params`), trois modes d'initialisation des portes sont utilisés lors de l'assemblage sans entraînement `FrankenMoE` :

- **Initialisation sémantique couche par couche à partir des états cachés (`gate_mode: "hidden"`, mode par défaut)** : les requêtes de démonstration positives (`positive_prompts`) et négatives optionnelles (`negative_prompts`) de chaque expert, préfixées par `bos_token`, sont passées dans le modèle de base (les drapeaux `--load-in-8bit` et `--load-in-4bit` sont pris en charge), les représentations par couche sont extraites de `output.hidden_states[:-1]` et moyennées sur la longueur de la séquence (`hidden_avg`). Pour accentuer la sélectivité, le vecteur des prompts négatifs est soustrait couche par couche de celui des prompts positifs, puis le centroïde est normalisé selon la norme $L_2$ : $w_{r,l,i} = (\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}) / \|\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}\|_2$, et la procédure `warn_degenerate_gates` vérifie le nombre de conditionnement de la matrice de chaque couche via `torch.linalg.cond`, émettant un avertissement de dégénérescence du routage si la valeur dépasse **5**.
- **Initialisation par plongements (`gate_mode: "cheap_embed"`)** : calcule la moyenne et normalise selon $L_2$ uniquement les vecteurs de la couche d'entrée des plongements de jetons, en répliquant une matrice de routeur identique sur toutes les couches du transformeur ; ne nécessite ni passe avant du modèle ni GPU, mais reste inférieure à `"hidden"` en raison de la rotation de la base des représentations avec la profondeur.
- **Initialisation stochastique (`gate_mode: "random"`)** : remplit $W_r$ avec du bruit gaussien `torch.randn` (ou uniformément sur $[-\sqrt{1/d}, +\sqrt{1/d}]$) en vue d'un apprentissage par gradient ultérieur lors de l'upcycling épars.

Lors de la **chirurgie d'un routeur entraîné** après compression du pool de $N$ à $K$ experts, les opérations sur les lignes de $W_r$ diffèrent selon qu'il s'agit d'une suppression ou d'une fusion. En élagage pur, les lignes des experts supprimés $i \in P$ sont retranchées de la matrice $W_r$ (en respectant la règle d'échelle décrite au chapitre 4.2). Toutefois, lors de la fusion des grappes $G_1, \dots, G_K$, la masse de probabilité de l'expert fusionné $j$ doit égaler la somme des probabilités de tous les experts qui le composent, $q_j(h) = \sum_{i \in G_j} p_i^{\text{surv}}(h)$, ce qui correspond dans l'espace des logits à la fonction non linéaire $\tilde{l}_j(h) = \log \sum_{i \in G_j} \exp(w_i^\top h)$ et ne peut être reproduit par une simple moyenne des lignes du routeur. Dans l'algorithme `PRIME`, la matrice linéaire compressée du routeur $W'_r \in \mathbb{R}^{K \times d}$ est reconstruite hors ligne sous forme analytique par régression ridge sur les états cachés de calibration $H \in \mathbb{R}^{T \times d}$ et les logits cibles par groupe $\tilde{Z} \in \mathbb{R}^{T \times K}$ sans rétropropagation, tout en conservant le format standard des matrices de routeur dans les points de contrôle Hugging Face :

$W'_r = \arg\min_{W \in \mathbb{R}^{K \times d}} \|H W^\top - \tilde{Z}\|_F^2 + \lambda_r \|W\|_F^2 = \tilde{Z}^\top H \left(H^\top H + \lambda_r I_d\right)^{-1}$

Un problème similaire de non-linéarité survient lors de la fusion de plusieurs modèles MoE affinés (`Weight Averaging`, `TIES`, `DARE`, `WUDI`, `Fisher`, `RegMean`), où l'interpolation linéaire des matrices de routeurs $W_1, \dots, W_D$ détruit la logique de sélection des experts (*routing breakdown*). La méthode de **calibration hessienne du routeur (`HARC`, prépublication `arXiv:2606.03391`)** minimise la somme des divergences KL attendues $\sum_{i=1}^D \mathbb{E}_{x \sim \mathcal{D}_i}[\operatorname{KL}(r_i(x) \parallel r_m(x; W_m))]$, en l'approximant par une forme quadratique de Taylor avec la matrice d'information de Fisher empirique $\Sigma_i = \mathbb{E}_{x \sim \mathcal{D}_i}[H_i \otimes (x x^\top)]$ et une régularisation diagonale du déficit de rang $\Sigma_{\text{reg},i} = \alpha \Sigma_i + (1 - \alpha)\operatorname{diag}(\Sigma_i)$. En exploitant l'identité du produit de Kronecker $(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(B X A^\top)$, `HARC` résout le système linéaire $\left(\sum_{i=1}^D \Sigma_{\text{reg},i}\right) w_m = \sum_{i=1}^D \Sigma_{\text{reg},i} w_i$ par la méthode du gradient conjugué (CG) sans matérialiser de matrice de taille $Kd \times Kd$, réduisant la complexité mémoire de $\mathcal{O}(K^2 d^2)$ à une complexité linéaire $\mathcal{O}(Kd)$ et améliorant de manière constante la précision des six méthodes de fusion sur les modèles mathématiques et de code `OLMoE`.

### 5.2. Équilibrage dynamique sans perte auxiliaire : régulateurs PID, micro-biais et trajectoires RL

Lors de l'entraînement, de l'upcycling et du réglage fin d'architectures MoE, la perte auxiliaire classique d'équilibrage $\mathcal{L}_{\text{bal}} = \alpha N_r \sum_{i=1}^{N_r} f_i P_i$ (complétée par le stabilisateur d'amplitude des logits `router z-loss` de poids $3.5 \times 10^{-6}$) engendre un conflit de gradients irréductible avec la tâche linguistique principale. La stratégie d'**équilibrage de charge sans perte auxiliaire (`Auxiliary-Loss-Free Load Balancing`, ALF-LB)**, introduite par Wang et al. (`arXiv:2408.15664`) et devenue la norme dans `DeepSeek-V3/V4`, `GLM-5`, `MiniMax-M2`, `Kimi K`, `Ling` et `Trinity`, extrait le contrôle des fréquences hors du graphe de gradient vers un vecteur tampon non entraînable de biais `e_score_correction_bias` $\mathbf{b} \in \mathbb{R}^{N_r}$, ajouté aux scores d'affinité uniquement à l'intérieur de l'opérateur $\operatorname{TopK}(s_i + b_i)$.

Du point de vue de la théorie de l'automatique, la règle de signe de base de `DeepSeek-V3` ($\mathbf{b}^{(t+1)} = \mathbf{b}^{(t)} + \eta \operatorname{sign}(\mathbf{e}^{(t)})$, $\eta = 0.001$, où l'erreur de charge normalisée est $e_i^{(t)} = \frac{\bar{n}^{(t)} - n_i^{(t)}}{\bar{n}^{(t)}}$) constitue un régulateur intégral pur à pas fixe : il ne distingue pas l'amplitude de l'erreur, réagit lentement aux pics initiaux et tend à surosciller au voisinage de l'équilibre. Sur un modèle de 18.9B paramètres comptant 768 experts (120 milliards de jetons) avec une parcimonie Top-3 sur 768, la surcharge maximale `MaxVio` de la méthode par signe atteint **211.19** (avec Top-5 — 115.82, avec Top-10 — 69.07). L'approche PID unifiée **`ID Balancing`** (`arXiv:2609.39137`, octobre 2026) remplace le pas par signe par un terme intégral proportionnel à l'amplitude $K_i e_i^{(t)}$ et ajoute un terme différentiel conditionnel d'aggravation $K_d g_i^{(t)} \Delta e_i^{(t)}$ (activé uniquement lorsque le déséquilibre croît, $e_i^{(t-1)} \Delta e_i^{(t)} > 0$) avec centrage du biais moyen sur zéro :

$\Delta e_i^{(t)} = e_i^{(t)} - e_i^{(t-1)}, \quad g_i^{(t)} = \mathbb{1}\!\left[e_i^{(t-1)} \Delta e_i^{(t)} > 0\right], \quad \tilde{b}_i^{(t+1)} = b_i^{(t)} + K_i e_i^{(t)} + K_d g_i^{(t)} \Delta e_i^{(t)}, \quad b_i^{(t+1)} = \tilde{b}_i^{(t+1)} - \frac{1}{N_r}\sum_{j=1}^{N_r} \tilde{b}_j^{(t+1)}$

`ID Balancing` réduit le pic `MaxVio` en Top-3/768 de plus d'un facteur 13 — de 211.19 à **15.33** (soit deux fois moins que le régulateur quantile à 31.11) — et, lors du passage à l'échelle du modèle de 18.9B à **69.9B** paramètres, maintient `MaxVio` quasiment plat (**8.36 → 7.79** contre un saut jusqu'à 75.04 pour les schémas de référence). Lors du pré-entraînement à l'échelle 120B (460 experts, `arXiv:2606.07404`), la stabilité est encore renforcée par un contrôleur à trois zones avec amplification quadratique hors de la bande de charge cible (`MOE_EXPERT_CAP_HI` = 0.003–0.005) et un pas d'apprentissage du routeur ralenti de 10 à 100 fois par rapport aux experts (`0.01` en pré-entraînement et `0.1` en SFT).

Le second problème dynamique d'ALF-LB est localisé dans les **couches peu profondes du transformeur** (`Findings of EMNLP 2026`) : en raison de la forte homogénéité des représentations d'entrée, les écarts entre les logits du routeur dans les premières couches sont étroits, de sorte que l'application du biais $b^t$, calculé d'après les statistiques du pas précédent $t - 1$, aux poids déjà mis à jour $W_t$ engendre un retard et provoque près de **60% de divergence des routes** par rapport au biais anticipatif $b^{t+1}$. L'algorithme à double biais **`DLB` (Dual-Bias Load Balancing)** décompose le biais effectif en $b_{\text{eff}}^{t,m} = b_g^t + \Delta b_m^t$, en mettant à jour le biais global $b_g^t$ une fois par pas de gradient et le micro-résidu $\Delta b_m^t$ en ligne après chaque micro-lot $m$ à poids fixes $W_t$ sans passes supplémentaires du modèle. Lors des phases de réglage fin d'un modèle prêt à l'emploi, des mécanismes spécialisés de verrouillage des routes sont employés : en SFT, un ancrage souple des logits du routeur sur le modèle de base (`RPB`, `arXiv:2609.08115`, désactivé lors de l'évaluation) empêche la dégradation de la spécialisation et fait passer la précision sur `math20k` de 20.61% (avec réactivation du LBL) à **28.27%** et sur `coding20k` de 33.95% à **39.59%** ; en apprentissage par renforcement (RL), les algorithmes de rejeu de routes `R3` (utilisé dans `GigaChat 4`) et `PR2` (`arXiv:2606.03391` / registre MoE RL) enregistrent les experts sélectionnés lors de la génération et imposent leur répétition lors du pas de mise à jour de la politique, éliminant ainsi la désynchronisation numérique entre les moteurs d'échantillonnage et d'entraînement.

### 5.3. Calibration post-compression du routeur et répartition système du parallélisme

Dans la littérature de 2026, la question de savoir s'il suffit, après suppression ou fusion d'experts, de ne calibrer que les paramètres du routeur a été vivement débattue. D'une part, Hyun et Do (`arXiv:2603.02217`) ont montré que le chevauchement des Top-8 experts avant et après compression diminue de façon monotone avec la profondeur du réseau, et ont proposé une distillation légère `Router KD` à experts gelés, en soulignant son utilité accrue sur les modèles à grain fin (`Qwen3-30B-A3B-Instruct`) par rapport aux modèles à gros grain (`Mixtral-8x7B-Instruct`). D'autre part, une décomposition rigoureuse du résidu de sortie et une étude d'envergure normalisée en ressources sur 28 bancs d'essai et 12 configurations de compression (EMNLP 2026) ont expliqué la limite fondamentale du seul réglage du routeur. Si $S$ et $S'$ désignent les ensembles Top-$k$ actifs des couches originale et compressée, $T = S \cap S'$ leur intersection, $D = S \setminus S'$ les experts perdus et $R = S' \setminus S$ les experts de remplacement, alors l'erreur de la couche se décompose en deux termes :

$y_{\text{orig}}(x) - y_{\text{pruned}}^{\text{common}}(x) = \underbrace{\sum_{i \in T} \left(\tilde{g}_i^{o,S}(x) - \tilde{g}_i^{p,S'}(x)\right) E_i(x)}_{e_{\text{route}}^p \;\text{(décalage des poids de mélange)}} + \underbrace{\sum_{i \in D} \tilde{g}_i^{o,S}(x) E_i(x) - \sum_{j \in R} \tilde{g}_j^{p,S'}(x) E_j(x)}_{e_{\text{path}}^p \;\text{(distorsion du chemin d'experts)}}$

L'entraînement du seul routeur (`Router-Only FT`, `Router-Only KD`, `DRLM`) réduit $e_{\text{route}}^p$ et déplace les frontières de sélection, mais à matrices d'experts gelées, il est incapable de compenser $e_{\text{path}}^p$, si bien que sur un budget de 1024 exemples `C4`, il n'apporte que **+0.13 p.p.** (`Router-Only FT`), **+0.08 p.p.** (`Router-Only KD`) et **-0.08 p.p.** (`DRLM`). À budget identique, le réglage fin linguistique standard de tous les paramètres survivants sans enseignant (`Full FT`) restitue **+2.78 p.p.** en 0.213 heure-GPU effective et 93.7 Gio·h de mémoire (et sur 3000 exemples `C4` en 1 époque — **+3.49 p.p.**, comblant **37.3%** des pertes dues à la compression, dont **+9.2 p.p.** sur les chaînes de raisonnement CoT et **+4.6 p.p.** sur le MCQA), surpassant la distillation en ligne avec enseignant `Full KD` (+1.77 p.p. pour 177.2 Gio·h) et conservant le classement des stratégies lors du changement de domaine de calibration vers `OpenR1-Math` (corrélation de Spearman de 0.973).

Dans les systèmes de production pour l'entraînement et le service (`NVIDIA Megatron-Core v0.15`, `DeepSpeed-MoE`, `vLLM`), le fonctionnement du routeur s'intègre à quatre mécanismes système. Premièrement, lors de l'utilisation d'un facteur de capacité strict par expert $\text{capacity} = \frac{\text{num\_tokens\_per\_rank} \times \text{topk} \times \text{capacity\_factor}}{\text{num\_experts}}$, l'abandon des jetons excédentaires s'effectue avant l'échange interprocesseurs selon la politique de probabilités minimales `--moe-token-drop-policy probs` ; toutefois, pour les architectures modernes à grain fin, la norme est devenue la **répartition sans perte (dropless MoE)** via les dorsaux `DeepEP` (communication internœuds avec déduplication des jetons) et `HybridEP` (au sein d'un domaine Multi-Node NVLink), avec fusion des permutations `--moe-permute-fusion` et recouvrement des calculs de l'expert partagé avec la communication `All-to-All` (`--moe-shared-expert-overlap`). Deuxièmement, la technologie de **repliement du parallélisme (`MoE Parallel Folding`)** découple les groupes parallèles d'attention des groupes MoE : un parallélisme tensoriel (TP) et contextuel (CP) élevé est appliqué à l'attention à long contexte, tandis que les experts à grain fin (largeur 640–768, où le surcoût du TP est désavantageux) s'exécutent avec `TP = 1` dans le noyau groupé `TEGroupedMLP` en pur parallélisme d'experts (EP), repliant les groupes `CP` et `EP` au sein d'un même domaine NVLink et réduisant le nombre minimal de GPU pour la configuration `(CP=8, EP=8)` de 64 à 8 accélérateurs. Lors de l'inférence sous `vLLM` (v0.28.0), la réduction physique des experts de `Qwen3-30B-A3B` de 128 à 96 sur un seul accélérateur A800-80GB libère 13.50 Gio de mémoire de poids (de 56.93 à 43.43 Gio), que le gestionnaire PagedAttention réalloue automatiquement au cache KV (l'étendant de 121 968 à 268 400 jetons, soit 2.20×) et accélérant la génération de bout en bout d'un facteur **1.74**.

## Annexe A. Diagrammes architecturalo-analytiques et matrices d'aide à la décision

Ci-dessous figure le diagramme multidomaine des profils de précision lors de l'élagage du modèle sur-dispersé `gpt-oss-20B` (illustrant la divergence entre la perplexité et la préservation des compétences pointues), ainsi que la matrice d'ingénierie récapitulative pour le choix des mécanismes selon les contraintes cibles.

La matrice récapitulative de décisions d'ingénierie ci-dessous met en correspondance les scénarios pratiques de transformation MoE avec les mécanismes optimaux de sélection, de synchronisation et de réglage des routeurs.

| Scénario d'ingénierie et contraintes | Mécanisme optimal de sélection / transfert | Protocole de synchronisation des poids et des fréquences | Réglage / chirurgie du routeur | Effet attendu et risque clé |
| --- | --- | --- | --- | --- |
| **Compression mémoire universelle de 25–50% sans réglage fin** (MoE à grain fin, trafic mixte) | Élagage `MAN`/`MSAN` (agnostique à la tâche) + budget d'entropie couche par couche `SPARE` ou ILP `PRIME` | Respect de la `Trained Scale Rule` (`Keep` pour les modèles `Raw`, `Renorm` pour les normalisés) ; ancrage fréquentiel des centroïdes $f_i$ | Suppression des lignes du routeur pour les emplacements retirés ; pour les grappes fusionnées — reconstruction ridge `LogSumExp` (`PRIME`) | -23.7% de VRAM pour les poids, 2.20× cache KV, 1.74× de débit sous vLLM ; risque : la violation de la règle d'échelle dégrade la PPL de plus d'un facteur 10 000. |
| **Compression extrême de 60–75%** (code, mathématiques, raisonnement CoT) | Relaxation continue `OptEP` + mise à jour des poids couche par couche `EWU` ou `DPMA` | Recalcul séquentiel des activations couche par couche (`Sequential`) ; à 75% en 2/4 bits — rétablissement de 2 experts/couche + adaptateur de rang 8 | Gel du routeur sous `EWU` ou `Full FT` sur 1024–3000 exemples (`C4`) en préservant l'échelle de porte | Maintien de 90.2–97.0% de précision sur `MATH-500` ; risque : sans adaptateur à 75% d'élagage, des boucles CoT textuelles apparaissent. |
| **Élagage d'un modèle sur-dispersé** (entraîné avec $\lambda_{\text{aux}} \ge 0.1$ élevé, entropie >80%) | Réallocation minimax par domaine des scores `MESA` sur calibration multidomaine | Abandon du pilotage par la perplexité `WikiText-2` (la PPL n'est pas corrélée à la précision) ; préservation de la normalisation apprise | Suppression statique des lignes élaguées du routeur sans réglage fin par gradient | Protection de tous les domaines (`GPQA` 65.48%, `GSM8K` 92.87%) ; risque : les métriques globales font chuter les sciences d'environ 18 p.p.. |
| **Assemblage d'un MoE unifié à partir de plusieurs modèles denses spécialisés de même largeur** | `MixtureKit BTX` (donneurs proches issus d'une même base) ou `BTS` (donneurs distants gelés) | Fusion des couches d'attention et des plongements via `DARE` ou `TIES` au lieu d'une moyenne simple (+6.9–9.7% de précision) | Sans entraînement : `mergekit-moe` `hidden` (différence $L_2$ des prompts, contrôle $\operatorname{cond}(W_r) \le 5$) ; lors de la fusion de MoE — `HARC` CG | Consolidation des compétences sans pré-entraînement complet ; risque : des prompts colinéaires ($\operatorname{cond} > 5$) mènent à une dégénérescence de la porte. |
| **Conversion MoE → Modèle dense** (pour edge/NPU sans routage dynamique) | Sélection pure des top-$k$ experts selon `DO-ACP` ($\log\det$ de la matrice de Gram) sans moyennage des poids | Concaténation en $d_{\text{dense}} = k \cdot d_{\text{expert}}$ + mise à l'échelle des matrices $W_{\text{down}}$ selon l'échelle de porte moyenne de l'enseignant | Suppression complète du routeur ; distillation KL directe depuis l'enseignant MoE sur ~4 milliards de jetons | +6.3 p.p. de précision et entraînement 1.6× plus rapide que l'élagage dense `Minitron`. |
| **Transfert inter-architectures d'expert / vecteur de tâche** ($d_A \neq d_B$, $L_A \neq L_B$, activations différentes) | Transport semi-orthogonal de Procuste `THESEUS` (pour $\tau_A$) ou `BDC-Merge` / OT à deux niveaux | SVD mince de la covariance croisée d'activations appariées (`P1`/`P2`, préservation de la norme pour $d_A \le d_B$) ; mise à l'échelle $\kappa \approx 1.702$ pour GELU↔SiLU | Audit de substitution par un donneur étranger (*wrong-task swap*) ; lors de la greffe dans un MoE — porte nulle `Gate-FP` + courte adaptation | Transfert correct entre largeurs et profondeurs ; risque : un transfert statique `P0` sans activations ne véhicule aucun signal du donneur. |
| **Pré-entraînement / Upcycling d'un grand pool** (128–768 experts, protection contre l'effondrement et les surcharges EP) | Segmentation de fragments + `Virtual Group Init` (pour Dense→MoE) ou `Expert Upcycling` par gradient | Scores d'affinité sigmoïdes + `router z-loss` ($3.5 \times 10^{-6}$) + `Parameter Penalty` pour des tailles d'experts hétérogènes | Tampon `e_score_correction_bias` : `ID Balancing` (PID avec porte d'aggravation) + micro-biais intrapalier `DLB` + `R3` en RL | Réduction du pic `MaxVio` de 211.19 à 15.33 sans interférence de gradient sur l'objectif linguistique principal. |
## Annexe B. Tableaux récapitulatifs des benchmarks vérifiés (2024–2026)

Tous les résultats numériques des tableaux ci-dessous sont présentés strictement selon les protocoles expérimentaux primaires des études correspondantes.

### B.1. Élagage agressif de modèles à grain fin (`OptEP + EWU` et `PRIME`)

Le premier tableau présente les résultats de compression de `Qwen3-30B-A3B` (128 experts par couche, Top-8 ; performances du modèle complet : `MATH-500` = **96.40 ± 0.12%**, `LiveCodeBench v4–v5` = **60.57 ± 0.45%**) sur trois graines de calibration (moyenne ± erreur standard).

| Méthode de compression | MATH-500 : s = 32 (75% supprimés) | MATH-500 : s = 48 (62.5% supprimés) | MATH-500 : s = 64 (50% supprimés) | LiveCodeBench : s = 48 (62.5% supprimés) | LiveCodeBench : s = 64 (50% supprimés) | LiveCodeBench : s = 96 (25% supprimés) |
| --- | --- | --- | --- | --- | --- | --- |
| **Random (Aléatoire)** | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| **Frequency (Par fréquence)** | 1.40 ± 0.12 | 19.27 ± 4.48 | 66.33 ± 7.80 | 0.00 ± 0.00 | 1.87 ± 0.43 | 61.44 ± 0.25 |
| **M-SMoE (Fusion avec alignement)** | 1.33 ± 0.29 | 1.00 ± 0.31 | 1.07 ± 0.41 | 0.00 ± 0.00 | 0.00 ± 0.00 | 59.83 ± 0.90 |
| **EASY-EP (Pondéré par démos)** | 31.73 ± 4.68 | 93.73 ± 0.13 | 94.60 ± 0.40 | 17.54 ± 1.92 | 54.73 ± 0.97 | 61.07 ± 0.69 |
| **REAP (Porte × Norme d'activation)** | 76.07 ± 3.21 | 91.93 ± 0.58 | 94.73 ± 0.24 | 38.43 ± 1.68 | 52.49 ± 0.76 | 59.83 ± 1.06 |
| **OptEP (uw, relaxation continue)** | 88.40 ± 0.50 | 93.40 ± 0.20 | 94.67 ± 0.29 | 50.50 ± 1.63 | 56.22 ± 0.82 | 60.57 ± 1.19 |
| **OptEP (w, pondéré par les rares)** | 83.47 ± 1.44 | 93.53 ± 0.55 | 95.47 ± 0.35 | 48.88 ± 0.37 | 54.60 ± 1.96 | **61.44 ± 1.43** |
| **OptEP (uw) + EWU (mise à jour des poids)** | **90.20 ± 0.53** | 93.27 ± 0.58 | 95.33 ± 0.41 | 52.11 ± 1.86 | **57.71 ± 0.25** | 60.70 ± 0.33 |
| **OptEP (w) + EWU (mise à jour des poids)** | 87.40 ± 2.10 | **94.40 ± 0.12** | **96.13 ± 0.07** | **53.48 ± 0.69** | 56.59 ± 1.32 | 61.19 ± 0.75 |

   Mise à l'échelle de l'élagage-fusion unifié `PRIME` sur le modèle `Qwen3.5-122B-A10B` (256 experts par couche ; temps total de compression sur NVIDIA A800 — 15.5 min : traçage des routes 295 s, collecte des sorties 303 s, matrice de distances 46 s, solveur ILP 288 s à 6.0 s/couche, fusion des poids 0.72 s ; pour `Qwen3-30B-A3B`, le temps total est de 3.5 min) :

| Experts conservés (K) | Méthode | BoolQ / MMLU / OBQA / RTE (%) | MC Avg (%) | LongBench (%) | HumanEval / MBPP (%) | Coding Avg (%) | GSM8K (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **256 (0% de compression)** | **Original** | 90.18 / 86.70 / 45.80 / 85.56 | **77.06** | **54.25** | 92.68 / 90.74 | **91.71** | **93.48** |
| **192 (25% de compression)** | HC-SMoE | 86.33 / 85.53 / 46.40 / 78.70 | 74.24 | **53.88** | 80.49 / 78.57 | 79.53 | **92.80** |
| **192 (25% de compression)** | REAP | 87.77 / 76.47 / 44.00 / 80.87 | 72.28 | 37.75 | 90.24 / 90.48 | 90.36 | 90.75 |
| **192 (25% de compression)** | **PRIME** | 88.78 / 84.50 / 46.40 / 84.84 | **76.13** | 53.38 | 92.07 / 89.42 | **90.75** | 92.34 |
| **160 (37.5% de compression)** | HC-SMoE | 74.25 / 75.89 / 43.80 / 71.48 | 66.36 | 46.50 | 39.63 / 71.43 | 55.53 | 88.93 |
| **160 (37.5% de compression)** | REAP | 82.91 / 66.49 / 40.00 / 79.06 | 67.12 | 35.38 | 85.37 / 82.28 | 83.83 | 88.40 |
| **160 (37.5% de compression)** | **PRIME** | 78.96 / 75.57 / 42.20 / 83.39 | **70.03** | **49.75** | 86.59 / 85.19 | **85.89** | **90.45** |
| **144 (43.75% de compression)** | HC-SMoE | 71.19 / 68.64 / 42.60 / 70.04 | 63.12 | 45.00 | 34.76 / 59.79 | 47.28 | **85.44** |
| **144 (43.75% de compression)** | REAP | 81.65 / 60.42 / 35.00 / 84.12 | 65.30 | 30.75 | 84.15 / 79.89 | 82.02 | 81.96 |
| **144 (43.75% de compression)** | **PRIME** | 69.79 / 71.85 / 41.00 / 85.56 | **67.05** | **46.63** | 82.93 / 83.07 | **83.00** | 85.06 |

   
### B.2. Fusion élément par élément (`PuzzleMoE`), delta-SVD (`D²-MoE`) et élagage surdispersé (`MESA`)

Comparaison des méthodes de compression sans entraînement sur le modèle à gros grain `Mixtral-8x7B-v0.1` et le modèle à grain fin `DeepSeek-MoE-16B`, ainsi que les métriques de consommation de VRAM et de vitesse de génération de la décomposition delta `$D^2$-MoE` (taille de lot 64) :

| Modèle et méthode | Parcimonie / Compression | WikiText-2 PPL (↓) | ARC-c (%) | ARC-e (%) | HellaSwag (%) | WinoGrande (%) | MMLU (%) | Moyenne / Vitesse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B: Vanilla** | 0% (47B) | 3.84 | 56.7 | 84.1 | 64.9 | 77.2 | 67.9 | **74.1%** |
| **Mixtral-8x7B: NAEE** | 25% / 50% | 5.01 / 6.49 | 52.0 / 48.1 | 82.0 / 78.5 | 61.9 / 57.8 | 75.1 / 73.0 | 58.1 / 47.3 | 70.6% / 66.4% |
| **Mixtral-8x7B: HC-SMoE** | 25% / 50% | 5.31 / 7.65 | 50.3 / 41.1 | 79.3 / 72.0 | 61.3 / 55.5 | 75.4 / 72.1 | 59.4 / 49.0 | 70.2% / 63.8% |
| **Mixtral-8x7B: Sub-MoE** | 25% / 50% | 5.16 / 6.97 | 49.0 / 45.0 | 80.0 / 75.0 | 62.0 / 57.0 | 75.0 / 72.0 | 59.0 / 48.0 | — |
| **Mixtral-8x7B: PuzzleMoE** | 25% / 50% | **4.10 / 4.36** | **55.3 / 53.8** | **83.2 / 82.4** | **64.2 / 63.3** | **75.5 / 75.8** | **66.8 / 65.7** | **73.2% / 72.6%** |
| **Mixtral-8x7B: D²-MoE** | 60% (18.68B, 34.8 Go) | 6.35 | — | — | — | — | — | **277.72 tok/s** (481 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 70% (14.01B, 26.1 Go) | 8.15 | — | — | — | — | — | **300.33 tok/s** (386 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 80% (9.33B, 17.3 Go) | 12.95 | — | — | — | — | — | **313.29 tok/s** (290 TFLOPs) |
| **DeepSeek-MoE-16B: Vanilla** | 0% (16B) | 6.51 | 44.6 | 75.9 | 58.1 | 70.1 | 37.8 | **62.6%** |
| **DeepSeek-MoE-16B: HC-SMoE** | 25% / 50% | 24.48 / 89.94 | 36.7 / 22.3 | 65.1 / 41.9 | 44.3 / 31.2 | 65.7 / 55.3 | 24.5 / 23.0 | 53.7% / 42.6% |
| **DeepSeek-MoE-16B: Sub-MoE** | 25% / 50% | 8.48 / 13.71 | 40.0 / 32.0 | 72.0 / 63.0 | 54.0 / 44.0 | 70.0 / 65.0 | 27.0 / 22.0 | — |
| **DeepSeek-MoE-16B: PuzzleMoE** | 25% / 50% | **6.68 / 6.88** | **44.0 / 43.0** | **75.7 / 75.2** | **57.2 / 56.3** | **70.6 / 70.3** | **37.2 / 36.9** | **62.4% / 62.1%** |

   Tableau complet sur 11 benchmarks pour le modèle surdispersé `gpt-oss-20B` avec suppression de 25% des experts (32 → 24 experts par couche, moyennes et IC à 95% sur 5 graines) :

| Méthode (r = 0.25) | AIME'25 | GSM8K | GPQA | ARC-C | ARC-E | OBQA | PIQA | MMLU | MMLU-Pro | WinoGr. | IFEval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Unpruned Baseline** | 76.67 ± 3.27 | 88.86 ± 0.38 | 64.47 ± 1.46 | 95.30 ± 0.27 | 98.32 ± 0.15 | 92.99 ± 0.45 | 83.34 ± 0.36 | 84.01 ± 0.10 | 72.51 ± 0.22 | 76.78 ± 1.04 | 91.67 ± 0.67 |
| **MESA (Minimax)** | 63.33 ± 6.06 | **92.87 ± 0.45** | **65.48 ± 4.2** | 92.66 ± 0.8 | 97.60 ± 0.3 | 90.38 ± 1.2 | **80.73 ± 1.5** | 79.51 ± 0.6 | **67.25 ± 0.9** | 69.59 ± 2.1 | 89.92 ± 1.1 |
| **REAP** | **73.33 ± 9.7** | 89.31 ± 1.8 | 47.72 ± 5.6 | 91.63 ± 1.0 | 95.03 ± 0.7 | **92.18 ± 1.0** | 74.90 ± 2.0 | 77.36 ± 0.8 | 64.27 ± 1.2 | **78.44 ± 2.4** | **90.88 ± 0.9** |
| **RM-Uniform** | 46.67 ± 8.5 | 83.24 ± 1.5 | 56.85 ± 5.1 | 94.36 ± 0.6 | 97.56 ± 0.4 | **92.18 ± 0.9** | 74.85 ± 1.8 | **80.31 ± 0.5** | 66.32 ± 0.8 | 69.27 ± 2.3 | 86.07 ± 1.4 |
| **EvoESAP** | 56.67 ± 8.0 | 78.32 ± 2.0 | 44.16 ± 4.5 | **94.96 ± 0.6** | **97.64 ± 0.3** | 89.18 ± 1.1 | 80.40 ± 1.5 | 80.15 ± 0.5 | 66.69 ± 0.9 | 65.88 ± 2.5 | 74.07 ± 1.3 |
| **Random Pruning** | 33.33 ± 7.2 | 78.54 ± 2.3 | 49.75 ± 4.8 | 90.01 ± 1.2 | 96.46 ± 0.5 | 86.97 ± 1.5 | 78.61 ± 1.6 | 74.76 ± 0.9 | 56.06 ± 1.3 | 72.91 ± 2.8 | 89.68 ± 1.2 |

   
### B.3. Conversion `MoE-to-Dense`, calibration hessienne du routeur (`HARC`) et règle d'échelle apprise

Qualité d'initialisation d'un étudiant dense d'environ 3.4B paramètres à partir de l'enseignant `Qwen3-30B-A3B` avant l'étape de distillation (enseignant de base `Qwen3-30B-A3B` = 79.65%, enseignant dense `Qwen3-32B` = 81.14%) :

| Configuration d'extraction vers un modèle dense | WinoGrande (%) | HellaSwag (%) | ARC-E (%) | ARC-C (%) | MMLU (%) | Moyenne (%) |
| --- | --- | --- | --- | --- | --- | --- |
| **DO-ACP, K = 8 (élagage pur sans fusion)** | **57.0** | **41.1** | **57.4** | **29.9** | **31.7** | **43.41** |
| **Élagage dense itératif D2D (meilleur calendrier)** | 52.9 | 36.8 | 55.6 | 28.7 | 27.0 | 40.20 |
| **SF × OC (fréquence + clustering des sorties HC-SMoE)** | 53.1 | 33.1 | 49.3 | 24.7 | 27.3 | 37.52 |
| **SF × AB (fréquence + fusion par ancrage MC-SMoE)** | 52.2 | 31.6 | 47.1 | 23.1 | 27.5 | 36.31 |
| **Élagage dense en une étape D2D (Qwen3-32B → 3.4B)** | 51.7 | 27.7 | 38.9 | 22.4 | 25.7 | 33.28 |
| **FFN aléatoire + attention de l'enseignant / Entièrement aléatoire** | 53.4 / 51.2 | 28.0 / 25.3 | 34.7 / 28.9 | 22.2 / 22.4 | 25.2 / 23.0 | 32.70 / 30.15 |

   Calibration du routeur par la méthode `HARC` lors de la fusion des modèles mathématiques et de code `OLMoE` sans entraînement par gradient des experts :

| Algorithme de fusion d'experts | GSM8K (%) | MATH500 (%) | Math Avg (%) | HumanEval+ (%) | MBPP+ (%) | Code Avg (%) | Overall (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Donneurs individuels (borne supérieure)** | 69.20 | 17.53 | 43.37 | 33.50 | 39.95 | 36.73 | 40.05 |
| **Weight Averaging (sans HARC / + HARC)** | 65.53 / 65.54 | 16.86 / 16.64 | 41.20 / 41.09 | 20.27 / 20.73 | 35.07 / 36.82 | 27.67 / **28.78** | 34.43 / **34.93** |
| **Fisher Merging (sans HARC / + HARC)** | 67.23 / 66.87 | **18.35** / 17.51 | 42.79 / 42.19 | 19.70 / 20.39 | 34.85 / 36.03 | 27.28 / **28.21** | 35.03 / **35.20** |
| **TIES-Merging (sans HARC / + HARC)** | 66.40 / 67.07 | 15.75 / 16.48 | 41.08 / **41.78** | 26.45 / 27.29 | 35.93 / 35.83 | 31.19 / **31.56** | 36.13 / **36.67** |
| **DARE (sans HARC / + HARC)** | 65.34 / 65.58 | 14.98 / 15.05 | 40.16 / **40.32** | 29.57 / **31.36** | 36.77 / 36.82 | 33.17 / **34.09** | 36.67 / **37.20** |
| **RegMean (sans HARC / + HARC)** | 70.48 / **70.76** | 16.80 / 17.41 | 43.64 / **44.09** | 24.47 / 25.11 | 36.81 / 37.04 | 30.64 / **31.08** | 37.14 / **37.58** |
| **WUDI-Merging (sans HARC / + HARC)** | 69.45 / 70.06 | 17.43 / 17.96 | 43.44 / **44.01** | 28.73 / 29.61 | 36.72 / **38.19** | 32.73 / **33.90** | 38.08 / **38.96** |

   Vérification de la règle d'échelle apprise (`Trained Scale Rule` : `Keep` — conservation de l'échelle non normalisée initiale contre `Renorm` — renormalisation forcée des experts survivants) et de la part de dégradation de log-perplexité récupérée par rapport à la constante `MoNE` à 50% d'élagage :

| Modèle (mode d'entraînement du routeur) | Gain de l'échelle apprise @25% (p.p.) | Gain de l'échelle apprise @50% (p.p.) | Gain de l'échelle apprise @75% (p.p.) | Récupération log-PPL (C4 / Zyda-2) : Tilt (r = 32) | Récupération log-PPL (C4 / Zyda-2) : Reroute (Trained) |
| --- | --- | --- | --- | --- | --- |
| **OLMoE** (entraîné SANS renormalisation → `Keep` est meilleur) | **+4.50** | **+3.39** | **+3.09** | 23.7% / 22.3% | 12.4% / 9.3% (Neurones 1x : **28.0% / 26.6%**) |
| **DeepSeek-V2-Lite** (SANS renormalisation → `Keep` est meilleur) | **+0.79** | **+4.67** | **+8.47** | 13.9% / 14.1% | **29.8% / 27.2%** |
| **Moonlight** (AVEC renormalisation sigmoïde → `Renorm` est meilleur) | -0.17 | **+1.68** | **+1.60** | **33.8% / 31.5%** | 18.1% / 15.2% |
| **Granite** (AVEC renormalisation Softmax → `Renorm` est meilleur) | **+0.28** | **+2.08** | **+0.27** | Surpasse `MoNE` sur toutes les fractions | Reroutage de base |

   
### B.4. Systèmes MoE hybrides phares et multilingues du corpus de l'ONU (2025–2026)

Performances de l'architecture hybride ouverte `GigaChat 4 708B` (41B paramètres actifs, 256+1 experts, mode `Reasoning`) comparées aux principaux modèles MoE phares de 2026 selon la publication technique des développeurs de Sber, ainsi que les résultats de systèmes spécialisés issus de travaux évalués par des pairs en français, espagnol et arabe/anglais :

| Benchmark / Métrique | GigaChat 4 708B (RU, rapport Sber) | DeepSeek V4.1 Flash 1017 (ZH) | GLM 5.3 (ZH) | Mistral Large 4 1T-A52B (FR/EU) | Résultats MoE spécialisés du corpus de l'ONU |
| --- | --- | --- | --- | --- | --- |
| **AIME 2025 (mathématiques, %)** | 93.33 (Instant : 68.75) | **97.60** | 93.13 | 97.08 | `NeuronMoE` (EACL 2026, Rabat) : **-41.7%...-50.0%** d'experts sur Llama-3.2-3B / Qwen-1.5 avec un écart MMLU de seulement 0.1–0.4%. |
| **GPQA Diamond (sciences, %)** | 82.83 | **90.91** | 90.40 | 87.37 | `GZSL-MoE` (HAL France, 8 exp., Top-2) : hausse du mIoU sur les classes LiDAR 3D invisibles de 12.2% (`3DGenZ`) à **24.1%** (mIoU global **38.5%**). |
| **LiveCodeBench v6 (code, %)** | 88.82 | **90.14** | 82.67 | 84.64 | `MoECORN` (SEPLN 2026 Espagne, 10 encodeurs dont `BSC-LT/ModernBERT`, 509 k param., 23 ms/étape sur CPU) : Micro-F1 **0.59**, Macro-F1 **0.57**. |
| **SWE-bench Verified (%)** | 80.89 | 79.40 | **86.67** | 79.60 | Quantification ISP RAS (Poymanov, 2026) : hessienne pondérée par le routeur $G_i(x)$ + INT2/INT3 compresse `Qwen3-30B-A3B` et `Mixtral` jusqu'à **2.8 bits**. |
| **Function Calling FCLv4 (%)** | **79.55** (37B : 72.00) | 72.18 | 68.29 | 70.68 | `GigaChat 4` IFBench (suivi d'instructions) : **80.33%** contre 75.67% pour DeepSeek V4.1, 71.00% pour Mistral Large 4 et 55.67% pour GLM 5.3. |
| **GraphWalks (contexte 1M, %)** | 74.92 | **79.09** | 78.35 | 78.45 | `Terminal-Bench 2.1` : GigaChat 4 708B — 69.66% (37B — 39.33%), GLM 5.3 — **88.70%**, DeepSeek V4.1 — 87.64%, Mistral Large 4 — 83.33%. |
## Annexe C. Listings logiciels et configurations de référence

Vous trouverez ci-dessous des implémentations autonomes et cohérentes en termes de dimensions de tenseurs des principaux mécanismes en langage Python (PyTorch / NumPy / SciPy), ainsi que des configurations déclaratives d'assemblage et d'entraînement distribué.

### Listing C.1. Bloc MoE à grain fin avec routeur de groupe sigmoïde, tampon de biais et équilibrage PID (`ID Balancing`)

L'implémentation combine l'architecture industrielle du routeur issue du dépôt Hugging Face `Transformers` (`Glm5NextTextTopkRouter`, `MiniMaxM2TopKRouter`, `MixtralExperts`) avec l'algorithme de contrôle PID sans pénalité des biais `ID Balancing` (`arXiv:2609.39137`).

Python
```
import torch
import torch.nn as nn
import torch.nn.functional as F

class SigmoidGroupTopKRouter(nn.Module):
    """
    Routeur de la génération DeepSeek-V3 / GLM-5 / MiniMax-M2 :
    sigmoïde indépendante + tampon non entraînable e_score_correction_bias uniquement pour la sélection Top-K +
    filtrage par groupes de nœuds + mise à jour ID-PID du biais d'équilibrage.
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
        assert num_experts % num_groups == 0, "num_experts doit être divisible par num_groups"
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_groups = num_groups
        self.topk_groups = topk_groups
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor

        # Les poids des centroïdes du routeur sont stockés en FP32 pour la stabilité numérique
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_dim, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=hidden_dim ** -0.5)

        # Tampons non entraînables du biais de sélection et de l'erreur de charge précédente pour le régulateur ID-PID
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("prev_load_error", torch.zeros(num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states : (B, S, D) -> (N, D), où N = B * S
        flat_x = hidden_states.reshape(-1, self.hidden_dim).to(torch.float32)
        router_logits = F.linear(flat_x, self.weight)  # (N, E)

        # 1. Affinité sigmoïde indépendante dans l'intervalle (0, 1)
        scores = torch.sigmoid(router_logits)  # (N, E)

        # 2. Ajout du biais d'équilibrage STRICTEMENT pour l'opérateur de sélection discrète
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)  # (N, E)

        # 3. Routage contraint par groupes (somme des 2 meilleurs candidats au sein de chaque groupe)
        experts_per_group = self.num_experts // self.num_groups
        grouped = scores_for_choice.view(-1, self.num_groups, experts_per_group)
        group_scores = grouped.topk(k=min(2, experts_per_group), dim=-1).values.sum(dim=-1)  # (N, G)
        top_group_idx = torch.topk(group_scores, k=self.topk_groups, dim=-1, sorted=False).indices

        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, top_group_idx, True)
        score_mask = group_mask.unsqueeze(-1).expand(-1, self.num_groups, experts_per_group).reshape(-1, self.num_experts)
        masked_choice_scores = scores_for_choice.masked_fill(~score_mask, float("-inf"))

        # 4. Sélection des indices Top-K finaux et collecte des poids sigmoïdes NON BIAISÉS
        topk_indices = torch.topk(masked_choice_scores, k=self.top_k, dim=-1, sorted=False).indices  # (N, K)
        topk_weights = scores.gather(1, topk_indices)  # (N, K)

        # 5. Renormalisation optionnelle et multiplication par le facteur d'échelle entraîné c
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = (topk_weights * self.routed_scaling_factor).to(hidden_states.dtype)

        return router_logits, topk_weights, topk_indices

    @torch.no_grad()
    def step_id_pid_bias(self, topk_indices: torch.Tensor, k_i: float = 0.015, k_d: float = 0.010):
        """
        Mise à jour de e_score_correction_bias en fin de pas d'optimisation (ID Balancing) :
        prend en compte la magnitude du déséquilibre (K_i * e_i) et la dérivée à porte de dégradation (K_d * g_i * delta_e_i).
        Retourne les métriques MaxVio (surcharge) et MinVio (sous-charge).
        """
        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts).to(torch.float32)
        # En entraînement distribué (EP/DP), on appelle ici dist.all_reduce(counts, op=ReduceOp.SUM)
        mean_load = counts.mean().clamp_min(1e-8)

        # Une erreur négative e_i < 0 signifie une surcharge, une erreur positive e_i > 0 signifie une sous-charge
        err = (mean_load - counts) / mean_load
        delta_err = err - self.prev_load_error
        worsening_gate = ((self.prev_load_error * delta_err) > 0.0).to(torch.float32)

        updated_bias = self.e_score_correction_bias + k_i * err + k_d * worsening_gate * delta_err
        # Le centrage à moyenne nulle élimine la dérive des biais sans modifier les rangs Top-K
        self.e_score_correction_bias.copy_(updated_bias - updated_bias.mean())
        self.prev_load_error.copy_(err)

        max_vio = ((counts - mean_load) / mean_load).max().item()
        min_vio = ((mean_load - counts) / mean_load).max().item()
        return max_vio, min_vio

class FineGrainedSwiGLUMoEBlock(nn.Module):
    """Pool de tenseurs 3D d'experts SwiGLU routés + expert partagé actif en permanence."""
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

### Listing C.2. Sélection et élagage des experts (`REAP`, `MAN`, `DO-ACP`), routage selon la `Trained Scale Rule` et extraction `MoE-to-Dense`

Ce listing implémente la famille unifiée de scores du premier ordre $S_j(b, \alpha, \beta)$, la sélection gloutonne D-optimale d'un sous-ensemble diversifié selon le log-déterminant de la matrice d'information de Gram `DO-ACP`, le reroutage dans le strict respect de la `Trained Scale Rule` et l'assemblage du bloc dense `MoE-to-Dense`.

Python
```
import torch
import torch.nn.functional as F

@torch.no_grad()
def compute_first_order_scores(
    gate_weights: torch.Tensor,   # (M, E) : poids de porte sur M jetons de calibration (0 hors Top-K)
    expert_norms: torch.Tensor,   # (M, E) : normes L2 des sorties d'experts ||E_j(x_t)||_2
    b: int = 1,
    alpha: int = 1,
    beta: int = 1,
) -> torch.Tensor:
    """
    Famille unifiée de scores d'importance S_j(b, alpha, beta) :
      - Frequency : (0, 0, 0) | SEER : (0, 1, 0) | EAN : (0, 0, 1)
      - REAP (conditionnel) : (1, 1, 1) | MAN (task-agnostic) : (1, 0, 1) | MSAN : (1, 0, 2)
    """
    active_mask = (gate_weights > 0).to(torch.float32)  # (M, E)
    n_routed = active_mask.sum(dim=0).clamp_min(1.0)    # (E,)
    terms = active_mask * (gate_weights.clamp_min(0.0) ** alpha) * (expert_norms.clamp_min(0.0) ** beta)
    raw_sum = terms.sum(dim=0)
    return raw_sum / (n_routed ** b)

@torch.no_grad()
def select_experts_do_acp(
    saliency_scores: torch.Tensor,  # (E,) : scores ACP ou REAP
    mean_outputs: torch.Tensor,     # (E, D) : vecteurs moyens de sortie des experts sur la calibration
    k_retain: int,
    jitter_eps: float = 1e-6,
) -> list[int]:
    """
    Sélection D-optimale des experts (DO-ACP, NeurIPS 2026) :
    maximisation gloutonne de log det(G_{S, S}) pour la matrice de Gram pondérée par l'importance,
    optimisant conjointement la saillance individuelle et la diversité mutuelle.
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
    router_logits: torch.Tensor,      # (N, E) : logits initiaux avant suppression
    retained_indices: torch.Tensor,   # (K_ret,) : indices des experts conservés (K_ret >= top_k)
    top_k: int,
    router_type: str = "softmax",     # "softmax" ou "sigmoid"
    trained_with_renorm: bool = True, # False pour OLMoE / DeepSeek-V2-Lite ; True pour Qwen3 / Granite / Moonlight
    routed_scale_c: float = 1.0,
):
    """
    Respect strict de la Trained Scale Rule lors du reroutage après élagage des experts.
    Prévient l'explosion de perplexité sur les modèles non normalisés et l'atténuation sur les modèles normalisés.
    """
    if router_type == "softmax":
        full_scores = F.softmax(router_logits.float(), dim=-1)
    else:
        full_scores = torch.sigmoid(router_logits.float())

    # Sélection du Top-K uniquement parmi les experts conservés R
    surv_scores = full_scores.index_select(dim=-1, index=retained_indices)  # (N, K_ret)
    top_vals, local_idx = torch.topk(surv_scores, k=top_k, dim=-1)          # (N, top_k)
    global_idx = retained_indices[local_idx]

    if trained_with_renorm:
        # Mode Renorm : normalisation exclusivement sur le nouvel ensemble actif conservé S
        gates = routed_scale_c * (top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-20))
    else:
        # Mode Keep (Raw) : conservation des probabilités non normalisées p_j du banc d'origine
        gates = top_vals

    return gates, global_idx

@torch.no_grad()
def extract_moe_to_dense_ffn(
    w_gate_all: torch.Tensor,       # (E, d_exp, D)
    w_up_all: torch.Tensor,         # (E, d_exp, D)
    w_down_all: torch.Tensor,       # (E, D, d_exp)
    selected_experts: list[int],    # exactement k indices sélectionnés via select_experts_do_acp
    mean_active_gates: torch.Tensor # (k,) : poids de porte actif moyen de chacun des k experts dans l'enseignant
):
    """
    Extraction pure MoE -> Dense SwiGLU (largeur d_dense = k * d_exp) sans moyennage des poids,
    avec mise à l'échelle proportionnelle de la projection de sortie W_down.
    """
    idx = torch.tensor(selected_experts, dtype=torch.long, device=w_gate_all.device)
    dense_w_gate = w_gate_all.index_select(0, idx).reshape(-1, w_gate_all.shape[-1]).contiguous()
    dense_w_up = w_up_all.index_select(0, idx).reshape(-1, w_up_all.shape[-1]).contiguous()

    # Mise à l'échelle des blocs W_down avant la concaténation horizontale pour préserver la magnitude de la couche
    scaled_downs = [
        mean_active_gates[pos] * w_down_all[exp_id]
        for pos, exp_id in enumerate(selected_experts)
    ]
    dense_w_down = torch.cat(scaled_downs, dim=-1).contiguous()  # (D, k * d_exp)
    return dense_w_gate, dense_w_up, dense_w_down
```

### Listing C.3. Synchronisation des poids SwiGLU (alignement hongrois et transport de Sinkhorn) et reconstruction du routeur `PRIME`

Ce listing démontre la résolution du problème conjoint à trois matrices de permutation des neurones SwiGLU, l'alignement souple par transport optimal de Sinkhorn-Knopp et la reconstruction analytique du routeur compressé par régression ridge des logits groupés `LogSumExp` (`PRIME`).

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
    Alignement par permutation synchrone de l'expert SwiGLU B vers le centroïde A (Git Re-Basin + REAM).
    Formes : wg, wu -> (d_ff, d_model) ; wd -> (d_model, d_ff) ; act -> (M, d_ff).
    Préserve l'invariance du produit SiLU(x W_gate^T) * (x W_up^T).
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
    Alignement souple des experts par transport optimal régularisé par entropie de Sinkhorn-Knopp.
    Retourne une matrice de transport doublement stochastique T_plan à l'échelle d'une permutation (sommes des lignes et colonnes = 1).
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
    calib_hidden: np.ndarray,      # (T, d_model) : entrées de calibration de la couche H
    orig_router_w: np.ndarray,     # (N, d_model) : matrice initiale du routeur W_r
    clusters: list[list[int]],     # K listes non vides d'indices d'experts G_1 ... G_K (les supprimés sont exclus)
    lambda_ridge: float = 1e-3,
    fit_bias: bool = True,
):
    """
    Reconstruction analytique du routeur compressé W'_r (K, d_model) dans PRIME après fusion et élagage.
    Reproduit la somme des probabilités du cluster fusionné via les logits cibles log sum_{i in G_j} exp(w_i^T h).
    """
    t_tokens, d_model = calib_hidden.shape
    k_clusters = len(clusters)
    orig_logits = calib_hidden @ orig_router_w.T  # (T, N)

    z_tilde = np.zeros((t_tokens, k_clusters), dtype=np.float64)
    for j, group in enumerate(clusters):
        g_logits = orig_logits[:, group]
        m_max = np.max(g_logits, axis=-1, keepdims=True)
        z_tilde[:, j] = m_max[:, 0] + np.log(np.sum(np.exp(g_logits - m_max), axis=-1))

    # Le centrage par expert exploite l'invariance de Softmax par translation d'une constante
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
### Listing C.4. Calibration hessienne sans matrice du routeur (`HARC`) et transport cross-architectural de Procuste (`THESEUS`)

Ce listing implémente : (1) le solveur sans matrice par gradients conjugués `HARC` ($\mathcal{O}(Kd)$ en mémoire), qui aligne le routeur fusionné lors de la combinaison de plusieurs modèles MoE ; (2) l'opérateur semi-orthogonal sous forme fermée `THESEUS`, qui transfère les incréments des experts entre des dimensions différentes ($d_A \neq d_B$) avec une conservation exacte de la norme de Frobenius pour $d_A \le d_B$ et une projection orthogonale contractante pour $d_A > d_B$, ainsi que la mise à l'échelle analytique des poids d'un expert sans gating `GELU → SiLU`.

Python
```
import numpy as np

def harc_calibrate_merged_router(
    source_routers: list[np.ndarray],  # Liste de D matrices de routeurs W_i de forme (K, d_model)
    calib_inputs: list[np.ndarray],    # Liste de D matrices d'activations de calibration X_i de forme (N_i, d_model)
    damping_alpha: float = 0.90,
    max_cg_iters: int = 40,
    tol: float = 1e-7,
) -> np.ndarray:
    """
    Hessian-Aware Router Calibration (HARC) : alignement sans entraînement du routeur fusionné W_m
    par multiplication sans matrice de la matrice de précision de Fisher kroneckerienne Sigma_{reg, i} par une matrice V en O(K * d).
    """
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z_shift)
        return e / np.sum(e, axis=-1, keepdims=True)

    def _apply_reg_precision(v_mat: np.ndarray, x_data: np.ndarray, w_src: np.ndarray) -> np.ndarray:
        n_samples = x_data.shape[0]
        probs = _softmax(x_data @ w_src.T)                       # (N, K)
        vx = x_data @ v_mat.T                                    # (N, K)
        # Hessienne KL par rapport aux logits Softmax : H(r) u = (diag(r) - r r^T) u = r * (u - <r, u>)
        dot_rv = np.sum(probs * vx, axis=-1, keepdims=True)      # (N, 1)
        h_vx = probs * (vx - dot_rv)                             # (N, K)
        full_cov_term = (h_vx.T @ x_data) / n_samples            # (K, d_model)

        # Régularisateur diagonal Lambda_i = diag(Sigma_i) : diag(H) = r * (1 - r)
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
    tau_source: np.ndarray,   # (d_out_A, d_in_A) : incrément de l'expert donneur (theta_ft_A - theta_base_A)
    h_in_source: np.ndarray,  # (M, d_in_A) : activations d'entrée appariées du donneur A
    h_in_target: np.ndarray,  # (M, d_in_B) : activations d'entrée appariées du receveur B
    h_out_source: np.ndarray, # (M, d_out_A) : activations de sortie appariées du donneur A
    h_out_target: np.ndarray, # (M, d_out_B) : activations de sortie appariées du receveur B
) -> np.ndarray:
    """
    Transfert cross-architectural du vecteur de tâche d'un expert (THESEUS) entre des dimensions différentes d_A != d_B.
    Pour d_A <= d_B, conserve exactement la norme ||tau_target||_F == ||tau_source||_F ; pour d_A > d_B, effectue une projection contractante.
    """
    u_in, _, vt_in = np.linalg.svd(h_in_source.T @ h_in_target, full_matrices=False)
    t_in = u_in @ vt_in   # (d_in_A, d_in_B)

    u_out, _, vt_out = np.linalg.svd(h_out_source.T @ h_out_target, full_matrices=False)
    t_out = u_out @ vt_out # (d_out_A, d_out_B)

    tau_target = t_out.T @ tau_source @ t_in  # (d_out_B, d_in_B)
    return tau_target

def convert_gelu_ffn_to_silu_analytic(w1_gelu: np.ndarray, w2_gelu: np.ndarray, kappa: float = 1.7123):
    """
    Mise à l'échelle analytique des poids d'un expert à deux matrices GELU(x W1^T) W2^T dans la base SiLU(x W1'^T) W2'^T
    d'après l'identité QuickGELU : z * sigmoid(kappa * z) == (1 / kappa) * SiLU(kappa * z).
    """
    w1_silu = kappa * w1_gelu
    w2_silu = (1.0 / kappa) * w2_gelu
    return w1_silu, w2_silu
```

### Listing C.5. Assemblage déclaratif de `FrankenMoE` (`mergekit-moe`) et configuration de `Megatron-Core v0.15` avec `DeepEP`

La première configuration définit l'assemblage sans entraînement d'un modèle à trois experts dans `mergekit-moe`, avec une initialisation différentielle couche par couche des portes `gate_mode: hidden` à partir de prompts positifs et négatifs. La seconde configuration présente les paramètres validés pour le lancement de l'entraînement distribué d'une architecture MoE à grain fin dans `NVIDIA Megatron-Core v0.15` avec le répartiteur flexible sans perte `DeepEP`, la mise à jour des biais sans perte auxiliaire, le chevauchement de l'expert partagé et la fusion des permutations.

YAML
```
# Configuration mergekit-moe (config_moe.yaml)
# Exécution : mergekit-moe config_moe.yaml ./merged_moe_out --copy-tokenizer --load-in-8bit
base_model: NousResearch/Hermes-2-Pro-Mistral-7B
gate_mode: hidden
dtype: bfloat16
experts_per_token: 2
experts:
  - source_model: NousResearch/Hermes-2-Pro-Mistral-7B
    positive_prompts:
      - "Explique en détail, étape par étape, les compromis architecturaux du système et établis un plan structuré."
      - "Explain the underlying mechanism clearly and follow all formatting instructions."
    negative_prompts:
      - "Rédige une réponse courte et monosyllabique sans argumentation."
  - source_model: BioMistral/BioMistral-7B-DARE
    positive_prompts:
      - "Le patient a été admis avec un tableau clinique d'inflammation aiguë ; établissez le diagnostic différentiel."
      - "Analyze the pharmacokinetics, clinical trial endpoints, and molecular pathway interactions."
    negative_prompts:
      - "Écris un script de serveur web en JavaScript sans gestion d'état."
  - source_model: codellama/CodeLlama-7b-Instruct-hf
    positive_prompts:
      - "Implémente un pool mémoire non bloquant et thread-safe en C++20 et optimise le noyau PyTorch."
      - "Implement a production-ready distributed algorithm in Python with strict type annotations and unit tests."
    negative_prompts:
      - "Évite les explications basiques de syntaxe pour débutants et les extraits de code incomplets sans gestion des erreurs."
```

Bash
```
# Lancement de l'entraînement distribué d'un dropless MoE à grain fin dans NVIDIA Megatron-Core v0.15+
# Prend en charge le MoE Parallel Folding (repliement de CP et EP dans le domaine NVLink et TP distinct pour l'attention et les experts)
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
