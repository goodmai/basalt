# Extraktion, Reduktion und architekturübergreifender Transfer von Experten in Mixture-of-Experts-Modellen: Mechanismen zur Synchronisation und Kalibrierung von Routern

Dünnbesetzte Mixture-of-Experts-Architekturen (Sparsely-Gated Mixture-of-Experts, SMoE) skalieren die Kapazität von Sprach- und multimodalen Transformern auf Hunderte von Milliarden bis hin zu Billionen von Parametern bei konstanten Rechenkosten pro Token, erzeugen jedoch eine ausgeprägte Asymmetrie zwischen Speicherbedarf und Rechenaufwand: In feingranularen Modellen mit 256 Experten pro Schicht belegen die gerouteten Teilnetze bis zu 89,6 % aller Gewichte (32,212 Mrd. von 35,952 Mrd. Parametern), während pro Token lediglich 3,1 % der Expertenparameter aktiviert werden, woraus sich ein Speicher-zu-Rechen-Verhältnis von 32:1 ergibt. Die vorliegende Monografie systematisiert die mathematischen Mechanismen, Algorithmen und technischen Protokolle für die Extraktion, das Entfernen (Pruning), das Zusammenführen (Merging) und den Transfer von Experten in homogene sowie heterogene Architekturen sowie Methoden zur Synchronisation von Gewichten und Aktivierungsfrequenzen und zur Kalibrierung von Routern nach dem Stand von Dezember 2026. Die Analyse stützt sich auf begutachtete Publikationen und wissenschaftliche Preprints in den sechs Amtssprachen der Vereinten Nationen: den englischsprachigen Korpus der Konferenzen NeurIPS, ICLR, ICML, ACL und EMNLP (2022–2026), chinesischsprachige Systemforschungen in den Fachzeitschriften *计算机研究与发展* (*Journal of Computer Research and Development*), *自动化学报*, *软件学报* sowie technische Berichte der Modellfamilien DeepSeek, Qwen und GLM, russischsprachige Arbeiten in *Труды ИСП РАН* sowie Architekturpublikationen der Entwickler der Hybridmodelle GigaChat 4, französischsprachige Arbeiten aus dem Archiv HAL, vom CNRS und der Konferenz CORIA-TALN, spanischsprachige Veröffentlichungen der Gesellschaft SEPLN/IberLEF und des BSC-Ökosystems sowie den arabischsprachigen wissenschaftlichen Korpus und Entwicklungen der Forschungszentren MBZUAI, KAUST und SDAIA.

Die Synthese theoretischer Abschätzungen und experimenteller Daten aus den Jahren 2024–2026 deckt vier zentrale Gesetzmäßigkeiten des Engineerings von Expertenmodellen auf. Erstens übertrifft in feingranularen SMoE das einstufige Pruning von Experten unter Berücksichtigung der Aktivierungsnorm und der Gating-Gewichte (`REAP`, `MAN`, `DO-ACP`, `OptEP`) systematisch das naive Parameter-Merging bei generativen Aufgaben in den Bereichen Programmierung und Mathematik: Das Merging entzieht dem Router die Möglichkeit, Teilnetze unabhängig zu modulieren, und führt einen irreduziblen Fehler ein, der proportional zur Varianz der Routing-Policy $\operatorname{Var}[r(x)]$ ist, was in den späten Schichten zu einer bis zu 100-fachen Kompression der Streuung des funktionalen Unterraums führt. Zweitens gilt beim Entfernen oder Deaktivieren von Experten eine strikte **Regel der trainierten Skalierung** (*Trained Scale Rule*): Eine erzwungene Renormierung der Gewichte verbleibender Experten auf eins in Modellen, die ohne Post-TopK-Normierung trainiert wurden (`DeepSeek-V2-Lite`, `OLMoE`), stört das Amplitudengleichgewicht mit dem Residual Stream und verursacht einen Anstieg der Perplexität von 17,21 auf 258 621,64, während der Verzicht auf eine Renormierung in normierten Architekturen (`Qwen3`, `Granite`, `Moonlight`) den Beitrag des Expertenzweigs künstlich abschwächt.

Drittens vermag die isolierte Kalibrierung ausschließlich der Router-Parameter (`Router-Only FT` oder `Router-Only KD`) nach aggressiver Kompression zwar die Verschiebung der Mischgewichte ($e_{\text{route}}^p$) zu korrigieren, beseitigt bei eingefrorenen Teilnetzen jedoch nicht die funktionale Verzerrung verlorener Expertenpfade ($e_{\text{path}}^p$): In einem ressourcennormierten Vergleich über 28 Benchmarks erzielt das ausschließliche Router-Tuning im Mittel +0,08 bis +0,13 Prozentpunkte (Pp.) Genauigkeitswiederherstellung gegenüber +2,78 bis +3,49 Pp. beim gemeinsamen Nachtraining aller verbleibenden Gewichte (`Full FT`) oder deren schichtweiser Rekonstruktion (`EWU`). Viertens zeigt beim heterogenen architekturübergreifenden Transfer zwischen Modellen unterschiedlicher Breite und Tiefe ein informationstheoretisches Audit der Parameterübertragbarkeit (Stand: Dezember 2026), dass eine statische Projektion von Gewichten ohne Nutzung gepaarter Aktivierungen oder Lehrerausgaben häufig auf einen bloßen Regularisierungseffekt aufseiten des Empfängermodells hinausläuft: Auf dem Transferpfad `Qwen → Llama` liefert die vollständige Pipeline +12,86 Makro-F1 gegenüber dem Basismodell, doch der Kontrolltausch des Zieldonors gegen einen gültigen Adapter gleichen Rangs aus einer fremden Aufgabe verändert das Ergebnis lediglich um +0,19 Makro-F1 (das 95-%-Konfidenzintervall von -1,67 bis +2,05 schließt die Null ein), weshalb ein verifizierbarer familienübergreifender Transfer auf der Ausrichtung gepaarter Aktivierungen mittels orthogonaler Procrustes-Analyse (`THESEUS`), Brownscher Distanzkorrelation (`BDC-Merge`) oder optimalen Transports (`Transport and Merge`) beruht.

## Kapitel 1. Architektonische Grundlagen dünnbesetzter Mixture-of-Experts-Modelle und der wissenschaftliche Korpus in den UN-Sprachen

### 1.1. Mehrsprachige KI-Forschungslandschaft in den Amtssprachen der Vereinten Nationen (2022–2026)

Die Dezentralisierung der Forschung zu Fundamentmodellen hat komplementäre wissenschaftliche Schulen und eine gefestigte Fachterminologie in allen sechs Amtssprachen der Vereinten Nationen hervorgebracht. Der englischsprachige Korpus aus arXiv-Preprints sowie Tagungsbänden von NeurIPS, ICLR, ICML, ACL und EMNLP definiert den mathematischen Apparat für Salienzbewertung, kooperatives Pruning (`REAP`, `OptEP`, `PRIME`, `DPMA`, `MESA`), `MoE-to-Dense`-Konvertierung und architekturübergreifenden Unterraumtransport. Die chinesischsprachige Fachliteratur – insbesondere der grundlegende Übersichtsartikel von Shi Hongzhi et al. in *计算机研究与发展* (2025, Bd. 62, Nr. 5, S. 1164–1189, «大模型时代的混合专家系统优化综述»), die Arbeit von Zhang Yunqiu und Yin Ce in *软件学报* (2025, Bd. 36, Nr. 11, S. 5213–5226) zur Optimierung der MoE-Inferenz bei abrupten Parametermutationen, Veröffentlichungen in *自动化学报* (2026, Bd. 52, Nr. 4 und Nr. 8) zum dynamischen Merging von LoRA-Experten und zur Routing-Lastbalancierung sowie industrielle Arbeiten zum Co-Design von Multi-head Latent Attention (MLA) mit der Struktur „1 gemeinsamer + 256 geroutete Experten“ – konzentriert sich auf die feingranulare FFN-Segmentierung, das straffreie Lastmanagement und die Überwindung von Speicherengpässen über CXL-Interconnects und hybrides Offloading.

Im russischsprachigen akademischen und industriellen Korpus entwickeln sich die Forschungsarbeiten in zwei Richtungen: die mathematische Analyse klassischer und tiefer Mixture-of-Experts-Systeme (Veröffentlichungen auf den Portalen Math-Net.ru, CyberLeninka und ISP RAN) sowie die Entwicklung großskaliger hybrider MoE-Systeme. In *Труды ИСП РАН* (2026, Bd. 38, Ausg. 6, Teil 1, S. 123–138) formalisierte D. R. Pojmanow eine Modifikation der Post-Training-Quantisierung GPTQ für MoE, die den Aufbau eines multidomänen Kalibrierungsdatensatzes mit erhöhter Entropie, die Gewichtung der Hesse-Matrizen mit den Router-Koeffizienten $G_i(x)$ sowie gemischte Bitbreiten INT2/INT3 gemäß einer Experten-Sensitivitätsmetrik umfasst, wodurch `Qwen3-30B-A3B` und `Mixtral-8x7B` bei minimalem Verlust an Generierungsqualität auf durchschnittlich 2,8 Bit komprimiert werden konnten. Gemäß einer technischen Veröffentlichung der Sber-Entwickler auf Habr (2026, unter Beteiligung von AIRI-Forschern zu Rechenkernen und Agentendaten) kombiniert die offene Modellfamilie `GigaChat 4` (Modelle mit 37 Mrd. und 708 Mrd. Parametern und einem nativen Kontext von bis zu 1 Mio. Tokens) rekurrente Gated-DeltaNet-Schichten (GDN), latente MLA-Attention mit dünnbesetztem DSA-Mechanismus sowie MoE-Schichten (192 oder 256 geroutete Experten plus 1 gemeinsamer Experte bei Top-8-Auswahl) und setzt zur Synchronisation von Trajektorien im Reinforcement Learning (RL) den Routing-Replay-Mechanismus `R3` ein.

Der französischsprachige Korpus (Open-Science-Archiv HAL, Labore von CNRS, Sorbonne Université, INRIA, die Konferenzen CORIA-TALN 2025 und RÉCITAL/TALN 2026 sowie das normative KI-Wörterbuch OQLF) entwickelt informationstheoretisches Routing und generative Expertenmischungen weiter: Das System `MOSAIC` (Dubois, Piantanida, Yvon, CORIA-TALN 2025) leitet optimale Router-Gewichte über ein Ensemble von Sprachmodellen durch Minimax-Kullback-Leibler-Regret und Maximierung der bedingten gegenseitigen Information ab, während die Architektur `GZSL-MoE` (Alboody et al., HAL 2025) dünnbesetzte Expertenschichten (8 Experten, Top-2-Auswahl) in Generator und Diskriminator für die Zero-Shot-Segmentierung von 3D-LiDAR-Punktwolken einbettet. Spanischsprachige Forschungen (Konferenzen SEPLN und IberLEF 2020–2026, Archive Dialnet, UNED, UPV sowie Modelle des Barcelona Supercomputing Center) fokussieren sich auf angewandte Multi-Encoder- und mehrsprachige MoE: Im Rahmen des Wettbewerbs WomenHelp auf der IberLEF/SEPLN 2026 stellten Algarra und Jimeno (BBVA AI Factory) die leichtgewichtige Architektur `MoECORN` vor, die 10 vortrainierte Transformer unterschiedlicher Größe (darunter `BSC-LT/ModernBERT`, Breiten von 384 bis 1024) über Projektionsschichten, einen globalen Residualzweig und einen schwellenspezifischen Softmax-Router vereint. Im arabischsprachigen Segment und an Forschungszentren des Nahen Ostens (Universität MBZUAI in den VAE, KAUST und SDAIA/HUMAIN in Saudi-Arabien, der akademische Index Shamra Academia sowie die arabischsprachigen Übersichten auf Hyper.ai) entstanden das modulare Framework `MixtureKit` zur Konstruktion von MoE aus beliebigen Checkpoints (Chamma, El Herraoui, Shang, MBZUAI, ACL 2026, verifiziert an arabisch-lateinischem Code-Switching) sowie souveräne arabisch-englische Modelle (`Jais 2` 8B/70B, `ALLaM`), während zugleich Methoden zur sprachübergreifenden neuronalen Expertenextraktion aktiv rezipiert und weitervermittelt werden (wie `NeuronMoE` / `نيورون موي`, Li & Yanaka, vorgestellt auf der EACL 2026 in Rabat).

| Konzept / Mechanismus | Russisch (RU) | Englisch (EN) | Chinesisch (ZH) | Französisch (FR) | Spanisch (ES) | Arabisch (AR) |
| --- | --- | --- | --- | --- | --- | --- |
| **Mixture of Experts (Expertenmischung)** | Разреженная смесь экспертов | Sparsely-Gated Mixture-of-Experts (SMoE) | 稀疏混合专家模型 | Mélange d'experts parcimonieux | Mezcla de expertos dispersa | خليط الخبراء المتفرق / مزيج الخبراء |
| **Experten-Pruning (Entfernen von Experten)** | Прунинг / отсечение экспертов | Expert pruning / dropping | 专家剪枝 | Élagage d'experts | Poda de expertos | تقليم الخبراء |
| **Experten-Merging (Zusammenführung von Experten)** | Слияние / объединение экспертов | Expert merging / fusion | 专家合并 / 参数融合 | Fusion d'experts | Fusión de expertos | دمج النماذج / الخبراء |
| **Router (Gating-Netzwerk)** | Маршрутизатор / роутер / шлюзовая функция | Router / gating network | 路由网络 / 门控网络 | Routeur / mécanisme de porte | Mecanismo de enrutamiento | آلية التوجيه / الموجّه |
| **Lastbalancierung (Load Balancing)** | Балансировка нагрузки экспертов | Load balancing (AL-LB / ALF-LB) | 路由负载均衡 | Équilibrage de charge | Equilibrio de carga | موازنة الحمل وتوجيه الرموز |
| **Gewichtssynchronisation und -ausrichtung** | Выравнивание и синхронизация весов | Weight alignment / permutation matching | 权重对齐 / 神经元对齐 | Alignement des poids | Alineación de pesos | مواءمة الأوزان والمعلمات |
| **Upcycling / Downcycling** | Модернизация плотной модели в MoE / сжатие в плотную | Sparse upcycling / MoE-to-Dense downcycling | 稠密升级改造 / 稠密化蒸馏 | Conversion dense-vers-MoE | Conversión denso a MoE | تحويل النماذج الكثيفة إلى مزيج خبراء |

   
### 1.2. Formalisierung von SMoE-Schichten: grobgranulare, feingranulare und hybride Topologien

In einem Transformer mit $L$ Schichten wird der standardmäßige dichte Feed-Forward-Block (FFN) in Schicht $l \in \{1, \dots, L\}$ durch einen Pool aus $N_r$ gerouteten Experten $\{E_{l,i}^{(r)}\}_{i=1}^{N_r}$, eine optionale Menge von $N_s \ge 0$ permanent aktiven gemeinsamen Experten $\{E_{l,m}^{(s)}\}_{m=1}^{N_s}$ sowie einen Router $G_l$ ersetzt. In modernen Sprachmodellen stellt jeder Experte einen gegateten SwiGLU-Block mit Eingangsdimension $d$ und Zwischendimension $d_{\text{expert}}$ dar, der durch drei Matrizen $W_{\text{gate}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$, $W_{\text{up}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$ und $W_{\text{down}}^{(i)} \in \mathbb{R}^{d \times d_{\text{expert}}}$ parametrisiert wird:

$E_{l,i}(x) = \left( \operatorname{SiLU}\!\left(x W_{\text{gate}}^{(i)\top}\right) \odot \left(x W_{\text{up}}^{(i)\top}\right) \right) W_{\text{down}}^{(i)\top}, \qquad \operatorname{SiLU}(u) = \frac{u}{1 + e^{-u}}$Anhand der verborgenen Token-Repräsentation $x_{l,t} \in \mathbb{R}^d$ berechnet der lineare Router den Logit-Vektor $z_{l,t} = W_{r,l} x_{l,t} \in \mathbb{R}^{N_r}$, wobei die Zeilen der Matrix $W_{r,l} \in \mathbb{R}^{N_r \times d}$ als Experten-Zentroide fungieren. Die Semantik der Transformation der Logits $z_{l,t}$ in die aktive Indexmenge $\mathcal{K}_{l,t}$ ($|\mathcal{K}_{l,t}| = k$) und die Mischgewichte $g_{l,t,i}$ konstituiert drei Architekturfamilien, deren Unterschiede unmittelbar über die Korrektheit von Pruning-, Transfer- und Re-Routing-Operationen entscheiden.

Die erste Familie implementiert das Schema **TopK-dann-Softmax** (`Mixtral-8x7B` sowie klassische Upcycling-Konfigurationen): Zunächst wird $\mathcal{K}_{l,t} = \operatorname{TopK}(z_{l,t}, k)$ ausgewählt, woraufhin die Softmax-Funktion ausschließlich über die $k$ selektierten Logits berechnet wird: $g_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j \in \mathcal{K}_{l,t}} \exp(z_{l,t,j})}$. Die Summe der aktiven Gewichte beträgt hier stets 1, was beim Upcycling in Schritt null für $k > 1$ eine funktionale Übereinstimmung mit dem dichten Donor gewährleistet, jedoch die absolute Masse der verworfenen Logits ignoriert. Die zweite Familie nutzt die Reihenfolge **Softmax-dann-TopK**, berechnet also die Verteilung über die gesamte Expertenbank $p_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j=1}^{N_r} \exp(z_{l,t,j})}$ vor der Auswahl $\mathcal{K}_{l,t} = \operatorname{TopK}(p_{l,t}, k)$, und zerfällt in zwei Untertypen: *nicht renormierte Modelle* (`Raw`, z. B. `OLMoE-1B-7B` und `DeepSeek-V2-Lite`), bei denen $g_{l,t,i} = p_{l,t,i}$ gilt und das Gesamtgewicht des Expertenzweigs strikt kleiner als eins ist ($m_{\mathcal{K}} = \sum_{i \in \mathcal{K}_{l,t}} p_{l,t,i} < 1$), sowie *renormierte Modelle* (`Renorm`, z. B. `Qwen3-30B-A3B`, `Qwen3-235B-A22B`, `IBM Granite`), bei denen die Gewichte durch die Summe des aktiven Pools geteilt werden, $g_{l,t,i} = \frac{p_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} p_{l,t,j}}$, wodurch $m_{\mathcal{K}} = 1$ wiederhergestellt wird. Die dritte Familie – das **unabhängige Sigmoid-Routing mit Auswahl-Bias** (`DeepSeek-V3`, `Moonlight`, `GLM-5`, `MiniMax-M2`) – bewertet die Affinität jedes Experten über $s_{l,t,i} = \sigma(z_{l,t,i}) \in (0, 1)$ und eliminiert dadurch die gegenseitige Konkurrenz im Nenner der Softmax-Funktion. Die Top-$k$-Auswahl erfolgt anhand der mit einem Bias verschobenen Scores $s_{l,t,j} + b_{l,j}$ (häufig mit vorgeschalteter Gruppenfilterung `n_group` → `topk_group`), während das endgültige Gating-Gewicht aus den ursprünglichen unverzerrten Scores $s_{l,t,i}$ durch Normierung und Multiplikation mit einer Skalierungskonstante $c$ (`routed_scaling_factor`, gleich 2,446 in `Moonlight`) gebildet wird:

$\mathcal{K}_{l,t} = \operatorname{TopK}\!\left(\{s_{l,t,j} + b_{l,j}\}_{j=1}^{N_r},\; k\right), \qquad g_{l,t,i} = c \cdot \frac{s_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} s_{l,t,j} + \varepsilon}, \quad i \in \mathcal{K}_{l,t}$Die Ausgabe einer hybriden MoE-Schicht mit Residualverbindung summiert den Eingabevektor, den Beitrag der permanent aktiven gemeinsamen Experten (die domänenübergreifendes Grundlagenwissen akkumulieren) sowie die gewichtete Antwort der ausgewählten gerouteten Teilnetze:

$h'_{l,t} = x_{l,t} + \sum_{m=1}^{N_s} E_{l,m}^{(s)}(x_{l,t}) + \sum_{i \in \mathcal{K}_{l,t}} g_{l,t,i} \, E_{l,i}^{(r)}(x_{l,t})$Der Branchenübergang in den Jahren 2024–2026 von grobgranularen Architekturen (`Mixtral-8x7B`, 8 Experten mit voller FFN-Breite) zu feingranularen Topologien (`Qwen3`, `DeepSeek-V3`, `Qwen3.8-Flash-Next`, `GigaChat 4` mit 128–512 schmalen Experten pro Schicht) hat sowohl die kombinatorische Kapazität der Expertenkombinationen als auch die Struktur ihrer Redundanz grundlegend verändert.

| Modell / Familie | Gesamt- / Aktive Parameter | Schichten ($L$) und Attention-Typ | $d_{\text{model}}$ / $d_{\text{expert}}$ | Expertenpool ($N_r + N_s$) und $k$ | Gating-Semantik und Skalierung |
| --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B-v0.1 / Instruct** | 47B / ~13B | 32 Schichten (GQA) | 4096 / 14336 | 8 + 0, Top-2 | TopK-then-Softmax (norm., $\lambda_{\text{aux}} \approx 0.001$) |
| **DeepSeek-V2-Lite** | 16B / ~2.4B | 26 MoE-Schichten (MLA) | 2048 / 1408 | 64 + 2, Top-6 | Softmax ohne Post-TopK-Renormierung (`Raw`) |
| **GPT-OSS-20B** | 20B / ~3.6B | 24 Schichten (768 Exp. ges.) | 2880 / 2880 | 32 + 0, Top-4 | Softmax (Overdispersions-Regime, $\lambda_{\text{aux}} = 0.9$) |
| **Qwen3-30B-A3B** | 30B / 3.0B (6,25 % Exp.) | 48 Schichten (GQA) | 2048 / 768 | 128 + 0, Top-8 | Softmax mit Post-TopK-Renormierung (`Renorm`) |
| **GigaChat 4 37B** (Sber-Bericht) | 37B / ~3.8B | 32 Schichten (24 GDN / 8 MLA+DSA) | 2560 / feingranular | 192 + 1, Top-8 | Hybrides Routing + `R3` RL-Replay |
| **Qwen3.8-Flash-Next** | ~80B+ (87,25 GiB in 4-Bit) | 48 Schichten (36 rek. / 12 full) | 2560 / 640 | 512 + 1, Top-10 | Feingranularer normierter Router |
| **Qwen3.5-122B-A10B** | 122B / 10B | 48 Schichten | feingranular | 256 + gemeinsame, Top-8 | Normiertes Softmax |
| **Qwen3-235B-A22B** | 235B / 22B | Tiefer GQA-Stack | feingranular | 128 + 0, Top-8 | Softmax mit Post-TopK-Renormierung |
| **DeepSeek-V3** | 671B (685B mit MTP) / 37B | 61 Schichten (MLA + MTP) | 7168 / 2048 | 256 + 1, Top-8 | Sigmoid + ALF-LB Bias $b_i$ + Gruppen-TopK |
| **GigaChat 4 708B** (Sber-Bericht) | 708B / ~41B | 64 Schichten (48 GDN / 16 MLA+DSA) | 7168 / feingranular | 256 + 1, Top-8 | GatedNorm, ProRes, Logit-Softcap, `R3` Replay |

   Die spektrale Singulärwertzerlegung der Matrizen mittlerer Expertenausgaben $W^{(l)} = [\mu_1^{(l)}, \dots, \mu_N^{(l)}]^\top \in \mathbb{R}^{N \times d}$ in feingranularen Modellen (`DeepSeek-V2-Lite` mit N = 64 und `Qwen3-30B-A3B` mit N = 128) zeigt eine hohe lineare Redundanz innerhalb jeder Schicht: Der maximale stabile Rang $r_{\text{stable}} = \|W^{(l)}\|_F^2 / \|W^{(l)}\|_2^2$ über alle Schichten beträgt lediglich **9,3–16,4**, und die maximale Anzahl effektiver Verteilungsmoden übersteigt **21,2–27,2** nicht (die Redundanz wird auf 63–65 % geschätzt). Gleichzeitig ist in Modellen mit balanciertem Routing ohne tote Experten eine strikte domänenübergreifende Segregation zu beobachten: In einer 256-Experten-Architektur beträgt die Schnittmenge der Top-64-Experten für allgemeinen Text (`WikiText`) und Programmcode **0,164** – deutlich unter dem Zufallsbasisniveau von **0,250** –, die Vereinigung ihrer Top-128-Mengen deckt bereits 198 von 256 Experten ab, und der Spezialisierungsindex steigt mit der Tiefe von 0,135 Nat in Schicht 0 auf 0,338 Nat in Schicht 39. Infolgedessen verlieren Modelle, die auf eine einzelne enge Domäne beschnitten wurden, ihre Übertragbarkeit auf andere Domänen, und die Wahrung der Multitasking-Fähigkeit erfordert Auswahlalgorithmen, die sowohl die Geometrie der Unterräume als auch die Domänenverteilung berücksichtigen.
## Kapitel 2. Selektion und Entfernung von Experten: von Metriken erster Ordnung zu kooperativer und kontinuierlicher Optimierung

### 2.1. Das theoretische Reduktionsdilemma: Erhalt der Mannigfaltigkeit beim Pruning versus Kollaps beim Merging

Die Post-Training-Reduktion des Experten-Pools einer Schicht von $N$ auf ein Zielbudget $K_{\text{ret}} = \lfloor r N \rfloor$ stützt sich auf drei elementare Operationen auf Parametern und Routing-Slots: **Entfernung (Pruning)** eines Experten mit Maskierung seines Slots im Router, **Verschmelzung (Merging)** der Parameter mehrerer Experten zu einem einzigen Modul sowie **Slot-Ersetzung oder -Absorption (slot replacement / absorption)**, bei der die Gewichtsmatrizen entfernt werden, der Routing-Slot jedoch auf einen verbleibenden Experten oder einen kompakten Approximator umgeleitet wird.

In frühen Arbeiten zur MoE-Kompression dominierte die Hypothese, dass das Merging von Experten (`MC-SMoE`, `HC-SMoE`, `EEP`) dem Pruning vorzuziehen sei, da es eine gemittelte Repräsentation weniger signifikanter Teilnetze bewahrt und Vorteile bei der Perplexität sowie bei Multiple-Choice-Tests (MCQA) zeigt. Ein analytischer Vergleich der mittleren quadratischen Rekonstruktionsfehler $E = \|h(x) - \hat{h}(x)\|_2^2$ durch Lasby et al. (`REAP`, 2025/2026) deckte jedoch die Ursache des umgekehrten Verhaltens bei generativen Aufgaben und feingranularen SMoE auf.

Bei der elementaren Reduktion eines Expertenpaars $(f_i, f_j)$ auf ein einzelnes Modul in einer normierten Schicht ($\sum_{k \in T(x)} g_k(x) = 1$) liefert das Entfernen von Experte $j$ die renormierte Ausgabe $\bar{h}(x) = \sum_{k \neq j} \frac{g_k(x)}{1 - g_j(x)} f_k(x)$, während ein einstufiges Merging das Paar durch eine Funktion $\tilde{f}(x)$ ersetzt und deren Gates aufsummiert: $\tilde{h}(x) = (g_i(x) + g_j(x))\tilde{f}(x) + \sum_{k \neq i,j} g_k(x) f_k(x)$. Definiert man auf der Menge der Tokens mit $g_i(x) + g_j(x) > 0$ einen lokalen, eingabeabhängigen Mischungskoeffizienten $r(x) := \frac{g_i(x)}{g_i(x) + g_j(x)} \in [0, 1]$, lässt sich der ursprüngliche Beitrag des Paars schreiben als:

$g_i(x) f_i(x) + g_j(x) f_j(x) = \big(g_i(x) + g_j(x)\big) \Big[ r(x) f_i(x) + \big(1 - r(x)\big) f_j(x) \Big]$ Da der verschmolzene Experte $\tilde{f}(x)$ nicht vom dynamischen Verhältnis $r(x)$ abhängt, beraubt die Kopplung der beiden Gates zur Summe $g_i(x) + g_j(x)$ den Router eines Freiheitsgrads und erzeugt einen **irreduziblen Fehler proportional zur Varianz der Routing-Policy** $\operatorname{Var}[r(x)]$ auf dem Träger der gemeinsamen Aktivierung beider Experten. In feingranularen Architekturen variiert der Router $r(x)$ aktiv von Token zu Token bei kleinen individuellen Werten $g_j(x)$: Der Verlust dieser feinen Steuerung verursacht einen funktionalen Teilraumkollaps (bis zu einer 100-fachen Kompression der Streuung der PCA-Hauptkomponenten in späten Schichten) und verzerrt die Topologie der Mannigfaltigkeit durch die Einführung einer hybriden Funktionalität, die im Ausgangsmodell nicht vorhanden war. Der Pruning-Fehler tritt hingegen nur für $j \in T(x)$ auf, ist proportional zu $g_j(x)$ und hängt nicht von $\operatorname{Var}[r(x)]$ ab: Bei `Qwen3-Coder-480B` und `Kimi-K2` ermöglicht das Entfernen von 50% der Experten gemäß dem `REAP`-Kriterium eine nahezu verlustfreie Kompression ($\Delta\text{acc} \le 2\%$) bei der Codegenerierung und erfordert keine Re-Quantisierung von Blockformaten mit gemeinsamen Skalierungsfaktoren (`NVFP4`, `IQ4_XS`, `IQ2_XXS`).

### 2.2. Einheitliche Parametrisierung von Kriterien erster Ordnung und mehrdimensionale MC-Suite-Diagnostik

Pruning-Verfahren erster Ordnung leiten einen Kalibrierungsdatensatz $\mathcal{D}$ aus $M$ Tokens durch das Modell, weisen jedem Experten $j \in \{1, \dots, N\}$ unabhängig von den übrigen Experten einen skalaren Wichtigkeitswert $S_j$ zu und entfernen einen festen Anteil der Teilnetze mit den niedrigsten Werten $S_j$. Liu et al. (Preprint `arXiv:2606.15716`, Oktober 2026) führten die verstreuten Heuristiken erster Ordnung in einer einheitlichen parametrischen Familie zusammen, die durch den Frequenzmittelungs-Exponenten $b \in \{0, 1\}$, den Exponenten des Gate-Gewichts $\alpha \in \{0, 1, 2\}$ und den Exponenten der Norm der Ausgabeaktivierung $\beta \in \{0, 1, 2\}$ gesteuert wird:

$S_j(b, \alpha, \beta) := \frac{1}{N_j^b} \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}^{\alpha} \, \|f_{j,t}\|_2^{\beta}, \qquad N_j = \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t]$ Hierbei ist $N_j$ die Anzahl der Kalibrierungs-Tokens, die den Experten $j$ aktiviert haben, und $\|f_{j,t}\|_2 = \|E_j(x_t)\|_2$ die euklidische Norm seines Ausgabevektors. Die konkrete Wahl der Parameter $(b, \alpha, \beta)$ legt das Gleichgewicht zwischen Aufruffrequenz und Energiebeitrag des Teilnetzes fest.

| Auswahlkriterium | Tripel $(b, \alpha, \beta)$ | Analytische Formel des Scores $S_j$ | Eigenschaften, Verzerrungen (Biases) und optimales Einsatzgebiet |
| --- | --- | --- | --- |
| **Frequency (EUF)** | (0, 0, 0) | $N_j = \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t]$ | Reine Aktivierungsfrequenz; ignoriert die Ausgabeamplitude; schneidet seltene Domänenspezialisten ab (Überlappung zwischen Korpora @50% = 0.58). |
| **SEER-MoE** | (0, 1, 0) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}$ | Summierte Gate-Masse; übertrifft die reine Frequenz beim globalen Ranking, berücksichtigt jedoch nicht die Norm der Expertenmatrizen. |
| **EAN** | (0, 0, 1) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Summierte Aktivierungsnorm; berücksichtigt die Ausgabeenergie, behält aber eine Verzerrung zugunsten häufiger Kalibrierungs-Tokens bei. |
| **REAP (summiert / bedingt)** | (0, 1, 1) oder (1, 1, 1) | $\frac{1}{N_j^b} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t} |f_{j,t}|_2$ | Minimiert eine obere Schranke des Rekonstruktionsfehlers; der bedingte Mittelwert ($b = 1$, Lasby et al.) reduziert den Frequenz-Bias gegenüber seltenen Spezialisten und ist bei generativen Aufgaben hocheffektiv. |
| **EASY-EP** | Token-gewichtet | $\sum_{t=1}^M w_{\text{tok}}(x_t) \mathbf{1}[j \in \mathcal{K}_t] g_{j,t} |f_{j,t}|_2$ | Gewichtet Tokens nach der Ähnlichkeit von Eingabe- und Ausgaberepräsentationen der Schicht auf Domänendemonstrationen. |
| **MAN** | (1, 0, 1) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Mittlere Aktivierungsnorm ohne Gate-Gewicht; hohe Robustheit gegenüber einem Wechsel des Kalibrierungsdatensatzes (Überlappung @50% = **0.78**). |
| **MSAN** | (1, 0, 2) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2^2$ | Mittleres Quadrat der Aktivierungsnorm; teilt sich mit `MAN` die ersten beiden Plätze im task-agnostischen Modus (+4.0 Prozentpunkte im Durchschnitt und bis zu +8.8 Prozentpunkte gegenüber Basisheuristiken über 16 Benchmarks). |

Die experimentelle Überprüfung an vier Modellen (`OLMoE-1B-7B`, `DeepSeek-V2-Lite`, `ERNIE-4.5-21B-A3B`, `Qwen3-30B-A3B`) und drei heterogenen Kalibrierungsdatensätzen (`C4`, `EvolCodeAlpaca-v1`, `Tulu-3-SFT-PersonasMath`) offenbart ein klares Prinzip für die Metrikwahl. Für eine **universelle (task-agnostische) Kompression** sind die über aktive Tokens gemittelten ($b = 1$) und von Gate-Gewichten freien ($\alpha = 0$) Aktivierungskriterien `MAN` und `MSAN` vorzuziehen, da Frequenz $N_j$ und Gewichte $g_{j,t}$ stark von der Thematik der Kalibrierung abhängen, während die bedingte Antwortamplitude $\|f_{j,t}\|_2$ domänenübergreifend stabil bleibt (der Übereinstimmungsanteil der abgeschnittenen Experten zwischen verschiedenen Kalibrierungskorpora steigt von 0.39–0.48 auf 0.66 bei 25% Pruning und von 0.58–0.65 auf 0.78 bei 50% Pruning). Umgekehrt entfernt bei der **zielgerichteten (task-spezifischen) Extraktion eines Teilmodells** für eine bestimmte Domäne oder ein Sprachpaar der maschinellen Übersetzung das Beibehalten der Frequenz- ($b = 0$) und Gate-Informationen ($\alpha > 0$) gezielt nicht benötigte Zweige. Dabei zeigt eine Untersuchung zum Design von Kalibrierungsstichproben (`arXiv:2610.15578`), dass für domänenübergreifendes Pruning bereits **64 Beispiele** aus einem breiten Korpus wie `C4` ausreichen (eine Erhöhung des Umfangs von 32 auf 1024 Beispiele hat nur einen minimalen Effekt, und eine ausschließlich englischsprachige Kalibrierung lässt sich erfolgreich auf sieben typologisch verschiedene Sprachen übertragen, darunter Russisch, Arabisch, Chinesisch und Französisch).

Eine erweiterte Diagnostik der Rolle einzelner Teilnetze ist im Paket `MC-Suite` (Jaiswal et al., `arXiv:2504.05586`) systematisiert, das 16 Kriterien zur Identifikation „kritischer Experten“ (*fantastic experts*, deren einzelnes Entfernen einen sprunghaften Anstieg der Perplexität von `Mixtral-8x7B` auslöst) vereint. Vier gewichtsbasierte Kriterien benötigen keine Daten und analysieren die Kosinus-Ähnlichkeit geglätteter Matrizen (`EWS`), die $L_2$-Norm der Router-Spalten (`RWN`), den stabilen Spektralrang (`WSR`) sowie die Norm der Expertengewichte (`EWN`); vier verhaltensbasierte Kriterien verfolgen die Aufruffrequenz (`EUF`), die Matrix der paarweisen Experten-Ko-Aktivierung (`ECP`), die Vokabularabdeckung $|V|$ (`EVTC`) und die Schnittmenge der Eingabe-Token-Mengen (`ETS`); vier aktivierungsbasierte Kriterien messen die Ähnlichkeit von Zwischenrepräsentationen (`EAS`), die differenzielle Entropie $\sum_j \log \sigma(A_{E_p}^j)$ (`EAE`), die Anzahl der $3\sigma$-Ausreißer (`EAO`, zur Markierung von „Super-Experten“ mit extremen Aktivierungen) und die Norm `EAN`; schließlich bewerten vier gradientenbasierte Kriterien Ähnlichkeit (`EGS`), Entropie (`EGE`), Ausreißer (`EGO`) und Norm (`EGN`) der Gewichtsgradienten. Aktivierungs- und Gradientenmetriken identifizieren durchweg kompaktere und genauere Teilnetze (und erzielen bei ≥50% Sparsity eine Beschleunigung von ≥1.27× bei einem Speicherbedarf von ≤0.55×), wohingegen bei multimodalen MoE (`MAEP`, NeurIPS 2026) die Wichtigkeitswerte nach Modalitäten zerlegt werden müssen, da die Spearman-Korrelation zwischen den Expertenrängen auf Text- und visuellen Tokens nahe null liegt (zwischen -0.11 und 0.05).

### 2.3. Rekonstruktions-, Teilraum- und kooperative Mechanismen der zweiten Generation

Eine allgemeine Einschränkung von Metriken erster Ordnung liegt in der unabhängigen Bewertung jedes Experten: Eine Menge individuell starker Experten erweist sich oft als funktional redundant, während ein Experte mit mittlerem Score eine orthogonale Korrektur liefern kann, welche die übrigen verbleibenden Module nicht nachbilden können. Zur Berücksichtigung kollektiver Interaktionen wurden Verfahren der direkten Schichtrekonstruktion, der geometrischen Teilraumabdeckung und der kooperativen Spieltheorie entwickelt.

Der wegweisende Rekonstruktionsalgorithmus `NAEE` (Lu et al., ACL 2024) formulierte die Auswahl einer Teilmenge $C$ von $r$ Experten als direkte Minimierung der Frobenius-Norm des Schichtausgabefehlers $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ mittels vollständiger Enumeration $\binom{n}{r}$ und ergänzte sie bei der Inferenz um ein dynamisches Überspringen des zweiten Experten bei einem Gewichtsverhältnis $w_{e_1} / w_{e_0} < \beta$ (wobei $\beta$ der schichtweise Median aus der Kalibrierung ist). Beim grobgranularen `Mixtral-8x7B` unter Beibehaltung von r = 4 von 8 Experten senkt `NAEE` den Speicherverbrauch auf 46 879 MB, übertrifft das strukturierte 2:4-Pruning von `Wanda` (59.57 gegenüber 57.51 Punkten) und beschleunigt die Inferenz um den Faktor 1.27 (1.33× zusammen mit dem dynamischen Überspringen auf `Mixtral-8x7B-Instruct`). In feingranularen Pools (E = 60–128) ist eine erschöpfende Suche jedoch kombinatorisch unmöglich. Diese Hürde überwinden eine mehrschichtige genetische Suche in einem Fenster aus $T$ Schichten (`KT-Receptive Field`), die schnelle gradientenbasierte Optimierung ohne Strafkoeffizienten für Budgetverletzungen `RCO` (die auf `OLMoE-1B-7B` bereits nach 10 Minuten die 5.8-stündige evolutionäre Suche `EvoESAP` mit einem Gewinn von +2.7 Prozentpunkten in 300 Schritten übertrifft) sowie das Verfahren der **kontinuierlichen Relaxation `OptEP`** (Zhu, Mazumder et al., Preprint `arXiv:2610.27123`, Oktober 2026).

Bei `OptEP` werden die binären Beibehaltungsindikatoren der Experten $z_e \in \{0, 1\}$ ($\sum_{e \in \mathcal{E}} z_e = s$) innerhalb eines glatten Surrogats der Schichtausgabe mit Renormierung der aktiven Gewichte $\pi_e(x; \mathbf{z}) = \frac{z_e a_e(x)}{\sum_{j \in T_K(a(x) \odot \mathbf{z})} z_j a_j(x)}$ zu differenzierbaren kontinuierlichen Variablen relaxiert, wobei Shared Experts (etwa in `GLM-4.5-Air`) unangetastet bleiben und die tokengewichtete Variante `OptEP (w)` das Gewicht von Tokens erhöht, die selten aktivierte Experten durchlaufen. Nach der Diskretisierung der Maske $\mathbf{z}$ auf das feste Budget $s$ folgt schichtweise sequentiell eine Phase der **rekonstruktiven Gewichtsanpassung der verbleibenden Experten (`EWU`, Expert Weight Updates)** bei eingefrorenem Router mit $L_2$-Regularisierung relativ zu den vortrainierten Matrizen $\theta_e$:

$\min_{\mathbf{\Theta}'} \; \frac{1}{2M} \sum_{m=1}^{M} \frac{1}{T_m} \sum_{n=1}^{T_m} \left\| y\!\left(x_n^{(m)}\right) - \hat{y}^{(K)}\!\left(x_n^{(m)};\, \mathbf{z}, \mathbf{\Theta}'\right) \right\|_2^{\alpha} + \lambda \sum_{e:\, z_e = 1} \|\theta'_e - \theta_e\|_F^2$ Die Kombination `OptEP + EWU` hebt die Schwelle der zulässigen Kompression radikal an: `Qwen3-235B-A22B` behält nach dem Entfernen von 75% der Experten **97%** der ursprünglichen Qualität auf dem Mathematik-Benchmark, und bei `Qwen3-30B-A3B` erreicht die Genauigkeit auf `MATH-500` bei Beibehaltung von lediglich 32 der 128 Experten **90.20%** gegenüber **76.07%** bei `REAP`, **31.73%** bei `EASY-EP`, **1.40%** bei der frequenzbasierten Auswahl und **1.33%** beim Merging mit `M-SMoE`. In Fällen, in denen eine überwachte Feinabstimmung (SFT) *vor* der Kompression verfügbar ist, passt das Framework `LORE` (`arXiv:2612.15200`, Dezember 2026) das Modell bereits während des SFT gezielt darauf an, sich auf weniger Experten zu stützen, sodass die abzuschneidenden Teilnetze vorab funktional ersetzbar werden.

Wenn die Gewichte der verbleibenden Experten strikt unverändert bleiben müssen (etwa zum bytegenauen Erhalt bereits quantisierter Tensoren), basiert die kooperative Selektion auf dem Erhalt der Schichtgeometrie oder auf spieltheoretischer Attribution. Die Verfahren `PEEP` und `DCEP` (`arXiv:2610.41236`, Oktober 2026) minimieren mittels Greedy-Auswahl die strukturelle Abweichung vom vollständigen Pool: `PEEP` maximiert die gewichtete Projektionsenergie $\Delta_{\text{PEEP}}(j) = q_j^\top C^{(l)} q_j$ des normierten orthogonalen Residuums $q_j \propto (I - Q Q^\top)\mu_j^{(l)}$ auf der Gram-Matrix $C^{(l)} = (W^{(l)})^\top \operatorname{diag}(w^{(l)}) W^{(l)}$, während `DCEP` die Ausgaben der Experten durch diagonale Gauß-Verteilungen $\mathcal{N}(\mu_i^{(l)}, \operatorname{diag}(\sigma_i^{(l)})^2)$ approximiert und Medoide in der Metrik der quadrierten 2-Wasserstein-Distanz $d_{i,j}^{(l)} = \|\mu_i^{(l)} - \mu_j^{(l)}\|_2^2 + \|\sigma_i^{(l)} - \sigma_j^{(l)}\|_2^2$ auswählt, womit es Verfahren erster Ordnung bei Beibehaltung von 75% und 50% der Experten auf `DeepSeek-V2-Lite` und `Qwen3-30B-A3B` übertrifft. Das geistesverwandte D-optimale Kriterium `DO-ACP` (Kim et al., NeurIPS 2026 Oral) maximiert den Logarithmus der Determinante einer nach Wichtigkeit gewichteten Gram-Matrix der Experten, besitzt eine submodulare Garantie für die Greedy-Auswahl und schließt die Wahl sich duplizierender Spezialisten aus. Das Framework `SHAPE` (`arXiv:2606.09886`, Juni 2026) wiederum modelliert jede aktivierte Top-$k$-Menge $A_j \subset \mathcal{N}_l$ auf dem Kalibrierungs-Trace als Spielerkoalition und schätzt den Shapley-Vektor $\phi_i^{t,l}$ unter Ausnutzung der Tatsache, dass die Anzahl der tatsächlich beobachteten Koalitionen $J \ll \binom{N}{k}$ beträgt. Nach dem Verwerfen verrauschter negativer Schätzwerte $\phi_i^{t,l} \leftarrow \max(\phi_i^{t,l}, 0)$ bestimmt `SHAPE` mittels Bisektion einen globalen Schwellenwert der Qualitätsabdeckung $\alpha \in (0, 1]$ so, dass in jeder Schicht eine minimale Teilmenge den Anteil $\alpha$ der gesamten Shapley-Masse bewahrt ($\sum_{i \in S_{t,l}^*} \phi_i^{t,l} \ge \alpha T_{t,l}$), wodurch sich ohne Feinabstimmung bis zu 40% der Experten mit vernachlässigbarem Verlust bei Reasoning-Aufgaben entfernen lassen.

### 2.4. Überdispersives Routing, schichtweise Budgets und hybride Ersetzungsoperatoren

Das Verhalten von Pruning-Algorithmen ändert sich qualitativ in **überdispersiven Modellen** (`gpt-oss-20B`, trainiert mit einem hohen Load-Balancing-Koeffizienten $\lambda_{\text{aux}} = 0.9$), bei denen die globale Entropie der Token-Verteilung in allen Schichten 82% übersteigt – im Gegensatz zu `Mixtral-8x7B` ($\lambda_{\text{aux}} \approx 0.001$), wo die Entropie mit zunehmender Spezialisierung über die Tiefe von ~80% in frühen Schichten auf 64–68% abnimmt. Nafade (`MESA`, Preprint `arXiv:2609.04453`, September 2026) zeigte, dass im überdispersiven Regime eine Standardbewertung anhand der Perplexität nicht aussagekräftig ist: Das zufällige Entfernen von 25% der Experten bei `gpt-oss-20B` liefert die *niedrigste* `WikiText-2`-Perplexität (40.95 – niedriger als beim unveränderten Modell infolge einer Verschärfung der Verteilung im TopK-dann-Softmax-Mechanismus), lässt jedoch die Genauigkeit bei der Olympiade-Mathematik `AIME'25` von 76.67% auf 33.33% einbrechen. Gleichzeitig dämpft eine globale Mittelung der Wichtigkeit über eine gemischte Kalibrierung schwache domänenspezifische Mikrosignale, was zu starken Schieflagen führt: `REAP` erhält `AIME'25` (73.33%), verliert aber ~18 Prozentpunkte auf dem Wissenschafts-Benchmark `GPQA` (47.72% gegenüber 64.47% der Baseline), während der gleichmäßige Erhalt der Router-Masse `RM-Uniform` `MMLU` stabilisiert (80.31%), jedoch bei `AIME'25` auf 46.67% abstürzt. Der Minimax-Algorithmus `MESA` behebt diesen Defekt ohne Feinabstimmung, indem er die Routing-Masse nach einzelnen Domänen profiliert und iterativ mit abklingender Schrittweite die Scores der Experten jener Domäne anhebt, die die größten relativen Verluste an Routing-Masse erleidet; dadurch übertrifft er `REAP` auf 7 von 11 Benchmarks und steigert das Ergebnis auf `GSM8K` auf **92.87%** (+4.01 Prozentpunkte über dem unveränderten Modell).

Eine wesentliche Genauigkeitsreserve erschließt der Verzicht auf das gleichmäßige Entfernen derselben Anzahl von Experten in jeder Schicht zugunsten **adaptiver schichtweiser Budgets** (`DiEP`, `C-Prune`, `SPARE`, `NeuronMoE`, `DPMA`). Das Verfahren `SPARE` (`arXiv:2610.29662`, Oktober 2026) misst die über Tokens gemittelte Entropie der aktiven Top-$K$-Verteilung einer Schicht $\bar{H}_l = \mathbb{E}_x[-\sum_{j \in T_l(x)} g_{l,j}(x) \log g_{l,j}(x)]$ sowie einen Störungsdämpfungsfaktor über die nachfolgenden Blöcke $\varphi_{\text{stab}}^{(l)} = \exp(-\beta \sum_{k=l+1}^{L-1}(1 - c_k))$ (wobei $c_k$ die mittlere Kosinus-Ähnlichkeit zwischen Ein- und Ausgabe von Schicht $k$ ist und $\beta = 0.6$): Hochentropische Schichten verteilen das Gewicht gleichmäßig auf die aktiven Experten und verkraften das Entfernen von Teilnetzen leichter als niedrigentropische Schichten mit scharfer Spezialisierung. Die Zuweisung schichtweiser Löschquoten proportional zu $W_l = R_l^{2.0} \varphi_{\text{stab}}^{(l)}$ mittels Bisektion erhöht bei 50% Pruning die mittlere Genauigkeit über 8 Aufgaben auf `Qwen3-30B-A3B` von 57.2% auf **63.8%** (+6.6 Prozentpunkte) und hebt bei `DeepSeek-R1` den Durchschnittswert für Mathematik, Code und Naturwissenschaften von 80.1 auf **82.8** bei einem Ausgangsniveau von 83.4. Bei der Aufgabe der mehrsprachigen Erweiterung schätzt das Verfahren `NeuronMoE` (Li und Yanaka, EACL 2026) die Anzahl sprachspezifischer Neuronen mit einer mittleren Aktivierungspräzision $AP(n, l) > 0.5$ und deckt eine U-förmige Verteilung über die Tiefe auf (342 eindeutige Neuronen in der Eingabeschicht $L_0$, 111–238 in den Ausgabeschichten $L_{21}\text{–}L_{27}$ und jeweils nur 7 Neuronen in den mittleren Schichten $L_7$ und $L_{10}$), was es ermöglicht, die Anzahl der allokierten Experten bei `Llama-3.2-3B` und `Qwen-1.5-1.8B` um **41.7–50.0%** bei einer Abweichung auf `MMLU` von nur 0.1–0.4% zu reduzieren (mit einem moderaten Rückgang von 2.0–2.5% auf `ARC-Challenge` infolge der Kompression der mittleren Schichten).

Ende 2026 wurden Pruning, Merging und Ersetzung entfernter Routing-Slots in einheitlichen Optimierungsformulierungen und Serving-Formaten zusammengeführt (im Oktober 2026 wurde dem Kompressions-Toolkit von `vLLM` ein natives Checkpoint-Schema für REAP-Pruning und ersetzende „Experten-Neulinge“ hinzugefügt). Das Framework `PRIME` (`arXiv:2610.13982`) führt die Rollenwahl aller Experten einer Schicht auf ein globales Problem der ganzzahligen linearen Programmierung (ILP) $\min \sum_{i,j=1}^N f_i D_{ij} x_{ij} + \lambda \sum_{i=1}^N f_i y_i$ unter den Nebenbedingungen der vollständigen Zuweisung $\sum_{j=1}^N x_{ij} + y_i = 1$, der Zentroid-Zulässigkeit $x_{ij} \le z_j \le 1 - y_j$, $x_{jj} = z_j$ sowie des Budgets $\sum_{j=1}^N z_j = K$ zurück, wobei es gleichzeitig hochfrequente Experten als Zentroide beibehält, funktional nahe Nachbarn verschmilzt und isolierte Ausreißer abschneidet. Das differenzierbare Verfahren `DPMA` (`arXiv:2611.27759`) trainiert auf 32 Beispielen aus `C4` Präsenzkoeffizienten $\rho_i \in [0, 1]$, Gate-Absorptionskoeffizienten $\alpha_e \in [0, 1]$ und Parameter-Merging-Koeffizienten $\beta_e \in \mathbb{R}$, ersetzt das Paar aus verbleibendem und entferntem Experten durch den Beitrag $(G_r(x) + \alpha_e G_e(x)) E_r(x; \theta_r + \beta_e(\theta_e - \theta_r))$ unter einem globalen schichtübergreifenden Budget und erreicht bei 75% Kompression von `Qwen3-30B-A3B` 51.5% Genauigkeit auf MCQA gegenüber 44.8% beim besten Basisverfahren.

Bei der Analyse von Operatoren zur Ersetzung entfernter Slots (`arXiv:2610.41366` und `ConMoE` `arXiv:2605.29350`) wurde festgestellt, dass das Einsetzen eines konstanten Mittelwertvektors $g_i \mu_i$ (`MoNE`) bei 25% Pruning zwar 92–97% der Genauigkeit auf MCQA bewahrt, die Codegenerierung (`HumanEval`/`MBPP`) jedoch auf 0–17% abstürzen lässt. Die Ergänzung der Konstanten um eine geschlossen berechnete niedrig-rangige lineare Antwort `Tilted Novice` (`Tilt`: $g_i[\mu_i + U_i \operatorname{clip}(V_i(x - \bar{x}_i))]$, die bei Rang r = 32 lediglich 1.24–1.82% der Parameter des komprimierten Modells beansprucht) erzielt bei 50% Pruning +3.45 Prozentpunkte gegenüber der Konstanten auf `OLMoE` und +1.37 Prozentpunkte auf `Moonlight`, während die Neuzuweisung des Slots eines entfernten Experten auf den hinsichtlich des gewichteten quadratischen Fehlers nächstgelegenen verbleibenden Prototyp `ConMoE` ($\pi_l^{\text{func}}(e) \in \arg\min_{p \in C_l} \mathbb{E}[g_{l,e}(h)^2 \|E_{l,e}(h) - E_{l,p}(h)\|_2^2]$ mit Konsistenzprüfung über zwei Kalibrierungs-Folds) bei unverändertem Router `Frequency`-Pools um +4.73 Prozentpunkte und `REAP`-Pools um +1.75 Prozentpunkte verbessert. Bei einer extremen 75%igen Entfernung von Experten aus 2- und 4-Bit-Reasoning-Modellen (`Ornith-1.5-122B`, `Qwen3.8-Flash-Next` mit 512 → 128 Experten, `Laguna-S-2.1`, Preprint `arXiv:2611.20419`) wurde eine spezifische Pathologie des **wörtlichen Endlosschleifen-Loopings von Gedankengängen** entdeckt (44 Schleifen bei 120 Aufgaben auf `LiveCodeBench` bei einem Limit von 16 Tsd. Tokens gegenüber 0 beim unbeschnittenen 2-Bit-Modell); eine schichtweise Anpassung eines Rank-8-Adapters an die verbleibenden Experten in Kombination mit der Wiederherstellung von lediglich 2 Experten pro Schicht und einer Neustart-Policy bei Wiederholungserkennung steigert die Anzahl gelöster Aufgaben auf `Qwen3.8-Flash-Next` von 63/130 auf **109/130** (+35.4 Prozentpunkte, $p < 0.001$). Verbleibt schließlich der gesamte Pool im Speicher und besteht das Ziel in der Beschleunigung der Inferenz, so zeigt ein Audit der dynamischen Begrenzung der aktiven Expertenzahl über 9 feingranulare Modellfamilien (`arXiv:2609.25809`), dass eine gleichmäßige Reduktion von $K$ um etwa ein Drittel (`FIXED-K`, beispielsweise 8 → 6 bei `Qwen3-30B-A3B` oder 10 → 7 bei `Qwen3-Next-80B`) im Mittel **98.8%** der Ausgangsqualität bei einer **1.2–1.7-fachen** Beschleunigung der Dekodierung erhält, während tokenadaptive Regeln (`DYNROUTE`, `BAN`, `DIEP`) einen spürbaren Gewinn (+2.26...+2.98 Prozentpunkte) erst bei aggressiver Kürzung des aktiven Budgets (8 → 3 oder 6 → 2) liefern.
## Kapitel 3. Expertentransfer in homogene und heterogene Architekturen

### 3.1. Homogene Transplantation und Aufbau modularer MoEs (Dense/MoE → MoE)

Der Transfer von Expertenmodulen unterteilt sich je nach Übereinstimmung der Dimensionen der verborgenen Schichten, der Herkunft der Gewichte und der Zieltopologie in drei architektonische Regime: den homogenen Zusammenbau mehrerer spezialisierter Donoren in ein einheitliches MoE-Grundgerüst, die Konversion eines dünnbesetzten Modells in einen hinsichtlich der aktiven Breite äquivalenten dichten Transformer sowie den heterogenen architekturübergreifenden Transport zwischen Modellen unterschiedlicher Breite, Tiefe und Nichtlinearität.

Bei übereinstimmenden verborgenen Dimensionen ($d_A = d_B$) und Schichttopologien kommen vier verifizierte Mechanismen des homogenen Transfers zum Einsatz. Der trainingsfreie Zusammenbau `FrankenMoE` im Toolkit `MergeKit` (`mergekit-moe`, Goddard et al., Arcee AI, 2025) extrahiert FFN-Matrizen aus mehreren domänenspezifischen dichten Modellen derselben Architektur (z. B. dem medizinischen `BioMistral-7B` sowie Code- und Dialogmodifikationen von `Mistral-7B`), platziert sie in parallelen Experten-Slots und übernimmt die Schichten für Selbstaufmerksamkeit, Normalisierung und Token-Embeddings von einem einzigen Basis-Donormodell (`base_model`). Dank verzögertem Out-of-Core-Laden der Tensoren (*out-of-core execution*) skaliert ein solcher Zusammenbau ohne GPU bis zu 70B+-Modellen auf einer CPU mit 64 GB RAM; allerdings übertrifft er die ursprünglichen Einzelmodelle nur dann, wenn drei Bedingungen erfüllt sind: Die Experten müssen sich in ihrer Spezialisierung inhaltlich unterscheiden (die Zusammenführung von Modellen, die auf überlappenden Daten feinabgestimmt wurden, bläht lediglich den Speicherbedarf um ein Vielfaches auf), der eingehende Datenverkehr muss gemischt sein und der heuristische Router muss hinreichend präzise arbeiten.

Wenn die Donoren durch unabhängiges Fine-Tuning ausgehend von einem gemeinsamen Basis-Checkpoint $\theta_0$ auf unterschiedlichen Korpora gewonnen wurden, sorgt das Paradigma **Branch-Train-MiX (`BTX`)** für eine höhere Konsistenz der Repräsentationen – im Open-Source-Framework `MixtureKit` (MBZUAI, ACL 2026) verallgemeinert mit Routing auf Ebene einzelner interner Projektionen (`gate_proj`, `up_proj`, `down_proj`). Im klassischen `BTX` bilden die FFN-Blöcke der Replikate den Expertenpool, während die Nicht-Expertenschichten (Attention und Embeddings) durch einfache arithmetische Mittelwertbildung zusammengeführt werden, was zu einer destruktiven Parameterinterferenz führt. Der Ersatz der einfachen Mittelung des Nicht-Expertengerüsts durch Konfliktunterdrückungsalgorithmen wie `TIES-Merging` (Nullsetzen betragsmäßig kleiner Komponenten des Aufgabenvektors $\tau_i = \theta_i - \theta_0$, Wahl des dominanten Vorzeichens und disjunkte Mittelung übereinstimmender Werte) oder `DARE` (zufälliges Verwerfen eines Parameteranteils mit Skalierung $\tilde{\tau}_i = \tau_i / (1 - p_{\text{drop}})$) erhöht die durchschnittliche Genauigkeit des zusammengebauten MoE-Modells gegenüber `BTX` um **6,94 %** (`TIES`) bzw. **9,72 %** (`DARE`) und steigert zugleich den Anteil mathematischer Tokens (`GSM8K`, `MATH`), die vom Router an den zuständigen Mathematik-Experten geleitet werden.

Sind die Donormodelle in weit voneinander entfernte Optimierungsbecken abgedriftet, sodass jede Zusammenführung ihrer Attention-Schichten die Kohärenz zerstört, kommt das Schema **Branch-Train-Stitch (`BTS`)** aus `MixtureKit` zur Anwendung: Der Basis-Hub und sämtliche Expertenmodelle bleiben vollständig eingefroren, und in einem festgelegten Schichtintervall (`stitch_freq`) werden leichtgewichtige trainierbare Verknüpfungsmodule (`StitchLayers`) eingefügt, wobei der Informationsfluss von den Experten zum Hub durch ein Softmax-Gate anhand des Hub-Zustands gewichtet und der Rückfluss vom Hub zu den Experten über ein Sigmoid-Gate moduliert wird. Zur Erhöhung der Expertenanzahl innerhalb eines bereits trainierten MoE-Modells während des fortgesetzten Vortrainings (CPT) nutzt der Operator `Expert Upcycling` (`arXiv:2604.19835`) gradientenbasierte Nützlichkeitsschätzungen $g_e = \nabla_{w_e}\mathcal{L}$ für ein ungleichmäßiges Klonen der wichtigsten Experten: Bei der Erweiterung eines Modells von 7B auf 13B Parameter spart dies ca. 32 % GPU-Stunden im Vergleich zum Training bei fester Größe (und ca. 67 % gegenüber dem Training von Grund auf) und schließt die Qualitätslücke mehr als dreimal so schnell wie eine gleichmäßige Duplizierung. Ist bei der Transplantation eines neuen Experten eine strikt verschwindende Störung der Modellausgaben zum Zeitpunkt des Einfügens erforderlich (etwa beim kontinuierlichen Lernen oder beim Aufpfropfen eines reaktiven Aktionsexperten `LIFT`), initialisiert das Funktionserhaltungstheorem `Gate-FP` (`arXiv:2607.14571`) den neuen Experten-Slot mit einem Gate-Koeffizienten von null (`expert-gate = 0`), wodurch $\Delta A \approx 0$ im Expansionsschritt gewährleistet wird (+0,20 PPL beim Wachstum von MoE 706M → 2.5B). Für den Transfer externer bedingter Speichertabellen `Engram` zwischen verschiedenen Modellen (`arXiv:2608.17050`) wird die eingefrorene Hash-Tabelle ohne Überschreiben übertragen, während auf Seiten des Empfängers in den Schichten 2 und 10 ein vierzweigiger Leser (R = 4) mit gemeinsamer Werteprojektion trainiert wird, der 38,8 Punkte auf 5 QA-Aufgaben erreicht.

### 3.2. Bidirektionale Konversion MoE ↔ Dense: Extraktion dichter Teilnetze und dünnbesetztes Upcycling

Auf Zielplattformen, auf denen dynamisches Routing und dünnbesetztes Speicher-Gathering die Hardware-Auslastung verringern, ist der Wissenstransfer von einem MoE-Lehrermodell in einen standardmäßigen **dichten Transformer (MoE-to-Dense)** gefragt, dessen FFN-Breite der aktiven MoE-Breite pro Token $d_{\text{dense}} = k \cdot d_{\text{expert}}$ entspricht. Eine End-to-End-Studie von Kim et al. (NeurIPS 2026 Oral, `arXiv:2605.28207`, 350 Konfigurationen auf `Qwen3-30B-A3B`, `DeepSeek-V2-Lite` und `GPT-OSS-20B`) hat das optimale fünfstufige Protokoll für eine solche Konversion bestimmt:

- **Bewertung von Wichtigkeit und Diversität**: Alle $E$ Experten jeder Schicht werden anhand des Kriteriums `DO-ACP` bewertet (die Wahl der Auswahlmetrik ist der dominierende Faktor und führt auf `Qwen3-30B-A3B` zu einer Streuung von **5,7 Prozentpunkten** der mittleren Genauigkeit, während die Gruppierungsmethode das Ergebnis nur um ~1 Prozentpunkt verändert).
- **Reine Auswahl ohne Zusammenführung ($K = k$)**: Über alle drei Architekturen hinweg übertrifft die direkte Selektion von exakt $k$ Experten bei vollständigem Verwerfen der übrigen $E - k$ Teilnetze die Cluster-Mittelung der Gewichte (`MC-SMoE`, `HC-SMoE`) und erzielt auf `Qwen3-30B-A3B` vor der Destillation **43,41 %** mittlere Genauigkeit gegenüber **36,31 %** bei `MC-SMoE`-Metriken und **37,52 %** bei `HC-SMoE`.
- **Blockweise Matrizenkonkatenation**: Die Gewichte der ausgewählten $k$ Experten werden entlang der Zwischenachse zu einem standardmäßigen dichten SwiGLU-Block der Breite $d_{\text{dense}}$ zusammengefügt (6144 = 3.0d für `Qwen3-30B-A3B`, 11520 = 4.0d für `GPT-OSS-20B`, 8448 ≈ 4.1d für `DeepSeek-V2-Lite`):

$W_{\text{gate}}^{\text{dense}} = \begin{bmatrix} W_{\text{gate}}^{(e_1)} \\ \vdots \\ W_{\text{gate}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{(k d_{\text{expert}}) \times d}, \quad W_{\text{up}}^{\text{dense}} = \begin{bmatrix} W_{\text{up}}^{(e_1)} \\ \vdots \\ W_{\text{up}}^{(e_k)} \end{bmatrix}, \quad W_{\text{down}}^{\text{dense}} = \begin{bmatrix} \gamma_1 W_{\text{down}}^{(e_1)}, \dots, \gamma_k W_{\text{down}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{d \times (k d_{\text{expert}})}$

- **Skalierung der Ausgangsprojektion**: Die Matrizen $W_{\text{down}}^{(e_j)}$ werden mit den Koeffizienten $\gamma_j$ (gleichförmig oder proportional zur mittleren Gate-Skalierung im Lehrermodell) multipliziert, um die Amplitude der Ausgangsaktivierungen zu bewahren.
- **Direkte KL-Destillation**: Die Feinabstimmung des gewonnenen dichten Schülermodells (~3B Parameter) vom MoE-Lehrermodell bei einem Budget von ~4 Mrd. Tokens übertrifft strukturelles Dense-to-Dense-Pruning (`Minitron`, `Qwen3-32B → 3.4B`) um **+6,3 Prozentpunkte** in der mittleren Genauigkeit bei einer **1,6-fachen** Beschleunigung der Trainingszeit und liefert einen Zugewinn von +13,3 Prozentpunkten (`Qwen3`), +12,1 Prozentpunkten (`DeepSeek-V2-Lite`) und +3,7 Prozentpunkten (`GPT-OSS-20B`) gegenüber dem Training des Schülermodells aus zufälliger Initialisierung. Soll hingegen innerhalb des MoE-Modells selbst ein gemeinsamer dichter Kern herausgelöst werden, ohne auf das Routing zu verzichten, bildet die Methode `$D^2$-MoE` (`arXiv:2502.17298`) durch eine anhand der Fisher-Matrix gewichtete Zusammenführung mit halbdynamischem strukturellem Pruning eine gemeinsame Basis $W_{\text{base}}$ und komprimiert die individuellen Expertenresiduen $\Delta W_i = W_i - W_{\text{base}}$ mittels trunkierter SVD unter Korrektur auf Basis der Eingangsaktivierungsstatistik, wodurch bei `Mixtral-8x7B` eine Kompression von bis zu 80 % erreicht wird (9.33B Parameter, 17,3 GB VRAM, 313,29 Tokens/s); die Methode `Twin-Merging` komprimiert exklusive Aufgabendeltas per SVD-Zerlegung bis hinunter auf Rang r = 1.

Die umgekehrte Transformation — das **dünnbesetzte Upcycling (Dense → MoE)** — initialisiert ein MoE aus einem trainierten dichten Checkpoint, indem ein Teil (üblicherweise die Hälfte, vorzugsweise späte oder alternierende) der FFN-Schichten in $E$ Kopien repliziert wird, während Attention-Schichten, Normalisierungen und der Optimiererzustand übernommen werden (was die Konvergenz in Vision-Modellen stabil beschleunigt). Auf `T5-Base` und `T5-Large` erzielt das Upcycling mit 32 Experten und einem Kapazitätsfaktor C = 2 einen Zuwachs von +1,5…+2,0 Punkten auf `SuperGLUE` bei 46–55 % des ursprünglichen Vortrainingsbudgets, während ein von Grund auf trainiertes MoE ≥120 % des Budgets benötigt, um qualitativ gleichzuziehen. Bei der Konversion eines dichten Modells in ein *feingranulares* MoE (`NVIDIA`, `arXiv:2410.07524`), bei dem $d_{\text{expert}} < d_{\text{ff,dense}}$ gilt, wird der dichte FFN entlang der Zwischenachse in $G$ Fragmente zerlegt, jedes Fragment $E$-mal repliziert und der Router mittels **virtueller Gruppeninitialisierung (`Virtual Group Initialization`)** initialisiert, was sicherstellt, dass im ersten Schritt exakt eine Kopie jedes Fragments in die Top-$K$ gelangt. Zur Beschleunigung der Spezialisierung der Klone wurden in den Jahren 2025–2026 die Initialisierung des Routers durch kontextuelle Repräsentationen (`TRSU`/`CRSU` auf `Llama-2-7B`, COLING 2025, mit +2,1 Prozentpunkten gegenüber dem Basis-Upcycling), die Voroptimierung von Routing-Vektoren auf 1 % der Daten anhand von Zwischen-Checkpoints (`UpIT`), die trainingsfreie Extraktion interner Experten anhand von GLU-Aktivierungsmustern (`ExpertWeaver`) sowie die zustandserhaltende Skalierung auf bis zu 120B Parameter und 460 Experten (`Drop-Upcycling + TQP`, `arXiv:2606.07404`) vorgeschlagen, bei der die Basisexperten mit dem Algorithmus `TurboQuant` quantisiert sind und Optimiererzustände nur für 2.26B Parameter von Niedrigrang-Adaptern gespeichert werden, was den Optimiererspeicher des Expertenpfads um den Faktor 45 reduziert.

### 3.3. Heterogener architekturübergreifender Transfer bei unterschiedlichen Dimensionen

Wenn das Donormodell $A$ und das Empfängermodell $B$ verschiedenen Architekturfamilien angehören und sich in der Schichtbreite ($d_{\text{in},A} \neq d_{\text{in},B}$, $d_{\text{out},A} \neq d_{\text{out},B}$) oder der Tiefe ($L_A \neq L_B$) unterscheiden, führen direktes Kopieren, Null-Padding oder ein naiver Transfer über pseudoinverse Gram-Matrizen der Aktivierungen $(H_{\text{in},B}^\top H_{\text{in},B})^\dagger$ aufgrund der schlechten Konditionierung der Kovarianzen der verborgenen Zustände zu numerischer Instabilität und Normexplosion.

Eine strenge geometrische Lösung für die Aufgabe des Transfers eines Experteninkrements $\tau_A = \theta_{\text{ft},A} - \theta_A \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{in},A}}$ liefert die Methode des **orthogonalen Prokrustes-Transports `THESEUS`** (Rinaldi et al., Preprint `arXiv:2602.12952v3`, Juli 2026). Auf $M$ gemeinsamen Kalibrierungstokens (bei unterschiedlicher Sequenzlänge $L_A \neq L_B$ wird eine bilineare Interpolation entlang der Längenachse angewendet) werden die Matrizen der Eingangs- und Ausgangsaktivierungen $H_{\text{in},A} \in \mathbb{R}^{M \times d_{\text{in},A}}$, $H_{\text{in},B} \in \mathbb{R}^{M \times d_{\text{in},B}}$ sowie $H_{\text{out},A}, H_{\text{out},B}$ gesammelt. Die ausrichtenden Abbildungen $T_{\text{in}} \in \mathbb{R}^{d_{\text{in},A} \times d_{\text{in},B}}$ und $T_{\text{out}} \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{out},B}}$ werden aus dem Prokrustes-Problem $\min_{T} \|H_A T - H_B\|_F^2$ unter der Bedingung der Semi-Orthogonalität über eine schmale Singulärwertzerlegung (SVD) der Kreuzkovarianzmatrizen bestimmt:

$C_{\text{in}} = H_{\text{in},A}^\top H_{\text{in},B} = U_{\text{in}} \Sigma_{\text{in}} V_{\text{in}}^\top \implies T_{\text{in}} = U_{\text{in}} V_{\text{in}}^\top, \qquad C_{\text{out}} = H_{\text{out},A}^\top H_{\text{out},B} = U_{\text{out}} \Sigma_{\text{out}} V_{\text{out}}^\top \implies T_{\text{out}} = U_{\text{out}} V_{\text{out}}^\top$

Das Gleichsetzen der Bilinearformen der funktionalen Aktivierungsverschiebung $\min_{\tau_B} \|H_{\text{in},A} \tau_A^\top H_{\text{out},A}^\top - H_{\text{in},B} \tau_B^\top H_{\text{out},B}^\top\|_F^2$ führt unter Einsetzen von $H_B \approx H_A T$ zum Verschwinden des Residualoperators $E := \tau_A^\top - T_{\text{in}} \tau_B^\top T_{\text{out}}^\top = 0$, woraus die geschlossene Transportregel in den Parameterraum des Modells $B$ der Dimension $d_{\text{out},B} \times d_{\text{in},B}$ folgt:

$\tau_B = T_{\text{out}}^\top \, \tau_A \, T_{\text{in}}, \qquad \theta_B^{\text{new}} = \theta_B + \alpha \tau_B$

Bei der äquivalenten Definition der transponierten Projektoren $\widetilde{T} = T^\top = V U^\top$ (aus der Kreuzkovarianz $H_B^\top H_A$) nimmt die Formel die Gestalt $\tau_B = \widetilde{T}_{\text{out}} \tau_A \widetilde{T}_{\text{in}}^\top$ an. Beim Transfer von einem schmalen in ein breites Modell ($d_A \le d_B$) besitzen die Matrizen $T_{\text{in}}$ und $T_{\text{out}}$ orthonormale Zeilen ($T T^\top = I_{d_A}$), wodurch die Frobenius-Norm der Aktualisierung exakt erhalten bleibt ($\|\tau_B\|_F = \|\tau_A\|_F$), während beim Transfer von einem breiten in ein schmales Modell ($d_A > d_B$, $T^\top T = I_{d_B}$) die Aktualisierung kontraktierend auf den gemeinsamen Unterraum projiziert wird ($\|\tau_B\|_F \le \|\tau_A\|_F$), ohne dass das Risiko einer Gradienten- oder Normexplosion besteht (verifiziert auf den Transfers `ViT-B/16 → ViT-B/16+`, `ViT-B/16 → ViT-L/14` mit Schichtzuordnung sowie `T5-3B → T5-Large`).

Da die lineare Kreuzkovarianz keine nichtlinearen Abhängigkeiten zwischen den Neuronen heterogener Familien erfasst, konstruiert die Methode **`BDC-Merge`** (2026) auf den Kalibrierungsaktivierungen zentrierte euklidische Distanzmatrizen $(B_Z)_{ab} = (D_Z)_{ab} - \bar{D}_{a\cdot} - \bar{D}_{\cdot b} + \bar{D}_{\cdot\cdot}$ und schätzt die Brownsche Distanzkorrelation $\operatorname{BDCorr}(Z_1, Z_2) = \frac{\operatorname{tr}(B_{Z_1} B_{Z_2})}{\sqrt{\operatorname{tr}(B_{Z_1}^2)\operatorname{tr}(B_{Z_2}^2)}} \in [0, 1]$ gleichzeitig auf Ebene einzelner Kanäle ($Q_{\text{in}}^{\ell m}, Q_{\text{out}}^{\ell m}$) und auf Ebene ganzer Schichten ($P[\ell, m]$). Dies ermöglicht das trainingsfreie Zusammenführen von Modellen mit unterschiedlicher Schichtanzahl und -breite gemäß der Formel $W_{A,\text{fused}}^\ell = W_A^\ell + \alpha M_\ell \odot \left(\sum_{m=1}^M P[\ell, m] Q_{\text{out}}^{\ell m} W_B^m (Q_{\text{in}}^{\ell m})^\top - W_A^\ell\right)$. Parallel dazu berechnet die Methode **`Transport and Merge`** (Cui et al., `arXiv:2602.05495`, Februar 2026) schicht- und neuronenübergreifende Korrespondenzen mittels optimalen Transports über die Aktivierungen mit optionaler Feinabstimmung der Basisgewichte bei eingefrorenen transferierten Residuen. In industriellen Empfehlungsarchitekturen mit großen Embedding-Tabellen kombiniert das Framework `CrossAdapt` (`arXiv:2602.01775`) eine orthogonale Projektion bei Dimensionserweiterung ($d_S > d_T$) mit einem zweiphasigen Training (zunächst Einfrieren der transferierten Embeddings zur Stabilisierung der Interaktionsnetze, danach asymmetrische Online-Ko-Destillation), während innerhalb eines einzelnen Modells `HyperMoE` (`arXiv:2402.12656`) Wissen von nicht aktivierten Experten über ein gemeinsames Hypernetzwerk $h_\phi(z)$ transferiert, das einen kompakten Bottleneck-Adapter ($b \ll d$) des bedingten Experten erzeugt.

Für den direkten architekturübergreifenden Eingriff in verborgene Zustände während der Inferenz (Studie auf einer Matrix aus 5 Lehrermodellen `Llama-3-70B`, `Llama-3-8B`, `Mistral-7B`, `Gemma-2-9B`, `Granite-8B-Code` und 4 Schülermodellen `Llama-3.2-1B`, `Qwen2.5-1.5B`, `Gemma-2-2B`, `Phi-3-Mini`, EMNLP 2026) kommt eine affine Ridge-Projektion $\min_W \|H_S - H_T W\|_F^2 + \lambda \|W\|_F^2$ ($\lambda = 0.1$) über $L_2$-normierten Aktivierungen mit Wiederherstellung der Norm des Residual-Streams des Schülermodells $h_{\text{final}} = (1 - \alpha) h_S + \alpha (\hat{h}_S \cdot \|h_S\|_2)$ zum Einsatz, die zwischen 14,0 % und 50,0 % der Fehler auf `TruthfulQA` ($R^2 \approx 0.50$) sowie zwischen 8,5 % und 43,3 % auf `GSM8K` ($R^2 \approx 0.40$) korrigiert. Kontrollablationen in dieser Arbeit deckten drei strikte geometrische Eigenschaften latenter Räume auf: Der Ersatz der $L_2$-Regularisierung durch dünnbesetztes $L_1$-Lasso lässt $R^2$ auf 0,014 einbrechen (Merkmale sind über den gesamten Vektor verteilt), eine reine Prokrustes-Rotation ohne Skalierung und Verschiebungsvektor $b$ ergibt für Rohaktivierungen ein negatives $R^2$ (-0,557 und -1,290), und der Transfer einer Projektionsmatrix zwischen verbaler und mathematischer Domäne scheitert vollständig (mittleres $R^2 = -3.83$ und $-1.73$), was auf die gegenseitige Orthogonalität der domänenspezifischen Unterräume hinweist.

### 3.4. Abstimmung von Aktivierungsfunktionen und Audit der bedingten Parameterübertragbarkeit

Beim Transfer eines Experten zwischen Modellen mit unterschiedlichen Nichtlinearitäten — etwa zwischen einem klassischen Zweimatrizen-Block $\operatorname{FFN}_{\text{GELU}}(x) = \operatorname{GELU}(x W_1^\top) W_2^\top$ und einem modernen gegateten Dreimatrizen-SwiGLU-Block $\operatorname{FFN}_{\text{SwiGLU}}(x) = (\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)) W_{\text{down}}^\top$ — entsteht eine strukturelle Diskrepanz durch die bilineare Verzweigung. Wie in der Übersichtsstudie zu Architekturtransformationen (`arXiv:2608.30505`) ausdrücklich festgehalten wird, bleibt eine allgemeine trainingsfreie Reduktion eines bilinearen Dreimatrizen-SwiGLU auf ein nicht-gegatetes Zweimatrizen-FFN ohne Rangverlust eine offene wissenschaftliche Frage. Gleichwohl lässt sich für das Paar nicht-gegateter Blöcke `GELU ↔ SiLU` (oder bei der Initialisierung des Gate-Zweigs) eine exakte algebraische Beziehung über die Sigmoid-Approximation `QuickGELU` ($\operatorname{GELU}(z) \approx z \sigma(1.702 z)$) anwenden: Da $\operatorname{SiLU}(u) = u \sigma(u)$ gilt, besteht die Identität $z \sigma(\kappa z) \equiv \frac{1}{\kappa} \operatorname{SiLU}(\kappa z)$ bei $\kappa = 1.702$ (die numerische Minimierung des mittleren quadratischen Fehlers auf einer standardnormalverteilten Eingabe $\mathcal{N}(0, 1)$ liefert das Optimum $\kappa^* \approx 1.7123$ mit einem RMSE von etwa 0,0069), wodurch sich die Gewichte durch Skalierung $W'_1 = \kappa W_1$, $W'_2 = \frac{1}{\kappa} W_2$ umrechnen lassen. Bei der Konversion glatter Aktivierungen `SiLU`/`GELU` in stückweise lineare `ReLU` oder `Squared ReLU` zum Zweck des hardwareseitigen Überspringens von Nullspalten (`ReluLLaMA`, `ProSparse`) erfordert der direkte Funktionsaustausch hingegen ein fortgesetztes Vortraining auf Hunderten Milliarden Tokens; beim Nachtrainings-Transfer sind daher die statistische Modenzentrierung der Aktivierungen `SCAP` (die ohne Training 48,5 % FFN-Sparsity auf `Mistral-7B` bei einer Genauigkeitsabweichung von -1,5 % erreicht), die zweistufige quantisierte Proxy-Kanalselektion `Prox` (`arXiv:2607.27591`) oder das Einbetten heterogener Experten in Niedrigrang-Projektionsadapter (`HMMoE`, `CoMoL`) vorzuziehen. Innerhalb der MoE-Schichten selbst steigert eine adaptive Modulation der Gate-Steilheit durch die Router-Konfidenz ($\kappa\text{-SwiGLU}$, `arXiv:2606.00761`) die Vortrainingsqualität zusätzlich um +0,6…+1,0 Punkte.

Eine kritische Anwendungsgrenze sämtlicher Methoden des heterogenen Transfers zog das informationstheoretische Audit der **trägerbedingten Parameterübertragbarkeit (`Carrier-Conditional Portability`)**, das Niu et al. (`arXiv:2612.06865`, Dezember 2026) auf sechs Transferpfaden unter Aufschlüsselung der verfügbaren Informationen in die Stufen `P0` (nur statische Donorparameter), `P1` (+ gepaarte Aktivierungen), `P2` (+ Lehrerverhalten) und `P3` (+ Zielbeispiele) durchführten. Die Autoren zeigten, dass ein positiver Zugewinn der gesamten Pipeline ($\Delta_{\text{route}}^r > 0$) für sich genommen keinen Wissenstransfer aus den Donorparametern ($\Delta_{\text{src}}^r > 0$) belegt: Im Audit von vier Aufgaben `Qwen → Llama` (`HeteroFusion`) verbesserte der vollständige Pfad die Basis um **+12,86 Makro-F1**, doch der Austausch des korrekten Donors gegen einen gültigen, auf einer *anderen Aufgabe* trainierten Adapter derselben Familie und desselben Rangs ergab lediglich eine Differenz von **+0,19 Makro-F1** (95 %-KI von -1,67 bis +2,05), und beim statischen `P0`-Transfer (`TransFusion` auf 1873 von Datenlecks bereinigten `DTD`-Bildern) betrug die Differenz zwischen dem korrekten Donor `DTD` und dem fremden Donor `EuroSAT` **-0,05 %** (95 %-KI von -0,96 bis +0,85). Eine statistisch signifikante Abhängigkeit von der korrekten Quelle entsteht erst beim Vorliegen gepaarter Aktivierungen (`P1`) oder Lehrerausgaben (`P2`), wobei – falls von $n$ Paaren von Kalibrierungsbeispielen nur $m$ tatsächlich gepaart sind – die Zentrierungsoperation den Erwartungswert der Kreuzkovarianz um den Faktor $\alpha = \frac{m - 1}{n - 1}$ (und nicht $m/n$) abschwächt, sodass sich die führenden Unterräume nur dann rekonstruieren lassen, wenn die abgeschwächte Singulärwertlücke den Schätzfehler übersteigt. Damit bildet ein Kontrolltest mit dem Austausch durch einen Donor einer fremden Aufgabe (*matched wrong-task donor swap*) bei festgehaltenem Transferpfad den verbindlichen Validierungsstandard für jeden architekturübergreifenden Expertentransfer.
## Kapitel 4. Synchronisierung der Gewichte und Aktivierungsfrequenzen von Experten

### 4.1. Permutationssymmetrien von SwiGLU, optimaler Sinkhorn-Transport und Unterdrückung von Parameterkonflikten

Beim Zusammenführen von Experten innerhalb einer MoE-Schicht oder bei der Integration eines transferierten Experten in ein residentes Modul stößt die direkte lineare Mittelung der Matrizen $\bar{\theta} = \sum_i \omega_i \theta_i$ auf eine Energiebarriere der Verlustlandschaft, die durch die **Permutationssymmetrie der Zwischenneuronen** verursacht wird: Eine Permutation der verborgenen Kanäle der Dimension $d_{\text{ff}}$ erzeugt ein funktional identisches Netz an einem anderen Punkt des Gewichtsraums. Zur Kontrolle der Annäherung oder des Kollapses von Expertenrepräsentationen während des Trainings und der Kompression wird die zentrierte Kernel-Ausrichtung (`Centered Kernel Alignment`, `CKA`) verwendet: $\operatorname{CKA}(K, L) = \frac{\operatorname{tr}(K H L H)}{\sqrt{\operatorname{tr}(K H K H)\operatorname{tr}(L H L H)}}$ mit der Zentrierungsmatrix $H_n = I_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$ (in `SimSMoE` verhindert die Minimierung der CKA-Ähnlichkeit zwischen Experten mit einem Projektionskopf der Dimension $\sim N$ den Repräsentationskollaps bereits in der Trainingsphase).

In einem Drei-Matrizen-SwiGLU-Experten erlegt die elementweise Multiplikation $\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)$ der Symmetriegruppe eine strenge strukturelle Nebenbedingung auf: Eine Transformation durch eine Permutationsmatrix $P \in \Pi_{d_{\text{ff}}}$ ($P^\top P = P P^\top = I_{d_{\text{ff}}}$) erhält die Ausgabe des Experten für alle $x \in \mathbb{R}^d$ genau dann unverändert, wenn die Zeilen der Matrizen $W_{\text{gate}}$ und $W_{\text{up}}$ mit **derselben Matrix $P$** und die Spalten der Matrix $W_{\text{down}}$ mit der transponierten Matrix $P^\top$ permutiert werden:

$\widetilde{W}_{\text{gate}}^{(B)} = P W_{\text{gate}}^{(B)}, \qquad \widetilde{W}_{\text{up}}^{(B)} = P W_{\text{up}}^{(B)}, \qquad \widetilde{W}_{\text{down}}^{(B)} = W_{\text{down}}^{(B)} P^\top \implies E_{\widetilde{B}}(x) \equiv E_B(x)$Die Synchronisierung der Neuronen des Experten $B$ relativ zum dominierenden Zentroid $A$ (der Mechanismus `Git Re-Basin`, adaptiert für MoE in `MC-SMoE`, `HC-SMoE` und erweitert in `REAM`, Preprint `arXiv:2604.04356`) lässt sich auf ein lineares Zuordnungsproblem (LAP) zurückführen, das die Spur der Summe aus Gewichts- und Aktivierungsskalarprodukten mittels des Ungarischen Algorithmus maximiert:

$P^\star = \arg\max_{P \in \Pi_{d_{\text{ff}}}} \operatorname{tr}\!\Big( P^\top \big[ W_{\text{gate}}^{(A)} W_{\text{gate}}^{(B)\top} + W_{\text{up}}^{(A)} W_{\text{up}}^{(B)\top} + W_{\text{down}}^{(A)\top} W_{\text{down}}^{(B)} + \lambda_{\text{act}} C_{\text{act}}(A, B) \big] \Big)$Im Algorithmus `REAM` stützt sich die Gruppierung der Experten vor der Ausrichtung auf die Summe aus der Ähnlichkeit der Router-Logit-Profile und der Ähnlichkeit der gewichteten Expertenausgaben $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$, während die Kombination der Aktivierungs- ($C_{\text{act}}$) und Gewichtskostenmatrix ($C_{\text{weight}}$) bei der Permutationssuche die Zuordnung selten aktivierter Kanäle regularisiert. Wenn die eineindeutige Zuordnung der Kanäle durch Merkmalsdrift gestört ist, wird die harte Permutation zu einem weichen Plan des **optimalen Sinkhorn-Knopp-Transports** (`Sinkhorn Re-Basin`, `OTFusion`, `Transformer Fusion with OT`) relaxiert: Die iterative Zeilen- und Spaltennormierung des Gibbs-Kerns $\exp(-C / \lambda_{\text{sinkhorn}})$ konstruiert eine doppelt stochastische Transportkarte $T$, die für $\lambda_{\text{sinkhorn}} \to 0$ in eine exakte Permutation übergeht. Beim Zusammenführen vollständiger Transformer-Blöcke werden die Transportkarten an den Residualverbindungen durch eine Linearkombination $T_{\text{out}}^{(l)} = (1 - \operatorname{diag}(\gamma^{(l)})) T_{\text{incoming}} + T_{\text{residual}}^{(l)} \operatorname{diag}(\gamma^{(l)})$ aufeinander abgestimmt, wobei die Zweiggewichte $\gamma_i^{(l)}$ anhand der $L_1$-Normen der Aktivierungen des Ankermodells geschätzt werden.

Selbst nach der Permutationsausrichtung leidet die direkte Mittelung der Gewichte unter Konflikten gegensätzlich ausgerichteter Parameter, zu deren Behebung in den Jahren 2025–2026 vier spezialisierte Verfahren entwickelt wurden. Erstens modelliert der Algorithmus `PuzzleMoE` (`arXiv:2511.04805`) die Expertengewichte durch zentrierte Gauß-Verteilungen $w_i \sim \mathcal{N}(0, \sigma_i^2)$ (wobei die Wahrscheinlichkeit der relativen Nähe eines Elementpaars analytisch durch $\frac{2}{\pi}\arctan(\frac{1+\tau_{\text{sim}}}{1-\tau_{\text{sim}}}) - \frac{2}{\pi}\arctan(\frac{1-\tau_{\text{sim}}}{1+\tau_{\text{sim}}})$ ausgedrückt wird) und bildet eine elementweise Fusionsmaske anhand der Ähnlichkeit von Vorzeichen/Amplituden und der Aktivierungsrelevanz: Bei 50% Sparsity hält dies die durchschnittliche Genauigkeit von `Mixtral-8x7B` auf einem Niveau von **72.6%** gegenüber **63.8%** bei `HC-SMoE`, und bei `DeepSeek-MoE-16B` bleibt die `WikiText`-Perplexität bei **6.88** gegenüber **89.94** bei `HC-SMoE` und **13.71** bei der Subraum-Fusion `Sub-MoE`. Zweitens richten die krümmungsorientierte Fusion `CAMEx` (`arXiv:2502.18821`) und das Verfahren der Nash-Verhandlungslösung `NAMEx` (ICLR 2026) die Expertenaktualisierungen an der Geometrie des natürlichen Gradienten aus und lösen Domänenkonflikte als kooperatives Verhandlungsspiel mit komplexem schichtübergreifendem Impuls. Drittens nähert ein exponentieller gleitender Durchschnitt `EMA`, der während der Trainingsphase ausschließlich auf die aktuell aktiven Top-$k$-Experten angewendet wird (`PPEM`/`KDEM`, NeurIPS 2025), zusammenarbeitende Teilnetze bereits vorab im Parameterraum an, ohne die Vielfalt des gesamten Pools zu verlieren. Viertens berechnet das **sequentielle schichtweise Zusammenführen (`Sequential Merging` in `REAM`)** die Vorwärtsdurchläufe der Modellaktivierungen nach der Kompression jeder einzelnen Schicht $\ell$ neu und beseitigt so den Effekt veralteter Statistiken für Schicht $\ell + 1$: Das Deaktivieren dieser Neuberechnung senkt bei `Qwen3-Coder-Next` den durchschnittlichen generativen Score unmittelbar von 72.9 auf 69.0 (-3.9 Prozentpunkte).

### 4.2. Synchronisierung der Aktivierungsfrequenzen und die Regel der trainierten Skala (Trained Scale Rule)

Die Abstimmung der Gewichtsmatrizen muss durch eine Synchronisierung der **Aktivierungsfrequenzen und der Amplitudenskala der Gates** ergänzt werden, deren Verletzung selbst bei fehlerfrei ausgerichteten Teilnetzen zu einer Degradation führt. Bei der parametrischen Fusion eines Clusters $G_j$ werden die Expertengewichte proportional zu ihren empirischen Aktivierungsfrequenzen $f_i$ auf der Kalibrierungsstichprobe ($\hat{\theta}_j = \sum_{i \in G_j} f_i \tilde{\theta}_i / \sum_{i \in G_j} f_i$ in `M-SMoE` und `PRIME`) oder gemäß der exponentiellen Ähnlichkeit zum Zentroid (`C-Prune`) aggregiert. In der ganzzahligen Optimierung von `PRIME` fungiert die Gewichtung der Distanzmatrix mit den Frequenzen $f_i$ als struktureller Stabilisator: Hochfrequente Experten erhalten eine hohe Verschiebungsstrafe und werden automatisch als Ankerzentroide festgelegt, während das Ersetzen von $f_i$ durch Einheitsgewichte bei der Kompression auf K = 96 die Genauigkeit bei MCQA von 70.46% auf 66.77% und bei der Codegenerierung von 82.49% auf 79.98% fallen lässt.

Als zentraler Mechanismus zur Synchronisierung der Amplituden zwischen dem Expertenzweig und der Residualverbindung $o = h + \sum_{i \in S} g_i y_i$ fungiert die **Regel der trainierten Skala (`Trained Scale Rule`)**, die unabhängig in zwei November-Arbeiten des Jahres 2026 (`arXiv:2611.05804` und `arXiv:2610.41366`) begründet wurde. Die optimale Gate-Skala der verbleibenden Experten $j \in S$ nach dem Entfernen der Teilmenge $D_{\text{off}}$ muss exakt der Normierungsregel entsprechen, die beim Pretraining des Modells galt. Bei *nicht normierten* Modellen (`OLMoE`, `DeepSeek-V2-Lite`), die mit Rohwahrscheinlichkeiten $g_i = p_i$ und einer Zweigsumme $m_T = \sum_{i \in T} p_i < 1$ trainiert wurden, muss die nicht normierte Skala `Keep` ($g_j^{\text{keep}} = p_j$) beibehalten werden: Der Versuch, die Gewichte der verbleibenden Experten auf eins umzunormieren (`Renorm`, $g_j \leftarrow \frac{g_j}{m_T - m_D}$ oder $\frac{p_j}{1 - P_{\text{pruned}}}$), multipliziert den Expertenzweig mit einem künstlichen Verstärkungsfaktor $A_\gamma > 1$ und zerstört das Gleichgewicht mit dem Vektor $h$. Bei `DeepSeek-V2-Lite` ergibt die Beibehaltung der Skala (Einfrieren von $\beta$) bei 50% Deaktivierung eine Perplexität von **17.21**, während eine Umnormierung ($\gamma$) eine Explosion der Perplexität auf **258 621.64** verursacht; beim Rerouting liegt `Keep` um **+4.67 Prozentpunkte** bei 50% und um **+8.47 Prozentpunkte** bei 75% Pruning vorn (und bei `OLMoE` ergibt die Beibehaltung der Trainingsregel bei einer Einengung der aktiven Breite vom trainierten k = 8 auf k = 2 eine PPL von 55.66 und einen MMLU von 36.3% gegenüber einer PPL von **105 420** und einem MMLU von 25.7% bei Umnormierung). Spiegelbildlich dazu schwächt bei *normierten* Modellen (`Qwen3`, `Granite`, dem Sigmoid-Modell `Moonlight` mit $c = 2.446$), die mit einer festen Gewichtssumme der aktiven Menge trainiert wurden, der Verzicht auf eine Umnormierung über die neue verbleibende Menge $S$ ($g_j^{\text{renorm}} = c \frac{p_j}{\sum_{e \in S} p_e}$) den FFN-Zweig künstlich ab und senkt die Genauigkeit um 1.60–2.08 Prozentpunkte. Bei einer dynamischen Reduzierung der Anzahl berechneter FFNs vom trainierten $k$ auf $k_1 < k$ in normierten feingranularen Modellen (`arXiv:2609.04575`) bleibt die exakte trainierte Skala hingegen erhalten, indem die Wahrscheinlichkeiten der $k_1$ berechneten Experten durch die Summe der Top-$k_2$-Wahrscheinlichkeiten ($k_2 = k$) des Routers dividiert werden, die ohne Ausführung der verworfenen FFNs verfügbar sind.

Zwei zusätzliche Frequenzsynchronisationsschleifen wirken in Systemen mit heterogener Breite und geräteübergreifender Verteilung. In der heterogenen Architektur `HMoE` (`arXiv:2408.10681`), bei der Experten derselben Schicht unterschiedliche verborgene Dimensionen $h_{\text{ffn},i}$ aufweisen, verhindert der Standard-Balancing-Verlust nicht die Verschiebung der Frequenzen hin zu großen Experten mit höherer Kapazität. Das Hinzufügen einer Strafe für die Parametergröße (`Parameter Penalty Loss`), welche die Aktivierungsfrequenz eines Experten mit seiner mittleren Dimension $M_i$ gewichtet, synchronisiert die Aufruffrequenz mit den Rechenkosten: Kleine Experten (Breite 2304) bedienen nun hochfrequente Funktionswörter, mittlere (3328–3840) den Fachwortschatz und große (5376) komplexe Morpheme sowie schwierige Aufgaben (wobei der Anteil aktiver Parameter von 20.23% auf `ARC-Easy` auf 21.09% auf `ARC-Challenge` steigt). Auf Systemebene der Inferenz unter Speicherbeschränkungen berücksichtigen die Arbeiten `MatMoE` (`arXiv:2611.01704`), `Fate` (`arXiv:2502.12224`) und `MoE-SpAc` (`arXiv:2603.09983`) die zeitliche Nichtstationarität der Expertenfrequenzen: Die verschachtelte Bitbreiten-Umschaltung der Quantisierung von `MatMoE` erzielt +4.0...18.3% Genauigkeit gegenüber einer statischen Offline-Bitbreitenverteilung, das schichtübergreifende Prefetching von `Fate` sagt die benötigten Experten mit 97.15% Genauigkeit voraus (Cache-Hit-Rate 99.08%, Beschleunigung bis zu 4.1×), der spekulative Frequenzverschiebungsdetektor $\Delta_{i,t} = f_{i,t} - f_{i,t-1}$ in `MoE-SpAc` beschleunigt die Inferenz im Durchschnitt um den Faktor 4.04, und bei drahtloser verteilter Inferenz nach dem Prinzip „ein Experte pro Gerät“ (`AirMoE`, `arXiv:2608.22932`) ermöglicht die Offline-Synchronisierung der schichtweisen Mittelwerte und Varianzen der Expertenausgaben ($\mathbb{E}[s_m] = 0$, Einheitsvarianz) die direkte Überlagerung der Expertensignale im Funkkanal bei Symbolsynchronisierung mittels `timing advance`.
## Kapitel 5. Konfiguration, Chirurgie und Kalibrierung von Routern

### 5.1. Trainingsfreie semantische Initialisierung und algebraische Chirurgie von Routern

Beim Zusammenbau eines neuen MoE-Modells aus dichten Checkpoints oder bei der Modifikation der Expertenzusammensetzung bestimmt die Konfiguration der Router-Matrix $W_r \in \mathbb{R}^{N \times d}$, ob Token in die entsprechenden spezialisierten Teilnetze gelangen. Gemäß der `MergeKit`-Dokumentation und der Analyse der Implementierung `mergekit/moe/router.py` (`get_gate_params`) werden beim trainingsfreien Zusammenbau von `FrankenMoE` drei Gate-Initialisierungsmodi angewendet:

- **Schichtweise semantische Initialisierung über verborgene Zustände (`gate_mode: "hidden"`, Standardmodus)**: Demonstrative positive (`positive_prompts`) und optionale negative (`negative_prompts`) Anfragen jedes Experten mit vorangestelltem `bos_token` werden durch das Basismodell geleitet (die Flags `--load-in-8bit` und `--load-in-4bit` werden unterstützt), aus `output.hidden_states[:-1]` werden die schichtweisen Repräsentationen extrahiert und über die Sequenzlänge gemittelt (`hidden_avg`). Zur Schärfung der Selektivität wird vom Vektor der positiven Prompts schichtweise der Vektor der negativen Prompts subtrahiert, wonach der Zentroid bezüglich der $L_2$-Norm normalisiert wird: $w_{r,l,i} = (\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}) / \|\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}\|_2$, und die Prozedur `warn_degenerate_gates` prüft die Konditionszahl der Matrix jeder Schicht über `torch.linalg.cond` und gibt bei einem Wert über **5** eine Warnung vor einer Routing-Degeneration aus.
- **Embedding-Initialisierung (`gate_mode: "cheap_embed"`)**: Mittelt und $L_2$-normalisiert ausschließlich die Vektoren der Eingabeschicht der Token-Embeddings und repliziert eine identische Router-Matrix auf alle Transformer-Schichten; erfordert keinen Forward-Pass des Modells und keine GPU, ist jedoch `"hidden"` aufgrund der Rotation der Repräsentationsbasis mit zunehmender Tiefe unterlegen.
- **Stochastische Initialisierung (`gate_mode: "random"`)**: Füllt $W_r$ mit Gaußschem Rauschen `torch.randn` (oder gleichverteilt auf $[-\sqrt{1/d}, +\sqrt{1/d}]$) für das anschließende Gradiententraining beim spärlichen Upcycling.

Bei der **Chirurgie eines trainierten Routers** nach der Komprimierung des Pools von $N$ auf $K$ Experten unterscheiden sich die Operationen auf den Zeilen von $W_r$ je nachdem, ob gelöscht oder zusammengeführt wird. Beim reinen Pruning werden die Zeilen der entfernten Experten $i \in P$ aus der Matrix $W_r$ herausgeschnitten (unter Einhaltung der in Kapitel 4.2 beschriebenen Skalierungsregel). Bei der Zusammenführung von Clustern $G_1, \dots, G_K$ muss die Wahrscheinlichkeitsmasse des zusammengeführten Experten $j$ jedoch gleich der Summe der Wahrscheinlichkeiten aller in ihn eingegangenen Experten sein: $q_j(h) = \sum_{i \in G_j} p_i^{\text{surv}}(h)$, was im Logit-Raum der nichtlinearen Funktion $\tilde{l}_j(h) = \log \sum_{i \in G_j} \exp(w_i^\top h)$ entspricht und sich durch einfache Mittelung der Router-Zeilen nicht reproduzieren lässt. Im Algorithmus `PRIME` wird die komprimierte lineare Router-Matrix $W'_r \in \mathbb{R}^{K \times d}$ offline in geschlossener Form über Ridge-Regression auf Kalibrierungs-Hidden-States $H \in \mathbb{R}^{T \times d}$ und Ziel-Gruppenlogits $\tilde{Z} \in \mathbb{R}^{T \times K}$ ohne Backpropagation rekonstruiert, wodurch das Standardformat der Router-Matrizen in Hugging-Face-Checkpoints erhalten bleibt:

$W'_r = \arg\min_{W \in \mathbb{R}^{K \times d}} \|H W^\top - \tilde{Z}\|_F^2 + \lambda_r \|W\|_F^2 = \tilde{Z}^\top H \left(H^\top H + \lambda_r I_d\right)^{-1}$

Ein analoges Nichtlinearitätsproblem tritt bei der Zusammenführung mehrerer feinabgestimmter MoE-Modelle (`Weight Averaging`, `TIES`, `DARE`, `WUDI`, `Fisher`, `RegMean`) auf, bei der eine lineare Interpolation der Router-Matrizen $W_1, \dots, W_D$ die Logik der Expertenauswahl zerstört (*routing breakdown*). Die Methode der **Hesseschen Router-Kalibrierung (`HARC`, Preprint `arXiv:2606.03391`)** minimiert die Summe der erwarteten KL-Divergenzen $\sum_{i=1}^D \mathbb{E}_{x \sim \mathcal{D}_i}[\operatorname{KL}(r_i(x) \parallel r_m(x; W_m))]$, indem sie diese durch eine quadratische Taylor-Form mit der empirischen Fisher-Informationsmatrix $\Sigma_i = \mathbb{E}_{x \sim \mathcal{D}_i}[H_i \otimes (x x^\top)]$ und einer diagonalen Regularisierung des Rangdefizits $\Sigma_{\text{reg},i} = \alpha \Sigma_i + (1 - \alpha)\operatorname{diag}(\Sigma_i)$ approximiert. Unter Verwendung der Kronecker-Produkt-Identität $(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(B X A^\top)$ löst `HARC` das lineare Gleichungssystem $\left(\sum_{i=1}^D \Sigma_{\text{reg},i}\right) w_m = \sum_{i=1}^D \Sigma_{\text{reg},i} w_i$ mittels des Verfahrens der konjugierten Gradienten (CG), ohne eine Matrix der Größe $Kd \times Kd$ zu materialisieren, reduziert dadurch die Speicherkomplexität von $\mathcal{O}(K^2 d^2)$ auf lineares $\mathcal{O}(Kd)$ und steigert konsistent die Genauigkeit aller sechs Zusammenführungsmethoden bei mathematischen und Code-Modellen von `OLMoE`.

### 5.2. Dynamische Lastbalancierung ohne Hilfsverluste: PID-Regler, Mikro-Biases und RL-Trajektorien

Beim Training, Upcycling und Fine-Tuning von MoE-Architekturen erzeugt der klassische Hilfsverlust zur Lastbalancierung $\mathcal{L}_{\text{bal}} = \alpha N_r \sum_{i=1}^{N_r} f_i P_i$ (ergänzt um den Logit-Magnituden-Stabilisator `router z-loss` mit einem Gewicht von $3.5 \times 10^{-6}$) einen unauflösbaren Gradientenkonflikt mit der eigentlichen Sprachaufgabe. Die von Wang et al. (`arXiv:2408.15664`) eingeführte Strategie der **hilfsverlustfreien Lastbalancierung (`Auxiliary-Loss-Free Load Balancing`, ALF-LB)**, die in `DeepSeek-V3/V4`, `GLM-5`, `MiniMax-M2`, `Kimi K`, `Ling` und `Trinity` zum Standard geworden ist, verlagert die Frequenzsteuerung aus dem Gradientengraphen heraus in einen nicht trainierbaren Puffer-Bias-Vektor `e_score_correction_bias` $\mathbf{b} \in \mathbb{R}^{N_r}$, der ausschließlich innerhalb des Operators $\operatorname{TopK}(s_i + b_i)$ zu den Affinitätswerten addiert wird.

Aus Sicht der Regelungstechnik stellt die grundlegende Vorzeichenregel von `DeepSeek-V3` ($\mathbf{b}^{(t+1)} = \mathbf{b}^{(t)} + \eta \operatorname{sign}(\mathbf{e}^{(t)})$, $\eta = 0.001$, wobei der normierte Lastfehler $e_i^{(t)} = \frac{\bar{n}^{(t)} - n_i^{(t)}}{\bar{n}^{(t)}}$ ist) einen reinen Integralregler mit fester Schrittweite dar: Er unterscheidet nicht nach der Größe des Fehlers, reagiert langsam auf anfängliche Ausreißer und neigt in der Nähe des Gleichgewichts zum Überschwingen. Bei einem Modell mit 18.9B Parametern und 768 Experten (120 Mrd. Token) erreicht die Spitzenüberlastung `MaxVio` bei einer Sparsity von Top-3 aus 768 mit der Vorzeichenmethode **211.19** (bei Top-5 sind es 115.82, bei Top-10 sind es 69.07). Der vereinheitlichte PID-Ansatz **`ID Balancing`** (`arXiv:2609.39137`, Oktober 2026) ersetzt den Vorzeichenschritt durch einen amplitudenproportionalen Integralterm $K_i e_i^{(t)}$ und fügt einen gegateten Differentialterm für Verschlechterung $K_d g_i^{(t)} \Delta e_i^{(t)}$ hinzu (der nur bei wachsendem Ungleichgewicht $e_i^{(t-1)} \Delta e_i^{(t)} > 0$ aktiv wird), wobei der mittlere Bias auf null zentriert wird:

$\Delta e_i^{(t)} = e_i^{(t)} - e_i^{(t-1)}, \quad g_i^{(t)} = \mathbb{1}\!\left[e_i^{(t-1)} \Delta e_i^{(t)} > 0\right], \quad \tilde{b}_i^{(t+1)} = b_i^{(t)} + K_i e_i^{(t)} + K_d g_i^{(t)} \Delta e_i^{(t)}, \quad b_i^{(t+1)} = \tilde{b}_i^{(t+1)} - \frac{1}{N_r}\sum_{j=1}^{N_r} \tilde{b}_j^{(t+1)}$

`ID Balancing` senkt den Spitzenwert von `MaxVio` bei Top-3/768 um mehr als das 13-Fache — von 211.19 auf **15.33** (und auf die Hälfte des Quantilreglers mit 31.11) — und hält `MaxVio` bei der Skalierung des Modells von 18.9B auf **69.9B** Parameter nahezu konstant (**8.36 → 7.79** gegenüber einem Sprung auf 75.04 bei den Basisschemata). Im Pretraining im 120B-Maßstab (460 Experten, `arXiv:2606.07404`) wird die Stabilität zusätzlich durch einen Dreizonen-Regler mit quadratischer Verstärkung außerhalb des Ziellastbandes (`MOE_EXPERT_CAP_HI` = 0.003–0.005) sowie durch eine im Vergleich zu den Experten um den Faktor 10–100 verlangsamte Lernrate des Routers (`0.01` im Pretraining und `0.1` im SFT) erhöht.

Das zweite dynamische Problem von ALF-LB ist in den **flachen Schichten des Transformers** lokalisiert (`Findings of EMNLP 2026`): Aufgrund der hohen Homogenität der Eingaberepräsentationen sind die Abstände zwischen den Router-Logits in frühen Schichten eng, sodass die Anwendung des auf Basis der Statistik des vorherigen Schritts $t - 1$ berechneten Bias $b^t$ auf die bereits aktualisierten Gewichte $W_t$ eine Verzögerung erzeugt und fast **60% Routing-Divergenz** gegenüber dem vorausschauenden Bias $b^{t+1}$ verursacht. Der Dual-Bias-Algorithmus **`DLB` (Dual-Bias Load Balancing)** zerlegt den effektiven Bias in $b_{\text{eff}}^{t,m} = b_g^t + \Delta b_m^t$, wobei der globale Bias $b_g^t$ einmal pro Gradientenschritt und das Mikro-Residuum $\Delta b_m^t$ online nach jedem Mikro-Batch $m$ bei fixierten Gewichten $W_t$ ohne zusätzliche Modell-Durchläufe aktualisiert wird. In den Phasen des Fine-Tunings eines fertigen Modells kommen hingegen spezialisierte Routing-Fixierer zum Einsatz: Beim SFT verhindert eine weiche Verankerung der Router-Logits am Basismodell (`RPB`, `arXiv:2609.08115`, während der Evaluation abschaltbar) eine Degradation der Spezialisierung und steigert die Genauigkeit auf `math20k` von 20.61% (bei erneuter Aktivierung von LBL) auf **28.27%** sowie auf `coding20k` von 33.95% auf **39.59%**; beim Reinforcement Learning (RL) zeichnen die Routing-Replay-Algorithmen `R3` (eingesetzt in `GigaChat 4`) und `PR2` (`arXiv:2606.03391` / MoE-RL-Register) die während der Generierung ausgewählten Experten auf und erzwingen deren Wiederholung beim Policy-Update-Schritt, wodurch die numerische Desynchronisation zwischen Sampling- und Trainings-Engines beseitigt wird.

### 5.3. Post-Kompressions-Kalibrierung des Routers und systemseitiges Parallelitäts-Dispatching

In der Literatur des Jahres 2026 wurde intensiv diskutiert, ob es nach dem Entfernen oder Zusammenführen von Experten ausreicht, lediglich die Router-Parameter zu kalibrieren. Einerseits zeigten Hyun und Do (`arXiv:2603.02217`), dass die Überlappung der Top-8-Experten vor und nach der Komprimierung monoton mit der Netztiefe abnimmt, und schlugen eine leichtgewichtige Destillation `Router KD` bei eingefrorenen Experten vor, wobei sie deren erhöhten Nutzen bei feinkörnigen Modellen (`Qwen3-30B-A3B-Instruct`) im Vergleich zu grobkörnigen (`Mixtral-8x7B-Instruct`) hervorhoben. Andererseits erklärten eine strikte Zerlegung des Ausgangsresiduums sowie eine großangelegte, ressourcennormierte Studie über 28 Benchmarks und 12 Komprimierungskonfigurationen (EMNLP 2026) die fundamentale Grenze der alleinigen Abstimmung des Routers. Wenn $S$ und $S'$ die aktiven Top-$k$-Mengen der ursprünglichen bzw. komprimierten Schicht bezeichnen, $T = S \cap S'$ deren Schnittmenge, $D = S \setminus S'$ die verlorenen und $R = S' \setminus S$ die ersetzenden Experten sind, zerfällt der Schichtfehler in zwei Terme:

$y_{\text{orig}}(x) - y_{\text{pruned}}^{\text{common}}(x) = \underbrace{\sum_{i \in T} \left(\tilde{g}_i^{o,S}(x) - \tilde{g}_i^{p,S'}(x)\right) E_i(x)}_{e_{\text{route}}^p \;\text{(Verschiebung der Mischgewichte)}} + \underbrace{\sum_{i \in D} \tilde{g}_i^{o,S}(x) E_i(x) - \sum_{j \in R} \tilde{g}_j^{p,S'}(x) E_j(x)}_{e_{\text{path}}^p \;\text{(Verzerrung des Expertenpfads)}}$

Das alleinige Training des Routers (`Router-Only FT`, `Router-Only KD`, `DRLM`) verringert $e_{\text{route}}^p$ und verschiebt die Auswahlgrenzen, ist jedoch bei eingefrorenen Expertenmatrizen nicht in der Lage, $e_{\text{path}}^p$ zu kompensieren, weshalb es bei einem Budget von 1024 `C4`-Beispielen lediglich **+0.13 Prozentpunkte** (`Router-Only FT`), **+0.08 Prozentpunkte** (`Router-Only KD`) und **-0.08 Prozentpunkte** (`DRLM`) liefert. Im selben Budget gewinnt ein reguläres sprachliches Fine-Tuning aller verbleibenden Parameter ohne Teacher (`Full FT`) **+2.78 Prozentpunkte** in 0.213 effektiven GPU-Stunden und 93.7 GiB·h Speicher zurück (und bei 3000 `C4`-Beispielen über 1 Epoche **+3.49 Prozentpunkte**, womit **37.3%** der Komprimierungsverluste geschlossen werden, einschließlich **+9.2 Prozentpunkten** bei CoT-Argumentationsketten und **+4.6 Prozentpunkten** bei MCQA), übertrifft damit die Online-Destillation mit Teacher `Full KD` (+1.77 Prozentpunkte bei 177.2 GiB·h) und bewahrt die Rangfolge der Strategien beim Wechsel der Kalibrierungsdomäne auf `OpenR1-Math` (Spearman-Korrelation 0.973).

In produktiven Trainings- und Serving-Systemen (`NVIDIA Megatron-Core v0.15`, `DeepSpeed-MoE`, `vLLM`) wird die Arbeit des Routers mit vier Systemmechanismen integriert. Erstens erfolgt bei Verwendung eines harten Experten-Kapazitätsfaktors $\text{capacity} = \frac{\text{num\_tokens\_per\_rank} \times \text{topk} \times \text{capacity\_factor}}{\text{num\_experts}}$ das Verwerfen überlaufender Token vor der Inter-Prozessor-Kommunikation nach der Richtlinie minimaler Wahrscheinlichkeiten `--moe-token-drop-policy probs`; für moderne feinkörnige Architekturen hat sich jedoch das **verlustfreie Dispatching (dropless MoE)** über die Backends `DeepEP` (knotenübergreifende Kommunikation mit Deduplizierung von Token) und `HybridEP` (innerhalb einer Multi-Node-NVLink-Domäne) mit Permutations-Fusion `--moe-permute-fusion` sowie Überlappung der Berechnung des gemeinsamen Experten mit der `All-to-All`-Kommunikation (`--moe-shared-expert-overlap`) als Standard etabliert. Zweitens entkoppelt die Technologie der **Parallelitätsfaltung (`MoE Parallel Folding`)** die parallelen Attention-Gruppen von den MoE-Gruppen: Hohe Tensor- (TP) und Kontext-Parallelität (CP) wird auf Langkontext-Attention angewendet, während feinkörnige Experten (Breite 640–768, bei der TP-Overhead unrentabel ist) mit `TP = 1` im gruppierten Kernel `TEGroupedMLP` bei reiner Experten-Parallelität (EP) ausgeführt werden, wodurch die Gruppen `CP` und `EP` in eine einzige NVLink-Domäne gefaltet werden und die Mindestanzahl an GPUs für die Konfiguration `(CP=8, EP=8)` von 64 auf 8 Beschleuniger sinkt. In der Inferenzphase in `vLLM` (v0.28.0) gibt die physische Reduktion der Experten von `Qwen3-30B-A3B` von 128 auf 96 auf einem einzelnen A800-80GB-Beschleuniger 13.50 GiB Gewichtsspeicher frei (von 56.93 auf 43.43 GiB), die der PagedAttention-Manager automatisch dem KV-Cache zuweist (wodurch dieser von 121 968 auf 268 400 Token erweitert wird, Faktor 2.20×) und die Ende-zu-Ende-Generierung um den Faktor **1.74** beschleunigt.

## Anhang A. Architektur- und Analysediagramme sowie Entscheidungsmatrizen

Unten sind das domänenübergreifende Diagramm der Genauigkeitsprofile beim Pruning des überdispersen Modells `gpt-oss-20B` (das die Diskrepanz zwischen Perplexität und dem Erhalt enger Fachkompetenzen veranschaulicht) sowie die zusammenfassende Engineering-Matrix zur Auswahl von Mechanismen unter Zielbeschränkungen dargestellt.

Die nachfolgende zusammenfassende Matrix der Engineering-Entscheidungen stellt praktische MoE-Transformationsszenarien den optimalen Mechanismen für Auswahl, Synchronisation und Router-Konfiguration gegenüber.

| Engineering-Szenario und Einschränkungen | Optimaler Auswahl- / Transfermechanismus | Protokoll zur Gewichts- und Frequenzsynchronisation | Router-Konfiguration / -Chirurgie | Erwarteter Effekt und zentrales Risiko |
| --- | --- | --- | --- | --- |
| **Universelle Speicherkomprimierung um 25–50% ohne Fine-Tuning** (feinkörniges MoE, gemischter Traffic) | Pruning `MAN`/`MSAN` (task-agnostic) + schichtweises Entropie-Budget `SPARE` oder ILP `PRIME` | Einhaltung der `Trained Scale Rule` (`Keep` für `Raw`-Modelle, `Renorm` für normalisierte Modelle); Frequenzverankerung der Zentroide $f_i$ | Herausschneiden der Router-Zeilen für entfernte Slots; für zusammengeführte Cluster — Ridge-Rekonstruktion `LogSumExp` (`PRIME`) | -23.7% Gewichts-VRAM, 2.20× KV-Cache, 1.74× Durchsatz in vLLM; Risiko: Eine Verletzung der Skalierungsregel verschlechtert die PPL um mehr als das 10 000-Fache. |
| **Extreme Komprimierung um 60–75%** (Code, Mathematik, CoT-Reasoning) | Kontinuierliche Relaxation `OptEP` + schichtweise Gewichtungsaktualisierung `EWU` oder `DPMA` | Sequentielle schichtweise Neuberechnung der Aktivierungen (`Sequential`); bei 75% in 2/4-Bit — Wiederherstellung von 2 Experten/Schicht + Rang-8-Adapter | Einfrieren des Routers bei `EWU` oder `Full FT` auf 1024–3000 Beispielen (`C4`) unter Beibehaltung der Gate-Skalierung | Erhalt von 90.2–97.0% Genauigkeit auf `MATH-500`; Risiko: Ohne Adapter entstehen bei 75% Pruning wörtliche CoT-Wiederholungsschleifen. |
| **Pruning eines überdispersen Modells** (trainiert mit hohem $\lambda_{\text{aux}} \ge 0.1$, Entropie >80%) | Minimax-domänenspezifische Neugewichtung der Scores `MESA` auf Multi-Domänen-Kalibrierung | Verzicht auf die Orientierung an der `WikiText-2`-Perplexität (PPL korreliert nicht mit der Genauigkeit); Beibehaltung der trainierten Normalisierung | Statisches Entfernen der abgeschnittenen Router-Zeilen ohne gradientenbasiertes Fine-Tuning | Schutz aller Domänen (`GPQA` 65.48%, `GSM8K` 92.87%); Risiko: Globale Metriken lassen den Bereich Naturwissenschaften um ~18 Prozentpunkte einbrechen. |
| **Zusammenbau eines einheitlichen MoE aus mehreren domänenspezifischen dichten Modellen gleicher Breite** | `MixtureKit BTX` (nahe Donoren derselben Basis) oder `BTS` (entfernte eingefrorene Donoren) | Zusammenführung der Attention- und Embedding-Schichten mittels `DARE` oder `TIES` statt einfacher Mittelung (+6.9–9.7% Genauigkeit) | Ohne Training: `mergekit-moe` `hidden` ($L_2$-Differenz der Prompts, Kontrolle $\operatorname{cond}(W_r) \le 5$); beim Zusammenführen von MoE — `HARC` CG | Konsolidierung von Fähigkeiten ohne vollständiges Pretraining; Risiko: Kollineare Prompts ($\operatorname{cond} > 5$) führen zur Gate-Degeneration. |
| **Konvertierung MoE → Dichtes Modell** (für Edge/NPU ohne dynamisches Routing) | Reine Auswahl der Top-$k$-Experten gemäß `DO-ACP` ($\log\det$ der Gram-Matrix) ohne Gewichtsmittelung | Konkatenation zu $d_{\text{dense}} = k \cdot d_{\text{expert}}$ + Skalierung der Matrizen $W_{\text{down}}$ auf die mittlere Gate-Skala des Teachers | Vollständiges Entfernen des Routers; direkte KL-Destillation vom MoE-Teacher auf ~4 Mrd. Token | +6.3 Prozentpunkte Genauigkeit und 1.6× schnelleres Training als beim dichten Pruning `Minitron`. |
| **Architekturübergreifender Transfer eines Experten / Task-Vektors** ($d_A \neq d_B$, $L_A \neq L_B$, unterschiedliche Aktivierungen) | Halborthogonaler Procrustes-Transport `THESEUS` (für $\tau_A$) oder zweistufiges `BDC-Merge` / OT | Dünne SVD der Kreuzkovarianz gepaarter Aktivierungen (`P1`/`P2`, Normerhalt bei $d_A \le d_B$); Skalierung $\kappa \approx 1.702$ für GELU↔SiLU | Audit auf Unterschieben eines fremden Donors (*wrong-task swap*); bei Einpflanzung in ein MoE — Null-Gate `Gate-FP` + kurze Adaptation | Korrekter Transfer zwischen unterschiedlichen Breiten und Tiefen; Risiko: Ein statischer `P0`-Transfer ohne Aktivierungen überträgt kein Donorsignal. |
| **Pretraining / Upcycling eines großen Pools** (128–768 Experten, Schutz vor Kollaps und EP-Überlastungen) | Shard-Segmentierung + `Virtual Group Init` (für Dense→MoE) oder gradientenbasiertes `Expert Upcycling` | Sigmoid-Affinitätswerte + `router z-loss` ($3.5 \times 10^{-6}$) + `Parameter Penalty` bei unterschiedlichen Expertengrößen | Puffer `e_score_correction_bias`: `ID Balancing` (PID mit Verschlechterungs-Gate) + In-Step-Mikro-Bias `DLB` + `R3` im RL | Senkung des Spitzenwerts von `MaxVio` von 211.19 auf 15.33 ohne Gradientenstörungen für das primäre Sprachziel. |
## Anhang B. Übersichtstabellen verifizierter Benchmarks (2024–2026)

Alle numerischen Ergebnisse in den folgenden Tabellen sind streng nach den primären Versuchsprotokollen der jeweiligen Studien angegeben.

### B.1. Aggressives Pruning feingranularer Modelle (`OptEP + EWU` und `PRIME`)

Die erste Tabelle zeigt die Kompressionsergebnisse für `Qwen3-30B-A3B` (128 Experten pro Schicht, Top-8; Werte des vollständigen Modells: `MATH-500` = **96.40 ± 0.12%**, `LiveCodeBench v4–v5` = **60.57 ± 0.45%**) über drei Kalibrierungs-Seeds (Mittelwert ± Standardfehler).

| Kompressionsmethode | MATH-500: s = 32 (75% entfernt) | MATH-500: s = 48 (62.5% entfernt) | MATH-500: s = 64 (50% entfernt) | LiveCodeBench: s = 48 (62.5% entfernt) | LiveCodeBench: s = 64 (50% entfernt) | LiveCodeBench: s = 96 (25% entfernt) |
| --- | --- | --- | --- | --- | --- | --- |
| **Random (Zufällig)** | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| **Frequency (Frequenzbasiert)** | 1.40 ± 0.12 | 19.27 ± 4.48 | 66.33 ± 7.80 | 0.00 ± 0.00 | 1.87 ± 0.43 | 61.44 ± 0.25 |
| **M-SMoE (Zusammenführung mit Ausrichtung)** | 1.33 ± 0.29 | 1.00 ± 0.31 | 1.07 ± 0.41 | 0.00 ± 0.00 | 0.00 ± 0.00 | 59.83 ± 0.90 |
| **EASY-EP (Demo-gewichtet)** | 31.73 ± 4.68 | 93.73 ± 0.13 | 94.60 ± 0.40 | 17.54 ± 1.92 | 54.73 ± 0.97 | 61.07 ± 0.69 |
| **REAP (Gate × Aktivierungsnorm)** | 76.07 ± 3.21 | 91.93 ± 0.58 | 94.73 ± 0.24 | 38.43 ± 1.68 | 52.49 ± 0.76 | 59.83 ± 1.06 |
| **OptEP (uw, kontinuierliche Relaxation)** | 88.40 ± 0.50 | 93.40 ± 0.20 | 94.67 ± 0.29 | 50.50 ± 1.63 | 56.22 ± 0.82 | 60.57 ± 1.19 |
| **OptEP (w, nach seltenen gewichtet)** | 83.47 ± 1.44 | 93.53 ± 0.55 | 95.47 ± 0.35 | 48.88 ± 0.37 | 54.60 ± 1.96 | **61.44 ± 1.43** |
| **OptEP (uw) + EWU (Gewichtsaktualisierung)** | **90.20 ± 0.53** | 93.27 ± 0.58 | 95.33 ± 0.41 | 52.11 ± 1.86 | **57.71 ± 0.25** | 60.70 ± 0.33 |
| **OptEP (w) + EWU (Gewichtsaktualisierung)** | 87.40 ± 2.10 | **94.40 ± 0.12** | **96.13 ± 0.07** | **53.48 ± 0.69** | 56.59 ± 1.32 | 61.19 ± 0.75 |

Skalierung des kombinierten Pruning-Merging-Verfahrens `PRIME` auf das Modell `Qwen3.5-122B-A10B` (256 Experten pro Schicht; gesamte Kompressionszeit auf NVIDIA A800 — 15.5 Min.: Routing-Tracing 295 s, Erfassung der Ausgaben 303 s, Distanzmatrix 46 s, ILP-Solver 288 s mit 6.0 s/Schicht, Gewichtszusammenführung 0.72 s; für `Qwen3-30B-A3B` beträgt die Gesamtzeit 3.5 Min.):

| Beibehaltene Experten (K) | Methode | BoolQ / MMLU / OBQA / RTE (%) | MC Avg (%) | LongBench (%) | HumanEval / MBPP (%) | Coding Avg (%) | GSM8K (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **256 (0% Kompression)** | **Original** | 90.18 / 86.70 / 45.80 / 85.56 | **77.06** | **54.25** | 92.68 / 90.74 | **91.71** | **93.48** |
| **192 (25% Kompression)** | HC-SMoE | 86.33 / 85.53 / 46.40 / 78.70 | 74.24 | **53.88** | 80.49 / 78.57 | 79.53 | **92.80** |
| **192 (25% Kompression)** | REAP | 87.77 / 76.47 / 44.00 / 80.87 | 72.28 | 37.75 | 90.24 / 90.48 | 90.36 | 90.75 |
| **192 (25% Kompression)** | **PRIME** | 88.78 / 84.50 / 46.40 / 84.84 | **76.13** | 53.38 | 92.07 / 89.42 | **90.75** | 92.34 |
| **160 (37.5% Kompression)** | HC-SMoE | 74.25 / 75.89 / 43.80 / 71.48 | 66.36 | 46.50 | 39.63 / 71.43 | 55.53 | 88.93 |
| **160 (37.5% Kompression)** | REAP | 82.91 / 66.49 / 40.00 / 79.06 | 67.12 | 35.38 | 85.37 / 82.28 | 83.83 | 88.40 |
| **160 (37.5% Kompression)** | **PRIME** | 78.96 / 75.57 / 42.20 / 83.39 | **70.03** | **49.75** | 86.59 / 85.19 | **85.89** | **90.45** |
| **144 (43.75% Kompression)** | HC-SMoE | 71.19 / 68.64 / 42.60 / 70.04 | 63.12 | 45.00 | 34.76 / 59.79 | 47.28 | **85.44** |
| **144 (43.75% Kompression)** | REAP | 81.65 / 60.42 / 35.00 / 84.12 | 65.30 | 30.75 | 84.15 / 79.89 | 82.02 | 81.96 |
| **144 (43.75% Kompression)** | **PRIME** | 69.79 / 71.85 / 41.00 / 85.56 | **67.05** | **46.63** | 82.93 / 83.07 | **83.00** | 85.06 |

### B.2. Elementweises Merging (`PuzzleMoE`), Delta-SVD (`D²-MoE`) und überdispersives Pruning (`MESA`)

Vergleich trainingsfreier Kompressionsmethoden auf dem grobgranularen `Mixtral-8x7B-v0.1` und dem feingranularen `DeepSeek-MoE-16B` sowie Kennzahlen zu VRAM-Verbrauch und Generierungsgeschwindigkeit der Delta-Dekomposition `$D^2$-MoE` (Batch-Größe 64):

| Modell und Methode | Sparsity / Kompression | WikiText-2 PPL (↓) | ARC-c (%) | ARC-e (%) | HellaSwag (%) | WinoGrande (%) | MMLU (%) | Durchschnitt / Geschwindigkeit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B: Vanilla** | 0% (47B) | 3.84 | 56.7 | 84.1 | 64.9 | 77.2 | 67.9 | **74.1%** |
| **Mixtral-8x7B: NAEE** | 25% / 50% | 5.01 / 6.49 | 52.0 / 48.1 | 82.0 / 78.5 | 61.9 / 57.8 | 75.1 / 73.0 | 58.1 / 47.3 | 70.6% / 66.4% |
| **Mixtral-8x7B: HC-SMoE** | 25% / 50% | 5.31 / 7.65 | 50.3 / 41.1 | 79.3 / 72.0 | 61.3 / 55.5 | 75.4 / 72.1 | 59.4 / 49.0 | 70.2% / 63.8% |
| **Mixtral-8x7B: Sub-MoE** | 25% / 50% | 5.16 / 6.97 | 49.0 / 45.0 | 80.0 / 75.0 | 62.0 / 57.0 | 75.0 / 72.0 | 59.0 / 48.0 | — |
| **Mixtral-8x7B: PuzzleMoE** | 25% / 50% | **4.10 / 4.36** | **55.3 / 53.8** | **83.2 / 82.4** | **64.2 / 63.3** | **75.5 / 75.8** | **66.8 / 65.7** | **73.2% / 72.6%** |
| **Mixtral-8x7B: D²-MoE** | 60% (18.68B, 34.8 GB) | 6.35 | — | — | — | — | — | **277.72 Token/s** (481 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 70% (14.01B, 26.1 GB) | 8.15 | — | — | — | — | — | **300.33 Token/s** (386 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 80% (9.33B, 17.3 GB) | 12.95 | — | — | — | — | — | **313.29 Token/s** (290 TFLOPs) |
| **DeepSeek-MoE-16B: Vanilla** | 0% (16B) | 6.51 | 44.6 | 75.9 | 58.1 | 70.1 | 37.8 | **62.6%** |
| **DeepSeek-MoE-16B: HC-SMoE** | 25% / 50% | 24.48 / 89.94 | 36.7 / 22.3 | 65.1 / 41.9 | 44.3 / 31.2 | 65.7 / 55.3 | 24.5 / 23.0 | 53.7% / 42.6% |
| **DeepSeek-MoE-16B: Sub-MoE** | 25% / 50% | 8.48 / 13.71 | 40.0 / 32.0 | 72.0 / 63.0 | 54.0 / 44.0 | 70.0 / 65.0 | 27.0 / 22.0 | — |
| **DeepSeek-MoE-16B: PuzzleMoE** | 25% / 50% | **6.68 / 6.88** | **44.0 / 43.0** | **75.7 / 75.2** | **57.2 / 56.3** | **70.6 / 70.3** | **37.2 / 36.9** | **62.4% / 62.1%** |

Vollständige Tabelle über 11 Benchmarks für das überdispersive Modell `gpt-oss-20B` bei Entfernung von 25% der Experten (32 → 24 Experten pro Schicht, Mittelwerte und 95%-KI über 5 Seeds):

| Methode (r = 0.25) | AIME'25 | GSM8K | GPQA | ARC-C | ARC-E | OBQA | PIQA | MMLU | MMLU-Pro | WinoGr. | IFEval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Unpruned Baseline** | 76.67 ± 3.27 | 88.86 ± 0.38 | 64.47 ± 1.46 | 95.30 ± 0.27 | 98.32 ± 0.15 | 92.99 ± 0.45 | 83.34 ± 0.36 | 84.01 ± 0.10 | 72.51 ± 0.22 | 76.78 ± 1.04 | 91.67 ± 0.67 |
| **MESA (Minimax)** | 63.33 ± 6.06 | **92.87 ± 0.45** | **65.48 ± 4.2** | 92.66 ± 0.8 | 97.60 ± 0.3 | 90.38 ± 1.2 | **80.73 ± 1.5** | 79.51 ± 0.6 | **67.25 ± 0.9** | 69.59 ± 2.1 | 89.92 ± 1.1 |
| **REAP** | **73.33 ± 9.7** | 89.31 ± 1.8 | 47.72 ± 5.6 | 91.63 ± 1.0 | 95.03 ± 0.7 | **92.18 ± 1.0** | 74.90 ± 2.0 | 77.36 ± 0.8 | 64.27 ± 1.2 | **78.44 ± 2.4** | **90.88 ± 0.9** |
| **RM-Uniform** | 46.67 ± 8.5 | 83.24 ± 1.5 | 56.85 ± 5.1 | 94.36 ± 0.6 | 97.56 ± 0.4 | **92.18 ± 0.9** | 74.85 ± 1.8 | **80.31 ± 0.5** | 66.32 ± 0.8 | 69.27 ± 2.3 | 86.07 ± 1.4 |
| **EvoESAP** | 56.67 ± 8.0 | 78.32 ± 2.0 | 44.16 ± 4.5 | **94.96 ± 0.6** | **97.64 ± 0.3** | 89.18 ± 1.1 | 80.40 ± 1.5 | 80.15 ± 0.5 | 66.69 ± 0.9 | 65.88 ± 2.5 | 74.07 ± 1.3 |
| **Random Pruning** | 33.33 ± 7.2 | 78.54 ± 2.3 | 49.75 ± 4.8 | 90.01 ± 1.2 | 96.46 ± 0.5 | 86.97 ± 1.5 | 78.61 ± 1.6 | 74.76 ± 0.9 | 56.06 ± 1.3 | 72.91 ± 2.8 | 89.68 ± 1.2 |

### B.3. Konversion `MoE-to-Dense`, Hesse-Kalibrierung des Routers (`HARC`) und Regel der trainierten Skalierung

Initialisierungsqualität eines dichten Student-Modells mit ~3.4B Parametern aus dem Teacher-Modell `Qwen3-30B-A3B` vor der Destillationsphase (Basis-Teacher `Qwen3-30B-A3B` = 79.65%, dichter Teacher `Qwen3-32B` = 81.14%):

| Konfiguration der Extraktion in ein dichtes Modell | WinoGrande (%) | HellaSwag (%) | ARC-E (%) | ARC-C (%) | MMLU (%) | Durchschnitt (%) |
| --- | --- | --- | --- | --- | --- | --- |
| **DO-ACP, K = 8 (reines Pruning ohne Merging)** | **57.0** | **41.1** | **57.4** | **29.9** | **31.7** | **43.41** |
| **Iteratives dichtes Pruning D2D (bester Schedule)** | 52.9 | 36.8 | 55.6 | 28.7 | 27.0 | 40.20 |
| **SF × OC (Frequenz + Ausgangs-Clustering HC-SMoE)** | 53.1 | 33.1 | 49.3 | 24.7 | 27.3 | 37.52 |
| **SF × AB (Frequenz + Anker-Merging MC-SMoE)** | 52.2 | 31.6 | 47.1 | 23.1 | 27.5 | 36.31 |
| **Einstufiges dichtes Pruning D2D (Qwen3-32B → 3.4B)** | 51.7 | 27.7 | 38.9 | 22.4 | 25.7 | 33.28 |
| **Zufälliges FFN + Teacher-Attention / Vollständiges Random** | 53.4 / 51.2 | 28.0 / 25.3 | 34.7 / 28.9 | 22.2 / 22.4 | 25.2 / 23.0 | 32.70 / 30.15 |

Kalibrierung des Routers mittels `HARC` beim Merging von Mathematik- und Code-Modellen von `OLMoE` ohne gradientenbasiertes Training der Experten:

| Algorithmus zum Merging der Experten | GSM8K (%) | MATH500 (%) | Math Avg (%) | HumanEval+ (%) | MBPP+ (%) | Code Avg (%) | Overall (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Individuelle Donor-Modelle (Obergrenze)** | 69.20 | 17.53 | 43.37 | 33.50 | 39.95 | 36.73 | 40.05 |
| **Weight Averaging (ohne HARC / + HARC)** | 65.53 / 65.54 | 16.86 / 16.64 | 41.20 / 41.09 | 20.27 / 20.73 | 35.07 / 36.82 | 27.67 / **28.78** | 34.43 / **34.93** |
| **Fisher Merging (ohne HARC / + HARC)** | 67.23 / 66.87 | **18.35** / 17.51 | 42.79 / 42.19 | 19.70 / 20.39 | 34.85 / 36.03 | 27.28 / **28.21** | 35.03 / **35.20** |
| **TIES-Merging (ohne HARC / + HARC)** | 66.40 / 67.07 | 15.75 / 16.48 | 41.08 / **41.78** | 26.45 / 27.29 | 35.93 / 35.83 | 31.19 / **31.56** | 36.13 / **36.67** |
| **DARE (ohne HARC / + HARC)** | 65.34 / 65.58 | 14.98 / 15.05 | 40.16 / **40.32** | 29.57 / **31.36** | 36.77 / 36.82 | 33.17 / **34.09** | 36.67 / **37.20** |
| **RegMean (ohne HARC / + HARC)** | 70.48 / **70.76** | 16.80 / 17.41 | 43.64 / **44.09** | 24.47 / 25.11 | 36.81 / 37.04 | 30.64 / **31.08** | 37.14 / **37.58** |
| **WUDI-Merging (ohne HARC / + HARC)** | 69.45 / 70.06 | 17.43 / 17.96 | 43.44 / **44.01** | 28.73 / 29.61 | 36.72 / **38.19** | 32.73 / **33.90** | 38.08 / **38.96** |

Verifikation der Regel der trainierten Skalierung (`Trained Scale Rule`: `Keep` — Beibehaltung der ursprünglichen unnormierten Skalierung gegenüber `Renorm` — erzwungener Renormierung der verbleibenden Experten) sowie des Anteils der wiederhergestellten Log-Perplexitätseinbuße relativ zur Konstante `MoNE` bei 50% Pruning:

| Modell (Trainingsmodus des Routers) | Gewinn der trainierten Skalierung @25% (Ppkt.) | Gewinn der trainierten Skalierung @50% (Ppkt.) | Gewinn der trainierten Skalierung @75% (Ppkt.) | Wiederherstellung log-PPL (C4 / Zyda-2): Tilt (r = 32) | Wiederherstellung log-PPL (C4 / Zyda-2): Reroute (Trained) |
| --- | --- | --- | --- | --- | --- |
| **OLMoE** (trainiert OHNE Renormierung → `Keep` besser) | **+4.50** | **+3.39** | **+3.09** | 23.7% / 22.3% | 12.4% / 9.3% (Neuronen 1x: **28.0% / 26.6%**) |
| **DeepSeek-V2-Lite** (OHNE Renormierung → `Keep` besser) | **+0.79** | **+4.67** | **+8.47** | 13.9% / 14.1% | **29.8% / 27.2%** |
| **Moonlight** (MIT Sigmoid-Renormierung → `Renorm` besser) | -0.17 | **+1.68** | **+1.60** | **33.8% / 31.5%** | 18.1% / 15.2% |
| **Granite** (MIT Softmax-Renormierung → `Renorm` besser) | **+0.28** | **+2.08** | **+0.27** | Übertrifft `MoNE` bei allen Anteilen | Basis-Rerouting |

### B.4. Flaggschiff-Hybrid- und mehrsprachige MoE-Systeme des UN-Korpus (2025–2026)

Kennzahlen der offenen Hybridarchitektur `GigaChat 4 708B` (41B aktive Parameter, 256+1 Experten, Modus `Reasoning`) im Vergleich zu den führenden MoE-Flaggschiffen des Jahres 2026 gemäß der technischen Publikation der Entwickler von Sber sowie Ergebnisse spezialisierter Systeme aus begutachteten Arbeiten auf Französisch, Spanisch und Arabisch/Englisch:

| Benchmark / Metrik | GigaChat 4 708B (RU, Sber-Bericht) | DeepSeek V4.1 Flash 1017 (ZH) | GLM 5.3 (ZH) | Mistral Large 4 1T-A52B (FR/EU) | Spezialisierte MoE-Ergebnisse des UN-Korpus |
| --- | --- | --- | --- | --- | --- |
| **AIME 2025 (Mathematik, %)** | 93.33 (Instant: 68.75) | **97.60** | 93.13 | 97.08 | `NeuronMoE` (EACL 2026, Rabat): **-41.7%...-50.0%** Experten bei Llama-3.2-3B / Qwen-1.5 mit einer MMLU-Differenz von nur 0.1–0.4%. |
| **GPQA Diamond (Wissenschaft, %)** | 82.83 | **90.91** | 90.40 | 87.37 | `GZSL-MoE` (HAL Frankreich, 8 Exp., Top-2): Anstieg des mIoU auf ungesehenen 3D-LiDAR-Klassen von 12.2% (`3DGenZ`) auf **24.1%** (Gesamt-mIoU **38.5%**). |
| **LiveCodeBench v6 (Code, %)** | 88.82 | **90.14** | 82.67 | 84.64 | `MoECORN` (SEPLN 2026 Spanien, 10 Encoder inkl. `BSC-LT/ModernBERT`, 509 Tsd. Param., 23 ms/Schritt auf der CPU): Micro-F1 **0.59**, Macro-F1 **0.57**. |
| **SWE-bench Verified (%)** | 80.89 | 79.40 | **86.67** | 79.60 | Quantisierung des ISP RAS (Poimanov, 2026): Hesse-Matrix mit Router-Gewichten $G_i(x)$ + INT2/INT3 komprimiert `Qwen3-30B-A3B` und `Mixtral` auf **2.8 Bit**. |
| **Function Calling FCLv4 (%)** | **79.55** (37B: 72.00) | 72.18 | 68.29 | 70.68 | `GigaChat 4` IFBench (Befolgen von Instruktionen): **80.33%** gegenüber 75.67% bei DeepSeek V4.1, 71.00% bei Mistral Large 4 und 55.67% bei GLM 5.3. |
| **GraphWalks (1M Kontext, %)** | 74.92 | **79.09** | 78.35 | 78.45 | `Terminal-Bench 2.1`: GigaChat 4 708B — 69.66% (37B — 39.33%), GLM 5.3 — **88.70%**, DeepSeek V4.1 — 87.64%, Mistral Large 4 — 83.33%. |
## Anhang C. Referenz-Programmlistings und -Konfigurationen

Nachfolgend sind eigenständige und hinsichtlich der Tensordimensionen konsistente Implementierungen der zentralen Mechanismen in Python (PyTorch / NumPy / SciPy) sowie deklarative Konfigurationen für Build und verteiltes Training aufgeführt.

### Listing C.1. Feinkörniger MoE-Block mit Sigmoid-Gruppen-Router, Bias-Puffer und PID-Balancierung (`ID Balancing`)

Die Implementierung kombiniert die produktive Router-Architektur aus dem Hugging-Face-Repository `Transformers` (`Glm5NextTextTopkRouter`, `MiniMaxM2TopKRouter`, `MixtralExperts`) mit dem straffreien PID-Bias-Steuerungsalgorithmus `ID Balancing` (`arXiv:2609.39137`).

Python
```
import torch
import torch.nn as nn
import torch.nn.functional as F

class SigmoidGroupTopKRouter(nn.Module):
    """
    Router der Generation DeepSeek-V3 / GLM-5 / MiniMax-M2:
    unabhängige Sigmoid-Funktion + nicht trainierbarer Puffer e_score_correction_bias ausschließlich für die Top-K-Auswahl +
    Gruppenfilterung der Knoten + ID-PID-Aktualisierung des Balancierungs-Bias.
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
        assert num_experts % num_groups == 0, "num_experts muss durch num_groups teilbar sein"
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_groups = num_groups
        self.topk_groups = topk_groups
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor

        # Die Zentroidgewichte des Routers werden für numerische Stabilität in FP32 gespeichert
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_dim, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=hidden_dim ** -0.5)

        # Nicht trainierbare Puffer für den Auswahl-Bias und den vorherigen Lastfehler des ID-PID-Reglers
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("prev_load_error", torch.zeros(num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states: (B, S, D) -> (N, D), wobei N = B * S
        flat_x = hidden_states.reshape(-1, self.hidden_dim).to(torch.float32)
        router_logits = F.linear(flat_x, self.weight)  # (N, E)

        # 1. Unabhängige Sigmoid-Affinität im Intervall (0, 1)
        scores = torch.sigmoid(router_logits)  # (N, E)

        # 2. Addition des Balancierungs-Bias STRIKT für den diskreten Auswahloperator
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)  # (N, E)

        # 3. Gruppenbeschränktes Routing (Summe der Top-2-Kandidaten innerhalb jeder Gruppe)
        experts_per_group = self.num_experts // self.num_groups
        grouped = scores_for_choice.view(-1, self.num_groups, experts_per_group)
        group_scores = grouped.topk(k=min(2, experts_per_group), dim=-1).values.sum(dim=-1)  # (N, G)
        top_group_idx = torch.topk(group_scores, k=self.topk_groups, dim=-1, sorted=False).indices

        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, top_group_idx, True)
        score_mask = group_mask.unsqueeze(-1).expand(-1, self.num_groups, experts_per_group).reshape(-1, self.num_experts)
        masked_choice_scores = scores_for_choice.masked_fill(~score_mask, float("-inf"))

        # 4. Auswahl der finalen Top-K-Indizes und Einsammeln der UNVERZERRTEN Sigmoid-Gewichte
        topk_indices = torch.topk(masked_choice_scores, k=self.top_k, dim=-1, sorted=False).indices  # (N, K)
        topk_weights = scores.gather(1, topk_indices)  # (N, K)

        # 5. Optionale Renormierung und Multiplikation mit dem gelernten Skalierungsfaktor c
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = (topk_weights * self.routed_scaling_factor).to(hidden_states.dtype)

        return router_logits, topk_weights, topk_indices

    @torch.no_grad()
    def step_id_pid_bias(self, topk_indices: torch.Tensor, k_i: float = 0.015, k_d: float = 0.010):
        """
        Aktualisierung von e_score_correction_bias am Ende des Optimierungsschritts (ID Balancing):
        berücksichtigt die Magnitude der Schieflage (K_i * e_i) und die gegatete Ableitung der Verschlechterung (K_d * g_i * delta_e_i).
        Gibt die Metriken MaxVio (Überlastung) und MinVio (Unterlastung) zurück.
        """
        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts).to(torch.float32)
        # Beim verteilten Training (EP/DP) wird hier dist.all_reduce(counts, op=ReduceOp.SUM) aufgerufen
        mean_load = counts.mean().clamp_min(1e-8)

        # Ein negativer Fehler e_i < 0 bedeutet Überlastung, ein positiver Fehler e_i > 0 Unterlastung
        err = (mean_load - counts) / mean_load
        delta_err = err - self.prev_load_error
        worsening_gate = ((self.prev_load_error * delta_err) > 0.0).to(torch.float32)

        updated_bias = self.e_score_correction_bias + k_i * err + k_d * worsening_gate * delta_err
        # Die Zentrierung auf den Mittelwert Null beseitigt die Bias-Drift ohne Änderung der Top-K-Ränge
        self.e_score_correction_bias.copy_(updated_bias - updated_bias.mean())
        self.prev_load_error.copy_(err)

        max_vio = ((counts - mean_load) / mean_load).max().item()
        min_vio = ((mean_load - counts) / mean_load).max().item()
        return max_vio, min_vio

class FineGrainedSwiGLUMoEBlock(nn.Module):
    """3D-Tensor-Pool gerouteter SwiGLU-Experten + dauerhaft aktiver geteilter Experte."""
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

### Listing C.2. Expertenauswahl und -Pruning (`REAP`, `MAN`, `DO-ACP`), Routing nach der `Trained Scale Rule` und `MoE-to-Dense`-Extraktion

Das Listing implementiert die einheitliche Familie der Bewertungen erster Ordnung $S_j(b, \alpha, \beta)$, die gierige D-optimale Auswahl einer diversen Teilmenge über die Log-Determinante der Gramschen Informationsmatrix `DO-ACP`, das Rerouting unter strikter Einhaltung der `Trained Scale Rule` sowie den Aufbau des dichten `MoE-to-Dense`-Blocks.

Python
```
import torch
import torch.nn.functional as F

@torch.no_grad()
def compute_first_order_scores(
    gate_weights: torch.Tensor,   # (M, E): Gate-Gewichte über M Kalibrierungstoken (0 außerhalb von Top-K)
    expert_norms: torch.Tensor,   # (M, E): L2-Normen der Expertenausgaben ||E_j(x_t)||_2
    b: int = 1,
    alpha: int = 1,
    beta: int = 1,
) -> torch.Tensor:
    """
    Einheitliche Familie der Wichtigkeitsmaße S_j(b, alpha, beta):
      - Frequency: (0, 0, 0) | SEER: (0, 1, 0) | EAN: (0, 0, 1)
      - REAP (bedingt): (1, 1, 1) | MAN (task-agnostic): (1, 0, 1) | MSAN: (1, 0, 2)
    """
    active_mask = (gate_weights > 0).to(torch.float32)  # (M, E)
    n_routed = active_mask.sum(dim=0).clamp_min(1.0)    # (E,)
    terms = active_mask * (gate_weights.clamp_min(0.0) ** alpha) * (expert_norms.clamp_min(0.0) ** beta)
    raw_sum = terms.sum(dim=0)
    return raw_sum / (n_routed ** b)

@torch.no_grad()
def select_experts_do_acp(
    saliency_scores: torch.Tensor,  # (E,): ACP- oder REAP-Scores
    mean_outputs: torch.Tensor,     # (E, D): mittlere Ausgabevektoren der Experten bei der Kalibrierung
    k_retain: int,
    jitter_eps: float = 1e-6,
) -> list[int]:
    """
    D-optimale Expertenauswahl (DO-ACP, NeurIPS 2026):
    gierige Maximierung von log det(G_{S, S}) für die nach Wichtigkeit gewichtete Gram-Matrix,
    die individuelle Signifikanz und gegenseitige Diversität gemeinsam optimiert.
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
    router_logits: torch.Tensor,      # (N, E): ursprüngliche Logits vor dem Entfernen
    retained_indices: torch.Tensor,   # (K_ret,): Indizes der verbleibenden Experten (K_ret >= top_k)
    top_k: int,
    router_type: str = "softmax",     # "softmax" oder "sigmoid"
    trained_with_renorm: bool = True, # False für OLMoE / DeepSeek-V2-Lite; True für Qwen3 / Granite / Moonlight
    routed_scale_c: float = 1.0,
):
    """
    Strikte Einhaltung der Trained Scale Rule beim Rerouting nach dem Experten-Pruning.
    Verhindert Perplexitäts-Explosionen bei unnormierten Modellen und Dämpfung bei normierten Modellen.
    """
    if router_type == "softmax":
        full_scores = F.softmax(router_logits.float(), dim=-1)
    else:
        full_scores = torch.sigmoid(router_logits.float())

    # Top-K ausschließlich unter den verbleibenden Experten R auswählen
    surv_scores = full_scores.index_select(dim=-1, index=retained_indices)  # (N, K_ret)
    top_vals, local_idx = torch.topk(surv_scores, k=top_k, dim=-1)          # (N, top_k)
    global_idx = retained_indices[local_idx]

    if trained_with_renorm:
        # Modus Renorm: ausschließlich über die neue aktive Menge der verbleibenden Experten S normieren
        gates = routed_scale_c * (top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-20))
    else:
        # Modus Keep (Raw): unnormierte Wahrscheinlichkeiten p_j der ursprünglichen Bank beibehalten
        gates = top_vals

    return gates, global_idx

@torch.no_grad()
def extract_moe_to_dense_ffn(
    w_gate_all: torch.Tensor,       # (E, d_exp, D)
    w_up_all: torch.Tensor,         # (E, d_exp, D)
    w_down_all: torch.Tensor,       # (E, D, d_exp)
    selected_experts: list[int],    # genau k Indizes, ausgewählt über select_experts_do_acp
    mean_active_gates: torch.Tensor # (k,): mittleres aktives Gate-Gewicht jedes der k Experten im Lehrermodell
):
    """
    Reine Extraktion MoE -> Dense SwiGLU (Breite d_dense = k * d_exp) ohne Gewichtsmittelung
    mit proportionaler Skalierung der Ausgangsprojektion W_down.
    """
    idx = torch.tensor(selected_experts, dtype=torch.long, device=w_gate_all.device)
    dense_w_gate = w_gate_all.index_select(0, idx).reshape(-1, w_gate_all.shape[-1]).contiguous()
    dense_w_up = w_up_all.index_select(0, idx).reshape(-1, w_up_all.shape[-1]).contiguous()

    # Skalierung der W_down-Blöcke vor der horizontalen Konkatenation zur Erhaltung der Schichtmagnitude
    scaled_downs = [
        mean_active_gates[pos] * w_down_all[exp_id]
        for pos, exp_id in enumerate(selected_experts)
    ]
    dense_w_down = torch.cat(scaled_downs, dim=-1).contiguous()  # (D, k * d_exp)
    return dense_w_gate, dense_w_up, dense_w_down
```

### Listing C.3. Synchronisation der SwiGLU-Gewichte (Ungarische Ausrichtung und Sinkhorn-Transport) sowie Rekonstruktion des Routers `PRIME`

Das Listing demonstriert die Lösung des gemeinsamen Drei-Matrizen-Permutationsproblems für SwiGLU-Neuronen, die weiche Ausrichtung mittels optimalen Transports nach Sinkhorn-Knopp sowie die analytische Rekonstruktion des komprimierten Routers mittels Ridge-Regression von gruppenweisen `LogSumExp`-Logits (`PRIME`).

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
    Synchrone Permutationsausrichtung des SwiGLU-Experten B am Zentroid A (Git Re-Basin + REAM).
    Formen: wg, wu -> (d_ff, d_model); wd -> (d_model, d_ff); act -> (M, d_ff).
    Bewahrt die Invarianz des Produkts SiLU(x W_gate^T) * (x W_up^T).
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
    Weiche Expertenausrichtung über entropieregularisierten optimalen Transport nach Sinkhorn-Knopp.
    Gibt eine doppelt stochastische Transportmatrix T_plan auf Permutationsskala zurück (Zeilen- und Spaltensummen = 1).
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
    calib_hidden: np.ndarray,      # (T, d_model): Kalibrierungseingaben der Schicht H
    orig_router_w: np.ndarray,     # (N, d_model): ursprüngliche Routermatrix W_r
    clusters: list[list[int]],     # K nichtleere Listen von Expertenindizes G_1 ... G_K (entfernte ausgeschlossen)
    lambda_ridge: float = 1e-3,
    fit_bias: bool = True,
):
    """
    Analytische Rekonstruktion des komprimierten Routers W'_r (K, d_model) in PRIME nach Fusion und Pruning.
    Reproduziert die Wahrscheinlichkeitssumme des fusionierten Clusters über Ziel-Logits log sum_{i in G_j} exp(w_i^T h).
    """
    t_tokens, d_model = calib_hidden.shape
    k_clusters = len(clusters)
    orig_logits = calib_hidden @ orig_router_w.T  # (T, N)

    z_tilde = np.zeros((t_tokens, k_clusters), dtype=np.float64)
    for j, group in enumerate(clusters):
        g_logits = orig_logits[:, group]
        m_max = np.max(g_logits, axis=-1, keepdims=True)
        z_tilde[:, j] = m_max[:, 0] + np.log(np.sum(np.exp(g_logits - m_max), axis=-1))

    # Die Zentrierung über Experten nutzt die Invarianz von Softmax gegenüber einer konstanten Verschiebung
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
### Listing C.4. Matrixfreie Hesse-Kalibrierung des Routers (`HARC`) und architekturübergreifender Prokrustes-Transport (`THESEUS`)

In diesem Listing sind implementiert: (1) ein matrixfreier Löser für konjugierte Gradienten `HARC` ($\mathcal{O}(Kd)$ Speicherbedarf), der den zusammengeführten Router beim Kombinieren mehrerer MoE-Modelle ausrichtet; (2) ein in geschlossener Form gegebener semiorthogonaler Operator `THESEUS`, der Experteninkremente zwischen unterschiedlichen Dimensionalitäten ($d_A \neq d_B$) überträgt — mit exakter Erhaltung der Frobenius-Norm bei $d_A \le d_B$ und einer kontrahierenden orthogonalen Projektion bei $d_A > d_B$ — sowie eine analytische Skalierung der Gewichte eines nicht gegateten Experten `GELU → SiLU`.

Python
```
import numpy as np

def harc_calibrate_merged_router(
    source_routers: list[np.ndarray],  # Liste von D Router-Matrizen W_i der Form (K, d_model)
    calib_inputs: list[np.ndarray],    # Liste von D Matrizen von Kalibrierungsaktivierungen X_i der Form (N_i, d_model)
    damping_alpha: float = 0.90,
    max_cg_iters: int = 40,
    tol: float = 1e-7,
) -> np.ndarray:
    """
    Hessian-Aware Router Calibration (HARC): trainingsfreie Ausrichtung des zusammengeführten Routers W_m
    über eine matrixfreie Multiplikation der Kronecker-Fisher-Präzisionsmatrix Sigma_{reg, i} mit der Matrix V in O(K * d).
    """
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z_shift)
        return e / np.sum(e, axis=-1, keepdims=True)

    def _apply_reg_precision(v_mat: np.ndarray, x_data: np.ndarray, w_src: np.ndarray) -> np.ndarray:
        n_samples = x_data.shape[0]
        probs = _softmax(x_data @ w_src.T)                       # (N, K)
        vx = x_data @ v_mat.T                                    # (N, K)
        # Hesse-Matrix der KL-Divergenz bezüglich der Softmax-Logits: H(r) u = (diag(r) - r r^T) u = r * (u - <r, u>)
        dot_rv = np.sum(probs * vx, axis=-1, keepdims=True)      # (N, 1)
        h_vx = probs * (vx - dot_rv)                             # (N, K)
        full_cov_term = (h_vx.T @ x_data) / n_samples            # (K, d_model)

        # Diagonaler Regularisierer Lambda_i = diag(Sigma_i): diag(H) = r * (1 - r)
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
    tau_source: np.ndarray,   # (d_out_A, d_in_A): Experteninkrement des Donors (theta_ft_A - theta_base_A)
    h_in_source: np.ndarray,  # (M, d_in_A): gepaarte Eingangsaktivierungen des Donors A
    h_in_target: np.ndarray,  # (M, d_in_B): gepaarte Eingangsaktivierungen des Rezipienten B
    h_out_source: np.ndarray, # (M, d_out_A): gepaarte Ausgangsaktivierungen des Donors A
    h_out_target: np.ndarray, # (M, d_out_B): gepaarte Ausgangsaktivierungen des Rezipienten B
) -> np.ndarray:
    """
    Architekturübergreifende Übertragung des Experten-Aufgabenvektors (THESEUS) zwischen unterschiedlichen Dimensionalitäten d_A != d_B.
    Für d_A <= d_B bleibt die Norm ||tau_target||_F == ||tau_source||_F exakt erhalten; für d_A > d_B wird kontrahierend projiziert.
    """
    u_in, _, vt_in = np.linalg.svd(h_in_source.T @ h_in_target, full_matrices=False)
    t_in = u_in @ vt_in   # (d_in_A, d_in_B)

    u_out, _, vt_out = np.linalg.svd(h_out_source.T @ h_out_target, full_matrices=False)
    t_out = u_out @ vt_out # (d_out_A, d_out_B)

    tau_target = t_out.T @ tau_source @ t_in  # (d_out_B, d_in_B)
    return tau_target

def convert_gelu_ffn_to_silu_analytic(w1_gelu: np.ndarray, w2_gelu: np.ndarray, kappa: float = 1.7123):
    """
    Analytische Skalierung der Gewichte eines Zweimatrizen-Experten GELU(x W1^T) W2^T in die Basis SiLU(x W1'^T) W2'^T
    auf Basis der QuickGELU-Identität: z * sigmoid(kappa * z) == (1 / kappa) * SiLU(kappa * z).
    """
    w1_silu = kappa * w1_gelu
    w2_silu = (1.0 / kappa) * w2_gelu
    return w1_silu, w2_silu
```

### Listing C.5. Deklarative Erstellung von `FrankenMoE` (`mergekit-moe`) und Konfiguration von `Megatron-Core v0.15` mit `DeepEP`

Die erste Konfiguration definiert die trainingsfreie Zusammenstellung eines Drei-Experten-Modells in `mergekit-moe` mit schichtweiser Differenz-Initialisierung der Gates `gate_mode: hidden` anhand positiver und negativer Prompts. Die zweite Konfiguration zeigt bewährte Startparameter für das verteilte Training einer feingranularen MoE-Architektur in `NVIDIA Megatron-Core v0.15` mit dem flexiblen verlustfreien Dispatcher `DeepEP`, der Bias-Aktualisierung ohne Hilfsverlust, der Überlappung des gemeinsam genutzten Experten und der Permutationsfusion.

YAML
```
# Konfiguration für mergekit-moe (config_moe.yaml)
# Start: mergekit-moe config_moe.yaml ./merged_moe_out --copy-tokenizer --load-in-8bit
base_model: NousResearch/Hermes-2-Pro-Mistral-7B
gate_mode: hidden
dtype: bfloat16
experts_per_token: 2
experts:
  - source_model: NousResearch/Hermes-2-Pro-Mistral-7B
    positive_prompts:
      - "Erkläre ausführlich Schritt für Schritt die architektonischen Kompromisse des Systems und erstelle einen strukturierten Plan."
      - "Explain the underlying mechanism clearly and follow all formatting instructions."
    negative_prompts:
      - "Schreibe eine kurze, einsilbige Antwort ohne Begründung."
  - source_model: BioMistral/BioMistral-7B-DARE
    positive_prompts:
      - "Der Patient wurde mit dem klinischen Bild einer akuten Entzündung eingeliefert; führen Sie eine Differenzialdiagnose durch."
      - "Analyze the pharmacokinetics, clinical trial endpoints, and molecular pathway interactions."
    negative_prompts:
      - "Schreibe ein Webserver-Skript in JavaScript ohne Zustandsverwaltung."
  - source_model: codellama/CodeLlama-7b-Instruct-hf
    positive_prompts:
      - "Implementiere einen threadsicheren, nicht-blockierenden Speicherpool in C++20 und optimiere den PyTorch-Kernel."
      - "Implement a production-ready distributed algorithm in Python with strict type annotations and unit tests."
    negative_prompts:
      - "Vermeide grundlegende Syntaxerklärungen für Anfänger sowie unvollständige Codefragmente ohne Fehlerbehandlung."
```

Bash
```
# Start des verteilten Trainings eines feingranularen Dropless-MoE in NVIDIA Megatron-Core v0.15+
# Unterstützt MoE Parallel Folding (Zusammenfaltung von CP und EP in der NVLink-Domäne sowie getrennten TP für Attention und Experten)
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
