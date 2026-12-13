# **Chronologische Entwicklung der Fine-Tuning-Methoden für große neuronale Netze (2018–2027): Taxonomie, mathematische Mechanismen, Benchmarks und Protokolle**

**Autor:** Aleksei Boklag · **Lizenz:** Text [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Code-Listings MIT · Veröffentlicht in [basalt](https://github.com/goodmai/basalt), 3. Dezember 2026 · Teil II (Fortsetzung von [Monografie 1](evo.en.md)) · Aufgabensammlung: Issue [#1075](https://github.com/goodmai/basalt/issues/1075) · Mit KI-Unterstützung aus dem russischen Original übersetzt; maßgeblich ist die [russische Version](finetune.ru.md). · Sprachen: [Русский](finetune.ru.md) · **English** · [Français](finetune.fr.md) · [Español](finetune.es.md) · [中文](finetune.zh.md) · [العربية](finetune.ar.md) · [日本語](finetune.ja.md) · [Bahasa Indonesia](finetune.id.md) · [Kiswahili](finetune.sw.md)

## **Einleitung**

Die Entwicklung des Fine-Tunings großer neuronaler Netze zwischen 2018 und 2027 stellt einen kontinuierlichen Übergang von ressourcenintensiven Aktualisierungen sämtlicher Modellparameter hin zur präzisen Adaption niedrigdimensionaler Unterräume, hardware-nativer 4-Bit-Matrizen und stochastischer Reasoning-Policies dar. Primärer Treiber dieses Prozesses war das exponentielle Wachstum der Basisarchitektur-Skalierung – von 120M Parametern bei GPT-1 und 1,5B bei GPT-2 auf 175B bei GPT-3 sowie geschätzte 1,76T bei Modellen der GPT-4-Klasse (gemäß der Übersichtsarbeit von Wang et al., 2025) –, das den Zuwachs bei VRAM-Kapazität und Speicherbandbreite der Beschleuniger übertraf. Methoden des Parameter-Efficient Fine-Tuning (PEFT) ermöglichten es, Sprach-, Diffusions- und multimodale Modelle an spezialisierte Aufgaben anzupassen, indem weniger als 0,01–1 % der Gesamtparameter trainiert wurden, der VRAM-Bedarf um das 3–16× gesenkt wurde und häufig Parität mit dem Full Fine-Tuning (FFT) erzielt oder dieses sogar übertroffen wurde.  
Eine direkte bibliografische Aufzählung von über tausend Einzelpublikationen innerhalb eines einzigen Analyseberichts ist unpraktikabel; daher stützt sich das empirische Fundament dieser Studie auf eine Synthese szientometrischer Schnitte, begutachteter Meta-Surveys und Primärquellen, die Tausende von Arbeiten aus den Jahren 2018–2026 umfassen (Stand Ende 2026, mit verifizierten industriellen Trends bis 2027 extrapoliert). Das jährliche Gesamtvolumen wissenschaftlicher Publikationen zur Sprachmodellierung wuchs von 3.050 Arbeiten im Jahr 2020 auf 96.922 Arbeiten im Jahr 2025; eine gezielte systematische Übersichtsarbeit zu LLM-Adaption und faktischer Genauigkeit (2021–2025) indexierte 818 Primärartikel über IEEE Xplore, arXiv, ACM DL, ScienceDirect und SpringerLink hinweg; und eine bibliometrische Analyse energieeffizienter kleiner Sprachmodelle (2021–2026) verzeichnete einen Anstieg von 3 Arbeiten im Jahr 2021 auf 256 im Jahr 2024 und 735 im Jahr 2025. Das grundlegende LoRA-Paper (Hu et al., 2021) sammelte bis 2026 über 26.600 Zitationen in Semantic Scholar, und das QLoRA-Paper (Dettmers et al., 2023) nahezu 6.500 Zitationen (wobei die Autoren selbst über 1.000 Modelle innerhalb eines einzigen empirischen Zyklus trainierten). Große taxonomische Übersichtsarbeiten in *Nature Machine Intelligence* (Ding et al., 2023; 1.387 Zitationen), *arXiv:2403.14608* (Han et al., 2024; 837 Zitationen), *Artificial Intelligence Review* (Wang et al., 2025; über 100 Methoden), *IEEE TPAMI* (Xu et al., 2026), *TACL* (2026) und *Findings of EMNLP* (Ploner & Akbik, 2026) bestätigen, dass Varianten der LoRA-Familie rund 70 % aller methodischen Innovationen im modernen PEFT ausmachen.  
Die gesamte Geschichte des Fine-Tunings gliedert sich in drei technologische Wellen. Die erste Welle (2018–2022) löste das Problem der Parameterexplosion und entwickelte sich vom schichtweisen Auftauen (Unfreezing) und steckbaren Bottleneck-Adaptern hin zu linearer Reparametrisierung ohne Inferenzlatenz (LoRA) sowie der Ausrichtung an menschlichen Präferenzen mittels RLHF/PPO. Die zweite Welle (2023–2024) überwand die VRAM-Barriere und die Optimierungslücke gegenüber dem Full Fine-Tuning durch 4-Bit-Quantisierung (QLoRA), adaptive Rangzuweisung (AdaLoRA), Gewichtszerlegung in Betrag und Richtung (DoRA), spektrale Initialisierung (PiSSA, OLoRA), Gradientenprojektion (GaLore) und den Wegfall von Reward- oder Critic-Modellen (DPO, ORPO, SimPO, GRPO). Die dritte Welle (2025–2027) verlagerte den Schwerpunkt vom einfachen Supervised Fine-Tuning (SFT) hin zu Reinforcement Learning auf verifizierbaren Rewards für Reasoning (RLVR: DeepSeek-R1, DAPO), hardware-nativem 4-Bit-Training (NVFP4, MXFP4), dynamischer Komposition von Mikro-Adaptern (MoE-LoRA, LoRA Soups), Co-Design der KV-Cache-Kompression sowie strenger ökonomischer Filterung, bei der Gewichtsaktualisierungen mit automatisierter Prompt-Evolution kombiniert werden (DSPy + GEPA).

## **Klassifikation der Fine-Tuning-Ansätze**

In den Meta-Surveys der Jahre 2023–2026 wurde die klassische Dreiteilung von PEFT (additive, selektive und Reparametrisierungsmethoden) auf sieben funktionale Klassen erweitert, die zusätzlich die Speicheroptimierung von Gradienten, quantisierungsbewusstes Training, Policy-Alignment und Adapterkomposition umfassen.

| Ansatzklasse | Kernmechanismus | Repräsentative Techniken | Anteil trainierbarer Parameter | Inferenzlatenz | Primärer Trade-off |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **1. Full Fine-Tuning und Gradientenprojektion** | Direkte Aktualisierung aller Gewichte $W \in \mathbb{R}^{d \times k}$ oder über Niedrigrangprojektion von Gradienten und Optimizer-Zuständen | ULMFiT (2018), GaLore (2024), Q-GaLore (2024), GRASS (2026) | 100 % (Vollrang-Update) | Null | Maximale Ausdrucksstärke ohne Niedrigrang-Obergrenze, aber höheres Risiko für katastrophales Vergessen |
| **2. Additive Methoden (Module und Soft Prompts)** | Einfügen neuer sequentieller/paralleler Schichten („Bottlenecks“) oder trainierbarer kontinuierlicher Präfixe bei eingefrorener Basis | Houlsby- / Pfeiffer-Adapter (2019), Prefix-Tuning (2021), Prompt Tuning (2021), MAM / UniPELT (2022), (IA)³ (2022) | 0,02–6,0 % | 20–60 % Verlangsamung (außer (IA)³) | Hohe Modularität, aber erhöhte Inferenzlatenz und Verbrauch des Kontextfensters durch Präfixe |
| **3. Selektive und spärliche Methoden** | Auftauen einer schmalen Teilmenge bestehender Gewichte oder Training spärlicher Masken im Raum- oder Wavelet-Bereich | Diff Pruning (2020), BitFit (2021), FishMask (2021), SHiRA (2024), WaveFT (2026) | 0,01–0,5 % | Null (nach Addition) | Fähig zur Bildung von Vollrang-Updates (WaveFT), aber spärliche Gradienten sind in Hardware schwerer zu vektorisieren |
| **4. Reparametrisierung (LoRA-Familie)** | Approximation der Gewichtsaktualisierung $\Delta W$ als Produkt von Niedrigrangmatrizen, Normzerlegung oder Spektralbasen | LoRA (2021), AdaLoRA (2023), VeRA (2023), rsLoRA (2023), DoRA (2024), PiSSA (2024), LoRA+ (2024), HiRA (2025), LR-LoRA (2026) | 0,01–1,5 % | Null (nach Zusammenführung $W_0 + \Delta W$) | Optimales Gleichgewicht zwischen Qualität und Geschwindigkeit; hohe Empfindlichkeit gegenüber Lernrate und Modulwahl (all-linear) |
| **5. Quantisierungsbewusstes Fine-Tuning (Q-PEFT / FP4 QAT)** | Speicherung der Basis in 2–4 Bit mit On-the-fly-Dequantisierung (NF4) oder nativen 4-Bit-Matrixmultiplikationen (NVFP4/MXFP4) | QLoRA (2023), LoftQ (2023), QA-LoRA (2023), QDoRA (2024), QPiSSA (2024), IR-QLoRA (2024), QATFactory / NVFP4 (2025–2026) | 0,1–1,5 % (oder 100 % bei QAT) | Null (mit nativem FP4 oder QA-LoRA) | Bis zu 75–79 % VRAM-Einsparung, obwohl beim klassischen QLoRA das direkte Zusammenführen eines 16-Bit-Adapters in eine 4-Bit-Basis Genauigkeit verliert |
| **6. Präferenz-Alignment und RL-Post-Training** | Policy-Optimierung auf paarweisen Präferenzen, binärem Feedback oder deterministischen Verifizierern (RLVR) | RLHF/PPO (2022), DPO (2023), GRPO (2024), ORPO (2024), SimPO (2024), RLOO (2024), DAPO (2025), GDPO (2026) | Gesamtes Modell oder LoRA (bis hinab zu $r = 1$) | Null | RL generalisiert bei komplexem Reasoning besser als SFT (das zum Auswendiglernen neigt), erfordert aber Entropiekontrolle |
| **7. Komposition, Merging und Prompt-Evolution** | Kombination unabhängiger Adapter im Gewichtsraum (Merging), Per-Token-Routing (MoE-LoRA) oder evolutionäre Instruktionskompilierung | TIES-Merging (2023), DARE (2023), LoRA Soups / CAT (2024), HydraLoRA (2024), MoLoRA (2025), DSPy + GEPA (2025–2026) | 0 % (Merging / GEPA) oder kleiner Router | Null bis minimal | Mildert Aufgabenkonflikte („Wippe-Effekt“ / „Seesaw Effect“) und ersetzt bei kleinen Datensätzen häufig das Gewichtstraining |

Die praktische Bedeutung dieser Klassifikation wird durch drei systemische Engpässe beim Training neuronaler Netze bestimmt: den Speicherbedarf der Optimizer-Zustände, den Speicherbedarf der Basisgewichte und Aktivierungen während der Backpropagation sowie die Serving-Latenz. In frühen Studien der Jahre 2019–2021 wurde die Reduzierung der Anzahl trainierbarer Parameter häufig mit proportionalen GPU-Speichereinsparungen gleichgesetzt. Großangelegte empirische Audits von Lialin et al. (2023) und Aktivierungsanalysen von Zhang et al. (2023) zeigten jedoch, dass dieser Zusammenhang nichtlinear ist: Selbst wenn 99,5 % der Gewichte des Basisnetzes eingefroren sind, erfordert die Backpropagation durch Adapter weiterhin das Speichern von Zwischenaktivierungen, während die eingefrorene 65B-Parameter-Basis selbst im 16-Bit-Format rund 130 GB belegt. Es war die schrittweise Beseitigung dieser Engpässe – zuerst Optimizer-Zustände, dann Speicherung der Basisgewichte, dann Aktivierungen und schließlich Reasoning-Qualität –, die die gesamte chronologische Entwicklungslogik des Fachgebiets vorgab.

## **2018–2019: Universelles Transfer Learning und die ersten additiven Adapter**

### **2018: ULMFiT und die Entstehung stabilen Fine-Tunings von Sprachmodellen**

Vor 2018 war Transfer Learning in der Verarbeitung natürlicher Sprache (NLP) weitgehend auf die Übertragung statischer Wort-Embeddings in der ersten Schicht eines Netzes beschränkt. **ULMFiT** (*Universal Language Model Fine-Tuning*, Howard & Ruder, ACL 2018) demonstrierte, dass ein vortrainiertes Sprachmodell End-to-End und stabil auf eine Zielaufgabe ohne katastrophales Vergessen feinabgestimmt werden kann. Die Autoren formulierten ein dreistufiges Protokoll (Vortraining auf allgemeiner Domäne → Fine-Tuning des Sprachmodells auf Domänentexten → Klassifikator-Fine-Tuning) und führten drei algorithmische Techniken ein, die zum Standard wurden:

> 1. **Diskriminatives Fine-Tuning (Discriminative Fine-Tuning).** Da untere Schichten allgemeine linguistische Merkmale erfassen, während obere Schichten Domänensemantik kodieren, werden die Parameter $\theta$ in Schichten $\{\theta^1, \dots, \theta^L\}$ mit geometrisch abfallenden Lernraten partitioniert:
>
> $$\theta_t^l = \theta_{t-1}^l - \eta^l \cdot \nabla_{\theta^l} J(\theta), \qquad \eta^{l-1} = \frac{\eta^l}{2.6}$$
>
> Der empirisch abgestimmte Divisor 2,6 schützt die grundlegenden Repräsentationen der unteren Schichten vor Degradation.  
> 2. **Schräge dreieckige Lernraten (Slanted Triangular Learning Rates, STLR).** Die Lernrate $\eta_t$ steigt zunächst über einen Bruchteil $\text{cut\_frac}$ der Iterationen (typischerweise 0,1 der Gesamtschritte $T$) linear an und fällt anschließend mit einem Minimum-zu-Maximum-Verhältnis $\text{ratio}$ (typischerweise 32) sanft ab:
>
> $$\text{cut} = \lfloor T \cdot \text{cut\_frac} \rfloor, \quad p = \begin{cases} t / \text{cut}, & \text{if } t < \text{cut} \\ 1 - \dfrac{t - \text{cut}}{\text{cut} \cdot (\text{cut\_frac}^{-1} - 1)}, & \text{otherwise} \end{cases}, \quad \eta_t = \eta_{\max} \cdot \frac{1 + p \cdot (\text{ratio} - 1)}{\text{ratio}}$$
>
> Dieser Zeitplan etablierte den Standard für moderne Lernratenpläne mit Warmup und Decay.  
> 3. **Schrittweises Auftauen (Gradual Unfreezing).** Während der Klassifikationsphase beginnt das Training nur mit der letzten Schicht im aufgetauten Zustand, wonach in jeder Epoche eine weitere untere Schicht aufgetaut wird.

Über sechs Textklassifikations-Benchmarks hinweg senkte ULMFiT die Fehlerraten um 18–24 % (darunter 23,7 % auf AG News) und erreichte mit lediglich 100 gelabelten Beispielen die Qualität eines Trainings von Grund auf (from scratch) auf einem 100× größeren Datensatz.

### **2019: Additive Houlsby-Adapter (Bottleneck-Adapter)**

Als die Industrie zu Transformern (BERT, GPT-2) überging, zeigte sich, dass Full Fine-Tuning für jede Aufgabe einen eigenen, mehrere Gigabyte großen Gewichtscheckpoint erzeugt. Im Jahr 2019 führten Neil Houlsby und Koautoren (ICML 2019) **Adapter Tuning** (Houlsby-Adapter, *AdapterH*) ein – die erste systematische PEFT-Methode für Transformer-Architekturen.  
Alle ursprünglichen Netzgewichte werden eingefroren, und kompakte Module mit Bottleneck-Architektur und Residual-Verbindung werden nach den Self-Attention- und FFN-Teilschichten eingefügt:  

$$h_{\text{out}} = h + f(h W_{\text{down}}) W_{\text{up}}$$

wobei die Matrix $W_{\text{down}} \in \mathbb{R}^{d \times r}$ die versteckte Repräsentation $h \in \mathbb{R}^d$ in die Dimension $r \ll d$ komprimiert, $f(\cdot)$ eine nichtlineare Aktivierung ist und $W_{\text{up}} \in \mathbb{R}^{r \times d}$ die Dimensionalität wiederherstellt. Eine Initialisierung der Adaptergewichte nahe Null garantiert, dass sich der Block beim Start nahezu wie eine Identitätsabbildung verhält. Durch das Training von 0,1–6 % der Parameter erreichten Houlsby-Adapter das Niveau des Full Fine-Tunings. Eine schlankere Variante, **AdapterP** (Pfeiffer et al., 2020/2021), behielt lediglich einen Adapter nach dem FFN und LayerNorm bei. Nachfolgende Vergleichsanalysen deckten jedoch zwei gravierende Nachteile der Familie auf: AdapterP lag bei wachsender Modellskala um bis zu 15 Prozentpunkte hinter AdapterH zurück, und das sequentielle Einfügen von Schichten erhöhte die Inferenzlatenz um 20–60 %.

## **2020: Spärliche Adaption und die Hypothese der niedrigen intrinsischen Dimensionalität**

Im Jahr 2020 entstanden zwei neue Richtungen: selektive spärliche Aktualisierungen bestehender Gewichte sowie eine theoretische Begründung für die Kompression des Adaptionsraums. Beim **Diff Pruning** (Guo et al., ACL 2020/2021) werden aktualisierte Gewichte als $\theta = \theta_0 + \delta$ geschrieben, wobei dem Delta-Vektor $\delta$ über stochastische Masken eine differenzierbare Approximation der $L_0$-Norm auferlegt wird:

$$\min_{\delta} \; \mathcal{L}(\theta_0 + \delta) + \lambda \|\delta\|_0$$

Obwohl nach dem Training nur etwa 0,5 % der Parameter modifiziert sind, erfordert das Training selbst die Speicherung dichter Masken und volldimensionaler Gradienten (bis zu 200 % der Basisparameteranzahl), was die praktische Verbreitung einschränkte. Im selben Jahr demonstrierten Zhao et al. (EMNLP 2020) wettbewerbsfähige Ergebnisse durch das Erlernen binärer Masken über eingefrorenen Sprachmodellen.  
Der zentrale theoretische Durchbruch des Jahres war **„Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning“** von Aghajanyan et al. (2020 / ACL 2021). Durch Optimierung eines kompakten Vektors $\theta^d \in \mathbb{R}^d$, der über die Fastfood-Transformation in den vollen Gewichtsraum $\mathbb{R}^D$ projiziert wird ($\theta^D = \theta_0^D + P(\theta^d)$ – das Intrinsic-SAID-Schema), maßen die Autoren die intrinsische Dimensionalität $d_{90}$ (die minimalen Freiheitsgrade, die erforderlich sind, um 90 % der Qualität des Full Fine-Tunings zu erreichen). Für RoBERTa-base (125M Parameter) betrug $d_{90}$ lediglich 896 Parameter (gegenüber 0,3M beim späteren LoRA), und je größer die Vortrainings-Skala eines Modells war, desto *niedriger* wurde seine intrinsische Dimensionalität bei Downstream-Aufgaben. Dieses Gesetz ebnete direkt den Weg für den konzeptionellen Durchbruch des Jahres 2021.

## **2021: Die LoRA-Revolution, selektives Fine-Tuning und Soft Prompts**

### **LoRA (Low-Rank Adaptation, Hu et al.)**

Im Juni 2021 veröffentlichten Forscher von Microsoft Research **LoRA** (ICLR 2022), das zum Basisstandard für parameter-effizientes Fine-Tuning wurde. Indem die Hypothese der niedrigen intrinsischen Dimensionalität auf das *Inkrement* $\Delta W$ jeder linearen Matrix $W_0 \in \mathbb{R}^{d \times k}$ eines Transformers übertragen wird, friert LoRA $W_0$ ein und stellt die Aktualisierung als Produkt zweier Niedrigrangmatrizen $B \in \mathbb{R}^{d \times r}$ und $A \in \mathbb{R}^{r \times k}$ mit $r \ll \min(d, k)$ dar:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x$$

Hierbei ist $\alpha$ ein Skalierungshyperparameter (oft fest auf 16/32 gesetzt oder proportional zum Rang als $\alpha = 2r$ gewählt), der die Größe der Aktualisierung bei variierendem $r$ stabilisiert.  
Die Initialisierung ist so gestaltet, dass das Training identisch zum Basismodell beginnt: $A$ wird mit zufälligem Gaußschem Rauschen (oder einer Kaiming-Gleichverteilung in der Hugging-Face-PEFT-Bibliothek) gefüllt und $B$ strikt mit Nullen, sodass bei Schritt Null $\Delta W = BA = 0$ gilt. Der entscheidende ingenieurtechnische Vorteil lag in der Linearität der Transformation: Nach Abschluss des Trainings wird der Adapter mathematisch in die Basisgewichte eingefaltet:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

was **keinerlei Inferenz-Overhead** verursacht – das Modell läuft mit exakt derselben Latenz wie das ursprüngliche Netz. Aus Perspektive der Optimierungsdynamik nehmen die Gradienten bezüglich der Adaptermatrizen folgende Form an:

$$\nabla_A \mathcal{L} = \frac{\alpha}{r} B^\top (\nabla_W \mathcal{L}), \qquad \nabla_B \mathcal{L} = \frac{\alpha}{r} (\nabla_W \mathcal{L}) A^\top$$

Für eine kleine Lernrate $\eta$ nähert sich die effektive Matrixänderung pro Iteration $\Delta W_{t+1} - \Delta W_t \approx -\eta \left(\frac{\alpha}{r}\right)^2 (B_t B_t^\top \nabla_W \mathcal{L} + \nabla_W \mathcal{L} A_t^\top A_t)$ an, was bedeutet, dass LoRA mathematisch als impliziter Kompressor der vollständigen Gradienten der Basisschicht wirkt.  
Bei GPT-3 175B verringerte die Anwendung von LoRA ($r = 4$ auf $W_q, W_v$-Projektionen) die Anzahl trainierbarer Parameter um das 10.000× (auf 4,7M, etwa 0,003–0,01 % der Basis), senkte den Trainings-VRAM um das 3× (von 1,2 TB auf 350 GB), schrumpfte die Checkpoint-Größe von 350 GB auf 35 MB (sodass 100 spezialisierte Adapter in 354 GB statt 35 TB passten) und beschleunigte das Training um rund 25 % (der Durchsatz auf einer V100 stieg von 32,5 auf 43,1 Token/s). Gleichzeitig erreichte LoRA auf MNLI-matched 91,7 % gegenüber 89,5 % beim Full Fine-Tuning.

### **Parallele Richtungen im Jahr 2021: BitFit, Prefix-/Prompt-Tuning, Compacter und FishMask**

Im selben Jahr entstanden alternative PEFT-Zweige, die Adaption ohne Matrixfaktorisierung von Gewichten erreichten. **BitFit** (Ben-Zaken et al., 2021 / ACL 2022) zeigte, dass das Auftauen ausschließlich der Bias-Vektoren – etwa 0,05–0,1 % der Parameter – konkurrenzfähige NLU-Ergebnisse erzielt. **Prefix-Tuning** (Li & Liang, 2021) stellte trainierbare kontinuierliche Präfixvektoren $P_K, P_V \in \mathbb{R}^{l_p \times d}$ den Keys und Values jeder Attention-Schicht voran – $\text{Attn}(Q, [P_K; K], [P_V; V])$ – und nutzte während des Trainings ein zusätzliches MLP-Netz zur Stabilisierung der Konvergenz. **Prompt Tuning** (Lester et al., 2021) vereinfachte diese Idee zu „Soft Tokens“ ausschließlich am Netzeingang (~0,1 % der Parameter) und zeigte, dass die Lücke zum Full Fine-Tuning oberhalb von 10B Parametern verschwindet, während **P-Tuning** (Liu et al.) eine flexible Prompt-Platzierung mit einem LSTM-Encoder hinzufügte. Schließlich komprimierte **Compacter** (Karimi Mahabadi et al., 2021) Adapter über hyperkomplexe Kronecker-Produkte auf 0,05–0,07 % der Parameter, und **FishMask** (Sung et al., 2021) nutzte eine diagonale Approximation der Fisher-Informationsmatrix, um selektiv die 0,01–0,5 % wichtigsten Gewichte zu trainieren.

## **2022: Vereinheitlichung von PEFT, Aktivierungsskalierung und die Entstehung von RLHF**

### **Eine einheitliche Sicht auf PEFT, (IA)³, DyLoRA und Tensorprodukte**

Im Jahr 2022 vereinheitlichte **Towards a Unified View of Parameter-Efficient Transfer Learning** (He et al., ICLR 2022) Adapter, Prefix-Tuning und LoRA in einer gemeinsamen mathematischen Formulierung, die versteckte Zustände mittels $h \leftarrow h + s \cdot \Delta h$ modifiziert. Dies führte zu hybriden Architekturen wie **MAM Adapter** (Kombination skalierter paralleler Adapter im FFN mit Präfixen in der Attention; 0,5 % Parameter) und **UniPELT** (Mao et al., ACL 2022; gegatete Kombination aus LoRA, Präfixen und Adaptern; 1,0 % Parameter), obwohl unabhängige Tests später eine erhöhte Hyperparameter-Empfindlichkeit unter ressourcenbeschränkten Bedingungen offenbarten.  
Gleichzeitig entstanden drei bedeutende alternative Parametrisierungsmechanismen. **(IA)³** (*Infused Adapter by Inhibiting and Amplifying Inner Activations*, Liu et al., NeurIPS 2022) ersetzte Matrixadapter durch elementweise Aktivierungsskalierung über drei gelernte Vektoren $l_k, l_v, l_{\text{ff}}$:

$$\text{Attn}(Q, l_k \odot K, l_v \odot V), \qquad \text{FFN}(x) = (l_{\text{ff}} \odot \gamma(x W_1)) W_2$$

Mit nur 0,02 % der Parameter demonstrierte (IA)³, dass Few-Shot-PEFT das In-Context-Learning in der Genauigkeit übertrifft und bei der Inferenz wesentlich günstiger ist. **DyLoRA** (Valipour et al., 2022) führte eine stochastische Rang-Trunkierung (analog zu Nested Dropout) ein, die ein einzelnes $(A, B)$-Paar gleichzeitig über einen Bereich von Rängen $b \in [1, r_{\max}]$ ohne erneute Durchläufe trainiert. Weitere algebraische Ausdrucksstärke lieferten **LoHa** (Hadamard-Produkt von Niedrigrangfaktoren) und **KronA** (Kronecker-Produkt, 0,07 % Parameter).

### **InstructGPT und der Aufstieg von RLHF/PPO**

Im Jahr 2022 erfuhr das eigentliche Ziel des Fine-Tunings eine radikale Verschiebung. OpenAIs **InstructGPT**-Studie (Ouyang et al., 2022) zeigte, dass Supervised Fine-Tuning (SFT) allein nicht ausreicht, um komplexen Nutzerabsichten zu folgen, und etablierte die dreistufige **RLHF**-Pipeline (*Reinforcement Learning from Human Feedback*):

> 1. **Supervised Fine-Tuning (SFT)** auf Expertendemonstrationen zur Gewinnung einer Basis-Policy $\pi_{\text{SFT}}$.  
> 2. **Training des Reward-Modells** $r_\phi(x, y)$ auf von Menschen eingestuften Antwortpaaren $(y_w \succ y_l \mid x)$ unter dem Bradley–Terry-Modell:
>
> $$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \right]$$
>  
> 3. **Policy-Optimierung mittels PPO (PPO-ptx):** Maximierung des vorhergesagten Rewards mit einer KL-Strafe gegen ein Abdriften von $\pi_{\text{ref}} = \pi_{\text{SFT}}$ (Verhinderung von Reward Hacking) zuzüglich einer Beimischung von Vortrainingsgradienten:
>
> $$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \Big[ r_\phi(x, y) - \beta \, \mathbb{D}_{\text{KL}}\big[\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big] \Big] + \gamma \, \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}} \big[ \log \pi_\theta(x) \big]$$

Der Effekt war dramatisch: Menschliche Bewerter bevorzugten Ausgaben eines ausgerichteten 1,3B-InstructGPT-Modells gegenüber dem 175B-Basismodell GPT-3. Die Notwendigkeit, vier schwere Modelle gleichzeitig im Speicher zu halten (Policy, Referenzmodell, Reward-Modell und Critic), sowie die Instabilität von PPO lösten jedoch in den Jahren 2023–2025 eine Welle von Vereinfachungen aus.
## **2023: Quantisierung (QLoRA), adaptive Ränge (AdaLoRA), langer Kontext, DPO und Adapter-Merging**

Nach der Veröffentlichung der offenen LLaMA-Gewichte brachte das Jahr 2023 Durchbrüche an fünf Fronten zugleich: adaptive Rangbudgetierung, 4-Bit-Training auf einer einzelnen GPU, Kontexterweiterung, kritikermodellfreies Preference Alignment und Adapter-Merging.

### **AdaLoRA: Adaptive Rangbudget-Zuweisung (Zhang et al., ICLR 2023)**

Standard-LoRA weist jeder Schicht und jeder Matrix $(W_q, W_k, W_v, W_o, \text{MLP})$ denselben festen Rang $r$ zu, obwohl sich Module in ihrem Beitrag zur Adaption stark unterscheiden. **AdaLoRA** (Zhang et al., 2023) parametrisiert das Update in einer Form, die eine Singulärwertzerlegung (SVD) nachahmt, ohne in jedem Schritt eine kostspielige exakte SVD zu erfordern:

$$W = W_0 + \Delta W = W_0 + P \Lambda Q$$

wobei $P \in \mathbb{R}^{d_1 \times r}$ und $Q \in \mathbb{R}^{r \times d_2}$ linke bzw. rechte Singulärvektoren repräsentieren und $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_r)$ die Diagonalmatrix der Singulärwerte ist. Orthogonalität wird über einen Strafterm im Loss erzwungen:

$$\mathcal{R}(P, Q) = \|P^\top P - I\|_F^2 + \|Q Q^\top - I\|_F^2$$

Die Wichtigkeit jedes Tripletts $(P_{*, i}, \lambda_i, Q_{i, *})$ wird über das Gewicht-Gradienten-Produkt $I(\theta) = |\theta \cdot \nabla_\theta \mathcal{L}|$ bewertet. Um stochastisches Rauschen zu unterdrücken, werden eine exponentiell geglättete Sensitivität $\bar{I}^{(t)}$ und eine Unsicherheitsschätzung $U^{(t)}$ eingeführt:

$$\bar{I}^{(t)}(\theta) = \beta_1 \bar{I}^{(t-1)}(\theta) + (1 - \beta_1) I^{(t)}(\theta), \qquad U^{(t)}(\theta) = \beta_2 U^{(t-1)}(\theta) + (1 - \beta_2) \big| I^{(t)}(\theta) - \bar{I}^{(t)}(\theta) \big|$$

Der resultierende Element-Score $s(\theta) = \bar{I}^{(t)}(\theta) \cdot U^{(t)}(\theta)$ wird pro Triplett aggregiert. Ausgehend von einem höheren Anfangsrang $r_{\text{init}}$ setzt ein globaler Scheduler die am wenigsten signifikanten $\lambda_i$ in „redundanten“ Schichten schrittweise auf null und weist das Budget kritischen FFN-Blöcken sowie oberen Attention-Schichten neu zu. Auf DeBERTaV3-base (GLUE) erreichte AdaLoRA (1,27 Mio. Parameter) im Durchschnitt 89,46 % gegenüber 88,50 % bei LoRA (1,33 Mio.) und 88,25 % bei vollständigem Fine-Tuning; bei einem Budget von unter 0,1 % der Parameter erzielte es +1,2 % F1 auf SQuAD 2.0.

### **QLoRA: 4-Bit-Demokratisierung des Fine-Tunings (Dettmers et al., NeurIPS 2023)**

Während LoRA den Speicherbedarf der Optimizer-Zustände drastisch senkte, blieb das Laden des Basismodells selbst in BF16 die zentrale Hürde. **QLoRA** (Dettmers et al., Mai 2023) reduzierte den VRAM-Bedarf für das Fine-Tuning eines 65B-Modells von über 780 GB auf unter 48 GB und ermöglichte damit das Training auf einer einzelnen GPU, ohne die Qualität eines 16-Bit-Trainings zu verschlechtern. QLoRA stützt sich auf drei Innovationen:

> 1. **4-bit NormalFloat (NF4).** Ein informationstheoretisch optimaler 4-Bit-Datentyp für normalverteilte Gewichte $\mathcal{N}(0, \sigma^2)$. Im Gegensatz zu gleichmäßigem INT4 werden die 16 Quantisierungsstufen von NF4 aus Quantilen der Standardnormalverteilung gebildet (7 negative Stufen, exakt 0 und 8 positive Stufen, normiert auf $[-1, 1]$), wodurch die Auflösung nahe null konzentriert wird:
>
> $$q_i = \frac{1}{2}\left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right)$$
>
> Berechnete 16 NF4-Stufen: [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0910, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0].  
> 2. **Double Quantization (DQ).** Bei blockweiser Quantisierung mit Blockgröße 64 beanspruchen FP32-Skalierungskonstanten $c_2^{\text{FP32}}$ $32 / 64 = 0,500$ Bit pro Parameter. Eine erneute Quantisierung der Skalierungskonstanten selbst in 8-Bit-FP8 in Blöcken zu 256 mit Konstanten zweiter Ebene $c_1^{\text{FP32}}$ senkt den Overhead auf $8/64 + 32/(64 \cdot 256) \approx 0,127$ Bit pro Parameter – eine Nettoersparnis von 0,373 Bit pro Parameter bzw. rund 3,03 GB bei einem 65B-Modell.  
> 3. **Paged Optimizers.** Nutzung von CUDA Unified Memory, um AdamW-Optimizer-Zustände bei Aktivierungsspitzen (Gradient Checkpointing auf langen Sequenzen) automatisch in den System-RAM auszulagern und beim Optimizer-Schritt zurück in den VRAM zu laden.

Während der Forward- und Backward-Passes werden die Gewichte on-the-fly von NF4 in den Compute-Dtype BF16 dequantisiert, während Gewichtsgradienten ausschließlich für die 16-Bit-Adapter $L_1, L_2$ berechnet werden:

$$Y^{\text{BF16}} = X^{\text{BF16}} \, \text{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{FP8}},\, W^{\text{NF4}}\right) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

Im Durchschnitt über 5-Shot-MMLU auf LLaMA 7B–65B (Alpaca und FLAN v2) erreichte QLoRA mit NF4+DQ 53,1 % gegenüber 53,0 % für BF16 und 52,2 % für FP4, während das feingetunte Modell **Guanaco 65B** innerhalb von 24 Stunden auf einer einzelnen GPU 99,3 % der ChatGPT-Qualität auf Vicuna erreichte.  
Eine wesentliche Einschränkung des klassischen QLoRA blieb der Genauigkeitsverlust beim direkten Mergen eines 16-Bit-Adapters in eine 4-Bit-Basis (was ein erneutes Laden der BF16-Basis zum Mergen erforderte) sowie die Divergenz im 2-Bit-Modus aufgrund des anfänglichen Quantisierungsfehlers $W - q_N(W)$. Ende 2023 entstanden zwei gezielte Lösungen. **LoftQ** (Li et al., Oktober 2023 / ICLR 2024) alterniert vor dem Training iterativ zwischen Residualquantisierung und SVD-Adapter-Initialisierung:

$$Q_t = q_N\!\left(W - A_{t-1} B_{t-1}^\top\right), \qquad (A_t, B_t) = \text{SVD}_r(W - Q_t)$$

Im 2-Bit-NF2-Modus auf DeBERTaV3-base erzielte LoftQ über +8 Prozentpunkte auf MNLI (87,3–88,0 % gegenüber 76,5–79,9 % bei QLoRA) und konvergierte zuverlässig auf CoLA (59,1–60,5), wo QLoRA divergierte. **QA-LoRA** (Xu et al., 2023 / ICLR 2024) richtete wiederum die Adapter-Dimensionalität an den Quantisierungsgruppen aus und ermöglichte so das Gewichts-Merging direkt im quantisierten Raum ohne Rückkehr zu FP16.

### **Weitere Schlüsselinnovationen 2023: Aktivierungen, Kompression, langer Kontext, DPO und Merging**

Parallel zu QLoRA und AdaLoRA schlossen Forschende fünf weitere systemische Engpässe. **LoRA-FA (Frozen-A)** (Zhang et al., August 2023) adressierte den *Aktivierungs*-Speicher: Durch das Einfrieren der zufällig initialisierten Matrix $A$ und das ausschließliche Training von $B$ muss während der Backpropagation nur noch die komprimierte Projektion $XA \in \mathbb{R}^{b \times s \times r}$ mit einem Bedarf von $8 b s r L$ Bytes im 16-Bit-Format gespeichert werden ($\nabla_B \mathcal{L} = (XA)^\top \nabla_Y \mathcal{L}$), wodurch der Spitzen-VRAM auf LLaMA2-7B von 55,6 GB auf 42,3 GB sank (bis zu 1,4× Ersparnis). **VeRA** (Kopiczko et al., Oktober 2023 / ICLR 2024) fror gemeinsame Zufallsmatrizen $A$ und $B$ über alle Schichten hinweg ein (rekonstruiert aus einem einzigen Seed) und ließ nur zwei diagonale Skalierungsvektoren $d$ und $b$ trainierbar:

$$h = W_0 x + \Lambda_b B \Lambda_d A x$$

wodurch die Parameteranzahl von $2 L_{\text{tuned}} d_{\text{model}} r$ auf $L_{\text{tuned}}(d_{\text{model}} + r)$ gesenkt und die Adapterdatei um das 10- bis 100-Fache (auf wenige hundert Kilobyte) geschrumpft wurde. **rsLoRA** (Kalajdzievski, November 2023) beseitigte das Verschwinden der Gradienten (Gradient Vanishing) bei hohen Rängen ($r \ge 64$), indem der Faktor $\alpha / r$ durch den rangstabilisierten Multiplikator $\alpha / \sqrt{r}$ ersetzt wurde:

$$h = W_0 x + \frac{\alpha}{\sqrt{r}} (B A) x$$

was eine effektive Skalierung der Adapterkapazität nach oben ermöglichte.  
Das Problem der Kontextfenster-Erweiterung wurde von **LongLoRA** (Chen et al., September 2023 / ICLR 2024) angegangen. Um die quadratische Trainingskomplexität $O(n^2)$ zu umgehen, führte die Methode **Shifted Sparse Attention ($\text{S}^2\text{-Attn}$)** ein: Die Attention-Köpfe werden halbiert, die Token der zweiten Hälfte werden um die halbe Gruppengröße verschoben, und Attention wird lokal innerhalb von Gruppen berechnet (analog zum Swin Transformer), wodurch der durchgängige Informationsfluss erhalten bleibt. Zur Inferenzzeit kehrt das Modell zur standardmäßigen Full Attention zurück (kompatibel mit FlashAttention-2). Bemerkenswerterweise deckten die Autoren die Notwendigkeit auf, Embedding- (<2 % der Parameter) und Normalisierungsschichten (≤0,004 %) aufzutauen. Bei 65.536 Token sank der FLOPs-Anteil der Attention von 72,2 % auf 39,4 %, und auf einem einzelnen 8×A100-Knoten wurde der Kontext von LLaMA2-7B auf 100.000 Token erweitert (PG-19-Perplexität von 2,48–2,50 gegenüber 2,98–3,73 bei Vanilla-LoRA).  
Im Bereich Alignment löste **DPO** (*Direct Preference Optimization*, Rafailov et al., Mai 2023) einen Paradigmenwechsel aus, indem sowohl das Reward-Modell als auch die PPO-Schleife eliminiert wurden. Aus der KL-regularisierten Reward-Maximierung folgt ein geschlossener Ausdruck für die optimale Policy:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right) \implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

Durch Einsetzen in das Bradley–Terry-Modell kürzt sich die Zustandssumme $Z(x)$ heraus und es ergibt sich ein direkter Klassifikations-Loss über Paare $(y_w, y_l)$:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

Gemäß aggregierten Replikationen aus der Industrie nähert sich DPO der PPO-Qualität auf MT-Bench bis auf 0,3 Punkte an – bei rund 10× geringerem Rechenaufwand.  
Schließlich wurden zum Zusammenführen unabhängig trainierter Modelle und Adapter ohne Rauschinterferenzen oder Vorzeichenkonflikte **TIES-Merging** (Yadav et al., NeurIPS 2023) und **DARE** (Yu et al., 2023) eingeführt. Ausgehend von Task-Vektoren $\tau_t = \theta_t - \theta_{\text{init}}$ durchläuft TIES-Merging drei Schritte: (1) **Trim** – Nullsetzen der betragsmäßig kleinsten Parameter unter Beibehaltung der oberen $k\%$ (ergibt $\hat{\tau}_t$); (2) **Elect Sign** – Auswahl des dominanten Vorzeichens anhand des Gesamtbetrags $\gamma_m^p = \text{sgn}\!\left(\sum_{t=1}^n \hat{\tau}_t^p\right)$; (3) **Disjoint Merge** – Mittelung ausschließlich der von null verschiedenen Werte $\hat{\tau}_t^p$, die mit dem gewählten Vorzeichen übereinstimmen, was zu den finalen Gewichten $\theta_m = \theta_{\text{init}} + \lambda \tau_m$ führt. **DARE** (*Drop And REscale*) verwirft zunächst zufällig einen Anteil $p$ der Delta-Gewichte und skaliert den Rest mit $\frac{1}{1-p}$ neu, wodurch der Erwartungswert erhalten bleibt und Kollisionen gedämpft werden (der Hybrid **DARE-TIES** wurde zum Standard in MergeKit und PEFT).

## **2024: Gewichtszerlegung (DoRA), spektrale Initialisierung (PiSSA/OLoRA), Gradientenprojektion (GaLore) und kritikermodellfreies RL**

Im Jahr 2024 wurden die zentralen Herausforderungen darin gesehen, die Lücke in der Trainingsdynamik zwischen PEFT und vollständigem Fine-Tuning zu schließen, die Konvergenz durch mathematisch fundierte Initialisierung zu beschleunigen, Vollrang-Optimierung auf Consumer-GPUs zu ermöglichen und schwerfällige Kritikermodelle zu eliminieren.

### **DoRA: Gewichtszerlegung in Betrag und Richtung (Liu et al., ICML 2024 Oral)**

In **DoRA** (*Weight-Decomposed Low-Rank Adaptation*, ICML 2024 Oral – 1,5 % Akzeptanzrate) deckte NVIDIA Research die Grundursache für die Divergenz zwischen der Dynamik von LoRA und vollständigem Fine-Tuning auf. Durch Zerlegung einer Gewichtsmatrix $W \in \mathbb{R}^{d \times k}$ in einen Betragsvektor $m \in \mathbb{R}^{1 \times k}$ und eine Richtungskomponente $V \in \mathbb{R}^{d \times k}$ stellten die Autoren fest, dass Betrags- und Richtungsupdates beim vollständigen Fine-Tuning eine **negative Korrelation** aufweisen (das Netz kann die Richtung subtil drehen, ohne die Norm stark zu verändern), während sie im klassischen LoRA durch eine **positive Korrelation** gekoppelt sind, was die Genauigkeit bei feinkörniger Abstimmung einschränkt.  
DoRA entkoppelt diese beiden Freiheitsgrade explizit:

$$W' = m \cdot \frac{V + \Delta V}{\|V + \Delta V\|_c} = m \cdot \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}$$

wobei $\|\cdot\|_c$ die spaltenweise $L_2$-Vektornorm bezeichnet, $m$ mit $\|W_0\|_c$ initialisiert und direkt trainiert wird (was lediglich ~0,01 % zusätzliche Parameter bedeutet) und LoRA ausschließlich die Richtungsverschiebung übernimmt. Um den Speicher nicht mit einem Backward-Graphen durch die Nenner-Norm zu überlasten, wird $C = \|V'\|_c$ vom Gradientengraphen abgetrennt (Gradient Detachment), was zu einem vernachlässigbaren Genauigkeitsverlust führt. Nach dem Training wird $W'$ ohne zusätzliche Inferenzlatenz zu einer einzigen Matrix gefaltet.  
Auf acht Commonsense-Reasoning-Benchmarks übertraf DoRA LoRA über die gesamte LLaMA-Familie hinweg: +3,7 Prozentpunkte bei LLaMA-7B (78,4 % vs. 74,7 %), +1,0 Prozentpunkt bei LLaMA-13B (81,5 % vs. 80,5 %), +2,1 Prozentpunkte bei LLaMA2-7B (79,7 % vs. 77,6 %) und +4,4 Prozentpunkte bei LLaMA3-8B (85,2 % vs. 80,8 %). Besonders ausgeprägt ist der Gewinn bei extrem niedrigen Rängen: Bei $r = 4$ behält DoRA eine Genauigkeit von 61,89 % gegenüber 39,49 % bei LoRA, und bei $r = 8$ erreicht es 77,96 % gegenüber 40,74 %. Die Kombination von DoRA mit 4-Bit-Basisquantisierung (**QDoRA**) ermöglichte es, QLoRA auf ressourcenbeschränkter Hardware zu übertreffen.

### **LoRA+: Asymmetrie der Lernraten (Hayou et al., ICML 2024)**

Eine Analyse von LoRA im Rahmen der Infinite-Width-Theorie ($\mu\text{P}$, Tensor Programs; Hayou et al., Februar 2024) zeigte, dass aufgrund der transponierten Dimensionen von $A \in \mathbb{R}^{r \times n}$ und $B \in \mathbb{R}^{n \times r}$ eine einheitliche Lernrate $\eta_A = \eta_B$ in breiten Netzen zu einer suboptimalen Feature-Learning-Dynamik führt. Um Feature-Updates der Ordnung $\Theta(1)$ für $n \to \infty$ aufrechtzuerhalten, ist eine asymmetrische Skalierung erforderlich:

$$\eta_A = \Theta(n^{-1}), \qquad \eta_B = \Theta(1) \implies \eta_B = \lambda \eta_A, \quad \lambda \gg 1$$

In der Praxis beschleunigt die Wahl eines festen Multiplikators $\lambda > 1$ (etwa 16 in typischen LLM-Konfigurationen) die Konvergenz um bis zu 2× und verbessert die Genauigkeit um 1–2 % ohne zusätzlichen Speicher- oder Rechenaufwand.

### **Spektrale Initialisierung und alternative Basen: PiSSA, OLoRA, EVA, IR-QLoRA und FourierFT**

Im Jahr 2024 zeigten mehrere Arbeiten zeitgleich, dass der Ersatz der zufälligen Initialisierung von $(A, B)$ durch eine strukturelle Zerlegung der Basismatrix oder der Aktivierungen die Konvergenz drastisch beschleunigt. **PiSSA** (*Principal Singular Values and Singular Vectors Adaptation*, Meng et al., NeurIPS 2024) führt eine schnelle SVD von $W = U \Sigma V^\top$ durch und platziert die oberen $r$ Singulärkomponenten in den trainierbaren Matrizen $B$ und $A$ sowie den „Tail“ im eingefrorenen Residuum $W^{\text{res}}$:

$$W = W^{\text{pri}} + W^{\text{res}}, \qquad B = U_{[:, :r]} \Sigma_{[:r, :r]}^{1/2}, \quad A = \Sigma_{[:r, :r]}^{1/2} V_{[:, :r]}^\top, \quad W^{\text{res}} = W - B A$$

Dieses Schema adaptiert die Hauptrichtungen der Basisgewichte vom ersten Schritt an. In der 4-Bit-Variante **QPiSSA** wird genau das Residuum $W^{\text{res}}$ nach NF4 quantisiert, was den Quantisierungsfehler im Durchschnitt um 19–20 % senkt (und um bis zu 49 % bei den Key-Projektionen von LLaMA-3-70B) und die GSM8K-Genauigkeit von LLaMA-3-70B von 81,73 % (QLoRA) auf 86,05 % steigert. Das eng verwandte **OLoRA** (Büyükakyüz, Juni 2024) ersetzt die SVD durch eine schnelle schlanke QR-Faktorisierung $W = QR$ ($B = Q_{[:, :r]}$, $A = R_{[:r, :]}$, $W_{\text{res}} = W - sBA$) und verbessert die Konditionierung der Gradienten bei minimalen einmaligen Initialisierungskosten.  
Innerhalb der quantisierungsbewussten Adaption 2024 stach neben LoftQ und QA-LoRA insbesondere **IR-QLoRA** (Qin et al., 2024) hervor, das den Informationsverlust unter 4-Bit-Quantisierung minimiert, indem es Entropie und Verteilungsstatistiken der Gewichte zusammen mit Low-Rank-Adaptern bewahrt. Datenabhängige Initialisierung wurde durch **EVA** (Paischer et al., 2024 – SVD der Eingangsaktivierungen mit Rangzuweisung nach erklärter Varianz) und **CorDA** (Yang et al., 2024 – beschleunigter Adaptionsmodus IPM und Wissenserhaltungsmodus KPM) vorangetrieben. Jenseits von Matrixprodukten eröffneten **FourierFT** (Gao et al., ICML 2024 – Lernen dünnbesetzter 2D-DFT-Koeffizienten, das LoRA auf LLaMA2-7B mit 0,064 Mio. statt 33,5 Mio. Parametern übertraf) und **RED** (*Representation Editing* – direkte Skalierung und Verschiebung versteckter Vektoren $h_2 = l_{\text{scaling}} \odot h_1 + l_{\text{bias}}$) nicht-matrixbasierte Wege.

### **GaLore und Q-GaLore: Vollrang-Training durch Gradientenprojektion (Zhao et al., ICML 2024)**

**GaLore** (*Gradient Low-Rank Projection*, Zhao et al., März 2024) verlagerte die Niedrigrang-Approximation von den Gewichten auf die *Gradienten* und zeigte, dass die Gradientenmatrix $G_t = -\nabla_W \phi_t(W_t) \in \mathbb{R}^{m \times n}$ ($m \le n$) während des Trainings niedrigrangig wird. Alle $T$ Schritte wird ein orthogonaler Projektor $P_t = U_{[:, :r]} \in \mathbb{R}^{m \times r}$ mittels SVD des Gradienten berechnet; die Adam-Momente $(M_t, V_t)$ werden anschließend im kompakten Raum $\mathbb{R}^{r \times n}$ gepflegt, und der resultierende Schritt wird in den vollständigen Gewichtsraum zurückprojiziert:

$$R_t = P_t^\top G_t, \qquad N_t = \text{AdamUpdate}(R_t), \qquad W_{t+1} = W_t + \eta \alpha \, P_t N_t$$

Da der Unterraum $P_t$ periodisch wechselt, bleibt das kumulierte Update auf $W$ vollrangig. Der gesamte Speicherbedarf für Gewichte und Optimizer-Zustände beträgt $(mn + mr + 2nr)$ gegenüber $(mn + 3mr + 3nr)$ bei LoRA. Kombiniert mit 8-Bit-Adam und schichtweisen Gewichtsupdates reduzierte **8-bit GaLore** den VRAM für das LLaMA-7B-Pretraining auf C4 von 58 GB auf 22,0 GB (−63,3 % Gesamtspeicher und −82,5 % Optimizer-Speicher), sodass ein Vollrang-7B-Training auf eine einzelne Consumer-RTX 4090 (24 GB) mit ~14,6–15 Validierungsperplexität über 20 Mrd. Token passte. Sein quantisierter Nachfolger **Q-GaLore** (INT4-Projektion und schichtweise Ranganpassung) trainierte LLaMA-7B von Grund auf auf einer einzelnen RTX 4060 Ti (16 GB).

### **Kritikermodellfreies RL und referenzmodellfreies Alignment: GRPO, RLOO, ORPO, SimPO und KTO**

Im Jahr 2024 vollzog sich eine systemische Abkehr vom teuren PPO-RLHF-Schema in zwei Richtungen. Im Online-RL führte **DeepSeekMath** (Shao et al., Februar 2024) **GRPO** (*Group Relative Policy Optimization*) ein, das vollständig auf das Kritikermodell verzichtet und rund 40 % GPU-Speicher einspart. Für jeden Prompt $q$ wird eine Gruppe von $G$ Ausgaben $\{o_1, \dots, o_G\}$ mit Rewards $\{r_1, \dots, r_G\}$ aus der alten Policy $\pi_{\theta_{\text{old}}}$ gesampelt, und der Advantage jedes Tokens in Antwort $o_i$ wird durch gruppeninterne Standardisierung definiert:

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

Die GRPO-Zielfunktion kombiniert das geclippte Surrogat von PPO mit einem garantiert nichtnegativen, erwartungstreuen KL-Divergenz-Schätzer über die gesampelten Token:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\Big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$

wobei $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ und $\mathbb{D}_{\text{KL}} \approx \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$. Das verwandte **RLOO** (*REINFORCE Leave-One-Out*, Ahmadian et al., 2024) schätzt den Advantage über eine Leave-One-Out-Baseline aus den übrigen $G-1$ Gruppen-Rollouts: $\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j$.  
Im Offline-Alignment beseitigten drei neue Methoden die Notwendigkeit, ein Referenzmodell $\pi_{\text{ref}}$ vorzuhalten, und milderten den Längen-Bias von DPO. **ORPO** (Hong et al., EMNLP 2024) verschmolz SFT und Alignment über Odds-Ratios $\text{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$ zu einem einzigen monolithischen Loss:

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w \mid x) - \lambda \log \sigma\!\left( \log \frac{\text{odds}_\theta(y_w \mid x)}{\text{odds}_\theta(y_l \mid x)} \right)$$

Mistral-ORPO-$\beta$ (7B) erreichte in einer einzigen Trainingsphase 12,20 % auf AlpacaEval 2.0 und 7,32 auf MT-Bench. **SimPO** (Meng et al., NeurIPS 2024) definierte den impliziten Reward als *längennormierte* Log-Wahrscheinlichkeit mit einer Zielmarge $\gamma > 0$:

$$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]$$
  
Auf Gemma-2-9B-it steigerte eine einzelne SimPO-Iteration die längenkontrollierte Win-Rate auf AlpacaEval 2.0 von 51,1 % auf 74,6 % bei prägnanteren Antworten. Parallel dazu adaptierte **KTO** (Ethayarajh et al., 2024) die Prospect Theory von Kahneman und Tversky für das Training auf ungepaarten binären Signalen („gut“ / „schlecht“).

### **Skill-Komposition: LoRA Soups (CAT) und MoE-LoRA**

Um den „Seesaw-Effekt“ (Wippeffekt) beim Multitask-Training zu überwinden, rückte 2024 die modulare Adapter-Komposition in den Vordergrund. **LoRA Soups** (Prabhakar et al., Oktober 2024) führte die schichtweise lernbare Konkatenation **CAT** ein ($\Delta W^{(\ell)} = \sum_{i=1}^M \alpha_i^{(\ell)} B_i^{(\ell)} A_i^{(\ell)}$), bei der die Koeffizienten $\alpha_i^{(\ell)}$ in einer Epoche auf einem Kalibrierungs-Slice (5 % der Trainingsdatensätze) bei eingefrorenen Adaptern angepasst werden, wodurch Kreuzinterferenzen $B_i A_j$ eliminiert werden. Die Autoren vermerkten eine Einschränkung: Die Experimente deckten die binäre Komposition zweier Fähigkeiten ab, und in einem Robustheitstest mit drei Prompt-Formaten übertraf klassisches Datenmischen (DATA-MIX) weiterhin die Merging-Methoden. Im dynamischen Zweig kombinierten **MoELoRA** und **HydraLoRA** (Tian et al., 2024) eine gemeinsame Kompressionsmatrix $A$ mit mehreren spezialisierten Expansionsmatrizen $B_i$, die durch einen trainierbaren Router umgeschaltet werden.
## **2025: Die Ära des RLVR-Reasonings (DeepSeek-R1, DAPO), „LoRA Without Regret“ und der Prompt-Evolution (GEPA)**

Im Jahr 2025 festigte sich der Übergang vom imitativen SFT (das überwiegend Muster des Trainingsdatensatzes auswendig lernt) hin zum Reinforcement Learning mit verifizierbaren Belohnungen (**RLVR**), das die Generalisierung von Reasoning-Fähigkeiten vorantreibt.

### **DeepSeek-R1 und DAPO: Stabilisierung von großskaligem RL-Fine-Tuning**

Im Januar 2025 zeigte die Veröffentlichung von **DeepSeek-R1** (arXiv:2501.12948), dass die Anwendung von GRPO mit deterministischen Verifizierern (Prüfung mathematischer Ausdrücke, Code-Unit-Tests, formale Schema-Validierung) die Genauigkeit bei AIME-Mathematikolympiade-Aufgaben von 15,6 % auf 71,0 % steigert und dabei eine Selbstverifizierung sowie Revision von Zwischenschlussfolgerungen induziert.  
In offenen Reproduktionen auf Qwen2.5-32B stieß naives GRPO bei 30 Punkten auf AIME 2024 an eine Grenze – gegenüber 47 Punkten für DeepSeek-R1-Zero-Qwen-32B. Im März 2025 stellten ByteDance Seed und die Tsinghua-Universität **DAPO** (*Decoupled Clip and Dynamic sAmpling Policy Optimization*, Yu et al., 2025) vor, identifizierten vier Fehlerursachen und lieferten präzise Lösungen:

> 1. **Asymmetric Clipping (Clip-Higher).** Bei symmetrischem $\varepsilon = 0.2$ kann ein Token mit hoher Konfidenz und Wahrscheinlichkeit 0,9 auf 1,08 steigen (ohne je die Obergrenze zu erreichen), während ein seltenes exploratives Token mit Wahrscheinlichkeit 0,01 bei 0,012 geclippt wird, was zum Entropiekollaps führt. Die Entkopplung der Grenzen auf $\varepsilon_{\text{low}} = 0.2$ und $\varepsilon_{\text{high}} = 0.28$ hält die Generierungsentropie nahe 0,4 und bewahrt die Explorationsdiversität.  
> 2. **Dynamic Sampling.** Wenn alle $G$ Antworten in einer Gruppe korrekt oder alle inkorrekt sind, ist die Belohnungsvarianz null ($\hat{A}_{i,t} = 0$) und der Gradient verschwindet. DAPO zieht so lange neue Batches, bis jede Gruppe Nicht-Degeneriertheit erfüllt:
>
> $$0 < \Big| \{ o_i \mid \texttt{is\_equivalent}(a, o_i) \} \Big| < G$$
>  
> 3. **Token-Level Loss.** Die in GRPO übliche Mittelung des Loss zunächst innerhalb jeder Antwort ($\frac{1}{|o_i|}$) und anschließend über die Gruppe ($\frac{1}{G}$) verwässert das Token-Gewicht in langen Reasoning-Ketten und begünstigt Aufblähung bei falschen Antworten. DAPO mittelt den Loss gleichmäßig über alle Tokens der Gruppe hinweg und deaktiviert die KL-Strafe:
>
> $$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\!\Big( \rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t} \Big) \right]$$
>  
> 4. **Soft Overlong Reward Shaping.** Das harte Abschneiden der Generierung am Limit $L_{\max}$ mit Belohnung $-1$ bringt Gradientenrauschen ein. Es wird eine lineare Pufferzone $L_{\text{cache}}$ eingeführt (in Experimenten $L_{\max} = 20\,480$, $L_{\text{cache}} = 4\,096$):
>
> $$R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\text{cache}} \\ \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}$$

Das sequenzielle Aktivieren dieser Mechanismen erhöhte den AIME-2024-Score von Qwen2.5-32B von 30 auf 50 Punkte (womit die 47 Punkte von DeepSeek-R1-Zero-Qwen-32B in der Hälfte der Trainingsschritte übertroffen wurden), auch wenn Analysten anmerken, dass die ursprüngliche Ablation nur einen einzigen Benchmark und ein Basismodell ohne Seed-übergreifende Varianzschätzungen umfasste. Dennoch hatte sich bis 2026 `loss_type="dapo"` als Standard im `GRPOTrainer` von Hugging Face TRL etabliert.

### **„LoRA Without Regret“ (Schulman & Thinking Machines Lab, September 2025)**

Im Jahr 2024 dokumentierte „LoRA Learns Less and Forgets Less“ (Biderman et al.), dass LoRA bei Mathematik und Programmierung hinter Full Fine-Tuning zurückbleibt (wo FFT Perturbationen von 10–100× höherem Rang induziert). Im September 2025 revidierten John Schulman und Thinking Machines Lab mit **„LoRA Without Regret“** diesen Konsens für die Post-Training-Ära. Unter GRPO erreichte auf Mathematik-Benchmarks (MATH, GSM8K) selbst **LoRA mit Rang $r = 1$** Parität mit Full Fine-Tuning. In einer unabhängigen Replikation (Orchestra-Research-Blog, Ende 2025 bis Januar 2026) erreichte Rang-1-LoRA bis Schritt 50 eine Genauigkeit von 56 % (und stabilisierte sich nahe 52 %) bei 100 % Formattreue, während Full Fine-Tuning bei hoher Lernrate auf 0 % kollabierte und bei niedriger Lernrate von einem Peak von 43,8 % auf 33,3 % abfiel. Das zentrale praktische Rezept war der Übergang von der alleinigen Anpassung der Attention-Layer auf **alle linearen Layer** (`target_modules="all-linear"`, einschließlich MLP) mit einer erhöhten Lernrate. Laut Engineering-Fallstudien zu NVIDIA NeMo skalierte das Mind-Lab-Team im Dezember 2025 GRPO mit LoRA auf ein Modell mit 1 Billion Parametern (1T) auf 64 H800-GPUs.

### **Adapter mit hohem Rang, System-Co-Design und Prompt-Evolution (GEPA)**

Drei weitere technologische Vektoren nahmen 2025 Gestalt an. Erstens Methoden zur Überwindung der Niedrigrang-Grenze ohne Parameteraufblähung: **HiRA** (Huang et al., ICLR 2025) nutzte das elementweise Hadamard-Produkt zur Erzeugung hochrangiger Updates und erreichte 81,42 % auf LLaMA2-7B gegenüber 79,69 % für DoRA und 77,61 % für LoRA; **RoRA** (2025) stabilisierte Gradienten bis Rang $r = 128$, hob LLaMA3-8B auf 87,3 % und schlug LoRA auf gepruntem Sheared-LLaMA-1.3B um +5,7 Pp.; **ElaLoRA** (Chang et al., 2025) kombinierte Pruning und dynamische Rangerweiterung; und **LoRAM** (NeurIPS 2025 Spotlight) ersetzte die teure SVD in PiSSA durch deterministische Basen der diskreten Sinustransformation (DST).  
Zweitens System- und Algorithmenoptimierung: **LoRAFusion** (September 2025) optimierte Pipeline-Parallelität und Kernel-Fusion für LoRA; **QRPO** (NeurIPS 2025) formulierte das Training auf absoluten Belohnungen in eine Offline-Regression mit analytischer Zustandssumme $Z_q(x) = \beta(\exp(1/\beta) - 1)$ um; und **LoRA on the Go (LoGo)** (November 2025) ermöglichte eine trainingsfreie dynamische $\text{top-}k$-Adapterauswahl im laufenden Betrieb anhand von Aktivierungsnormen und Entropie. Drittens ein Durchbruch bei der nicht-parametrischen Adaption: **GEPA** (*Genetic-Pareto Reflective Prompt Evolution*, Agrawal et al., 2025 / ICLR 2026) kombinierte natürlichsprachliche Reflexion über Fehler-Traces mit Pareto-Kandidatenselektion und übertraf GRPO um 6–19 Pp. (bis zu 20 %) bei bis zu 35× weniger Rollouts auf Multi-Hop-Aufgaben (HotpotQA, HoVer, PUPA).

## **2026–2027: Natives FP4 (NVFP4/MXFP4), KV-Cache-Co-Design, ökonomische Filterung und lokales Fine-Tuning**

Ende 2026 in Richtung 2027 war Fine-Tuning zu einem vertikalen Hardware-Software-Stack gereift, in dem Zahlenformate, Attention-Kernels, KV-Cache-Verwaltung und Prompt-Kompilierung gemeinsam entworfen werden.

### **Natives 4-Bit-Format: NVFP4 vs. MXFP4 und Deployment-Aligned QAT/QAD**

Der prägende Hardware-Übergang 2025–2027 bestand darin, die Software-Dequantisierung von QLoRA (NF4 → BF16) durch **native W4A4-Berechnung** auf NVIDIA Blackwell (B200/B300), NVIDIA Rubin (Herstellerspezifikationen nennen bis zu 35 PFLOPS Training und 50 PFLOPS Inferenz in NVFP4, 288 GB HBM4 mit angegebener Bandbreite von bis zu 22 TB/s und Branchenschätzungen von ~20 TB/s für erste Chargen; Hyperscaler-Auslieferungen ab 2H 2026, breite Cloud-Verfügbarkeit 2027) sowie AMD Instinct MI355X / MI455X (432 GB HBM4) zu ersetzen.  
Beide Branchenformate kodieren einzelne Elemente in 4-Bit-E2M1 (1 Vorzeichenbit, 2 Exponentenbits, 1 Mantissenbit – exakt 16 Stufen $V_{\text{E2M1}} = \{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$) und unterscheiden sich in der Granularität der blockweisen Skalierung:

> * **NVFP4 (NVIDIA):** ein zweistufiges Schema – ein 8-Bit-E4M3-Skalierungsfaktor pro 16 Gewichte zuzüglich eines globalen FP32-Skalierungsfaktors: $Q_{\text{NVFP4}}(W) \to (C_{\text{E2M1}}, s_{\text{E4M3}}^{(16)}, s_{\text{FP32}})$, was 4 + 8/16 = 4,50 effektive Bits/Gewicht ergibt. Laut Hersteller-Benchmarks (NVIDIA Transformer Engine auf B300, 5B-Modell-Shapes) beschleunigt NVFP4 einen vollständigen Trainingsschritt um 2,03× gegenüber BF16 (und reine GEMM-Multiplikation um 3,55×).  
> * **MXFP4 (Open Compute Project / AMD / OpenAI):** ein einstufiger Zweierpotenz-E8M0-Skalierungsfaktor ($\hat{W}_i = 2^{p_b} \cdot C_i$) pro Block aus 32 Gewichten – 4 + 8/32 = 4,25 Bits/Gewicht. MXFP4 ist das Format, mit dem die Experten in OpenAIs offenem MoE-Modell gpt-oss-120b (117B gesamt, 5,1B aktiv) quantisiert sind, sodass es in 80 GB VRAM passt. In AMDs Einreichung für MLPerf Training v6.1 (MI355X, ALTO-Rezept und FlyDSL-Kernels) werden eingefrorene Basisgewichte einmalig beim Laden nach MXFP4 quantisiert, während der LoRA-Zweig direkt im **GEMM-Kernel-Epilog** läuft, wodurch Zwischenschreibvorgänge in den HBM entfallen und das Training von Llama 3.1 8B um 1,19× beschleunigt wird (von 86,84 auf 72,94 min).

Um den Genauigkeitsabfall beim Deployment von 4-Bit-Gewichten und -Aktivierungen zu schließen, entstand 2026 **Deployment-Aligned QAT/QAD/QARL** (**QATFactory**-Framework, 2026). Die Emulation der Zielarithmetik NVFP4/MXFP4/`Q4_K` ermöglicht Quantization-Aware Distillation (QAD) und RL (QARL) selbst auf H100-GPUs ohne native FP4-Tensor-Cores, mit direktem Export nach vLLM, SGLang und llama.cpp. Auf Qwen3.5-9B hob QAD die mittlere Genauigkeit von 65,4 % (bestes PTQ) auf 68,9 % unter NVFP4 und von 56,4 % auf 66,0 % unter MXFP4, während NVFP4 QARL +2,7 Pp. Genauigkeit und eine 1,23×-Beschleunigung gegenüber BF16-RL mit anschließendem PTQ lieferte (wobei die Autoren anmerkten, dass Rang-16-LoRA trotz einer Speicherreduktion um 2,9× die Lücke zu Full-Parameter-QAD nicht vollständig schließt). Zur Verringerung des Quantisierungsfehlers schloss **FlipQuant** (2026) 42,5 % der Perplexity-Lücke zwischen NVFP4 und BF16 gegenüber 13,3 % bei FourOverSix.

### **Die neue Welle ausdrucksstarker PEFT-Verfahren und die wissenschaftliche Debatte 2026**

Die Forschung im Jahr 2026 stellte die Niedrigrang-Beschränkung selbst aktiv auf den Prüfstand. **WaveFT** und **SHiRA** (ICLR 2026) trainieren eine dünnbesetzte Menge von $p$ zufälligen Koordinaten im Wavelet-Bereich des Updates ($\Delta W = \mathcal{W}^{-1}(C)$) und stützen sich dabei auf ein bewiesenes asymptotisches Lemma: Eine zufällige dünnbesetzte $n \times n$-Matrix mit $p = n(\ln n + c_n)$ Nicht-Null-Einträgen besitzt für $c_n \to \infty$ mit gegen 1 strebender Wahrscheinlichkeit **vollen Rang**, bei null Inferenzlatenz nach der Addition. **LR-LoRA** (2026) wendet eine lernbare Nichtlinearität $\phi(BA)$ über einer verschobenen Sinc-Basis direkt auf das Produkt $BA$ an (was nur 0,5–1,0 % Overhead pro Schritt und 0 % bei der Inferenz nach dem Merging verursacht) und erzielt 88,22 % auf LLaMA3-8B (170k) gegenüber 87,05 % für ElaLoRA, 85,88 % für AdaLoRA und 85,24 % für LoRA. Der Survey-Beitrag in *Findings of EMNLP 2026* (Ploner & Akbik) ordnete Verfahren mit variablem Rang einheitlich in vier Klassen (Wachstum, Pruning, Reallokation, Voraballokation), während **GDPO** (Januar 2026) eine entkoppelte Normalisierung heterogener Belohnungen für stabiles Multi-Objective-RL einführte.  
Ein wichtiges Gegengewicht zu diesem Komplexitätswettlauf bildete die Kritik vom Mai 2026 **„Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning“**. Ihre Autoren wiesen eine extreme Empfindlichkeit von LoRA gegenüber der Lernrate nach und zeigten, dass gewöhnliches LoRA bei sorgfältigem Hyperparameter-Tuning die meisten neueren Varianten erreicht oder übertrifft; der Überblicksartikel im IJSRT (2026) bemängelte ebenso, dass die Benchmark-Standardisierung hinter der Publikationsgeschwindigkeit zurückbleibt. Die nüchterne praktische Schlussfolgerung für 2027 ist strikt: Gut abgestimmtes All-Linear-LoRA/DoRA bleibt die Baseline, und spezialisierte Varianten werden erst bei einem empirisch nachgewiesenen Validierungsplateau hinzugezogen.

### **Ultralanger Kontext, KV-Cache-Co-Design und ökonomische Filterung (2026–2027)**

Bei Kontextlängen von 100K–1M Tokens wurden Aktivierungsspeicher und KV-Cache zu den dominierenden Engpässen. Branchenberichten zufolge ermöglichte Unslots Release vom März 2026 mit FP8-RL GRPO auf Qwen3-8B bei 110K Kontext auf einer einzelnen H100 (80 GB) sowie QLoRA auf gpt-oss bis zu 380K Tokens auf einer einzelnen B200 (192 GB). An der Schnittstelle von PEFT und KV-Cache-Kompression (KVzip, ChunkKV, DynSplit-KV) entstanden hybride Architekturen: **PatchKV** (2026) kompensiert Verluste durch aggressive KV-Cache-Kompression über einen analytischen kontextuellen Patch an MLP-Gewichten während des Prefills (verifiziert bis 170K Tokens auf SCBench); **Multi-LoRA Shared-A KV Caching** (2026) lässt Multi-Agenten-Systeme mit unterschiedlichen Adaptern über eine gemeinsame Kompressionsmatrix $A$ einen einzigen KV-Cache teilen; und Engines wie SGLang (Roadmap Q1 2026) und FastLibra vereinheitlichten das Swapping von LoRA-Adaptern (einschließlich MoE-Layern) mit der KV-Cache-Blockverwaltung.  
Parallel dazu durchliefen PEFT-Anwendungsfälle eine harte ökonomische Filterung. Die Branche rückte weitgehend davon ab, neue Fakten per LoRA in Gewichte einzubringen, und setzte stattdessen auf RAG und Agenten-Tools (in einem Experiment mit 48 kontrafaktischen Edits erreichte RAG mit sofortiger Neuindexierung 95,8 % Genauigkeit und ein Tool-nutzender Agent 91,7 %). Zwei unabhängige Datensätze aus dem Jahr 2026 ziehen jedoch die genaue Grenze zwischen Prompt-Evolution und Gewichts-Fine-Tuning:

> * **Bei eng umgrenzten Aufgaben mit kleinen Modellen (Qwen3 0.6B–4B):** Ein kontrollierter Benchmark über 17 Aufgaben (OpenReview, 2026) zeigte, dass In-Context-Learning (ICL) bei 25–50 Beispielen sättigt, während gemergtes LoRA jenseits von ~50 gelabelten Beispielen sowohl ICL als auch GEPA (ohne Chain-of-Thought) bei Genauigkeit und Gesamtbetriebskosten ($C_{\text{total}}(Q) = C_{\text{setup}} + Q \cdot c_{\text{query}}$) schlägt und bei Textbearbeitung sowie PII-Maskierung bis zu +66,6 Pp. gewinnt. Ähnlich zeigte eine Branchenstudie von Highlighter.ai (2025) bei geschlossenen Klassifikatoren, dass ein per Fine-Tuning angepasstes Qwen2.5-7B 88 % Genauigkeit erreichte gegenüber 31 % für ein per Prompt gesteuertes Frontier-Modell.  
> * **Bei mehrstufigen agentischen Aufgaben und mittlerem Traffic:** Branchenschätzungen (LLM-Stats, 2026) zeigen, dass das Prefix-Caching der Anbieter die Gewinnschwelle für individuelles Fine-Tuning von 10.000 auf 50.000–100.000 Anfragen/Tag verschoben hat. Folglich wurde 2026–2027 die hybride **BetterTogether**-Kaskade zum Standard: deklarative DSPy-Signatur → GEPA/MIPROv2-Prompt-Evolution (oder lineare Reflexion NPO) → Prefix-Caching → Destillation/SFT in ein kompaktes Modell (3B–14B) → RLVR (GRPO/DAPO) → erneute Prompt-Optimierung auf Basis der aktualisierten Gewichte (+2–5 Pp., während gemeinsames diskret-kontinuierliches **MetaTuner 2026** das gestufte BetterTogether um weitere 10–17 % übertrifft). Fallstudien zu NVIDIA NeMo bestätigen die Wirtschaftlichkeit: CodeRabbit (August 2026) trainierte einen Code-Review-Router mittels Rang-8-LoRA-SFT + GRPO in unter 3 Stunden und für \$100 (Erhöhung der Übereinstimmung von 75,8 % auf 80,7 % bei halben Inferenzkosten), und Atlassian (November 2026) passte Nemotron 3 Nano 4B per Fine-Tuning an (SFT+DPO in 5 Stunden auf 1×H200), wodurch der Moderations-F1-Wert von 0,66 auf 0,81 stieg und die Latenz von 740 auf 350 ms sank.

### **On-Device- und föderiertes PEFT**

Starke Anstiege der Endkundenpreise für diskrete Consumer-GPUs im Jahr 2026 (laut Hardware-Tests vom Oktober 2026 wurde eine RTX 5090 mit einer UVP von \$1.999 in den USA ab \$4.300 verkauft) beschleunigten die Verlagerung des lokalen Fine-Tunings auf **Unified-Memory**-Systeme: Apple Mac Studio mit M5 Ultra (bis zu 512 GB bei 1,2 TB/s), NVIDIA DGX Spark und Mini-PCs mit Ryzen AI Max+ 395 (128 GB bei 273 bzw. 256 GB/s). **Apple MLX** (`mlx_lm.lora`) unterstützt nativ LoRA, DoRA und automatisches QLoRA auf 4-Bit-Checkpoints, sodass persönliche Adapter lokal trainiert werden können, ohne Daten an externe Clouds zu senden. In verteilten und klinischen Umgebungen wird diese Entwicklung durch föderierte PEFT-Protokolle ergänzt – **Per-FedLoRA** (hierarchische Repräsentationstrennung bei aufgabenübergreifender Heterogenität) und **FedMed-LoRA** (duale LoRA-Zweige für datenschutzkonforme medizinische Adaption).
## **Anhang A: Zusammenfassende Benchmark-Tabellen**

Nachfolgend sind verifizierte empirische Kennzahlen aufgeführt, die aus wissenschaftlichen Primärpublikationen und reproduzierten Vergleichen (2021–2026) zusammengestellt wurden. Ein Gedankenstrich („—“) zeigt an, dass die Metrik im ursprünglichen Tabellenprotokoll nicht enthalten war.

### **Tabelle A1. Natural Language Understanding (GLUE): DeBERTaV3-base und RoBERTa-base**

*Quellen: AdaLoRA- / IncreLoRA- / PRILoRA- / PiSSA-Protokolle auf DeBERTaV3-base (Mittelwert über 3–5 Durchläufe); GaLore- vs. LoRA-Vergleich auf RoBERTa-base. CoLA gibt die Matthews-Korrelation an, STS-B die Pearson-/Spearman-Korrelation, und alle übrigen Aufgaben geben die Genauigkeit (%) an.*

| Basismodell | Methode | Parameter / Speicher | MNLI | SST-2 | CoLA | QQP | QNLI | RTE | MRPC | STS-B | Durchschnitt |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeBERTaV3-base** | Vollständiges Fine-Tuning | 184M | 89.90 | 95.63 | 69.19 | 92.40 | 94.03 | 83.75 | 89.46 | 91.60 | **88.25** |
| **DeBERTaV3-base** | HAdapter (Houlsby) | 1.22M | 90.13 | 95.53 | 68.64 | 91.91 | 94.11 | 84.48 | 89.95 | 91.48 | **88.28** |
| **DeBERTaV3-base** | PAdapter (Pfeiffer) | 1.18M | 90.33 | 95.61 | 68.77 | 92.04 | 94.29 | 85.20 | 89.46 | 91.54 | **88.41** |
| **DeBERTaV3-base** | LoRA ($r = 8$) | 1.33M | 90.65 | 94.95 | 69.82 | 91.99 | 93.87 | 85.20 | 89.95 | 91.60 | **88.50** |
| **DeBERTaV3-base** | AdaLoRA | 1.27M | 90.76 | 96.10 | 71.45 | 92.23 | 94.55 | 88.09 | 90.69 | 91.84 | **89.46** |
| **DeBERTaV3-base** | IncreLoRA | 1.33M | 90.93 | 96.21 | 71.82 | 92.25 | 94.45 | 88.21 | 91.01 | 91.93 | **89.61** |
| **DeBERTaV3-base** | PiSSA | vergleichbar | — | — | — | — | — | — | — | — | **89.83** |
| **DeBERTaV3-base** | PRILoRA | 1.33M | 90.75 | 96.21 | 72.79 | 92.45 | 94.44 | 89.05 | 92.49 | 91.92 | **90.01** |
| **RoBERTa-base** | Vollständiges Fine-Tuning | 747M (Speicher) | 87.18 | 94.57 | 62.24 | 92.28 | 92.33 | 79.42 | 91.30 | 90.92 | **86.28** |
| **RoBERTa-base** | LoRA ($r = 4$) | 257M (Speicher) | 86.82 | 92.89 | 61.38 | 91.29 | 92.18 | 78.70 | 91.07 | 90.57 | **85.61** |
| **RoBERTa-base** | GaLore ($r = 4$) | 253M (Speicher) | 87.00 | 94.04 | 60.35 | 91.06 | 92.24 | 79.42 | 92.25 | 90.73 | **85.89** |
| **RoBERTa-base** | LoRA ($r = 8$) | 264M (Speicher) | 86.94 | 93.46 | 61.83 | 91.22 | 92.25 | 79.06 | 91.90 | 90.80 | **85.93** |
| **RoBERTa-base** | GaLore ($r = 8$) | 257M (Speicher) | 87.17 | 94.38 | 60.06 | 91.11 | 92.20 | 79.78 | 92.01 | 90.82 | **85.94** |

### **Tabelle A2. GPT-3-175B-Skalierung, QLoRA (4-Bit) und extreme 2-Bit-Quantisierung (LoftQ)**

*Quellen: GPT-3 175B; QLoRA 5-Shot-MMLU (Mittelwert über LLaMA 7B–65B auf Alpaca und FLAN v2); 2-Bit-NF2-LoftQ vs. QLoRA auf DeBERTaV3-base.*

| Experiment und Modell | Methode | Trainierbare Parameter / Bitbreite | Schlüsselmetrik 1 | Schlüsselmetrik 2 | Schlüsselmetrik 3 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **GPT-3 175B** (WikiSQL / MNLI-m) | Vollständiges Fine-Tuning | 175B (100%) | WikiSQL: 73.8% | MNLI-m: 89.5% | VRAM: 1.2 TB |
| **GPT-3 175B** (WikiSQL / MNLI-m) | BitFit | 14.2M | WikiSQL: 71.3% | MNLI-m: — | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | PreEmbed / PreLayer | 3.2M / 20.2M | WikiSQL: 63.1% / 70.1% | MNLI-m: 88.6% / 89.5% | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | AdapterH (Houlsby) | 40.1M | WikiSQL: 73.2% | MNLI-m: 91.5% | +Inferenzlatenz |
| **GPT-3 175B** (WikiSQL / MNLI-m) | **LoRA** | **4.7M (0.003%)** | **WikiSQL: 73.4%** | **MNLI-m: 91.7%** | **VRAM: 350 GB (35-MB-Checkpoint)** |
| **LLaMA 7B–65B** (Mittelwert MMLU) | LoRA (BF16-Basis) | 16-Bit-Basis | 5-Shot-MMLU: 53.0% | 65B VRAM: >780 GB (FFT) | — |
| **LLaMA 7B–65B** (Mittelwert MMLU) | QLoRA (FP4-Basis) | 4-Bit-FP4 | 5-Shot-MMLU: 52.2% | — | — |
| **LLaMA 7B–65B** (Mittelwert MMLU) | **QLoRA (NF4 + DQ)** | **4.127 Bits/Gewicht** | **5-Shot-MMLU: 53.1%** | **65B VRAM: <48 GB** | **Guanaco 65B: 99.3% ChatGPT** |
| **DeBERTaV3-base** (2-Bit-NF2) | Vollständiges Fine-Tuning | 16-Bit (100%) | MNLI-m/mm: 90.5/90.6 | CoLA: 69.2 | SQuAD F1: 92.8 |
| **DeBERTaV3-base** (2-Bit-NF2) | QLoRA ($r = 16 / r = 32$) | 2-Bit-NF2 | MNLI-m: 76.5 / 79.9 | CoLA: divergiert (k. A.) | SQuAD F1: 77.6 / 80.2 |
| **DeBERTaV3-base** (2-Bit-NF2) | **LoftQ ($r = 16 / r = 32$)** | **2-Bit-NF2 + SVD** | **MNLI-m: 87.3 / 88.0** | **CoLA: 59.1 / 60.5** | **SQuAD F1: 91.2 / 91.6** |

### **Tabelle A3. Commonsense-Reasoning-Benchmark (8 Datensätze) auf der LLaMA-Familie**

*Quellen: vereinheitlichtes 170K-Commonsense-Reasoning-Protokoll aus DoRA, RoRA sowie dem erweiterten LLaMA2-7B-Vergleich aus SeMi-LoRA (IJCAI 2026).*

| Modell | Methode | Parameter | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | Durchschnitt |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **ChatGPT** (Referenz) | — | — | 73.1 | 85.4 | 68.5 | 78.5 | 66.1 | 89.8 | 79.9 | 74.8 | **77.0** |
| **LLaMA-7B** | Prefix | 0.11% | 64.3 | 76.8 | 73.9 | 42.1 | 72.1 | 72.9 | 54.0 | 60.6 | **64.6** |
| **LLaMA-7B** | Series Adapter | 0.99% | 63.0 | 79.2 | 76.3 | 67.9 | 75.7 | 74.5 | 57.1 | 72.4 | **70.8** |
| **LLaMA-7B** | Parallel Adapter | 3.54% | 67.9 | 76.4 | 78.8 | 69.8 | 78.9 | 73.7 | 57.3 | 75.2 | **72.2** |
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

### **Tabelle A4. Benchmarks 2024–2026: Mathematik (GSM8K / AIME 2024), nichtlineare Adapter (LR-LoRA) und natives 4-Bit (NVFP4 / MXFP4)**

*Quellen: PiSSA / QPiSSA; LR-LoRA; DAPO; QATFactory (NVFP4 / MXFP4).*

| Kategorie und Modell | Verglichene Methoden | Zentrale Ergebnisse (Genauigkeit, %) |
| :---- | :---- | :---- |
| **Mathematik GSM8K (LLaMA-3-70B, 4-Bit)** | QLoRA vs. **QPiSSA** | QLoRA: **81.73%** → QPiSSA: **86.05%** (+4.32 Prozentpunkte, −20% Quantisierungsfehler) |
| **Mathematik GSM8K (Gemma-7B, BF16)** | LoRA vs. **PiSSA** | LoRA: **74.53%** → PiSSA: **77.78%** (+3.25 Prozentpunkte) |
| **Mathematik GSM8K (LLaMA-2-7B, 4-Bit-PiSSA-Vergleich)** | QLoRA vs. LoftQ vs. **PiSSA** | QLoRA: **39.80%**, LoftQ: **40.71%**, PiSSA: **49.13%** |
| **Olympiade-Mathematik AIME 2024 (Qwen2.5-32B)** | Naives GRPO vs. **DAPO** vs. R1-Zero | GRPO: **30%**, +Filter: **36%**, +Clip-Higher: **38%**, +SoftLen: **41%**, +TokenLoss: **42%**, **Vollständiges DAPO: 50%** (DeepSeek-R1-Zero Ref.: **47%**) |
| **Rang-Lernen (LLaMA3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **77.14 / 81.65**, LoRA: **83.09 / 85.24**, AdaLoRA: **83.50 / 85.88**, ElaLoRA: **84.55 / 87.05**, **LR-LoRA: 85.99 / 88.22** |
| **Rang-Lernen (Phi-3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **78.63 / 81.40**, LoRA: **80.34 / 84.96**, AdaLoRA: **81.45 / 85.35**, ElaLoRA: **82.55 / 86.20**, **LR-LoRA: 83.90 / 87.30** |
| **Natives 4-Bit-NVFP4 (Qwen3.5-9B, durchschn. Benchmarks)** | Bestes PTQ vs. **QAD (QATFactory)** | PTQ NVFP4: **65.4%** → QAD NVFP4: **68.9%** (+3.5 Prozentpunkte) |
| **Natives 4-Bit-MXFP4 (Qwen3.5-9B, durchschn. Benchmarks)** | Bestes PTQ vs. **QAD (QATFactory)** | PTQ MXFP4: **56.4%** → QAD MXFP4: **66.0%** (+9.6 Prozentpunkte) |

### **Tabelle A5. Speicherbedarf (VRAM) und Recheneffizienz**

*Quellen: statische VRAM-Berechnung (Gewichte + Gradienten + Mixed-Precision-AdamW-Zustände); LLaMA-7B GaLore; LongLoRA; NVIDIA-Transformer-Engine-Herstellerbenchmark auf B300; AMD-MLPerf-Training-v6.1-Einreichung (MI355X).*

| Konfiguration und Skalierung | Methode | Speicher (VRAM) | Geschwindigkeit / Speedup | Hinweise |
| :---- | :---- | :---- | :---- | :---- |
| **7B-Modell** (statischer Speicher, exkl. Aktivierungen) | Vollständiges FT / LoRA / QLoRA (NF4+DQ) | **112.0 / 14.7 / 4.3 GB** | — | Mit Aktivierungen passt QLoRA 8B in 10–12 GB (RTX 3090/4090) |
| **70B-Modell** (statischer Speicher, exkl. Aktivierungen) | Vollständiges FT / LoRA / QLoRA (NF4+DQ) | **1120.0 / 146.7 / 42.8 GB** | — | Passt auf 1× A100/H100 80 GB oder 1× 48 GB (65B) |
| **LLaMA-7B-Pretraining C4** (Batch 256 Tokens) | BF16 AdamW / 8-Bit Adam / *8-Bit GaLore* | **58.0 / 46.5 / 22.0 GB** | Voller Rang auf 1× RTX 4090 | −63.3% Gesamt-VRAM und −82.5% Optimizer-Zustände |
| **LLaMA2-7B langer Kontext** (32K–65K Tokens) | Vanilla LoRA / **LongLoRA ($\text{S}^2\text{-Attn}$)** | 25.6–69.8 GB (vs. FFT OOM) | Zeit: 5.2–52.4 h (vs. 39.8–92.5 h) | Anteil der Attention-FLOPs bei 65K sinkt von 72.2% auf 39.4% |
| **NVIDIA B300 (5B GEMM)**, Transformer Engine | BF16 / FP8 (verzögert) / **NVFP4** | 4.50 Bits/Gewicht (NVFP4) | **1.00× / 1.61× / 2.03×** (Schritt) | Reines NVFP4-GEMM erreicht **3.55×** (Herstellerangabe) |
| **AMD MI355X (Llama 3.1 8B)**, MLPerf v6.1 | v6.0-Baseline / **MXFP4 + FlyDSL-LoRA-Epilog** | 4.25 Bits/Gewicht (MXFP4) | **86.84 → 72.94 min (1.19×)** | Eingefrorene Gewichte einmalig quantisiert; Adapter in GEMM fusioniert |

```mermaid
flowchart LR
    W1["Welle 1 (2018–2022): Parameterkompression & RLHF — ULMFiT, AdapterH, Diff Pruning, LoRA, (IA)3, PPO"]
    W2["Welle 2 (2023–2024): VRAM-Barriere, Spektrum & DPO/GRPO — QLoRA NF4, AdaLoRA, DoRA, LoRA+, PiSSA, GaLore, DPO, GRPO, SimPO"]
    W3["Welle 3 (2025–2027): RLVR, natives FP4 & Co-Design — DeepSeek-R1, DAPO, r=1 all-linear, NVFP4/MXFP4, QAD, PatchKV, GEPA, MLX"]
    W1 --> W2 --> W3
```
## **Anhang B: Python-Listings der Fine-Tuning-Protokolle**

Nachfolgend finden Sie reproduzierbare Implementierungen der zentralen algorithmischen Protokolle, die von reiner Matrixmathematik in PyTorch bis hin zum aktuellen Produktions-Stack 2025–2026 (Hugging Face PEFT, TRL, DSPy und Apple MLX) reichen.

### **Listing B1. Mathematischer Kern von LoRA, rsLoRA, PiSSA, OLoRA, DoRA und AdaLoRA in PyTorch**

Dieses Modul reproduziert zentrale Gleichungen aus den Kapiteln 2021–2024, einschließlich des Gradienten-Detachments der Norm bei DoRA (`detach()`), der spektralen PiSSA- / QR-basierten OLoRA-Initialisierung sowie der Orthogonalitätsregularisierung von AdaLoRA.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRADoRALinear(nn.Module):
    """Vereinheitlichte Implementierung von LoRA, rsLoRA, PiSSA/OLoRA-Initialisierung und DoRA (mit losgelöster Norm)."""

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
            # PiSSA: Hauptsingulärkomponenten gehen in (B, A), der Rest in W_res
            U, S, Vh = torch.linalg.svd(W0, full_matrices=False)
            sqrt_S = torch.sqrt(S[:r])
            B_init = U[:, :r] * sqrt_S.unsqueeze(0)
            A_init = sqrt_S.unsqueeze(1) * Vh[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        elif init_mode == "olora":
            # OLoRA: reduzierte QR-Zerlegung
            Q, R = torch.linalg.qr(W0, mode="reduced")
            B_init = Q[:, :r]
            A_init = R[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        else:
            # Klassische LoRA-Initialisierung (Identitätsabbildung beim Start)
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

        # DoRA: W' = m * (W0 + s*BA) / ||W0 + s*BA||_c (mit losgelöstem Nenner)
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        norm_detached = V_prime.norm(p=2, dim=1, keepdim=True).detach().clamp(min=1e-8)
        W_dora = self.magnitude * (V_prime / norm_detached)
        return F.linear(x, W_dora.to(x.dtype), bias)

    @torch.no_grad()
    def merge_weight(self) -> torch.Tensor:
        """Adapter in eine einzige Matrix zusammenführen für null Inferenzlatenz."""
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        if self.use_dora:
            return self.magnitude * (V_prime / V_prime.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8))
        return V_prime


class AdaLoRALinear(nn.Module):
    """AdaLoRA-SVD-Parametrisierung: Delta W = P @ diag(Lambda) @ Q mit Orthogonalitätsregularisierung."""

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

### **Listing B2. Produktionsprotokoll für QDoRA / rsLoRA / LoRA+ und AdaLoRA in Hugging Face PEFT**

Implementierung des aktuellen Standards (`all-linear` + 4-Bit-NF4 mit Double Quantization + DoRA/rsLoRA + asymmetrischem LoRA+-Optimizer sowie einer AdaLoRA-Konfiguration mit dem erforderlichen Aufruf von `update_and_allocate`).

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, AdaLoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.optimizers import create_loraplus_optimizer
import bitsandbytes as bnb

MODEL_ID = "Qwen/Qwen3-8B"

# 1. QLoRA-Konfiguration (NF4 + Double Quantization + BF16-Compute)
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

# 2. QDoRA- + rsLoRA-Konfiguration auf allen linearen Schichten ("LoRA Without Regret"-Rezept)
# Auf einer BF16-Basis kann init_lora_weights="pissa_niter_4" für schnellere Konvergenz ergänzt werden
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

# 3. LoRA+-Optimizer (eta_B = 16 * eta_A) mit Paged 8-Bit AdamW
optimizer = create_loraplus_optimizer(
    model=peft_model,
    optimizer_cls=bnb.optim.PagedAdamW8bit,
    lr=1e-4,
    loraplus_lr_ratio=16.0,
)

# --- Alternativer Zweig: AdaLoRA mit dynamischer Rangbudget-Neuzuweisung ---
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
# In der Trainingsschleife nach optimizer.step() unbedingt aufrufen:
# peft_model.update_and_allocate(global_step)
```

### **Listing B3. GaLore-Protokoll zur Niedrigrang-Gradientenprojektion (PyTorch)**

Schichtweise Implementierung des GaLore-Algorithmus: periodische Aktualisierung des orthogonalen Projektors $P_t$ mittels Gradienten-SVD sowie Adam-Moment-Updates $(M_t, V_t)$ im komprimierten Raum $\mathbb{R}^{r \times n}$.

```python
import torch


class GaLoreAdamStep:
    """Minimaler schichtweiser GaLore-Optimizer für eine Gewichtsmatrix W (m <= n)."""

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
            G = G.T  # auf m <= n normieren

        # 1. Periodisches Subraum-Update mittels Gradienten-SVD
        if self.step_idx % self.T == 0 or self.P is None:
            U, _, _ = torch.linalg.svd(G.float(), full_matrices=False)
            self.P = U[:, : self.rank].to(G.dtype)

        # 2. Gradienten in den kompakten Raum projizieren: R_t = P^T @ G_t
        R = self.P.T @ G

        if self.M is None:
            self.M = torch.zeros_like(R)
            self.V = torch.zeros_like(R)

        # 3. Adam-Schritt im komprimierten Raum (spart VRAM für Optimizer-Zustände)
        self.step_idx += 1
        self.M.mul_(self.beta1).add_(R, alpha=1.0 - self.beta1)
        self.V.mul_(self.beta2).addcmul_(R, R, value=1.0 - self.beta2)

        m_hat = self.M / (1.0 - self.beta1 ** self.step_idx)
        v_hat = self.V / (1.0 - self.beta2 ** self.step_idx)
        N_low_rank = m_hat / (v_hat.sqrt() + self.eps)

        # 4. Rückprojektion in den vollständigen Gewichtsraum und Aktualisierung von W
        update = self.alpha * (self.P @ N_low_rank)
        if transpose:
            update = update.T
        self.weight.data.sub_(update, alpha=self.lr)
```

### **Listing B4. RLVR-Reasoning-Fine-Tuning via GRPO / DAPO mit LoRA (Hugging Face TRL)**

Aktuelles Post-Training-Protokoll 2025–2026: Critic-freies RL auf verifizierbaren Rewards mit Token-Level-`dapo`-Loss, asymmetrischem Clip-Higher-Clipping und Low-Rank-Adaptern über alle linearen Schichten hinweg.

```python
import re
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer


def format_reward_func(completions, **kwargs):
    """Verifier für die Reasoning-Struktur <think>...</think><answer>...</answer>."""
    pattern = re.compile(r"^<think>.*?</think>\s*<answer>.*?</answer>$", re.DOTALL)
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        rewards.append(0.5 if pattern.match(text.strip()) else 0.0)
    return rewards


def correctness_reward_func(completions, answer, **kwargs):
    """Deterministischer Verifier für die finale Antwort (RLVR)."""
    rewards = []
    for comp, gold in zip(completions, answer):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        pred = match.group(1).strip() if match else ""
        rewards.append(1.0 if pred == str(gold).strip() else 0.0)
    return rewards


dataset = load_dataset("trl-lib/DeepMath-103K", split="train[:5000]")

peft_config = LoraConfig(
    r=8,  # selbst kleine Ränge (r=1..16) sind für reines RLVR effektiv
    lora_alpha=16,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

grpo_args = GRPOConfig(
    output_dir="./qwen3-8b-dapo-lora",
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    num_generations=8,          # Gruppengröße G
    max_completion_length=2048,
    loss_type="dapo",           # DAPO Token-Level-Loss
    epsilon=0.2,                # untere Clipping-Grenze
    epsilon_high=0.28,          # Clip-Higher gegen Entropie-Kollaps
    beta=0.0,                   # Entfernung der Referenzmodell-KL nach DAPO-Art
    bf16=True,
    use_vllm=True,              # beschleunigte Gruppen-Rollout-Generierung via vLLM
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

### **Listing B5. Adapter-Komposition: DARE + TIES-Merging-Protokoll (PyTorch + PEFT)**

Implementierung des dreistufigen Algorithmus zur Auflösung von Vorzeichenkonflikten (Trim → Elect Sign → Disjoint Merge) mit stochastischem DARE-Drop und einem beispielhaften Produktionsaufruf von `add_weighted_adapter`.

```python
import torch


@torch.no_grad()
def dare_ties_merge_deltas(
    task_deltas: list[torch.Tensor],
    weights: list[float],
    density: float = 0.2,         # Anteil k% der beizubehaltenden Parameter (Trim)
    dare_drop_rate: float = 0.0,  # bei > 0 wird DARE-Drop & -Reskalierung angewendet
    scaling_lambda: float = 1.0,
) -> torch.Tensor:
    """DARE- + TIES-Merging-Implementierung für eine Liste von Delta-Matrizen Delta W_i = B_i @ A_i."""
    processed = []
    for delta, w in zip(task_deltas, weights):
        t = delta.clone().float()

        # Optionaler DARE-Schritt: Anteil p zufällig verwerfen und mit 1/(1-p) reskalieren
        if dare_drop_rate > 0.0:
            keep_mask = torch.bernoulli(torch.full_like(t, 1.0 - dare_drop_rate))
            t = (t * keep_mask) / (1.0 - dare_drop_rate)

        # Schritt 1 (Trim): Top-k% nach Betrag behalten, Rest auf null setzen
        flat_abs = t.abs().view(-1)
        k = max(1, int(flat_abs.numel() * density))
        threshold = torch.topk(flat_abs, k, largest=True).values[-1]
        t_trimmed = torch.where(t.abs() >= threshold, t, torch.zeros_like(t))
        processed.append(w * t_trimmed)

    stacked = torch.stack(processed, dim=0)  # (N, d_out, d_in)

    # Schritt 2 (Elect Sign): dominantes Vorzeichen nach Gesamtamplitude
    elected_sign = torch.sign(stacked.sum(dim=0))

    # Schritt 3 (Disjoint Merge): nur Einträge ungleich null mit passendem Vorzeichen mitteln
    aligned_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    aligned_sum = (stacked * aligned_mask).sum(dim=0)
    aligned_count = aligned_mask.sum(dim=0).clamp(min=1)

    return scaling_lambda * (aligned_sum / aligned_count)


# --- Produktionsaufruf in Hugging Face PEFT ---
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

### **Listing B6. Hybrider Stack 2026–2027: Prompt-Evolution (`dspy.GEPA`) und lokales Fine-Tuning (`mlx_lm.lora`)**

Das abschließende Protokoll spiegelt den Zweischleifen-Standard von 2026–2027 wider: zunächst eine nicht-parametrische Instruktionskompilierung mit Pareto-Reflexion, und – sofern eine private lokale Anpassung erforderlich ist – die Ausführung von 4-Bit-DoRA auf Apple Silicon (MLX).

```python
# Teil 1. Prompt-Kompilierung via DSPy + GEPA (vor der Entscheidung für Gewichts-Fine-Tuning)
import dspy


class StrictSchemaExtraction(dspy.Signature):
    """Strukturierte Entitäten strikt gemäß dem Schema aus dem Dokument extrahieren."""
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

# Teil 2. Vertrauliches lokales QDoRA-Fine-Tuning auf Apple Silicon (MLX)
# Läuft lokal ohne Datenübertragung in die Cloud (4-Bit-Basis -> automatisches QDoRA):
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
## **Anhang C: Unterstützungsmatrix für Fine-Tuning-Methoden in `basalt`**

Dieser Anhang ordnet die in dieser Monografie behandelten Fine-Tuning-Mechanismen und -Protokolle (2018–2027) dem Stand von `basalt` (`main`, `v0.14.0+`) vom 3. Dezember 2026 zu. Der Status "**unterstützt**" wird nur dann vergeben, wenn der Mechanismus über einen registrierten CLI-Befehl, ein Flag, eine REST-Route, ein `QuantizationTarget`-Ziel oder ein MCP-Werkzeug mit realen Gewichten erreichbar ist; interne Gerüste ohne Anbindung an CLI/Trainer, partielle Abdeckung oder zurückgestellte experimentelle Flags werden als "**teilweise**" markiert.

Die Checkliste dieser Zeilen für das Aufgabenbuch der zweiten Monografie wird in Issue [#1075](https://github.com/goodmai/basalt/issues/1075) verfolgt (neben dem Aufgabenbuch der ersten Monografie [#816](https://github.com/goodmai/basalt/issues/816)).

### 1. Klassischer Transfer, selektive Methoden und PEFT-Reparametrisierung (2018–2026)

| Methode / Mechanismus | Kapitel (Jahr) | Status in `basalt` | Wo in `basalt` (Symbole, Dateien, Issue) |
|---|---|---|---|
| ULMFiT (diskriminative LR, STLR, graduelles Entfrieren) | 2018 | noch nicht | Die Trainer von `basalt` trainieren PEFT-Adapter oder dünnbesetzte Vokabularzeilen statt eines vollständigen Modells mit schichtweisem Zeitplan. |
| Additive Adapter (AdapterH / AdapterP, MAM, UniPELT) | 2019, 2022 | noch nicht | Sequenzielle und parallele Bottleneck-Adapter sind nicht implementiert (stattdessen werden Zero-Latency-Inferenzadapter verwendet). |
| Selektive und dünnbesetzte Adaption (Diff Pruning, BitFit, FishMask, SHiRA, WaveFT) | 2020–2026 | teilweise | Dünnbesetztes Fine-Tuning einzelner Embedding- und `lm_head`-Zeilen ist implementiert ([`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift), [`SparseTokenRowAdapter.swift`](../../Sources/BasaltInference/Training/SparseTokenRowAdapter.swift), [#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)); Diff-Pruning-/FishMask-Masken sowie WaveFT-Wavelets fehlen. |
| Prefix-Tuning, Prompt Tuning, P-Tuning und (IA)³ | 2021–2022 | noch nicht | Trainierbare kontinuierliche Präfixe und Aktivierungs-Skalierungsvektoren $l_k, l_v, l_{\text{ff}}$ sind nicht implementiert. |
| LoRA und rsLoRA (+ *"LoRA Without Regret"*-Rezept) | 2021, 2023, 2025; B1, B2 | unterstützt | `--adapter` ([#179](https://github.com/goodmai/basalt/issues/179)), `--lora-alpha` und `--rslora` ([`AdapterScalePolicy.swift`](../../Sources/BasaltCore/AdapterScalePolicy.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [#1132](https://github.com/goodmai/basalt/issues/1132)), `basalt models train --dataset` ([`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)), `basalt models distill` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)), `basalt compose train` ([`ComposeCommand+Train.swift`](../../Sources/BasaltCLI/ComposeCommand+Train.swift)), MCP `train_experts` / `adapter_apply`, PEFT-Import mit `use_rslora` ([`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)) sowie Zusammenführung (Merging) bei der Konvertierung ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| DoRA (Zerlegung in Betrag und Richtung) | 2024; B1, B2, B6 | unterstützt | Vollständige Parität bei Training, Serving und Konvertierung/Merging (`--adapter-method dora`, FP32 `DoRALinear` / `QDoRALinear` mit Untergrenze `1e-8`, Zero-Dequant-algebraische Norm, Erhalt von NVFP4 `globalScale` und `restorable(_:)` in [`MLXInferenceEngine+LabGate.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabGate.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift), [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift), [`ConvertModelSheet+Adapter.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet+Adapter.swift), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1132](https://github.com/goodmai/basalt/issues/1132)). |
| AdaLoRA (SVD-Tripletts und dynamisches Rang-Budget) | 2023; B1, B2 | unterstützt | Vollständiger AdaLoRA-Trainingszeitplan (geglättete Wichtigkeit und Unsicherheit $\bar{I}^{(t)} \cdot U^{(t)}$ nach Zhang et al., Skalierung des aktiven Rangs $s \cdot r_{\text{init}} / r_{\text{active}}$, konfigurierbares `orthRegWeight`, `tinit`/`tfinal`/`deltaT`), über alle Trainer verdrahtet ([`AdaLoRAAndQuantizedLR.swift`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift), [`AdaLoRALinear.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALinear.swift), [`AdaLoRALoopSupport.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALoopSupport.swift), [`AdaLoRATrainingOptions.swift`](../../Sources/BasaltCLI/AdaLoRATrainingOptions.swift)), zuzüglich PEFT-`ADALORA`-Import (`lora_E`, `ranknum`, `rank_pattern`, `alpha_pattern`) in [`PEFTLoRAReader+AdaLoRA.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader+AdaLoRA.swift) und [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift) ([#617](https://github.com/goodmai/basalt/issues/617), [#1133](https://github.com/goodmai/basalt/issues/1133)). |
| Compacter (PHM) und OFT (orthogonale Adaption) | 2021–2024 | unterstützt | Vollständig unterstützt über `--adapter-method phm \| oft` ([`PHMLinear.swift`](../../Sources/BasaltInference/Adapters/PHMLinear.swift), [`OFTLinear.swift`](../../Sources/BasaltInference/Adapters/OFTLinear.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)). |
| Spektrale und QR-Initialisierung (PiSSA, OLoRA, EVA, CorDA, LoRAM) | 2024–2025; B1 | unterstützt | Randomisierte SVD (`pissa`, `--svd-niter`), orthogonale QR (`olora`), Aktivierungs-SVD + Rang-Umverteilung (`eva`, `--eva-samples`, `--eva-redistribute-ranks`), kontextorientiertes CorDA (`corda-ipm`, `corda-kpm` mit Niedrigrang-Woodbury für $d_{\text{in}} > 4096$ und `--corda-protected-prompts`) sowie DST-II (`loram`, `--loram-energy-select`) für LoRA und DoRA über `--adapter-init` und `--spectral-export compensated \| svd-compressed \| residual-base` ([`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift), [`SpectralInitMath.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath.swift), [`SpectralInitMath+DataDriven.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath+DataDriven.swift), [`ActivationCalibrationCollector.swift`](../../Sources/BasaltInference/Adapters/ActivationCalibrationCollector.swift), [`SpectralDoRALinear.swift`](../../Sources/BasaltInference/Adapters/SpectralDoRALinear.swift), [`SpectralLoRAAdapter+Export.swift`](../../Sources/BasaltInference/Adapters/SpectralLoRAAdapter+Export.swift), [#1133](https://github.com/goodmai/basalt/issues/1133)); `--assume-residual-base` und `quant_aligned_init` werden beim Serving und bei `basalt models convert` unterstützt. |
| Alternative Niedrigrang- und nichtlineare Basen (VeRA, FourierFT, HiRA, RoRA, LR-LoRA, RED) | 2023–2026 | noch nicht | Eingefrorene Zufallsbasen (VeRA), 2D-DFT (FourierFT), Hadamard-Produkte (HiRA) und nichtlineares LR-LoRA sind nicht implementiert. |
| LoRA+ (asymmetrische Schrittweite $\eta_B = \lambda \eta_A$) | 2024; B2 | unterstützt | Vollständig über CLI/MCP/Compose v2 verdrahtet (`--lora-plus-ratio`, `loraPlusRatio`, `lora_plus_ratio`, [`LoRAPlusMath`](../../Sources/BasaltCore/SpectralVeRAConfig.swift), [`TrainingOptimizerFactory.swift`](../../Sources/BasaltInference/Training/TrainingOptimizerFactory.swift)), mit vollständigem Checkpoint/Resume über AdamW, Muon, MuonClip und SOAP in [`AdapterCheckpoint+OptimizerState.swift`](../../Sources/BasaltInference/AdapterCheckpoint+OptimizerState.swift) und [`QuantizedLRPolicy`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift)-Guards ([#1132](https://github.com/goodmai/basalt/issues/1132)). |
| GaLore und Q-GaLore (Niedrigrang-Gradientenprojektion) | 2024; B3 | noch nicht | SVD-Gradientenprojektion $P_t^\top G_t$ und komprimierte Adam-Momente im Stil von Listing B3 sind nicht implementiert. |
| Matrix-Adapter-Optimierer: Muon, MuonClip und SOAP | 2024–2025 | unterstützt | `--optimizer muon \| muonclip \| soap` ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [`OptimizerTrainingOptions.swift`](../../Sources/BasaltCLI/OptimizerTrainingOptions.swift), [#846](https://github.com/goodmai/basalt/pull/846), [#853](https://github.com/goodmai/basalt/pull/853), [#998](https://github.com/goodmai/basalt/issues/998) / PR [#1003](https://github.com/goodmai/basalt/pull/1003)). |

### 2. Quantisierungsbewusstes Fine-Tuning, natives FP4 und Qualitätsauditierung (2023–2026)

| Methode / Mechanismus | Kapitel (Jahr) | Status in `basalt` | Wo in `basalt` (Symbole, Dateien, Issue) |
|---|---|---|---|
| QLoRA / NF4 (Adapter über quantisierter Basis und 4-Bit-NormalFloat) | 2023; B2 | unterstützt | Adapter trainieren und laufen über 4-Bit-, `mxfp4`- und `nvfp4`-Basen ([#675](https://github.com/goodmai/basalt/issues/675), [#746](https://github.com/goodmai/basalt/issues/746)), native `nf4:32\|64\|128`-Kernel ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [`NF4Metal.swift`](../../Sources/BasaltInference/NF4Metal.swift), [#357](https://github.com/goodmai/basalt/issues/357), [#874](https://github.com/goodmai/basalt/pull/874)), `--quantized-base-bits` (`QuantizedLRPolicy`); die Adapter-Zusammenführung erfolgt über dichte Dekodierung ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| LoftQ, QA-LoRA, QPiSSA, IR-QLoRA | 2023–2024 | unterstützt | Streaming-Residual-Initialisierung über `--quant-recipe loftq \| qpissa \| ir-qlora` und `--adapter-init loftq \| qpissa \| ir-qlora` ([`QuantAlignedConverter.swift`](../../Sources/BasaltInference/Quantization/QuantAlignedConverter.swift), [`QuantAlignedInitializers.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift), [`QuantAlignedInitializers+IR.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers+IR.swift), [`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)), gruppenweises Zero-Dequantization-QA-LoRA-Merging (`--adapter-method qalora`, [`QALoRALinear.swift`](../../Sources/BasaltInference/Adapters/QALoRALinear.swift), [`LoRAUpdate+ZeroDequant.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+ZeroDequant.swift)), IRC in IR-QLoRA ([`IRQLoRALinear.swift`](../../Sources/BasaltInference/Adapters/IRQLoRALinear.swift)) sowie Laden von Residual-Adaptern über `--initial-adapter` und `quant_aligned_init` in [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift) ([#1131](https://github.com/goodmai/basalt/issues/1131)). |
| PV-Tuning (Post-Quantisierungs-Optimierung von Codes und Skalierungsfaktoren) | 2024 | unterstützt | `--pv-tune`, `--pv-preset fast\|balanced\|thorough`, `--pv-teacher` in [`ModelsConvertCommand.swift`](../../Sources/BasaltCLI/ModelsConvertCommand.swift), [`PVTuner.swift`](../../Sources/BasaltInference/PVTuner.swift) und [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) ([#410](https://github.com/goodmai/basalt/issues/410)). |
| MACaQ (blockweise Hadamard-Transformation + Flip-Refinement) | 2025–2026 | unterstützt | Ziele `--to macaq:affine:<b:g> \| macaq-lv:4:<g> \| macaq:mxfp4 \| macaq:moe:<bpw>`, `--experimental-macaq` und `--experimental-macaq-refine` ([`ModelsConvertCommand+MACaQ.swift`](../../Sources/BasaltCLI/ModelsConvertCommand+MACaQ.swift), [`MACaQRefiner.swift`](../../Sources/BasaltInference/MACaQ/MACaQRefiner.swift), [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), [#535](https://github.com/goodmai/basalt/issues/535)). |
| QAT / QAD / QARL (STE-Fake-Quantisierung und Deployment-ausgerichtetes Training) | 2024–2026 | teilweise | Der STE-Emulator [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) (`fakeQuantize`, `qatStep`, [#616](https://github.com/goodmai/basalt/issues/616)) sowie das Serving vortrainierter QAT-Checkpoints (z. B. Gemma 4 QAT) funktionieren, `--qat-refine` wird bei der Konvertierung derzeit jedoch abgelehnt (`unwiredOptions` in [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), [#616](https://github.com/goodmai/basalt/issues/616)). |
| Natives 4-Bit: NVFP4 und MXFP4 | 2025–2026 | unterstützt | Vollständige Integration von `nvfp4` und `mxfp4` über [`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift), [`UniversalSourceReader.swift`](../../Sources/BasaltInference/Quantization/UniversalSourceReader.swift), [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), REST `/v1/models/convert*`, [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), verlustfreien NVIDIA-ModelOpt-NVFP4-Import ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)) sowie LoRA über `nvfp4`/`mxfp4` ([#675](https://github.com/goodmai/basalt/issues/675)). Hardware-W4A4-Training auf Blackwell/MI355X liegt außerhalb des Umfangs von Apple Silicon. |
| e-means (EMA-Mini-Batch-k-Means für Codebücher und Embeddings) | 2026 | teilweise | Der Kernalgorithmus ist in `basalt emeans` ([`EMeansCommand.swift`](../../Sources/BasaltCLI/EMeansCommand.swift), [`EMeansClustering.swift`](../../Sources/BasaltInference/EMeansClustering.swift), [#836](https://github.com/goodmai/basalt/issues/836)) und [`OnlineSphericalEMeansBank.swift`](../../Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift) ([#1045](https://github.com/goodmai/basalt/pull/1045)) implementiert; die Integration in MACaQ ([#929](https://github.com/goodmai/basalt/issues/929)), die LeJEPA-Verknüpfung ([#930](https://github.com/goodmai/basalt/issues/930)) und der Cluster-Head ([#937](https://github.com/goodmai/basalt/issues/937)) befinden sich in Arbeit. |
| Quality Suite (KL-Divergenz, Top-1 und PPL im Vergleich zur BF16-Referenz) | 2026 | unterstützt | `basalt models quality <pack> --reference <file>` ([`ModelsQualityCommand.swift`](../../Sources/BasaltCLI/ModelsQualityCommand.swift), [`MLXInferenceEngine+Quality.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Quality.swift), [#958](https://github.com/goodmai/basalt/issues/958), [#969](https://github.com/goodmai/basalt/pull/969)). |

### 3. Präferenz-Alignment, Destillation und RL-Post-Training (2022–2026)

| Methode / Mechanismus | Kapitel (Jahr) | Status in `basalt` | Wo in `basalt` (Symbole, Dateien, Issue) |
|---|---|---|---|
| RLHF mit PPO (Reward-Modell + PPO-ptx-Kritiker) | 2022 | unterstützt | Kompakter Trainer mit geteiltem Backbone (`RewardHeadTrainer`, `PPOTrainer`, [`PPOTrainer.swift`](../../Sources/BasaltInference/Training/PPOTrainer.swift)): eingefrorener Final-Hidden-Extraktor, Bradley–Terry-`reward_head`, beschnittenes Surrogat (Clipped Surrogate) + `value_head`-Kritiker mit GAE, Schulman-KL-Clamping `[-20, 20]` und `ppo-ptx`-NLL-Anker (`--ppo`, `--ppo-reward-pairs`, `--ppo-reward-head`, `--ppo-ptx-dataset`, [#1135](https://github.com/goodmai/basalt/issues/1135)). |
| DPO und ADPO | 2023 | unterstützt | Offline-DPO über `basalt models train --dpo-pairs` ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [`DPOGRPOConfig.swift`](../../Sources/BasaltCore/DPOGRPOConfig.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#840](https://github.com/goodmai/basalt/pull/840)) mit Entropiekollaps-Schutzmechanismen (`--max-sharpening-tax`, `--min-entropy`), zuzüglich segmentiertem ADPO + EMA über MCP `train_experts` ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO / DAPO und RLVR | 2024–2025; B4 | unterstützt | `basalt models train --grpo` / `--dapo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [`GRPOTrainer+RLVR.swift`](../../Sources/BasaltInference/Training/GRPOTrainer+RLVR.swift), [`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift), [`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift), [`RLVREnvVerifiers.swift`](../../Sources/BasaltCLI/RLVREnvVerifiers.swift), [`GRPOTrainingOptions.swift`](../../Sources/BasaltCLI/GRPOTrainingOptions.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#1091](https://github.com/goodmai/basalt/pull/1091), [#1134](https://github.com/goodmai/basalt/issues/1134)) implementiert Clip-Higher, `DynamicPromptPool`, tokenbasiertes `loss_type="dapo"`, Overlong-Shaping sowie deterministische Verifikatoren (`arithmetic`, `math`, `chess`, `draughts100`, `rubik`, Offline-`@sha256:`-`code`). |
| ORPO, SimPO, KTO, RLOO und GDPO | 2024–2026 | unterstützt | Referenzfreie Verlustfunktionen (`ORPO`, `SimPO`) und ungepaartes `KTO` in [`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift) ([#1092](https://github.com/goodmai/basalt/pull/1092), `--kto-z0-ema-decay`, `--entropy-check-every`, zweistufiges SFT→SimPO `beta=2.0`, [#1135](https://github.com/goodmai/basalt/issues/1135)); normierte `RLOO`- und Mehrkanal-`GDPO`-Advantages in [`RLVRAdvantageMath`](../../Sources/BasaltCore/RLVRAdvantage.swift) (`--grpo-advantage rloo\|gdpo`, [#1134](https://github.com/goodmai/basalt/issues/1134)). |
| Wissens- und Reasoning-Destillation (Sequence KD und On-Policy Reverse KL) | 2025 | unterstützt | `basalt models distill` mit `--include-reasoning`, `--filter verify` und `--on-policy` über `/v1/score` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift), [`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)). |
### 4. Komposition, Gewichtschirurgie, KV-Co-Design und Prompt-Evolution (2023–2027)

| Methode / Mechanismus | Kapitel (Jahr) | Status in `basalt` | Wo in `basalt` (Symbole, Dateien, Issue) |
|---|---|---|---|
| DARE + TIES-Merging, LoRA Soups (CAT) und MoE-LoRA | 2023–2025; B5 | unterstützt | `basalt models compose` (`block-stack`, `task-arithmetic`, `ties`, `dare-linear`, `dare-ties`, `cat`, `moe` mit `--moe-shared-a`/`--moe-dataset`), `--adapter-method moe-lora`-Training/Serving und `--moe-fuse-mean`-Konvertierung, REST `POST /v1/models/compose`, MCP `adapter_compose` und `train_experts`; [`SuperAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/SuperAdapterComposer.swift), [`AdapterMergeComposer.swift`](../../Sources/BasaltInference/Adapters/AdapterMergeComposer.swift), [`CATAdapterTrainer.swift`](../../Sources/BasaltInference/Adapters/CATAdapterTrainer.swift), [`MoELoRALinear.swift`](../../Sources/BasaltInference/Adapters/MoELoRALinear.swift), [`MoELoRAAdapter.swift`](../../Sources/BasaltInference/Adapters/MoELoRAAdapter.swift), [`UniversalAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/UniversalAdapterComposer.swift) ([#1136](https://github.com/goodmai/basalt/issues/1136)). |
| Self-Rewriting (gradientenfreie Gewichtsselbsteditierung) | 2026 | unterstützt | Experimentelle v1/v2-Engine (`basalt selfedit --experimental-self-rewrite`, MCP `selfedit_start`/`selfedit_status`, [`SelfEditCommand.swift`](../../Sources/BasaltCLI/SelfEditCommand.swift), [`MCPServer+SelfEdit.swift`](../../Sources/BasaltServer/MCP/MCPServer+SelfEdit.swift), [`SelfRewriteSession.swift`](../../Sources/BasaltInference/SelfRewrite/SelfRewriteSession.swift), `--accept-edit`; [#676](https://github.com/goodmai/basalt/issues/676), [#770](https://github.com/goodmai/basalt/issues/770)); Protocol 2, Session-8-Operanden, Kontextkompression und WSC/DKE-Bridge werden in [#1070](https://github.com/goodmai/basalt/issues/1070)–[#1074](https://github.com/goodmai/basalt/issues/1074) nachverfolgt. |
| Audit / Heal Vocab (Heilung untrainierter Token-Zeilen) | 2026 | unterstützt | `basalt models audit-vocab` ([`ModelsCommand+AuditVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+AuditVocab.swift)), `basalt models heal-vocab` ([`ModelsCommand+HealVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+HealVocab.swift)) und [`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift) ([#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)). |
| BasaltWSC & BasaltDKE (Weight-Space-Compiler `.bwst`- und `.bwse`-Editierung) | 2026 | noch nicht | Architektur-Epic [#1029](https://github.com/goodmai/basalt/issues/1029) ([#1030](https://github.com/goodmai/basalt/issues/1030)–[#1038](https://github.com/goodmai/basalt/issues/1038)) und Integration [#1074](https://github.com/goodmai/basalt/issues/1074); noch kein Code in `Sources/`. |
| KV-Cache-Co-Design: LongLoRA ($\text{S}^2\text{-Attn}$), PatchKV, Multi-LoRA Shared-A KV | 2023–2026 | noch nicht | [`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift), [`CacheBlend.swift`](../../Sources/BasaltInference/CacheBlend.swift) und isolierte Adapter-Namespaces ([`MLXInferenceEngine+Adapters.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Adapters.swift)) werden unterstützt, ohne analytisches PatchKV-Weight-Patching oder gemeinsames KV über mehrere LoRAs hinweg. |
| Prompt-Evolution und BetterTogether-Kaskade (DSPy + GEPA, `Harness²`, `evolve`) | 2025–2027; B6 | teilweise | Nativer `dspy.GEPA`-Pareto-Optimierer ist nicht integriert; lokaler Optimierer [`HarnessCommand.swift`](../../Sources/BasaltCLI/HarnessCommand.swift) (`Sources/BasaltHarness/`, [#90](https://github.com/goodmai/basalt/issues/90)) und Engine-Hooks für die externe `sb-ai-lab/evolution`-Schleife ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979), PR [#984](https://github.com/goodmai/basalt/pull/984)/[#986](https://github.com/goodmai/basalt/pull/986)) sind implementiert. |
| Lokales und föderiertes Fine-Tuning (Apple MLX, DiLoCo / ZeRO-2 / Per-FedLoRA) | 2024–2027; B6 | teilweise | Lokales Adapter-Training über quantisierte Basismodelle auf Apple Silicon MLX wird in `basalt` und `mlx_lm.lora` vollständig unterstützt; [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) und [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564)) sind nicht an CLI/Server angebunden, und Per-FedLoRA / FedMed-LoRA sind nicht implementiert. |

### 5. Wave 12–17 & `v0.18.0` Quantisierungs-Pareto, MACaQ, Upcycling, Artefakt-Provenienz und Real-Weight-Parität (2026–2027)

| Methode / Mechanismus | Kapitel (Jahr) | Status in `basalt` | Wo in `basalt` (Symbole, Dateien, Issue) |
|---|---|---|---|
| Apple-Silicon-Quantisierungs-Pareto & Outlier-Kalibrierung (Waves 12–17) | 2026; #1214 | unterstützt | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift) (`QuantizationParetoAnalyzer`, Zero-Swap-Watchdog über `vm_stat`), [`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift) (`QuantizationPolicyEngine`), [`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift), [apple-silicon-quantization-pareto-2026.md](../research/apple-silicon-quantization-pareto-2026.md) und [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift) ([#1214](https://github.com/goodmai/basalt/issues/1214), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| `.bslt`-RFC-001-Container & Lockfile-Provenienz (`BSL-301`..`BSL-303`) | 2026; RFC-001 | unterstützt | 16-KiB-ausgerichtetes `.bslt`-Artefakt-Packaging & Zero-Copy-mmap (`--container bslt`, [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [`UniversalModelConverter+BSLT.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+BSLT.swift), [RFC-001](../rfc/RFC-001.md)) sowie `basalt lock` / `basalt explain` ([`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift), [#1225](https://github.com/goodmai/basalt/issues/1225), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Wave 12–17 Modell- & Quant-Parität (`Qwen4` MACaQ/MTP/PLE, `Gemma 4`, `Inkling 2`, `GigaChat4`, `Granite Docling V2`, `Unlimited-SVG`) | 2026 | unterstützt | `Qwen4` MACaQ + fusionierte Metal-Primitive ([`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), `#1205`, `#1232`), `Gemma 4` (`CellGemmaQuantizationGuard`, `MedGemma2RuntimeAdapter`, PV-MACaQ 3.2 bpw), `Inkling 2` P1–P3 (`#650`), `GigaChat4` (`#894`), `GraniteDocling` V2 (`granite_docling_v2`) und `DeepSeek-VL2` + `Unlimited-SVG` (`SVGStreamSanityHarness`, `#1235`, `#1239`). |
| Adaptive Runtime & Dynamische Topologieplanung (`BSL-101..402`) | 2026–2027 | unterstützt | `BSL-101` (`TensorTopologyScanner`, `ArchitectureIntrospector`, `BSL-401` Exotic-IR), `BSL-103` (`UMACapacityPlanner`, `MemoryGovernor`), `BSL-201` (`DynamicGraphAssembler`, `LazyWeightStore`) und `BSL-202` (`AdaptiveKVScheduler`) zur Durchsetzung quantisierter/adaptierter UMA-Budgets ([#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| `MACaQ` fusionierter Metal-Flip-Kernel & 3D-MoE- / W4A4–W4A8-Real-Weight-Quantisierung (`v0.18.0`) | 2026 | unterstützt | Fusionierter Metal-Flip-Kernel, skaleninvariante Akzeptanz, E2M1-Tie-Breaking, 3D-MoE-MACaQ-GGUF-Untransform, `screenMXFP4`, DiT BF16 `preScale` und W4A4/W4A8-Fallback ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)). |
| `PHOTON` Qwen3 QK-Norm-Upcycling & `TS Solver v3 95%` verifizierbare Mastery (`v0.18.0`) | 2026 | unterstützt | Optionales QK-Norm-Upcycling von Qwen3 in `PHOTON` mit `L=1` `recGen`, Sparse-Cache-Round-Trip, U-Net-Layer-Reihenfolge und Bridge-Init ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)), sowie **TS Solver v3 95%** (95.00% 7-Bucket-Mastery `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |
| `v0.18.0` Real-Weight multimodale Closures & `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)` | 2026 | unterstützt | Real-Weight-Closures für `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain` und `Theta-3B`, sowie `Qwen4-35B-A3B` PromptCache-Wiederverwendung und `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) `ForwardProbe` ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287), [#1289](https://github.com/goodmai/basalt/pull/1289)). |

**Gesamt (aktualisiert bis Waves 12–17 & `v0.18.0`, 2026-12-11): 40 Zeilen — 28 unterstützt, 5 teilweise, 7 noch nicht.**
## **Literaturverzeichnis**

Das Literaturverzeichnis umfasst **141 Primärquellen** (wissenschaftliche Publikationen, systematische Übersichtsstudien, technische Berichte und offene Repositories aus den Jahren 2018–2027), auf die sich der Text der Monografie stützt:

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
