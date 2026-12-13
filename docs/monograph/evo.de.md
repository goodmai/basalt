# **Die Evolution neuronaler Netzwerkarchitekturen, mathematischer Mechanismen und Trainingsalgorithmen (1958–2027): Eine chronologische Monografie, Benchmarks, Referenzimplementierungen und Bibliografie**

**Autor:** Aleksei Boklag · **Lizenz:** Text [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Code-Listings MIT · Veröffentlicht in [basalt](https://github.com/goodmai/basalt), 26. November 2026 · Mit KI-Unterstützung aus dem russischen Original übersetzt; maßgeblich ist die [russische Fassung](evo.ru.md). · Sprachen: [Русский](evo.ru.md) · **English** · [Français](evo.fr.md) · [Español](evo.es.md) · [中文](evo.zh.md) · [العربية](evo.ar.md) · [日本語](evo.ja.md) · [Bahasa Indonesia](evo.id.md) · [Kiswahili](evo.sw.md)

Über sieben Jahrzehnte der Entwicklung hinweg — vom Hardware-Perzeptron Mark I (1958) bis zu dünn besetzten Hybridmodellen im Billionen-Parameter-Bereich, Vollduplex-Sprachsystemen und Diffusions-Transformern mit rekurrenter Tiefe an der Schwelle von 2026 zu 2027 — haben sich Theorie und Engineering neuronaler Netze entlang vier fundamentaler mathematischer Achsen entwickelt: **Topologie des Gewicht-Routings** (von dichten Matrizen zu feingranularem Mixture-of-Experts in einem latenten Unterraum), **Kompression des zeitlichen Kontexts** (von nichtlinearen RNNs und quadratischer Attention ![](images/image1.png) zu dualen Zustandsraummodellen, der Delta-Regel und hardwareangepasster dünn besetzter Attention), **iterative Berechnungstiefe** (von Residualverbindungen zu auf die Birkhoff-Mannigfaltigkeit projizierten Hyper-Verbindungen und latenten Reasoning-Schleifen) sowie **kontinuierlicher und diskreter probabilistischer Transport** (von Variationsschranken zu rektifizierten Flow-Matching-Flüssen, kausalen 3D-Autoencodern und residualer Vektorquantisierung von Audio)1. Diese Monografie bietet eine lückenlose Rekonstruktion dieser Evolution Jahr für Jahr mit einer Granularität von genau einem Jahr pro Kapitel über den gesamten 70-jährigen Zeitraum von **1958 bis 2027**. Sie beginnt mit einem Leseleitfaden und einem strengen Glossar der Tensornotation und schließt mit Übersichtstabellen verifizierter Benchmarks (Anhang A), ausführbaren PyTorch-Referenzimplementierungen aller zentralen Mechanismen (Anhang B) sowie einer systematisierten Bibliografie von **445 wissenschaftlichen Publikationen, grundlegenden Büchern und offenen Repositories**6.  
Bei der Interpretation der empirischen Kennzahlen sind mit Stand vom **25. November 2026** zwei methodische Vorbehalte zu beachten. Erstens hängen die Ergebnisse der Flaggschiff-Architekturen der Jahre 2025–2026 (DeepSeek-V3.2 und V4 Pro, Kimi K2.5 und K3, Qwen3.8, Gemma 4, GLM-5, Nemotron 3 und 3.5, Wan 2.2, LTX-2.5, PersonaPlex) wesentlich vom bei der Inferenz zugewiesenen Reasoning-Budget (reasoning\_effort, Länge der CoT-Trajektorie), vom Quantisierungsformat (BF16, FP8, MXFP4, NVFP4) und von den Evaluationsprotokollen ab; der Text und die Tabellen von Anhang A unterscheiden daher Angaben aus den technischen Berichten der Entwickler von unabhängigen Messungen (Artificial Analysis, Epoch AI, InferenceX, Full-Duplex-Bench)10. Zweitens stützt sich das Kapitel **2027** ausschließlich auf bis November 2026 dokumentierte Arbeiten, die zur Veröffentlichung in den Tagungsbänden der Winter- und Frühjahrskonferenzen 2027 angenommen wurden (WACV 2027, AAAI/IAAI 2027, WSDM 2027, DATE 2027), sowie auf offene, begutachtete ICLR-2027-Einreichungen auf der Plattform OpenReview, ohne spekulative Prognosen15.

## **Einleitung: Die Architektonik der Evolution neuronaler Netze und ein Leseleitfaden**

Die Geschichte des Deep Learning wird oft als eine Abfolge unzusammenhängender „Winter“ und plötzlicher empirischer Sprünge erzählt, doch zeigt eine Analyse der Primärquellen eine durchgängige mathematische Abstammungslinie der Ideen7. Henry Kelleys kontinuierliche Methode der adjungierten Gleichungen (1960), Shun'ichi Amaris durchgängiger stochastischer Gradientenabstieg für fünfschichtige Netze (1967), Alexey Ivakhnenkos achtschichtige polynomiale Netze (1965–1971) und Seppo Linnainmaas automatische Differentiation im Rückwärtsmodus (1970, 1976\) bildeten den vollständigen analytischen Apparat des Trainings lange bevor sich Backpropagation im Jahr 1986 breit durchsetzte 7. Eine ebenso direkte genetische Verbindung verknüpft die Widrow-Hoff-Fehlerkorrekturregel (1960) und Fast Weight Programmers (1991–1992, 2021\) mit modernen linearen Transformern auf Basis der Delta-Regel (DeltaNet, Gated DeltaNet, Kimi Delta Attention, RWKV-7), die in blockparallele Matrixoperationen auf GPU-Tensor-Cores überführt wurden9.  
Makroskopisch lässt sich die 70-jährige Entwicklungslinie auf die Verschmelzung von vier historisch isolierten Strängen über drei technologische Epochen hinweg zu einem einheitlichen multimodalen Stack der Jahre 2026–2027 zurückführen 1:

| Entwurfsachse | Klassisches Fundament (1958–2011) | Ära der tiefen Netze und Attention (2012–2023) | Konvergenter Kern (2024–2027) |
| :---- | :---- | :---- | :---- |
| **Gewichtskapazität und Routing** | Perzeptron, MLP, lokales Mixture-of-Experts MoE (1991) | Sparsely-Gated MoE, Switch Top-1, Mixtral Top-2 | Feingranulares Shared \+ Routed **LatentMoE** mit verlustfreiem Balancing (ohne Hilfsverlust-Strafterme)27 |
| **Gedächtnis für zeitlichen Kontext** | Amari-Hopfield-Netze, RNN, LSTM mit Forget-Gate, Fast Weights | Skalierte Attention ![](images/image1.png), RoPE, GQA, FlashAttention, S4, Mamba | 3:1-Hybride (**Gated DeltaNet / KDA / Mamba-3** \+ **MLA / DSA / CSA**) mit einem Kontextfenster von 1M+ Tokens4 |
| **Topologie und Berechnungstiefe** | Neocognitron, LeNet, schichtweise Autoencoder, Weight Normalization | ResNet, Pre-LN, RMSNorm, ACT, Universal Transformer, DEQ, ViT | Hyper-Verbindungen auf dem Birkhoff-Polytop (**mHC**), **Attention Residuals** und geschleifte Netze (**Huginn, Ouro, PLT**)2 |
| **Probabilistischer Transport und Codecs** | Boltzmann-Maschinen, RBM (CD\-![](images/image2.png)), Score Matching und DSM (2005–2011) | VAE, GAN, VQ-VAE, DDPM/SDE, SoundStream/EnCodec (RVQ), LDM, DiT | **Rectified Flow / MMDiT**, **REPA**-Alignment, maskierte Textdiffusion (**dLLM**) und der Vollduplex-Codec **Mimi** (12,5 Hz)26 |

Für eine effiziente Nutzung dieses Nachschlagewerks empfiehlt sich die folgende Lesereihenfolge:

> 1. **Ein einheitliches Notationssystem (nächster Abschnitt):** Konsultieren Sie vor dem Lesen der Formeln und des Codes das Glossar der Tensordimensionen und zweiundzwanzig Grundmechanismen — es beseitigt begriffliche Diskrepanzen zwischen Regelungstechnik (SSM), statistischer Physik (Diffusion) und Sprachverarbeitung (Transducer und Codecs).  
> 2. **Chronologische und domänenbezogene Suche über die Kapitel (1958–2027):** Jedes der 70 Kapitel trägt eine Jahreszahl als Titel und ist in seiner ersten Zeile mit Domänen-Filter-Tags versehen (Grundlagen, Optimierung, Encoder, Attention/LLM, MoE, Loops/SSM, Diffusion, Video, STT, TTS, STS). Innerhalb eines Kapitels finden Sie die mathematische Herleitung des Schlüsselmechanismus des jeweiligen Jahres, seine rechnerischen Trade-offs sowie Verweise der Form (Nr. 1)–(Nr. 445\) auf das vollständige bibliografische Verzeichnis.  
> 3. **Quantitative Verifikation (Anhang A):** Für einen schnellen Vergleich von Modellen verwenden Sie Tabelle A.1 (das Jahr-für-Jahr-Register über 70 Jahre) sowie die Profiltabellen A.2–A.6 (Architekturen und Benchmarks von LLMs, geschleiften und Diffusionsmodellen, Videogeneratoren, Sprachsystemen und Open-Source-Bibliotheken).  
> 4. **Ingenieurtechnische Implementierung (Anhang B):** Zwölf modulare PyTorch-Listings (B.1–B.12) ermöglichen den direkten Übergang von den analytischen Gleichungen zu lauffähigem Tensor-Code für jeden Mechanismus.

## **Glossar der Begriffe und mathematischen Notation**

Die nachstehende Tabelle legt die gemeinsamen Dimensionen und Operatoren fest, die in allen Kapiteln und Listings der Monografie verwendet werden:

| Notation | Mathematisches Objekt und Dimension | Physikalische / algorithmische Bedeutung |
| :---- | :---- | :---- |
| **![](images/image3.png)** | Natürliche Zahlen ![](images/image4.png) | Mini-Batch-Größe (![](images/image5.png)), Länge der Sequenz von Tokens oder Frames (![](images/image6.png)), verborgene Dimension des Modells (![](images/image7.png) oder ![](images/image8.png)) |
| ![](images/image9.png) | Natürliche Zahlen ![](images/image4.png) | Anzahl physikalisch eindeutiger Schichten (![](images/image10.png)) und Anzahl rekurrenter Iterationen in der Tiefe / Schleifen (![](images/image11.png))3 |
| ![](images/image12.png) | Natürliche Zahlen ![](images/image4.png) | Anzahl der Query-Heads (![](images/image13.png)), Anzahl der Key-Value-Heads (![](images/image14.png) in GQA/MQA) und Dimension eines einzelnen Heads (![](images/image15.png))30 |
| ![](images/image16.png) | Vektoren ![](images/image17.png) | Eingabevektor im Schritt ![](images/image18.png) und verborgener Zustand in Schicht ![](images/image19.png) im Schritt ![](images/image18.png) |
| ![](images/image20.png) | Matrix ![](images/image21.png) oder Vektor ![](images/image22.png) | Rekurrenter Zustand fester Größe (Fast Weights / Assoziativspeicher) in SSMs und linearer Attention25 |
| ![](images/image23.png) | Binäre Tensoroperatoren | Elementweises Hadamard-Produkt (![](images/image24.png)) und äußeres Produkt / Kronecker-Produkt (![](images/image25.png)) |
| ![](images/image26.png) | Nichtlineare Aktivierungsfunktionen | Logistische Sigmoid-Funktion ![](images/image27.png) und die Funktion ![](images/image28.png) (Swish-1) |
| ![](images/image29.png) | Funktional ![](images/image30.png) | Kullback-Leibler-Divergenz ![](images/image31.png) |

Nachfolgend sind die strengen Definitionen der zentralen architektonischen und algorithmischen Mechanismen aufgeführt:

* **Automatische Differentiation im Rückwärtsmodus (Reverse-Mode AD / Backpropagation)** — ein Algorithmus zur exakten Berechnung des Gradienten einer skalaren Verlustfunktion ![](images/image32.png) bezüglich aller Knoten eines azyklischen Berechnungsgraphen in einer Zeit proportional zu einem Vorwärtsdurchlauf, indem die adjungierten Ableitungen ![](images/image33.png) rekursiv vom Ausgang zum Eingang propagiert werden7.  
* **Adaptive Computation Time (ACT / Early-Exit-Gate)** — ein Mechanismus zur dynamischen Zuweisung der Anzahl rekurrenter Iterationen ![](images/image34.png) für jedes Token über ein lernbares Halte-Gate ![](images/image35.png), was es ermöglicht, mehr arithmetische Operationen auf logisch schwierige Positionen zu verwenden41.  
* **Fast Weights und Test-Time Training (Fast Weights / Test-Time Training, TTT)** — die Parameter eines inneren Teilnetzes oder der Assoziativspeichermatrix ![](images/image36.png), die zur Inferenzzeit dynamisch aktualisiert werden (über die Hebb-Regel, die Delta-Regel oder einen Gradientenabstiegsschritt auf einem selbstüberwachten Verlust), um einen langen Kontext in ein festes Speicherbudget zu komprimieren44.  
* **Vektor-, Residual- und Finite-Scalar-Quantisierung (VQ / RVQ / FSQ)** — Diskretisierung eines kontinuierlichen latenten Vektors ![](images/image37.png) durch Suche nach dem nächstgelegenen Codebuch-Eintrag (VQ), durch kaskadierte Quantisierung von Residuen über ![](images/image38.png) Codebücher (Residual VQ in SoundStream, EnCodec, Mimi) oder durch direktes koordinatenweises Runden auf einem beschränkten Ganzzahlgitter ohne lernbares Codebuch (Finite Scalar Quantization in CosyVoice 3\)46.  
* **Grouped-Query Attention (GQA) und Multi-Query Attention (MQA)** — gemeinsame Nutzung eines einzigen Satzes von Key- und Value-Projektionen ![](images/image39.png) durch alle ![](images/image13.png) Query-Heads (![](images/image40.png), MQA) oder innerhalb von ![](images/image14.png) Gruppen (![](images/image41.png), GQA), um die Größe des KV-Cache und den Datentransfer aus dem HBM-Videospeicher während des Decodierens um ein Vielfaches zu reduzieren39.  
* **Multi-Head Latent Attention (MLA)** — ein Mechanismus, der den verborgenen Zustand in einen einzigen Niedrigrang-Vektor ![](images/image42.png) (![](images/image43.png)) mit einem separaten niedrigdimensionalen Zweig für die Positionskodierung Decoupled RoPE projiziert; bei der Inferenz wird ausschließlich der komprimierte latente Vektor zwischengespeichert, wodurch der KV-Cache-Speicher auf Modellebene um 93,3 % (bis zu 98,24 % pro Schicht im Vergleich zu 128-Head-MHA) reduziert wird50.  
* **Group Relative Policy Optimization (GRPO)** — ein Algorithmus des bestärkenden Lernens ohne separates Kritiker-Netz (Value Model), der den Advantage ![](images/image44.png) durch Standardisierung der Belohnungen innerhalb einer Gruppe von ![](images/image45.png) generierten Trajektorien für denselben Prompt schätzt53.  
* **Die Delta-Regel in linearer Attention (DeltaNet / Gated DeltaNet / KDA)** — Ersetzung des additiven Schreibvorgangs ![](images/image46.png) durch eine verallgemeinerte Householder-Spiegelung mit Abklingfaktor ![](images/image47.png), die den unter dem Schlüssel ![](images/image48.png) gespeicherten alten Wert löscht, bevor der neue Wert ![](images/image49.png) geschrieben wird (wobei ![](images/image50.png) der Skalar ![](images/image51.png) in GDN oder die Diagonalmatrix ![](images/image52.png) in KDA ist)24.  
* **Diskrete Textdiffusion (Masked / Uniform Diffusion Language Models, dLLM / MDM / UDLM)** — nicht-autoregressive Sprachmodelle auf Basis eines bidirektionalen Transformers, die Tokens parallel aus \[MASK\]-Masken (MDM: MDLM, LLaDA, Dream, Mercury) oder aus zufälligen Vokabularsubstitutionen (UDLM) durch Minimierung einer gewichteten Variations-Likelihood-Schranke rekonstruieren35.  
* **Representation Alignment (REPA / JEPA)** — eine Familie von Trainingsprinzipien: beim Verstehen der visuellen Welt (I-JEPA, V-JEPA) prädiziert das Netz die verborgenen Repräsentationen maskierter Blöcke im Raum eines EMA-Encoders, ohne Pixel zu generieren; bei der Diffusionsgenerierung (REPA) werden die Zwischenschichten eines DiT mittels Kosinus-Ähnlichkeit auf die Merkmale eines vortrainierten visuellen Lehrermodells (zum Beispiel DINOv2) ausgerichtet36.  
* **Manifold-Constrained Hyper-Connections (mHC)** — eine Erweiterung des Residual-Streams eines Transformers von einem einzelnen Vektor ![](images/image17.png) auf ![](images/image53.png) parallele Bahnen ![](images/image54.png), wobei die Mischmatrix der Bahnen mithilfe des Sinkhorn-Knopp-Algorithmus auf das Birkhoff-Polytop der doppelt stochastischen Matrizen projiziert wird, um eine nicht-expansive Signalausbreitung (![](images/image55.png)) bei beliebiger Tiefe zu gewährleisten2.  
* **Strukturierte Zustandsraummodelle (Structured State Space Models, SSM / S4 / Mamba)** — lineare dynamische Systeme ![](images/image56.png), diskretisiert mit der Schrittweite ![](images/image57.png); in selektiven SSMs (Mamba-1/2/3) hängen die Parameter ![](images/image58.png) von der Eingabe ab, was ein in ![](images/image6.png) lineares paralleles Training und konstanten Speicher ![](images/image59.png) pro Schritt bei der Inferenz ermöglicht32.  
* **Multi-Token Prediction (MTP)** — eine Trainings- und selbstspekulative Decodierungsarchitektur, bei der auf einem gemeinsamen Modellrumpf kaskadierte Heads mehrere zukünftige Text-Tokens oder die Residualebenen von RVQ-Audio-Codebüchern vorhersagen29.  
* **Orthogonalisiertes Matrix-Momentum (Muon / MuonClip)** — ein Optimierer für zweidimensionale Matrixschichten, der die koordinatenweise Gradientenskalierung durch eine approximative Orthogonalisierung der Momentum-Matrix ![](images/image60.png) mittels polynomialer Newton-Schulz-Iterationen (![](images/image61.png)) ersetzt und dadurch das Singulärwertspektrum des Aktualisierungsschritts abflacht65.  
* **Residualverbindungen mit Attention über die Tiefe (Attention Residuals, AttnRes)** — Ersetzung der festen Summation der Ausgaben aller vorangehenden Schichten durch lernbare Softmax-Attention entlang der Tiefenachse (über die vorangehenden Blöcke), wodurch die Verwässerung der Merkmalsnorm in tiefen Pre-LN-Transformern beseitigt wird34.  
* **Vollduplex-Speech-to-Speech-Modelle (Full-Duplex Speech-to-Speech, STS)** — Architekturen (Moshi, PersonaPlex, NemotronLabs VoiceChat), die den eingehenden Strom der Audio-Tokens des Nutzers synchron verarbeiten und parallele Ströme eines „inneren Monologs“ (Text) sowie von Antwort-Audio-Tokens erzeugen, ohne Segmentierung in wechselnde Sprecherzüge, was Unterbrechungen und Backchannels mit einer Latenz von 160–205 ms unterstützt68.  
* **Rotary Position Embedding (RoPE / p-RoPE / 3D-RoPE / TMRoPE)** — Kodierung der relativen Position durch Drehung von Paaren aus Query-Koordinaten ![](images/image62.png) und Key-Koordinaten ![](images/image63.png) um Winkel ![](images/image64.png), sodass das Skalarprodukt ![](images/image65.png) nur vom Versatz ![](images/image66.png) abhängt; es verallgemeinert sich auf die Drehung eines Teilraums (![](images/image67.png)\-RoPE) sowie auf die raumzeitlichen Achsen von Video und Audio (3D-RoPE, TMRoPE)71.  
* **Sparse Mixture-of-Experts (Sparse Mixture-of-Experts, MoE / LatentMoE)** — Ersetzung einer dichten FFN-Schicht durch einen Pool von ![](images/image68.png) Experten-Teilnetzen, wobei pro Token ![](images/image69.png) Experten aktiviert werden; in **LatentMoE** wird der Eingabevektor zunächst in einen niedrigdimensionalen latenten Raum komprimiert, um den Speicherleseverkehr für Gewichte und serverübergreifende All-to-All-Transfers zu reduzieren27.  
* **Hardwareangepasste dünn besetzte Attention (NSA / DSA / CSA)** — lernbare Mechanismen für dünn besetzte Attention (Native Sparse Attention, DeepSeek Sparse Attention, Compressed Sparse Attention), die hierarchische Blockkompression oder einen leichtgewichtigen Indexer (Lightning Indexer) verwenden, um die Top\-![](images/image2.png) Keys pro Query auszuwählen, wodurch die Komplexität der Attention von ![](images/image1.png) auf ![](images/image70.png) sinkt31.  
* **Transformer mit rekurrenter Tiefe / geschleifter Transformer (Looped / Recurrent-Depth Transformer, PLT)** — eine Architektur mit gemeinsamer Gewichtsnutzung über die Tiefe (Weight Sharing), die den verborgenen Zustand ![](images/image11.png)-mal durch einen gemeinsamen Schichtenblock leitet (Huginn, Ouro); im **Parallel Loop Transformer (PLT)** werden die sequentiellen Iterationen benachbarter Tokens in einem einzigen parallelen Durchlauf mittels Pipelining überlagert (Cross-Loop Parallelism)3.  
* **Rektifizierte Flüsse und Flow Matching (Flow Matching / Rectified Flow)** — Training einer generativen ODE ![](images/image71.png) durch direkte Regression eines Geschwindigkeitsfeldes entlang der linearen Interpolation ![](images/image72.png) zwischen Daten und Gaußschem Rauschen, was eine schnelle deterministische Generierung in einer geringen Anzahl von Euler-Schritten ermöglicht5.  
* **Token-and-Duration Transducer (TDT)** — eine Erweiterung des Streaming-ASR-Decoders RNN-T, die gemeinsam ein Subword-Token und die Anzahl der von ihm abgedeckten akustischen Frames ![](images/image73.png) vorhersagt, um bei der Inferenz stationäre Segmente und Pausen zu überspringen79.

## **1958**

**Domänen:** Grundlagen  
Ausgangspunkt des parametrischen Trainings künstlicher neuronaler Netze war Frank Rosenblatts Veröffentlichung *„The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain“* in der Zeitschrift *Psychological Review* (Nr. 1\) sowie die Hardware-Implementierung der Maschine Mark I Perceptron am Cornell Aeronautical Laboratory (zuvor auf einem Großrechner IBM 704 simuliert\)82. Im Gegensatz zu den festen Logikelementen von McCulloch und Pitts (1943) trennte Rosenblatts Perzeptron eine sensorische Retina (die ![](images/image74.png)\-Einheit), eine Schicht zufälliger nichtlinearer assoziativer Projektionen (die ![](images/image75.png)\-Einheit, Merkmale ![](images/image76.png)) und einen trainierbaren Schwellenwert-Addierer (die ![](images/image11.png)\-Einheit), der eine trennende Hyperebene definiert:  
![](images/image77.png)  
Die Fehlerkorrekturregel aktualisierte die Gewichte ![](images/image78.png) ausschließlich bei fehlklassifizierten Beispielen ![](images/image79.png), für die ![](images/image80.png) gilt, nach der Formel ![](images/image81.png)83. Im selben Jahr 1958 erschien posthum John von Neumanns Monografie *„The Computer and the Brain“* (Nr. 2); sie stellte als erste die massiv parallele, niederfrequente Architektur des synaptischen Gedächtnisses des Gehirns dem sequentiellen Flaschenhals digitaler Computer gegenüber. Obwohl Rosenblatt bereits 1958 mehrschichtige Schemata in Betracht zog, fehlte ihm ein differenzierbarer Credit-Assignment-Algorithmus für verborgene Schichten7.

## **1959**

**Domänen:** Encoder Grundlagen  
Im Jahr 1959 entstanden drei konzeptionelle Grundpfeiler künftiger tiefer Netze: die neurophysiologische Hierarchie visueller Filter, die parallele kaskadierte Erkennung und das Bootstrapping einer Bewertungsfunktion über die Zeit. David Hubel und Torsten Wiesel entdeckten in einer Arbeit in *The Journal of Physiology* (Nr. 3\) im striären Cortex der Katze lokale orientierungsselektive rezeptive Felder, die zum biologischen Vorbild für Faltungskerne (Convolutional Kernels) wurden85. Zugleich stellte Oliver Selfridge auf dem Symposium in Teddington die **Pandemonium**-Architektur (Nr. 4\) vor — eine parallele Hierarchie aus „Feature-Dämonen“, gewichtenden „kognitiven Dämonen“ und einem obersten „Entscheidungsdämon“, der die maximale Antwort ![](images/image82.png) auswählt87. Im selben Jahr veröffentlichte Arthur Samuel im *IBM Journal of Research and Development* seine berühmte Arbeit über ein selbstlernendes Dame-Programm (Nr. 5), prägte damit den Begriff *Machine Learning* und führte eine Aktualisierung der Gewichte eines Bewertungspolynoms anhand der Differenz zwischen den Bewertungen der aktuellen und der nachfolgenden Stellung ein — ein direkter Vorläufer der Temporal-Difference-Methode (TD-Lernen) und des Kritikers im bestärkenden Lernen.

## **1960**

**Domänen:** Grundlagen Optimierung  
Den Übergang von der unstetigen Schwellenwertregel des Perzeptrons zur glatten Gradientenoptimierung vollzogen Bernard Widrow und Marcian Hoff mit dem adaptiven linearen Knoten **ADALINE** und dem Least-Mean-Squares-Algorithmus **LMS** (Widrow-Hoff- / Delta-Regel, Nr. 6\)88. Die wesentliche Neuerung von ADALINE bestand darin, dass der Fehler aus der kontinuierlichen linearen Ausgabe ![](images/image83.png) *vor* dem binären Schwellenwert-Quantisierer berechnet wurde. Der stochastische Gradientenabstieg auf dem momentanen quadratischen Fehler ![](images/image84.png) ergab die klassische Delta-Regel:  
![](images/image85.png)  
Genau diese Gleichung — umgeschrieben für einen Matrix-Assoziativspeicher in der Form ![](images/image86.png) — bildet das Fundament der modernen linearen Transformer **DeltaNet** und **Gated DeltaNet** (2024–2026)25. Im selben Jahr 1960 veröffentlichte Henry Kelley im *ARS Journal* die Arbeit *„Gradient Theory of Optimal Flight Paths“* (Nr. 7) und leitete darin die kontinuierliche Methode der adjungierten Gleichungen zur Rückpropagation von Ableitungen eines Kostenfunktionals entlang der Trajektorie eines dynamischen Systems her — ein analytischer Vorläufer sowohl der Backpropagation als auch der Neural ODE7.

## **1961**

**Domänen:** Loops Speicher Grundlagen  
Im Jahr 1961 veröffentlichte der deutsche Kybernetiker Karl Steinbuch im ersten Band der Zeitschrift *Kybernetik* den Aufsatz *„Die Lernmatrix“* (Nr. 8\) — die erste Matrixarchitektur eines heteroassoziativen Speichers auf einem Kreuzschienengitter aus Leitern91. In Steinbuchs Matrix wurden der Eingabe-Merkmalsvektor ![](images/image87.png) und der Klassencode ![](images/image88.png) über eine lokale Hebb-artige Regel ![](images/image89.png) verknüpft, und das Auslesen erfolgte durch eine parallele Matrix-Vektor-Multiplikation ![](images/image90.png) mit kompetitiver Auswahl des Maximums. Algebraisch legte die „Lernmatrix“ den Prototyp moderner linearer Key-Value-Assoziativspeicher ![](images/image91.png) fest. Im selben Jahr unterteilte Eduardo Caianiello im *Journal of Theoretical Biology* (Nr. 9\) die Dynamik neuronaler Netze in zwei gekoppelte Zeitskalen: schnelle „neuronische Gleichungen“ für die Relaxation der Aktivierungen und langsame, adiabatische „mnemonische Gleichungen“ für die Plastizität der synaptischen Gewichte.

## **1962**

**Domänen:** Grundlagen Encoder  
Im April 1962 legte der Mathematiker Albert Novikoff einen strengen und präzisen Beweis des **Perzeptron-Konvergenztheorems** vor (Nr. 10; verwandte Schranken wurden im selben Jahr von H. D. Block veröffentlicht, Nr. 13\)92. Novikoff zeigte, dass, wenn eine Stichprobe ![](images/image92.png) mit beschränkter Eingabenorm ![](images/image93.png) durch einen Einheitsvektor ![](images/image94.png) (![](images/image95.png)) mit einem positiven Margin ![](images/image96.png) linear separierbar ist, der vom Nullvektor ![](images/image97.png) gestartete Perzeptron-Algorithmus nach höchstens ![](images/image98.png) Aktualisierungen terminiert. Bei jedem Fehler wächst das Skalarprodukt mit dem Orakel um mindestens ![](images/image99.png) (![](images/image100.png)), während die Fehlerbedingung ![](images/image101.png) das Wachstum der quadrierten Norm nach oben durch ![](images/image102.png) (![](images/image103.png)) beschränkt, woraus eine von der Raumdimension ![](images/image104.png) völlig unabhängige Schranke folgt83:  
![](images/image105.png)  
Im selben Jahr erschienen Frank Rosenblatts zusammenfassende Monografie *„Principles of Neurodynamics“* (Nr. 11), Bernard Widrows stückweise lineare Architektur **MADALINE** (Nr. 12\) sowie die klassische Arbeit von Hubel und Wiesel (Nr. 14), die den Wechsel von *einfachen Zellen* (Simple Cells, lokale lineare Kantendetektoren) und *komplexen Zellen* (Complex Cells, räumlich invariantes Pooling) im visuellen Cortex beschrieb87.
## **1963**

**Domänen:** Grundlagen Optimierung  
In Weiterentwicklung der Geometrie des Trennungsabstands (Margin) ![](images/image99.png) veröffentlichten Vladimir Vapnik und Alexander Lerner in der Zeitschrift *Avtomatika i Telemekhanika* (*Automation and Remote Control*) den Aufsatz *"Pattern Recognition Using Generalized Portraits"* (Nr. 15\)97. Anstatt nach einer beliebigen Trennhyperebene zu suchen, formulierten die Autoren ein quadratisches Optimierungsproblem zur Bestimmung der eindeutigen **Hyperebene mit maximalem Abstand (Maximum-Margin-Hyperebene)** (eines linearen Prototyps der Support-Vector-Methode, SVM), deren Normalenvektor ausschließlich nach den extremalen Stützvektoren der Stichprobe ![](images/image106.png) entwickelt wird. Damit hielt das Prinzip der Kontrolle der Gewichtsnorm ![](images/image107.png) als Maß für die Kapazität eines Klassifikators Einzug in die Lerntheorie. Im selben Jahr veröffentlichten Steinbuch und Piske in *IEEE Transactions on Electronic Computers* eine Analyse kontinuierlicher Speichermatrizen unter verrauschten Signalen (Nr. 16), und Stuart Dreyfus vereinfachte die Herleitung der Kettenregel adjungierter Multiplikatoren mittels dynamischer Programmierung (Nr. 17\)7.

## **1964**

**Domänen:** Optimierung Grundlagen  
Im Jahr 1964 entstanden drei mathematische Werkzeuge, die unmittelbar in modernen Deep-Learning-Frameworks zum Einsatz kommen. Boris Teodorovich Polyak veröffentlichte im *Zhurnal Vychislitel'noi Matematiki i Matematicheskoi Fiziki* (*USSR Computational Mathematics and Mathematical Physics*) die trägheitsbasierte **„Heavy-Ball“-Methode (Heavy-Ball-Momentum)** (Nr. 18\) zur Beschleunigung des Gradientenabstiegs bei schlecht konditionierten, schluchtartigen Problemen100:  
![](images/image108.png)  
Der Trägheitsterm ![](images/image109.png) dämpft die transversalen Oszillationen des Gradienten und reduziert die effektive Konditionszahl eines quadratischen Problems von ![](images/image110.png) auf ![](images/image111.png). Zur selben Zeit führten Mark Aizerman, Emmanuil Braverman und Lev Rozonoer in *Avtomatika i Telemekhanika* die **Methode der Potentialfunktionen** (Nr. 19\) ein — eine rigorose Begründung des *Kernel-Tricks* ![](images/image112.png), die unmittelbar mit der späteren Kernel-Faktorisierung der linearen Attention verwandt ist20. Im selben Jahr stellte Robert Wengert in *Communications of the ACM* (Nr. 20\) einen Programmalgorithmus für die **vorwärtsgerichtete automatische Differentiation (Forward-Mode AD)** über eine Liste elementarer Operationen vor.

## **1965**

**Domänen:** Grundlagen Optimierung  
Im Jahr 1965 veröffentlichten Alexey Grigorievich Ivakhnenko und Valentin Grigorievich Lapa die Monografie *"Cybernetic Predicting Devices"* (Nr. 21), in der die ersten funktionsfähigen Algorithmen für das schichtweise Training **tiefer mehrschichtiger Perzeptren** mit einer beliebigen Anzahl verdeckter Schichten beschrieben wurden7. Jeder Knoten des Netzes berechnete ein quadratisches Kolmogorov-Gabor-Polynom mit multiplikativen Produkten der Eingänge (![](images/image113.png) — ein algebraischer Vorläufer der Gating-Blöcke GLU und SwiGLU), die Koeffizienten wurden nach der Methode der kleinsten Quadrate bestimmt, und eine Validierungsstichprobe siebte überangepasste (overfitted) Neuronen aus, bevor die nächste Schicht aufgebaut wurde7.  
Parallel dazu bewies Thomas Cover in *IEEE Transactions on Electronic Computers* den fundamentalen **Satz von Cover über die Kapazität der linearen Trennung** (Nr. 22): Die Anzahl linear realisierbarer binärer Partitionen von ![](images/image114.png) Punkten in allgemeiner Lage in ![](images/image115.png) beträgt ![](images/image116.png), was für ![](images/image118.png) genau der Hälfte aller ![](images/image117.png) Dichotomien entspricht und für ![](images/image119.png) exponentiell gegen null strebt. Dieser geometrische Sachverhalt erklärt die Notwendigkeit breiter Merkmalsprojektionen in den verdeckten Schichten von MLPs und MoEs. Ergänzt wurde das Jahr durch Nils Nilssons klassisches Buch *"Learning Machines"* (Nr. 23\)88 sowie das Ho-Kashyap-Gradientenverfahren für Systeme linearer Ungleichungen (Nr. 24).

## **1966**

**Domänen:** Optimierung Grundlagen  
Im Jahr 1966 führte Yakov Zalmanovich Tsypkin in seiner Arbeit *"Adaptation, Learning and Self-Learning in Automatic Systems"* (*Avtomatika i Telemekhanika*, Nr. 25\) die verstreuten Regeln von Perzeptren, ADALINE und Filterung auf ein einheitliches Variationsproblem zur **Minimierung des Erwartungswerts einer Verlustfunktion (des mittleren Risikos)** ![](images/image120.png) mittels rekursiver stochastischer Approximation nach Robbins–Monro ![](images/image121.png) zurück105. Diese Formulierung wurde zur Standardsprache der modernen Optimierungstheorie neuronaler Netze. Im selben Jahr erweiterte Emmanuil Braverman die Methode der Potentialfunktionen auf das Problem des Selbstlernens und des unüberwachten Clusterings (Nr. 26\)20, und Lawrence Fogel, Alvin Owens sowie Michael Walsh veröffentlichten die Monografie *"Artificial Intelligence through Simulated Evolution"* (Nr. 27), die das Forschungsfeld der gradientenfreien evolutionären Suche begründete.

## **1967**

**Domänen:** Grundlagen Optimierung  
Im Juni 1967 veröffentlichte Shun'ichi Amari in *IEEE Transactions on Electronic Computers* den Aufsatz *"A Theory of Adaptive Pattern Classifiers"* (Nr. 28\) — die erste Arbeit der Geschichte, in der **End-to-End-stochastischer Gradientenabstieg (End-to-End SGD)** eingesetzt wurde, um ein mehrschichtiges neuronales Netz mit nichtlinearen verdeckten Schichten auf linear nicht trennbaren Verteilungen zu trainieren7. Indem er die Schwellenwert-Stufenfunktion durch glatte differenzierbare Aktivierungsfunktionen ersetzte, leitete Amari die Kettenregel zur Korrektur der verdeckten Gewichte ![](images/image122.png) her und trainierte neunzehn Jahre vor der *Nature*-Publikation von 1986 experimentell einen 5-schichtigen Klassifikator7.  
Im selben Jahr erschienen zwei Arbeiten von enormer zukunftsweisender Bedeutung: Thomas Cover und Peter Hart bewiesen eine asymptotische Schranke für den Fehler der Nächste-Nachbarn-Regel (![](images/image123.png), Nr. 29) und legten damit das theoretische Fundament für Vektorsuche und RAG-Systeme, während Richard Sinkhorn und Paul Knopp im *Pacific Journal of Mathematics* einen Satz sowie einen iterativen Algorithmus zur alternierenden Normierung der Zeilen und Spalten einer positiven Matrix auf doppelt-stochastische Form veröffentlichten (Nr. 30\) — genau jenen **Sinkhorn–Knopp**-Operator, der um die Jahreswende 2025–2026 die Stabilität der mehrspurigen **mHC**-Hyper-Connections in DeepSeek-Architekturen sicherstellte2.

## **1968**

**Domänen:** Grundlagen Schleifen  
Im Jahr 1968 formalisierte Alexey Ivakhnenko die **Group Method of Data Handling (GMDH)** in der Zeitschrift *Avtomatika* (Nr. 31\)104 und systematisierte damit das automatische Wachstum tiefer Polynomnetze mit regulärer Selektion der besten Neuronen und frühzeitigem Abbruch des Tiefenwachstums auf einer unabhängigen Validierungsmenge. Parallel dazu veröffentlichte Stephen Grossberg in *PNAS* das nichtlineare assoziative Lernmodell **Outstar** sowie ein Differentialgleichungssystem für das Kurzzeit- (STM) und Langzeitgedächtnis (LTM) (Nr. 32\)109:  
![](images/image124.png)  
und bewies die unbedingte Konvergenz der synaptischen Gewichte gegen die räumlichen Proportionen des Eingangsmusters. Im selben Jahr veröffentlichten Vladimir Vapnik und Alexey Chervonenkis in *Doklady Akademii Nauk SSSR* (*Proceedings of the USSR Academy of Sciences*) einen Satz über die gleichmäßige Konvergenz empirischer Häufigkeiten gegen Wahrscheinlichkeiten über einer Klasse von Ereignissen und führten ein kombinatorisches Maß für die Kapazität von Funktionsfamilien ein — die **Vapnik–Chervonenkis-Dimension (VC-Dimension)** (Nr. 33).

## **1969**

**Domänen:** Grundlagen Encoder Optimierung  
Im Jahr 1969 gaben Marvin Minsky und Seymour Papert die analytische Monografie *"Perceptrons: An Introduction to Computational Geometry"* heraus (Nr. 34\)7. Unter Verwendung der Gruppeninvarianztheorie bewiesen die Autoren rigoros, dass ein einschichtiges Perzeptron mit lokalen Merkmalen beschränkter Ordnung weder das Paritätsprädikat (einschließlich des Zwei-Bit-**XOR**) noch das Prädikat der topologischen Zusammenhangsbeziehung realisieren kann. Obwohl die Autoren anmerkten, dass mehrschichtige Netze von dieser Einschränkung frei sind, führte das Fehlen eines im Westen weithin bekannten effizienten Algorithmus zum Training verdeckter Schichten zu einer Abkühlung des Interesses am Konnektionismus in der englischsprachigen akademischen Gemeinschaft7.  
Dennoch wurden im selben Jahr 1969 zwei Schlüsselelemente des modernen Deep Learning veröffentlicht. Arthur Bryson und Yu-Chi Ho schrieben in dem Buch *"Applied Optimal Control"* (Nr. 35\) explizite diskrete Formeln für die Rückpropagation von Lagrange-Multiplikatoren durch mehrstufige Kaskaden ![](images/image125.png) nieder7. Zur selben Zeit führte Kunihiko Fukushima in dem Aufsatz *"Visual Feature Extraction by a Multilayered Network of Analog Threshold Elements"* (*IEEE Transactions on Systems Science and Cybernetics*, Nr. 36\)85 ein mehrschichtiges visuelles Netz mit **analogen Einweggleichrichtern** ![](images/image126.png) ein — historisch gesehen die erste Verwendung der **ReLU**-Aktivierungsfunktion in mehrschichtigen neuronalen Netzen7.

## **1970**

**Domänen:** Grundlagen Optimierung  
Im Jahr 1970 verteidigte der finnische Mathematiker Seppo Linnainmaa an der Universität Helsinki eine Masterarbeit (Nr. 37\)7, in der er erstmals einen allgemeinen Algorithmus der **rückwärtsgerichteten automatischen Differentiation (Reverse-Mode Automatic Differentiation)** für beliebige Berechnungsgraphen formulierte und in Maschinencode implementierte. Zerlegt man die Berechnung der skalaren Verlustfunktion ![](images/image127.png) in elementare Knoten ![](images/image128.png) (![](images/image129.png)), so akkumuliert der Rückwärtsdurchlauf von ![](images/image130.png) nach ![](images/image131.png) rekursiv die partiellen Ableitungen:  
![](images/image132.png)  
Die Berechnung des vollständigen Gradientenvektors ![](images/image133.png) bezüglich einer beliebigen Anzahl von Parametern ![](images/image134.png) erfordert dabei lediglich ein konstantes Vielfaches der Operationsanzahl eines einzelnen Vorwärtsdurchlaufs114. Im selben Jahr 1970 leiteten Broyden, Fletcher, Goldfarb und Shanno unabhängig voneinander das Quasi-Newton-Verfahren zweiter Ordnung **BFGS** her (Nr. 38), und Ivakhnenko veröffentlichte in der internationalen Zeitschrift *Automatica* einen Übersichtsartikel über die heuristische Selbstorganisation tiefer Netze (Nr. 39\)115.

## **1971**

**Domänen:** Grundlagen Speicher  
Im Oktober 1971 veröffentlichte Alexey Ivakhnenko in *IEEE Transactions on Systems, Man, and Cybernetics* den Aufsatz *"Polynomial Theory of Complex Systems"* (Nr. 40\)115, der den Aufbau und das Training eines **8-schichtigen tiefen** Feedforward-Netzes mittels der GMDH-Methode mit regularisierter Merkmalsselektion auf einer Validierungsstichprobe detailliert beschrieb7. Diese Publikation wurde in der internationalen Fachliteratur zu einem der ersten breit zitierten Beispiele für das praktische Training einer tiefen achtschichtigen Architektur7.  
Im selben Jahr veröffentlichte David Marr in den *Philosophical Transactions of the Royal Society B* ein mathematisches Modell des Hippocampus, *"Simple Memory: A Theory for Archicortex"* (Nr. 41\)7. Marr zeigte, dass eine dünnbesetzte Codierung (Sparse Coding) von Eingabevektoren in einem hochdimensionalen Raum, kombiniert mit lokaler Hebb'scher Plastizität und einer adaptiven inhibitorischen Schwelle, es ermöglicht, eine große Anzahl episodischer Assoziationen in einem einzigen Durchgang zu speichern und fehlerfrei aus Teilhinweisen wiederherzustellen — ein Prinzip, das modernen dünnbesetzten Modulen für externen und parametrischen Speicher zugrunde liegt.

## **1972**

**Domänen:** Schleifen Speicher  
Im November 1972 veröffentlichte Shun'ichi Amari in *IEEE Transactions on Computers* den Aufsatz *"Learning Patterns and Pattern Sequences by Self-Organizing Nets of Threshold Elements"* (Nr. 42) und leitete zehn Jahre vor Hopfields Publikation die Stabilitätsgleichungen diskreter rekurrenter Assoziativnetze (des **Amari–Hopfield-Netzes**) sowohl für statische Attraktoren mit symmetrischer Gewichtsmatrix als auch für dynamische Sequenzketten mit asymmetrischer Matrix her7:  
![](images/image135.png)  
Im selben Jahr 1972 führte Teuvo Kohonen in *IEEE Transactions on Computers* unabhängig Korrelationsmatrixspeicher ein (Nr. 43\)118, James Anderson beschrieb in *Mathematical Biosciences* einen linear-schwellenwertbasierten interaktiven Speicher (Nr. 44), Kaoru Nakano konstruierte das assoziative System **Associatron** (Nr. 45\)7, und Hugh Wilson sowie Jack Cowan leiteten im *Biophysical Journal* ein nichtlineares System gewöhnlicher Differentialgleichungen für gekoppelte exzitatorische und inhibitorische Neuronenpopulationen her (![](images/image136.png), Nr. 46), womit sie den Zusammenhang zwischen Grenzzyklen von Oszillationen und multistabiler Speicherhysterese analytisch bewiesen119.

## **1973**

**Domänen:** Encoder Schleifen  
Im Jahr 1973 veröffentlichte Christoph von der Malsburg in *Kybernetik* den Aufsatz *"Self-Organization of Orientation Sensitive Cells in the Striate Cortex"* (Nr. 47\)115 — die erste Computerdemonstration von **kompetitivem Lernen** lokaler Merkmalsdetektoren. Durch die Kombination aus kurzreichweitiger intrakortikaler Erregung, lateraler Hemmung und der Hebb'schen Regel unter **Erhaltung der ![](images/image137.png)\-Norm der Eingangssynapsen jedes Neurons** (![](images/image138.png)) demonstrierte von der Malsburg die spontane Herausbildung geordneter Karten von Orientierungssäulen ohne Lehrer.  
Zur selben Zeit veröffentlichte Stephen Grossberg in *Studies in Applied Mathematics* eine rigorose Analyse **nebenschließender rekurrenter Netze (Shunting Recurrent Networks)** mit multiplikativer Sättigung und divisiver lateraler Hemmung (Nr. 48\)109: Er bewies, dass gerade die sigmoide Übertragungscharakteristik Hintergrundrauschen geringer Amplitude unterdrückt und den relativen Kontrast des Musters ohne Sättigung bewahrt, wenn die Gesamthelligkeit des Eingangs beliebig anwächst — die theoretische Grundlage von Aktivierungs-Normalisierungsschichten. Hugh Wilson und Jack Cowan verallgemeinerten ihre Populationsdynamik auf räumlich kontinuierliche neuronale Felder des Kortex und des Thalamus (Nr. 49\)124.

## **1974**

**Domänen:** Grundlagen Optimierung Schleifen  
Im Jahr 1974 verteidigte Paul Werbos an der Harvard University seine Doktorarbeit *"Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences"* (Nr. 50\)7. Werbos formulierte die Methode des „dynamic feedback“ — explizite Formeln für die kettenweise Rückpropagation von Ableitungen einer Zielfunktion durch beliebige mehrschichtige Netze mit nichtlinearen Knoten — und bereitete damit die unmittelbare Anwendung des Verfahrens auf neuronale Netze in den frühen 1980er-Jahren vor115.  
Im selben Jahr veröffentlichte der Physiker William Little in *Mathematical Biosciences* den Aufsatz *"The Existence of Persistent States in the Brain"* (Nr. 51\)126, der eine direkte Korrespondenz zwischen der statistischen Physik von **Ising-Spinsystemen** und stochastischen rekurrenten neuronalen Netzen herstellte. Mit der Einführung einer effektiven Temperatur des synaptischen Rauschens ![](images/image139.png) und einer logistischen Feuerwahrscheinlichkeit eines Neurons ![](images/image140.png) beschrieb Little das Langzeitgedächtnis als entartete führende Eigenzustände der Markov-Übergangsmatrix — das Fundament von Boltzmann-Maschinen und thermodynamischen generativen Modellen.

## **1975**

**Domänen:** Encoder Speicher Grundlagen  
Im Jahr 1975 stellte Kunihiko Fukushima in *Biological Cybernetics* das mehrschichtige selbstorganisierende Netz **Cognitron** vor (Nr. 52\)86. Im Cognitron wurden lokale exzitatorische und inhibitorische rezeptive Felder mit einem nebenschließenden divisiven Verhältnis ![](images/image141.png) und der kompetitiven Verstärkung der Synapsen ausschließlich des aktivsten Neurons in einer Nachbarschaft kombiniert; das Netz teilte jedoch noch keine Gewichte über die gesamte Ebene hinweg und blieb daher empfindlich gegenüber Bildverschiebungen129.  
Parallel dazu erschienen in benachbarten Disziplinen drei wegweisende Arbeiten: James Albus entwickelte die schnelle Lokalitäts-Hashing-Architektur des Kleinhirn-Controllers **CMAC** mit überlappenden groben rezeptiven Feldern (Nr. 53\)130; David Sherrington und Scott Kirkpatrick führten in *Physical Review Letters* das lösbare **SK-Spinglas**-Modell mit zufälligen vorzeichenwechselnden Kopplungen ![](images/image142.png) ein (Nr. 54\)126, dessen analytische Replikamethode zur Grundlage für die Berechnung von Phasenübergängen und der Kapazität neuronaler Netze wurde; und John Holland veröffentlichte die Monografie *"Adaptation in Natural and Artificial Systems"* (Nr. 55), welche die Mathematik genetischer Algorithmen begründete.

## **1976**

**Domänen:** Optimierung Schleifen Grundlagen  
Im Juni 1976 veröffentlichte Seppo Linnainmaa in der internationalen Zeitschrift *BIT Numerical Mathematics* den englischsprachigen Aufsatz *"Taylor Expansion of the Accumulated Rounding Error"* (Nr. 56\)23. Neben den vollständigen Algorithmen erster und höherer Ordnung zur Rückwärtsdifferentiation auf einem Berechnungsgraphen analysierte Linnainmaa als Erster das fundamentale Speicherproblem des Rückwärtsdurchlaufs — die Notwendigkeit, die Zwischenzustände aller Operationen zu speichern, sowie Wege zur Reduzierung des Spitzenspeicherbedarfs — und nahm damit moderne Techniken der selektiven Neuberechnung von Aktivierungen vorweg (**Activation / Gradient Checkpointing**, das insbesondere beim Training von Ring Attention und DeepSeek mHC eingesetzt wird2).  
Im selben Jahr formulierte Stephen Grossberg in einer zweiteiligen Arbeit in *Biological Cybernetics* (Nr. 57\)126 das **Stabilitäts-Plastizitäts-Dilemma** (wie sich ein Netz auf neuen Klassen weitertrainieren lässt, ohne zuvor gelernte Repräsentationen katastrophal zu zerstören) und schlug einen Mechanismus zur resonanten Filterung von Bottom-up-Merkmalen durch Top-down-Erwartungen vor (**Adaptive Resonance Theory, ART**), während David Willshaw und Christoph von der Malsburg ein synaptisches Modell zur Selbstorganisation kontinuierlicher topografischer Projektionen der Retina entwickelten (Nr. 58).

## **1977**

**Domänen:** Schleifen Speicher Optimierung  
Im Jahr 1977 veröffentlichten James Anderson, Jack Silverstein, Stephen Ritz und Randall Jones in *Psychological Review* das nichtlineare rekurrente Modell des kategorialen Gedächtnisses **Brain-State-in-a-Box (BSB)** (Nr. 59\)122, das die Trajektorie der positiven Rückkopplung innerhalb der Wände eines Einheitshyperwürfels ![](images/image143.png) einschließt:  
![](images/image144.png)  
Die symmetrische Hebb'sche Kopplungsmatrix ![](images/image145.png) verstärkt Projektionen entlang der Haupteigenvektoren, bis sich der Zustand an einer Ecke des Hyperwürfels einstellt, die einem reinen diskreten Gedächtnisprototyp entspricht. Im selben Jahr veröffentlichte Shun'ichi Amari die kanonische mathematische Theorie lokalisierter Erregungen („Bumps“ des Arbeitsgedächtnisses) in kontinuierlichen neuronalen Feldern mit lateraler Hemmung (Nr. 60\)124, Teuvo Kohonen gab die Monografie *"Associative Memory"* (Nr. 61) heraus, und Arthur Dempster, Nan Laird sowie Donald Rubin formalisierten in *JRSS-B* den **EM-Algorithmus** zur Likelihood-Maximierung in Modellen mit latenten Variablen über die Jensen-Variationsschranke (Nr. 62\) — die analytische Grundlage für das Training von MoE und variationalen Autoencodern.

## **1978**

**Domänen:** Speicher Schleifen Grundlagen  
Im Jahr 1978 veröffentlichten William Little und Gordon Shaw in *Mathematical Biosciences* die Arbeit *"Analytic Study of the Memory Storage Capacity of a Neural Network"* (Nr. 63\)127. Durch die analytische Lösung eines linearisierten Modells eines stochastischen neuronalen Netzes mit plastischen Verbindungen zeigten die Autoren rigoros, dass die Informationskapazität eines verteilten neuronalen Speichers proportional zur **Anzahl der Synapsen** ![](images/image146.png) skaliert und nicht zur Anzahl der Neuronen ![](images/image114.png)127. In der modernen Ingenieurspraxis erklärt genau dieses Gesetz, warum das Speichern von Weltwissen eine Skalierung der Gesamtzahl an Gewichtsparametern auf Hunderte Milliarden und Billionen in dünnbesetzten MoE-Architekturen erfordert, selbst wenn für die Verarbeitung eines einzelnen Tokens eine kleine aktive Teilmenge von Neuronen ausreicht.  
Im selben Jahr führte Gideon Schwarz in den *Annals of Statistics* das Bayes'sche Informationskriterium **BIC** zur Auswahl der Dimension parametrischer Modelle ein (Nr. 64), Stephen Grossberg präsentierte eine Theorie des hierarchischen Chunkings von Sequenzen im Arbeitsgedächtnis (Nr. 65\)109, und Kunihiko Fukushima verbesserte die synaptische Regel vom Typ des mittleren Quadrats für tiefes unüberwachtes Selbstlernen (Nr. 66\)129.

## **1979**

**Domänen:** Encoder Grundlagen  
Im Oktober 1979 veröffentlichte Kunihiko Fukushima in der japanischen Zeitschrift *Transactions of the IECE of Japan* (Bd. J62-A, Nr. 10, S. 658–665) den ersten Aufsatz über die **Neocognitron**-Architektur — das erste tiefe Convolutional Neural Network, das invariant gegenüber räumlichen Verschiebungen von Eingangsmustern ist (Nr. 67\)7. Inspiriert von der Entdeckung von Hubel und Wiesel organisierte Fukushima das Netz als mehrstufigen Wechsel von Schichtenpaaren zweier Typen: Ebenen aus ![](images/image74.png)**\-Zellen**, in denen alle Neuronen einer Ebene *identisch gleiche geteilte Gewichte* (Weight Sharing) besitzen und an jedem Punkt eines zweidimensionalen Feldes ein lokales Merkmal extrahieren (die Operation der 2D-Faltung mit einem ReLU-Gleichrichter), sowie Ebenen aus ![](images/image147.png)**\-Zellen**, welche die Antworten der lokalen Nachbarschaft von ![](images/image74.png)\-Zellen unter Reduktion der Auflösung aggregieren (die Operation des räumlichen Poolings), wodurch sich der tolerierbare Verschiebungsfehler glatt von Schicht zu Schicht akkumuliert, ohne dass die gegenseitige Geometrie der Details verloren geht87. Im selben Jahr veröffentlichten Leon Cooper, F. Liberman und Erkki Oja in *Biological Cybernetics* ein synaptisches Modell zur Herausbildung der Neuronenselektivität im visuellen Kortex (Nr. 68).

## **1980**

**Domänen:** Encoder Optimierung  
Im April 1980 erschien in *Biological Cybernetics* (Bd. 36, S. 193–202) die klassische englischsprachige Publikation von Kunihiko Fukushima, *"Neocognitron: A Self-Organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position"* (Nr. 69\)86, die die Faltungs-Pooling-Hierarchie der gesamten Weltgemeinschaft bekannt machte. Die Antwort einer ![](images/image74.png)\-Zelle an Position ![](images/image148.png) der Merkmalsebene ![](images/image2.png) von Schicht ![](images/image19.png) unter divisiver Hemmung durch die quadratisch gemittelte Aktivität (RMS) ![](images/image149.png) in einem lokalen Fenster ![](images/image150.png) war durch die Gleichung gegeben:  
![](images/image151.png)  
Damit war die gesamte strukturelle Topologie tiefer visueller Netze — mehrkanalige 2D-Faltungen mit Weight Sharing, Gleichrichtung ![](images/image152.png), lokale RMS-Normierung (Root-Mean-Square-Normalisierung) und räumliches Pooling — vollständig konstruiert und wartete nur noch auf die Ablösung lokaler Selbstorganisationsregeln durch globalen Gradientenabstieg87. Im selben Jahr veröffentlichte Stephen Grossberg in *Psychological Review* einen zusammenfassenden Aufsatz über resonante kognitive Codes (Nr. 70), und Walter Baur sowie Volker Strassen bewiesen den berühmten Satz der algebraischen Komplexitätstheorie (das Baur-Strassen-Theorem, Nr. 71): Die Berechnung des Gradienten einer beliebigen rationalen Funktion vieler Variablen auf einem arithmetischen Schaltkreis erfordert höchstens das Fünffache der Anzahl an Operationen, die zur Berechnung der Funktion selbst benötigt werden114.

## **1981**

**Domänen:** Speicher Schleifen Optimierung  
Im Jahr 1981 gaben Geoffrey Hinton und James Anderson den programmatischen Sammelband *"Parallel Models of Associative Memory"* (Nr. 72\)140 heraus, der den Übergang von symbolischen lokalistischen Knoten („ein Konzept — eine Zelle“) zu dichten **verteilten Vektorrepräsentationen** (Distributed Representations) begründete, bei denen jedes Konzept durch ein Aktivitätsmuster vieler Elemente codiert wird und so eine automatische Generalisierung anhand der Ähnlichkeit von Mikrofeatures ermöglicht. Im selben Jahr stellten James McClelland und David Rumelhart in *Psychological Review* das **interaktive Aktivierungsmodell** der Buchstaben- und Wortwahrnehmung mit bidirektionaler Rückkopplung zwischen den Schichten vor (Nr. 73), und Andrew Barto, Richard Sutton sowie Peter Brouwer veröffentlichten in *Biological Cybernetics* das Modell eines **assoziativen Suchnetzes** (Nr. 74), das die stochastische Generierung von Aktionen mit dem Lernen aus einem skalaren Verstärkungssignal verbindet — ein unmittelbarer Vorläufer der Gradientenverfahren des Reinforcement Learning.
## **1982**

**Domänen:** Loops Speicher Encoder Grundlagen  
Im April 1982 veröffentlichte John Hopfield in *PNAS* den berühmten Artikel *„Neural Networks and Physical Systems with Emergent Collective Computational Abilities“* (Nr. 75\)124. Indem er einem binären rekurrenten Netz ![](images/image153.png) mit symmetrischer Gewichtsmatrix ![](images/image154.png) (![](images/image155.png)) eine explizite physikalische **Ljapunow-Energiefunktion** zuordnete:  
![](images/image156.png)  
bewies Hopfield die monotone Nicht-Zunahme der Energie (![](images/image157.png)) unter asynchronen Schwellenwert-Updates ![](images/image158.png) sowie die Konvergenz zu lokalen Minima – Attraktoren eines inhaltsadressierbaren Speichers (die Kapazität der klassischen binären Variante beträgt etwa ![](images/image159.png) unkorrelierte Muster, während die modernen exponentiellen Hopfield-Netze der Jahre 2016–2020 eine exponentielle Kapazität besitzen und der Softmax-Attention des Transformers äquivalent sind142).  
Im selben Jahr 1982 veröffentlichte Paul Werbos auf der IFIP-Konferenz erstmals explizit die Anwendung von Backpropagation direkt auf künstliche neuronale Netze (Nr. 76\)7; Teuvo Kohonen schuf die topographischen **selbstorganisierenden Merkmalskarten (SOM)** (Nr. 77); Erkki Oja leitete die lokale normierte Plastizitätsregel ![](images/image160.png) (**Oja-Regel**, Nr. 78) her, die den Haupt-Eigenvektor der Daten-Kovarianzmatrix extrahiert (neuronale PCA); Bienenstock, Cooper und Munro schlugen die nichtlineare synaptische Modifikationsregel mit gleitendem Schwellenwert, **BCM**, vor (Nr. 79); und David Marrs grundlegendes Buch *„Vision“* (Nr. 80) erschien posthum.

## **1983**

**Domänen:** Optimierung Loops  
1983 veröffentlichte Juri Jewgenjewitsch Nesterow in *Doklady Akademii Nauk SSSR* (*Soviet Mathematics Doklady*, 27(2), 372–376) ein optimales Verfahren zur Minimierung glatter konvexer Funktionen mit der Konvergenzrate ![](images/image161.png) – das **Nesterov-beschleunigte Gradientenverfahren (NAG)** (Nr. 81\)143:  
![](images/image162.png)  
Die Berechnung des Gradienten am vorausblickenden Trägheitspunkt ![](images/image163.png) sorgte für eine Korrektur der Trajektorie an scharfen Wendungen der Verlustlandschaft und wurde zum Standard in modernen Modifikationen von SGD, in NAdam sowie im orthogonalisierten Momentum von Muon. In der Mai-Ausgabe von *Science* stellten Scott Kirkpatrick, Charles Gelatt und Mario Vecchi die stochastische globale Optimierung mittels der **Simulated-Annealing**-Methode mit einer Metropolis-Übergangswahrscheinlichkeit ![](images/image164.png) vor (Nr. 82\)144, und Andrew Barto, Richard Sutton sowie Charles Anderson veröffentlichten in *IEEE TSMC* die neuronale **Actor–Critic**-Architektur anhand der Aufgabe des Stabbalancierens (inverses Pendel) (Nr. 83\)144.

## **1984**

**Domänen:** Grundlagen Loops Diffusion  
Im November 1984 veröffentlichte Leslie Valiant in *Communications of the ACM* den Artikel *„A Theory of the Learnable“* (Nr. 84\)146, der das rigorose berechnungstheoretisch-statistische Fundament des **Probably Approximately Correct Learning (PAC Learning)** legte: eine Formalisierung der Stichproben- und Rechenkomplexität zum Erreichen eines Generalisierungsfehlers ![](images/image165.png) mit Konfidenz ![](images/image166.png). Im selben Jahr verallgemeinerte John Hopfield sein Modell auf kontinuierliche dynamische Schaltungen mit einer glatten monotonen Sigmoidfunktion ![](images/image167.png) und einem kontinuierlichen Ljapunow-Funktional (Nr. 85), die Brüder Stuart und Donald Geman führten in *IEEE TPAMI* das **Gibbs-Sampling** auf Markov-Zufallsfeldern mit der Gibbs-Verteilung ![](images/image168.png) zur bayesschen Restaurierung verrauschter Bilder ein (Nr. 86), und Teuvo Kohonen gab die erweiterte Monographie *„Self-Organization and Associative Memory“* heraus (Nr. 87).

## **1985**

**Domänen:** Grundlagen Speicher Diffusion  
1985 veröffentlichten David Ackley, Geoffrey Hinton und Terrence Sejnowski in *Cognitive Science* den Trainingsalgorithmus für **Boltzmann-Maschinen** (Nr. 88\)146 – stochastische energiebasierte Netze mit *latenten Variablen* ![](images/image169.png), welche die Verteilung sichtbarer Vektoren ![](images/image170.png) durch Marginalisierung ![](images/image171.png) modellieren. Der Gradient der Kullback-Leibler-Divergenz bezüglich eines symmetrischen Gewichts ![](images/image172.png) reduzierte sich auf eine Differenz paarweiser Korrelationen in zwei thermodynamischen Regimen:  
![](images/image173.png)  
Obwohl langwieriges MCMC-Annealing die Größe vollständig vernetzter Boltzmann-Maschinen begrenzte, war dies die erste theoretisch rigorose Demonstration des Lernens tiefer verteilter Repräsentationen in generativen Netzen150. Im selben Jahr 1985 veröffentlichten Yann LeCun auf der Konferenz *Cognitiva 85* in Paris (Nr. 89\) und David Parker in einem MIT-Bericht, *„Learning-Logic“* (Nr. 90\), unabhängig voneinander Verfahren der Gradienten-Backpropagation für mehrschichtige Netze, und David Rumelhart sowie David Zipser systematisierten das kompetitive Feature-Clustering (Nr. 91).

## **1986**

**Domänen:** Grundlagen Loops Optimierung  
Im Oktober 1986 veröffentlichten David Rumelhart, Geoffrey Hinton und Ronald Williams in *Nature* den berühmten Artikel *„Learning Representations by Back-Propagating Errors“* (Nr. 92), zeitgleich mit dem Erscheinen des zweibändigen Grundlagenwerks der PDP-Gruppe, *„Parallel Distributed Processing“* (MIT Press, Nr. 93\)7. Die Autoren zeigten, dass ein mehrschichtiges Perzeptron (MLP) mit glatten Aktivierungsfunktionen ![](images/image174.png), trainiert durch rekursive Propagation des Sensitivitätsvektors:  
![](images/image175.png)  
nichttriviale semantische Repräsentationen in den Zwischenschichten aufbaut und nichtlinear separierbare Prädikate löst151. In derselben PDP-Ausgabe führte Paul Smolensky das bipartite Energienetz ohne Intra-Schicht-Verbindungen ein, das **Harmonium** – mathematisch äquivalent zur **eingeschränkten Boltzmann-Maschine (RBM)** mit exakter einstufiger bedingter Inferenz ![](images/image176.png) (Nr. 94); Michael Jordan schlug ein rekurrentes Netz mit Rückkopplung vom Ausgang in einen Kontextzustandsvektor ![](images/image177.png) vor (**Jordan-RNN**, Nr. 95); und Terrence Sejnowski sowie Charles Rosenberg demonstrierten den phonemischen Transkriptionssynthesizer für englischen Text **NETtalk** (Nr. 96).

## **1987**

**Domänen:** STT Loops Encoder  
1987 schufen Alexander Waibel, Toshiyuki Hanazawa, Geoffrey Hinton, Kiyohiro Shikano und Kevin Lang das **Time-Delay Neural Network (TDNN)** zur Erkennung von Sprachphonemen (Nr. 97\)87 – das erste eindimensionale Faltungsnetz entlang der Zeitachse mit geteilten Gewichten, invariant gegenüber Verschiebungen akustischer Formanten und trainierbar mittels Backpropagation. Im selben Jahr veröffentlichten Geoffrey Hinton und David Plaut die Arbeit *„Using Fast Weights to Deblur Old Memories“* (Nr. 98\)45, in der jede Verbindung mit einem Paar aus einem langsamen Langzeitgewicht und einem schnell abklingenden Kontextgewicht (**Fast Weights**) ausgestattet wird – eine direkte konzeptionelle Quelle moderner Schichten der linearen Attention und des Test-Time Trainings (TTT und Titans). Parallel dazu schlug Dana Ballard auf der AAAI-Konferenz das modulare schichtweise Vortraining tiefer Hierarchien mit einem **Stapel von Autoencodern** vor (Nr. 99), Gail Carpenter und Stephen Grossberg formalisierten die adaptive Resonanzarchitektur **ART 1** (Nr. 100\)110, und Fernando Pineda leitete in *Physical Review Letters* die kontinuierliche Backpropagation von Gradienten für Fixpunkte rekurrenter Attraktoren ![](images/image178.png) her (**Recurrent Backpropagation**, Nr. 101\) – ein analytischer Vorläufer der Gleichgewichtsnetze DEQ.

## **1988**

**Domänen:** Encoder Optimierung Loops  
1988 veröffentlichten Wei Zhang und Koautoren das erste **zweidimensionale verschiebungsinvariante Faltungsnetz (Shift-Invariant 2D CNN)** für die Zeichenerkennung, das direkt mit der Backpropagation-Methode trainiert wurde (Nr. 102\)20. David Broomhead und David Lowe führten in *Complex Systems* **Radiale-Basisfunktionen-Netze (RBF Networks)** ![](images/image179.png) ein (Nr. 103). In der Lerntheorie veröffentlichte Richard Sutton in der Zeitschrift *Machine Learning* die grundlegende Arbeit zum **Temporal-Difference-Lernen TD(![](images/image180.png))** (Nr. 104\)152, das die Parameter des Prädiktors anhand des Bellman-Residuums ![](images/image181.png) vor Ende der Episode aktualisiert. Gleichzeitig bewiesen Hervé Bourlard und Yves Kamp, dass ein linearer Autoencoder mit einem engen Bottleneck der Dimension ![](images/image182.png) einen orthogonalen Projektor auf die Haupt-Singulärunterräume der SVD lernt (Nr. 105), und Bart Kosko führte den bidirektionalen heteroassoziativen Speicher **BAM** ein (Nr. 106).

## **1989**

**Domänen:** Encoder Grundlagen Optimierung Loops  
1989 veröffentlichten Yann LeCun, Bernhard Boser, John Denker, Donnie Henderson, Richard Howard, Wayne Hubbard und Lawrence Jackel in *Neural Computation* den Artikel *„Backpropagation Applied to Handwritten Zip Code Recognition“* (Nr. 107\)87, in dem sie ein tiefes Faltungsnetz mit geteilten 5×5-Filtern und Subsampling (Stride 2\) direkt auf normierten Pixeln handgeschriebener USPS-Postleitzahlen trainierten und eine deutliche Verbesserung der Generalisierung durch räumliche Gewichtsteilung demonstrierten. Im selben Jahr bewiesen George Cybenko (Nr. 108\) sowie unabhängig davon Kurt Hornik, Maxwell Stinchcombe und Halbert White (Nr. 109\) das **universelle Approximationstheorem** für stetige Funktionen auf kompakten Mengen durch zweischichtige Perzeptrons mit nicht-polynomialer Aktivierung. Das Jahr war zudem geprägt durch den Online-Trainingsalgorithmus für rekurrente Netze **RTRL** von Ronald Williams und David Zipser (Nr. 110), die Entwicklung von **Q-Learning** in der Dissertation von Christopher Watkins (Nr. 111), das speicherbegrenzte Verfahren **L-BFGS** von Dong Liu und Jorge Nocedal (Nr. 112\)153 sowie die probabilistische Interpretation der **Softmax**-Funktion durch John Bridle (Nr. 113).

## **1990**

**Domänen:** Loops Optimierung Grundlagen  
1990 veröffentlichte Jeffrey Elman in *Cognitive Science* den Artikel *„Finding Structure in Time“* (Nr. 114\)154, der das **einfache rekurrente Netz (Simple RNN / Elman-Netz)** ![](images/image183.png) zum Basiswerkzeug der Sequenzmodellierung machte und die spontane Herausbildung syntaktisch-semantischer Cluster im versteckten Raum bei der Vorhersage des nächsten Wortes zeigte. Paul Werbos hielt in den *Proceedings of the IEEE* die allgemeine Formulierung von **Backpropagation Through Time (BPTT)** durch schrittweises Entrollen des Graphen fest (Nr. 115). Auf der NIPS-Konferenz stellten Yann LeCun, John Denker und Sara Solla das Verfahren zweiter Ordnung zum spärlichen Gewichts-Pruning **Optimal Brain Damage (OBD)** auf Basis der Diagonale der Hesse-Matrix ![](images/image184.png) vor (Nr. 116\) – ein direkter Vorläufer moderner LLM-Kompressionsalgorithmen. Parallel dazu schlug Jürgen Schmidhuber ein Minimax-Spiel zweier Netze im Rahmen von **adversarieller künstlicher Neugier** vor (Nr. 117\)7, und Lars Hansen sowie Peter Salamon begründeten die Reduktion der Fehlervarianz in **neuronalen Netz-Ensembles** (Nr. 118).

## **1991**

**Domänen:** MoE Loops Attention/LLM Grundlagen  
1991 wurden drei grundlegende Mechanismen angelegt, welche die Architektur der Flaggschiff-Modelle der Jahre 2024–2027 bestimmen. Robert Jacobs, Michael Jordan, Steven Nowlan und Geoffrey Hinton veröffentlichten in *Neural Computation* den Artikel *„Adaptive Mixtures of Local Experts“* (das **erste MoE**, Nr. 119\)156. Indem sie die Mittelung des quadratischen Fehlers durch die Maximierung der Log-Likelihood eines Gauß-Mischmodells ersetzten, das durch ein Gating-Netz ![](images/image185.png) gesteuert wird:  
![](images/image186.png)  
erreichten die Autoren eine kompetitive Spezialisierung der Experten ![](images/image187.png) auf unterschiedliche Regionen des Eingaberaums, da den Gradienten überwiegend jener Experte erhält, der die größte A-posteriori-Verantwortlichkeit für das Beispiel trägt.  
Im Juni desselben Jahres 1991 verteidigte Sepp Hochreiter unter der Betreuung von Jürgen Schmidhuber eine Diplomarbeit (Nr. 120\)7, die erstmals eine rigorose Analyse des **Verschwindens und Explodierens von Gradienten** in tiefen und rekurrenten Netzen über das Produkt von Jacobi-Matrizen ![](images/image188.png) lieferte. Und im Frühjahr 1991 schlug Schmidhuber die Architektur der **Fast Weight Programmers** vor (Nr. 121; Zeitschriftenpublikation 1992\)7, bei der ein langsames Netz dynamisch Key- und Value-Vektoren für das additive Überschreiben der Fast-Weight-Matrix ![](images/image189.png) sowie für das Auslesen ![](images/image190.png) erzeugt – eine Konstruktion, die mathematisch isomorph zu unnormierter linearer Self-Attention ist22. Abgerundet wurde das Jahr durch Mark Kramers fünfschichtige nichtlineare Autoencoder (Nr. 122\) sowie das klassische Lehrbuch zur statistischen Mechanik neuronaler Netze von Hertz, Krogh und Palmer (Nr. 123).

## **1992**

**Domänen:** Optimierung Loops Grundlagen  
1992 veröffentlichte Ronald Williams in *Machine Learning* den **REINFORCE**-Policy-Gradient-Schätzer mit subtrahierter Baseline ![](images/image191.png) zur Varianzreduktion (Nr. 124):  
![](images/image192.png)  
der zur direkten Grundlage für die Optimierung von Reasoning-Sprachmodellen mittels PPO- und GRPO-Verfahren wurde53. Gleichzeitig stellte Jürgen Schmidhuber in *Neural Computation* den **neuronalen History-Kompressor** vor (Nr. 125\)22 – ein hierarchisches selbstüberwachtes Vortraining von RNNs, das an die obere Ebene nur unvorhersagbare („überraschende“) Token weiterleitet, gefolgt von der Kompression („Destillation“) eines tiefen Teacher-Netzes in ein kompaktes Student-Netz7. Boris Poljak und Anatoli Judizki bewiesen die asymptotische Optimalität der **Mittelung der SGD-Gewichtstrajektorie** ![](images/image193.png) (Nr. 126\) – die theoretische Basis von EMA-Targets in DINO, JEPA und Diffusion; Anders Krogh und John Hertz begründeten die Regularisierung durch Gewichtsabnahme (**Weight Decay**, Nr. 127); und Boser, Guyon und Vapnik kombinierten auf der COLT den Hyperebenen-Margin mit dem Kernel-Trick (Nr. 128).

## **1993**

**Domänen:** Encoder Grundlagen Optimierung  
1993 präsentierten Jane Bromley, Isabelle Guyon, Yann LeCun und Koautoren auf der NIPS **siamesische neuronale Netze (Siamese Networks)** (Nr. 129): Zwei identische Convolutional-Türme mit geteilten Gewichten bilden ein Eingabepaar in einen gemeinsamen metrischen Raum der Kosinus-Ähnlichkeit ab – das Paradigma, das allen modernen kontrastiven Encodern (CLIP, SigLIP, Dense Retrieval) zugrunde liegt. Auf der COLT-Konferenz formulierten Geoffrey Hinton und Drew van Camp das Prinzip der minimalen Beschreibungslänge von Gewichten durch Minimierung der variationellen freien Energie ![](images/image194.png) (**variationelle bayessche Inferenz in neuronalen Netzen**, Nr. 130), was das ELBO-Funktional vorwegnahm. Im selben Jahr bewies Andrew Barron, dass die Approximationsrate ![](images/image195.png) eines zweischichtigen Netzes für Funktionen mit beschränkter Fourier-Spektralnorm unabhängig von der Dimension des Raumes ![](images/image104.png) ist (Nr. 131), und Babak Hassibi sowie David Stork verallgemeinerten das Hesse-Matrix-Pruning auf den vollständigen nicht-diagonalen **Optimal Brain Surgeon (OBS)** (Nr. 132\) – die mathematische Grundlage moderner LLM-Gewichtsquantisierer (GPTQ).

## **1994**

**Domänen:** Loops MoE Optimierung  
1994 veröffentlichten Yoshua Bengio, Patrice Simard und Paolo Frasconi in *IEEE Transactions on Neural Networks* das rigorose Theorem *„Learning Long-Term Dependencies with Gradient Descent is Difficult“* (Nr. 133), das einen fundamentalen Konflikt nichtlinearer dynamischer Systeme beweist: Die rauschrobuste Speicherung eines Bits in einem hyperbolischen Attraktor erfordert Eigenwerte der Jacobi-Matrix ![](images/image196.png), was automatisch einen exponentiellen Abfall des Fehlergradienten über die Zeit verursacht. Im selben Jahr verallgemeinerten Michael Jordan und Robert Jacobs das Mixture of Experts auf das baumstrukturierte **hierarchische Mixture of Experts (HME)** mit schnellem EM-Training (Nr. 134), Barak Pearlmutter leitete den Differentialoperator ![](images/image197.png) für die exakte Hesse-Matrix-Vektor-Multiplikation in ![](images/image198.png) Operationen ohne Speicherung der Matrix zweiter Ableitungen her (Nr. 135), und die erste Auflage von Simon Haykins Grundlagenkurs *„Neural Networks: A Comprehensive Foundation“* (Nr. 136) erschien.

## **1995**

**Domänen:** Grundlagen Diffusion Encoder  
Im Mai 1995 veröffentlichten Geoffrey Hinton, Peter Dayan, Brendan Frey und Radford Neal in *Science* die Architektur der **Helmholtz-Maschine** und den zweiphasigen **Wake–Sleep**-Algorithmus (Nr. 137), der ein gerichtetes generatives Modell ![](images/image199.png) mit einem schnellen Erkennungs-Inferenznetz ![](images/image200.png) koppelt – ein direkter struktureller Vorläufer des Variational Autoencoders. Anthony Bell und Terrence Sejnowski schufen den Algorithmus zur blinden Signaltrennung **InfoMax ICA** durch Maximierung der Entropie einer nichtlinearen Ausgabe (Nr. 138); Corinna Cortes und Vladimir Vapnik führten den Soft-Margin-Klassifikator **Support-Vector Networks** ein (Nr. 139\)149; Yann LeCun und Yoshua Bengio systematisierten 1D/2D-Faltungsarchitekturen für Sprache und Bilder (Nr. 140); und Christopher Bishop veröffentlichte die klassische Monographie *„Neural Networks for Pattern Recognition“* (Oxford University Press, Nr. 141\)88, welche die bayessche und probabilistische Behandlung von Verlustfunktionen und Regularisierung etablierte.

## **1996**

**Domänen:** Encoder Grundlagen Loops  
Im Juni 1996 zeigten Bruno Olshausen und David Field in der Zeitschrift *Nature* (*„Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images“*, Nr. 142), dass die Minimierung des quadratischen Rekonstruktionsfehlers natürlicher Bilder mit einem übervollständigen Wörterbuch und einer ![](images/image137.png)\-Sparsamkeitsstrafe ![](images/image201.png) spontan lokalisierte orientierte Gabor-Wavelets formt – die mathematische Basis sowohl des Sparse Coding als auch moderner Sparse Autoencoder (SAE) für die LLM-Interpretierbarkeit. Im selben Jahr bewies Radford Neal in der Monographie *„Bayesian Learning for Neural Networks“* (Nr. 143\) die Konvergenz zufällig initialisierter neuronaler Netze unendlicher Breite (![](images/image202.png)) gegen **Gaußprozesse (NNGP)**, Christoph Goller und Andreas Küchler führten Backpropagation durch azyklische Graphen und Syntaxbäume ein (Nr. 144), und Brian Ripleys Buch *„Pattern Recognition and Neural Networks“* (Nr. 145) erschien.

## **1997**

**Domänen:** Loops Speicher Optimierung  
Im November 1997 veröffentlichten Sepp Hochreiter und Jürgen Schmidhuber in *Neural Computation* die Architektur **Long Short-Term Memory (LSTM)** (Nr. 146\)7. Um verschwindende Gradienten zu überwinden, ersetzten die Autoren die kontrahierende nichtlineare Zustandstransformation durch ein lineares **Constant Error Carousel (CEC)** ![](images/image203.png) mit einer Einheits-Jacobi-Matrix über die Zeit und schützten Schreiben und Lesen durch multiplikative Eingangs- (![](images/image204.png)) und Ausgangsgates (![](images/image205.png)):  
![](images/image206.png)  
Im selben Jahr 1997 schufen Mike Schuster und Kuldip Paliwal in *IEEE TSP* **bidirektionale rekurrente Netze (BiRNN)** (Nr. 147), die Vorwärts- und Rückwärts-Zeitentrollungen für eine vollständige Kontextkodierung kombinieren; Hochreiter und Schmidhuber führten das Kriterium der Suche nach **flachen Minima (Flat Minima)** geringer Hesse-Krümmung zur Verbesserung der Generalisierung ein (Nr. 148); und Yoav Freund sowie Robert Schapire veröffentlichten den gewichteten Boosting-Algorithmus **AdaBoost** (Nr. 149).

## **1998**

**Domänen:** Encoder Optimierung Grundlagen  
Im November 1998 veröffentlichten Yann LeCun, Léon Bottou, Yoshua Bengio und Patrick Haffner in den *Proceedings of the IEEE* die monumentale Arbeit *„Gradient-Based Learning Applied to Document Recognition“* (Nr. 150), die das 7-schichtige Faltungsnetz **LeNet-5** (0,8 % Fehler auf dem MNIST-Datensatz) und die global trainierbaren **Graph Transformer Networks (GTN)** zum Lesen mehrzeichiger Dokumente ohne vorherige Segmentierung als Referenz festschrieb, ergänzt durch den Praxisleitfaden zur Aktivierungsskalierung und Initialisierung *„Efficient BackProp“* (Nr. 151). Gleichzeitig leitete Shun'ichi Amari in *Neural Computation* den **natürlichen Gradienten (Natural Gradient)** ![](images/image207.png) in der Riemannschen Metrik der Fisher-Informationsmatrix ![](images/image208.png) her (Nr. 152\)159 – die parametrisierungsinvariante Grundlage der Algorithmen zweiter Ordnung K-FAC, Shampoo, SOAP sowie der Trust Regions von PPO160. Im selben Jahr erschienen die klassischen Monographien von Richard Sutton und Andrew Barto über bestärkendes Lernen (Nr. 153\)152 sowie von Vladimir Vapnik, *„Statistical Learning Theory“* (Nr. 154\)99.

## **1999**

**Domänen:** Loops Speicher Grundlagen  
In kontinuierlichen Datenströmen ohne Reset-Marker sättigte die lineare Speicherzelle ![](images/image209.png) des ursprünglichen LSTM von 1997 unbegrenzt. Felix Gers, Jürgen Schmidhuber und Fred Cummins lösten dieses Problem auf der Konferenz ICANN 1999 (Nr. 155\)155 durch die Einführung des multiplikativen **Forget Gate** ![](images/image210.png), das es der Zelle ermöglichte, veralteten Zustand dynamisch zu löschen. Bemerkenswerterweise reproduzierte der Übergang vom linearen DeltaNet zu **Gated DeltaNet** und **KDA** in den Jahren 2024–2025 exakt dieselbe mathematische Idee, einen eingabeabhängigen Abklingfaktor ![](images/image211.png) vor den Matrixspeicher zu setzen24. Im selben Jahr veröffentlichten Daniel Lee und Sebastian Seung in *Nature* die **nichtnegative Matrixfaktorisierung (NMF)** (Nr. 156), womit sie zeigten, dass das Verbot gegenseitiger Subtraktion von Merkmalen bei ![](images/image212.png) interpretierbare additive Komponenten extrahiert (ein Prinzip, das 2025 in die nichtnegativen Projektionen ![](images/image213.png) der DeepSeek-Architektur **mHC** übertragen wurde2), und Ning Qian lieferte eine exakte Spektralanalyse des Momentums beim Gradientenabstieg (Nr. 157).

## **2000**

**Domänen:** Loops Speicher Grundlagen  
2000 veröffentlichten Gers, Schmidhuber und Cummins die vollständige Zeitschriftenfassung des **LSTM mit Forget Gate** in *Neural Computation* (Nr. 158\) und ergänzten es um **Peephole Connections** vom Zellzustand ![](images/image214.png) direkt zu den Gates für das präzise Zählen von Zeitintervallen (Nr. 159):  
![](images/image215.png)  
Auf der NIPS-2000-Konferenz führten Charles Dugas, Yoshua Bengio und Koautoren die glatte, strikt positive Aktivierungsfunktion **Softplus** ![](images/image216.png) ein (Nr. 160\)161, die Stammfunktion der logistischen Sigmoidfunktion, die in modernen SSMs (Mamba-1/2/3) und Delta-Netzen der Standard-Parametrisierer der Diskretisierungsschrittweite ![](images/image217.png) ist24. Gleichzeitig brachte die Zeitschrift *Science* die geometrischen Algorithmen zur nichtlinearen Entfaltung von Datenmannigfaltigkeiten, **Isomap** von Tenenbaum et al. (Nr. 161\) und **LLE** von Roweis und Saul (Nr. 162).

## **2001**

**Domänen:** Loops Encoder Grundlagen  
2001 präsentierte Herbert Jaeger das Konzept des Reservoir Computing in einem Bericht über **Echo State Networks (ESN)** (Nr. 163): Ein großes festes rekurrentes Reservoir mit Spektralradius ![](images/image218.png) projiziert die Eingabehistorie nichtlinear in einen hochdimensionalen Zustand ![](images/image219.png), auf dessen Basis lediglich die Ausgabematrix mittels linearer Regression ohne BPTT trainiert wird. Auf der ICML-2001-Konferenz führten John Lafferty, Andrew McCallum und Fernando Pereira **Conditional Random Fields (CRF)** ein (Nr. 164), welche die Wahrscheinlichkeiten der gesamten Ausgabesequenz ![](images/image220.png) global normieren und den Label-Bias lokal normierter Markov-Modelle beseitigten. Im selben Jahr erschien die erste Auflage der grundlegenden statistischen Monographie von Hastie, Tibshirani und Friedman, *„The Elements of Statistical Learning“* (Nr. 165).
## **2002**

**Domänen:** Diffusion Grundlagen Loops  
Im Jahr 2002 veröffentlichte Geoffrey Hinton in *Neural Computation* den Algorithmus der **kontrastiven Divergenz (![](images/image2.png)\-stufige Contrastive Divergence, CD\-![](images/image2.png))** (Nr. 166\)142, der das Training energiebasierter Modelle und von RBMs radikal beschleunigte: Anstelle einer langwierigen Konvergenz einer Markow-Kette zur modellierten Gleichgewichtsdichte wird die negative Phase des Gradienten mit nur ![](images/image221.png) Gibbs-Sampling-Schritt approximiert, ausgehend von einem realen Datenvektor. Wolfgang Maass, Thomas Natschläger und Henry Markram präsentierten das spikende Analogon zu Reservoir-Netzwerken — **Liquid State Machines (LSM)** (Nr. 167); Michael Collins verallgemeinerte auf der EMNLP das Perzeptron und das Theorem von Novikoff auf strukturierte Sequenzvorhersage-Aufgaben mit Viterbi-Dekodierung (Nr. 168); und Ronan Collobert, Samy Bengio sowie Johnny Mariéthoz veröffentlichten die offene modulare C++-Bibliothek **Torch** (Nr. 169), die zum Vorläufer des modernen PyTorch wurde.

## **2003**

**Domänen:** Grundlagen Attention/LLM Encoder  
Im Jahr 2003 veröffentlichten Yoshua Bengio, Réjean Ducharme, Pascal Vincent und Christian Jauvin in *JMLR* das Paper *"A Neural Probabilistic Language Model"* (Nr. 170), das die diskreten Häufigkeitszählungen von ![](images/image53.png)\-Grammen durch eine trainierbare Matrix aus **dichten Wort-Embeddings** ![](images/image222.png) und ein glattes Perzeptron über ein konkateniertes Fenster vorangehender Token ![](images/image223.png) ersetzte:  
![](images/image224.png)  
Das gemeinsame Training der Embeddings und der versteckten Schicht übertrug Wahrscheinlichkeitsmasse auf semantisch nahe Wortkombinationen, die im Korpus niemals wörtlich aufgetreten waren, und ebnete damit den direkten Weg zu modernen LLMs. Im selben Jahr führten Patrice Simard, Dave Steinkraus und John Platt auf der ICDAR elastische Datenverzerrungen ein und standardisierten einfache Faltungspraktiken (0,4 % Fehlerrate auf MNIST, Nr. 171), und David MacKay veröffentlichte das Grundlagenwerk *"Information Theory, Inference, and Learning Algorithms"* (Nr. 172).

## **2004**

**Domänen:** Optimierung Grundlagen  
Im Jahr 2004 veröffentlichten Kyoung-Su Oh und Keechul Jung in *Pattern Recognition* das Paper *"GPU Implementation of Neural Networks"* (Nr. 173), das die Matrixmultiplikationen eines vollständig verbundenen neuronalen Netzes erstmals auf die Pixel-Shader-Pipeline einer Grafikkarte (ATI Radeon 9700 Pro) übertrug und dabei eine **20-fache Beschleunigung** gegenüber dem Hauptprozessor erzielte7. Auf der Konferenz ICML 2004 bewies Andrew Ng streng mathematisch, dass bei Vorhandensein einer exponentiellen Anzahl von Rauschmerkmalen die Stichprobenkomplexität der ![](images/image137.png)\-Regularisierung nur logarithmisch ![](images/image225.png) wächst, während sie bei rotationsinvarianten Verfahren mit einer ![](images/image226.png)\-Strafe linear ![](images/image227.png) ansteigt (Nr. 174). Auf der NIPS erweiterten Max Welling, Michal Rosen-Zvi und Geoffrey Hinton die RBM-Architektur auf kontinuierliche Verteilungen der Exponentialfamilie (**Exponential Family Harmoniums**, Nr. 175\)162.

## **2005**

**Domänen:** Diffusion STT Encoder Grundlagen  
Im Jahr 2005 veröffentlichte Aapo Hyvärinen in *JMLR* das Verfahren des **Score Matching** (Nr. 176\)161, das es ermöglichte, unnormierte energiebasierte Dichten ![](images/image228.png) ohne Berechnung der Zustandssumme ![](images/image229.png) zu trainieren, indem die Diskrepanz der Gradienten der Log-Dichte bezüglich des Datenvektors ![](images/image230.png) minimiert wird (wobei das unbekannte ![](images/image231.png) durch partielle Integration eliminiert wird):  
![](images/image232.png)  
Im selben Jahr kombinierten Alex Graves und Jürgen Schmidhuber das gegatete LSTM mit bidirektionaler zeitlicher Entrollung (**BiLSTM**) und vollständiger Backpropagation durch die Gates zur Phonemklassifikation von Sprache (Nr. 177); Sumit Chopra, Raia Hadsell und Yann LeCun führten auf der CVPR die metrische Verlustfunktion **Contrastive Loss** ein (Nr. 178); Marco Gori, Gabriele Monfardini und Franco Scarselli schlugen die erste Formulierung von **Graph Neural Networks (GNN)** vor (Nr. 179); und Frederic Morin sowie Yoshua Bengio beschleunigten die Ausgabeschicht von Sprachmodellen von ![](images/image233.png) auf ![](images/image234.png) mittels **hierarchischem Softmax** über einen binären Wortbaum (Nr. 180).

## **2006**

**Domänen:** STT Grundlagen Encoder  
Auf der Konferenz ICML 2006 stellten Alex Graves, Santiago Fernández, Faustino Gomez und Jürgen Schmidhuber den Mechanismus der **Connectionist Temporal Classification (CTC)** vor (Nr. 181), der die Sprach- und Handschrifterkennung von der Notwendigkeit einer Frame-für-Frame-Phonemannotation befreite. Durch Erweiterung des Alphabets um ein Leersymbol ![](images/image235.png) (Blank) und Einführung eines Operators, der Wiederholungen und Blanks zusammenfasst ![](images/image236.png), berechnet CTC die exakte Wahrscheinlichkeit der Zieltranskription ![](images/image237.png) durch Summation über alle zulässigen Alignment-Pfade der Länge ![](images/image6.png) mithilfe eines Forward-Backward-Verfahrens der dynamischen Programmierung in ![](images/image238.png):  
![](images/image239.png)  
Zur selben Zeit veröffentlichten Geoffrey Hinton, Simon Osindero und Yee-Whye Teh das schichtweise Vortraining von **Deep Belief Nets** aus einem Stapel von RBMs (Nr. 182\)142, und Hinton sowie Ruslan Salakhutdinov demonstrierten in der Fachzeitschrift *Science* die nichtlineare Datenkompression durch tiefe Autoencoder mit Feinabstimmung über Backpropagation (Nr. 183), womit tiefe Netze wieder ins Zentrum der wissenschaftlichen Aufmerksamkeit rückten. Abgeschlossen wurde das Jahr durch einen grundlegenden Überblick über energiebasierte Modelle von Yann LeCun und Koautoren (Nr. 184\) sowie das klassische Lehrbuch von Christopher Bishop, *"Pattern Recognition and Machine Learning"* (Nr. 185\)164.

## **2007**

**Domänen:** Grundlagen Optimierung Encoder  
Im Jahr 2007 zeigten Yoshua Bengio, Pascal Lamblin, Dan Popovici und Hugo Larochelle auf der NIPS (*"Greedy Layer-Wise Training of Deep Networks"*, Nr. 186\)163, dass ein gieriges schichtweises Vortraining deterministischer Autoencoder tiefe Netze ebenso erfolgreich initialisiert wie stochastische RBMs. Auf derselben Konferenz veröffentlichten Léon Bottou und Olivier Bousquet die Arbeit *"The Tradeoffs of Large Scale Learning"* (Nr. 187), in der sie bewiesen, dass bei einem festen Rechenzeitbudget im Regime großer Stichproben der einfache stochastische Gradientenabstieg erster Ordnung (SGD) das erwartete Generalisierungsrisiko asymptotisch effizienter minimiert als rechenintensive Optimierer zweiter Ordnung. Andriy Mnih und Geoffrey Hinton führten das **Log-Bilinear Language Model** ein (Nr. 188), und Ruslan Salakhutdinov, Andriy Mnih sowie Geoffrey Hinton wandten RBMs auf das Empfehlungs-Filtering im Stil der Matrixfaktorisierung beim Netflix Prize an (Nr. 189).

## **2008**

**Domänen:** Encoder Diffusion Attention/LLM  
Auf der Konferenz ICML 2008 präsentierten Pascal Vincent, Hugo Larochelle, Yoshua Bengio und Pierre-Antoine Manzagol **Denoising Autoencoder (DAE)** (Nr. 190\)161: Der Eingabevektor wird gezielt durch zufälliges Nullsetzen von Komponenten (Maskierung) oder durch Gaußsches Rauschen ![](images/image240.png) korrumpiert, und das Netz wird darauf trainiert, den verrauschten Punkt zurück auf die Mannigfaltigkeit der sauberen Daten ![](images/image241.png) zu projizieren165. Dieser einfache Ersatz der Identitätsrekonstruktion durch Entrauschung wurde zu einer direkten konzeptionellen Brücke sowohl zur maskierten Sprachmodellierung (BERT, LLaDA) als auch zum Diffusions-Score-Matching. Auf derselben ICML trainierten Ronan Collobert und Jason Weston eine einzige Faltungsarchitektur mit auf Wikipedia vortrainierten Wort-Embeddings, um sechs NLP-Aufgaben gemeinsam ohne manuelles Feature-Engineering zu lösen (Nr. 191), und Laurens van der Maaten sowie Geoffrey Hinton stellten in *JMLR* den Algorithmus zur Visualisierung von Mannigfaltigkeiten **t-SNE** vor (Nr. 192).

## **2009**

**Domänen:** Encoder Optimierung Grundlagen  
Im Jahr 2009 trafen drei Ereignisse zusammen, die die Skalierung des modernen Deep Learning vorbereiteten. Jia Deng, Fei-Fei Li und Koautoren stellten auf der CVPR den hierarchischen Korpus **ImageNet** vor (mehr als 14 Millionen annotierte Bilder, Nr. 193\)167; Rajat Raina, Anand Madhavan und Andrew Ng trainierten auf der ICML tiefe Netze mit 100 Millionen Parametern auf den programmierbaren Kernen einer **CUDA-GPU** mit einer **70-fachen Beschleunigung** gegenüber Mehrkern-CPUs (Nr. 194); und Yoshua Bengio, Jérôme Louradour, Ronan Collobert sowie Jason Weston formalisierten das **Curriculum Learning** (Nr. 195\) — die schrittweise Steigerung der Schwierigkeit und Länge von Trainingsbeispielen, was zu einer obligatorischen Phase des progressiven Trainings für langen Kontext und hohe Auflösung in allen modernen LLMs und Videogeneratoren wurde59. Im selben Jahr entwickelten Salakhutdinov und Hinton **Deep Boltzmann Machines (DBM)** mit bidirektionalen Verbindungen zwischen den Schichten (Nr. 196), und Franco Scarselli et al. wiesen die mathematische Konvergenz von **GNN**-Graphnetzwerken in *IEEE TNN* nach (Nr. 197).

## **2010**

**Domänen:** Grundlagen Optimierung Loops  
Im Jahr 2010 wurden die Haupthindernisse für das Training tiefer Feedforward-Netze von Grund auf ohne schichtweises Vortraining beseitigt. Xavier Glorot und Yoshua Bengio zeigten auf der AISTATS-Konferenz (Nr. 198\), dass zur gleichzeitigen Erhaltung der Signalvarianz im Forward-Pass und der Gradientenvarianz im Backward-Pass die Schichtgewichte mit der **Glorot-Varianz (Xavier-Initialisierung)** initialisiert werden müssen:  
![](images/image242.png)  
Auf der Konferenz ICML 2010 veröffentlichten Vinod Nair und Geoffrey Hinton die Arbeit *"Rectified Linear Units Improve Restricted Boltzmann Machines"* (Nr. 199), die die stückweise lineare Aktivierungsfunktion **ReLU** ![](images/image243.png) mit Einheitsableitung auf der positiven Halbachse in die breite Praxis einführte. Im selben Jahr präsentierten Tomáš Mikolov und Koautoren auf der Interspeech das **Recurrent Neural Network Language Model (RNNLM)** für die Spracherkennung (Nr. 200), Michael Gutmann und Aapo Hyvärinen leiteten die **Noise-Contrastive Estimation (NCE)** her (Nr. 201), James Martens trainierte tiefe Netze ohne Vortraining mit der **Hessian-Free**-Methode zweiter Ordnung (Nr. 202), und der symbolische Tensor-GPU-Compiler für automatische Differenzierung **Theano** von James Bergstra und Bengios Gruppe erschien (Nr. 203).

## **2011**

**Domänen:** Optimierung Diffusion Grundlagen STT  
Im Jahr 2011 veröffentlichten John Duchi, Elad Hazan und Yoram Singer in *JMLR* den adaptiven Optimierer **AdaGrad** (Nr. 204\)168, der die Schrittweite jeder Koordinate durch die Quadratwurzel der akkumulierten Quadratsumme ihrer vergangenen Gradienten ![](images/image244.png) normiert und damit die gesamte Familie adaptiver Optimierungsverfahren für tiefe Netze begründete.  
Im Sommer 2011 veröffentlichte Pascal Vincent in *Neural Computation* das grundlegende theoretische Paper *"A Connection Between Score Matching and Denoising Autoencoders"* (**Denoising Score Matching, DSM**, Nr. 205\)161. Vincent bewies streng mathematisch, dass das Training eines Autoencoders zur Unterdrückung von Gaußschem Rauschen ![](images/image245.png) äquivalent zur Schätzung der Score-Funktion der Parzen-geglätteten Dichte ![](images/image246.png) ist, *ohne zweite Ableitungen der Jacobi-Matrix zu berechnen*166:  
![](images/image247.png)  
Angesichts von ![](images/image248.png) bildet diese Formel den direkten mathematischen Kern aller kontinuierlichen Diffusionsmodelle (NCSN, DDPM, Score SDE)142. Im selben Jahr begründeten Glorot, Bordes und Bengio die Sparsamkeit tiefer ReLU-Netze (Nr. 206), Max Welling und Yee-Whye Teh verbanden den stochastischen Gradienten mit der Langevin-Dynamik in **SGLD** (Nr. 207), Frank Seide, Gang Li und Dong Yu erzielten einen Durchbruch in der industriellen Konversationsspracherkennung mit dem Hybriden **CD-DNN-HMM** (Nr. 208), und Collobert et al. veröffentlichten die zusammenfassende Arbeit *"Natural Language Processing (Almost) from Scratch"* in *JMLR* (Nr. 209).

## **2012**

**Domänen:** Encoder STT Optimierung Loops  
Im Dezember 2012 präsentierten Alex Krizhevsky, Ilya Sutskever und Geoffrey Hinton auf der NIPS das achtschichtige Faltungsnetz **AlexNet** (Nr. 210\)96, das den Top-5-Fehler auf ImageNet ILSVRC-2012 von 26,2 % auf **15,3 %** senkte (Top-1-Genauigkeit 63,3 %). Der Erfolg von AlexNet kombinierte 60 Millionen Parameter, die **ReLU**-Nichtlinearität (die die Konvergenz im Vergleich zu ![](images/image249.png) um das 6-Fache beschleunigte), das stochastische Deaktivieren von Neuronen (**Dropout**) zur Unterdrückung von Feature-Koadaptation (Hinton et al., 2012, Nr. 212\) sowie modellparalleles Training auf zwei NVIDIA GTX 580 Grafikkarten167.  
Zur selben Zeit, im November 2012, veröffentlichte Alex Graves die Architektur **RNN-Transducer (RNN-T)** (Nr. 211), die die Annahme der bedingten Unabhängigkeit der CTC-Ausgaben aufhob, indem ein akustischer Encoder ![](images/image250.png) und ein autoregressives Textvorhersagenetz ![](images/image251.png) in einem gemeinsamen **Joiner**-Netzwerk ![](images/image252.png) mit Marginalisierung über das zweidimensionale Gitter ![](images/image253.png) kombiniert wurden — der Standard aller Streaming-Spracherkennungssysteme bis hin zum modernen TDT170. Im selben Jahr erschienen die gleitende RMS-Schrittweitenskalierung **RMSProp** von Hinton und die dimensionslose Methode **Adadelta** von Matthew Zeiler (Nr. 213), das verteilte Cluster-Framework **DistBelief** von Jeff Dean et al. (Nr. 214), die GPU-CNN-Ensembles von Dan Cireşan, Ueli Meier und Jürgen Schmidhuber mit der ersten übermenschlichen Genauigkeit bei der Verkehrszeichenerkennung (Nr. 215\)155 sowie der Nachweis der Effektivität zufälliger Hyperparametersuche durch Bergstra und Bengio (Nr. 216).

## **2013**

**Domänen:** Encoder Diffusion Grundlagen Optimierung  
Im Dezember 2013 veröffentlichten Diederik Kingma und Max Welling den **Variational Autoencoder (VAE)** (*"Auto-Encoding Variational Bayes"*, Nr. 217; unabhängig davon Danilo Rezende, Shakir Mohamed und Daan Wierstra, Nr. 218), der die variationelle untere Schranke der Likelihood (**ELBO**) maximiert:  
![](images/image254.png)  
Der von den Autoren eingeführte **Reparametrisierungstrick** ![](images/image255.png) verlagerte die Zufälligkeit in externes Rauschen und ermöglichte es, beliebige tiefe probabilistische Encoder mittels gewöhnlicher Backpropagation zu trainieren; genau diese komprimierten VAE-Räume bilden heute das latente Substrat aller Flaggschiff-Generatoren für Bilder, Videos und lange Sprache74.  
Parallel dazu stellten Tomáš Mikolov und Koautoren bei Google die kontrastiven Architekturen **Word2Vec** vor (Skip-Gram und CBOW mit Negative Sampling, Nr. 219), die das Training von Wortvektorrepräsentationen auf Korpora mit Milliarden von Wörtern und linearer semantischer Struktur skalierten. Min Lin, Qiang Chen und Shuicheng Yan führten punktweise 1×1-Faltungen und Global Average Pooling in **Network in Network** ein (Nr. 220), Ian Goodfellow et al. schlugen die **Maxout**-Aktivierung vor (Nr. 221), Volodymyr Mnih und das DeepMind-Team kombinierten ein Faltungsnetz mit Q-Learning und einem Experience-Replay-Puffer in **DQN** für Atari-Spiele (Nr. 222), Andrew Saxe, James McClelland und Surya Ganguli bewiesen die Erhaltung der Singulärwerte der Jacobi-Matrix bei **orthogonaler Initialisierung** tiefer Netze (Nr. 223\)175, und Rie Johnson sowie Tong Zhang führten die Gradientenvarianzreduktion **SVRG** ein (Nr. 224).

## **2014**

**Domänen:** Attention/LLM Loops Diffusion Encoder Optimierung  
Im Jahr 2014 wurden weiche differenzierbare Attention, Generative Adversarial Networks und der wichtigste Optimierer des modernen Deep Learning geboren. Aufbauend auf dem **Seq2Seq**-Modell von Ilya Sutskever, Oriol Vinyals und Quoc Le (Nr. 225), das die Eingabephrase in einen einzelnen festen LSTM-Vektor komprimierte, beseitigten Dzmitry Bahdanau, Kyunghyun Cho und Yoshua Bengio (*"Neural Machine Translation by Jointly Learning to Align and Translate"*, Nr. 226\) den Informationsengpass des festen Vektors, indem sie es dem Decoder in jedem Schritt ![](images/image256.png) ermöglichten, alle versteckten Zustände des Encoders ![](images/image257.png) dynamisch zu gewichten (**additive Attention**):  
![](images/image258.png)  
Im selben Jahr vereinfachten Kyunghyun Cho et al. die gegatete rekurrente Zelle auf zwei Gates in der **GRU** (![](images/image259.png), Nr. 227), und Alex Graves, Greg Wayne sowie Ivo Danihelka statteten ein neuronales Netz mit einem differenzierbaren externen Matrixspeicher in der **Neural Turing Machine (NTM)** aus (Nr. 228). Auf der NIPS 2014 formulierten Ian Goodfellow und Koautoren das Minimax-Spiel zwischen Generator und Diskriminator, das **GAN** (![](images/image260.png), Nr. 229), und im Dezember veröffentlichten Diederik Kingma und Jimmy Ba den **Adam**-Optimierer (Nr. 230), der exponentiell gleitende Schätzungen des ersten und zweiten Moments des Gradienten mit einer Korrektur des Null-Bias kombinierte. In der Computer Vision und bei Embeddings erschienen die Kaskaden schmaler 3×3-Kernel, **VGG**, von Simonyan und Zisserman (Nr. 231\)176, die mehrskaligen **GoogLeNet / Inception**-Blöcke von Szegedy et al. (Nr. 232), die Wort-Kookkurrenzmatrix-Faktorisierung **GloVe** von Pennington et al. (Nr. 233), die Arbeit von Goodfellow et al. über die lineare Natur **adversarialer Störungen (FGSM)** (Nr. 234\) sowie die Bibliothek **Caffe** von Yangqing Jia (Nr. 235).

## **2015**

**Domänen:** Grundlagen Diffusion Encoder Optimierung STT  
Im Jahr 2015 wurde die Barriere der Tiefendegradation von Netzen überwunden und gleichzeitig die thermodynamische Diffusion formuliert. Aufbauend auf den gegateten Schnellpfaden der **Highway Networks** von Rupesh Srivastava, Klaus Greff und Jürgen Schmidhuber (![](images/image261.png), Nr. 236\)7, vereinfachten Kaiming He, Xiangyu Zhang, Shaoqing Ren und Jian Sun die Signalweiterleitung zur reinen Identitätsaddition in **ResNet-152** (Nr. 237; zusammen mit der **Kaiming-Init**-Initialisierung ![](images/image262.png) für ReLU, Nr. 238\)61:  
![](images/image263.png)  
Die additive Einheit ![](images/image264.png) in der Jacobi-Matrix sicherte einen nicht verschwindenden Gradientenfluss durch Hunderte von Schichten und brachte den Sieg bei ILSVRC-2015 mit einem Ensemble-Fehler von 3,57 %34.  
Im selben Jahr führten Sergey Ioffe und Christian Szegedy die **Batch Normalization** ein (Nr. 239\)178; Olaf Ronneberger, Philipp Fischer und Thomas Brox entwickelten die symmetrische konvolutionelle Encoder-Decoder-Architektur mit Skip-Verbindungen räumlicher Feature-Maps, das **U-Net** (Nr. 240\)179; und Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan und Surya Ganguli veröffentlichten auf der ICML 2015 das bahnbrechende Paper *"Deep Unsupervised Learning using Nonequilibrium Thermodynamics"* (Nr. 241), das eine Vorwärts-Markow-Kette der Diffusionsverrauschung ![](images/image265.png) und eine trainierbare Rückwärtskette der generativen Wiederherstellung ![](images/image266.png) einführte. Ergänzt wurde das Jahr durch die temperaturbasierte **Knowledge Distillation** von Hinton, Vinyals und Dean (Nr. 242), die Fisher-Approximation **K-FAC** von Martens und Grosse (Nr. 243), Luongs skalare Attention (Nr. 244), die End-to-End-Spracharchitekturen **LAS** von Chan et al. (Nr. 245\) und **DeepSpeech 2** von Amodei et al. (Nr. 246), die Subwort-Segmentierung **BPE** von Sennrich et al. (Nr. 247\) sowie die Open-Source-Veröffentlichung des Frameworks **TensorFlow** (Nr. 248).

## **2016**

**Domänen:** TTS Loops Grundlagen Optimierung Encoder  
Im Jahr 2016 nahmen die Mechanismen der tokenweisen Normalisierung, adaptiver rekurrenter Schleifen und der autoregressiven Audiosynthese Gestalt an. Jimmy Ba, Jamie Kiros und Geoffrey Hinton schlugen **Layer Normalization (LayerNorm)** vor (Nr. 249), die den Merkmalsvektor jedes einzelnen Tokens unabhängig von der Batch-Größe normiert, und Kaiming He et al. bewiesen, dass die Verlagerung der Normalisierung in den Residualzweig (**Pre-LN ResNet**: ![](images/image267.png), Nr. 250\) einen reinen Identitätsstamm bei einer Tiefe von über 1000 Schichten erhält61. Alex Graves führte den Mechanismus **Adaptive Computation Time (ACT)** ein (Nr. 251\)41, der es einem Netz erlaubt, eine variable erlernbare Anzahl innerer Iterationen über jedes Token unter Steuerung eines Sigmoid-Halte-Gates (Ponder Cost) auszuführen — die direkte Grundlage für adaptive Tiefe im Universal Transformer, Ouro und Huginn41. Dan Hendrycks und Kevin Gimpel schlugen die glatte probabilistische Nichtlinearität **GELU** ![](images/image268.png) vor (Nr. 252).  
In der Sprachsynthese präsentierten Aäron van den Oord und das DeepMind-Team **WaveNet** (Nr. 253\) — einen Stapel kausaler dilatierter 1D-Faltungen mit exponentiellem Wachstum der Dilatation ![](images/image269.png) und gegateten Nichtlinearitäten ![](images/image270.png), der die Wellenformsynthese erstmals nahe an eine natürliche Stimme heranführte. Im selben Jahr schufen Laurent Dinh, Jascha Sohl-Dickstein und Samy Bengio die invertierbaren Normalizing Flows **RealNVP** (Nr. 254); Eric Jang et al. leiteten die differenzierbare kategoriale Relaxation **Gumbel-Softmax** her (Nr. 255\)54; Thomas Kipf und Max Welling formalisierten die spektralen **Graph Convolutional Networks (GCN)** (Nr. 256); Gao Huang et al. stellten **DenseNet** vor (Nr. 257\)180; Ilya Loshchilov und Frank Hutter führten den Kosinus-Lernratenplan **SGDR / Cosine Annealing** ein (Nr. 258); und das klassische Lehrbuch von Goodfellow, Bengio und Courville, *"Deep Learning"* (MIT Press, Nr. 259\)8, erschien.

## **2017**

**Domänen:** Attention/LLM MoE TTS Encoder Optimierung  
Im Juni 2017 veröffentlichten Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan Gomez, Łukasz Kaiser und Illia Polosukhin das Paper *"Attention Is All You Need"* (Nr. 260\)182, das rekurrente Ketten und Faltungen durch die **Transformer**-Architektur auf Basis skalierter Skalarprodukt-Multi-Head-Selbst-Attention (**Multi-Head Attention, MHA**) ersetzte:  
![](images/image271.png)  
Der Faktor ![](images/image272.png) stabilisiert die Varianz der Logits vor dem Softmax, die Signalpfadlänge zwischen beliebigen zwei Positionen der Sequenz wird auf ![](images/image59.png) reduziert, und die vollständige Parallelität über alle ![](images/image6.png) Token während des Trainings bildet sich ideal auf GPU-Tensormultiplikationen ab, zum Preis einer quadratischen Komplexität ![](images/image273.png).  
Im selben Jahr 2017 erschienen fünf weitere Arbeiten, die das Erscheinungsbild moderner multimodaler und spärlicher Systeme prägten. Noam Shazeer und Koautoren stellten auf der ICLR **Sparsely-Gated Mixture-of-Experts** vor (Nr. 261\)184 und skalierten ein Sprachmodell auf 137 Milliarden Parameter mittels spärlichem Routing ![](images/image274.png) mit einer Hilfsstrafe zur Ausbalancierung der Expertenlast. Aäron van den Oord, Oriol Vinyals und Koray Kavukcuoglu entwickelten **VQ-VAE** (Nr. 262) und führten die Vektorquantisierung des latenten Raums in ein diskretes Codebook mit End-to-End-Gradientenschätzung über den Straight-Through Estimator ein — der Basismechanismus aller modernen neuronalen Audiocodecs. Yuxuan Wang et al. (**Tacotron**, Nr. 263\) und Jonathan Shen et al. (**Tacotron 2**, Nr. 264\) konstruierten eine End-to-End-Sprachsynthese „Text ![](images/image275.png) Mel-Spektrogramm ![](images/image275.png) neuronaler Vocoder“. In der Optimierung entkoppelten Ilya Loshchilov und Frank Hutter den Weight Decay vom adaptiven zweiten Moment in **AdamW** (![](images/image276.png), Nr. 265), John Schulman et al. entwickelten den geclippten Surrogat-Policy-Gradienten **PPO** (Nr. 266\)158, und Martin Arjovsky, Soumith Chintala sowie Léon Bottou stabilisierten adversariale Netze mit der Wasserstein-Metrik, **WGAN** (Nr. 267). Das architektonische Arsenal wurde durch die tiefenseparierbaren Faltungen **MobileNets** von Howard et al. (Nr. 268), die Kanal-Attention **SENet** von Hu et al. (Nr. 269), die Aktivierung **Swish / SiLU** ![](images/image277.png) von Ramachandran et al. (Nr. 270\) und die Graph-Attention **GAT** von Veličković et al. (Nr. 271) ergänzt.
## **2018**

**Domänen:** Encoder Attention/LLM Loops TTS Optimierung  
Im Jahr 2018 spaltete sich das Vortraining von Transformern auf großen ungelabelten Korpora in zwei komplementäre Zweige auf. Aufbauend auf den kontextuellen BiLSTM-Repräsentationen von **ELMo** von Matthew Peters et al. (No. 272) präsentierten Alec Radford und Co-Autoren bei OpenAI den autoregressiven kausalen Decoder **GPT-1** (No. 273), und Jacob Devlin, Ming-Wei Chang, Kenton Lee sowie Kristina Toutanova bei Google entwickelten den tiefen bidirektionalen Encoder **BERT** (No. 274\)186, der darauf trainiert wurde, 15 % zufällig maskierter Tokens (**Masked Language Modeling, MLM**) aus dem vollständigen linken und rechten Kontext wiederherzustellen.  
Zur selben Zeit führten Mostafa Dehghani und Co-Autoren den **Universal Transformer** (No. 275\)187 ein — den ersten geschleiften Transformer mit Gewichtsteilung über die Tiefe hinweg und tokenweisem ACT-Halting, womit dessen Berechnungsuniversalität bei variabler Tiefe bewiesen und das direkte Fundament der modernen Modelle Huginn und Ouro gelegt wurde. Ricky Chen, Yulia Rubanova, Jesse Bettencourt und David Duvenaud gingen im **Neural ODE** zum kontinuierlichen Grenzwert des Residual-Netzwerks ![](images/image278.png) über, mit Training durch die Methode der adjungierten Gleichungen in ![](images/image59.png) Speicher bezüglich der Tiefe (No. 276\)190. Im selben Jahr formulierten Aäron van den Oord, Yazhe Li und Oriol Vinyals das kontrastive Funktional **InfoNCE** im Rahmen von **CPC** (No. 277\)191; Kingma und Dhariwal entwickelten den invertierbaren Generator **Glow** (No. 278), der von Ryan Prenger et al. zum schnellen flussbasierten Sprach-Vocoder **WaveGlow** adaptiert wurde (No. 279); Yuxin Wu und Kaiming He führten **GroupNorm** ein (No. 280); in der Optimierung erschienen das niedrigrangige **Adafactor** von Shazeer und Stern (No. 281\)192 sowie der Matrix-Krümmungs-Vorkonditionierer **Shampoo** von Gupta, Koren und Singer (No. 282\)160; Arthur Jacot et al. beschrieben das Regime des **Neural Tangent Kernel (NTK)** (No. 283); und Taku Kudo sowie John Richardson veröffentlichten den Tokenizer **SentencePiece** (No. 284\)73.

## **2019**

**Domänen:** Attention/LLM Loops TTS Diffusion Optimierung  
Im Jahr 2019 formte sich das Engineering-Grundgerüst des modernen LLM-Decoders sowie der Infrastruktur für dessen verteiltes Training heraus. Alec Radford und Co-Autoren etablierten in **GPT-2** (1,5 Mrd. Parameter, No. 285\)1 das **Pre-LN**-Schema und die Zero-Shot-Aufgabenausführung durch Sprachfortsetzung. Biao Zhang und Rico Sennrich stellten **RMSNorm** (No. 286\)28 vor, wobei die Mittelwertzentrierung von LayerNorm verworfen und lediglich eine skaleninvariante Normalisierung anhand der Quadratmittel-Amplitude beibehalten wurde:  
![](images/image279.png)  
was die Normalisierung auf GPUs beschleunigte und zum Standard praktisch aller offenen Architekturen von 2023–2026196 wurde. Im November veröffentlichte Noam Shazeer **Multi-Query Attention (MQA)** (No. 287\)49, wies auf die Begrenzung des autoregressiven Decodings durch die HBM-Speicherbandbreite beim Lesen des KV-Caches hin und schlug gemeinsame Projektionen ![](images/image39.png) für alle Query-Köpfe vor.  
Bei geschleiften Modellen und Modellen mit langem Kontext entwickelten Shaojie Bai, Zico Kolter und Vladlen Koltun **Deep Equilibrium Models (DEQ)** (No. 288), welche den Fixpunkt der Schleife ![](images/image178.png) mittels eines numerischen Nullstellenlösers bestimmen und ihn analytisch über den Satz über implizite Funktionen in ![](images/image59.png) Speicher differenzieren; Zhenzhong Lan et al. wandten in **ALBERT** eine durchgehende Teilung der Schichtgewichte an (No. 289\)189; Colin Raffel et al. führten in **T5** einen tabellarischen relativen Attention-Bias ein (No. 290\)72; und Zihang Dai et al. kombinierten Segment-Rekurrenz mit relativen Positionen in **Transformer-XL** (No. 291\)190. In der Sprachsynthese schufen Yi Ren et al. den nicht-autoregressiven Transformer **FastSpeech** mit einem expliziten Phonemdauer-Regulator (**Length Regulator**, No. 292), was die Erzeugung von Mel-Spektrogrammen um zwei Größenordnungen ohne Stabilitätsverlust beschleunigte. Yang Song und Stefano Ermon belebten die generative Modellierung über den Score auf einem mehrskaligen Rauschgitter in **NCSN** wieder (No. 293). Abgeschlossen wurde das Jahr durch die zusammengesetzte Skalierung von CNNs, **EfficientNet**, von Tan und Le (No. 294\)178, den selbstüberwachten Audio-Encoder **wav2vec** von Schneider et al. (No. 295), die schichtinterne Tensor-Parallelität **Megatron-LM** von NVIDIA (No. 296\)198, das Sharding von Optimierer-Zuständen und Gewichten **ZeRO** von Microsoft DeepSpeed (No. 297\)73 sowie das Referenzpapier von Adam Paszke et al. zu **PyTorch** (No. 298).

## **2020**

**Domänen:** Attention/LLM Diffusion Encoder STT TTS Loops/SSM  
Im Jahr 2020 wurden Sprachmodelle, diffusionsbasierte Generierung, Computer Vision und Sprachtechnologie allesamt zugleich transformiert. Jared Kaplan und Co-Autoren etablierten die Potenzgesetz-**Skalierungsgesetze** (**Scaling Laws**) des Sprachmodell-Loss in Abhängigkeit von Parameteranzahl, Daten und FLOPs-Budget ![](images/image280.png) (No. 299\)4, was Tom Brown und das OpenAI-Team im 175-Milliarden-Parameter-Modell **GPT-3** mit emergentem In-Context Learning umsetzten (No. 300). Noam Shazeer führte die gegatete Familie vollvernetzter Blöcke **SwiGLU** ![](images/image281.png) ein (No. 301\)199, die das gewöhnliche zweischichtige MLP in modernen LLMs ablöste, während Angelos Katharopoulos et al. Attention über einen positiven Feature-Kernel ![](images/image282.png) in **Linear Attention** faktorisierten (No. 302\)25 und damit die Dualität zwischen einem linearen Transformer und einem RNN mit Matrixspeicher ![](images/image283.png) der Komplexität ![](images/image284.png) zeigten.  
Bei den generativen Modellen veröffentlichten Jonathan Ho, Ajay Jain und Pieter Abbeel **DDPM** (No. 303\)37, womit das variationelle Training der rückwärtsgerichteten Markov-Kette auf die Vorhersage des hinzugefügten Gaußschen Rauschens ![](images/image285.png) reduziert wurde; Jiaming Song, Chenlin Meng und Stefano Ermon konstruierten die deterministischen, nicht-markovschen Trajektorien für beschleunigtes Sampling von **DDIM** (No. 304\)5; und Yang Song et al. vereinheitlichten Diffusion und Score-Schätzung zu kontinuierlichen stochastischen Differentialgleichungen (**Score SDE**) sowie der deterministischen **Probability Flow ODE** (No. 305\)5. In der Computer Vision präsentierten Alexey Dosovitskiy, Lucas Beyer et al. den reinen Patch-Transformer **ViT** (Zerlegung des Bildes in 16×16-Patches ohne Faltungen, 88,55 % Top-1 auf ImageNet für ViT-H/14, No. 306\)73, neben dem Durchbruch des kontrastiven selbstüberwachten Lernens durch **SimCLR** (No. 311\)202, **MoCo** (No. 312\) und das ohne Negative auskommende **BYOL** (No. 313).  
In der Audioverarbeitung erschienen drei Grundbausteine des modernen Sprach-Stacks: der Faltungs-Transformer-Hybrid **Conformer** von Anmol Gulati et al. (Macaron-FFN \+ MHSA \+ DepthwiseConv, der **1,9 % / 3,9 % WER** auf LibriSpeech test-clean / test-other erreichte, No. 307\)203, der selbstüberwachte quantisierende Rohwellenform-Encoder **wav2vec 2.0** von Alexei Baevski et al. (No. 308\)191 und der multiperiodische generative adversariale Vocoder **HiFi-GAN** von Jungil Kong et al. (No. 309\)206. Schließlich leiteten Albert Gu, Tri Dao und Co-Autoren die Operatoren der orthogonalen Polynomprojektion der kontinuierlichen Signalhistorie **HiPPO** her (No. 310\)62 (die theoretische Grundlage von S4 und Mamba), Patrick Lewis et al. schufen die **RAG**-Architektur (No. 314), und Dmitry Lepikhin et al. skalierten MoE im System **GShard** auf 600 Mrd. Parameter (No. 315\)27.

## **2021**

**Domänen:** Attention/LLM MoE Encoder Loops/SSM TTS Diffusion Optimierung  
Im Jahr 2021 bildeten sich die Standards für relative Positionskodierung, niedrigrangige Adaption, strukturierte Zustandsräume und latente Diffusion heraus. Jianlin Su und Co-Autoren führten das **Rotary Position Embedding (RoPE)** in **RoFormer** (No. 316\)72 ein, wobei Paare von Query- und Key-Koordinaten mit orthogonalen Rotationsmatrizen in der komplexen Ebene mit einem geometrischen Frequenzspektrum ![](images/image286.png) multipliziert werden:  
![](images/image287.png)  
Ofir Press et al. schlugen die linearen Attention-Positionsstrafen **ALiBi** vor (No. 317); William Fedus, Barret Zoph und Noam Shazeer vereinfachten MoE im 1,6-Billionen-Parameter-Modell **Switch Transformer** auf **Top-1**-Routing (No. 318); und Edward Hu et al. entwickelten die **LoRA**-Methode (No. 319\)210, welche die vortrainierten Matrizen ![](images/image288.png) einfriert und lediglich ein niedrigrangiges Update ![](images/image289.png) vom Rang ![](images/image290.png) ohne Inferenzlatenz trainiert.  
Unter den multimodalen und visuellen Encodern richteten Alec Radford et al. in **CLIP** Bild- und Texträume auf 400 Mio. Paaren aus (No. 320\)212, Kaiming He et al. schufen den asymmetrischen maskierten Patch-Autoencoder **MAE** (75 % der Patches maskiert, No. 321), Mathilde Caron et al. entdeckten die labelfreie Selbstdestillation von Vision Transformern, **DINO** (No. 322\)213, und Ze Liu et al. führten hierarchisch verschobene Fenster im **Swin Transformer** ein (No. 323). In der Modellierung langer Sequenzen veröffentlichten Albert Gu, Karan Goel und Christopher Ré **S4 (Structured State Spaces)** (No. 324\)62: Durch Zerlegung der HiPPO-Matrix in die Summe aus einer Normalmatrix und einer Matrix niedrigen Rangs (**NPLR**: ![](images/image291.png)) reduzierten sie die Berechnung eines Faltungskerns der Länge ![](images/image10.png) auf einen Cauchy-Kernel und eine FFT in ![](images/image292.png) und lösten damit erstmals die Aufgabe Path-X der Länge 16.384 auf Long Range Arena (durchschnittlicher Score 86,09)216; parallel dazu führten Imanol Schlag, Kazuki Irie und Jürgen Schmidhuber auf der ICML 2021 die überschreibende Delta-Regel in lineare Transformer ein (**Fast Weight Programmers**, No. 325\)157, die zur direkten theoretischen Quelle von DeltaNet wurde.  
In den Bereichen Sprache und Generierung kombinierten Jaehyeon Kim, Jungil Kong und Juhee Son variationelle Inferenz, normalisierende Flüsse und adversariale Wellenformsynthese in **VITS** (No. 326\)217; Neil Zeghidour et al. schufen den ersten neuronalen End-to-End-Audio-Codec mit **Residual Vector Quantization (RVQ)**, **SoundStream** (No. 327\)47; Wei-Ning Hsu et al. stellten den maskierten Sprach-Encoder **HuBERT** vor (No. 328\)191; Prafulla Dhariwal und Alex Nichol demonstrierten in **ADM** die Überlegenheit von Diffusion gegenüber GANs bei der Bildqualität (No. 329\)219; Jacob Austin et al. formalisierten diskrete Diffusion mit einem absorbierenden \[MASK\]-Token in **D3PM** (No. 330\)35; und im Dezember verlagerten Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser und Björn Ommer die Diffusion in den komprimierten Raum eines perzeptuellen Autoencoders mit Text-Cross-Attention in **Latent Diffusion Models (LDM / Stable Diffusion)** (No. 331\)179.

## **2022**

**Domänen:** Attention/LLM Optimierung Diffusion STT TTS  
Im Jahr 2022 veränderten hardwarebewusste Speicheralgorithmen, rechenoptimale Skalierungsgesetze und geradlinige ODE-Flüsse die Ökonomie großer Modelle. Tri Dao, Daniel Fu, Stefano Ermon, Atri Rudra und Christopher Ré veröffentlichten **FlashAttention** (No. 332\)199: Indem die Matrizen ![](images/image293.png) im schnellen On-Chip-GPU-Speicher **SRAM** in Blöcke zerlegt und eine exakte blockweise Neuskalierung mittels **Online Softmax** (zurückgehend auf Milakov und Gimelshein, No. 333) angewandt wurde:  
![](images/image294.png)  
berechneten die Autoren mathematisch exakte Attention, ohne die Matrix ![](images/image295.png) in den globalen HBM-Speicher zu schreiben, wodurch der Speicherverbrauch auf ![](images/image296.png)223 gesenkt wurde. Jordan Hoffmann et al. zeigten in **Chinchilla** (No. 334\)224, dass bei festem FLOPs-Budget das optimale Trainingsregime eine proportionale Skalierung der Parameteranzahl und der Trainingstokens erfordert (![](images/image297.png)), während Greg Yang, Edward Hu et al. die Parametrisierung ![](images/image298.png)**P** für den Zero-Shot-Transfer von Hyperparametern von kleinen Modellen auf gigantische Trainingsläufe herleiteten (No. 335).  
In der generativen Modellierung führten Jonathan Ho und Tim Salimans **Classifier-Free Guidance (CFG)** ein (No. 336), Tero Karras et al. systematisierten Rausch-Vorkonditionierung und Sampler zweiter Ordnung in **EDM** (No. 337\)37, und im Herbst 2022 verlagerten Xingchao Liu, Chengyue Gong und Qiang Liu (**Rectified Flow**, No. 338), Yaron Lipman, Ricky Chen et al. (**Flow Matching**, No. 339\) sowie Michael Albergo mit Eric Vanden-Eijnden (**Stochastic Interpolants**, No. 340\) die Generierung auf das Training geradliniger ODE-Geschwindigkeitsvektorfelder ![](images/image71.png) entlang der linearen Interpolation ![](images/image299.png), mit dem Verfahren zur Trajektorienbegradigung **Reflow**5. Im Dezember ersetzten William Peebles und Saining Xie das U-Net in der latenten Diffusion durch einen skalierbaren Transformer mit adaptiver Normalisierung **adaLN-Zero**, den **Diffusion Transformer (DiT)** (FID 2,27 auf ImageNet 256×256, No. 341\)219. Im Audio- und Post-Training-Bereich erschienen der mehrsprachige ASR-Transformer **Whisper** von Alec Radford et al., trainiert auf 680.000 Stunden schwach gelabelter Daten (No. 342\)229, der offene 24-kHz-RVQ-Codec **EnCodec** von Alexandre Défossez et al. (No. 343\)231, die dreistufige Ausrichtung an menschlichen Präferenzen **InstructGPT (RLHF)** von Long Ouyang et al. (No. 344), **Chain-of-Thought**-Reasoning-Prompting von Jason Wei et al. (No. 345\) sowie die blockweise quantisierten 8-Bit-Optimierer von Tim Dettmers et al. (No. 346\)169.

## **2023**

**Domänen:** Attention/LLM MoE Loops/SSM Encoder Video STT TTS STS Optimierung  
Im Jahr 2023 erhielt das offene LLM-Ökosystem einen Standard für effizientes Decoding, und linear-rekurrente Modelle forderten erstmals Transformer bei Sprachaufgaben heraus. Joshua Ainslie et al. führten **Grouped-Query Attention (GQA)** (No. 347\)39 ein, wobei ![](images/image14.png) Gruppen von Keys und Values unter ![](images/image13.png) Query-Köpfen geteilt werden (übernommen in **Llama 2 70B** von Touvron et al., No. 348194); Woosuk Kwon et al. beseitigten die GPU-Speicherfragmentierung des KV-Caches mit dem Paging-Mechanismus **PagedAttention** in der Engine **vLLM** (No. 349\)232; Tri Dao optimierte die Parallelität auf Warp-Ebene in **FlashAttention-2** (No. 350\)198; Hao Liu, Matei Zaharia und Pieter Abbeel entwickelten **Ring Attention**, eine über einen Ring von Beschleunigern verteilte Attention für Kontexte von einer Million Tokens (No. 351\)132; das Mistral-AI-Team veröffentlichte die offene dünnbesetzte Mixture-of-Experts **Mixtral 8x7B** (Top-2 von 8, No. 352\)234; und Rafael Rafailov et al. leiteten eine geschlossene Form der Policy-Ausrichtung ohne Belohnungsmodell her, **Direct Preference Optimization (DPO)** (No. 353\)158:  
![](images/image300.png)  
Gleichzeitig entfaltete sich eine Offensive subquadratischer Architekturen mit konstantem Inferenzspeicher ![](images/image59.png): **RWKV-4** von Bo Peng et al. (No. 354\)236, das mehrskalige Retentionsnetzwerk **RetNet** von Yutao Sun et al. (No. 355\)49 sowie im Dezember **Mamba (S6)** von Albert Gu und Tri Dao (No. 356\)25. Indem die Zustandsraum-Parameter ![](images/image58.png) zu Funktionen des aktuellen Eingabe-Tokens gemacht (**Selective SSM**) und ein hardwarebewusster paralleler assoziativer Scan im SRAM implementiert wurde, löste Mamba das Problem der inhaltsabhängigen Kontextfilterung bei linearer Komplexität ![](images/image296.png).  
In den Bereichen Vision, Text-Diffusion und Sprache erschienen der nicht-generative latente Bildprädiktor **I-JEPA** von Assran, LeCun et al. (No. 357), der Softmax-freie paarweise Sigmoid-Kontrast-Encoder **SigLIP** von Zhai et al. (No. 358\)212, das visuelle Basismodell **DINOv2** von Oquab et al. (No. 359\)176, der Videogenerator **Stable Video Diffusion** von Blattmann et al. (No. 360), diskrete Diffusion mit Wahrscheinlichkeitsverhältnis-Schätzung **SEDD** von Lou, Meng und Ermon (No. 361\)57, das erste Codec-Sprachmodell für Zero-Shot-Sprachsynthese aus einer 3-Sekunden-Probe, **VALL-E** von Wang et al. (No. 362\)218, der verbesserte Audio-Codec **DAC** von Kumar et al. (No. 363\)55, das konversationelle Sprachmodell **SpeechGPT** von Zhang et al. (No. 364\)240, der um den Faktor 2,8× beschleunigte Encoder mit einem 80-ms-Frame, **FastConformer**, von Rekesh et al. (No. 365\)171, der leere Frames überspringende Transducer **Token-and-Duration Transducer (TDT)** von Xu, Majumdar und Ginsburg (No. 366\)79, die 4-Bit-Adaption **QLoRA** von Dettmers et al. (No. 367), die RoPE-Fenstererweiterung **YaRN** von Peng et al. (No. 368\)30 sowie Simon Princes Lehrbuch *"Understanding Deep Learning"* (MIT Press, No. 369\)8.

## **2024**

**Domänen:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimierung

### **Latente Attention MLA, straffreies MoE-Balancing und quantisiertes Vortraining**

Im Jahr 2024 überarbeitete eine Reihe von Arbeiten des Labors DeepSeek-AI die Architektur von Attention und Experten-Routing. In **DeepSeekMoE** (arXiv:2401.06066, No. 370\)29 wurden die Experten in kleine spezialisierte Teilnetzwerke aufgeteilt, kombiniert mit isolierten, stets aktiven *Shared Experts*. Im Mai führte **DeepSeek-V2** (arXiv:2405.04434, 236 Mrd. gesamt / 21 Mrd. aktive Parameter, No. 371\)50 den Mechanismus **Multi-Head Latent Attention (MLA)** ein:  
![](images/image301.png)  
Durch die Absorption der Dekompressionsmatrizen ![](images/image302.png) in die Query- und Ausgabeprojektionen zur Inferenzzeit wird lediglich der komprimierte Vektor ![](images/image303.png) aus ![](images/image304.png) Elementen pro Schicht im Speicher vorgehalten, anstelle der 32.768 einer 128-Kopf-MHA — eine Reduktion des KV-Caches um 98,24 % pro Schicht (und um 93,3 % auf Ebene des gesamten V2-Modells gegenüber dem dichten DeepSeek 67B)50. Im Dezember kombinierte **DeepSeek-V3** (arXiv:2412.19437, 671 Mrd. gesamt / 37 Mrd. aktive Parameter, 14,8 Bio. Tokens, No. 372\)29 **hilfslossfreies Experten-Load-Balancing** (**auxiliary-loss-free expert load balancing**) über einen dynamischen Bias ![](images/image305.png) bei der Top\-![](images/image306.png)-Auswahl (als Weiterentwicklung des Loss-Free Balancing von Wang et al., No. 37327), das kaskadierte Modul **Multi-Token Prediction (MTP)** (zuvor im April motiviert durch Fabian Gloeckle et al. von Meta, arXiv:2404.19737, No. 37464), die Kommunikations-Überlappungs-Pipeline **DualPipe** sowie stabiles Training in **FP8**-Präzision in 2,788 Millionen H800-GPU-Stunden (etwa \$5,576 Mio. beim angenommenen Satz von \$2/Stunde, ohne vorläufige Forschungsläufe und Ablationen; MMLU 88,5 %, MATH-500 90,2 %)29. Bereits im Februar hatten Zhihong Shao et al. den kritikfreien RL-Algorithmus **GRPO** in **DeepSeekMath** vorgestellt (arXiv:2402.03300, No. 375\)53. Parallel dazu zeigten Shuming Ma et al. die Tragfähigkeit ternärer Gewichte ![](images/image307.png) in **BitNet b1.58** (arXiv:2402.17764, No. 376\)51, während die offene Linie dichter Transformer von **Llama 3.1 405B** (No. 377\)246 und **Qwen2.5** (No. 378\)247 angeführt wurde.

### **SSM-Dualität, Gated DeltaNet, TTT und Optimierer der zweiten Generation**

Auf der Achse rekurrenter Sequenzmodelle bewiesen Tri Dao und Albert Gu in **Mamba-2** (arXiv:2405.21060, No. 379\)32 eine strenge strukturelle Dualität (**SSD**) zwischen selektiven SSMs mit skalarem Übergang ![](images/image308.png) und halbtrennbarer linearer Attention ![](images/image309.png), wodurch das SSM-Training auf Matrixblöcke von Tensor Cores verlagert wurde. Maximilian Beck und Sepp Hochreiter skalierten in **xLSTM** (arXiv:2405.04517, No. 380\)183 ein LSTM mit exponentiellen Gates und einem Kovarianzmatrixspeicher, **mLSTM**; Songlin Yang et al. parallelisierten den linearen Transformer mit der Delta-Regel über die blockweise Householder-WY-Darstellung (**DeltaNet**, No. 381248) und kombinierten im Dezember gemeinsam mit Jan Kautz und Ali Hatamizadeh die Delta-Regel mit dem adaptiven Zerfall von Mamba-2 in **Gated DeltaNet** (arXiv:2412.06464, No. 382\)157:  
![](images/image310.png)  
Im selben Jahr erschienen das matrixrekurrente **RWKV-5/6 (Eagle & Finch)** von Bo Peng et al. (No. 383\)249, der Mamba–Transformer–MoE-Hybrid **Jamba** von Opher Lieber et al. (No. 384\)184, die mehrspurigen Residualströme **Hyper-Connections (HC)** von Defa Zhu et al. (arXiv:2409.19606, No. 385\)61 sowie die **Test-Time-Training (TTT-Linear / TTT-MLP)**-Schichten von Yu Sun, Karan Dalal et al. (arXiv:2407.04620, No. 386\)44, welche den versteckten Zustand selbst in ein zweischichtiges Perzeptron verwandelten, das auf dem Testkontext trainiert wird. In der Hardware- und numerischen Optimierung erschienen das asynchrone **FlashAttention-3** für Hopper-H100-Chips (740 TFLOPs/s in FP16, No. 387\)252, der Vorkonditionierer **SOAP** von Nikhil Vyas, Sham Kakade et al. (arXiv:2409.11321, Ausführung von AdamW in der Eigenbasis der Shampoo-Matrizen, mit einer Reduktion der Trainingszeit bei großen Batches um mehr als 35 %, No. 388\)168 sowie das orthogonalisierende Matrix-Momentum **Muon** von Keller Jordan (No. 389\)65.

### **Multimodales DiT, Video-VAEs, REPA und der Vollduplex-Dialog von Moshi**

In der Bild- und Videogenerierung etablierten Patrick Esser et al. in **Stable Diffusion 3** (arXiv:2403.03206, No. 390\)174 und das Team von Black Forest Labs in **FLUX.1** (12 Mrd. Parameter, No. 391\)174 die zweiströmige Architektur **MMDiT** mit Rectified Flow. Konvolutionelle Videomodelle wurden durch raumzeitliche 3D-DiTs über kausalen 3D-VAEs (4×8×8-Kompression) abgelöst: **CogVideoX** von Zhuoyi Yang et al. (No. 392\)255, **Mochi 1** (No. 393\)254, das 13-Milliarden-Parameter-Modell **HunyuanVideo** von Weijie Kong et al. mit MLLM-Prompt-Kodierung und 3D-RoPE (arXiv:2412.03603, No. 394\)256 und das ultraschnelle **LTX-Video** von Lightricks mit 1:192 Video-VAE-Kompression (arXiv:2501.00103, No. 395\)258. Sihyun Yu et al. beschleunigten die Konvergenz von Diffusions-Transformern um mehr als das **17,5-Fache**, indem sie latente Patches an DINOv2-Merkmalen ausrichteten (**REPA**, arXiv:2410.06940, FID 1,42 auf ImageNet 256×256, No. 396\)36; Subham Sahoo et al. leiteten den kontinuierlichen Grenzwert maskierter Textdiffusion in **MDLM** her (arXiv:2406.07524, No. 397\)222; Adrien Bardes et al. stellten den Video-Merkmalsvorhersage-Encoder **V-JEPA** vor (arXiv:2404.08471, No. 398\)60; und Benjamin Warner et al. erweiterten bidirektionale Text-und-Code-Encoder in **ModernBERT** auf ein Fenster von 8.192 Tokens (arXiv:2412.13663, alternierende globale und Sliding-Window-Attention im Verhältnis 1:2, RoPE, GeGLU, Unpadding, No. 399\)186.  
In der Sprachinteraktion veröffentlichten Alexandre Défossez et al. vom Labor Kyutai **Moshi** und den neuronalen Streaming-Codec **Mimi** (arXiv:2410.00037, No. 400\)26, das erste offene Vollduplex-Sprach-LLM mit einer theoretischen Latenz von **160 ms** (200 ms in der Praxis, gegenüber der durchschnittlichen Pause von ~230 ms in menschlicher Sprache). Der Codec Mimi komprimiert eine 24-kHz-Wellenform auf eine Rate von **12,5 Hz** (80-ms-Schritt) in 8 RVQ-Codebooks zu je 2.048 Einträgen (**1,1 kbit/s**) mit Destillation von WavLM-Semantik in das erste Codebook, während eine Hierarchie aus einem 7B Temporal Transformer und einem kleinen Depth Transformer parallel den textlichen „inneren Monolog“ (Inner Monologue) und zwei Audioströme vorhersagt, ohne das Gespräch in Turns zu unterteilen26. Ergänzt wurde der Stack von 2024 durch den nicht-autoregressiven Encoder **SenseVoice** (15× schneller als Whisper-Large) und den Synthesizer **CosyVoice** (FunAudioLLM, No. 401\)263, das Streaming-Modell **F5-TTS** (No. 402\)264, das zweikaskadige **Fish-Speech** (No. 403\)265 sowie neue Grundlagenlehrbücher von Christopher und Hugh Bishop, *"Deep Learning: Foundations and Concepts"* (Springer, No. 404\)266, und von Sebastian Raschka, *"Build a Large Language Model (From Scratch)"* (Manning, No. 405\)267.
## **2025**

**Domänen:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimierung

### **Verifizierbares Reasoning-RL, Sparse Attention, mHC und Muon-Modelle im Billionen-Parameter-Bereich**

Im Januar 2025 zeigte die Veröffentlichung von **DeepSeek-R1** (arXiv:2501.12948, im September 2025 in der Fachzeitschrift *Nature* publiziert, Nr. 406\)50 im **DeepSeek-R1-Zero**-Experiment, dass die reine Skalierung von **GRPO**-Reinforcement-Learning auf verifizierbaren Regeln ohne vorherige SFT-Phase spontan lange Ketten der Selbstverifikation und Reflexion ausbildet, wodurch die Genauigkeit bei AIME 2024 von 15,6 % auf 71,0 % stieg, während das vollständige mehrstufige **DeepSeek-R1** **79,8 % Pass@1 bei AIME 2024** und **97,3 % bei MATH-500** erreichte – bei erfolgreicher Destillation des Reasonings in Dense-Modelle mit 1,5B–70B Parametern269. Im Februar präsentierten Jingyang Yuan et al. **Native Sparse Attention (NSA)** (arXiv:2502.11089, ACL 2025 Best Paper, Nr. 407\)50, die Attention in komprimierte, selektive und Local-Window-Zweige aufteilt und eine Dekodierungsbeschleunigung von bis zu 11,6× erzielt76. Im Dezember folgten **DeepSeek-V3.2** (arXiv:2512.02556, Nr. 408\)10, das den Mechanismus **DeepSeek Sparse Attention (DSA)** mit einem schnellen (Lightning-)Indexer und einer Top\-![](images/image2.png)-Token-Auswahl der Komplexität ![](images/image311.png) in MLA integrierte (die High-Budget-Variante V3.2-Speciale erzielte laut Bericht der Autoren Ergebnisse auf Goldmedaillen-Niveau bei der IMO 2025 und der IOI 2025)10, sowie die Arbeit von Zhenda Xie, Shengding Hu et al. zu **Manifold-Constrained Hyper-Connections (mHC)** (arXiv:2512.24880, Nr. 409\)2, die die Lane-Mixing-Matrizen des Residual-Streams mittels Sinkhorn–Knopp-Algorithmus auf das Birkhoff-Polytop doppelt stochastischer Matrizen projizierte (eine Garantie für ![](images/image55.png) bei lediglich 6,7 % Zeit-Overhead für ![](images/image312.png))2.  
Parallel dazu demonstrierte das Team von Moonshot AI die Skalierbarkeit des Matrix-Optimierers **Muon** (arXiv:2502.16982, Nr. 410\)65 und trainierte im Juli auf 15,5 Billionen Tokens ohne einen einzigen Loss-Spike das agentische Billionen-Parameter-Flaggschiff **Kimi K2** (arXiv:2507.20534, 1.04T Gesamt- / 32.6B aktive Parameter, 8 von 384 Experten \+ 1 gemeinsamer Experte, Nr. 411\) unter Einsatz der **MuonClip**-Kombination (Newton–Schulz-Iterationen \+ die Attention-Maximum-Logit-Beschränkung **QK-Clip**)66, ergänzt im Oktober durch die Hybridarchitektur **Kimi Linear** mit kanalspezifischem Delta-Decay **KDA** (arXiv:2510.26692, bis zu 6× Dekodierungsbeschleunigung bei 1M Kontext, Nr. 412\)278. Die offene Frontier wurde erweitert durch die Familie mit steuerbarem Reasoning **Qwen3** (bis zu 235B-A22B auf 36T Tokens, arXiv:2505.09388, Nr. 413\)247, die nativ multimodalen Early-Fusion-Modelle **Llama 4 Scout** (109B-A17B, 10-Millionen-Token-Kontext) und **Llama 4 Maverick** (400B-A17B, Nr. 414\)280, das agentische **GLM-4.5** (355B-A32B, arXiv:2508.06471, Nr. 415\)282 sowie den Mamba-2 \+ GQA \+ MoE-Hybrid im NVFP4-Format **NVIDIA Nemotron 3 Nano** (31.6B-A3.2B, 1M Kontext, arXiv:2512.20848, Nr. 416\)13.

### **Rekurrente Tiefe, Inferenzzeit-Speicher, Diffusions-LLMs und MoE-Video**

Im Februar 2025 skalierten Jonas Geiping, Tom Goldstein et al. latentes Reasoning über die Tiefe im Modell **Huginn-0125** (3,5B Parameter, 800B Tokens, arXiv:2502.05171, Nr. 417\)3: Ein Sandwich-Schema ![](images/image313.png) führt einen 4-Schichten-Kern mit zufälliger Initialisierung ![](images/image314.png) und erneuter Einspeisung der Eingabe ![](images/image315.png) wiederholt bis zu ![](images/image316.png)-mal aus (132 effektive Schichten), obwohl nachfolgende Probing-Studien (Lu et al., arXiv:2507.02199) auf die Mehrdeutigkeit einer direkten Interpretation der verborgenen Zwischeniterationen als Text sowie auf einen bescheideneren Bestand an Faktenwissen (MMLU 31,4 %) im Vergleich zu auf 4T Tokens trainierten Modellen hinwiesen187. Im Oktober trainierten Rui-Jie Zhu et al. (ByteDance) auf 7,7T Tokens die vollständig geschleiften Modelle mit adaptivem Exit **Ouro-1.4B und Ouro-2.6B** (arXiv:2510.25741, Nr. 418\)77, wobei das 2,6B-Modell bei ![](images/image317.png) 90,8 % auf MATH-500 erreichte und dank mehrstufiger Wissenskomposition mit Dense-Modellen bis zu 12B gleichzog, während Boheng Wu et al. die sequenzielle Latenzstrafe von Schleifen durch den Pipeline-Zeitplan **Cross-Loop Parallelism** im **Parallel Loop Transformer (PLT)** (arXiv:2510.24824, Nr. 419\)33 beseitigten. Zur gleichen Zeit entwickelten Ali Behrouz et al. das neuronale Langzeitgedächtnis **Titans**, das zur Inferenzzeit per Gradient mit Momentum aktualisiert wird (arXiv:2501.00663, Nr. 420\)288; Tianyuan Zhang et al. skalierten Fast-Weight-Training in Chunks auf 1M Tokens in **LaCT** (arXiv:2505.23884, Nr. 421\)289; Maximilian Beck und Sepp Hochreiter veröffentlichten **xLSTM 7B** (arXiv:2503.13427, Nr. 422\)183; und Bo Peng et al. veröffentlichten **RWKV-7 "Goose"** mit dynamischer Niedrigrang-Zustandsentwicklung (arXiv:2503.14456, Nr. 423\)236.  
Im Bereich der diskreten Textdiffusion erschienen **LLaDA-8B** (und seine MoE-Variante 7B-A1B) von Shen Nie et al., von Grund auf mit dem gewichteten ![](images/image318.png)-ELBO-Loss trainiert (arXiv:2502.09992, Nr. 424\)35, die kommerzielle Familie **Mercury Coder** von Inception Labs mit einer parallelen Generierungsgeschwindigkeit von **1.109 Tokens/s** auf einer H100 (arXiv:2506.17298, Nr. 425\)58 sowie **Dream 7B** von Jiacheng Ye et al. (arXiv:2508.15487, Nr. 426\)294. In der Videogenerierung veröffentlichte das Alibaba-Team die Modelle **Wan 2.1** (arXiv:2503.20314, Nr. 427\) und **Wan 2.2** (Nr. 428\) als Open Source unter der Apache-2.0-Lizenz – die erste Videodiffusionsarchitektur mit einem **temporalen Zwei-Experten-MoE-Denoiser** (27B Gesamt- / 14B aktive Parameter, der anhand eines SNR-Schwellenwerts ohne Anstieg der Kosten pro Schritt zwischen einem Grobstruktur-Experten und einem Feindetail-Experten umschaltet, ergänzt durch das kompakte Modell **TI2V-5B** mit 4×16×16-VAE-Kompression für eine einzelne RTX 4090\)172. Ebenfalls veröffentlicht wurden **HunyuanVideo 1.5** (8,3B Parameter, 75 s Rendering-Zeit auf einer RTX 4090 im Step-Distilled-Modus, arXiv:2511.18870, Nr. 429\)297, der In-Context-Editor und 32-Milliarden-Parameter-Generator **FLUX.1 Kontext / FLUX.2** (Mistral-3 24B \+ 128-Kanal-VAE, Nr. 430\)174, der mehrsprachige Encoder **SigLIP 2** (arXiv:2502.14786, 85,0 % Zero-Shot auf ImageNet für ViT-g/16, Nr. 431\)239, das Video-Weltmodell mit Roboterplanung **V-JEPA 2** (arXiv:2506.09985, Nr. 432\)59 sowie der 7-Milliarden-Parameter-Visuelle-Encoder **DINOv3** mit dem **Gram-Anchoring**-Mechanismus zur Erhaltung dichter Segmentierungskarten während langen Trainings (arXiv:2508.10104, 55,9 mIoU auf ADE20k, Nr. 433\)301.  
Im Audio-Stack präsentierte Alibaba die omnimodalen Modelle **Qwen2.5-Omni** (arXiv:2503.20215, Nr. 434\) und **Qwen3-Omni** (arXiv:2509.17765, eine **Thinker–Talker-MoE**-Architektur \+ ein auf 20 Millionen Stunden Audio trainierter 12,5-Hz-**AuT**-Encoder \+ der verzögerungsfreie kausale Decoder Code2Wav, ohne Einbußen beim Text-MMLU, Nr. 435\)303. Daneben erschienen das 130-Milliarden-Parameter-Modell **Step-Audio** (arXiv:2502.11946, Nr. 436\)306, das Streaming-Modell **LLaMA-Omni2** (arXiv:2505.02625, Nr. 437\)308, der Synthesizer mit FSQ-Quantisierung **CosyVoice 3** (arXiv:2505.17589, Nr. 438\)46, die lokalen offenen Modelle **Kokoro-82M**, **Orpheus-3B** und **Chatterbox**311, der 90-Minuten-Dialoggenerator auf Basis eines kontinuierlichen ![](images/image319.png)\-VAE **Microsoft VibeVoice** (arXiv:2508.19205, Nr. 439\)173, die kontinuierlichen Audio-LMs von Kyutai (arXiv:2509.06926, Nr. 440\)315, das Audio-LLM **Mistral Voxtral** (arXiv:2507.13264, Nr. 441\)316, die ultraschnellen **NVIDIA Canary-1B-v2 und Parakeet-TDT-0.6B-v3** (arXiv:2509.14128, 3.332,7 RTFx, Nr. 442\)229 sowie **GigaAM-v3**317.

## **2026**

**Domänen:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimierung

### **Ultra-sparse Flaggschiffe, Attention über die Tiefe (AttnRes) und globale KV-Cache-Einsparungen**

Bis November 2026 waren offene Architekturen (systematisiert in Sebastian Raschkas *LLM Architecture Gallery* mit 132 Modellen sowie in seiner Monografie *"Build a Reasoning Model (From Scratch)"*, Juni 2026, Nr. 445\)1 zu einer extrem spärlichen Gewichtsaktivierung (3–6 % pro Token) und hybrider Attention-Kompression übergegangen. Das Modell **DeepSeek V4 Pro** (Release 0813 im August 2026, MIT-Lizenz) skalierte MoE auf **1,6 Billionen Parameter bei ~49B aktiven pro Token (~3,06 %)** und ein 1M-Token-Fenster (trainiert auf >32T Tokens mit dem Muon-Optimierer): Die Kombination aus **Compressed Sparse Attention (CSA)** und **Heavily Compressed Attention (HCA)** senkte den Rechenaufwand bei 1M Kontext auf 27 % der FLOPs und den KV-Cache-Speicher auf 10 % des V3.2-Niveaus (veröffentlichte Reviews und Release-Materialien berichten 93–94 % bei LiveCodeBench, >90 % bei GPQA Diamond und 62,7 bei DeepSWE)31.  
Im Anschluss an das visuell-agentische **Kimi K2.5** (arXiv:2602.02276) veröffentlichte das Team von Moonshot AI die Methode **Attention Residuals (AttnRes)** (arXiv:2603.15031), die die gleichförmige Akkumulation des Residual-Streams durch lernbare Block-Softmax-Attention entlang der Tiefenachse über vorangehende Schichten ersetzt, und stellte im Juli 2026 das damals größte 2,8-Billionen-Parameter-Flaggschiff **Kimi K3** als Open Source bereit (arXiv:2607.24653, 104B aktive Parameter – 16 von 896 gerouteten \+ 2 gemeinsamen Experten, 1M-Fenster, nativer MXFP4-Checkpoint, Nr. 443\)4. Kimi K3 verwendet eine 3:1-Verschränkung aus linearen **KDA**-Schichten (mit einem nach unten begrenzten Sigmoid-Log-Decay, der innerhalb des BF16-Dynamikbereichs auf dichten Tensor-Core-Matrixkernen Platz findet) und globalen **Gated-MLA-Schichten ganz ohne Positionskodierung (NoPE)** sowie **Normalized LatentMoE** mit einer RMSNorm-Schicht vor der Up-Projektion4. Die Reihe großer MoEs mit Sparse Attention wurde durch **GLM-5** (arXiv:2602.15763, 744B-A40B, MLA \+ DSA \+ das asynchrone agentische RL APRIL, 77,8 % auf SWE-bench Verified und 50,4 im AA Index v4.0)321, **Tencent Hy4** (770B-A49B, Gated MLA \+ DSA mit einem schichtübergreifenden IndexCache und 4-spurigen Hyper-Connections iHC)1 sowie **Meta Muse Spark Open** (816B-A42B)1 ergänzt.  
Am Pol kompakter lokaler Systeme führte **Google Gemma 4** (arXiv:2607.02770, Apache 2.0, Größen E2B, E4B, 12B Unified, 26B-A4B MoE und 31B Dense) gleich drei architektonische Mechanismen ein: schichtweise Embedding-Tabellen, **Per-Layer Embeddings (PLE)**, in den kleineren Modellen; eine vollständig **encoderfreie Projektion (Encoder-Free)** roher 40-ms-Audio-Chunks und Bild-Patches direkt in den Decoder beim 12B Unified; sowie die **Wiederverwendung von Keys als Values (![](images/image320.png))** zusammen mit partieller Rotation, ![](images/image67.png)**\-RoPE (![](images/image321.png))**, in den globalen Attention-Schichten (Verhältnis lokal zu global von 5:1), was den globalen KV-Cache um **37,5 %** reduzierte73. Trotz hoher Werte bei Mathematik- und Wissenschafts-Benchmarks (89,2 % bei AIME 2026 und 84,3 % bei GPQA Diamond für das 31B im Thinking-Modus) stellte das unabhängige Archiv Artificial Analysis v5.0.1 fest, dass das 31B-Modell bei komplexen mehrstufigen agentischen Szenarien hinter großen Billionen-Parameter-Systemen zurückbleibt324.

### **3:1-Hybride (Qwen 3.8, Nemotron 3/3.5), Mamba-3, FlashAttention-4 und geschleifte Diffusionsmodelle**

Die Hybridisierung aus linearem Matrix-Speicher und spärlicher Voll-Attention etablierte sich in **Alibaba Qwen 3.8-27B** (August 2026, Apache 2.0, eine dichte VLM-Architektur mit 64 Schichten: 16 Blöcke aus 3 **Gated DeltaNet**-Schichten und 1 **Gated Attention**-Schicht, parallel zum geschlossenen Flaggschiff 2.4T-A95B Qwen 3.8-Max)11. Die 48 Gated-DeltaNet-Schichten speichern feste Zustandsmatrizen von 48 Value-Heads ![](images/image322.png) und belegen bei jeder Sequenzlänge konstante **72,0 MiB in BF16** (**144,0 MiB / 151,0 MB in FP32**), während die 16 Gated-Attention-Schichten viermal weniger KV-Cache-Speicher benötigen als ein einheitlicher 64-Schichten-Transformer30. In der Familie **NVIDIA Nemotron 3 Super** (120B-A12B, arXiv:2604.12374), **Nemotron 3 Ultra** (550B-A55B, 108 Schichten, arXiv:2606.15007) und **Nemotron 3.5 Super & Lightning** (arXiv:2610.38095) wird ein Mamba-2 \+ GQA-Hybrid mit **LatentMoE** (![](images/image323.png)) und einem rekursiven MTP-Drafter für spekulatives Dekodieren bei Kontexten von bis zu 1M Tokens kombiniert27.  
Die zentralen SSM- und Attention-Kernel selbst erhielten ein grundlegendes Update. Aakash Lahoti, Tri Dao, Albert Gu et al. präsentierten **Mamba-3** (arXiv:2603.15569, ICLR 2026\)32: Der Übergang zu einer **exponentiell-trapezoidalen Diskretisierung** zweiter Ordnung ![](images/image324.png) machte eine externe 1D-Faltung überflüssig, **komplexwertige Zustandsübergänge** (äquivalent zu einer eingabeabhängigen **RoPE**-Rotation) ermöglichten die Verfolgung der Parität (Parity) mit 100 % Genauigkeit, und die Rang-![](images/image11.png)-**MIMO-Formulierung** erhöhte die arithmetische Intensität der Dekodierung um das 4-Fache ohne Anstieg der Latenz, wobei der Zustand ![](images/image325.png) dem früheren ![](images/image326.png) entspricht329. Ali Hatamizadeh, Yejin Choi und Jan Kautz trennten die Erase- und Write-Gates in **Gated DeltaNet-2** (arXiv:2605.22791)248, und Tri Daos Labor veröffentlichte **FlashAttention-4** (arXiv:2603.05451) für die asymmetrische Skalierung von **NVIDIA-Blackwell-(B200/GB200)**-Beschleunigern: Eine polynomiale Emulation der Exponentialfunktion auf FMA-Einheiten und das **bedingte Überspringen der Online-Softmax-Neuskalierung** bei ![](images/image327.png) lieferten 1.600 TFLOPs/s (71 % der Spitzenleistung), während das Schreiben des Kernels in der Python-**CuTe-DSL** die Kompilierzeit im Vergleich zu C++-Templates um den Faktor 20–30 verkürzte223. An der Schnittstelle von Schleifen und Diffusion entwickelten Sanghyun Lee et al. **Looped Diffusion Language Models (LoopMDM)** (arXiv:2605.26106, NeurIPS 2026), die die früh-mittleren Schichten eines Masked-Diffusion-LM in Schleifen durchlaufen und dabei Einsparungen von bis zu **3,34× der Trainings-FLOPs** erzielen188 (weiterentwickelt in **Looped UDLMs**, arXiv:2610.3006656); ebenfalls veröffentlicht wurden eine Studie zur Sättigung des 7B-Coders **LoopCoder-v2 (PLT-7B)** (arXiv:2606.18023)38, **Hyperloop Transformers** (arXiv:2604.21254)334, **LoopFold** (arXiv:2610.35556)194 sowie das offene Looped-MoE-Modell **Inkling 2 Mini** (Thinking Machines Lab, 26.4B-A3.4B, 3 Durchläufe durch die mittleren Schichten \+ AttnRes)197.

### **Synchrone Audio-Video-Synthese LTX-2.5 und Vollduplex-Sprachagenten mit Tools**

In der generativen Videotechnik veröffentlichte Lightricks **LTX-2** (arXiv:2601.03233, ein asymmetrisches Two-Stream-DiT mit einem 14B-Videostream mit 3D-RoPE und einem 5B-Audiostream mit 1D-RoPE, verbunden durch bidirektionale Cross-Attention über die Zeit)335 und brachte im August 2026 das 22-Milliarden-Parameter-Modell **LTX-2.5** heraus (Gemma-4-12B-Text-Encoder, Generierung von synchronisiertem Video bis zu 4K und bis zu 20 s Länge zusammen mit 24-kHz-Stereoton in einem einzigen Durchlauf, Multi-Shot-Szenenkontinuität und IC-LoRA-Steuerung)258, während in der Bildgenerierung der entkoppelte Transformer **DDT-XL/2** von Wang et al. (CVPR 2026, arXiv:2504.05741) den FID auf ImageNet 256×256 auf **1,26** senkte219. Im Bereich Vollduplex-Sprache präsentierte das NVIDIA-Team **PersonaPlex 7B** (arXiv:2602.06053, ein im Kontext fixierter hybrider Prompt aus Rolle und Stimmprobe auf der Moshi \+ Mimi-Architektur: Natürlichkeit DMOS **3,90 ± 0,15** und Stimmklon-Ähnlichkeit SSIM **0,57**)68 sowie **NemotronLabs VoiceChat** (arXiv:2609.21967, das erste offene Full-Duplex-STS-Modell mit nativem Tool Calling, unterstützender RNN-T-Transkription, 100 % Unterbrechungsbehandlung und 93 % Sprachfortsetzung nach Einwürfen des Zuhörers)69. Vervollständigt wurde der Streaming-Voice-Stack durch **Qwen3-TTS** (arXiv:2601.15621, ein kausaler 12,5-Hz-Zweig mit einem 16-Codebook-MTP und einer First-Packet-Latenz von etwa **97–100 ms**) und **Qwen-Audio-3.0-TTS** (arXiv:2607.23938)54, **Qwen3.5-Omni** (arXiv:2604.15804, ARIA-Alignment)342, **Fish Audio S2-Pro** (arXiv:2603.08823, TTFA ~100 ms, RTF 0,195) und **Drama 3** (arXiv:2610.18010)158, **Kyutai Pocket TTS** (100M Parameter, MIT), das 6× schneller als Echtzeit auf zwei Laptop-CPU-Kernen läuft344, das Streaming-Modell **Mistral Voxtral Realtime** (arXiv:2602.11298, 480 ms Latenz)345, **GigaAM Multilingual** (arXiv:2607.10371, Interspeech 2026\)346 sowie das zweizweigige **Nemotron 3.5 Transcribe** (TDT \+ Sortformer-Diarizer)348.

## **2027**

**Domänen:** Attention/LLM Loops/SSM Diffusion Video Optimierung  
Das Forschungsprogramm für **2027**, das bis November 2026 durch angenommene Publikationen der Winter-Frühjahrskonferenzen **WACV 2027**, **AAAI / IAAI 2027**, **WSDM 2027**, **DATE 2027** sowie den offenen Peer-Review-Korpus von 37.028 **ICLR-2027**-Einreichungen auf OpenReview festgelegt wurde, konzentriert sich auf die theoretische Vereinheitlichung generativer Paradigmen und auf die Beseitigung subtiler numerisch-phasenbezogener Pathologien hybrider und geschleifter Netzwerke15. In dem bei der WACV 2027 angenommenen Paper von Amandeep Kumar, Nithin Nair und Vishal Patel, *"Scale-wise VAR is Secretly Discrete Diffusion"* (Nr. 444\)17, wird streng bewiesen, dass visuelle autoregressive Next-Scale-Prediction-Modelle (VAR) funktional äquivalent zu skalenweiser diskreter maskierter Diffusion in einem multiskaligen latenten Raum sind. Die Tagungsbände der WACV 2027 und AAAI/IAAI 2027 präsentieren zudem die Video-Masked-Transformer für Langzeitsegmentierung **LVMT** (Norouzi et al.)16, One-Step-Flow-Schemata (arXiv:2608.09579), die Diffusionsdecoder **PixCell** (arXiv:2611.01141), strukturelle Attention-Biases (arXiv:2611.04657) sowie industrielle Architekturen für begrenztes autoritatives Retrieval (arXiv:2611.20398)19.  
Drei grundlegende Mechanismen der nächsten Generation wurden im ICLR-2027-Peer-Review-Korpus identifiziert. Erstens zeigte eine Analyse der Chunk-basierten KV-Cache-Kompression (*"Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression"*), dass bei Modellen der DeepSeek-V4-Klasse die Genauigkeit beim Fakten-Retrieval in Abhängigkeit von der Phase der Token-Position relativ zu den Grenzen des Kompressionsfensters aufgrund der Herausbildung phasenspezialisierter Heads um bis zu **40 Prozentpunkte** variiert15. Zweitens wies eine Arbeit zur numerischen Stabilität des Attention-Backward-Passes (OpenReview:LJvGaCWmFh) nach, dass späte Gradientenexplosionen beim Training mit **BF16 FlashAttention-3** dadurch verursacht werden, dass BF16-Rundungen das exakte Erhaltungsgesetz für die Summe der Gradienten einer Softmax-Zeile verletzen (medianer Query-Gradientenfehler 219 %), und schlug eine Korrektur des Backward-Kernels vor, die den Fehler bei Kosten von lediglich 4,7 % pro Schritt auf **0,34 % / 0,37 %** (FP32-Niveau) reduziert352. Drittens wurden vorgeschlagen: **Variable-Width ("Hourglass") Transformers**, die sich in der Mitte verjüngen, verschachtelte **Matryoshka Language Model Suites** (36 % Einsparung beim Trainings-Compute für eine Familie verschiedener Modellgrößen) sowie die Methode **SafeBridge** zur Ausrichtung der Sicherheit geschleifter Modelle über alle Rekursionstiefen hinweg – als Reaktion auf die Entdeckung, dass eine Halbierung der Schleifenanzahl bei der Inferenz in Ouro und Huginn zwar 89 % der Genauigkeit auf GSM8K erhält, jedoch den sich spät ausbildenden Refusal-Vektor zerstört und die Anfälligkeit für schädliche Anfragen um das 5,3- bis 9,9-Fache erhöht15.
## **Anhang A. Übersichtstabellen zu Architekturen, Benchmarks, Statistiken und Repositories**

### **Tabelle A.1. Vollständige chronologische Matrix der Architekturen und Mechanismen (1958–2027, Ein-Jahres-Schritt)**

| Jahr | Domäne / Tags | Schlüsselarchitektur / Algorithmus | Zentraler mathematischer Mechanismus | Meilensteine, Autoren und Bibliographienummer |
| :---- | :---- | :---- | :---- | :---- |
| **1958** | Grundlagen | Perceptron Mark I | Hyperebene ![](images/image328.png), Fehlerkorrektur | Rosenblatt (Nr. 1), von Neumann (Nr. 2\) |
| **1959** | Encoder Grundlagen | Pandemonium; TD-Dameprogramm (TD Checkers); rezeptive Felder in V1 | Parallele Selektion ![](images/image82.png); zeitliche Differenz (Temporal Difference) der Stellungsbewertung | Hubel & Wiesel (Nr. 3), Selfridge (Nr. 4), Samuel (Nr. 5\) |
| **1960** | Grundlagen Optimierung | ADALINE / LMS-Regel; Konjugierte Gradienten | Delta-Regel ![](images/image329.png); kontinuierliche adjungierte ODEs | Widrow & Hoff (Nr. 6), Kelley (Nr. 7\)7 |
| **1961** | Schleifen Speicher | Die Lernmatrix; Mnemonische Gleichungen | Heteroassoziativer Matrixspeicher ![](images/image89.png) | Steinbuch (Nr. 8\)91, Caianiello (Nr. 9\) |
| **1962** | Grundlagen Encoder | Perzeptron-Konvergenztheorem; MADALINE | Fehlerschranke ![](images/image330.png); einfache und komplexe Zellen des Kortex | Novikoff (Nr. 10\)93, Hubel & Wiesel (Nr. 14\) |
| **1963** | Grundlagen Optimierung | Verallgemeinertes Porträt (lineare SVM) | Hyperebene mit maximalem Margin ![](images/image331.png) | Vapnik & Lerner (Nr. 15\)98 |
| **1964** | Optimierung Grundlagen | Polyak-Momentum-Verfahren; Potentialfunktionen | Heavy-Ball-Methode ![](images/image332.png); Kernel-Trick; Vorwärts-AD | Polyak (Nr. 18\)101, Aizerman et al. (Nr. 19), Wengert (Nr. 20\) |
| **1965** | Grundlagen | Erste tiefe MLPs; Theorem von Cover | Schichtweise Auswahl von Kolmogorov-Gabor-Polynomen; Anzahl der Dichotomien ![](images/image333.png) | Ivakhnenko & Lapa (Nr. 21\)7, Cover (Nr. 22\) |
| **1966** | Optimierung Grundlagen | Minimierung des mittleren Risikos beim Lernen | Stochastische Approximation ![](images/image121.png) | Tsypkin (Nr. 25\)106, Braverman (Nr. 26\) |
| **1967** | Grundlagen Optimierung | End-to-End-Mehrschicht-SGD; Sinkhorn-Knopp | Gradientenabstieg in einem 5-Schicht-Netzwerk; Projektion doppelt stochastischer Matrizen | Amari (Nr. 28\)21, Sinkhorn & Knopp (Nr. 30\)61 |
| **1968** | Grundlagen Schleifen | GMDH; Outstar-Netzwerke; VC-Theorie | Validierungsregularisierung der Tiefe; STM/LTM-Plastizitätsgleichungen | Ivakhnenko (Nr. 31), Grossberg (Nr. 32), Vapnik (Nr. 33\) |
| **1969** | Grundlagen Encoder | Grenzen von Perzeptronen; Analoge ReLU | Nicht-Separierbarkeit von XOR durch eine einzelne Schicht; mehrschichtiger Gleichrichter (Rectifier) ![](images/image334.png) | Minsky & Papert (Nr. 34), Bryson & Ho (Nr. 35), Fukushima (Nr. 36\)85 |
| **1970** | Grundlagen Optimierung | Rückwärtsmodus der automatischen Differentiation; BFGS | Exakte Kettenregel auf einem Graphen ![](images/image335.png); Quasi-Newton-Verfahren | Linnainmaa (Nr. 37\)113, BFGS (Nr. 38\) |
| **1971** | Grundlagen Speicher | 8-Schicht-GMDH-Netzwerk; Archicortex-Theorie | Tiefes Polynomnetzwerk; dünnbesetzter Assoziativspeicher des Hippocampus | Ivakhnenko (Nr. 40\)115, Marr (Nr. 41\) |
| **1972** | Schleifen Speicher | Amari-Hopfield-Netzwerk; Wilson-Cowan-Populationen | Rekurrente Attraktoren ![](images/image336.png); E-I-Grenzzyklen | Amari (Nr. 42\)115, Kohonen (Nr. 43), Wilson & Cowan (Nr. 46\)120 |
| **1973** | Encoder Schleifen | Selbstorganisation des V1-Kortex; Shunting-Netzwerke | Kompetitive Hebb-Regel mit ![](images/image137.png)\-Normierung der Gewichte; divisiver Kontrast | von der Malsburg (Nr. 47\)123, Grossberg (Nr. 48\) |
| **1974** | Grundlagen Schleifen | Backpropagation für neuronale Netze; Spin-Modell des Gehirns | Dynamische Rückführung von Ableitungen; Ising-Verteilung mit Temperatur | Werbos (Nr. 50\)123, Little (Nr. 51\)127 |
| **1975** | Encoder Speicher | Cognitron; CMAC; SK-Spinglas | Divisive Inhibition von Schichten; lokale Hash-Codierung; SK-Hamiltonoperator | Fukushima (Nr. 52\)122, Albus (Nr. 53), SK (Nr. 54\) |
| **1976** | Optimierung Schleifen | Rückwärts-AD im Druck (BIT); Vorläufer von ART | Taylor-Entwicklung mit Speicher-Trade-off; Stabilitäts-Plastizitäts-Dilemma | Linnainmaa (Nr. 56\)23, Grossberg (Nr. 57\) |
| **1977** | Schleifen Optimierung | Brain-State-in-a-Box (BSB); EM-Algorithmus | Attraktoren im Hyperwürfel ![](images/image337.png); untere Schranke für die Likelihood latenter Variablen | Anderson et al. (Nr. 59\)122, Dempster et al. (Nr. 62\) |
| **1978** | Speicher Grundlagen | Synaptische Speicherkapazität; BIC-Kriterium | Skalierung der Speicherkapazität ![](images/image146.png) mit der Anzahl der Synapsen | Little & Shaw (Nr. 63\)127, Schwarz (Nr. 64\) |
| **1979** | Encoder | Neocognitron (Erstveröffentlichung) | Kaskade gemeinsamer Ebenen von ![](images/image74.png)\-Zellen (Faltung) und ![](images/image147.png)\-Zellen (Pooling) | Fukushima (Nr. 67\)86 |
| **1980** | Encoder Optimierung | Neocognitron (internat.); Baur-Strassen-Schranke | Verschiebungsinvarianz durch eine Kaskade ![](images/image338.png); Abschätzung der Gradientenkomplexität ![](images/image339.png) | Fukushima (Nr. 69\)129, Baur & Strassen (Nr. 71\) |
| **1981** | Speicher Schleifen | Verteilte Repräsentationen; Assoziatives RL | Interaktive Aktivierung von Merkmalen; Suchgradient durch Verstärkung (Reinforcement) | Hinton & Anderson (Nr. 72), Barto et al. (Nr. 74\) |
| **1982** | Schleifen Encoder | Hopfield-Netzwerk; Kohonen-Karten (SOM); Oja-Regel | Lyapunov-Funktion ![](images/image340.png); topographisches Lernen; neuronale PCA | Hopfield (Nr. 75), Werbos (Nr. 76), Kohonen (Nr. 77), Oja (Nr. 78\) |
| **1983** | Optimierung Schleifen | Beschleunigtes Nesterov-Verfahren; Simulated Annealing | Optimaler Abstieg ![](images/image161.png) an einem Look-ahead-Punkt; Actor-Critic-RL | Nesterov (Nr. 81\)143, Kirkpatrick (Nr. 82), Barto (Nr. 83\) |
| **1984** | Grundlagen Diffusion | PAC-Lernen; Kontinuierliches Hopfield-Netzwerk; Gibbs-Sampler | Polynomielle Lernbarkeit ![](images/image341.png); MCMC-Relaxation auf MRF-Feldern | Valiant (Nr. 84\)147, Hopfield (Nr. 85), Geman (Nr. 86\) |
| **1985** | Grundlagen Diffusion | Boltzmann-Maschine; Unabhängige Herleitungen von Backpropagation | Gradient der Differenz von Phasenkorrelationen ![](images/image342.png) | Ackley, Hinton & Sejnowski (Nr. 88\)150, LeCun (Nr. 89\) |
| **1986** | Grundlagen Schleifen | MLP \+ Backpropagation; RBM (Harmonium); Jordan-RNN | Kettengradient verborgener Repräsentationen ![](images/image343.png); bipartite Energie ohne Zyklen | Rumelhart, Hinton & Williams (Nr. 92), Smolensky (Nr. 94), Jordan (Nr. 95\) |
| **1987** | STT Schleifen | TDNN; Fast Weights; Autoencoder-Stack | 1D-Faltung über die Zeit für Sprache; plastisches kontextuelles Gewichtsinkrement | Waibel (Nr. 97), Hinton & Plaut (Nr. 98), Ballard (Nr. 99), Pineda (Nr. 101\) |
| **1988** | Encoder Optimierung | 2D-CNN mit Backpropagation; RBF-Netzwerke; TD(![](images/image180.png))-Lernen | Zweidimensionale Faltung mit fehlergesteuertem Lernen; Bootstrapping des Bellman-Residuums | Zhang (Nr. 102\)20, Broomhead (Nr. 103), Sutton (Nr. 104\) |
| **1989** | Encoder Grundlagen | Faltungsnetzwerk nach LeCun (USPS); Approximationstheorem | End-to-End-Backprop durch 2D-Kernel mit Stride; Dichte von MLPs in ![](images/image344.png); Q-Learning | LeCun et al. (Nr. 107), Cybenko (Nr. 108), Hornik (Nr. 109), Watkins (Nr. 111\) |
| **1990** | Schleifen Optimierung | Elman-Netzwerk (Simple RNN); BPTT; Optimal Brain Damage | Verborgener Kontext ![](images/image345.png); Pruning über die Diagonale der Hesse-Matrix | Elman (Nr. 114), Werbos (Nr. 115), LeCun et al. (Nr. 116), Schmidhuber (Nr. 117\) |
| **1991** | MoE Schleifen Attention | Mixture of Experts; Verschwindende Gradienten (Gradient Vanishing); Fast Weights | Gating-Netzwerk ![](images/image346.png); Analyse von ![](images/image347.png); lineare Self-Attention | Jacobs et al. (Nr. 119), Hochreiter (Nr. 120), Schmidhuber (Nr. 121\)22 |
| **1992** | Optimierung Schleifen | REINFORCE; Neural History Compressor; Polyak-Mittelung | Policy-Gradient ![](images/image348.png); RNN-Destillation; Trajektorienmittelung von SGD | Williams (Nr. 124), Schmidhuber (Nr. 125), Polyak & Juditsky (Nr. 126\) |
| **1993** | Encoder Grundlagen | Siamesische Netzwerke; Variationelles MDL; Barron-Schranke | Metrische Türme mit geteilten Gewichten; freie Energie der Gewichte; OBS-Pruning | Bromley & LeCun (Nr. 129), Hinton & van Camp (Nr. 130), Barron (Nr. 131\) |
| **1994** | Schleifen MoE | Theorem über Langzeitabhängigkeiten; Hierarchisches MoE | Unvereinbarkeit von stabiler Speicherung und dem Gradienten in RNNs; Operator ![](images/image349.png) in ![](images/image198.png) | Bengio et al. (Nr. 133), Jordan & Jacobs (Nr. 134), Pearlmutter (Nr. 135\) |
| **1995** | Grundlagen Diffusion | Helmholtz-Maschine (Wake-Sleep); Soft-Margin-SVM | Generator-/Inferenznetzwerkpaar ![](images/image350.png); Maximierung der Transinformation (Mutual Information) | Hinton et al. (Nr. 137), Cortes & Vapnik (Nr. 139), Bishop (Nr. 141\) |
| **1996** | Encoder Grundlagen | Sparse Coding von V1; Gaußscher Grenzwert bei unendlicher Breite | ![](images/image137.png)\-Rekonstruktion mit übervollständigem Wörterbuch; Konvergenz von ![](images/image202.png) gegen NNGP | Olshausen & Field (Nr. 142), Neal (Nr. 143), Goller & Küchler (Nr. 144\) |
| **1997** | Schleifen Speicher | LSTM; Bidirektionales RNN (BiRNN); Flache Minima | Additive Zelle ![](images/image203.png) (CEC); Vorwärts- und Rückwärtszweige der Zeit | Hochreiter & Schmidhuber (Nr. 146), Schuster & Paliwal (Nr. 147\) |
| **1998** | Encoder Optimierung | LeNet-5; Natürlicher Gradient nach Amari | Conv-Pool-FC-Kaskade \+ Graph Transformer Network; Fisher-Metrik ![](images/image351.png) | LeCun et al. (Nr. 150), Amari (Nr. 152), Sutton & Barto (Nr. 153\) |
| **1999** | Schleifen Grundlagen | LSTM-Forget-Gate; Nicht-negative Matrixfaktorisierung (NMF) | Multiplikatives Zurücksetzen ![](images/image352.png); additive Merkmale ![](images/image212.png) | Gers, Schmidhuber & Cummins (Nr. 155\)155, Lee & Seung (Nr. 156\) |
| **2000** | Schleifen Grundlagen | Peephole-LSTM; Softplus; Mannigfaltigkeitslernen (Manifold Learning, Isomap/LLE) | Kopplung der Zelle ![](images/image214.png) mit den Gates; glatte Aktivierung ![](images/image353.png) | Gers et al. (Nr. 158, 159), Dugas et al. (Nr. 160), Tenenbaum (Nr. 161\) |
| **2001** | Schleifen Encoder | Echo-State-Netzwerke (ESN); Conditional Random Fields (CRF) | Abklingendes Reservoir ![](images/image354.png); globale Normierung von Pfaden ![](images/image355.png) | Jaeger (Nr. 163), Lafferty et al. (Nr. 164), Hastie et al. (Nr. 165\) |
| **2002** | Diffusion Grundlagen | Kontrastive Divergenz (CD\-![](images/image2.png)); Strukturiertes Perzeptron | Einstufige MCMC-Schätzung des RBM-Gradienten aus Daten; Torch-Bibliothek | Hinton (Nr. 166), Collins (Nr. 168), Collobert et al. (Nr. 169\) |
| **2003** | Grundlagen Attention/LLM | Neuronales probabilistisches Sprachmodell (NPLM) | Dichte lernbare Wort-Embeddings ![](images/image356.png); elastische Verzerrungen für CNNs | Bengio et al. (Nr. 170), Simard et al. (Nr. 171), MacKay (Nr. 172\) |
| **2004** | Optimierung Grundlagen | Erste GPU-Beschleunigung neuronaler Netze; ![](images/image137.png)- vs. ![](images/image226.png)-Theorie | Matrixoperationen in GPU-Shadern (20×); logarithmische Komplexität ![](images/image137.png) | Oh & Jung (Nr. 173), Ng (Nr. 174), Welling et al. (Nr. 175\) |
| **2005** | Diffusion STT Grundlagen | Score Matching; BiLSTM für Sprache; Graph Neural Networks (GNN) | Schätzung von ![](images/image357.png) ohne die Zustandssumme ![](images/image229.png); hierarchisches Softmax | Hyvärinen (Nr. 176\)163, Graves (Nr. 177), Gori et al. (Nr. 179\) |
| **2006** | STT Grundlagen | CTC; Deep Belief Networks (DBN) und Autoencoder | Summierung von Alignments mit dem Blank-Symbol ![](images/image235.png); schichtweiser Stack aus RBMs | Graves et al. (Nr. 181), Hinton et al. (Nr. 182, 183), Bishop (Nr. 185\) |
| **2007** | Grundlagen Optimierung | Asymptotik von SGD auf großen Datenmengen; Autoencoder-Stack | Optimalität von SGD erster Ordnung unter einer Rechenzeitbegrenzung | Bengio et al. (Nr. 186), Bottou & Bousquet (Nr. 187), Mnih (Nr. 188\) |
| **2008** | Encoder Diffusion | Denoising Autoencoder (DAE); Vereinheitlichtes CNN-NLP | Rekonstruktion von sauberem ![](images/image241.png) aus verrauschtem ![](images/image358.png); Multitask-Embeddings; t-SNE | Vincent et al. (Nr. 190), Collobert & Weston (Nr. 191), t-SNE (Nr. 192\) |
| **2009** | Encoder Optimierung | ImageNet; Deep Learning auf CUDA; Curriculum Learning | Skalierung auf 14 Mio. Bilder und CUDA (70×); Schwierigkeitszeitplan (Difficulty Schedule) | Deng et al. (Nr. 193), Raina, Madhavan & Ng (Nr. 194), Bengio (Nr. 195\) |
| **2010** | Grundlagen Optimierung | Xavier-Initialisierung; ReLU in tiefen Netzen; RNNLM; NCE | Varianzerhaltung ![](images/image359.png); stückweise Linearität ![](images/image152.png); Theano | Glorot & Bengio (Nr. 198), Nair & Hinton (Nr. 199), Mikolov (Nr. 200\) |
| **2011** | Optimierung Diffusion | AdaGrad; Denoising Score Matching (DSM); CD-DNN-HMM | Koordinatenweise Skalierung ![](images/image360.png); Äquivalenz von DAE und ![](images/image361.png) | Duchi et al. (Nr. 204), Vincent (Nr. 205\)166, Seide et al. (Nr. 208\) |
| **2012** | Encoder STT | AlexNet; RNN-Transducer (RNN-T); Dropout; RMSProp | Tiefes GPU-CNN mit ReLU und Dropout; gemeinsames Joiner-Gitter ![](images/image253.png) für Online-ASR | Krizhevsky et al. (Nr. 210\)167, Graves (Nr. 211), Hinton (Nr. 212\) |
| **2013** | Encoder Diffusion | Variational Autoencoder (VAE); Word2Vec; NiN; DQN | Untere ELBO-Schranke \+ Reparametrisierung ![](images/image362.png); kontrastives Skip-Gram | Kingma & Welling (Nr. 217), Mikolov (Nr. 219), Lin (Nr. 220), Mnih (Nr. 222\) |
| **2014** | Attention Diffusion | Seq2Seq \+ Bahdanau Attention; GRU; GAN; Adam-Optimierer | Weiches Alignment des Kontexts ![](images/image363.png); Minimax ![](images/image364.png); adaptive Momente | Sutskever (Nr. 225), Bahdanau (Nr. 226), Cho (Nr. 227), GAN (Nr. 229), Adam (Nr. 230\) |
| **2015** | Grundlagen Diffusion | ResNet \+ Kaiming-Init; BatchNorm; U-Net; Diffusion | Identitäts-Shortcut ![](images/image365.png); Skip-Encoder-Decoder; Inversion einer Markow-Kette | He et al. (Nr. 237), Ioffe (Nr. 239), U-Net (Nr. 240), Sohl-Dickstein (Nr. 241\) |
| **2016** | TTS Schleifen Grundlagen | LayerNorm; Pre-LN ResNet; ACT; GELU; WaveNet | Normierung über Token-Merkmale; lernbares Schleifen-Halte-Gate (Loop Halting Gate); dilatierte Faltungen | Ba (Nr. 249), He (Nr. 250), Graves (Nr. 251), GELU (Nr. 252), WaveNet (Nr. 253\) |
| **2017** | Attention/LLM MoE TTS | Kanonischer Transformer; Sparse MoE; VQ-VAE; AdamW; PPO | ![](images/image366.png); Top\-![](images/image306.png)-Routing; diskretes Codebook; entkoppelter Weight Decay | Vaswani (Nr. 260), Shazeer (Nr. 261), VQ-VAE (Nr. 262), AdamW (Nr. 265), PPO (Nr. 266\) |
| **2018** | Encoder LLM Schleifen | BERT; GPT-1; Universal Transformer; Neural ODE; InfoNCE; Shampoo | Bidirektionales MLM vs. kausales AR; Transformer-Schleife mit ACT; kontinuierliche Tiefe | Devlin (Nr. 274), Radford (Nr. 273), Dehghani (Nr. 275), Chen (Nr. 276), Shampoo (Nr. 282\) |
| **2019** | Attention/LLM Schleifen TTS | GPT-2; RMSNorm; MQA; DEQ; FastSpeech; NCSN; ZeRO/Megatron | Normierung ohne Verschiebung (Shift); ein einzelner KV-Head; impliziter Fixpunkt ![](images/image178.png); Längenregulator (Length Regulator) | Radford (Nr. 285), RMSNorm (Nr. 286), MQA (Nr. 287), DEQ (Nr. 288), FastSpeech (Nr. 292\) |
| **2020** | LLM Diffusion STT | GPT-3 & Scaling Laws; SwiGLU; Linear Attn; DDPM/SDE; ViT; Conformer | Gegatetes FFN; Kernel ![](images/image367.png); Rauschverlust ![](images/image368.png); 16×16-Patches; Conv+Attn-Hybrid | Brown (Nr. 300), SwiGLU (Nr. 301), DDPM (Nr. 303), ViT (Nr. 306), Conformer (Nr. 307\) |
| **2021** | LLM Schleifen/SSM TTS | RoPE; ALiBi; Switch MoE; LoRA; CLIP; S4; VITS; SoundStream; LDM | Komplexe Rotation ![](images/image369.png); Adapter ![](images/image370.png) vom Rang ![](images/image371.png); NPLR-SSM; RVQ-Audiocodec; Diffusion in einem VAE | RoPE (Nr. 316), LoRA (Nr. 319), CLIP (Nr. 320), S4 (Nr. 324), SoundStream (Nr. 327), LDM (Nr. 331\) |
| **2022** | LLM Diffusion STT | FlashAttention; Chinchilla; DiT; Flow Matching / Rectified Flow; Whisper | Kachelung (Tiling) im SRAM mit Online-Softmax; ![](images/image372.png); adaLN-Zero-Transformer; gerade ODEs ![](images/image373.png) | Dao (Nr. 332), Chinchilla (Nr. 334), Rectified Flow (Nr. 338), DiT (Nr. 341), Whisper (Nr. 342\) |
| **2023** | LLM Schleifen/SSM STS | GQA; vLLM; Mixtral 8x7B; Mamba (S6); RWKV/RetNet; SigLIP; VALL-E; TDT; DPO | Gruppiertes KV; eingabeabhängiges ![](images/image58.png); Sigmoid-Verlustfunktion (Sigmoid Loss); Frame-Skipping nach Dauer | GQA (Nr. 347), Mamba (Nr. 356), SigLIP (Nr. 358), VALL-E (Nr. 362), TDT (Nr. 366), DPO (Nr. 353\) |
| **2024** | LLM MoE Schleifen STS | DeepSeek-V2/V3 (MLA, Aux-Free MoE, MTP); Mamba-2; xLSTM; GDN; MMDiT; Moshi | Niedrigrangiger KV-Cache von MLA; Bias-basierte Lastverteilung ![](images/image374.png); Delta-Regel ![](images/image20.png); Vollduplex 160 ms (Mimi) | DeepSeek (Nr. 371, 372), Mamba-2 (Nr. 379), GDN (Nr. 382), HunyuanVideo (Nr. 394), Moshi (Nr. 400\) |
| **2025** | LLM Schleifen Diffusion Video | DeepSeek-R1 & V3.2 (DSA) & mHC; Kimi K2 (MuonClip) & KDA; Huginn/Ouro/PLT; LLaDA/Mercury; Wan 2.2 | Verifizierbares GRPO; Sinkhorn-Projektion auf das Birkhoff-Polytop; latente Schleifen; dLLM; MoE-Video | R1 (Nr. 406), V3.2 (Nr. 408), mHC (Nr. 409), K2 (Nr. 411), Huginn (Nr. 417), Ouro (Nr. 418), LLaDA (Nr. 424\) |
| **2026** | LLM Hybride Video STS | DeepSeek V4 Pro; Kimi K3 (AttnRes); Gemma 4; Qwen 3.8; Nemotron 3/3.5; Mamba-3; FA-4; LTX-2.5; PersonaPlex | CSA+HCA (10 % KV); Attention über die Tiefe; ![](images/image320.png) \+ ![](images/image67.png)\-RoPE; 3:1-GDN-Hybrid; komplexes MIMO-SSM; Audio-Video-DiT | K3 (Nr. 443\)4, Gemma 4156, Qwen 3.830, Mamba-332, LTX-2.5297 |
| **2027** | LLM Diffusion Optimierung | Scale-wise VAR \= dLLM; Phasenanalyse des DeepSeek-V4-KV; Exaktes BF16 FA-bwd; Hourglass LM; SafeBridge | Isomorphie von VAR und maskierter Diffusion; Erhaltungssatz des Softmax-Gradienten; Sicherheit über Schleifen hinweg | Kumar et al. (WACV'27, Nr. 444\)17, OpenReview ICLR'2715 |

Zwei prägende systemische Verschiebungen in offenen Spracharchitekturen der Jahre 2024–2026 liegen auf der Ebene der GPU-Speicherverwaltung: eine radikale Kompression des Kontextzustands (durch den niedrigrangigen MLA-Cache und den Ersatz von 75 % der Attention-Schichten durch den längenunabhängigen konstanten Matrixspeicher von Gated DeltaNet oder KDA) sowie der Übergang zu ultradünnbesetzter Gewichtsaktivierung, bei der aus einer gesamten Wissenskapazität von 0,7–2,8 Billionen Parametern für jedes Token lediglich 3,1–10,0 % des Netzwerks aktiviert werden4.  
![](images/image375.png)  
Der Vergleich der angegebenen Speichervolumina erklärt die praktische Ökonomie agentischer Inferenz mit langem Kontext: Bei einheitlichen Full-Attention-Modellen übersteigt das lineare Wachstum des KV-Caches schnell die Größe der Modellgewichte selbst, was dazu zwingt, die Inferenz über mehrere Knoten zu verteilen, nur um den Dialogverlauf zu speichern196. Im Gegensatz dazu friert die 3:1-Hybridarchitektur das Speicherwachstum in 75 % der Schichten des Netzwerks vollständig ein (und hält es in BF16 konstant bei 72 MiB, unabhängig davon, ob die Kontextlänge 32K oder 1M Token beträgt), und in Kombination mit 3–5 % aktiven Experten ermöglicht sie es, mehrstufige Trajektorien bei gleicher Qualität um eine Größenordnung günstiger auszuführen30.
### **Tabelle A.2. Architekturspezifikationen und Benchmarks offener Flaggschiff-LLMs und Hybride (2024–2026)**

*Hinweis zur Quellenangabe (Stand: 25.11.2026):* Die Metriken sind gemäß den offiziellen technischen Berichten und Model Cards der Entwickler angegeben; sofern unabhängige Messungen oder Reviews vorliegen (Epoch AI, Artificial Analysis, technische Digests), ist die Quelle explizit in der jeweiligen Zelle vermerkt31. Ein Gedankenstrich (—) bedeutet, dass in der Primärquelle keine vergleichbare Veröffentlichung der Metrik vorliegt.

| Modell (Release, Lizenz) | Gesamt- / Aktive Gewichte | Attention- / SSM- und Expertenarchitektur | Kontextfenster | MMLU-Pro (%) | GPQA Diamond (%) | AIME 24 / 25 / 26 (%) | LiveCodeBench (%) | SWE-bench Verified (%) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeepSeek-V3 / 0324** (Dez. 2024, MIT)29 | 671B / 37B (5.5%) | 61 Schichten: MLA \+ Aux-Loss-Free MoE (8/256 \+ 1 shared) \+ MTP | 128K | 75.9 (81.2 in 0324\) | 59.1 (68.4 in 0324\) | 39.2 ('24; 59.4 in 0324\) | 46.9 (v6, 0324\) | 38.8 (Agentic, 0324\) |
| **DeepSeek-R1 / 0528** (Jan./Mai 2025, MIT)268 | 671B / 37B (5.5%) | V3-Basis \+ mehrstufiges verifizierbares RL (GRPO) | 128K | 84.0 | 71.5 (81.0 in 0528\) | 79.8 ('24) / 70\.0$\rightarrow$87.5 ('25) | 63\.5$\rightarrow$73.3 (v6) | 49.2 |
| **Llama 4 Maverick** (Apr. 2025, Llama 4\)280 | 400B / 17B (4.3%) | Alternierende dichte und MoE-Schichten (1/128 \+ 1 shared), Early Fusion | 1M (10M bei Scout) | — | 67.0 (Epoch AI) | — | — | — |
| **Qwen3-235B-A22B** (Mai/Juli 2025, Apache 2.0)247 | 235B / 22B (9.4%) | 94 Schichten: GQA (64Q / 4KV) \+ MoE (8/128), Think-/Non-Think-Modus | 128K–262K (1M DCA) | 77.3 (non-think) | 62.9 (non-think) | 85.7 ('24) / 81.5 ('25, think) | 70.7 (v5, think) | 34.4 (non-think) |
| **Kimi K2 Instruct** (Juli 2025, Mod. MIT)66 | 1.04T / 32.6B (3.1%) | 61 Schichten: MLA (64 Köpfe) \+ MoE (8/384 \+ 1 shared), trainiert mit MuonClip | 128K | 81.1 | 75.1 | 69.6 ('24) / 49.5 ('25) | 53.7 (v6, non-think) | 65.8 (71.6 multi) |
| **GLM-4.5** (Juli 2025, MIT)282 | 355B / 32B (9.0%) | Deep MoE \+ GQA \+ MTP, Thinking-/Non-Thinking-Hybrid | 128K | 84.6 | 79.1 | 91.0 (AIME'24) | 72.9 | 64.2 |
| **DeepSeek-V3.2** (Dez. 2025, MIT)10 | 671B / 37B (5.5%) | MLA \+ **DeepSeek Sparse Attention (DSA)** \+ vereinheitlichtes agentisches GRPO | 128K | \~85.0 | 82.4 | 94.17 (AIME'26) | — | 70.2 (Multilingual) |
| **Nemotron 3 Nano** (Dez. 2025, OpenMDW)184 | 31.6B / 3.2B (10.1%) | Mamba-2 \+ GQA-Hybrid \+ granulares MoE (6/128), NVFP4 | 1M (RULER 86.3) | 78.3 | 73.0 (75.0 Tools) | 89.1 ('25) / 99.2 (Tools) | 68.3 (v6) | 38.8 (OpenHands) |
| **GLM-5 / GLM-5.1** (Feb./Apr. 2026, MIT)321 | 744B / 40B (5.4%) | 80 Schichten: MLA \+ **DSA** \+ 256 Experten \+ Muon \+ asynchrones RL APRIL | 200K–1M | — | — | 95.4 / 95.3 (AIME'26) | — | 77.8 |
| **Qwen3.5-397B-A17B** (Frühjahr 2026, Apache 2.0)353 | 397B / 17B (4.3%) | 3:1-Hybrid (75% **Gated DeltaNet** \+ 25% GQA) \+ Sparse MoE | 256K | — | 88.4 (Digest) | 91.3 (AIME'26) | 83.6 (v6) | — |
| **Gemma 4 31B Dense** (Apr./Juli 2026, Apache 2.0)324 | 30.7B / 30.7B (100%) | 60 Schichten: 5:1 SWA/Global, ![](images/image320.png) **\+ ![](images/image67.png)\-RoPE** (37.5% KV-Einsparung), MTP | 256K | 85.2 | 84.3 (75.8 min Epoch) | 89.2 (AIME'26) | 80.0 (v6) | — |
| **Gemma 4 26B-A4B** (Apr./Juli 2026, Apache 2.0)324 | 25.2B / 3.8B (15.1%) | 30 Schichten: 5:1 SWA/Global (![](images/image320.png), ![](images/image67.png)\-RoPE) \+ MoE (8/128 \+ 1 shared) | 256K | 82.6 | 82.3 | 88.3 (AIME'26) | 77.1 (v6) | — |
| **Nemotron 3 Ultra** (Juni 2026, OpenMDW)326 | 550B / 55B (10.0%) | 108 Schichten: Mamba-2 \+ GQA (64Q/2KV) \+ **LatentMoE** (22/512) \+ 2 MTP | 1M | — | — (AA Index 56.4) | — | — | — |
| **Kimi K3** (Juli 2026, Kimi K3-Liz.)4 | 2.8T / 104B (3.7%) | 3:1-Hybrid (**KDA** \+ Gated MLA NoPE) \+ **AttnRes** \+ Stable LatentMoE (16/896) | 1M | — | — | — | — | 81.2 (FrontierSWE) |
| **DeepSeek V4 Pro** (Aug. 2026, MIT)31 | 1.6T / \~49B (3.1%) | **CSA \+ HCA**-Hybrid (27% FLOPs und 10% KV gegenüber V3.2 bei 1M) \+ Muon (\>32T Tok.) | 1M | — | \>90.0 (Release-Review) | — | 93–94 (Release-Review) | 62.7 (DeepSWE) |
| **Qwen3.8-27B** (Aug. 2026, Apache 2.0)30 | 27B / 27B (100%, VLM) | 64 Schichten: **48 Gated DeltaNet** (48V/16QK) \+ **16 Gated Attn** (24Q/4KV) \+ MTP | 262K (1M YaRN) | — | — (AA v4.3.2: 33.7) | — | — | 42.2 (DeepSWE 1.1) |
| **Tencent Hy4** (Aug. 2026, Open)1 | 770B / 49B (6.4%) | 78 Schichten: Gated MLA \+ **DSA (IndexCache)** \+ 4-Lane-**iHC** \+ MoE (8/256 \+ 1\) | — | — | — | — | — | — |
| **Nemotron 3.5 Super** (Okt. 2026, OpenMDW)327 | 120B / 12B (10.0%) | Mamba-2 \+ GQA-Hybrid \+ LatentMoE (512 Exp.) \+ rekursiver MTP-Drafter | 1M | — | — | — | — | 86\.9$\rightarrow$92.1 (Pro V2 \+ RL) |

Die Dynamik der Intelligenzdichte zwischen den Generationen 2025 und 2026 zeigt sich besonders deutlich beim Vergleich anspruchsvoller wissenschaftlicher Aufgaben und Olympiade-Benchmarks (GPQA Diamond und AIME 2026\) mit der Parametereffizienz von Modellen mit rekurrenter Tiefe (Recurrent-Depth-Modelle)10.  
![](images/image376.png)  
Die aufgeführten Daten offenbaren eine wichtige Gesetzmäßigkeit: Bei Aufgaben der sequenziellen deduktiven Inferenz (AIME, MATH-500) ist nicht die bloße Anzahl eindeutiger Parameter entscheidend, sondern die *effektive Tiefe sequenzieller nichtlinearer Transformationen*, die entweder explizit durch einen In-Context-Reasoning-Modus erreicht wird (der Thinking-Modus in Gemma 4 26B-A4B mit 3.8B aktiven Parametern hebt AIME 2026 auf 88.3%, gegenüber 20.8% beim Non-Reasoning-Modell Gemma 3 27B) oder implizit innerhalb des verborgenen Zustands (Hidden State) durch ![](images/image317.png) rekurrente Durchläufe über einen gemeinsam genutzten Schichtenstapel in Ouro-2.6B286.

### **Tabelle A.3. Sprachmodelle mit rekurrenter Tiefe (Looped) und Diffusionssprachmodelle (2025–2026)**

| Modell / Architektur | Paradigma und Tiefentopologie | Eindeutige Parameter / Trainingstokens | Wichtige experimentelle Metriken und Beschleunigungen |
| :---- | :---- | :---- | :---- |
| **Huginn-0125** (arXiv:2502.05171)3 | Sandwich-Loop ![](images/image313.png) mit Concat-Injektion des Inputs ![](images/image315.png) und ![](images/image314.png), ![](images/image316.png) (![](images/image377.png)) | 3.5B / 800B Tokens (4,096 MI250X) | Mit steigender Anzahl von Loops ![](images/image378.png): ARC-Easy 49.07%![](images/image275.png)69.91%, HellaSwag 43.46%![](images/image275.png)65.21%, GSM8K CoT ![](images/image275.png)42.08%; Zero-Shot-KV-Sharing über 4 Slots ohne Verlust bei MT-Bench (5.86)284 |
| **Ouro-1.4B & Ouro-2.6B** (arXiv:2510.25741)286 | Full-Stack-Loop (![](images/image317.png)) mit einem lernbaren Early-Exit-Gate (ACT-Gate) | 1.4B und 2.6B / 7.7T Tokens | **Ouro-1.4B**: MMLU 67.3%, GSM8K 78.9%, MATH-500 82.4%; **Ouro-2.6B**: MMLU 74.6%, MMLU-Pro 55.7%, BBH 80.5%, MATH-500 **90.8%** (vergleichbar mit dichten Modellen bis zu 12B)286 |
| **PLT & LoopCoder-v2 7B** (arXiv:2510.24824, 2606.18023)33 | Cross-Loop-Parallelism-(CLP)-Pipeline \+ geteilter KV des ersten Loops \+ Gated SWA (![](images/image379.png)) | 1.7B akt. / 7B dicht (18T Tokens aus Code und Text) | Eliminiert den sequenziellen Latenz-Penalty (+96%![](images/image275.png)\~4% Overhead bei ![](images/image380.png)); \+5.0 Prozentpunkte Genauigkeit bei 2 Loops, Sättigung diagnostiziert bei ![](images/image381.png) aufgrund der CLP-Phasenverschiebung33 |
| **Inkling 2 Mini** (Thinking Machines, Nov. 2026\)197 | Sandwich aus ![](images/image382.png) Anwendungen von 24 Schichten \+ AttnRes \+ MoE (8/128) | 26.4B gesamt / 3.4B eindeutig aktiv (5.4B Aktivierungen) | Kontext von 1,048,576 Tokens, Apache 2.0, 5 lokale SWA (1024) \+ 1 globales GQA pro Block, KV-Cache 192 KiB/Token197 |
| **LLaDA-8B / LLaDA-MoE** (arXiv:2502.09992)35 | Bidirektionaler maskierter Diffusions-Transformer (MDM, gewichtete ![](images/image318.png) ELBO) | 8B dicht; 7B-A1B MoE | Parität mit LLaMA-3 8B bei gleichen FLOPs; Instruct (Block-Unmasking): GSM8K **78.6%**, MATH **42.2%**, CMMLU 69.9%; überwindet den Reversal Curse57 |
| **Dream 7B** (arXiv:2508.15487)57 | Diskretes Diffusions-LLM, initialisiert aus autoregressiven Gewichten | 7B dicht | MATH **51.2%**, HumanEval **54.3%**, starke Planung und bidirektionales Infilling57 |
| **Mercury Coder Mini / Small** (arXiv:2506.17298)58 | Kommerzielles Diffusions-Code-LLM mit paralleler Token-Generierung | Geschlossene Skalierung (Billionen von Tokens) | Durchsatz auf einer Standard-NVIDIA-H100: **1,109 tok/s** (Mini) und **737 tok/s** (Small) laut Messung von Artificial Analysis (bis zu 10× schneller als AR-Modelle)58 |
| **LoopMDM & Looped UDLM** (arXiv:2605.26106, 2610.30066)56 | Selektiver Loop über früh-mittlere Schichten innerhalb eines diskreten Diffusions-Denoisers | 125M–170M (NeurIPS 2026\) | Erreicht dieselbe Validierungs-NLL mit **3.34× weniger Trainings-FLOPs** auf FineWeb-Edu; \+8.5 Prozentpunkte auf GSM8K; adaptiver Exit spart bis zu 34.8% der Loops56 |

### **Tabelle A.4. Visuelle Encoder und generative Modelle für Bilder und Video (2012–2026)**

| Modell (Jahr) | Typ und Schlüsselmechanismus | Skalierung / Latente Kompression | Verifizierte Qualitäts- und Geschwindigkeitsmetriken |
| :---- | :---- | :---- | :---- |
| **AlexNet** (2012) ![](images/image275.png) **ResNet-152** (2015) ![](images/image275.png) **ViT-H/14** (2020)167 | Evolution von 2D-CNNs (ReLU+Dropout) hin zu Residual-Netzen und Patch-Transformern | 60M ![](images/image275.png) 60M ![](images/image275.png) 632M | ImageNet-1K Top-1-Genauigkeit: **63.3%** (AlexNet) ![](images/image275.png) **78.3%** (ResNet-152, Ensemble 3.57% Top-5-Fehler) ![](images/image275.png) **88.55%** (ViT-H/14 JFT)177 |
| **SigLIP 2** (Feb. 2025, arXiv:2502.14786)300 | Multilinguales ViT (109 Spr.): Sigmoid-Loss \+ LocCa-Decoder \+ SILC/TIPS \+ NaFlex | 86M (B), 303M (L), 400M (So400m), 1B (g) | ImageNet-1K Zero-Shot Top-1: **84.3%** (So400m/16 @ 512px) und **85.0%** (ViT-g/16 @ 384px); COCO T2I R@1: 53.2% für B/16300 |
| **V-JEPA 2** (Juni 2025, arXiv:2506.09985)59 | Selbstüberwachte Vorhersage von Videomerkmalen ohne Pixel und Text \+ V-JEPA 2-AC | Trainiert auf VideoMix22M (bis zu 64 Frames mit 384×384) | Something-Something v2: **77.3%** Top-1; PerceptionTest: **84.0%**; Epic-Kitchens-100 Aktionsantizipation: **39.7 R@5** (+44% rel.)59 |
| **DINOv3** (Aug. 2025, arXiv:2508.10104)301 | Selbstdistillation auf 1.7B Bildern \+ **Gram Anchoring** dichter Patch-Maps | Von 21.6M (ViT-S/16) bis **7B** (ViT-7B/16) | Lineares Probing eingefrorener Merkmale: ImageNet-1K **88.0%**, ADE20k-Segmentierung **55.9 mIoU** (gegenüber 49.5 bei DINOv2-g/14)301 |
| **ADM** ![](images/image275.png) **LDM-4** ![](images/image275.png) **DiT-XL/2** ![](images/image275.png) **SiT-XL/2 \+ REPA** ![](images/image275.png) **DDT-XL/2**36 | Evolution der ImageNet-256×256-Generierung: Pixel-U-Net ![](images/image275.png) VAE-U-Net ![](images/image275.png) DiT ![](images/image275.png) Alignment mit DINOv2 ![](images/image275.png) entkoppeltes DiT | 554M / 400M / 675M / 675M / 675M | FID-50K auf ImageNet 256×256 (mit CFG, niedriger ist besser): **4.59** (ADM) ![](images/image275.png) **3.60** (LDM-4) ![](images/image275.png) **2.27** (DiT-XL/2) ![](images/image275.png) **2.06** (SiT-XL/2) ![](images/image275.png) **1.42** (+REPA, 17.5× schnellere Konvergenz) ![](images/image275.png) **1.26** (DDT-XL/2, 2025–2026)36 |
| **FLUX.1** (2024) ![](images/image275.png) **FLUX.2** (Nov. 2025, BFL)174 | Latent Rectified Flow \+ MMDiT; in der 2. Version das VLM Mistral-3 24B \+ 128-Kanal-VAE | 12B (FLUX.1) ![](images/image275.png) 32B (FLUX.2 \[dev\]) | Vereinheitlichte Generierung und Multi-Bild-Bearbeitung bis zu 4 MP mit steuerbarer Schrittzahl und präziser Typografie299 |
| **HunyuanVideo** (Dez. 2024\) & **1.5** (Nov. 2025\)257 | Dual-to-Single-Stream-DiT \+ MLLM-Text-Encoder \+ Kausaler 3D-VAE \+ 3D-RoPE | 13B (v1.0, 4×8×8-Kompression) / **8.3B** (v1.5) | v1.0: 66.5% Bewegungsqualität im Blindtest (60–80 GB VRAM); v1.5: Rendering in **~75 s auf einer einzelnen RTX 4090** (schrittdistilliert)297 |
| **Wan 2.1** (Feb. 2025\) & **Wan 2.2** (Juli 2025, Apache 2.0)172 | Flow-Matching-DiT; in 2.2 ein **temporales 2-Experten-MoE nach SNR** und ein komprimierter VAE | **27B-A14B MoE** (4×8×8) und **TI2V-5B** (4×16×16) | Führend unter den offenen Modellen bei Ästhetik (85.3 auf Wan-Bench 2.0) und VBVR (0.371 gegenüber 0.273 bei CogVideoX-1.5); das 5B-Modell rendert 720p@24fps auf einer einzelnen RTX 4090172 |
| **LTX-Video** ![](images/image275.png) **LTX-2** ![](images/image275.png) **LTX-2.5** (Aug. 2026, Lightricks)259 | Ultrakomprimierter Video-VAE (1:192) ![](images/image275.png) **asymmetrisches Two-Stream-Audio-Video-DiT** mit 1D/3D-RoPE-Cross-Attention | 2B/13B ![](images/image275.png) 19B (14B V \+ 5B A) ![](images/image275.png) **22B** (+Gemma 4 12B) | Synchrone Generierung von Video bis zu 4K (bis zu 20 s im Fast-Modus) und 24-kHz-Stereoton (Dialog, Foley, Lippensynchronisation) in einem einzigen Durchlauf; läuft ab 12–24 GB VRAM in FP8297 |

Bis 2026 hatten sich generative Modelle im visuellen Bereich und im Sprachbereich gleichzeitig zwei fundamentalen physikalischen Grenzen genähert: der Rekonstruktionsgenauigkeitsgrenze des latenten Autoencoders selbst (rFID \= 1.20 für den Standard-SD-VAE auf ImageNet 256×256) und der durchschnittlichen Dauer einer natürlichen Sprecherwechselpause in einem lebendigen menschlichen Gespräch (230 ms gemäß sprachübergreifenden Messungen)70.  
![](images/image383.png)  
Dass Denoiser eine FID-Schwelle von 1.26 gegenüber den 1.20 des SD-VAE selbst erreichten, erklärt, warum sich der Forschungsschwerpunkt in der zweiten Jahreshälfte 2025–2026 von der Modifikation des Diffusions-Transformers selbst auf die Neugestaltung der latenten Räume von Autoencodern verlagerte – vom End-to-End-Tuning des VAE mit REPA-E bis hin zum 128-Kanal-Raum des **FLUX.2-VAE** und dem stark komprimierten Videoraum des **Wan2.2-VAE**36. Im Sprach-Stack wiederum ermöglichte der Übergang zur extrem niedrigen Framerate von **12.5 Hz** (ein 80-ms-Schritt in Mimi, Qwen3-Omni und Qwen3-TTS), die Generierung des ersten Audiopakets in ein bis zwei Schritten des autoregressiven Decoders unterzubringen, wodurch lebendige Sprachkommunikation mit Unterbrechungen im Timing von einem Gespräch zwischen Menschen nicht mehr zu unterscheiden ist48.

### **Tabelle A.5. Zusammenfassende Merkmale und Metriken des Sprach-Stacks: STT (ASR), TTS und Full-Duplex-STS (2020–2026)**

| System (Entwickler, Jahr) | Klasse und Architektur | Tokenrate / Codec | Verifizierte Genauigkeits-, Geschwindigkeits- und Latenzmetriken |
| :---- | :---- | :---- | :---- |
| **Conformer** (Google, 2020\)203 | STT Macaron-FFN \+ MHSA \+ DepthwiseConv \+ RNN-T-Hybrid | 25 Hz (4× Subsampling) | LibriSpeech test-clean / test-other WER: **2.1% / 4.3%** (ohne LM), **1.9% / 3.9%** (mit LM); 10M-Version: 2.7% / 6.3%203 |
| **Whisper Large-v3** (OpenAI, 2022–2023)229 | STT 1.55B Encoder-Decoder-Transformer (32+32 Schichten, 128-Bin-Mel) | 50-Hz-Encoder (30-s-Fenster) | LibriSpeech test-clean **1.86–2.01% WER**, test-other **4.2–5.0% WER**; FLEURS-Durchschnitt über 99 Sprachen ~10.6% WER; Geschwindigkeit ~145.5 RTFx229 |
| **SenseVoice-Small** (Alibaba, 2024\)263 | STT Nicht-autoregressiver ASR-Encoder \+ Emotionen (SER) \+ Ereignisse | NAR End-to-End | Mehr als **15× schneller** als Whisper-Large und **5× schneller** als Whisper-Small, mit Erkennung von Emotionen und Schallereignissen263 |
| **Parakeet-TDT-0.6B-v3 & Canary-1B-v2** (NVIDIA, Sep. 2025\)193 | STT FastConformer (8× Stride) \+ **TDT** (Überspringen von 0–4 Frames) / AED | **12.5 Hz** (80-ms-Frame) | **Parakeet-TDT-0.6B-v3**: 6.32% durchschn. WER bei einer Geschwindigkeit von **3,332.7 RTFx** (54× schneller als LLM-ASR); **Canary-1B-v2**: 25 Sprachen, 7.15% EN-WER, 749 RTFx229 |
| **Voxtral / Voxtral Realtime** (Mistral, 2025–2026)316 | STT Natives Audio-LLM (3B/24B, 32K Kontext \= 40 Min. \+ Function Calling) | Streaming-Kodierung | Apache 2.0; **Voxtral Realtime** ist bei **480 ms** Latenz mit Offline-Whisper vergleichbar und übertrifft bei 960 ms die Baselines316 |
| **GigaAM-v3 & Multilingual** (Sber, 2025–2026)317 | STT Conformer-SSL (HuBERT-Stil auf 2M Std. mit Graph-Balancing) | 25 Hz (40-ms-Schritt) | Übertrifft Whisper Large-v3 und Omnilingual-1B auf unterrepräsentierten zentralasiatischen und spontanen Telefonkorpora317 |
| **Nemotron 3.5 Transcribe** (NVIDIA, Okt. 2026\)348 | STT Paralleler Experten-Encoder (0.6B TDT \+ eingefrorener Sortformer) \+ LLM | 30-s-Chunks (375 Frames, 12.5 Hz) | Gleichzeitige wortgetreue und formatierte Transkription, Wortzeitstempel und End-to-End-Sprecherdiarisierung über 65K Tokens (BF16/FP8/NVFP4)348 |
| **CosyVoice 3** (Alibaba, Mai 2025\)46 | TTS AR-LLM für Sprachtokens \+ Flow-Matching-Generator \+ DiffRO-RL | **25 Hz** Single-Stream-**FSQ** (MinMo) | Führend auf dem „In-the-Wild“-Referenzbenchmark CV3-Eval, bidirektionales Bi\-Streaming und sprachübergreifendes Voice-Cloning46 |
| **Qwen3-TTS** (Alibaba, Jan. 2026\)341 | TTS Dual-Track-LLM (0.6B/1.7B, 5M Std.) \+ 16-Codebuch-**MTP** | **12.5 Hz** (16 RVQ) oder **25 Hz** (DiT) | Erstes Audiopaket in **~97–100 ms** auf dem kausalen 12.5-Hz-Pfad; 66% Fehlerreduktion für ZH$\rightarrow$KO gegenüber CosyVoice 3 (4.82 gegenüber 14.4 WER); \>10 Min. stabile Sprachausgabe63 |
| **Kyutai Pocket TTS** (Jan. 2026, MIT)315 | TTS Kontinuierliches Audio-LM mit latentem Noising (100M Parameter) | 24-kHz-Ausgabe ohne GPU | Läuft **~6× schneller als Echtzeit auf 2 CPU-Kernen** (MacBook Air M4), First-Chunk-Latenz ~200 ms, Voice-Cloning, 6 Sprachen344 |
| **Fish Audio S2-Pro** (März 2026\)158 | TTS Sequenzielles Dual-AR (Fast AR über Codebücher) \+ GRPO \+ SGLang | 10-Codebuch-RVQ (DAC-Basis) | 80+ Sprachen, **TTFA ~100 ms**, **RTF 0.195** auf einer H200 (\>3000 tok/s), 81.88% Siegquote auf EmergentTTS-Eval (91.61% in Paralinguistik)55 |
| **Moshi \+ Mimi** (Kyutai, Okt. 2024\)26 | STS Full-Duplex-RQ-Transformer (7B Helium \+ Depth Tr.) \+ Inner Monologue | **Mimi: 12.5 Hz**, 8 RVQ, **1.1 kbit/s** | Erstes offenes Full-Duplex-STS: **160 ms** theor. / **200 ms** prakt. Latenz; Streaming-TTS WER 4.7%, ASR WER 5.7%26 |
| **Qwen3-Omni & 3.5-Omni** (Alibaba, 2025–2026)303 | STS Omnimodales **Thinker–Talker-MoE** \+ **AuT**-Encoder \+ kausales Code2Wav | **12.5 Hz** RVQ \+ MTP (ARIA in 3.5) | Audio-Dialog-Latenz **234 ms** (547 ms Audio+Video), offenes SOTA auf 32 von 36 Audio-Benchmarks ohne Einbruch beim Text-MMLU (81.69%)304 |
| **NVIDIA PersonaPlex 7B** (Jan. 2026\)68 | STS Full-Duplex (Moshi-\+ Mimi-Basis) mit einem fixierten Hybrid-Prompt (Text+Stimme) | **12.5 Hz** Mimi (Fenster von 2,048 Frames) | Full-Duplex-Bench Natürlichkeits-DMOS **3.90 ± 0.15** (gegenüber 3.72 bei Gemini und 3.11 bei Moshi), Ähnlichkeit geklonter Stimmen SSIM **0.57**68 |
| **NemotronLabs VoiceChat** (NVIDIA, Sep. 2026\)69 | STS Full-Duplex-Decoder \+ Streaming-Encoder \+ unterstützender RNN-T-Zweig \+ **Tool Calling** | Parallele Streaming-Ausgabe | Full-Duplex-Bench 1.0: **100% Unterbrechungsbehandlung**, 4.33/5 Antwortqualität; FDB 1.5: **93% Rückkehr zur Sprachausgabe** nach Einwürfen; FDB 3.0: **82.5% Tool-Auswahl-F1**69 |
### **Tabelle A.6. Verzeichnis zentraler offener Repositories für neuronale Netzwerkarchitekturen und Kernel (Open-Source-Ökosystem)**

| Domäne | Repository (GitHub / Organisation) | Lizenz | Implementierte Mechanismen und Engineering-Wert |
| :---- | :---- | :---- | :---- |
| **Katalog von LLM-Architekturen** | rasbt/llm-architecture-gallery197 | Apache-2.0 | models.yml-Metadaten, Diagramme und ein Speicherrechner für 132 moderne LLM-Architekturen (aktualisiert im November 2026\) |
| **Attention-Kernel (Hopper / Blackwell)** | Dao-AILab/flash-attention223 | BSD-3 | FlashAttention-1/2/3 und **FlashAttention-4** in Python CuTe-DSL (bedingtes Online-Softmax, asynchrone B200-Pipelines) |
| **Latente und dünnbesetzte Attention \+ MoE** | deepseek-ai/DeepSeek-V3, DeepSeek-V3.2-Exp, FlashMLA, DeepEP, DeepGEMM50 | MIT | Referenzimplementierungen von MLA, DeepSeek Sparse Attention (DSA), FP8-GEMM und serverübergreifendem Experten-Routing |
| **Hyper-Connections auf der Birkhoff-Mannigfaltigkeit** | tokenbender/mHC-manifold-constrained-hyper-connections384 | MIT | Forschungsimplementierung von DeepSeek **mHC** (arXiv:2512.24880) mit Sinkhorn–Knopp-Projektion |
| **Lineare Attention und Delta-Netzwerke** | fla-org/flash-linear-attention9 | MIT | Hochgeschwindigkeits-Triton- / TileLang-Kernel für **Gated DeltaNet**, **GDN-2**, **Kimi Delta Attention (KDA)**, GLA, RetNet, RWKV-7 und **AttnRes** |
| **Zustandsraummodelle (SSM)** | state-spaces/mamba (s4)207 | Apache-2.0 | Offizielle CUDA-Scanner und -Blöcke für **S4**, **S4D**, **Mamba-1**, **Mamba-2 (SSD)** und **Mamba-3 (MIMO \+ Complex RoPE)** |
| **Matrix-LSTM und dynamische RNNs** | NX-AI/xlstm, mlstm\_kernels; BlinkDL/RWKV-LM175 | Apache-2.0 | Triton-/CUDA-Kernel für **mLSTM / xLSTM 7B** und die dynamische Zustandsentwicklung von **RWKV-5/6/7 ("Goose")** |
| **Rekurrente Tiefe und Looped LMs** | seal-rg/recurrent-pretraining (Huginn); rkstgr/LoopLM (Ouro)42 | Apache-2.0 | Pretraining mit rekurrenter Tiefe von **Huginn-0125** und adaptiver Exit in den Looped-**Ouro**-Modellen |
| **Fast-Weight-Training zur Inferenzzeit** | a1600012888/LaCT; nikhilvyas/SOAP192 | MIT | Large-Chunk-Test-Time-Training **LaCT** in reinem PyTorch und der Vorkonditionierer zweiter Ordnung **SOAP** |
| **Diffusions-LLMs und moderne Encoder** | ML-GSAI/LLaDA; AnswerDotAI/ModernBERT; google-research/big\_vision186 | MIT / Apache-2.0 | Maskierte Textdiffusion **LLaDA-8B / MoE**, der Langkontext-Encoder **ModernBERT** und **SigLIP 2** |
| **Bild- und Audio-Video-DiT-Generierung** | CompVis/latent-diffusion, black-forest-labs/flux, Wan-Video/Wan2.2, Tencent-Hunyuan/HunyuanVideo-1.5, Lightricks/LTX-2296 | Apache-2.0 / Komm. | Der gesamte Stack vom ersten LDM bis zum MoE-Videogenerator **Wan 2.2** und dem synchronen Audio-Video-Modell **LTX-2 / LTX-2.5** |
| **Sprach- und Vollduplex-Stack** | kyutai-labs/moshi, kyutai-labs/pocket-tts, NVIDIA/personaplex, NVIDIA/NeMo, QwenLM/Qwen3-Omni, QwenLM/Qwen3-TTS, FunAudioLLM/CosyVoice, fishaudio/fish-speech, salute-developers/GigaAM26 | MIT / Apache-2.0 | Der **Mimi**-Codec, Vollduplex-**Moshi** und **PersonaPlex**, **FastConformer / TDT**-Decoder, das Omni-Modell **Qwen3-Omni** und die CPU-Synthese **Pocket TTS** |
## **Anhang B. Referenz-Programmlistings aller Schlüsselmechanismen**

Nachfolgend finden sich zwölf eigenständige Python-(torch)-Module, welche die zentralen mathematischen Mechanismen aller zehn in den Kapiteln 1958–2027 behandelten Domänen implementieren.

### **Listing B.1. Perzeptron (1958) und die Engine zur automatischen Differenzierung im Rückwärtsmodus (1970–1986)**

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RosenblattPerceptron:
    """1958–1962: Rosenblatts lineares Perzeptron mit der Novikoff-Konvergenzschranke (R/gamma)^2."""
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
    """1970, 1976, 1986: Automatische Differenzierung im Rückwärtsmodus (Linnainmaa / Rumelhart et al.)."""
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

### **Listing B.2. Grundbausteine von Transformer++: RMSNorm (2019), SwiGLU (2020) und der Conformer-Block (2020)**

```python
class RMSNorm(nn.Module):
    """2019: Root Mean Square Layer Normalization ohne Mittelwertzentrierung (Zhang & Sennrich)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight

class SwiGLUFFN(nn.Module):
    """2020: Das gegatete vollständig verbundene Teilnetz SwiGLU (Shazeer)."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class ConformerConvModule(nn.Module):
    """2020: Faltungsmodul von Conformer / FastConformer (Pointwise GLU -> Depthwise Conv1d -> SiLU)."""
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

### **Listing B.3. Evolution des gegateten Speichers: LSTM mit Forget Gate (1997–2000) versus mLSTM in xLSTM (2024–2025)**

```python
class ForgetGateLSTMCell(nn.Module):
    """1997–2000: Klassische LSTM-Zelle mit dem Constant Error Carousel (CEC) und einem Forget Gate."""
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
    """2024–2025: mLSTM-Zelle aus xLSTM 7B mit Matrixspeicher C_t und Soft-Capping der Gates."""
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

### **Listing B.4. Matrixoptimierer: Muon mit Newton–Schulz-Iteration und QK-Clip (2024–2026) sowie SOAP (2024–2025)**

```python
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """2024–2026: Fünfstufige polynomielle Orthogonalisierung der Impulsmatrix im Muon-Optimierer."""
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
    """2025: Der Aufmerksamkeits-Logit-Stabilisator QK-Clip aus Kimi K2 (MuonClip)."""
    if max_attn_logit > tau:
        scale = (tau / max_attn_logit) ** 0.5
        wq.mul_(scale)
        wk.mul_(scale)

class MinimalSOAPStep:
    """2024–2025: Der SOAP-Optimiererschritt — Ausführung von Adam in der Eigenbasis des Shampoo-Präkonditionierers."""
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

### **Listing B.5. Der moderne Attention-Stack: p-RoPE (2021/2026), FlashAttention-4-Online-Softmax (2022–2026), MLA (2024) und DSA (2025)**

```python
def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, p_ratio: float = 0.25) -> torch.Tensor:
    """2021, 2026: Partielle rotatorische Positionseinbettung p-RoPE (RoFormer / Gemma 4 / Qwen 3.8)."""
    rot_dim = int(x.size(-1) * p_ratio) // 2 * 2
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    x1, x2 = x_rot[..., ::2], x_rot[..., 1::2]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return torch.cat([rotated, x_pass], dim=-1)

def flash_attention_v4_tiled(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                             block_size: int = 64, tau: float = 0.25) -> torch.Tensor:
    """2022–2026: Blockweises Online-Softmax mit bedingtem Überspringen der Neuskalierung (FlashAttention-4)."""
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
    """2024–2026: Komprimierter MLA-Cache (DeepSeek-V2/V3) mit dem leichtgewichtigen Top-k-DSA-Indexer (DeepSeek-V3.2)."""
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

### **Listing B.6. Dünnbesetztes Normalized LatentMoE mit straffreiem Loss-Balancing (2024–2026)**

```python
class NormalizedLatentMoE(nn.Module):
    """2024–2026: Eine Synthese aus Aux-Loss-Free MoE (DeepSeek-V3) und Normalized LatentMoE (Nemotron 3 / Kimi K3)."""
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

### **Listing B.7. Lineare Delta-Netzwerke und SSMs: Gated DeltaNet / KDA (2024–2026) und Mamba-3 MIMO RoPE-SSM (2026)**

```python
class KimiDeltaAttentionLayer(nn.Module):
    """2024–2026: Gated DeltaNet / Kimi Delta Attention (KDA) mit beschränktem kanalweisem Zerfall."""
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
    """2026: Der Mamba-3-Kern — Trapez-Diskretisierung, RoPE-Rotation im Zustand und MIMO-Rang R."""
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
### **Listing B.8. Tiefentopologie: mHC-Hyperverbindungen (2025–2026), Attention Residuals (2026) und Test-Time Training (2024–2025)**

```python
def sinkhorn_knopp_birkhoff(logits: torch.Tensor, iters: int = 8, eps: float = 1e-6) -> torch.Tensor:
    """1967 / 2025: Projektion einer Matrix auf das Birkhoff-Polytop doppelt stochastischer Matrizen (mHC)."""
    P = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    for _ in range(iters):
        P = P / (P.sum(dim=-1, keepdim=True) + eps)
        P = P / (P.sum(dim=-2, keepdim=True) + eps)
    return P

class ManifoldHyperConnectionBlock(nn.Module):
    """2025–2026: Der Manifold-Constrained-Hyper-Connections-Layer (DeepSeek mHC, arXiv:2512.24880)."""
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
    """2026: Attention Residuals (AttnRes, Kimi K3, arXiv:2603.15031) — Attention entlang der Tiefenachse."""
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
    """2024–2025: Chunkweises Fast-Weight-Training zur Inferenzzeit (TTT / Titans / LaCT)."""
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

### **Listing B.9. Netze mit rekurrenter Tiefe (Looped Networks): Looped Transformer mit ACT (2025) und die PLT-Pipeline (2025–2026)**

```python
class LoopedTransformerACT(nn.Module):
    """2025–2026: Ein Modell mit rekurrenter Tiefe, Eingabeinjektion und einem ACT-Gate (Huginn / Ouro)."""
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
    """2025–2026: Die Cross-Loop-Parallelism-Pipeline (PLT, Wu et al.): 1 Durchlauf pro Token für R Schleifen."""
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

### **Listing B.10. Kontinuierlicher Rectified Flow mit REPA (2022–2026) und diskrete maskierte Diffusion LLaDA (2025)**

```python
def rectified_flow_repa_loss(dit_step_fn, proj_mlp: nn.Module, x_0: torch.Tensor,
                             dino_clean_feats: torch.Tensor, repa_weight: float = 0.5) -> torch.Tensor:
    """2022–2026: Gemeinsamer Flow-Matching- + REPA-Loss (Ausrichtung eines versteckten Layers an DINOv2/v3)."""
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
    """2024–2026: Strikter 1/t-gewichteter ELBO-Loss der diskreten maskierten Diffusion (MDLM / LLaDA)."""
    B, L = clean_ids.shape
    t = eps + (1.0 - eps) * torch.rand(B, 1, device=clean_ids.device)
    mask = torch.rand(B, L, device=clean_ids.device) < t
    noisy_ids = torch.where(mask, mask_token_id, clean_ids)

    logits = bidir_transformer(noisy_ids)
    tok_nll = F.cross_entropy(logits.transpose(1, 2), clean_ids, reduction="none")
    weighted_nll = (tok_nll * mask.float()) / t
    return weighted_nll.sum(dim=-1).mean() / L
```

### **Listing B.11. Training für Reasoning und Critic-freies Alignment: DPO (2023) und GRPO (2024–2026)**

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

### **Listing B.12. Der vollständige Sprach-Stack: CTC (2006), RVQ und FSQ (2021–2025), TDT (2023) und der Full-Duplex-Schritt von Moshi / PersonaPlex (2024–2026)**

```python
def ctc_forward_log_likelihood(log_probs: torch.Tensor, targets: list[int], blank: int = 0) -> torch.Tensor:
    """2006: Der exakte Vorwärtsalgorithmus der dynamischen Programmierung für CTC im Log-Raum (Graves et al.)."""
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
    """2021–2026: Residual-Vektorquantisierung für Audio, RVQ (SoundStream / EnCodec / Mimi / Qwen3-TTS)."""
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
    """2023–2025: Codebuchfreie skalare Quantisierung FSQ mit Straight-Through-Gradient (CosyVoice 3)."""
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
    """2023–2026: Token-and-Duration-Transducer-Dekodierung mit Frame-Skipping (Parakeet-TDT)."""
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
    """2024–2026: Ein einzelner 80-ms-Schritt (12,5 Hz) des Full-Duplex-Modells Moshi / PersonaPlex."""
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
## **Anhang C. Was basalt aus der Monographie bereits unterstützt**

Dieser Anhang ordnet die Modelltypen und Mechanismen, die die Monographie als Meilensteine behandelt (überwiegend 2012–2027, zuzüglich der Grundlagen, auf denen basalt aufbaut), dem Stand von basalt main am 2026-11-27 zu. Eine Zeile gilt nur dann als *supported*, wenn ein registrierter `model_type`, ein akzeptiertes Flag oder ein gerouteter Endpunkt sie mit echten Gewichten erreicht. Eigenständige Kerne, abgelehnte oder rein experimentelle Flags sowie Module, die Gewichte nach bestem Bemühen (Best-Effort) über ein initialisiertes Skelett laden, zählen als *partial*. Wo das README von basalt dem Code oder dem CHANGELOG widerspricht, haben der Code und das CHANGELOG Vorrang.

Links auf `https://github.com/goodmai/mlx-swift-lm/...` verweisen auf die gepinnte Fork-Revision `8e76c2f` (`Package.swift`), die die meisten Architekturdefinitionen enthält.

Die Checkliste dieser Zeilen für das Aufgabenbuch der Monographie wird in Issue [#816](https://github.com/goodmai/basalt/issues/816) verfolgt.

### Grundlagen (Basis)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| Perceptron Mark I als Hardwaremaschine | 1958; B.1 | out of scope | Ein physisches Gerät. Die lineare Einheit selbst ist `MLXNN.Linear`. |
| Reverse-Mode-Autodiff und Backpropagation | 1970–1986; B.1 | supported | MLX `valueAndGrad` in den Adapter-Trainern: [`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift), [`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift), [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) |
| Faltungsnetzwerke (LeNet, AlexNet, VGG, Inception) | 1989–2014 | partial | Faltungen treten nur innerhalb von Encodern und Decodern auf: der SAM-Neck in [`DeepSeekOCRSAM.swift`](../../Sources/BasaltInference/DeepSeekOCRSAM.swift) und [`CausalConv3d.swift`](../../Sources/BasaltInference/Video/CausalConv3d.swift). Kein Endpunkt für Bildklassifikation. |
| Residual-Verbindungen und der Pre-LN-Zweig (ResNet, Pre-LN ResNet, GPT-2) | 2015–2019 | supported | Jeder Decoder-Block im Fork, z. B. [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) und [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) |
| LSTM und GRU | 1997, 2014; B.3 | partial | Nur sLSTM, eine LSTM-Zelle mit exponentiellem Gating, als optionaler Block von `xlstm` ([`XLSTMOps.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMOps.swift), [#864](https://github.com/goodmai/basalt/pull/864)). Es ist synthetisch: Es besitzt kein öffentliches Checkpoint-Layout und wird nur an einer winzigen Fixture gegen eine CPU-Referenz getestet. Kein klassisches LSTM oder GRU. |
| Seq2Seq mit additiver (Bahdanau-)Attention | 2014 | partial | Das Encoder→Decoder-Muster existiert nur als Audio-Encoder → LLM (Nemotron 3.5 Transcribe, [`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)) sowie als Text-Cross-Attention in den DiT-Grundgerüsten. Additives Scoring fehlt. |
| Transformer mit Multi-Head-Attention und das kausale Decoder-only-LM (GPT-1…3) | 2017–2020 | supported | MLX-fusierte SDPA in jedem Fork-Modell. Die fusierten Pfade von basalt befinden sich in [`FusedTransformerKernels.swift`](../../Sources/BasaltInference/FusedTransformerKernels.swift). Bereitgestellt über `basalt serve` über die OpenAI- und Anthropic-APIs ([commands](../commands.md)). |
| Bidirektionaler Encoder BERT und Masked LM | 2018 | partial | Encoder der BERT-Familie bedienen `/v1/embeddings` und `/v1/rerank` ([`Bert.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXEmbedders/Models/Bert.swift), [#178](https://github.com/goodmai/basalt/issues/178)). Es gibt keinen MLM-Head und kein MLM-Training. |
| ModernBERT | 2024 | not yet | MLXEmbedders liefert Bert, NomicBert, Qwen3, Gemma3 und LFM2Bidirectional aus, jedoch kein ModernBERT. |
| Skalierungsgesetze, Chinchilla, μP | 2020–2022 | out of scope | Diese steuern die Rechenressourcen-Zuteilung im Pretraining, und basalt führt kein Pretraining durch. |

### Attention und Positionskodierung (Attention/LLM)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| MQA und GQA | 2019, 2023 | supported | Gemeinsam genutzte KV-Heads in jeder Fork-Attention. Qwen3.8-27B verwendet 4 KV-Heads. Die globalen Schichten von Gemma 4 12B verwenden `num_global_key_value_heads = 1`. Die KV-Dimensionierung ist in [models](../models.md) beschrieben. |
| FlashAttention: gekachelte Attention mit Online-Softmax | 2022; B.5 | supported | Fusierte Metal-SDPA (`MLXFast.scaledDotProductAttention`). Nicht-fusierte Prefill-Chunks werden durch [`PrefillAttentionScratch.swift`](../../Sources/BasaltInference/PrefillAttentionScratch.swift) begrenzt ([#762](https://github.com/goodmai/basalt/issues/762)). |
| FlashAttention-2/3/4-Kernel | 2023–2026; B.5 | out of scope | CUDA-Kernel für Ampere, Hopper und Blackwell (Warp-Spezialisierung, TMA, FMA-emuliertes exp). Auf Apple-GPUs übernimmt die MLX-Metal-SDPA diese Rolle. |
| RoPE | 2021 | supported | Alle bereitgestellten LLM-Familien, z. B. [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) |
| YaRN-Kontexterweiterung | 2023 | supported | `--rope-yarn` für Qwen 3.5/3.6/3.8 ([`RopeYarnStage.swift`](../../Sources/BasaltInference/RopeYarnStage.swift), [#729](https://github.com/goodmai/basalt/issues/729)) |
| ALiBi | 2021 | not yet | Kein Nachweis gefunden. |
| Relativer Positions-Bias (T5) | 2019 | partial | Inkling 2 fügt in [`Inkling2Attention.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Attention.swift) einen gelernten relativen Bias (`d_rel` 16, `rel_extent` 1024) hinzu. Der in Buckets eingeteilte Bias im T5-Stil fehlt. |
| Lokale/globale Verzahnung (Interleave) mit Sliding Windows (ModernBERT 1:2, Gemma 4 5:1) | 2024–2026 | supported | Gemma 4 verwendet ein 1024-Token-Fenster im Verhältnis 5:1. Gebatchter Decode läuft über [`BatchRotatingKVCache.swift`](../../Sources/BasaltInference/BatchRotatingKVCache.swift) ([#255](https://github.com/goodmai/basalt/issues/255)). |
| Partielle Rotation p-RoPE | 2026; B.5 | supported | `partial_rotary_factor` 0.25 auf globalen Schichten von Gemma 4 ([`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift)). YaRN wird bei p-RoPE abgelehnt ([#729](https://github.com/goodmai/basalt/issues/729)). |
| Als Values wiederverwendete Keys, K = V (Gemma 4) | 2026 | supported | Der Fork liest `attention_k_eq_v`. `--experimental-kv-shared-row` speichert eine Zeile mit 640 Werten pro Head, das 0,625-Fache des globalen KV ([`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift), [#645](https://github.com/goodmai/basalt/issues/645)). |
| NoPE-Schichten (globale Schichten von Kimi K3) | 2026 | supported | `no_rope_layer_indices` in Flint ([`FlintConfiguration.swift`](../../Sources/BasaltInference/Models/Flint/FlintConfiguration.swift)). Ripple-65B verwendet NoPE mit partiellem RoPE ([#520](https://github.com/goodmai/basalt/issues/520)). |
| Gated Attention-Ausgabe (Qwen 3.8 Gated Attention) | 2026 | supported | `sigmoidMultiply(merged, gate)` in [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift), gesteuert über das Konfigurationsfeld `attn_output_gate`. |
| MLA, Multi-Head Latent Attention | 2024; B.5 | supported | deepseek_v2/v3 ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)) halten den Cache pro Head dekomprimiert ([models](../models.md)). bailing_hybrid hält einen absorbierten latenten Cache ([`BailingHybridMLAAbsorption.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridMLAAbsorption.swift), [#672](https://github.com/goodmai/basalt/issues/672)). |
| Gated MLA (Kimi K3, Tencent Hy4) | 2026 | partial | `GatedMLAAttention` mit Output- und Value-Gates sowie NoPE ([`GatedMLAAttention.swift`](../../Sources/BasaltInference/Attention/GatedMLAAttention.swift), [#864](https://github.com/goodmai/basalt/pull/864)) stimmt auf winzigen Fixtures mit einer CPU-Referenz überein, aber kein Modelltyp nutzt sie. Das MLA von bailing_hybrid akzeptiert ebenfalls die Optionen für NoPE und Output-Gate, bisher ohne Lauf mit echten Gewichten ([#672](https://github.com/goodmai/basalt/issues/672)). Es wurde noch kein Checkpoint von Kimi K3 oder Tencent Hy4 ausgeführt. |
| Native Sparse Attention (NSA) | 2025 | partial | `--attention-backend nsa` mit `--nsa-window` ([`KVCacheOptions.swift`](../../Sources/BasaltCLI/KVCacheOptions.swift), [`SageMXKVCache+NSA.swift`](../../Sources/BasaltInference/Attention/SageMXKVCache+NSA.swift), [#864](https://github.com/goodmai/basalt/pull/864)) führt eine experimentelle Approximation der drei Zweige aus: Compression per Mean-Pooling, Top-k-Blöcke über [`BlockSparseRoutingMetal.swift`](../../Sources/BasaltInference/Attention/BlockSparseRoutingMetal.swift) und ein Sliding Window, gemischt über feste statt trainierter Gates. Eine Geschwindigkeits- oder Perplexitätstabelle für echte Modelle liegt noch nicht vor. |
| DeepSeek Sparse Attention (DSA) mit einem Lightning-Indexer | 2025; B.5 | partial | Der Lightning-Indexer und seine Top-k-Sparse-Attention besitzen Metal-Kernel, die auf winzigen Fixtures mit einer CPU-Referenz übereinstimmen ([`DSALightningIndexer.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexer.swift), [`DSALightningIndexerMetal.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexerMetal.swift), [#864](https://github.com/goodmai/basalt/pull/864)), und bailing_hybrid akzeptiert einen Indexer über `dsa_*`-Konfigurationsschlüssel. Kein offener Checkpoint mit 40B oder weniger Parametern enthält trainierte Indexer-Gewichte, und `--attention-backend dsa` ist nicht freigegeben. |
| Komprimierte CSA + HCA-Attention (DeepSeek V4) | 2026 | not yet | Kein Nachweis gefunden. |
| Encoder-freie multimodale Projektion (Gemma 4 12B Unified) | 2026 | partial | `gemma4_unified` ist registriert, und Bild-Patches gehen direkt an den Decoder (`Gemma4UnifiedVisionEmbedder` in [`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift)). Basalt leitet Audio durch die Transkription ([`PipelineRunner.swift`](../../Sources/BasaltServer/REST/PipelineRunner.swift)) und nicht als rohe 40-ms-Chunks. |
| Per-Layer-Embeddings (PLE, Gemma 4 E2B/E4B) | 2026 | supported | Schichtweise Eingaben (Per-layer inputs) in [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) und [`Gemma3nText.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma3nText.swift). gemma-4-e2b und e4b sind in [models](../models.md) aufgeführt. |

### Mixture of Experts und Routing (MoE)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| Dünnbesetzt gegatetes MoE (Sparsely-gated MoE) mit Top-k-Routing (Jacobs MoE, Shazeer, Switch Top-1, Mixtral Top-2) | 1991, 2017, 2021, 2023 | supported | SwitchGLU-Routing in qwen3_moe, `mixtral` und Gemma 4 26B-A4B (Golden, [`GoldenLogitsTests.swift`](../../Tests/BasaltTests/GoldenLogitsTests.swift)). Der fusierte Router ist [`FusedMoERouterKernel.swift`](../../Sources/BasaltInference/FusedMoERouterKernel.swift). Mixtral steht nicht in der verifizierten Tabelle von basalt, daher bleiben seine Serve-Funktionen deaktiviert ([`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)). |
| Feinkörnige geroutete Experten plus gemeinsam genutzte Experten (DeepSeekMoE) | 2024 | supported | deepseek_v3. Flint besitzt 512 geroutete Experten, Top-10, plus 1 gemeinsam genutzten Experten ([#518](https://github.com/goodmai/basalt/issues/518)). Gemma 4 besitzt ein gemeinsam genutztes MLP. |
| Lastverteilung (Load Balancing): Hilfsverlust (Auxiliary Loss) und verlustfreier Bias (DeepSeek-V3) | 2017, 2024; B.6 | partial | Die Inferenz wendet den trainierten `e_score_correction_bias` an ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)). Basalt trainiert keine Router. |
| LatentMoE (Nemotron 3/3.5; normalisierte Variante in Kimi K3) | 2026; B.6 | supported | `NemotronLatentMoEMixer` mit `fc1/fc2_latent_proj` ([`NemotronLightningModel.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningModel.swift), [#521](https://github.com/goodmai/basalt/issues/521)). Für die Variante mit RMSNorm vor der Up-Projektion wurde kein Nachweis gefunden. |
| Ultra-sparse MoE-Inferenz, 3–6 % der Gewichte aktiv | 2025–2026 | supported | SSD-Experten-Streaming, `--expert-streaming` ([`ExpertStreamingLoader.swift`](../../Sources/BasaltInference/ExpertStreamingLoader.swift), [#225](https://github.com/goodmai/basalt/issues/225), [#477](https://github.com/goodmai/basalt/issues/477), [#478](https://github.com/goodmai/basalt/issues/478)). Experten werden automatisch gestreamt, wenn der KV-Speicherplatz knapp wird ([#793](https://github.com/goodmai/basalt/issues/793)). |
| Experten-Parallelismus über mehrere Geräte (GShard) | 2020 | partial | [`ZeroBubbleAndExpertParallel.swift`](../../Sources/BasaltInference/Distributed/ZeroBubbleAndExpertParallel.swift) ([#568](https://github.com/goodmai/basalt/issues/568)) wird außerhalb von `Distributed/` nicht referenziert. |

### Zustandsraummodelle (SSM), lineare Attention und Delta-Regeln (Loops/SSM)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| Lineare Attention (Katharopoulos) | 2020 | partial | Nur über ihre gegateten Delta-Nachfolger (Gated DeltaNet, KDA) vorhanden. Es gibt keine lineare Attention mit Kernel-Feature-Map. |
| S4 und HiPPO | 2020–2021 | not yet | Kein Nachweis gefunden. |
| Selektives SSM, Mamba | 2023 | supported | Der Modelltyp `jamba` besitzt einen Mamba-Mixer mit `dt_proj` und `A_log` ([`Jamba.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Jamba.swift)). Er steht nicht in der verifizierten Tabelle von basalt. |
| Mamba-2 und SSD-Dualität | 2024 | supported | nemotron_h (Golden-Fixture), falcon_h1, mamba2 ([`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift), [`Mamba2.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Mamba2.swift)) |
| Delta-Regel bis Gated DeltaNet (Fast Weight Programmers, DeltaNet, GDN) | 1991, 2021, 2024; B.7 | supported | Nur in gegateter Form, in den qwen3_5/3.6/3.8-Hybriden (Qwen3.8-27B ist Golden-getestet). Der Metal-Fast-Path ist [`GatedDeltaFastPath.swift`](../../Sources/BasaltInference/Kernels/GatedDeltaFastPath.swift). |
| Kimi Delta Attention (KDA) | 2025; B.7 | supported | bailing_hybrid (Ling-3.0) mit einem kanalweisen (per-channel) KDA-Metal-Kernel ([`BailingHybridKDAKernel.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridKDAKernel.swift), [#672](https://github.com/goodmai/basalt/issues/672)). Der Modelltyp `kimi_linear` selbst ist nicht registriert. Auf echten Gewichten erreicht `rapid-mlx/Ling-3.0-tiny-MLX-4bit` 1,09 Bit/Byte auf Prosa und 0,15 auf Code ([#672](https://github.com/goodmai/basalt/issues/672), [#871](https://github.com/goodmai/basalt/pull/871)); die übrigen P3-Punkte (Passkey, TTFT, Release-Durchsatz) sind offen. |
| SSM- und Delta-Kerne der zweiten Generation: Mamba-3 (MIMO, komplexe Übergänge) und Gated DeltaNet-2 | 2026; B.7 | partial | `mamba3` ([`Mamba3Model.swift`](../../Sources/BasaltInference/Models/Mamba3/Mamba3Model.swift), [#867](https://github.com/goodmai/basalt/pull/867)) lädt die echten `state-spaces/mamba3-mimo-187m`-Gewichte (nach einer sicheren `.bin` → Safetensors-Konvertierung) unter Prüfung jedes Tensors, und in float32 entspricht sein schrittweiser Decode dem Chunked-Durchlauf ([#871](https://github.com/goodmai/basalt/pull/871)). Mit dem Llama-3.1-Tokenizer erreicht es 1,42 Bit/Byte auf Prosa und 1,17 auf Code ([#847](https://github.com/goodmai/basalt/issues/847)); die Verwendung erfordert noch die manuelle `.bin`-Konvertierung und das Einfügen von `model_type`. `gdn2` ([`GatedDeltaNet2Model.swift`](../../Sources/BasaltInference/Models/GatedDeltaNet2/GatedDeltaNet2Model.swift), [#867](https://github.com/goodmai/basalt/pull/867)) läuft nur auf einer winzigen Fixture; es existiert kein Checkpoint. |
| Andere rekurrente LMs: RWKV-4…7, RetNet, xLSTM/mLSTM | 2023–2025; B.3 | partial | `rwkv7` ([`RWKV7Model.swift`](../../Sources/BasaltInference/Models/RWKV7/RWKV7Model.swift), [#840](https://github.com/goodmai/basalt/pull/840)) läuft auf echten Gewichten: `fla-hub/rwkv7-2.9B-world` erreicht 1,02 Bit/Byte auf Prosa, mit dem RWKV-World-Tokenizer ([#871](https://github.com/goodmai/basalt/pull/871)). `xlstm` ([`XLSTMModel.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMModel.swift), [#864](https://github.com/goodmai/basalt/pull/864)) läuft auf echten Gewichten: `NX-AI/xLSTM-7b` erreicht nach Berücksichtigung von `force_bos_token_insert` etwa 1,01 Bit/Byte auf Prosa ([#871](https://github.com/goodmai/basalt/pull/871)). Sein sLSTM-Block ist synthetisch und besitzt keinen Checkpoint. RetNet wird nicht unterstützt. |
| 3:1-Hybrid aus linearer und voller Attention (Qwen 3.5/3.8) | 2026 | supported | Qwen3.8-27B besitzt 48 GDN-Schichten und 16 Gated-Attention-Schichten und ist Golden-getestet. Snapshots des rekurrenten Zustands ermöglichen die Wiederverwendung des Prompt-Cache ([`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#79](https://github.com/goodmai/basalt/issues/79)). |
| Hybrid aus Mamba-2, GQA und MoE (Jamba, Nemotron 3/3.5) | 2024–2026 | supported | nemotron_h und Nemotron-3.5-Lightning ([#521](https://github.com/goodmai/basalt/issues/521)) |
| Test-Time-Training-Schichten: TTT, Titans, LaCT | 2024–2025; B.8 | partial | `ttt` (Linear und MLP), `titans` (MAC, MAG, MAL) und `lact` ([`TTTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TTTModel.swift), [`TitansModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TitansModel.swift), [`LaCTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/LaCTModel.swift), [#867](https://github.com/goodmai/basalt/pull/867)) aktualisieren schnelle Gewichte (Fast Weights) innerhalb der Schicht während der Inferenz. Sie stimmen auf winzigen Fixtures mit skalaren CPU-Referenzen überein; es ist kein Upstream-Checkpoint-Layout abgebildet oder ausgeführt. |

### Tiefentopologie (Loops)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| Hyper-Connections (HC), mHC auf dem Birkhoff-Polytop, iHC | 2024–2026; B.8 | partial | `mhc`, `ihc` und `hyper_connection` ([`HyperConnectionModel.swift`](../../Sources/BasaltInference/Models/HyperConnection/HyperConnectionModel.swift), [#864](https://github.com/goodmai/basalt/pull/864)), mit einer Metal-Sinkhorn-Knopp-Projektion auf das Birkhoff-Polytop ([`HyperConnectionSinkhornKernel.swift`](../../Sources/BasaltInference/Kernels/HyperConnectionSinkhornKernel.swift)). Nur auf winzigen Fixtures getestet; kein offener Checkpoint mit 40B oder weniger Parametern verwendet mHC oder iHC. |
| Attention Residuals (AttnRes), Attention entlang der Tiefe | 2026; B.8 | supported | Inkling 2 führt Attention über 6-schichtige Residual-Blöcke aus (`depthAttention` in [`Inkling2Layers.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Layers.swift)), mit Parität zu mlx-lm ([#755](https://github.com/goodmai/basalt/issues/755)). |
| Geloopte Tiefe mit geteilten Gewichten (Universal Transformer bis Looped LMs) | 2018–2026; B.9 | supported | Der Loop-Treiber von Inkling 2 durchläuft die Schichten 6–17 dreimal, was 48 Schichtbesuchen entspricht ([`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift), [#650](https://github.com/goodmai/basalt/issues/650)). |
| Huginn-0125, Ouro und Parallel Loop Transformer (Cross-Loop-Parallelismus) | 2025; B.9 | supported | Huginn-0125 (`huginn_raven`, [`HuginnModel.swift`](../../Sources/BasaltInference/Models/Huginn/HuginnModel.swift), [#838](https://github.com/goodmai/basalt/pull/838)), Ouro (`ouro`, [`OuroModel.swift`](../../Sources/BasaltInference/Models/Ouro/OuroModel.swift), [#832](https://github.com/goodmai/basalt/pull/832)) und LoopCoder-V2 (`iquestpltcoder`, [`PLTModel.swift`](../../Sources/BasaltInference/Models/PLT/PLTModel.swift), [#869](https://github.com/goodmai/basalt/pull/869)) laufen auf echten Gewichten; LoopCoder-V2 erreicht auf Code mit 2 Loops eine Perplexität von 1,93 gegenüber 15,5 mit 1 Loop. Der geteilte Loop-0-KV-Cache und das gegatete Sliding Window von PLT sind implementiert. Cross-Loop-Parallelismus führt alle Loops eines Decode-Schritts als einen einzigen gebatchten Durchlauf aus ([#875](https://github.com/goodmai/basalt/pull/875)): LoopCoder-V2 dekodiert mit 2 Loops bei 46,7 tok/s gegenüber 26,0 sequentiell, bei gleicher Perplexität. |
| Adaptives Anhalten (ACT) und Early-Exit-Gates (Ouro) | 2016, 2025; B.9 | supported | `--experimental-loop-exit <threshold>` ([`LoopExit.swift`](../../Sources/BasaltInference/Models/LoopExit.swift), [#820](https://github.com/goodmai/basalt/issues/820)): Ouro nutzt sein trainiertes Exit-Gate; Inkling 2 und Huginn verwenden einen trainingsfreien Exit anhand der relativen Änderung des Residuals zwischen den Durchläufen. Auf Huginn-0125 liefert der Schwellenwert 0.1 die 2,3-fache Decode-Geschwindigkeit bei +1,9 % Perplexität ([#849](https://github.com/goodmai/basalt/pull/849)). |
| Hourglass-Transformer mit variabler Breite, Matryoshka-Suiten, SafeBridge-Sicherheit über Loop-Tiefen hinweg | 2027 | not yet | Kein Nachweis gefunden. Werkzeuge für Refusal-Directions existieren (`steer_search`, [research tools](../research-tools.md)), arbeiten jedoch nicht pro Loop-Tiefe. |
### Normalisierung und Aktivierungsfunktionen (Basis)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| ReLU, einschließlich quadrierter ReLU | 2010–2012 | unterstützt | Das `relu2`-MLP in [`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift) |
| GELU/GeGLU, Swish/SiLU und SwiGLU | 2016, 2017, 2020; B.2 | unterstützt | Gemma-MLPs verwenden GeGLU und Qwen-MLPs verwenden SwiGLU ([`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift), [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift)). |
| LayerNorm und RMSNorm | 2016, 2019; B.2 | unterstützt | LayerNorm in Vision-Towern und BERT-Encodern. RMSNorm in jeder bereitgestellten Decoder-Familie. |

### Optimierer und Training (Optimierung)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| Adam und AdamW | 2014, 2017 | unterstützt | Adam steuert die Distillations-, Korpus- und On-Policy-LoRA-Trainer ([`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift)). AdamW steuert die LeJEPA- und Decision-Bank-Trainer ([`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift)). |
| Weitere Optimierer: AdaGrad, RMSProp, Adafactor, Shampoo/SOAP, 8-Bit-Optimierer | 2011–2024; B.4 | teilweise | `--optimizer soap` ([`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [#853](https://github.com/goodmai/basalt/pull/853)) trainiert LoRA-Adapter und wurde auf Gemma 4 12B ausgeführt (Held-out-NLL 5.954 → 3.010 in 20 Schritten). AdaGrad, RMSProp und Adafactor sind in [MLXOptimizers](https://github.com/ml-explore/mlx-swift/blob/0.33.0/Source/MLXOptimizers/Optimizers.swift) enthalten, werden von basalt jedoch nicht instanziiert. Keine Belege für eigenständiges Shampoo oder 8-Bit-Zustände gefunden. |
| Muon und MuonClip (Newton–Schulz, QK-Clip) | 2024–2025; B.4 | unterstützt | `--optimizer muon` führt Matched-RMS Muon mit Newton–Schulz ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [#840](https://github.com/goodmai/basalt/pull/840), [#853](https://github.com/goodmai/basalt/pull/853)) in den Adapter-Trainern aus (Gemma 4 12B Held-out-NLL 5.954 → 3.530 in 20 Schritten). `--optimizer muonclip` gibt QK-Norms (oder dichte `q_proj`/`k_proj` bei Modellen ohne QK-Norm) frei und wendet schrittweise QK-Clip an ([`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`QKClipController+AdapterSupport.swift`](../../Sources/BasaltInference/Training/QKClipController+AdapterSupport.swift), [#998](https://github.com/goodmai/basalt/issues/998)), wobei schrittweise Pre-Clip-`maxLogit`-Kurven in `adapter_provenance.json` protokolliert werden; auf `mlx-community/gemma-4-e2b-it-4bit` (16 Schritte, `lr=1e-3`) senkte `--optimizer muonclip --qk-clip-tau 11.3` die Held-out-NLL 5.799 → 1.973 (mit freigegebenen QK-Norms, gegenüber 1.719 ungeclippt und 2.326 für reines LoRA-Muon), während Logits in jedem Schritt auf τ zurückgeclippt wurden (Pre-Clip-`maxLogit`: Schritt 0 `20.25` → Schritte 3–15 `11.47–12.24`, gegenüber einem ungeclippten Spitzenwert von `22.63`). |
| LoRA | 2021 | unterstützt | `--adapter name=dir` ([#179](https://github.com/goodmai/basalt/issues/179)), `models distill`, MCP `train_experts` sowie PEFT-Import mit fusioniertem Export ([#675](https://github.com/goodmai/basalt/issues/675)) |
| QLoRA: LoRA über einer quantisierten Basis | 2023 | unterstützt | Adapter werden über 4-Bit-, mxfp4- und nvfp4-Basen trainiert und bereitgestellt ([#746](https://github.com/goodmai/basalt/issues/746), [#675](https://github.com/goodmai/basalt/issues/675)). |
| Knowledge Distillation und Reasoning-Distillation in dichte Modelle (R1) | 2015, 2025 | unterstützt | `basalt models distill` von einem API-Teacher, mit KD auf Sequenzebene und `--on-policy`-Reverse-KL ([commands](../commands.md), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)) |
| RLHF mit PPO (InstructGPT) | 2017, 2022 | noch nicht | Keine Belege gefunden. |
| DPO | 2023; B.11 | unterstützt | `basalt models train --dpo-pairs` trainiert ein LoRA mit Offline-DPO ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [#840](https://github.com/goodmai/basalt/pull/840)). Auf Gemma 4 12B erhöhten 4 Schritte die Präferenzmarge von 0 auf 4.74. Eine Loss-Funktion in DPO-Form läuft außerdem über MCP `train_experts` ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO | 2024; B.11 | teilweise | `basalt models train --grpo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [#840](https://github.com/goodmai/basalt/pull/840)) wendet gruppenrelative, PPO-geclippte Updates an, verifiziert an einer winzigen Fixture. Der Gemma-4-12B-Lauf löste jedes arithmetische Rollout, sodass jede Gruppe einen Advantage von null aufwies und kein Update angewendet wurde ([#822](https://github.com/goodmai/basalt/issues/822)). |
| RL mit verifizierbaren Rewards (DeepSeek-R1-Zero) | 2025 | teilweise | `train_experts` behält nur Antworten, die der Verifier akzeptiert, trainiert ein LoRA und führt ein Rollback durch, falls sich Held-out-KL oder PPL verschlechtern ([`MLXInferenceEngine+LabTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabTrain.swift), [research tools](../research-tools.md#self-training-train_experts)). Policy-Gradient-Updates auf verifizierbaren Rewards existieren über `--grpo`, haben aber noch keine realen Gewichte verändert (siehe GRPO). |
| Chain-of-Thought, Thinking-Modi und Test-Time Compute | 2022, 2025 | unterstützt | `--reasoning-effort`, Thinking-Budgets ([`ThinkingSplitter.swift`](../../Sources/BasaltInference/ThinkingSplitter.swift)) und `--experimental-adaptive-thinking-budget` ([#41](https://github.com/goodmai/basalt/issues/41)) |
| Daten-, Tensor- und Pipeline-paralleles Training (ZeRO, Megatron, DDP) | 2019 | teilweise | [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) und [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564)) werden außerhalb von `Distributed/` nicht referenziert. |
| FP8-Pretraining und DualPipe (DeepSeek-V3) | 2024 | außerhalb des Umfangs | Apple-GPUs besitzen keine FP8-Arithmetik, und DualPipe ist eine Multi-Node-Pretraining-Kommunikation. |
| Korrigierter BF16-FlashAttention-Backward-Pass (ICLR-2027-Einreichung) | 2027 | noch nicht | Keine Belege gefunden. Basalt trainiert Adapter über MLX SDPA. |

### Quantisierung und Kompression

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| NF4-Gewichte (aus QLoRA) | 2023 | unterstützt | `models convert --quantize nf4:32`, experimentell ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [#357](https://github.com/goodmai/basalt/issues/357)) |
| Ternäre Gewichte, BitNet b1.58 | 2024 | unterstützt | `bitnet_b1_58` ist registriert ([`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)). Das ternäre Bonsai 2 27B läuft in 7.4 GB ([`PrismHadamard.swift`](../../Sources/BasaltInference/PrismHadamard.swift), [models](../models.md)). |
| FP8 und MXFP8 | 2024 | teilweise | ModelOpt-FP8-Layer werden als affines 8-Bit importiert, und kanalweises FP8 wird abgelehnt ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)). LoRA läuft über mxfp8-Basen ([#675](https://github.com/goodmai/basalt/issues/675)). Es gibt keine FP8-Arithmetik. |
| MXFP4 (nativ in Kimi K3) | 2026 | unterstützt | Targets `mxfp4` und `macaq:mxfp4` ([`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift)) |
| NVFP4 (Nemotron 3 Nano) | 2025 | unterstützt | `models convert --to nvfp4` und verlustfreier ModelOpt-Import ([#677](https://github.com/goodmai/basalt/issues/677)) |
| Quantisierungsbewusstes und Low-Precision-Training | 2024 | teilweise | Es existiert ein STE-Fake-Quant-Kern, [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) ([#616](https://github.com/goodmai/basalt/issues/616)), aber die CLI lehnt eine QAT-Konvertierung ab ([CHANGELOG 0.13.0](../../CHANGELOG.md)). Bestehende QAT-Checkpoints wie Gemma 4 QAT laufen jedoch. |
| Pruning mit Salienz zweiter Ordnung (OBD, OBS) | 1990, 1993 | teilweise | Der OBR-Kompensationskern [`OBRAndSharedBasisMoE.swift`](../../Sources/BasaltInference/Quantization/OBRAndSharedBasisMoE.swift) ([#552](https://github.com/goodmai/basalt/issues/552)) hat keinen `QuantizationTarget`-Case. |

### KV-Cache und langer Kontext

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| KV-Cache-Quantisierung und exakte Zonen (Einsparung von globalem KV) | 2024–2026 | unterstützt | `--kv-bits 4|8|auto|k8v4` mit `--kv-zones` ([`ZonedKVCache.swift`](../../Sources/BasaltInference/ZonedKVCache.swift), [commands](../commands.md)). `turbo*`, `polar4` und `kvarn` sind experimentell. |
| Paged-KV-Speicher (vLLM PagedAttention) | 2023 | teilweise | Prefix-Tree-KV-Sharing ([`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift)) und gebatchtes KV (`--batch-slots`, [`BatchKVCache.swift`](../../Sources/BasaltInference/BatchKVCache.swift)). Es gibt keinen Block-Paged-Allokator. |
| Ring Attention über mehrere Geräte | 2023 | noch nicht | Keine Belege gefunden. |
| Phasensensitivität von Chunked-KV-Kompression (ICLR-2027-Einreichung) | 2027 | teilweise | Gruppenweises Zoned-KV und Multi-Depth-Passkey-Läufe existieren (`--kv-zones`). Nichts analysiert die Token-Phase gegen Kompressions-Chunk-Grenzen. |

### Spekulatives, Multi-Token- und Diffusions-Decoding

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| Spekulatives Decoding: Draft und Verify | 2023–2026 | unterstützt | Prompt-Lookup mit `--speculative-lookup` ([`PromptLookupTokenIterator.swift`](../../Sources/BasaltInference/PromptLookupTokenIterator.swift), [#239](https://github.com/goodmai/basalt/issues/239), [#265](https://github.com/goodmai/basalt/issues/265)) und `--speculative-recycling` |
| Multi-Token-Prediction-Heads, einschließlich des rekursiven MTP-Drafters (Nemotron 3.5) | 2024, 2026 | unterstützt | `--mtp` ([`MTPSidecar.swift`](../../Sources/BasaltInference/MTPSidecar.swift)) deckt Qwen 3.5/3.8 MTP ([`Qwen35MTP.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35MTP.swift)), den Nemotron-Drafter ([`NemotronLightningMTP.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningMTP.swift)) und Inkling 2 DSpark ([#728](https://github.com/goodmai/basalt/issues/728)) ab. Der Gemma-4-Drafter des Forks ([`Gemma4Assistant.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4Assistant.swift)) ist nicht angebunden. |
| Maskierte diskrete Diffusions-LMs (D3PM, SEDD, MDLM, LLaDA, Dream, Mercury) | 2021–2025; B.10 | unterstützt | LLaDA-8B (`llada`, [`LLaDAModel.swift`](../../Sources/BasaltInference/Models/LLaDA/LLaDAModel.swift)) läuft mit realen Gewichten unter `--experimental-dllm` über den Fast-dLLM-Runner ([`FastDLLMRunner.swift`](../../Sources/BasaltInference/DiffusionLLM/FastDLLMRunner.swift), [#832](https://github.com/goodmai/basalt/pull/832), [#833](https://github.com/goodmai/basalt/pull/833)) mit einem fusionierten Dual-Block-Attention-Kernel ([#840](https://github.com/goodmai/basalt/pull/840)). Dream und Mercury werden nicht unterstützt. `nemotron_labs_diffusion` des Forks wird nur auf seinem autoregressiven Pfad ausgeführt. |
| Looped-Diffusions-LMs (LoopMDM, Looped UDLM) und skalenweises VAR als diskrete Diffusion (WACV 2027) | 2026–2027 | noch nicht | Keine Belege gefunden. |

### Vision-Encoder und Multimodalität (Encoder)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| ViT | 2020 | unterstützt | VLM-Tower ([`Qwen3VL.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Qwen3VL.swift), [`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift)) mit einem Real-Model-Test ([`VisionRealModelTests.swift`](../../Tests/BasaltTests/VisionRealModelTests.swift)) |
| Kontrastive Bild–Text-Encoder: CLIP, SigLIP, SigLIP 2 | 2021, 2023, 2025 | teilweise | Sie treten nur als Tower auf: CLIP-L in DeepSeek-OCR ([`DeepSeekOCR.swift`](../../Sources/BasaltInference/DeepSeekOCR.swift)) sowie SigLIP in PaliGemma und Idefics3 ([`Paligemma.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Paligemma.swift)). Es gibt keinen Bild–Text-Embedding- oder Zero-Shot-Endpunkt und kein kontrastives Training. |
| MAE und DINO / DINOv2 / DINOv3 | 2021–2025 | noch nicht | Keine Belege gefunden. |
| JEPA-Familie: I-JEPA, V-JEPA 2, LeJEPA | 2023–2026 | teilweise | `basalt models train-jepa` trainiert ein LeJEPA-LoRA und einen Projektor auf Multi-View-Text ([`LeJEPALoss.swift`](../../Sources/BasaltInference/LeJEPALoss.swift), [commands](../commands.md)). Es gibt kein Bild- oder Video-JEPA. |
| Native multimodale LLMs mit multimodaler/3D-RoPE (Llama 4 Early Fusion, Qwen-VL M-RoPE, Kimi K2.5) | 2024–2026 | unterstützt | Die MLXVLM-Familien gemma4, qwen3_5, qwen3_vl, mistral3 und muse_glimmer. Die `mrope_section` von Qwen3.8 wird im Fork behandelt. OCR läuft auf DeepSeek-OCR-2 und PaddleOCR-VL. Video verwendet [`Fractional3DMultimodalRoPE.swift`](../../Sources/BasaltInference/Video/Fractional3DMultimodalRoPE.swift). |

### Sprache und Vollduplex-Audio (STT / TTS / STS)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| CTC | 2006; B.12 | teilweise | Ein CTC-Forced-Alignment-Kern (`Qwen3CTCAlignerCore` in [`SpeechEnhancementAndAligner.swift`](../../Sources/BasaltInference/Speech/SpeechEnhancementAndAligner.swift)) ohne Endpunkt |
| RNN-Transducer und TDT | 2012, 2023; B.12 | noch nicht | Nemotron 3.5 Transcribe dekodiert mit seinem LLM, nicht mit einem Transducer-Head. |
| Conformer-Encoder und Audio-LLM mit Diarisierung (Conformer, SALM / Voxtral, Nemotron 3.5 Transcribe) | 2020, 2025–2026; B.2 | unterstützt | Nemotron 3.5 Transcribe kombiniert einen Conformer-Encoder ([`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)), einen Sortformer-Diarizer ([`NemotronTranscribeDiarizer.swift`](../../Sources/BasaltInference/NemotronTranscribeDiarizer.swift)) und ein Nemotron-H-LLM hinter `/v1/audio/transcriptions` ([#230](https://github.com/goodmai/basalt/issues/230)). Es verfügt über einen Real-Model-Test ([`NemotronTranscribeTests.swift`](../../Tests/BasaltTests/NemotronTranscribeTests.swift)). |
| Whisper und schnelle ASR (Parakeet-TDT, Canary, SenseVoice, GigaAM, Voxtral Realtime) | 2022–2026 | unterstützt | `/v1/audio/transcriptions` leitet Whisper (`whisper`, [`Speech/Whisper`](../../Sources/BasaltInference/Speech/Whisper/), [#838](https://github.com/goodmai/basalt/pull/838)) und Parakeet-TDT ([`Speech/Parakeet`](../../Sources/BasaltInference/Speech/Parakeet/), [#839](https://github.com/goodmai/basalt/pull/839)) über `SpeechRecognitionModel`, gemessen auf realen Gewichten in [#818](https://github.com/goodmai/basalt/issues/818). Whisper-Repositories von mlx-community benötigen weiterhin eine `tokenizer.json` ([#851](https://github.com/goodmai/basalt/issues/851)). Canary, SenseVoice, GigaAM und Voxtral Realtime werden nicht unterstützt. |
| Selbstüberwachte Sprach-Encoder (wav2vec 2.0, HuBERT, WavLM) | 2019–2021 | noch nicht | Keine Belege gefunden. |
| Autoregressive und Flow-basierte Wellenform-Modelle (WaveNet, RealNVP, Glow, WaveGlow) | 2016–2018 | noch nicht | Keine Belege gefunden. |
| GAN-trainierter Vocoder oder Codec-Decoder (HiFi-GAN, DAC) | 2020, 2023 | unterstützt | ZONOS3-Mini dekodiert mit einem Decoder im DAC-Stil ([`Zonos3MiniCodec.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniCodec.swift), [`Zonos3MiniTests.swift`](../../Tests/BasaltTests/Zonos3MiniTests.swift)). Die iSTFTNet- und Vocos-Module in den anderen TTS-Backends sind Scaffolds. |
| Nicht-autoregressives TTS mit einem Duration-Predictor (FastSpeech, VITS, Kokoro) | 2019, 2021, 2025 | teilweise | Das Kokoro-82M-Modul ([`KokoroMLXSynthesizer.swift`](../../Sources/BasaltInference/TTS/KokoroMLXSynthesizer.swift)) lädt nur Gewichte, deren Key und Shape zu einem mit Seed initialisierten Skelett passen ([`TTSAudioConditioning.swift`](../../Sources/BasaltInference/TTS/TTSAudioConditioning.swift)). Kein Paritätstest gefunden. |
| Neuronale RVQ-Codecs (SoundStream, EnCodec, Mimi) und auf Mimi aufbauendes Pocket TTS | 2021–2026; B.12 | teilweise | Codec-Module im Mimi- und SNAC-Stil starten mit einer zufälligen `.tiny`-Initialisierung ([`StreamingAudioCodecs.swift`](../../Sources/BasaltInference/Speech/StreamingAudioCodecs.swift)). `PocketTTSSynthesizer` ist ein Platzhalter, der Zeichen über ein zufälliges Embedding auf Codes abbildet ([`SopranoAndPocketSynthesizers.swift`](../../Sources/BasaltInference/Speech/SopranoAndPocketSynthesizers.swift)). |
| FSQ-Codebooks (CosyVoice 3) | 2025; B.12 | unterstützt | ZONOS3-Mini verwendet einen 32-Codebook-FSQ-Multi-Head-DAC ([#525](https://github.com/goodmai/basalt/issues/525), [#527](https://github.com/goodmai/basalt/issues/527)). |
| Codec-Sprachmodell-TTS (VALL-E, Fish-Speech, Qwen3-TTS) | 2023–2026 | unterstützt | ZONOS3-Mini führt einen 1.6B-Llama-Backbone über Codec-Tokens bei einem RTF von 0.23–0.26 aus ([`Zonos3MiniLM.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniLM.swift), [#527](https://github.com/goodmai/basalt/issues/527)). Das Qwen3-TTS-Modul ([`Qwen3TTSSynthesizer.swift`](../../Sources/BasaltInference/TTS/Qwen3TTSSynthesizer.swift)) ist ein Scaffold. |
| Flow-Matching-TTS (F5-TTS, CosyVoice 3) | 2024–2025 | teilweise | [`CosyVoice3Modules.swift`](../../Sources/BasaltInference/TTS/CosyVoice3Modules.swift) ist ein mit Seed initialisiertes Scaffold, das Gewichte nach dem Best-Effort-Prinzip lädt. |
| Vollduplex-Sprach-LM (Moshi mit Mimi) | 2024; B.12 | teilweise | Der LFM2.5-Audio-Duplex-Session-Runner lädt keine Gewichte ([`LFM25AudioSessionRunner.swift`](../../Sources/BasaltInference/Speech/LFM25AudioSessionRunner.swift)). Die Freisprech-Sprachfunktion der Mac-App ist eine Kaskade aus SpeechAnalyzer, LLM und TTS ([#604](https://github.com/goodmai/basalt/issues/604)). |
| Persona-gepromptetes Duplex, Duplex mit Tool-Calls und Omni Thinker–Talker (PersonaPlex, NemotronLabs VoiceChat, Qwen-Omni) | 2025–2026; B.12 | noch nicht | Keine Belege gefunden. |
### Bild- und Videogenerierung (Diffusion / Video)

Bild- und Video-Backends werden geroutet (`/v1/images/*`, `/v1/videos/*` in [`RESTServer.swift`](../../Sources/BasaltServer/REST/RESTServer.swift)). Jedes erstellt ein mit Seed initialisiertes Skelett und kopiert ausschließlich die Safetensors hinein, deren Schlüssel und Shape übereinstimmen ([`ImageRunnerCore.swift`](../../Sources/BasaltInference/Image/ImageRunnerCore.swift), [`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift)). Die Bild-Text-Konditionierung ist ein Fourier-Hash-Embedder ([`SharedTextEncoderBridge.swift`](../../Sources/BasaltInference/Image/SharedTextEncoderBridge.swift)). Es wurde kein Paritätstest mit echten Checkpoints gefunden, sodass diese Mechanismen als teilweise bewertet werden.

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| VAE | 2013 | teilweise | VAE-Decoder in den Bild- und Video-Scaffolds ([`Causal3DVAE.swift`](../../Sources/BasaltInference/Video/Causal3DVAE.swift)) |
| GAN | 2014 | teilweise | Nur Inferenz von GAN-trainierten Decodern wie dem ZONOS3 DAC. Kein adversariales Training. |
| DDPM, DDIM, Score SDE und EDM | 2015–2022 | noch nicht | Keine ε-Vorhersage und kein DDIM-Sampler gefunden. Die Sampler integrieren ein Geschwindigkeitsfeld. |
| Classifier-free Guidance | 2022 | unterstützt | ZONOS3 verwendet CFG 1.5 ([`Zonos3MiniSampling.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniSampling.swift), [#527](https://github.com/goodmai/basalt/issues/527)). Die Bild- und Video-Scaffolds akzeptieren ebenfalls eine Guidance-Scale. |
| Latente Diffusion mit einem DiT und adaLN-Zero (LDM, DiT) | 2021–2022 | teilweise | [`ImageDiTModules.swift`](../../Sources/BasaltInference/Image/ImageDiTModules.swift) und [`PixelDiTModules.swift`](../../Sources/BasaltInference/Image/PixelDiTModules.swift) (Scaffold) |
| Rectified Flow und Flow Matching | 2022; B.10 | teilweise | Geschwindigkeitsfeld-Sampler in [`S3DiTSynthesizer.swift`](../../Sources/BasaltInference/Image/S3DiTSynthesizer.swift) und [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift) (Scaffold) |
| MMDiT-Dual- und Single-Stream-Blöcke sowie In-Context-Editing (SD3, FLUX.1, FLUX.1 Kontext / FLUX.2) | 2024–2025 | teilweise | `dualBlocks` und `singleBlocks` in [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift). Referenzbild-Bearbeitungen laufen über `/v1/images/edits` ([`ReferenceImageKVCache.swift`](../../Sources/BasaltInference/Image/ReferenceImageKVCache.swift), [#605](https://github.com/goodmai/basalt/issues/605)) (Scaffold). |
| REPA und der entkoppelte DDT | 2024–2026; B.10 | noch nicht | Beide sind Alignment-Verfahren zur Trainingszeit mit DINOv2-Features. Kein Nachweis gefunden. |
| Video-DiT über einem kausalen 3D-VAE, einschließlich des SNR-geschalteten Zwei-Experten-Denoisers von Wan 2.2 (CogVideoX, HunyuanVideo, LTX-Video, Wan) | 2024–2025 | teilweise | `serve --video-model` und `/v1/videos/generations` ([`PhasedVideoRunnerActor.swift`](../../Sources/BasaltInference/Video/PhasedVideoRunnerActor.swift), [#608](https://github.com/goodmai/basalt/issues/608)–[#611](https://github.com/goodmai/basalt/issues/611)). Das Video-DiT routet Tokens über generische Experten (4 Experten, Top-2), ohne SNR-Umschaltung ([`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift)). |
| Audio-Video-Dual-Stream-DiT (LTX-2, LTX-2.5) | 2026 | teilweise | Ein Audio-Eingabestream in [`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift). `ltx_2_5_av`-Verzeichnisse werden von [`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift) erkannt (Scaffold). |

### Tokenisierung und Embeddings

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| BPE- und SentencePiece/Unigram-Tokenizer | 2015, 2018 | unterstützt | swift-transformers-Tokenizer bedienen jedes Modell ([CHANGELOG 0.10.0](../../CHANGELOG.md)). |
| Kontrastive Text-Embeddings und Retrieval (InfoNCE/CPC, RAG) | 2018, 2020 | teilweise | `/v1/embeddings` und `/v1/rerank` ([#178](https://github.com/goodmai/basalt/issues/178)), sowie der semantische Cache LANTERN ([#625](https://github.com/goodmai/basalt/issues/625)). Kein Retrieval-Index und keine RAG-Pipeline gefunden. |

### Flaggschiff-Modellfamilien (Tabellen A.2–A.3)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| Bereits bereitgestellte Familien: Qwen3 und Qwen 3.5/3.8, Gemma 4, Nemotron 3/3.5, GLM-4.5, Inkling 2 Mini | 2025–2026 | unterstützt | Verifizierte Zeilen in [`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift). Golden-Tests decken Gemma 4 26B-A4B, Qwen3.8-27B und nemotron_h ab. `glm4_moe` stammt aus dem Fork und ist unverifiziert. Inkling 2 besitzt Parität mit mlx-lm ([#755](https://github.com/goodmai/basalt/issues/755)). |
| DeepSeek-V3 / R1 | 2024–2025 | unterstützt | `deepseek_v3` ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)), in basalt unverifiziert. Mit 671B übersteigt es die meisten Macs. |
| Kimi K2 | 2025 | teilweise | Das DeepSeek-V3-Layout lädt, aber der Modelltyp `kimi_k2` ist nicht zugeordnet. Es existiert nur sein Tool-Call-Parser ([`ToolCallFormat.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLMCommon/Tool/ToolCallFormat.swift)). |
| Llama 4 Scout / Maverick | 2025 | noch nicht | Es gibt keinen Modelltyp `llama4` in der Fork-Factory ([`LLMModelFactory.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/LLMModelFactory.swift)). |
| Frontier-Modelle mit Sparse Attention: DeepSeek-V3.2, GLM-5, DeepSeek V4 Pro, Kimi K3, Tencent Hy4 | 2025–2026 | noch nicht | Kein Modelltyp für diese Familien. DSA, Gated MLA und iHC existieren nur als Tiny-Fixture-Mechanismen ([#864](https://github.com/goodmai/basalt/pull/864)), und CSA/HCA fehlt. KDA und AttnRes existieren separat (bailing_hybrid, Inkling 2). |

### Adaptive Runtime, binäre Artefakte und Wave-12–17-Architekturen (`BSL-101..402`)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| Adaptive Runtime, deklarative Topologie und `.bslt` RFC-001 (`BSL-101..402`) | 2026–2027 | unterstützt | `BSL-101` ([`TensorTopologyScanner.swift`](../../Sources/BasaltCore/Topology/TensorTopologyScanner.swift), [`ArchitectureIntrospector.swift`](../../Sources/BasaltCore/Topology/ArchitectureIntrospector.swift), `BSL-401` exotische IR), `BSL-103` ([`UMACapacityPlanner.swift`](../../Sources/BasaltCore/UMA/UMACapacityPlanner.swift), [`MemoryGovernor.swift`](../../Sources/BasaltInference/UMA/MemoryGovernor.swift)), `BSL-201` ([`DynamicGraphAssembler.swift`](../../Sources/BasaltInference/DynamicGraph/DynamicGraphAssembler.swift), [`LazyWeightStore.swift`](../../Sources/BasaltInference/DynamicGraph/LazyWeightStore.swift)), `BSL-202` ([`AdaptiveKVScheduler.swift`](../../Sources/BasaltInference/UMA/AdaptiveKVScheduler.swift)), `BSL-301`/`BSL-302` (`basalt explain`, `basalt lock`, [`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift)) und `BSL-303` (`.bslt` [RFC-001](../rfc/RFC-001.md) 16-KiB-ausgerichteter Container in [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Qwen4-Hybride (`qwen4`, `qwen4_exp`: GDN + QSA, MACaQ, MTP, PLE) | 2026 | unterstützt | [`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4ExpModel.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpModel.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), [`Qwen4ExpMTP.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpMTP.swift) und fusionierte Metal-Kernels ([`Qwen4Primitives+Fused.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Primitives+Fused.swift)) mit MACaQ-Parität ([#1205](https://github.com/goodmai/basalt/issues/1205), [#1231](https://github.com/goodmai/basalt/pull/1231), [#1232](https://github.com/goodmai/basalt/pull/1232)). |
| Gemma-4-Familie (`gemma4`, `gemma4_unified`, QAT / MACaQ / PLE, MedGemma 2, CellGemma) | 2026 | unterstützt | `Gemma4Text` / `Gemma4` (5:1 Sliding Window + globales p-RoPE 0.25, `K=V` [`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift), PLE, Golden-verifiziertes `gemma-4-26B-A4B-it-qat-4bit`, PV-MACaQ 3.2 bpw) sowie [`MedGemma2Profile.swift`](../../Sources/BasaltCore/MedGemma/MedGemma2Profile.swift) und [`CellGemmaProfile.swift`](../../Sources/BasaltCore/CellGemma/CellGemmaProfile.swift) ([#645](https://github.com/goodmai/basalt/issues/645), [#1235](https://github.com/goodmai/basalt/pull/1235)). |
| Inkling 2 P1–P3 (`inkling2`, `inkling2_loop`, AttnRes + DSpark + Loop Exit) | 2026 | unterstützt | [`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift), [`Inkling2Checkpoint.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Checkpoint.swift), [`Inkling2DSpark.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2DSpark.swift), [`Inkling2WindowKVCache.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2WindowKVCache.swift) und [`Inkling2LoopExit.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2LoopExit.swift) zur Vervollständigung der P1–P3-Parität ([#650](https://github.com/goodmai/basalt/issues/650), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| GigaChat4 & DeepSeek-V1 (`gigachat4`, `deepseek`) | 2026 | unterstützt | [`GigaChat4Model.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4Model.swift), [`GigaChat4Configuration.swift`](../../Sources/BasaltCore/Models/GigaChat4Configuration.swift), [`GigaChat4AttentionAndMoE.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4AttentionAndMoE.swift) ([#894](https://github.com/goodmai/basalt/issues/894)) und `DeepSeek-MoE v1` (`deepseek`, [#896](https://github.com/goodmai/basalt/issues/896), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Granite Docling V2 & DeepSeek-VL2 + Unlimited-SVG | 2026 | unterstützt | [`GraniteDoclingModel.swift`](../../Sources/BasaltInference/Models/GraniteDocling/GraniteDoclingModel.swift) (`granite_docling_v2`, [`OCRRecipe.swift`](../../Sources/BasaltCore/OCR/OCRRecipe.swift)) und [`DeepseekVLV2Model.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2Model.swift) mit begrenzter Unlimited-SVG-Validierung (`SVGStreamSanityHarness` / `SVGStreamValidator` in [`DeepseekVLV2DeepEncoder.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2DeepEncoder.swift), [#1235](https://github.com/goodmai/basalt/pull/1235)). |

### Wave 12–13 & `v0.18.0` Abschlüsse mit echten Gewichten (2026–2027)

| Mechanismus / Modelltyp | Kapitel (Jahr) | Status in basalt | Wo in basalt |
|---|---|---|---|
| `Ideogram-4.6-dev` & `Kandinsky-ImageSR-2.0` (`ideogram_4_6`, `kandinsky_sr2`) | 2026 | unterstützt | `Ideogram46Model` / `Ideogram46Synthesizer` mit Qwen3-VL-Text-Encoder und Flux2-VAE-Parität ([`Ideogram46Model.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Model.swift), [`Ideogram46Synthesizer.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Synthesizer.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1275](https://github.com/goodmai/basalt/pull/1275), [#1289](https://github.com/goodmai/basalt/pull/1289)) und `KandinskyImageSR2Model` / `KandinskyImageSR2Loader` mit Diffusers- und Unified-Checkpoint-VAE-Routing ([`KandinskyImageSR2Model.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Model.swift), [`KandinskyImageSR2Loader.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Loader.swift), [#1259](https://github.com/goodmai/basalt/issues/1259), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1285](https://github.com/goodmai/basalt/pull/1285)). |
| `LTX-2.5` (48L AV-DiT + 3D VAE) & `Magenta-RT3` (`ltx_2_5_av`, `magenta_realtime_3`) | 2026 | unterstützt | Real-Weight 48-Layer `LTX25RealTransformer` + `LTX25RealVideoVAE` ([`LTX25RealTransformer.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealTransformer.swift), [`LTX25RealVideoVAE.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealVideoVAE.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1279](https://github.com/goodmai/basalt/pull/1279), [#1289](https://github.com/goodmai/basalt/pull/1289)) und `Magenta-Realtime-3` Streaming-Audiogenerierung ([`MagentaRealtime3Blocks.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Blocks.swift), [`MagentaRealtime3Checkpoint.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Checkpoint.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| `Mirage` & `Theta-3B` (`mirage`, `theta`) | 2026 | unterstützt | `Mirage` Real-Weight-Loader mit `.cact`-Tokenizer, Vision `level_memory`/Letterbox/Dense Pre-Norm und `HadamardMLP`-Parität ([`MirageDecoder.swift`](../../Sources/BasaltInference/Models/Mirage/MirageDecoder.swift), [`MirageCheckpoint.swift`](../../Sources/BasaltInference/Models/Mirage/MirageCheckpoint.swift), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1288](https://github.com/goodmai/basalt/pull/1288)), sowie `Theta-3B` Real-Task-Parität ([`ThetaModel.swift`](../../Sources/BasaltInference/Models/Theta/ThetaModel.swift), [`ThetaAutoEncoder.swift`](../../Sources/BasaltInference/Models/Theta/ThetaAutoEncoder.swift), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| Vision-Segmentierung, 3D-Pose & Neuro-Foundation-Modelle (`SAM3`, `SAM3DBody`, `UniversalBrain`) | 2026 | unterstützt | `facebook/sam3` mit OIHW-Conv-Transposition ([`SAM3MaskDecoder.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3MaskDecoder.swift), [`SAM3Loader.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3Loader.swift)), `sam-3d-body-dinov3` ([`SAM3DBodyConfiguration.swift`](../../Sources/BasaltCore/Models/SAM3DBodyConfiguration.swift)) und `universal-brain-base` ([`UniversalBrainBaseModel.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseModel.swift), [`UniversalBrainBaseLoader.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseLoader.swift)) Abschlüsse mit echten Gewichten ([#1260](https://github.com/goodmai/basalt/issues/1260), [#1271](https://github.com/goodmai/basalt/pull/1271), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1279](https://github.com/goodmai/basalt/pull/1279), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| `PHOTON` hierarchisches latentes autoregressives LM (`photon`) | 2026 | unterstützt | Hierarchische U-Net-Ebenen mit optionaler QK-Norm für Qwen3-Upcycling, `L=1` `recGen`, Sparse-Cache-Roundtrip und Bridge-Initialisierung ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)). |
| `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)`, `MACaQ` fusionierter Metal-Flip-Kernel & `TS Solver v3 95%` | 2026 | unterstützt | `Qwen4-35B-A3B` PromptCache-Wiederverwendung und `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) `ForwardProbe` ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287)); `MACaQ` fusionierter Metal-Flip-Kernel, skaleninvariante Akzeptanz, E2M1-Ties, 3D-MoE-GGUF-Untransform und W4A4/W4A8-Fallback ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)); sowie **TS Solver v3 95%** (95.00% 7-Bucket-Mastery `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |

**Gesamt (aktualisiert bis Waves 12–17 & `v0.18.0`, 2026-12-11): 132 Zeilen — unterstützt 69, teilweise 41, noch nicht 18, außerhalb des Umfangs 4.**
## **Literaturverzeichnis**

Das Literaturverzeichnis umfasst **445 einzeln nummerierte Primärquellen** (wissenschaftliche Publikationen, grundlegende Monographien und offene Repositories für den Zeitraum 1958–2027) in chronologischer Reihenfolge:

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
> 37. Linnainmaa, S. (1970). *The representation of the cumulative rounding error of an algorithm as a Taylor expansion of the local rounding errors*. Masterarbeit, University of Helsinki.113  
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
> 50. Werbos, P. J. (1974). *Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences*. Dissertation, Harvard University.123  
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
> 67. Fukushima, K. (1979). Neural network model for a mechanism of pattern recognition unaffected by shift in position — Neocognitron (auf Japanisch). *Transactions of the IECE of Japan*, J62-A(10), 658–665.86  
> 68. Cooper, L. N., Liberman, F., & Oja, E. (1979). A theory for the acquisition and loss of neuron specificity in visual cortex. *Biological Cybernetics*, 33(1), 9–28.  
> 69. Fukushima, K. (1980). Neocognitron: A self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position. *Biological Cybernetics*, 36(4), 193–202.129  
> 70. Grossberg, S. (1980). How does a brain build a cognitive code? *Psychological Review*, 87(1), 1–51.  
> 71. Baur, W., & Strassen, V. (1983/1980). The complexity of partial derivatives. *Theoretical Computer Science*, 22(3), 317–330.114  
> 72. Hinton, G. E., & Anderson, J. A. (Hrsg.). (1981). *Parallel Models of Associative Memory*. Lawrence Erlbaum Associates.  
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
> 93. Rumelhart, D. E., McClelland, J. L., & the PDP Research Group. (1986). *Parallel Distributed Processing: Explorations in the Microstructure of Cognition* (Bd. 1 & 2). MIT Press.150  
> 94. Smolensky, P. (1986). Information processing in dynamical systems: Foundations of harmony theory. In *Parallel Distributed Processing* (Bd. 1, S. 194–281). MIT Press.  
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
> 111. Watkins, C. J. C. H. (1989). *Learning from Delayed Rewards*. Dissertation, King's College, University of Cambridge.  
> 112. Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming*, 45(1–3), 503–528.153  
> 113. Bridle, J. S. (1990/1989). Probabilistic interpretation of feedforward classification network outputs, with relationships to statistical pattern recognition (Softmax). *Neurocomputing*, Springer, 227–236.  
> 114. Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.154  
> 115. Werbos, P. J. (1990). Backpropagation through time: What it does and how to do it. *Proceedings of the IEEE*, 78(10), 1550–1560.  
> 116. LeCun, Y., Denker, J. S., & Solla, S. A. (1990). Optimal brain damage. *NeurIPS*, 2, 598–605.  
> 117. Schmidhuber, J. (1990). Making the world differentiable: On using self-supervised fully recurrent neural networks for dynamic reinforcement learning and planning in non-stationary environments. Technical Report FKI-126-90, TU München.7  
> 118. Hansen, L. K., & Salamon, P. (1990). Neural network ensembles. *IEEE TPAMI*, 12(10), 993–1001.  
> 119. Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). Adaptive mixtures of local experts. *Neural Computation*, 3(1), 79–87.156  
> 120. Hochreiter, S. (1991). *Untersuchungen zu dynamischen neuronalen Netzen*. Diplomarbeit, Institut für Informatik, Technische Universität München.7  
> 121. Schmidhuber, J. (1992/1991). Learning to control fast-weight memories: An alternative to dynamic recurrent networks. *Neural Computation*, 4(1), 131–139 (TR FKI-147-91, März 1991).22  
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
> 140. LeCun, Y., & Bengio, Y. (1995). Convolutional networks for images, speech, and time series. In *The Handbook of Brain Theory and Neural Networks* (S. 255–258). MIT Press.  
> 141. Bishop, C. M. (1995). *Neural Networks for Pattern Recognition*. Oxford University Press.88  
> 142. Olshausen, B. A., & Field, D. J. (1996). Emergence of simple-cell receptive field properties by learning a sparse code for natural images. *Nature*, 381(6583), 607–609.  
> 143. Neal, R. M. (1996). *Bayesian Learning for Neural Networks*. Lecture Notes in Statistics, Bd. 118, Springer.  
> 144. Goller, C., & Küchler, A. (1996). Learning task-dependent distributed representations by backpropagation through structure. *Proceedings of IEEE ICNN*, 1, 347–352.  
> 145. Ripley, B. D. (1996). *Pattern Recognition and Neural Networks*. Cambridge University Press.  
> 146. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.155  
> 147. Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, 45(11), 2673–2681.  
> 148. Hochreiter, S., & Schmidhuber, J. (1997). Flat minima. *Neural Computation*, 9(1), 1–42.  
> 149. Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting (AdaBoost). *Journal of Computer and System Sciences*, 55(1), 119–139.  
> 150. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition (LeNet-5). *Proceedings of the IEEE*, 86(11), 2278–2324.  
> 151. LeCun, Y., Bottou, L., Orr, G. B., & Müller, K.-R. (1998). Efficient BackProp. In *Neural Networks: Tricks of the Trade* (S. 9–50). Springer.  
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
> 163. Jaeger, H. (2001). *The "echo state" approach to analysing and training recurrent neural networks*. GMD Report 148, Forschungszentrum Informationstechnik (GMD).  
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
> 352. Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., ... & Sayed, W. E. (2024/2023). Mixtral of experts. *arXiv:2401.04088* (offene Gewichte Dez. 2023).234  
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
> 406. DeepSeek-AI, Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., ... & Liang, W. (2025). DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv:2501.12948* (*Nature*, Sept. 2025).50  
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
#### **Zitierte Werke**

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
