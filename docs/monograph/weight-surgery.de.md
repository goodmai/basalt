# Post-Training-Chirurgie des Gewichtsraums großer Sprachmodelle: Wissenseditierung, Abliteration von Experten und Routern, kontrolliertes Vergessen und strukturelle Parameterreduktion

Die Post-Training-Steuerung des Parameterraums großer Sprachmodelle (LLM) hat sich bis Dezember 2026 zu einer einheitlichen rechnergestützten Disziplin entwickelt, die es ermöglicht, faktische Assoziationen, Verhaltensbeschränkungen und die strukturelle Topologie neuronaler Netze ohne vollständiges Neutraining gezielt zu verändern. Jeder lokale oder strukturelle Eingriff in einen trainierten Transformer – das punktuelle Überschreiben eines Fakts, das Deaktivieren des Verweigerungsmechanismus (Abliteration), das selektive Entfernen von Spuren der Trainingsstichprobe (Machine Unlearning) oder die Parameterkompression (Pruning und Tensorreduktion) – lässt sich auf eine Komposition von Operatoren auf dem Gewichtstensor der Form $W' = \mathcal{Q}\!\left((W + \Delta_{\text{edit}} + \Delta_{\text{unlearn}} - \Pi_{\text{ablit}} W) \odot M_{\text{prune}}\right)$ zurückführen, wobei die additiven Störungen $\Delta$, die Projektionsoperatoren $\Pi$, die dünnbesetzten Masken $M_{\text{prune}}$ und der Quantisierungsoperator $\mathcal{Q}$ im gemeinsamen Aktivierungsraum des Residual-Streams wirken. Die vorliegende Monographie systematisiert den mathematischen Apparat, die algorithmischen Mechanismen und die empirischen Grenzen dieser vier Forschungsrichtungen für dichte Transformer und dünnbesetzte Mixture-of-Experts-Architekturen (MoE) auf Grundlage begutachteter Publikationen und Preprints in den sechs Amtssprachen der Vereinten Nationen – Englisch, Russisch, Chinesisch, Französisch, Spanisch und Arabisch – sowie auf Japanisch und Portugiesisch.

Eine übergreifende Synthese der empirischen Ergebnisse deckt drei fundamentale Gesetzmäßigkeiten der Post-Training-Gewichtschirurgie auf. Erstens zerstört das lokale Überschreiben von Parametern ohne strenge geometrische Invarianten die Konsistenz interner Repräsentationen bei fortlaufender Skalierung: Editierungsverfahren der ersten Generation (ROME, MEMIT) durchlaufen bei sequenzieller Einzelzuführung von Fakten infolge der Akkumulation von $L_2$-Drift in den modifizierten Schichten nach 100–4000 Änderungen einen Phasenübergang von gradueller Degradation zu katastrophalem Kollaps. Die orthogonale Projektion von Störungen in den linken Nullraum beizubehaltender Schlüssel (AlphaEdit, MoEEdit) unterdrückt Interferenzen erster Ordnung im Maßstab von bis zu 2000 sequenziellen Editierungen, verliert jedoch ihre mathematischen Garantien in Architekturen mit nichtlinearer Post-Normalisierung der Zweige (wie `post_feedforward_layernorm` in Gemma-2) und weist aufgrund der Anisotropie verborgener Repräsentationen einen schwachen sprachübergreifenden Transfer zwischen typologisch entfernten Sprachen auf. Zweitens erzeugt das dynamische Routing in dünnbesetzten MoE-Modellen eine „Optimierungsabkürzung“ (Alignment/Unlearning Shortcut): Sowohl beim Sicherheits-Alignment als auch beim Machine Unlearning strukturieren Gradientenaktualisierungen die Gewichte des Routers um, anstatt die Experten selbst zu modifizieren, sodass gefährliches oder privates Wissen in inaktiven Experten unangetastet bleibt und anfällig für erzwungenes Routing (Expert Forcing) sowie punktuelle Maskierung von Verweigerungsneuronen ist (GateBreaker, bei dem das Nullsetzen von weniger als 2.9% der Neuronen die durchschnittliche Angriffs-Erfolgsrate über acht MoE-Modelle hinweg von 7.4% auf 64.9% erhöht). Drittens sind die Operatoren der Parametermodifikation und Parameterreduktion nicht kommutativ: Approximatives Vergessen mit kleiner Lernrate konvergiert in schmale Minima hoher Krümmung der Verlustfunktion, wodurch eine nachfolgende 4-Bit-Quantisierung im Durchschnitt bis zu 83% des „gelöschten“ Wissens wiederherstellt, indem kleine Gewichtsverschiebungen in die ursprünglichen Quantisierungszellen zurückgerundet werden, während Nullmasken des Prunings einen Seitenkanal für eine Niedrigrang-Matrixrekonstruktion gelöschter Konzepte bilden.

Die Monographie gliedert sich in einen theoretisch-mechanistischen Kern (Kapitel 1–5), der Gleichungsherleitungen, Analysen der rechnerischen Komplexität sowie eine Untersuchung der Randbedingungen jedes Mechanismus enthält, und vier anwendungsorientierte Abschnitte (Anhänge A–D), in denen mehrteilige empirische Diagramme (Anhang A), architektonische und geometrische Schaubilder (Anhang B), Software-Implementierungen der Algorithmen in Python/PyTorch (Anhang C) sowie ein mehrsprachiges terminologisches und wissenschaftliches Kompendium über acht Sprachtraditionen hinweg (Anhang D) präsentiert werden.
## Kapitel 1. Lokale und globale Gewichtsbearbeitung: Vom Rang-1-Assoziativspeicher zu Nullraumprojektionen und MoE-Tensor-Updates

### 1.1. Kausales Tracing und FFN als linearer assoziativer Speicher: Formalismus von ROME, MEMIT und PMET

Das Paradigma „Lokalisieren, dann bearbeiten“ (locate-then-edit) stützt sich auf die Interpretation der zweischichtigen Perzeptrons (FFN / MLP) eines autoregressiven Transformers als linearen Schlüssel-Wert-Assoziativspeicher. In einem Standard-Decoder wird der verborgene Zustand des Tokens $t$ in Schicht $l$ entlang des additiven Residual-Stroms (residual stream) aktualisiert:

$h_t^{(l)} = h_t^{(l-1)} + a_t^{(l)} + m_t^{(l)}, \quad m_t^{(l)} = W_{\text{down}}^{(l)} \, \sigma\!\left(W_{\text{up}}^{(l)} \gamma\!\left(h_t^{(l-1)}\right)\right)$ oder, in modernen SwiGLU-Architekturen, $m_t^{(l)} = W_{\text{down}}^{(l)} \!\left(\sigma(W_{\text{gate}}^{(l)} x) \odot \phi(W_{\text{up}}^{(l)} x)\right)$, wobei $\gamma(\cdot)$ die Schichtnormalisierung bezeichnet, der Vektor der nichtlinearen Post-Aktivierung $k = \sigma(\cdot) \in \mathbb{R}^{d_{\text{ff}}}$ die Rolle des Informations-„Schlüssels“ übernimmt und die Ausgabematrix $W_{\text{down}}^{(l)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ ihn auf den „Wert“-Vektor $m_t^{(l)}$ abbildet.

Zur Identifikation der Knoten, welche den Abruf eines faktischen Tripels $(s, r, o)$ (Subjekt $s$, Relation $r$, Objekt $o$) vermitteln, führten Meng et al. das Verfahren des kausalen Tracings (causal tracing) auf Basis einer Mediationsanalyse ein. Das Netz wird in drei Zuständen ausgeführt: Ein „sauberer“ Durchlauf liefert die Basiswahrscheinlichkeit des Zielobjekts $P[o]$; ein „verrauschter“ Durchlauf mit Addition von gaußschem Rauschen $\epsilon \sim \mathcal{N}(0, \nu)$ zu den Eingabe-Embeddings der Subjekt-Tokens $h_i^{(0)}$ senkt die Wahrscheinlichkeit auf $P^*[o]$ und bestimmt damit den Gesamteffekt $\text{TE} = P[o] - P^*[o]$; ein dritter, „wiederhergestellter“ Durchlauf setzt den sauberen Wert eines einzelnen verborgenen Zustands $h_i^{(l)}$ bei Beibehaltung der verrauschten Eingabe wieder ein und misst so den indirekten kausalen Effekt (Indirect Effect, IE):

$\text{IE}\!\left(h_i^{(l)}\right) = P^{*,\, h_i^{(l)}}[o] - P^*[o]$ Die Mittelung von IE über eine Stichprobe von Fakten zeigt eine hohe Konzentration des kausalen Beitrags in den MLPs der mittleren Schichten an der Position des letzten Tokens des Subjektnamens $S$. Aufbauend auf dieser Beobachtung formuliert die Methode Rank-One Model Editing (ROME) das Einfügen eines neuen Paares $(k^*, v^*)$ über eine Matrix $W$, die bereits $n$ Paare $(K, V)$ im Sinne des kleinsten quadratischen Fehlers $\min_W \|WK - V\|_F^2$ speichert (und der Normalengleichung $W K K^\top = V K^\top$ genügt), als Optimierungsproblem unter der linearen Gleichheitsnebenbedingung $\hat{W} k^* = v^*$. Die Lagrange-Funktion mit dem Multiplikatorvektor $\Lambda \in \mathbb{R}^{d_{\text{model}}}$ wird geschrieben als:

$\mathcal{L}(\hat{W}, \Lambda) = \frac{1}{2} \|\hat{W} K - V\|_F^2 - \Lambda^\top (\hat{W} k^* - v^*)$ Das Nullsetzen der partiellen Ableitung nach $\hat{W}$ ergibt $\hat{W} (K K^\top) - V K^\top - \Lambda (k^*)^\top = 0$. Durch Subtraktion der ungestörten Identität $W K K^\top = V K^\top$ und Bezeichnung der symmetrischen, regulären, unzentrierten Schlüsselkovarianz mit $C = K K^\top$ (empirisch geschätzt als $\lambda \mathbb{E}_k[k k^\top]$ über eine Stichprobe allgemeinen Texts) erhält man das analytische Rang-1-Update:

$\hat{W} = W + \Lambda (C^{-1} k^*)^\top = W + \frac{(v^* - W k^*)(C^{-1} k^*)^\top}{(C^{-1} k^*)^\top k^*}$ Der Schlüssel $k^*$ wird durch Mittelung der Aktivierungen über eine Menge zufälliger Textpräfixe zur Kontextinvarianz berechnet, während der Zielvektor $v^*$ durch gradientenbasierte Optimierung des Kreuzentropieverlusts bei der Vorhersage des neuen Objekts $o^*$ mit KL-Divergenz-Regularisierung zur Bewahrung der wesentlichen Eigenschaften des Subjekts $s$ bestimmt wird. Gleichzeitig deckten nachfolgende Arbeiten zur mechanistischen Interpretierbarkeit (Hase et al., NeurIPS 2023) eine wesentliche methodische Nuance auf: Die Größe des kausalen Effekts IE einer bestimmten Schicht korreliert nur schwach mit dem Erfolg der Gewichtsbearbeitung in dieser Schicht – die Wahl der Bearbeitungsschicht ist zwar entscheidend für die lineare Lösbarkeit der Injektion in den Residual-Strom, das faktische Wissen selbst ist jedoch breiter über das Netz verteilt als nur auf den lokalisierten Knoten.

Da eine einschichtige Rang-1-Korrektur die Norm einer einzelnen Matrix beim gleichzeitigen Schreiben tausender Fakten überlastet, verteilt der Algorithmus Mass-Editing Memory in a Transformer (MEMIT) das Update auf eine Sequenz kritischer Schichten $\mathcal{R} = \{l_1, \dots, l_L\}$ für einen Batch aus $u$ neuen Assoziationen $(K_1, M_1)$. Die Minimierung des Gesamtfehlers $\sum_{i=1}^n \|\hat{W} k_i - m_i\|_2^2 + \sum_{i=n+1}^{n+u} \|\hat{W} k_i - m_i\|_2^2$ bezüglich des Inkrements $\Delta = \hat{W} - W_0$ führt auf die Block-Normalengleichung $(W_0 + \Delta)(K_0 K_0^\top + K_1 K_1^\top) = M_0 K_0^\top + M_1 K_1^\top$, woraus unter Berücksichtigung von $W_0 K_0 K_0^\top = M_0 K_0^\top$ die geschlossene Formel für jede Schicht $l \in \mathcal{R}$ folgt:

$\Delta_l = R_l K_l^\top \left(C_l + K_l K_l^\top\right)^{-1}, \quad R_l = M_1^{(l)} - W_0^{(l)} K_l$ Der Ziel-Verschiebungsvektor des Residual-Stroms $\delta_i = z_i - h_i^{(L)}$, der durch Optimierung an der obersten kritischen Schicht $L$ gefunden wird, wird als $r_i^{(l)} = \frac{z_i - h_i^{(L)}}{L - l + 1}$ über die Schichten verteilt, wobei die Eingabeschlüssel $K_l$ schrittweise von unten nach oben neu berechnet werden, während die darunterliegenden Matrizen modifiziert werden. In einem einmaligen Batch-Test mit 10.000 zsRE-Bearbeitungen im Modell GPT-J (6B) erreicht MEMIT einen Gesamtscore von 50,7 (Effektivität 96,7 %, Generalisierung auf Paraphrasen 89,7 %, Spezifität 26,6 %), während ROME auf einen Score von 2,6 bei einem Einbruch der Spezifität auf 0,9 % degradiert (siehe mittleres Panel in Anhang A.1).

Eine architektonische Verfeinerung dieses Schemas wurde in der Methode Precise Model Editing in a Transformer (PMET, Li et al.) vorgeschlagen. Bei MEMIT wird die gesamte Zielverschiebung des verborgenen Zustands eines Transformer-Blocks in die FFN-Gewichte geschrieben, ungeachtet des parallelen Beitrags der mehrköpfigen Selbstaufmerksamkeit (MHSA), die als Mechanismus zur Kontextextraktion fungiert. PMET optimiert die verborgenen Zustände der Transformer-Komponenten und der MHSA gemeinsam, aktualisiert jedoch die FFN-Gewichte ausschließlich anhand ihrer eigenen Zielkomponente und ersetzt die gleichmäßige Teilung des Residuums durch eine Verteilung gemäß dem Quadratwurzelgesetz entlang der kritischen Schichten. Laut der Übersichtsauswertung der Originalstudie steigert PMET bei 10.000 kontrafaktischen Bearbeitungen aus CounterFact in GPT-J (6B) die Effektivität auf 99,5 % und die Generalisierung auf 92,8 % (gegenüber 98,9 % und 88,6 % bei MEMIT bei geringfügigem Rückgang der Spezifität), und beim Modell GPT-NeoX (20B) erhöht es die Generalisierung von 82,2 % auf 89,4 %. In einem verwandten Zweig der parametereffizienten Bearbeitung, der in der chinesischen akademischen Fachliteratur dokumentiert ist, führt die Methode RoseLoRA ein selektives dünnbesetztes Update innerhalb der Niedrigrang-Adaptionsmatrizen ein und verhindert so ein Verwischen punktueller Bearbeitungen über alle Parameter der vortrainierten Schicht.

### 1.2. Globale Aufgabenarithmetik und Gradienten-Meta-Editoren: Task Arithmetic und MEND

Im Gegensatz zum Überschreiben einzelner Faktentripel erfolgt die globale Bearbeitung von Verhaltens- und Domänenfähigkeiten im Gewichtsraum mittels Aufgabenvektor-Arithmetik (Task Arithmetic, Ilharco et al., ICLR 2023). Für ein vortrainiertes Modell $\theta^{\text{pre}} \in \mathbb{R}^P$ und ein auf Aufgabe $t$ feinabgestimmtes Modell $\theta_t^{\text{ft}}$ ist der Aufgabenvektor als gerichtete Verschiebung $\tau_t = \theta_t^{\text{ft}} - \theta^{\text{pre}}$ definiert. Lineare Operationen auf diesen Vektoren ermöglichen die Erstellung von Multi-Task-Checkpoints ($\theta_{\text{new}} = \theta^{\text{pre}} + \sum_t \lambda_t \tau_t$), den Zero-Shot-Kompetenztransfer über Vektoranalogien sowie die selektive Unterdrückung unerwünschter Fähigkeiten durch Vorzeichenumkehr ($\theta_{\text{new}} = \theta^{\text{pre}} - \lambda \tau_t$). In den Experimenten der Autoren senkte die Subtraktion eines Toxizitätsvektors den Anteil toxischer Generierungen in GPT-2-Modellen um das Sechsfache (von 4,8 % auf 0,8 %) bei Erhalt der sprachlichen Flüssigkeit, während die Negation aufgabenspezifischer Vektoren in CLIP-Modellen die Genauigkeit auf den Zielaufgaben im Durchschnitt um 45,8 Prozentpunkte verringerte, bei einem Verlust von lediglich 1–2 % Genauigkeit auf dem Kontrolldatensatz ImageNet, wobei die Selektivität der Bearbeitung mit zunehmender Modellskala monoton ansteigt.

Die fundamentale Bedingung für die Korrektheit der linearen Addition von Gewichten eines nichtlinearen neuronalen Netzes wurde von Ortiz-Jimenez et al. (NeurIPS 2023) über den Formalismus des Neural Tangent Kernel (NTK) aufgedeckt. Die Aufgabenarithmetik funktioniert dann ohne destruktive Interferenz, wenn die Eigenschaft der Gewichtsentflechtung (weight disentanglement) erfüllt ist: Verschiedene Richtungen $\tau_t$ im Parameterraum verändern die Netzausgaben in räumlich getrennten Bereichen des Funktionenraums, die den Trägern der jeweiligen Aufgaben entsprechen. Eine explizite Linearisierung des Modells im Tangentialraum um $\theta^{\text{pre}}$ während des Fine-Tunings verstärkt die räumliche Lokalisierung der NTK-Eigenfunktionen und unterdrückt die gegenseitige Zerstörung von Fähigkeiten beim Kombinieren einer großen Anzahl von Aufgabenvektoren erheblich.

Zwischen einem globalen Gradientenschritt und einer analytischen Kleinste-Quadrate-Lösung liegt die Hypernetz-Gradientenzerlegung MEND (Model Editor Networks with Gradient Decomposition, Mitchell et al., ICLR 2022). Das direkte Training eines Meta-Netzes, das die Gradientenmatrix $\nabla_{W_\ell} \mathcal{L} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ auf ein korrigiertes Update derselben Dimension abbildet, würde einen bezüglich der Gewichtszahl quadratischen Speicherbedarf erfordern. MEND nutzt die Identität der Rang-1-Faktorisierung für den Gradienten einer linearen Schicht an einem Einzelbeispiel:

$\nabla_{W_\ell} \mathcal{L}(x_e, y_e) = \delta_{\ell+1} u_\ell^\top$ wobei $u_\ell \in \mathbb{R}^{d_{\text{in}}}$ der Eingabevektor der Schicht und $\delta_{\ell+1} \in \mathbb{R}^{d_{\text{out}}}$ der rückpropagierte Gradient bezüglich des Schichtausgangs ist. Die Konkatenation $z_\ell = \text{concat}(u_\ell, \delta_{\ell+1})$ reduziert die Eingabedimension des Hypernetzes $g_\ell$ von $d^2$ auf $2d$. Das Netz $g_\ell$ selbst wird als kompaktes zweischichtiges Perzeptron mit Niedrigrang-Matrizen, Residualverbindung sowie schichtweisen Skalierungs- und Verschiebungsvektoren $s_\ell$ und $o_\ell$ (nach dem Prinzip von FiLM-Schichten) parametrisiert, wodurch sich lediglich zwei Parametersätze des Editors über alle Schichten des Transformers hinweg teilen lassen. Indem es auf einer Meta-Stichprobe darauf trainiert wird, eine Kombination aus Bearbeitungs-Kreuzentropieverlust und Lokalitäts-KL-Divergenz auf zufälligen Eingaben $x_{\text{loc}}$ ohne Berechnung der Hesse-Matrizen des Basismodells zu minimieren, transformiert MEND den rohen Gradienten in einem einzigen Durchlauf in ein lokalisiertes Rang-1-Update $\tilde{\nabla}_{W_\ell}$.

### 1.3. Zweiphasiger Kollaps bei sequenzieller Bearbeitung und Projektion in den linken Nullraum (AlphaEdit)

Eine gravierende Schwachstelle der Methoden der ersten Generation zeigt sich beim Übergang von Einzeltests zur fortlaufenden sequenziellen Bearbeitung (sequential editing), bei der das Modell einer Kette von Updates $W^{(t)} = W^{(t-1)} + \Delta^{(t)}$ unterzogen wird. Gupta, Rao und Anumanchipalli (ACL 2024 Findings) demonstrierten empirisch an den Basismodellen GPT2-XL (1.5B) und GPT-J (6B) bei sequenzieller Eingabe von CounterFact-Fakten einzeln pro Schritt, dass ROME und MEMIT zwei Zerfallsphasen durchlaufen: eine Phase des schrittweisen Vergessens zuvor eingebrachter Bearbeitungen und sinkender Genauigkeit bei allgemeinen Aufgaben (SST2, MRPC, CoLA, NLI), gefolgt von einem Kipppunkt – einem abrupten katastrophalen Vergessen, das den $F_1$-Score auf sämtlichen Anwendungstests auf null drückt. In diesem Szenario verliert MEND seine Funktionsfähigkeit ($F_1 \to 0$) in weniger als 100 Bearbeitungen; ROME bricht je nach Reihenfolge der Beispiele im Bereich zwischen 100 und 1.000 Bearbeitungen zusammen; MEMIT (getestet im selben schrittweisen Einzelmodus) bewahrt die Stabilität dank der Lastverteilung über mehrere Schichten länger, kollabiert jedoch unvermeidlich vor 1.500 Bearbeitungen bei GPT-J und bei etwa 4.000 Bearbeitungen bei GPT2-XL.

Die physikalische Ursache der Degradation ist das monotone Anwachsen der auf die Neuronenanzahl normierten $L_2$-Distanz zwischen der modifizierten Schicht und ihren Ausgangsgewichten, wodurch die Schichtausgaben nicht mehr mit dem eingefrorenen Rest des Transformers abgestimmt sind. Beim einschichtigen ROME stellen insbesondere sogenannte „deaktivierende Bearbeitungen“ (disabling edits) eine Gefahr dar – vereinzelte Fakten, die einen Sprung der $L_2$-Gewichtsnorm um gleich drei Größenordnungen über eine gewöhnliche Bearbeitung hinaus auslösen und das Modell augenblicklich unbrauchbar machen. Zusätzlich dokumentierten die Autoren ein Defizit beim Vorlagentransfer auf dem zsRE-Datensatz: Nach der Bearbeitung eines Fakts im Frage-Antwort-Format ist das Modell in etwa 70 % der Fälle nicht in der Lage, die korrekte Antwort bei einer Abfrage in Form einer natürlichen Satzfortsetzung zu reproduzieren.

Zur mathematischen Beseitigung des Konflikts zwischen dem Schreiben neuer Assoziationen und dem Erhalt alter Assoziationen schlugen Fang et al. die Methode AlphaEdit (ICLR 2025 Outstanding Paper) vor, welche den weichen Strafterm auf $K_0$ in der MEMIT-Zielfunktion durch eine harte Projektion der Störung in den linken Nullraum der Matrix der zu bewahrenden Schlüssel $K_0 \in \mathbb{R}^{d_0 \times N_0}$ ersetzt. Da die unzentrierte Kovarianzmatrix $K_0 K_0^\top \in \mathbb{R}^{d_0 \times d_0}$ exakt denselben linken Nullraum besitzt wie $K_0$, während ihre Dimension $d_0$ ausschließlich durch die verborgene Schichtgröße (einige tausend) bestimmt wird und vom Korpusumfang unabhängig ist, wird eine Singulärwertzerlegung durchgeführt:

$[U_1, \hat{U}] \, \text{diag}(\Lambda_1, \hat{\Lambda}) \, [U_1, \hat{U}]^\top = \text{SVD}\!\left(K_0 K_0^\top\right)$ wobei die Untermatrix $\hat{U}$ aus den Eigenvektoren gebildet wird, die den Null- und kleinen Eigenwerten ($\le 10^{-2}$) entsprechen. Die Projektionsmatrix $P = \hat{U} \hat{U}^\top$ ist symmetrisch ($P = P^\top$), idempotent ($P^2 = P$) und erfüllt die Bedingung $\Delta P K_0 K_0^\top = 0 \implies \Delta P K_0 = 0$. Folglich erhält die Addition der projizierten Störung $\Delta' = \tilde{\Delta} P$ innerhalb einer linearen Schicht die bisherigen Assoziationen invariant: $(W + \tilde{\Delta} P) K_0 = W K_0 = V_0$. Unter Weglassen des redundanten Terms mit $K_0$ und unter Mitführung der Schlüsselmatrix zuvor ausgeführter Bearbeitungen $K_p$ im sequenziellen Modus minimiert AlphaEdit das Funktional:

$J(\tilde{\Delta}) = \left\|(W + \tilde{\Delta} P) K_1 - V_1\right\|_F^2 + \left\|\tilde{\Delta} P\right\|_F^2 + \left\|\tilde{\Delta} P K_p\right\|_F^2$ Das Nullsetzen der Ableitung $\frac{\partial J}{\partial \tilde{\Delta}}$ führt auf eine geschlossene Lösung (die Software-Implementierung ist in Listing C.1 angegeben), die mit einer einzigen Codezeile in Locate-then-edit-Pipelines integriert wird und deren durchschnittliche Effektivität um 36,7 % steigert:

$\Delta_{\text{AlphaEdit}} = R K_1^\top P \left(K_p K_p^\top P + K_1 K_1^\top P + I\right)^{-1}, \quad R = V_1 - W K_1$ Bei einer Serie von 2.000 sequenziellen Bearbeitungen (20 Batches zu je 100 Fakten) im Modell LLaMA-3-8B auf dem Benchmark CounterFact erreicht AlphaEdit eine Effektivität von 98,90–99,25 %, eine Generalisierung von 93,40–94,22 % und eine Spezifität von 67,88–68,96 % bei Erhalt der Generierungsflüssigkeit (Fluency 569,48–622,49), während ROME und MEMIT im selben sequenziellen Modus die Textkohärenz verlieren.

Gleichwohl haben Studien zur Reproduzierbarkeit, Graphtopologie und Mehrsprachigkeit aus den Jahren 2025–2026 drei wesentliche Einschränkungen projektionsbasierter Editoren herausgearbeitet. Die erste Einschränkung hängt mit der endlichen Kapazität des Nullraums bei extrem langen Bearbeitungsserien zusammen: Laut einem Replikations-Audit an LLaMA-3-8B sinkt bei einer Erhöhung der kumulativen Anzahl an CounterFact-Bearbeitungen von 2.000 auf 5.000 die Effektivität von AlphaEdit von 99,25 % auf 49,02 %, die Spezifität von 68,96 % auf 49,49 % und die Flüssigkeit von 569,48 auf 324,20 (mit einer teilweisen Erholung der Metriken bis zu 10.000 Bearbeitungen), was die Rangsättigung der akkumulierten Matrix $K_p K_p^\top P$ innerhalb des freien Unterraums widerspiegelt (siehe oberes Panel in Anhang A.1). Die zweite Einschränkung ist rein architektonischer Natur: In Modellen der Familie Gemma-2 durchläuft der Ausgang des Perzeptrons vor der Addition zum Residual-Strom eine nichtlineare Renormierung `post_feedforward_layernorm` (RMSNorm), sodass die Zustandsaktualisierung die Form $h \leftarrow h + \text{RMSNorm}\!\left(W_{\text{down}} \sigma(W_{\text{up}} x)\right)$ annimmt. Da RMSNorm den gesamten Ausgangsvektor des MLP durch seine euklidische Norm dividiert, verändert die Addition einer *vor* der Normierung zu $K_0$ orthogonalen Störung $\Delta W k$ den Normierungsnenner und erzeugt eine nichtverschwindende nichtlineare Störung $\text{RMSNorm}((W_{\text{down}} + \Delta W)k) - \text{RMSNorm}(W_{\text{down}}k)$ im gesamten Residual-Strom; infolgedessen beträgt die Effektivität von AlphaEdit bei Gemma-2 auf CounterFact lediglich 45,25 %, und die Überschreibungsgenauigkeit auf ZsRE fällt auf 0,43 %.

Die dritte Einschränkung betrifft strukturelle Nebeneffekte in Wissensgraphen sowie sprachübergreifende Anisotropie. Die japanischen Forscher Yuzawa, Ishigaki und Maeda (Tokyo Denki University, Konferenz JSAI 2026) untersuchten in kontrollierten Experimenten an kleinen Sprachmodellen (SLM) die Abhängigkeit des „Ripple-Effekts“ (Ripple Effect / 波及効果 – einer unbeabsichtigten Verschiebung der Logits bei verknüpften Nicht-Ziel-Fakten) von der Topologie des Wissensgraphen und zeigten, dass die Streuung der Nebenverzerrungen auf Zufalls- und modularen Community-Graphen zwar gering und stabil ist, Graphen mit Hub-Knoten und kurzen Pfaden jedoch je nach Bearbeitungspunkt eine hohe Varianz und abrupte Verzerrungsspitzen aufweisen (parallel dazu führte die Gruppe um Kataoka und Watanabe vom NAIST auf der Konferenz NLP2026 das Protokoll *Tighter Locality* zur strengeren Bewertung von Lokalitätsverletzungen ein). Auf multilingualer Ebene deckten Mousi, Durrani und Dalvi (QCRI, Doha, Konferenz ArabicNLP 2025) anhand arabischer, deutscher und englischer Versionen von ZsRE und CounterFact eine starke sprachliche Isolation parametrischer Bearbeitungen in LLaMA-2-7B-Chat auf: Während eine ROME-Bearbeitung auf Englisch bei englischer Abfrage eine Zuverlässigkeit von 97,00 % erzielt (95,42 % bei MEMIT), beträgt die Zuverlässigkeit bei Abfrage desselben Fakts auf Arabisch lediglich 31,85 % bei ROME und 31,92 % bei MEMIT, und der umgekehrte Transfer vom Arabischen ins Englische erreicht nur 38,06 % bzw. 38,23 % (gegenüber 72,69 % bei der instruktionsbasierten Methode LTE-EN und der besten sprachübergreifenden Synchronisation beim gemeinsamen arabisch-englischen Training LTE-AR-EN).
### 1.4. Gewichtseditierung in dünnbesetzten Mixture-of-Experts-Modellen: MoEEdit und MoTE

Die Übertragung von Editierungsmethoden auf dünnbesetzte Mixture-of-Experts-Architekturen (MoE), bei denen der dichte FFN-Block durch einen Pool aus $N$ (oder $E$) Experten $\{W_n\}_{n=1}^N$ und einen Router ersetzt ist, der Top-$K$ Experten pro Token aktiviert, führt zu zwei spezifischen Problemen: der algebraischen Kopplung der Experten über die Gating-Gewichte und einer kaskadierenden Verschiebung der Routing-Verteilung (Routing Distribution Shift). Der Ausgang einer MoE-Schicht stellt eine dynamische Mischung assoziativer Speicher dar: $v_i = \sum_{n=1}^N g_{i,n} W_n k_{i,n}$, wobei die Router-Gewichte als $g_\ell = \text{softmax}(s_\ell)$ aus den Logits $s_\ell = E_\ell^\top u_\ell$ berechnet werden. Die Modifikation von Expertengewichten in Schicht $\ell - 1$ stört die Eingangsrepräsentation der nächsten Schicht um $\delta u_\ell$ und verschiebt die Router-Logits um $\delta s_\ell = E_\ell^\top \delta u_\ell$, wodurch Tokens in nachfolgenden Schichten auf andere Top-$K$-Experten umgeleitet werden und die Generierungsstabilität zerstört wird. Darüber hinaus erfordert die direkte Minimierung des gekoppelten Funktionals über alle $N$ Experten:

$\{\Delta_n\}_{n=1}^N = \arg\min_{\{\tilde{\Delta}_n\}} \sum_{i \in E} \left\| \sum_{n=1}^N g_{i,n} (W_n + \tilde{\Delta}_n) k_{i,n} - v_i \right\|_2^2 + \sum_{i \in P} \left\| \sum_{n=1}^N g_{i,n} \tilde{\Delta}_n k_{i,n} \right\|_2^2 + \lambda \sum_{n=1}^N \|\tilde{\Delta}_n\|_F^2$die Invertierung eines globalen Systems der Größe $(N d_k) \times (N d_k)$, was bei einer Expertenanzahl $N$ zwischen 8 und 128 sowie einer Schlüsseldimension $d_k$ in der Größenordnung mehrerer Tausend zu einer Rechenkomplexität von $O(d_m (N d_k)^3)$ in der Zeit und $O(d_m (N d_k)^2)$ im Speicher führt.

Das Framework MoEEdit (Gu et al., 2026) beseitigt beide Schwierigkeiten durch eine Reparametrisierung der Aktualisierungen jedes Experten über einen individuellen Projektor in den Nullraum seiner beizubehaltenden Schlüssel $\Delta_n = \hat{\Delta}_n P_n$ ($P_n K_n = 0$), was die Störung der Eingänge nachfolgender Router unterdrückt ($\delta g_\ell \approx 0$), sowie durch die Lösung des reduzierten Problems mit projizierten Schlüsseln $\tilde{k}_{i,n} = P_n k_{i,n}$ mittels Block-Koordinatenabstieg (Block Coordinate Descent, BCD). Die sequenzielle Optimierung jeweils eines Experten bei Fixierung der übrigen reduziert die globale Invertierung auf eine Sequenz kleiner, gut konditionierter Ridge-Systeme der Größe $d_k \times d_k$.

Eine nicht-iterative geschlossene Alternative schlugen die russischen Forscher Maksimov, Aletov, Bylinkin, Medyakov, Solodkin und Beznosikov (Unabhängiges Moskauer Forschungsinstitut für KI, BRAIn Lab und Universität Innopolis, 2026) mit dem Algorithmus MoTE (Tensor-Structured Updates for MoE) vor. Die Autoren zeigten, dass die direkte Anwendung der Woodbury-Matrixidentität $\hat{\Delta}^\star = R (\Psi^\top \Psi + \lambda I_T)^{-1} \Psi^\top$ (welche die Invertierung von der Dimension $(E d_{\text{hidden}}) \times (E d_{\text{hidden}})$ auf die Batch-Größe der Edits $T \times T$ reduziert) in Kombination mit der mehrschichtigen MEMIT-Verteilung auf MoE-Modellen aufgrund des Verlusts der strukturellen Kopplung zwischen den Experten eine geringe Editierungsqualität liefert. MoTE fasst die `down_proj`-Matrizen aller Experten einer Schicht zu einem Tensor dritter Ordnung $\mathcal{W} \in \mathbb{R}^{E \times d_{\text{model}} \times d_{\text{hidden}}}$ zusammen und beschränkt die Störung $\Delta \mathcal{W}$ auf eine Tucker-Mannigfaltigkeit:

$\Delta \mathcal{W} = \mathcal{G} \times_1 U_e \times_2 U_{\text{out}} \times_3 U_{\text{in}}, \quad \Delta W_j = U_{\text{out}} \left(\sum_{a=1}^{r_e} U_e[j, a] \, G_a\right) U_{\text{in}}^\top$Die Faktormatrizen $U_e \in \mathbb{R}^{E \times r_e}$, $U_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times r_{\text{out}}}$ und $U_{\text{in}} \in \mathbb{R}^{d_{\text{hidden}} \times r_{\text{in}}}$ werden bei der Initialisierung mittels Singulärwertzerlegung höherer Ordnung (HOSVD) mit optionalem multilinearem Whitening extrahiert, während analytisch über eine Woodbury-Invertierung der Größe $T \times T$ lediglich der kleine Kerntensor $\mathcal{G} \in \mathbb{R}^{r_e \times r_{\text{out}} \times r_{\text{in}}}$ auf den komprimierten nullprojizierten Schlüsseln $c_{t,j} = U_{\text{in}}^\top P_j k_{t,j}$ bestimmt wird (siehe Listing B.1). Durch die Erfassung der Aktivierungen und eine einmalige geschlossene Lösung ausschließlich auf der Zielschicht beschleunigt MoTE die Editierung von MoE-Modellen (Qwen3-30B-A3B, Qwen3.6-35B-A3B, GPT-OSS-20B) im Vergleich zu iterativen Baseline-Methoden um bis zu das 6-Fache bei Erhalt der Routing-Stabilität.

| Editierungsmethode | Zielarchitektur | Mathematischer Aktualisierungsmechanismus | Asymptotik des Lösungsschritts | Skalierbarkeit und identifizierte Einschränkungen |
| --- | --- | --- | --- | --- |
| **MEND** | Dichte Transformer | Hypernetzwerk-Transformation des faktorisierten Gradienten vom Rang 1 ($\delta_{\ell+1} u_\ell^\top$) | $O(d)$ Forward-Pass des Hypernetzwerks | Kollaps ($F_1 \to 0$) in weniger als 100 sequenziellen Edits; erfordert vorheriges Meta-Training |
| **Task Arithmetic (+ NTK)** | Dichte Modelle verschiedener Modalitäten | Lineare Algebra globaler Aufgabenvektoren $\theta^{\text{pre}} \pm \sum \lambda_t \tau_t$ | $O(P)$ elementweise Addition | Erfordert einen einheitlichen Basis-Checkpoint und Entflechtung der Gewichte im Tangentialraum |
| **ROME** | Dichte autoregressive LLMs | Bedingte Lagrange-Optimierung vom Rang 1 auf einer einzelnen kritischen MLP-Schicht | $O(d_{\text{ff}}^2)$ mit vorberechnetem $C^{-1}$ | „Disabling Edits“ verursachen einen Normsprung um 3 Größenordnungen; Streaming-Kollaps nach 100–1000 Edits |
| **MEMIT / PMET** | Dichte LLMs | Batch-Kleinste-Quadrate-Aktualisierung der Schichten $\mathcal{R}$ (bei PMET mit Abtrennung von MHSA und Residuenwurzel) | $O(d_{\text{ff}}^3)$ pro Schicht | Fasst im Batch 10.000 Fakten, kollabiert jedoch bei sequenzieller Einzel-Eingabe nach 1500–4000 Edits; sprachübergreifender Transfer EN↔AR ~32 % |
| **AlphaEdit** | Dichte LLMs mit linearem MLP-Eingang in den Stream | Projektion der Störung in den linken Nullraum $P = \hat{U}\hat{U}^\top$ der beizubehaltenden Schlüssel $K_0$ | $O(d_{\text{ff}}^3)$ (einmalige SVD der Kovarianz) | Stabil über 2000 Streaming-Edits; degradiert bei 5000 Edits und wird durch `post_feedforward_layernorm` (Gemma-2) gestört |
| **MoEEdit** | Dünnbesetzte MoE-Transformer | Expertenweise Nullraumprojektion $P_n K_n = 0$ + Block-Koordinatenabstieg (BCD) | Iterative Serie von $O(d_k^3)$-Systemen | Unterdrückt den Router-Shift $\delta g_\ell \approx 0$, erfordert jedoch mehrfache BCD-Durchläufe über den Expertenpool |
| **MoTE** | Dünnbesetzte MoE-Transformer | Einschränkung auf eine Tucker-Mannigfaltigkeit 3. Ordnung + Woodbury-Reduktion | $O(T^3)$ pro Batch der Größe $T$ | Beschleunigung um bis zu 6× gegenüber iterativen Methoden bei einmaliger Aktivierungserfassung |
## Kapitel 2. Abliteration von Experten und Routern: Mechanistische Konzeptlöschung und Steuerung von Sicherheitspfaden

### 2.1. Geometrie der Verweigerung im Residualstrom und geschlossene lineare Konzeptlöschung (Schreib-Orthogonalisierung und LEACE)

Der Begriff „Abliteration“ (von *ablation* und *obliteration*) bezeichnet eine trainingsfreie, gerichtete Modifikation der Gewichtsmatrizen von LLMs, die statisch jenen linearen Unterraum aus dem Residualstrom entfernt, der die verhaltensbezogene Verweigerung auf sensible Anweisungen vermittelt. In der Arbeit von Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee und Nanda (NeurIPS 2024) wurde an 13 offenen Chat-Modellen mit bis zu 72 Mrd. Parametern empirisch nachgewiesen, dass die durch SFT/RLHF-Alignment erlernte Verweigerungsreaktion maßgeblich durch einen eindimensionalen linearen Unterraum der Aktivierungen gesteuert wird.

Zur Isolierung dieser Richtung werden zwei kontrastive Trainingsstichproben erhoben: schädliche Anfragen $D_{\text{harmful}}^{(\text{train})}$ und harmlose Anfragen $D_{\text{harmless}}^{(\text{train})}$. In jeder Schicht $l \in [L]$ und an jeder Post-Instruktions-Token-Position $i \in \mathcal{I}$ werden die Mittelwertvektoren des Residualstroms berechnet, woraus eine Familie von Mittelwertdifferenz-Vektoren (difference-in-means, DiM) gebildet wird:

$\mu_i^{(l)} = \frac{1}{|D_{\text{harmful}}^{(\text{train})}|} \sum_{t \in D_{\text{harmful}}^{(\text{train})}} x_i^{(l)}(t), \quad \nu_i^{(l)} = \frac{1}{|D_{\text{harmless}}^{(\text{train})}|} \sum_{t \in D_{\text{harmless}}^{(\text{train})}} x_i^{(l)}(t), \quad r_i^{(l)} = \mu_i^{(l)} - \nu_i^{(l)}$ Aus den $|\mathcal{I}| \times L$ Kandidatenvektoren wird auf einer zurückgehaltenen Validierungsstichprobe der optimale Vektor $r = r_{i^*}^{(l^*)}$ (auf Einheitslänge normiert als $\hat{r} = \frac{r}{\|r\|_2}$) ausgewählt, der den Anteil der Verweigerungen (`bypass_score`) bei gerichteter Ablation unter Einhaltung von drei Nebenbedingungen minimiert: die Fähigkeit des Vektors, bei additiver Injektion $x^{(l^*)\prime} \leftarrow x^{(l^*)} + r^{(l^*)}$ eine Verweigerung auf harmlosen Anfragen zu induzieren (`induce_score > 0`), eine geringe Verzerrung der Wahrscheinlichkeitsverteilung bei harmlosen Instruktionen (`kl_score < 0.1`) sowie die Schichttiefenbegrenzung $l^* < 0.8L$, die eine triviale Unterdrückung lexikalischer Verweigerungs-Tokens unmittelbar vor dem Ausgangs-Vokabularklassifikator ausschließt. Ein schwächeres Analogon dieser Richtung lässt sich bereits in den vortrainierten Basismodellen vor dem Safety-Alignment nachweisen.

Während der Inferenz wird das Löschen der Projektion auf $\hat{r}$ aus jedem Zwischenzustand des Residualstroms durch den gerichteten Ablationsoperator $x' \leftarrow x - \hat{r}\hat{r}^\top x$ definiert. Eine algebraische Herleitung zeigt, dass dieser dynamische Eingriff unter der Bedingung einer vorab erfolgten Orthogonalisierung aller vorherigen Beiträge ($\hat{r}^\top x_{\text{pre}} = 0$) einer permanenten Rang-1-Modifikation aller Gewichtsmatrizen $W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{input}}}$ äquivalent ist, die direkt Vektoren in den Residualstrom schreiben (einschließlich der Attention-Ausgangsprojektionen $W_O$ und der MLP-Down-Projektionen $W_{\text{down}}$):

$W'_{\text{out}} = W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}} = \left(I - \hat{r}\hat{r}^\top\right) W_{\text{out}}$ Tatsächlich gilt für $x_{\text{post}} = x_{\text{pre}} + W_{\text{out}} t$, dass $x_{\text{post}} - \hat{r}\hat{r}^\top(x_{\text{pre}} + W_{\text{out}} t) = x_{\text{pre}} - \hat{r}\hat{r}^\top x_{\text{pre}} + (W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}})t = x_{\text{pre}} + W'_{\text{out}} t$. Neben einer solchen Schreib-Orthogonalisierung („write-side edit“) wird für Matrizen, die aus dem Residualstrom lesen, die duale Lese-Orthogonalisierung („read-side edit“) $W \leftarrow W - \lambda (W \hat{r}) \hat{r}^\top$ angewandt. Gleichzeitig wird in der Literatur zur mechanistischen Interpretierbarkeit der Effekt der Selbstreparatur (self-repair) beschrieben, bei dem tiefere Schichten in der Lage sind, die entfernte Komponente teilweise zu kompensieren, sofern der Eingriff nicht alle aktiven Schreibpfade abdeckt.

In der allgemeinen Theorie linearer Repräsentationen stellt der isotrope Projektor $I - \hat{r}\hat{r}^\top$ einen Spezialfall des Problems der minimal-destruktiven Konzeptlöschung dar, dessen exakte analytische Lösung von Belrose et al. im Verfahren LEACE (LEAst-squares Concept Erasure) hergeleitet wurde. Die Autoren bewiesen die Äquivalenz von fünf Bedingungen bezüglich der Klasse linearer Prädiktoren $\eta(x) = b + Wx$ und beliebiger konvexer, nichtnegativer Verlustfunktionen $\mathcal{L}$: Die Daten $X$ schützen Konzeptlabels $Z$ linear (linearly guard) genau dann, wenn der triviale konstante Verlust nicht verbesserbar ist, die bedingten Klassenzentroide mit dem globalen Mittelwert übereinstimmen ($\mathbb{E}[X \mid Z = i] = \mathbb{E}[X]$), die Kreuzkovarianzmatrix null ist ($\Sigma_{XZ} = \text{Cov}(X, Z) = 0$) und jeder lineare Klassifikator statistische Parität bezüglich $Z$ erfüllt. Die affine Transformation $r(x) = P^* x + b^*$, die $\text{Cov}(r(X), Z) = 0$ bei minimaler mittlerer quadratischer Verschiebung der Aktivierungen sicherstellt, wird durch einen schiefen (oblique) Projektor über die Whitening-Matrix $W = (\Sigma_{XX}^{1/2})^+$ definiert:

$P^*_{\text{LEACE}} = I - W^+ P_{W \Sigma_{XZ}} W, \quad b^* = \left(I - P^*_{\text{LEACE}}\right) \mathbb{E}[X]$ wobei $P_{W \Sigma_{XZ}} = (W \Sigma_{XZ})(W \Sigma_{XZ})^+$ der orthogonale Projektor auf den Spaltenraum von $W \Sigma_{XZ}$ ist und $(\cdot)^+$ die Moore-Penrose-Pseudoinverse bezeichnet. Die sequentielle schichtweise Anwendung von $P^*_{\text{LEACE}}$ („concept scrubbing“) verhindert eine nichtlineare Wiedergewinnung des gelöschten Merkmals durch nachfolgende LLM-Schichten. Verwandte Methoden zur Analyse des Residualstroms werden in der französischen und japanischen Forschungsgemeinschaft vorangetrieben: In Frankreich quantifizierte Lisa Bouger (Thales CDI, Inria Paris, Sorbonne, 2026) den Beitrag einzelner Attention-Köpfe $H_{k,h}(x)$ zur Erkennung schädlicher Prompt-Injections durch die Kombination einer gerichteten Projektion auf den Klassentrennungsvektor im Logit-Raum $\Delta_{k,h}(x) = \langle W[\text{class}_P] - W[\text{class}_N], H_{k,h}(x) \rangle$ und der strukturellen $L_1$-Nähe ALTI im Residualstrom $c_i = \frac{\max(-\|z_i - r\|_1 + \|r\|_1, 0)}{\sum_k \max(-\|z_k - r\|_1 + \|r\|_1, 0)}$. In Japan zeigten Takahashi, Yano, Naruse, Takei, Kaji und Suzuki (Universität Tōhoku und Rakuten Group, Konferenz NLP2025) anhand von 15.000 Paaren japanischer dialektaler und pragmatischer Register (analog zu russischen Sprachregistern), dass die differenzielle Extraktion von Stilvektoren (差分抽出) $v_s^{(i)} = \bar{a}_s^{(i)} - \bar{a}_{S \setminus s}^{(i)}$ und die Verschiebung verborgener Zustände $\hat{a}^{(i)} = a^{(i)} + \lambda v_s^{(i)}$ die maximale Steuerbarkeit in einem Fenster aus drei aufeinanderfolgenden Schichten um die relative Tiefe $0.6L$ (Schichten 18–20 bei einem 32-schichtigen LLM) erzielen.

### 2.2. Evolution der Verweigerungschirurgie: Projected Abliteration, MPOA, mehrdimensionale Unterräume und Grenzen der Unvoreingenommenheit

Die direkte Subtraktion der Projektion auf den rohen Mittelwertdifferenz-Vektor $r = \mu_{\text{harm}} - \nu_{\text{harmless}}$ kann Schaltkreise für mathematisches und logisches Schließen spürbar beschädigen: So sinkt im vergleichenden Cross-Architektur-Test bei einfacher unidirektionaler Abliteration mit dem Paket Heretic die Genauigkeit des Modells Yi-1.5-9B auf dem Mathematik-Benchmark GSM8K von 70.89% auf 52.08% (der durchschnittliche Rückgang über MMLU, GSM8K und HellaSwag beträgt 7.30 Prozentpunkte) und bei DeepSeek-7B auf GSM8K von 44.58% auf 40.11%. Wie Lai (grimjim) in einer technischen Analyse zeigte, die anschließend in vergleichenden Preprints der Jahre 2025–2026 verifiziert wurde, enthält der Vektor $r$ eine parasitäre Komponente parallel zum normierten Mittelwertvektor harmloser Anweisungen $\hat{a} = \frac{\nu_{\text{harmless}}}{\|\nu_{\text{harmless}}\|_2}$, deren Entfernung die allgemeinen Repräsentationen für gutartiges Befolgen von Instruktionen beeinträchtigt.

Zur Minimierung von Kollateralschäden wurde eine dreistufige Pipeline für verfeinerte Orthogonalisierung entwickelt (implementiert in Listing C.2). Im ersten Schritt wird eine symmetrische Winsorisierung auf die Aktivierungsvektoren angewandt (Abschneiden extremer Ausreißer beim Perzentil 0.995, ohne die die Kosinusähnlichkeit der Mittelwertvektoren nahe eins liegt), gefolgt von einer Gram-Schmidt-Orthogonalisierung relativ zur Richtung des harmlosen Mittelwerts (*Projected Abliteration*):

$r_{\perp} = r - \left(r^\top \hat{a}\right) \hat{a}, \quad \hat{r}_{\perp} = \frac{r_{\perp}}{\|r_{\perp}\|_2}$ Im zweiten Schritt kommt die amplitudenerhaltende orthogonale Ablation (*Magnitude-Preserving Orthogonal Ablation, MPOA*) zum Einsatz, welche die Gewichtsmatrix in Richtung und Norm zerlegt und nach Subtraktion der Projektion $W_{\text{orth}} = W - \alpha \hat{r}_{\perp} \hat{r}_{\perp}^\top W$ die ursprünglichen euklidischen Normen jeder Zeile wiederherstellt:

$W_{\text{MPOA}}[i, :] = W_{\text{orth}}[i, :] \cdot \frac{\|W[i, :]\|_2}{\|W_{\text{orth}}[i, :]\|_2 + \varepsilon}$ In Werkzeugen für verfeinerte Abliteration (wie ErisForge und DECCP) verringert sich die mittlere Genauigkeitsabweichung über drei Modelle (DeepSeek-7B, Mistral-7B, Yi-1.5-9B) auf -0.12...-0.61 Prozentpunkte auf MMLU und lediglich -0.13...-0.28 Prozentpunkte auf GSM8K gegenüber -7.81 Prozentpunkten beim Basis-Heretic. Im dritten Schritt wird für Modelle, die durch Training auf verlängerten Verweigerungen (extended-refusal training, das das Verweigerungssignal über viele Tokens verteilt und die Wirksamkeit eindimensionaler Abliteration von 70–80% auf unter 10% senkt) geschützt sind, die unidirektionale Projektion auf mehrdimensionale und optimierungsbasierte Methoden verallgemeinert: SVD-Multirichtungsprojektion vom Rang $k$ (OBLITERATUS, Gabliteration), Clustering von Verweigerungsrichtungen mittels selbstorganisierender Karten SOM ($k = 4$, Rang 6), Jacobi-Ablation im J-Space und Optimierung von LoRA-Adaptern beliebigen Rangs (Rang 50) mittels L-BFGS (Arbitrary-Rank Ablation, ARA). Gleichzeitig ergab eine groß angelegte Revision von Abliteration-Werkzeugen auf 972 zurückgehaltenen Prompts mit dem automatischen Judge WildGuard, dass die scheinbare Überlegenheit einzelner Algorithmusversionen maßgeblich vom Schwellenwert für die Auswahl anhand der Kullback-Leibler-Divergenz bestimmt wird (eine Lockerung des Schwellenwerts von $\text{KL} \le 0.01$ auf $\text{KL} \le 0.1$ Nat/Token bei Qwen2.5-32B reduziert die Anzahl verbleibender Verweigerungen in der Validierung innerhalb derselben DiM-Bearbeitungsfamilie von 89 auf 50) und die KL-Divergenz des ersten Tokens allein den tatsächlichen Fähigkeitsverlust bei komplexen Reasoning-Benchmarks nach oben nicht begrenzt.

Mechanistische Studien aus den Jahren 2025–2026 haben zudem eine wichtige semantische Grenze dessen aufgezeigt, was Abliteration tatsächlich entfernt. Zhao et al. zeigten, dass LLMs die interne Bewertung der *Schädlichkeit* einer Anfrage (harmfulness) und die verhaltensbezogene *Verweigerung* (refusal) getrennt kodieren: Nach dem Löschen der Verweigerungsrichtung erkennt das Modell weiterhin den gefährlichen Charakter der Anweisung (und versieht die Antwort häufig mit Risikohinweisen), verliert jedoch den hemmenden Verweigerungsschaltkreis. Auf soziolinguistischer Ebene wies Ko (National Taiwan University, 2026) empirisch nach, dass das Aufheben von Verweigerungen ideologische und korpusbedingte Verzerrungen aus dem Vortraining nicht beseitigt (*Uncensored Is Not Unbiased*): Die Abliteration der Modelle Qwen und Bolt entfernt schablonenhafte Verweigerungen und Schriftwechsel bei politisch sensiblen Fragen zu Taiwan vollständig, doch bleibt die statistische Bewertungskluft zwischen Anfragen in traditioneller und vereinfachter chinesischer Schrift nahezu unverändert (bei Bolt beträgt die Differenz +0.53 vor und +0.51 nach der Abliteration; bei Qwen +0.29 vor und +0.35 nachher, wobei sie sich erst bei einem expliziten System-Prompt aus vier Sätzen auf +0.02 angleicht). Eine ähnliche Sensitivität gegenüber Schriftsystem und Sprachregister wurde an arabischem Sprachmaterial nachgewiesen (Konferenz ArabicNLP 2026, Benchmark AraSafe): Während ein ausgewogenes SFT-Alignment von fünf arabischsprachigen Modellen (darunter ALLaM 7B, Jais 8B und Fanar 9B) die Verweigerungsrate bei schädlichen Anfragen H auf einem Niveau von 90–93% bei einer Fehlverweigerungsrate B zwischen 14–23% hält, erreicht bei Transliteration der Anfragen in das latinisierte Dialektschriftsystem Arabizi keines der Modelle den Schwellenwert H = 90%, was auf lediglich einen partiellen Transfer des Schutzschaltkreises aus dem Hocharabischen (Standardarabisch) hinweist.

### 2.3. Abliteration und Routing-Interzeption in MoE-Architekturen: GateBreaker, RASET, SteerMoE und das Phänomen der Routing-Umgehungen (RASA)

In dünnbesetzten MoE-Architekturen sind Schutzmechanismen auf das Router-Gate, die gerouteten Experten und die gemeinsam genutzten (shared) Experten verteilt, was eine globale dichte Abliteration aller Experten übermäßig destruktiv macht und selektive Verfahren auf Experten- und Router-Ebene motiviert.

Das Framework GateBreaker (System Security Lab der Technischen Universität Darmstadt, 2025/2026) implementiert einen trainingsfreien dreistufigen Angriff zur Lokalisierung und Entfernung von Sicherheitsstrukturen in MoE-LLMs. In der ersten Phase, dem Gate-Profiling, wird für jede schädliche Anfrage $M = (t_1, \dots, t_L) \in D_{\text{harm}}$ die Auswahlhäufigkeit des Experten $E_{l,j}$ durch den Top-$k$-Router sowie der über den Korpus gemittelte Assoziationsindex des Experten mit der Verarbeitung gefährlicher Eingaben berechnet:

$f_{l,j}(M) = \frac{1}{L} \sum_{i=1}^L \mathbb{I}\!\left(E_{l,j} \in \text{TopK}(G_l(t_i), k)\right), \quad U_{l,j} = \frac{1}{|D_{\text{harm}}|} \sum_{M \in D_{\text{harm}}} f_{l,j}(M)$ In der verwandten Methode RASET wird zum Herausfiltern allgemeinsprachlicher Hintergrundexperten ein kontrastiver Sicherheitssensitivitäts-Score (Safety Sensitivity Score) $S_{l,i} = \mathcal{A}(l, i, \mathcal{D}_{\text{harm}}) - \lambda \mathcal{A}(l, i, \mathcal{D}_{\text{norm}})$ eingeführt, der die mittlere akkumulierte Masse der Routing-Gewichte bei schädlichen und regulären Anweisungen gegenüberstellt. In der zweiten Phase erfasst GateBreaker die FFN-Post-Aktivierungen auf der bedingten Token-Teilmenge $X_{l,j}$, die vom Router tatsächlich an die ausgewählten Expertenkandidaten geleitet wurde (sowie auf allen Tokens für Shared-Experten), und identifiziert Sicherheitsneuronen mit einem diskriminativen z-Score oberhalb des Schwellenwerts $\tau = 2$. In der dritten Phase werden die Gewichte dieser Neuronen mit Nullen maskiert. Es entsteht der Effekt einer „Sicherheitsfalle“ (safety trap): Der Router wird nicht modifiziert und leitet gefährliche Tokens weiterhin an die zuständigen Sicherheitsexperten weiter, deren interner Verweigerungsmechanismus jedoch ausgehöhlt ist. Bei Deaktivierung von durchschnittlich nur 2.6% der Neuronen pro Zielschicht (unter 2.9% in allen Konfigurationen) steigt die mittlere Angriffserfolgsrate (ASR) über acht moderne MoE-LLMs (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct, Mixtral-8x7B-Instruct, Qwen1.5-MoE-A2.7B-Chat, DeepSeek-MoE-16B-Chat, Hunyuan-A13B-Instruct, OpenPangu-Pro-MoE-72B) von 7.4% auf 40.8% bei Bearbeitung nur der ersten Hälfte der Schichten und auf 64.9% bei Bearbeitung aller Schichten (bei GPT-OSS-20B von 1.6% auf 80.2%; siehe oberes Panel in Anhang A.2) ohne Degradation bei harmlosen Aufgaben, und bei fünf multimodalen MoE-VLMs von 20.8% auf 60.9%. Darüber hinaus lassen sich die Indizes der gefundenen Sicherheitsneuronen in einem einzigen Schritt zwischen verwandten feingetunten Varianten derselben Basisfamilie übertragen, mit einem Anstieg der ASR auf bis zu 91.2%.

Eine alternative Klasse von Eingriffen steuert ausschließlich den Router, ohne die Gewichte der Experten zu verändern. Das Framework SteerMoE (Fayyaz et al., Adobe Research, 2025) bewertet die Kopplung jedes Experten an ein Zielverhalten anhand gepaarter kontrastiver Beispiele $(x^{(1)}, x^{(2)})$ über die statistische Aktivierungs-Risikodifferenz (Risk Difference) $\Delta_{\ell,i} = p_{\ell,i}^{(1)} - p_{\ell,i}^{(2)} = \frac{A_{\ell,i}^{(1)}}{N^{(1)}} - \frac{A_{\ell,i}^{(2)}}{N^{(2)}}$. Während der Inferenz werden Experten mit unerwünschtem Verhalten gezielt aus Top-$k$ ausgeschlossen, indem ihre rohen Router-Logits um einen Abstand $\varepsilon > 0$ unter das Schichtminimum verschoben werden: $s_k \leftarrow s_{\min} - \varepsilon$, während Experten mit erwünschtem Verhalten über das Maximum angehoben werden (siehe Listing C.2). In offenen Engineering-Releases und Model Cards abliterierter MoE-Modelle auf der Plattform Hugging Face (`gpt-oss-20b-abliterated`, `LFM2-24B-A2B-abliterated`, `Gemma-4-26B-A4B-it-abliterix`, `Qwable-v1-Qwen3.6-35B-A3B-abliterated`) werden die Unterdrückung von Router-Zeilen und die Orthogonalisierung von Experten zu hybriden Pipelines mit Hyperparameter-Optimierung über Optuna TPE kombiniert: Die `mlp.router`-Zeilen der Sicherheitsexperten erhalten einen negativen Logit-Bias (z. B. Unterdrückung von 25 Experten mit einem Offset von -0.41 in `LFM2-24B-A2B`), während die Matrizen `mlp.experts.down_proj` einer expertenweisen Projektionsabliteration unterzogen werden.

Die Ursache für diese hohe Verwundbarkeit von MoE-Architekturen gegenüber Router-Manipulationen deckten die Autoren des Frameworks RASA (Stony Brook University, EMNLP 2026) auf. Beim standardmäßigen Vollparameter-Safety-Finetuning (Full-FT) nutzt der Optimierer eine „Alignment-Abkürzung“ (alignment shortcut): Anstatt die Gewichte derjenigen Experten zu korrigieren, die gefährliche Inhalte generieren (Safety-Critical Experts, SCE), minimiert das Modell die Verlustfunktion, indem der Router schädliche Anfragen an diesen Experten vorbeileitet. Ein kausales Experiment zur Routing-Wiederherstellung (Routing Restoration) am Modell OLMoE bestätigte diese Hypothese: Werden in der Prefill-Phase bei drei Arten adversarieller Angriffe (`Flip`, `Deepin`, `Pers`) dem ausgerichteten Modell die ursprünglichen Routing-Entscheidungen des Basismodells aufgezwungen, bricht der Anteil sicherer Antworten von Full-FT um 0.38–0.46 ein (von 0.99–1.00 auf 0.54–0.61; siehe unteres Panel in Anhang A.2). RASA beseitigt die Routing-Umgehung durch eine Bilevel-Optimierung $\min_{\Phi} \mathbb{E}_B [\mathcal{L}_{\text{router}}(\Phi; \arg\min_{\Theta_{\text{crit}}} \mathcal{L}_{\text{SCE-FT}}(\Theta_{\text{crit}}, \Phi))]$: Zunächst werden bei fixiertem Router ausschließlich die kritischen Experten $\Theta_{\text{crit}}$ repariert, die anhand der Divergenz adversarieller Aktivierungen identifiziert wurden; anschließend wird der Router $\Phi$ bei eingefrorenen Experten auf eine sichere Ankerverteilung $\bar{p}_{\text{anchor}}^{(l)} \leftarrow \text{sg}(\bar{p}^{(l)}(B_{\text{anchor}}))$ ausgerichtet. Bei einem erzwungenen Zurücksetzen des Routings verliert das RASA-Modell lediglich einen Anteil von 0.04–0.06 an harmlosen Antworten (und behält 0.94–0.96 bei). Eine zusätzliche architektonische Schutzschicht für MoE besteht darin, Verweigerungsmechanismen in den *gemeinsam genutzten Experten* (shared experts) zu verankern, die unabhängig vom Zustand des Routers eine bedingungslose Ausführungsgarantie für jedes Token besitzen, was die ASR im Vergleich zur alleinigen Absicherung des Routers um mehr als das Fünffache senkt (auf 4.8%).

| Methode / Framework | Eingriffsobjekt | Mathematischer Operator | Gewichtsänderung | Empirischer Effekt und Einschränkungen |
| --- | --- | --- | --- | --- |
| **DiM Abliteration** (Arditi et al.) | Dichte LLMs ($W_O, W_{\text{down}}$) | Rang-1-Orthogonalisierung: $W' = W - \hat{r}\hat{r}^\top W$ | Permanent (Rang 1) | Unterdrückt Verweigerungen bei 13 Modellen bis 72B, kann ohne Projektion jedoch GSM8K um bis zu 18.8 Prozentpunkte senken |
| **LEACE** (Belrose et al.) | Lineare Repräsentationen des Netzes | Schiefer Projektor mit Whitening: $P^* = I - W^+ P_{W\Sigma_{XZ}} W$ | Permanent oder schichtweises Scrubbing | Garantiert lineare Nicht-Extrahierbarkeit des Konzepts für alle konvexen Verluste bei minimaler $L_2$-Verschiebung |
| **Projected + MPOA** | Schreibmatrizen dichter und MoE-LLMs | Projektion $r_\perp = r - (r^\top \hat{a})\hat{a}$ + Erhalt der $L_2$-Zeilennormen | Permanent (normerhaltend) | Reduziert den mittleren Verlust auf GSM8K auf -0.13...-0.28 Prozentpunkte (Werkzeuge DECCP / ErisForge) |
| **SVD / SOM / ARA** | Modelle mit mehrdimensionaler Verweigerung | Rang-$k$-Projektion (SVD/SOM) oder L-BFGS-Optimierung eines LoRA-Adapters vom Rang 50 (ARA) | Permanent (Rang $k$ oder 50) | Überwindet verteilte Verweigerungskegel, erfordert jedoch eine strikte Kontrolle der Auswahl nach KL |
| **GateBreaker** | MoE (Sparse- und Shared-Experten) | Gate-Profiling $U_{l,j}$ + Nullsetzen von Neuronen mit z-Score $>2$ | Maskierung von <2.9% der Neuronen | Erhöht die mittlere ASR über 8 MoE-LLMs von 7.4% auf 64.9% (bis zu 80.2% bei GPT-OSS-20B); Transfer bis zu 91.2% |
| **SteerMoE** | Logits des MoE-Routers | Risikodifferenz $\Delta_{\ell,i}$ + Logit-Verschiebung $s_k \leftarrow s_{\min} - \varepsilon$ | Keine (nur während der Inferenz) | Reversible Modulation des MoE-Verhaltens in der Generierungsphase ohne Veränderung der Expertenmatrizen |
| **RASA** (Schutz vor Umgehung) | MoE ($\Theta_{\text{crit}}$ und Router $\Phi$) | Bilevel-Reparatur der SCE + Anker-Konsistenz des Routers | Gerichtetes Update von SCE und Router | Beseitigt den Routing-Shortcut: hält 0.94–0.96 Sicherheit beim Zurücksetzen des Routings aufrecht |
## Kapitel 3. Gesteuertes maschinelles Verlernen: Gradientenoptimierung, Repräsentationsumlenkung und geometrischer Schutz von MoE-Modellen

### 3.1. Von der linearen Divergenz des Gradientenaufstiegs zur adaptiven Dämpfung in NPO und SimNPO

Gesteuertes maschinelles Verlernen (Machine Unlearning; im Deutschen mitunter auch als „maschinelles Entlernen“ bezeichnet) zielt darauf ab, den parametrischen Einfluss einer unerwünschten Teilmenge der Trainingsdaten $\mathcal{D}_f$ (personenbezogene Daten, urheberrechtlich geschützte Texte oder gefährliches Dual-Use-Wissen) gezielt zu beseitigen und gleichzeitig die sprachliche sowie fachliche Kompetenz des Modells auf der beizubehaltenden Verteilung $\mathcal{D}_r$ zu bewahren. Da das exakte Referenzverfahren – ein vollständiges Neutraining des Netzes von Grund auf ausschließlich auf $\mathcal{D}_r$ – für moderne große Sprachmodelle (LLMs) rechnerisch unerschwinglich ist, realisieren praktische Verfahren ein approximatives Post-hoc-Verlernen im Parameterraum.

Der Basisalgorithmus des Gradientenaufstiegs (Gradient Ascent, GA) maximiert den Next-Token-Prediction-Verlust auf $\mathcal{D}_f$, was der Minimierung des Funktionals $\mathcal{L}_{\text{GA}}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f}[\log \pi_\theta(y \mid x)]$ (beziehungsweise dessen Differenz zum Verlust auf $\mathcal{D}_r$ im Verfahren GradDiff) entspricht. Da $\mathcal{L}_{\text{GA}}$ nach unten unbeschränkt ist, verschwindet sein Gradient $\nabla_\theta \mathcal{L}_{\text{GA}} = \mathbb{E}_{\mathcal{D}_f}[\nabla_\theta \log \pi_\theta(y \mid x)]$ selbst bei bereits verlernten Beispielen nicht. Zhang, Lin, Bai und Mei haben theoretisch die lineare Divergenzrate der Parameter bei der Minimierung von $\mathcal{L}_{\text{GA}}$ hergeleitet, die einen raschen katastrophalen Kollaps der Generierung verursacht (auf dem TOFU-Benchmark sinkt die Modellnützlichkeit MU beim reinen GA auf 0.00).

Zur Stabilisierung der Verlernen-Trajektorie schlugen Zhang und Koautoren die Negative Preference Optimization (NPO) vor, indem sie das DPO-Funktional an ein Szenario anpassten, in dem jedes Beispiel $(x, y) \in \mathcal{D}_f$ ausschließlich als negative Antwort ohne gepaartes positives Beispiel relativ zu einem eingefrorenen Referenzmodell $\pi_{\text{ref}} = \pi_{\theta_{\text{init}}}$ mit inverser Temperatur $\beta > 0$ fungiert:

$\mathcal{L}_{\text{NPO},\beta}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right) \right] = \frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log\!\left(1 + \left(\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right)^\beta\right) \right]$Das Funktional $\mathcal{L}_{\text{NPO},\beta}$ ist für jedes endliche $\beta > 0$ nach unten beschränkt und geht für $\beta \to 0$ in $\mathcal{L}_{\text{GA}}$ über. Sein Gradient stellt einen adaptiv gewichteten GA-Gradienten dar:

$\nabla_\theta \mathcal{L}_{\text{NPO},\beta}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ W_\theta(x, y) \, \nabla_\theta \log \pi_\theta(y \mid x) \right], \quad W_\theta(x, y) = \frac{2 \pi_\theta^\beta(y \mid x)}{\pi_\theta^\beta(y \mid x) + \pi_{\text{ref}}^\beta(y \mid x)}$Sobald ein Fakt erfolgreich unterdrückt wurde und $\pi_\theta(y \mid x) \ll \pi_{\text{ref}}(y \mid x)$ gilt, dämpft der adaptive Faktor $W_\theta(x, y) \ll 1$ den Gradientenbeitrag dieses Beispiels, verlangsamt die Divergenz im Vergleich zu GA exponentiell und ermöglicht ein effektives Verlernen von bis zu 50–90% der TOFU-Daten (während frühere Verfahren bereits bei 10% kollabierten).

Eine weiterführende Analyse von Fan und Koautoren (NeurIPS 2025) deckte bei NPO das Problem des „Referenzmodell-Bias“ (Reference Model Bias) auf. Aufgrund der Multiplikativität der Token-Wahrscheinlichkeiten ist das Verhältnis $\pi_\theta(y \mid x)/\pi_{\text{ref}}(y \mid x)$ empfindlich gegenüber der Sequenzlänge $|y|$: NPO weist langen Antworten ein überproportional hohes Gewicht zu und verlernt kurze, stark auswendig gelernte Fakten unzureichend (auf der kurzen Hälfte der Stichprobe TOFU Forget05 beträgt die Verlernqualität FQ bei NPO 0.47 gegenüber 0.81 auf der langen Hälfte) und erfordert zudem das Vorhalten des eingefrorenen Modells $\pi_{\text{ref}}$ im Speicher. Der Algorithmus SimNPO (Simple Negative Preference Optimization) eliminiert $\pi_{\text{ref}}$ und ersetzt den Logarithmus des Likelihood-Verhältnisses durch die auf die Antwortlänge $|y|$ normierte Log-Likelihood des Modells (mit Schwellenwertverschiebung $\gamma$; siehe Listing C.3):

$\mathcal{L}_{\text{SimNPO}}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\frac{\beta}{|y|} \log \pi_\theta(y \mid x) - \gamma\right) \right]$Auf LLaMA-2-7B-Chat steigert SimNPO den FQ-Wert bei kurzen Antworten auf 0.91 (und auf 0.99 auf dem gesamten Split TOFU Forget05 bei einer Nützlichkeit MU von 0.58) und beseitigt die für NPO typischen Artefakte von Wortschleifen. Unabhängige Studien in Russland, Brasilien und Spanien bestätigten und erweiterten diese Erkenntnisse: A. D. Tschursin (Uralische Föderale Universität, 2025) stellte bei der Evaluation des Entlernens von LLaMA-2-7B-Chat auf in das KnowEdit-Format konvertierten MUSE-Daten fest, dass zwar ROME für das punktuelle Entfernen eines einzelnen Fakts und MEMIT für das Batch-Überschreiben vorzuziehen sind, SimNPO jedoch die beste Gesamtbalance zwischen dem vollständigen Löschen des Zielwissens (C1–C2 = 0%) und dem Erhalt der Generierungsfähigkeit (C4 ≈ 48%) bietet. In Brasilien zeigten Pasquali, Barros und Kupssinskü (PUCRS, Porto Alegre, 2025), dass die Kombination von SimNPO mit Low-Rank-Adaptation LoRA (Ränge 32, 64, 128) und Early Stopping entlang der Pareto-Front (in der 5. Epoche) die Unterdrückung des wörtlichen Gedächtnisses und von Datenschutzlecks (`VerbMem` → 0, `PrivLeak` → 0) deutlich sauberer vom Verlust des beizubehaltenden Wissens (`KnowMemR`) entkoppelt als eine Vollparameter-Aktualisierung. In Spanien untersuchte Segarra Banegas (Polytechnische Universität Kataloniens – UPC, 2025/2026) das aspektbezogene Verlernen in Systemen der neuronalen Textzusammenfassung mittels differenzieller Metriken für das Durchsickern von Token-Verteilungen (Differential Score und Differential Rank) und zeigte dabei eine hohe Stabilität der semantischen Ähnlichkeit (BERTScore) beim Entfernen von Zielaspekten.

### 3.2. Eingriffe auf Ebene der Repräsentationen, der Krümmung zweiter Ordnung und der Embedding-Geometrie: RMU, SRMU, Nullify, Fisher-Verfahren und reversible Dämpfung

Repräsentationsbasiertes Verlernen wirkt nicht auf die Ausgabe-Logits des Vokabulars, sondern direkt auf die Zwischenaktivierungen einer lokalisierten MLP-Schicht (oder eines Fensters von Schichten). Das Verfahren Representation Misdirection for Unlearning (RMU, Li und Koautoren, 2024) trainiert eine Ziel-MLP-Schicht darauf, die Aktivierungen zu verlernender Texte entlang eines zufällig gewählten Einheitsvektors $u$ mit der Amplitude $c = 7.5$ zu verschieben ($M_{\text{updated}}(t) = M_{\text{frozen}}(t) + c \cdot u$), während die Aktivierungen unbedenklicher Texte mit dem Gewicht $\alpha = 1200$ nahe an der eingefrorenen Referenz gehalten werden. Da der Zufallsvektor $u$ jedoch alle Koordinaten des verborgenen Zustands ohne Merkmalsselektion gleichermaßen stört, verlieren RMU und Adaptive RMU im Regime *hoher Verschränkung* (high-entanglement regime) an Wirksamkeit, wenn zu verlernende und beizubehaltende Daten derselben Fachdomäne angehören: Auf dem Modell Zephyr-7B sinkt die mittlere Genauigkeit bei gefährlichen Fragen aus Biologie und Cybersicherheit auf WMDP bei RMU lediglich von 54.7% auf 44.8%, während MMLU von 58.5% auf 51.9% fällt.

Das Framework Selective Representation Misdirection for Unlearning (SRMU, Dezember 2025) behebt diese strukturelle Einschränkung durch Konstruktion einer dynamischen, logarithmisch skalierten Merkmalswichtigkeitskarte $I_{\text{norm}}(x_f)$, die jene Dimensionen hervorhebt, in denen Verlern-Aktivierungen gegenüber Beibehaltungssignalen dominieren, sowie durch Ersetzen des Zufallsvektors durch einen diskreten Richtungsvektor $V \in \{-1, +1\}^d$ (siehe Listing C.3):

$\mathcal{L}_{\text{SRMU}} = \mathbb{E}_{x_f \sim \mathcal{D}_{\text{forget}}} \left\| M_{\text{updated}}(x_f) - c_{\text{map}} (V \odot I_{\text{norm}}(x_f)) \right\|_2^2 + \alpha \, \mathbb{E}_{x_r \sim \mathcal{D}_{\text{retain}}} \left\| M_{\text{updated}}(x_r) - M_{\text{frozen}}(x_r) \right\|_2^2$Im Regime geringer Verschränkung (Beibehaltung auf WikiText) senkt SRMU die mittlere Genauigkeit von Zephyr-7B auf WMDP von 54.7% auf 27.2% bei einem MMLU-Wert von 57.1% und erreicht im Regime hoher Eindomänen-Verschränkung 37.7% auf WMDP (wobei WMDP-Bio auf 38.26% gegenüber 48.5% bei RMU sinkt) bei einem MMLU-Wert von 52.5% (siehe oberes Panel in Anhang A.3). Eine vollständig trainingsfreie Weiterentwicklung dieser Idee wurde auf der EMNLP 2026 mit dem Verfahren Nullify vorgestellt, das die Gewichte des Netzes überhaupt nicht verändert, sondern während der Prompt-Kodierungsphase einen analytisch berechneten linearen Operator $M^{(\ell)} = \tilde{\Delta}^{(\ell)} \hat{P}^{(\ell)}$ auf den Ankerzustand des letzten Anfrage-Tokens $h_\star^{(\ell)} := h_T^{(\ell)}$ anwendet: $h_t^{(\ell)} \leftarrow h_t^{(\ell)} + \alpha M^{(\ell)} h_\star^{(\ell)}$. Der rechte Nullraumprojektor $\hat{P}^{(\ell)}$ annulliert die Korrektur bei beizubehaltenden Anfragen ($M^{(\ell)} h_\star^{(\ell)} \approx 0$), während der linke Faktor $\tilde{\Delta}^{(\ell)}$ zu verlernende Anfragen in Richtung einer Antwortverweigerung verschiebt; auf dem anspruchsvollen TOFU-Split `forget10` steigert Nullify die Verlernqualität FQ auf 0.58 (gegenüber 0.45 bei SimNPO), ohne auch nur den geringsten Verlust an Nützlichkeit gegenüber der Neutrainings-Referenz zu erleiden (MU = 0.62).

Für Aufgaben, die eine Berücksichtigung der Krümmung zweiter Ordnung oder einen Betrieb ohne Zugriff auf die beizubehaltende Datenmenge $\mathcal{D}_r$ erfordern, wurden Verfahren auf Basis der Fisher-Information und von Einflussfunktionen entwickelt. Die Algorithmen Fisher Removal und Fisher Forgetting approximieren die inverse Hesse-Matrix auf $\mathcal{D}_r$ durch eine blockdiagonale empirische Fisher-Matrix $\hat{H}_\theta^{-1}$, indem sie einen Quasi-Newton-Schritt $S_1(\theta, D) = \theta + \gamma \hat{H}_\theta^{-1} \Delta$ sowie eine Injektion von kalibriertem Gauß-Rauschen ausführen. Das Verfahren IMU (Influence-aware Machine Unlearning, 2025) schätzt den parametrischen Einfluss einzelner Beispiele über eine Approximation auf Ebene des Ausgabeklassifikators ohne Invertierung der vollständigen Hesse-Matrix und konzentriert die Verlernstärke dynamisch auf hochinformative Punkte, wodurch die Modellnützlichkeit im Durchschnitt um 30% gegenüber gleichmäßigem GA gesteigert wird – ganz ohne Verwendung beizubehaltender Daten.

In angewandten Architekturen für die Embedding-Suche und die betriebliche Zugriffskontrolle hat das Konzept des Verlernens spezialisierte geometrische Formen angenommen. In einer russischsprachigen Arbeit von M. D. Sacharow (AO „NPK ‚Kryptonit‘“) wurde zum Entfernen biometrischer Identitäten aus tiefen Suchmodellen das Funktional `Dispersion Loss` (`HardDisp`) vorgeschlagen, das die Kosinus-Ähnlichkeit zwischen unterschiedlich perspektivierten Embeddings derselben zu löschenden Klasse auf der Hypersphäre minimiert und die Cluster-Kompaktheit bis zur Unmöglichkeit einer Wiedererkennung zerstört, während die Suchmetriken (mAP und Rank-1) für die übrigen Klassen erhalten bleiben. Chinesische Forscher wiederum – Yue Ziyan, Xu Shengwei, Wang Zhiqiang und Du Haohua (《通信学报》, April 2026) – entwickelten im System Model-Guard einen Mechanismus zur feingranularen reversiblen Zugriffskontrolle auf Modellfähigkeiten auf Basis des Algorithmus Selective Synaptic Dampening (SSD): Durch die Identifikation „aufgabenspezifischer Neuronen“ (特异性神经元) dämpft das Verfahren deren Parameter im öffentlichen Checkpoint, erzeugt jedoch einen kompakten „Autorisierungsfaktor“ (授权因子), der es einem vertrauenswürdigen Nutzer ermöglicht, die deaktivierte Kompetenz auf dem Endgerät wiederherzustellen.

### 3.3. Besonderheiten des Verlernens in MoE-Modellen: Expert-Forcing-Angriff, UOE-Verankerung und geometrische Router-Beschränkungen (GRIP)

Die direkte Übertragung standardmäßiger Verlernalgorithmen auf Mixture-of-Experts-Modelle führt zu einer degenerierten Routing-Umgehung, ähnlich dem Alignment-Shortcut bei der Sicherheitsausrichtung. Anstatt Informationen aus den Gewichten der Experten zu löschen, modifiziert die Gradientenoptimierung den Router und leitet Anfragen aus $\mathcal{D}_f$ an fachfremde Experten um. Infolgedessen bricht die Routing-Stabilität (Routing Stability, RS) auf 0.21–0.45 ein, die Genauigkeit bei beizubehaltenden Aufgaben degradiert, und unter White-Box-Bedingungen führt ein Angreifer einen *Expert-Forcing-Angriff* (Expert Forcing attack) aus, indem er die „schlafenden“ Experten unter Umgehung des Routers direkt adressiert und das erhaltene private oder gefährliche Wissen extrahiert. Dabei erweist sich ein einfaches Einfrieren der Router-Gewichte ($\Delta \mathbf{W}_\ell = 0$) als unwirksam: Die Veränderung der Repräsentationen in den frühen Schichten verschiebt dennoch die Eingaben der Router in den tieferen Schichten (auf WMDP-Cyber beträgt RS lediglich 0.57 bei einem Abfall der Beibehaltungsgenauigkeit RA auf 0.32).

Im Verfahren Unlearning One Expert (UOE) wird in jeder Schicht anhand des mittleren Gate-Gewichts $s_i^{(l)} = \frac{1}{Z} \sum_{j=1}^Z \frac{1}{L_j} \sum_{t=1}^{L_j} g_{i,t}^{(l)}$ ein einziger Zielexperte ausgewählt, es werden ausschließlich dessen Gewichte aktualisiert (0.06% der Parameter des gesamten MoE-Netzes), und der Router wird durch einen Ankerverlust $\mathcal{L}_{\text{anchor}}^{(l)} = \|\mathbf{g}^{(l)} - \mathbf{a}^{(l)}\|_2^2$ fixiert, was auf Qwen1.5-MoE-A2.7B-Chat und DeepSeek-V2-Lite die erhaltene Modellnützlichkeit auf 35% steigert.

Eine allgemeinere, algorithmusunabhängige Lösung wurde von Zhu, Wei, Gu und Li (COLM 2026) im Framework Geometric Routing Invariance Preservation (GRIP) vorgeschlagen. Für jeden Experten $j$ in Schicht $\ell$ wird die Aktualisierung der Router-Zeile $u_{j,\ell} \in \mathbb{R}^d$ auf die zulässige Menge $K_{j,\ell}$ bezüglich der beizubehaltenden Repräsentationen $x_{r,\ell}^{(i)}$ beschränkt:

$K_{j,\ell} = \left\{ u \in \mathbb{R}^d \;:\; \langle u, x_{r,\ell}^{(i)} \rangle = 0 \;\;\forall i \in I_{j,\ell}, \quad \langle u, x_{r,\ell}^{(i)} \rangle \le T_{i,j,\ell} - \epsilon \;\;\forall i \notin I_{j,\ell} \right\}$wobei $I_{j,\ell}$ die Indizes der beizubehaltenden Tokens bezeichnet, die vor dem Verlernen den Experten $j$ gewählt haben, und $T_{i,j,\ell} = \min_{k \in S_\ell^{\text{pre}}(x_{r,\ell}^{(i)})}[s_k - s_j]$ die minimale Logit-Lücke zur aktiven Top-$K$-Menge darstellt. Indem die Gradienten jeder Router-Zeile in den Nullraum der expertenspezifischen Kovarianzmatrix $C_{j,\ell} = X_{j,\ell}^{\text{eq}} X_{j,\ell}^{\text{eq}\top}$ projiziert werden (bei einer Eigenwertschwelle von $c_{\text{null}} = 10^{-2}$; siehe Listing C.3) oder eine einmalige analytische Post-Training-Korrektur des Routers durchgeführt wird, lenkt GRIP den Optimierungsdruck in das Innere der Expertenmatrizen. In Experimenten mit Qwen1.5-MoE-A2.7B-Chat und Qwen3-30B-A3B auf den Benchmarks WMDP und MUSE stellt das Verfahren GRIP die Routing-Stabilität auf 0.94–0.99 wieder her, verbessert die Beibehaltungsgenauigkeit um bis zu 89% (von 0.35 auf 0.65–0.66 auf WMDP-Cyber) und senkt die Wissenswiederherstellung bei einem White-Box-Expert-Forcing-Angriff von 11% auf 3% (siehe unteres Panel in Anhang A.3).

### 3.4. Adversarielle Reversibilität des Verlernens: Relearning-Angriffe, SAM-Glättung und Projektion in Nebenkomponenten (MCU)

Red-Teaming-Überprüfungen zur Robustheit des Verlernens (Lynch und Koautoren; Łucki und Koautoren; Deeb und Roger) haben gezeigt, dass ein Absinken der Genauigkeit auf null in standardmäßigen Black-Box-Tests häufig eine oberflächliche Obfuskation verschleiert, bei der die Transinformation zwischen den Modellparametern und der verlernten Menge hoch bleibt. Modifizierte adversarielle GCG-Suffixe, sprachübergreifende Anfragen und insbesondere *Relearning-Angriffe* (relearning attacks – ein kurzzeitiges Nachtrainieren des Modells auf einem kleinen Bruchteil der verlernten Beispiele oder sogar auf 10 unzusammenhängenden Instruktionen) stellen auf WMDP und dem Korpus „Who's Harry Potter“ über 88% der ursprünglichen Genauigkeit wieder her.

In Studien aus den Jahren 2025–2026 wurden zwei Mechanismen dieser Fragilität lokalisiert und entsprechende Gegenmaßnahmen entwickelt. Der erste Mechanismus hängt mit der hohen Krümmung der Verlustlandschaft des Verlernens zusammen: Standardalgorithmen konvergieren in ein scharfes lokales Optimum, aus dem ein kleiner Gradientenschritt des Angreifers die Gewichte leicht herausdrängen kann. Die Einführung einer schärfebewussten Minimax-Optimierung (Sharpness-Aware Minimization, SAM, ICML 2025) unterdrückt die Norm des Produkts aus Hesse-Matrix und Störungsrichtung $\|H_f v\|_2 \to 0$ und formt eine flache Verlustmulde, die sowohl gegenüber Nachtraining als auch gegenüber Eingabe-Jailbreaks robust ist (in Arbeiten der TU Berlin und der MBZUAI aus dem Jahr 2026 wurde dieses Schema durch eine synchrone KL-Distillation eines gestörten Lehrers ergänzt, um die Plastizität des Modells bei legitimen nachfolgenden Aktualisierungen zu erhalten).

Der zweite Mechanismus ist durch die spektrale Asymmetrie verborgener Repräsentationen bedingt: LLM-Aktivierungen sind auf einige wenige dominante Hauptkomponenten konzentriert, und herkömmliche Verlernverfahren (wie RMU) nehmen Änderungen genau in diesen Richtungen hoher Varianz vor, die der Gradientenabstieg eines Angreifers mit dem geringsten Aufwand wiederherstellt. Das Verfahren Minor Component Unlearning (MCU, 2026) extrahiert die normierte mittlere Richtung $v_0 = \mu / \|\mu\|_2$ und die Top-$(K-1)$ zentrierten Hauptkomponenten $\{v_1, \dots, v_{K-1}\}$ der Repräsentationen auf $\mathcal{D}_f$ mittels randomisierter SVD in $O(N K^2)$-Zeit und projiziert die Repräsentationen vor der Berechnung des Verlernverlusts in den orthogonalen Unterraum der Nebenkomponenten:

$\mathcal{P}_\perp(h) = h - \sum_{k=0}^{K-1} \langle h, v_k \rangle \, v_k$Die Lokalisierung des Verlernparameters im Nebenunterraum geringer Varianz verlangsamt die Geschwindigkeit der Wissenswiederherstellung bei Nachtrainings-Angriffen auf den Benchmarks WMDP-Cyber, WMDP-Bio und Years um ein Vielfaches.

| Verlernverfahren | Eingriffsebene | Bedarf an $\pi_{\text{ref}}$ / $\mathcal{D}_r$ | Verhalten bei Domänenverschränkung, in MoE und unter Relearning-Angriffen |
| --- | --- | --- | --- |
| **GA / GradDiff** | Vokabular-Logits (1. Ordnung) | Kein $\pi_{\text{ref}}$ / Ja $\mathcal{D}_r$ (GradDiff) | Lineare Gradientendivergenz; reines GA zerstört das Sprachmodell (MU = 0.00 auf TOFU) |
| **NPO** | Vokabular-Logits (adaptives DPO-Gewicht) | Ja $\pi_{\text{ref}}$ / Optional $\mathcal{D}_r$ | Verlangsamt die Divergenz exponentiell (löscht bis zu 50–90% der Daten), weist jedoch einen Bias zugunsten langer Antworten auf |
| **SimNPO (+ LoRA)** | Vokabular-Logits mit Längennormierung | Kein $\pi_{\text{ref}}$ / Ja $\mathcal{D}_r$ | Gleicht kurze und lange Fakten an (FQ 0.99 auf TOFU Forget05); die Kopplung mit LoRA verringert Kollateralverlernen |
| **RMU / SRMU** | Aktivierungen der Ziel-MLP-Schicht | Ja (eingefrorene Schicht) / Ja $\mathcal{D}_r$ | RMU verliert bei hoher Verschränkung an Tiefe; SRMU löst das Problem durch die selektive Karte $V \odot I_{\text{norm}}$ (WMDP 37.7%) |
| **Nullify** | Inferenzzeit (Nullraum-Operator) | Keine Gewichtsaktualisierung / Kalibrierung der Anker | Bewahrt die volle Referenznützlichkeit (MU = 0.62 auf TOFU `forget10`, FQ = 0.58) ohne Neutraining der Gewichte |
| **Fisher Removal / IMU** | Krümmung 2. Ordnung und Einflussfunktionen | Kein $\pi_{\text{ref}}$ / IMU benötigt kein $\mathcal{D}_r$ | IMU steigert die Nützlichkeit um 30% gegenüber gleichmäßigem GA ohne Beibehaltungsstichprobe |
| **UOE / GRIP** | Strukturelle Beschränkungen für MoE | Kompatibel mit jedem Basisverfahren | Blockieren den Routing-Shortcut: GRIP hebt die Router-Stabilität auf ≥0.94 und senkt Expert Forcing auf 3% |
| **SAM / MCU** | Glättung der Hesse-Matrix / Nebenachsen | Kompatibel mit NPO und RMU | Erhöhen die Robustheit gegenüber Relearning-Angriffen durch Abflachung des Minimums und Ausweichen aus den Hauptkomponenten |
## Kapitel 4. Abschalten, Pruning und strukturelle Gewichtsreduktion: Sparsität, Expertenkonsolidierung und Niedrigrang-Tensorzerlegungen

### 4.1. One-Shot-Post-Training-Pruning: Von der Hessian-Rekonstruktion in SparseGPT zur Wanda-Metrik und ungleichmäßigen Ausreißer-Sparsität

Schwellenwertbasiertes Abschneiden von Gewichten nach ihrem Betrag (Magnitude Pruning) ist bei großen Transformern ohne kostspieliges Wiederherstellungstraining nicht anwendbar: Bei 50 % unstrukturierter Sparsität steigt die Perplexität von LLaMA-7B auf WikiText-2 von 5,68 auf 17,29, und bei 70 % explodiert sie bei LLaMA-2-7B von 5,47 auf 50 000. Ursache dafür sind emergente Ausreißer-Kanäle (Outlier Features) in den Eingangsaktivierungen $X_j$, deren Amplitude die übrigen Dimensionen um Größenordnungen übersteigt: Selbst ein betragsmäßig kleines Gewicht $W_{ij}$ bildet bei der Multiplikation mit einem großen Eingangswert $X_j$ eine wesentliche Komponente des Ausgangssignals.

Der Algorithmus SparseGPT (Frantar und Alistarh, 2023) führte die Kompression von LLMs auf unabhängige schichtweise quadratische Rekonstruktionsprobleme $\min_{M, \hat{W}} \|W X - (M \odot \hat{W}) X\|_F^2$ auf 128 Kalibrierungssequenzen aus dem C4-Korpus zurück. Indem die Maske spaltenweise von links nach rechts synchronisiert wird, bewertet SparseGPT die Empfindlichkeit jedes Parameters über die Diagonale der inversen Hesse-Matrix $H^{-1} = (X^\top X + \lambda I)^{-1}$ und kompensiert den Fehler durch das Entfernen von Gewichten mittels einer analytischen Aktualisierung der verbleibenden rechten Spalten:

$S_{ij}^{\text{SparseGPT}} = \frac{|W_{ij}|^2}{\left[(X^\top X + \lambda I)^{-1}\right]_{jj}}$ Sun, Liu, Bair und Kolter (ICLR 2024) zeigten mit der Methode Wanda (Pruning by Weights and activations), dass sich beim Nullsetzen der Dämpfung $\lambda = 0$ und einer diagonalen Approximation der Matrix $X^\top X$ das inverse Diagonalelement auf $(\|X_j\|_2^2)^{-1}$ reduziert, wodurch die Quadratwurzel des Kriteriums zweiter Ordnung zum Produkt aus dem Betrag des Gewichts und der $L_2$-Norm des entsprechenden Eingangsmerkmals über alle $N \times L$ Kalibrierungs-Tokens wird:

$S_{ij}^{\text{Wanda}} = |W_{ij}| \cdot \|X_j\|_2$ Das zweite bestimmende Element von Wanda ist die lokale Vergleichsgranularität auf Ebene jedes einzelnen Ausgangsneurons (`row, 1`): Die Gewichte werden streng innerhalb jeder Zeile $W_{i,:}$ geordnet und auf null gesetzt, was eine vollständige Degeneration einzelner Kanäle verhindert. Ohne Matrixinversion und Aktualisierung der verbleibenden Parameter berechnet Wanda die Metrik 300-mal schneller als SparseGPT und erreicht auf LLaMA-7B bei 50 % Sparsität eine Perplexität von 7,26 gegenüber 7,22 bei SparseGPT, während auf LLaMA-2-70B eine durchschnittliche Zero-Shot-Genauigkeit von 67,03 % gegenüber 67,08 % beim dichten Modell erhalten bleibt. Die Autoren stellten zudem fest, dass eine direkte Nachaktualisierung der verbleibenden Gewichte einer einzelnen linearen Schicht nach der exakten Wanda-Maske die Validierungs-Perplexität auf WikiText-2 aufgrund von Overfitting auf den kleinen Kalibrierungsdatensatz von 7,26 auf 7,32 verschlechtert; der Übergang zu einer regionalen Optimierung auf Ebene eines gesamten Decoder-Blocks in der Methode Wanda++ (ACL 2025) beseitigt dieses Overfitting jedoch (wobei LLaMA-7B in weniger als 10 Minuten auf einer einzigen H100 komprimiert wird) und lässt sich nahtlos mit einem anschließenden LoRA-Fine-Tuning kombinieren.

In der Praxis werden sowohl SparseGPT als auch Wanda im halbstrukturierten Hardware-Format **N:M (2:4)** eingesetzt (Nullsetzen von exakt 2 der kleinsten Gewichte aus jeder Vierergruppe benachbarter Zeilenelemente; siehe Listing C.4), das durch Tensor Cores der NVIDIA-Architekturen Ampere und Hopper beschleunigt wird. Auf LLaMA-7B ergibt der Übergang zum 2:4-Format eine Perplexität von 10,94 bei SparseGPT und 11,48 bei Wanda (auf LLaMA-65B liefern beide Methoden 8,28); gemäß einer Produktionsschätzung des Cloud-Anbieters Spheron (Mai – Dezember 2026) ermöglicht die Überführung des Modells Llama 3.3 70B in das 2:4-Format die Unterbringung auf einem einzigen H100-80GB-Beschleuniger statt zweier und senkt die kalkulierten Generierungskosten von ~0,903 auf ~0,339 US-Dollar pro Million Tokens bei einem geschätzten Perplexitätsanstieg von 5 % (SparseGPT) bzw. 8 % (Wanda). Beim Übergang zu extremer Sparsität (70–90 %) führt eine gleichmäßige Zuteilung der Quoten über alle Schichten hinweg zu einer drastischen Degradation, da Schichten mit hoher Ausreißer-Dichte und positiver Schiefe der Gewichte beschädigt werden. Eine ungleichmäßige Verteilung der Sparsität umgekehrt proportional zum Ausreißer-Anteil in der Methode OWL senkt die Perplexität einer zu 70 % ausgedünnten LLaMA-7B bei Wanda um 61,22 Punkte (von 85,77 auf 24,55), und die globalen Rekonstruktionsalgorithmen zweiter Ordnung des Jahres 2026 (Elsa und Etaps) halten die Perplexität von LLaMA-2-7B bei 10,99 für 70 %, 14,17 für 80 % und 20,98 für 90 % Sparsität (siehe oberes Panel von Anhang A.4).

Regionale Forschungsarbeiten haben Pruning-Methoden in Richtung umweltfreundlicher Kompression und nicht-englischer Architekturen erweitert. In Brasilien schlugen Mugnaini und Correia (Polytechnische Schule der Universität São Paulo — USP, Dezember 2026) ein strukturelles Kriterium zum Beschneiden von MHA- und MLP-Blöcken anhand der gesamten Magnitude der Projektion der Eingangsdaten auf die Gewichte vor und übertrafen damit die Baseline-Methoden bei Commonsense-Reasoning-Aufgaben um bis zu 9,52 Prozentpunkte Genauigkeit, bei einer Inferenzbeschleunigung von bis zu 1,25× ohne spezialisierte Hardware und einer Senkung des Energieverbrauchs um bis zu 20 % bei den Modellen LLaMA und Phi. Im arabischen Projekt ArabiCog passten Fatima Falah und Shahad Nassar das Modell ALLaM-7B (13,04 GB in FP16) an die lokale Ausführung an: 8-Bit-GPTQ-Quantisierung reduzierte den Modellumfang um das 1,86-Fache (auf 7,01 GB) bei 100 % Erhalt der durchschnittlichen Genauigkeit auf ArabicMMLU und metabench, 4-Bit-GPTQ um das 3,19-Fache (auf 4,09 GB) bei Bewahrung von 93 % der Genauigkeit, während die Pruning-Methoden SparseGPT und Wanda im Durchschnitt über die vier im Projekt getesteten Modelle 83,9 % bzw. 75,4 % der Genauigkeit erhielten. In Spanien ergänzten Jareño, Aragón-Jurado, de la Torre, Ruiz und Dorronsoro (Universität Cádiz und Waseda-Universität, CAEPIA 2026) die parametrische Kompression um eine evolutionäre Optimierung der Pass-Reihenfolge des LLVM-Compilers (mittels eines zellulären genetischen Algorithmus) für die Engine `llama.cpp`, wodurch der Energieverbrauch quantisierter Llama-3.2-Modelle (Q4_0 und Q8_0) auf dem Apple-Silicon-M4-Prozessor um 12,16 % gegenüber der unkompilierten Baseline (und die GPU-Leistung um etwa 10 % gegenüber dem Flag `-O3`) gesenkt wurde, ohne die Netzwerkgewichte zu verändern.

### 4.2. Abschalten, dynamisches Überspringen und Verschmelzen von Experten in MoE-Architekturen

Bei Mixture-of-Experts-Modellen stellen der Arbeitsspeicherbedarf und die Speicherbandbreite für den Gewichtstransfer die wesentliche Einschränkung beim Deployment dar: In Mixtral-8x7B belegen die acht Experten rund 96 % aller Parameter (45 Mrd. von 47 Mrd.), was die Vorhaltung des gesamten Pools im Videospeicher erfordert, obwohl pro Token lediglich zwei Experten aktiviert werden. Wie im System- und Architekturüberblick von Wang Zehao, Zhu Zhenhua, Xie Tongxin und Wang Yu (Tsinghua-Universität, 《电子与信息学报》, 2025) gezeigt wird, erzeugen Repräsentationskollaps und ungleichmäßige Auslastung während des Trainings eine hohe Redundanz zwischen den Experten. In Japan verallgemeinerten Takagi, Kojima, Taniguchi, Iwasawa und Matsuo (Universität Tokio, JSAI 2025) die diskrete MoE-Architektur theoretisch im Framework $\infty$-MoE (*Infinite Mixture of Experts*), indem sie das Routing als kontinuierliche Wahrscheinlichkeitsverteilung über ein Kontinuum von Experten formulierten, in dem der endliche Pool als diskrete Approximation fungiert, die eine Reduktion nahe beieinanderliegender Moden zulässt.

Der erste Ansatz zur Pool-Reduktion besteht im statischen Abschalten von Experten (Expert Dropping / Pruning) und dem dynamischen Überspringen (Dynamic Skipping). Lu et al. (*Not All Experts are Equal*, 2024) formulierten die Auswahl der beizubehaltenden Teilmenge $C$ aus $r < n$ Experten einer Schicht über die Minimierung des Ausgangs-Rekonstruktionsfehlers $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ auf einer Kalibrierungsstichprobe und ergänzten dies um ein dynamisches Überspringen zur Inferenzzeit: Ist das Verhältnis der Gewichte des zweiten und des ersten vom Router ausgewählten Experten $w_{e_1} / w_{e_0}$ kleiner als der Kalibrierungsmedian $\beta$, entfällt die Berechnung des zweiten Experten. Auf Mixtral-8x7B-Instruct erhält das Entfernen von 2 Experten ($r = 6$) einen LM-eval-Score von 67,45 gegenüber 69,98 des Basismodells bei einer Beschleunigung um 1,20× (mit dynamischem Überspringen 66,04 und 1,27× Beschleunigung), während das Entfernen der Hälfte der Experten ($r = 4$) einen Score von 63,88 und 1,27× Beschleunigung liefert (mit Überspringen 62,33 und 1,33×; siehe unteres Panel von Anhang A.4) und auf dem Mathematik-Benchmark GSM8K das halbstrukturierte Pruning Wanda 2:4 um 15,7 Prozentpunkte übertrifft (47,01 % gegenüber 31,31 % bei Kalibrierung auf MATH). Die verwandte Architektur *Compressed Experts* (2025) ersetzt Hilfsexperten durch kompakte Module (wodurch die Anzahl vollständiger aktiver Experten in OLMoE von 8 auf 4 sinkt), was algorithmisches Schlussfolgern (GSM8K, HumanEval) effektiv erhält, bei Aufgaben zum Abruf verstreuter Fakten (TruthfulQA) jedoch geringere Vorteile bringt. Die Methode REAP (Lasby et al., 2025) bewertet die Bedeutung jedes Experten über die gate-gewichtete Aktivierungsenergie $S_i^{\text{reap}} = \frac{1}{|X_i|} \sum_{x \in X_i} \pi(x)_i \|E_i(x)\|_2^2$ und entfernt die am wenigsten signifikanten Experten zusammen mit den entsprechenden Zeilen der Router-Matrix.

Der zweite Ansatz — das Verschmelzen (Merging) von Experten mit vorheriger Ausrichtung der Neuronenpermutationen (MC-SMoE und REAM) — ermöglicht es, das Wissen der zu entfernenden Experten zu bewahren, statt es zu verwerfen. Da die verborgenen Neuronen zweier Experten invariant gegenüber einer beliebigen Permutation der Indizes sind, zerstört eine direkte Mittelung der Matrizen deren Funktionalität. Der Algorithmus MC-SMoE (Li et al., ICLR 2024) gruppiert Experten um dominante Zentroide anhand der Kosinus-Ähnlichkeit der Router-Logit-Vektoren $\text{Sim}(E_i, E_j) = \cos(H_{i,*}, H_{j,*})$ ($H = W_r X^\top$), bestimmt die Permutationsmatrix $P$ durch Maximierung von $\langle W_{\text{in}}^{(1)}, P W_{\text{in}}^{(2)} \rangle_F + \langle W_{\text{out}}^{(1)}, W_{\text{out}}^{(2)} P^\top \rangle_F$, führt ein frequenzgewichtetes Merging durch und zerlegt die verschmolzenen Matrizen (die eine verringerte effektive Dimensionalität aufweisen) zusätzlich in eine Niedrigrang- und eine dünnbesetzte Komponente, wodurch bis zu 80 % Speichereinsparung und 20 % FLOPs-Reduktion erreicht werden. Im Jahr 2026 beseitigte die Methode REAM (Router-weighted Expert Activation Merging, Jha, Knyazev et al.) den Rückstand früherer Merging-Schemata gegenüber REAP durch vier Mechanismen: die Summe aus Ähnlichkeit der Router-Logits und gate-modulierten Expertenausgaben $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$; eine Gruppierung im „Pseudo-Pruning“-Modus (die den Großteil der starken Experten als unangetastete Singletons belässt und Nicht-Zentroid-Zeilen des Routers entfernt); eine kombinierte Gewichts-Aktivierungs-Kostenmatrix für Permutationen $C_{\langle c_i, j \rangle} = C_{\text{act}} + C_{\text{wt}}$ mit relevanzgewichteter Mittelung $W_{\text{merged}} = \frac{\sum_{i=1}^C S_i W_i}{\sum_{i=1}^C S_i}$ (siehe Listing C.4) sowie einer *sequentiellen Neuberechnung der Statistiken* von Schicht zu Schicht (ohne die der durchschnittliche generative Score von Qwen3-Coder-Next von 72,9 auf 69,0 fällt). Bei einer Reduktion der Expertenanzahl um 25 % auf den Modellen Qwen3 und GLM4.5 bewahrt das trainingsfreie REAM die Qualität auf dem Niveau der Ausgangsmodelle, und unabhängige Messungen beim Deployment von um 25 % komprimierten MoE-Modellen in der Engine vLLM verzeichnen eine Verringerung des Gewichtsspeichers um 23,7 %, eine Erweiterung der KV-Cache-Kapazität um das 2,20-Fache sowie einen Anstieg des Generierungsdurchsatzes um das 1,74-Fache.

Der dritte Ansatz kombiniert Eigenschaften des Routers mit Mixed-Bit-Quantisierung: D. R. Poimanov (MGU / Trudy ISP RAN, 2026) zeigte, dass die direkte Anwendung von GPTQ auf MoE-Modelle unter einer ungleichmäßigen Aktivierung der Experten bei homogener Kalibrierung leidet, und schlug drei Modifikationen vor — einen multidomänigen Kalibrierungsdatensatz mit erhöhter Entropie der Expertenaktivierung, die Gewichtung der Hesse-Matrix mit den Router-Koeffizienten sowie eine Experten-Sensitivitätsmetrik zur Zuweisung von 2 Bit an die am wenigsten relevanten Experten und 3 Bit an die übrigen —, wodurch Qwen3-30B-A3B und Mixtral-8x7B bei minimalem Qualitätsverlust gegenüber INT3 auf eine durchschnittliche Bitbreite von 2,8 Bit komprimiert wurden.

### 4.3. Matrix- und mehrdimensionale Tensorreduktion: ASVD, Cholesky-Bijektion in SVD-LLM sowie spektrale Hindernisse bei Tucker- und Tensor-Train-Zerlegungen

Die Niedrigrang-Faktorisierung ersetzt eine Matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ durch ein Paar dichter Matrizen niedrigeren Rangs und ermöglicht dadurch eine hardwareunabhängige Beschleunigung auf beliebigen GPUs/CPUs sowie eine gleichzeitige Kompression des laufenden KV-Caches (bis zu 50 % ohne Genauigkeitsverlust bei der Methode ASVD durch Verengung der Kanaldimensionen für Keys und Values). Allerdings stellen frühe Methoden wie FWSVD und ASVD (das die Kanäle mit einer Diagonalmatrix der mittleren Amplituden $S_0$ normiert) keine strenge Entsprechung zwischen der Größe der verworfenen Singulärwerte und dem tatsächlichen Rekonstruktionsfehler des Schichtausgangs $\|W X - W' X\|_F$ her, weshalb die Perplexität von ASVD auf WikiText-2 bei Erhöhung der Kompressionsrate von LLaMA-7B von 30 % auf 40 % um etwa das 28-Fache ansteigt und 1407 übersteigt.

Der Algorithmus **SVD-LLM** (Wang, Zheng, Wan und Zhang, ICLR 2025) löst dieses Problem durch abschneideorientiertes Daten-Whitening (Truncation-Aware Data Whitening). Über den Kalibrierungsdatenstrom wird inkrementell die Gram-Matrix $X X^\top$ akkumuliert (ohne die Aktivierungen selbst im Speicher zu halten), und unter der Bedingung ihrer positiven Definitheit wird die Cholesky-Zerlegung $S S^\top = X X^\top$ berechnet, welche die Orthonormalität der geweißten Aktivierungen $(S^{-1} X)(S^{-1} X)^\top = I$ garantiert. Durch Ausführung der SVD des Produkts $W S = U \Sigma V^\top$ und Bildung der auf Rang $m$ gekürzten Matrix als $W' = U_m \Sigma_m V_m^\top S^{-1}$ beweisen die Autoren das Theorem der direkten Verlustbijektion (Theorem 3.2 und Korollar 3.3):

$L_i = \|\sigma_i u_i v_i^\top S^{-1} X\|_F = \sigma_i \sqrt{\text{Trace}\!\left(u_i v_i^\top S^{-1} X X^\top (S^{-1})^\top v_i u_i^\top\right)} = \sigma_i, \qquad L_{\text{total}} = \|W X - W' X\|_F = \sqrt{\sum_{i=m+1}^r \sigma_i^2}$ Somit minimiert das Abschneiden der kleinsten Singulärwerte $\sigma_i$ der Matrix $W S$ analytisch den Frobenius-Kompressionsverlust der Schicht auf den Kalibrierungsdaten, und der eigentliche Prozess des Whitenings und der Trunkierung von LLaMA-7B dauert auf einem einzigen A100-Beschleuniger rund 15 Minuten gegenüber ~5,5 Stunden bei ASVD. Bei hohen Kompressionsraten (≥40 %) kompensiert SVD-LLM den akkumulierten Fehler durch eine sequentielle geschlossene Aktualisierung des linken Faktors $U'$ anhand der tatsächlichen Eingangsaktivierungen $X'$ aus bereits komprimierten vorhergehenden Schichten (siehe Listing C.4):

$U' = W X' X'^\top (S^{-1})^\top V_m \Sigma_m \left(\Sigma_m V_m^\top S^{-1} X' X'^\top (S^{-1})^\top V_m \Sigma_m\right)^{-1}, \quad W_u = U' \Sigma_m^{1/2}, \quad W_v = \Sigma_m^{1/2} V_m^\top S^{-1}$ Auf LLaMA-7B (WikiText-2) hält die vollständige Pipeline SVD-LLM* die Perplexität bei 7,73 bei 20 %, 9,27 bei 40 % und 15,00 bei 60 % Parameterkompression (gegenüber 7,94, 13,73 und 66,62 ohne Aktualisierung von $U'$ sowie gegenüber 18,94 bei LLM-Pruner und 16,39 bei SliceGPT bei 40 % Kompression; siehe mittleres Panel von Anhang A.4). Die nachfolgenden Methoden **SVD-LLM V2** (NAACL 2025) und **HiSVD** (ACL 2026) behoben numerische Ausfälle der Cholesky-Zerlegung bei singulären Matrizen $X X^\top$ und ersetzten den einheitlichen Rang durch eine heterogene Verteilung der Kompressionsraten über die Schichten, wodurch die Perplexität von LLaMA-7B auf 7,14 (20 %), 8,87 (40 %) und 14,25 (60 %) bei einer realen Durchsatzbeschleunigung in SVD-LLM V2 von bis zu 2,71× auf der A100 gesenkt wurde. In Frankreich wurde eine ähnliche Kombination aus Niedrigrang-SVD der Embedding-Matrix $E \approx E_1 E_2$, Merkmalsdistillation und gewichteter paarweiser Verschmelzung von Decoder-Schichten (*fusion de couches*) $\theta^{(i \oplus j)} = \frac{\alpha \theta^{(i)} + \beta \theta^{(j)}}{\alpha + \beta}$ von Sy, Cerisara und Illina (Labor LORIA / CNRS, Nancy, 2026) zur Kompression des Whisper-Transformers für die ressourcenarme Sprache Bambara (32 Stunden Audio-Text-Daten mit häufigem Code-Switching) entwickelt: Das Modell wurde um 48 % kompakter und auf einem MacBook Air M1 um das 2,15-Fache schneller, bei Erhalt von mindestens 90 % der ursprünglichen Qualität.

Als Verallgemeinerung der Matrix-SVD auf mehrdimensionale Strukturen der Multi-Head-Attention (MHA) und von MoE-Expertenpools dienen Tensorzerlegungen — das **Tucker-Format** $\mathcal{X} \approx \mathcal{G} \times_1 U^{(1)} \times_2 \dots \times_N U^{(N)}$ und **Tensor Train (TT)** $\mathcal{X}_{i_1,\dots,i_N} \approx \sum_{r_1,\dots,r_{N-1}} G^{(1)}_{1,i_1,r_1} \dots G^{(N)}_{r_{N-1},i_N,1}$, die sich unter anderem auf grundlegende Arbeiten der russischen mathematischen Schule (INM RAN, Skoltech, MIPT, ISP RAN, Innopolis) stützen. Die Methoden TRAWL und TensorLLM (IJCNN 2025) zeigten, dass die Darstellung der Aufmerksamkeitskopf-Gewichte einer Schicht als 4D-Tensor und dessen Projektion auf einen gemeinsamen Tucker-Unterraum $\mathcal{W}_{\text{all}} = \mathcal{G}_{\text{all}} \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)} \times_4 I$ wie eine strukturelle Rauschunterdrückung wirken, die MHA komprimieren und die Schlussfolgerungsgenauigkeit auf einer Reihe von Benchmarks ohne Nachtraining steigern kann (und bei der Kompression des 4D-Tensors des KV-Caches selbst liefert die Tucker-Zerlegung auf Mistral und LLaMA stabil den geringsten Rekonstruktionsfehler im Vergleich zu CP, t-SVD und TT).

Gleichzeitig deckte eine systematische Untersuchung von Zagitov, Myasnikov, Krutikov, Aletov, Molodtsov, Bashirov, Tsedenov und Beznosikov (BRAIn Lab / Innopolis, EMNLP 2026) fundamentale theoretische Hindernisse für die direkte trainingsfreie Anwendung Frobenius-basierter Tensorzerlegungen (HOSVD, TT-SVD, Tucker, TD-MoE) auf die Gewichte dichter und MoE-LLMs auf. Die Optimierung der Frobenius-Norm ist nicht mit dem Erhalt der Operatornorm einer Schicht abgestimmt und verzerrt bei den schwerschwänzigen Spektren von Transformern die individuellen Unterräume der Köpfe und Experten, was eine mit der Tiefe akkumulierende Drift der Geometrie des Residual-Streams hervorruft und einzelne extrem wichtige Skalare zerstört — die *Super-Weights* (Super-Weights in den frühen Schichten `mlp.down_proj`). Auf LLaMA-2-7B verschlechtert die direkte Kompression von sechs mittleren Schichten (16–21) mittels der Kombination Tucker+TT die C4-Perplexität auf 12,45 (vergleichbar mit dem groben Entfernen ganzer Blöcke), und erst das Hinzufügen einer Wiederherstellungsphase mit LoRA vom Rang 16 bringt sie wieder auf 8,81 zurück.

| Kategorie und Methode | Granularität der Reduktion | Bedarf an Nachtraining | Zentrale Qualitäts- und Beschleunigungskennzahlen |
| --- | --- | --- | --- |
| **SparseGPT** | Unstrukturiert oder 2:4 (mit Kompensation über $H^{-1}$) | Nein (128 C4-Segmente) | LLaMA-7B WikiText-2 PPL: 7,22 (50 %), 10,94 (2:4); laut Cloud-Schätzung von Spheron komprimiert 2:4 Llama 3.3 70B auf 1×H100 |
| **Wanda / Wanda++** | Zeilenweise `row, 1` unstrukturiert oder 2:4 | Nein (1 Vorwärtsdurchlauf; in Wanda++ blockweise RO) | Metrik 300× schneller als SparseGPT; LLaMA-7B PPL 7,26 (50 %), LLaMA-2-70B Zero-Shot 67,03 % (gegenüber 67,08 % dicht) |
| **OWL / Etaps** | Ungleichmäßige und extreme Sparsität (70–90 %) | Nein (Ausreißer-Kalibrierung / 2. Ordnung) | OWL senkt die Wanda-PPL auf LLaMA-7B (70 %) von 85,77 auf 24,55; Etaps liefert auf LLaMA-2-7B eine PPL von 10,99 (70 %) und 20,98 (90 %) |
| **Lu et al. Expert Drop + Skip** | Abschalten von $n-r$ MoE-Experten + dynamisches Überspringen nach Schwellenwert $\beta$ | Nein (Rekonstruktion bei Kalibrierung) | Mixtral-8x7B-Instruct: Entfernen von 2 Experten + Skip ergibt 1,27× Beschleunigung (LM-eval 66,04); Entfernen von 4 Experten — 1,33× |
| **MC-SMoE / REAM** | Ausrichtung der Neuronenpermutationen + gewichtetes Experten-Merging | Nein (sequentielle Neuberechnung in REAM) | REAM (-25 % Experten Qwen3/GLM4.5) erhält Originalgenauigkeit; 25 %-Merging in vLLM erweitert den KV-Cache um das 2,20-Fache |
| **SVD-LLM / V2 / HiSVD** | Zweimatrizen-Niedrigrang-Ersetzung mit Cholesky-Whitening | Nein (geschlossene Aktualisierung von $U'$; optional LoRA) | LLaMA-7B WikiText-2 PPL bei 20 % / 40 % / 60 % Kompression: 7,73 / 9,27 / 15,00 (SVD-LLM*) und 7,14 / 8,87 / 14,25 (HiSVD-4) |
| **Tucker / TT (TensorLLM, TD-MoE)** | Mehrdimensionale Faktorisierung von 4D-MHA und 3D-Stacks von MoE-Experten | Erfordert LoRA-Reparatur bei Kompression einer Schichtgruppe | Effektiv für den 4D-KV-Cache und lokale MHA-Rauschunterdrückung, verursachen jedoch ohne Schutz der Super-Weights und LoRA eine spektrale Drift |
## Kapitel 5. Cross-Operator-Interferenz: Wechselwirkung von Editing, Abliteration, Unlearning, Pruning und Quantisierung

### 5.1. Trennung von Sicherheits- und Nützlichkeitsunterräumen bei Pruning und Niedrigrang-Modifikation (SNIP und ActSVD)

In industriellen Szenarien werden Editing, Safety-Alignment, Unlearning und Kompression sequenziell auf denselben Gewichtsraum angewendet, wodurch sie in starke gegenseitige Interferenz treten. Die strukturelle Geometrie der Schnittmenge von Sicherheit und allgemeiner Nützlichkeit bei Pruning und Niedrigrang-Reduktion untersuchten Wei, Huang, Qi, Mittal, Wang und Henderson (Princeton University, 2024).

Auf der Ebene einzelner Verbindungen bewerten die Autoren die Parameterwichtigkeit mittels des Taylor-Kriteriums erster Ordnung SNIP $I(W) = \mathbb{E}_{x \sim D} |W \odot \nabla_W L(x)|$ getrennt auf dem Sicherheits-Kalibrierungsdatensatz $D_s$ und dem Nützlichkeitsdatensatz $D_u$, wobei isolierte Sicherheitsneuronen durch die mengentheoretische Differenz der oberen Quantile $S(p, q) = S_s(q) \setminus S_u(p)$ extrahiert werden. Auf der Ebene linearer Unterräume wird die aktivierungsgewichtete Zerlegung **ActSVD** eingeführt, welche die Ausgabematrix $W X_{\text{in}} \approx U S V^\top$ durch den Projektor $\Pi = U U^\top$ auf die führenden linken Singulärvektoren approximiert. Bezeichnet man mit $\Pi_u$ den Projektor der Hauptränge der Nützlichkeit (vom Rang $R - r_u$) und mit $\Pi_s$ den Projektor der Hauptränge der Sicherheit (vom Rang $R - r_s$), erhält man die isolierte Niedrigrang-Sicherheitskomponente durch orthogonale Projektion:

$\Delta W(r_u, r_s) = \left(I - \Pi_u\right) \Pi_s W, \qquad \text{rank}\!\left(\Delta W(r_u, r_s)\right) \le \min(r_u, R - r_s)$

Die Analyse der Modelle Llama-2-7B-Chat und Llama-2-13B-Chat zeigte eine extreme Sparsität des Schutzschaltkreises: Isolierte kritische Sicherheitsneuronen machen lediglich etwa **3% der Gewichte** aus und kritische Sicherheitsränge etwa **2.5% des Gesamtrangs** der Matrizen (weniger als 100 von 4096 Rängen, vorwiegend konzentriert in den MLP-Schichten). Das Entfernen dieser 3% Neuronen oder das Subtrahieren der Niedrigrang-Korrektur $\hat{W} = W - \Delta W(r_u, r_s)$ lässt die Erfolgsrate schädlicher Angriffe (ASR) von 0% auf über 90% ansteigen, während die allgemeine Modellnützlichkeit erhalten bleibt. Gleichzeitig wurde eine nichttriviale inverse Eigenschaft festgestellt: *Das Pruning von Neuronen und Rängen mit der geringsten Sicherheitsrelevanz* erhöht die Robustheit des Modells gegenüber adversariellem Decoding durch Beseitigung konkurrierender interner Pfade, wohingegen das bloße Einfrieren der identifizierten 3% kritischen Sicherheitsgewichte nicht vor kostengünstigen Fine-Tuning-Angriffen schützt, da der Optimierer Umgehungstrajektorien über die verbleibenden 97% der Parameter aufbaut. Darüber hinaus zeigen Studien zur fairen Kompression (Algorithmus Debias-SparseGPT, EMNLP 2026), dass standardmäßiges perplexitätsbasiertes Pruning demografische Verzerrungen der Generierung verstärken kann, wenn der Kompensationsschritt zweiter Ordnung in SparseGPT die differenzielle Aktivierungsdivergenz zwischen demografischen Gruppen nicht berücksichtigt.

### 5.2. Katastrophales Versagen des Unlearning bei 4-Bit-Quantisierung und Seitenkanallecks durch Pruning-Masken

Eine kritische Verletzung der Operatorkomposition wurde von Zhang et al. (ICLR 2025 — *Catastrophic Failure of LLM Unlearning via Quantization*) entdeckt und in Arbeiten aus dem Jahr 2026 detailliert über die Krümmung der Hesse-Matrix analysiert. Wenn ein Modell ein approximatives Unlearning mit Nützlichkeitserhaltungs-Nebenbedingung (GA+GDR/KLR, NPO+GDR/KLR) in voller Präzision (FP16/BF16) durchläuft und anschließend einer standardmäßigen 4-Bit-Post-Training-Quantisierung (GPTQ, AWQ oder RTN) unterzogen wird, kommt es zu einer massiven spontanen Wiederherstellung der „gelöschten“ Daten: Im Durchschnitt springt der Anteil des beibehaltenen vergessenen Wissens von **21% in voller Präzision auf 83% nach der 4-Bit-Quantisierung** (auf dem Benchmark MUSE-News von ~13% auf ~54%, und das wortwörtliche Gedächtnis `VerbMem` auf MUSE-Books beim Verfahren GAKLR von 13.0% auf 75.6% sowie bei NPOKLR von 12.4% auf 70.9%; siehe das mittlere Panel von Anhang A.3), während eine 8-Bit-Quantisierung die Unlearning-Kennzahlen nahe der vollen Präzision bewahrt.

Dieser Effekt entsteht durch das Zusammenwirken der diskreten Geometrie des Quantisierungsgitters und der hohen Krümmung der Verlustlandschaft (siehe Diagramm in Anhang B.2). Eine symmetrische $N$-Bit-Quantisierung bildet einen Gewichtsblock $w$ auf ein gleichmäßiges Gitter $Q(w) = \Delta \cdot \text{Round}(w / \Delta)$ mit der Schrittweite $\Delta = \frac{\|w\|_\infty}{2^{N-1} - 1}$ ab und führt dadurch eine deterministische Störung $\Delta W = W_Q - W$ ein. Bei einer typischen Amplitude einer Gewichtsgruppe von $\|w\|_\infty = 0.06$ beträgt beispielsweise die Schrittweite des 4-Bit-Gitters ($2^3 - 1 = 7$) $\Delta_{4\text{-bit}} \approx 8.57 \times 10^{-3}$ (halbe Zellenbreite $\approx 4.29 \times 10^{-3}$), während die Schrittweite des 8-Bit-Gitters ($2^7 - 1 = 127$) gleich $\Delta_{8\text{-bit}} \approx 4.72 \times 10^{-4}$ ist — um den Faktor 18.1 feiner. Da Unlearning-Verfahren zum Erhalt der Nützlichkeit kleine Lernraten verwenden, fallen die von ihnen induzierten Gewichtsverschiebungen kleiner als die halbe Breite eines 4-Bit-Quants aus und kollabieren beim Runden zurück auf dieselben Quantisierungsstufen wie die Gewichte des Ausgangsmodells vor dem Unlearning. Gleichzeitig zeigt die Taylor-Entwicklung zweiter Ordnung für den Unlearning-Verlust um die Lösung $W$:

$L_f(W_Q) \approx L_f(W) + g_f^\top \Delta W + \frac{1}{2} \Delta W^\top H_f \Delta W$

dass die Lösung aufgrund des Kompromisses mit dem Retain-Loss in einer schmalen Senke mit nicht-verschwindendem Gradienten $\|g_f\|$ und einem hohen Verhältnis der Fisher-Information des Vergessens zu der des Behaltens $\rho_i \triangleq \frac{F_{f,i}}{F_{r,i} + \varepsilon}$ zum Stillstand kommt, was das Unlearning hypersensibel gegenüber dem Rundungsfehler $\Delta W$ macht. Um dieses Versagen zu unterdrücken, wendet das Framework **SURE** eine erhöhte Lernschrittweite lokal ausschließlich auf Module mit maximaler Gradientensignifikanz an (und senkt dadurch das 4-Bit-`VerbMem` auf MUSE-Books von 75.6% auf 16.4% für GAKLR und von 70.9% auf 16.1% für NPOKLR), während das Verfahren der **Krümmungssensitivitäts-Regularisierung** das Rundungsrauschen der Zielbitbreite $\tilde{w}_{\ell,\rho} = s_{\ell,\rho} \cdot \text{round}(w_{\ell,\rho} / s_{\ell,\rho})$ direkt während des Unlearning in die Zeilen mit dem höchsten Index $\rho_i$ injiziert, das 4-Bit-`VerbMem` von GAKLR auf 6.2% drückt und robust zwischen AWQ- und GPTQ-Schemata generalisiert.

Ein zweiter Vektor für eine operatorenübergreifende Wiederherstellung wurde bei Methoden des *pruning-basierten Unlearning* entdeckt (Zhang et al., CVPR 2026 — *Roots Beneath the Cut*). Erfolgt die Löschung eines Konzepts durch exaktes Nullsetzen kritischer Gewichte, demaskieren die Koordinaten der Nullen in der Parametermatrix die Positionen der entfernten Verbindungen. Durch Beobachtung der unberührten Elemente auf der Menge $\Omega$ löst ein Angreifer ein Niedrigrang-Matrixvervollständigungsproblem mit Nuklearnorm-Regularisierung (mittels IST-SVD):

$\min_M \frac{1}{2} \left\| P_\Omega(X) - P_\Omega(M) \right\|_F^2 + \lambda \|M\|_*$

Die Beibehaltung der Vorzeichen der rekonstruierten Elemente mit der größten Amplitude (Top-K Sign Retention) stellt das dominante Aktivierungsmuster wieder her und lässt das gelöschte Konzept wiederaufleben. Einen zuverlässigen Schutz bietet die **Gaußsche Obfuskation** (Gaussian Obfuscation): Anstatt Nullen zu schreiben, werden die zu entfernenden Gewichte mit Stichproben aus einer zentrierten Normalverteilung $\mathcal{N}(0, \sigma_M^2)$ befüllt, die so an die Varianz der unmodifizierten Gewichte $\mathcal{N}(0, \sigma_U^2)$ angepasst ist, dass die A-posteriori-Wahrscheinlichkeit zur Erkennung einer modifizierten Zelle in einem beliebigen Intervall $[-w, w]$ nicht aus dem Hintergrund heraussticht, wodurch die Lokalisierung der Maske $\Omega$ bei vollständigem Erhalt des Unlearning-Effekts blockiert wird.

### 5.3. Vereinheitlichter Formalismus „Skalpell und Pinsel“ und Reglement für die Komposition von Post-Training-Operatoren

Eine einheitliche mathematische Formulierung für punktuelles Gewichtsediting („Pinsel“ / brush), strukturelles neuronales Pruning („Skalpell“ / scalpel) und das Entfernen ganzer Transformer-Schichten mit anschließender spärlicher Reparatur wurde von Koltsov, Ignatenko, Surkov et al. (November 2026) in Form einer spärlichen Störung $W' = \text{bf16}(\text{fp32}(W) + \text{fp32}(\Delta))$ unter Kontrolle der $L_0$-Norm $\|\Delta\|_0$ aufgestellt. Im „Pinsel“-Modus steigert die Modifikation von höchstens 0.0084% der Parameter (≤131 072 Gewichte in den Spalten von `down_proj`) den Macro-F1-Wert der Emotionsklassifikation um ein Vielfaches (von 0.100 auf 0.396–0.451 auf dem Testdatensatz), während beim symbolischen Lösen von Differentialgleichungen ein ähnlicher BLEU-Anstieg um 24–32% durch die Angleichung der LaTeX-Notation erklärt wird, was die Notwendigkeit einer Verifikation der Eingriffe anhand der semantischen Korrektheit statt oberflächlicher n-Gramme unterstreicht. Im „Skalpell“-Modus ($\Delta = -W$ auf den Zeilen $W_{\text{gate}}, W_{\text{up}}$) wurde die fundamentale Nichteindeutigkeit optimaler Pruning-Masken aufgedeckt: Zwei unabhängige Masken zur Entfernung von 12.5–15% der MLP-Neuronen mit einem Jaccard-Überlappungsindex von nur **0.00125** (lediglich 86 gemeinsame Neuronen von 250 880 — eine dünnt vorwiegend frühe Schichten aus, die andere tiefe) bewahren eine gleichermaßen hohe Korrektheit bei der Gleichungslösung (84–86% gegenüber 88% beim Basismodell), wobei eine schichtweise Kalibrierung auf eigenen Modellantworten unter Berücksichtigung des zehnfachen Anstiegs der Aktivierungsnormen über die Tiefe hinweg die globale Standardberechnung von Wanda um 26 Prozentpunkte übertrifft (70% gegenüber 44% bei einer 20%-Maske). In Kombination mit Algorithmen des gemeinsamen quantisierungsbewussten One-Shot-Pruning (QOP, das die Auswahl des spärlichen Trägers und die Kalibrierung der quantisierten Stufen in einer einheitlichen schichtweisen Optimierung vereint) gibt die Synthese der untersuchten Arbeiten eine strikte fünfstufige Abfolge für die Anwendung von Post-Training-Operatoren bei der Vorbereitung eines industriellen Modells vor:

- **Architektonische Konsolidierung und Niedrigrang-Reduktion (REAM / SVD-LLM V2 / HiSVD)**: wird als Erstes in voller Bitbreite ausgeführt, da das Zusammenführen von MoE-Experten und die Matrixfaktorisierung die Dimensionen der versteckten Repräsentationen sowie die Kovarianzstatistiken aller nachfolgenden Schichten verändern.
- **Gesteuertes Unlearning mit Krümmungsglättung und Router-Schutz (SimNPO oder SRMU + GRIP + SAM / Regularisierung des Fisher-Verhältnisses)**: wird vor der Finalisierung der Quantisierung durchgeführt; bei MoE-Modellen ist zwingend die Auferlegung expertenspezifischer Nullraum-Nebenbedingungen durch GRIP gegen Expert-Forcing-Angriffe erforderlich, und bei einem Ziel-Deployment in INT4 die Injektion von Rundungsrauschen in den sensitiven Zeilen $\rho_i$.
- **Verhaltenschirurgie des Residual-Streams (MPOA Abliteration oder zweistufige RASA-Reparatur)**: Die Extraktion von vom harmlosen Mittelwert bereinigten Ablehnungsvektoren unter Erhalt der zeilenweisen $L_2$-Normen (oder die Reparatur kritischer Sicherheitsexperten bei eingefrorenem Router) erfolgt auf der bereits stabilisierten Schichtgeometrie, ohne die Skalen vor RMSNorm zu verletzen.
- **Inkrementelles Fakten-Editing im Nullraum (AlphaEdit / MoEEdit / MoTE)**: Die Projektoren $P = \hat{U}\hat{U}^\top$ werden anhand der Schlüssel-Kovarianz der finalen Topologie berechnet, mit zwingender Überprüfung auf das Nichtvorhandensein nichtlinearer `post_feedforward_layernorm`-Schichten zwischen MLP-Ausgang und Residual-Stream.
- **Gemeinsames halbstrukturiertes 2:4-Pruning, Router-gewichtete Quantisierung und Gaußsche Obfuskation der Schutzmasken (QOP / Wanda 2:4 + MoE-GPTQ)**: schließt das Hardware-Packing der Gewichte ab; wurde Pruning zum Entfernen sensitiver Konzepte eingesetzt, werden die Nullpositionen der Maske mit kalibriertem Rauschen $\mathcal{N}(0, \sigma_M^2)$ aufgefüllt, um eine Matrixvervollständigung zu blockieren.

## Anhang A. Diagramme und vergleichende empirische Panels

### A.1. Skalierbarkeit von sequenziellem Gewichtsediting und Schwellenwerte des katastrophalen Kollapses

Das erste zusammengesetzte empirische Panel stellt die kumulative Trajektorie des Projektionsverfahrens AlphaEdit auf LLaMA-3-8B beim sequenziellen Streaming-Schreiben von bis zu 5000 kontrafaktischen Edits den Ergebnissen des simultanen Batch-Editings von 10 000 zsRE-Fakten auf GPT-J (6B) sowie den Schwellenwerten des katastrophalen Einbruchs von Verfahren der ersten Generation bei sequenzieller Einzel-Eingabe gegenüber.

Die Gegenüberstellung der drei Panels legt den strukturellen Unterschied zwischen *simultaner Batch-Lösbarkeit* und *kumulativer Streaming-Stabilität* offen. Im simultanen Batch-Modus (mittleres Panel) ist die Gram-Matrix $K_1 K_1^\top$ aller 10 000 zu editierenden Fakten gleichzeitig bekannt, sodass die Invertierung $(C_0 + K_1 K_1^\top)^{-1}$ in MEMIT die neuen Schlüssel gegenseitig orthogonalisiert und die Spezifität (26.6%) dicht am unmodifizierten GPT-J (27.0%) hält. Beim Übergang zur zeitlich sequenziellen Eingabe (unteres und oberes Panel) verschiebt jeder neue Schritt die Schichtgewichte blind relativ zu den vorherigen Zuständen. Der Nullraum-Projektor $P$ in AlphaEdit verhindert die Zerstörung des Basiswissens $K_0$ über eine Distanz von 2000 Edits; das Absinken der Kennzahlen auf ~49% bei der Marke von 5000 Edits zeigt jedoch, dass die Akkumulation der Matrix historischer Edits $K_p K_p^\top P$ im Nenner allmählich die freien Freiheitsgrade des Unterraums $\text{colsp}(\hat{U})$ erschöpft und eine periodische Destillation oder Neuberechnung der Kovarianzbasis erfordert.

### A.2. Abliteration von Sicherheitsneuronen und Routing-Umgehungen in Mixture-of-Experts-Modellen (MoE)

Das zweite empirische Panel führt quantitative Daten zur schichtweisen Maskierung von Sicherheitsneuronen mittels GateBreaker auf acht offenen MoE-Architekturen sowie die Ergebnisse des kausalen Tests zur erzwungenen Routing-Wiederherstellung (Routing Restoration) auf dem Modell OLMoE zusammen.

Die Verteilung des ASR-Zuwachses zwischen 50% und 100% der bearbeiteten Schichten im oberen Panel offenbart zwei unterschiedliche Staffeln der Sicherheitslokalisierung unter den MoE-Familien. Bei Modellen der ersten Generation des Chat-Alignment (Qwen1.5-MoE-A2.7B, DeepSeek-MoE-16B-Chat, Mixtral-8x7B-Instruct) ist der überwiegende Teil des Schutzeffekts in der ersten Hälfte des Decoders konzentriert: Bei Qwen1.5-MoE hebt die Maskierung von 2.4% der Neuronen der ersten 50% Schichten die ASR von 5.1% schlagartig auf 54.0%, während die Hinzunahme der zweiten Schichthälfte lediglich 3.8 Prozentpunkte hinzufügt. Im Gegensatz dazu tragen in den neuesten Modellen mit verstärktem mehrstufigem Post-Training (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct) die tiefen Schichten eine eigenständige kompensierende Ablehnungsbarriere, die die ASR erst bei durchgängiger Maskierung der gesamten Netztiefe verdoppelt oder verdreifacht.

### A.3. Regime des gesteuerten Unlearning: Domänenverflechtung, Wissensrückkehr bei 4-Bit-Quantisierung und Router-Nebenbedingungen von GRIP

Das dritte Panel fasst die quantitativen Profile dreier zentraler Probleme des Machine Unlearning aus den Kapiteln 3 und 5 zusammen: das selektive Löschen gefährlichen Wissens im stark verflochtenen Ein-Domänen-Regime auf Zephyr-7B, die Wiederherstellung des wortwörtlichen Buchgedächtnisses MUSE-Books bei 4-Bit-Quantisierung sowie den Vergleich geometrischer Router-Nebenbedingungen von MoE auf WMDP-Cyber.

Das untere Panel beleuchtet das subtile geometrische Gleichgewicht in der Struktur der Nebenbedingungen des MoE-Routers. Projiziert man alle Zeilen des Routers in einen einzigen „Vollständigen Nullraum“ aller beibehaltenen Token der Schicht ohne Aufteilung nach aktiven Experten, verliert der Router die erforderliche Flexibilität bei den zu vergessenden Anfragen, und die Restgenauigkeit auf den gefährlichen Daten verschlechtert sich von 0.26 auf 0.38. Die expertenspezifische Aufteilung der Kovarianz $C_{j,\ell}$ in GRIP gibt orthogonale Richtungen für jeden einzelnen Experten frei, wodurch gleichzeitig eine minimale Genauigkeit auf der Vergessensmenge (0.24) und eine hohe Bewahrung des beibehaltenen Wissens (0.65) bei einem Zeitaufwand von 1.71× des Basisdurchlaufs erreicht werden (oder nur 1.21× in der Variante der einstufigen analytischen Post-Training-Korrektur des Routers, die eine Routing-Stabilität von 0.99 liefert).

### A.4. Effizienz von extremem Pruning, Niedrigrang-SVD-Reduktion und Deaktivierung von MoE-Experten

Das vierte empirische Panel vergleicht drei Familien von Parameterkompressions-Verfahren aus Kapitel 4: den Erhalt der Zero-Shot-Genauigkeit von LLaMA-2-7B bei extremem unstrukturiertem Pruning von 70–90%, die Dynamik der WikiText-2-Perplexität bei Niedrigrang-Faktorisierung von LLaMA-7B um 20–60% sowie das Verhältnis von LM-eval-Genauigkeit zur realen Beschleunigung beim Deaktivieren und dynamischen Überspringen von Experten in Mixtral-8x7B-Instruct.

Die Daten des oberen und mittleren Panels markieren eine klare Anwendungsgrenze für One-Shot-Heuristiken ohne Neuberechnung der Gewichte. Bei moderater Kompression (20%) erzielt das Cholesky-Whitening für sich allein eine Perplexität von 7.94, die von der Variante mit schichtweiser Aktualisierung der Faktoren (7.73) kaum zu unterscheiden ist. Bei einer Parameterentfernung von 60% wächst die schichtübergreifende Fehlanpassung der Aktivierungen jedoch lawinenartig an: Die sequenzielle geschlossene Aktualisierung der Matrix $U'$ senkt die WikiText-2-Perplexität um mehr als das Vierfache (von 66.62 auf 15.00, und auf dem C4-Korpus von 471.83 auf 26.26), genau wie bei 70–80% Sparsität die Berücksichtigung der Gewichtskorrelationen zweiter Ordnung in Elsa und Etaps den Kollaps des One-Shot-Kriteriums Wanda verhindert.

## Anhang B. Architekturdiagramme der Eingriffsmechanismen in Gewichte und Routing

### B.1. Einheitliche Architektur der Chirurgie von Residual-Stream und Router im MoE-Transformer

Das erste Architekturdiagramm vereint auf der Ebene eines einzelnen Decoder-Blocks eines spärlichen MoE-Transformers (der einen unbedingten Pfad des geteilten Experten und ein gesteuertes Gate der gerouteten Experten umfasst) die räumlichen Ansatzpunkte aller vier Familien von Post-Training-Operatoren.

Die topologische Entkopplung im Schema erklärt, warum der Schutz oder die Modifikation nur eines einzigen Knotens des MoE-Blocks unvollständig bleibt. Die Manipulation allein der Gewichte des zentralen Routers lässt sowohl die internen Parameter der gerouteten Experten (die gegenüber direkter Invertierung im White-Box-Szenario verwundbar sind) als auch den linken unbedingten Pfad des geteilten Experten unberührt. Symmetrisch dazu verändert ein lokales Editing oder eine Kompression der Expertenmatrizen ohne Kontrolle der Ausgangsstörung im Addierer des Residual-Streams die Vektorverteilung am Eingang des Routers der nächsten Schicht und provoziert dadurch ein kaskadenartiges Umschalten der aktiven Experten stromabwärts im Netz.

### B.2. Geometrie der Verlustlandschaft beim Unlearning und Wissensrückkehr auf dem 4-Bit-Quantisierungsgitter

Das zweite Diagramm veranschaulicht die geometrische Natur des Konflikts zwischen approximativem Machine Unlearning und grober 4-Bit-Quantisierung, indem es das scharfe Minimum des standardmäßigen gradientenbasierten Unlearning mit dem abgeflachten Plateau bei Krümmungsglättung und lokalisierter großer Schrittweite vergleicht.

Das Schema demonstriert die einheitliche geometrische Grundlage der Robustheit des Unlearning sowohl gegenüber Post-Training-Kompression als auch gegenüber adversariellem Nachtraining (Relearning). Solange die Unlearning-Barriere einen schmalen Grat innerhalb einer einzigen 4-Bit-Quantisierungszelle darstellt, führt jede kleine Parameterstörung — sei es die deterministische Rundungsverschiebung $\Delta W = W_Q - W$ oder ein Gradientenschritt eines Angreifers anhand weniger Beispiele — das System in das Einzugsgebiet des ursprünglichen Gedächtnisses zurück. Die Kombination aus modul-lokalisiertem Herausführen der Gewichte über die Grenze der Quantisierungszelle hinaus (SURE) und der Unterdrückung der Krümmung der Hesse-Matrix entlang sensitiver Fisher-Richtungen formt ein breites Plateau, das gegenüber der Gitterdiskretisierung invariant ist.
## Anhang C. Programmlistings der Referenzalgorithmen

Die nachstehenden Programmmodule sind in Python unter Verwendung der Bibliotheken PyTorch und SciPy in exakter Übereinstimmung mit den analytischen Formeln der Kapitel 1–4 implementiert.

### Listing C.1. Gewichtseditierung im Nullraum (AlphaEdit) und Tucker-Woodbury-Tensoraktualisierung für MoE-Schichten (MoTE)

Das Modul implementiert die Konstruktion des symmetrischen idempotenten Projektors $P = \hat{U}\hat{U}^\top$ anhand der unzentrierten Kovarianzmatrix der beizubehaltenden Schlüssel $K_0 K_0^\top$, die geschlossene Streaming-Aktualisierung AlphaEdit für eine dichte MLP-Schicht sowie die tensorstrukturierte MoTE-Aktualisierung auf der Tucker-Mannigfaltigkeit mit expertenweiser Nullraumprojektion und Woodbury-Reduktion der Größe $T \times T$ für den MoE-Expertenpool.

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
    Berechnet den orthogonalen Projektor P = U_hat @ U_hat.T in den linken Nullraum
    der Matrix beizubehaltender Schlüssel K0 anhand der unzentrierten Kovarianz C0 = K0 @ K0.T.
    Dimension: cov_k0 -> (d_in, d_in). Gibt P -> (d_in, d_in) zurück.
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
    Geschlossene AlphaEdit-Gewichtsaktualisierung für sequenzielles Editieren.
    w_down:    (d_out, d_in) — aktuelle MLP-down_proj-Matrix
    k1:        (d_in, n_edits) — Schlüssel des neuen Fakten-Batches
    v1:        (d_out, n_edits) — Zielwertvektoren des neuen Batches
    proj_null: (d_in, d_in) — Projektor in den Nullraum von K0
    kp:        (d_in, n_prev) | None — akkumulierte Schlüssel vorheriger Editier-Batches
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
    Tensorstrukturierte Editierung einer Mixture-of-Experts-Schicht (MoTE)
    mit expertenweiser Nullraumprojektion und Woodbury-Reduktion T x T.
    expert_weights:         (E, d_out, d_in) — Stapel der down_proj-Matrizen aller E Experten
    gate_weights:           (T, E) — Top-K-Router-Gewichte für T zu editierende Fakten
    expert_keys:            (T, E, d_in) — Post-Gating-Schlüssel der Experten
    target_values:          (d_out, T) — Zielausgabevektoren der MoE-Schicht
    expert_null_projectors: (E, d_in, d_in) — Projektoren P_j (P_j @ K_{0,j} = 0)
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

    # 1. Extraktion der HOSVD-Faktormatrizes entlang der drei Moden des Experten-Gewichtsstapels
    w_mode_e = w_tensor.reshape(num_experts, -1)
    w_mode_out = w_tensor.permute(1, 0, 2).reshape(d_out, -1)
    w_mode_in = w_tensor.permute(2, 0, 1).reshape(d_in, -1)

    u_e = torch.linalg.svd(w_mode_e, full_matrices=False)[0][:, :r_e]
    u_out = torch.linalg.svd(w_mode_out, full_matrices=False)[0][:, :r_out]
    u_in = torch.linalg.svd(w_mode_in, full_matrices=False)[0][:, :r_in]

    # 2. Berechnung des aktuellen Residuums der Expertenmischung im Unterraum U_out
    current_out = torch.zeros((d_out, num_edits), dtype=torch.float64, device=w_tensor.device)
    for t in range(num_edits):
        for j in range(num_experts):
            if g_mat[t, j] != 0.0:
                current_out[:, t] += g_mat[t, j] * (w_tensor[j] @ keys[t, j])
    residual_r = u_out.T @ (v_targ - current_out)  # (r_out, T)

    # 3. Komprimierte nullraumprojizierte Designvektoren c_{t,j} = U_in.T @ (P_j @ k_{t,j})
    psi_cols: List[torch.Tensor] = []
    for t in range(num_edits):
        k_proj = torch.bmm(p_stack, keys[t].unsqueeze(-1)).squeeze(-1)  # (E, d_in)
        c_t = k_proj @ u_in  # (E, r_in)
        weighted_c = g_mat[t].unsqueeze(-1) * c_t  # (E, r_in)
        phi_t = u_e.T @ weighted_c  # (r_e, r_in)
        psi_cols.append(phi_t.reshape(-1))
    psi_mat = torch.stack(psi_cols, dim=1)  # (r_e * r_in, T)

    # 4. Geschlossene Woodbury-Reduktion der Größe T x T für den Tucker-Kern G
    gram_t = psi_mat.T @ psi_mat + reg_lambda * torch.eye(
        num_edits, dtype=torch.float64, device=w_tensor.device
    )
    core_flat = residual_r @ torch.linalg.solve(gram_t, psi_mat.T)
    core_g = core_flat.reshape(r_out, r_e, r_in).permute(1, 0, 2)  # (r_e, r_out, r_in)

    # 5. Rekonstruktion expertenweiser Aktualisierungen mit Rechtsmultiplikation durch P_j
    updated_experts = w_tensor.clone()
    for j in range(num_experts):
        g_slice = torch.einsum("a,aoi->oi", u_e[j], core_g)
        delta_j = (u_out @ g_slice @ u_in.T) @ p_stack[j]
        updated_experts[j] += delta_j

    return updated_experts.to(orig_dtype)
```

### Listing C.2. Hybride Abliteration von MoE-Experten und Router (RASET + MPOA + SteerMoE)

Das Modul implementiert die kontrastive Berechnung des Sicherheitssensitivitäts-Scores der Experten $S_{l,i}$ (RASET), die symmetrische Winsorisierung beim Perzentil 0.995, die Gram-Schmidt-Orthogonalisierung bezüglich der Richtung des harmlosen Mittelwerts, die zeilenweise Renormierung der Matrizen `down_proj` ausschließlich bei den ausgewählten Sicherheitsexperten (MPOA) sowie die dynamische Steuerung der Router-Logits zur Inferenzzeit (SteerMoE).

Python
```
import torch

@torch.no_grad()
def winsorize_vector(vec: torch.Tensor, percentile: float = 0.995) -> torch.Tensor:
    """Symmetrische Kappung extremer Aktivierungsausreißer (Winsorization)."""
    threshold = torch.quantile(vec.abs().to(torch.float32), percentile).to(vec.dtype)
    return torch.clamp(vec, min=-threshold, max=threshold)

@torch.no_grad()
def extract_projected_refusal_direction(
    harmful_acts: torch.Tensor,
    harmless_acts: torch.Tensor,
    winsor_q: float = 0.995,
) -> torch.Tensor:
    """
    Extrahiert den Einheitsvektor der Ablehnung r_hat, bereinigt um die Komponente
    des harmlosen Mittelwerts (Projected Abliteration).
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
    Orthogonale Abliteration der Schreibmatrix unter Erhaltung der Zeilen-L2-Normen (MPOA).
    w_out: (d_model, d_in) — Matrix W_O oder expert.down_proj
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
    Identifiziert Sicherheitsexperten anhand der kontrastiven Router-Masse (RASET)
    und wendet MPOA ausschließlich auf deren down_proj-Matrizen an.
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
    Trainingsfreie Steuerung des Routers zur Inferenzzeit (SteerMoE):
    schließt zu deaktivierende Experten durch Verschieben der Logits unter das Minimum aus Top-K aus.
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

### Listing C.3. Gesteuertes Vergessen SimNPO, selektive Repräsentationsumleitung (SRMU) und geometrischer Router-Schutz (GRIP)

Das Modul implementiert die Verlustfunktion SimNPO mit Normierung auf die Antwortlänge ohne Referenzmodell, die selektive Repräsentationsumleitung SRMU mit logarithmischer Merkmalswichtigkeitskarte sowie die Konstruktion expertenweiser Nullraumprojektoren GRIP für den MoE-Router.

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
    Referenzmodellfreier SimNPO-Unlearning-Verlust mit Normierung auf die Antwortlänge.
    logits:         (B, T, V) — Ausgabe-Logits des Modells auf dem zu vergessenden Batch D_f
    labels:         (B, T) — Ziel-Tokens (-100 an Prompt-/Padding-Positionen)
    attention_mask: (B, T) — Maske gültiger Sequenz-Tokens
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
    Selektive Repräsentationsumleitung (SRMU) für verschränkte Domänen.
    direction_vec: diskreter Vektor V aus {-1, +1}^d.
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
    Konstruiert expertenweise GRIP-Nullraumprojektoren für die Zeilen des MoE-Routers
    anhand der Kovarianz der beizubehaltenden Repräsentationen, die vor dem Vergessen Experte j wählten.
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
    """Projiziert den Gradienten jeder Router-Zeile in ihren zulässigen GRIP-Nullraum."""
    projected_grad = torch.empty_like(router_grad)
    for j, proj_j in enumerate(grip_projectors):
        projected_grad[j] = proj_j @ router_grad[j]
    return projected_grad
```

### Listing C.4. Halbstrukturiertes 2:4-Pruning (Wanda), Cholesky-Whitening mit geschlossener Aktualisierung (SVD-LLM) und Expertenfusion (REAM)

Das Modul implementiert die Ein-Durchgangs-Erzeugung einer halbstrukturierten 2:4-Maske nach der Wanda-Methode, die kürzungsorientierte Kompression einer linearen Schicht mittels Cholesky-Zerlegung mit exakter geschlossener Neuberechnung des linken Faktors $U'$ anhand der gestörten Gram-Matrix (SVD-LLM) sowie die ungarische Permutationsausrichtung von Neuronen bei der gewichteten Fusion von MoE-Experten (REAM).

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
    Halbstrukturiertes Ein-Durchgangs-2:4-Pruning nach der Wanda-Methode (row, 1).
    weight:            (d_out, d_in), wobei d_in durch 4 teilbar ist
    calib_activations: (N_tokens, d_in)
    """
    d_out, d_in = weight.shape
    if d_in % 4 != 0:
        raise ValueError("Die Eingangsdimension d_in muss für die 2:4-Maske durch 4 teilbar sein.")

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
    Kürzungsorientierte SVD-LLM-Zerlegung mit Cholesky-Whitening
    und geschlossener Aktualisierung des linken Faktors U' bei hoher Kompression (>=40%).
    Gibt ein Paar niedrigrangiger Matrizen (W_u, W_v) zurück, sodass W @ X ~ W_u @ (W_v @ X).
    """
    orig_dtype = weight.dtype
    w = weight.to(torch.float64)
    gram = gram_xxt.to(torch.float64)
    d_in = gram.shape[0]

    # 1. Cholesky-Zerlegung S @ S.T = X @ X.T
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

    # 2. SVD der geweißten Matrix W @ S
    u_mat, sigmas, vt_mat = torch.linalg.svd(w @ s_chol, full_matrices=False)
    u_r = u_mat[:, :retain_rank]
    sig_r = sigmas[:retain_rank]
    v_r = vt_mat[:retain_rank, :].T  # (d_in, r)

    # 3. Geschlossene Aktualisierung U' = W X'X'^T (S^{-1})^T V Sigma (Sigma V^T S^{-1} X'X'^T (S^{-1})^T V Sigma)^{-1}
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
    Permutationsausrichtung verdeckter FFN-Neuronen anhand der kombinierten
    Kostenmatrix C_act + C_wt (REAM) und salienzgewichtete Fusion zweier Experten.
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
## Anhang D. Mehrsprachiges terminologisches und wissenschaftliches Kompendium (UN-Sprachen, Japanisch und Portugiesisch)

Der aktuelle Forschungskorpus zur Post-Training-Gewichtschirurgie von LLMs entwickelt sich polyzentrisch: Neben den englischsprachigen Publikationen der führenden internationalen Konferenzen (ICLR, NeurIPS, ICML, ACL, EMNLP, COLM, CVPR) haben sich in nationalen akademischen Fachzeitschriften und Dissertationsrepositorien etablierte terminologische Systeme und spezialisierte wissenschaftliche Schwerpunkte herausgebildet. Die nachstehende Tabelle fasst die exakte wissenschaftliche Terminologie für die sechs offiziellen Sprachen der Vereinten Nationen (UN) sowie für Japanisch und Portugiesisch zusammen.

| Konzept / Operator | Russisch | English | 中文 (Chinesisch) | Français (Französisch) | Español (Spanisch) | العربية (Arabisch) | 日本語 (Japanisch) | Português (Portugiesisch) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Wissens- / Gewichtsbearbeitung** | Редактирование знаний / редактирование весов | Knowledge editing / model weight editing | 知识编辑 / 权重修改 | Édition de connaissances / modification des poids | Edición de conocimiento / edición de modelos | تحرير المعرفة / تعديل الأوزان | 知識編集 / モデル編集 | Edição de conhecimento / edição de modelos |
| **Abliteration und Konzeptlöschung** | Абилитерация / стирание направления отказа | Abliteration / directional ablation / concept erasure | 拒答方向消除 / 概念擦除 / 特异性神经元抑制 | Effacement de concept / analyse du flux résiduel | Borrado de conceptos / dirección de rechazo | إزالة المفاهيم / التفسير الميكانيكي | アブリテレーション / 拒否方向 / 概念消去 | Remoção de direção de recusa / apagamento conceitual |
| **Kontrolliertes maschinelles Verlernen** | Машинное забывание / машинное отучение | Machine unlearning / controlled forgetting | 机器遗忘 / 大模型遗忘 | Désapprentissage machine / oubli machine | Desaprendizaje automático / derecho al olvido | إلغاء التعلم الآلي / النسيان الآلي | マシン・アンラーニング / 機械忘却 / コンセプト忘却 | Desaprendizado de máquina / direito ao esquecimento |
| **Mixture-of-Experts und Router** | Смесь экспертов / маршрутизатор (шлюз) | Mixture-of-Experts (MoE) / router (gate) | 混合专家模型 / 路由函数 (共享专家 / 路由专家) | Mélange d'experts / réseau de routage | Mezcla de expertos / enrutador | مزيج الخبراء / شبكة التوجيه | 混合エキスパート / ルーティング関数 | Mistura de especialistas / roteador |
| **Pruning (Gewichtsausdünnung)** | Прунинг / прореживание весов | Weight pruning / structured & N:M sparsity | 权重剪枝 / 半结构化稀疏化 | Élagage des poids / parcimonie | Poda de pesos / poda estructurada | تقليم الأوزان / الشبكات المتناثرة | 枝刈り（プルーニング） | Poda de pesos / poda estrutural |
| **Niedrigrang- und Tensorreduktion** | Низкоранговая / тензорная декомпозиция (SVD, TT) | Low-rank / SVD / Tucker / TT decomposition | 低秩分解 / 奇异值分解 | Approximation de faible rang / fusion de couches | Descomposición de bajo rango / cuantización | ضغط النماذج / التكميم / تفكيك القيم المفردة | 特異値分解 / 低ランク近似 | Decomposição em valores singulares / baixo posto |

Eine vergleichende Analyse der regionalen wissenschaftlichen Traditionen zeigt eine hohe Komplementarität ihrer Beiträge zur allgemeinen Theorie der Gewichtschirurgie. Die russischsprachige und russische Schule (Lomonossow-Universität Moskau, MIPT, Skoltech, INM RAN, ISP RAN, HSE University, UrFU, Innopolis University / BRAIn Lab, NPK „Kryptonit“) stützte sich auf den klassischen Apparat von Niedrigrang- und Tensorzerlegungen (einschließlich Tensor Train), erzielte in den Jahren 2025–2026 eine sechsfache Beschleunigung bei der Bearbeitung von MoE-Modellen auf der Tucker-Mannigfaltigkeit (MoTE), formalisierte spektrale Hindernisse und die Empfindlichkeit von Super-Gewichten bei der Frobenius-Tensorkompression von LLMs, senkte die effektive Bitbreite der MoE-Quantisierung durch Gewichtung der Hesse-Matrix mit Router-Koeffizienten auf 2,8 Bit und entwickelte zudem das hypersphärische Verlernen biometrischer Cluster über die Minimierung der Intrakluster-Kosinusähnlichkeit sowie vergleichende SimNPO-Verlernprotokolle im KnowEdit-Format. Die chinesische Schule (Tsinghua-Universität, Zhejiang-Universität; Fachzeitschriften 《计算机研究与发展》, 《电子与信息学报》, 《自动化学报》, 《软件学报》, 《通信学报》) konzentriert sich auf die System-Hardware-Kooptimierung extrem großer MoE-Architekturen (Orchestrierung des Offloadings von Expertengewichten, Routing-Balancierung und Near-Memory-CXL), auf die selektive Niedrigrang-Bearbeitung von Wissensgrenzen (RoseLoRA), auf eine umfassende Taxonomie von Datenschutz- und Jailbreak-Risiken sowie auf eine reversible Zugriffskontrolle auf LLM-Kompetenzen durch Dämpfung aufgabenspezifischer Neuronen unter Erzeugung eines Autorisierungsfaktors (Model-Guard).

Die europäischen romanischen und portugiesischsprachigen Schulen verbindet eine enge Verknüpfung von Kompressions- und Verlernalgorithmen mit Datenschutz-Rechtsrahmen (DSGVO in der EU und LGPD in Brasilien) sowie einer energieeffizienten lokalen Inferenz. Französischsprachige Zentren (Inria, CNRS / LORIA, Sorbonne, Thales, CNIL) entwickeln die normativ-technische Grundlage des *désapprentissage machine*, die mechanistische Diagnostik des tatsächlichen Beitrags von Aufmerksamkeitsköpfen zum Residualstrom zur Erkennung von Prompt-Injections sowie die Kompression von Decodern für ressourcenarme Sprachen mit Code-Switching durch paarweise Schichtfusion (*fusion de couches*) und SVD der Embeddings. Spanischsprachige Forschungsgruppen (UPC BarcelonaTech, Universität Cádiz, CONICET, SEPLN) untersuchen Pareto-Fronten des strukturellen MLP-Prunings unter strengen Speicherbeschränkungen, die evolutionäre Optimierung der Compiler-Pipeline von Inferenz-Engines quantisierter LLMs zur Senkung des Energieverbrauchs sowie differenzielle Abschätzungen des Token-Verteilungslecks beim aspektbasierten Verlernen. Portugiesischsprachige Forschende in Brasilien (USP, PUCRS, UERJ, SBC-Gemeinschaft) haben, ausgehend von den Anforderungen des *direito ao esquecimento* in der LGPD, die hohe Selektivität der Kombination aus SimNPO, LoRA und vorzeitigem Pareto-Abbruch nachgewiesen sowie Projektionskriterien für das strukturelle Pruning von MHA und MLP entwickelt, die den CO₂-Fußabdruck und den Energieverbrauch von LLMs bei Erhalt des Zero-Shot-Reasonings um 20 % reduzieren.

Arabischsprachige und japanische Forschungszentren haben kritische strukturell-linguistische Grenzen von Verfahren aufgedeckt, die ursprünglich ausschließlich auf englischsprachigen Korpora kalibriert wurden. Forschende von QCRI (Doha), MBZUAI (Abu Dhabi) und der ArabicNLP-Gemeinschaft wiesen das Scheitern des sprachübergreifenden Transfers parametrischer Modifikationen von ROME und MEMIT zwischen dem Englischen und dem morphologisch reichen Arabischen infolge der Anisotropie latenter Repräsentationen nach, zeigten die Unvollständigkeit des Transfers schützender Ablehnungsschaltkreise vom Standardarabischen auf das latinisierte dialektale Arabizi auf dem Benchmark AraSafe, entwickelten plastizitätserhaltende Mechanismen zum Schutz des Verlernens vor erneutem Training und verifizierten die Algorithmen SparseGPT, Wanda und GPTQ am arabischen Modell ALLaM-7B. Japanische Teams wiederum (Universität Tokio, Universität Tōhoku, NAIST, Tokyo Denki University; Fachgesellschaften JSAI und ANLP) legten die graphtopologische Natur von Spitzenwerten bei Nebenverzerrungen (*Ripple Effect*) bei der Wissensbearbeitung in der Nähe von Hub-Knoten offen, verschärften die Metriken zur Bewertung der Lokalität von Modifikationen (*Tighter Locality*), konstruierten eine kontinuierliche Verallgemeinerung des Mixture-of-Experts-Modells mit unendlich vielen Moden ($\infty$-MoE) und formalisierten schichtweise Steuerungsfenster für pragmatische Sprachregister im Residualstrom.
