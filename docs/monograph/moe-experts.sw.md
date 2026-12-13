# Uchimbaji, Upunguzaji na Uhamishaji wa Wataalamu Kati ya Miundo Mbalimbali katika Miundo ya Mixture-of-Experts: Mifumo ya Usawazishaji na Urekebishaji wa Vipanga-njia

Miundo yenye uwazi mwingi ya mchanganyiko wa wataalamu (Sparsely-Gated Mixture-of-Experts, SMoE) huongeza uwezo wa miundo ya transformer ya lugha na ya aina nyingi za data hadi mamia ya mabilioni na matrilioni ya vigezo kwa gharama thabiti ya ukokotoaji kwa kila tokeni, lakini huzalisha usawa potofu dhahiri kati ya kumbukumbu na ukokotoaji: katika miundo yenye chembechembe ndogo iliyo na wataalamu 256 kwa kila tabaka, mitandao midogo inayoelekezwa huchukua hadi 89.6% ya uzito wote (vigezo bilioni 32.212 kati ya bilioni 35.952) huku ikiamsha 3.1% tu ya vigezo vya wataalamu kwa kila tokeni, jambo linalounda uwiano wa kumbukumbu kwa ukokotoaji wa 32:1. Makala hii ya kitaalamu (monografia) hupanga kwa utaratibu mifumo ya kihisabati, algoriti na itifaki za kihandisi za uchimbaji (extraction), uondoaji (pruning), uunganishaji na uhamishaji wa wataalamu kwenda katika miundo inayofanana (homogeneous) na isiyofanana (heterogeneous), pamoja na mbinu za usawazishaji wa uzito na marudio ya uamshaji na urekebishaji wa vipanga-njia (routers) kufikia Desemba 2026. Uchambuzi huu unategemea machapisho yaliyopitiwa na wenza na maandishi ya awali ya kisayansi katika lugha sita rasmi za Umoja wa Mataifa: mkusanyiko wa Kiingereza wa mikutano ya NeurIPS, ICLR, ICML, ACL na EMNLP (2022–2026), tafiti za kimfumo za Kichina katika majarida ya *计算机研究与发展* (*Journal of Computer Research and Development*), *自动化学报*, *软件学报* na ripoti za kiufundi za familia za DeepSeek, Qwen na GLM, kazi za Kirusi katika *Труды ИСП РАН* na machapisho ya kimuundo ya watengenezaji wa miundo mseto ya GigaChat 4, kazi za Kifaransa za hifadhi ya HAL, CNRS na mkutano wa CORIA-TALN, machapisho ya Kihispania ya jamii ya SEPLN/IberLEF na mfumo ikolojia wa BSC, pamoja na mkusanyiko wa kisayansi wa Kiarabu na maendeleo ya vituo vya MBZUAI, KAUST na SDAIA.

Ujumlishaji wa makadirio ya kinadharia na data za majaribio za miaka ya 2024–2026 unabainisha kanuni nne kuu za uhandisi wa miundo ya wataalamu. Kwanza, katika SMoE zenye chembechembe ndogo, uondoaji wa wataalamu kwa hatua moja unaozingatia kipimo cha uamshaji na uzito wa lango (`REAP`, `MAN`, `DO-ACP`, `OptEP`) unashinda kwa utaratibu uunganishaji rahisi wa uzito katika kazi za uzalishaji wa programu na hisabati: uunganishaji humnyima kipanga-njia uwezo wa kurekebisha mitandao midogo kwa uhuru na huingiza kosa lisiloondoleka linalowiana na mtawanyiko wa sera ya uelekezaji $\operatorname{Var}[r(x)]$, na kusababisha kubanwa hadi mara 100 kwa mtawanyiko wa nafasi ndogo ya kiutendaji katika tabaka za mwisho. Pili, wakati wa kuondoa au kuzima wataalamu, kuna **kanuni kali ya kipimo kilichofundishwa** (*Trained Scale Rule*): kulazimisha kusawazisha upya uzito wa wataalamu waliosalia hadi kufikia moja katika miundo iliyofundishwa bila usawazishaji baada ya TopK (`DeepSeek-V2-Lite`, `OLMoE`) kunavuruga usawa wa ukubwa wa mawimbi na mkondo uliobaki (residual stream) na kusababisha kuongezeka kwa perplexity kutoka 17.21 hadi 258 621.64, ilhali kukataa kusawazisha upya katika miundo iliyosawazishwa (`Qwen3`, `Granite`, `Moonlight`) hudhoofisha kiholela mchango wa tawi la wataalamu.

Tatu, urekebishaji wa pekee wa vigezo vya kipanga-njia tu (`Router-Only FT` au `Router-Only KD`) baada ya mbano mkali unaweza kurekebisha mabadiliko ya uzito wa uchanganyaji ($e_{\text{route}}^p$), lakini mitandao midogo ikiwa imegandishwa haiondoi upotoshaji wa kiutendaji wa njia za wataalamu zilizopotea ($e_{\text{path}}^p$): katika ulinganisho uliosawazishwa kwa rasilimali kwenye vipimo 28 vya majaribio, urekebishaji wa kipanga-njia pekee hutoa wastani wa +0.08...+0.13 nukta za asilimia (p.p.) za urejeshaji wa usahihi dhidi ya +2.78...+3.49 p.p. wakati wa ufundishaji wa pamoja wa uzito wote uliosalia (`Full FT`) au ujenzi upya wa tabaka kwa tabaka (`EWU`). Nne, katika uhamishaji kati ya miundo tofauti wenye upana na kina tofauti, ukaguzi wa nadharia ya habari wa uwezo wa kuhamisha vigezo (Desemba 2026) unaonesha kuwa makadirio tuli ya uzito bila kutumia uamshaji jozi au matokeo ya mwalimu mara nyingi hupungua hadi kuwa athari ya urekebishaji-msawazo (regularization) kwa upande wa muundo mpokeaji: kwenye njia ya `Qwen → Llama`, mkondo kamili hutoa +12.86 macro-F1 ikilinganishwa na muundo wa msingi, lakini ubadilishaji wa udhibiti wa mtoaji lengwa kwa adapta halali ya daraja lilelile kutoka kazi ngeni hubadilisha matokeo kwa +0.19 macro-F1 tu (kiwango cha kuaminika cha 95% kuanzia -1.67 hadi +2.05 kinavuka sifuri), na kwa sababu hiyo uhamishaji unaothibitishika kati ya familia za miundo hutegemea upangaji wa uamshaji jozi kwa mbinu ya orthogonal Procrustes (`THESEUS`), uwiano wa umbali wa Brownian (`BDC-Merge`) au usafiri bora (`Transport and Merge`).

## Sura ya 1. Msingi wa Kimuundo wa Mchanganyiko wa Wataalamu Wenye Uwazi na Mkusanyiko wa Kisayansi katika Lugha za Umoja wa Mataifa

### 1.1. Mandhari ya Tafiti za AI za Lugha Nyingi katika Lugha Rasmi za Umoja wa Mataifa (2022–2026)

Ugatuaji wa tafiti za miundo ya msingi umeunda shule za kisayansi zinazokamilishana na istilahi imara katika lugha zote sita rasmi za Umoja wa Mataifa. Mkusanyiko wa Kiingereza wa maandishi ya awali ya arXiv na machapisho ya mikutano ya NeurIPS, ICLR, ICML, ACL na EMNLP huweka mfumo wa kihisabati wa kutathmini umuhimu, uondoaji shirikishi (`REAP`, `OptEP`, `PRIME`, `DPMA`, `MESA`), ubadilishaji wa `MoE-to-Dense` na usafirishaji wa nafasi ndogo kati ya miundo mbalimbali. Machapisho ya mara kwa mara ya Kichina — hususan mapitio ya msingi ya Shi Hongzhi na wenzake katika *计算机研究与发展* (2025, juz. 62, na. 5, uk. 1164–1189, «大模型时代的混合专家系统优化综述»), kazi ya Zhang Yunqiu na Yin Ce katika *软件学报* (2025, juz. 36, na. 11, uk. 5213–5226) kuhusu uboreshaji wa ubashiri wa MoE wakati wa mabadiliko makali ya vigezo, machapisho katika *自动化学报* (2026, juz. 52, na. 4 na na. 8) kuhusu uunganishaji badilifu wa wataalamu wa LoRA na usawazishaji wa uelekezaji na kazi za kisekta kuhusu usanifu shirikishi wa Multi-head Latent Attention (MLA) wenye muundo wa «mtaalamu 1 wa pamoja + wataalamu 256 wanaoelekezwa» — hujikita katika ugawaji wa chembechembe ndogo wa FFN, usimamizi wa mzigo usio na adhabu na kushinda vikwazo vya kumbukumbu kupitia viunganishi vya CXL na upakuaji mseto.

Katika mkusanyiko wa kitaaluma na kiviwanda wa Kirusi, tafiti zinaendelea katika pande mbili: uchambuzi wa kihisabati wa mchanganyiko wa kawaida na wa kina wa wataalamu (machapisho kwenye lango za Math-Net.ru, CyberLeninka na ИСП РАН) na uundaji wa mifumo mikubwa ya MoE mseto. Katika *Труды ИСП РАН* (2026, juz. 38, tol. 6, seh. 1, uk. 123–138), D.R. Poymanov alirasimisha marekebisho ya uwekaji wa viwango vya biti baada ya mafunzo ya GPTQ kwa MoE, yanayojumuisha uundaji wa seti ya urekebishaji ya nyanja nyingi yenye entropi ya juu, kupima uzito wa Hessian kwa vizidishi vya kipanga-njia $G_i(x)$ na viwango mseto vya biti INT2/INT3 kulingana na kipimo cha unyeti wa wataalamu, jambo lililowezesha kubana `Qwen3-30B-A3B` na `Mixtral-8x7B` hadi wastani wa biti 2.8 kwa upotevu mdogo sana wa ubora wa uzalishaji. Kwa mujibu wa chapisho la kiufundi la watengenezaji wa Sber kwenye Habr (2026, kwa ushiriki wa watafiti wa AIRI kuhusu viini vya ukokotoaji na data za wakala), familia huria ya `GigaChat 4` (miundo yenye vigezo bilioni 37 na bilioni 708 yenye muktadha asilia hadi tokeni milioni 1) inaunganisha tabaka za kurejelea za Gated DeltaNet (GDN), umakini fiche wa MLA wenye mfumo wenye uwazi wa DSA na tabaka za MoE (wataalamu 192 au 256 wanaoelekezwa pamoja na mtaalamu 1 wa pamoja katika uchaguzi wa Top-8), na kwa ajili ya usawazishaji wa njia katika mafunzo ya uimarishaji (RL) hutumia mfumo wa kurudia njia wa `R3`.

Mkusanyiko wa Kifaransa (hifadhi ya sayansi huria ya HAL, maabara za CNRS, Sorbonne Université, INRIA, mikutano ya CORIA-TALN 2025 na RÉCITAL/TALN 2026, pamoja na kamusi ya kawaida ya AI ya OQLF) huendeleza uelekezaji wa nadharia ya habari na mchanganyiko wa wataalamu wa uzalishaji: mfumo wa `MOSAIC` (Dubois, Piantanida, Yvon, CORIA-TALN 2025) hukokotoa uzito bora wa kipanga-njia juu ya kundi la miundo ya lugha kupitia majuto ya minimax ya Kullback–Leibler na ukuzaji wa taarifa ya pamoja yenye masharti, ilhali muundo wa `GZSL-MoE` (Alboody et al., HAL 2025) huingiza tabaka za wataalamu zenye uwazi (wataalamu 8, uchaguzi wa Top-2) katika kizalishaji na kitofautishi kwa ugawaji wa zero-shot wa mawingu ya nukta za 3D za LiDAR. Tafiti za Kihispania (mikutano ya SEPLN na IberLEF 2020–2026, hifadhi za Dialnet, UNED, UPV na miundo ya Barcelona Supercomputing Center) hujikita katika MoE za matumizi halisi zenye visimbaji vingi na za lugha nyingi: katika mashindano ya WomenHelp kwenye IberLEF/SEPLN 2026, Algarra na Jimeno (BBVA AI Factory) waliwasilisha muundo mwepesi wa `MoECORN`, unaounganisha miundo 10 ya transformer iliyofundishwa awali yenye ukubwa tofauti (ikijumuisha `BSC-LT/ModernBERT`, upana kuanzia 384 hadi 1024) kupitia tabaka za makadirio, tawi la jumla lililobaki na kipanga-njia cha Softmax chenye kizingiti mahususi. Katika sehemu ya lugha ya Kiarabu na vituo vya utafiti vya Mashariki ya Kati (chuo kikuu cha MBZUAI nchini UAE, KAUST na SDAIA/HUMAIN nchini Saudi Arabia, faharasa ya kitaaluma ya Shamra Academia na mapitio ya Kiarabu ya Hyper.ai), zimeundwa zana ya kawaida ya kuunda MoE kutoka alama za ukaguzi zozote iitwayo `MixtureKit` (Chamma, El Herraoui, Shang, MBZUAI, ACL 2026, iliyothibitishwa kwenye ubadilishaji wa msimbo kati ya Kiarabu na Kilatini) na miundo huru ya Kiarabu-Kiingereza (`Jais 2` 8B/70B, `ALLaM`), na pia mbinu za uchimbaji wa wataalamu wa nyuroni kati ya lugha tofauti zinachapishwa kwa wingi (kama vile `NeuronMoE` / `نيورون موي`, Li & Yanaka, iliyowasilishwa katika EACL 2026 huko Rabat).

| Dhana / Utaratibu | Kirusi (RU) | Kiingereza (EN) | Kichina (ZH) | Kifaransa (FR) | Kihispania (ES) | Kiarabu (AR) |
| --- | --- | --- | --- | --- | --- | --- |
| **Mchanganyiko wa wataalamu** | Разреженная смесь экспертов | Sparsely-Gated Mixture-of-Experts (SMoE) | 稀疏混合专家模型 | Mélange d'experts parcimonieux | Mezcla de expertos dispersa | خليط الخبراء المتفرق / مزيج الخبراء |
| **Uondoaji (upunguzaji) wa wataalamu** | Прунинг / отсечение экспертов | Expert pruning / dropping | 专家剪枝 | Élagage d'experts | Poda de expertos | تقليم الخبراء |
| **Uunganishaji wa wataalamu** | Слияние / объединение экспертов | Expert merging / fusion | 专家合并 / 参数融合 | Fusion d'experts | Fusión de expertos | دمج النماذج / الخبراء |
| **Kipanga-njia (lango)** | Маршрутизатор / роутер / шлюзовая функция | Router / gating network | 路由网络 / 门控网络 | Routeur / mécanisme de porte | Mecanismo de enrutamiento | آلية التوجيه / الموجّه |
| **Usawazishaji wa mzigo** | Балансировка нагрузки экспертов | Load balancing (AL-LB / ALF-LB) | 路由负载均衡 | Équilibrage de charge | Equilibrio de carga | موازنة الحمل وتوجيه الرموز |
| **Usawazishaji na upangaji wa uzito** | Выравнивание и синхронизация весов | Weight alignment / permutation matching | 权重对齐 / 神经元对齐 | Alignement des poids | Alineación de pesos | مواءمة الأوزان والمعلمات |
| **Upandishaji-hadi-MoE / Uteremshaji-hadi-msongamano** | Модернизация плотной модели в MoE / сжатие в плотную | Sparse upcycling / MoE-to-Dense downcycling | 稠密升级改造 / 稠密化蒸馏 | Conversion dense-vers-MoE | Conversión denso a MoE | تحويل النماذج الكثيفة إلى مزيج خبراء |

   
### 1.2. Urasimishaji wa Tabaka za SMoE: Topolojia za Chembechembe Kubwa, Chembechembe Ndogo na Mseto

Katika transformer yenye tabaka $L$, kizuizi cha kawaida chenye msongamano cha feed-forward (FFN) kwenye tabaka $l \in \{1, \dots, L\}$ hubadilishwa na bwawa la wataalamu $N_r$ wanaoelekezwa $\{E_{l,i}^{(r)}\}_{i=1}^{N_r}$, seti ya hiari ya wataalamu $N_s \ge 0$ wa pamoja wanaofanya kazi daima $\{E_{l,m}^{(s)}\}_{m=1}^{N_s}$ na kipanga-njia $G_l$. Katika miundo ya kisasa ya lugha, kila mtaalamu ni kizuizi chenye lango cha SwiGLU chenye kipimo cha ingizo $d$ na kipimo cha kati $d_{\text{expert}}$, kilichowekewa vigezo na matriki tatu $W_{\text{gate}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$, $W_{\text{up}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$ na $W_{\text{down}}^{(i)} \in \mathbb{R}^{d \times d_{\text{expert}}}$:

$E_{l,i}(x) = \left( \operatorname{SiLU}\!\left(x W_{\text{gate}}^{(i)\top}\right) \odot \left(x W_{\text{up}}^{(i)\top}\right) \right) W_{\text{down}}^{(i)\top}, \qquad \operatorname{SiLU}(u) = \frac{u}{1 + e^{-u}}$ Kulingana na uwakilishi fiche wa tokeni $x_{l,t} \in \mathbb{R}^d$, kipanga-njia cha mstari hukokotoa vekta ya lojiti $z_{l,t} = W_{r,l} x_{l,t} \in \mathbb{R}^{N_r}$, ambapo safu mlalo za matriki $W_{r,l} \in \mathbb{R}^{N_r \times d}$ hufanya kazi kama vituo-kati vya wataalamu. Semantiki ya kubadilisha lojiti $z_{l,t}$ kuwa seti hai ya faharasa $\mathcal{K}_{l,t}$ ($|\mathcal{K}_{l,t}| = k$) na uzito wa uchanganyaji $g_{l,t,i}$ huunda familia tatu za kimuundo, ambazo tofauti kati yake huamua moja kwa moja usahihi wa shughuli za uondoaji, uhamishaji na uelekezaji upya.

Familia ya kwanza hutekeleza mpango wa **TopK-kisha-Softmax** (`Mixtral-8x7B` na mipangilio ya kawaida ya upandishaji-hadi-MoE): kwanza huchaguliwa $\mathcal{K}_{l,t} = \operatorname{TopK}(z_{l,t}, k)$, na baadaye Softmax hukokotolewa kwa lojiti $k$ zilizochaguliwa pekee, $g_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j \in \mathcal{K}_{l,t}} \exp(z_{l,t,j})}$. Jumla ya uzito hai hapa daima ni sawa na 1, jambo linalohakikisha ulinganifu wa kiutendaji na mtoaji mwenye msongamano katika hatua ya sifuri ya upandishaji-hadi-MoE wakati $k > 1$, lakini hupuuza uzito halisi wa lojiti zilizotupwa. Familia ya pili hutumia mpangilio wa **Softmax-kisha-TopK**, ikikokotoa mtawanyiko katika benki nzima $p_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j=1}^{N_r} \exp(z_{l,t,j})}$ kabla ya uchaguzi wa $\mathcal{K}_{l,t} = \operatorname{TopK}(p_{l,t}, k)$, na hugawanyika katika aina ndogo mbili: *miundo isiyosawazishwa* (`Raw`, kwa mfano `OLMoE-1B-7B` na `DeepSeek-V2-Lite`), ambapo $g_{l,t,i} = p_{l,t,i}$ na jumla ya uzito wa tawi la wataalamu ni ndogo kabisa kuliko moja ($m_{\mathcal{K}} = \sum_{i \in \mathcal{K}_{l,t}} p_{l,t,i} < 1$), na *miundo iliyosawazishwa upya* (`Renorm`, kwa mfano `Qwen3-30B-A3B`, `Qwen3-235B-A22B`, `IBM Granite`), ambapo uzito hugawanywa kwa jumla ya bwawa hai $g_{l,t,i} = \frac{p_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} p_{l,t,j}}$, na kurejesha $m_{\mathcal{K}} = 1$. Familia ya tatu — **uelekezaji huru wa sigmoid wenye mgeuzo wa uchaguzi** (`DeepSeek-V3`, `Moonlight`, `GLM-5`, `MiniMax-M2`) — hutathmini ukaribu wa kila mtaalamu kupitia $s_{l,t,i} = \sigma(z_{l,t,i}) \in (0, 1)$, ikiondoa ushindani wa pande zote katika asili ya Softmax. Uchaguzi wa Top-$k$ hufanyika kulingana na alama zilizosogezwa $s_{l,t,j} + b_{l,j}$ (mara nyingi kwa uchujaji wa awali wa makundi `n_group` → `topk_group`), ilhali uzito wa mwisho wa lango huundwa kutokana na alama asili zisizosogezwa $s_{l,t,i}$ kwa usawazishaji na kuzidisha kwa kibadili-kipimo $c$ (`routed_scaling_factor`, iliyo sawa na 2.446 katika `Moonlight`):

$\mathcal{K}_{l,t} = \operatorname{TopK}\!\left(\{s_{l,t,j} + b_{l,j}\}_{j=1}^{N_r},\; k\right), \qquad g_{l,t,i} = c \cdot \frac{s_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} s_{l,t,j} + \varepsilon}, \quad i \in \mathcal{K}_{l,t}$ Tokeo la tabaka mseto la MoE lenye muunganisho uliobaki hujumlisha vekta ya ingizo, mchango wa wataalamu wa pamoja wanaofanya kazi daima (wanaokusanya maarifa ya msingi ya nyanja mbalimbali) na mwitikio uliopimwa uzito wa mitandao midogo iliyochaguliwa inayoelekezwa:

$h'_{l,t} = x_{l,t} + \sum_{m=1}^{N_s} E_{l,m}^{(s)}(x_{l,t}) + \sum_{i \in \mathcal{K}_{l,t}} g_{l,t,i} \, E_{l,i}^{(r)}(x_{l,t})$ Mabadiliko ya tasnia katika miaka ya 2024–2026 kutoka miundo yenye chembechembe kubwa (`Mixtral-8x7B`, wataalamu 8 wa upana kamili wa FFN) kwenda kwenye topolojia zenye chembechembe ndogo (`Qwen3`, `DeepSeek-V3`, `Qwen3.8-Flash-Next`, `GigaChat 4` zenye wataalamu wembamba 128–512 kwa kila tabaka) yalibadilisha kwa kiasi kikubwa uwezo wa mchanganyiko wa wataalamu pamoja na muundo wa ziada yao.

| Muundo / Familia | Jumla / Vigezo Hai | Tabaka ($L$) na aina ya umakini | $d_{\text{model}}$ / $d_{\text{expert}}$ | Bwawa la wataalamu ($N_r + N_s$) na $k$ | Semantiki ya lango na kipimo |
| --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B-v0.1 / Instruct** | 47B / ~13B | Tabaka 32 (GQA) | 4096 / 14336 | 8 + 0, Top-2 | TopK-then-Softmax (iliyosawaz., $\lambda_{\text{aux}} \approx 0.001$) |
| **DeepSeek-V2-Lite** | 16B / ~2.4B | Tabaka 26 za MoE (MLA) | 2048 / 1408 | 64 + 2, Top-6 | Softmax bila usawazishaji baada ya TopK (`Raw`) |
| **GPT-OSS-20B** | 20B / ~3.6B | Tabaka 24 (wataalamu 768 kwa jumla) | 2880 / 2880 | 32 + 0, Top-4 | Softmax (hali ya mtawanyiko wa ziada, $\lambda_{\text{aux}} = 0.9$) |
| **Qwen3-30B-A3B** | 30B / 3.0B (6.25% ya wataalamu) | Tabaka 48 (GQA) | 2048 / 768 | 128 + 0, Top-8 | Softmax yenye usawazishaji baada ya TopK (`Renorm`) |
| **GigaChat 4 37B** (ripoti ya Sber) | 37B / ~3.8B | Tabaka 32 (24 GDN / 8 MLA+DSA) | 2560 / chembechembe ndogo | 192 + 1, Top-8 | Uelekezaji mseto + marudio ya RL ya `R3` |
| **Qwen3.8-Flash-Next** | ~80B+ (87.25 GiB katika 4-bit) | Tabaka 48 (36 za kurejelea / 12 kamili) | 2560 / 640 | 512 + 1, Top-10 | Kipanga-njia kilichosawazishwa chenye chembechembe ndogo |
| **Qwen3.5-122B-A10B** | 122B / 10B | Tabaka 48 | chembechembe ndogo | 256 + wa pamoja, Top-8 | Softmax iliyosawazishwa |
| **Qwen3-235B-A22B** | 235B / 22B | Rundo refu la GQA | chembechembe ndogo | 128 + 0, Top-8 | Softmax yenye usawazishaji baada ya TopK |
| **DeepSeek-V3** | 671B (685B na MTP) / 37B | Tabaka 61 (MLA + MTP) | 7168 / 2048 | 256 + 1, Top-8 | Sigmoid + ALF-LB bias $b_i$ + TopK ya makundi |
| **GigaChat 4 708B** (ripoti ya Sber) | 708B / ~41B | Tabaka 64 (48 GDN / 16 MLA+DSA) | 7168 / chembechembe ndogo | 256 + 1, Top-8 | GatedNorm, ProRes, logit softcap, marudio ya `R3` |

   Mgawanyiko wa thamani za kipekee wa spektra wa matriki za matokeo ya wastani ya wataalamu $W^{(l)} = [\mu_1^{(l)}, \dots, \mu_N^{(l)}]^\top \in \mathbb{R}^{N \times d}$ katika miundo yenye chembechembe ndogo (`DeepSeek-V2-Lite` yenye N = 64 na `Qwen3-30B-A3B` yenye N = 128) unaonesha ziada kubwa ya kimstari ndani ya kila tabaka: daraja thabiti la juu zaidi $r_{\text{stable}} = \|W^{(l)}\|_F^2 / \|W^{(l)}\|_2^2$ katika tabaka zote ni **9.3–16.4** tu, na idadi ya juu zaidi ya mitindo yenye ufanisi ya mtawanyiko haizidi **21.2–27.2** (ziada inakadiriwa kuwa 63–65%). Wakati huohuo, katika miundo yenye uelekezaji uliosawazishwa bila wataalamu waliokufa, utengano mkali kati ya nyanja unashuhudiwa: katika muundo wa wataalamu 256, mwingiliano wa wataalamu 64 bora kwa maandishi ya jumla (`WikiText`) na msimbo wa programu ni **0.164** — chini sana kuliko kiwango cha msingi cha nasibu cha **0.250**, muungano wa seti zao za 128 bora tayari unashughulikia wataalamu 198 kati ya 256, na faharasa ya utaalamu huongezeka kadri ya kina kutoka 0.135 nat kwenye tabaka la 0 hadi 0.338 nat kwenye tabaka la 39. Kutokana na hilo, miundo iliyopunguzwa kwa ajili ya nyanja moja finyu hupoteza uwezo wa kuhamishwa kwenda nyanja nyingine, na kuhifadhi uwezo wa kazi nyingi kunahitaji algoriti za uchaguzi zinazozingatia jiometri ya nafasi ndogo na mtawanyiko wa nyanja.
## Sura ya 2. Uteuzi na Uondoaji wa Wataalamu: Kutoka Vipimo vya Daraja la Kwanza hadi Uboreshaji Shirikishi na Endelevu

### 2.1. Tatizo la Kinadharia la Upunguzaji: Uhifadhi wa Manifold katika Upogoaji dhidi ya Kuporomoka katika Uunganishaji

Upunguzaji wa baada ya mafunzo wa kundi la wataalamu wa tabaka kutoka $N$ hadi bajeti lengwa $K_{\text{ret}} = \lfloor r N \rfloor$ unategemea operesheni tatu za msingi juu ya vigezo na nafasi za uelekezaji: **uondoaji (upogoaji/pruning)** wa mtaalamu kwa kuficha nafasi yake katika kielekezaji (router), **uunganishaji (merging)** wa vigezo vya wataalamu kadhaa kuwa moduli moja, na **ubadilishaji au ufyonzaji wa nafasi (slot replacement / absorption)**, ambapo matriki za uzito huondolewa lakini nafasi ya uelekezaji huelekezwa upya kwa mtaalamu aliyesalia au kikadiriaji kifupi.

Katika tafiti za awali za ubanaji wa MoE, dhana iliyotawala ilikuwa kwamba uunganishaji wa wataalamu (`MC-SMoE`, `HC-SMoE`, `EEP`) ni bora kuliko upogoaji, kwa kuwa huhifadhi uwakilishi wa wastani wa mitandao midogo isiyo muhimu sana na huonyesha faida katika perplexity na kwenye majaribio ya chaguo nyingi (MCQA). Ulinganisho wa kichambuzi wa makosa ya mraba wa wastani ya ujenzi upya $E = \|h(x) - \hat{h}(x)\|_2^2$, uliofanywa na Lasby et al. (`REAP`, 2025/2026), ulionyesha sababu ya mwenendo kinyume kwenye kazi za uzalishaji na SMoE zenye punje ndogo (fine-grained).

Katika upunguzaji wa msingi wa jozi ya wataalamu $(f_i, f_j)$ hadi moduli moja katika tabaka lililosawazishwa ($\sum_{k \in T(x)} g_k(x) = 1$), uondoaji wa mtaalamu $j$ hutoa towe lililosawazishwa upya $\bar{h}(x) = \sum_{k \neq j} \frac{g_k(x)}{1 - g_j(x)} f_k(x)$, ambapo uunganishaji wa hatua moja hubadilisha jozi hiyo kwa kitendakazi $\tilde{f}(x)$ na kujumlisha milango yao: $\tilde{h}(x) = (g_i(x) + g_j(x))\tilde{f}(x) + \sum_{k \neq i,j} g_k(x) f_k(x)$. Tukifafanua kipengele cha ndani cha mchanganyiko kinachotegemea ingizo $r(x) := \frac{g_i(x)}{g_i(x) + g_j(x)} \in [0, 1]$ kwenye seti ya tokeni zenye $g_i(x) + g_j(x) > 0$, mchango wa awali wa jozi hiyo huandikwa kama:

$g_i(x) f_i(x) + g_j(x) f_j(x) = \big(g_i(x) + g_j(x)\big) \Big[ r(x) f_i(x) + \big(1 - r(x)\big) f_j(x) \Big]$

Kwa kuwa mtaalamu aliyeunganishwa $\tilde{f}(x)$ hategemei uwiano badilifu $r(x)$, kufunga milango miwili pamoja kuwa jumla $g_i(x) + g_j(x)$ kunamnyima kielekezaji digrii moja ya uhuru na kuzalisha **kosa lisiloondolewa linalowiana na tofauti (variance) ya sera ya uelekezaji** $\operatorname{Var}[r(x)]$ juu ya eneo la uwashaji wa pamoja wa wataalamu wote wawili. Katika miundo yenye punje ndogo, kielekezaji hubadilisha $r(x)$ kikamilifu kutoka tokeni moja hadi nyingine kukiwa na thamani ndogo za kibinafsi za $g_j(x)$: kupotea kwa udhibiti huu makini husababisha kuporomoka kwa kiutendaji kwa nafasi ndogo (hadi mgandamizo wa mara 100 wa mtawanyiko wa vipengele vikuu vya PCA katika matabaka ya mwisho) na hupotosha topolojia ya manifold kwa kuingiza utendakazi mseto ambao haukuwepo katika modeli ya awali. Kosa la upogoaji, kwa upande mwingine, hutokea tu wakati $j \in T(x)$, linawiana na $g_j(x)$ na halitegemei $\operatorname{Var}[r(x)]$: kwenye `Qwen3-Coder-480B` na `Kimi-K2`, uondoaji wa 50% ya wataalamu kwa kigezo cha `REAP` hutoa ubanaji karibu usio na upotevu ($\Delta\text{acc} \le 2\%$) kwenye uzalishaji wa msimbo na hauhitaji ukadiriaji upya wa quantisation wa miundo ya vitalu yenye vipengele vya pamoja vya kipimo (`NVFP4`, `IQ4_XS`, `IQ2_XXS`).

### 2.2. Uainishaji Mmoja wa Vigezo vya Daraja la Kwanza na Uchunguzi wa Vipimo Vingi wa MC-Suite

Mbinu za upogoaji za daraja la kwanza hupitisha seti ya urekebishaji (calibration set) $\mathcal{D}$ yenye tokeni $M$ kupitia modeli, humpa kila mtaalamu $j \in \{1, \dots, N\}$ alama ya skalar ya umuhimu $S_j$ bila kutegemea wataalamu wengine, na huondoa sehemu maalumu ya mitandao midogo yenye thamani za chini kabisa za $S_j$. Liu et al. (chapisho la awali `arXiv:2606.15716`, Oktoba 2026) waliunganisha mbinu mbalimbali za makadirio za daraja la kwanza kuwa familia moja ya vipimo vinavyoongozwa na kipeo cha wastani kwa marudio $b \in \{0, 1\}$, kipeo cha uzito wa mlango $\alpha \in \{0, 1, 2\}$ na kipeo cha norm ya uwashaji wa towe $\beta \in \{0, 1, 2\}$:

$S_j(b, \alpha, \beta) := \frac{1}{N_j^b} \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}^{\alpha} \, \|f_{j,t}\|_2^{\beta}, \qquad N_j = \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t]$

Hapa $N_j$ ni idadi ya tokeni za urekebishaji zilizomwasha mtaalamu $j$, na $\|f_{j,t}\|_2 = \|E_j(x_t)\|_2$ ni norm ya Kiuklidi ya vekta yake ya towe. Uchaguzi mahususi wa vigezo $(b, \alpha, \beta)$ huweka uwiano kati ya marudio ya wito na mchango wa nishati wa mtandao mdogo.

| Kigezo cha uteuzi | Utatu $(b, \alpha, \beta)$ | Fomula ya kichambuzi ya makadirio $S_j$ | Sifa, upendeleo na eneo bora la matumizi |
| --- | --- | --- | --- |
| **Frequency (EUF)** | (0, 0, 0) | $N_j = \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t]$ | Marudio safi ya uwashaji; hupuuza ukubwa wa towe; huwakata wataalamu adimu wa nyanja maalumu (mwingiliano kati ya korpasi @50% = 0.58). |
| **SEER-MoE** | (0, 1, 0) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}$ | Jumla ya uzito wa mlango; hushinda marudio rahisi katika upangaji wa kimataifa, lakini haizingatii norm ya matriki za mtaalamu. |
| **EAN** | (0, 0, 1) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Jumla ya norm za uwashaji; huzingatia nishati ya towe, lakini hubakiza upendeleo kwa tokeni za urekebishaji zinazojitokeza mara nyingi. |
| **REAP (jumla / masharti)** | (0, 1, 1) au (1, 1, 1) | $\frac{1}{N_j^b} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t} |f_{j,t}|_2$ | Hupunguza kikomo cha juu cha kosa la ujenzi upya; wastani wenye masharti ($b = 1$, Lasby et al.) hupunguza upendeleo wa marudio dhidi ya wataalamu adimu na hufanya kazi kwa ufanisi wa hali ya juu kwenye kazi za uzalishaji. |
| **EASY-EP** | Uzito kwa tokeni | $\sum_{t=1}^M w_{\text{tok}}(x_t) \mathbf{1}[j \in \mathcal{K}_t] g_{j,t} |f_{j,t}|_2$ | Hupima uzito wa tokeni kulingana na ufanano wa uwakilishi wa ingizo na towe la tabaka kwenye mifano ya nyanja maalumu. |
| **MAN** | (1, 0, 1) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Wastani wa norm ya uwashaji bila uzito wa mlango; uthabiti wa hali ya juu dhidi ya mabadiliko ya seti ya data ya urekebishaji (mwingiliano @50% = **0.78**). |
| **MSAN** | (1, 0, 2) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2^2$ | Wastani wa mraba wa norm ya uwashaji; hushiriki nafasi mbili za kwanza na `MAN` katika hali isiyotegemea kazi (+4.0 pointi za asilimia kwa wastani na hadi +8.8 pointi za asilimia juu ya mbinu za msingi katika majaribio 16 ya kipimo). |

Uthibitishaji wa majaribio kwenye modeli nne (`OLMoE-1B-7B`, `DeepSeek-V2-Lite`, `ERNIE-4.5-21B-A3B`, `Qwen3-30B-A3B`) na seti tatu tofauti za urekebishaji (`C4`, `EvolCodeAlpaca-v1`, `Tulu-3-SFT-PersonasMath`) unaonyesha kanuni bayana ya uchaguzi wa kipimo. Kwa **ubanaji wa jumla usiotegemea kazi (task-agnostic)**, vigezo vya uwashaji vilivyowastaniwa kwa tokeni amilifu ($b = 1$) na visivyo na uzito wa mlango ($\alpha = 0$), yaani `MAN` na `MSAN`, vinapendekezwa, kwa sababu marudio $N_j$ na uzito $g_{j,t}$ hutegemea sana mada ya urekebishaji, ilhali ukubwa wa mwitikio wenye masharti $\|f_{j,t}\|_2$ ni thabiti kati ya nyanja mbalimbali (sehemu ya mlingano wa wataalamu wanaokatwa kati ya korpasi tofauti za urekebishaji huongezeka kutoka 0.39–0.48 hadi 0.66 katika upogoaji wa 25% na kutoka 0.58–0.65 hadi 0.78 katika upogoaji wa 50%). Kinyume chake, kwa **uteuzi lengwa (task-specific) wa modeli ndogo** kwa nyanja maalumu au jozi ya lugha za tafsiri ya mashine, kuhifadhi taarifa za marudio ($b = 0$) na za mlango ($\alpha > 0$) huondoa kwa makusudi matawi yasiyohitajika. Wakati huohuo, utafiti wa muundo wa sampuli za urekebishaji (`arXiv:2610.15578`) unaonyesha kuwa kwa upogoaji wa nyanja ya jumla, **mifano 64** kutoka korpasi pana kama `C4` inatosha (kuongeza kiasi kutoka mifano 32 hadi 1024 kunatoa athari ndogo sana, na urekebishaji wa lugha ya Kiingereza pekee huhamishwa kwa mafanikio hadi lugha saba tofauti za kitipolojia, zikiwemo Kirusi, Kiarabu, Kichina na Kifaransa).

Uchunguzi uliopanuliwa wa jukumu la mitandao midogo binafsi umepangwa katika kifurushi cha `MC-Suite` (Jaiswal et al., `arXiv:2504.05586`), kinachounganisha vigezo 16 vya kutafuta «wataalamu muhimu sana» (*fantastic experts*, ambao uondoaji wa mmoja wao husababisha kuruka ghafla kwa perplexity ya `Mixtral-8x7B`). Vigezo vinne vya uzito havihitaji data na huchambua ufanano wa kosini wa matriki zilizolainishwa (`EWS`), norm ya $L_2$ ya safuwima za kielekezaji (`RWN`), daraja thabiti la spektra (`WSR`) na norm ya uzito wa mtaalamu (`EWN`); vigezo vinne vya kitabia hufuatilia marudio ya wito (`EUF`), matriki ya uwashaji wa pamoja wa jozi za wataalamu (`ECP`), ufunikaji wa msamiati $|V|$ (`EVTC`) na mwingiliano wa seti za tokeni za ingizo (`ETS`); vigezo vinne vya uwashaji hupima ufanano wa uwakilishi wa kati (`EAS`), entropia tofautishi $\sum_j \log \sigma(A_{E_p}^j)$ (`EAE`), idadi ya thamani za nje za $3\sigma$ (`EAO`, inayoweka alama kwa «wataalamu wakuu» wenye uwashaji mkubwa kupita kiasi) na norm ya `EAN`; hatimaye, vigezo vinne vya mteremko (gradient) hutathmini ufanano (`EGS`), entropia (`EGE`), thamani za nje (`EGO`) na norm (`EGN`) za miteremko ya uzito. Vipimo vya uwashaji na mteremko huteua kwa uthabiti mitandao midogo iliyo midogo zaidi na sahihi zaidi (vikitoa kwenye uhaba wa ≥50% uongezaji kasi wa ≥1.27× kwa matumizi ya kumbukumbu ya ≤0.55×), ilhali katika MoE za aina nyingi za mawasiliano (`MAEP`, NeurIPS 2026) alama za umuhimu zinapaswa kugawanywa kulingana na aina (modalities), kwa kuwa uwiano wa Spearman kati ya viwango vya wataalamu kwenye tokeni za maandishi na za kuona uko karibu na sifuri (kutoka -0.11 hadi 0.05).

### 2.3. Mbinu za Kizazi cha Pili za Ujenzi Upya, Nafasi Ndogo na Ushirikiano

Kikwazo cha jumla cha vipimo vya daraja la kwanza kinatokana na kutathmini kila mtaalamu kwa kujitegemea: kundi la wataalamu walio imara kibinafsi mara nyingi huwa na ziada ya kiutendaji inayojirudia, ilhali mtaalamu mwenye alama ya wastani anaweza kutoa marekebisho ya kiorthogonali ambayo moduli nyingine zilizosalia haziwezi kuzalisha tena. Ili kuzingatia mwingiliano wa pamoja, mbinu za ujenzi upya wa moja kwa moja wa tabaka, ufunikaji wa kijiometri wa nafasi ndogo, na nadharia ya michezo ya ushirikiano zimebuniwa.

Algorithimu tangulizi ya ujenzi upya `NAEE` (Lu et al., ACL 2024) iliunda uteuzi wa seti ndogo $C$ ya wataalamu $r$ kupitia kupunguza moja kwa moja norm ya Frobenius ya kosa la towe la tabaka $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ kwa utafutaji kamili $\binom{n}{r}$, ikikamilisha hili kwa kuruka mtaalamu wa pili kwa njia badilifu wakati wa ubashiri (inference) iwapo uwiano wa uzito ni $w_{e_1} / w_{e_0} < \beta$ (ambapo $\beta$ ni wastani wa kati kwa kila tabaka wakati wa urekebishaji). Kwenye modeli yenye punje kubwa `Mixtral-8x7B` kwa kubakiza r = 4 kati ya wataalamu 8, `NAEE` hupunguza matumizi ya kumbukumbu hadi 46,879 MB, hushinda upunguzaji uliopangwa wa 2:4 `Wanda` (alama 59.57 dhidi ya 57.51) na huongeza kasi ya ubashiri kwa mara 1.27 (1.33× pamoja na urukaji badilifu kwenye `Mixtral-8x7B-Instruct`). Hata hivyo, katika makundi yenye punje ndogo (E = 60–128), utafutaji kamili hauwezekani kikombinatoria. Kikwazo hiki huondolewa na utafutaji wa kijenetiki wa matabaka mengi katika dirisha la matabaka $T$ (`KT-Receptive Field`), uboreshaji wa haraka wa mteremko bila vigezo vya adhabu kwa ukiukaji wa bajeti `RCO` (unaoshinda utafutaji wa mageuzi wa saa 5.8 wa `EvoESAP` ndani ya dakika 10 pekee kwenye `OLMoE-1B-7B` kwa faida ya +2.7 pointi za asilimia ndani ya hatua 300) na mbinu ya **ulegevu endelevu `OptEP`** (Zhu, Mazumder et al., chapisho la awali `arXiv:2610.27123`, Oktoba 2026).

Katika `OptEP`, viashiria vya jozi (binary) vya kubakiza wataalamu $z_e \in \{0, 1\}$ ($\sum_{e \in \mathcal{E}} z_e = s$) hulegezwa kuwa vigezo endelevu vinavyotofautishika ndani ya mbadala laini wa towe la tabaka pamoja na usawazishaji upya wa uzito amilifu $\pi_e(x; \mathbf{z}) = \frac{z_e a_e(x)}{\sum_{j \in T_K(a(x) \odot \mathbf{z})} z_j a_j(x)}$, ambapo wataalamu wa pamoja (kwa mfano, katika `GLM-4.5-Air`) huhifadhiwa bila kuguswa, na toleo lenye uzito kwa tokeni `OptEP (w)` huongeza uzito wa tokeni zinazopita kupitia wataalamu wanaowashwa mara chache. Baada ya kugawanya kinyago $\mathbf{z}$ katika thamani kamili chini ya bajeti thabiti $s$, hatua ya mfululizo kwa kila tabaka ya **usasishaji wa ujenzi upya wa uzito wa wataalamu waliosalia (`EWU`, Expert Weight Updates)** hutekelezwa huku kielekezaji kikiwa kimegandishwa pamoja na udhibiti wa $L_2$ ukilinganishwa na matriki zilizofunzwa awali $\theta_e$:

$\min_{\mathbf{\Theta}'} \; \frac{1}{2M} \sum_{m=1}^{M} \frac{1}{T_m} \sum_{n=1}^{T_m} \left\| y\!\left(x_n^{(m)}\right) - \hat{y}^{(K)}\!\left(x_n^{(m)};\, \mathbf{z}, \mathbf{\Theta}'\right) \right\|_2^{\alpha} + \lambda \sum_{e:\, z_e = 1} \|\theta'_e - \theta_e\|_F^2$

Mchanganyiko wa `OptEP + EWU` huinua kwa kiasi kikubwa kiwango cha ubanaji unaokubalika: `Qwen3-235B-A22B` huhifadhi **97%** ya ubora wake wa awali kwenye kipimo cha hisabati baada ya kuondoa 75% ya wataalamu, na kwenye `Qwen3-30B-A3B` kwa kubakiza wataalamu 32 pekee kati ya 128 usahihi kwenye `MATH-500` hufikia **90.20%** ikilinganishwa na **76.07%** ya `REAP`, **31.73%** ya `EASY-EP`, **1.40%** ya uteuzi wa marudio na **1.33%** ya uunganishaji wa `M-SMoE`. Katika hali ambazo hatua ya urekebishaji unaosimamiwa (SFT) inapatikana *kabla* ya ubanaji, mfumo wa `LORE` (`arXiv:2612.15200`, Desemba 2026) huizoesha modeli kwa makusudi kutegemea idadi ndogo ya wataalamu tayari wakati wa SFT, na hivyo kufanya mitandao midogo itakayokatwa iweze kubadilishwa kiutendaji mapema.

Wakati uzito wa wataalamu waliosalia unahitaji kuachwa bila kubadilika kabisa (kwa mfano, kwa ajili ya kuhifadhi baiti kwa baiti tensa ambazo tayari zimefanyiwa quantisation), uteuzi shirikishi hujengwa juu ya uhifadhi wa jiometri ya tabaka au ugawaji wa thamani kwa nadharia ya michezo. Mbinu za `PEEP` na `DCEP` (`arXiv:2610.41236`, Oktoba 2026) hupunguza kwa pupa (greedily) mkengeuko wa kimuundo kutoka kwenye kundi kamili: `PEEP` huongeza hadi kiwango cha juu nishati ya makadirio yenye uzito $\Delta_{\text{PEEP}}(j) = q_j^\top C^{(l)} q_j$ ya baki la kiorthogonali la kizio $q_j \propto (I - Q Q^\top)\mu_j^{(l)}$ kwenye matriki ya Gram $C^{(l)} = (W^{(l)})^\top \operatorname{diag}(w^{(l)}) W^{(l)}$, ilhali `DCEP` hukadiria matowe ya wataalamu kwa usambazaji wa Gaussian wa mshazari $\mathcal{N}(\mu_i^{(l)}, \operatorname{diag}(\sigma_i^{(l)})^2)$ na huchagua medoidi katika kipimo cha mraba wa umbali wa 2-Wasserstein $d_{i,j}^{(l)} = \|\mu_i^{(l)} - \mu_j^{(l)}\|_2^2 + \|\sigma_i^{(l)} - \sigma_j^{(l)}\|_2^2$, zikishinda mbinu za daraja la kwanza wakati wa kubakiza 75% na 50% ya wataalamu kwenye `DeepSeek-V2-Lite` na `Qwen3-30B-A3B`. Kigezo kinachofanana kwa dhana cha D-bora `DO-ACP` (Kim et al., NeurIPS 2026 Oral) huongeza hadi kiwango cha juu logaritimi ya determinanti ya matriki ya Gram ya wataalamu iliyopimwa uzito kwa umuhimu, kikiwa na uhakikisho wa kimahesabu wa uteuzi wa pupa wa submodular na kuzuia uchaguzi wa wataalamu wanaojirudia. Kwa upande wake, mfumo wa `SHAPE` (`arXiv:2606.09886`, Juni 2026) huunda kila seti iliyowashwa ya Top-$k$ $A_j \subset \mathcal{N}_l$ kwenye mkondo wa urekebishaji kama muungano wa wachezaji na hukadiria vekta ya Shapley $\phi_i^{t,l}$ kwa kutumia ukweli kwamba idadi ya miungano inayoshuhudiwa kihalisi ni $J \ll \binom{N}{k}$. Baada ya kutupa makadirio hasi yenye kelele $\phi_i^{t,l} \leftarrow \max(\phi_i^{t,l}, 0)$, `SHAPE` hutumia mbinu ya mgawanyo wa nusu (bisection) kupata kizingiti cha kimataifa cha ufunikaji wa ubora $\alpha \in (0, 1]$ ili katika kila tabaka seti ndogo ya kiwango cha chini ibakize sehemu $\alpha$ ya jumla ya uzito wa Shapley ($\sum_{i \in S_{t,l}^*} \phi_i^{t,l} \ge \alpha T_{t,l}$), jambo linalowezesha kuondoa hadi 40% ya wataalamu bila mafunzo ya ziada pamoja na upotevu mdogo sana unaoweza kupuuzwa kwenye kazi za kufikiri kimantiki.

### 2.4. Uelekezaji Wenye Mtawanyiko Mkubwa (Overdispersed), Bajeti za Kila Tabaka na Viendeshaji Mseto vya Ubadilishaji

Mwenendo wa algorithimu za upogoaji hubadilika kimsingi katika **modeli zenye mtawanyiko mkubwa (overdispersed models)** (`gpt-oss-20B`, iliyofunzwa kwa kigezo cha juu cha usawazishaji $\lambda_{\text{aux}} = 0.9$), ambapo entropia ya kimataifa ya usambazaji wa tokeni huzidi 82% katika matabaka yote tofauti na `Mixtral-8x7B` ($\lambda_{\text{aux}} \approx 0.001$), ambapo entropia hupungua kutoka ~80% katika matabaka ya awali hadi 64–68% kadiri utaalamu unavyoongezeka na kina. Naphade (`MESA`, chapisho la awali `arXiv:2609.04453`, Septemba 2026) alionyesha kuwa katika hali yenye mtawanyiko mkubwa, tathmini ya kawaida kupitia perplexity haitoi taarifa za kuaminika: uondoaji wa nasibu wa 25% ya wataalamu kwenye `gpt-oss-20B` hutoa perplexity *ndogo zaidi* ya `WikiText-2` (40.95 — chini kuliko modeli isiyoguswa kutokana na kunolewa kwa usambazaji katika utaratibu wa TopK-kisha-Softmax), lakini huporomosha usahihi wa hisabati ya olimpiki `AIME'25` kutoka 76.67% hadi 33.33%. Wakati huohuo, uwastani wa kimataifa wa umuhimu katika urekebishaji mchanganyiko huzima ishara ndogo dhaifu za nyanja maalumu, na kusababisha upotovu mkubwa: `REAP` huhifadhi `AIME'25` (73.33%), lakini hupoteza ~18 pointi za asilimia kwenye kipimo cha sayansi `GPQA` (47.72% dhidi ya 64.47% ya msingi), ilhali uhifadhi sawia wa uzito wa kielekezaji `RM-Uniform` hudumisha `MMLU` (80.31%), lakini huangusha `AIME'25` hadi 46.67%. Algorithimu ya minimax `MESA` huondoa kasoro hii bila mafunzo ya ziada kwa kuchambua uzito wa uelekezaji kwa kila nyanja binafsi na kuongeza mara kwa mara kwa hatua inayopungua alama za wataalamu wa nyanja inayopata hasara kubwa zaidi ya uwiano wa uzito wa uelekezaji, na hivyo kuishinda `REAP` kwenye vipimo 7 kati ya 11 na kuinua matokeo ya `GSM8K` hadi **92.87%** (+4.01 pointi za asilimia juu ya modeli isiyoguswa).

Akiba kubwa ya usahihi hupatikana kwa kuacha kuondoa idadi sawa ya wataalamu katika kila tabaka na badala yake kutumia **bajeti badilifu za kila tabaka** (`DiEP`, `C-Prune`, `SPARE`, `NeuronMoE`, `DPMA`). Mbinu ya `SPARE` (`arXiv:2610.29662`, Oktoba 2026) hupima entropia ya wastani kwa tokeni ya usambazaji amilifu wa Top-$K$ wa tabaka $\bar{H}_l = \mathbb{E}_x[-\sum_{j \in T_l(x)} g_{l,j}(x) \log g_{l,j}(x)]$ na kipengele cha kufifia kwa misukosuko katika vitalu vinavyofuata $\varphi_{\text{stab}}^{(l)} = \exp(-\beta \sum_{k=l+1}^{L-1}(1 - c_k))$ (ambapo $c_k$ ni wastani wa ufanano wa kosini wa ingizo na towe la tabaka $k$, $\beta = 0.6$): matabaka yenye entropia kubwa husambaza uzito kwa usawa kati ya wataalamu amilifu na huvumilia kwa urahisi zaidi uondoaji wa mitandao midogo kuliko matabaka yenye entropia ndogo yaliyo na utaalamu mkali. Kugawa viwango vya uondoaji kwa kila tabaka kwa uwiano wa $W_l = R_l^{2.0} \varphi_{\text{stab}}^{(l)}$ kupitia mgawanyo wa nusu (bisection) katika upogoaji wa 50% huongeza wastani wa usahihi katika kazi 8 kwenye `Qwen3-30B-A3B` kutoka 57.2% hadi **63.8%** (+6.6 pointi za asilimia), na kwenye `DeepSeek-R1` huinua alama ya wastani ya hisabati, msimbo na sayansi kutoka 80.1 hadi **82.8** ikilinganishwa na kiwango cha msingi cha 83.4. Katika kazi ya upanuzi wa lugha nyingi, mbinu ya `NeuronMoE` (Li na Yanaka, EACL 2026) hukadiria idadi ya niuroni maalumu za lugha zenye wastani wa usahihi wa uwashaji $AP(n, l) > 0.5$ na hugundua usambazaji wenye umbo la U kulingana na kina (niuroni 342 za kipekee katika tabaka la ingizo $L_0$, 111–238 katika matabaka ya towe $L_{21}\text{–}L_{27}$ na niuroni 7 pekee katika matabaka ya kati $L_7$ na $L_{10}$), jambo linalowezesha kupunguza idadi ya wataalamu wanaotengwa kwenye `Llama-3.2-3B` na `Qwen-1.5-1.8B` kwa **41.7–50.0%** huku tofauti kwenye `MMLU` ikiwa 0.1–0.4% pekee (pamoja na kushuka kwa wastani kwa 2.0–2.5% kwenye `ARC-Challenge` kutokana na ubanaji wa matabaka ya kati).

Mwishoni mwa mwaka 2026, upogoaji, uunganishaji na ubadilishaji wa nafasi za uelekezaji zilizoondolewa viliunganishwa katika miundo mmoja ya uboreshaji na miundo ya utoaji huduma (serving) (mnamo Oktoba 2026, mpangilio rasmi wa checkpoint kwa ajili ya upogoaji wa REAP na «wataalamu wapya» mbadala uliongezwa kwenye zana za ubanaji za `vLLM`). Mfumo wa `PRIME` (`arXiv:2610.13982`) hugeuza uteuzi wa majukumu ya wataalamu wote wa tabaka kuwa tatizo la kimataifa la upangaji wa mstari wa namba kamili (ILP) $\min \sum_{i,j=1}^N f_i D_{ij} x_{ij} + \lambda \sum_{i=1}^N f_i y_i$ chini ya masharti ya ukamilifu wa ugawaji $\sum_{j=1}^N x_{ij} + y_i = 1$, uhalali wa vituo (centroids) $x_{ij} \le z_j \le 1 - y_j$, $x_{jj} = z_j$ na bajeti $\sum_{j=1}^N z_j = K$, ukibakiza kwa wakati mmoja wataalamu wenye marudio ya juu kama vituo, kuunganisha majirani walio karibu kiutendaji na kuondoa thamani za nje zilizojitenga. Mbinu inayotofautishika ya `DPMA` (`arXiv:2611.27759`) hufunza kwenye mifano 32 ya `C4` vipengele vya uwepo $\rho_i \in [0, 1]$, ufyonzaji wa mlango $\alpha_e \in [0, 1]$ na uunganishaji wa vigezo $\beta_e \in \mathbb{R}$, ikibadilisha jozi ya mtaalamu aliyesalia na anayeondolewa kwa mchango $(G_r(x) + \alpha_e G_e(x)) E_r(x; \theta_r + \beta_e(\theta_e - \theta_r))$ chini ya bajeti ya kimataifa kati ya matabaka na kufikia usahihi wa 51.5% kwenye MCQA kwa ubanaji wa 75% wa `Qwen3-30B-A3B` dhidi ya 44.8% kwa mbinu bora ya msingi.

Katika uchambuzi wa viendeshaji vya ubadilishaji wa nafasi iliyoondolewa (`arXiv:2610.41366` na `ConMoE` `arXiv:2605.29350`), ilibainika kuwa kuweka vekta ya wastani isiyobadilika $g_i \mu_i$ (`MoNE`) huhifadhi 92–97% ya usahihi kwenye MCQA katika upogoaji wa 25%, lakini huporomosha uzalishaji wa msimbo (`HumanEval`/`MBPP`) hadi 0–17%. Kuongeza kwenye thamani hiyo isiyobadilika mwitikio wa mstari wa daraja la chini uliofungwa `Tilted Novice` (`Tilt`: $g_i[\mu_i + U_i \operatorname{clip}(V_i(x - \bar{x}_i))]$, unaohitaji katika daraja r = 32 asilimia 1.24–1.82% pekee ya vigezo vya modeli iliyobanwa) hutoa +3.45 pointi za asilimia juu ya thamani isiyobadilika kwenye `OLMoE` na +1.37 pointi za asilimia kwenye `Moonlight` katika upogoaji wa 50%, ilhali kugawa upya nafasi ya mtaalamu aliyeondolewa kwa mfano wa awali aliyesalia ulio karibu zaidi kwa kosa la mraba lililopimwa uzito `ConMoE` ($\pi_l^{\text{func}}(e) \in \arg\min_{p \in C_l} \mathbb{E}[g_{l,e}(h)^2 \|E_{l,e}(h) - E_{l,p}(h)\|_2^2]$ pamoja na ukaguzi wa makubaliano kwenye mikunjo miwili ya urekebishaji) huku kielekezaji kikibaki bila kubadilika huboresha makundi ya `Frequency` kwa +4.73 pointi za asilimia na makundi ya `REAP` kwa +1.75 pointi za asilimia. Katika uondoaji mkali wa 75% ya wataalamu kutoka modeli za kufikiri kimantiki za biti 2 na biti 4 (`Ornith-1.5-122B`, `Qwen3.8-Flash-Next` ikiwa na wataalamu 512 → 128, `Laguna-S-2.1`, chapisho la awali `arXiv:2611.20419`), kasoro mahususi ya **kujirudia neno kwa neno kwa minyororo ya kufikiri kimantiki** iligunduliwa (mirudio 44 kati ya kazi 120 kwenye `LiveCodeBench` chini ya kikomo cha tokeni elfu 16 dhidi ya 0 kwenye modeli ya biti 2 isiyokatwa); urekebishaji wa kila tabaka wa adapta ya daraja la 8 kwa wataalamu waliosalia ukichanganywa na kurejesha wataalamu 2 pekee kwa kila tabaka na sera ya kuanzisha upya pale marudio yanapogunduliwa huongeza idadi ya kazi zilizotatuliwa kwenye `Qwen3.8-Flash-Next` kutoka 63/130 hadi **109/130** (+35.4 pointi za asilimia, $p < 0.001$). Hatimaye, iwapo kundi zima linabaki kwenye kumbukumbu na lengo ni kuongeza kasi ya ubashiri, ukaguzi wa ukataji badilifu wa idadi ya wataalamu amilifu kwenye familia 9 zenye punje ndogo (`arXiv:2609.25809`) unaonyesha kuwa upunguzaji sawia wa $K$ kwa takriban thuluthi moja (`FIXED-K`, kwa mfano 8 → 6 kwenye `Qwen3-30B-A3B` au 10 → 7 kwenye `Qwen3-Next-80B`) huhifadhi kwa wastani **98.8%** ya ubora wa msingi huku ukiharakisha usimbaji (decoding) kwa **mara 1.2–1.7**, na kanuni badilifu kwa tokeni (`DYNROUTE`, `BAN`, `DIEP`) hutoa faida inayoonekana (+2.26...+2.98 pointi za asilimia) tu wakati bajeti amilifu inapopunguzwa kwa ukali (8 → 3 au 6 → 2).
## Sura ya 3. Uhamishaji wa Wataalamu katika Usanifu Fanani na Usiofanani

### 3.1. Upandikizaji Fanani na Uunganishaji wa MoE za Kimoduli (Dense/MoE → MoE)

Uhamishaji wa moduli za wataalamu hugawanywa katika hali tatu za kiusanifu kulingana na ulinganifu wa vipimo vya tabaka lililofichwa, asili ya uzito, na topolojia lengwa: uunganishaji fanani wa wafadhili kadhaa waliobobea katika mfumo mmoja wa MoE, ubadilishaji wa modeli adimu kuwa transformer mnene inayolingana kwa upana amilifu, na usafirishaji usiofanani wa kuvuka usanifu kati ya modeli zenye upana, kina, na kutokuwa na mstari tofauti.

Wakati vipimo vilivyofichwa ($d_A = d_B$) na topolojia ya tabaka vinapolingana, mbinu nne zilizothibitishwa za uhamishaji fanani hutumika. Uunganishaji usiohitaji mafunzo wa `FrankenMoE` katika zana za `MergeKit` (`mergekit-moe`, Goddard na wenzake, Arcee AI, 2025) hutoa matriki za FFN kutoka katika modeli nene kadhaa zilizobobea katika nyanja maalum zenye usanifu unaofanana (kwa mfano, `BioMistral-7B` ya kitabibu, na marekebisho ya msimbo na mazungumzo ya `Mistral-7B`), huziweka katika nafasi sambamba za wataalamu, huku ukiazima tabaka za umakini wa kibinafsi, urekebishaji wa kawaida, na upachikaji wa tokeni kutoka kwa modeli moja ya msingi ya mfadhili (`base_model`). Shukrani kwa upakiaji mvivu wa tensa nje ya kiini (*out-of-core execution*), uunganishaji huo hupanuka hadi modeli za 70B+ kwenye CPU yenye RAM ya GB 64 bila GPU, hata hivyo huzidi modeli za awali zinazounda pale tu masharti matatu yanapotimizwa: wataalamu lazima watofautiane kimaana katika ubobezi wao (kuunganisha modeli zilizofunzwa zaidi kwenye data zinazoingiliana hukuza tu matumizi ya kumbukumbu mara dufu), mtiririko wa data za kuingiza lazima uwe mchanganyiko, na kipanga njia cha kiheuristiki lazima kiwe sahihi vya kutosha.

Wakati wafadhili wanapopatikana kwa mafunzo ya ziada ya kujitegemea kutoka kwenye kituo cha ukaguzi cha msingi cha pamoja $\theta_0$ kwenye mikusanyo tofauti ya maandishi, uwiano wa juu zaidi wa uwakilishi hutolewa na mfumo wa **Branch-Train-MiX (`BTX`)**, uliopanuliwa kwa upangaji njia katika ngazi ya makadirio mahususi ya ndani (`gate_proj`, `up_proj`, `down_proj`) ndani ya mfumo huria wa `MixtureKit` (MBZUAI, ACL 2026). Katika `BTX` ya kawaida, vitalu vya FFN vya nakala huunda hifadhi ya wataalamu, ilhali tabaka zisizo za wataalamu (umakini na upachikaji) huunganishwa kwa wastani rahisi wa kihesabu, jambo linalosababisha muingiliano haribifu wa vigezo. Kubadilisha wastani rahisi wa kiunzi kisicho cha wataalamu kwa algoriti za kudhibiti migongano `TIES-Merging` (kufanya sifuri vipengele vyenye ukubwa mdogo wa vekta ya kazi $\tau_i = \theta_i - \theta_0$, kuchagua ishara inayotawala na kufanya wastani usioingiliana wa thamani zinazokubaliana) au `DARE` (kuacha kwa nasibu sehemu ya vigezo pamoja na ukadiliaji $\tilde{\tau}_i = \tau_i / (1 - p_{\text{drop}})$) huongeza usahihi wa wastani wa modeli ya MoE iliyounganishwa ukilinganisha na `BTX` kwa **6.94%** (`TIES`) na **9.72%** (`DARE`), huku pia ikiongeza uwiano wa tokeni za hisabati (`GSM8K`, `MATH`) zinazoelekezwa na kipanga njia kwa mtaalamu husika wa hisabati.

Ikiwa modeli wafadhili zimetawanyika katika mabonde ya mbali ya uboreshaji na muunganisho wowote wa tabaka zao za umakini huharibu mshikamano, mpango wa **Branch-Train-Stitch (`BTS`)** kutoka `MixtureKit` hutumika: kitovu cha msingi na modeli zote za wataalamu hubaki zimegandishwa kikamilifu, na baada ya muda uliowekwa wa tabaka (`stitch_freq`) moduli nyepesi zinazoweza kufunzwa za ushonaji (`StitchLayers`) huingizwa, ambapo mtiririko kutoka kwa wataalamu kwenda kwenye kitovu hupimwa uzito kwa lango la Softmax kulingana na hali ya kitovu, na mtiririko wa kurudi kutoka kwenye kitovu kwenda kwa wataalamu hudhibitiwa kwa lango la sigmoidi. Kwa kuongeza idadi ya wataalamu ndani ya modeli ya MoE ambayo tayari imefunzwa wakati wa mafunzo ya awali yanayoendelea (CPT), kiendeshaji cha `Expert Upcycling` (`arXiv:2604.19835`) hutumia makadirio ya manufaa ya gradient $g_e = \nabla_{w_e}\mathcal{L}$ ili kunakili kwa njia isiyo sawa wataalamu muhimu zaidi: wakati wa kupanua modeli kutoka vigezo 7B hadi 13B, hatua hii huokoa ~32% ya saa za GPU ukilinganisha na mafunzo ya ukubwa usiobadilika (na ~67% ukilinganisha na mafunzo kuanzia sifuri), ikiharakisha kuziba pengo la ubora kwa zaidi ya mara tatu ikilinganishwa na urudufishaji ulio sawa. Ikiwa wakati wa upandikizaji wa mtaalamu mpya kunahitajika mvurugiko wa sifuri kamili wa matokeo ya modeli wakati wa kuingizwa (kwa mfano, katika mafunzo endelevu au upandikizaji wa mtaalamu wa vitendo vya mwitikio `LIFT`), nadharia ya kuhifadhi utendakazi ya `Gate-FP` (`arXiv:2607.14571`) huanzisha nafasi mpya ya mtaalamu ikiwa na kipimo cha sifuri cha lango (`expert-gate = 0`), ikihakikisha $\Delta A \approx 0$ katika hatua ya upanuzi (+0.20 PPL katika ukuaji wa MoE 706M → 2.5B). Kwa kuhamisha majedwali ya nje ya kumbukumbu ya masharti ya `Engram` kati ya modeli tofauti (`arXiv:2608.17050`), jedwali la hashi lililogandishwa huhamishwa bila kuandikwa upya, na kwa upande wa mpokeaji katika tabaka la 2 na la 10 kisomaji chenye matawi manne (R = 4) kilicho na makadirio ya pamoja ya thamani hufunzwa, kikifikia alama 38.8 kwenye kazi 5 za QA.

### 3.2. Ubadilishaji wa Mielekeo Miwili wa MoE ↔ Dense: Uchimbaji wa Mitandao Midogo Minene na Upcycling Adimu

Kwenye majukwaa lengwa ambapo upangaji njia unaobadilika na ukusanyaji adimu wa kumbukumbu hupunguza matumizi ya maunzi, kuna uhitaji wa uhamishaji wa maarifa kutoka kwa mwalimu wa MoE kwenda kwa **transformer mnene wa kawaida (MoE-to-Dense)** yenye upana wa FFN ulio sawa na upana amilifu wa MoE kwa kila tokeni $d_{\text{dense}} = k \cdot d_{\text{expert}}$. Utafiti wa kina wa Kim na wenzake (NeurIPS 2026 Oral, `arXiv:2605.28207`, usanidi 350 kwenye `Qwen3-30B-A3B`, `DeepSeek-V2-Lite` na `GPT-OSS-20B`) ulibainisha itifaki bora ya hatua tano ya ubadilishaji huo:

- **Tathmini ya umuhimu na utofauti**: wataalamu wote $E$ wa kila tabaka hutathminiwa kwa kigezo cha `DO-ACP` (uchaguzi wa kipimo cha uteuzi ndio sababu kuu inayotawala na hutoa tofauti ya **pointi za asilimia 5.7** za usahihi wa wastani kwenye `Qwen3-30B-A3B`, ilhali mbinu ya upangaji makundi hubadilisha matokeo kwa ~pointi 1 ya asilimia pekee).
- **Uteuzi halisi bila kuunganisha ($K = k$)**: katika usanifu wote watatu, uteuzi wa moja kwa moja wa wataalamu $k$ kamili huku mitandao midogo iliyosalia $E - k$ ikitupiliwa mbali kabisa hushinda wastani wa makundi wa uzito (`MC-SMoE`, `HC-SMoE`), ukitoa kwenye `Qwen3-30B-A3B` kabla ya unereko **43.41%** za usahihi wa wastani dhidi ya **36.31%** kwa vipimo vya `MC-SMoE` na **37.52%** kwa `HC-SMoE`.
- **Uunganishaji wa kimatriki kwa vitalu**: uzito wa wataalamu $k$ waliochaguliwa huunganishwa kando ya mhimili wa kati kuwa kitalu cha kawaida kinene cha SwiGLU chenye upana $d_{\text{dense}}$ (6144 = 3.0d kwa `Qwen3-30B-A3B`, 11520 = 4.0d kwa `GPT-OSS-20B`, 8448 ≈ 4.1d kwa `DeepSeek-V2-Lite`):

$W_{\text{gate}}^{\text{dense}} = \begin{bmatrix} W_{\text{gate}}^{(e_1)} \\ \vdots \\ W_{\text{gate}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{(k d_{\text{expert}}) \times d}, \quad W_{\text{up}}^{\text{dense}} = \begin{bmatrix} W_{\text{up}}^{(e_1)} \\ \vdots \\ W_{\text{up}}^{(e_k)} \end{bmatrix}, \quad W_{\text{down}}^{\text{dense}} = \begin{bmatrix} \gamma_1 W_{\text{down}}^{(e_1)}, \dots, \gamma_k W_{\text{down}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{d \times (k d_{\text{expert}})}$

- **Ukadiliaji wa makadirio ya matokeo**: matriki $W_{\text{down}}^{(e_j)}$ huzidishwa kwa vizidishi $\gamma_j$ (vilivyo sawa au vinavyolingana na ukubwa wa wastani wa lango kwa mwalimu) ili kuhifadhi kiwango cha uamsho wa matokeo.
- **Unereko wa moja kwa moja wa KL**: urekebishaji wa mwisho wa mwanafunzi mnene aliyepatikana (~vigezo 3B) kutoka kwa mwalimu wa MoE kwenye bajeti ya tokeni ~bilioni 4 huzidi upunguzaji mnene wa kimuundo `Dense-to-Dense` (`Minitron`, `Qwen3-32B → 3.4B`) kwa **+6.3 pointi za asilimia** za usahihi wa wastani huku ukiharakisha muda wa mafunzo mara **1.6**, na hutoa nyongeza ya +13.3 pointi za asilimia (`Qwen3`), +12.1 pointi za asilimia (`DeepSeek-V2-Lite`) na +3.7 pointi za asilimia (`GPT-OSS-20B`) juu ya kumfunza mwanafunzi kutoka uanzishaji wa nasibu. Iwapo inahitajika kutenga kiini cha pamoja kinene ndani ya modeli ya MoE yenyewe bila kuacha upangaji njia, mbinu ya `$D^2$-MoE` (`arXiv:2502.17298`) huunda msingi wa pamoja $W_{\text{base}}$ kwa muunganisho uliopimwa uzito kwa matriki ya Fisher pamoja na upunguzaji kimuundo nusu-badilifu, na hukandamiza mabaki binafsi ya wataalamu $\Delta W_i = W_i - W_{\text{base}}$ kwa SVD iliyokatwa yenye marekebisho ya takwimu za uamsho wa kuingiza, ikifikia hadi 80% ya ukandamizaji wa `Mixtral-8x7B` (vigezo 9.33B, GB 17.3 za VRAM, tokeni 313.29/s), huku mbinu ya `Twin-Merging` ikikandamiza tofauti za kipekee za kazi kwa mtengano wa SVD hadi daraja r = 1.

Ubadilishaji wa kinyume — **upcycling adimu (Dense → MoE)** — huanzisha MoE kutoka kwenye kituo cha ukaguzi kinene kilichofunzwa kwa kunakili sehemu (kwa kawaida nusu, hasa tabaka za baadaye au zinazopokezana) za tabaka za FFN katika nakala $E$ huku ikihamisha tabaka za umakini, urekebishaji wa kawaida, na hali ya kiboreshaji (jambo ambalo huharakisha kwa uthabiti mshikamano katika modeli za picha). Kwenye `T5-Base` na `T5-Large`, upcycling yenye wataalamu 32 na kipengele cha uwezo C = 2 hutoa alama +1.5...+2.0 kwenye `SuperGLUE` kwa 46–55% ya bajeti ya awali ya mafunzo ya awali, ilhali MoE kuanzia sifuri huhitaji ≥120% ya bajeti ili kulingana kwa ubora. Wakati wa kubadilisha modeli mnene kuwa MoE ya *chembe ndogo* (`NVIDIA`, `arXiv:2410.07524`), ambapo $d_{\text{expert}} < d_{\text{ff,dense}}$, FFN mnene hukatwa kando ya mhimili wa kati katika vipande $G$, kila kipande hurudufishwa mara $E$, na kipanga njia huanzishwa kwa mbinu ya **makundi pepe (`Virtual Group Initialization`)**, inayohakikisha kuingia kwa nakala moja kamili ya kila kipande ndani ya Top-$K$ katika hatua ya kwanza. Ili kuharakisha ubobezi wa nakala hizo, katika miaka ya 2025–2026 kumependekezwa uanzishaji wa kipanga njia kwa uwakilishi wa kimuktadha (`TRSU`/`CRSU` kwenye `Llama-2-7B`, COLING 2025, inayotoa +2.1 pointi za asilimia juu ya upcycling ya msingi), uboreshaji wa awali wa vekta za njia kwenye 1% ya data kulingana na vituo vya ukaguzi vya kati (`UpIT`), utengaji wa wataalamu wa ndani kulingana na mifumo ya uamsho wa GLU bila mafunzo (`ExpertWeaver`), na upanuzi wa kuhifadhi hali hadi vigezo 120B na wataalamu 460 (`Drop-Upcycling + TQP`, `arXiv:2606.07404`), ambapo wataalamu wa msingi wamekwantizishwa kwa algoriti ya `TurboQuant`, na hali za kiboreshaji huhifadhiwa tu kwa vigezo 2.26B vya adapta za daraja la chini, ikipunguza kumbukumbu ya kiboreshaji cha njia ya wataalamu mara 45.

### 3.3. Uhamishaji Usiofanani wa Kuvuka Usanifu Wakati Vipimo Havilingani

Wakati modeli mfadhili $A$ na modeli mpokeaji $B$ zinapotoka katika familia tofauti za usanifu na kutofautiana kwa upana wa tabaka ($d_{\text{in},A} \neq d_{\text{in},B}$, $d_{\text{out},A} \neq d_{\text{out},B}$) au kina ($L_A \neq L_B$), unakili wa moja kwa moja, uongezaji wa sifuri, au uhamishaji wa kijuujuu kupitia matriki za kinyume-bandia za Gram za uamsho $(H_{\text{in},B}^\top H_{\text{in},B})^\dagger$ husababisha kutokuwa na utulivu wa kimahesabu na mlipuko wa kawaida kutokana na hali mbaya ya masharti ya kovariensi za hali zilizofichwa.

Suluhu thabiti la kijiometri kwa tatizo la uhamishaji wa nyongeza ya mtaalamu $\tau_A = \theta_{\text{ft},A} - \theta_A \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{in},A}}$ hutolewa na mbinu ya **usafirishaji wa kiothogonali wa Procrustes `THESEUS`** (Rinaldi na wenzake, nakala ya awali `arXiv:2602.12952v3`, Julai 2026). Kwenye tokeni $M$ za pamoja za urekebishaji (wakati urefu wa mfuatano unapotofautiana $L_A \neq L_B$, ukadiriaji wa kati wa bilinia kando ya mhimili wa urefu hutumika), matriki za uamsho wa kuingiza na kutoa $H_{\text{in},A} \in \mathbb{R}^{M \times d_{\text{in},A}}$, $H_{\text{in},B} \in \mathbb{R}^{M \times d_{\text{in},B}}$ na $H_{\text{out},A}, H_{\text{out},B}$ hukusanywa. Mipangilio ya kusawazisha $T_{\text{in}} \in \mathbb{R}^{d_{\text{in},A} \times d_{\text{in},B}}$ na $T_{\text{out}} \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{out},B}}$ hupatikana kutokana na tatizo la Procrustes $\min_{T} \|H_A T - H_B\|_F^2$ chini ya sharti la nusu-othogonaliti kupitia mtengano mwembamba wa thamani za pekee (SVD) wa matriki za kovariensi-pishano:

$C_{\text{in}} = H_{\text{in},A}^\top H_{\text{in},B} = U_{\text{in}} \Sigma_{\text{in}} V_{\text{in}}^\top \implies T_{\text{in}} = U_{\text{in}} V_{\text{in}}^\top, \qquad C_{\text{out}} = H_{\text{out},A}^\top H_{\text{out},B} = U_{\text{out}} \Sigma_{\text{out}} V_{\text{out}}^\top \implies T_{\text{out}} = U_{\text{out}} V_{\text{out}}^\top$

Kulinganisha maumbo ya bilinia ya mabadiliko ya kiutendaji ya uamsho $\min_{\tau_B} \|H_{\text{in},A} \tau_A^\top H_{\text{out},A}^\top - H_{\text{in},B} \tau_B^\top H_{\text{out},B}^\top\|_F^2$ kwa kuingiza $H_B \approx H_A T$ husababisha kiendeshaji cha mabaki kuwa sifuri $E := \tau_A^\top - T_{\text{in}} \tau_B^\top T_{\text{out}}^\top = 0$, ambapo kanuni iliyofungwa ya usafirishaji kwenda kwenye nafasi ya vigezo vya modeli $B$ yenye kipimo $d_{\text{out},B} \times d_{\text{in},B}$ hufuata:

$\tau_B = T_{\text{out}}^\top \, \tau_A \, T_{\text{in}}, \qquad \theta_B^{\text{new}} = \theta_B + \alpha \tau_B$

Katika ufafanuzi ulio sawa wa vibainishi vilivyogeuzwa $\widetilde{T} = T^\top = V U^\top$ (kutoka kovariensi-pishano $H_B^\top H_A$), fomula huchukua umbo la $\tau_B = \widetilde{T}_{\text{out}} \tau_A \widetilde{T}_{\text{in}}^\top$. Wakati wa kuhamisha kutoka modeli nyembamba kwenda pana ($d_A \le d_B$), matriki $T_{\text{in}}$ na $T_{\text{out}}$ huwa na safu mlalo za othonomali ($T T^\top = I_{d_A}$), ambapo kwa sababu hiyo kawaida ya Frobenius ya sasisho huhifadhiwa kikamilifu ($\|\tau_B\|_F = \|\tau_A\|_F$), ilhali wakati wa kuhamisha kutoka modeli pana kwenda nyembamba ($d_A > d_B$, $T^\top T = I_{d_B}$), sasisho hukadiriwa kwa mgandamizo kwenye nafasi ndogo ya pamoja ($\|\tau_B\|_F \le \|\tau_A\|_F$) bila hatari ya mlipuko wa gradient au kawaida (imethibitishwa kwenye uhamishaji wa `ViT-B/16 → ViT-B/16+`, `ViT-B/16 → ViT-L/14` pamoja na ulinganishaji wa tabaka na `T5-3B → T5-Large`).

Kwa kuwa kovariensi-pishano ya mstari hainasi uhusiano usio wa mstari kati ya niuroni za familia zisizofanana, mbinu ya **`BDC-Merge`** (2026) hujenga kwenye uamsho wa urekebishaji matriki za umbali wa Kiuklidi zilizowekwa katikati $(B_Z)_{ab} = (D_Z)_{ab} - \bar{D}_{a\cdot} - \bar{D}_{\cdot b} + \bar{D}_{\cdot\cdot}$ na hukadiria uwiano wa umbali wa Brownian $\operatorname{BDCorr}(Z_1, Z_2) = \frac{\operatorname{tr}(B_{Z_1} B_{Z_2})}{\sqrt{\operatorname{tr}(B_{Z_1}^2)\operatorname{tr}(B_{Z_2}^2)}} \in [0, 1]$ kwa wakati mmoja katika ngazi ya mikondo mahususi ($Q_{\text{in}}^{\ell m}, Q_{\text{out}}^{\ell m}$) na katika ngazi ya tabaka zima ($P[\ell, m]$). Hii huruhusu kuunganisha bila mafunzo modeli zenye idadi na upana tofauti wa tabaka kwa fomula $W_{A,\text{fused}}^\ell = W_A^\ell + \alpha M_\ell \odot \left(\sum_{m=1}^M P[\ell, m] Q_{\text{out}}^{\ell m} W_B^m (Q_{\text{in}}^{\ell m})^\top - W_A^\ell\right)$. Sambamba na hilo, mbinu ya **`Transport and Merge`** (Cui na wenzake, `arXiv:2602.05495`, Februari 2026) hukokotoa ulinganifu kati ya tabaka na kati ya niuroni kupitia usafirishaji bora juu ya uamsho pamoja na urekebishaji wa hiari wa uzito wa msingi huku mabaki yaliyohamishwa yakiwa yamegandishwa. Katika usanifu wa mapendekezo wa kiviwanda wenye majedwali makubwa ya upachikaji, mfumo wa `CrossAdapt` (`arXiv:2602.01775`) huchanganya makadirio ya kiothogonali wakati wa kupanua vipimo ($d_S > d_T$) na mafunzo ya awamu mbili (kwanza kugandisha upachikaji uliohamishwa ili kuimarisha mitandao ya mwingiliano, kisha unereko pacha mtandaoni usio linganifu), ilhali ndani ya modeli moja `HyperMoE` (`arXiv:2402.12656`) huhamisha maarifa kutoka kwa wataalamu wasioamilishwa kupitia mtandao mkuu wa pamoja $h_\phi(z)$, unaozalisha adapta fupi ya kizingiti ($b \ll d$) ya mtaalamu wa masharti.

Kwa uingiliaji wa moja kwa moja wa kuvuka usanifu katika hali zilizofichwa wakati wa ubashiri (utafiti kwenye matriki ya walimu 5 `Llama-3-70B`, `Llama-3-8B`, `Mistral-7B`, `Gemma-2-9B`, `Granite-8B-Code` na wanafunzi 4 `Llama-3.2-1B`, `Qwen2.5-1.5B`, `Gemma-2-2B`, `Phi-3-Mini`, EMNLP 2026), makadirio ya afini ya ridge $\min_W \|H_S - H_T W\|_F^2 + \lambda \|W\|_F^2$ ($\lambda = 0.1$) hutumika juu ya uamsho uliosawazishwa kwa $L_2$ pamoja na kurejesha kawaida ya mtiririko wa mabaki ya mwanafunzi $h_{\text{final}} = (1 - \alpha) h_S + \alpha (\hat{h}_S \cdot \|h_S\|_2)$, ambayo hurekebisha kuanzia 14.0% hadi 50.0% ya makosa kwenye `TruthfulQA` ($R^2 \approx 0.50$) na kuanzia 8.5% hadi 43.3% kwenye `GSM8K` ($R^2 \approx 0.40$). Majaribio ya udhibiti wa uondoaji katika kazi hii yalifichua sifa tatu ngumu za kijiometri za nafasi fiche: kubadilisha udhibiti wa $L_2$ kwa $L_1$-Lasso adimu huporomosha $R^2$ hadi 0.014 (sifa zimesambazwa katika vekta nzima), mzunguko safi wa Procrustes bila ukadiliaji na vekta ya msogeo $b$ kwa uamsho ghafi hutoa $R^2$ hasi (-0.557 na -1.290), na uhamishaji wa matriki ya makadirio kati ya nyanja za maneno na hisabati hushindwa kabisa (wastani wa $R^2 = -3.83$ na $-1.73$), jambo linaloashiria othonaliti ya pande zote ya nafasi ndogo za nyanja hizo.

### 3.4. Upatanishi wa Kazi za Uamsho na Ukaguzi wa Uhamishaji wa Masharti wa Vigezo

Wakati wa kuhamisha mtaalamu kati ya modeli zenye kutokuwa na mstari tofauti — kwa mfano, kati ya kitalu cha kawaida cha matriki mbili $\operatorname{FFN}_{\text{GELU}}(x) = \operatorname{GELU}(x W_1^\top) W_2^\top$ na kitalu cha kisasa chenye lango cha matriki tatu cha SwiGLU $\operatorname{FFN}_{\text{SwiGLU}}(x) = (\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)) W_{\text{down}}^\top$ — hutokea kutolingana kwa kimuundo kwa mgawanyiko wa bilinia. Kama inavyoelezwa wazi katika uchambuzi wa mapitio ya mabadiliko ya kiusanifu (`arXiv:2608.30505`), upunguzaji wa jumla usiohitaji mafunzo wa SwiGLU ya bilinia ya matriki tatu kuwa FFN isiyo na lango ya matriki mbili bila kupoteza daraja bado ni tatizo la kisayansi lililo wazi. Hata hivyo, kwa jozi ya vitalu visivyo na lango `GELU ↔ SiLU` (au wakati wa uanzishaji wa tawi la lango), uhusiano kamili wa kialjebra kupitia makadirio ya sigmoidi ya `QuickGELU` ($\operatorname{GELU}(z) \approx z \sigma(1.702 z)$) unatumika: kwa kuwa $\operatorname{SiLU}(u) = u \sigma(u)$, usawa $z \sigma(\kappa z) \equiv \frac{1}{\kappa} \operatorname{SiLU}(\kappa z)$ ni kweli kwa $\kappa = 1.702$ (upunguzaji wa kimahesabu wa hitilafu ya mraba ya wastani kwenye kiingizo cha kawaida cha Gaussian $\mathcal{N}(0, 1)$ hutoa upeo wa $\kappa^* \approx 1.7123$ ikiwa na RMSE karibu 0.0069), jambo linaloruhusu kukokotoa upya uzito kwa ukadiliaji $W'_1 = \kappa W_1$, $W'_2 = \frac{1}{\kappa} W_2$. Katika kubadilisha uamsho laini wa `SiLU`/`GELU` kuwa `ReLU` au `Squared ReLU` za mstari-vipande kwa ajili ya kuruka nguzo za sifuri katika maunzi (`ReluLLaMA`, `ProSparse`), ubadilishaji wa moja kwa moja wa kazi huhitaji mafunzo ya awali yanayoendelea kwenye mamia ya mabilioni ya tokeni, kwa hivyo wakati wa uhamishaji wa baada ya mafunzo hupendelewa uwekaji katikati wa kitakwimu wa hali ya uamsho `SCAP` (unaofikia 48.5% ya uadimu wa FFN kwenye `Mistral-7B` kwa mkengeuko wa usahihi wa -1.5% bila mafunzo), uteuzi wa proksi wa mikondo wa hatua mbili uliokwantizishwa `Prox` (`arXiv:2607.27591`) au kufunika wataalamu wasiofanana katika adapta za makadirio za daraja la chini (`HMMoE`, `CoMoL`). Ndani ya tabaka za MoE zenyewe, udhibiti unaobadilika wa mwinuko wa lango kwa uhakika wa kipanga njia ($\kappa\text{-SwiGLU}$, `arXiv:2606.00761`) huongeza zaidi ubora wa mafunzo ya awali kwa alama +0.6...+1.0.

Mpaka muhimu wa matumizi ya mbinu zote za uhamishaji usiofanani uliainishwa na ukaguzi wa nadharia ya habari wa **uhamishaji wa vigezo unaotegemea mbebaji (`Carrier-Conditional Portability`)**, uliofanywa na Niu na wenzake (`arXiv:2612.06865`, Desemba 2026) kwenye njia sita za uhamishaji kwa kugawanya taarifa zinazopatikana katika ngazi za `P0` (vigezo tuli vya mfadhili pekee), `P1` (+ uamsho wa jozi), `P2` (+ tabia ya mwalimu) na `P3` (+ mifano lengwa). Waandishi walionyesha kuwa ongezeko chanya la bomba kamili ($\Delta_{\text{route}}^r > 0$) lenyewe halithibitishi uhamishaji wa maarifa kutoka kwenye vigezo vya mfadhili ($\Delta_{\text{src}}^r > 0$): katika ukaguzi wa kazi nne za `Qwen → Llama` (`HeteroFusion`), njia kamili iliboresha msingi kwa **+12.86 macro-F1**, hata hivyo kubadilisha mfadhili sahihi kwa adapta halali ya familia na daraja lilelile iliyofunzwa kwenye *kazi nyingine* kulitoa tofauti ya **+0.19 macro-F1** pekee (95% CI kuanzia -1.67 hadi +2.05), na katika uhamishaji tuli wa `P0` (`TransFusion` kwenye picha 1873 za `DTD` zilizosafishwa dhidi ya uvujaji) tofauti kati ya mfadhili sahihi `DTD` na mfadhili wa kigeni `EuroSAT` ilikuwa **-0.05%** (95% CI kuanzia -0.96 hadi +0.85). Utegemezi wenye maana kitakwimu kwa chanzo sahihi hujitokeza pale tu panapokuwa na uamsho wa jozi (`P1`) au matokeo ya mwalimu (`P2`), ambapo ikiwa kati ya jozi $n$ za mifano ya urekebishaji ni $m$ pekee zilizounganishwa kihalisi, operesheni ya kuweka katikati hudhoofisha matarajio ya kihesabu ya kovariensi-pishano kwa kizidishi $\alpha = \frac{m - 1}{n - 1}$ (na si $m/n$), ikiruhusu kurejesha nafasi ndogo zinazoongoza pale tu pengo la thamani za pekee lililodhoofika linapozidi hitilafu ya ukadiriaji. Hivyo basi, kiwango cha lazima cha uthibitishaji wa uhamishaji wowote wa wataalamu wa kuvuka usanifu ni jaribio la udhibiti la kubadilisha mfadhili kwa yule wa kazi isiyo husika (*matched wrong-task donor swap*) huku njia ikiwa imefungwa.
## Sura ya 4. Usawazishaji wa Uzito na Masafa ya Uanzishaji wa Wataalamu

### 4.1. Ulinganifu wa Mabadiliko ya Mpangilio wa SwiGLU, Usafirishaji Bora wa Sinkhorn na Udhibiti wa Migogoro ya Vigezo

Wakati wa kuunganisha wataalamu ndani ya tabaka la MoE au kuunganisha mtaalamu aliyehamishwa na moduli iliyopo, ukadiriaji wa wastani wa mstari wa moja kwa moja wa matriki $\bar{\theta} = \sum_i \omega_i \theta_i$ hukumbana na kizuizi cha nishati katika mandhari ya hasara kinachosababishwa na **ulinganifu wa mabadiliko ya mpangilio wa niuroni za kati**: kubadilisha mpangilio wa njia zilizofichwa zenye ukubwa wa $d_{\text{ff}}$ huzalisha mtandao ulio sawa kiutendaji katika nukta nyingine ya nafasi ya uzito. Ili kudhibiti mkaribiano au kuanguka kwa uwakilishi wa wataalamu wakati wa mafunzo na ukandamizaji, hutumika upangaji wa viini vilivyowekwa katikati (`Centered Kernel Alignment`, `CKA`): $\operatorname{CKA}(K, L) = \frac{\operatorname{tr}(K H L H)}{\sqrt{\operatorname{tr}(K H K H)\operatorname{tr}(L H L H)}}$ ikiwa na matriki ya uwekaji katikati $H_n = I_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$ (katika `SimSMoE`, kupunguza mfanano wa CKA kati ya wataalamu wenye kichwa cha makadirio chenye ukubwa wa $\sim N$ huzuia kuanguka kwa uwakilishi katika hatua ya mafunzo).

Katika mtaalamu wa SwiGLU mwenye matriki tatu, uzidishaji wa kipengele kwa kipengele $\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)$ huweka sharti kali la kimuundo kwenye kundi la ulinganifu: ubadilishaji kwa kutumia matriki ya mpangilio $P \in \Pi_{d_{\text{ff}}}$ ($P^\top P = P P^\top = I_{d_{\text{ff}}}$) huhifadhi matokeo ya mtaalamu bila kubadilika kwa kila $x \in \mathbb{R}^d$ pale tu na tu pale ambapo safu mlalo za matriki $W_{\text{gate}}$ na $W_{\text{up}}$ zinapangwa upya kwa **matriki ileile $P$**, na safu wima za matriki $W_{\text{down}}$ kwa matriki iliyopinduliwa $P^\top$:

$\widetilde{W}_{\text{gate}}^{(B)} = P W_{\text{gate}}^{(B)}, \qquad \widetilde{W}_{\text{up}}^{(B)} = P W_{\text{up}}^{(B)}, \qquad \widetilde{W}_{\text{down}}^{(B)} = W_{\text{down}}^{(B)} P^\top \implies E_{\widetilde{B}}(x) \equiv E_B(x)$Usawazishaji wa niuroni za mtaalamu $B$ kuhusiana na sentroidi tawala $A$ (mfumo wa `Git Re-Basin`, uliorekebishwa kwa MoE katika `MC-SMoE`, `HC-SMoE` na kupanuliwa katika `REAM`, nakala ya awali `arXiv:2604.04356`) hurahisishwa kuwa tatizo la ugawaji wa mstari (LAP), linaloongeza hadi kiwango cha juu treisi ya jumla ya mazao ya skalar ya uzito na uanzishaji kwa kutumia algoriti ya Kihungaria:

$P^\star = \arg\max_{P \in \Pi_{d_{\text{ff}}}} \operatorname{tr}\!\Big( P^\top \big[ W_{\text{gate}}^{(A)} W_{\text{gate}}^{(B)\top} + W_{\text{up}}^{(A)} W_{\text{up}}^{(B)\top} + W_{\text{down}}^{(A)\top} W_{\text{down}}^{(B)} + \lambda_{\text{act}} C_{\text{act}}(A, B) \big] \Big)$Katika algoriti ya `REAM`, uunganishaji wa makundi ya wataalamu kabla ya upangaji hutegemea jumla ya mfanano wa wasifu wa lojiti za ruta na mfanano wa matokeo yaliyopimwa uzito ya wataalamu $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$, huku muunganiko wa matriki za gharama ya uanzishaji ($C_{\text{act}}$) na ya uzito ($C_{\text{weight}}$) wakati wa kutafuta mpangilio mpya ukirekebisha ulinganishaji wa njia zinazoanzishwa kwa nadra. Pale ambapo ulinganifu wa moja kwa moja wa njia unavurugwa na mtelezo wa sifa, mpangilio mgumu hulegezwa kuwa mpango laini wa **usafirishaji bora wa Sinkhorn — Knopp** (`Sinkhorn Re-Basin`, `OTFusion`, `Transformer Fusion with OT`): urekebishaji wa kurudia-rudia wa safu mlalo na safu wima wa kiini cha Gibbs $\exp(-C / \lambda_{\text{sinkhorn}})$ hujenga ramani ya usafirishaji yenye ustokastiki maradufu $T$, ambayo hubadilika kuwa mpangilio halisi kadiri $\lambda_{\text{sinkhorn}} \to 0$. Wakati wa kuunganisha bloku kamili za transfoma, ramani za usafirishaji hupatanishwa kwenye miunganiko ya mabaki kwa mchanganyiko wa mstari $T_{\text{out}}^{(l)} = (1 - \operatorname{diag}(\gamma^{(l)})) T_{\text{incoming}} + T_{\text{residual}}^{(l)} \operatorname{diag}(\gamma^{(l)})$, ambapo uzito wa matawi $\gamma_i^{(l)}$ hukadiriwa kutokana na normu za $L_1$ za uanzishaji wa modeli nanga.

Hata baada ya upangaji wa mabadiliko ya mpangilio, ukadiriaji wa wastani wa moja kwa moja wa uzito huathiriwa na migogoro ya vigezo vinavyoelekea pande tofauti, ambapo mbinu nne maalumu zilibuniwa katika miaka ya 2025–2026 ili kuiondoa. Kwanza, algoriti ya `PuzzleMoE` (`arXiv:2511.04805`) huigiza uzito wa wataalamu kwa usambazaji wa Gauss uliowekwa katikati $w_i \sim \mathcal{N}(0, \sigma_i^2)$ (ambapo uwezekano wa ukaribu wa jamaa wa jozi ya vipengele huonyeshwa kianalitiki kupitia $\frac{2}{\pi}\arctan(\frac{1+\tau_{\text{sim}}}{1-\tau_{\text{sim}}}) - \frac{2}{\pi}\arctan(\frac{1-\tau_{\text{sim}}}{1+\tau_{\text{sim}}})$) na huunda kinyago cha kuunganisha cha kipengele kwa kipengele kulingana na ukaribu wa alama/ukubwa na umuhimu wa uanzishaji: kwa uhaba wa 50%, hii hudumisha usahihi wa wastani wa `Mixtral-8x7B` katika kiwango cha **72.6%** ikilinganishwa na **63.8%** kwa `HC-SMoE`, na kwenye `DeepSeek-MoE-16B` huhifadhi perpleksiti ya `WikiText` ukiwa **6.88** ikilinganishwa na **89.94** kwa `HC-SMoE` na **13.71** kwa muunganisho wa nafasi ndogo wa `Sub-MoE`. Pili, muunganisho unaozingatia mpindo `CAMEx` (`arXiv:2502.18821`) na mbinu ya suluhisho la majadiliano ya Nash `NAMEx` (ICLR 2026) hupatanisha masasisho ya wataalamu na jiometri ya mteremko wa asili na kutatua migogoro ya nyanja kama mchezo shirikishi wa majadiliano wenye msukumo changamano kati ya matabaka. Tatu, katika hatua ya mafunzo, wastani unaosogea wa kielelezo `EMA`, unaotumika pekee kwa wataalamu wa Top-$k$ wanaofanya kazi kwa sasa (`PPEM`/`KDEM`, NeurIPS 2025), huleta karibu mapema mitandao midogo inayofanya kazi pamoja katika nafasi ya vigezo bila kupoteza utofauti wa kundi zima. Nne, **muunganisho mfululizo wa tabaka kwa tabaka (`Sequential Merging` katika `REAM`)** huhesabu upya mipito ya mbele ya uanzishaji wa modeli baada ya ukandamizaji wa kila tabaka linalofuata $\ell$, ukiondoa athari ya takwimu zilizopitwa na wakati kwa tabaka la $\ell + 1$: kuzima uhesabuji huu upya kwenye `Qwen3-Coder-Next` hupunguza alama ya wastani ya uzalishaji moja kwa moja kutoka 72.9 hadi 69.0 (-3.9 pointi za asilimia).

### 4.2. Usawazishaji wa Masafa ya Uanzishaji na Kanuni ya Kipimo Kilichofunzwa (Trained Scale Rule)

Upatanisho wa matriki za uzito unapaswa kukamilishwa na usawazishaji wa **masafa ya uanzishaji na kipimo cha ukubwa wa malango**, ambapo ukiukwaji wake husababisha kudorora hata kwa mitandao midogo iliyopangwa bila dosari. Wakati wa muunganisho wa kivigezo wa kundi $G_j$, uzito wa wataalamu hukusanywa kwa uwiano wa masafa yao ya majaribio ya uanzishaji $f_i$ kwenye sampuli ya urekebishaji ($\hat{\theta}_j = \sum_{i \in G_j} f_i \tilde{\theta}_i / \sum_{i \in G_j} f_i$ katika `M-SMoE` na `PRIME`) au mfanano wa kielelezo na sentroidi (`C-Prune`). Katika uboreshaji wa nambari kamili wa `PRIME`, kupima matriki ya umbali kwa masafa $f_i$ hufanya kazi kama kidhibiti cha kimuundo: wataalamu wenye masafa ya juu hupata adhabu kubwa kwa kuhamishwa na huteuliwa kiotomatiki kuwa sentroidi nanga, ambapo kubadilisha $f_i$ na uzito wa kizio kimoja wakati wa ukandamizaji hadi K = 96 hushusha usahihi wa MCQA kutoka 70.46% hadi 66.77% na uzalishaji wa msimbo kutoka 82.49% hadi 79.98%.

Mfumo mkuu wa usawazishaji wa ukubwa kati ya tawi la wataalamu na muunganiko wa mabaki $o = h + \sum_{i \in S} g_i y_i$ ni **kanuni ya kipimo kilichofunzwa (`Trained Scale Rule`)**, iliyothibitishwa kwa kujitegemea katika tafiti mbili za Novemba 2026 (`arXiv:2611.05804` na `arXiv:2610.41366`). Kipimo bora cha malango ya wataalamu waliosalia $j \in S$ baada ya kuondoa kundi dogo $D_{\text{off}}$ lazima kilingane kikamilifu na kanuni ya urekebishaji iliyotumika wakati wa mafunzo ya awali ya modeli. Katika modeli *zisizorekebishwa* (`OLMoE`, `DeepSeek-V2-Lite`), zilizofunzwa kwa uwezekano ghafi $g_i = p_i$ na jumla ya tawi $m_T = \sum_{i \in T} p_i < 1$, ni muhimu kuhifadhi kipimo kisichorekebishwa cha `Keep` ($g_j^{\text{keep}} = p_j$): jaribio la kurekebisha upya uzito wa wataalamu waliosalia hadi kizio kimoja (`Renorm`, $g_j \leftarrow \frac{g_j}{m_T - m_D}$ au $\frac{p_j}{1 - P_{\text{pruned}}}$) huzidisha tawi la wataalamu kwa kigawe bandia cha ukuzaji $A_\gamma > 1$, na kuharibu uwiano na vekta $h$. Kwenye `DeepSeek-V2-Lite` wakati wa uzimaji wa 50%, kuhifadhi kipimo (kugandisha $\beta$) hutoa perpleksiti ya **17.21**, ilhali urekebishaji upya ($\gamma$) husababisha mlipuko wa perpleksiti hadi **258 621.64**; wakati wa kuelekeza upya njia, `Keep` huishinda `Renorm` kwa **+4.67 pointi za asilimia** katika upogoaji wa 50% na kwa **+8.47 pointi za asilimia** katika upogoaji wa 75% (na kwenye `OLMoE` wakati wa kupunguza upana unaofanya kazi kutoka k = 8 iliyofunzwa hadi k = 2, kuhifadhi kanuni ya mafunzo hutoa PPL 55.66 na MMLU 36.3% ikilinganishwa na PPL **105 420** na MMLU 25.7% wakati wa urekebishaji upya). Kinyume chake, katika modeli *zilizorekebishwa* (`Qwen3`, `Granite`, `Moonlight` ya sigmoidi yenye $c = 2.446$), zilizofunzwa kwa jumla isiyobadilika ya uzito wa seti inayofanya kazi, kukataa kurekebisha upya kulingana na seti mpya iliyosalia $S$ ($g_j^{\text{renorm}} = c \frac{p_j}{\sum_{e \in S} p_e}$) hudhoofisha tawi la FFN kwa njia bandia na kupunguza usahihi kwa pointi za asilimia 1.60–2.08. Na katika upunguzaji wa kimabadiliko wa idadi ya FFN zinazokokotolewa kutoka $k$ iliyofunzwa hadi $k_1 < k$ katika modeli zilizorekebishwa zenye punje ndogo (`arXiv:2609.04575`), kipimo halisi kilichofunzwa huhifadhiwa kwa kugawanya uwezekano wa wataalamu $k_1$ wanaokokotolewa kwa jumla ya uwezekano wa top-$k_2$ ($k_2 = k$) wa ruta, unaopatikana bila kuendesha FFN zilizoachwa.

Mizunguko miwili ya ziada ya usawazishaji wa masafa hufanya kazi katika mifumo yenye upana usiofanana na iliyosambazwa kwenye vifaa. Katika usanifu usiofanana wa `HMoE` (`arXiv:2408.10681`), ambapo wataalamu wa tabaka moja wana ukubwa tofauti uliofichwa $h_{\text{ffn},i}$, hasara ya kawaida ya usawazishaji haizuii mwegemeo wa masafa kuelekea wataalamu wakubwa wenye uwezo mkubwa zaidi. Kuongeza adhabu ya ukubwa wa vigezo (`Parameter Penalty Loss`), inayopima masafa ya uanzishaji wa mtaalamu kwa ukubwa wake wa wastani $M_i$, husawazisha masafa ya wito na gharama ya ukokotoaji: wataalamu wadogo (upana 2304) huanza kuhudumia maneno ya kiutendaji yenye masafa ya juu, wa kati (3328–3840) — msamiati wa mada mahususi, na wakubwa (5376) — mofimu changamano na majukumu magumu (ikiongeza sehemu ya vigezo vinavyofanya kazi kutoka 20.23% kwenye `ARC-Easy` hadi 21.09% kwenye `ARC-Challenge`). Katika ngazi ya mfumo wa ubashiri chini ya vikwazo vya kumbukumbu, tafiti za `MatMoE` (`arXiv:2611.01704`), `Fate` (`arXiv:2502.12224`) na `MoE-SpAc` (`arXiv:2603.09983`) huzingatia kutokudumu kwa masafa ya wataalamu kwa wakati: ubadilishaji uliopachikwa wa upana wa biti wa ukwantishaji wa `MatMoE` hutoa +4.0...18.3% ya usahihi juu ya ugawaji tuli wa biti nje ya mtandao, usomaji wa awali kati ya matabaka wa `Fate` hutabiri wataalamu wanaohitajika kwa usahihi wa 97.15% (kiwango cha upatikanaji wa kache 99.08%, kuongeza kasi hadi 4.1×), kihisi cha kukisia cha mabadiliko ya masafa $\Delta_{i,t} = f_{i,t} - f_{i,t-1}$ katika `MoE-SpAc` huharakisha ubashiri kwa wastani wa mara 4.04, na katika ubashiri uliosambazwa bila waya wa «mtaalamu mmoja kwa kila kifaa» (`AirMoE`, `arXiv:2608.22932`), usawazishaji wa nje ya mtandao wa wastani na mtawanyiko wa matokeo ya wataalamu tabaka kwa tabaka ($\mathbb{E}[s_m] = 0$, mtawanyiko wa kizio kimoja) huwezesha kujumlisha ishara za wataalamu moja kwa moja angani kwa redio chini ya usawazishaji wa alama wa `timing advance`.
## Sura ya 5. Usanidi, Upasuaji na Urekebishaji wa Vielekezaji

### 5.1. Uanzishaji wa Kisemantiki Bila Mafunzo na Upasuaji wa Kialjebra wa Vielekezaji

Wakati wa kuunda modeli mpya ya MoE kutoka kwa vituo vya ukaguzi vizito au kurekebisha muundo wa wataalamu, usanidi wa matriki ya kielekezaji $W_r \in \mathbb{R}^{N \times d}$ huamua iwapo tokeni zitaingia katika mitandao midogo maalum inayolingana. Kulingana na nyaraka za `MergeKit` na uchambuzi wa utekelezaji wa `mergekit/moe/router.py` (`get_gate_params`), katika uundaji bila mafunzo wa `FrankenMoE`, njia tatu za uanzishaji wa malango hutumika:

- **Uanzishaji wa kisemantiki wa tabaka kwa tabaka kupitia hali zilizofichwa (`gate_mode: "hidden"`, hali chaguomsingi)**: maombi ya kielelezo chanya (`positive_prompts`) na ya hiari hasi (`negative_prompts`) ya kila mtaalamu yenye kiambishi awali `bos_token` hupitishwa katika modeli ya msingi (bendera za `--load-in-8bit` na `--load-in-4bit` zinaungwa mkono), uwakilishi wa tabaka kwa tabaka hutolewa kutoka `output.hidden_states[:-1]` na kupigiwa wastani kulingana na urefu wa mfuatano (`hidden_avg`). Ili kunoa uteuzi, vekta ya maongozi hasi hutolewa tabaka kwa tabaka kutoka kwa vekta ya maongozi chanya, kisha sentroidi husawazishwa kwa kawaida ya $L_2$: $w_{r,l,i} = (\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}) / \|\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}\|_2$, na utaratibu wa `warn_degenerate_gates` hukagua namba ya hali ya matriki ya kila tabaka kupitia `torch.linalg.cond`, ukitoa onyo kuhusu kuharibika kwa uelekezaji thamani inapozidi **5**.
- **Uanzishaji wa upachikaji (`gate_mode: "cheap_embed"`)**: hupiga wastani na kusawazisha kwa $L_2$ vekta za tabaka la ingizo pekee la vipachiko vya tokeni, ukinakili matriki ileile ya kielekezaji kwa tabaka zote za transformer; hauhitaji mpitisho wa mbele wa modeli wala GPU, lakini uko chini ya `"hidden"` kutokana na mzunguko wa msingi wa uwakilishi kadiri kina kinavyoongezeka.
- **Uanzishaji wa kinasibu (`gate_mode: "random"`)**: hujaza $W_r$ kwa kelele ya Kigaussian `torch.randn` (au kwa usawa kwenye $[-\sqrt{1/d}, +\sqrt{1/d}]$) kwa ajili ya mafunzo ya kigradienti baadaye wakati wa upandishaji hafifu.

Katika **upasuaji wa kielekezaji kilichofunzwa** baada ya kubana kundi kutoka kwa wataalamu $N$ hadi $K$, operesheni kwenye safu mlalo za $W_r$ hutofautiana kati ya uondoaji na uunganishaji. Katika upunguzaji safi, safu mlalo za wataalamu walioondolewa $i \in P$ hukatwa kutoka kwenye matriki $W_r$ (kwa kuzingatia kanuni ya kipimo iliyoelezwa katika sura ya 4.2). Hata hivyo, wakati wa kuunganisha makundi $G_1, \dots, G_K$, uzito wa uwezekano wa mtaalamu aliyeunganishwa $j$ lazima ulingane na jumla ya uwezekano wa wataalamu wote walioingia ndani yake $q_j(h) = \sum_{i \in G_j} p_i^{\text{surv}}(h)$, jambo ambalo katika nafasi ya lojiti linalingana na chaguo la kukokotoa lisilo la mstari $\tilde{l}_j(h) = \log \sum_{i \in G_j} \exp(w_i^\top h)$ na haliwezi kuigwa kwa kupiga wastani tu wa safu mlalo za kielekezaji. Katika algoriti ya `PRIME`, matriki ya mstari iliyobanwa ya kielekezaji $W'_r \in \mathbb{R}^{K \times d}$ hujengwa upya nje ya mtandao kwa muundo uliofungwa kupitia urejeshi wa ridge juu ya hali zilizofichwa za urekebishaji $H \in \mathbb{R}^{T \times d}$ na lojiti lengwa za kikundi $\tilde{Z} \in \mathbb{R}^{T \times K}$ bila usambazaji nyuma wa makosa, huku ikihifadhi muundo wa kawaida wa matriki za kielekezaji katika vituo vya ukaguzi vya Hugging Face:

$W'_r = \arg\min_{W \in \mathbb{R}^{K \times d}} \|H W^\top - \tilde{Z}\|_F^2 + \lambda_r \|W\|_F^2 = \tilde{Z}^\top H \left(H^\top H + \lambda_r I_d\right)^{-1}$ Tatizo kama hilo la kutokuwa mstari hutokea wakati wa kuunganisha modeli kadhaa za MoE zilizofunzwa zaidi (`Weight Averaging`, `TIES`, `DARE`, `WUDI`, `Fisher`, `RegMean`), ambapo uingizaji wa kati wa mstari wa matriki za vielekezaji $W_1, \dots, W_D$ huharibu mantiki ya uteuzi wa wataalamu (*routing breakdown*). Mbinu ya **urekebishaji wa Kihessian wa kielekezaji (`HARC`, chapisho la awali `arXiv:2606.03391`)** hupunguza jumla ya mwachano unaotarajiwa wa KL $\sum_{i=1}^D \mathbb{E}_{x \sim \mathcal{D}_i}[\operatorname{KL}(r_i(x) \parallel r_m(x; W_m))]$, ikikadiria kwa umbo la mraba la Taylor lenye matriki ya kijaribio ya taarifa ya Fisher $\Sigma_i = \mathbb{E}_{x \sim \mathcal{D}_i}[H_i \otimes (x x^\top)]$ na urekebishaji wa ulalo wa upungufu wa daraja $\Sigma_{\text{reg},i} = \alpha \Sigma_i + (1 - \alpha)\operatorname{diag}(\Sigma_i)$. Kwa kutumia utambulisho wa zao la Kronecker $(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(B X A^\top)$, `HARC` hutatua mfumo wa mstari $\left(\sum_{i=1}^D \Sigma_{\text{reg},i}\right) w_m = \sum_{i=1}^D \Sigma_{\text{reg},i} w_i$ kwa mbinu ya gradianti shirikishi (CG) bila kuunda matriki ya ukubwa wa $Kd \times Kd$, ikipunguza utata wa kumbukumbu kutoka $\mathcal{O}(K^2 d^2)$ hadi wa mstari $\mathcal{O}(Kd)$ na kuongeza kwa uthabiti usahihi wa mbinu zote sita za uunganishaji kwenye modeli za hisabati na msimbo za `OLMoE`.

### 5.2. Usawazishaji wa Nguvu Bila Hasara Saidizi: Vidhibiti vya PID, Misogezo Midogo na Mikondo ya RL

Wakati wa mafunzo, upandishaji na ufunzaji zaidi wa usanifu wa MoE, hasara saidizi ya kawaida ya usawazishaji $\mathcal{L}_{\text{bal}} = \alpha N_r \sum_{i=1}^{N_r} f_i P_i$ (ikiungwa mkono na kithibitishaji cha ukubwa wa lojiti `router z-loss` chenye uzito wa $3.5 \times 10^{-6}$) huzalisha mgongano usioweza kuondolewa wa gradianti na jukumu kuu la lugha. Mkakati wa **usawazishaji bila hasara saidizi (`Auxiliary-Loss-Free Load Balancing`, ALF-LB)**, ulioanzishwa na Wang na wenzake (`arXiv:2408.15664`) na kuwa kiwango katika `DeepSeek-V3/V4`, `GLM-5`, `MiniMax-M2`, `Kimi K`, `Ling` na `Trinity`, huondoa udhibiti wa masafa kutoka kwa grafu ya gradianti hadi kwenye vekta isiyofunzwa ya misogezo ya bafa `e_score_correction_bias` $\mathbf{b} \in \mathbb{R}^{N_r}$, inayoongezwa kwenye alama za mshikamano ndani ya kiendeshaji $\operatorname{TopK}(s_i + b_i)$ pekee.

Kwa mtazamo wa nadharia ya udhibiti wa kiotomatiki, kanuni ya msingi ya ishara ya `DeepSeek-V3` ($\mathbf{b}^{(t+1)} = \mathbf{b}^{(t)} + \eta \operatorname{sign}(\mathbf{e}^{(t)})$, $\eta = 0.001$, ambapo kosa lililosawazishwa la mzigo ni $e_i^{(t)} = \frac{\bar{n}^{(t)} - n_i^{(t)}}{\bar{n}^{(t)}}$) inawakilisha kidhibiti safi cha muunganisho chenye hatua isiyobadilika: hakitofautishi ukubwa wa kosa, huitikia polepole kwa miruko ya mwanzo na kina mwelekeo wa kudhibiti kupita kiasi karibu na usawa. Kwenye modeli ya vigezo 18.9B yenye wataalamu 768 (tokeni bilioni 120) katika uhafifu wa Top-3 kati ya 768, kilele cha mzigo kupita kiasi `MaxVio` katika mbinu ya ishara hufikia **211.19** (katika Top-5 — 115.82, katika Top-10 — 69.07). Mbinu iliyounganishwa ya PID **`ID Balancing`** (`arXiv:2609.39137`, Oktoba 2026) hubadilisha hatua ya ishara na kipengele cha muunganisho kinachowiana na ukubwa $K_i e_i^{(t)}$ na huongeza kipengele cha utofautishaji chenye lango la kuzorota $K_d g_i^{(t)} \Delta e_i^{(t)}$ (kinachowashwa tu wakati kutokuwa na usawa kunapoongezeka $e_i^{(t-1)} \Delta e_i^{(t)} > 0$) kikiwa na uwekaji wa wastani wa msogezo kwenye sufuri:

$\Delta e_i^{(t)} = e_i^{(t)} - e_i^{(t-1)}, \quad g_i^{(t)} = \mathbb{1}\!\left[e_i^{(t-1)} \Delta e_i^{(t)} > 0\right], \quad \tilde{b}_i^{(t+1)} = b_i^{(t)} + K_i e_i^{(t)} + K_d g_i^{(t)} \Delta e_i^{(t)}, \quad b_i^{(t+1)} = \tilde{b}_i^{(t+1)} - \frac{1}{N_r}\sum_{j=1}^{N_r} \tilde{b}_j^{(t+1)}$ `ID Balancing` hupunguza kilele cha `MaxVio` katika Top-3/768 zaidi ya mara 13 — kutoka 211.19 hadi **15.33** (na nusu chini ya kidhibiti cha kwantili 31.11), na wakati wa kupanua modeli kutoka vigezo 18.9B hadi **69.9B**, hudumisha `MaxVio` ikiwa karibu tambarare (**8.36 → 7.79** ikilinganishwa na mruko hadi 75.04 katika mifumo ya msingi). Katika mafunzo ya awali ya kiwango cha 120B (wataalamu 460, `arXiv:2606.07404`), uthabiti huongezwa zaidi na kidhibiti cha kanda tatu chenye ukuzaji wa kimraba nje ya mkanda lengwa wa mzigo (`MOE_EXPERT_CAP_HI` = 0.003–0.005) na hatua ya kujifunza ya kielekezaji iliyopunguzwa kasi kwa mara 10–100 ikilinganishwa na wataalamu (`0.01` katika mafunzo ya awali na `0.1` katika SFT).

Tatizo la pili la nguvu la ALF-LB liko katika **tabaka zisizo na kina za transformer** (`Findings of EMNLP 2026`): kutokana na ulinganifu mkubwa wa uwakilishi wa ingizo, mianya kati ya lojiti za kielekezaji katika tabaka za mapema ni myembamba, kwa hivyo matumizi ya msogezo $b^t$, uliokokotolewa kutokana na takwimu za hatua iliyotangulia $t - 1$, kwenye uzito ambao tayari umesasishwa $W_t$ huzalisha ucheleweshaji na kusababisha karibu **60% ya utofauti wa njia** ikilinganishwa na msogezo tangulizi $b^{t+1}$. Algoriti ya msogezo maradufu **`DLB` (Dual-Bias Load Balancing)** hugawanya msogezo halisi kuwa $b_{\text{eff}}^{t,m} = b_g^t + \Delta b_m^t$, ikisasisha msogezo wa kimataifa $b_g^t$ mara moja kwa kila hatua ya gradianti, na baki ndogo $\Delta b_m^t$ — mtandaoni baada ya kila kikundi kidogo $m$ uzito $W_t$ ukiwa umeshikiliwa bila mipitisho ya ziada ya modeli. Katika hatua za ufunzaji zaidi wa modeli iliyo tayari, vishikilizi maalum vya njia hutumika: katika SFT, ufungaji laini wa lojiti za kielekezaji kwenye modeli ya msingi (`RPB`, `arXiv:2609.08115`, unaozimwa katika hatua ya tathmini) huzuia kudorora kwa utaalamu na kuinua usahihi kwenye `math20k` kutoka 20.61% (wakati wa kuwasha tena LBL) hadi **28.27%** na kwenye `coding20k` kutoka 33.95% hadi **39.59%**; katika ujifunzaji kwa uimarishaji (RL), algoriti za urudiaji wa njia `R3` (iliyotumiwa katika `GigaChat 4`) na `PR2` (`arXiv:2606.03391` / sajili ya MoE RL) hurekodi wataalamu waliochaguliwa wakati wa uzalishaji na kuwarudia kwa lazima katika hatua ya usasishaji wa sera, zikiondoa kutowiana kwa namba kati ya injini za usampulishaji na za mafunzo.

### 5.3. Urekebishaji wa Kielekezaji Baada ya Ubanaji na Usambazaji wa Kimfumo wa Ulinganifu

Katika fasihi ya mwaka 2026, swali lilijadiliwa kwa kina iwapo baada ya kuondoa au kuunganisha wataalamu inatosha kurekebisha vigezo vya kielekezaji pekee. Kwa upande mmoja, Hyun na Do (`arXiv:2603.02217`) walionyesha kuwa mwingiliano wa wataalamu Top-8 kabla na baada ya ubanaji hupungua kwa mfululizo kadiri kina cha mtandao kinavyoongezeka, na wakapendekeza udondoshaji mwepesi `Router KD` wataalamu wakiwa wamegandishwa, wakibainisha manufaa yake yaliyoongezeka kwenye modeli zenye punje ndogo (`Qwen3-30B-A3B-Instruct`) ikilinganishwa na zenye punje kubwa (`Mixtral-8x7B-Instruct`). Kwa upande mwingine, uchanganuzi mkali wa salio la matokeo na utafiti mkubwa uliosawazishwa kwa rasilimali kwenye vipimo 28 na mipangilio 12 ya ubanaji (EMNLP 2026) vilifafanua kikomo cha msingi cha kurekebisha kielekezaji pekee. Ikiwa $S$ na $S'$ ni makundi hai ya Top-$k$ ya tabaka la awali na lililobanwa, $T = S \cap S'$ ni makutano yao, $D = S \setminus S'$ ni wataalamu waliopotea, na $R = S' \setminus S$ ni wataalamu mbadala, basi kosa la tabaka hugawanyika katika vipengele viwili:

$y_{\text{orig}}(x) - y_{\text{pruned}}^{\text{common}}(x) = \underbrace{\sum_{i \in T} \left(\tilde{g}_i^{o,S}(x) - \tilde{g}_i^{p,S'}(x)\right) E_i(x)}_{e_{\text{route}}^p \;\text{(msogezo wa uzito wa mchanganyiko)}} + \underbrace{\sum_{i \in D} \tilde{g}_i^{o,S}(x) E_i(x) - \sum_{j \in R} \tilde{g}_j^{p,S'}(x) E_j(x)}_{e_{\text{path}}^p \;\text{(upotoshaji wa njia ya mtaalamu)}}$ Mafunzo ya kielekezaji pekee (`Router-Only FT`, `Router-Only KD`, `DRLM`) hupunguza $e_{\text{route}}^p$ na husogeza mipaka ya uteuzi, lakini matriki za wataalamu zikiwa zimegandishwa hayawezi kufidia $e_{\text{path}}^p$, kwa hivyo kwa bajeti ya mifano 1024 ya `C4` hutoa **+0.13 p.p.** pekee (`Router-Only FT`), **+0.08 p.p.** (`Router-Only KD`) na **-0.08 p.p.** (`DRLM`). Katika bajeti hiyohiyo, ufunzaji zaidi wa kawaida wa lugha kwa vigezo vyote vilivyosalia bila mwalimu (`Full FT`) hurejesha **+2.78 p.p.** ndani ya saa 0.213 za GPU zenye ufanisi na GiB·h 93.7 za kumbukumbu (na kwa mifano 3000 ya `C4` katika kipindi 1 — **+3.49 p.p.**, kikifidia **37.3%** ya hasara za ubanaji, ikijumuisha **+9.2 p.p.** kwenye mnyororo wa fikra CoT na **+4.6 p.p.** kwenye MCQA), kikizidi udondoshaji wa mtandaoni na mwalimu `Full KD` (+1.77 p.p. kwa GiB·h 177.2) na kudumisha mpangilio wa mikakati wakati wa kubadilisha kikoa cha urekebishaji kwenda `OpenR1-Math` (uwiano wa Spearman 0.973).

Katika mifumo ya uzalishaji ya mafunzo na uhudumu (`NVIDIA Megatron-Core v0.15`, `DeepSpeed-MoE`, `vLLM`), utendaji wa kielekezaji huunganishwa na mbinu nne za kimfumo. Kwanza, wakati wa kutumia kipengele kigumu cha uwezo wa mtaalamu $\text{capacity} = \frac{\text{num\_tokens\_per\_rank} \times \text{topk} \times \text{capacity\_factor}}{\text{num\_experts}}$, uondoshaji wa tokeni zinazofurika hufanywa kabla ya mawasiliano kati ya vichakataji kulingana na sera ya uwezekano mdogo zaidi `--moe-token-drop-policy probs`, hata hivyo kwa usanifu wa kisasa wenye punje ndogo kiwango kimekuwa **usambazaji bila upotevu (dropless MoE)** kupitia mifumo ya nyuma ya `DeepEP` (mawasiliano kati ya nodi yenye uondoaji wa nakala rudufu za tokeni) na `HybridEP` (ndani ya kikoa cha Multi-Node NVLink) pamoja na muunganisho wa mipangilio upya `--moe-permute-fusion` na mwingiliano wa ukokotoaji wa mtaalamu wa pamoja na mawasiliano ya `All-to-All` (`--moe-shared-expert-overlap`). Pili, teknolojia ya **ukunjanishaji wa ulinganifu (`MoE Parallel Folding`)** hutenganisha makundi sawia ya umakini kutoka kwa makundi ya MoE: ulinganifu wa juu wa tensa (TP) na wa muktadha (CP) hutumika kwa umakini wa muktadha mrefu, ilhali wataalamu wenye punje ndogo (upana wa 640–768, ambapo gharama za ziada za TP hazina faida) hutekelezwa kwa `TP = 1` katika kiini kilichokusanywa `TEGroupedMLP` chini ya ulinganifu safi wa kitaalamu (EP), vikikunja makundi ya `CP` na `EP` kuwa kikoa kimoja cha NVLink na kupunguza idadi ya chini ya GPU kwa mpangilio wa `(CP=8, EP=8)` kutoka vichapuzi 64 hadi 8. Katika hatua ya ubashiri kwenye `vLLM` (v0.28.0), upunguzaji wa kimwili wa wataalamu wa `Qwen3-30B-A3B` kutoka 128 hadi 96 kwenye kichapuzi kimoja cha A800-80GB huachilia GiB 13.50 za kumbukumbu ya uzito (kutoka GiB 56.93 hadi 43.43), ambazo msimamizi wa PagedAttention huzikabidhi kiotomatiki kwa kache ya KV (akiipanua kutoka tokeni 121 968 hadi 268 400, 2.20×) na kuharakisha uzalishaji wa mwisho-hadi-mwisho kwa **mara 1.74**.

## Kiambatisho A. Michoro ya Kiusanifu-Kichanganuzi na Matriki za Uamuzi

Hapa chini kuna mchoro wa vikoa vingi wa wasifu wa usahihi wakati wa upunguzaji wa modeli yenye mtawanyiko kupita kiasi `gpt-oss-20B` (unaonyesha utofauti kati ya mkanganyiko na uhifadhi wa umahiri mahususi), pamoja na matriki ya muhtasari wa kihandisi ya kuchagua mbinu kulingana na vikwazo lengwa.

Matriki ya muhtasari wa maamuzi ya kihandisi iliyo hapa chini inalinganisha hali halisi za mabadiliko ya MoE na mbinu bora za uteuzi, usawazishaji na usanidi wa vielekezaji.

| Hali ya kihandisi na vikwazo | Mbinu bora ya uteuzi / uhamishaji | Itifaki ya usawazishaji wa uzito na masafa | Usanidi / upasuaji wa kielekezaji | Athari inayotarajiwa na hatari kuu |
| --- | --- | --- | --- | --- |
| **Ubanaji wa jumla wa kumbukumbu kwa 25–50% bila ufunzaji zaidi** (MoE yenye punje ndogo, trafiki mchanganyiko) | Upunguzaji wa `MAN`/`MSAN` (bila kutegemea jukumu) + bajeti ya entropi ya tabaka kwa tabaka `SPARE` au ILP `PRIME` | Kuzingatia `Trained Scale Rule` (`Keep` kwa modeli za `Raw`, `Renorm` kwa zilizosawazishwa); ufungaji wa kimasafa wa sentroidi $f_i$ | Ukataji wa safu mlalo za kielekezaji kwa nafasi zilizoondolewa; kwa makundi yaliyounganishwa — ujenzi upya wa ridge wa `LogSumExp` (`PRIME`) | -23.7% ya VRAM ya uzito, 2.20× kache ya KV, 1.74× kasi ya upitishaji katika vLLM; hatari: ukiukaji wa kanuni ya kipimo huangusha PPL zaidi ya mara 10 000. |
| **Ubanaji uliokithiri wa 60–75%** (msimbo, hisabati, hoja za CoT) | Ulegezaji endelevu `OptEP` + usasishaji wa uzito wa tabaka kwa tabaka `EWU` au `DPMA` | Ukokotoaji upya wa mfululizo wa tabaka kwa tabaka wa vichocheo (`Sequential`); kwa 75% katika biti-2/4 — kurejesha wataalamu 2/tabaka + adapta ya daraja-8 | Kugandisha kielekezaji katika `EWU` au `Full FT` kwenye mifano 1024–3000 (`C4`) huku ukihifadhi kipimo cha lango | Kudumisha 90.2–97.0% ya usahihi kwenye `MATH-500`; hatari: bila adapta katika upunguzaji wa 75% mizunguko ya kurudia maneno halisi ya CoT hutokea. |
| **Upunguzaji wa modeli yenye mtawanyiko kupita kiasi** (iliyofunzwa kwa $\lambda_{\text{aux}} \ge 0.1$ kubwa, entropi >80%) | Ugawaji upya wa alama za kikoa wa minimax `MESA` kwenye urekebishaji wa vikoa vingi | Kuacha kutegemea mkanganyiko wa `WikiText-2` (PPL haihusiani na usahihi); kuhifadhi usawazishaji uliofunzwa | Uondoaji tuli wa safu mlalo za kielekezaji zilizokatwa bila ufunzaji zaidi wa gradianti | Ulinzi wa vikoa vyote (`GPQA` 65.48%, `GSM8K` 92.87%); hatari: vipimo vya jumla huangusha sayansi kwa takriban p.p. 18. |
| **Uundaji wa MoE moja kutoka kwa modeli kadhaa nzito za kikoa zenye upana sawa** | `MixtureKit BTX` (wafadhili wa karibu kutoka msingi mmoja) au `BTS` (wafadhili wa mbali waliogandishwa) | Kuunganisha tabaka za umakini na vipachiko kupitia `DARE` au `TIES` badala ya wastani rahisi (+6.9–9.7% ya usahihi) | Bila mafunzo: `mergekit-moe` `hidden` (tofauti ya $L_2$ ya maongozi, udhibiti wa $\operatorname{cond}(W_r) \le 5$); wakati wa kuunganisha MoE — `HARC` CG | Ujumuishaji wa ujuzi bila mafunzo kamili ya awali; hatari: maongozi yaliyo kwenye mstari mmoja ($\operatorname{cond} > 5$) husababisha kuharibika kwa lango. |
| **Ubadilishaji wa MoE → Modeli Nzito** (kwa vifaa vya ukingo/NPU bila uelekezaji wa nguvu) | Uteuzi safi wa wataalamu bora-$k$ kwa `DO-ACP` ($\log\det$ ya matriki ya Gram) bila kupiga wastani wa uzito | Muunganisho katika $d_{\text{dense}} = k \cdot d_{\text{expert}}$ + upimaji wa matriki $W_{\text{down}}$ kulingana na wastani wa kipimo cha lango la mwalimu | Uondoaji kamili wa kielekezaji; udondoshaji wa moja kwa moja wa KL kutoka kwa mwalimu wa MoE kwenye takriban tokeni bilioni 4 | +6.3 p.p. za usahihi na mafunzo ya haraka mara 1.6× kuliko upunguzaji mzito wa `Minitron`. |
| **Uhamishaji wa mtaalamu / vekta ya jukumu baina ya usanifu tofauti** ($d_A \neq d_B$, $L_A \neq L_B$, vichochezi tofauti) | Usafirishaji nusu-othogonali wa Procrustes `THESEUS` (kwa $\tau_A$) au `BDC-Merge` / OT ya viwango viwili | SVD nyembamba ya ushirikiano-mpishano wa vichocheo vilivyo katika jozi (`P1`/`P2`, uhifadhi wa kawaida wakati $d_A \le d_B$); upimaji $\kappa \approx 1.702$ kwa GELU↔SiLU | Ukaguzi wa kubadilisha na mfadhili asiye husika (*wrong-task swap*); wakati wa kupandikiza kwenye MoE — lango sifuri `Gate-FP` + marekebisho mafupi | Uhamishaji sahihi kati ya mipana na vina; hatari: uhamishaji tuli wa `P0` bila vichocheo haubebi ishara ya mfadhili. |
| **Mafunzo ya awali / Upandishaji wa kundi kubwa** (wataalamu 128–768, ulinzi dhidi ya kuanguka na kuzidiwa kwa EP) | Ugawaji wa vipande + `Virtual Group Init` (kwa Dense→MoE) au `Expert Upcycling` ya kigradienti | Alama za mshikamano za sigmoid + `router z-loss` ($3.5 \times 10^{-6}$) + `Parameter Penalty` kwa ukubwa tofauti wa wataalamu | Bafa ya `e_score_correction_bias`: `ID Balancing` (PID yenye lango la kuzorota) + msogezo mdogo ndani ya hatua `DLB` + `R3` katika RL | Kupunguza kilele cha `MaxVio` kutoka 211.19 hadi 15.33 bila usumbufu wa kigradienti kwa lengo kuu la lugha. |
## Kiambatisho B. Majedwali ya Muhtasari ya Vipimo Vilivyothibitishwa (2024–2026)

Matokeo yote ya nambari katika majedwali hapa chini yametolewa kikamilifu kulingana na itifaki za awali za majaribio za tafiti husika.

### B.1. Upunguzaji Mkali wa Miundo ya Punje Ndogo (`OptEP + EWU` na `PRIME`)

Jedwali la kwanza linaonesha matokeo ya ufinyangaji wa `Qwen3-30B-A3B` (wataalamu 128 kwa kila tabaka, Top-8; viashiria vya muundo kamili: `MATH-500` = **96.40 ± 0.12%**, `LiveCodeBench v4–v5` = **60.57 ± 0.45%**) kwa mbegu tatu za urekebishaji (wastani ± kosa la kawaida).

| Mbinu ya ufinyangaji | MATH-500: s = 32 (75% imeondolewa) | MATH-500: s = 48 (62.5% imeondolewa) | MATH-500: s = 64 (50% imeondolewa) | LiveCodeBench: s = 48 (62.5% imeondolewa) | LiveCodeBench: s = 64 (50% imeondolewa) | LiveCodeBench: s = 96 (25% imeondolewa) |
| --- | --- | --- | --- | --- | --- | --- |
| **Random (Ya Nasibu)** | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| **Frequency (Ya Marudio)** | 1.40 ± 0.12 | 19.27 ± 4.48 | 66.33 ± 7.80 | 0.00 ± 0.00 | 1.87 ± 0.43 | 61.44 ± 0.25 |
| **M-SMoE (Muunganiko wenye Ulinganishi)** | 1.33 ± 0.29 | 1.00 ± 0.31 | 1.07 ± 0.41 | 0.00 ± 0.00 | 0.00 ± 0.00 | 59.83 ± 0.90 |
| **EASY-EP (Yenye Uzito wa Demo)** | 31.73 ± 4.68 | 93.73 ± 0.13 | 94.60 ± 0.40 | 17.54 ± 1.92 | 54.73 ± 0.97 | 61.07 ± 0.69 |
| **REAP (Lango × Kiasi cha Uamilishaji)** | 76.07 ± 3.21 | 91.93 ± 0.58 | 94.73 ± 0.24 | 38.43 ± 1.68 | 52.49 ± 0.76 | 59.83 ± 1.06 |
| **OptEP (uw, ulegezaji endelevu)** | 88.40 ± 0.50 | 93.40 ± 0.20 | 94.67 ± 0.29 | 50.50 ± 1.63 | 56.22 ± 0.82 | 60.57 ± 1.19 |
| **OptEP (w, yenye uzito kwa adimu)** | 83.47 ± 1.44 | 93.53 ± 0.55 | 95.47 ± 0.35 | 48.88 ± 0.37 | 54.60 ± 1.96 | **61.44 ± 1.43** |
| **OptEP (uw) + EWU (usasishaji wa uzito)** | **90.20 ± 0.53** | 93.27 ± 0.58 | 95.33 ± 0.41 | 52.11 ± 1.86 | **57.71 ± 0.25** | 60.70 ± 0.33 |
| **OptEP (w) + EWU (usasishaji wa uzito)** | 87.40 ± 2.10 | **94.40 ± 0.12** | **96.13 ± 0.07** | **53.48 ± 0.69** | 56.59 ± 1.32 | 61.19 ± 0.75 |

   Upanuzi wa upunguzaji-muunganiko uliounganishwa wa `PRIME` kwenye muundo wa `Qwen3.5-122B-A10B` (wataalamu 256 kwa kila tabaka; muda kamili wa ufinyangaji kwenye NVIDIA A800 — dakika 15.5: ufuatiliaji wa njia sekunde 295, ukusanyaji wa matokeo sekunde 303, matriki ya umbali sekunde 46, kitatuzi cha ILP sekunde 288 kwa sekunde 6.0/tabaka, muunganiko wa uzito sekunde 0.72; kwa `Qwen3-30B-A3B` muda kamili ni dakika 3.5):

| Wataalamu waliobakizwa (K) | Mbinu | BoolQ / MMLU / OBQA / RTE (%) | MC Avg (%) | LongBench (%) | HumanEval / MBPP (%) | Coding Avg (%) | GSM8K (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **256 (0% ufinyangaji)** | **Original** | 90.18 / 86.70 / 45.80 / 85.56 | **77.06** | **54.25** | 92.68 / 90.74 | **91.71** | **93.48** |
| **192 (25% ufinyangaji)** | HC-SMoE | 86.33 / 85.53 / 46.40 / 78.70 | 74.24 | **53.88** | 80.49 / 78.57 | 79.53 | **92.80** |
| **192 (25% ufinyangaji)** | REAP | 87.77 / 76.47 / 44.00 / 80.87 | 72.28 | 37.75 | 90.24 / 90.48 | 90.36 | 90.75 |
| **192 (25% ufinyangaji)** | **PRIME** | 88.78 / 84.50 / 46.40 / 84.84 | **76.13** | 53.38 | 92.07 / 89.42 | **90.75** | 92.34 |
| **160 (37.5% ufinyangaji)** | HC-SMoE | 74.25 / 75.89 / 43.80 / 71.48 | 66.36 | 46.50 | 39.63 / 71.43 | 55.53 | 88.93 |
| **160 (37.5% ufinyangaji)** | REAP | 82.91 / 66.49 / 40.00 / 79.06 | 67.12 | 35.38 | 85.37 / 82.28 | 83.83 | 88.40 |
| **160 (37.5% ufinyangaji)** | **PRIME** | 78.96 / 75.57 / 42.20 / 83.39 | **70.03** | **49.75** | 86.59 / 85.19 | **85.89** | **90.45** |
| **144 (43.75% ufinyangaji)** | HC-SMoE | 71.19 / 68.64 / 42.60 / 70.04 | 63.12 | 45.00 | 34.76 / 59.79 | 47.28 | **85.44** |
| **144 (43.75% ufinyangaji)** | REAP | 81.65 / 60.42 / 35.00 / 84.12 | 65.30 | 30.75 | 84.15 / 79.89 | 82.02 | 81.96 |
| **144 (43.75% ufinyangaji)** | **PRIME** | 69.79 / 71.85 / 41.00 / 85.56 | **67.05** | **46.63** | 82.93 / 83.07 | **83.00** | 85.06 |

   
### B.2. Muunganiko wa Kipengele-kwa-Kipengele (`PuzzleMoE`), Delta-SVD (`D²-MoE`) na Upunguzaji wa Mtawanyiko Ziada (`MESA`)

Ulinganisho wa mbinu za ufinyangaji zisizohitaji mafunzo kwenye `Mixtral-8x7B-v0.1` ya punje kubwa na `DeepSeek-MoE-16B` ya punje ndogo, pamoja na viashiria vya matumizi ya VRAM na kasi ya uzalishaji ya mtengano wa delta $D^2$-MoE (ukubwa wa kundi 64):

| Muundo na mbinu | Uwazi / Ufinyangaji | WikiText-2 PPL (↓) | ARC-c (%) | ARC-e (%) | HellaSwag (%) | WinoGrande (%) | MMLU (%) | Wastani / Kasi |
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

   Jedwali kamili la vipimo 11 kwa muundo wa mtawanyiko ziada `gpt-oss-20B` wakati wa kuondoa wataalamu 25% (wataalamu 32 → 24 kwa kila tabaka, wastani na 95% CI kwa mbegu 5):

| Mbinu (r = 0.25) | AIME'25 | GSM8K | GPQA | ARC-C | ARC-E | OBQA | PIQA | MMLU | MMLU-Pro | WinoGr. | IFEval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Unpruned Baseline** | 76.67 ± 3.27 | 88.86 ± 0.38 | 64.47 ± 1.46 | 95.30 ± 0.27 | 98.32 ± 0.15 | 92.99 ± 0.45 | 83.34 ± 0.36 | 84.01 ± 0.10 | 72.51 ± 0.22 | 76.78 ± 1.04 | 91.67 ± 0.67 |
| **MESA (Minimax)** | 63.33 ± 6.06 | **92.87 ± 0.45** | **65.48 ± 4.2** | 92.66 ± 0.8 | 97.60 ± 0.3 | 90.38 ± 1.2 | **80.73 ± 1.5** | 79.51 ± 0.6 | **67.25 ± 0.9** | 69.59 ± 2.1 | 89.92 ± 1.1 |
| **REAP** | **73.33 ± 9.7** | 89.31 ± 1.8 | 47.72 ± 5.6 | 91.63 ± 1.0 | 95.03 ± 0.7 | **92.18 ± 1.0** | 74.90 ± 2.0 | 77.36 ± 0.8 | 64.27 ± 1.2 | **78.44 ± 2.4** | **90.88 ± 0.9** |
| **RM-Uniform** | 46.67 ± 8.5 | 83.24 ± 1.5 | 56.85 ± 5.1 | 94.36 ± 0.6 | 97.56 ± 0.4 | **92.18 ± 0.9** | 74.85 ± 1.8 | **80.31 ± 0.5** | 66.32 ± 0.8 | 69.27 ± 2.3 | 86.07 ± 1.4 |
| **EvoESAP** | 56.67 ± 8.0 | 78.32 ± 2.0 | 44.16 ± 4.5 | **94.96 ± 0.6** | **97.64 ± 0.3** | 89.18 ± 1.1 | 80.40 ± 1.5 | 80.15 ± 0.5 | 66.69 ± 0.9 | 65.88 ± 2.5 | 74.07 ± 1.3 |
| **Random Pruning** | 33.33 ± 7.2 | 78.54 ± 2.3 | 49.75 ± 4.8 | 90.01 ± 1.2 | 96.46 ± 0.5 | 86.97 ± 1.5 | 78.61 ± 1.6 | 74.76 ± 0.9 | 56.06 ± 1.3 | 72.91 ± 2.8 | 89.68 ± 1.2 |

   
### B.3. Ubadilishaji wa `MoE-to-Dense`, Urekebishaji wa Kipanga-njia wa Hessian (`HARC`) na Kanuni ya Kipimo Kilichofunzwa

Ubora wa uanzishaji wa mwanafunzi mzito wa vigezo ~3.4B kutoka kwa mwalimu `Qwen3-30B-A3B` kabla ya hatua ya ukenekaji (mwalimu wa msingi `Qwen3-30B-A3B` = 79.65%, mwalimu mzito `Qwen3-32B` = 81.14%):

| Usanidi wa uchimbaji kwenda muundo mzito | WinoGrande (%) | HellaSwag (%) | ARC-E (%) | ARC-C (%) | MMLU (%) | Wastani (%) |
| --- | --- | --- | --- | --- | --- | --- |
| **DO-ACP, K = 8 (upunguzaji halisi bila muunganiko)** | **57.0** | **41.1** | **57.4** | **29.9** | **31.7** | **43.41** |
| **Upunguzaji mzito wa marudio wa D2D (ratiba bora zaidi)** | 52.9 | 36.8 | 55.6 | 28.7 | 27.0 | 40.20 |
| **SF × OC (marudio + uundaji makundi ya matokeo HC-SMoE)** | 53.1 | 33.1 | 49.3 | 24.7 | 27.3 | 37.52 |
| **SF × AB (marudio + muunganiko wa nanga MC-SMoE)** | 52.2 | 31.6 | 47.1 | 23.1 | 27.5 | 36.31 |
| **Upunguzaji mzito wa hatua moja wa D2D (Qwen3-32B → 3.4B)** | 51.7 | 27.7 | 38.9 | 22.4 | 25.7 | 33.28 |
| **FFN ya nasibu + umakini wa mwalimu / Random Kamili** | 53.4 / 51.2 | 28.0 / 25.3 | 34.7 / 28.9 | 22.2 / 22.4 | 25.2 / 23.0 | 32.70 / 30.15 |

   Urekebishaji wa kipanga-njia kwa mbinu ya `HARC` wakati wa kuunganisha miundo ya hisabati na msimbo ya `OLMoE` bila mafunzo ya mteremko ya wataalamu:

| Kanuni ya muunganiko wa wataalamu | GSM8K (%) | MATH500 (%) | Math Avg (%) | HumanEval+ (%) | MBPP+ (%) | Code Avg (%) | Overall (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Wachangiaji binafsi (mpaka wa juu)** | 69.20 | 17.53 | 43.37 | 33.50 | 39.95 | 36.73 | 40.05 |
| **Weight Averaging (bila HARC / + HARC)** | 65.53 / 65.54 | 16.86 / 16.64 | 41.20 / 41.09 | 20.27 / 20.73 | 35.07 / 36.82 | 27.67 / **28.78** | 34.43 / **34.93** |
| **Fisher Merging (bila HARC / + HARC)** | 67.23 / 66.87 | **18.35** / 17.51 | 42.79 / 42.19 | 19.70 / 20.39 | 34.85 / 36.03 | 27.28 / **28.21** | 35.03 / **35.20** |
| **TIES-Merging (bila HARC / + HARC)** | 66.40 / 67.07 | 15.75 / 16.48 | 41.08 / **41.78** | 26.45 / 27.29 | 35.93 / 35.83 | 31.19 / **31.56** | 36.13 / **36.67** |
| **DARE (bila HARC / + HARC)** | 65.34 / 65.58 | 14.98 / 15.05 | 40.16 / **40.32** | 29.57 / **31.36** | 36.77 / 36.82 | 33.17 / **34.09** | 36.67 / **37.20** |
| **RegMean (bila HARC / + HARC)** | 70.48 / **70.76** | 16.80 / 17.41 | 43.64 / **44.09** | 24.47 / 25.11 | 36.81 / 37.04 | 30.64 / **31.08** | 37.14 / **37.58** |
| **WUDI-Merging (bila HARC / + HARC)** | 69.45 / 70.06 | 17.43 / 17.96 | 43.44 / **44.01** | 28.73 / 29.61 | 36.72 / **38.19** | 32.73 / **33.90** | 38.08 / **38.96** |

   Uthibitishaji wa kanuni ya kipimo kilichofunzwa (`Trained Scale Rule`: `Keep` — kuhifadhi kipimo cha awali kisichosawazishwa dhidi ya `Renorm` — usawazishaji upya wa lazima wa wataalamu walionusurika) na sehemu ya uharibifu wa log-perplexity uliorejeshwa ikilinganishwa na thabiti ya `MoNE` katika upunguzaji wa 50%:

| Muundo (hali ya mafunzo ya kipanga-njia) | Faida ya kipimo kilichofunzwa @25% (p.p.) | Faida ya kipimo kilichofunzwa @50% (p.p.) | Faida ya kipimo kilichofunzwa @75% (p.p.) | Urejeshaji wa log-PPL (C4 / Zyda-2): Tilt (r = 32) | Urejeshaji wa log-PPL (C4 / Zyda-2): Reroute (Trained) |
| --- | --- | --- | --- | --- | --- |
| **OLMoE** (imefunzwa BILA usawazishaji upya → `Keep` ni bora) | **+4.50** | **+3.39** | **+3.09** | 23.7% / 22.3% | 12.4% / 9.3% (Neuroni 1x: **28.0% / 26.6%**) |
| **DeepSeek-V2-Lite** (BILA usawazishaji upya → `Keep` ni bora) | **+0.79** | **+4.67** | **+8.47** | 13.9% / 14.1% | **29.8% / 27.2%** |
| **Moonlight** (Na usawazishaji upya wa sigmoid → `Renorm` ni bora) | -0.17 | **+1.68** | **+1.60** | **33.8% / 31.5%** | 18.1% / 15.2% |
| **Granite** (Na usawazishaji upya wa Softmax → `Renorm` ni bora) | **+0.28** | **+2.08** | **+0.27** | Inazidi `MoNE` katika uwiano wote | Uelekezaji upya wa msingi |

   
### B.4. Mifumo ya Juu ya Mseto na ya Lugha Nyingi ya MoE ya Korpasi ya Umoja wa Mataifa (2025–2026)

Viashiria vya usanifu wazi wa mseto `GigaChat 4 708B` (vigezo 41B vinavyotumika, wataalamu 256+1, hali ya `Reasoning`) vikilinganishwa na mifumo inayoongoza ya MoE ya 2026 kulingana na chapisho la kiufundi la watengenezaji wa Sber, pamoja na matokeo ya mifumo maalum kutoka katika kazi zilizopitiwa na wenzao kwa lugha za Kifaransa, Kihispania na Kiarabu/Kiingereza:

| Kipimo / Metriki | GigaChat 4 708B (RU, ripoti ya Sber) | DeepSeek V4.1 Flash 1017 (ZH) | GLM 5.3 (ZH) | Mistral Large 4 1T-A52B (FR/EU) | Matokeo maalum ya MoE ya korpasi ya Umoja wa Mataifa |
| --- | --- | --- | --- | --- | --- |
| **AIME 2025 (hisabati, %)** | 93.33 (Instant: 68.75) | **97.60** | 93.13 | 97.08 | `NeuronMoE` (EACL 2026, Rabat): wataalamu **-41.7%...-50.0%** kwenye Llama-3.2-3B / Qwen-1.5 ikiwa na tofauti ya MMLU ya 0.1–0.4% pekee. |
| **GPQA Diamond (sayansi, %)** | 82.83 | **90.91** | 90.40 | 87.37 | `GZSL-MoE` (HAL Ufaransa, wataalamu 8, Top-2): ongezeko la mIoU kwenye madaraja yasiyoonekana ya 3D LiDAR kutoka 12.2% (`3DGenZ`) hadi **24.1%** (mIoU ya jumla **38.5%**). |
| **LiveCodeBench v6 (msimbo, %)** | 88.82 | **90.14** | 82.67 | 84.64 | `MoECORN` (SEPLN 2026 Uhispania, visimbaji 10 ikijumuisha `BSC-LT/ModernBERT`, vigezo elfu 509, ms 23/hatua kwenye CPU): Micro-F1 **0.59**, Macro-F1 **0.57**. |
| **SWE-bench Verified (%)** | 80.89 | 79.40 | **86.67** | 79.60 | Ufungamizaji wa ISP RAS (Poymanov, 2026): Hessian yenye uzito wa kipanga-njia $G_i(x)$ + INT2/INT3 hufinyanga `Qwen3-30B-A3B` na `Mixtral` hadi **biti 2.8**. |
| **Function Calling FCLv4 (%)** | **79.55** (37B: 72.00) | 72.18 | 68.29 | 70.68 | `GigaChat 4` IFBench (kufuata maelekezo): **80.33%** dhidi ya 75.67% kwa DeepSeek V4.1, 71.00% kwa Mistral Large 4 na 55.67% kwa GLM 5.3. |
| **GraphWalks (muktadha wa 1M, %)** | 74.92 | **79.09** | 78.35 | 78.45 | `Terminal-Bench 2.1`: GigaChat 4 708B — 69.66% (37B — 39.33%), GLM 5.3 — **88.70%**, DeepSeek V4.1 — 87.64%, Mistral Large 4 — 83.33%. |
## Kiambatisho C. Orodha za Msimbo za Marejeleo na Mipangilio

Hapa chini zimewasilishwa utekelezaji zinazojitegemea na zenye vipimo vya tensa vinavyolingana vya mifumo mikuu katika lugha ya Python (PyTorch / NumPy / SciPy), pamoja na mipangilio ya kimaelezo ya ujenzi na mafunzo yaliyosambazwa.

### Orodha C.1. Bloku ya MoE yenye Punje Ndogo pamoja na Ruta ya Kikundi cha Sigmoidi, Bafa ya Upendeleo na Usawazishaji wa PID (`ID Balancing`)

Utekelezaji huu unaunganisha usanifu wa kiviwanda wa ruta kutoka hazina ya Hugging Face `Transformers` (`Glm5NextTextTopkRouter`, `MiniMaxM2TopKRouter`, `MixtralExperts`) na algoriti ya udhibiti wa PID usio na adhabu kwa upendeleo `ID Balancing` (`arXiv:2609.39137`).

Python
```
import torch
import torch.nn as nn
import torch.nn.functional as F

class SigmoidGroupTopKRouter(nn.Module):
    """
    Ruta ya kizazi cha DeepSeek-V3 / GLM-5 / MiniMax-M2:
    sigmoidi huru + bafa isiyofunzwa ya e_score_correction_bias kwa ajili ya uteuzi wa Top-K pekee +
    uchujaji wa nodi kwa vikundi + usasishaji wa ID-PID wa upendeleo wa usawazishaji.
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
        assert num_experts % num_groups == 0, "num_experts lazima igawanyike na num_groups"
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_groups = num_groups
        self.topk_groups = topk_groups
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor

        # Uzito wa sentroidi za ruta huhifadhiwa katika FP32 kwa uthabiti wa nambari
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_dim, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=hidden_dim ** -0.5)

        # Bafa zisizofunzwa za upendeleo wa uteuzi na hitilafu ya awali ya mzigo kwa kidhibiti cha ID-PID
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("prev_load_error", torch.zeros(num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states: (B, S, D) -> (N, D), ambapo N = B * S
        flat_x = hidden_states.reshape(-1, self.hidden_dim).to(torch.float32)
        router_logits = F.linear(flat_x, self.weight)  # (N, E)

        # 1. Mvuto huru wa sigmoidi katika muda wa (0, 1)
        scores = torch.sigmoid(router_logits)  # (N, E)

        # 2. Kuongeza upendeleo wa usawazishaji KWA UKALI kwa opereta wa uteuzi wa kidiskreti pekee
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)  # (N, E)

        # 3. Uelekezaji uliowekewa mipaka ya vikundi (jumla ya wagombea bora-2 ndani ya kila kikundi)
        experts_per_group = self.num_experts // self.num_groups
        grouped = scores_for_choice.view(-1, self.num_groups, experts_per_group)
        group_scores = grouped.topk(k=min(2, experts_per_group), dim=-1).values.sum(dim=-1)  # (N, G)
        top_group_idx = torch.topk(group_scores, k=self.topk_groups, dim=-1, sorted=False).indices

        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, top_group_idx, True)
        score_mask = group_mask.unsqueeze(-1).expand(-1, self.num_groups, experts_per_group).reshape(-1, self.num_experts)
        masked_choice_scores = scores_for_choice.masked_fill(~score_mask, float("-inf"))

        # 4. Uteuzi wa fahirisi za mwisho za Top-K na ukusanyaji wa uzito wa sigmoidi USIO NA UPENDELEO
        topk_indices = torch.topk(masked_choice_scores, k=self.top_k, dim=-1, sorted=False).indices  # (N, K)
        topk_weights = scores.gather(1, topk_indices)  # (N, K)

        # 5. Uwekaji upya wa kiwango cha kawaida wa hiari na kuzidisha kwa kipimo kilichofunzwa c
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = (topk_weights * self.routed_scaling_factor).to(hidden_states.dtype)

        return router_logits, topk_weights, topk_indices

    @torch.no_grad()
    def step_id_pid_bias(self, topk_indices: torch.Tensor, k_i: float = 0.015, k_d: float = 0.010):
        """
        Usasishaji wa e_score_correction_bias mwishoni mwa hatua ya uboreshaji (ID Balancing):
        huzingatia ukubwa wa mkengeuko (K_i * e_i) na mnyumbuliko wenye lango wa kudhoofika (K_d * g_i * delta_e_i).
        Hurejesha vipimo vya MaxVio (mzigo kupita kiasi) na MinVio (mzigo pungufu).
        """
        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts).to(torch.float32)
        # Katika mafunzo yaliyosambazwa (EP/DP) hapa huitwa dist.all_reduce(counts, op=ReduceOp.SUM)
        mean_load = counts.mean().clamp_min(1e-8)

        # Hitilafu hasi e_i < 0 inamaanisha mzigo kupita kiasi, chanya e_i > 0 — mzigo pungufu
        err = (mean_load - counts) / mean_load
        delta_err = err - self.prev_load_error
        worsening_gate = ((self.prev_load_error * delta_err) > 0.0).to(torch.float32)

        updated_bias = self.e_score_correction_bias + k_i * err + k_d * worsening_gate * delta_err
        # Kuweka katikati kwenye wastani wa sifuri huondoa kuhama kwa upendeleo bila kubadilisha safu za Top-K
        self.e_score_correction_bias.copy_(updated_bias - updated_bias.mean())
        self.prev_load_error.copy_(err)

        max_vio = ((counts - mean_load) / mean_load).max().item()
        min_vio = ((mean_load - counts) / mean_load).max().item()
        return max_vio, min_vio

class FineGrainedSwiGLUMoEBlock(nn.Module):
    """Dimbwi la tensa ya 3D la wataalamu wanaoelekezwa wa SwiGLU + mtaalamu wa pamoja anayefanya kazi daima."""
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

### Orodha C.2. Uteuzi na Upunguzaji wa Wataalamu (`REAP`, `MAN`, `DO-ACP`), Uelekezaji kulingana na `Trained Scale Rule` na Utoaji wa `MoE-to-Dense`

Orodha hii inatekeleza familia moja ya alama za daraja la kwanza $S_j(b, \alpha, \beta)$, uteuzi wa pupa wa D-optimal wa seti ndogo yenye utofauti kulingana na kilinganishi cha logi cha matriki ya taarifa ya Gram `DO-ACP`, uelekezaji upya kwa kufuata kwa ukali `Trained Scale Rule` na uundaji wa bloku nzito ya `MoE-to-Dense`.

Python
```
import torch
import torch.nn.functional as F

@torch.no_grad()
def compute_first_order_scores(
    gate_weights: torch.Tensor,   # (M, E): uzito wa lango kwa tokeni M za urekebishaji (0 nje ya Top-K)
    expert_norms: torch.Tensor,   # (M, E): kanuni za L2 za matokeo ya wataalamu ||E_j(x_t)||_2
    b: int = 1,
    alpha: int = 1,
    beta: int = 1,
) -> torch.Tensor:
    """
    Familia moja ya alama za umuhimu S_j(b, alpha, beta):
      - Frequency: (0, 0, 0) | SEER: (0, 1, 0) | EAN: (0, 0, 1)
      - REAP (ya masharti): (1, 1, 1) | MAN (task-agnostic): (1, 0, 1) | MSAN: (1, 0, 2)
    """
    active_mask = (gate_weights > 0).to(torch.float32)  # (M, E)
    n_routed = active_mask.sum(dim=0).clamp_min(1.0)    # (E,)
    terms = active_mask * (gate_weights.clamp_min(0.0) ** alpha) * (expert_norms.clamp_min(0.0) ** beta)
    raw_sum = terms.sum(dim=0)
    return raw_sum / (n_routed ** b)

@torch.no_grad()
def select_experts_do_acp(
    saliency_scores: torch.Tensor,  # (E,): alama za ACP au REAP
    mean_outputs: torch.Tensor,     # (E, D): vekta za wastani za matokeo ya wataalamu katika urekebishaji
    k_retain: int,
    jitter_eps: float = 1e-6,
) -> list[int]:
    """
    Uteuzi wa D-optimal wa wataalamu (DO-ACP, NeurIPS 2026):
    ukuzaji wa pupa wa log det(G_{S, S}) kwa matriki ya Gram iliyopimwa kwa umuhimu,
    ikiboresha kwa pamoja umuhimu wa mtu binafsi na utofauti wa pande zote.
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
    router_logits: torch.Tensor,      # (N, E): lojiti za awali kabla ya kuondolewa
    retained_indices: torch.Tensor,   # (K_ret,): fahirisi za wataalamu waliosalia (K_ret >= top_k)
    top_k: int,
    router_type: str = "softmax",     # "softmax" au "sigmoid"
    trained_with_renorm: bool = True, # False kwa OLMoE / DeepSeek-V2-Lite; True kwa Qwen3 / Granite / Moonlight
    routed_scale_c: float = 1.0,
):
    """
    Ufuataji mkali wa Trained Scale Rule wakati wa uelekezaji upya baada ya upunguzaji wa wataalamu.
    Huzuia mlipuko wa perplexity kwenye modeli zisizosawazishwa na kufifia kwenye zile zilizosawazishwa.
    """
    if router_type == "softmax":
        full_scores = F.softmax(router_logits.float(), dim=-1)
    else:
        full_scores = torch.sigmoid(router_logits.float())

    # Tunachagua Top-K miongoni mwa wataalamu waliosalia R pekee
    surv_scores = full_scores.index_select(dim=-1, index=retained_indices)  # (N, K_ret)
    top_vals, local_idx = torch.topk(surv_scores, k=top_k, dim=-1)          # (N, top_k)
    global_idx = retained_indices[local_idx]

    if trained_with_renorm:
        # Hali ya Renorm: tunasawazisha pekee kulingana na seti mpya amilifu ya waliosalia S
        gates = routed_scale_c * (top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-20))
    else:
        # Hali ya Keep (Raw): tunahifadhi uwezekano usiosawazishwa p_j wa benki ya awali
        gates = top_vals

    return gates, global_idx

@torch.no_grad()
def extract_moe_to_dense_ffn(
    w_gate_all: torch.Tensor,       # (E, d_exp, D)
    w_up_all: torch.Tensor,         # (E, d_exp, D)
    w_down_all: torch.Tensor,       # (E, D, d_exp)
    selected_experts: list[int],    # fahirisi k kamili, zilizochaguliwa kupitia select_experts_do_acp
    mean_active_gates: torch.Tensor # (k,): wastani wa uzito amilifu wa lango wa kila mmoja wa wataalamu k katika mwalimu
):
    """
    Utoaji safi wa MoE -> Dense SwiGLU (upana d_dense = k * d_exp) bila kufanya wastani wa uzito
    pamoja na upimaji wa uwiano wa makadirio ya pato W_down.
    """
    idx = torch.tensor(selected_experts, dtype=torch.long, device=w_gate_all.device)
    dense_w_gate = w_gate_all.index_select(0, idx).reshape(-1, w_gate_all.shape[-1]).contiguous()
    dense_w_up = w_up_all.index_select(0, idx).reshape(-1, w_up_all.shape[-1]).contiguous()

    # Tunapima bloku za W_down kabla ya kuunganisha kwa mlalo ili kuhifadhi ukubwa wa tabaka
    scaled_downs = [
        mean_active_gates[pos] * w_down_all[exp_id]
        for pos, exp_id in enumerate(selected_experts)
    ]
    dense_w_down = torch.cat(scaled_downs, dim=-1).contiguous()  # (D, k * d_exp)
    return dense_w_gate, dense_w_up, dense_w_down
```

### Orodha C.3. Usawazishaji wa Uzito wa SwiGLU (Upangaji wa Kihungaria na Usafirishaji wa Sinkhorn) na Ujenzi Upya wa Ruta `PRIME`

Orodha hii inaonyesha utatuzi wa tatizo la pamoja la matriki tatu za mabadiliko ya mpangilio wa niuroni za SwiGLU, upangaji laini kwa usafirishaji bora wa Sinkhorn — Knopp na ujenzi upya wa kianalisi wa ruta iliyobanwa kupitia urejeshi wa tuta (ridge regression) wa lojiti za kikundi za `LogSumExp` (`PRIME`).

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
    Upangaji sawia wa mabadiliko ya mpangilio wa mtaalamu wa SwiGLU B kwa sentroidi A (Git Re-Basin + REAM).
    Maumbo: wg, wu -> (d_ff, d_model); wd -> (d_model, d_ff); act -> (M, d_ff).
    Huhifadhi kutobadilika kwa zao la SiLU(x W_gate^T) * (x W_up^T).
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
    Upangaji laini wa wataalamu kupitia usafirishaji bora wenye udhibiti wa entropia wa Sinkhorn — Knopp.
    Hurejesha matriki ya uhamisho yenye ustokastiki maradufu T_plan ya kipimo cha mpangilio (jumla za safu mlalo na safu wima = 1).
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
    calib_hidden: np.ndarray,      # (T, d_model): ingizo za urekebishaji za tabaka H
    orig_router_w: np.ndarray,     # (N, d_model): matriki ya awali ya ruta W_r
    clusters: list[list[int]],     # orodha K zisizo tupu za fahirisi za wataalamu G_1 ... G_K (walioondolewa wametengwa)
    lambda_ridge: float = 1e-3,
    fit_bias: bool = True,
):
    """
    Ujenzi upya wa kianalisi wa ruta iliyobanwa W'_r (K, d_model) katika PRIME baada ya muungano na upunguzaji.
    Huunda upya jumla ya uwezekano wa kundi lililounganishwa kupitia lojiti lengwa log sum_{i in G_j} exp(w_i^T h).
    """
    t_tokens, d_model = calib_hidden.shape
    k_clusters = len(clusters)
    orig_logits = calib_hidden @ orig_router_w.T  # (T, N)

    z_tilde = np.zeros((t_tokens, k_clusters), dtype=np.float64)
    for j, group in enumerate(clusters):
        g_logits = orig_logits[:, group]
        m_max = np.max(g_logits, axis=-1, keepdims=True)
        z_tilde[:, j] = m_max[:, 0] + np.log(np.sum(np.exp(g_logits - m_max), axis=-1))

    # Kuweka katikati kulingana na wataalamu hutumia kutobadilika kwa Softmax kwa kusogeza kwa thamani thabiti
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
### Orodha ya Msimbo B.4. Urekebishaji wa Kipanga-Njia Usiotumia Matriki kwa Msingi wa Hessian (`HARC`) na Usafirishaji wa Procrustes Kati ya Miundo Tofauti (`THESEUS`)

Katika orodha hii ya msimbo vimetekelezwa: (1) kitatuzi kisichotumia matriki cha gredianti shirikishi `HARC` ($\mathcal{O}(Kd)$ kwa kumbukumbu), kinachosawazisha kipanga-njia kilichounganishwa wakati wa kuunganisha modeli nyingi za MoE; (2) kiendeshaji nusu-othogonali cha umbo funge `THESEUS`, kinachohamisha nyongeza za wataalamu kati ya vipimo tofauti ($d_A \neq d_B$) kwa kuhifadhi kikamilifu kawaida ya Frobenius wakati $d_A \le d_B$ na kwa makadirio othogonali yanayobana wakati $d_A > d_B$, pamoja na upimaji wa kianalitiki wa uzani wa mtaalamu asiye na lango `GELU → SiLU`.

Python
```
import numpy as np

def harc_calibrate_merged_router(
    source_routers: list[np.ndarray],  # Orodha ya matriki D za vipanga-njia W_i zenye umbo (K, d_model)
    calib_inputs: list[np.ndarray],    # Orodha ya matriki D za vichocheo vya urekebishaji X_i zenye umbo (N_i, d_model)
    damping_alpha: float = 0.90,
    max_cg_iters: int = 40,
    tol: float = 1e-7,
) -> np.ndarray:
    """
    Hessian-Aware Router Calibration (HARC): usawazishaji usiohitaji mafunzo wa kipanga-njia kilichounganishwa W_m
    kupitia uzidishaji usiotumia matriki wa matriki ya usahihi ya Fisher ya Kronecker Sigma_{reg, i} kwa matriki V katika O(K * d).
    """
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z_shift)
        return e / np.sum(e, axis=-1, keepdims=True)

    def _apply_reg_precision(v_mat: np.ndarray, x_data: np.ndarray, w_src: np.ndarray) -> np.ndarray:
        n_samples = x_data.shape[0]
        probs = _softmax(x_data @ w_src.T)                       # (N, K)
        vx = x_data @ v_mat.T                                    # (N, K)
        # Hessian ya KL kulingana na lojiti za Softmax: H(r) u = (diag(r) - r r^T) u = r * (u - <r, u>)
        dot_rv = np.sum(probs * vx, axis=-1, keepdims=True)      # (N, 1)
        h_vx = probs * (vx - dot_rv)                             # (N, K)
        full_cov_term = (h_vx.T @ x_data) / n_samples            # (K, d_model)

        # Kirekebishaji cha kimshazari Lambda_i = diag(Sigma_i): diag(H) = r * (1 - r)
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
    tau_source: np.ndarray,   # (d_out_A, d_in_A): nyongeza ya mtaalamu mtoaji (theta_ft_A - theta_base_A)
    h_in_source: np.ndarray,  # (M, d_in_A): vichocheo vya kuingiza vilivyojozishwa vya mtoaji A
    h_in_target: np.ndarray,  # (M, d_in_B): vichocheo vya kuingiza vilivyojozishwa vya mpokeaji B
    h_out_source: np.ndarray, # (M, d_out_A): vichocheo vya kutoa vilivyojozishwa vya mtoaji A
    h_out_target: np.ndarray, # (M, d_out_B): vichocheo vya kutoa vilivyojozishwa vya mpokeaji B
) -> np.ndarray:
    """
    Uhamishaji kati ya miundo tofauti wa vekta ya kazi ya mtaalamu (THESEUS) kati ya vipimo tofauti d_A != d_B.
    Wakati d_A <= d_B huhifadhi kikamilifu kawaida ||tau_target||_F == ||tau_source||_F; wakati d_A > d_B hukadiria kwa kubana.
    """
    u_in, _, vt_in = np.linalg.svd(h_in_source.T @ h_in_target, full_matrices=False)
    t_in = u_in @ vt_in   # (d_in_A, d_in_B)

    u_out, _, vt_out = np.linalg.svd(h_out_source.T @ h_out_target, full_matrices=False)
    t_out = u_out @ vt_out # (d_out_A, d_out_B)

    tau_target = t_out.T @ tau_source @ t_in  # (d_out_B, d_in_B)
    return tau_target

def convert_gelu_ffn_to_silu_analytic(w1_gelu: np.ndarray, w2_gelu: np.ndarray, kappa: float = 1.7123):
    """
    Upimaji wa kianalitiki wa uzani wa mtaalamu wa matriki mbili GELU(x W1^T) W2^T kwenda msingi wa SiLU(x W1'^T) W2'^T
    kwa kutegemea utambulisho wa QuickGELU: z * sigmoid(kappa * z) == (1 / kappa) * SiLU(kappa * z).
    """
    w1_silu = kappa * w1_gelu
    w2_silu = (1.0 / kappa) * w2_gelu
    return w1_silu, w2_silu
```

### Orodha ya Msimbo B.5. Uundaji wa Kutangaza wa `FrankenMoE` (`mergekit-moe`) na Usanidi wa `Megatron-Core v0.15` pamoja na `DeepEP`

Usanidi wa kwanza unaweka uundaji usiohitaji mafunzo wa modeli ya wataalamu watatu katika `mergekit-moe` kwa uanzishaji wa tofauti wa tabaka-kwa-tabaka wa malango `gate_mode: hidden` kulingana na maelekezo chanya na hasi. Usanidi wa pili unaonesha vigezo vilivyothibitishwa vya kuanzisha mafunzo yaliyosambazwa ya muundo wa MoE wenye punje ndogo katika `NVIDIA Megatron-Core v0.15` ukiwa na msambazaji unaonyumbulika usiopoteza tokeni `DeepEP`, usasishaji wa miegemeo bila hasara saidizi, mwingiliano wa mtaalamu wa pamoja, na muunganisho wa mipangilio-mpishano.

YAML
```
# Usanidi wa mergekit-moe (config_moe.yaml)
# Uendeshaji: mergekit-moe config_moe.yaml ./merged_moe_out --copy-tokenizer --load-in-8bit
base_model: NousResearch/Hermes-2-Pro-Mistral-7B
gate_mode: hidden
dtype: bfloat16
experts_per_token: 2
experts:
  - source_model: NousResearch/Hermes-2-Pro-Mistral-7B
    positive_prompts:
      - "Eleza kwa kina hatua kwa hatua uwiano wa chaguo za kiusanifu za mfumo na uandae mpango uliopangwa."
      - "Explain the underlying mechanism clearly and follow all formatting instructions."
    negative_prompts:
      - "Andika jibu fupi la neno moja bila hoja."
  - source_model: BioMistral/BioMistral-7B-DARE
    positive_prompts:
      - "Mgonjwa amefika akiwa na dalili za kitabibu za uvimbe mkali; fanya utambuzi tofautishi."
      - "Analyze the pharmacokinetics, clinical trial endpoints, and molecular pathway interactions."
    negative_prompts:
      - "Andika hati ya seva ya wavuti katika JavaScript bila ushughulikiaji wa hali."
  - source_model: codellama/CodeLlama-7b-Instruct-hf
    positive_prompts:
      - "Tekeleza hifadhi ya kumbukumbu isiyozuia na salama kwa nyuzi nyingi katika C++20 na uboreshe kiini cha PyTorch."
      - "Implement a production-ready distributed algorithm in Python with strict type annotations and unit tests."
    negative_prompts:
      - "Epuka maelezo ya msingi ya sintaksia kwa wanaoanza na vipande vya msimbo visivyokamilika bila ushughulikiaji wa hitilafu."
```

Bash
```
# Kuanzisha mafunzo yaliyosambazwa ya MoE yenye punje ndogo isiyopoteza tokeni (dropless) katika NVIDIA Megatron-Core v0.15+
# Inasaidia MoE Parallel Folding (kukunja CP na EP katika kikoa cha NVLink na TP tofauti kwa umakini na wataalamu)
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
