# Upasuaji wa Baada ya Mafunzo wa Nafasi ya Uzito ya Miundo Mikubwa ya Lugha: Uhariri wa Maarifa, Uondoaji wa Kukataa (Abliteration) kwa Wataalamu na Vipanga-njia, Usahaulishaji Unaoongozwa na Upunguzaji wa Kimuundo wa Vigezo

Kufikia Desemba 2026, udhibiti wa baada ya mafunzo wa nafasi ya vigezo vya miundo mikubwa ya lugha (LLM) umeunda taaluma moja ya kikokotozi inayowezesha kubadilisha kwa mwelekeo mahususi uhusiano wa kiukweli, vikwazo vya kitabia na topolojia ya kimuundo ya mitandao ya neva bila mafunzo upya kamili. Uingiliaji wowote wa mahali maalum au wa kimuundo katika transfoma iliyofunzwa — uandishi upya wa nukta wa ukweli, uzimaji wa utaratibu wa kukataa (abliteration), uondoaji teule wa alama za sampuli ya mafunzo (usahaulishaji wa kimashine) au ufinyizaji wa vigezo (upunguzaji matawi na upunguzaji wa tensa) — unarejea kwenye muunganiko wa waendeshaji juu ya tensa ya uzito ya umbo la $W' = \mathcal{Q}\!\left((W + \Delta_{\text{edit}} + \Delta_{\text{unlearn}} - \Pi_{\text{ablit}} W) \odot M_{\text{prune}}\right)$, ambapo mabadiliko ya kujumlisha $\Delta$, waendeshaji wa makadirio $\Pi$, vinyago adimu $M_{\text{prune}}$ na mwendeshaji wa ukuantishaji $\mathcal{Q}$ hutenda kazi katika nafasi ya pamoja ya uamilishaji wa mkondo wa mabaki. Monografia hii inapanga kwa utaratibu mfumo wa kihisabati, mifumo ya kialgorithmi na mipaka ya kijaribio ya mikondo hii minne kwa transfoma nzito na miundo adimu ya mchanganyiko wa wataalamu (Mixture-of-Experts, MoE) kwa kutegemea machapisho yaliyopitiwa na wenza na makala za awali katika lugha sita rasmi za Umoja wa Mataifa — Kiingereza, Kirusi, Kichina, Kifaransa, Kihispania na Kiarabu — pamoja na lugha ya Kijapani na Kireno.

Mchanganyiko mtambuka wa matokeo ya kijaribio unabainisha kanuni tatu za kimsingi za upasuaji wa baada ya mafunzo wa uzito. Kwanza, uandishi upya wa mahali maalum wa vigezo bila vihifadhi-hali vikali vya kijiometri huharibu uwiano wa uwakilishi wa ndani wakati wa upanuzi wa mtiririko: mbinu za uhariri za kizazi cha kwanza (ROME, MEMIT) wakati wa uingizaji mfululizo wa ukweli mmoja mmoja hupitia mpito wa awamu kutoka kudhoofika kwa taratibu hadi kuporomoka kwa maafa baada ya marekebisho 100–4000 kutokana na mkusanyiko wa mkengeuko wa $L_2$ wa tabaka zinazorekebishwa. Uakisi wa kiothogonali wa mabadiliko ndani ya nafasi-sufuri ya kushoto ya funguo zinazohifadhiwa (AlphaEdit, MoEEdit) hukandamiza mwingiliano wa daraja la kwanza katika kiwango cha hadi marekebisho 2000 mfululizo, lakini hupoteza dhamana za kihisabati katika miundo yenye urekebishaji-baada usio wa mstari wa matawi (kama vile `post_feedforward_layernorm` katika Gemma-2) na huonyesha uhamishaji dhaifu wa lugha-mtambuka kati ya lugha zilizo mbali kitipolojia kutokana na anisotropia ya uwakilishi uliofichika. Pili, katika miundo adimu ya MoE, upangaji-njia wa kinamna huunda «njia ya mkato ya uboreshaji» (alignment/unlearning shortcut): katika upatanishi wa usalama na katika usahaulishaji wa kimashine pia, masasisho ya mteremko hupanga upya uzito wa kipanga-njia badala ya kurekebisha wataalamu wenyewe, na kuacha maarifa hatari au ya faragha yakiwa hayajaguswa ndani ya wataalamu wasiotenda kazi na yakiwa hatarini kwa upangaji-njia wa kulazimishwa (Expert Forcing) na ufunikaji wa nukta wa nyuroni za kukataa (GateBreaker, ambapo kusufurisha chini ya 2.9% ya nyuroni huongeza wastani wa mafanikio ya mashambulizi katika miundo minane ya MoE kutoka 7.4% hadi 64.9%). Tatu, waendeshaji wa urekebishaji na upunguzaji wa vigezo hawana sifa ya kubadilishana: usahaulishaji wa ukadiriaji wenye hatua ndogo ya kujifunza hukutana katika viwango vya chini vyembamba vyenye mpindo mkubwa wa chaguo la hasara, jambo ambalo hufanya ukuantishaji wa biti 4 unaofuata kurejesha kwa wastani hadi 83% ya maarifa «yaliyofutwa» kupitia uviringishaji wa misogezo midogo ya uzito kurudi katika seli za awali za ukuantishaji, ilhali vinyago sufuri vya upunguzaji matawi huunda mkondo wa pembeni kwa urejeshaji wa matriki wa daraja la chini wa dhana zilizofutwa.

Monografia hii imegawanywa katika kiini cha kinadharia na kimekanika (Sura za 1–5), kinachojumuisha uundaji wa milinganyo, uchambuzi wa ugumu wa kikokotozi na uchanganuzi wa masharti ya mpaka ya kila mfumo, na sehemu nne za matumizi (Viambatisho A–D), ambavyo vinawasilisha chati za kijaribio za paneli nyingi (Kiambatisho A), michoro ya kimuundo na kijiometri (Kiambatisho B), utekelezaji wa kiprogramu wa algoriti kwa Python/PyTorch (Kiambatisho C) na mkusanyiko wa istilahi na maarifa ya kisayansi wa lugha nyingi kwa mapokeo manane ya lugha (Kiambatisho D).
## Sura ya 1. Uhariri wa Ndani na wa Kimataifa wa Uzito: Kutoka Kumbukumbu Shirikishi ya Daraja la Kwanza hadi Makadirio katika Nafasi-Sifuri na Masasisho ya Tensa ya MoE

### 1.1. Ufuatiliaji wa Kisababishi na FFN kama Kumbukumbu Shirikishi ya Mstari: Muundo wa Kihisabati wa ROME, MEMIT na PMET

Mtazamo wa "bainisha mahali, kisha hariri" (locate-then-edit) unategemea tafsiri ya mitandao ya safu-mbili (FFN / MLP) ya transfoma ya kiotomatiki (autoregressive transformer) kama kumbukumbu shirikishi ya mstari ya aina ya "ufunguo — thamani". Katika kikusanyaji-msimbo (decoder) cha kawaida, hali iliyofichwa ya tokeni $t$ kwenye safu $l$ husasishwa kando ya mtiririko wa ziada wa mabaki (residual stream):

$h_t^{(l)} = h_t^{(l-1)} + a_t^{(l)} + m_t^{(l)}, \quad m_t^{(l)} = W_{\text{down}}^{(l)} \, \sigma\!\left(W_{\text{up}}^{(l)} \gamma\!\left(h_t^{(l-1)}\right)\right)$ au, katika usanifu wa kisasa wa SwiGLU, $m_t^{(l)} = W_{\text{down}}^{(l)} \!\left(\sigma(W_{\text{gate}}^{(l)} x) \odot \phi(W_{\text{up}}^{(l)} x)\right)$, ambapo $\gamma(\cdot)$ inaashiria urekebishaji wa safu, vekta ya baada ya uanzishaji isiyo ya mstari $k = \sigma(\cdot) \in \mathbb{R}^{d_{\text{ff}}}$ inachukua jukumu la "ufunguo" wa taarifa, na matriki ya pato $W_{\text{down}}^{(l)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ inaiwakilisha kuwa vekta ya "thamani" $m_t^{(l)}$.

Ili kutambua nodi zinazopatanisha upatikanaji wa utatu wa ukweli $(s, r, o)$ (mhusika $s$, uhusiano $r$, kitu $o$), Meng na waandishi wenzake walianzisha utaratibu wa ufuatiliaji wa kisababishi (causal tracing) unaotegemea uchambuzi wa upatanishi. Mtandao huendeshwa katika hali tatu: uendeshaji "safi" hutoa uwezekano wa msingi wa kitu lengwa $P[o]$; uendeshaji "uliochafuliwa" kwa kuongeza kelele ya Gaussian $\epsilon \sim \mathcal{N}(0, \nu)$ kwenye uwakilishi wa awali (embeddings) wa tokeni za mhusika $h_i^{(0)}$ hupunguza uwezekano hadi $P^*[o]$, ukibainisha athari kamili $\text{TE} = P[o] - P^*[o]$; uendeshaji wa tatu, "uliorejeshwa", hurejesha thamani safi kwa hali moja iliyofichwa $h_i^{(l)}$ huku ukiweka ingizo lenye kelele, ukipima athari isiyo ya moja kwa moja ya kisababishi (Indirect Effect, IE):

$\text{IE}\!\left(h_i^{(l)}\right) = P^{*,\, h_i^{(l)}}[o] - P^*[o]$ Kuchukua wastani wa IE kwenye sampuli ya ukweli kunaonyesha mkusanyiko mkubwa wa mchango wa kisababishi katika MLP za safu za kati kwenye nafasi ya tokeni ya mwisho ya jina la mhusika $S$. Kwa kuzingatia uchunguzi huu, mbinu ya Rank-One Model Editing (ROME) inaunda uingizaji wa jozi mpya $(k^*, v^*)$ juu ya matriki $W$, ambayo tayari inahifadhi jozi $n$ za $(K, V)$ kwa maana ya kosa dogo zaidi la mraba $\min_W \|WK - V\|_F^2$ (inayokidhi mlingano wa kawaida $W K K^\top = V K^\top$), kama tatizo la uboreshaji wenye masharti na kikwazo cha mstari cha usawa $\hat{W} k^* = v^*$. Kazi ya Lagrange yenye vekta ya vizidishi $\Lambda \in \mathbb{R}^{d_{\text{model}}}$ huandikwa kama:

$\mathcal{L}(\hat{W}, \Lambda) = \frac{1}{2} \|\hat{W} K - V\|_F^2 - \Lambda^\top (\hat{W} k^* - v^*)$ Kusawazisha mnyambuliko wa sehemu kulingana na $\hat{W}$ kuwa sifuri kunatoa $\hat{W} (K K^\top) - V K^\top - \Lambda (k^*)^\top = 0$. Kutoa utambulisho usioathiriwa $W K K^\top = V K^\top$ na kuashiria mabadiliko ya pamoja (covariance) ya funguo yenye ulinganifu, isiyo na upungufu na isiyolengwa katikati kwa $C = K K^\top$ (inayokadiriwa kwa majaribio kama $\lambda \mathbb{E}_k[k k^\top]$ kwenye sampuli ya matini ya jumla) kunasababisha usasishaji wa kichanganuzi wa daraja la 1:

$\hat{W} = W + \Lambda (C^{-1} k^*)^\top = W + \frac{(v^* - W k^*)(C^{-1} k^*)^\top}{(C^{-1} k^*)^\top k^*}$ Ufunguo $k^*$ huhesabiwa kwa kuchukua wastani wa uanzishaji kwenye mkusanyiko wa viambishi awali vya matini nasibu ili kuhakikisha kutobadilika kwa muktadha, ilhali vekta lengwa $v^*$ hupatikana kwa uboreshaji wa mteremko wa upotevu wa entropi-msalaba katika kutabiri kitu kipya $o^*$ pamoja na urekebishaji wa utofauti wa KL ili kuhifadhi sifa za msingi za mhusika $s$. Hata hivyo, tafiti zilizofuata kuhusu ufafanuzi wa kimakanika (Hase na waandishi wenzake, NeurIPS 2023) zilifichua nuance muhimu ya kimbinu: ukubwa wa athari ya kisababishi IE ya safu fulani unahusiana kwa udhaifu na mafanikio ya kuhariri uzito katika safu hiyo — uchaguzi wa safu ya kuhariri ni muhimu sana kwa utatuzi wa mstari wa uingizaji katika mtiririko wa mabaki, lakini maarifa yenyewe ya ukweli yamesambazwa katika mtandao kwa upana zaidi kuliko nodi iliyobainishwa.

Kwa kuwa marekebisho ya safu moja ya daraja la 1 huelemea kipimo cha matriki moja wakati wa kuandika maelfu ya ukweli kwa wakati mmoja, algoriti ya Mass-Editing Memory in a Transformer (MEMIT) husambaza usasishaji katika mfuatano wa safu muhimu $\mathcal{R} = \{l_1, \dots, l_L\}$ kwa fungu la mahusiano mapya $u$ ya $(K_1, M_1)$. Kupunguza kosa la jumla $\sum_{i=1}^n \|\hat{W} k_i - m_i\|_2^2 + \sum_{i=n+1}^{n+u} \|\hat{W} k_i - m_i\|_2^2$ kuhusiana na ongezeko $\Delta = \hat{W} - W_0$ kunapunguzwa hadi mlingano wa kawaida wa kitalu $(W_0 + \Delta)(K_0 K_0^\top + K_1 K_1^\top) = M_0 K_0^\top + M_1 K_1^\top$, ambapo kwa kuzingatia $W_0 K_0 K_0^\top = M_0 K_0^\top$ inafuata fomula iliyofungwa kwa kila safu $l \in \mathcal{R}$:

$\Delta_l = R_l K_l^\top \left(C_l + K_l K_l^\top\right)^{-1}, \quad R_l = M_1^{(l)} - W_0^{(l)} K_l$ Vekta lengwa ya mabadiliko ya mtiririko wa mabaki $\delta_i = z_i - h_i^{(L)}$, iliyopatikana kwa uboreshaji kwenye safu ya juu muhimu $L$, husambazwa katika safu kama $r_i^{(l)} = \frac{z_i - h_i^{(L)}}{L - l + 1}$ pamoja na ukokotoaji upya wa mfululizo wa funguo za ingizo $K_l$ kutoka chini kwenda juu kadiri matriki za chini zinavyorekebishwa. Katika jaribio la fungu la wakati mmoja la marekebisho 10 000 ya zsRE katika modeli ya GPT-J (6B), MEMIT inafikia alama ya jumla ya 50.7 (ufanisi 96.7%, ujumuishaji kwenye vifafanuzi 89.7%, umaalumu 26.6%), ilhali ROME inashuka hadi alama 2.6 huku umaalumu ukiporomoka hadi 0.9% (tazama paneli ya kati katika Kiambatisho A.1).

Uboreshaji wa kiusanifu wa mpango huu ulipendekezwa katika mbinu ya Precise Model Editing in a Transformer (PMET, Li na waandishi wenzake). Katika MEMIT, mabadiliko yote lengwa ya hali iliyofichwa ya kitalu cha transfoma huandikwa katika uzito wa FFN, licha ya mchango sambamba wa umakini-binafsi wa vichwa vingi (MHSA), unaofanya kazi kama utaratibu wa kutoa muktadha. PMET huboresha kwa pamoja hali zilizofichwa za vipengele vya transfoma na MHSA, lakini husasisha uzito wa FFN pekee kulingana na kipengele chake lengwa, ikibadilisha ugawaji sawa wa mabaki kwa usambazaji kulingana na sheria ya mzizi wa mraba kando ya safu muhimu. Kulingana na uchambuzi wa mapitio wa utafiti wa awali, kwenye marekebisho 10 000 ya kinyume cha ukweli ya CounterFact katika GPT-J (6B), PMET huongeza ufanisi hadi 99.5% na ujumuishaji hadi 92.8% (dhidi ya 98.9% na 88.6% kwa MEMIT huku kukiwa na upungufu mdogo wa umaalumu), na kwenye modeli ya GPT-NeoX (20B) huongeza ujumuishaji kutoka 82.2% hadi 89.4%. Katika tawi lingine linalohusiana la uhariri wenye ufanisi wa vigezo, lililoakisiwa katika majarida ya kitaaluma ya Kichina, mbinu ya RoseLoRA inaanzisha usasishaji teule uliotawanyika ndani ya matriki za urekebishaji za daraja la chini, ikizuia kufifia kwa hariri ya nukta moja katika vigezo vyote vya safu iliyofunzwa awali.

### 1.2. Hesabu ya Kimataifa ya Majukumu na Wahariri-Wakuu wa Miteremko: Task Arithmetic na MEND

Tofauti na uandikaji upya wa utatu mmoja mmoja wa ukweli, uhariri wa kimataifa wa tabia na ujuzi wa kikoa katika nafasi ya uzito hutekelezwa kupitia hesabu ya vekta za majukumu (Task Arithmetic, Ilharco na waandishi wenzake, ICLR 2023). Kwa modeli iliyofunzwa awali $\theta^{\text{pre}} \in \mathbb{R}^P$ na modeli $\theta_t^{\text{ft}}$, iliyoboreshwa zaidi kwenye jukumu $t$, vekta ya jukumu hufafanuliwa kama mabadiliko yenye mwelekeo $\tau_t = \theta_t^{\text{ft}} - \theta^{\text{pre}}$. Shughuli za mstari kwenye vekta hizi huruhusu kuunda vituo vya ukaguzi vya majukumu mengi ($\theta_{\text{new}} = \theta^{\text{pre}} + \sum_t \lambda_t \tau_t$), kuhamisha uwezo katika hali ya zero-shot kwa milingano ya kivekta, na kukandamiza kwa kuchagua ujuzi usiohitajika kwa kubadilisha alama ($\theta_{\text{new}} = \theta^{\text{pre}} - \lambda \tau_t$). Katika majaribio ya waandishi, kutoa vekta ya sumu kulipunguza sehemu ya uzalishaji wa maneno yenye sumu katika modeli za GPT-2 mara 6 (kutoka 4.8% hadi 0.8%) huku kukihifadhi ufasaha wa lugha, na ukanushaji wa vekta za mada katika modeli za CLIP ulipunguza usahihi kwenye majukumu lengwa kwa wastani wa pointi 45.8 za asilimia huku ukipoteza 1–2% tu ya usahihi kwenye mkusanyiko wa udhibiti wa ImageNet, ambapo uteuzi wa uhariri huongezeka mfululizo kadiri ukubwa wa modeli unavyoongezeka.

Sharti la msingi la usahihi wa kujumlisha uzito kwa mstari katika mtandao wa neva usio wa mstari lilifichuliwa na Ortiz-Jimenez na waandishi wenzake (NeurIPS 2023) kupitia muundo wa kiini cha mguso cha mtandao wa neva (Neural Tangent Kernel, NTK). Hesabu ya majukumu hufanya kazi bila mwingiliano haribifu pale ambapo sifa ya utenganishaji wa uzito (weight disentanglement) inatimizwa: mielekeo tofauti $\tau_t$ katika nafasi ya vigezo hubadilisha matokeo ya mtandao katika maeneo yaliyotenganishwa kimaeneo ya nafasi ya utendaji, yanayolingana na vihifadhi vya majukumu husika. Ufanyaji wazi wa mstari wa modeli katika nafasi ya mguso kuzunguka $\theta^{\text{pre}}$ wakati wa uboreshaji huimarisha uwekaji wa kimaeneo wa kazi-halisi za NTK na hukandamiza kwa kiasi kikubwa uharibifu wa pamoja wa ujuzi wakati wa kuunganisha idadi kubwa ya vekta za majukumu.

Kati ya hatua ya mteremko wa kimataifa na suluhisho la kichanganuzi la miraba midogo ya kawaida kuna mtengano wa kimtandao-mkuu wa miteremko ya MEND (Model Editor Networks with Gradient Decomposition, Mitchell na waandishi wenzake, ICLR 2022). Mafunzo ya moja kwa moja ya mtandao-mkuu unaowakilisha matriki ya mteremko $\nabla_{W_\ell} \mathcal{L} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ kuwa usasishaji uliorekebishwa wa ukubwa sawa yangehitaji kiasi cha kumbukumbu cha mraba kulingana na idadi ya uzito. MEND hutumia utambulisho wa mgawanyo wa daraja la 1 kwa mteremko wa safu ya mstari kwenye mfano mmoja:

$\nabla_{W_\ell} \mathcal{L}(x_e, y_e) = \delta_{\ell+1} u_\ell^\top$ ambapo $u_\ell \in \mathbb{R}^{d_{\text{in}}}$ ni vekta ya ingizo ya safu, na $\delta_{\ell+1} \in \mathbb{R}^{d_{\text{out}}}$ ni mteremko wa nyuma kulingana na pato la safu. Uunganishaji $z_\ell = \text{concat}(u_\ell, \delta_{\ell+1})$ hupunguza kipimo cha ingizo cha mtandao-mkuu $g_\ell$ kutoka $d^2$ hadi $2d$. Mtandao wenyewe $g_\ell$ hupangwa kwa vigezo kama mtandao wa safu-mbili uliobanwa wenye matriki za daraja la chini, kiunganishi cha mabaki, na vekta za kila safu za kipimo $s_\ell$ na mabadiliko $o_\ell$ (kwa kanuni ya safu za FiLM), jambo linaloruhusu kushiriki seti mbili tu za vigezo vya mhariri kati ya safu zote za transfoma. Kwa kujifunza kwenye sampuli-kuu kupunguza mchanganyiko wa upotevu wa entropi-msalaba wa uhariri na utofauti wa KL wa ujirani kwenye maingizo nasibu $x_{\text{loc}}$ bila kukokotoa matriki za Hessian za modeli ya msingi, MEND hubadilisha mteremko ghafi kuwa usasishaji uliobainishwa mahali wa daraja la 1 $\tilde{\nabla}_{W_\ell}$ kwa mpito mmoja.

### 1.3. Kuporomoka kwa Awamu Mbili katika Uhariri wa Mtiririko na Makadirio katika Nafasi-Sifuri ya Kushoto (AlphaEdit)

Udhaifu mkubwa wa mbinu za kizazi cha kwanza hujitokeza wakati wa kuhama kutoka majaribio ya moja moja hadi uhariri wa mtiririko wa mfululizo (sequential editing), ambapo modeli hupitia mnyororo wa masasisho $W^{(t)} = W^{(t-1)} + \Delta^{(t)}$. Gupta, Rao na Anumanchipalli (ACL 2024 Findings) walionyesha kwa majaribio kwenye modeli za msingi za GPT2-XL (1.5B) na GPT-J (6B) wakati wa kuingiza mfululizo ukweli wa CounterFact mmoja kwa kila hatua, kwamba ROME na MEMIT hupitia awamu mbili za uharibifu: awamu ya kusahau taratibu marekebisho yaliyowekwa awali na kupungua kwa usahihi kwenye majukumu ya jumla (SST2, MRPC, CoLA, NLI), ikifuatiwa na nukta ya mgeuko — usahau mbaya wa ghafla unaofanya kipimo cha $F_1$ kuwa sifuri kwenye majaribio yote ya kivitendo. Katika mpangilio huu, MEND hupoteza uwezo wa kufanya kazi ($F_1 \to 0$) chini ya marekebisho 100; ROME huporomoka katika kipindi cha kati ya marekebisho 100 hadi 1000 kulingana na mpangilio wa mifano; MEMIT (iliyojaribiwa katika hali ileile ya mfululizo wa moja kwa moja) hudumisha uthabiti kwa muda mrefu zaidi kutokana na usambazaji wa mzigo kati ya safu, lakini bila kuepukika huporomoka kabla ya marekebisho 1500 kwenye GPT-J na karibu marekebisho 4000 kwenye GPT2-XL.

Chanzo halisi cha kushuka huku kwa utendaji ni ongezeko la mfululizo la umbali wa $L_2$ uliorekebishwa kwa idadi ya nyuroni kati ya safu inayorekebishwa na uzito wake wa awali, jambo linalosababisha matokeo ya safu kuacha kuwiana na sehemu iliyobaki ya transfoma iliyogandishwa. Katika ROME ya safu moja, tishio maalum hutokana na "marekebisho yanayolemaza" (disabling edits) — ukweli mmoja mmoja unaosababisha kuruka kwa kipimo cha $L_2$ cha uzito mara elfu moja zaidi ya hariri ya kawaida na kuharibu modeli papo hapo. Zaidi ya hayo, waandishi walibaini upungufu wa uhamishaji wa kiolezo kwenye mkusanyiko wa data wa zsRE: baada ya kuhariri ukweli katika muundo wa swali na jibu, modeli katika takriban 70% ya kesi haiwezi kutoa jibu sahihi inapoulizwa kwa njia ya muendelezo wa asili wa kifungu.

Ili kuondoa kihisabati mgongano kati ya kuandika mahusiano mapya na kuhifadhi yale ya zamani, Fang na waandishi wenzake walipendekeza mbinu ya AlphaEdit (ICLR 2025 Outstanding Paper), inayobadilisha adhabu laini kwenye $K_0$ katika kazi lengwa ya MEMIT kwa makadirio magumu ya mchafuko katika nafasi-sifuri ya kushoto ya matriki ya funguo zinazohifadhiwa $K_0 \in \mathbb{R}^{d_0 \times N_0}$. Kwa kuwa matriki ya mabadiliko ya pamoja isiyolengwa katikati $K_0 K_0^\top \in \mathbb{R}^{d_0 \times d_0}$ ina nafasi-sifuri ya kushoto sawa kabisa na $K_0$, na kipimo chake $d_0$ huamuliwa tu na ukubwa uliofichwa wa safu (maelfu kadhaa) bila kutegemea ukubwa wa mkusanyiko wa matini, mtengano wa thamani za kipekee hufanywa:

$[U_1, \hat{U}] \, \text{diag}(\Lambda_1, \hat{\Lambda}) \, [U_1, \hat{U}]^\top = \text{SVD}\!\left(K_0 K_0^\top\right)$ ambapo matriki-ndogo $\hat{U}$ huundwa kutoka vekta-halisi zinazolingana na thamani-halisi zilizo sifuri na ndogo ($\le 10^{-2}$). Matriki ya makadirio $P = \hat{U} \hat{U}^\top$ ina ulinganifu ($P = P^\top$), ni idempotent ($P^2 = P$) na inakidhi sharti $\Delta P K_0 K_0^\top = 0 \implies \Delta P K_0 = 0$. Kwa hivyo, ndani ya safu ya mstari, kuongeza mchafuko uliokadiriwa $\Delta' = \tilde{\Delta} P$ huhifadhi mahusiano ya awali bila kubadilika: $(W + \tilde{\Delta} P) K_0 = W K_0 = V_0$. Kwa kuondoa kipengele cha ziada chenye $K_0$ na kuhifadhi matriki ya funguo za marekebisho yaliyofanywa awali $K_p$ katika hali ya mtiririko, AlphaEdit hupunguza kazi-kuu:

$J(\tilde{\Delta}) = \left\|(W + \tilde{\Delta} P) K_1 - V_1\right\|_F^2 + \left\|\tilde{\Delta} P\right\|_F^2 + \left\|\tilde{\Delta} P K_p\right\|_F^2$ Kusawazisha mnyambuliko $\frac{\partial J}{\partial \tilde{\Delta}}$ kuwa sifuri kunasababisha suluhisho lililofungwa (utekelezaji wa programu umetolewa katika Orodha ya Msimbo B.1), ambalo huingizwa kwa mstari mmoja wa msimbo katika mikondo ya locate-then-edit na huongeza ufanisi wao wa wastani kwa 36.7%:

$\Delta_{\text{AlphaEdit}} = R K_1^\top P \left(K_p K_p^\top P + K_1 K_1^\top P + I\right)^{-1}, \quad R = V_1 - W K_1$ Kwenye mfululizo wa marekebisho 2000 ya mfululizo (mafungu 20 ya ukweli 100 kila moja) katika modeli ya LLaMA-3-8B kwenye kipimo cha CounterFact, mbinu ya AlphaEdit hufikia ufanisi wa 98.90–99.25%, ujumuishaji wa 93.40–94.22% na umaalumu wa 67.88–68.96% huku ikihifadhi ufasaha wa uzalishaji (Fluency 569.48–622.49), ilhali ROME na MEMIT katika hali kama hiyo ya mtiririko hupoteza mshikamano wa matini.

Wakati huohuo, tafiti za uwezo wa kurudiwa, topolojia ya grafu, na lugha nyingi za miaka ya 2025–2026 zilibainisha vikwazo vitatu muhimu vya wahariri wa makadirio. Kikwazo cha kwanza kinahusiana na uwezo wenye kikomo wa nafasi-sifuri katika mfululizo mrefu kupita kiasi: kulingana na ukaguzi wa urudiaji kwenye LLaMA-3-8B, kadiri idadi jumla ya marekebisho ya CounterFact inavyoongezeka kutoka 2000 hadi 5000, ufanisi wa AlphaEdit hushuka kutoka 99.25% hadi 49.02%, umaalumu — kutoka 68.96% hadi 49.49%, na ufasaha — kutoka 569.48 hadi 324.20 (pamoja na urejeshaji wa kiasi wa vipimo kufikia marekebisho 10 000), jambo linaloakisi kujaa kwa daraja la matriki iliyokusanywa $K_p K_p^\top P$ ndani ya nafasi-ndogo huru (tazama paneli ya juu ya Kiambatisho A.1). Kikwazo cha pili ni cha kiusanifu kabisa: katika modeli za familia ya Gemma-2, pato la mtandao wa safu-mbili kabla ya kujumlishwa na mtiririko wa mabaki hupitia urekebishaji upya usio wa mstari wa `post_feedforward_layernorm` (RMSNorm), hivyo usasishaji wa hali huwa na muundo wa $h \leftarrow h + \text{RMSNorm}\!\left(W_{\text{down}} \sigma(W_{\text{up}} x)\right)$. Kwa kuwa RMSNorm hugawanya vekta nzima ya pato la MLP kwa kipimo chake cha Kiuklidi, kuongeza mchafuko $\Delta W k$, ulio wima kwa $K_0$ *kabla* ya urekebishaji, hubadilisha asili ya mgawanyo ya urekebishaji na huzalisha mchafuko usio sifuri na usio wa mstari $\text{RMSNorm}((W_{\text{down}} + \Delta W)k) - \text{RMSNorm}(W_{\text{down}}k)$ katika mtiririko wote wa mabaki; matokeo yake, ufanisi wa AlphaEdit kwenye Gemma-2 ni 45.25% tu kwenye CounterFact, na usahihi wa uandikaji upya kwenye ZsRE hushuka hadi 0.43%.

Kikwazo cha tatu kinahusu athari za pembeni za kimuundo katika grafu za maarifa na tofauti ya mwelekeo baina ya lugha. Watafiti wa Kijapani Yuzawa, Ishigaki na Maeda (Chuo Kikuu cha Uhandisi wa Umeme cha Tokyo, mkutano wa JSAI 2026) katika majaribio yaliyodhibitiwa kwenye modeli ndogo za lugha (SLM) walichunguza utegemezi wa "athari ya mawimbi madogo" (Ripple Effect / 波及効果 — mabadiliko yasiyokusudiwa ya lojiti kwenye ukweli unaohusiana usio lengwa) kwa topolojia ya grafu ya maarifa na walionyesha kuwa ingawa kwenye grafu nasibu na grafu zenye muundo wa jamii mtawanyiko wa upotoshaji wa pembeni ni mdogo na thabiti, grafu zenye nodi-kitovu na njia fupi huonyesha utofauti mkubwa na milipuko mikali ya upotoshaji kulingana na nukta ya uhariri (wakati huohuo, kundi la Kataoka na Watanabe kutoka NAIST kwenye mkutano wa NLP2026 lilianzisha itifaki ya *Tighter Locality* kwa tathmini kali zaidi ya ukiukaji wa ujirani). Katika nyanja ya lugha nyingi, Mousi, Durrani na Dalvi (QCRI, Doha, mkutano wa ArabicNLP 2025) waligundua kwenye matoleo ya Kiarabu, Kijerumani na Kiingereza ya ZsRE na CounterFact utengano mkubwa wa kilugha wa marekebisho ya vigezo katika LLaMA-2-7B-Chat: ambapo hariri ya ROME kwa Kiingereza hutoa uaminifu wa 97.00% inapokaguliwa kwa Kiingereza (95.42% kwa MEMIT), wakati wa kuuliza ukweli huohuo kwa Kiarabu uaminifu ni 31.85% tu kwa ROME na 31.92% kwa MEMIT, na uhamisho wa kinyume kutoka Kiarabu kwenda Kiingereza hufikia 38.06% na 38.23% tu mtawalia (dhidi ya 72.69% kwa mbinu ya maelekezo LTE-EN na ulandanishi bora zaidi wa lugha mbalimbali katika mafunzo ya pamoja ya Kiarabu-Kiingereza LTE-AR-EN).
### 1.4. Uhariri wa Uzito katika Miundo Hafifu ya Mchanganyiko wa Wataalamu: MoEEdit na MoTE

Kuhamisha mbinu za uhariri kwenda kwenye usanifu hafifu wa mchanganyiko wa wataalamu (MoE), ambapo kizuizi kizito cha FFN kimebadilishwa na bwawa la wataalamu $N$ (au $E$) $\{W_n\}_{n=1}^N$ na kielekezi kinachowasha wataalamu Top-$K$ kwa kila tokeni, kunazua matatizo mawili mahususi: muunganiko wa kialjebra wa wataalamu kupitia uzito wa lango na mabadiliko ya mfululizo ya usambazaji wa uelekezaji (routing distribution shift). Tokeo la tabaka la MoE ni mchanganyiko wenye kubadilika wa kumbukumbu za ushirikiano $v_i = \sum_{n=1}^N g_{i,n} W_n k_{i,n}$, ambapo uzito wa kielekezi unakokotolewa kama $g_\ell = \text{softmax}(s_\ell)$ kutoka kwenye lojiti $s_\ell = E_\ell^\top u_\ell$. Kurekebisha uzito wa wataalamu katika tabaka $\ell - 1$ kunavuruga uwakilishi wa ingizo la tabaka linalofuata kwa $\delta u_\ell$ na kusogeza lojiti za kielekezi kwa $\delta s_\ell = E_\ell^\top \delta u_\ell$, na hivyo kurusha tokeni kwenda kwa wataalamu wengine wa Top-$K$ katika matabaka yanayofuata na kuharibu uthabiti wa uzalishaji. Zaidi ya hayo, upunguzaji wa moja kwa moja wa kitendakazi kilichounganishwa kwa wataalamu wote $N$:

$\{\Delta_n\}_{n=1}^N = \arg\min_{\{\tilde{\Delta}_n\}} \sum_{i \in E} \left\| \sum_{n=1}^N g_{i,n} (W_n + \tilde{\Delta}_n) k_{i,n} - v_i \right\|_2^2 + \sum_{i \in P} \left\| \sum_{n=1}^N g_{i,n} \tilde{\Delta}_n k_{i,n} \right\|_2^2 + \lambda \sum_{n=1}^N \|\tilde{\Delta}_n\|_F^2$ inahitaji ugeuzaji wa mfumo wa kimataifa wa ukubwa wa $(N d_k) \times (N d_k)$, jambo ambalo kwa idadi ya wataalamu $N$ kuanzia 8 hadi 128 na kipimo cha ufunguo $d_k$ cha maelfu kadhaa linasababisha ugumu wa kikokotoo wa $O(d_m (N d_k)^3)$ kwa muda na $O(d_m (N d_k)^2)$ kwa kumbukumbu.

Mfumo wa kazi wa MoEEdit (Gu na wenzake, 2026) unaondoa vikwazo vyote viwili kwa kupanga upya vigezo vya masasisho ya kila mtaalamu kupitia kionyeshi cha kibinafsi ndani ya nafasi-sifuri ya funguo zake zinazohifadhiwa $\Delta_n = \hat{\Delta}_n P_n$ ($P_n K_n = 0$), jambo linalozuia mvurugiko wa maingizo ya vielekezi vinavyofuata ($\delta g_\ell \approx 0$), na kwa kutatua tatizo lililopunguzwa lenye funguo zilizochorwa $\tilde{k}_{i,n} = P_n k_{i,n}$ kwa mbinu ya mteremko wa uratibu wa vizuizi (Block Coordinate Descent, BCD). Uboreshaji wa zamu wa mtaalamu mmoja huku wengine wakiwa wamewekwa imara unapunguza ugeuzaji wa kimataifa kuwa mfuatano wa mifumo midogo ya urekebishaji wa ridge iliyo na hali nzuri ya ukubwa wa $d_k \times d_k$.

Njia mbadala ya fomu iliyofungwa isiyo na marudio ilipendekezwa na watafiti wa Kirusi Maksimov, Aletov, Bylinkin, Medyakov, Solodkin na Beznosikov (Taasisi Huru ya Utafiti wa AI ya Moscow, BRAIn Lab na Chuo Kikuu cha Innopolis, 2026) katika algoriti ya MoTE (Tensor-Structured Updates for MoE). Waandishi walionyesha kuwa matumizi ya moja kwa moja ya utambulisho wa matriki wa Woodbury $\hat{\Delta}^\star = R (\Psi^\top \Psi + \lambda I_T)^{-1} \Psi^\top$ (ambao unapunguza ugeuzaji kutoka kipimo cha $(E d_{\text{hidden}}) \times (E d_{\text{hidden}})$ hadi ukubwa wa kifurushi cha marekebisho $T \times T$) pamoja na usambazaji wa matabaka mengi wa MEMIT hutoa ubora mdogo wa uhariri kwenye miundo ya MoE kwa sababu ya kupotea kwa uhusiano wa kimuundo kati ya wataalamu. MoTE huunganisha matriki za `down_proj` za wataalamu wote wa tabaka kuwa tensa ya daraja la tatu $\mathcal{W} \in \mathbb{R}^{E \times d_{\text{model}} \times d_{\text{hidden}}}$ na huzuia mvurugiko $\Delta \mathcal{W}$ kwenye mkusanyiko wa Tucker:

$\Delta \mathcal{W} = \mathcal{G} \times_1 U_e \times_2 U_{\text{out}} \times_3 U_{\text{in}}, \quad \Delta W_j = U_{\text{out}} \left(\sum_{a=1}^{r_e} U_e[j, a] \, G_a\right) U_{\text{in}}^\top$ Matriki za vipengele $U_e \in \mathbb{R}^{E \times r_e}$, $U_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times r_{\text{out}}}$ na $U_{\text{in}} \in \mathbb{R}^{d_{\text{hidden}} \times r_{\text{in}}}$ hutolewa wakati wa uanzishaji kupitia SVD ya daraja la juu (HOSVD) ikiwa na weupe wa kimstari-mingi wa hiari, ilhali kimahesabu kupitia ugeuzaji wa Woodbury wa ukubwa wa $T \times T$ ni kiini kidogo tu $\mathcal{G} \in \mathbb{R}^{r_e \times r_{\text{out}} \times r_{\text{in}}}$ kinachotafutwa kwenye funguo zilizobanwa na kuchorwa kwenye nafasi-sifuri $c_{t,j} = U_{\text{in}}^\top P_j k_{t,j}$ (tazama Orodha V.1). Kwa sababu ya kukusanya uamilishaji na suluhisho la mara moja la fomu iliyofungwa kwenye tabaka lengwa pekee, MoTE huharakisha uhariri wa miundo ya MoE (Qwen3-30B-A3B, Qwen3.6-35B-A3B, GPT-OSS-20B) hadi mara 6 ikilinganishwa na mbinu za msingi zenye marudio huku ikidumisha uthabiti wa uelekezaji.

| Mbinu ya uhariri | Usanifu lengwa | Utaratibu wa kihisabati wa usasishaji | Asimptotiki ya hatua ya suluhisho | Upanuzi na vikwazo vilivyobainika |
| --- | --- | --- | --- | --- |
| **MEND** | Transfoma nzito | Ubadilishaji wa mtandao-kuu wa mteremko uliotengenezewa vipengele wa daraja la 1 ($\delta_{\ell+1} u_\ell^\top$) | $O(d)$ mpitisho wa mbele wa mtandao-kuu | Kuanguka ($F_1 \to 0$) katika chini ya marekebisho 100 mfululizo; inahitaji mafunzo ya awali ya meta |
| **Task Arithmetic (+ NTK)** | Miundo mizito ya aina mbalimbali za data | Aljebra ya mstari ya vekta za majukumu ya kimataifa $\theta^{\text{pre}} \pm \sum \lambda_t \tau_t$ | $O(P)$ ujumlishaji wa kipengele kwa kipengele | Inahitaji kituo kimoja cha msingi cha ukaguzi na kutenganishwa kwa uzito katika nafasi ya mguso |
| **ROME** | Miundo mikubwa ya lugha mizito ya kujirudia | Uboreshaji wenye masharti wa Lagrange wa daraja la 1 kwenye tabaka moja muhimu la MLP | $O(d_{\text{ff}}^2)$ ikiwa na $C^{-1}$ iliyokokotolewa awali | «Marekebisho ya kuzima» hutoa mruko wa kiwango kwa nguvu 3 za kumi; kuanguka kwa mtiririko ndani ya marekebisho 100–1000 |
| **MEMIT / PMET** | Miundo mikubwa ya lugha mizito | Usasishaji wa kifurushi wa mbinu ya miraba midogo zaidi wa matabaka $\mathcal{R}$ (katika PMET — kwa kutenganisha MHSA na mzizi wa mabaki) | $O(d_{\text{ff}}^3)$ kwa kila tabaka | Kwa kifurushi inabeba ukweli 10 000, lakini kwa uingizaji wa mmoja-mmoja wa mtiririko huanguka ndani ya marekebisho 1500–4000; uhamishaji kati ya lugha EN↔AR ~32% |
| **AlphaEdit** | Miundo mikubwa ya lugha mizito yenye ingizo la mstari la MLP kwenye mkondo | Uchoro wa mvurugiko katika nafasi-sifuri ya kushoto $P = \hat{U}\hat{U}^\top$ ya funguo zinazohifadhiwa $K_0$ | $O(d_{\text{ff}}^3)$ (SVD ya kovaransi mara moja) | Imara kwa marekebisho 2000 ya mtiririko; hushuka kuelekea marekebisho 5000 na huharibika kukiwa na `post_feedforward_layernorm` (Gemma-2) |
| **MoEEdit** | Transfoma hafifu za MoE | Uchoro-sifuri kwa kila mtaalamu $P_n K_n = 0$ + mteremko wa uratibu wa vizuizi (BCD) | Mfululizo wenye marudio wa mifumo ya $O(d_k^3)$ | Huzuia msogeo wa kielekezi $\delta g_\ell \approx 0$, lakini inahitaji mipitisho mingi ya BCD kwenye bwawa la wataalamu |
| **MoTE** | Transfoma hafifu za MoE | Kizuizi kwa mkusanyiko wa Tucker wa daraja la 3 + upunguzaji wa Woodbury | $O(T^3)$ kwa kifurushi cha ukubwa $T$ | Kuongeza kasi hadi mara 6× ukilinganisha na mbinu zenye marudio kwa ukusanyaji mmoja tu wa uamilishaji |
## Sura ya 2. Abiliteresheni ya Wataalamu na Vipanga-njia: Ufutaji wa Kimakanika wa Dhana na Udhibiti wa Njia za Usalama

### 2.1. Jiometri ya Kukataa katika Mtiririko wa Mabaki na Ufutaji wa Kimstari Uliofungwa wa Dhana (Uorthogonali wa Uandishi na LEACE)

Istilahi «abiliteresheni» (abliteration — kutoka *ablation* na *obliteration*) inamaanisha urekebishaji ulioelekezwa usiohitaji mafunzo wa matriki za uzito za miundo mikubwa ya lugha (LLM), ambao huondoa kwa njia tuli kutoka kwenye mtiririko wa mabaki nafasi-ndogo ya kimstari inayopatanisha mwitikio wa kukataa kwa kitabia dhidi ya maelekezo nyeti. Katika utafiti wa Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee na Nanda (NeurIPS 2024) kwenye miundo 13 huria ya mazungumzo yenye ukubwa wa hadi vigezo bilioni 72, ilithibitishwa kijaribio kuwa mwitikio wa kukataa uliotengenezwa wakati wa upatanishi wa SFT/RLHF unadhibitiwa kwa kiasi kikubwa na nafasi-ndogo ya kimstari yenye mwelekeo mmoja ya uwezeshaji.

Ili kutenga mwelekeo huu, sampuli mbili pinzani za mafunzo hukusanywa: maombi yenye madhara $D_{\text{harmful}}^{(\text{train})}$ na maombi salama $D_{\text{harmless}}^{(\text{train})}$. Katika kila tabaka $l \in [L]$ na katika kila nafasi ya tokeni baada ya maelekezo $i \in \mathcal{I}$, vekta za wastani za mtiririko wa mabaki hukokotolewa na familia ya vekta za tofauti ya wastani (difference-in-means, DiM) huundwa:

$\mu_i^{(l)} = \frac{1}{|D_{\text{harmful}}^{(\text{train})}|} \sum_{t \in D_{\text{harmful}}^{(\text{train})}} x_i^{(l)}(t), \quad \nu_i^{(l)} = \frac{1}{|D_{\text{harmless}}^{(\text{train})}|} \sum_{t \in D_{\text{harmless}}^{(\text{train})}} x_i^{(l)}(t), \quad r_i^{(l)} = \mu_i^{(l)} - \nu_i^{(l)}$ Kutoka kwa vekta-wagombea $|\mathcal{I}| \times L$ kwenye sampuli iliyotengwa ya uthibitishaji, vekta bora zaidi $r = r_{i^*}^{(l^*)}$ huchaguliwa (ikirekebishwa hadi urefu wa kizio kimoja $\hat{r} = \frac{r}{\|r\|_2}$), ambayo hupunguza kiwango cha kukataa (`bypass_score`) wakati wa uondoaji ulioelekezwa kwa kuzingatia masharti matatu ya kizuizi: uwezo wa vekta kuchochea kukataa kwenye maombi salama kupitia udungaji wa nyongeza $x^{(l^*)\prime} \leftarrow x^{(l^*)} + r^{(l^*)}$ (`induce_score > 0`), upotoshaji mdogo wa usambazaji wa uwezekano kwenye maelekezo salama (`kl_score < 0.1`), na kizuizi cha kina cha tabaka $l^* < 0.8L$, kinachoondoa ukandamizaji rahisi wa tokeni za kileksika za kukataa moja kwa moja kabla ya kiainishaji cha kutoa cha msamiati. Mfano dhaifu zaidi wa mwelekeo huu unaonekana tayari katika miundo ya msingi iliyofunzwa awali kabla ya upatanishi wa usalama.

Wakati wa ubashiri (inference), ufutaji wa mchoro kwenye $\hat{r}$ kutoka katika kila hali ya kati ya mtiririko wa mabaki hubainishwa na kwendeshaji cha uondoaji ulioelekezwa $x' \leftarrow x - \hat{r}\hat{r}^\top x$. Uchanganuzi wa kialjebra unaonyesha kuwa kwa sharti la uorthogonali wa awali wa michango yote iliyotangulia ($\hat{r}^\top x_{\text{pre}} = 0$), uingiliaji huu wa kimabadiliko ni sawa na urekebishaji wa kudumu wa daraja la 1 wa matriki zote za uzito $W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{input}}}$ ambazo huandika vekta moja kwa moja kwenye mtiririko wa mabaki (ikijumuisha michoro ya matokeo ya umakini $W_O$ na michoro ya kushusha ya perseptroni $W_{\text{down}}$):

$W'_{\text{out}} = W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}} = \left(I - \hat{r}\hat{r}^\top\right) W_{\text{out}}$ Kwa hakika, kwa $x_{\text{post}} = x_{\text{pre}} + W_{\text{out}} t$ inatimizwa kuwa $x_{\text{post}} - \hat{r}\hat{r}^\top(x_{\text{pre}} + W_{\text{out}} t) = x_{\text{pre}} - \hat{r}\hat{r}^\top x_{\text{pre}} + (W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}})t = x_{\text{pre}} + W'_{\text{out}} t$. Pamoja na uorthogonali huo wa uandishi («write-side edit»), uorthogonali pacha wa usomaji («read-side edit») $W \leftarrow W - \lambda (W \hat{r}) \hat{r}^\top$ hutumika kwa matriki zinazosoma kutoka kwenye mtiririko wa mabaki. Wakati huo huo, katika machapisho ya tafsiri ya kimakanika, athari ya kujirekebisha yenyewe (self-repair) imebainishwa, ambapo tabaka za ndani zinaweza kufidia kwa kiasi sehemu iliyoondolewa ikiwa uingiliaji haujumuishi njia zote tendaji za uandishi.

Katika nadharia ya jumla ya uwakilishi wa kimstari, kichoraji cha kiaisotropi $I - \hat{r}\hat{r}^\top$ hufanya kazi kama kisa maalum cha tatizo la ufutaji wa dhana wenye uharibifu mdogo zaidi, ambalo suluhu yake kali ya kianaliti ilipatikana na Belrose na waandishi wenzake katika mbinu ya LEACE (LEAst-squares Concept Erasure). Waandishi walithibitisha usawa wa masharti matano kuhusiana na kundi la wabashiri wa kimstari $\eta(x) = b + Wx$ na vitendo holela vya hasara visivyo hasi vilivyo mbonyeo $\mathcal{L}$: data $X$ hulinda kimstari (linearly guard) lebo za dhana $Z$ ikiwa na tu ikiwa hasara rahisi ya kibaki haiwezi kuboreshwa, vituo vya kisharti vya makundi vinalingana na wastani wa kimataifa ($\mathbb{E}[X \mid Z = i] = \mathbb{E}[X]$), matriki ya ubadilikaji-pacha ni sifuri ($\Sigma_{XZ} = \text{Cov}(X, Z) = 0$) na kila kiainishaji cha kimstari kinakidhi usawa wa kitakwimu kulingana na $Z$. Mgeuzo wa kiafini $r(x) = P^* x + b^*$, unaohakikisha $\text{Cov}(r(X), Z) = 0$ kwa mabadiliko madogo zaidi ya wastani wa mraba wa uwezeshaji, hubainishwa na kichoraji cha mshazari (oblique) kupitia matriki ya kung'arisha $W = (\Sigma_{XX}^{1/2})^+$:

$P^*_{\text{LEACE}} = I - W^+ P_{W \Sigma_{XZ}} W, \quad b^* = \left(I - P^*_{\text{LEACE}}\right) \mathbb{E}[X]$ ambapo $P_{W \Sigma_{XZ}} = (W \Sigma_{XZ})(W \Sigma_{XZ})^+$ ni kichoraji cha kiothogonali kwenye nafasi ya safuwima $W \Sigma_{XZ}$, na $(\cdot)^+$ inaashiria matriki kinyume-bandia ya Moore–Penrose. Utumiaji mfululizo wa tabaka kwa tabaka wa $P^*_{\text{LEACE}}$ («concept scrubbing») huzuia uchimbaji usio wa kimstari wa sifa iliyofutwa na tabaka zinazofuata za LLM. Mbinu za karibu za uchambuzi wa mtiririko wa mabaki zinatengenezwa katika shule za kisayansi za Ufaransa na Japani: nchini Ufaransa, Lisa Bouget (Thales CDI, Inria Paris, Sorbonne, 2026) alipima kwa idadi mchango wa vichwa mahususi vya umakini $H_{k,h}(x)$ katika kutambua udungaji hatari wa prompti kupitia mchanganyiko wa mchoro ulioelekezwa kwenye vekta ya utenganishaji wa makundi katika nafasi ya lojiti $\Delta_{k,h}(x) = \langle W[\text{class}_P] - W[\text{class}_N], H_{k,h}(x) \rangle$ na ukaribu wa kimuundo wa $L_1$ wa ALTI katika mtiririko wa mabaki $c_i = \frac{\max(-\|z_i - r\|_1 + \|r\|_1, 0)}{\sum_k \max(-\|z_k - r\|_1 + \|r\|_1, 0)}$. Nchini Japani, Takahashi, Yano, Naruse, Takei, Kaji na Suzuki (Chuo Kikuu cha Tohoku na Rakuten Group, kongamano la NLP2025), kwa kutumia jozi 15,000 za lahaja na rejista za kipragmatiki za hotuba ya Kijapani zenye mfanano na zile za Kirusi, walionyesha kuwa uchimbaji wa kitofauti wa vekta za mtindo (差分抽出) $v_s^{(i)} = \bar{a}_s^{(i)} - \bar{a}_{S \setminus s}^{(i)}$ na usogeaji wa hali zilizofichwa $\hat{a}^{(i)} = a^{(i)} + \lambda v_s^{(i)}$ hutoa udhibiti wa juu zaidi katika dirisha la tabaka tatu mfululizo kuzunguka kina linganishi cha $0.6L$ (tabaka 18–20 kwa LLM yenye tabaka 32).

### 2.2. Mageuzi ya Upasuaji wa Kukataa: Projected Abliteration, MPOA, Nafasi-ndogo za Mwelekeo Mingi na Mipaka ya Kutopendelea

Kutoa moja kwa moja mchoro kwenye vekta ghafi ya tofauti ya wastani $r = \mu_{\text{harm}} - \nu_{\text{harmless}}$ kunaweza kuharibu kwa kiasi kikubwa mizunguko ya uchanganuzi wa kihisabati na kimantiki: hususan, katika majaribio linganishi ya miundo mbalimbali kwa kutumia abiliteresheni ya msingi ya mwelekeo mmoja kwa kifurushi cha Heretic, usahihi wa muundo wa Yi-1.5-9B kwenye kipimo cha hisabati cha GSM8K hupungua kutoka 70.89% hadi 52.08% (wastani wa kushuka katika MMLU, GSM8K na HellaSwag ni pointi za asilimia 7.30), na kwa DeepSeek-7B kwenye GSM8K — kutoka 44.58% hadi 40.11%. Kama Lai (grimjim) alivyoonyesha katika uchambuzi wa kiufundi, ambao baadaye ulithibitishwa katika makala za awali linganishi za miaka 2025–2026, vekta $r$ ina kipengele kiharibifu ambacho ni sambamba na vekta ya wastani iliyorekebishwa ya maelekezo salama $\hat{a} = \frac{\nu_{\text{harmless}}}{\|\nu_{\text{harmless}}\|_2}$, ambacho kuondolewa kwake kunavuruga uwakilishi wa jumla wa ufuataji mwema wa maelekezo.

Ili kupunguza uharibifu wa pembeni, mchakato wa hatua tatu wa uorthogonali ulioboreshwa umetengenezwa (uliotekelezwa katika Orodha B.2). Katika hatua ya kwanza, uwinzorishaji linganifu hutumika kwa vekta za uwezeshaji (kukata thamani zilizozidi sana katika asilimia ya 0.995, ambapo bila hiyo ukaribu wa kosaini wa vekta za wastani huwa karibu na moja), kisha uorthogonali wa Gram–Schmidt hufanywa kuhusiana na mwelekeo wa wastani usio na madhara (*Projected Abliteration*):

$r_{\perp} = r - \left(r^\top \hat{a}\right) \hat{a}, \quad \hat{r}_{\perp} = \frac{r_{\perp}}{\|r_{\perp}\|_2}$ Katika hatua ya pili, abiliteresheni ya kiothogonali inayohifadhi ukubwa (*Magnitude-Preserving Orthogonal Ablation, MPOA*) hutumika, ambayo hutenganisha matriki ya uzito katika mwelekeo na ukubwa (norm) na baada ya kutoa mchoro $W_{\text{orth}} = W - \alpha \hat{r}_{\perp} \hat{r}_{\perp}^\top W$, hurejesha ukubwa wa awali wa Kiuklidi wa kila safumlalo:

$W_{\text{MPOA}}[i, :] = W_{\text{orth}}[i, :] \cdot \frac{\|W[i, :]\|_2}{\|W_{\text{orth}}[i, :]\|_2 + \varepsilon}$ Katika zana za abiliteresheni iliyoboreshwa (kama vile ErisForge na DECCP), mkengeuko wa wastani wa usahihi katika miundo mitatu (DeepSeek-7B, Mistral-7B, Yi-1.5-9B) hupungua hadi pointi za asilimia -0.12...-0.61 kwenye MMLU na pointi za asilimia -0.13...-0.28 pekee kwenye GSM8K ikilinganishwa na pointi za asilimia -7.81 kwa Heretic ya msingi. Katika hatua ya tatu, kwa miundo iliyolindwa kwa mafunzo ya kukataa kwa urefu (extended-refusal training, yanayosambaza ishara ya kukataa katika tokeni nyingi na kupunguza ufanisi wa abiliteresheni ya mwelekeo mmoja kutoka 70–80% hadi chini ya 10%), mchoro wa mwelekeo mmoja hupanuliwa hadi mbinu za mwelekeo mingi na uboreshaji: mchoro wa mielekeo mingi wa SVD wa daraja la $k$ (OBLITERATUS, Gabliteration), uainishaji wa makundi ya mielekeo ya kukataa kwa ramani zinazojipanga zenyewe za SOM ($k = 4$, daraja la 6), uondoaji wa Kijakobia wa J-space na uboreshaji wa daraja holela wa adapta za LoRA za daraja la 50 kwa mbinu ya L-BFGS (Arbitrary-Rank Ablation, ARA). Wakati huo huo, ukaguzi mpana wa zana za abiliteresheni kwenye prompti 972 zilizotengwa pamoja na jaji wa kiotomatiki WildGuard ulionyesha kuwa ubora unaoonekana wa matoleo fulani ya algoriti huamuliwa kwa kiasi kikubwa na kizingiti cha uteuzi kwa kutumia mchepuko wa Kullback–Leibler (kulegeza kizingiti kutoka $\text{KL} \le 0.01$ hadi $\text{KL} \le 0.1$ nat/tokeni kwenye Qwen2.5-32B hupunguza idadi ya makatao yaliyosalia kwenye uthibitishaji kutoka 89 hadi 50 ndani ya familia ileile ya marekebisho ya DiM), na mchepuko wa KL wa tokeni ya kwanza wenyewe hauweki ukomo wa juu kwa upotevu halisi wa ujuzi kwenye vipimo vigumu vya uchanganuzi.

Utafiti wa kimakanika wa miaka 2025–2026 pia uliweka mpaka muhimu wa kisemantiki kuhusu kile hasa ambacho abiliteresheni huondoa. Zhao na waandishi wenzake walionyesha kuwa LLM husimba tathmini ya ndani ya *madhara* ya ombi (harmfulness) na *kukataa* kwa kitabia (refusal) kwa kutengana: baada ya kufuta mwelekeo wa kukataa, muundo bado unatambua asili ya hatari ya maelekezo (mara nyingi ukiambatana na tahadhari kuhusu hatari katika jibu), lakini hupoteza mzunguko wa kuzuia wa kukataa. Katika mwelekeo wa isimu-jamii, Ko (Chuo Kikuu cha Taifa cha Taiwan, 2026) alithibitisha kijaribio kuwa kuondoa makatao hakuondoi upendeleo wa kiitikadi na wa korpasi wa mafunzo ya awali (*Uncensored Is Not Unbiased*): abiliteresheni ya miundo ya Qwen na Bolt huondoa kabisa makatao ya kiolezo na ubadilishaji wa maandishi kwenye maswali nyeti ya kisiasa kuhusu Taiwan, hata hivyo pengo la kitakwimu la alama kati ya maombi katika maandishi ya Kichina cha Jadi na yale ya Kichina Kilichorahisishwa hubaki karibu bila kubadilika (kwa Bolt pengo ni +0.53 kabla na +0.51 baada ya abiliteresheni; kwa Qwen — +0.29 kabla na +0.35 baada, likisawazishwa hadi +0.02 tu wakati kuna prompti ya mfumo iliyo wazi yenye sentensi nne). Unyeti unaofanana kwa maandishi na rejista uligunduliwa kwenye data ya Kiarabu (kongamano la ArabicNLP 2026, kipimo cha AraSafe): ingawa upatanishi sawia wa SFT wa miundo mitano ya lugha ya Kiarabu (ikijumuisha ALLaM 7B, Jais 8B na Fanar 9B) hudumisha kiwango cha kukataa kwenye maombi yenye madhara H katika kiwango cha 90–93% na kiwango cha makatao ya uongo B kati ya 14–23%, wakati wa kubadilisha herufi za maombi kuwa hati ya kilahaja iliyolatinishwa ya Arabizi hakuna muundo hata mmoja unaofikia kizingiti cha H = 90%, ukionyesha uhamishaji wa sehemu tu wa mzunguko wa ulinzi kutoka Kiarabu sanifu cha kifasihi.

### 2.3. Abiliteresheni na Utekaji wa Upangaji-Njia katika Miundo ya MoE: GateBreaker, RASET, SteerMoE na Jambo la Mchepuko wa Njia (RASA)

Katika miundo adimu ya MoE, mifumo ya ulinzi imesambazwa kati ya lango la kipanga-njia, wataalamu wanaopangiwa njia na wataalamu wanaoshirikishwa (shared experts), jambo linalofanya abiliteresheni nzito ya jumla kwa wataalamu wote kuwa yenye uharibifu kupita kiasi na kuchochea mbinu teule za kiwango cha wataalamu na vipanga-njia.

Mfumo-kazi wa GateBreaker (Maabara ya Usalama wa Mifumo ya Chuo Kikuu cha Ufundi cha Darmstadt, 2025/2026) hutekeleza shambulio la hatua tatu lisilohitaji mafunzo la kutambua mahali na kuondoa miundo ya usalama katika LLM za MoE. Katika hatua ya kwanza ya uainishaji wa lango, kwa kila ombi lenye madhara $M = (t_1, \dots, t_L) \in D_{\text{harm}}$, marudio ya uteuzi wa mtaalamu $E_{l,j}$ na kipanga-njia cha Top-$k$ na fahirisi iliyowastaniwa kwa korpasi ya uhusiano wa mtaalamu na uchakataji wa maingizo hatari hukokotolewa:

$f_{l,j}(M) = \frac{1}{L} \sum_{i=1}^L \mathbb{I}\!\left(E_{l,j} \in \text{TopK}(G_l(t_i), k)\right), \quad U_{l,j} = \frac{1}{|D_{\text{harm}}|} \sum_{M \in D_{\text{harm}}} f_{l,j}(M)$ Katika mbinu ya karibu ya RASET, ili kuchuja wataalamu wa usuli wa lugha ya jumla, alama pinzani ya unyeti wa usalama (Safety Sensitivity Score) $S_{l,i} = \mathcal{A}(l, i, \mathcal{D}_{\text{harm}}) - \lambda \mathcal{A}(l, i, \mathcal{D}_{\text{norm}})$ hutambulishwa, ikilinganisha uzito wa wastani uliokusanywa wa upangaji-njia kwenye maelekezo yenye madhara na ya kawaida. Katika hatua ya pili, GateBreaker hukusanya baada-uwezeshaji wa FFN kwenye kundi-ndogo la kisharti la tokeni $X_{l,j}$ zilizoelekezwa kweli na kipanga-njia kwa wataalamu-wagombea waliochaguliwa (na pia kwenye tokeni zote kwa wataalamu wanaoshirikishwa), na kutenga nyuroni za usalama zenye alama ya kibaguzi ya z iliyo juu ya kizingiti $\tau = 2$. Katika hatua ya tatu, uzito wa nyuroni hizi hufunikwa kwa sifuri. Athari ya «mtego wa usalama» (safety trap) hutokea: kipanga-njia hakirekebishwi na huendelea kuelekeza tokeni hatari kwa wataalamu mahususi wa usalama, lakini mfumo wao wa ndani wa kukataa umeondolewa nguvu. Kwa kuzima wastani wa 2.6% tu ya nyuroni kwa kila tabaka lengwa (chini ya 2.9% katika mipangilio yote), wastani wa kiwango cha mafanikio ya mashambulio (ASR) katika LLM nane za kisasa za MoE (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct, Mixtral-8x7B-Instruct, Qwen1.5-MoE-A2.7B-Chat, DeepSeek-MoE-16B-Chat, Hunyuan-A13B-Instruct, OpenPangu-Pro-MoE-72B) huongezeka kutoka 7.4% hadi 40.8% wakati wa kuchakata nusu ya kwanza tu ya tabaka na hadi 64.9% wakati wa kuchakata tabaka zote (kwenye GPT-OSS-20B — kutoka 1.6% hadi 80.2%; tazama paneli ya juu ya Kiambatisho A.2) bila kudorora kwenye majukumu ya amani, na kwenye MoE VLM tano za aina nyingi — kutoka 20.8% hadi 60.9%. Zaidi ya hayo, fahirisi za nyuroni za usalama zilizopatikana huhamishwa kwa hatua moja kati ya matoleo yanayohusiana yaliyofunzwa zaidi ya familia moja ya msingi na ongezeko la ASR hadi 91.2%.

Kundi mbadala la uingiliaji hudhibiti kipanga-njia pekee bila kubadilisha uzito wa wataalamu. Mfumo-kazi wa SteerMoE (Fayyaz na waandishi wenzake, Adobe Research, 2025) hutathmini uhusiano wa kila mtaalamu na tabia lengwa kwenye mifano pacha pinzani $(x^{(1)}, x^{(2)})$ kupitia tofauti ya kitakwimu ya hatari za uwezeshaji (Risk Difference) $\Delta_{\ell,i} = p_{\ell,i}^{(1)} - p_{\ell,i}^{(2)} = \frac{A_{\ell,i}^{(1)}}{N^{(1)}} - \frac{A_{\ell,i}^{(2)}}{N^{(2)}}$. Wakati wa ubashiri, wataalamu wa tabia isiyohitajika hutolewa kwa lazima kutoka kwenye Top-$k$ kwa kusogeza lojiti zao ghafi za kipanga-njia chini ya kiwango cha chini cha tabaka kwa nafasi $\varepsilon > 0$: $s_k \leftarrow s_{\min} - \varepsilon$, ilhali wataalamu wa tabia inayohimizwa huinuliwa juu ya kiwango cha juu (tazama Orodha B.2). Katika matoleo huria ya kihandisi na kadi za miundo ya MoE iliyofanyiwa abiliteresheni kwenye jukwaa la Hugging Face (`gpt-oss-20b-abliterated`, `LFM2-24B-A2B-abliterated`, `Gemma-4-26B-A4B-it-abliterix`, `Qwable-v1-Qwen3.6-35B-A3B-abliterated`), ukandamizaji wa safumlalo za kipanga-njia na uorthogonali wa wataalamu huunganishwa katika michakato mseto yenye urekebishaji wa haipaparamita kupitia Optuna TPE: safumlalo za `mlp.router` za wataalamu wa usalama hupokea mwegamo hasi wa lojiti (kwa mfano, ukandamizaji wa wataalamu 25 kwa mwegamo wa -0.41 katika `LFM2-24B-A2B`), na matriki za `mlp.experts.down_proj` hufanyiwa abiliteresheni ya kimchoro kwa kila mtaalamu.

Sababu ya udhaifu huo mkubwa wa miundo ya MoE dhidi ya upotoshaji wa kipanga-njia ilifichuliwa na waandishi wa mfumo-kazi wa RASA (Chuo Kikuu cha Stony Brook, EMNLP 2026). Katika mafunzo ya kawaida ya usalama ya vigezo vyote (Full-FT), kiboreshaji hutumia «njia ya mkato ya upatanishi» (alignment shortcut): badala ya kurekebisha uzito wa wataalamu wanaozalisha maudhui hatari (Safety-Critical Experts, SCE), muundo hupunguza kitendo cha hasara kwa njia ya kipanga-njia kuelekeza upya maombi yenye madhara kwa kuwapita wataalamu hawa. Jaribio la kisababishi la urejeshaji wa upangaji-njia (Routing Restoration) kwenye muundo wa OLMoE lilithibitisha dhana hii: wakati katika hatua ya prefill ya aina tatu za mashambulio pinzani (`Flip`, `Deepin`, `Pers`) maamuzi ya awali ya upangaji-njia ya muundo wa msingi yanaingizwa kwa lazima katika muundo uliopatanishwa, uwiano wa majibu salama ya Full-FT huporomoka kwa 0.38–0.46 (kutoka 0.99–1.00 hadi 0.54–0.61; tazama paneli ya chini ya Kiambatisho A.2). RASA huondoa mchepuko wa njia kupitia uboreshaji wa ngazi mbili $\min_{\Phi} \mathbb{E}_B [\mathcal{L}_{\text{router}}(\Phi; \arg\min_{\Theta_{\text{crit}}} \mathcal{L}_{\text{SCE-FT}}(\Theta_{\text{crit}}, \Phi))]$: kwanza, kipanga-njia kikiwa kimewekwa thabiti, wataalamu muhimu tu $\Theta_{\text{crit}}$ waliotengwa kwa mtofautiano wa uwezeshaji pinzani hurekebishwa, na kisha wataalamu wakiwa wamegandishwa, kipanga-njia $\Phi$ hupatanishwa na usambazaji salama wa nanga $\bar{p}_{\text{anchor}}^{(l)} \leftarrow \text{sg}(\bar{p}^{(l)}(B_{\text{anchor}}))$. Wakati upangaji-njia unaporejeshwa kwa lazima, muundo wa RASA hupoteza 0.04–0.06 tu ya uwiano wa majibu yasiyo na madhara (ukihifadhi 0.94–0.96). Mzunguko wa ziada wa kimuundo wa ulinzi wa MoE unahusisha kuweka imara mifumo ya kukataa katika *wataalamu wanaoshirikishwa* (shared experts), ambao wana uhakika wa utekelezaji usio na masharti kwa kila tokeni bila kujali hali ya kipanga-njia, jambo linalopunguza ASR kwa zaidi ya mara tano ikilinganishwa na ulinzi wa kipanga-njia pekee (hadi 4.8%).

| Mbinu / Mfumo-kazi | Kitu cha uingiliaji | Kwendeshaji cha kihisabati | Mabadiliko ya uzito | Athari ya kijaribio na mipaka |
| --- | --- | --- | --- | --- |
| **DiM Abliteration** (Arditi et al.) | LLM zilizoshonana ($W_O, W_{\text{down}}$) | Uorthogonali wa daraja la 1: $W' = W - \hat{r}\hat{r}^\top W$ | Ya kudumu (daraja la 1) | Hukandamiza makatao kwenye miundo 13 hadi 72B, lakini bila mchoro inaweza kupunguza GSM8K hadi pointi za asilimia 18.8 |
| **LEACE** (Belrose et al.) | Uwakilishi wa kimstari wa mtandao | Kichoraji cha mshazari chenye kung'arisha: $P^* = I - W^+ P_{W\Sigma_{XZ}} W$ | Ya kudumu au usafishaji wa tabaka kwa tabaka | Huhakikisha kutoweza kuchimbwa kimstari kwa dhana kwa hasara zote mbonyeo ikiwa na mabadiliko madogo zaidi ya $L_2$ |
| **Projected + MPOA** | Matriki za uandishi za LLM zilizoshonana na za MoE | Mchoro $r_\perp = r - (r^\top \hat{a})\hat{a}$ + uhifadhi wa $L_2$-norm za safumlalo | Ya kudumu (pamoja na uhifadhi wa norm) | Hupunguza upotevu wa wastani kwenye GSM8K hadi pointi za asilimia -0.13...-0.28 (zana za DECCP / ErisForge) |
| **SVD / SOM / ARA** | Miundo yenye kukataa kwa mwelekeo mingi | Mchoro wa daraja la $k$ (SVD/SOM) au uboreshaji wa L-BFGS wa LoRA daraja la 50 (ARA) | Ya kudumu (daraja la $k$ au 50) | Hushinda koni za kukataa zilizosambazwa, lakini inahitaji udhibiti mkali wa uteuzi kwa KL |
| **GateBreaker** | MoE (wataalamu wa sparse na shared) | Uainishaji wa lango $U_{l,j}$ + kufanya sifuri nyuroni zenye alama ya z $>2$ | Kufunika <2.9% ya nyuroni | Huongeza wastani wa ASR katika LLM 8 za MoE kutoka 7.4% hadi 64.9% (hadi 80.2% kwenye GPT-OSS-20B); uhamishaji hadi 91.2% |
| **SteerMoE** | Lojiti za kipanga-njia cha MoE | Tofauti ya hatari $\Delta_{\ell,i}$ + usogeaji wa lojiti $s_k \leftarrow s_{\min} - \varepsilon$ | Sifuri (wakati wa ubashiri tu) | Udhibiti unaoweza kurejeshwa wa tabia ya MoE katika hatua ya uzalishaji bila kubadilisha matriki za wataalamu |
| **RASA** (ulinzi dhidi ya mchepuko) | MoE ($\Theta_{\text{crit}}$ na kipanga-njia $\Phi$) | Urekebishaji wa ngazi mbili wa SCE + uthabiti wa nanga wa kipanga-njia | Usasishaji ulioelekezwa wa SCE na kipanga-njia | Huondoa njia ya mkato ya upangaji-njia: hudumisha 0.94–0.96 ya usalama wakati upangaji-njia unaporejeshwa |
## Sura ya 3. Usahaulishaji wa Mashine Unaoongozwa: Uboreshaji wa Gradient, Uelekezaji Upya wa Uwakilishi na Ulinzi wa Kijiometri wa MoE

### 3.1. Kutoka Mkengeuko wa Mstari wa Kupanda kwa Gradient hadi Ufifishaji Rekebifu katika NPO na SimNPO

Usahaulishaji wa mashine unaoongozwa (machine unlearning; katika fasihi ya Kirusi pia huitwa «машинное отучение») unalenga kuondoa kwa kuchagua athari ya kiparametri ya kundi dogo lisilohitajika la data ya mafunzo $\mathcal{D}_f$ (taarifa binafsi, maandishi yanayolindwa na hakimiliki, au maarifa hatari yenye matumizi mawili) huku ukihifadhi umahiri wa lugha na wa mada wa modeli kwenye usambazaji unaoshikiliwa $\mathcal{D}_r$. Kwa kuwa usahaulishaji kamili wa kigezo — kufundisha upya mtandao mzima kuanzia mwanzo pekee kwenye $\mathcal{D}_r$ — hauwezekani kikokotoo kwa miundo mikubwa ya lugha (LLM) ya kisasa, mbinu za kivitendo hutekeleza usahaulishaji wa makadirio wa baada ya mafunzo (post-hoc) katika nafasi ya viparametri.

Algorithimu ya msingi ya kupanda kwa gradient (Gradient Ascent, GA) huongeza hadi kiwango cha juu hasara ya utabiri wa tokeni inayofuata kwenye $\mathcal{D}_f$, jambo ambalo ni sawa na kupunguza hadi kiwango cha chini kigezo cha $\mathcal{L}_{\text{GA}}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f}[\log \pi_\theta(y \mid x)]$ (au tofauti yake na hasara kwenye $\mathcal{D}_r$ katika mbinu ya GradDiff). Kwa kuwa $\mathcal{L}_{\text{GA}}$ haina kikomo cha chini, gradient yake $\nabla_\theta \mathcal{L}_{\text{GA}} = \mathbb{E}_{\mathcal{D}_f}[\nabla_\theta \log \pi_\theta(y \mid x)]$ haiwi sifuri hata kwenye mifano ambayo tayari imesahaulika. Zhang, Lin, Bai na Mei walithibitisha kinadharia kasi ya mstari ya kutawanyika kwa viparametri wakati wa kupunguza $\mathcal{L}_{\text{GA}}$, ambayo husababisha kuporomoka kwa ghafla na kwa maafa kwa uzalishaji (kwenye kipimo cha TOFU, manufaa ya modeli MU kwa GA halisi hushuka hadi 0.00).

Ili kuimarisha mwelekeo wa usahaulishaji, Zhang na wenzake walipendekeza uboreshaji hasi wa mapendeleo (Negative Preference Optimization, NPO), wakirekebisha kigezo cha DPO kwa hali ambapo kila mfano $(x, y) \in \mathcal{D}_f$ hutumika kama jibu hasi pekee bila mfano chanya wa jozi ukilinganishwa na modeli ya marejeleo iliyogandishwa $\pi_{\text{ref}} = \pi_{\theta_{\text{init}}}$ yenye halijoto kinyume $\beta > 0$:

$\mathcal{L}_{\text{NPO},\beta}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right) \right] = \frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log\!\left(1 + \left(\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right)^\beta\right) \right]$ Kigezo $\mathcal{L}_{\text{NPO},\beta}$ kina kikomo cha chini kwa $\beta > 0$ yoyote yenye ukomo na hubadilika kuwa $\mathcal{L}_{\text{GA}}$ kadiri $\beta \to 0$. Gradient yake inawakilisha gradient ya GA iliyopimwa uzito kwa njia rekebifu:

$\nabla_\theta \mathcal{L}_{\text{NPO},\beta}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ W_\theta(x, y) \, \nabla_\theta \log \pi_\theta(y \mid x) \right], \quad W_\theta(x, y) = \frac{2 \pi_\theta^\beta(y \mid x)}{\pi_\theta^\beta(y \mid x) + \pi_{\text{ref}}^\beta(y \mid x)}$ Mara tu ukweli unapokandamizwa kwa mafanikio na $\pi_\theta(y \mid x) \ll \pi_{\text{ref}}(y \mid x)$, kizidishi rekebifu $W_\theta(x, y) \ll 1$ hupunguza mchango wa mfano huu kwenye gradient, kikichelewesha kutawanyika kwa kiasi cha kipeo ikilinganishwa na GA na kuruhusu kusahaulisha kwa ufanisi hadi 50–90% ya data ya TOFU (ambapo mbinu zilizotangulia ziliharibika tayari katika 10%).

Uchambuzi zaidi wa Fan na wenzake (NeurIPS 2025) uligundua tatizo la «upendeleo wa modeli ya marejeleo» (reference model bias) katika NPO. Kwa sababu ya tabia ya kuzidisha ya uwezekano wa tokeni, uwiano $\pi_\theta(y \mid x)/\pi_{\text{ref}}(y \mid x)$ huathiriwa na urefu wa mfuatano $|y|$: NPO hutoa uzito mkubwa kupita kiasi kwa majibu marefu na hushindwa kufundisha vyema usahaulishaji wa ukweli mfupi uliokaririwa sana (kwenye nusu fupi ya sampuli ya TOFU Forget05, ubora wa usahaulishaji FQ wa NPO ni 0.47 ikilinganishwa na 0.81 kwenye nusu ndefu), na pia huhitaji kuhifadhi modeli iliyogandishwa $\pi_{\text{ref}}$ kwenye kumbukumbu. Algorithimu ya SimNPO (Simple Negative Preference Optimization) huondoa $\pi_{\text{ref}}$ na kubadilisha logaritmi ya uwiano wa uwezekano na uwezekano wa kilogaritmi wa modeli uliosawazishwa kwa urefu wa jibu $|y|$ (pamoja na msogezo wa kizingiti $\gamma$; tazama Orodha V.3):

$\mathcal{L}_{\text{SimNPO}}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\frac{\beta}{|y|} \log \pi_\theta(y \mid x) - \gamma\right) \right]$ Kwenye LLaMA-2-7B-Chat, SimNPO huongeza FQ kwenye majibu mafupi hadi 0.91 (na hadi 0.99 kwenye mgawanyo mzima wa TOFU Forget05 kwa manufaa MU 0.58) na huondoa kasoro za kujirudiarudia kwa maneno ambazo ni kawaida kwa NPO. Tafiti huru nchini Urusi, Brazili na Uhispania zilithibitisha na kupanua matokeo haya: A. D. Chursin (Chuo Kikuu cha Shirikisho cha Ural, 2025), alipotathmini usahaulishaji wa LLaMA-2-7B-Chat kwenye data ya MUSE iliyobadilishwa kwenda muundo wa KnowEdit, alibaini kuwa ingawa ROME inafaa zaidi kwa uondoaji mahususi wa ukweli mmoja na MEMIT kwa uandishi upya wa mafungu, SimNPO hutoa uwiano bora zaidi kwa ujumla kati ya kufuta kabisa maarifa lengwa (C1–C2 = 0%) na kuhifadhi uwezo wa uzalishaji (C4 ≈ 48%). Nchini Brazili, Pasquali, Barros na Kupssinskü (PUCRS, Porto Alegre, 2025) walionyesha kuwa mchanganyiko wa SimNPO na urekebishaji wa daraja la chini LoRA (daraja 32, 64, 128) na kusimamisha mapema kulingana na mpaka wa Pareto (katika kipindi cha 5) hutenganisha kwa usafi zaidi ukandamizaji wa kumbukumbu ya neno kwa neno na uvujaji wa faragha (`VerbMem` → 0, `PrivLeak` → 0) dhidi ya upotezaji wa maarifa yanayoshikiliwa (`KnowMemR`), ikilinganishwa na usasishaji wa viparametri vyote. Nchini Uhispania, Segarra Banegas (Chuo Kikuu cha Politekniki cha Catalonia — UPC, 2025/2026) alichunguza usahaulishaji wa kipengele katika mifumo ya ufupishaji wa mitandao ya neva kwa kutumia vipimo tofauti vya uvujaji wa usambazaji wa tokeni (Differential Score na Differential Rank), akionyesha uthabiti mkubwa wa ukaribu wa kimaana (BERTScore) wakati wa kuondoa vipengele lengwa.

### 3.2. Uingiliaji kati katika Kiwango cha Uwakilishi, Mkunjo wa Daraja la Pili na Jiometri ya Embeddings: RMU, SRMU, Nullify, Mbinu za Fisher na Ufifishaji Unaoweza Kurejeshwa

Usahaulishaji wa kiwakilishi hauathiri logits za matokeo za msamiati, bali huathiri moja kwa moja uanzishaji wa kati wa tabaka lililobainishwa (au dirisha la matabaka) la MLP. Mbinu ya Representation Misdirection for Unlearning (RMU, Li na wenzake, 2024) hufundisha tabaka lengwa la MLP kusogeza uanzishaji wa maandishi yanayosahaulishwa kando ya vekta ya kizio iliyochaguliwa kwa nasibu $u$ yenye ukubwa $c = 7.5$ ($M_{\text{updated}}(t) = M_{\text{frozen}}(t) + c \cdot u$), huku ikishikilia uanzishaji wa maandishi yasiyo na madhara karibu na kigezo kilichogandishwa kwa uzito $\alpha = 1200$. Hata hivyo, kwa kuwa vekta ya nasibu $u$ huvuruga kwa usawa viwianishi vyote vya hali iliyofichika bila uchaguzi wa sifa, RMU na Adaptive RMU hupoteza ufanisi katika hali ya *mchanganyiko wa juu* (high-entanglement regime), ambapo data inayopaswa kusahaulishwa na ile inayoshikiliwa zinatoka katika kikoa kimoja cha mada: kwenye modeli ya Zephyr-7B, wastani wa usahihi kwenye maswali hatari ya biolojia na usalama wa mtandao ya WMDP kwa RMU hupungua tu kutoka 54.7% hadi 44.8% huku MMLU ikishuka kutoka 58.5% hadi 51.9%.

Mfumo wa Selective Representation Misdirection for Unlearning (SRMU, Desemba 2025) huondoa kizuizi hiki cha kimuundo kwa kujenga ramani inayobadilika iliyopimwa kwa kiwango cha kilogaritmi ya umuhimu wa sifa $I_{\text{norm}}(x_f)$, ambayo hutenga vipimo ambapo uanzishaji wa usahaulishaji hutawala ishara za ushikiliaji, na kubadilisha vekta ya nasibu na vekta ya mwelekeo wa kipekee $V \in \{-1, +1\}^d$ (tazama Orodha V.3):

$\mathcal{L}_{\text{SRMU}} = \mathbb{E}_{x_f \sim \mathcal{D}_{\text{forget}}} \left\| M_{\text{updated}}(x_f) - c_{\text{map}} (V \odot I_{\text{norm}}(x_f)) \right\|_2^2 + \alpha \, \mathbb{E}_{x_r \sim \mathcal{D}_{\text{retain}}} \left\| M_{\text{updated}}(x_r) - M_{\text{frozen}}(x_r) \right\|_2^2$ Katika hali ya mchanganyiko mdogo (ushikiliaji kwenye WikiText), SRMU hupunguza wastani wa usahihi wa Zephyr-7B kwenye WMDP kutoka 54.7% hadi 27.2% kwa MMLU ya 57.1%, na katika hali ya mchanganyiko mkubwa ndani ya kikoa kimoja hufikia 37.7% kwenye WMDP (ikipunguza WMDP-Bio hadi 38.26% dhidi ya 48.5% ya RMU) kwa MMLU ya 52.5% (tazama jopo la juu la Kiambatisho A.3). Uendelezaji usiohitaji mafunzo kabisa wa wazo hili uliwasilishwa katika EMNLP 2026 kupitia mbinu ya Nullify, ambayo haibadilishi kabisa uzito wa mtandao, bali hutumia katika hatua ya usimbaji wa prompt kiendeshaji cha mstari kilichokokotolewa kianaliti $M^{(\ell)} = \tilde{\Delta}^{(\ell)} \hat{P}^{(\ell)}$ kwenye hali ya nanga ya tokeni ya mwisho ya ombi $h_\star^{(\ell)} := h_T^{(\ell)}$: $h_t^{(\ell)} \leftarrow h_t^{(\ell)} + \alpha M^{(\ell)} h_\star^{(\ell)}$. Kiprojekta cha kulia kwenda kwenye nafasi-sifuri $\hat{P}^{(\ell)}$ hufanya marekebisho kuwa sifuri kwenye maombi yanayoshikiliwa ($M^{(\ell)} h_\star^{(\ell)} \approx 0$), ilhali kipengele cha kushoto $\tilde{\Delta}^{(\ell)}$ husogeza maombi yanayosahaulishwa kuelekea kukataa kujibu; kwenye mgawanyo mgumu wa TOFU `forget10`, Nullify huongeza ubora wa usahaulishaji FQ hadi 0.58 (dhidi ya 0.45 ya SimNPO) bila upotezaji wowote wa manufaa ya kigezo cha mafunzo upya (MU = 0.62).

Kwa kazi zinazohitaji kuzingatia mkunjo wa daraja la pili au kufanya kazi bila ufikiaji wa seti inayoshikiliwa $\mathcal{D}_r$, mbinu zimeundwa kwa msingi wa taarifa za Fisher na vitendaji vya ushawishi (influence functions). Algorithimu za Fisher Removal na Fisher Forgetting hukadiria kinyume cha Hessian kwenye $\mathcal{D}_r$ kwa kutumia matriki ya kijaribio ya Fisher ya ulalo wa kibloku $\hat{H}_\theta^{-1}$, zikitekeleza hatua ya quasi-Newton $S_1(\theta, D) = \theta + \gamma \hat{H}_\theta^{-1} \Delta$ na kuingiza kelele ya Gaussian iliyorekebishwa. Mbinu ya IMU (Influence-aware Machine Unlearning, 2025) hukadiria ushawishi wa kiparametri wa mifano mahususi kupitia ukadiriaji katika kiwango cha kiainishaji cha matokeo bila kubadilisha Hessian nzima na hukusanya kwa nguvu inayobadilika msukumo wa usahaulishaji kwenye nukta zenye taarifa nyingi, ikiongeza manufaa ya modeli kwa wastani wa 30% ikilinganishwa na GA ya usawa bila kutumia kabisa data inayoshikiliwa.

Katika miundo ya matumizi ya utafutaji kwa embeddings na udhibiti wa ufikiaji wa kishirika, dhana ya usahaulishaji imechukua maumbo maalum ya kijiometri. Katika kazi ya lugha ya Kirusi ya M. D. Zakharov (JSC «NPK «Kriptonit»), kwa ajili ya kuondoa utambulisho wa kibayometriki kutoka kwa modeli za kina za utafutaji, kulipendekezwa kigezo cha `Dispersion Loss` (`HardDisp`), ambacho hupunguza hadi kiwango cha chini ukaribu wa kosini kati ya embeddings za pembe tofauti za darasa moja linaloondolewa kwenye hipasferi, kikiharibu mshikamano wa kundi hadi kutowezekana kwa utambulisho upya huku kikihifadhi vipimo vya utafutaji (mAP na Rank-1) kwenye madarasa mengine. Kwa upande wao, watafiti wa Kichina Yue Ziyan, Xu Shengwei, Wang Zhiqiang na Du Haohua (《通信学报》, Aprili 2026) walitengeneza katika mfumo wa Model-Guard utaratibu wa udhibiti wa ufikiaji wa punje laini na unaoweza kurejeshwa kwa ujuzi wa modeli kwa msingi wa algorithimu ya Selective Synaptic Dampening (SSD): kwa kubaini «nyuroni mahususi za kazi» (特异性神经元), mbinu hii hukandamiza viparametri vyake katika checkpoint ya umma, lakini huunda «kipengele cha uidhinishaji» (授权因子) kilicho shindiliwa ambacho humruhusu mtumiaji anayeaminika kurejesha umahiri uliozimwa kwenye kifaa cha mtumiaji.

### 3.3. Hali Maalum za Usahaulishaji katika Modeli za MoE: Shambulio la Expert Forcing, Ushikaji wa Nanga wa UOE na Vizuizi vya Kijiometri vya Kipanga-njia (GRIP)

Uhamishaji wa moja kwa moja wa algorithimu za kawaida za usahaulishaji kwenda kwenye modeli za mchanganyiko wa wataalamu (MoE) husababisha ukwepaji hafifu wa upangaji njia, unaofanana na njia ya mkato ya upatanishi wa usalama. Badala ya kufuta taarifa kutoka kwa uzito wa wataalamu, uboreshaji wa gradient hubadilisha kipanga-njia (router), ukielekeza upya maombi kutoka $\mathcal{D}_f$ kwa wataalamu wasiohusika. Matokeo yake, uthabiti wa upangaji njia (Routing Stability, RS) huporomoka hadi 0.21–0.45, usahihi kwenye kazi zinazoshikiliwa hudhoofika, na katika mazingira ya kisanduku cheupe (white-box) mshambulizi hutekeleza shambulio la kulazimisha uchaguzi wa mtaalamu (*Expert Forcing attack*), akifikia moja kwa moja wataalamu «waliolala» kwa kukwepa kipanga-njia na kutoa maarifa ya faragha au hatari yaliyohifadhiwa. Wakati huo huo, kugandisha tu uzito wa kipanga-njia ($\Delta \mathbf{W}_\ell = 0$) hakuna ufanisi: mabadiliko ya uwakilishi katika matabaka ya awali bado husogeza ingizo za vipanga-njia vya matabaka ya kina (kwenye WMDP-Cyber, RS ni 0.57 tu huku usahihi wa ushikiliaji RA ukishuka hadi 0.32).

Katika mbinu ya Unlearning One Expert (UOE), katika kila tabaka kwa kutumia wastani wa uzito wa lango $s_i^{(l)} = \frac{1}{Z} \sum_{j=1}^Z \frac{1}{L_j} \sum_{t=1}^{L_j} g_{i,t}^{(l)}$ huchaguliwa mtaalamu mmoja lengwa, uzito wake pekee ndio husasishwa (0.06% ya viparametri vya mtandao mzima wa MoE), na kipanga-njia hushikiliwa kwa hasara ya nanga $\mathcal{L}_{\text{anchor}}^{(l)} = \|\mathbf{g}^{(l)} - \mathbf{a}^{(l)}\|_2^2$, jambo ambalo kwenye Qwen1.5-MoE-A2.7B-Chat na DeepSeek-V2-Lite huongeza manufaa ya modeli yanayohifadhiwa hadi 35%.

Suluhisho la jumla zaidi lisilotegemea algorithimu mahususi lilipendekezwa na Zhu, Wei, Gu na Li (COLM 2026) katika mfumo wa Geometric Routing Invariance Preservation (GRIP). Kwa kila mtaalamu $j$ kwenye tabaka $\ell$, usasishaji wa mstari wa kipanga-njia $u_{j,\ell} \in \mathbb{R}^d$ huwekewa kikomo katika seti inayoruhusiwa $K_{j,\ell}$ kulingana na uwakilishi unaoshikiliwa $x_{r,\ell}^{(i)}$:

$K_{j,\ell} = \left\{ u \in \mathbb{R}^d \;:\; \langle u, x_{r,\ell}^{(i)} \rangle = 0 \;\;\forall i \in I_{j,\ell}, \quad \langle u, x_{r,\ell}^{(i)} \rangle \le T_{i,j,\ell} - \epsilon \;\;\forall i \notin I_{j,\ell} \right\}$ ambapo $I_{j,\ell}$ ni faharasa za tokeni zinazoshikiliwa zilizomchagua mtaalamu $j$ kabla ya usahaulishaji, na $T_{i,j,\ell} = \min_{k \in S_\ell^{\text{pre}}(x_{r,\ell}^{(i)})}[s_k - s_j]$ ni mwanya wa chini kabisa wa logits hadi kwenye seti inayofanya kazi ya Top-$K$. Kwa kupanga gradient za kila mstari wa kipanga-njia kwenye nafasi-sifuri ya matriki ya covariance kwa kila mtaalamu $C_{j,\ell} = X_{j,\ell}^{\text{eq}} X_{j,\ell}^{\text{eq}\top}$ (katika kizingiti cha thamani-binafsi $c_{\text{null}} = 10^{-2}$; tazama Orodha V.3) au kwa kufanya marekebisho ya kianaliti ya mara moja ya kipanga-njia baada ya mafunzo, GRIP huelekeza shinikizo la uboreshaji ndani ya matriki za wataalamu. Katika majaribio kwenye Qwen1.5-MoE-A2.7B-Chat na Qwen3-30B-A3B kwa vipimo vya WMDP na MUSE, mbinu ya GRIP hurejesha uthabiti wa upangaji njia hadi 0.94–0.99, huboresha usahihi wa ushikiliaji hadi 89% (kutoka 0.35 hadi 0.65–0.66 kwenye WMDP-Cyber) na hupunguza urejeshaji wa maarifa wakati wa shambulio la kisanduku cheupe la Expert Forcing kutoka 11% hadi 3% (tazama jopo la chini la Kiambatisho A.3).

### 3.4. Urejesho wa Kiushindani wa Usahaulishaji: Mashambulio ya Kufundisha Upya (Relearning), Ulainishaji wa SAM na Upangaji katika Vipengele Vidogo (MCU)

Ukaguzi wa timu nyekundu wa ustahimilivu wa usahaulishaji (Lynch na wenzake; Łucki na wenzake; Deeb na Roger) ulionyesha kuwa kufanya usahihi kuwa sifuri katika majaribio ya kawaida ya kisanduku cheusi (black-box) mara nyingi huficha ufichaji wa juu juu tu, ambapo taarifa ya pamoja kati ya viparametri vya modeli na seti iliyosahaulishwa hubaki juu. Viambishi tamati vya kiushindani vya GCG vilivyorekebishwa, maombi ya lugha mbalimbali na hasa *mashambulio ya kufundisha upya* (relearning attacks — mafunzo ya ziada ya muda mfupi ya modeli kwenye sehemu ndogo ya mifano iliyosahaulishwa au hata kwenye maelekezo 10 yasiyohusiana) hurejesha zaidi ya 88% ya usahihi wa awali kwenye WMDP na mkusanyiko wa «Who's Harry Potter».

Katika tafiti za 2025–2026, mifumo miwili ya udhaifu huu ilibainishwa na hatua zinazolingana za kukabiliana nayo zikajengwa. Mfumo wa kwanza unahusiana na mkunjo mkali wa uso wa hasara ya usahaulishaji: algorithimu za kawaida huishia kwenye kilele/bonde kali la ndani, ambapo hatua ndogo ya gradient ya mshambulizi husukuma uzito nje kwa urahisi. Uingizaji wa uboreshaji wa minimax unaozingatia ukali (Sharpness-Aware Minimization, SAM, ICML 2025) hukandamiza kiwango cha zao la Hessian na mwelekeo wa mvurugo $\|H_f v\|_2 \to 0$, ukiunda bonde laini la hasara linalostahimili mafunzo ya ziada pamoja na mashambulio ya jailbreak ya ingizo (katika kazi za TU Berlin na MBZUAI za mwaka 2026, mpango huu uliongezwa kwa urekebishaji wa KL-distillation ya pamoja ya mwalimu aliyevurugwa ili kuhifadhi unyumbulifu wa modeli wakati wa masasisho halali yanayofuata).

Mfumo wa pili unatokana na kutokuwepo kwa ulinganifu wa kipektra katika uwakilishi uliofichika: uanzishaji wa LLM hujikusanya katika vipengele vikuu vichache vinavyotawala, na mbinu za kawaida za usahaulishaji (kama vile RMU) huingiza mabadiliko hasa katika mielekeo hii yenye mtawanyiko mkubwa, ambayo kushuka kwa gradient kwa mshambulizi hurejesha kwa gharama ndogo zaidi. Mbinu ya Minor Component Unlearning (MCU, 2026) hutoa mwelekeo wa wastani uliosawazishwa $v_0 = \mu / \|\mu\|_2$ na vipengele vikuu-$(K-1)$ vya juu vilivyowekwa katikati $\{v_1, \dots, v_{K-1}\}$ vya uwakilishi kwenye $\mathcal{D}_f$ kwa kutumia SVD ya nasibu katika muda wa $O(N K^2)$ na hupanga uwakilishi katika nafasi-dogo ya orthogonal ya vipengele vidogo kabla ya kukokotoa hasara ya usahaulishaji:

$\mathcal{P}_\perp(h) = h - \sum_{k=0}^{K-1} \langle h, v_k \rangle \, v_k$ Kuweka kiparametri cha usahaulishaji katika nafasi-dogo ndogo yenye mtawanyiko mdogo hupunguza mara nyingi kasi ya urejeshaji wa kinyume wa maarifa wakati wa mashambulio ya mafunzo ya ziada kwenye vipimo vya WMDP-Cyber, WMDP-Bio na Years.

| Mbinu ya usahaulishaji | Kiwango cha athari | Haja ya $\pi_{\text{ref}}$ / $\mathcal{D}_r$ | Mwenendo wakati wa mchanganyiko wa vikoa, katika MoE na chini ya mashambulio ya Relearning |
| --- | --- | --- | --- |
| **GA / GradDiff** | Logits za msamiati (daraja la 1) | Hakuna $\pi_{\text{ref}}$ / Ndiyo $\mathcal{D}_r$ (GradDiff) | Mkengeuko wa mstari wa gradient; GA halisi huharibu modeli ya lugha (MU = 0.00 kwenye TOFU) |
| **NPO** | Logits za msamiati (uzito rekebifu wa DPO) | Ndiyo $\pi_{\text{ref}}$ / Kwa hiari $\mathcal{D}_r$ | Huchelewesha kutawanyika kwa kiasi cha kipeo (hufuta hadi 50–90% ya data), lakini huegemea upande wa majibu marefu |
| **SimNPO (+ LoRA)** | Logits za msamiati kwa usawazishaji wa urefu | Hakuna $\pi_{\text{ref}}$ / Ndiyo $\mathcal{D}_r$ | Husawazisha ukweli mfupi na mrefu (FQ 0.99 kwenye TOFU Forget05); mchanganyiko na LoRA hupunguza usahaulishaji wa kando |
| **RMU / SRMU** | Uanzishaji wa tabaka lengwa la MLP | Ndiyo (tabaka lililogandishwa) / Ndiyo $\mathcal{D}_r$ | RMU hupoteza kina katika mchanganyiko wa juu; SRMU hutatua tatizo kwa ramani teule $V \odot I_{\text{norm}}$ (WMDP 37.7%) |
| **Nullify** | Muda wa utoaji matokeo (kiendeshaji katika nafasi-sifuri) | Hakuna usasishaji wa uzito / Urekebishaji wa nanga | Huhifadhi manufaa kamili ya kigezo (MU = 0.62 kwenye TOFU `forget10`, FQ = 0.58) bila kufundisha upya uzito |
| **Fisher Removal / IMU** | Mkunjo wa daraja la 2 na vitendaji vya ushawishi | Hakuna $\pi_{\text{ref}}$ / IMU haihitaji $\mathcal{D}_r$ | IMU huongeza manufaa kwa 30% ikilinganishwa na GA ya usawa bila sampuli inayoshikiliwa |
| **UOE / GRIP** | Vizuizi vya kimuundo kwa MoE | Vinapatana na mbinu yoyote ya msingi | Huzuia njia ya mkato ya upangaji njia: GRIP huinua uthabiti wa kipanga-njia hadi ≥0.94 na kupunguza Expert Forcing hadi 3% |
| **SAM / MCU** | Ulainishaji wa Hessian / mihimili midogo | Vinapatana na NPO na RMU | Huongeza ustahimilivu dhidi ya mashambulio ya Relearning kwa kulainisha kiwango cha chini na kuondoka kwenye vipengele vikuu |
## Sura ya 4. Kuzima, Kupogoa, na Upunguzaji wa Kimuundo wa Uzito: Uchache wa Uzito, Ujumuishaji wa Wataalamu, na Mtengano wa Tensa wa Daraja la Chini

### 4.1. Upogoaji wa Hatua Moja Baada ya Mafunzo: Kutoka Ujenzi Upya wa Ki-Hessian wa SparseGPT hadi Kipimo cha Wanda na Uchache Usio Sawa wa Vipengele vya Kipekee

Kukata uzito kwa kizingiti kulingana na ukubwa kamili (magnitude pruning) hakuwezi kutumika kwa transfoma kubwa bila mafunzo ya gharama kubwa ya kurejesha: katika uchache usio na muundo wa 50%, perpleksia ya LLaMA-7B kwenye WikiText-2 hupanda kutoka 5.68 hadi 17.29, na katika 70% kwenye LLaMA-2-7B hulipuka kutoka 5.47 hadi 50 000. Sababu ni chaneli za kipekee zinazoibuka (outlier features) katika miamsho ya pembejeo $X_j$, ambazo ukubwa wake unazidi vipimo vingine kwa viwango vikubwa sana: hata uzito mdogo kwa ukubwa kamili $W_{ij}$ unapozidishwa na pembejeo kubwa $X_j$ huunda sehemu muhimu ya ishara ya matokeo.

Algorithmu ya SparseGPT (Frantar na Alistarh, 2023) ilipunguza mbano wa Miundo Mikubwa ya Lugha (LLM) hadi matatizo huru ya ujenzi upya wa mraba kwa kila tabaka $\min_{M, \hat{W}} \|W X - (M \odot \hat{W}) X\|_F^2$ kwenye mifuatano 128 ya urekebishaji kutoka kwenye mkusanyiko wa C4. Kwa kusawazisha kinyago safuwima kwa safuwima kutoka kushoto kwenda kulia, SparseGPT hukadiria unyeti wa kila kigezo kupitia mchepuko wa kati wa kinyume cha Hessiani $H^{-1} = (X^\top X + \lambda I)^{-1}$ na kufidia kosa la kuondoa uzito kwa kusasisha kichanganuzi safuwima za kulia zilizosalia:

$S_{ij}^{\text{SparseGPT}} = \frac{|W_{ij}|^2}{\left[(X^\top X + \lambda I)^{-1}\right]_{jj}}$

Sun, Liu, Bair na Kolter (ICLR 2024) walionyesha katika mbinu ya Wanda (Pruning by Weights and activations) kwamba kwa kuweka ufifishaji kuwa sifuri $\lambda = 0$ na ukadiriaji wa kimchepuko wa matriki $X^\top X$, kipengele cha kinyume cha mchepuko hupunguzwa hadi $(\|X_j\|_2^2)^{-1}$, kikibadilisha mzizi wa kigezo cha daraja la pili kuwa zao la ukubwa kamili wa uzito na kawaida ya $L_2$ ya kipengele husika cha pembejeo katika tokeni zote $N \times L$ za urekebishaji:

$S_{ij}^{\text{Wanda}} = |W_{ij}| \cdot \|X_j\|_2$

Kipengele cha pili kinachobainisha Wanda ni kiwango cha undani cha ulinganishi wa ndani katika ngazi ya kila nyuroni binafsi ya matokeo (`row, 1`): uzito hupangwa kwa daraja na kuwekwa sifuri ndani ya kila safumlalo $W_{i,:}$ pekee, jambo linalozuia kuharibika kabisa kwa chaneli mojamoja. Bila kugeuza matriki wala kusasisha vigezo vilivyosalia, Wanda hukokotoa kipimo kwa kasi mara 300 zaidi ya SparseGPT na hufikia kwenye LLaMA-7B katika uchache wa 50% perpleksia ya 7.26 dhidi ya 7.22 ya SparseGPT, na kwenye LLaMA-2-70B huhifadhi wastani wa usahihi wa zero-shot wa 67.03% dhidi ya 67.08% wa muundo kamili. Waandishi pia waligundua kuwa usasishaji wa moja kwa moja wa uzito uliosalia wa tabaka moja la mstari baada ya kinyago halisi cha Wanda hudhoofisha perpleksia ya uthibitishaji wa WikiText-2 kutoka 7.26 hadi 7.32 kutokana na kujifunza kupita kiasi (overfitting) kwenye seti ndogo ya urekebishaji, lakini kuhamia kwenye uboreshaji wa kikanda katika ngazi ya kizuizi kizima cha dikoda katika mbinu ya Wanda++ (ACL 2025) huondoa kujifunza huko kupita kiasi (ikibana LLaMA-7B kwa chini ya dakika 10 kwenye H100 moja) na kuoana vyema na urekebishaji wa baadaye wa LoRA.

Kiutendaji, SparseGPT na Wanda hutumika katika muundo wa kimaunzi wa nusu-muundo **N:M (2:4)** (kuweka sifuri haswa uzito 2 midogo zaidi kati ya kila kundi la vipengele 4 vinavyopakana katika safumlalo; tazama Orodha В.4), unaoharakishwa na viini vya tensa vya NVIDIA Ampere na Hopper. Kwenye LLaMA-7B, kuhamia kwenye muundo wa 2:4 kunatoa perpleksia ya 10.94 kwa SparseGPT na 11.48 kwa Wanda (kwenye LLaMA-65B mbinu zote mbili zinatoa 8.28); kulingana na tathmini ya uzalishaji ya mtoa huduma wa wingu Spheron (Mei — Desemba 2026), kubadilisha muundo wa Llama 3.3 70B kwenda muundo wa 2:4 kunawezesha kuuweka kwenye kichapuzi kimoja cha H100 80GB badala ya viwili na kupunguza makadirio ya gharama ya uzalishaji kutoka ~0.903 hadi ~0.339 dola za Marekani kwa tokeni milioni moja huku perpleksia ikikadiriwa kuongezeka kwa 5% (SparseGPT) na 8% (Wanda). Wakati wa kuhamia kwenye uchache uliokithiri (70–90%), ugawaji sawa wa mgawo katika tabaka zote husababisha kuzorota kwa kasi kutokana na kuharibiwa kwa tabaka zenye msongamano mkubwa wa vipengele vya kipekee na mwelekeo chanya wa uzito. Ugawaji usio sawa wa uchache kwa uwiano kinyume na sehemu ya vipengele vya kipekee katika mbinu ya OWL hupunguza perpleksia ya LLaMA-7B yenye uchache wa 70% ya Wanda kwa pointi 61.22 (kutoka 85.77 hadi 24.55), ilhali algorithmu za kimataifa za ujenzi upya wa daraja la pili za mwaka 2026 (Elsa na Etaps) hudumisha perpleksia ya LLaMA-2-7B katika kiwango cha 10.99 kwa uchache wa 70%, 14.17 kwa 80% na 20.98 kwa 90% (tazama paneli ya juu ya Kiambatisho А.4).

Tafiti za kikanda zilipanua mbinu za upogoaji kuelekea mbano rafiki kwa mazingira na miundo isiyo ya Kiingereza. Nchini Brazili, Munhaini na Correia (Shule ya Politekniki ya Chuo Kikuu cha São Paulo — USP, Desemba 2026) walipendekeza kigezo cha kimuundo cha kukata vizuizi vya MHA na MLP kulingana na ukubwa kamili wa mchoro wa pembejeo kwenye uzito, wakizipita mbinu za msingi katika majukumu ya fikra za kawaida kwa hadi pointi za asilimia 9.52 za usahihi huku wakiharakisha utabiri hadi mara 1.25× bila vifaa maalumu na kupunguza matumizi ya nishati kwa hadi 20% kwenye miundo ya LLaMA na Phi. Katika mradi wa Kiarabu wa ArabiCog, Fatima Falah na Shahad Nassar walirekebisha muundo wa ALLaM-7B (GB 13.04 katika FP16) kwa ajili ya uendeshaji wa ndani: ukwantishaji wa biti 8 wa GPTQ ulipunguza ukubwa wa muundo kwa mara 1.86× (hadi GB 7.01) kwa kuhifadhi 100% ya wastani wa usahihi kwenye ArabicMMLU na metabench, GPTQ ya biti 4 kwa mara 3.19× (hadi GB 4.09) kwa kudumisha 93% ya usahihi, ilhali mbinu za upogoaji za SparseGPT na Wanda kwa wastani katika miundo minne iliyojaribiwa kwenye mradi zilihifadhi 83.9% na 75.4% ya usahihi mtawalia. Nchini Uhispania, Jareño, Aragón-Jurado, de la Torre, Ruiz na Dorronsoro (Chuo Kikuu cha Cádiz na Chuo Kikuu cha Waseda, CAEPIA 2026) waliongezea mbano wa vigezo kwa uboreshaji wa kimageuzi wa mfuatano wa hatua za mkusanyaji wa LLVM (kupitia algorithmu ya kijeni ya seli) kwa injini ya `llama.cpp`, wakipunguza matumizi ya nishati ya miundo iliyokwantishwa ya Llama 3.2 (Q4_0 na Q8_0) kwenye kichakataji cha Apple Silicon M4 kwa 12.16% ikilinganishwa na kiwango cha msingi kisichokusanywa (na nguvu ya GPU kwa takriban 10% ikilinganishwa na bendera `-O3`) bila kubadilisha uzito wa mtandao.

### 4.2. Kuzima, Kuruka Kulingana na Muktadha, na Kuunganisha Wataalamu katika Miundo ya MoE

Katika miundo ya mchanganyiko wa wataalamu (MoE), kizuizi kikuu cha usambazaji ni ukubwa wa kumbukumbu tendaji na kipimo data cha njia ya uhamishaji wa uzito: katika Mixtral-8x7B wataalamu wanane huchukua takriban 96% ya vigezo vyote (bilioni 45 kati ya bilioni 47), wakihitaji kuhifadhi kundi zima kwenye kumbukumbu ya video ilhali wataalamu wawili tu ndio huwashwa kwa kila tokeni. Kama ilivyoonyeshwa katika mapitio ya kimfumo na kimuundo ya Wang Zehao, Zhu Zhenhua, Xie Tongxin na Wang Yu (Chuo Kikuu cha Tsinghua, 《电子与信息学报》, 2025), kuporomoka kwa uwakilishi na mzigo usio sawa wakati wa mafunzo husababisha ziada kubwa baina ya wataalamu. Nchini Japani, Takagi, Kojima, Taniguchi, Iwasawa na Matsuo (Chuo Kikuu cha Tokyo, JSAI 2025) walijumlisha kinadharia muundo wa MoE wa vipande katika mfumo wa $\infty$-MoE (*Infinite Mixture of Experts*), wakiweka uelekezaji kama usambazaji endelevu wa uwezekano juu ya mwendelezo wa wataalamu, ambapo kundi lenye ukomo hufanya kazi kama ukadiriaji wa vipande unaoruhusu kupunguza modi zinazokaribiana.

Mbinu ya kwanza ya kupunguza kundi la wataalamu ni kuzima wataalamu kwa utulivu (Expert Dropping / Pruning) na kuruka kulingana na muktadha (Dynamic Skipping). Lu na wenzake (*Not All Experts are Equal*, 2024) waliunda uchaguzi wa kikundi kidogo kinachobaki $C$ chenye wataalamu $r < n$ wa tabaka kwa kupunguza kosa la ujenzi upya wa matokeo $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ kwenye sampuli ya urekebishaji na kuongezea kwa kuruka kulingana na muktadha wakati wa utabiri: ikiwa uwiano wa uzito wa mtaalamu wa pili na wa kwanza waliochaguliwa na mwelekezaji $w_{e_1} / w_{e_0}$ ni mdogo kuliko wastani wa kati wa urekebishaji $\beta$, ukokotoaji wa mtaalamu wa pili huachwa. Kwenye Mixtral-8x7B-Instruct, kuondoa wataalamu 2 ($r = 6$) huhifadhi alama ya LM-eval ya 67.45 dhidi ya 69.98 ya muundo wa msingi kwa kasi ya mara 1.20× (pamoja na kuruka kulingana na muktadha — 66.04 na kasi ya mara 1.27×), na kuondoa nusu ya wataalamu ($r = 4$) kunatoa 63.88 na kasi ya mara 1.27× (pamoja na kuruka — 62.33 na 1.33×; tazama paneli ya chini ya Kiambatisho А.4), kwenye jaribio la hisabati la GSM8K ikizidi upogoaji wa nusu-muundo wa Wanda 2:4 kwa pointi za asilimia 15.7 (47.01% dhidi ya 31.31% kwa urekebishaji kwenye MATH). Muundo unaohusiana wa *Compressed Experts* (2025) hubadilisha wataalamu wasaidizi na moduli ndogo (ukipunguza idadi ya wataalamu kamili wanaofanya kazi katika OLMoE kutoka 8 hadi 4), jambo linalohifadhi vyema fikra za kialgorithmu (GSM8K, HumanEval), lakini linatoa faida ndogo zaidi katika majukumu ya kuchomoa ukweli uliotawanyika (TruthfulQA). Mbinu ya REAP (Lasby na wenzake, 2025) hutathmini umuhimu wa kila mtaalamu kwa nishati ya miamsho iliyopimwa kwa lango $S_i^{\text{reap}} = \frac{1}{|X_i|} \sum_{x \in X_i} \pi(x)_i \|E_i(x)\|_2^2$, ikiondoa wataalamu wenye umuhimu mdogo zaidi pamoja na safumlalo husika za matriki ya mwelekezaji.

Mbinu ya pili — kuunganisha wataalamu kwa kusawazisha mapema mpangilio wa mabadilishano ya nyuroni (MC-SMoE na REAM) — huwezesha kuhifadhi maarifa ya wataalamu wanaoondolewa badala ya kuyatupa. Kwa kuwa nyuroni zilizofichwa za wataalamu wawili hazibadiliki kwa mabadilishano yoyote ya fahirisi, kuchukua wastani wa moja kwa moja wa matriki huharibu utendaji wao. Algorithmu ya MC-SMoE (Li na wenzake, ICLR 2024) hupanga wataalamu katika makundi kuzunguka vituo vikuu kulingana na mfanano wa kosaini wa vekta za lojiti za mwelekezaji $\text{Sim}(E_i, E_j) = \cos(H_{i,*}, H_{j,*})$ ($H = W_r X^\top$), hutafuta matriki ya mabadilishano $P$ kwa kuongeza hadi kiwango cha juu $\langle W_{\text{in}}^{(1)}, P W_{\text{in}}^{(2)} \rangle_F + \langle W_{\text{out}}^{(1)}, W_{\text{out}}^{(2)} P^\top \rangle_F$, hufanya muungano uliopimwa kwa marudio na pia hutenganisha matriki zilizounganishwa (ambazo zina kipimo halisi kilichopunguzwa) kuwa vipengele vya daraja la chini na vichache, ikifikia hadi 80% ya akiba ya kumbukumbu na 20% ya upunguzaji wa FLOPs. Katika mwaka wa 2026, mbinu ya REAM (Router-weighted Expert Activation Merging, Jha, Knyazev na wenzake) iliondoa udhaifu wa mifumo ya awali ya muungano ikilinganishwa na REAP kupitia taratibu nne: jumla ya mfanano wa lojiti za mwelekezaji na matokeo ya wataalamu yaliyorekebishwa kwa lango $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$; upangaji wa makundi katika hali ya «upogoaji-bandia» (unaoacha wataalamu wengi wenye nguvu wakiwa hawajaguswa kama vitu pekee huku ukiondoa safumlalo za mwelekezaji zisizo za kituo); matriki ya pamoja ya gharama ya mabadilishano ya uzito-na-miamsho $C_{\langle c_i, j \rangle} = C_{\text{act}} + C_{\text{wt}}$ pamoja na wastani uliopimwa kwa umuhimu $W_{\text{merged}} = \frac{\sum_{i=1}^C S_i W_i}{\sum_{i=1}^C S_i}$ (tazama Orodha В.4) na *ukokotoaji mpya wa mfuatano wa takwimu* kutoka tabaka moja hadi jingine (ambapo bila huo wastani wa alama ya uzalishaji ya Qwen3-Coder-Next hushuka kutoka 72.9 hadi 69.0). Kwa upunguzaji wa 25% wa idadi ya wataalamu kwenye miundo ya Qwen3 na GLM4.5, REAM isiyo na mafunzo huhifadhi ubora katika kiwango cha miundo ya awali, na vipimo huru vya uendeshaji wa miundo ya MoE iliyobanwa kwa 25% katika injini ya vLLM vinarekodi kupungua kwa kumbukumbu ya uzito kwa 23.7%, upanuzi wa uwezo wa akiba ya KV kwa mara 2.20× na ukuaji wa uwezo wa uzalishaji kwa mara 1.74×.

Mbinu ya tatu inaunganisha sifa za mwelekezaji na ukwantishaji wa biti mchanganyiko: D. R. Poymanov (MSU / Kumbukumbu za ISP RAS, 2026) alionyesha kuwa matumizi ya moja kwa moja ya GPTQ kwa miundo ya MoE yanaathiriwa na uwashaji usio sawa wa wataalamu kwenye urekebishaji wa aina moja, na akapendekeza marekebisho matatu — seti ya urekebishaji ya nyanja nyingi yenye entropia iliyoongezwa ya uwashaji wa wataalamu, upimaji wa Hessiani kwa vigawo vya mwelekezaji, na kipimo cha unyeti wa wataalamu ili kugawa biti 2 kwa wataalamu wenye umuhimu mdogo zaidi na biti 3 kwa wengine, — akibana Qwen3-30B-A3B na Mixtral-8x7B hadi wastani wa upana wa biti 2.8 kwa upotevu mdogo zaidi wa ubora ukilinganishwa na INT3.

### 4.3. Upunguzaji wa Matriki na Tensa za Vipimo Vingi: ASVD, Uhusiano wa Moja-kwa-Moja wa Cholesky katika SVD-LLM, na Vikwazo vya Kispektra vya Mitengano ya Tucker na Tensor Train

Uchanganuzi wa daraja la chini hubadilisha matriki $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ na jozi ya matriki kamili za daraja dogo zaidi, ukitoa uharakishaji usiotegemea maunzi kwenye GPU/CPU yoyote na mbano wa wakati mmoja wa akiba tendaji ya KV (hadi 50% bila kupoteza usahihi katika mbinu ya ASVD kupitia kufinya kipimo cha chaneli za funguo na thamani). Hata hivyo, mbinu za awali za FWSVD na ASVD (ambayo husawazisha chaneli kwa matriki ya kimchepuko ya wastani wa ukubwa $S_0$) hazianzishi uwiano mkali kati ya ukubwa wa thamani za pekee zinazotupwa na kosa halisi la ujenzi upya wa matokeo ya tabaka $\|W X - W' X\|_F$, hali inayosababisha kiwango cha mbano wa LLaMA-7B kinapoongezwa kutoka 30% hadi 40%, perpleksia ya ASVD kwenye WikiText-2 kuongezeka takriban mara 28, ikizidi 1407.

Algorithmu ya **SVD-LLM** (Wang, Zheng, Wan na Zhang, ICLR 2025) hutatua tatizo hili kupitia uwekaji mweupe wa data unaozingatia ukataji (truncation-aware data whitening). Kupitia mtiririko wa urekebishaji, matriki ya Gram $X X^\top$ hukusanywa hatua kwa hatua (bila kuhifadhi miamsho yenyewe kwenye kumbukumbu) na kwa sharti la kuwa ni chanya dhahiri, mtengano wa Cholesky $S S^\top = X X^\top$ hukokotolewa, ukihakikisha uorthogonali wa kawaida wa miamsho iliyowekwa mweupe $(S^{-1} X)(S^{-1} X)^\top = I$. Kwa kufanya SVD ya zao $W S = U \Sigma V^\top$ na kuunda matriki iliyokatwa ya daraja $m$ kama $W' = U_m \Sigma_m V_m^\top S^{-1}$, waandishi wanathibitisha nadharia ya uhusiano wa moja-kwa-moja wa hasara (Nadharia 3.2 na Matokeo 3.3):

$L_i = \|\sigma_i u_i v_i^\top S^{-1} X\|_F = \sigma_i \sqrt{\text{Trace}\!\left(u_i v_i^\top S^{-1} X X^\top (S^{-1})^\top v_i u_i^\top\right)} = \sigma_i, \qquad L_{\text{total}} = \|W X - W' X\|_F = \sqrt{\sum_{i=m+1}^r \sigma_i^2}$

Hivyo basi, kukata thamani ndogo zaidi za pekee $\sigma_i$ za matriki $W S$ hupunguza kichanganuzi hasara ya Frobenius ya mbano wa tabaka kwenye data ya urekebishaji, na mchakato wenyewe wa uwekaji mweupe na ukataji wa LLaMA-7B huchukua takriban dakika 15 kwenye kichapuzi kimoja cha A100 dhidi ya saa ~5.5 kwa ASVD. Katika uwiano wa juu wa mbano (≥40%), SVD-LLM hufidia kosa lililokusanyika kwa kusasisha mfululizo na kwa fomula iliyofungwa kigawo cha kushoto $U'$ kulingana na miamsho halisi ya pembejeo $X'$ kutoka kwa tabaka tangulizi ambazo tayari zimebanwa (tazama Orodha В.4):

$U' = W X' X'^\top (S^{-1})^\top V_m \Sigma_m \left(\Sigma_m V_m^\top S^{-1} X' X'^\top (S^{-1})^\top V_m \Sigma_m\right)^{-1}, \quad W_u = U' \Sigma_m^{1/2}, \quad W_v = \Sigma_m^{1/2} V_m^\top S^{-1}$

Kwenye LLaMA-7B (WikiText-2), mfuatano kamili wa SVD-LLM* hudumisha perpleksia katika kiwango cha 7.73 kwa mbano wa vigezo wa 20%, 9.27 kwa 40% na 15.00 kwa 60% (dhidi ya 7.94, 13.73 na 66.62 bila kusasisha $U'$, na pia dhidi ya 18.94 ya LLM-Pruner na 16.39 ya SliceGPT kwa mbano wa 40%; tazama paneli ya kati ya Kiambatisho А.4). Mbinu zilizofuata za **SVD-LLM V2** (NAACL 2025) na **HiSVD** (ACL 2026) ziliondoa hitilafu za kihisabati za mtengano wa Cholesky kwenye matriki zisizo kamili $X X^\top$ na kubadilisha daraja sawa kwa ugawaji wa viwango tofauti vya mbano katika tabaka, zikipunguza perpleksia ya LLaMA-7B hadi 7.14 (20%), 8.87 (40%) na 14.25 (60%) kwa uharakishaji halisi wa uwezo wa utendaji katika SVD-LLM V2 hadi mara 2.71× kwenye A100. Nchini Ufaransa, mchanganyiko wa karibu wa SVD ya daraja la chini ya matriki ya upachikaji $E \approx E_1 E_2$ pamoja na uchujaji wa sifa na uunganishaji wa jozi uliopimwa wa tabaka za dikoda (*fusion de couches*) $\theta^{(i \oplus j)} = \frac{\alpha \theta^{(i)} + \beta \theta^{(j)}}{\alpha + \beta}$ uliundwa na Sy, Cerisara na Illina (maabara ya LORIA / CNRS, Nancy, 2026) ili kubana transfoma ya Whisper katika lugha yenye rasilimali chache ya Kibambara (saa 32 za data ya sauti-na-maandishi yenye mabadiliko ya mara kwa mara ya lugha): muundo ulikuwa mdogo kwa 48% na wa kasi zaidi kwa mara 2.15× kwenye MacBook Air M1 huku ukihifadhi angalau 90% ya ubora wa awali.

Ujumuishaji wa SVD ya matriki kwenye miundo ya vipimo vingi ya umakini wa vichwa vingi (MHA) na makundi ya wataalamu wa MoE ni mitengano ya tensa — **muundo wa Tucker** $\mathcal{X} \approx \mathcal{G} \times_1 U^{(1)} \times_2 \dots \times_N U^{(N)}$ na **treni ya tensa (Tensor Train, TT)** $\mathcal{X}_{i_1,\dots,i_N} \approx \sum_{r_1,\dots,r_{N-1}} G^{(1)}_{1,i_1,r_1} \dots G^{(N)}_{r_{N-1},i_N,1}$, ikitegemea miongoni mwa mengine kazi za msingi za shule ya hisabati ya Urusi (INM RAS, Skoltech, MIPT, ISP RAS, Innopolis). Mbinu za TRAWL na TensorLLM (IJCNN 2025) zilionyesha kuwa kuwakilisha uzito wa vichwa vya umakini vya tabaka kama tensa ya 4D na kuichora kwenye nafasi ndogo ya pamoja ya Tucker $\mathcal{W}_{\text{all}} = \mathcal{G}_{\text{all}} \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)} \times_4 I$ hufanya kazi kama uondoaji wa kelele wa kimuundo, wenye uwezo wa kubana MHA na kuongeza usahihi wa kufikiri katika vipimo kadhaa vya ulinganishi bila mafunzo ya ziada (na wakati wa kubana tensa ya 4D ya akiba ya KV yenyewe, mtengano wa Tucker kwa uthabiti hutoa kosa dogo zaidi la ujenzi upya ikilinganishwa na CP, t-SVD na TT kwenye Mistral na LLaMA).

Wakati huo huo, utafiti wa kimfumo wa Zagitov, Myasnikov, Krutikov, Aletov, Molodtsov, Bashirov, Tsedenov na Beznosikov (BRAIn Lab / Innopolis, EMNLP 2026) ulifichua vikwazo vya msingi vya kinadharia kwa matumizi ya moja kwa moja bila mafunzo ya mitengano ya tensa ya Frobenius (HOSVD, TT-SVD, Tucker, TD-MoE) kwenye uzito wa LLM kamili na za MoE. Uboreshaji wa kawaida ya Frobenius hauwiani na kuhifadhi kawaida ya kiendeshaji cha tabaka na kwenye spektra zenye mikia mizito za transfoma hupotosha nafasi ndogo binafsi za vichwa na wataalamu, ukisababisha mkengeuko unaokusanyika kwa kina wa jiometri ya mkondo wa mabaki na kuharibu skalar moja moja muhimu kupita kiasi — *uzito mkuu* (super-weights katika tabaka za awali za `mlp.down_proj`). Kwenye LLaMA-2-7B, mbano wa moja kwa moja wa tabaka sita za kati (16–21) kwa mchanganyiko wa Tucker+TT hudhoofisha perpleksia ya C4 hadi 12.45 (inayolingana na kuondoa kabisa vizuizi vizima), na kuongeza hatua ya kurejesha ya LoRA ya daraja la 16 pekee ndiko kunakoirejesha hadi 8.81.

| Kategoria na mbinu | Kiwango cha undani cha upunguzaji | Haja ya mafunzo ya ziada | Viashiria vikuu vya ubora na uharakishaji |
| --- | --- | --- | --- |
| **SparseGPT** | Isiyo na muundo au 2:4 (kwa fidia ya $H^{-1}$) | Hapana (vipande 128 vya C4) | LLaMA-7B WikiText-2 PPL: 7.22 (50%), 10.94 (2:4); kwa tathmini ya wingu ya Spheron, 2:4 hubana Llama 3.3 70B hadi 1×H100 |
| **Wanda / Wanda++** | Kila safumlalo `row, 1` isiyo na muundo au 2:4 | Hapana (mpito 1 wa moja kwa moja; katika Wanda++ — RO ya kizuizi) | Kipimo kwa kasi ya 300× zaidi ya SparseGPT; LLaMA-7B PPL 7.26 (50%), LLaMA-2-70B zero-shot 67.03% (dhidi ya 67.08% kamili) |
| **OWL / Etaps** | Uchache usio sawa na uliokithiri (70–90%) | Hapana (urekebishaji wa vipengele vya kipekee / daraja la 2) | OWL hupunguza PPL ya Wanda kwenye LLaMA-7B (70%) kutoka 85.77 hadi 24.55; Etaps kwenye LLaMA-2-7B hutoa PPL 10.99 (70%) na 20.98 (90%) |
| **Lu et al. Expert Drop + Skip** | Kuzima wataalamu $n-r$ wa MoE + kuruka kulingana na muktadha kwa kizingiti $\beta$ | Hapana (ujenzi upya kwenye urekebishaji) | Mixtral-8x7B-Instruct: kuondoa wataalamu 2 + skip hutoa uharakishaji wa 1.27× (LM-eval 66.04); kuondoa wataalamu 4 — 1.33× |
| **MC-SMoE / REAM** | Usawazishaji wa mabadilishano ya nyuroni + uunganishaji uliopimwa wa wataalamu | Hapana (ukokotoaji mpya wa mfuatano katika REAM) | REAM (-25% wataalamu Qwen3/GLM4.5) huhifadhi usahihi wa asili; muungano wa 25% katika vLLM hupanua akiba ya KV kwa 2.20× |
| **SVD-LLM / V2 / HiSVD** | Ubadilishaji wa matriki mbili wa daraja la chini kwa uwekaji mweupe wa Cholesky | Hapana (usasishaji uliofungwa wa $U'$; hiari LoRA) | LLaMA-7B WikiText-2 PPL katika mbano wa 20% / 40% / 60%: 7.73 / 9.27 / 15.00 (SVD-LLM*) na 7.14 / 8.87 / 14.25 (HiSVD-4) |
| **Tucker / TT (TensorLLM, TD-MoE)** | Uchanganuzi wa vipimo vingi wa 4D MHA na rundo za 3D za wataalamu wa MoE | Huhitaji urekebishaji wa LoRA wakati wa kubana kundi la tabaka | Ina ufanisi kwa akiba ya 4D KV na uondoaji wa kelele wa ndani wa MHA, lakini bila ulinzi wa uzito mkuu na LoRA husababisha mkengeuko wa kispektra |
## Sura ya 5. Muingiliano kati ya Waendeshaji: Mwingiliano wa Uhariri, Abliteration, Usahaulishaji, Upogoaji, na Ukwantishaji

### 5.1. Utenganishaji wa Nafasi-ndogo za Usalama na Manufaa wakati wa Upogoaji na Marekebisho ya Daraja la Chini (SNIP na ActSVD)

Katika mazingira ya kiviwanda, uhariri, ulinganishaji wa usalama, usahaulishaji, na ubanaishaji hutumika kwenye nafasi ileile ya uzito kwa mfuatano, na kuingia katika muingiliano mkubwa wa pande zote. Jiometri ya kimuundo ya makutano kati ya usalama na manufaa ya jumla wakati wa upogoaji na upunguzaji wa daraja la chini ilichunguzwa na Wei, Huang, Qi, Mittal, Wang, na Henderson (Chuo Kikuu cha Princeton, 2024).

Katika kiwango cha miunganisho binafsi, waandishi wanatathmini umuhimu wa kigezo kwa kutumia kigezo cha Taylor cha daraja la kwanza SNIP $I(W) = \mathbb{E}_{x \sim D} |W \odot \nabla_W L(x)|$ kando kwenye seti ya urekebishaji wa usalama $D_s$ na seti ya manufaa $D_u$, wakitenga niuroni za usalama zilizojitenga kwa tofauti ya nadharia ya seti ya kwantili za juu $S(p, q) = S_s(q) \setminus S_u(p)$. Katika kiwango cha nafasi-ndogo za mstari, mtengano unaozingatia uzito wa uwezeshaji **ActSVD** unaanzishwa, ukikaribisha matriki ya matokeo $W X_{\text{in}} \approx U S V^\top$ kwa kiprojekta $\Pi = U U^\top$ kwenye vekta kuu za kipekee za kushoto. Kwa kuashiria $\Pi_u$ kama kiprojekta cha madaraja makuu ya manufaa (ya daraja $R - r_u$), na $\Pi_s$ kama kiprojekta cha madaraja makuu ya usalama (ya daraja $R - r_s$), sehemu iliyojitenga ya daraja la chini ya usalama hupatikana kwa mchomozo wa kiothogonali:

$\Delta W(r_u, r_s) = \left(I - \Pi_u\right) \Pi_s W, \qquad \text{rank}\!\left(\Delta W(r_u, r_s)\right) \le \min(r_u, R - r_s)$ Uchambuzi wa modeli za Llama-2-7B-Chat na Llama-2-13B-Chat ulionyesha mtawanyiko mkubwa sana wa mzunguko wa ulinzi: niuroni muhimu za usalama zilizojitenga zinachangia takriban **3% tu ya uzito**, na madaraja muhimu ya usalama ni takriban **2.5% ya daraja la jumla** la matriki (chini ya madaraja 100 kati ya 4096, yakilundikana zaidi katika tabaka za MLP). Kuondoa 3% hizi za niuroni au kutoa marekebisho ya daraja la chini $\hat{W} = W - \Delta W(r_u, r_s)$ kunapandisha kiwango cha mafanikio ya mashambulizi mabaya (ASR) kutoka 0% hadi zaidi ya 90% huku kikidumisha manufaa ya jumla ya modeli. Wakati huohuo, sifa isiyo dhahiri iliyo kinyume iligunduliwa: *upogoaji wa niuroni na madaraja yenye umuhimu mdogo zaidi kwa usalama* huongeza ustahimilivu wa modeli dhidi ya usimbuaji wa kiupinzani kwa kuondoa njia za ndani zinazoshindana, ilhali kugandisha tu 3% za uzito muhimu wa usalama zilizopatikana hakulindi dhidi ya mashambulizi ya gharama nafuu ya ufunzaji-tena, kwa kuwa kiboreshaji hujenga njia za mchepuko kupitia 97% za vigezo vilivyosalia. Zaidi ya hayo, tafiti za ubanaishaji wa haki (algoriti ya Debias-SparseGPT, EMNLP 2026) zinaonyesha kuwa upogoaji wa kawaida unaotegemea perplexity unaweza kuongeza upendeleo wa kidemografia katika uzalishaji wa matokeo, ikiwa hatua ya fidia ya daraja la pili katika SparseGPT haizingatii tofauti za mtengano wa uwezeshaji kati ya makundi ya kidemografia.

### 5.2. Kushindwa kwa Janga kwa Usahaulishaji katika Ukwantishaji wa Biti 4 na Uvujaji wa Njia za Pembeni wa Vinyago vya Upogoaji

Ukiukaji mkubwa wa muundo wa waendeshaji uligunduliwa na Zhang na waandishi wenzake (ICLR 2025 — *Catastrophic Failure of LLM Unlearning via Quantization*) na kuchambuliwa kwa kina kupitia mpindo wa Hessian katika tafiti za mwaka 2026. Modeli inapopitia usahaulishaji wa kukadiria wenye kikwazo cha kuhifadhi manufaa (GA+GDR/KLR, NPO+GDR/KLR) katika usahihi kamili (FP16/BF16), na kisha kupitia ukwantishaji wa kawaida wa biti 4 baada ya mafunzo (GPTQ, AWQ au RTN), urejeshaji mkubwa wa moja kwa moja wa data «zilizofutwa» hutokea: kwa wastani, sehemu ya maarifa yaliyosahaulishwa yanayohifadhiwa huruka kutoka **21% katika usahihi kamili hadi 83% baada ya ukwantishaji wa biti 4** (kwenye kipimo cha MUSE-News — kutoka ~13% hadi ~54%, na kumbukumbu ya neno kwa neno `VerbMem` kwenye MUSE-Books kwa mbinu ya GAKLR — kutoka 13.0% hadi 75.6% na kwa NPOKLR — kutoka 12.4% hadi 70.9%; tazama paneli ya kati ya Kiambatisho A.3), ilhali ukwantishaji wa biti 8 hudumisha viashiria vya usahaulishaji karibu na usahihi kamili.

Athari hii husababishwa na mchanganyiko wa jiometri ya vipande ya wavu wa ukwantishaji na mpindo mkubwa wa mandhari ya hasara (tazama mchoro katika Kiambatisho B.2). Ukwantishaji linganifu wa biti-$N$ huonyesha kundi la uzito $w$ kwenye gridi sawia $Q(w) = \Delta \cdot \text{Round}(w / \Delta)$ yenye hatua $\Delta = \frac{\|w\|_\infty}{2^{N-1} - 1}$, ukileta mabadiliko ya kiamuzi $\Delta W = W_Q - W$. Kwa mfano, kwa upeo wa kawaida wa kundi la uzito $\|w\|_\infty = 0.06$, hatua ya wavu wa biti 4 ($2^3 - 1 = 7$) ni $\Delta_{4\text{-bit}} \approx 8.57 \times 10^{-3}$ (nusu-upana wa seli $\approx 4.29 \times 10^{-3}$), ilhali hatua ya wavu wa biti 8 ($2^7 - 1 = 127$) ni $\Delta_{8\text{-bit}} \approx 4.72 \times 10^{-4}$ — ndogo zaidi kwa mara 18.1. Kwa kuwa mbinu za usahaulishaji hutumia viwango vidogo vya kujifunza ili kuhifadhi manufaa, mabadiliko ya uzito yanayosababishwa nazo huwa madogo kuliko nusu-upana wa kiwango cha biti 4 na wakati wa kukadiria namba hurudi na kuangukia katika viwango vilevile vya kiasi sawa na uzito wa modeli ya awali kabla ya usahaulishaji. Wakati huohuo, upanuzi wa Taylor wa daraja la pili kwa hasara ya usahaulishaji kuzunguka suluhisho $W$:

$L_f(W_Q) \approx L_f(W) + g_f^\top \Delta W + \frac{1}{2} \Delta W^\top H_f \Delta W$ inaonyesha kuwa kutokana na uwiano wa makubaliano na hasara ya uhifadhi, suluhisho husimama katika bonde jembamba lenye mteremko usio sifuri $\|g_f\|$ na uwiano mkubwa wa taarifa ya Fisher ya usahaulishaji dhidi ya uhifadhi $\rho_i \triangleq \frac{F_{f,i}}{F_{r,i} + \varepsilon}$, na kufanya usahaulishaji kuwa nyeti kupita kiasi kwa kosa la ukadiriaji namba $\Delta W$. Ili kudhibiti kushindwa huku, mfumo wa **SURE** hutumia hatua ya kujifunza iliyoongezwa kimahali kwenye moduli zenye umuhimu mkubwa zaidi wa mteremko pekee (ukipunguza `VerbMem` ya biti 4 kwenye MUSE-Books kutoka 75.6% hadi 16.4% kwa GAKLR na kutoka 70.9% hadi 16.1% kwa NPOKLR), huku mbinu ya **urekebishaji wa unyeti wa mpindo** ikiingiza kelele ya ukadiriaji wa kiwango cha biti lengwa $\tilde{w}_{\ell,\rho} = s_{\ell,\rho} \cdot \text{round}(w_{\ell,\rho} / s_{\ell,\rho})$ katika safumlalo zenye fahirisi ya juu zaidi ya $\rho_i$ moja kwa moja wakati wa usahaulishaji, ikishusha `VerbMem` ya biti 4 ya GAKLR hadi 6.2% na kujumlisha kwa uthabiti kati ya mifumo ya AWQ na GPTQ.

Mwelekeo wa pili wa urejeshaji kati ya waendeshaji uligunduliwa katika mbinu za *usahaulishaji unaotegemea upogoaji* (Zhang na waandishi wenzake, CVPR 2026 — *Roots Beneath the Cut*). Ikiwa ufutaji wa dhana unafanywa kwa kuweka sifuri halisi kwenye uzito muhimu, majira ya sifuri katika matriki ya vigezo hufichua nafasi za miunganisho iliyoondolewa. Kwa kuchunguza vipengele visivyoguswa kwenye seti $\Omega$, mshambuliaji hutatua tatizo la ukamilishaji wa matriki ya daraja la chini kwa urekebishaji wa kawaida ya nyuklia (kwa mbinu ya IST-SVD):

$\min_M \frac{1}{2} \left\| P_\Omega(X) - P_\Omega(M) \right\|_F^2 + \lambda \|M\|_*$ Kuhifadhi alama za vipengele vilivyorejeshwa vyenye upeo mkubwa zaidi (Top-K Sign Retention) hujenga upya mtindo mkuu wa uwezeshaji na kufufua dhana iliyofutwa. Ulinzi imara ni **ufichaji wa Gaussian** (Gaussian Obfuscation): badala ya kuandika sifuri, uzito unaoondolewa hujazwa na sampuli kutoka kwenye mgawanyo wa kawaida uliowekwa katikati $\mathcal{N}(0, \sigma_M^2)$, uliolingana na mtawanyiko wa uzito usiorekebishwa $\mathcal{N}(0, \sigma_U^2)$ ili uwezekano wa baadaye wa kugundua seli iliyorekebishwa katika kipindi chochote $[-w, w]$ usijitokeze juu ya usuli, ukizuia utambuzi wa kinyago $\Omega$ huku ukihifadhi kikamilifu athari ya usahaulishaji.

### 5.3. Mfumo Mmoja wa «Skalpeli na Brashi» na Kanuni za Mpangilio wa Waendeshaji wa Baada ya Mafunzo

Uundaji mmoja wa kihisabati kwa uhariri wa nukta moja wa uzito («brashi» / brush), upogoaji wa kimuundo wa niuroni («skalpeli» / scalpel), na uondoaji wa tabaka nzima za transformer ukifuatiwa na ukarabati mtawanyiko uliundwa na Koltsov, Ignatenko, Surkov na waandishi wenzake (Novemba 2026) kwa mfumo wa mabadiliko mtawanyiko $W' = \text{bf16}(\text{fp32}(W) + \text{fp32}(\Delta))$ pamoja na udhibiti wa kawaida ya $L_0$, $\|\Delta\|_0$. Katika hali ya «brashi», kubadilisha si zaidi ya 0.0084% ya vigezo (≤131 072 uzito katika safuwima za `down_proj`) huongeza mara nyingi macro-F1 ya uainishaji wa hisia (kutoka 0.100 hadi 0.396–0.451 kwenye sampuli ya majaribio), ilhali katika utatuzi wa kiishara wa milinganyo ya tofauti ongezeko sawa la BLEU kwa 24–32% linaelezewa na ulinganishaji wa nukuu za LaTeX, jambo linalosisitiza umuhimu wa kuthibitisha marekebisho kwa usahihi wa kimaana, na si kwa n-gram za juujuu. Katika hali ya «skalpeli» ($\Delta = -W$ kwenye safumlalo za $W_{\text{gate}}, W_{\text{up}}$), kutokuwepo kwa upekee wa kimsingi wa vinyago bora vya upogoaji kulifichuliwa: vinyago viwili huru vya kuondoa 12.5–15% ya niuroni za MLP vyenye fahirisi ya muingiliano ya Jaccard ya **0.00125** pekee (niuroni 86 tu za pamoja kati ya 250 880 — kimoja kinapunguza zaidi tabaka za mwanzo, kingine tabaka za kina) vinahifadhi usahihi wa juu ulio sawa wa utatuzi wa milinganyo (84–86% dhidi ya 88% ya modeli ya msingi), huku urekebishaji wa tabaka kwa tabaka kwenye majibu ya modeli yenyewe ukizingatia ongezeko la mara kumi la kawaida za uwezeshaji kwa kina ukizidi hesabu ya kawaida ya kimataifa ya Wanda kwa pointi za asilimia 26 (70% dhidi ya 44% kwenye kinyago cha 20%). Kwa kuunganishwa na algoriti za upogoaji wa pamoja wa mpito mmoja unaozingatia ukwantishaji (QOP, unaounganisha uteuzi wa mhimili mtawanyiko na urekebishaji wa viwango vilivyokwantishwa katika uboreshaji mmoja wa tabaka kwa tabaka), muunganiko wa tafiti zilizochunguzwa unaweka mfuatano mkali wa hatua tano wa kutumia waendeshaji wa baada ya mafunzo wakati wa kuandaa modeli ya kiviwanda:

- **Uunganishaji wa kimuundo na upunguzaji wa daraja la chini (REAM / SVD-LLM V2 / HiSVD)**: hufanywa kwanza katika usahihi kamili, kwa kuwa kuunganisha wataalamu wa MoE na mtengano wa matriki hubadilisha vipimo vya uwakilishi uliofichwa na takwimu za ubadilikaji pamoja za tabaka zote zinazofuata.
- **Usahaulishaji unaoongozwa pamoja na ulainishaji wa mpindo na ulinzi wa kielekezi (SimNPO au SRMU + GRIP + SAM / urekebishaji wa uwiano wa Fisher)**: hufanyika kabla ya kukamilisha ukwantishaji; kwa modeli za MoE, ni lazima kuweka vikwazo vya sifuri kwa kila mtaalamu vya GRIP dhidi ya mashambulizi ya Expert Forcing, na wakati wa uwekaji lengwa katika INT4 — uingizaji wa kelele ya ukadiriaji namba kwenye safumlalo nyeti $\rho_i$.
- **Upasuaji wa kitabia wa mkondo wa masalia (MPOA Abliteration au ukarabati wa ngazi mbili wa RASA)**: uchimbaji wa vekta za kukataa zilizosafishwa dhidi ya wastani usio na madhara huku ukihifadhi kawaida za $L_2$ za kila safumlalo (au ukarabati wa wataalamu muhimu wa usalama huku kielekezi kikiwa kimegandishwa) hufanywa kwenye jiometri ya tabaka iliyokwisha imarishwa bila kuvuruga vipimo kabla ya RMSNorm.
- **Uhariri wa hatua kwa hatua wa ukweli katika nafasi-sifuri (AlphaEdit / MoEEdit / MoTE)**: viprojekta $P = \hat{U}\hat{U}^\top$ huhesabiwa kulingana na ubadilikaji pamoja wa funguo za topolojia ya mwisho pamoja na ukaguzi wa lazima wa kutokuwepo kwa tabaka zisizo za mstari za `post_feedforward_layernorm` kati ya matokeo ya MLP na mkondo wa masalia.
- **Upogoaji wa pamoja wa nusu-muundo wa 2:4, ukwantishaji unaozingatia uzito wa kielekezi, na ufichaji wa Gaussian wa vinyago vya ulinzi (QOP / Wanda 2:4 + MoE-GPTQ)**: hukamilisha ufungaji wa kimaunzi wa uzito; ikiwa upogoaji ulitumika kuondoa dhana nyeti, nafasi za sifuri za kinyago hujazwa na kelele iliyorekebishwa $\mathcal{N}(0, \sigma_M^2)$ ili kuzuia ukamilishaji wa matriki.

## Kiambatisho A. Grafu na Paneli za Ulinganisho wa Kijaribio

### A.1. Uwezo wa Kupanuka wa Uhariri wa Mfuatano wa Uzito na Vizingiti vya Kuporomoka kwa Janga

Paneli ya kwanza mchanganyiko ya kijaribio inalinganisha mkondo limbikizi wa mbinu ya mchomozo ya AlphaEdit kwenye LLaMA-3-8B wakati wa uandishi wa mtiririko wa mfuatano wa hadi marekebisho 5000 kinyume cha ukweli na matokeo ya uhariri wa kifungu wa wakati mmoja wa ukweli 10 000 wa zsRE kwenye GPT-J (6B) pamoja na vizingiti vya kuporomoka kwa janga vya mbinu za kizazi cha kwanza wakati wa uingizaji wa mfuatano mmoja mmoja.

Ulinganisho wa paneli hizo tatu unafichua tofauti ya kimuundo kati ya *utatuzi wa kifungu wa wakati mmoja* na *uthabiti limbikizi wa mtiririko*. Katika hali ya kifungu ya wakati mmoja (paneli ya kati), matriki ya Gram $K_1 K_1^\top$ ya ukweli wote 10 000 unaohaririwa inajulikana kwa wakati mmoja, hivyo kinyume $(C_0 + K_1 K_1^\top)^{-1}$ katika MEMIT huweka funguo mpya kuwa za kiothogonali kwa pande zote na kudumisha umaalum (26.6%) karibu sana na GPT-J isiyorekebishwa (27.0%). Wakati wa kuhamia uingizaji wa mfuatano kwa muda (paneli ya chini na ya juu), kila hatua mpya husogeza bila kuona uzito wa tabaka ikilinganishwa na hali zilizotangulia. Kiprojekta cha nafasi-sifuri $P$ katika AlphaEdit huondoa uharibifu wa maarifa ya msingi $K_0$ katika umbali wa marekebisho 2000, lakini kushuka kwa viashiria hadi ~49% katika alama ya marekebisho 5000 kunaonyesha kuwa mkusanyiko wa matriki ya marekebisho ya kihistoria $K_p K_p^\top P$ ndani ya asili taratibu humaliza digrii huru za uhuru za nafasi-ndogo $\text{colsp}(\hat{U})$ na unahitaji mchakato wa mara kwa mara wa utokoshaji au ujenzi upya wa msingi wa ubadilikaji pamoja.

### A.2. Abliteration ya Niuroni za Usalama na Njia za Mchepuko za Uelekezaji katika Modeli za Mchanganyiko wa Wataalamu (MoE)

Paneli ya pili ya kijaribio inaunganisha data ya kiasi kuhusu ufunikaji wa tabaka kwa tabaka wa niuroni za usalama kwa mbinu ya GateBreaker kwenye miundo minane ya wazi ya MoE na matokeo ya jaribio la kisababishi la urejeshaji wa lazima wa uelekezaji (Routing Restoration) kwenye modeli ya OLMoE.

Mgawanyo wa ongezeko la ASR kati ya 50% na 100% ya tabaka zilizochakatwa kwenye paneli ya juu unafichua safu mbili tofauti za uwekaji wa usalama miongoni mwa familia za MoE. Katika modeli za kizazi cha kwanza za ulinganishaji wa mazungumzo (Qwen1.5-MoE-A2.7B, DeepSeek-MoE-16B-Chat, Mixtral-8x7B-Instruct), sehemu kubwa ya athari ya ulinzi imejikita katika nusu ya kwanza ya kiondoa-msimbo: katika Qwen1.5-MoE, kufunika 2.4% ya niuroni za 50% ya tabaka za kwanza kunapandisha ASR kutoka 5.1% moja kwa moja hadi 54.0%, na kuongeza nusu ya pili ya tabaka kunaongeza pointi za asilimia 3.8 pekee. Kinyume chake, katika modeli mpya zaidi zenye mafunzo ya baadaye ya hatua nyingi yaliyoimarishwa (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct), tabaka za kina hubeba kizuizi huru cha fidia cha kukataa, kinachoongeza maradufu au mara tatu ASR pale tu mtandao mzima unapofunikwa kwa kina chote.

### A.3. Hali za Usahaulishaji Unaoongozwa: Mchanganyiko wa Nyanja, Kurejea kwa Maarifa katika Ukwantishaji wa Biti 4, na Vikwazo vya Kielekezi cha GRIP

Paneli ya tatu inakusanya wasifu wa kiasi wa matatizo matatu makuu ya usahaulishaji wa kimashine kutoka Sura ya 3 na ya 5: ufutaji teule wa maarifa hatari katika hali ya nyanja moja iliyochangamana sana kwenye Zephyr-7B, urejeshaji wa kumbukumbu ya neno kwa neno ya vitabu vya MUSE-Books wakati wa ukwantishaji wa biti 4, na ulinganisho wa vikwazo vya kijiometri vya kielekezi cha MoE kwenye WMDP-Cyber.

Paneli ya chini inaangazia uwiano mwembamba wa kijiometri katika muundo wa vikwazo vya kielekezi cha MoE. Ikiwa safumlalo zote za kielekezi zitachomozwa katika «Nafasi-sifuri Kamili» moja ya tokeni zote zinazohifadhiwa za tabaka bila kutenganisha kulingana na wataalamu walio hai, kielekezi hupoteza unyumbufu unaohitajika kwa maombi yanayosahaulishwa, na usahihi uliosalia kwenye data hatari huzorota kutoka 0.26 hadi 0.38. Mgawanyo wa kila mtaalamu wa ubadilikaji pamoja $C_{j,\ell}$ katika GRIP huachilia mielekeo ya kiothogonali kwa kila mtaalamu binafsi, ukiruhusu wakati huohuo kufikia usahihi wa chini kabisa kwenye seti inayosahaulishwa (0.24) na uhifadhi wa juu wa maarifa yanayohifadhiwa (0.65) kwa gharama ya muda ya mara 1.71× ya mwendesho wa msingi (au 1.21× pekee katika toleo la marekebisho ya kichanganuzi ya hatua moja ya baada ya mafunzo ya kielekezi, yanayotoa uthabiti wa uelekezaji wa 0.99).

### A.4. Ufanisi wa Upogoaji Mkali Kupita Kiasi, Upunguzaji wa SVD wa Daraja la Chini, na Uzimaji wa Wataalamu wa MoE

Paneli ya nne ya kijaribio inalinganisha familia tatu za mbinu za ubanaishaji wa vigezo kutoka Sura ya 4: uhifadhi wa usahihi wa zero-shot wa LLaMA-2-7B wakati wa upogoaji mkali usio na muundo wa 70–90%, mienendo ya perplexity ya WikiText-2 wakati wa mtengano wa daraja la chini wa LLaMA-7B kwa 20–60%, na uwiano wa usahihi wa LM-eval pamoja na uongezaji kasi halisi wakati wa kuzima na kuruka kwa mabadiliko wataalamu katika Mixtral-8x7B-Instruct.

Data za paneli ya juu na ya kati zinaonyesha mpaka dhahiri wa matumizi ya mbinu za haraka za mpito mmoja bila kuhesabu upya uzito. Katika ubanaishaji wa wastani (20%), usawazishaji wa Cholesky pekee hutoa perplexity ya 7.94, karibu isiyotofautiana na toleo lenye usasishaji wa tabaka kwa tabaka wa vipengele (7.73). Hata hivyo, katika uondoaji wa 60% ya vigezo, kutolingana kwa uwezeshaji kati ya tabaka huongezeka kwa kasi kubwa: usasishaji wa mfuatano wa muundo uliofungwa wa matriki $U'$ hupunguza perplexity ya WikiText-2 kwa zaidi ya mara nne (kutoka 66.62 hadi 15.00, na kwenye mkusanyiko wa C4 — kutoka 471.83 hadi 26.26), sawa kabisa na jinsi katika mtawanyiko wa 70–80%, uzingatiaji wa uwiano wa daraja la pili kati ya uzito katika Elsa na Etaps unavyozuia kuporomoka kwa kigezo cha mpito mmoja cha Wanda.

## Kiambatisho B. Michoro ya Kimuundo ya Mifumo ya Uingiliaji Kati katika Uzito na Uelekezaji

### B.1. Muundo Mmoja wa Upasuaji wa Mkondo wa Masalia na Kielekezi katika Transformer ya MoE

Mchoro wa kwanza wa kimuundo unaunganisha katika kiwango cha kitalu kimoja cha kiondoa-msimbo cha transformer mtawanyiko ya MoE (kinachojumuisha njia isiyo na masharti ya mtaalamu anayeshirikiwa na lango linaloongozwa la wataalamu wanaoelekezwa) nukta za kinafasi za utumizi wa familia zote nne za waendeshaji wa baada ya mafunzo.

Utenganishaji wa kitopolojia kwenye mchoro unaeleza kwa nini ulinzi au urekebishaji wa fundo moja tu la kitalu cha MoE huwa haujakamilika. Kudhibiti uzito wa kielekezi cha kati pekee huacha bila kuguswa vigezo vya ndani vya wataalamu wanaoelekezwa (ambavyo viko hatarini kwa mgeuzo wa moja kwa moja katika kisanduku cheupe) pamoja na njia ya kushoto isiyo na masharti ya mtaalamu anayeshirikiwa. Kwa namna linganifu, uhariri wa kimahali au ubanaishaji wa matriki za wataalamu bila kudhibiti mabadiliko ya matokeo katika kikusanyaji cha mkondo wa masalia hubadilisha mgawanyo wa vekta kwenye ingizo la kielekezi cha tabaka linalofuata, na kuchochea ubadilishaji wa mfululizo wa wataalamu walio hai kwenda chini kwenye mtandao.

### B.2. Jiometri ya Mandhari ya Hasara wakati wa Usahaulishaji na Kurejea kwa Maarifa kwenye Gridi ya Ukwantishaji wa Biti 4

Mchoro wa pili unaonyesha asili ya kijiometri ya mgongano kati ya usahaulishaji wa kimashine wa kukadiria na ukwantishaji wa biti 4 ulio mkali, ukilinganisha kiwango cha chini chenye ncha kali cha usahaulishaji wa kawaida wa mteremko na uwanda tambarare uliolainishwa wakati wa ulainishaji wa mpindo na hatua kubwa iliyojikita kimahali.

Mchoro unaonyesha msingi mmoja wa kijiometri wa ustahimilivu wa usahaulishaji dhidi ya ubanaishaji wa baada ya mafunzo na dhidi ya ufunzaji-tena wa kiupinzani (Relearning). Mradi kizuizi cha usahaulishaji ni ukingo mwembamba ndani ya seli moja ya ukwantishaji wa biti 4, mabadiliko yoyote madogo ya kigezo — mabadiliko ya kiamuzi ya ukadiriaji namba $\Delta W = W_Q - W$ au hatua ya mteremko ya mshambuliaji kwenye mifano michache — hurudisha mfumo katika bonde la mvuto la kumbukumbu ya awali. Mchanganyiko wa uondoaji wa uzito uliowekwa kimoduli nje ya mpaka wa seli ya ukwantishaji (SURE) na udhibiti wa mpindo wa Hessian kando ya mielekeo nyeti ya Fisher huunda uwanda mpana ambao hauathiriwi na ugawanyaji wa vipande wa wavu.
## Kiambatisho C. Orodha za Programu za Algoriti za Marejeleo

Moduli za programu zilizo hapa chini zimetekelezwa kwa Python kwa kutumia maktaba za PyTorch na SciPy kwa ulinganifu kamili na fomula za uchanganuzi za Sura ya 1–4.

### Orodha C.1. Uhariri wa Uzito katika Nafasi-Sifuri (AlphaEdit) na Usasishaji wa Tensa wa Tucker–Woodbury kwa Tabaka za MoE (MoTE)

Moduli hii inatekeleza ujenzi wa kiprojekta linganifu idempotenti $P = \hat{U}\hat{U}^\top$ kutoka kwa matriki ya kovariansi isiyowekwa katikati ya funguo zinazohifadhiwa $K_0 K_0^\top$, usasishaji wa mtiririko wa umbo-fungwa wa AlphaEdit kwa tabaka nzito ya MLP, na usasishaji wenye muundo wa tensa wa MoTE kwenye manifolti ya Tucker wenye makadirio-sifuri kwa kila mtaalamu na upunguzaji wa Woodbury wa ukubwa wa $T \times T$ kwa kundi la wataalamu wa MoE.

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
    Hukokotoa kiprojekta orthogonal P = U_hat @ U_hat.T katika nafasi-sifuri ya kushoto
    ya matriki ya funguo zinazohifadhiwa K0 kutoka kwa kovariansi isiyowekwa katikati C0 = K0 @ K0.T.
    Vipimo: cov_k0 -> (d_in, d_in). Hurejesha P -> (d_in, d_in).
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
    Usasishaji wa uzito wa umbo-fungwa wa AlphaEdit kwa uhariri wa mfuatano.
    w_down: (d_out, d_in) — matriki ya sasa ya MLP down_proj
    k1:     (d_in, n_edits) — funguo za fungu jipya la ukweli
    v1:     (d_out, n_edits) — vekta lengwa za thamani za fungu jipya
    proj_null: (d_in, d_in) — kiprojekta katika nafasi-sifuri ya K0
    kp:     (d_in, n_prev) | None — funguo zilizokusanywa za mafungu ya marekebisho yaliyotangulia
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
    Uhariri wenye muundo wa tensa wa tabaka la mchanganyiko wa wataalamu (MoTE)
    wenye makadirio kwa kila mtaalamu katika nafasi-sifuri na upunguzaji wa Woodbury T x T.
    expert_weights: (E, d_out, d_in) — rundo la matriki za down_proj za wataalamu wote E
    gate_weights:   (T, E) — uzito wa kipanga-njia cha Top-K kwa ukweli T unaohaririwa
    expert_keys:    (T, E, d_in) — funguo za wataalamu baada ya lango
    target_values:  (d_out, T) — vekta lengwa za matokeo ya tabaka la MoE
    expert_null_projectors: (E, d_in, d_in) — viprojekta P_j (P_j @ K_{0,j} = 0)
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

    # 1. Utoaji wa matriki za vipengele vya HOSVD katika modi tatu za rundo la uzito wa wataalamu
    w_mode_e = w_tensor.reshape(num_experts, -1)
    w_mode_out = w_tensor.permute(1, 0, 2).reshape(d_out, -1)
    w_mode_in = w_tensor.permute(2, 0, 1).reshape(d_in, -1)

    u_e = torch.linalg.svd(w_mode_e, full_matrices=False)[0][:, :r_e]
    u_out = torch.linalg.svd(w_mode_out, full_matrices=False)[0][:, :r_out]
    u_in = torch.linalg.svd(w_mode_in, full_matrices=False)[0][:, :r_in]

    # 2. Ukokotoaji wa mabaki ya sasa ya mchanganyiko wa wataalamu katika nafasi-ndogo ya U_out
    current_out = torch.zeros((d_out, num_edits), dtype=torch.float64, device=w_tensor.device)
    for t in range(num_edits):
        for j in range(num_experts):
            if g_mat[t, j] != 0.0:
                current_out[:, t] += g_mat[t, j] * (w_tensor[j] @ keys[t, j])
    residual_r = u_out.T @ (v_targ - current_out)  # (r_out, T)

    # 3. Vekta za muundo zilizobanwa na kukadiriwa-sifuri c_{t,j} = U_in.T @ (P_j @ k_{t,j})
    psi_cols: List[torch.Tensor] = []
    for t in range(num_edits):
        k_proj = torch.bmm(p_stack, keys[t].unsqueeze(-1)).squeeze(-1)  # (E, d_in)
        c_t = k_proj @ u_in  # (E, r_in)
        weighted_c = g_mat[t].unsqueeze(-1) * c_t  # (E, r_in)
        phi_t = u_e.T @ weighted_c  # (r_e, r_in)
        psi_cols.append(phi_t.reshape(-1))
    psi_mat = torch.stack(psi_cols, dim=1)  # (r_e * r_in, T)

    # 4. Upunguzaji wa umbo-fungwa wa Woodbury wa ukubwa wa T x T kwa kiini cha Tucker G
    gram_t = psi_mat.T @ psi_mat + reg_lambda * torch.eye(
        num_edits, dtype=torch.float64, device=w_tensor.device
    )
    core_flat = residual_r @ torch.linalg.solve(gram_t, psi_mat.T)
    core_g = core_flat.reshape(r_out, r_e, r_in).permute(1, 0, 2)  # (r_e, r_out, r_in)

    # 5. Uundaji upya wa masasisho kwa kila mtaalamu kwa kuzidisha upande wa kulia na P_j
    updated_experts = w_tensor.clone()
    for j in range(num_experts):
        g_slice = torch.einsum("a,aoi->oi", u_e[j], core_g)
        delta_j = (u_out @ g_slice @ u_in.T) @ p_stack[j]
        updated_experts[j] += delta_j

    return updated_experts.to(orig_dtype)
```

### Orodha C.2. Uondoaji (Abliteration) Mseto wa Wataalamu na Kipanga-njia cha MoE (RASET + MPOA + SteerMoE)

Moduli hii inatekeleza ukokotoaji linganishi wa alama ya unyeti wa usalama wa wataalamu $S_{l,i}$ (RASET), upunguzaji-ncha linganishi (winsorization) kwenye asilimia 0.995, uorthogonali wa Gram–Schmidt kuhusiana na mwelekeo wa wastani usio na madhara, urekebishaji upya wa kawaida kwa kila mstari wa matriki za `down_proj` kwa wataalamu wa usalama walioteuliwa pekee (MPOA), na uongozaji thabiti wa lojiti za kipanga-njia wakati wa ubashiri (SteerMoE).

Python
```
import torch

@torch.no_grad()
def winsorize_vector(vec: torch.Tensor, percentile: float = 0.995) -> torch.Tensor:
    """Ukataji linganishi wa thamani za kupindukia za uamilishaji (Winsorization)."""
    threshold = torch.quantile(vec.abs().to(torch.float32), percentile).to(vec.dtype)
    return torch.clamp(vec, min=-threshold, max=threshold)

@torch.no_grad()
def extract_projected_refusal_direction(
    harmful_acts: torch.Tensor,
    harmless_acts: torch.Tensor,
    winsor_q: float = 0.995,
) -> torch.Tensor:
    """
    Hutoa vekta ya kizio ya kukataa r_hat, iliyosafishwa kutoka kwa kipengele
    cha wastani usio na madhara (Projected Abliteration).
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
    Uondoaji (abliteration) orthogonal wa matriki ya uandishi huku ikihifadhi kawaida za L2 za mistari (MPOA).
    w_out: (d_model, d_in) — matriki W_O au expert.down_proj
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
    Hutafuta wataalamu wa usalama kwa uzito linganishi wa kipanga-njia (RASET)
    na hutumia MPOA kwenye matriki zao za down_proj pekee.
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
    Uongozaji wa kipanga-njia bila mafunzo wakati wa ubashiri (SteerMoE):
    huondoa wataalamu waliozimwa kutoka kwa Top-K kwa kusogeza lojiti chini ya kiwango cha chini.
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

### Orodha C.3. Usahauji Unaoongozwa wa SimNPO, Uelekezaji Upya Teule wa Uwakilishi (SRMU), na Ulinzi wa Kijiometri wa Kipanga-njia (GRIP)

Moduli hii inatekeleza kitendakazi cha hasara la SimNPO lenye urekebishaji wa urefu wa jibu bila modeli ya marejeleo, uelekezaji upya teule wa uwakilishi wa SRMU wenye ramani ya logaritmi ya umuhimu wa vipengele, na ujenzi wa viprojekta vya nafasi-sifuri kwa kila mtaalamu vya GRIP kwa kipanga-njia cha MoE.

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
    Hasara ya usahauji ya SimNPO bila modeli ya marejeleo yenye urekebishaji kwa urefu wa jibu.
    logits:         (B, T, V) — lojiti za matokeo za modeli kwenye fungu linalosahauliwa D_f
    labels:         (B, T) — tokeni lengwa (-100 kwenye nafasi za kidokezo/kujazia)
    attention_mask: (B, T) — kinyago cha tokeni halali za mfuatano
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
    Uelekezaji upya teule wa uwakilishi (SRMU) kwa vikoa vilivyochanganyika.
    direction_vec: vekta ya kipekee V kutoka {-1, +1}^d.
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
    Hujenga viprojekta vya nafasi-sifuri kwa kila mtaalamu vya GRIP kwa mistari ya kipanga-njia cha MoE
    kutokana na kovariansi ya uwakilishi unaohifadhiwa uliomchagua mtaalamu j kabla ya usahauji.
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
    """Hukadiria mteremko wa kila mstari wa kipanga-njia katika nafasi-sifuri yake halali ya GRIP."""
    projected_grad = torch.empty_like(router_grad)
    for j, proj_j in enumerate(grip_projectors):
        projected_grad[j] = proj_j @ router_grad[j]
    return projected_grad
```

### Orodha C.4. Upunguzaji Nusu-muundo wa 2:4 (Wanda), Usafishaji-weupe wa Cholesky wenye Usasishaji wa Umbo-fungwa (SVD-LLM), na Muunganisho wa Wataalamu (REAM)

Moduli hii inatekeleza uundaji wa kinyago cha nusu-muundo cha 2:4 kwa mpito mmoja kupitia mbinu ya Wanda, ubanaishaji unaolenga ukataji wa tabaka la mstari kupitia mtengano wa Cholesky pamoja na ukokotoaji upya sahihi wa umbo-fungwa wa kipengele cha kushoto $U'$ kutokana na matriki ya Gram iliyotikiswa (SVD-LLM), na upatanishaji wa Kihungaria wa mipangilio ya nyuroni wakati wa muunganisho wenye uzito wa wataalamu wa MoE (REAM).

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
    Upunguzaji wa nusu-muundo wa 2:4 kwa mpito mmoja kupitia mbinu ya Wanda (row, 1).
    weight:            (d_out, d_in), ambapo d_in inagawanyika kwa 4
    calib_activations: (N_tokens, d_in)
    """
    d_out, d_in = weight.shape
    if d_in % 4 != 0:
        raise ValueError("Kipimo cha ingizo d_in lazima kigawanyike kwa 4 kwa kinyago cha 2:4.")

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
    Mtengano wa SVD-LLM unaolenga ukataji wenye usafishaji-weupe wa Cholesky
    na usasishaji wa umbo-fungwa wa kipengele cha kushoto U' katika ubanaishaji mkubwa (>=40%).
    Hurejesha jozi ya matriki za daraja la chini (W_u, W_v), ambapo W @ X ~ W_u @ (W_v @ X).
    """
    orig_dtype = weight.dtype
    w = weight.to(torch.float64)
    gram = gram_xxt.to(torch.float64)
    d_in = gram.shape[0]

    # 1. Mtengano wa Cholesky S @ S.T = X @ X.T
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

    # 2. SVD ya matriki iliyosafishwa-weupe W @ S
    u_mat, sigmas, vt_mat = torch.linalg.svd(w @ s_chol, full_matrices=False)
    u_r = u_mat[:, :retain_rank]
    sig_r = sigmas[:retain_rank]
    v_r = vt_mat[:retain_rank, :].T  # (d_in, r)

    # 3. Usasishaji wa umbo-fungwa U' = W X'X'^T (S^{-1})^T V Sigma (Sigma V^T S^{-1} X'X'^T (S^{-1})^T V Sigma)^{-1}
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
    Upatanishaji wa mipangilio ya nyuroni zilizofichwa za FFN kwa matriki mchanganyiko
    ya gharama C_act + C_wt (REAM) na muunganisho wenye uzito wa umuhimu wa wataalamu wawili.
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
## Kiambatisho D. Muhtasari wa Istilahi na Sayansi katika Lugha Nyingi (Lugha za Umoja wa Mataifa, Kijapani na Kireno)

Mkusu wa kisasa wa tafiti za upasuaji wa uzani wa miundo mikubwa ya lugha (LLM) baada ya mafunzo unakua kwa mtazamo wa vituo vingi: sambamba na machapisho ya lugha ya Kiingereza katika mikutano mikuu ya kimataifa (ICLR, NeurIPS, ICML, ACL, EMNLP, COLM, CVPR), mifumo thabiti ya istilahi na vipaumbele maalum vya kisayansi vimeibuka katika majarida ya kitaifa ya kitaaluma na hifadhi za tasnifu. Jedwali lililo hapa chini linajumuisha istilahi sahihi za kisayansi katika lugha sita rasmi za Umoja wa Mataifa, pamoja na Kijapani na Kireno.

| Dhana / Opereta | Kirusi | English | 中文 (Kichina) | Français (Kifaransa) | Español (Kihispania) | العربية (Kiarabu) | 日本語 (Kijapani) | Português (Kireno) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Uhariri wa maarifa / uzani** | Редактирование знаний / редактирование весов | Knowledge editing / model weight editing | 知识编辑 / 权重修改 | Édition de connaissances / modification des poids | Edición de conocimiento / edición de modelos | تحرير المعرفة / تعديل الأوزان | 知識編集 / モデル編集 | Edição de conhecimento / edição de modelos |
| **Ufutaji wa mwelekeo wa kukataa (abliteration) na ufutiliaji wa dhana** | Абилитерация / стирание направления отказа | Abliteration / directional ablation / concept erasure | 拒答方向消除 / 概念擦除 / 特异性神经元抑制 | Effacement de concept / analyse du flux résiduel | Borrado de conceptos / dirección de rechazo | إزالة المفاهيم / التفسير الميكانيكي | アブリテレーション / 拒否方向 / 概念消去 | Remoção de direção de recusa / apagamento conceitual |
| **Usahaulishaji wa kimashine unaodhibitiwa** | Машинное забывание / машинное отучение | Machine unlearning / controlled forgetting | 机器遗忘 / 大模型遗忘 | Désapprentissage machine / oubli machine | Desaprendizaje automático / derecho al olvido | إلغاء التعلم الآلي / النسيان الآلي | マシン・アンラーニング / 機械忘却 / コンセプト忘却 | Desaprendizado de máquina / direito ao esquecimento |
| **Mchanganyiko wa wataalamu na kipanga-njia** | Смесь экспертов / маршрутизатор (шлюз) | Mixture-of-Experts (MoE) / router (gate) | 混合专家模型 / 路由函数 (共享专家 / 路由专家) | Mélange d'experts / réseau de routage | Mezcla de expertos / enrutador | مزيج الخبراء / شبكة التوجيه | 混合エキスパート / ルーティング関数 | Mistura de especialistas / roteador |
| **Upunguzaji wa matawi (upunguzaji wa uzani)** | Прунинг / прореживание весов | Weight pruning / structured & N:M sparsity | 权重剪枝 / 半结构化稀疏化 | Élagage des poids / parcimonie | Poda de pesos / poda estructurada | تقليم الأوزان / الشبكات المتناثرة | 枝刈り（プルーニング） | Poda de pesos / poda estrutural |
| **Upunguzaji wa daraja la chini na wa tensa** | Низкоранговая / тензорная декомпозиция (SVD, TT) | Low-rank / SVD / Tucker / TT decomposition | 低秩分解 / 奇异值分解 | Approximation de faible rang / fusion de couches | Descomposición de bajo rango / cuantización | ضغط النماذج / التكميم / تفكيك القيم المفردة | 特異値分解 / 低ランク近似 | Decomposição em valores singulares / baixo posto |

Uchambuzi linganishi wa tamaduni za kisayansi za kikanda unaonyesha kiwango cha juu cha kukamilishana kwa michango yao katika nadharia ya jumla ya upasuaji wa nafasi ya uzani. Shule ya lugha ya Kirusi na ya Urusi (MGU, MFTI, Skoltech, IVM RAN, ISP RAN, NIU VSHE, UrFU, Chuo Kikuu cha Innopolis / BRAIn Lab, NPK «Kriptonit»), ikitegemea mbinu za kitamaduni za mtengano wa daraja la chini na wa tensa (ikijumuisha Tensor Train), iliwezesha katika miaka ya 2025–2026 uharakishaji wa mara sita wa uhariri wa miundo ya MoE kwenye manifold ya Tucker (MoTE), ilirasimisha vizuizi vya spektra na unyeti wa uzani-mkuu katika mgandamizo wa tensa wa Frobenius wa LLM, ilipunguza kina cha biti kinachofaa cha uwekaji-kiasi wa MoE hadi biti 2.8 kupitia upimaji wa uzito wa Hessian kwa vizidishi vya kipanga-njia, na pia ilibuni usahaulishaji wa kihapasferi wa makundi ya kibiometriki kupitia kupunguza ukaribu wa kosaini ndani ya kundi na itifaki linganishi za usahaulishaji za SimNPO katika muundo wa KnowEdit. Shule ya Kichina (Chuo Kikuu cha Tsinghua, Chuo Kikuu cha Zhejiang; majarida ya 《计算机研究与发展》, 《电子与信息学报》, 《自动化学报》, 《软件学报》, 《通信学报》) inalenga uboreshaji pamoja wa mfumo na maunzi kwa usanifu mkubwa sana wa MoE (uratibu wa upakuaji wa uzani wa wataalamu, usawazishaji wa uelekezaji na kumbukumbu ya karibu ya CXL), uhariri teule wa daraja la chini wa mipaka ya maarifa (RoseLoRA), taksonomia ya kina ya hatari za faragha na ukiukaji wa vizuizi (jailbreaks), na udhibiti unaoweza kutenduliwa wa ufikiaji wa uwezo wa LLM kwa kuzima niuroni maalum za kazi huku ikizalisha kipengele cha uidhinishaji (Model-Guard).

Shule za Kirumi za Ulaya na za lugha ya Kireno zinaunganishwa na muunganiko wa karibu wa algoriti za mgandamizo na usahaulishaji pamoja na mifumo ya kisheria ya ulinzi wa data (GDPR katika Umoja wa Ulaya na LGPD nchini Brazili) na uendeshaji wa ndani unaotumia nishati kwa ufanisi. Vituo vya lugha ya Kifaransa (Inria, CNRS / LORIA, Sorbonne, Thales, CNIL) vinakuza msingi wa kisheria na kiufundi wa *désapprentissage machine*, uchunguzi wa kimakanika wa mchango halisi wa vichwa vya umakini katika mkondo wa baki ili kugundua mashambulizi ya kuingiza maelekezo (prompt injections), na mgandamizo wa viondoa-msimbo kwa lugha zenye rasilimali chache zenye ubadilishanaji wa misimbo kupitia uunganishaji wa tabaka kwa jozi (*fusion de couches*) na SVD ya vekta za upachikaji. Vikundi vya lugha ya Kihispania (UPC BarcelonaTech, Chuo Kikuu cha Cádiz, CONICET, SEPLN) vinachunguza mipaka ya Pareto ya ukataji wa kimuundo wa MLP chini ya vikwazo vikali vya kumbukumbu, uboreshaji wa kimageuzi wa mkondo wa kikusanyaji wa injini za ukokotoaji wa LLM zilizowekwa kiasi ili kupunguza matumizi ya nishati, na makadirio ya kitofauti ya uvujaji wa usambazaji wa tokeni wakati wa usahaulishaji wa kipengele mahususi. Watafiti wanaozungumza Kireno wa Brazili (USP, PUCRS, UERJ, jumuiya ya SBC), wakizingatia masharti ya *direito ao esquecimento* katika LGPD, walionyesha uteuzi wa juu wa mchanganyiko wa SimNPO na LoRA pamoja na usitishaji wa mapema wa Pareto, na pia walibuni vigezo vya makadirio vya upunguzaji wa kimuundo wa MHA na MLP, vinavyopunguza kiwango cha kaboni na matumizi ya nishati ya LLM kwa 20% huku vikihifadhi ufikiri wa zero-shot.

Vituo vya kisayansi vya lugha ya Kiarabu na vya Kijapani vimebaini mipaka muhimu ya kimuundo na kiisimu ya mbinu ambazo awali zilirekebishwa pekee kwa kutumia mkusu wa Kiingereza. Watafiti wa QCRI (Doha), MBZUAI (Abu Dhabi) na jumuiya ya ArabicNLP walithibitisha kushindwa kwa uhamishaji wa lugha mbalimbali wa marekebisho ya kiparametriki ya ROME na MEMIT kati ya Kiingereza na Kiarabu chenye utajiri wa kimofolojia kutokana na ukinzani wa mwelekeo (anisotropy) wa uwakilishi fiche, walionyesha kutokamilika kwa uhamishaji wa mizunguko ya ulinzi wa kukataa kutoka Kiarabu sanifu kwenda lahaja ya Arabizi iliyoandikwa kwa herufi za Kilatini kwenye kipimo linganishi cha AraSafe, walibuni mifumo inayohifadhi unyumbufu wa kujifunza (plasticity) ili kulinda usahaulishaji dhidi ya mafunzo upya na kuthibitisha algoriti za SparseGPT, Wanda na GPTQ kwenye muundo wa Kiarabu wa ALLaM-7B. Kwa upande wao, vikundi vya Kijapani (Chuo Kikuu cha Tokyo, Chuo Kikuu cha Tohoku, NAIST, Chuo Kikuu cha Teknolojia ya Umeme cha Tokyo; vyama vya JSAI na ANLP) vilifichua asili ya kigirafu-topolojia ya milipuko ya upotoshaji wa pembeni (*Ripple Effect*) wakati wa uhariri wa maarifa karibu na vituo vikuu (hub nodes), viliimarisha vipimo vya kutathmini umahali wa marekebisho (*Tighter Locality*), vilijenga ujumlishaji endelevu wa mchanganyiko wa wataalamu wenye idadi isiyo na kikomo ya hali ($\infty$-MoE), na vilirasimisha madirisha ya tabaka kwa tabaka ya kudhibiti sajili za kipragmatiki za usemi katika mkondo wa baki.
