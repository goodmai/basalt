# Ekstraksi, Reduksi, dan Transfer Lintas-Arsitektur Pakar dalam Model Mixture-of-Experts: Mekanisme Sinkronisasi dan Penyetelan Router

Arsitektur campuran pakar bergate jarang (*Sparsely-Gated Mixture-of-Experts*, SMoE) menskalakan kapasitas transformer bahasa dan multimodal hingga ratusan miliar dan triliunan parameter dengan biaya komputasi per token yang tetap, namun menimbulkan asimetri yang tajam antara memori dan komputasi: pada model berbutir halus (*fine-grained*) dengan 256 pakar per lapisan, subjaringan yang dirutekan menempati hingga 89.6% dari seluruh bobot (32.212 miliar dari 35.952 miliar parameter) dengan hanya mengaktifkan 3.1% parameter pakar per token, sehingga membentuk rasio memori terhadap komputasi sebesar 32:1. Monografi ini menyistematisasi mekanisme matematis, algoritma, dan protokol rekayasa untuk ekstraksi (*extraction*), pemangkasan (*pruning*), penggabungan (*merging*), dan transfer pakar dalam arsitektur homogen maupun heterogen, serta metode sinkronisasi bobot, frekuensi aktivasi, dan kalibrasi router per Desember 2026. Analisis ini bersandar pada publikasi tertinjau sejawat dan pracetak ilmiah dalam enam bahasa resmi PBB: korpus berbahasa Inggris dari konferensi NeurIPS, ICLR, ICML, ACL, dan EMNLP (2022–2026); studi sistemik berbahasa Mandarin di jurnal *计算机研究与发展* (*Journal of Computer Research and Development*), *自动化学报*, *软件学报*, serta laporan teknis keluarga DeepSeek, Qwen, dan GLM; karya ilmiah berbahasa Rusia di *Труды ИСП РАН* dan publikasi arsitektural pengembang model hibrida GigaChat 4; karya berbahasa Prancis dari arsip HAL, CNRS, dan konferensi CORIA-TALN; publikasi berbahasa Spanyol dari komunitas SEPLN/IberLEF dan ekosistem BSC; serta korpus ilmiah berbahasa Arab dan pengembangan dari pusat riset MBZUAI, KAUST, dan SDAIA.

Sintesis atas estimasi teoretis dan data eksperimental sepanjang tahun 2024–2026 mengungkap empat hukum utama rekayasa model pakar. Pertama, pada SMoE berbutir halus, penghapusan pakar satu langkah yang memperhitungkan norma aktivasi dan bobot gerbang (`REAP`, `MAN`, `DO-ACP`, `OptEP`) secara sistematis mengungguli penggabungan bobot naif pada tugas generatif pemrograman dan matematika: penggabungan menghilangkan kemampuan router untuk memodulasi subjaringan secara independen dan menyisipkan galat yang tak tereliminasi secara proporsional terhadap varians kebijakan perutean $\operatorname{Var}[r(x)]$, yang menyebabkan penyempitan sebaran subruang fungsional hingga 100 kali lipat pada lapisan-lapisan akhir. Kedua, saat menghapus atau menonaktifkan pakar, berlaku **aturan skala terlatih** (*Trained Scale Rule*) yang ketat: renormalisasi paksa atas bobot pakar yang bertahan hingga bernilai satu pada model yang dilatih tanpa normalisasi pasca-TopK (`DeepSeek-V2-Lite`, `OLMoE`) merusak keseimbangan amplitudo terhadap aliran residual (*residual stream*) dan memicu lonjakan perpleksitas dari 17.21 menjadi 258 621.64, sedangkan pengabaian renormalisasi pada arsitektur ternormalisasi (`Qwen3`, `Granite`, `Moonlight`) secara artifisial melemahkan kontribusi cabang pakar.

Ketiga, kalibrasi terisolasi hanya terhadap parameter router (`Router-Only FT` atau `Router-Only KD`) setelah kompresi agresif mampu mengoreksi pergeseran bobot pencampuran ($e_{\text{route}}^p$), tetapi dengan subjaringan yang dibekukan hal tersebut tidak menghilangkan distorsi fungsional dari jalur pakar yang hilang ($e_{\text{path}}^p$): dalam perbandingan yang dinormalisasi berdasarkan sumber daya pada 28 tolok ukur, penyetelan hanya pada router memberikan rata-rata pemulihan akurasi sebesar +0.08...+0.13 poin persentase (p.p.) dibandingkan dengan +2.78...+3.49 p.p. pada penyetelan halus bersama seluruh bobot yang bertahan (`Full FT`) atau rekonstruksi lapis demi lapis (`EWU`). Keempat, pada transfer lintas-arsitektur heterogen antara model dengan lebar dan kedalaman berbeda, audit teoretis-informasional atas transferabilitas parameter (Desember 2026) menunjukkan bahwa proyeksi bobot statis tanpa menggunakan aktivasi berpasangan atau keluaran guru sering kali tereduksi menjadi efek regularisasi di sisi model penerima: pada jalur `Qwen → Llama`, rute penuh menghasilkan +12.86 macro-F1 terhadap model dasar, namun penggantian kontrol donor target dengan adaptor valid berperingkat sama dari tugas asing hanya mengubah hasil sebesar +0.19 macro-F1 (interval kepercayaan 95% dari -1.67 hingga +2.05 melintasi nol), sehingga transfer lintas-keluarga yang dapat diverifikasi bertumpu pada penyelarasan aktivasi berpasangan menggunakan metode Procrustes ortogonal (`THESEUS`), korelasi jarak Brownian (`BDC-Merge`), atau transpor optimal (`Transport and Merge`).

## Bab 1. Basis Arsitektural Campuran Pakar Jarang dan Korpus Ilmiah dalam Bahasa-Bahasa PBB

### 1.1. Lanskap Multibahasa Penelitian AI dalam Bahasa Resmi PBB (2022–2026)

Desentralisasi penelitian model fondasi telah membentuk mazhab ilmiah yang saling melengkapi dan terminologi yang mapan di seluruh enam bahasa resmi PBB. Korpus pracetak arXiv berbahasa Inggris dan prosiding konferensi NeurIPS, ICLR, ICML, ACL, serta EMNLP menetapkan perangkat matematis untuk evaluasi signifikansi, pemangkasan kooperatif (`REAP`, `OptEP`, `PRIME`, `DPMA`, `MESA`), konversi `MoE-to-Dense`, dan transpor subruang lintas-arsitektur. Literatur berkala berbahasa Mandarin — khususnya tinjauan fundamental oleh Shi Hongzhi dkk. di *计算机研究与发展* (2025, vol. 62, no. 5, hlm. 1164–1189, «大模型时代的混合专家系统优化综述»), karya Zhang Yunqiu dan Yin Ce di *软件学报* (2025, vol. 36, no. 11, hlm. 5213–5226) tentang optimasi inferensi MoE pada mutasi parameter mendadak, publikasi di *自动化学报* (2026, vol. 52, no. 4 dan no. 8) tentang penggabungan dinamis pakar LoRA dan penyeimbangan perutean, serta kajian industri tentang ko-desain Multi-head Latent Attention (MLA) dengan struktur "1 pakar bersama + 256 pakar yang dirutekan" — berfokus pada segmentasi FFN berbutir halus, manajemen beban tanpa penalti, dan penanggulangan keterbatasan memori melalui interkoneksi CXL serta *offloading* hibrida.

Dalam korpus akademik dan industri berbahasa Rusia, penelitian berkembang ke dua arah: analisis matematis atas campuran pakar klasik dan dalam (publikasi di portal Math-Net.ru, CyberLeninka, dan ISP RAN) serta pembangunan sistem MoE hibrida berskala besar. Dalam *Труды ИСП РАН* (2026, vol. 38, edisi 6, bag. 1, hlm. 123–138), D.R. Poymanov memformalkan modifikasi kuantisasi pasca-pelatihan GPTQ untuk MoE, yang mencakup pembentukan set kalibrasi multidomain berentropi tinggi, pembobotan Hessian dengan koefisien router $G_i(x)$, dan presisi campuran INT2/INT3 berdasarkan metrik sensitivitas pakar, sehingga memungkinkan kompresi `Qwen3-30B-A3B` dan `Mixtral-8x7B` hingga rata-rata 2.8 bit dengan kehilangan kualitas generasi yang minimal. Menurut publikasi teknis pengembang Sber di Habr (2026, dengan partisipasi peneliti AIRI untuk kernel komputasi dan data agen), keluarga terbuka `GigaChat 4` (model berkapasitas 37 miliar dan 708 miliar parameter dengan konteks natif hingga 1 juta token) menggabungkan lapisan rekuren Gated DeltaNet (GDN), atensi laten MLA dengan mekanisme jarang DSA, serta lapisan MoE (192 atau 256 pakar yang dirutekan ditambah 1 pakar bersama pada pemilihan Top-8), sedangkan untuk sinkronisasi lintasan dalam pembelajaran penguatan (RL) diterapkan mekanisme pemutaran ulang rute `R3`.

Korpus berbahasa Prancis (arsip sains terbuka HAL, laboratorium CNRS, Sorbonne Université, INRIA, konferensi CORIA-TALN 2025 dan RÉCITAL/TALN 2026, serta kamus normatif AI OQLF) mengembangkan perutean teoretis-informasional dan campuran pakar generatif: sistem `MOSAIC` (Dubois, Piantanida, Yvon, CORIA-TALN 2025) menurunkan bobot router optimal di atas ansambel model bahasa melalui penyesalan minimaks Kullback–Leibler dan maksimisasi informasi timbal balik bersyarat, sementara arsitektur `GZSL-MoE` (Alboody et al., HAL 2025) menyematkan lapisan pakar jarang (8 pakar, pemilihan Top-2) ke dalam generator dan diskriminator untuk segmentasi *zero-shot* awan titik 3D LiDAR. Penelitian berbahasa Spanyol (konferensi SEPLN dan IberLEF 2020–2026, arsip Dialnet, UNED, UPV, dan model Barcelona Supercomputing Center) berfokus pada MoE multi-enkoder terapan dan multibahasa: dalam kompetisi WomenHelp pada IberLEF/SEPLN 2026, Algarra dan Gimeno (BBVA AI Factory) memperkenalkan arsitektur ringan `MoECORN`, yang menggabungkan 10 transformer pralatih berukuran beragam (termasuk `BSC-LT/ModernBERT`, dengan lebar 384 hingga 1024) melalui lapisan proyeksi, cabang residual global, dan router Softmax spesifik-ambang batas. Di segmen berbahasa Arab dan pusat penelitian Timur Tengah (universitas MBZUAI di UEA, KAUST dan SDAIA/HUMAIN di Arab Saudi, indeks akademik Shamra Academia, serta tinjauan berbahasa Arab Hyper.ai), telah dibangun kerangka kerja modular perakitan MoE dari *checkpoint* sembarang `MixtureKit` (Chamma, El Herraoui, Shang, MBZUAI, ACL 2026, terverifikasi pada alih kode Arab–Latin) dan model berdaulat Arab–Inggris (`Jais 2` 8B/70B, `ALLaM`), serta secara aktif diterjemahkan metode ekstraksi pakar neural lintas bahasa (seperti `NeuronMoE` / `نيورون موي`, Li & Yanaka, yang dipresentasikan pada EACL 2026 di Rabat).

| Konsep / Mekanisme | Rusia (RU) | Inggris (EN) | Mandarin (ZH) | Prancis (FR) | Spanyol (ES) | Arab (AR) |
| --- | --- | --- | --- | --- | --- | --- |
| **Campuran pakar** | Разреженная смесь экспертов | Sparsely-Gated Mixture-of-Experts (SMoE) | 稀疏混合专家模型 | Mélange d'experts parcimonieux | Mezcla de expertos dispersa | خليط الخبراء المتفرق / مزيج الخبراء |
| **Pemangkasan (pruning) pakar** | Прунинг / отсечение экспертов | Expert pruning / dropping | 专家剪枝 | Élagage d'experts | Poda de expertos | تقليم الخبراء |
| **Penggabungan pakar** | Слияние / объединение экспертов | Expert merging / fusion | 专家合并 / 参数融合 | Fusion d'experts | Fusión de expertos | دمج النماذج / الخبراء |
| **Router (gerbang)** | Маршрутизатор / роутер / шлюзовая функция | Router / gating network | 路由网络 / 门控网络 | Routeur / mécanisme de porte | Mecanismo de enrutamiento | آلية التوجيه / الموجّه |
| **Penyeimbangan beban** | Балансировка нагрузки экспертов | Load balancing (AL-LB / ALF-LB) | 路由负载均衡 | Équilibrage de charge | Equilibrio de carga | موازنة الحمل وتوجيه الرموز |
| **Sinkronisasi dan penyelarasan bobot** | Выравнивание и синхронизация весов | Weight alignment / permutation matching | 权重对齐 / 神经元对齐 | Alignement des poids | Alineación de pesos | مواءمة الأوزان والمعلمات |
| **Upcycling / Downcycling** | Модернизация плотной модели в MoE / сжатие в плотную | Sparse upcycling / MoE-to-Dense downcycling | 稠密升级改造 / 稠密化蒸馏 | Conversion dense-vers-MoE | Conversión denso a MoE | تحويل النماذج الكثيفة إلى مزيج خبراء |

   
### 1.2. Formalisasi Lapisan SMoE: Topologi Berbutir Kasar, Berbutir Halus, dan Hibrida

Pada transformer dengan $L$ lapisan, blok umpan-maju padat standar (FFN) pada lapisan $l \in \{1, \dots, L\}$ digantikan oleh kumpulan berisi $N_r$ pakar yang dirutekan $\{E_{l,i}^{(r)}\}_{i=1}^{N_r}$, himpunan opsional berisi $N_s \ge 0$ pakar bersama yang selalu aktif $\{E_{l,m}^{(s)}\}_{m=1}^{N_s}$, dan router $G_l$. Dalam model bahasa modern, setiap pakar merupakan blok SwiGLU bergate dengan dimensi masukan $d$ dan dimensi antara $d_{\text{expert}}$, yang diparameterisasi oleh tiga matriks $W_{\text{gate}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$, $W_{\text{up}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$, dan $W_{\text{down}}^{(i)} \in \mathbb{R}^{d \times d_{\text{expert}}}$:

$E_{l,i}(x) = \left( \operatorname{SiLU}\!\left(x W_{\text{gate}}^{(i)\top}\right) \odot \left(x W_{\text{up}}^{(i)\top}\right) \right) W_{\text{down}}^{(i)\top}, \qquad \operatorname{SiLU}(u) = \frac{u}{1 + e^{-u}}$Berdasarkan representasi tersembunyi token $x_{l,t} \in \mathbb{R}^d$, router linear menghitung vektor logit $z_{l,t} = W_{r,l} x_{l,t} \in \mathbb{R}^{N_r}$, dengan baris-baris matriks $W_{r,l} \in \mathbb{R}^{N_r \times d}$ berperan sebagai sentroid pakar. Semantik transformasi logit $z_{l,t}$ menjadi himpunan indeks aktif $\mathcal{K}_{l,t}$ ($|\mathcal{K}_{l,t}| = k$) dan bobot pencampuran $g_{l,t,i}$ membentuk tiga keluarga arsitektural, yang perbedaannya secara langsung menentukan kebenaran operasi penghapusan, transfer, dan perutean ulang.

Keluarga pertama menerapkan skema **TopK-lalu-Softmax** (`Mixtral-8x7B` dan konfigurasi *upcycling* klasik): pertama dipilih $\mathcal{K}_{l,t} = \operatorname{TopK}(z_{l,t}, k)$, setelah itu Softmax dihitung hanya pada $k$ logit terpilih, $g_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j \in \mathcal{K}_{l,t}} \exp(z_{l,t,j})}$. Jumlah bobot aktif di sini selalu bernilai 1, yang menjamin kesesuaian fungsional dengan donor padat pada langkah nol *upcycling* ketika $k > 1$, tetapi mengabaikan massa absolut dari logit yang dibuang. Keluarga kedua menggunakan urutan **Softmax-lalu-TopK**, dengan menghitung distribusi di seluruh bank $p_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j=1}^{N_r} \exp(z_{l,t,j})}$ sebelum seleksi $\mathcal{K}_{l,t} = \operatorname{TopK}(p_{l,t}, k)$, dan terbagi menjadi dua subtipe: *model tak ternormalisasi* (`Raw`, misalnya `OLMoE-1B-7B` dan `DeepSeek-V2-Lite`), di mana $g_{l,t,i} = p_{l,t,i}$ dan total bobot cabang pakar strictly kurang dari satu ($m_{\mathcal{K}} = \sum_{i \in \mathcal{K}_{l,t}} p_{l,t,i} < 1$), serta *model terrenormalisasi* (`Renorm`, misalnya `Qwen3-30B-A3B`, `Qwen3-235B-A22B`, `IBM Granite`), di mana bobot dibagi dengan jumlah kumpulan aktif $g_{l,t,i} = \frac{p_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} p_{l,t,j}}$, sehingga memulihkan $m_{\mathcal{K}} = 1$. Keluarga ketiga — **perutean sigmoid independen dengan bias seleksi** (`DeepSeek-V3`, `Moonlight`, `GLM-5`, `MiniMax-M2`) — menilai afinitas setiap pakar melalui $s_{l,t,i} = \sigma(z_{l,t,i}) \in (0, 1)$, sehingga menghilangkan persaingan timbal balik pada penyebut Softmax. Pemilihan Top-$k$ dilakukan berdasarkan skor terbias $s_{l,t,j} + b_{l,j}$ (sering kali disertai penyaringan grup pendahuluan `n_group` → `topk_group`), sedangkan bobot gerbang akhir dibentuk dari skor asli tak terbias $s_{l,t,i}$ dengan normalisasi dan perkalian terhadap konstanta skala $c$ (`routed_scaling_factor`, bernilai 2.446 pada `Moonlight`):

$\mathcal{K}_{l,t} = \operatorname{TopK}\!\left(\{s_{l,t,j} + b_{l,j}\}_{j=1}^{N_r},\; k\right), \qquad g_{l,t,i} = c \cdot \frac{s_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} s_{l,t,j} + \varepsilon}, \quad i \in \mathcal{K}_{l,t}$Keluaran lapisan MoE hibrida dengan koneksi residual menjumlahkan vektor masukan, kontribusi pakar bersama yang selalu aktif (yang mengakumulasi pengetahuan lintas-domain dasar), dan respons berbobot dari subjaringan yang dirutekan terpilih:

$h'_{l,t} = x_{l,t} + \sum_{m=1}^{N_s} E_{l,m}^{(s)}(x_{l,t}) + \sum_{i \in \mathcal{K}_{l,t}} g_{l,t,i} \, E_{l,i}^{(r)}(x_{l,t})$Pergeseran industri pada tahun 2024–2026 dari arsitektur berbutir kasar (`Mixtral-8x7B`, 8 pakar selebar penuh FFN) menuju topologi berbutir halus (`Qwen3`, `DeepSeek-V3`, `Qwen3.8-Flash-Next`, `GigaChat 4` dengan 128–512 pakar sempit per lapisan) mengubah secara radikal baik kapasitas kombinatorial kombinasi pakar maupun struktur redundansinya.

| Model / Keluarga | Total / Parameter Aktif | Lapisan ($L$) dan tipe atensi | $d_{\text{model}}$ / $d_{\text{expert}}$ | Kumpulan pakar ($N_r + N_s$) dan $k$ | Semantik gerbang dan skala |
| --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B-v0.1 / Instruct** | 47B / ~13B | 32 lapisan (GQA) | 4096 / 14336 | 8 + 0, Top-2 | TopK-then-Softmax (ternorm., $\lambda_{\text{aux}} \approx 0.001$) |
| **DeepSeek-V2-Lite** | 16B / ~2.4B | 26 lapisan MoE (MLA) | 2048 / 1408 | 64 + 2, Top-6 | Softmax tanpa renormalisasi pasca-TopK (`Raw`) |
| **GPT-OSS-20B** | 20B / ~3.6B | 24 lapisan (768 pakar total) | 2880 / 2880 | 32 + 0, Top-4 | Softmax (mode overdispersi, $\lambda_{\text{aux}} = 0.9$) |
| **Qwen3-30B-A3B** | 30B / 3.0B (6.25% pakar) | 48 lapisan (GQA) | 2048 / 768 | 128 + 0, Top-8 | Softmax dengan renormalisasi pasca-TopK (`Renorm`) |
| **GigaChat 4 37B** (laporan Sber) | 37B / ~3.8B | 32 lapisan (24 GDN / 8 MLA+DSA) | 2560 / berbutir halus | 192 + 1, Top-8 | Perutean hibrida + `R3` RL-replay |
| **Qwen3.8-Flash-Next** | ~80B+ (87.25 GiB dalam 4-bit) | 48 lapisan (36 rekuren / 12 penuh) | 2560 / 640 | 512 + 1, Top-10 | Router ternormalisasi berbutir halus |
| **Qwen3.5-122B-A10B** | 122B / 10B | 48 lapisan | berbutir halus | 256 + bersama, Top-8 | Softmax ternormalisasi |
| **Qwen3-235B-A22B** | 235B / 22B | Tumpukan GQA dalam | berbutir halus | 128 + 0, Top-8 | Softmax dengan renormalisasi pasca-TopK |
| **DeepSeek-V3** | 671B (685B dengan MTP) / 37B | 61 lapisan (MLA + MTP) | 7168 / 2048 | 256 + 1, Top-8 | Sigmoid + ALF-LB bias $b_i$ + TopK berkelompok |
| **GigaChat 4 708B** (laporan Sber) | 708B / ~41B | 64 lapisan (48 GDN / 16 MLA+DSA) | 7168 / berbutir halus | 256 + 1, Top-8 | GatedNorm, ProRes, logit softcap, `R3` replay |

   Dekomposisi nilai singular spektral atas matriks keluaran rata-rata pakar $W^{(l)} = [\mu_1^{(l)}, \dots, \mu_N^{(l)}]^\top \in \mathbb{R}^{N \times d}$ pada model berbutir halus (`DeepSeek-V2-Lite` dengan N = 64 dan `Qwen3-30B-A3B` dengan N = 128) menunjukkan redundansi linear yang tinggi di dalam setiap lapisan: peringkat stabil maksimum $r_{\text{stable}} = \|W^{(l)}\|_F^2 / \|W^{(l)}\|_2^2$ di seluruh lapisan hanya berkisar **9.3–16.4**, dan jumlah maksimum mode distribusi efektif tidak melebihi **21.2–27.2** (redundansi diperkirakan sebesar 63–65%). Pada saat yang sama, dalam model dengan perutean seimbang tanpa pakar mati, teramati segregasi lintas-domain yang ketat: pada arsitektur 256-pakar, irisan top-64 pakar untuk teks umum (`WikiText`) dan kode pemrograman bernilai **0.164** — jauh di bawah garis dasar acak **0.250**, gabungan himpunan top-128 mereka sudah mencakup 198 dari 256 pakar, sementara indeks spesialisasi meningkat seiring kedalaman dari 0.135 nat pada lapisan 0 menjadi 0.338 nat pada lapisan 39. Akibatnya, model yang dipangkas untuk satu domain sempit kehilangan kemampuan transfer ke domain lain, sehingga pemeliharaan multitugas memerlukan algoritma seleksi yang memperhitungkan geometri subruang dan distribusi domain.
## Bab 2. Pemilihan dan Penghapusan Pakar: dari Metrik Orde Pertama hingga Optimasi Kooperatif dan Kontinu

### 2.1. Dilema Teoretis Reduksi: Pelestarian Manifold pada Pemangkasan versus Kolaps pada Penggabungan

Pengurangan pasca-pelatihan pada kolam pakar suatu lapisan dari $N$ menjadi anggaran target $K_{\text{ret}} = \lfloor r N \rfloor$ bertumpu pada tiga operasi elementer terhadap parameter dan slot perutean: **penghapusan (pemangkasan)** pakar dengan menutupi (*masking*) slotnya di router, **penggabungan (*merging*)** parameter beberapa pakar menjadi satu modul tunggal, serta **penggantian atau penyerapan slot (*slot replacement / absorption*)**, di mana matriks bobot dihapus namun slot perutean dialihkan ke pakar yang bertahan atau aproksimator yang ringkas.

Dalam penelitian awal mengenai kompresi MoE, terdapat hipotesis dominan bahwa penggabungan pakar (`MC-SMoE`, `HC-SMoE`, `EEP`) lebih unggul daripada pemangkasan karena mempertahankan representasi rata-rata dari subjaringan yang kurang signifikan dan menunjukkan keunggulan dalam perpleksitas serta pada uji pilihan ganda (MCQA). Perbandingan analitis atas galat rekonstruksi kuadrat rata-rata $E = \|h(x) - \hat{h}(x)\|_2^2$ yang dilakukan oleh Lasby dkk. (`REAP`, 2025/2026) mengungkap penyebab perilaku sebaliknya pada tugas generatif dan SMoE berbutir halus.

Pada reduksi elementer pasangan pakar $(f_i, f_j)$ menjadi satu modul dalam lapisan ternormalisasi ($\sum_{k \in T(x)} g_k(x) = 1$), penghapusan pakar $j$ menghasilkan keluaran ternormalisasi ulang $\bar{h}(x) = \sum_{k \neq j} \frac{g_k(x)}{1 - g_j(x)} f_k(x)$, sedangkan penggabungan satu langkah mengganti pasangan tersebut dengan fungsi $\tilde{f}(x)$ dan menjumlahkan gerbang keduanya: $\tilde{h}(x) = (g_i(x) + g_j(x))\tilde{f}(x) + \sum_{k \neq i,j} g_k(x) f_k(x)$. Jika didefinisikan koefisien pencampuran lokal yang bergantung pada masukan $r(x) := \frac{g_i(x)}{g_i(x) + g_j(x)} \in [0, 1]$ pada himpunan token dengan $g_i(x) + g_j(x) > 0$, kontribusi awal pasangan tersebut dapat ditulis dalam bentuk:

$g_i(x) f_i(x) + g_j(x) f_j(x) = \big(g_i(x) + g_j(x)\big) \Big[ r(x) f_i(x) + \big(1 - r(x)\big) f_j(x) \Big]$ Karena pakar gabungan $\tilde{f}(x)$ tidak bergantung pada rasio dinamis $r(x)$, pengikatan dua gerbang menjadi jumlah $g_i(x) + g_j(x)$ merampas derajat kebebasan router dan menimbulkan **galat tak tereduksi yang sebanding dengan varians kebijakan perutean** $\operatorname{Var}[r(x)]$ pada dukungan aktivasi bersama kedua pakar tersebut. Dalam arsitektur berbutir halus, router secara aktif memvariasikan $r(x)$ dari satu token ke token lainnya pada nilai individual $g_j(x)$ yang kecil: hilangnya kendali halus ini menyebabkan kolaps fungsional subruang (kompresi sebaran komponen utama PCA hingga 100 kali lipat di lapisan akhir) dan mendistorsi topologi manifold dengan memperkenalkan fungsionalitas hibrida yang sebelumnya tidak ada dalam model asli. Sebaliknya, galat pemangkasan hanya muncul ketika $j \in T(x)$, sebanding dengan $g_j(x)$, dan tidak bergantung pada $\operatorname{Var}[r(x)]$: pada `Qwen3-Coder-480B` dan `Kimi-K2`, penghapusan 50% pakar berdasarkan kriteria `REAP` menghasilkan kompresi yang hampir tanpa kehilangan kualitas ($\Delta\text{acc} \le 2\%$) pada pembuatan kode dan tidak memerlukan kuantisasi ulang format blok dengan faktor skala bersama (`NVFP4`, `IQ4_XS`, `IQ2_XXS`).

### 2.2. Parametrisasi Terpadu Kriteria Orde Pertama dan Diagnostik Multidimensi MC-Suite

Metode pemangkasan orde pertama melewatkan himpunan kalibrasi $\mathcal{D}$ yang terdiri dari $M$ token melalui model, memberikan skor kepentingan skalar $S_j$ kepada setiap pakar $j \in \{1, \dots, N\}$ secara independen dari pakar lainnya, serta menghapus fraksi tetap dari subjaringan dengan nilai $S_j$ terendah. Liu dkk. (pracetak `arXiv:2606.15716`, Oktober 2026) menyatukan berbagai heuristik orde pertama yang terpisah-pisah menjadi satu keluarga parametrik tunggal, yang dikendalikan oleh eksponen perataan frekuensi $b \in \{0, 1\}$, eksponen bobot gerbang $\alpha \in \{0, 1, 2\}$, dan eksponen norma aktivasi keluaran $\beta \in \{0, 1, 2\}$:

$S_j(b, \alpha, \beta) := \frac{1}{N_j^b} \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}^{\alpha} \, \|f_{j,t}\|_2^{\beta}, \qquad N_j = \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t]$ Di sini, $N_j$ adalah jumlah token kalibrasi yang mengaktifkan pakar $j$, sedangkan $\|f_{j,t}\|_2 = \|E_j(x_t)\|_2$ adalah norma Euklides dari vektor keluarannya. Pemilihan spesifik parameter $(b, \alpha, \beta)$ menentukan keseimbangan antara frekuensi pemanggilan dan kontribusi energi subjaringan.

| Kriteria Seleksi | Pasangan Tiga $(b, \alpha, \beta)$ | Rumus Analitis Skor $S_j$ | Sifat, Bias, dan Area Penerapan Optimal |
| --- | --- | --- | --- |
| **Frequency (EUF)** | (0, 0, 0) | $N_j = \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t]$ | Frekuensi aktivasi murni; mengabaikan amplitudo keluaran; memangkas spesialis domain langka (tumpang tindih antarkorpus @50% = 0.58). |
| **SEER-MoE** | (0, 1, 0) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}$ | Massa gerbang total; mengungguli frekuensi sederhana dalam pemeringkatan global, tetapi tidak memperhitungkan norma matriks pakar. |
| **EAN** | (0, 0, 1) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Norma aktivasi total; memperhitungkan energi keluaran, tetapi tetap memiliki bias terhadap token kalibrasi yang sering muncul. |
| **REAP (jumlah / bersyarat)** | (0, 1, 1) atau (1, 1, 1) | $\frac{1}{N_j^b} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t} |f_{j,t}|_2$ | Meminimalkan batas atas galat rekonstruksi; rata-rata bersyarat ($b = 1$, Lasby dkk.) mengurangi bias frekuensi terhadap spesialis langka dan sangat efektif pada tugas generatif. |
| **EASY-EP** | Berbobot token | $\sum_{t=1}^M w_{\text{tok}}(x_t) \mathbf{1}[j \in \mathcal{K}_t] g_{j,t} |f_{j,t}|_2$ | Membobot token berdasarkan kemiripan representasi masukan dan keluaran lapisan pada demonstrasi domain. |
| **MAN** | (1, 0, 1) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Norma aktivasi rata-rata tanpa bobot gerbang; ketahanan tinggi terhadap pergantian set data kalibrasi (tumpang tindih @50% = **0.78**). |
| **MSAN** | (1, 0, 2) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2^2$ | Kuadrat norma aktivasi rata-rata; berbagi dua peringkat teratas dengan `MAN` dalam mode agnostik-tugas (rata-rata +4.0 p.p. dan hingga +8.8 p.p. di atas heuristik dasar pada 16 tolok ukur). |

Pengujian eksperimental pada empat model (`OLMoE-1B-7B`, `DeepSeek-V2-Lite`, `ERNIE-4.5-21B-A3B`, `Qwen3-30B-A3B`) dan tiga himpunan kalibrasi yang beragam (`C4`, `EvolCodeAlpaca-v1`, `Tulu-3-SFT-PersonasMath`) mengungkapkan prinsip pemilihan metrik yang jelas. Untuk **kompresi universal (agnostik-tugas)**, kriteria aktivasi `MAN` dan `MSAN` yang dirata-ratakan terhadap token aktif ($b = 1$) dan bebas dari bobot gerbang ($\alpha = 0$) lebih diutamakan, karena frekuensi $N_j$ dan bobot $g_{j,t}$ sangat bergantung pada topik kalibrasi, sedangkan amplitudo respons bersyarat $\|f_{j,t}\|_2$ stabil lintas domain (proporsi kesesuaian pakar yang dipangkas di antara korpus kalibrasi yang berbeda meningkat dari 0.39–0.48 menjadi 0.66 pada pemangkasan 25% dan dari 0.58–0.65 menjadi 0.78 pada pemangkasan 50%). Sebaliknya, untuk **ekstraksi submodel terarah (spesifik-tugas)** bagi domain tertentu atau pasangan bahasa terjemahan mesin, mempertahankan informasi frekuensi ($b = 0$) dan gerbang ($\alpha > 0$) secara terarah menghapus cabang-cabang yang tidak dibutuhkan. Selain itu, studi mengenai desain sampel kalibrasi (`arXiv:2610.15578`) menunjukkan bahwa untuk pemangkasan lintas domain umum, **64 contoh** dari korpus luas seperti `C4` sudah mencukupi (peningkatan volume dari 32 menjadi 1024 contoh memberikan efek minimal, dan kalibrasi hanya dalam bahasa Inggris berhasil ditransfer ke tujuh bahasa yang berbeda secara tipologis, termasuk bahasa Rusia, Arab, Mandarin, dan Prancis).

Diagnostik lanjutan atas peran masing-masing subjaringan disistematisasi dalam paket `MC-Suite` (Jaiswal dkk., `arXiv:2504.05586`), yang menggabungkan 16 kriteria untuk menemukan "pakar kritis" (*fantastic experts*, yang penghapusan tunggalnya menyebabkan lonjakan tajam perpleksitas pada `Mixtral-8x7B`). Empat kriteria berbasis bobot tidak memerlukan data dan menganalisis kemiripan kosinus matriks yang dihaluskan (`EWS`), norma $L_2$ kolom router (`RWN`), peringkat spektral stabil (`WSR`), dan norma bobot pakar (`EWN`); empat kriteria perilaku melacak frekuensi pemanggilan (`EUF`), matriks ko-aktivasi berpasangan antar-pakar (`ECP`), cakupan kosakata $|V|$ (`EVTC`), dan irisan himpunan token masukan (`ETS`); empat kriteria aktivasi mengukur kemiripan representasi antara (`EAS`), entropi diferensial $\sum_j \log \sigma(A_{E_p}^j)$ (`EAE`), jumlah pencilan $3\sigma$ (`EAO`, yang menandai "pakar super" dengan aktivasi ekstrem), dan norma `EAN`; terakhir, empat kriteria gradien mengevaluasi kemiripan (`EGS`), entropi (`EGE`), pencilan (`EGO`), dan norma (`EGN`) gradien bobot. Metrik aktivasi dan gradien secara konsisten mengidentifikasi subjaringan yang lebih ringkas dan akurat (menghasilkan percepatan ≥1.27× dengan konsumsi memori ≤0.55× pada kejarangan ≥50%), sedangkan pada MoE multimodal (`MAEP`, NeurIPS 2026) skor kepentingan harus didekomposisi menurut modalitas, karena korelasi Spearman antara peringkat pakar pada token teks dan visual mendekati nol (dari -0.11 hingga 0.05).

### 2.3. Mekanisme Rekonstruksi, Subruang, dan Kooperatif Generasi Kedua

Keterbatasan umum dari metrik orde pertama terletak pada evaluasi setiap pakar secara independen: sekumpulan pakar yang kuat secara individual sering kali ternyata redundan secara fungsional, sedangkan pakar dengan skor sedang dapat memberikan koreksi ortogonal yang tidak mampu direproduksi oleh modul lain yang bertahan. Untuk memperhitungkan interaksi kolektif, telah dikembangkan metode rekonstruksi lapisan langsung, peliputan geometris subruang, dan teori permainan kooperatif.

Algoritma rekonstruksi perintis `NAEE` (Lu dkk., ACL 2024) merumuskan pemilihan subhimpunan $C$ yang terdiri dari $r$ pakar melalui minimisasi langsung norma Frobenius dari galat keluaran lapisan $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ dengan pencarian menyeluruh $\binom{n}{r}$, yang dilengkapi dengan pelompatan dinamis pakar kedua saat inferensi ketika rasio bobot $w_{e_1} / w_{e_0} < \beta$ (dengan $\beta$ adalah median per lapisan pada kalibrasi). Pada model berbutir kasar `Mixtral-8x7B` dengan mempertahankan r = 4 dari 8 pakar, `NAEE` menurunkan konsumsi memori hingga 46 879 MB, mengungguli penjarangan terstruktur 2:4 `Wanda` (skor 59.57 berbanding 57.51), dan mempercepat inferensi sebesar 1.27 kali (1.33× bersama pelompatan dinamis pada `Mixtral-8x7B-Instruct`). Namun, pada kolam berbutir halus (E = 60–128), pencarian menyeluruh mustahil dilakukan secara kombinatorial. Hambatan ini diatasi oleh pencarian genetik berlapis-lapis dalam jendela $T$ lapisan (`KT-Receptive Field`), optimasi gradien cepat tanpa koefisien penalti pelanggaran anggaran `RCO` (yang melampaui pencarian evolusioner 5.8 jam `EvoESAP` hanya dalam 10 menit pada `OLMoE-1B-7B` dengan keunggulan +2.7 p.p. dalam 300 langkah), serta metode **relaksasi kontinu `OptEP`** (Zhu, Mazumder dkk., pracetak `arXiv:2610.27123`, Oktober 2026).

Dalam `OptEP`, indikator biner retensi pakar $z_e \in \{0, 1\}$ ($\sum_{e \in \mathcal{E}} z_e = s$) direlaksasikan menjadi variabel kontinu yang dapat didiferensiasikan di dalam surogat mulus keluaran lapisan dengan normalisasi ulang bobot aktif $\pi_e(x; \mathbf{z}) = \frac{z_e a_e(x)}{\sum_{j \in T_K(a(x) \odot \mathbf{z})} z_j a_j(x)}$, sementara pakar bersama (misalnya pada `GLM-4.5-Air`) dipertahankan tanpa diubah, dan versi berbobot token `OptEP (w)` meningkatkan bobot token yang melewati pakar yang jarang diaktifkan. Setelah diskretisasi masker $\mathbf{z}$ terhadap anggaran tetap $s$, dilakukan tahap berurutan per lapisan berupa **pembaruan rekonstruktif bobot pakar yang bertahan (`EWU`, Expert Weight Updates)** dengan router yang dibekukan dan regularisasi $L_2$ terhadap matriks pra-latih $\theta_e$:

$\min_{\mathbf{\Theta}'} \; \frac{1}{2M} \sum_{m=1}^{M} \frac{1}{T_m} \sum_{n=1}^{T_m} \left\| y\!\left(x_n^{(m)}\right) - \hat{y}^{(K)}\!\left(x_n^{(m)};\, \mathbf{z}, \mathbf{\Theta}'\right) \right\|_2^{\alpha} + \lambda \sum_{e:\, z_e = 1} \|\theta'_e - \theta_e\|_F^2$ Kombinasi `OptEP + EWU` menaikkan ambang batas kompresi yang dapat diterima secara radikal: `Qwen3-235B-A22B` mempertahankan **97%** kualitas aslinya pada tolok ukur matematika setelah penghapusan 75% pakar, sedangkan pada `Qwen3-30B-A3B` ketika hanya menyisakan 32 pakar dari 128, akurasi pada `MATH-500` mencapai **90.20%** dibandingkan **76.07%** pada `REAP`, **31.73%** pada `EASY-EP`, **1.40%** pada seleksi berbasis frekuensi, dan **1.33%** pada penggabungan `M-SMoE`. Dalam kasus ketika tahap penyetelan halus terawasi (SFT) tersedia *sebelum* kompresi, kerangka kerja `LORE` (`arXiv:2612.15200`, Desember 2026) secara terarah mengadaptasi model agar bertumpu pada jumlah pakar yang lebih sedikit sejak selama SFT, sehingga subjaringan yang akan dipangkas dapat tergantikan secara fungsional terlebih dahulu.

Ketika bobot pakar yang bertahan harus dibiarkan tetap tidak berubah secara ketat (misalnya untuk pelestarian tingkat byte bagi tensor yang sudah dikuantisasi), seleksi kooperatif dibangun berdasarkan pelestarian geometri lapisan atau atribusi teori permainan. Metode `PEEP` dan `DCEP` (`arXiv:2610.41236`, Oktober 2026) secara serakah meminimalkan deviasi struktural dari kolam penuh: `PEEP` memaksimalkan energi proyeksi berbobot $\Delta_{\text{PEEP}}(j) = q_j^\top C^{(l)} q_j$ dari residu ortogonal satuan $q_j \propto (I - Q Q^\top)\mu_j^{(l)}$ pada matriks Gram $C^{(l)} = (W^{(l)})^\top \operatorname{diag}(w^{(l)}) W^{(l)}$, sedangkan `DCEP` mengaproksimasi keluaran pakar dengan Gaussian diagonal $\mathcal{N}(\mu_i^{(l)}, \operatorname{diag}(\sigma_i^{(l)})^2)$ dan memilih medoid dalam metrik kuadrat jarak 2-Wasserstein $d_{i,j}^{(l)} = \|\mu_i^{(l)} - \mu_j^{(l)}\|_2^2 + \|\sigma_i^{(l)} - \sigma_j^{(l)}\|_2^2$, mengungguli metode orde pertama saat mempertahankan 75% dan 50% pakar pada `DeepSeek-V2-Lite` dan `Qwen3-30B-A3B`. Kriteria D-optimal yang serumpun, `DO-ACP` (Kim dkk., NeurIPS 2026 Oral), memaksimalkan logaritma determinan dari matriks Gram pakar yang dibobot berdasarkan kepentingan, memiliki jaminan submodular untuk pemilihan serakah serta mencegah terpilihnya spesialis yang saling menduplikasi. Pada gilirannya, kerangka kerja `SHAPE` (`arXiv:2606.09886`, Juni 2026) memodelkan setiap himpunan Top-$k$ yang aktif $A_j \subset \mathcal{N}_l$ pada jejak kalibrasi sebagai koalisi pemain dan mengestimasi vektor Shapley $\phi_i^{t,l}$ karena jumlah koalisi yang benar-benar teramati adalah $J \ll \binom{N}{k}$. Setelah membuang skor negatif yang bersifat derau $\phi_i^{t,l} \leftarrow \max(\phi_i^{t,l}, 0)$, `SHAPE` menggunakan metode biseksi untuk menemukan ambang batas cakupan kualitas global $\alpha \in (0, 1]$ sehingga pada setiap lapisan, subhimpunan minimal mempertahankan fraksi $\alpha$ dari total massa Shapley ($\sum_{i \in S_{t,l}^*} \phi_i^{t,l} \ge \alpha T_{t,l}$), yang memungkinkan penghapusan hingga 40% pakar tanpa penyetelan halus ulang dengan penurunan yang dapat diabaikan pada tugas penalaran.

### 2.4. Perutean Overdispersi, Anggaran per Lapisan, dan Operator Penggantian Hibrida

Perilaku algoritma pemangkasan berubah secara kualitatif pada **model overdispersi** (`gpt-oss-20B`, yang dilatih dengan koefisien penyeimbangan tinggi $\lambda_{\text{aux}} = 0.9$), di mana entropi global distribusi token melampaui 82% di semua lapisan, berbeda dengan `Mixtral-8x7B` ($\lambda_{\text{aux}} \approx 0.001$), di mana entropi menurun dari ~80% di lapisan awal menjadi 64–68% seiring meningkatnya spesialisasi terhadap kedalaman. Nafade (`MESA`, pracetak `arXiv:2609.04453`, September 2026) menunjukkan bahwa dalam rezim overdispersi, evaluasi standar berdasarkan perpleksitas tidaklah informatif: penghapusan acak 25% pakar pada `gpt-oss-20B` justru menghasilkan perpleksitas `WikiText-2` *terendah* (40.95 — lebih rendah daripada model utuh karena penajaman distribusi dalam mekanisme TopK-lalu-Softmax), tetapi meruntuhkan akurasi matematika olimpiade `AIME'25` dari 76.67% menjadi 33.33%. Pada saat yang sama, perataan global atas kepentingan pada kalibrasi campuran meredam mikrosinyal domain yang lemah dan menimbulkan ketimpangan tajam: `REAP` mempertahankan `AIME'25` (73.33%), tetapi kehilangan ~18 p.p. pada tolok ukur sains `GPQA` (47.72% berbanding 64.47% baseline), sedangkan pelestarian merata massa router `RM-Uniform` mempertahankan `MMLU` (80.31%), tetapi menjatuhkan `AIME'25` hingga 46.67%. Algoritma minimaks `MESA` mengatasi cacat ini tanpa penyetelan halus ulang, dengan membuat profil massa perutean berdasarkan masing-masing domain dan secara iteratif menaikkan—dengan ukuran langkah yang meluruh—skor pakar dari domain yang mengalami kehilangan massa perutean relatif terbesar, sehingga mengungguli `REAP` pada 7 dari 11 tolok ukur dan meningkatkan hasil `GSM8K` hingga **92.87%** (+4.01 p.p. lebih tinggi daripada model utuh).

Cadangan akurasi yang signifikan diperoleh dengan meninggalkan penghapusan seragam atas jumlah pakar yang sama di setiap lapisan dan beralih ke **anggaran adaptif per lapisan** (`DiEP`, `C-Prune`, `SPARE`, `NeuronMoE`, `DPMA`). Metode `SPARE` (`arXiv:2610.29662`, Oktober 2026) mengukur entropi rata-rata per token dari distribusi Top-$K$ aktif suatu lapisan $\bar{H}_l = \mathbb{E}_x[-\sum_{j \in T_l(x)} g_{l,j}(x) \log g_{l,j}(x)]$ dan faktor peluruhan perturbasi melintasi blok-blok berikutnya $\varphi_{\text{stab}}^{(l)} = \exp(-\beta \sum_{k=l+1}^{L-1}(1 - c_k))$ (dengan $c_k$ adalah kemiripan kosinus rata-rata antara masukan dan keluaran lapisan $k$, $\beta = 0.6$): lapisan berentropi tinggi mendistribusikan bobot secara merata di antara pakar aktif dan lebih tahan terhadap penghapusan subjaringan dibandingkan lapisan berentropi rendah dengan spesialisasi tajam. Penetapan kuota penghapusan per lapisan secara proporsional terhadap $W_l = R_l^{2.0} \varphi_{\text{stab}}^{(l)}$ melalui biseksi pada pemangkasan 50% meningkatkan akurasi rata-rata di 8 tugas pada `Qwen3-30B-A3B` dari 57.2% menjadi **63.8%** (+6.6 p.p.), dan pada `DeepSeek-R1` menaikkan skor rata-rata matematika, kode, dan sains dari 80.1 menjadi **82.8** dengan tingkat dasar 83.4. Dalam tugas ekspansi multibahasa, metode `NeuronMoE` (Li dan Yanaka, EACL 2026) mengevaluasi jumlah neuron spesifik-bahasa dengan presisi aktivasi rata-rata $AP(n, l) > 0.5$ dan mengungkap distribusi berbentuk U terhadap kedalaman (342 neuron unik pada lapisan masukan $L_0$, 111–238 pada lapisan keluaran $L_{21}\text{–}L_{27}$, serta hanya masing-masing 7 neuron pada lapisan tengah $L_7$ dan $L_{10}$), yang memungkinkan pengurangan jumlah pakar yang dialokasikan pada `Llama-3.2-3B` dan `Qwen-1.5-1.8B` sebesar **41.7–50.0%** dengan selisih pada `MMLU` hanya 0.1–0.4% (disertai penurunan moderat sebesar 2.0–2.5% pada `ARC-Challenge` akibat kompresi lapisan tengah).

Pada akhir tahun 2026, pemangkasan, penggabungan, dan penggantian slot perutean yang dihapus dipadukan ke dalam formulasi optimasi tunggal dan format penyajian (*serving*) (pada Oktober 2026, skema *checkpoint* bawaan untuk pemangkasan REAP dan "pakar pemula" pengganti ditambahkan ke perangkat kompresi `vLLM`). Kerangka kerja `PRIME` (`arXiv:2610.13982`) mereduksi pemilihan peran seluruh pakar dalam suatu lapisan menjadi masalah pemrograman linear bilangan bulat (ILP) global $\min \sum_{i,j=1}^N f_i D_{ij} x_{ij} + \lambda \sum_{i=1}^N f_i y_i$ dengan kendala kelengkapan penugasan $\sum_{j=1}^N x_{ij} + y_i = 1$, kelayakan sentroid $x_{ij} \le z_j \le 1 - y_j$, $x_{jj} = z_j$, dan anggaran $\sum_{j=1}^N z_j = K$, sekaligus mempertahankan pakar berfrekuensi tinggi sebagai sentroid, menggabungkan tetangga yang dekat secara fungsional, dan memangkas pencilan yang terisolasi. Metode diferensiabel `DPMA` (`arXiv:2611.27759`) melatih koefisien keberadaan $\rho_i \in [0, 1]$, penyerapan gerbang $\alpha_e \in [0, 1]$, dan penggabungan parameter $\beta_e \in \mathbb{R}$ menggunakan 32 contoh `C4`, menggantikan pasangan pakar yang bertahan dan yang dihapus dengan kontribusi $(G_r(x) + \alpha_e G_e(x)) E_r(x; \theta_r + \beta_e(\theta_e - \theta_r))$ di bawah anggaran antarlapisan global, dan mencapai akurasi 51.5% pada MCQA saat kompresi 75% `Qwen3-30B-A3B` dibandingkan 44.8% pada metode dasar terbaik.

Dalam analisis operator penggantian slot yang dihapus (`arXiv:2610.41366` dan `ConMoE` `arXiv:2605.29350`), ditemukan bahwa substitusi vektor rata-rata konstan $g_i \mu_i$ (`MoNE`) mempertahankan 92–97% akurasi pada MCQA pada pemangkasan 25%, tetapi meruntuhkan pembuatan kode (`HumanEval`/`MBPP`) hingga 0–17%. Penambahan respons linear berperingkat rendah dalam bentuk tertutup terhadap konstanta tersebut, yakni `Tilted Novice` (`Tilt`: $g_i[\mu_i + U_i \operatorname{clip}(V_i(x - \bar{x}_i))]$, yang pada peringkat r = 32 hanya memerlukan 1.24–1.82% parameter model terkompresi), memberikan peningkatan +3.45 p.p. di atas konstanta pada `OLMoE` dan +1.37 p.p. pada `Moonlight` pada pemangkasan 50%, sedangkan penugasan ulang slot pakar yang dihapus ke prototipe bertahan terdekat berdasarkan galat kuadrat berbobot `ConMoE` ($\pi_l^{\text{func}}(e) \in \arg\min_{p \in C_l} \mathbb{E}[g_{l,e}(h)^2 \|E_{l,e}(h) - E_{l,p}(h)\|_2^2]$ dengan verifikasi kesepakatan pada dua *fold* kalibrasi) tanpa mengubah router meningkatkan kolam `Frequency` sebesar +4.73 p.p. dan kolam `REAP` sebesar +1.75 p.p.. Pada penghapusan ekstrem 75% pakar dari model penalaran 2-bit dan 4-bit (`Ornith-1.5-122B`, `Qwen3.8-Flash-Next` dengan 512 → 128 pakar, `Laguna-S-2.1`, pracetak `arXiv:2611.20419`), ditemukan patologi spesifik berupa **pengulangan harfiah rantai penalaran** (44 pengulangan dari 120 tugas pada `LiveCodeBench` dengan batas 16 ribu token dibandingkan 0 pada model 2-bit yang tidak dipangkas); penyesuaian adaptor peringkat 8 per lapisan pada pakar yang bertahan, yang dipadukan dengan pengembalian hanya 2 pakar per lapisan serta kebijakan mulai ulang saat pengulangan terdeteksi, meningkatkan jumlah tugas yang terselesaikan pada `Qwen3.8-Flash-Next` dari 63/130 menjadi **109/130** (+35.4 p.p., $p < 0.001$). Terakhir, jika seluruh kolam tetap berada di memori dan tujuannya adalah mempercepat inferensi, audit pemotongan dinamis jumlah pakar aktif pada 9 keluarga berbutir halus (`arXiv:2609.25809`) menunjukkan bahwa pengurangan seragam $K$ sekitar sepertiga (`FIXED-K`, misalnya 8 → 6 pada `Qwen3-30B-A3B` atau 10 → 7 pada `Qwen3-Next-80B`) mempertahankan rata-rata **98.8%** kualitas dasar sekaligus mempercepat dekode sebesar **1.2–1.7 kali**, sedangkan aturan adaptif per token (`DYNROUTE`, `BAN`, `DIEP`) baru memberikan peningkatan yang terasa (+2.26...+2.98 p.p.) saat pemangkasan anggaran aktif secara agresif (8 → 3 atau 6 → 2).
## Bab 3. Transfer Pakar ke Arsitektur Homogen dan Heterogen

### 3.1. Transplantasi Homogen dan Perakitan MoE Modular (Dense/MoE → MoE)

Transfer modul pakar terbagi menjadi tiga rezim arsitektural bergantung pada kesesuaian dimensi lapisan tersembunyi (*hidden layer*), asal bobot, dan topologi target: perakitan homogen beberapa donor terspesialisasi ke dalam satu kerangka MoE tunggal, konversi model jarang (*sparse*) menjadi transformer padat (*dense*) yang setara dalam lebar aktifnya, serta transport lintas-arsitektur heterogen antara model dengan lebar, kedalaman, dan non-linearitas yang berbeda.

Apabila dimensi tersembunyi ($d_A = d_B$) dan topologi lapisan cocok, diterapkan empat mekanisme transfer homogen yang terverifikasi. Perakitan tanpa pelatihan (*training-free*) `FrankenMoE` pada perangkat lunak `MergeKit` (`mergekit-moe`, Goddard et al., Arcee AI, 2025) mengekstrak matriks FFN dari beberapa model padat terspesialisasi domain dengan arsitektur yang sama (misalnya, modifikasi medis `BioMistral-7B`, kode, dan dialog dari `Mistral-7B`), menempatkannya ke dalam slot pakar paralel, sementara lapisan *self-attention*, normalisasi, dan *token embedding* dipinjam dari satu model donor dasar (`base_model`). Berkat pemuatan tensor malas di luar inti (*out-of-core execution*), perakitan semacam ini dapat diskalakan hingga model 70B+ pada CPU dengan RAM 64 GB tanpa GPU; namun, model hasil rakitan ini mengungguli model penyusun aslinya hanya jika tiga syarat terpenuhi: para pakar harus berbeda secara substantif dalam spesialisasinya (menggabungkan model yang di-*fine-tune* pada data yang tumpang tindih hanya akan melipatgandakan penggunaan memori), lalu lintas masukan harus bersifat campuran, dan *router* heuristik harus cukup akurat.

Ketika model donor diperoleh melalui *fine-tuning* independen dari *checkpoint* dasar yang sama $\theta_0$ pada korpus yang berbeda, konsistensi representasi yang lebih tinggi dicapai melalui paradigma **Branch-Train-MiX (`BTX`)**, yang digeneralisasikan dengan perutean pada tingkat proyeksi internal individual (`gate_proj`, `up_proj`, `down_proj`) dalam kerangka kerja terbuka `MixtureKit` (MBZUAI, ACL 2026). Pada `BTX` klasik, blok FFN dari replika membentuk kumpulan (*pool*) pakar, sedangkan lapisan non-pakar (*attention* dan *embedding*) digabungkan melalui perataan aritmetika sederhana, yang menyebabkan interferensi destruktif antarparameter. Mengganti perataan sederhana pada kerangka non-pakar dengan algoritma peredaman konflik `TIES-Merging` (mengenolan komponen bermagnitudo kecil dari vektor tugas $\tau_i = \theta_i - \theta_0$, memilih tanda dominan, dan meratakan secara disjungtif nilai-nilai yang selaras) atau `DARE` (membuang sebagian parameter secara acak dengan penskalaan $\tilde{\tau}_i = \tau_i / (1 - p_{\text{drop}})$) meningkatkan akurasi rata-rata model MoE rakitan relatif terhadap `BTX` sebesar **6.94%** (`TIES`) dan **9.72%** (`DARE`), sekaligus meningkatkan proporsi token matematika (`GSM8K`, `MATH`) yang diarahkan oleh *router* ke pakar matematika yang sesuai.

Jika model-model donor telah menyimpang ke lembah optimasi yang berjauhan dan setiap penggabungan lapisan *attention* mereka merusak koherensi, diterapkan skema **Branch-Train-Stitch (`BTS`)** dari `MixtureKit`: *hub* dasar dan seluruh model pakar dibiarkan membeku sepenuhnya, sementara setiap interval lapisan tertentu (`stitch_freq`) disisipkan modul jahitan ringan yang dapat dilatih (`StitchLayers`), di mana aliran dari pakar ke *hub* diboboti oleh gerbang Softmax berdasarkan keadaan *hub*, dan aliran balik dari *hub* ke pakar dimodulasi oleh gerbang sigmoid. Sementara itu, untuk menambah jumlah pakar di dalam model MoE yang sudah terlatih selama pra-pelatihan lanjutan (CPT), operator `Expert Upcycling` (`arXiv:2604.19835`) menggunakan estimasi utilitas berbasis gradien $g_e = \nabla_{w_e}\mathcal{L}$ untuk mengkloning secara tidak seragam pakar-pakar yang paling signifikan: saat memperluas model dari 7B menjadi 13B parameter, pendekatan ini menghemat ~32% jam-GPU dibandingkan pelatihan ukuran tetap (dan ~67% dibandingkan pelatihan dari awal), serta mempercepat penutupan kesenjangan kualitas lebih dari tiga kali lipat dibandingkan duplikasi seragam. Jika saat transplantasi pakar baru diperlukan perturbasi keluaran model yang benar-benar nol pada saat penyisipan (misalnya dalam pembelajaran berkelanjutan atau pencangkokan pakar aksi reaktif `LIFT`), teorema pelestarian fungsi `Gate-FP` (`arXiv:2607.14571`) menginisialisasi slot pakar baru dengan koefisien gerbang nol (`expert-gate = 0`), sehingga menjamin $\Delta A \approx 0$ pada langkah ekspansi (+0.20 PPL pada pertumbuhan MoE 706M → 2.5B). Untuk mentransfer tabel memori kondisional eksternal `Engram` antarmodel yang berbeda (`arXiv:2608.17050`), tabel hash yang dibekukan ditransfer tanpa penimpaan ulang, dan pada sisi penerima di lapisan 2 dan 10 dilatih pembaca bercabang empat (R = 4) dengan proyeksi nilai bersama, yang mencapai skor 38.8 pada 5 tugas QA.

### 3.2. Konversi Dua Arah MoE ↔ Dense: Ekstraksi Subjaringan Padat dan Sparse Upcycling

Pada platform target di mana perutean dinamis dan pengumpulan memori jarang (*sparse memory gather*) menurunkan utilisasi perangkat keras, dibutuhkan transfer pengetahuan dari guru MoE ke **transformer padat standar (MoE-to-Dense)** dengan lebar FFN yang sama dengan lebar aktif MoE per token $d_{\text{dense}} = k \cdot d_{\text{expert}}$. Studi menyeluruh oleh Kim et al. (NeurIPS 2026 Oral, `arXiv:2605.28207`, 350 konfigurasi pada `Qwen3-30B-A3B`, `DeepSeek-V2-Lite`, dan `GPT-OSS-20B`) menetapkan protokol lima langkah optimal untuk konversi semacam itu:

- **Evaluasi kepentingan dan keberagaman**: seluruh $E$ pakar pada setiap lapisan dievaluasi menggunakan kriteria `DO-ACP` (pemilihan metrik seleksi merupakan faktor dominan yang menghasilkan sebaran **5.7 poin persentase** akurasi rata-rata pada `Qwen3-30B-A3B`, sedangkan metode pengelompokan hanya mengubah hasil sekitar ~1 poin persentase).
- **Seleksi murni tanpa penggabungan ($K = k$)**: pada ketiga arsitektur tersebut, seleksi langsung tepat $k$ pakar dengan membuang sepenuhnya sisa $E - k$ subjaringan mengungguli perataan bobot berbasis klaster (`MC-SMoE`, `HC-SMoE`), menghasilkan akurasi rata-rata **43.41%** pada `Qwen3-30B-A3B` sebelum distilasi dibandingkan **36.31%** pada metrik `MC-SMoE` dan **37.52%** pada `HC-SMoE`.
- **Konkatenasi matriks blok**: bobot dari $k$ pakar terpilih digabungkan sepanjang sumbu perantara menjadi blok SwiGLU padat standar dengan lebar $d_{\text{dense}}$ (6144 = 3.0d untuk `Qwen3-30B-A3B`, 11520 = 4.0d untuk `GPT-OSS-20B`, 8448 ≈ 4.1d untuk `DeepSeek-V2-Lite`):

$W_{\text{gate}}^{\text{dense}} = \begin{bmatrix} W_{\text{gate}}^{(e_1)} \\ \vdots \\ W_{\text{gate}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{(k d_{\text{expert}}) \times d}, \quad W_{\text{up}}^{\text{dense}} = \begin{bmatrix} W_{\text{up}}^{(e_1)} \\ \vdots \\ W_{\text{up}}^{(e_k)} \end{bmatrix}, \quad W_{\text{down}}^{\text{dense}} = \begin{bmatrix} \gamma_1 W_{\text{down}}^{(e_1)}, \dots, \gamma_k W_{\text{down}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{d \times (k d_{\text{expert}})}$

- **Penskalaan proyeksi keluaran**: matriks $W_{\text{down}}^{(e_j)}$ dikalikan dengan koefisien $\gamma_j$ (seragam atau sebanding dengan skala gerbang rata-rata pada model guru) untuk mempertahankan amplitudo aktivasi keluaran.
- **Distilasi KL langsung**: penyempurnaan model siswa padat yang dihasilkan (~3B parameter) dari guru MoE dengan anggaran ~4 miliar token mengungguli pemangkasan padat struktural `Dense-to-Dense` (`Minitron`, `Qwen3-32B → 3.4B`) sebesar **+6.3 poin persentase** akurasi rata-rata dengan percepatan waktu pelatihan **1.6 kali lipat**, serta memberikan peningkatan +13.3 poin persentase (`Qwen3`), +12.1 poin persentase (`DeepSeek-V2-Lite`), dan +3.7 poin persentase (`GPT-OSS-20B`) dibandingkan melatih siswa dari inisialisasi acak. Sementara itu, jika diperlukan ekstraksi inti padat bersama di dalam model MoE itu sendiri tanpa meniadakan perutean, metode `$D^2$-MoE` (`arXiv:2502.17298`) membentuk basis bersama $W_{\text{base}}$ melalui penggabungan berbobot matriks Fisher dengan pemangkasan struktural semi-dinamis, serta mengompresi residu individual pakar $\Delta W_i = W_i - W_{\text{base}}$ menggunakan SVD terpotong (*truncated SVD*) yang disesuaikan dengan statistik aktivasi masukan, sehingga mencapai kompresi hingga 80% pada `Mixtral-8x7B` (9.33B parameter, 17.3 GB VRAM, 313.29 token/dtk), sedangkan metode `Twin-Merging` mengompresi delta tugas eksklusif dengan dekomposisi SVD hingga peringkat r = 1.

Transformasi sebaliknya — ***sparse upcycling* (Dense → MoE)** — menginisialisasi MoE dari *checkpoint* padat yang telah dilatih dengan menggandakan sebagian (biasanya separuh, lebih disukai lapisan akhir atau berselang-seling) lapisan FFN menjadi $E$ salinan sambil mentransfer lapisan *attention*, normalisasi, dan status *optimizer* (yang secara konsisten mempercepat konvergensi pada model visual). Pada `T5-Base` dan `T5-Large`, *upcycling* dengan 32 pakar dan faktor kapasitas C = 2 menghasilkan +1.5...+2.0 poin pada `SuperGLUE` dalam 46–55% anggaran pra-pelatihan awal, sedangkan MoE dari awal membutuhkan ≥120% anggaran untuk menyamai kualitas tersebut. Saat mengonversi model padat menjadi MoE *berbutir halus* (`NVIDIA`, `arXiv:2410.07524`), di mana $d_{\text{expert}} < d_{\text{ff,dense}}$, FFN padat dipotong sepanjang sumbu perantara menjadi $G$ pecahan (*shard*), setiap pecahan direplikasi sebanyak $E$ kali, dan *router* diinisialisasi menggunakan metode **grup virtual (`Virtual Group Initialization`)**, yang menjamin tepat satu salinan dari setiap pecahan masuk ke dalam Top-$K$ pada langkah pertama. Untuk mempercepat spesialisasi klon pada tahun 2025–2026, telah diusulkan inisialisasi *router* menggunakan representasi kontekstual (`TRSU`/`CRSU` pada `Llama-2-7B`, COLING 2025, yang memberikan +2.1 poin persentase di atas *upcycling* dasar), pra-optimasi vektor rute pada 1% data berdasarkan *checkpoint* perantara (`UpIT`), ekstraksi pakar internal berdasarkan pola aktivasi GLU tanpa pelatihan (`ExpertWeaver`), serta penskalaan dengan pelestarian status hingga 120B parameter dan 460 pakar (`Drop-Upcycling + TQP`, `arXiv:2606.07404`), di mana pakar dasar dikuantisasi menggunakan algoritma `TurboQuant`, sementara status *optimizer* hanya disimpan untuk 2.26B parameter adaptor berperingkat rendah, sehingga memangkas memori *optimizer* jalur pakar hingga 45 kali lipat.

### 3.3. Transfer Lintas-Arsitektur Heterogen saat Ketidakcocokan Dimensi

Ketika model donor $A$ dan model penerima $B$ berasal dari keluarga arsitektur yang berbeda serta memiliki perbedaan lebar lapisan ($d_{\text{in},A} \neq d_{\text{in},B}$, $d_{\text{out},A} \neq d_{\text{out},B}$) atau kedalaman ($L_A \neq L_B$), penyalinan langsung, pengisian nol, maupun transfer naif melalui matriks Gram pseudoinvers aktivasi $(H_{\text{in},B}^\top H_{\text{in},B})^\dagger$ mengakibatkan ketidakstabilan numerik dan ledakan norma akibat pengondisian buruk dari kovariansi keadaan tersembunyi.

Solusi geometris yang ketat untuk masalah transfer inkremen pakar $\tau_A = \theta_{\text{ft},A} - \theta_A \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{in},A}}$ diberikan oleh metode **transport Procrustes ortogonal `THESEUS`** (Rinaldi et al., pracetak `arXiv:2602.12952v3`, Juli 2026). Pada $M$ token kalibrasi bersama (jika panjang urutan berbeda $L_A \neq L_B$, diterapkan interpolasi bilinear sepanjang sumbu panjang), matriks aktivasi masukan dan keluaran dikumpulkan sebagai $H_{\text{in},A} \in \mathbb{R}^{M \times d_{\text{in},A}}$, $H_{\text{in},B} \in \mathbb{R}^{M \times d_{\text{in},B}}$, serta $H_{\text{out},A}, H_{\text{out},B}$. Pemetaan penyelarasan $T_{\text{in}} \in \mathbb{R}^{d_{\text{in},A} \times d_{\text{in},B}}$ dan $T_{\text{out}} \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{out},B}}$ diperoleh dari masalah Procrustes $\min_{T} \|H_A T - H_B\|_F^2$ di bawah kendala semi-ortogonalitas melalui dekomposisi nilai singular tipis (SVD) dari matriks kovariansi silang:

$C_{\text{in}} = H_{\text{in},A}^\top H_{\text{in},B} = U_{\text{in}} \Sigma_{\text{in}} V_{\text{in}}^\top \implies T_{\text{in}} = U_{\text{in}} V_{\text{in}}^\top, \qquad C_{\text{out}} = H_{\text{out},A}^\top H_{\text{out},B} = U_{\text{out}} \Sigma_{\text{out}} V_{\text{out}}^\top \implies T_{\text{out}} = U_{\text{out}} V_{\text{out}}^\top$

Menyamakan bentuk bilinear pergeseran fungsional aktivasi $\min_{\tau_B} \|H_{\text{in},A} \tau_A^\top H_{\text{out},A}^\top - H_{\text{in},B} \tau_B^\top H_{\text{out},B}^\top\|_F^2$ dengan substitusi $H_B \approx H_A T$ menghasilkan penolakan operator residu $E := \tau_A^\top - T_{\text{in}} \tau_B^\top T_{\text{out}}^\top = 0$, yang darinya diturunkan aturan transport bentuk tertutup ke dalam ruang parameter model $B$ berdimensi $d_{\text{out},B} \times d_{\text{in},B}$:

$\tau_B = T_{\text{out}}^\top \, \tau_A \, T_{\text{in}}, \qquad \theta_B^{\text{new}} = \theta_B + \alpha \tau_B$

Dengan definisi ekuivalen proyektor transpos $\widetilde{T} = T^\top = V U^\top$ (dari kovariansi silang $H_B^\top H_A$), rumus tersebut mengambil bentuk $\tau_B = \widetilde{T}_{\text{out}} \tau_A \widetilde{T}_{\text{in}}^\top$. Saat mentransfer dari model sempit ke model lebar ($d_A \le d_B$), matriks $T_{\text{in}}$ dan $T_{\text{out}}$ memiliki baris-baris ortonormal ($T T^\top = I_{d_A}$), sehingga norma Frobenius pembaruan dipertahankan secara eksak ($\|\tau_B\|_F = \|\tau_A\|_F$), sedangkan saat mentransfer dari model lebar ke model sempit ($d_A > d_B$, $T^\top T = I_{d_B}$), pembaruan diproyeksikan secara kontraktif ke subruang bersama ($\|\tau_B\|_F \le \|\tau_A\|_F$) tanpa risiko ledakan gradien atau norma (terverifikasi pada transfer `ViT-B/16 → ViT-B/16+`, `ViT-B/16 → ViT-L/14` dengan pencocokan lapisan, dan `T5-3B → T5-Large`).

Karena kovariansi silang linear tidak menangkap ketergantungan non-linear antarneuron dari keluarga arsitektur heterogen, metode **`BDC-Merge`** (2026) membangun matriks jarak Euklides terpusat $(B_Z)_{ab} = (D_Z)_{ab} - \bar{D}_{a\cdot} - \bar{D}_{\cdot b} + \bar{D}_{\cdot\cdot}$ pada aktivasi kalibrasi dan mengevaluasi korelasi jarak Brownian $\operatorname{BDCorr}(Z_1, Z_2) = \frac{\operatorname{tr}(B_{Z_1} B_{Z_2})}{\sqrt{\operatorname{tr}(B_{Z_1}^2)\operatorname{tr}(B_{Z_2}^2)}} \in [0, 1]$ secara bersamaan pada tingkat kanal individual ($Q_{\text{in}}^{\ell m}, Q_{\text{out}}^{\ell m}$) maupun tingkat keseluruhan lapisan ($P[\ell, m]$). Hal ini memungkinkan penggabungan tanpa pelatihan atas model-model dengan jumlah dan lebar lapisan berbeda melalui rumus $W_{A,\text{fused}}^\ell = W_A^\ell + \alpha M_\ell \odot \left(\sum_{m=1}^M P[\ell, m] Q_{\text{out}}^{\ell m} W_B^m (Q_{\text{in}}^{\ell m})^\top - W_A^\ell\right)$. Secara paralel, metode **`Transport and Merge`** (Cui et al., `arXiv:2602.05495`, Februari 2026) menghitung korespondensi antarlapisan dan antarneuron melalui *optimal transport* atas aktivasi dengan opsi penyempurnaan bobot dasar saat residu yang ditransfer dibekukan. Pada arsitektur rekomendasi industri dengan tabel *embedding* berukuran besar, kerangka kerja `CrossAdapt` (`arXiv:2602.01775`) menggabungkan proyeksi ortogonal saat ekspansi dimensi ($d_S > d_T$) dengan pelatihan dua fase (pertama membekukan *embedding* yang ditransfer untuk menstabilkan jaringan interaksi, lalu melakukan ko-distilasi daring asimetris), sementara di dalam satu model tunggal `HyperMoE` (`arXiv:2402.12656`) mentransfer pengetahuan dari pakar yang tidak diaktifkan melalui hiperjaringan bersama $h_\phi(z)$ yang menghasilkan adaptor *bottleneck* kompak ($b \ll d$) bagi pakar kondisional.

Untuk intervensi lintas-arsitektur langsung terhadap keadaan tersembunyi selama inferensi (studi pada matriks 5 guru `Llama-3-70B`, `Llama-3-8B`, `Mistral-7B`, `Gemma-2-9B`, `Granite-8B-Code` dan 4 siswa `Llama-3.2-1B`, `Qwen2.5-1.5B`, `Gemma-2-2B`, `Phi-3-Mini`, EMNLP 2026), diterapkan proyeksi *ridge* afin $\min_W \|H_S - H_T W\|_F^2 + \lambda \|W\|_F^2$ ($\lambda = 0.1$) atas aktivasi ternormalisasi-$L_2$ dengan pemulihan norma aliran residu siswa $h_{\text{final}} = (1 - \alpha) h_S + \alpha (\hat{h}_S \cdot \|h_S\|_2)$, yang memperbaiki antara 14.0% hingga 50.0% kesalahan pada `TruthfulQA` ($R^2 \approx 0.50$) serta antara 8.5% hingga 43.3% pada `GSM8K` ($R^2 \approx 0.40$). Ablasi kontrol dalam studi ini mengungkap tiga sifat geometris keras dari ruang laten: mengganti regularisasi-$L_2$ dengan $L_1$-Lasso jarang menjatuhkan $R^2$ hingga 0.014 (fitur tersebar di seluruh vektor), rotasi Procrustes murni tanpa penskalaan dan vektor bias $b$ untuk aktivasi mentah menghasilkan $R^2$ negatif (-0.557 dan -1.290), serta transfer matriks proyeksi antara domain verbal dan matematika mengalami kegagalan total (rata-rata $R^2 = -3.83$ dan $-1.73$), yang mengindikasikan ortogonalitas timbal balik antara subruang domain.

### 3.4. Penyelarasan Fungsi Aktivasi dan Audit Portabilitas Parameter Bersyarat

Saat mentransfer pakar antarmodel dengan non-linearitas yang berbeda — misalnya antara blok dua-matriks klasik $\operatorname{FFN}_{\text{GELU}}(x) = \operatorname{GELU}(x W_1^\top) W_2^\top$ dan blok gerbang tiga-matriks modern SwiGLU $\operatorname{FFN}_{\text{SwiGLU}}(x) = (\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)) W_{\text{down}}^\top$ — muncul ketidakcocokan struktural berupa pencabangan bilinear. Sebagaimana dicatat secara eksplisit dalam analisis tinjauan transformasi arsitektural (`arXiv:2608.30505`), reduksi umum tanpa pelatihan dari SwiGLU bilinear tiga-matriks menjadi FFN tanpa gerbang dua-matriks tanpa kehilangan peringkat masih merupakan masalah ilmiah yang terbuka. Meskipun demikian, untuk pasangan blok tanpa gerbang `GELU ↔ SiLU` (atau saat menginisialisasi cabang gerbang), berlaku hubungan aljabar eksak melalui aproksimasi sigmoid `QuickGELU` ($\operatorname{GELU}(z) \approx z \sigma(1.702 z)$): karena $\operatorname{SiLU}(u) = u \sigma(u)$, berlaku identitas $z \sigma(\kappa z) \equiv \frac{1}{\kappa} \operatorname{SiLU}(\kappa z)$ pada $\kappa = 1.702$ (minimisasi numerik galat kuadrat rata-rata pada masukan Gaussian standar $\mathcal{N}(0, 1)$ menghasilkan nilai optimum $\kappa^* \approx 1.7123$ dengan RMSE sekitar 0.0069), yang memungkinkan penghitungan ulang bobot melalui penskalaan $W'_1 = \kappa W_1$, $W'_2 = \frac{1}{\kappa} W_2$. Sementara itu, saat mengonversi aktivasi halus `SiLU`/`GELU` menjadi `ReLU` atau `Squared ReLU` linear sesepenggal (*piecewise-linear*) demi pelompatan kolom nol pada perangkat keras (`ReluLLaMA`, `ProSparse`), penggantian fungsi secara langsung memerlukan pra-pelatihan lanjutan pada ratusan miliar token; oleh karena itu, pada transfer pasca-pelatihan lebih disukai pemusatan statistik mode aktivasi `SCAP` (yang mencapai 48.5% kejarangan FFN pada `Mistral-7B` dengan deviasi akurasi -1.5% tanpa pelatihan), seleksi kanal proksi terkuantisasi dua tahap `Prox` (`arXiv:2607.27591`), atau pembungkusan pakar heterogen ke dalam adaptor proyeksi berperingkat rendah (`HMMoE`, `CoMoL`). Di dalam lapisan MoE itu sendiri, modulasi adaptif kecuraman gerbang oleh tingkat keyakinan *router* ($\kappa\text{-SwiGLU}$, `arXiv:2606.00761`) semakin meningkatkan kualitas pra-pelatihan sebesar +0.6...+1.0 poin.

Batas kritis keberlakuan seluruh metode transfer heterogen digariskan oleh audit teori informasi mengenai **portabilitas parameter bersyarat pembawa (`Carrier-Conditional Portability`)**, yang dilakukan oleh Niu et al. (`arXiv:2612.06865`, Desember 2026) pada enam rute transfer dengan pemisahan informasi yang tersedia ke dalam tingkat `P0` (hanya parameter statis donor), `P1` (+ aktivasi berpasangan), `P2` (+ perilaku guru), dan `P3` (+ contoh target). Para penulis menunjukkan bahwa peningkatan positif dari keseluruhan *pipeline* ($\Delta_{\text{route}}^r > 0$) dengan sendirinya tidak membuktikan terjadinya transfer pengetahuan dari parameter donor ($\Delta_{\text{src}}^r > 0$): dalam audit empat tugas `Qwen → Llama` (`HeteroFusion`), rute lengkap meningkatkan model dasar sebesar **+12.86 makro-F1**, namun penggantian donor yang benar dengan adaptor valid dari keluarga dan peringkat yang sama yang dilatih pada *tugas berbeda* hanya menghasilkan selisih **+0.19 makro-F1** (IK 95% dari -1.67 hingga +2.05), dan dalam transfer statis `P0` (`TransFusion` pada 1873 gambar `DTD` yang telah dibersihkan dari kebocoran data), selisih antara donor yang benar `DTD` dan donor asing `EuroSAT` hanya sebesar **-0.05%** (IK 95% dari -0.96 hingga +0.85). Ketergantungan yang signifikan secara statistik terhadap sumber yang benar hanya muncul apabila tersedia aktivasi berpasangan (`P1`) atau keluaran guru (`P2`), di mana jika dari $n$ pasang contoh kalibrasi hanya $m$ yang benar-benar berpasangan, operasi pemusatan memperlemah nilai ekspektasi kovariansi silang sebesar faktor $\alpha = \frac{m - 1}{n - 1}$ (bukan $m/n$), sehingga pemulihan subruang utama hanya dimungkinkan ketika celah singular yang melemah tersebut melampaui galat estimasi. Dengan demikian, standar validasi wajib untuk setiap transfer pakar lintas-arsitektur adalah uji kontrol dengan penukaran donor dari tugas lain (*matched wrong-task donor swap*) pada rute yang tetap.
## Bab 4. Sinkronisasi Bobot dan Frekuensi Aktivasi Pakar

### 4.1. Simetri Permutasi SwiGLU, Transportasi Optimal Sinkhorn, dan Penekanan Konflik Parameter

Saat menggabungkan pakar di dalam lapisan MoE atau mengintegrasikan pakar yang ditransfer dengan modul residen, perataan linier langsung atas matriks $\bar{\theta} = \sum_i \omega_i \theta_i$ membentur penghalang energi pada lanskap kerugian yang disebabkan oleh **simetri permutasi neuron perantara**: permutasi kanal tersembunyi berdimensi $d_{\text{ff}}$ menghasilkan jaringan yang identik secara fungsional di titik lain pada ruang bobot. Untuk memantau konvergensi atau kolaps representasi pakar selama proses pelatihan dan kompresi, digunakan penyelarasan kernel terpusat (`Centered Kernel Alignment`, `CKA`): $\operatorname{CKA}(K, L) = \frac{\operatorname{tr}(K H L H)}{\sqrt{\operatorname{tr}(K H K H)\operatorname{tr}(L H L H)}}$ dengan matriks pemusatan $H_n = I_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$ (pada `SimSMoE`, minimisasi kemiripan CKA antar-pakar dengan kepala proyeksi berdimensi $\sim N$ mencegah kolaps representasi pada tahap pelatihan).

Pada pakar SwiGLU tiga-matriks, perkalian elemen-demi-elemen $\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)$ memberlakukan batasan struktural yang ketat terhadap grup simetri: transformasi oleh matriks permutasi $P \in \Pi_{d_{\text{ff}}}$ ($P^\top P = P P^\top = I_{d_{\text{ff}}}$) mempertahankan keluaran pakar tetap tidak berubah untuk semua $x \in \mathbb{R}^d$ jika dan hanya jika baris-baris matriks $W_{\text{gate}}$ dan $W_{\text{up}}$ dipermutasi oleh **matriks $P$ yang sama**, sedangkan kolom-kolom matriks $W_{\text{down}}$ dipermutasi oleh matriks transposenya $P^\top$:

$\widetilde{W}_{\text{gate}}^{(B)} = P W_{\text{gate}}^{(B)}, \qquad \widetilde{W}_{\text{up}}^{(B)} = P W_{\text{up}}^{(B)}, \qquad \widetilde{W}_{\text{down}}^{(B)} = W_{\text{down}}^{(B)} P^\top \implies E_{\widetilde{B}}(x) \equiv E_B(x)$Sinkronisasi neuron pakar $B$ terhadap sentroid dominan $A$ (mekanisme `Git Re-Basin`, yang diadaptasi untuk MoE dalam `MC-SMoE`, `HC-SMoE`, dan diperluas dalam `REAM`, pracetak `arXiv:2604.04356`) direduksi menjadi masalah penugasan linier (LAP) yang memaksimalkan trace dari jumlah hasil kali skalar bobot dan aktivasi menggunakan algoritma Hongaria:

$P^\star = \arg\max_{P \in \Pi_{d_{\text{ff}}}} \operatorname{tr}\!\Big( P^\top \big[ W_{\text{gate}}^{(A)} W_{\text{gate}}^{(B)\top} + W_{\text{up}}^{(A)} W_{\text{up}}^{(B)\top} + W_{\text{down}}^{(A)\top} W_{\text{down}}^{(B)} + \lambda_{\text{act}} C_{\text{act}}(A, B) \big] \Big)$Pada algoritma `REAM`, pengelompokan pakar sebelum penyelarasan bergantung pada jumlah kemiripan profil logit router dan kemiripan keluaran pakar terbobot $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$, sedangkan penggabungan matriks biaya aktivasi ($C_{\text{act}}$) dan matriks biaya bobot ($C_{\text{weight}}$) saat mencari permutasi meregularisasi pencocokan kanal yang jarang teraktivasi. Ketika korespondensi satu-ke-satu antar-kanal terganggu oleh pergeseran fitur, permutasi keras direlaksasi menjadi rencana lunak **transportasi optimal Sinkhorn–Knopp** (`Sinkhorn Re-Basin`, `OTFusion`, `Transformer Fusion with OT`): normalisasi iteratif baris dan kolom dari kernel Gibbs $\exp(-C / \lambda_{\text{sinkhorn}})$ membangun peta transportasi stokastik ganda $T$, yang berkonvergensi menjadi permutasi eksak saat $\lambda_{\text{sinkhorn}} \to 0$. Saat menggabungkan blok transformer penuh, peta transportasi diselaraskan pada koneksi residual melalui kombinasi linier $T_{\text{out}}^{(l)} = (1 - \operatorname{diag}(\gamma^{(l)})) T_{\text{incoming}} + T_{\text{residual}}^{(l)} \operatorname{diag}(\gamma^{(l)})$, di mana bobot cabang $\gamma_i^{(l)}$ diestimasi berdasarkan norma $L_1$ dari aktivasi model jangkar.

Bahkan setelah penyelarasan permutasi, perataan bobot secara langsung masih menderita akibat konflik parameter yang berlawanan arah, dan untuk mengatasinya pada tahun 2025–2026 dikembangkan empat metode khusus. Pertama, algoritma `PuzzleMoE` (`arXiv:2511.04805`) memodelkan bobot pakar dengan distribusi Gaussian terpusat $w_i \sim \mathcal{N}(0, \sigma_i^2)$ (di mana probabilitas kedekatan relatif sepasang elemen dinyatakan secara analitik melalui $\frac{2}{\pi}\arctan(\frac{1+\tau_{\text{sim}}}{1-\tau_{\text{sim}}}) - \frac{2}{\pi}\arctan(\frac{1-\tau_{\text{sim}}}{1+\tau_{\text{sim}}})$) dan membentuk masker penggabungan elemen-demi-elemen berdasarkan kedekatan tanda/amplitudo serta tingkat kepentingan aktivasi: pada tingkat kejarangan 50%, metode ini mempertahankan akurasi rata-rata `Mixtral-8x7B` pada level **72.6%** dibandingkan **63.8%** pada `HC-SMoE`, serta pada `DeepSeek-MoE-16B` menjaga perpleksitas `WikiText` tetap sebesar **6.88** dibandingkan **89.94** pada `HC-SMoE` dan **13.71** pada penggabungan subruang `Sub-MoE`. Kedua, penggabungan berorientasi kelengkungan `CAMEx` (`arXiv:2502.18821`) dan metode solusi tawar-menawar Nash `NAMEx` (ICLR 2026) menyelaraskan pembaruan pakar dengan geometri gradien alami dan menyelesaikan konflik domain sebagai permainan tawar-menawar kooperatif dengan momentum lintas-lapisan kompleks. Ketiga, pada tahap pelatihan, rata-rata bergerak eksponensial `EMA`, yang diterapkan secara eksklusif pada pakar Top-$k$ yang aktif saat ini (`PPEM`/`KDEM`, NeurIPS 2025), mendekatkan sub-jaringan yang bekerja bersama di ruang parameter sejak dini tanpa mengorbankan keragaman keseluruhan pool. Keempat, **penggabungan sekuensial lapis-demi-lapis (`Sequential Merging` pada `REAM`)** menghitung ulang lintasan maju aktivasi model setelah kompresi setiap lapisan $\ell$ berikutnya, sehingga menghilangkan efek keusangan statistik untuk lapisan $\ell + 1$: menonaktifkan penghitungan ulang ini pada `Qwen3-Coder-Next` langsung menurunkan skor generatif rata-rata dari 72.9 menjadi 69.0 (-3.9 poin persentase).

### 4.2. Sinkronisasi Frekuensi Aktivasi dan Aturan Skala Terlatih (Trained Scale Rule)

Penyelarasan matriks bobot harus dilengkapi dengan sinkronisasi **frekuensi aktivasi dan skala amplitudo gerbang**, yang pelanggarannya menyebabkan degradasi bahkan pada sub-jaringan yang telah diselaraskan tanpa kesalahan. Pada penggabungan parametrik klaster $G_j$, bobot pakar diagregasikan secara proporsional terhadap frekuensi aktivasi empirisnya $f_i$ pada sampel kalibrasi ($\hat{\theta}_j = \sum_{i \in G_j} f_i \tilde{\theta}_i / \sum_{i \in G_j} f_i$ pada `M-SMoE` dan `PRIME`) atau kemiripan eksponensial terhadap sentroid (`C-Prune`). Dalam optimisasi bilangan bulat `PRIME`, pembobotan matriks jarak dengan frekuensi $f_i$ berperan sebagai penstabil struktural: pakar berfrekuensi tinggi menerima penalti pergeseran yang tinggi dan secara otomatis ditetapkan sebagai sentroid jangkar, sedangkan penggantian $f_i$ dengan bobot satuan saat kompresi hingga K = 96 menjatuhkan akurasi MCQA dari 70.46% menjadi 66.77% dan generasi kode dari 82.49% menjadi 79.98%.

Mekanisme utama sinkronisasi amplitudo antara cabang pakar dan koneksi residual $o = h + \sum_{i \in S} g_i y_i$ adalah **aturan skala terlatih (`Trained Scale Rule`)**, yang dibuktikan secara independen dalam dua makalah bulan November 2026 (`arXiv:2611.05804` dan `arXiv:2610.41366`). Skala gerbang optimal dari pakar yang bertahan $j \in S$ setelah penghapusan subhimpunan $D_{\text{off}}$ harus sesuai secara persis dengan aturan normalisasi yang berlaku selama prapelatihan model. Pada model *tak ternormalisasi* (`OLMoE`, `DeepSeek-V2-Lite`), yang dilatih dengan probabilitas mentah $g_i = p_i$ dan jumlah cabang $m_T = \sum_{i \in T} p_i < 1$, skala tak ternormalisasi `Keep` ($g_j^{\text{keep}} = p_j$) harus dipertahankan: upaya untuk menormalisasi ulang bobot pakar yang bertahan menjadi satu (`Renorm`, $g_j \leftarrow \frac{g_j}{m_T - m_D}$ atau $\frac{p_j}{1 - P_{\text{pruned}}}$) mengalikan cabang pakar dengan faktor penguatan artifisial $A_\gamma > 1$, sehingga merusak keseimbangan dengan vektor $h$. Pada `DeepSeek-V2-Lite` dengan deaktivasi 50%, mempertahankan skala (pembekuan $\beta$) menghasilkan perpleksitas **17.21**, sedangkan normalisasi ulang ($\gamma$) menyebabkan ledakan perpleksitas hingga **258 621.64**; saat perutean ulang, `Keep` mengungguli `Renorm` sebesar **+4.67 poin persentase** pada pemangkasan 50% dan sebesar **+8.47 poin persentase** pada pemangkasan 75% (sedangkan pada `OLMoE`, saat menyempitkan lebar aktif dari nilai terlatih k = 8 menjadi k = 2, mempertahankan aturan pelatihan menghasilkan PPL 55.66 dan MMLU 36.3% dibandingkan PPL **105 420** dan MMLU 25.7% saat normalisasi ulang). Sebaliknya, pada model *ternormalisasi* (`Qwen3`, `Granite`, `Moonlight` sigmoid dengan $c = 2.446$), yang dilatih dengan jumlah bobot himpunan aktif yang tetap, kegagalan melakukan normalisasi ulang terhadap himpunan baru yang bertahan $S$ ($g_j^{\text{renorm}} = c \frac{p_j}{\sum_{e \in S} p_e}$) melemahkan cabang FFN secara artifisial dan menurunkan akurasi sebesar 1.60–2.08 poin persentase. Sementara itu, pada pengurangan dinamis jumlah FFN yang dihitung dari $k$ terlatih menjadi $k_1 < k$ dalam model berbutir halus yang ternormalisasi (`arXiv:2609.04575`), skala terlatih yang eksak dipertahankan dengan membagi probabilitas $k_1$ pakar yang dihitung dengan jumlah probabilitas top-$k_2$ ($k_2 = k$) dari router, yang tersedia tanpa perlu menjalankan FFN yang dibuang.

Dua jalur sinkronisasi frekuensi tambahan beroperasi pada sistem yang heterogen dalam lebar dan terdistribusi di berbagai perangkat. Pada arsitektur heterogen `HMoE` (`arXiv:2408.10681`), di mana pakar dalam satu lapisan memiliki dimensi tersembunyi $h_{\text{ffn},i}$ yang berbeda-beda, kerugian penyeimbangan standar tidak mencegah pergeseran frekuensi ke arah pakar berukuran besar yang memiliki kapasitas lebih besar. Penambahan penalti ukuran parameter (`Parameter Penalty Loss`), yang membobot frekuensi aktivasi pakar dengan dimensi rata-ratanya $M_i$, menyinkronkan frekuensi pemanggilan dengan biaya komputasi: pakar kecil (lebar 2304) mulai melayani kata tugas berfrekuensi tinggi, pakar menengah (3328–3840) melayani kosakata khusus domain, dan pakar besar (5376) menangani morfem kompleks serta tugas-tugas sulit (meningkatkan proporsi parameter aktif dari 20.23% pada `ARC-Easy` menjadi 21.09% pada `ARC-Challenge`). Pada tingkat sistem inferensi dalam kondisi memori terbatas, studi `MatMoE` (`arXiv:2611.01704`), `Fate` (`arXiv:2502.12224`), dan `MoE-SpAc` (`arXiv:2603.09983`) memperhitungkan sifat non-stasioner frekuensi pakar dari waktu ke waktu: pengalihan lebar bit kuantisasi bersarang pada `MatMoE` memberikan +4.0...18.3% akurasi di atas alokasi lebar bit luring statis, prapengambilan lintas-lapisan `Fate` menebak pakar yang dibutuhkan dengan akurasi 97.15% (rasio temuan cache 99.08%, percepatan hingga 4.1×), sensor pergeseran frekuensi spekulatif $\Delta_{i,t} = f_{i,t} - f_{i,t-1}$ pada `MoE-SpAc` mempercepat inferensi rata-rata sebesar 4.04 kali lipat, sedangkan pada inferensi terdistribusi nirkabel "satu pakar per perangkat" (`AirMoE`, `arXiv:2608.22932`), sinkronisasi luring atas rata-rata dan varians keluaran pakar per lapisan ($\mathbb{E}[s_m] = 0$, varians satuan) memungkinkan penjumlahan sinyal pakar secara langsung di udara dengan sinkronisasi simbol `timing advance`.
## Bab 5. Penyetelan, Bedah, dan Kalibrasi Router

### 5.1. Inisialisasi Semantik Tanpa Pelatihan dan Bedah Aljabar Router

Saat merakit model MoE baru dari checkpoint padat atau memodifikasi komposisi pakar, penyetelan matriks router $W_r \in \mathbb{R}^{N \times d}$ menentukan apakah token akan diarahkan ke subjaringan terspesialisasi yang sesuai. Berdasarkan dokumentasi `MergeKit` dan analisis implementasi `mergekit/moe/router.py` (`get_gate_params`), dalam perakitan `FrankenMoE` tanpa pelatihan diterapkan tiga mode inisialisasi gate:

- **Inisialisasi semantik per lapisan berdasarkan keadaan tersembunyi (`gate_mode: "hidden"`, mode bawaan)**: kueri demonstrasi positif (`positive_prompts`) dan kueri negatif opsional (`negative_prompts`) untuk setiap pakar dengan prefiks `bos_token` dilewatkan melalui model dasar (mendukung flag `--load-in-8bit` dan `--load-in-4bit`), representasi per lapisan diekstrak dari `output.hidden_states[:-1]` dan dirata-ratakan sepanjang panjang sekuens (`hidden_avg`). Untuk mempertajam selektivitas, vektor prompt negatif dikurangkan per lapisan dari vektor prompt positif, setelah itu sentroid dinormalisasi berdasarkan norma $L_2$: $w_{r,l,i} = (\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}) / \|\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}\|_2$, dan prosedur `warn_degenerate_gates` memeriksa bilangan kondisi matriks setiap lapisan melalui `torch.linalg.cond`, mengeluarkan peringatan tentang degenerasi perutean apabila nilainya di atas **5**.
- **Inisialisasi embedding (`gate_mode: "cheap_embed"`)**: merata-ratakan dan menormalisasi-$L_2$ vektor hanya dari lapisan input token embedding, lalu mereplikasi matriks router yang identik ke seluruh lapisan transformer; tidak memerlukan forward pass model maupun GPU, namun kalah dibandingkan `"hidden"` karena rotasi basis representasi seiring bertambahnya kedalaman.
- **Inisialisasi stokastik (`gate_mode: "random"`)**: mengisi $W_r$ dengan derau Gaussian `torch.randn` (atau secara seragam pada $[-\sqrt{1/d}, +\sqrt{1/d}]$) untuk pelatihan gradien selanjutnya pada sparse upcycling.

Pada **bedah router terlatih** setelah kompresi pool dari $N$ menjadi $K$ pakar, operasi terhadap baris-baris $W_r$ berbeda antara penghapusan dan penggabungan. Pada pemangkasan murni, baris pakar yang dihapus $i \in P$ dipotong dari matriks $W_r$ (dengan mematuhi aturan skala yang dijelaskan pada bab 4.2). Namun, saat menggabungkan klaster $G_1, \dots, G_K$, massa probabilitas pakar gabungan $j$ harus sama dengan jumlah probabilitas seluruh pakar yang tergabung di dalamnya $q_j(h) = \sum_{i \in G_j} p_i^{\text{surv}}(h)$, yang dalam ruang logit bersesuaian dengan fungsi nonlinear $\tilde{l}_j(h) = \log \sum_{i \in G_j} \exp(w_i^\top h)$ dan tidak dapat direproduksi melalui perata-rataan baris router secara sederhana. Dalam algoritma `PRIME`, matriks router linear terkompresi $W'_r \in \mathbb{R}^{K \times d}$ direkonstruksi secara offline dalam bentuk tertutup melalui regresi ridge atas keadaan tersembunyi kalibrasi $H \in \mathbb{R}^{T \times d}$ dan logit kelompok target $\tilde{Z} \in \mathbb{R}^{T \times K}$ tanpa backpropagation, dengan tetap mempertahankan format standar matriks router pada checkpoint Hugging Face:

$W'_r = \arg\min_{W \in \mathbb{R}^{K \times d}} \|H W^\top - \tilde{Z}\|_F^2 + \lambda_r \|W\|_F^2 = \tilde{Z}^\top H \left(H^\top H + \lambda_r I_d\right)^{-1}$ Masalah nonlinearitas serupa muncul saat menggabungkan beberapa model MoE hasil fine-tuning (`Weight Averaging`, `TIES`, `DARE`, `WUDI`, `Fisher`, `RegMean`), di mana interpolasi linear matriks router $W_1, \dots, W_D$ merusak logika pemilihan pakar (*routing breakdown*). Metode **kalibrasi Hessian router (`HARC`, pracetak `arXiv:2606.03391`)** meminimalkan jumlah divergensi KL ekspektasian $\sum_{i=1}^D \mathbb{E}_{x \sim \mathcal{D}_i}[\operatorname{KL}(r_i(x) \parallel r_m(x; W_m))]$, mengaproksimasinya dengan bentuk kuadratik Taylor menggunakan matriks informasi Fisher empiris $\Sigma_i = \mathbb{E}_{x \sim \mathcal{D}_i}[H_i \otimes (x x^\top)]$ dan regularisasi diagonal defisit peringkat $\Sigma_{\text{reg},i} = \alpha \Sigma_i + (1 - \alpha)\operatorname{diag}(\Sigma_i)$. Dengan memanfaatkan identitas perkalian Kronecker $(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(B X A^\top)$, `HARC` menyelesaikan sistem linear $\left(\sum_{i=1}^D \Sigma_{\text{reg},i}\right) w_m = \sum_{i=1}^D \Sigma_{\text{reg},i} w_i$ menggunakan metode gradien konjugat (CG) tanpa mematerialisasi matriks berukuran $Kd \times Kd$, sehingga menurunkan kompleksitas memori dari $\mathcal{O}(K^2 d^2)$ menjadi linear $\mathcal{O}(Kd)$ dan secara konsisten meningkatkan akurasi keenam metode penggabungan pada model matematika dan pemrograman `OLMoE`.

### 5.2. Penyeimbangan Dinamis Tanpa Auxiliary Loss: Pengendali PID, Pergeseran Mikro, dan Trajektori RL

Dalam pelatihan, upcycling, dan fine-tuning arsitektur MoE, auxiliary loss penyeimbangan klasik $\mathcal{L}_{\text{bal}} = \alpha N_r \sum_{i=1}^{N_r} f_i P_i$ (yang dilengkapi dengan penstabil magnitudo logit `router z-loss` berbobot $3.5 \times 10^{-6}$) menimbulkan konflik gradien yang tak terhindarkan dengan tugas pemodelan bahasa utama. Strategi **penyeimbangan tanpa auxiliary loss (`Auxiliary-Loss-Free Load Balancing`, ALF-LB)** yang diperkenalkan oleh Wang dkk. (`arXiv:2408.15664`) dan menjadi standar pada `DeepSeek-V3/V4`, `GLM-5`, `MiniMax-M2`, `Kimi K`, `Ling`, dan `Trinity` memindahkan pengendalian frekuensi keluar dari grafik gradien ke dalam vektor bias penyangga tak terlatih `e_score_correction_bias` $\mathbf{b} \in \mathbb{R}^{N_r}$, yang ditambahkan ke skor afinitas hanya di dalam operator $\operatorname{TopK}(s_i + b_i)$.

Dari sudut pandang teori kendali otomatis, aturan tanda dasar `DeepSeek-V3` ($\mathbf{b}^{(t+1)} = \mathbf{b}^{(t)} + \eta \operatorname{sign}(\mathbf{e}^{(t)})$, $\eta = 0.001$, dengan galat beban ternormalisasi $e_i^{(t)} = \frac{\bar{n}^{(t)} - n_i^{(t)}}{\bar{n}^{(t)}}$) merupakan pengendali integral murni dengan langkah tetap: aturan ini tidak membedakan skala galat, lambat merespons lonjakan awal, dan rentan terhadap overshoot di sekitar titik seimbang. Pada model berparameter 18.9B dengan 768 pakar (120 miliar token) pada tingkat sparsitas Top-3 dari 768, kelebihan beban puncak `MaxVio` pada metode berbasis tanda mencapai **211.19** (pada Top-5 sebesar 115.82, pada Top-10 sebesar 69.07). Pendekatan PID terpadu **`ID Balancing`** (`arXiv:2609.39137`, Oktober 2026) menggantikan langkah tanda dengan suku integral proporsional terhadap amplitudo $K_i e_i^{(t)}$ serta menambahkan suku diferensial berpagar perburukan $K_d g_i^{(t)} \Delta e_i^{(t)}$ (yang aktif hanya saat ketidakseimbangan meningkat $e_i^{(t-1)} \Delta e_i^{(t)} > 0$) dengan pemusatan rata-rata bias ke nol:

$\Delta e_i^{(t)} = e_i^{(t)} - e_i^{(t-1)}, \quad g_i^{(t)} = \mathbb{1}\!\left[e_i^{(t-1)} \Delta e_i^{(t)} > 0\right], \quad \tilde{b}_i^{(t+1)} = b_i^{(t)} + K_i e_i^{(t)} + K_d g_i^{(t)} \Delta e_i^{(t)}, \quad b_i^{(t+1)} = \tilde{b}_i^{(t+1)} - \frac{1}{N_r}\sum_{j=1}^{N_r} \tilde{b}_j^{(t+1)}$ `ID Balancing` menurunkan puncak `MaxVio` pada Top-3/768 lebih dari 13 kali lipat — dari 211.19 menjadi **15.33** (dan separuh lebih rendah dibandingkan pengendali kuantil sebesar 31.11), serta saat penskalaan model dari 18.9B menjadi **69.9B** parameter menjaga `MaxVio` tetap hampir datar (**8.36 → 7.79** dibandingkan lonjakan hingga 75.04 pada skema dasar). Pada pralatih berskala 120B (460 pakar, `arXiv:2606.07404`), stabilitas semakin ditingkatkan oleh pengendali tiga zona dengan penguatan kuadratik di luar pita beban target (`MOE_EXPERT_CAP_HI` = 0.003–0.005) dan laju pembelajaran router yang diperlambat 10–100 kali lipat dibandingkan pakar (`0.01` pada pralatih dan `0.1` pada SFT).

Masalah dinamis kedua dari ALF-LB terlokalisasi pada **lapisan dangkal transformer** (`Findings of EMNLP 2026`): akibat tingginya homogenitas representasi input, celah antar-logit router di lapisan awal sangat sempit, sehingga penerapan bias $b^t$ yang dihitung dari statistik langkah sebelumnya $t - 1$ terhadap bobot yang sudah diperbarui $W_t$ menimbulkan keterlambatan dan menyebabkan hampir **60% divergensi rute** dibandingkan bias antisipatif $b^{t+1}$. Algoritma bias ganda **`DLB` (Dual-Bias Load Balancing)** mendekomposisi bias efektif menjadi $b_{\text{eff}}^{t,m} = b_g^t + \Delta b_m^t$, memperbarui bias global $b_g^t$ sekali setiap langkah gradien, sedangkan residu mikro $\Delta b_m^t$ diperbarui secara daring setelah setiap micro-batch $m$ pada bobot $W_t$ yang tetap tanpa pass model tambahan. Sementara itu, pada tahap fine-tuning model jadi, diterapkan pengunci rute terspesialisasi: pada SFT, penjangkaran lunak logit router ke model dasar (`RPB`, `arXiv:2609.08115`, yang dinonaktifkan pada tahap evaluasi) mencegah degradasi spesialisasi dan meningkatkan akurasi pada `math20k` dari 20.61% (saat LBL diaktifkan kembali) menjadi **28.27%** serta pada `coding20k` dari 33.95% menjadi **39.59%**; pada reinforcement learning (RL), algoritma pemutaran ulang rute `R3` (yang diterapkan pada `GigaChat 4`) dan `PR2` (`arXiv:2606.03391` / registri MoE RL) mencatat pakar yang dipilih saat generasi dan memaksakan pengulangannya pada langkah pembaruan kebijakan, sehingga menghilangkan ketidaksinkronan numerik antara mesin sampling dan mesin pelatihan.

### 5.3. Kalibrasi Router Pascakompresi dan Penjadwalan Paralelisme Sistem

Dalam literatur tahun 2026, diperdebatkan secara aktif apakah setelah penghapusan atau penggabungan pakar cukup dilakukan kalibrasi terhadap parameter router saja. Di satu sisi, Hyun dan Do (`arXiv:2603.02217`) menunjukkan bahwa tumpang tindih pakar Top-8 sebelum dan sesudah kompresi menurun secara monoton seiring kedalaman jaringan, dan mengusulkan distilasi ringan `Router KD` dengan pakar yang dibekukan, serta mencatat kegunaannya yang lebih tinggi pada model berbutir halus (`Qwen3-30B-A3B-Instruct`) dibandingkan model berbutir kasar (`Mixtral-8x7B-Instruct`). Di sisi lain, dekomposisi ketat residu keluaran dan studi berskala besar yang dinormalisasi terhadap sumber daya pada 28 tolok ukur dan 12 konfigurasi kompresi (EMNLP 2026) menjelaskan batas fundamental dari penyetelan router semata. Jika $S$ dan $S'$ adalah himpunan Top-$k$ aktif dari lapisan asli dan terkompresi, $T = S \cap S'$ adalah irisannya, $D = S \setminus S'$ adalah pakar yang hilang, dan $R = S' \setminus S$ adalah pakar pengganti, maka galat lapisan terpecah menjadi dua suku:

$y_{\text{orig}}(x) - y_{\text{pruned}}^{\text{common}}(x) = \underbrace{\sum_{i \in T} \left(\tilde{g}_i^{o,S}(x) - \tilde{g}_i^{p,S'}(x)\right) E_i(x)}_{e_{\text{route}}^p \;\text{(pergeseran bobot pencampuran)}} + \underbrace{\sum_{i \in D} \tilde{g}_i^{o,S}(x) E_i(x) - \sum_{j \in R} \tilde{g}_j^{p,S'}(x) E_j(x)}_{e_{\text{path}}^p \;\text{(distorsi jalur pakar)}}$ Pelatihan router saja (`Router-Only FT`, `Router-Only KD`, `DRLM`) mengurangi $e_{\text{route}}^p$ dan menggeser batas pemilihan, namun dengan matriks pakar yang dibekukan tidak mampu mengompensasi $e_{\text{path}}^p$, sehingga pada anggaran 1024 contoh `C4` hanya memberikan **+0.13 poin persentase** (`Router-Only FT`), **+0.08 poin persentase** (`Router-Only KD`), dan **-0.08 poin persentase** (`DRLM`). Pada anggaran yang sama, fine-tuning bahasa standar atas seluruh parameter yang tersisa tanpa guru (`Full FT`) memulihkan **+2.78 poin persentase** dalam 0.213 jam-GPU efektif dan 93.7 GiB·jam memori (dan pada 3000 contoh `C4` selama 1 epoch — **+3.49 poin persentase**, menutup **37.3%** kerugian kompresi, termasuk **+9.2 poin persentase** pada rantai penalaran CoT dan **+4.6 poin persentase** pada MCQA), mengungguli distilasi daring dengan guru `Full KD` (+1.77 poin persentase pada 177.2 GiB·jam) serta mempertahankan pemeringkatan strategi saat domain kalibrasi diganti ke `OpenR1-Math` (korelasi Spearman 0.973).

Dalam sistem pelatihan dan serving produksi (`NVIDIA Megatron-Core v0.15`, `DeepSpeed-MoE`, `vLLM`), kerja router terintegrasi dengan empat mekanisme sistem. Pertama, saat menggunakan faktor kapasitas pakar yang ketat $\text{capacity} = \frac{\text{num\_tokens\_per\_rank} \times \text{topk} \times \text{capacity\_factor}}{\text{num\_experts}}$, pembuangan token yang meluap dilakukan sebelum pertukaran antarprosesor menggunakan kebijakan probabilitas minimum `--moe-token-drop-policy probs`, namun bagi arsitektur berbutir halus modern, standarnya adalah **penjadwalan tanpa kehilangan (dropless MoE)** melalui backend `DeepEP` (komunikasi lintas-node dengan penghapusan duplikat token) dan `HybridEP` (di dalam domain Multi-Node NVLink) dengan penggabungan permutasi `--moe-permute-fusion` dan tumpang-tindih komputasi pakar bersama dengan komunikasi `All-to-All` (`--moe-shared-expert-overlap`). Kedua, teknologi **pelipatan paralelisme (`MoE Parallel Folding`)** memisahkan grup paralel atensi dari grup MoE: paralelisme tensor (TP) dan konteks (CP) yang tinggi diterapkan pada atensi berkonteks panjang, sementara pakar berbutir halus (lebar 640–768, di mana overhead TP tidak menguntungkan) dieksekusi dengan `TP = 1` dalam kernel terkelompok `TEGroupedMLP` pada paralelisme pakar (EP) murni, melipat grup `CP` dan `EP` ke dalam satu domain NVLink dan menurunkan jumlah GPU minimum untuk konfigurasi `(CP=8, EP=8)` dari 64 menjadi 8 akselerator. Pada tahap inferensi di `vLLM` (v0.28.0), reduksi fisik pakar `Qwen3-30B-A3B` dari 128 menjadi 96 pada satu akselerator A800-80GB membebaskan 13.50 GiB memori bobot (dari 56.93 menjadi 43.43 GiB), yang secara otomatis dialihkan oleh manajer PagedAttention ke KV-cache (memperluasnya dari 121 968 menjadi 268 400 token, 2.20×) serta mempercepat generasi end-to-end hingga **1.74 kali**.

## Lampiran A. Diagram Arsitektural-Analitis dan Matriks Pengambilan Keputusan

Di bawah ini disajikan diagram multidomain profil akurasi saat pemangkasan model overdispersi `gpt-oss-20B` (yang mengilustrasikan divergensi antara perpleksitas dan pemeliharaan kompetensi sempit), serta matriks rekayasa ringkas untuk pemilihan mekanisme sesuai batasan target.

Matriks ringkas keputusan rekayasa di bawah ini memetakan skenario praktis transformasi MoE dengan mekanisme seleksi, sinkronisasi, dan penyetelan router yang optimal.

| Skenario Rekayasa dan Batasan | Mekanisme Seleksi / Transfer Optimal | Protokol Sinkronisasi Bobot dan Frekuensi | Penyetelan / Bedah Router | Efek yang Diharapkan dan Risiko Utama |
| --- | --- | --- | --- | --- |
| **Kompresi memori universal sebesar 25–50% tanpa fine-tuning** (MoE berbutir halus, lalu lintas campuran) | Pemangkasan `MAN`/`MSAN` (task-agnostic) + anggaran entropi per lapisan `SPARE` atau ILP `PRIME` | Kepatuhan terhadap `Trained Scale Rule` (`Keep` untuk model `Raw`, `Renorm` untuk model ternormalisasi); penjangkaran frekuensi sentroid $f_i$ | Pemotongan baris router untuk slot yang dihapus; untuk klaster gabungan — rekonstruksi ridge `LogSumExp` (`PRIME`) | -23.7% VRAM bobot, 2.20× KV-cache, 1.74× throughput di vLLM; risiko: pelanggaran aturan skala menjatuhkan PPL lebih dari 10 000 kali lipat. |
| **Kompresi ekstrem sebesar 60–75%** (kode, matematika, penalaran CoT) | Relaksasi kontinu `OptEP` + pembaruan bobot per lapisan `EWU` atau `DPMA` | Penghitungan ulang aktivasi per lapisan secara sekuensial (`Sequential`); pada 75% dalam 2/4-bit — pengembalian 2 pakar/lapisan + adaptor peringkat-8 | Pembekuan router pada `EWU` atau `Full FT` pada 1024–3000 contoh (`C4`) dengan mempertahankan skala gate | Mempertahankan 90.2–97.0% akurasi pada `MATH-500`; risiko: tanpa adaptor pada pemangkasan 75% muncul siklus CoT kata demi kata. |
| **Pemangkasan model overdispersi** (dilatih dengan $\lambda_{\text{aux}} \ge 0.1$ tinggi, entropi >80%) | Redistribusi skor domain minimaks `MESA` pada kalibrasi multidomain | Penghindaran orientasi pada perpleksitas `WikiText-2` (PPL tidak berkorelasi dengan akurasi); pelestarian normalisasi terlatih | Penghapusan statis baris router yang terpangkas tanpa fine-tuning gradien | Perlindungan seluruh domain (`GPQA` 65.48%, `GSM8K` 92.87%); risiko: metrik global menjatuhkan sains sekitar ~18 poin persentase. |
| **Perakitan MoE tunggal dari beberapa model padat domain dengan lebar yang sama** | `MixtureKit BTX` (donor dekat dari satu basis yang sama) atau `BTS` (donor jauh yang dibekukan) | Penggabungan lapisan atensi dan embedding melalui `DARE` atau `TIES` alih-alih rata-rata sederhana (+6.9–9.7% akurasi) | Tanpa pelatihan: `mergekit-moe` `hidden` (selisih $L_2$ prompt, kontrol $\operatorname{cond}(W_r) \le 5$); saat penggabungan MoE — `HARC` CG | Konsolidasi keterampilan tanpa pralatih penuh; risiko: prompt kolinear ($\operatorname{cond} > 5$) menyebabkan degenerasi gate. |
| **Konversi MoE → Model Padat** (untuk edge/NPU tanpa perutean dinamis) | Seleksi murni top-$k$ pakar berdasarkan `DO-ACP` ($\log\det$ matriks Gram) tanpa perata-rataan bobot | Konkatenasi menjadi $d_{\text{dense}} = k \cdot d_{\text{expert}}$ + penskalaan matriks $W_{\text{down}}$ mengikuti skala gate rata-rata guru | Penghapusan penuh router; distilasi KL langsung dari guru MoE pada ~4 miliar token | +6.3 poin persentase akurasi dan pelatihan 1.6× lebih cepat daripada pemangkasan padat `Minitron`. |
| **Transfer lintas-arsitektur pakar / vektor tugas** ($d_A \neq d_B$, $L_A \neq L_B$, aktivasi berbeda) | Transportasi Procrustes semiortogonal `THESEUS` (untuk $\tau_A$) atau `BDC-Merge` dua tingkat / OT | SVD tipis kovarians silang aktivasi berpasangan (`P1`/`P2`, pelestarian norma saat $d_A \le d_B$); penskalaan $\kappa \approx 1.702$ untuk GELU↔SiLU | Audit pertukaran dengan donor asing (*wrong-task swap*); saat implantasi ke MoE — gate nol `Gate-FP` + adaptasi singkat | Transfer yang tepat antar lebar dan kedalaman; risiko: transfer `P0` statis tanpa aktivasi tidak membawa sinyal donor. |
| **Pralatih / Upcycling pool besar** (128–768 pakar, perlindungan dari kolaps dan kelebihan beban EP) | Segmentasi pecahan + `Virtual Group Init` (untuk Dense→MoE) atau `Expert Upcycling` berbasis gradien | Skor afinitas sigmoid + `router z-loss` ($3.5 \times 10^{-6}$) + `Parameter Penalty` pada ukuran pakar yang berbeda | Penyangga `e_score_correction_bias`: `ID Balancing` (PID dengan gerbang perburukan) + bias mikro dalam-langkah `DLB` + `R3` pada RL | Penurunan puncak `MaxVio` dari 211.19 menjadi 15.33 tanpa gangguan gradien terhadap tujuan pemodelan bahasa utama. |
## Lampiran B. Tabel Ringkasan Benchmark Terverifikasi (2024–2026)

Semua hasil numerik pada tabel di bawah ini disajikan secara ketat sesuai protokol eksperimental primer dari masing-masing penelitian.

### B.1. Pemangkasan Agresif Model Berbutir Halus (`OptEP + EWU` dan `PRIME`)

Tabel pertama menyajikan hasil kompresi `Qwen3-30B-A3B` (128 pakar per lapisan, Top-8; metrik model penuh: `MATH-500` = **96.40 ± 0.12%**, `LiveCodeBench v4–v5` = **60.57 ± 0.45%**) pada tiga seed kalibrasi (rata-rata ± galat baku).

| Metode Kompresi | MATH-500: s = 32 (75% dihapus) | MATH-500: s = 48 (62.5% dihapus) | MATH-500: s = 64 (50% dihapus) | LiveCodeBench: s = 48 (62.5% dihapus) | LiveCodeBench: s = 64 (50% dihapus) | LiveCodeBench: s = 96 (25% dihapus) |
| --- | --- | --- | --- | --- | --- | --- |
| **Random (Acak)** | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| **Frequency (Frekuensi)** | 1.40 ± 0.12 | 19.27 ± 4.48 | 66.33 ± 7.80 | 0.00 ± 0.00 | 1.87 ± 0.43 | 61.44 ± 0.25 |
| **M-SMoE (Penggabungan dengan Penyelarasan)** | 1.33 ± 0.29 | 1.00 ± 0.31 | 1.07 ± 0.41 | 0.00 ± 0.00 | 0.00 ± 0.00 | 59.83 ± 0.90 |
| **EASY-EP (Berbobot Demo)** | 31.73 ± 4.68 | 93.73 ± 0.13 | 94.60 ± 0.40 | 17.54 ± 1.92 | 54.73 ± 0.97 | 61.07 ± 0.69 |
| **REAP (Gerbang × Norma Aktivasi)** | 76.07 ± 3.21 | 91.93 ± 0.58 | 94.73 ± 0.24 | 38.43 ± 1.68 | 52.49 ± 0.76 | 59.83 ± 1.06 |
| **OptEP (uw, relaksasi kontinu)** | 88.40 ± 0.50 | 93.40 ± 0.20 | 94.67 ± 0.29 | 50.50 ± 1.63 | 56.22 ± 0.82 | 60.57 ± 1.19 |
| **OptEP (w, berbobot langka)** | 83.47 ± 1.44 | 93.53 ± 0.55 | 95.47 ± 0.35 | 48.88 ± 0.37 | 54.60 ± 1.96 | **61.44 ± 1.43** |
| **OptEP (uw) + EWU (pembaruan bobot)** | **90.20 ± 0.53** | 93.27 ± 0.58 | 95.33 ± 0.41 | 52.11 ± 1.86 | **57.71 ± 0.25** | 60.70 ± 0.33 |
| **OptEP (w) + EWU (pembaruan bobot)** | 87.40 ± 2.10 | **94.40 ± 0.12** | **96.13 ± 0.07** | **53.48 ± 0.69** | 56.59 ± 1.32 | 61.19 ± 0.75 |

   Penskalaan pemangkasan-penggabungan terpadu `PRIME` ke model `Qwen3.5-122B-A10B` (256 pakar per lapisan; total waktu kompresi pada NVIDIA A800 adalah 15.5 menit: pelacakan rute 295 dtk, pengumpulan keluaran 303 dtk, matriks jarak 46 dtk, pemecah ILP 288 dtk masing-masing 6.0 dtk/lapisan, penggabungan bobot 0.72 dtk; untuk `Qwen3-30B-A3B` total waktunya adalah 3.5 menit):

| Pakar Dipertahankan (K) | Metode | BoolQ / MMLU / OBQA / RTE (%) | MC Avg (%) | LongBench (%) | HumanEval / MBPP (%) | Coding Avg (%) | GSM8K (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **256 (0% kompresi)** | **Original** | 90.18 / 86.70 / 45.80 / 85.56 | **77.06** | **54.25** | 92.68 / 90.74 | **91.71** | **93.48** |
| **192 (25% kompresi)** | HC-SMoE | 86.33 / 85.53 / 46.40 / 78.70 | 74.24 | **53.88** | 80.49 / 78.57 | 79.53 | **92.80** |
| **192 (25% kompresi)** | REAP | 87.77 / 76.47 / 44.00 / 80.87 | 72.28 | 37.75 | 90.24 / 90.48 | 90.36 | 90.75 |
| **192 (25% kompresi)** | **PRIME** | 88.78 / 84.50 / 46.40 / 84.84 | **76.13** | 53.38 | 92.07 / 89.42 | **90.75** | 92.34 |
| **160 (37.5% kompresi)** | HC-SMoE | 74.25 / 75.89 / 43.80 / 71.48 | 66.36 | 46.50 | 39.63 / 71.43 | 55.53 | 88.93 |
| **160 (37.5% kompresi)** | REAP | 82.91 / 66.49 / 40.00 / 79.06 | 67.12 | 35.38 | 85.37 / 82.28 | 83.83 | 88.40 |
| **160 (37.5% kompresi)** | **PRIME** | 78.96 / 75.57 / 42.20 / 83.39 | **70.03** | **49.75** | 86.59 / 85.19 | **85.89** | **90.45** |
| **144 (43.75% kompresi)** | HC-SMoE | 71.19 / 68.64 / 42.60 / 70.04 | 63.12 | 45.00 | 34.76 / 59.79 | 47.28 | **85.44** |
| **144 (43.75% kompresi)** | REAP | 81.65 / 60.42 / 35.00 / 84.12 | 65.30 | 30.75 | 84.15 / 79.89 | 82.02 | 81.96 |
| **144 (43.75% kompresi)** | **PRIME** | 69.79 / 71.85 / 41.00 / 85.56 | **67.05** | **46.63** | 82.93 / 83.07 | **83.00** | 85.06 |

   
### B.2. Penggabungan Per Elemen (`PuzzleMoE`), Delta-SVD (`D²-MoE`), dan Pemangkasan Overdispersi (`MESA`)

Perbandingan metode kompresi tanpa pelatihan pada `Mixtral-8x7B-v0.1` berbutir kasar dan `DeepSeek-MoE-16B` berbutir halus, serta metrik konsumsi VRAM dan kecepatan generasi dekomposisi delta `$D^2$-MoE` (ukuran batch 64):

| Model dan Metode | Sparsitas / Kompresi | WikiText-2 PPL (↓) | ARC-c (%) | ARC-e (%) | HellaSwag (%) | WinoGrande (%) | MMLU (%) | Rata-rata / Kecepatan |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B: Vanilla** | 0% (47B) | 3.84 | 56.7 | 84.1 | 64.9 | 77.2 | 67.9 | **74.1%** |
| **Mixtral-8x7B: NAEE** | 25% / 50% | 5.01 / 6.49 | 52.0 / 48.1 | 82.0 / 78.5 | 61.9 / 57.8 | 75.1 / 73.0 | 58.1 / 47.3 | 70.6% / 66.4% |
| **Mixtral-8x7B: HC-SMoE** | 25% / 50% | 5.31 / 7.65 | 50.3 / 41.1 | 79.3 / 72.0 | 61.3 / 55.5 | 75.4 / 72.1 | 59.4 / 49.0 | 70.2% / 63.8% |
| **Mixtral-8x7B: Sub-MoE** | 25% / 50% | 5.16 / 6.97 | 49.0 / 45.0 | 80.0 / 75.0 | 62.0 / 57.0 | 75.0 / 72.0 | 59.0 / 48.0 | — |
| **Mixtral-8x7B: PuzzleMoE** | 25% / 50% | **4.10 / 4.36** | **55.3 / 53.8** | **83.2 / 82.4** | **64.2 / 63.3** | **75.5 / 75.8** | **66.8 / 65.7** | **73.2% / 72.6%** |
| **Mixtral-8x7B: D²-MoE** | 60% (18.68B, 34.8 GB) | 6.35 | — | — | — | — | — | **277.72 tok/dtk** (481 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 70% (14.01B, 26.1 GB) | 8.15 | — | — | — | — | — | **300.33 tok/dtk** (386 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 80% (9.33B, 17.3 GB) | 12.95 | — | — | — | — | — | **313.29 tok/dtk** (290 TFLOPs) |
| **DeepSeek-MoE-16B: Vanilla** | 0% (16B) | 6.51 | 44.6 | 75.9 | 58.1 | 70.1 | 37.8 | **62.6%** |
| **DeepSeek-MoE-16B: HC-SMoE** | 25% / 50% | 24.48 / 89.94 | 36.7 / 22.3 | 65.1 / 41.9 | 44.3 / 31.2 | 65.7 / 55.3 | 24.5 / 23.0 | 53.7% / 42.6% |
| **DeepSeek-MoE-16B: Sub-MoE** | 25% / 50% | 8.48 / 13.71 | 40.0 / 32.0 | 72.0 / 63.0 | 54.0 / 44.0 | 70.0 / 65.0 | 27.0 / 22.0 | — |
| **DeepSeek-MoE-16B: PuzzleMoE** | 25% / 50% | **6.68 / 6.88** | **44.0 / 43.0** | **75.7 / 75.2** | **57.2 / 56.3** | **70.6 / 70.3** | **37.2 / 36.9** | **62.4% / 62.1%** |

   Tabel lengkap di 11 benchmark untuk model overdispersi `gpt-oss-20B` saat menghapus 25% pakar (32 → 24 pakar per lapisan, rata-rata dan IK 95% pada 5 seed):

| Metode (r = 0.25) | AIME'25 | GSM8K | GPQA | ARC-C | ARC-E | OBQA | PIQA | MMLU | MMLU-Pro | WinoGr. | IFEval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Unpruned Baseline** | 76.67 ± 3.27 | 88.86 ± 0.38 | 64.47 ± 1.46 | 95.30 ± 0.27 | 98.32 ± 0.15 | 92.99 ± 0.45 | 83.34 ± 0.36 | 84.01 ± 0.10 | 72.51 ± 0.22 | 76.78 ± 1.04 | 91.67 ± 0.67 |
| **MESA (Minimax)** | 63.33 ± 6.06 | **92.87 ± 0.45** | **65.48 ± 4.2** | 92.66 ± 0.8 | 97.60 ± 0.3 | 90.38 ± 1.2 | **80.73 ± 1.5** | 79.51 ± 0.6 | **67.25 ± 0.9** | 69.59 ± 2.1 | 89.92 ± 1.1 |
| **REAP** | **73.33 ± 9.7** | 89.31 ± 1.8 | 47.72 ± 5.6 | 91.63 ± 1.0 | 95.03 ± 0.7 | **92.18 ± 1.0** | 74.90 ± 2.0 | 77.36 ± 0.8 | 64.27 ± 1.2 | **78.44 ± 2.4** | **90.88 ± 0.9** |
| **RM-Uniform** | 46.67 ± 8.5 | 83.24 ± 1.5 | 56.85 ± 5.1 | 94.36 ± 0.6 | 97.56 ± 0.4 | **92.18 ± 0.9** | 74.85 ± 1.8 | **80.31 ± 0.5** | 66.32 ± 0.8 | 69.27 ± 2.3 | 86.07 ± 1.4 |
| **EvoESAP** | 56.67 ± 8.0 | 78.32 ± 2.0 | 44.16 ± 4.5 | **94.96 ± 0.6** | **97.64 ± 0.3** | 89.18 ± 1.1 | 80.40 ± 1.5 | 80.15 ± 0.5 | 66.69 ± 0.9 | 65.88 ± 2.5 | 74.07 ± 1.3 |
| **Random Pruning** | 33.33 ± 7.2 | 78.54 ± 2.3 | 49.75 ± 4.8 | 90.01 ± 1.2 | 96.46 ± 0.5 | 86.97 ± 1.5 | 78.61 ± 1.6 | 74.76 ± 0.9 | 56.06 ± 1.3 | 72.91 ± 2.8 | 89.68 ± 1.2 |

   
### B.3. Konversi `MoE-to-Dense`, Kalibrasi Router Hessian (`HARC`), dan Aturan Skala Terlatih

Kualitas inisialisasi model siswa padat ~3.4B parameter dari guru `Qwen3-30B-A3B` sebelum tahap distilasi (guru dasar `Qwen3-30B-A3B` = 79.65%, guru padat `Qwen3-32B` = 81.14%):

| Konfigurasi Ekstraksi ke Model Padat | WinoGrande (%) | HellaSwag (%) | ARC-E (%) | ARC-C (%) | MMLU (%) | Rata-rata (%) |
| --- | --- | --- | --- | --- | --- | --- |
| **DO-ACP, K = 8 (pemangkasan murni tanpa penggabungan)** | **57.0** | **41.1** | **57.4** | **29.9** | **31.7** | **43.41** |
| **Pemangkasan padat iteratif D2D (jadwal terbaik)** | 52.9 | 36.8 | 55.6 | 28.7 | 27.0 | 40.20 |
| **SF × OC (frekuensi + pengklasteran keluaran HC-SMoE)** | 53.1 | 33.1 | 49.3 | 24.7 | 27.3 | 37.52 |
| **SF × AB (frekuensi + penggabungan jangkar MC-SMoE)** | 52.2 | 31.6 | 47.1 | 23.1 | 27.5 | 36.31 |
| **Pemangkasan padat satu langkah D2D (Qwen3-32B → 3.4B)** | 51.7 | 27.7 | 38.9 | 22.4 | 25.7 | 33.28 |
| **FFN Acak + atensi guru / Random Penuh** | 53.4 / 51.2 | 28.0 / 25.3 | 34.7 / 28.9 | 22.2 / 22.4 | 25.2 / 23.0 | 32.70 / 30.15 |

   Kalibrasi router dengan metode `HARC` saat menggabungkan model matematika dan kode `OLMoE` tanpa pelatihan gradien pada pakar:

| Algoritme Penggabungan Pakar | GSM8K (%) | MATH500 (%) | Math Avg (%) | HumanEval+ (%) | MBPP+ (%) | Code Avg (%) | Overall (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Donor individual (batas atas)** | 69.20 | 17.53 | 43.37 | 33.50 | 39.95 | 36.73 | 40.05 |
| **Weight Averaging (tanpa HARC / + HARC)** | 65.53 / 65.54 | 16.86 / 16.64 | 41.20 / 41.09 | 20.27 / 20.73 | 35.07 / 36.82 | 27.67 / **28.78** | 34.43 / **34.93** |
| **Fisher Merging (tanpa HARC / + HARC)** | 67.23 / 66.87 | **18.35** / 17.51 | 42.79 / 42.19 | 19.70 / 20.39 | 34.85 / 36.03 | 27.28 / **28.21** | 35.03 / **35.20** |
| **TIES-Merging (tanpa HARC / + HARC)** | 66.40 / 67.07 | 15.75 / 16.48 | 41.08 / **41.78** | 26.45 / 27.29 | 35.93 / 35.83 | 31.19 / **31.56** | 36.13 / **36.67** |
| **DARE (tanpa HARC / + HARC)** | 65.34 / 65.58 | 14.98 / 15.05 | 40.16 / **40.32** | 29.57 / **31.36** | 36.77 / 36.82 | 33.17 / **34.09** | 36.67 / **37.20** |
| **RegMean (tanpa HARC / + HARC)** | 70.48 / **70.76** | 16.80 / 17.41 | 43.64 / **44.09** | 24.47 / 25.11 | 36.81 / 37.04 | 30.64 / **31.08** | 37.14 / **37.58** |
| **WUDI-Merging (tanpa HARC / + HARC)** | 69.45 / 70.06 | 17.43 / 17.96 | 43.44 / **44.01** | 28.73 / 29.61 | 36.72 / **38.19** | 32.73 / **33.90** | 38.08 / **38.96** |

   Verifikasi aturan skala terlatih (`Trained Scale Rule`: `Keep` — mempertahankan skala awal yang tidak dinormalisasi vs. `Renorm` — renormalisasi paksa atas pakar yang bertahan) serta proporsi pemulihan kerugian log-perpleksitas relatif terhadap konstanta `MoNE` pada pemangkasan 50%:

| Model (Mode Pelatihan Router) | Keunggulan Skala Terlatih @25% (poin %) | Keunggulan Skala Terlatih @50% (poin %) | Keunggulan Skala Terlatih @75% (poin %) | Pemulihan log-PPL (C4 / Zyda-2): Tilt (r = 32) | Pemulihan log-PPL (C4 / Zyda-2): Reroute (Trained) |
| --- | --- | --- | --- | --- | --- |
| **OLMoE** (dilatih TANPA renormalisasi → `Keep` lebih baik) | **+4.50** | **+3.39** | **+3.09** | 23.7% / 22.3% | 12.4% / 9.3% (Neuron 1x: **28.0% / 26.6%**) |
| **DeepSeek-V2-Lite** (TANPA renormalisasi → `Keep` lebih baik) | **+0.79** | **+4.67** | **+8.47** | 13.9% / 14.1% | **29.8% / 27.2%** |
| **Moonlight** (DENGAN renormalisasi sigmoid → `Renorm` lebih baik) | -0.17 | **+1.68** | **+1.60** | **33.8% / 31.5%** | 18.1% / 15.2% |
| **Granite** (DENGAN renormalisasi Softmax → `Renorm` lebih baik) | **+0.28** | **+2.08** | **+0.27** | Mengungguli `MoNE` pada semua rasio | Perutean ulang dasar |

   
### B.4. Sistem MoE Hibrida dan Multibahasa Unggulan dari Korpus PBB (2025–2026)

Metrik arsitektur hibrida terbuka `GigaChat 4 708B` (41B parameter aktif, 256+1 pakar, mode `Reasoning`) dibandingkan dengan model MoE unggulan terkemuka tahun 2026 menurut publikasi teknis pengembang Sber, serta hasil sistem terspesialisasi dari karya ilmiah peer-reviewed dalam bahasa Prancis, Spanyol, dan Arab/Inggris:

| Benchmark / Metrik | GigaChat 4 708B (RU, laporan Sber) | DeepSeek V4.1 Flash 1017 (ZH) | GLM 5.3 (ZH) | Mistral Large 4 1T-A52B (FR/EU) | Hasil MoE Terspesialisasi Korpus PBB |
| --- | --- | --- | --- | --- | --- |
| **AIME 2025 (matematika, %)** | 93.33 (Instant: 68.75) | **97.60** | 93.13 | 97.08 | `NeuronMoE` (EACL 2026, Rabat): **-41.7%...-50.0%** pakar pada Llama-3.2-3B / Qwen-1.5 dengan selisih MMLU hanya 0.1–0.4%. |
| **GPQA Diamond (sains, %)** | 82.83 | **90.91** | 90.40 | 87.37 | `GZSL-MoE` (HAL Prancis, 8 pakar, Top-2): peningkatan mIoU pada kelas 3D LiDAR tak terlihat dari 12.2% (`3DGenZ`) menjadi **24.1%** (mIoU total **38.5%**). |
| **LiveCodeBench v6 (kode, %)** | 88.82 | **90.14** | 82.67 | 84.64 | `MoECORN` (SEPLN 2026 Spanyol, 10 encoder termasuk `BSC-LT/ModernBERT`, 509 rb param., 23 mdtk/langkah pada CPU): Micro-F1 **0.59**, Macro-F1 **0.57**. |
| **SWE-bench Verified (%)** | 80.89 | 79.40 | **86.67** | 79.60 | Kuantisasi ISP RAS (Poymanov, 2026): Hessian dengan bobot router $G_i(x)$ + INT2/INT3 mengompresi `Qwen3-30B-A3B` dan `Mixtral` hingga **2.8 bit**. |
| **Function Calling FCLv4 (%)** | **79.55** (37B: 72.00) | 72.18 | 68.29 | 70.68 | `GigaChat 4` IFBench (kepatuhan instruksi): **80.33%** dibandingkan 75.67% pada DeepSeek V4.1, 71.00% pada Mistral Large 4, dan 55.67% pada GLM 5.3. |
| **GraphWalks (konteks 1M, %)** | 74.92 | **79.09** | 78.35 | 78.45 | `Terminal-Bench 2.1`: GigaChat 4 708B — 69.66% (37B — 39.33%), GLM 5.3 — **88.70%**, DeepSeek V4.1 — 87.64%, Mistral Large 4 — 83.33%. |
## Lampiran C. Daftar Kode Referensi dan Konfigurasi

Berikut disajikan implementasi yang mandiri dan konsisten secara dimensi tensor untuk mekanisme utama dalam bahasa Python (PyTorch / NumPy / SciPy), serta konfigurasi deklaratif untuk pembangunan (build) dan pelatihan terdistribusi.

### Listing C.1. Blok MoE Berbutir Halus dengan Router Kelompok Sigmoid, Penyangga Bias, dan Penyeimbangan PID (`ID Balancing`)

Implementasi ini menggabungkan arsitektur router tingkat industri dari repositori Hugging Face `Transformers` (`Glm5NextTextTopkRouter`, `MiniMaxM2TopKRouter`, `MixtralExperts`) dengan algoritma kendali PID tanpa penalti terhadap bias `ID Balancing` (`arXiv:2609.39137`).

Python
```
import torch
import torch.nn as nn
import torch.nn.functional as F

class SigmoidGroupTopKRouter(nn.Module):
    """
    Router generasi DeepSeek-V3 / GLM-5 / MiniMax-M2:
    sigmoid independen + buffer e_score_correction_bias yang tidak dilatih hanya untuk pemilihan Top-K +
    penyaringan kelompok node + pembaruan bias penyeimbangan ID-PID.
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
        assert num_experts % num_groups == 0, "num_experts harus habis dibagi oleh num_groups"
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_groups = num_groups
        self.topk_groups = topk_groups
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor

        # Bobot sentroid router disimpan dalam FP32 untuk stabilitas numerik
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_dim, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=hidden_dim ** -0.5)

        # Buffer non-terlatih untuk bias pemilihan dan galat beban sebelumnya bagi pengendali ID-PID
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("prev_load_error", torch.zeros(num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states: (B, S, D) -> (N, D), dengan N = B * S
        flat_x = hidden_states.reshape(-1, self.hidden_dim).to(torch.float32)
        router_logits = F.linear(flat_x, self.weight)  # (N, E)

        # 1. Afinitas sigmoid independen pada interval (0, 1)
        scores = torch.sigmoid(router_logits)  # (N, E)

        # 2. Penambahan bias penyeimbangan KHUSUS untuk operator pemilihan diskret
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)  # (N, E)

        # 3. Perutean terbatas kelompok (jumlah top-2 kandidat di dalam setiap kelompok)
        experts_per_group = self.num_experts // self.num_groups
        grouped = scores_for_choice.view(-1, self.num_groups, experts_per_group)
        group_scores = grouped.topk(k=min(2, experts_per_group), dim=-1).values.sum(dim=-1)  # (N, G)
        top_group_idx = torch.topk(group_scores, k=self.topk_groups, dim=-1, sorted=False).indices

        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, top_group_idx, True)
        score_mask = group_mask.unsqueeze(-1).expand(-1, self.num_groups, experts_per_group).reshape(-1, self.num_experts)
        masked_choice_scores = scores_for_choice.masked_fill(~score_mask, float("-inf"))

        # 4. Pemilihan indeks Top-K akhir dan pengumpulan bobot sigmoid TANPA BIAS
        topk_indices = torch.topk(masked_choice_scores, k=self.top_k, dim=-1, sorted=False).indices  # (N, K)
        topk_weights = scores.gather(1, topk_indices)  # (N, K)

        # 5. Renormalisasi opsional dan perkalian dengan skala terlatih c
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = (topk_weights * self.routed_scaling_factor).to(hidden_states.dtype)

        return router_logits, topk_weights, topk_indices

    @torch.no_grad()
    def step_id_pid_bias(self, topk_indices: torch.Tensor, k_i: float = 0.015, k_d: float = 0.010):
        """
        Pembaruan e_score_correction_bias pada akhir langkah optimasi (ID Balancing):
        memperhitungkan magnitudo ketimpangan (K_i * e_i) dan turunan bergerbang dari pemburukan (K_d * g_i * delta_e_i).
        Mengembalikan metrik MaxVio (kelebihan beban) dan MinVio (kekurangan beban).
        """
        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts).to(torch.float32)
        # Pada pelatihan terdistribusi (EP/DP), di sini dipanggil dist.all_reduce(counts, op=ReduceOp.SUM)
        mean_load = counts.mean().clamp_min(1e-8)

        # Galat negatif e_i < 0 berarti kelebihan beban, galat positif e_i > 0 berarti kekurangan beban
        err = (mean_load - counts) / mean_load
        delta_err = err - self.prev_load_error
        worsening_gate = ((self.prev_load_error * delta_err) > 0.0).to(torch.float32)

        updated_bias = self.e_score_correction_bias + k_i * err + k_d * worsening_gate * delta_err
        # Pemusatan ke rata-rata nol menghilangkan pergeseran bias tanpa mengubah peringkat Top-K
        self.e_score_correction_bias.copy_(updated_bias - updated_bias.mean())
        self.prev_load_error.copy_(err)

        max_vio = ((counts - mean_load) / mean_load).max().item()
        min_vio = ((mean_load - counts) / mean_load).max().item()
        return max_vio, min_vio

class FineGrainedSwiGLUMoEBlock(nn.Module):
    """Kumpulan tensor 3D pakar SwiGLU yang dirutekan + pakar bersama yang selalu aktif."""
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

### Listing C.2. Pemilihan dan Pemangkasan Pakar (`REAP`, `MAN`, `DO-ACP`), Perutean Berdasarkan `Trained Scale Rule`, dan Ekstraksi `MoE-to-Dense`

Listing ini mengimplementasikan keluarga terpadu skor orde pertama $S_j(b, \alpha, \beta)$, pemilihan subset beragam D-optimal secara serakah (greedy) berdasarkan log-determinan matriks informasi Gram `DO-ACP`, perutean ulang dengan kepatuhan ketat terhadap `Trained Scale Rule`, serta perakitan blok padat `MoE-to-Dense`.

Python
```
import torch
import torch.nn.functional as F

@torch.no_grad()
def compute_first_order_scores(
    gate_weights: torch.Tensor,   # (M, E): bobot gerbang atas M token kalibrasi (0 di luar Top-K)
    expert_norms: torch.Tensor,   # (M, E): norma L2 keluaran pakar ||E_j(x_t)||_2
    b: int = 1,
    alpha: int = 1,
    beta: int = 1,
) -> torch.Tensor:
    """
    Keluarga terpadu skor kepentingan S_j(b, alpha, beta):
      - Frequency: (0, 0, 0) | SEER: (0, 1, 0) | EAN: (0, 0, 1)
      - REAP (bersyarat): (1, 1, 1) | MAN (task-agnostic): (1, 0, 1) | MSAN: (1, 0, 2)
    """
    active_mask = (gate_weights > 0).to(torch.float32)  # (M, E)
    n_routed = active_mask.sum(dim=0).clamp_min(1.0)    # (E,)
    terms = active_mask * (gate_weights.clamp_min(0.0) ** alpha) * (expert_norms.clamp_min(0.0) ** beta)
    raw_sum = terms.sum(dim=0)
    return raw_sum / (n_routed ** b)

@torch.no_grad()
def select_experts_do_acp(
    saliency_scores: torch.Tensor,  # (E,): skor ACP atau REAP
    mean_outputs: torch.Tensor,     # (E, D): vektor rata-rata keluaran pakar pada kalibrasi
    k_retain: int,
    jitter_eps: float = 1e-6,
) -> list[int]:
    """
    Pemilihan pakar D-optimal (DO-ACP, NeurIPS 2026):
    maksimisasi serakah log det(G_{S, S}) untuk matriks Gram berbobot kepentingan,
    yang secara bersamaan mengoptimalkan signifikansi individu dan keragaman timbal balik.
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
    router_logits: torch.Tensor,      # (N, E): logit awal sebelum penghapusan
    retained_indices: torch.Tensor,   # (K_ret,): indeks pakar yang bertahan (K_ret >= top_k)
    top_k: int,
    router_type: str = "softmax",     # "softmax" atau "sigmoid"
    trained_with_renorm: bool = True, # False untuk OLMoE / DeepSeek-V2-Lite; True untuk Qwen3 / Granite / Moonlight
    routed_scale_c: float = 1.0,
):
    """
    Kepatuhan ketat terhadap Trained Scale Rule saat perutean ulang setelah pemangkasan pakar.
    Mencegah ledakan perpleksitas pada model tak-ternormalisasi dan peluruhan pada model ternormalisasi.
    """
    if router_type == "softmax":
        full_scores = F.softmax(router_logits.float(), dim=-1)
    else:
        full_scores = torch.sigmoid(router_logits.float())

    # Pilih Top-K hanya di antara pakar yang bertahan R
    surv_scores = full_scores.index_select(dim=-1, index=retained_indices)  # (N, K_ret)
    top_vals, local_idx = torch.topk(surv_scores, k=top_k, dim=-1)          # (N, top_k)
    global_idx = retained_indices[local_idx]

    if trained_with_renorm:
        # Mode Renorm: normalisasi secara eksklusif terhadap himpunan aktif baru yang bertahan S
        gates = routed_scale_c * (top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-20))
    else:
        # Mode Keep (Raw): pertahankan probabilitas p_j tak-ternormalisasi dari bank awal
        gates = top_vals

    return gates, global_idx

@torch.no_grad()
def extract_moe_to_dense_ffn(
    w_gate_all: torch.Tensor,       # (E, d_exp, D)
    w_up_all: torch.Tensor,         # (E, d_exp, D)
    w_down_all: torch.Tensor,       # (E, D, d_exp)
    selected_experts: list[int],    # tepat k indeks yang dipilih melalui select_experts_do_acp
    mean_active_gates: torch.Tensor # (k,): rata-rata bobot gerbang aktif masing-masing dari k pakar pada model guru
):
    """
    Ekstraksi murni MoE -> Dense SwiGLU (lebar d_dense = k * d_exp) tanpa perataan bobot
    dengan penskalaan proporsional proyeksi keluaran W_down.
    """
    idx = torch.tensor(selected_experts, dtype=torch.long, device=w_gate_all.device)
    dense_w_gate = w_gate_all.index_select(0, idx).reshape(-1, w_gate_all.shape[-1]).contiguous()
    dense_w_up = w_up_all.index_select(0, idx).reshape(-1, w_up_all.shape[-1]).contiguous()

    # Skalakan blok W_down sebelum penggabungan horizontal untuk menjaga magnitudo lapisan
    scaled_downs = [
        mean_active_gates[pos] * w_down_all[exp_id]
        for pos, exp_id in enumerate(selected_experts)
    ]
    dense_w_down = torch.cat(scaled_downs, dim=-1).contiguous()  # (D, k * d_exp)
    return dense_w_gate, dense_w_up, dense_w_down
```

### Listing C.3. Sinkronisasi Bobot SwiGLU (Penyelarasan Hungarian dan Transportasi Sinkhorn) serta Rekonstruksi Router `PRIME`

Listing ini mendemonstrasikan penyelesaian masalah permutasi tiga matriks gabungan bagi neuron SwiGLU, penyelarasan lunak melalui transportasi optimal Sinkhorn–Knopp, serta rekonstruksi analitik router terkompresi melalui regresi ridge atas logit `LogSumExp` kelompok (`PRIME`).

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
    Penyelarasan permutasi sinkron pakar SwiGLU B terhadap sentroid A (Git Re-Basin + REAM).
    Bentuk: wg, wu -> (d_ff, d_model); wd -> (d_model, d_ff); act -> (M, d_ff).
    Menjaga invariansi hasil kali SiLU(x W_gate^T) * (x W_up^T).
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
    Penyelarasan lunak pakar melalui transportasi optimal Sinkhorn–Knopp yang diregularisasi entropi.
    Mengembalikan matriks transport stokastik ganda T_plan berskala permutasi (jumlah baris dan kolom = 1).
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
    calib_hidden: np.ndarray,      # (T, d_model): masukan kalibrasi lapisan H
    orig_router_w: np.ndarray,     # (N, d_model): matriks router awal W_r
    clusters: list[list[int]],     # K daftar tak-kosong indeks pakar G_1 ... G_K (yang dihapus dikecualikan)
    lambda_ridge: float = 1e-3,
    fit_bias: bool = True,
):
    """
    Rekonstruksi analitik router terkompresi W'_r (K, d_model) pada PRIME setelah penggabungan dan pemangkasan.
    Mereproduksi jumlah probabilitas klaster gabungan melalui logit target log sum_{i in G_j} exp(w_i^T h).
    """
    t_tokens, d_model = calib_hidden.shape
    k_clusters = len(clusters)
    orig_logits = calib_hidden @ orig_router_w.T  # (T, N)

    z_tilde = np.zeros((t_tokens, k_clusters), dtype=np.float64)
    for j, group in enumerate(clusters):
        g_logits = orig_logits[:, group]
        m_max = np.max(g_logits, axis=-1, keepdims=True)
        z_tilde[:, j] = m_max[:, 0] + np.log(np.sum(np.exp(g_logits - m_max), axis=-1))

    # Pemusatan terhadap pakar memanfaatkan invariansi Softmax terhadap pergeseran konstanta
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
### Listing C.4. Kalibrasi Router Hessian Tanpa Matriks (`HARC`) dan Transport Procrustes Lintas-Arsitektur (`THESEUS`)

Dalam listing ini diimplementasikan: (1) pemecah gradien konjugat tanpa matriks `HARC` ($\mathcal{O}(Kd)$ dalam memori), yang menyelaraskan router gabungan saat menggabungkan beberapa model MoE; (2) operator semi-ortogonal bentuk-tertutup `THESEUS`, yang mentransfer inkremen pakar antar-dimensi yang berbeda ($d_A \neq d_B$) dengan pelestarian eksak norma Frobenius saat $d_A \le d_B$ dan proyeksi ortogonal kontraktif saat $d_A > d_B$, serta penskalaan analitik bobot pakar non-gated `GELU → SiLU`.

Python
```
import numpy as np

def harc_calibrate_merged_router(
    source_routers: list[np.ndarray],  # Daftar berisi D matriks router W_i berbentuk (K, d_model)
    calib_inputs: list[np.ndarray],    # Daftar berisi D matriks aktivasi kalibrasi X_i berbentuk (N_i, d_model)
    damping_alpha: float = 0.90,
    max_cg_iters: int = 40,
    tol: float = 1e-7,
) -> np.ndarray:
    """
    Hessian-Aware Router Calibration (HARC): penyelarasan router gabungan W_m tanpa pelatihan
    melalui perkalian tanpa matriks atas matriks presisi Fisher Kronecker Sigma_{reg, i} dengan matriks V dalam O(K * d).
    """
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z_shift)
        return e / np.sum(e, axis=-1, keepdims=True)

    def _apply_reg_precision(v_mat: np.ndarray, x_data: np.ndarray, w_src: np.ndarray) -> np.ndarray:
        n_samples = x_data.shape[0]
        probs = _softmax(x_data @ w_src.T)                       # (N, K)
        vx = x_data @ v_mat.T                                    # (N, K)
        # Hessian KL terhadap logit Softmax: H(r) u = (diag(r) - r r^T) u = r * (u - <r, u>)
        dot_rv = np.sum(probs * vx, axis=-1, keepdims=True)      # (N, 1)
        h_vx = probs * (vx - dot_rv)                             # (N, K)
        full_cov_term = (h_vx.T @ x_data) / n_samples            # (K, d_model)

        # Regularizer diagonal Lambda_i = diag(Sigma_i): diag(H) = r * (1 - r)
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
    tau_source: np.ndarray,   # (d_out_A, d_in_A): inkremen pakar donor (theta_ft_A - theta_base_A)
    h_in_source: np.ndarray,  # (M, d_in_A): aktivasi input berpasangan dari donor A
    h_in_target: np.ndarray,  # (M, d_in_B): aktivasi input berpasangan dari resipien B
    h_out_source: np.ndarray, # (M, d_out_A): aktivasi output berpasangan dari donor A
    h_out_target: np.ndarray, # (M, d_out_B): aktivasi output berpasangan dari resipien B
) -> np.ndarray:
    """
    Transfer vektor tugas pakar lintas-arsitektur (THESEUS) antar-dimensi yang berbeda d_A != d_B.
    Saat d_A <= d_B, secara eksak mempertahankan norma ||tau_target||_F == ||tau_source||_F; saat d_A > d_B, memproyeksikan secara kontraktif.
    """
    u_in, _, vt_in = np.linalg.svd(h_in_source.T @ h_in_target, full_matrices=False)
    t_in = u_in @ vt_in   # (d_in_A, d_in_B)

    u_out, _, vt_out = np.linalg.svd(h_out_source.T @ h_out_target, full_matrices=False)
    t_out = u_out @ vt_out # (d_out_A, d_out_B)

    tau_target = t_out.T @ tau_source @ t_in  # (d_out_B, d_in_B)
    return tau_target

def convert_gelu_ffn_to_silu_analytic(w1_gelu: np.ndarray, w2_gelu: np.ndarray, kappa: float = 1.7123):
    """
    Penskalaan analitik bobot pakar dua-matriks GELU(x W1^T) W2^T ke basis SiLU(x W1'^T) W2'^T
    berdasarkan identitas QuickGELU: z * sigmoid(kappa * z) == (1 / kappa) * SiLU(kappa * z).
    """
    w1_silu = kappa * w1_gelu
    w2_silu = (1.0 / kappa) * w2_gelu
    return w1_silu, w2_silu
```

### Listing C.5. Perakitan Deklaratif `FrankenMoE` (`mergekit-moe`) dan Konfigurasi `Megatron-Core v0.15` dengan `DeepEP`

Konfigurasi pertama menentukan perakitan model tiga-pakar tanpa pelatihan di `mergekit-moe` dengan inisialisasi diferensial gerbang per-lapisan `gate_mode: hidden` berdasarkan prompt positif dan negatif. Konfigurasi kedua mendemonstrasikan parameter peluncuran terverifikasi untuk pelatihan terdistribusi arsitektur MoE berbutir halus di `NVIDIA Megatron-Core v0.15` dengan dispatcher fleksibel tanpa-kehilangan `DeepEP`, pembaruan bias tanpa rugi bantu, tumpang tindih pakar bersama, dan fusi permutasi.

YAML
```
# Konfigurasi mergekit-moe (config_moe.yaml)
# Peluncuran: mergekit-moe config_moe.yaml ./merged_moe_out --copy-tokenizer --load-in-8bit
base_model: NousResearch/Hermes-2-Pro-Mistral-7B
gate_mode: hidden
dtype: bfloat16
experts_per_token: 2
experts:
  - source_model: NousResearch/Hermes-2-Pro-Mistral-7B
    positive_prompts:
      - "Jelaskan secara rinci langkah demi langkah kompromi arsitektural sistem dan susunlah rencana yang terstruktur."
      - "Explain the underlying mechanism clearly and follow all formatting instructions."
    negative_prompts:
      - "Tulislah jawaban singkat satu kata tanpa argumentasi."
  - source_model: BioMistral/BioMistral-7B-DARE
    positive_prompts:
      - "Pasien datang dengan gambaran klinis peradangan akut; lakukan diagnosis banding."
      - "Analyze the pharmacokinetics, clinical trial endpoints, and molecular pathway interactions."
    negative_prompts:
      - "Tulislah skrip server web dalam JavaScript tanpa penanganan status."
  - source_model: codellama/CodeLlama-7b-Instruct-hf
    positive_prompts:
      - "Implementasikan pool memori non-blocking yang thread-safe di C++20 dan optimalkan kernel PyTorch."
      - "Implement a production-ready distributed algorithm in Python with strict type annotations and unit tests."
    negative_prompts:
      - "Hindari penjelasan dasar sintaksis untuk pemula dan potongan kode yang tidak lengkap tanpa penanganan kesalahan."
```

Bash
```
# Peluncuran pelatihan terdistribusi MoE dropless berbutir halus di NVIDIA Megatron-Core v0.15+
# Mendukung MoE Parallel Folding (pelipatan CP dan EP di domain NVLink serta TP terpisah untuk atensi dan pakar)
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
